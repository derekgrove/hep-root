//! Remote ROOT file access over WLCG/EOS `root://`, `davs://`, `https://`, and `http://` URLs
//! (gated behind the optional `remote` Cargo feature).
//!
//! - **WLCG door translation** via [`wlcg_doors`]: maps `root://<host>[:port]//<path>` URLs
//!   (e.g. `root://cmseos.fnal.gov//store/...`, `root://eoscms.cern.ch//eos/...`,
//!   `root://eospublic.cern.ch//eos/opendata/...`) to their active CRIC HTTPS/WebDAV doors.
//! - **Automatic VOMS proxy discovery & mTLS** via [`voms_proxy`] and [`grid_trust`]: locates
//!   `$X509_USER_PROXY` or `/tmp/x509up_u<euid>`, verifies RFC 3820 proxy permissions and expiry,
//!   and trusts embedded WebPKI + CERN + IGTF CAs plus `$X509_CERT_DIR`.
//! - **Credential isolation**: grid proxy client certificates are presented only over HTTPS to
//!   trusted WLCG storage endpoints (or explicitly configured hosts) and custom headers are scoped
//!   to the exact initial HTTPS origin by default, with monotonic trust latching across redirects.
//! - **High-throughput byte-range I/O**: batches up to 64 ranges per `multipart/byteranges`
//!   request across up to 6 pooled concurrent connections (`std::thread::scope`), caches
//!   disk-server redirects together with their trust state, adapts batch sizes on `400`/`416`/`200`,
//!   and falls back to 64 KiB gap-joined concurrent single-range reads when a server does not
//!   support multipart responses.

pub mod multipart;

use std::collections::{HashMap, VecDeque};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime};

use crate::error::{Error, Result};
use crate::source::{is_remote_url, joined, strip_file_url, ByteSource, LocalFile};
use multipart::{
    parse_boundary, parse_content_range, parse_parts, ContentRange, NotedReader, Part,
};

/// Default maximum ranges requested in one `multipart/byteranges` GET (below Apache's 200 cap).
const DEFAULT_MAX_RANGES: usize = 64;
/// Default maximum cumulative requested payload bytes per `multipart/byteranges` batch (128 MiB).
const DEFAULT_MAX_BATCH_BYTES: u64 = 128 * 1024 * 1024;
/// Step-down batch sizes attempted when a storage rejects a large `Range` header with 400, 416, or 200.
const STEP_DOWNS: [usize; 2] = [64, 16];
/// Default gap threshold for joining ranges during single-range fallback (64 KiB).
const DEFAULT_JOIN_GAP: u64 = 64 * 1024;
/// Default concurrent HTTP range fetchers.
const DEFAULT_CONCURRENCY: usize = 6;
/// Maximum HTTP redirect hops followed per request.
const MAX_REDIRECTS: usize = 4;
/// Maximum response body size read by [`RemoteClient::request_text`] (64 MiB).
const MAX_TEXT_RESPONSE_BYTES: u64 = 64 * 1024 * 1024;
/// Maximum trailing bytes drained so HTTP/1.1 chunked responses return sockets to the pool.
const KEEPALIVE_DRAIN_BYTES: u64 = 1024;
/// Upper bound on server-supplied `Retry-After` delays (seconds).
const MAX_RETRY_AFTER: Duration = Duration::from_secs(60);
/// Maximum accepted WLCG Bearer token payload size (64 KiB).
const MAX_BEARER_TOKEN_BYTES: usize = 64 * 1024;
/// Default aligned block size for [`RemoteFile`]'s optional bounded LRU block cache (64 KiB).
const DEFAULT_READ_AHEAD_BYTES: usize = 64 * 1024;
/// Upper bound on a single read-ahead cache block size (16 MiB).
const MAX_READ_AHEAD_BYTES: usize = 16 * 1024 * 1024;

/// Structured classification of a remote HTTP, TLS, redirect, or transport failure.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum RemoteFailure {
    /// HTTP 404 or 410.
    NotFound,
    /// HTTP 401.
    Unauthorized,
    /// HTTP 403 (`used_proxy` records whether a grid proxy client certificate was presented).
    Forbidden { used_proxy: bool },
    /// Retryable HTTP status (`408`, `429`, `5xx`, or `> MAX_REDIRECTS` `3xx` with `Location`).
    RetryableStatus(u16),
    /// Non-retryable unexpected HTTP status (other `4xx`, unfollowed `3xx`, or `200` ignoring `Range`).
    UnexpectedStatus(u16),
    /// TLS server rejected the client certificate (`grid_trust::refuses_certificate`).
    TlsCertificateRejected,
    /// Other `rustls::Error` during TLS handshake or I/O.
    TlsError,
    /// Storage door redirected to plain HTTP (`scheme://host[:port]` only — never path/query/tokens).
    PlainHttpRedirect { origin: String },
    /// Socket connect or read/write timeout (`grid_trust::timed_out`).
    Timeout,
    /// DNS resolution failure (`ureq::ErrorKind::Dns`).
    Dns,
    /// Other transport failure (connection reset/refused, I/O error, bad status/header, truncated body).
    Transport,
}

/// Observability event emitted by [`RemoteClient`] and [`RemoteFile`] to an optional observer
/// registered via [`RemoteOptions::with_observer`].
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum RemoteEvent {
    /// Fired on every HTTP response received (including redirects and `4xx`/`5xx` answers).
    /// `url` is sanitized (no userinfo, query string, or fragment).
    Response {
        url: String,
        method: &'static str,
        range_count: usize,
        requested_bytes: u64,
        status: u16,
        elapsed: Duration,
    },
    /// Fired on failed HTTP or transport attempts. `url` is sanitized.
    Failure {
        url: String,
        kind: RemoteFailure,
        retryable: bool,
        message: String,
    },
    /// Fired when a multi-range read falls back to single-range reads. `url` is sanitized.
    MultipartFallback {
        url: String,
        range_count: usize,
        requested_bytes: u64,
    },
}

/// Observer callback receiving [`RemoteEvent`] notifications on HTTP responses, failures, and
/// multipart fallbacks.
pub type RemoteObserver = Arc<dyn Fn(&RemoteEvent) + Send + Sync>;

/// Metadata returned by a standalone [`RemoteClient::head`] probe.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HeadInfo {
    /// Final URL after following any redirects.
    pub final_url: String,
    /// Byte length from `Content-Length`, if reported by the server.
    pub len: Option<u64>,
    /// Normalized 8-hex-digit lowercase Adler-32 checksum from `Digest: adler32=...`, if reported.
    pub adler32: Option<String>,
    /// Entity tag reported by the server in `ETag`, if any.
    pub etag: Option<String>,
    /// Last modification timestamp reported by the server in `Last-Modified`, if any.
    pub last_modified: Option<String>,
}

/// Supported remote URL schemes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RemoteScheme {
    /// `root://host[:port]//path` translated to a WLCG HTTPS/WebDAV door via `wlcg-doors`.
    Root,
    /// `davs://host[:port]/path` accessed directly over HTTPS with grid TLS trust & proxy auth.
    Davs,
    /// `https://host[:port]/path` accessed over HTTPS (with grid proxy on WLCG hosts or when explicit).
    Https,
    /// `http://host[:port]/path` accessed over plain HTTP (never sends grid proxy credentials).
    Http,
}

/// Normalized target endpoint produced by [`resolve_url`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedUrl {
    /// Sanitized original URL (no userinfo, no query string) for logs and receipts.
    pub original: String,
    /// Concrete `https://...` or `http://...` URL to request (may carry a query string).
    pub url: String,
    /// Original URL scheme.
    pub scheme: RemoteScheme,
    /// Lowercase target hostname.
    pub host: String,
    /// Target TCP port.
    pub port: u16,
    /// Registrable institutional site domain used to scope redirect proxy presentation.
    pub site: Option<String>,
    /// Whether the target is a grid storage endpoint eligible for automatic VOMS proxy auth.
    pub is_wlcg_door: bool,
}

/// Returns `true` if `s` contains ASCII control characters, space, DEL, or backslash (`\`).
fn has_disallowed_url_chars(s: &str) -> bool {
    s.bytes().any(|b| b <= 0x20 || b == 0x7F || b == b'\\')
}

/// Returns `true` if the raw authority segment (before the first `/`, `?`, or `#`) contains `@`.
/// Catches even empty userinfo like `https://@host/` which WHATWG silently strips.
fn raw_authority_has_at(after_scheme_slashes: &str) -> bool {
    let end = after_scheme_slashes
        .find(['/', '?', '#'])
        .unwrap_or(after_scheme_slashes.len());
    after_scheme_slashes[..end].contains('@')
}

/// Returns `true` if the raw authority segment explicitly specifies `:<default_port>`.
fn raw_authority_has_explicit_port(after_scheme_slashes: &str, default_port: u16) -> bool {
    let end = after_scheme_slashes
        .find(['/', '?', '#'])
        .unwrap_or(after_scheme_slashes.len());
    let auth = &after_scheme_slashes[..end];
    let host_port = auth.rsplit_once('@').map_or(auth, |(_, hp)| hp);
    let suffix = format!(":{default_port}");
    host_port.ends_with(&suffix)
}

/// Escape literal `#` characters in the path portion of a `root://` URL (after `/` and before `?`)
/// as `%23` so `url::Url::parse` does not truncate filenames containing `#`.
/// Rejects `#` inside the authority segment (before `/`).
fn escape_root_path_hash(rest: &str) -> Result<String> {
    let first_delim = rest.find(['/', '?', '#']);
    if first_delim.is_some_and(|i| rest.as_bytes()[i] == b'#') {
        return Err(Error::Remote(
            "root:// URL authority must not contain '#'".into(),
        ));
    }
    let Some(slash_idx) = rest.find('/') else {
        return Ok(rest.to_owned());
    };
    if first_delim.is_some_and(|i| i < slash_idx) {
        return Ok(rest.to_owned());
    }
    let (auth, path_and_query) = rest.split_at(slash_idx);
    let (path_part, query_opt) = match path_and_query.split_once('?') {
        Some((p, q)) => (p, Some(q)),
        None => (path_and_query, None),
    };
    if !path_part.contains('#') {
        return Ok(rest.to_owned());
    }
    let escaped_path = path_part.replace('#', "%23");
    match query_opt {
        Some(q) => Ok(format!("{auth}{escaped_path}?{q}")),
        None => Ok(format!("{auth}{escaped_path}")),
    }
}

/// Format an HTTP(S) `url::Url` preserving an explicit default port (`:443` / `:80`) when requested.
fn format_http_url(parsed: &url::Url, keep_default_port: bool) -> String {
    let Some(host) = parsed.host_str() else {
        return parsed.as_str().to_owned();
    };
    let port_part = match parsed.port() {
        Some(p) => format!(":{p}"),
        None if keep_default_port => parsed
            .port_or_known_default()
            .map_or_else(String::new, |p| format!(":{p}")),
        None => String::new(),
    };
    let mut out = format!("{}://{host}{port_part}{}", parsed.scheme(), parsed.path());
    if let Some(q) = parsed.query() {
        out.push('?');
        out.push_str(q);
    }
    out
}

/// Single-parsed, validated HTTP(S) target URL passed directly to `ureq::Agent::request_url`.
///
/// Guarantees:
/// - `scheme` is strictly `"http"` or `"https"`,
/// - `host_str()` is `Some(non_empty)`,
/// - `port()` is never `Some(0)`,
/// - no embedded `username` or `password`,
/// - no `#fragment`.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Hop(url::Url);

impl Hop {
    /// Parse and validate an absolute `http://` or `https://` URL into a [`Hop`].
    fn parse_http(raw: &str) -> Result<Self> {
        let trimmed = raw.trim();
        if trimmed.is_empty() || has_disallowed_url_chars(trimmed) {
            return Err(Error::Remote(format!(
                "URL '{}' contains disallowed characters",
                sanitize_url(trimmed)
            )));
        }
        let Some((raw_scheme, rest)) = trimmed.split_once("://") else {
            return Err(Error::Remote(format!(
                "URL '{}' is missing an http:// or https:// scheme",
                sanitize_url(trimmed)
            )));
        };
        if !raw_scheme.eq_ignore_ascii_case("http") && !raw_scheme.eq_ignore_ascii_case("https") {
            return Err(Error::Remote(format!(
                "URL '{}' uses disallowed scheme '{raw_scheme}'",
                sanitize_url(trimmed)
            )));
        }
        if raw_authority_has_at(rest) {
            return Err(Error::Remote(format!(
                "URL '{}' must not embed userinfo credentials before '@'",
                sanitize_url(trimmed)
            )));
        }
        let mut parsed = url::Url::parse(trimmed)
            .map_err(|_| Error::Remote(format!("malformed URL '{}'", sanitize_url(trimmed))))?;
        if !parsed.username().is_empty() || parsed.password().is_some() {
            return Err(Error::Remote(format!(
                "URL '{}' must not embed userinfo credentials before '@'",
                sanitize_url(trimmed)
            )));
        }
        if parsed.port() == Some(0) {
            return Err(Error::Remote("invalid port '0' in URL".into()));
        }
        if parsed.host_str().is_none_or(str::is_empty) {
            return Err(Error::Remote("remote URL is missing a hostname".into()));
        }
        parsed.set_fragment(None);
        Ok(Self(parsed))
    }

    /// Resolve a redirect `Location` header relative to `self` using a single `url::Url::join`
    /// parse, rejecting `\`, ASCII control characters, space, userinfo, port `0`, and non-HTTP(S)
    /// schemes.
    #[allow(clippy::result_large_err)]
    fn resolve_location(&self, raw_location: &str) -> std::result::Result<Self, ureq::Error> {
        if raw_location.is_empty() {
            return Err(std::io::Error::other(InvalidRedirectLocation(
                "redirect Location header is empty".into(),
            ))
            .into());
        }
        if has_disallowed_url_chars(raw_location) {
            return Err(std::io::Error::other(InvalidRedirectLocation(
                "redirect Location contains disallowed characters".into(),
            ))
            .into());
        }
        // Reject raw `@` in authority of protocol-relative (`//...`) or schemed (`scheme://...`)
        // locations (catches even empty `https://@host/` which WHATWG silently strips).
        if let Some(after_slashes) = raw_location.strip_prefix("//") {
            if raw_authority_has_at(after_slashes) {
                return Err(std::io::Error::other(InvalidRedirectLocation(
                    "redirect Location must not embed userinfo".into(),
                ))
                .into());
            }
        } else if let Some(idx) = raw_location.find("://") {
            let prefix = &raw_location[..idx];
            if !prefix.is_empty()
                && !prefix.contains(['/', '?', '#'])
                && raw_authority_has_at(&raw_location[idx + 3..])
            {
                return Err(std::io::Error::other(InvalidRedirectLocation(
                    "redirect Location must not embed userinfo".into(),
                ))
                .into());
            }
        }

        let mut parsed = self.0.join(raw_location).map_err(|_| {
            ureq::Error::from(std::io::Error::other(InvalidRedirectLocation(
                "malformed redirect Location URL".into(),
            )))
        })?;
        match parsed.scheme() {
            "http" | "https" => {}
            other => {
                return Err(
                    std::io::Error::other(DisallowedRedirectScheme(other.to_owned())).into(),
                );
            }
        }
        if !parsed.username().is_empty() || parsed.password().is_some() {
            return Err(std::io::Error::other(InvalidRedirectLocation(
                "redirect Location must not embed userinfo".into(),
            ))
            .into());
        }
        if parsed.port() == Some(0) {
            return Err(std::io::Error::other(InvalidRedirectLocation(
                "redirect Location specifies invalid port 0".into(),
            ))
            .into());
        }
        if parsed.host_str().is_none_or(str::is_empty) {
            return Err(std::io::Error::other(InvalidRedirectLocation(
                "redirect Location is missing a hostname".into(),
            ))
            .into());
        }
        parsed.set_fragment(None);
        Ok(Self(parsed))
    }

    fn scheme(&self) -> &str {
        self.0.scheme()
    }

    fn is_https(&self) -> bool {
        self.0.scheme() == "https"
    }

    fn host(&self) -> &str {
        self.0.host_str().expect("Hop always has a non-empty host")
    }

    fn port(&self) -> u16 {
        self.0
            .port_or_known_default()
            .expect("Hop scheme is always http or https")
    }

    fn as_str(&self) -> &str {
        self.0.as_str()
    }

    /// Return `scheme://host[:port]` without path, query, fragment, or userinfo.
    fn origin_string(&self) -> String {
        match self.0.port() {
            Some(p) => format!("{}://{}:{p}", self.scheme(), self.host()),
            None => format!("{}://{}", self.scheme(), self.host()),
        }
    }

    /// Return `scheme://host[:port]/path` without query, fragment, or userinfo.
    fn sanitized(&self) -> String {
        format!("{}{}", self.origin_string(), self.0.path())
    }

    /// Upgrade an `http://` hop to `https://` while preserving host, explicit port, path, and query.
    fn upgrade_to_https(&self) -> Option<Self> {
        let mut cloned = self.0.clone();
        cloned.set_scheme("https").ok()?;
        Some(Self(cloned))
    }
}

/// Exact HTTP(S) origin `(scheme, lowercase host, port)` used for custom-header allowlisting.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Origin {
    scheme: String,
    host: String,
    port: u16,
}

impl Origin {
    fn parse(raw: &str) -> Result<Self> {
        let trimmed = raw.trim().trim_end_matches('/');
        let hop = Hop::parse_http(trimmed)?;
        if hop.0.path() != "/" || hop.0.query().is_some() || hop.0.fragment().is_some() {
            return Err(Error::Remote(format!(
                "header origin '{}' must contain only scheme://host[:port] without path or query",
                sanitize_url(raw)
            )));
        }
        Ok(Self {
            scheme: hop.scheme().to_owned(),
            host: hop.host().to_owned(),
            port: hop.port(),
        })
    }

    fn matches(&self, hop: &Hop) -> bool {
        self.scheme == hop.scheme() && self.host == hop.host() && self.port == hop.port()
    }
}

/// Strip any `@userinfo`, `?query`, and `#fragment` from a URL so credentials and signed tokens
/// never appear in [`ByteSource::describe`] or error diagnostics.
pub fn sanitize_url(url: &str) -> String {
    let trimmed = url.trim();
    let Some((raw_scheme, rest)) = trimmed.split_once("://") else {
        return trimmed.to_owned();
    };
    let (special_scheme, default_port, is_root) = if raw_scheme.eq_ignore_ascii_case("http") {
        (Some("http"), 80u16, false)
    } else if raw_scheme.eq_ignore_ascii_case("https") || raw_scheme.eq_ignore_ascii_case("davs") {
        (Some("https"), 443u16, false)
    } else if raw_scheme.eq_ignore_ascii_case("root") {
        (Some("https"), 443u16, true)
    } else {
        (None, 0u16, false)
    };

    if let Some(special) = special_scheme {
        let explicit_default = raw_authority_has_explicit_port(rest, default_port);
        let parse_rest = if is_root {
            escape_root_path_hash(rest).unwrap_or_else(|_| rest.to_owned())
        } else {
            rest.to_owned()
        };
        if let Ok(parsed) = url::Url::parse(&format!("{special}://{parse_rest}")) {
            if let Some(host) = parsed.host_str().filter(|h| !h.is_empty()) {
                let port_part = match parsed.port() {
                    Some(p) => format!(":{p}"),
                    None if explicit_default => format!(":{default_port}"),
                    None => String::new(),
                };
                return format!("{raw_scheme}://{host}{port_part}{}", parsed.path());
            }
        }
    }

    // Defensive fallback for unknown or syntactically malformed URLs so credentials/queries never leak.
    let rest_no_frag = if is_root {
        rest
    } else {
        rest.split('#').next().unwrap_or(rest)
    };
    let rest_no_query = rest_no_frag.split('?').next().unwrap_or(rest_no_frag);
    let (authority, path) = match rest_no_query.find('/') {
        Some(idx) => (&rest_no_query[..idx], &rest_no_query[idx..]),
        None => (rest_no_query, ""),
    };
    let host_port = authority.rsplit_once('@').map_or(authority, |(_, hp)| hp);
    format!("{raw_scheme}://{host_port}{path}")
}

/// Parse and validate a `door_override` origin (`https://host[:port]` or `davs://host[:port]`,
/// case-insensitive scheme, no userinfo, no port `0`, no path/query/fragment).
fn parse_door_override(ov: &str) -> Result<(String, u16)> {
    let ov_trimmed = ov.trim().trim_end_matches('/');
    if ov_trimmed.is_empty() || has_disallowed_url_chars(ov_trimmed) {
        return Err(Error::Remote(format!(
            "door_override '{}' contains disallowed characters",
            sanitize_url(ov)
        )));
    }
    let Some((ov_scheme, ov_rest)) = ov_trimmed.split_once("://") else {
        return Err(Error::Remote(format!(
            "door_override '{}' must start with https:// or davs://",
            sanitize_url(ov)
        )));
    };
    if !ov_scheme.eq_ignore_ascii_case("https") && !ov_scheme.eq_ignore_ascii_case("davs") {
        return Err(Error::Remote(format!(
            "door_override '{}' must start with https:// or davs://",
            sanitize_url(ov)
        )));
    }
    if raw_authority_has_at(ov_rest) {
        return Err(Error::Remote(format!(
            "door_override '{}' must not embed userinfo credentials before '@'",
            sanitize_url(ov)
        )));
    }
    let parsed = url::Url::parse(&format!("https://{ov_rest}")).map_err(|_| {
        Error::Remote(format!(
            "malformed door_override URL '{}'",
            sanitize_url(ov)
        ))
    })?;
    if !parsed.username().is_empty() || parsed.password().is_some() {
        return Err(Error::Remote(format!(
            "door_override '{}' must not embed userinfo credentials before '@'",
            sanitize_url(ov)
        )));
    }
    if parsed.port() == Some(0) {
        return Err(Error::Remote(
            "invalid port '0' in door_override URL".into(),
        ));
    }
    if parsed.path() != "/" || parsed.query().is_some() || parsed.fragment().is_some() {
        return Err(Error::Remote(format!(
            "door_override '{}' must contain only scheme://host[:port] without path or query",
            sanitize_url(ov)
        )));
    }
    let host = parsed
        .host_str()
        .filter(|h| !h.is_empty())
        .ok_or_else(|| Error::Remote("door_override URL is missing a hostname".into()))?
        .to_owned();
    let port = parsed.port_or_known_default().unwrap_or(443);
    Ok((host, port))
}

/// Parse and resolve a `root://`, `davs://`, `https://`, or `http://` URL into a concrete HTTP(S)
/// endpoint.
///
/// For `root://` URLs, `door_override` (if provided, e.g. `"https://localhost:8443"`) takes
/// precedence over the compiled-in [`wlcg_doors::snapshot`] registry.
pub fn resolve_url(url: &str, door_override: Option<&str>) -> Result<ResolvedUrl> {
    let trimmed = url.trim();
    if has_disallowed_url_chars(trimmed) {
        return Err(Error::Remote(format!(
            "URL '{}' contains disallowed whitespace, control characters, or backslash",
            sanitize_url(trimmed)
        )));
    }
    let Some((raw_scheme, rest)) = trimmed.split_once("://") else {
        return Err(Error::Remote(format!(
            "'{trimmed}' is not a remote URL (expected root://, davs://, https://, or http://)"
        )));
    };
    let scheme = if raw_scheme.eq_ignore_ascii_case("root") {
        RemoteScheme::Root
    } else if raw_scheme.eq_ignore_ascii_case("davs") {
        RemoteScheme::Davs
    } else if raw_scheme.eq_ignore_ascii_case("https") {
        RemoteScheme::Https
    } else if raw_scheme.eq_ignore_ascii_case("http") {
        RemoteScheme::Http
    } else {
        return Err(Error::Unsupported(format!(
            "unsupported remote URL scheme '{raw_scheme}://' (supported: root://, davs://, https://, http://)"
        )));
    };

    if raw_authority_has_at(rest) {
        return Err(Error::Remote(format!(
            "URL '{}' must not embed userinfo credentials before '@'",
            sanitize_url(trimmed)
        )));
    }

    let default_port = if scheme == RemoteScheme::Http {
        80u16
    } else {
        443u16
    };
    let explicit_default_port = raw_authority_has_explicit_port(rest, default_port);

    // `url::Url::set_scheme("https")` fails on non-special schemes (`root://`, `davs://`), so
    // translate non-special schemes to `"https://" + rest` before invoking `url::Url::parse`.
    let parse_input = match scheme {
        RemoteScheme::Root => format!("https://{}", escape_root_path_hash(rest)?),
        RemoteScheme::Davs => format!("https://{rest}"),
        RemoteScheme::Https | RemoteScheme::Http => trimmed.to_owned(),
    };
    let mut parsed = url::Url::parse(&parse_input)
        .map_err(|_| Error::Remote(format!("malformed remote URL '{}'", sanitize_url(trimmed))))?;
    if !parsed.username().is_empty() || parsed.password().is_some() {
        return Err(Error::Remote(format!(
            "URL '{}' must not embed userinfo credentials before '@'",
            sanitize_url(trimmed)
        )));
    }
    if parsed.port() == Some(0) {
        return Err(Error::Remote("invalid port '0' in URL".into()));
    }
    let host = parsed
        .host_str()
        .filter(|h| !h.is_empty())
        .ok_or_else(|| Error::Remote("remote URL is missing a hostname".into()))?
        .to_owned();
    let port = parsed.port_or_known_default().unwrap_or(default_port);
    parsed.set_fragment(None);

    let original = sanitize_url(trimmed);
    let snap = wlcg_doors::snapshot();

    match scheme {
        RemoteScheme::Root => {
            let norm_path = format!("/{}", parsed.path().trim_start_matches('/'));
            let (target_host, target_port, target_site, is_wlcg) = if let Some(ov) = door_override {
                let (oh, op) = parse_door_override(ov)?;
                let site = wlcg_doors::site_for(&snap.doors, &oh, op);
                let is_wlcg = wlcg_doors::is_known_site(&snap.doors, &oh);
                (oh, op, site, is_wlcg)
            } else {
                let Some(door) = wlcg_doors::preferred(&snap.doors, &host) else {
                    return Err(Error::Unsupported(format!(
                        "host '{host}' has no HTTPS/WebDAV door in the WLCG CRIC registry ({}); \
                         pass an explicit https:// or davs:// door URL, set door_override, \
                         resolve the LFN via rucio-client/cms-dbs, or use fsspec-xrootd for \
                         binary-only XRootD redirectors",
                        snap.taken
                    )));
                };
                (door.host.clone(), door.port, Some(door.site.clone()), true)
            };
            let mut target_url = url::Url::parse(&format!("https://{target_host}:{target_port}"))
                .map_err(|_| {
                Error::Remote(format!(
                    "failed constructing target URL for '{target_host}:{target_port}'"
                ))
            })?;
            target_url.set_path(&norm_path);
            target_url.set_query(parsed.query());
            let full = format_http_url(&target_url, true);
            Ok(ResolvedUrl {
                original,
                url: full,
                scheme,
                host: target_host,
                port: target_port,
                site: target_site,
                is_wlcg_door: is_wlcg,
            })
        }
        RemoteScheme::Davs => {
            let full = format_http_url(&parsed, explicit_default_port);
            let is_wlcg = wlcg_doors::is_known_site(&snap.doors, &host);
            let site = wlcg_doors::site_for(&snap.doors, &host, port);
            Ok(ResolvedUrl {
                original,
                url: full,
                scheme,
                host,
                port,
                site,
                is_wlcg_door: is_wlcg,
            })
        }
        RemoteScheme::Https => {
            let full = format_http_url(&parsed, explicit_default_port);
            let is_wlcg = wlcg_doors::is_known_site(&snap.doors, &host);
            let site = wlcg_doors::site_for(&snap.doors, &host, port);
            Ok(ResolvedUrl {
                original,
                url: full,
                scheme,
                host,
                port,
                site,
                is_wlcg_door: is_wlcg,
            })
        }
        RemoteScheme::Http => {
            let full = format_http_url(&parsed, explicit_default_port);
            Ok(ResolvedUrl {
                original,
                url: full,
                scheme,
                host,
                port,
                site: None,
                is_wlcg_door: false,
            })
        }
    }
}

/// RFC 9110 §5.6.2 HTTP token byte (`tchar`).
fn is_http_tchar(b: u8) -> bool {
    matches!(
        b,
        b'!' | b'#'
            | b'$'
            | b'%'
            | b'&'
            | b'\''
            | b'*'
            | b'+'
            | b'-'
            | b'.'
            | b'^'
            | b'_'
            | b'`'
            | b'|'
            | b'~'
            | b'0'..=b'9'
            | b'A'..=b'Z'
            | b'a'..=b'z'
    )
}

/// RFC 9110 §5.5 / `ureq` header field-value byte (no CR, LF, NUL, DEL, control, or non-ASCII bytes).
fn is_http_field_value_byte(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | 0x21..=0x7E)
}

fn is_valid_header_value(value: &str) -> bool {
    value.bytes().all(is_http_field_value_byte)
}

fn safe_header_name_for_error(name: &str) -> String {
    name.chars()
        .take(64)
        .map(|c| if c.is_ascii_graphic() { c } else { '?' })
        .collect()
}

/// Validate a custom HTTP header name and value without ever echoing the header value in errors.
fn validate_header(name: &str, value: &str) -> Result<()> {
    if name.is_empty() {
        return Err(Error::Remote(
            "invalid custom HTTP header: header name must not be empty".into(),
        ));
    }
    if !name.bytes().all(is_http_tchar) {
        return Err(Error::Remote(format!(
            "invalid custom HTTP header name '{}'",
            safe_header_name_for_error(name)
        )));
    }
    if !is_valid_header_value(value) {
        return Err(Error::Remote(format!(
            "invalid value for custom HTTP header '{name}' (contains control or non-ASCII characters)"
        )));
    }
    Ok(())
}

fn validate_headers(headers: &[(String, String)]) -> Result<()> {
    for (name, value) in headers {
        validate_header(name, value)?;
    }
    Ok(())
}

fn validate_http_method(method: &str) -> Result<()> {
    if method.is_empty() || !method.bytes().all(is_http_tchar) {
        return Err(Error::Remote("invalid HTTP request method".into()));
    }
    Ok(())
}

/// Parse a response `ETag` or `Last-Modified` header value, rejecting empty or malformed values.
fn parse_validator_header(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || !is_valid_header_value(trimmed) {
        return None;
    }
    Some(trimmed.to_owned())
}

/// Returns `true` if `etag` is a strong RFC 9110 entity-tag (`"..."`, never weak `W/"..."`).
fn is_strong_etag(etag: &str) -> bool {
    let trimmed = etag.trim();
    trimmed.len() >= 2 && trimmed.starts_with('"') && trimmed.ends_with('"')
}

/// Wrapper around a sensitive credential string (such as a WLCG Bearer / SciToken) whose
/// [`std::fmt::Debug`] representation always prints `<redacted>` and whose backing heap buffer
/// is zeroed on drop.
#[derive(Clone, PartialEq, Eq)]
pub struct SecretString(String);

impl SecretString {
    /// Wrap a sensitive string value.
    pub fn new(secret: impl Into<String>) -> Self {
        Self(secret.into())
    }

    /// Expose the underlying secret string slice (intended strictly for wire transmission; never log).
    pub fn expose(&self) -> &str {
        &self.0
    }

    /// Byte length of the underlying secret string.
    pub fn len(&self) -> usize {
        self.0.len()
    }

    /// Returns `true` if the underlying secret string is empty.
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}

impl From<String> for SecretString {
    fn from(secret: String) -> Self {
        Self(secret)
    }
}

impl From<&str> for SecretString {
    fn from(secret: &str) -> Self {
        Self(secret.to_owned())
    }
}

impl std::fmt::Debug for SecretString {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("<redacted>")
    }
}

impl Drop for SecretString {
    fn drop(&mut self) {
        let mut bytes = std::mem::take(&mut self.0).into_bytes();
        voms_proxy::wipe(&mut bytes);
    }
}

/// Authentication credential for remote HTTPS/WebDAV/WLCG access.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Credential {
    /// Unauthenticated access (no grid proxy certificate and no bearer token).
    None,
    /// Explicit RFC 3820 X.509 VOMS proxy certificate file path.
    Proxy(PathBuf),
    /// WLCG Bearer / SciToken sent as `Authorization: Bearer <token>` over HTTPS only.
    Bearer(SecretString),
}

/// Return the effective numeric user ID of the current process on Unix without `unsafe` code,
/// delegating to [`voms_proxy::Places::here`].
#[cfg(unix)]
fn current_uid() -> Option<u32> {
    voms_proxy::Places::here()
        .usual_proxy
        .as_deref()
        .and_then(|p| p.strip_prefix("/tmp/x509up_u"))
        .and_then(|s| s.parse::<u32>().ok())
}

#[cfg(not(unix))]
fn current_uid() -> Option<u32> {
    None
}

/// Trim leading/trailing ASCII whitespace (`' '`, `'\t'`, `'\n'`, `'\r'`) from a raw bearer token.
fn trim_bearer_whitespace(raw: &str) -> &str {
    raw.trim_matches(|c| matches!(c, ' ' | '\t' | '\n' | '\r'))
}

/// Trim and validate a bearer token without ever echoing the token value in errors.
fn normalize_and_validate_bearer_token(raw: &str, source: &str) -> Result<SecretString> {
    let trimmed = trim_bearer_whitespace(raw);
    if trimmed.is_empty() {
        return Err(Error::Remote(format!(
            "invalid bearer token from {source}: token must not be empty"
        )));
    }
    if trimmed.len() > MAX_BEARER_TOKEN_BYTES {
        return Err(Error::Remote(format!(
            "invalid bearer token from {source}: token exceeds {MAX_BEARER_TOKEN_BYTES} byte limit"
        )));
    }
    if !trimmed.bytes().all(|b| b.is_ascii_graphic()) {
        return Err(Error::Remote(format!(
            "invalid bearer token from {source} (contains whitespace, control, or non-ASCII characters)"
        )));
    }
    Ok(SecretString::new(trimmed))
}

fn read_bearer_token_file(
    path: &Path,
    default_location: bool,
    source_label: &str,
) -> Result<Option<SecretString>> {
    #[cfg(unix)]
    let lstat = if default_location {
        match std::fs::symlink_metadata(path) {
            Ok(meta) => Some(meta),
            Err(_) => return Ok(None),
        }
    } else {
        None
    };

    #[cfg(not(unix))]
    if default_location {
        if std::fs::symlink_metadata(path).is_err() {
            return Ok(None);
        }
    }

    #[cfg(unix)]
    if let Some(ref ls) = lstat {
        use std::os::unix::fs::MetadataExt;
        if ls.file_type().is_symlink() || !ls.is_file() {
            return Err(Error::Remote(format!(
                "refusing bearer token from {source_label}: not an ordinary regular file"
            )));
        }
        if current_uid().is_some_and(|me| ls.uid() != me) {
            return Err(Error::Remote(format!(
                "refusing bearer token from {source_label}: file is not owned by the current user"
            )));
        }
    }

    let file = match std::fs::File::open(path) {
        Ok(f) => f,
        Err(_) if default_location => {
            return Ok(None);
        }
        Err(err) => {
            return Err(Error::Remote(format!(
                "failed to open bearer token from {source_label} '{}': {}",
                path.display(),
                err.kind()
            )));
        }
    };

    let fstat = file.metadata().map_err(|err| {
        Error::Remote(format!(
            "failed to inspect bearer token from {source_label}: {}",
            err.kind()
        ))
    })?;
    if !fstat.is_file() {
        return Err(Error::Remote(format!(
            "refusing bearer token from {source_label}: not an ordinary regular file"
        )));
    }

    #[cfg(unix)]
    if let Some(ref ls) = lstat {
        use std::os::unix::fs::MetadataExt;
        if fstat.dev() != ls.dev()
            || fstat.ino() != ls.ino()
            || current_uid().is_some_and(|me| fstat.uid() != me)
        {
            return Err(Error::Remote(format!(
                "refusing bearer token from {source_label}: file identity or ownership changed"
            )));
        }
    }

    let mut raw = Vec::new();
    let read_res = file
        .take((MAX_BEARER_TOKEN_BYTES + 1) as u64)
        .read_to_end(&mut raw);
    if let Err(err) = read_res {
        voms_proxy::wipe(&mut raw);
        return Err(Error::Remote(format!(
            "failed to read bearer token from {source_label}: {}",
            err.kind()
        )));
    }
    if raw.len() > MAX_BEARER_TOKEN_BYTES {
        voms_proxy::wipe(&mut raw);
        return Err(Error::Remote(format!(
            "invalid bearer token from {source_label}: file exceeds {MAX_BEARER_TOKEN_BYTES} byte limit"
        )));
    }
    let text = match String::from_utf8(raw) {
        Ok(s) => s,
        Err(err) => {
            let mut bad = err.into_bytes();
            voms_proxy::wipe(&mut bad);
            return Err(Error::Remote(format!(
                "invalid bearer token from {source_label}: file is not valid UTF-8"
            )));
        }
    };
    let res = if default_location && trim_bearer_whitespace(&text).is_empty() {
        Ok(None)
    } else {
        normalize_and_validate_bearer_token(&text, source_label).map(Some)
    };
    let mut text_bytes = text.into_bytes();
    voms_proxy::wipe(&mut text_bytes);
    res
}

/// Discover a WLCG Bearer / SciToken using explicit environment values, search directories, and
/// numeric UID (avoiding process environment variables and `/tmp` for deterministic testing).
///
/// Follows the WLCG Bearer Token Discovery specification precedence:
/// 1. `bearer_token` (`$BEARER_TOKEN`), if non-empty after trimming ASCII whitespace;
/// 2. `bearer_token_file` (`$BEARER_TOKEN_FILE`), if set and non-empty;
/// 3. `<xdg_runtime_dir>/bt_u<uid>` (when both are `Some`);
/// 4. `<tmp_dir>/bt_u<uid>` (when both are `Some`).
pub fn discover_bearer_token_with(
    bearer_token: Option<&str>,
    bearer_token_file: Option<&Path>,
    xdg_runtime_dir: Option<&Path>,
    tmp_dir: Option<&Path>,
    uid: Option<u32>,
) -> Result<Option<SecretString>> {
    // 1. $BEARER_TOKEN
    if let Some(raw) = bearer_token {
        if !trim_bearer_whitespace(raw).is_empty() {
            return normalize_and_validate_bearer_token(raw, "$BEARER_TOKEN").map(Some);
        }
    }

    // 2. $BEARER_TOKEN_FILE
    if let Some(path) = bearer_token_file {
        let is_blank = path.as_os_str().is_empty()
            || path
                .to_str()
                .is_some_and(|s| trim_bearer_whitespace(s).is_empty());
        if !is_blank {
            return read_bearer_token_file(path, false, "$BEARER_TOKEN_FILE");
        }
    }

    // 3. $XDG_RUNTIME_DIR/bt_u<uid>
    if let (Some(xdg), Some(u)) = (xdg_runtime_dir, uid) {
        let is_blank = xdg.as_os_str().is_empty()
            || xdg
                .to_str()
                .is_some_and(|s| trim_bearer_whitespace(s).is_empty());
        if !is_blank {
            let candidate = xdg.join(format!("bt_u{u}"));
            if let Some(tok) =
                read_bearer_token_file(&candidate, true, "$XDG_RUNTIME_DIR/bt_u<uid>")?
            {
                return Ok(Some(tok));
            }
        }
    }

    // 4. /tmp/bt_u<uid>
    if let (Some(tmp), Some(u)) = (tmp_dir, uid) {
        if !tmp.as_os_str().is_empty() {
            let candidate = tmp.join(format!("bt_u{u}"));
            if let Some(tok) = read_bearer_token_file(&candidate, true, "/tmp/bt_u<uid>")? {
                return Ok(Some(tok));
            }
        }
    }

    Ok(None)
}

/// Discover a WLCG Bearer / SciToken following the WLCG Bearer Token Discovery specification:
///
/// 1. `$BEARER_TOKEN` environment variable (non-empty after trimming);
/// 2. `$BEARER_TOKEN_FILE` path;
/// 3. `$XDG_RUNTIME_DIR/bt_u<uid>` (on Unix);
/// 4. `/tmp/bt_u<uid>` (on Unix).
pub fn discover_bearer_token() -> Result<Option<SecretString>> {
    let env_token = std::env::var("BEARER_TOKEN").ok();
    let env_file = std::env::var_os("BEARER_TOKEN_FILE")
        .filter(|s| !s.is_empty())
        .map(PathBuf::from);
    let xdg_dir = std::env::var_os("XDG_RUNTIME_DIR")
        .filter(|s| !s.is_empty())
        .map(PathBuf::from);
    #[cfg(unix)]
    let (tmp_dir, uid) = (Some(Path::new("/tmp")), current_uid());
    #[cfg(not(unix))]
    let (tmp_dir, uid): (Option<&Path>, Option<u32>) = (None, None);

    discover_bearer_token_with(
        env_token.as_deref(),
        env_file.as_deref(),
        xdg_dir.as_deref(),
        tmp_dir,
        uid,
    )
}

/// Inspect the local (or explicitly specified) RFC 3820 VOMS proxy certificate without opening any
/// network connection.
pub fn inspect_proxy(proxy: Option<&str>) -> voms_proxy::Status {
    let creds = voms_proxy::Credentials::chosen(proxy.map(str::to_owned), None);
    voms_proxy::status(&creds)
}

/// Configuration for [`RemoteClient`] and [`RemoteFile`].
#[derive(Clone)]
pub struct RemoteOptions {
    /// Explicit path to an RFC 3820 X.509 VOMS proxy file. When `None`, discovers
    /// `$X509_USER_PROXY` then `/tmp/x509up_u<euid>`.
    pub proxy: Option<String>,
    /// Whether to present a discovered/configured grid proxy on trusted HTTPS storage doors.
    /// Defaults to `true`.
    pub use_proxy: bool,
    /// Optional explicit WLCG Bearer / SciToken sent as `Authorization: Bearer <token>` strictly
    /// over HTTPS to the exact initial origin (plus any HTTPS [`Self::header_origins`]).
    pub bearer_token: Option<SecretString>,
    /// Whether to automatically discover a WLCG Bearer token via [`discover_bearer_token`] when
    /// [`Self::bearer_token`] is `None`. Defaults to `false`.
    pub bearer_discovery: bool,
    /// Optional extra CA certificate directory (e.g. `/etc/grid-security/certificates`).
    /// When `None`, checks `$X509_CERT_DIR` then `/etc/grid-security/certificates` if present.
    /// Embedded WebPKI + CERN + IGTF CAs are always included.
    pub ca_dir: Option<String>,
    /// Extra HTTP headers (e.g. `Authorization: Bearer ...`), scoped to the exact initial HTTPS
    /// origin (plus any [`Self::header_origins`]) and dropped automatically on untrusted redirects.
    pub headers: Vec<(String, String)>,
    /// Additional origins (`https://host[:port]` or `http://host[:port]`) allowed to receive
    /// custom [`Self::headers`] across redirects (empty by default: exact initial HTTPS origin only).
    pub header_origins: Vec<String>,
    /// Optional explicit `https://host:port` WebDAV door override for `root://` URLs.
    pub door_override: Option<String>,
    /// Retry backoff schedule for transient network/storage errors (`408`/`429`/`5xx` except
    /// `501`/`505`, and EOS `403` when presenting a proxy).
    pub retry_delays: Vec<Duration>,
    /// Maximum byte ranges requested in one `multipart/byteranges` GET (default `64`).
    pub max_ranges_per_request: usize,
    /// Maximum cumulative requested payload bytes in one `multipart/byteranges` batch (default `128 MiB`).
    pub max_batch_bytes: u64,
    /// Maximum concurrent HTTP range requests (default `6`).
    pub max_concurrency: usize,
    /// Gap threshold (bytes) when joining adjacent ranges in single-range fallback (default `64 KiB`).
    pub join_gap: u64,
    /// Maximum memory budget (bytes) for [`RemoteFile`]'s bounded LRU block cache (`0` disables
    /// caching, which is the default).
    pub block_cache_bytes: usize,
    /// Aligned block size (bytes) used to fill the bounded LRU block cache when enabled
    /// (default `64 KiB`).
    pub read_ahead_bytes: usize,
    /// TCP connect timeout (default `15s`).
    pub connect_timeout: Duration,
    /// Socket read/write timeout (default `120s`).
    pub read_timeout: Duration,
    /// Optional overall wall-clock deadline for a single remote operation (`open`, `head`,
    /// `request_text`, `read_at`, or `read_ranges`), bounding retries and backoff waits.
    pub operation_timeout: Option<Duration>,
    /// Optional observer callback invoked on HTTP responses, failures, and multipart fallbacks.
    pub observer: Option<RemoteObserver>,
}

impl std::fmt::Debug for RemoteOptions {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RemoteOptions")
            .field("proxy", &self.proxy)
            .field("use_proxy", &self.use_proxy)
            .field("bearer_token", &self.bearer_token)
            .field("bearer_discovery", &self.bearer_discovery)
            .field("ca_dir", &self.ca_dir)
            .field("headers", &self.headers.len())
            .field("header_origins", &self.header_origins)
            .field("door_override", &self.door_override)
            .field("retry_delays", &self.retry_delays)
            .field("max_ranges_per_request", &self.max_ranges_per_request)
            .field("max_batch_bytes", &self.max_batch_bytes)
            .field("max_concurrency", &self.max_concurrency)
            .field("join_gap", &self.join_gap)
            .field("block_cache_bytes", &self.block_cache_bytes)
            .field("read_ahead_bytes", &self.read_ahead_bytes)
            .field("connect_timeout", &self.connect_timeout)
            .field("read_timeout", &self.read_timeout)
            .field("operation_timeout", &self.operation_timeout)
            .field("observer", &self.observer.as_ref().map(|_| "<observer>"))
            .finish()
    }
}

impl Default for RemoteOptions {
    fn default() -> Self {
        Self {
            proxy: None,
            use_proxy: true,
            bearer_token: None,
            bearer_discovery: false,
            ca_dir: None,
            headers: Vec::new(),
            header_origins: Vec::new(),
            door_override: None,
            retry_delays: vec![
                Duration::from_secs(1),
                Duration::from_secs(2),
                Duration::from_secs(4),
                Duration::from_secs(8),
            ],
            max_ranges_per_request: DEFAULT_MAX_RANGES,
            max_batch_bytes: DEFAULT_MAX_BATCH_BYTES,
            max_concurrency: DEFAULT_CONCURRENCY,
            join_gap: DEFAULT_JOIN_GAP,
            block_cache_bytes: 0,
            read_ahead_bytes: DEFAULT_READ_AHEAD_BYTES,
            connect_timeout: grid_trust::DEFAULT_CONNECT_TIMEOUT,
            read_timeout: grid_trust::DEFAULT_IO_TIMEOUT,
            operation_timeout: None,
            observer: None,
        }
    }
}

impl RemoteOptions {
    /// Construct default options (auto-discovers local VOMS proxy and CA roots).
    pub fn new() -> Self {
        Self::default()
    }

    /// Select an explicit [`Credential`] (`None`, `Proxy(PathBuf)`, or `Bearer(SecretString)`).
    pub fn with_credential(mut self, credential: Credential) -> Self {
        match credential {
            Credential::None => {
                self.proxy = None;
                self.use_proxy = false;
                self.bearer_token = None;
                self.bearer_discovery = false;
            }
            Credential::Proxy(path) => {
                self.proxy = Some(path.to_string_lossy().into_owned());
                self.use_proxy = true;
                self.bearer_token = None;
                self.bearer_discovery = false;
            }
            Credential::Bearer(secret) => {
                self.proxy = None;
                self.use_proxy = false;
                self.bearer_token = Some(secret);
                self.bearer_discovery = false;
            }
        }
        self
    }

    /// Use an explicit RFC 3820 proxy file path instead of auto-discovery.
    pub fn with_proxy(mut self, path: impl Into<String>) -> Self {
        self.proxy = Some(path.into());
        self.use_proxy = true;
        self
    }

    /// Disable X.509 client-certificate presentation even if a local proxy exists.
    pub fn without_proxy(mut self) -> Self {
        self.use_proxy = false;
        self
    }

    /// Use an explicit WLCG Bearer / SciToken sent as `Authorization: Bearer <token>` strictly
    /// over HTTPS to the exact initial origin (plus any HTTPS [`Self::header_origins`]).
    pub fn with_bearer_token(mut self, token: impl Into<String>) -> Self {
        self.bearer_token = Some(SecretString::new(token));
        self.bearer_discovery = false;
        self
    }

    /// Enable automatic WLCG Bearer Token Discovery (`$BEARER_TOKEN`, `$BEARER_TOKEN_FILE`,
    /// `$XDG_RUNTIME_DIR/bt_u<uid>`, `/tmp/bt_u<uid>`) when constructing [`RemoteClient`].
    pub fn with_bearer_discovery(mut self) -> Self {
        self.bearer_discovery = true;
        self
    }

    /// Add an extra directory of PEM / OpenSSL-hash CA trust anchors.
    pub fn with_ca_dir(mut self, dir: impl Into<String>) -> Self {
        self.ca_dir = Some(dir.into());
        self
    }

    /// Append a custom HTTP header (e.g. a WLCG SciToken `Authorization: Bearer ...`).
    pub fn with_header(mut self, name: impl Into<String>, value: impl Into<String>) -> Self {
        self.headers.push((name.into(), value.into()));
        self
    }

    /// Replace custom HTTP headers.
    pub fn with_headers(mut self, headers: Vec<(String, String)>) -> Self {
        self.headers = headers;
        self
    }

    /// Allow custom headers to be forwarded to additional origins (`https://host[:port]`) across
    /// redirects in addition to the exact initial HTTPS origin.
    pub fn with_header_origins(mut self, origins: Vec<String>) -> Self {
        self.header_origins = origins;
        self
    }

    /// Override the HTTPS/WebDAV door origin (`https://host:port`) used for `root://` URLs.
    pub fn with_door_override(mut self, door: impl Into<String>) -> Self {
        self.door_override = Some(door.into());
        self
    }

    /// Set the retry backoff schedule (pass empty `Vec` to disable retries).
    pub fn with_retry_delays(mut self, delays: Vec<Duration>) -> Self {
        self.retry_delays = delays;
        self
    }

    /// Set maximum ranges per `multipart/byteranges` GET (clamped to `>= 1`).
    pub fn with_max_ranges_per_request(mut self, max: usize) -> Self {
        self.max_ranges_per_request = max.max(1);
        self
    }

    /// Set maximum cumulative requested payload bytes per `multipart/byteranges` batch (clamped to `>= 1`).
    pub fn with_max_batch_bytes(mut self, max_bytes: u64) -> Self {
        self.max_batch_bytes = max_bytes.max(1);
        self
    }

    /// Set maximum concurrent HTTP range requests (clamped to `1..=32`).
    pub fn with_max_concurrency(mut self, max: usize) -> Self {
        self.max_concurrency = max.clamp(1, 32);
        self
    }

    /// Set the byte gap threshold for single-range coalescing fallback.
    pub fn with_join_gap(mut self, gap: u64) -> Self {
        self.join_gap = gap;
        self
    }

    /// Enable a bounded in-memory LRU block cache of at most `max_bytes` bytes on [`RemoteFile`]
    /// (`0` disables caching).
    pub fn with_block_cache_bytes(mut self, max_bytes: usize) -> Self {
        self.block_cache_bytes = max_bytes;
        self
    }

    /// Set the aligned block size (bytes) used to fill the bounded LRU block cache when enabled
    /// (default `64 KiB`, clamped to `1..=16 MiB`).
    pub fn with_read_ahead_bytes(mut self, block_bytes: usize) -> Self {
        self.read_ahead_bytes = block_bytes.clamp(1, MAX_READ_AHEAD_BYTES);
        self
    }

    /// Set connect and read/write socket timeouts.
    pub fn with_timeouts(mut self, connect: Duration, read: Duration) -> Self {
        self.connect_timeout = connect;
        self.read_timeout = read;
        self
    }

    /// Cap overall wall-clock duration spent across retries for a single remote operation.
    pub fn with_operation_timeout(mut self, timeout: Duration) -> Self {
        self.operation_timeout = Some(timeout);
        self
    }

    /// Register an observer callback receiving [`RemoteEvent`] notifications for every HTTP
    /// response, failed attempt, and multipart fallback.
    pub fn with_observer(mut self, observer: RemoteObserver) -> Self {
        self.observer = Some(observer);
        self
    }
}

fn build_agent(
    roots: rustls::RootCertStore,
    proxy: Option<grid_trust::Loaded>,
    connect_timeout: Duration,
    read_timeout: Duration,
    max_concurrency: usize,
) -> Result<ureq::Agent> {
    let config = Arc::new(grid_trust::client_config(roots, proxy).map_err(Error::Remote)?);
    let per_host = max_concurrency.max(4);
    let max_idle = per_host.saturating_mul(8).max(100);
    Ok(ureq::AgentBuilder::new()
        .tls_connector(grid_trust::tls_connector(config, read_timeout))
        .max_idle_connections(max_idle)
        .max_idle_connections_per_host(per_host)
        .redirects(0)
        .timeout_connect(connect_timeout)
        .timeout_read(read_timeout)
        .timeout_write(read_timeout)
        .build())
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct ProxyStamp {
    path: String,
    modified: Option<SystemTime>,
    len: u64,
    #[cfg(unix)]
    ino: u64,
}

fn proxy_stamp(path: &str) -> Option<ProxyStamp> {
    let meta = std::fs::metadata(path).ok()?;
    #[cfg(unix)]
    let ino = {
        use std::os::unix::fs::MetadataExt;
        meta.ino()
    };
    Some(ProxyStamp {
        path: path.to_owned(),
        modified: meta.modified().ok(),
        len: meta.len(),
        #[cfg(unix)]
        ino,
    })
}

struct ProxyState {
    agent: Option<ureq::Agent>,
    status: voms_proxy::Status,
    stamp: Option<ProxyStamp>,
}

struct RemoteClientInner {
    roots: rustls::RootCertStore,
    plain_agent: ureq::Agent,
    proxy_state: Mutex<ProxyState>,
    initial_proxy_status: voms_proxy::Status,
    explicit_proxy: bool,
    bearer_token: Option<SecretString>,
    header_origins: Vec<Origin>,
    options: RemoteOptions,
}

struct ProbeInfo {
    hop: Hop,
    trust: HopTrust,
    len: u64,
    adler32: Option<String>,
    etag: Option<String>,
    last_modified: Option<String>,
}

/// Reusable HTTPS/WebDAV client with shared connection pool, TLS trust anchors, and optional
/// RFC 3820 VOMS proxy authentication.
#[derive(Clone)]
pub struct RemoteClient {
    inner: Arc<RemoteClientInner>,
}

impl RemoteClient {
    /// Construct a client with the given [`RemoteOptions`].
    pub fn new(options: RemoteOptions) -> Result<Self> {
        validate_headers(&options.headers)?;
        let header_origins = options
            .header_origins
            .iter()
            .map(|raw| Origin::parse(raw))
            .collect::<Result<Vec<_>>>()?;

        let bearer_token = if let Some(ref secret) = options.bearer_token {
            Some(normalize_and_validate_bearer_token(
                secret.expose(),
                "RemoteOptions::bearer_token",
            )?)
        } else if options.bearer_discovery {
            discover_bearer_token()?
        } else {
            None
        };

        let explicit_proxy = options.proxy.is_some();
        let creds = voms_proxy::Credentials::chosen(options.proxy.clone(), options.ca_dir.clone());
        let (roots, _) = grid_trust::roots(creds.authorities.as_deref());

        let (proxy_status, loaded, stamp) = if options.use_proxy {
            let stamp = creds.proxy.as_deref().and_then(proxy_stamp);
            let (st, loaded) = voms_proxy::examine(&creds, voms_proxy::now());
            (st, loaded, stamp)
        } else {
            let st = voms_proxy::Status {
                state: "none",
                message: "Grid proxy authentication disabled".into(),
                ..Default::default()
            };
            (st, None, None)
        };

        if explicit_proxy && loaded.is_none() {
            return Err(Error::Remote(format!(
                "explicit grid proxy is not usable: {}",
                proxy_status.message
            )));
        }

        let proxied_agent = match loaded {
            Some(cert) => Some(build_agent(
                roots.clone(),
                Some(cert),
                options.connect_timeout,
                options.read_timeout,
                options.max_concurrency,
            )?),
            None => None,
        };
        let plain_agent = build_agent(
            roots.clone(),
            None,
            options.connect_timeout,
            options.read_timeout,
            options.max_concurrency,
        )?;
        let initial_proxy_status = proxy_status.clone();

        Ok(Self {
            inner: Arc::new(RemoteClientInner {
                roots,
                plain_agent,
                proxy_state: Mutex::new(ProxyState {
                    agent: proxied_agent,
                    status: proxy_status,
                    stamp,
                }),
                initial_proxy_status,
                explicit_proxy,
                bearer_token,
                header_origins,
                options,
            }),
        })
    }

    /// Construct a client with default options (auto-discovering `$X509_USER_PROXY` /
    /// `/tmp/x509up_u<euid>` and `$X509_CERT_DIR`).
    pub fn default_client() -> Result<Self> {
        Self::new(RemoteOptions::default())
    }

    /// Diagnostic status of the discovered or configured VOMS proxy at client construction time.
    pub fn proxy_status(&self) -> &voms_proxy::Status {
        &self.inner.initial_proxy_status
    }

    /// Latest diagnostic status of the VOMS proxy, reloading if the proxy file changed on disk.
    pub fn current_proxy_status(&self) -> voms_proxy::Status {
        let _ = self.current_proxy_agent();
        self.inner
            .proxy_state
            .lock()
            .expect("proxy_state mutex")
            .status
            .clone()
    }

    /// Returns `true` if a valid RFC 3820 grid proxy is loaded and ready for WLCG doors.
    pub fn has_proxy(&self) -> bool {
        self.current_proxy_agent().is_some()
    }

    /// Returns `true` if a WLCG Bearer token is configured or discovered on this client.
    pub fn has_bearer_token(&self) -> bool {
        self.inner.bearer_token.is_some()
    }

    fn current_proxy_agent(&self) -> Option<ureq::Agent> {
        if !self.inner.options.use_proxy {
            return None;
        }
        let mut guard = self.inner.proxy_state.lock().expect("proxy_state mutex");
        let candidate_path = if let Some(ref p) = self.inner.options.proxy {
            Some(p.clone())
        } else if let Some(ref stamp) = guard.stamp {
            Some(stamp.path.clone())
        } else {
            voms_proxy::Credentials::chosen(None, self.inner.options.ca_dir.clone()).proxy
        };
        let new_stamp = candidate_path.as_deref().and_then(proxy_stamp);
        if new_stamp == guard.stamp {
            return guard.agent.clone();
        }
        let creds = voms_proxy::Credentials::chosen(
            self.inner.options.proxy.clone(),
            self.inner.options.ca_dir.clone(),
        );
        let (status, loaded) = voms_proxy::examine(&creds, voms_proxy::now());
        let rebuilt = loaded.and_then(|cert| {
            build_agent(
                self.inner.roots.clone(),
                Some(cert),
                self.inner.options.connect_timeout,
                self.inner.options.read_timeout,
                self.inner.options.max_concurrency,
            )
            .ok()
        });
        guard.status = status;
        guard.agent = rebuilt;
        guard.stamp = creds.proxy.as_deref().and_then(proxy_stamp);
        guard.agent.clone()
    }

    fn operation_deadline(&self) -> Option<Instant> {
        self.inner
            .options
            .operation_timeout
            .map(|budget| Instant::now() + budget)
    }

    fn open_single_replica(
        &self,
        url: &str,
        deadline: Option<Instant>,
    ) -> Result<(ResolvedUrl, Hop, TrustScope, ProbeInfo)> {
        let resolved = resolve_url(url, self.inner.options.door_override.as_deref())?;
        let door_hop = Hop::parse_http(&resolved.url)?;
        let use_proxy = self.should_use_proxy(&resolved);
        let scope =
            TrustScope::from_resolved(&resolved, use_proxy, self.inner.header_origins.clone());
        let probe = self.probe_length(&resolved, &door_hop, &scope, deadline)?;
        Ok((resolved, door_hop, scope, probe))
    }

    /// Open a remote ROOT file at `url`, probing its byte length via `HEAD` (with `Range: bytes=0-0`
    /// fallback if the server omits `Content-Length` or rejects `HEAD` with `400`/`403`/`405`/`501`).
    pub fn open(&self, url: &str) -> Result<RemoteFile> {
        let deadline = self.operation_deadline();
        let (resolved, door_hop, scope, probe) = self.open_single_replica(url, deadline)?;
        Ok(RemoteFile::from_parts(
            self.clone(),
            vec![url.to_owned()],
            0,
            resolved,
            door_hop,
            probe,
            scope,
        ))
    }

    /// Open a remote ROOT file from an ordered slice of replica URLs for the same file.
    ///
    /// Probes replicas in order and opens the first reachable replica, recording its byte length
    /// and (when reported) Adler-32 checksum as identity invariants. If a subsequent read fails
    /// with a transport or server error (never [`Error::SourceChanged`]), reads transparently fail
    /// over to the next replica after verifying that its length and (when both replicas report
    /// one) Adler-32 checksum match.
    pub fn open_replicas(&self, urls: &[&str]) -> Result<RemoteFile> {
        if urls.is_empty() {
            return Err(Error::Remote(
                "open_replicas requires at least one replica URL".into(),
            ));
        }
        let deadline = self.operation_deadline();
        let replica_urls: Vec<String> = urls.iter().map(|&u| u.to_owned()).collect();
        let mut last_err: Option<Error> = None;
        for (idx, &url) in urls.iter().enumerate() {
            if deadline.is_some_and(|dl| Instant::now() >= dl) {
                return Err(
                    last_err.unwrap_or_else(|| Error::Remote("open_replicas timed out".into()))
                );
            }
            match self.open_single_replica(url, deadline) {
                Ok((resolved, door_hop, scope, probe)) => {
                    return Ok(RemoteFile::from_parts(
                        self.clone(),
                        replica_urls,
                        idx,
                        resolved,
                        door_hop,
                        probe,
                        scope,
                    ));
                }
                Err(err) => {
                    last_err = Some(err);
                }
            }
        }
        Err(last_err.expect("urls is non-empty"))
    }

    /// Open a remote ROOT file whose exact `len` in bytes is already known, avoiding an initial
    /// `HEAD` round-trip.
    pub fn open_with_len(&self, url: &str, len: u64) -> Result<RemoteFile> {
        let resolved = resolve_url(url, self.inner.options.door_override.as_deref())?;
        let door_hop = Hop::parse_http(&resolved.url)?;
        let use_proxy = self.should_use_proxy(&resolved);
        let scope =
            TrustScope::from_resolved(&resolved, use_proxy, self.inner.header_origins.clone());
        let door_trust = scope.initial_trust();
        let probe = ProbeInfo {
            hop: door_hop.clone(),
            trust: door_trust,
            len,
            adler32: None,
            etag: None,
            last_modified: None,
        };
        Ok(RemoteFile::from_parts(
            self.clone(),
            vec![url.to_owned()],
            0,
            resolved,
            door_hop,
            probe,
            scope,
        ))
    }

    /// Issue a standalone `HEAD` metadata probe with `Want-Digest: adler32`, respecting
    /// `TrustScope`, redirects, `retry_delays`, and any registered observer.
    ///
    /// Unlike [`RemoteClient::open`], this never falls back to a `GET Range: bytes=0-0` request,
    /// so metadata checks pay strictly one `HEAD` round trip.
    pub fn head(&self, url: &str) -> Result<HeadInfo> {
        let deadline = self.operation_deadline();
        let resolved = resolve_url(url, self.inner.options.door_override.as_deref())?;
        let door_hop = Hop::parse_http(&resolved.url)?;
        let use_proxy = self.should_use_proxy(&resolved);
        let scope =
            TrustScope::from_resolved(&resolved, use_proxy, self.inner.header_origins.clone());
        self.head_inner(&resolved, &door_hop, &scope, false, deadline)
            .map(|(info, _, _)| info)
            .map_err(|fail| self.format_ureq_error(&resolved.original, &fail.err, fail.used_proxy))
    }

    /// Execute an HTTP or WebDAV text request (such as `PROPFIND`) using this client's TLS roots,
    /// grid proxy, connection pool, `TrustScope` redirect isolation, and observer.
    ///
    /// Follows `301`/`302`/`303`/`307`/`308` redirects under `TrustScope` (enforcing
    /// `PlainHttpRedirect`, monotonic credential isolation, and rejecting non-HTTP schemes),
    /// retries transient errors for idempotent methods (`GET`, `HEAD`, `OPTIONS`, `PROPFIND`), and
    /// caps the response body at 64 MiB. Returns `(final_url, status, response_text)`.
    pub fn request_text(
        &self,
        method: &str,
        url: &str,
        headers: &[(&str, &str)],
        body: Option<&str>,
    ) -> Result<(String, u16, String)> {
        validate_http_method(method)?;
        for &(k, v) in headers {
            validate_header(k, v)?;
        }
        let deadline = self.operation_deadline();
        let resolved = resolve_url(url, self.inner.options.door_override.as_deref())?;
        let door_hop = Hop::parse_http(&resolved.url)?;
        let use_proxy = self.should_use_proxy(&resolved);
        let scope =
            TrustScope::from_resolved(&resolved, use_proxy, self.inner.header_origins.clone());
        let start_trust = scope.initial_trust();
        let method_label = static_http_method(method);
        let delays = if is_idempotent_method(method) {
            self.inner.options.retry_delays.as_slice()
        } else {
            &[]
        };
        let res = retry_remote(
            delays,
            deadline,
            |fail: &HopFailure| retry_after_from_ureq(&fail.err),
            |fail: &HopFailure| is_retryable_ureq(&fail.err, fail.used_proxy),
            || {
                let attempt = follow_redirects(
                    &door_hop,
                    start_trust,
                    &scope,
                    |hop, hop_trust, switched_to_get| {
                        let (agent, used_proxy) = self.agent_for_hop(hop_trust);
                        let active_method = if switched_to_get { "GET" } else { method };
                        let active_label = if switched_to_get { "GET" } else { method_label };
                        let active_body = if switched_to_get { None } else { body };
                        let mut req = self.apply_headers(
                            agent.request_url(active_method, &hop.0),
                            hop_trust,
                            switched_to_get,
                        );
                        for &(k, v) in headers {
                            if should_send_request_header(k, hop_trust.headers, switched_to_get) {
                                req = req.set(k, v);
                            }
                        }
                        let call_res =
                            self.call_hop(hop, active_label, 0, 0, || match active_body {
                                Some(payload) => req.send_string(payload),
                                None => req.call(),
                            });
                        (used_proxy, call_res)
                    },
                );
                match attempt {
                    Ok(ok) => Ok(ok),
                    Err(fail) => {
                        self.emit_ureq_failure(
                            &fail.hop,
                            &resolved.original,
                            &fail.err,
                            fail.used_proxy,
                        );
                        Err(fail)
                    }
                }
            },
        );
        let (final_hop, _, resp) = match res {
            Ok(triple) => triple,
            Err(fail) => {
                return Err(self.format_ureq_error(&resolved.original, &fail.err, fail.used_proxy));
            }
        };
        let status = resp.status();
        let mut buf = Vec::new();
        let read_res = resp
            .into_reader()
            .take(MAX_TEXT_RESPONSE_BYTES + 1)
            .read_to_end(&mut buf);
        if let Err(io_err) = read_res {
            let kind = classify_io_error(&io_err);
            let msg = format!(
                "{}: failed reading {method} response body ({io_err})",
                resolved.original
            );
            self.emit(RemoteEvent::Failure {
                url: final_hop.sanitized(),
                kind,
                retryable: false,
                message: msg.clone(),
            });
            return Err(Error::Remote(msg));
        }
        if buf.len() as u64 > MAX_TEXT_RESPONSE_BYTES {
            let msg = format!(
                "{}: {method} response body exceeded {} MiB limit",
                resolved.original,
                MAX_TEXT_RESPONSE_BYTES / (1024 * 1024)
            );
            self.emit(RemoteEvent::Failure {
                url: final_hop.sanitized(),
                kind: RemoteFailure::Transport,
                retryable: false,
                message: msg.clone(),
            });
            return Err(Error::Remote(msg));
        }
        let text = String::from_utf8(buf)
            .unwrap_or_else(|e| String::from_utf8_lossy(e.as_bytes()).into_owned());
        Ok((final_hop.as_str().to_owned(), status, text))
    }

    fn emit(&self, event: RemoteEvent) {
        if let Some(ref obs) = self.inner.options.observer {
            obs(&event);
        }
    }

    #[allow(clippy::result_large_err)]
    fn call_hop(
        &self,
        hop: &Hop,
        method: &'static str,
        range_count: usize,
        requested_bytes: u64,
        call: impl FnOnce() -> std::result::Result<ureq::Response, ureq::Error>,
    ) -> std::result::Result<ureq::Response, ureq::Error> {
        let t0 = Instant::now();
        let res = call();
        let elapsed = t0.elapsed();
        match &res {
            Ok(resp) => {
                self.emit(RemoteEvent::Response {
                    url: hop.sanitized(),
                    method,
                    range_count,
                    requested_bytes,
                    status: resp.status(),
                    elapsed,
                });
            }
            Err(ureq::Error::Status(code, _)) => {
                self.emit(RemoteEvent::Response {
                    url: hop.sanitized(),
                    method,
                    range_count,
                    requested_bytes,
                    status: *code,
                    elapsed,
                });
            }
            Err(ureq::Error::Transport(_)) => {}
        }
        res
    }

    fn emit_ureq_failure(
        &self,
        failed_hop: &Hop,
        shown: &str,
        err: &ureq::Error,
        used_proxy: bool,
    ) -> (RemoteFailure, bool, Error) {
        let kind = classify_ureq_error(err, used_proxy);
        let retryable = is_retryable_ureq(err, used_proxy);
        let mapped = self.format_ureq_error(shown, err, used_proxy);
        self.emit(RemoteEvent::Failure {
            url: failed_hop.sanitized(),
            kind: kind.clone(),
            retryable,
            message: mapped.to_string(),
        });
        (kind, retryable, mapped)
    }

    fn should_use_proxy(&self, resolved: &ResolvedUrl) -> bool {
        if resolved.scheme == RemoteScheme::Http || !self.has_proxy() {
            return false;
        }
        resolved.is_wlcg_door || self.inner.explicit_proxy
    }

    fn agent_for_hop(&self, hop_trust: HopTrust) -> (ureq::Agent, bool) {
        if hop_trust.proxy {
            if let Some(proxied) = self.current_proxy_agent() {
                return (proxied, true);
            }
        }
        (self.inner.plain_agent.clone(), false)
    }

    fn apply_headers(
        &self,
        mut req: ureq::Request,
        hop_trust: HopTrust,
        switched_to_get: bool,
    ) -> ureq::Request {
        if hop_trust.bearer {
            if let Some(ref tok) = self.inner.bearer_token {
                let mut auth = String::with_capacity(7 + tok.len());
                auth.push_str("Bearer ");
                auth.push_str(tok.expose());
                req = req.set("Authorization", &auth);
                let mut auth_bytes = auth.into_bytes();
                voms_proxy::wipe(&mut auth_bytes);
            }
        }
        if hop_trust.headers {
            for (k, v) in &self.inner.options.headers {
                if !(switched_to_get && is_body_header(k)) {
                    req = req.set(k, v);
                }
            }
        }
        req
    }

    #[allow(clippy::result_large_err)]
    fn head_inner(
        &self,
        resolved: &ResolvedUrl,
        door_hop: &Hop,
        scope: &TrustScope,
        suppress_fallback_failures: bool,
        deadline: Option<Instant>,
    ) -> std::result::Result<(HeadInfo, Hop, HopTrust), HopFailure> {
        let start_trust = scope.initial_trust();
        let (final_hop, final_trust, resp) = retry_remote(
            &self.inner.options.retry_delays,
            deadline,
            |fail: &HopFailure| retry_after_from_ureq(&fail.err),
            |fail: &HopFailure| is_retryable_ureq(&fail.err, fail.used_proxy),
            || {
                let attempt = follow_redirects(
                    door_hop,
                    start_trust,
                    scope,
                    |hop, hop_trust, switched_to_get| {
                        let (agent, used_proxy) = self.agent_for_hop(hop_trust);
                        let req = self.apply_headers(
                            agent.request_url("HEAD", &hop.0),
                            hop_trust,
                            switched_to_get,
                        );
                        let call_res = self.call_hop(hop, "HEAD", 0, 0, || {
                            req.set("Want-Digest", "adler32").call()
                        });
                        (used_proxy, call_res)
                    },
                );
                match attempt {
                    Ok(ok) => Ok(ok),
                    Err(fail) => {
                        if !(suppress_fallback_failures
                            && matches!(fail.err, ureq::Error::Status(400 | 403 | 405 | 501, _)))
                        {
                            self.emit_ureq_failure(
                                &fail.hop,
                                &resolved.original,
                                &fail.err,
                                fail.used_proxy,
                            );
                        }
                        Err(fail)
                    }
                }
            },
        )?;
        let len = if (200..300).contains(&resp.status()) {
            resp.header("Content-Length")
                .and_then(|s| s.trim().parse::<u64>().ok())
        } else {
            None
        };
        let adler32 = resp
            .all("Digest")
            .into_iter()
            .find_map(parse_adler32_digest);
        let etag = resp.header("ETag").and_then(parse_validator_header);
        let last_modified = resp
            .header("Last-Modified")
            .and_then(parse_validator_header);
        drain_keepalive(&mut resp.into_reader());
        let info = HeadInfo {
            final_url: final_hop.as_str().to_owned(),
            len,
            adler32,
            etag,
            last_modified,
        };
        Ok((info, final_hop, final_trust))
    }

    fn probe_length(
        &self,
        resolved: &ResolvedUrl,
        door_hop: &Hop,
        scope: &TrustScope,
        deadline: Option<Instant>,
    ) -> Result<ProbeInfo> {
        match self.head_inner(resolved, door_hop, scope, true, deadline) {
            Ok((
                HeadInfo {
                    len: Some(len),
                    adler32,
                    etag,
                    last_modified,
                    ..
                },
                final_hop,
                final_trust,
            )) => Ok(ProbeInfo {
                hop: final_hop,
                trust: final_trust,
                len,
                adler32,
                etag,
                last_modified,
            }),
            Ok((
                HeadInfo {
                    adler32,
                    etag,
                    last_modified,
                    ..
                },
                _,
                _,
            )) => {
                // HEAD succeeded without Content-Length; probe via GET Range: bytes=0-0.
                let mut probe =
                    self.probe_length_via_range(resolved, door_hop, scope, true, deadline)?;
                if probe.adler32.is_none() {
                    probe.adler32 = adler32;
                }
                if probe.etag.is_none() {
                    probe.etag = etag;
                }
                if probe.last_modified.is_none() {
                    probe.last_modified = last_modified;
                }
                Ok(probe)
            }
            Err(fail) if matches!(fail.err, ureq::Error::Status(400 | 403 | 405 | 501, _)) => {
                let already_retried_403 =
                    matches!(fail.err, ureq::Error::Status(403, _)) && fail.used_proxy;
                self.probe_length_via_range(
                    resolved,
                    door_hop,
                    scope,
                    !already_retried_403,
                    deadline,
                )
            }
            Err(fail) => {
                Err(self.format_ureq_error(&resolved.original, &fail.err, fail.used_proxy))
            }
        }
    }

    fn probe_length_via_range(
        &self,
        resolved: &ResolvedUrl,
        door_hop: &Hop,
        scope: &TrustScope,
        allow_403_retry: bool,
        deadline: Option<Instant>,
    ) -> Result<ProbeInfo> {
        let start_trust = scope.initial_trust();
        let res = retry_remote(
            &self.inner.options.retry_delays,
            deadline,
            |fail: &HopFailure| retry_after_from_ureq(&fail.err),
            |fail: &HopFailure| is_retryable_ureq(&fail.err, fail.used_proxy && allow_403_retry),
            || {
                let attempt = follow_redirects(
                    door_hop,
                    start_trust,
                    scope,
                    |hop, hop_trust, switched_to_get| {
                        let (agent, used_proxy) = self.agent_for_hop(hop_trust);
                        let req = self.apply_headers(
                            agent.request_url("GET", &hop.0),
                            hop_trust,
                            switched_to_get,
                        );
                        let call_res = self.call_hop(hop, "GET", 1, 1, || {
                            req.set("Range", "bytes=0-0")
                                .set("Want-Digest", "adler32")
                                .call()
                        });
                        (used_proxy, call_res)
                    },
                );
                match attempt {
                    Ok(ok) => Ok(ok),
                    Err(fail) => {
                        let empty_file_416 = matches!(
                            &fail.err,
                            ureq::Error::Status(416, resp)
                                if matches!(
                                    resp.header("Content-Range").and_then(parse_content_range),
                                    Some(ContentRange::Unsatisfied { total: Some(0) })
                                )
                        );
                        if !empty_file_416 {
                            self.emit_ureq_failure(
                                &fail.hop,
                                &resolved.original,
                                &fail.err,
                                fail.used_proxy,
                            );
                        }
                        Err(fail)
                    }
                }
            },
        );
        match res {
            Ok((final_hop, final_trust, resp)) => {
                let status = resp.status();
                let adler32 = resp
                    .all("Digest")
                    .into_iter()
                    .find_map(parse_adler32_digest);
                let etag = resp.header("ETag").and_then(parse_validator_header);
                let last_modified = resp
                    .header("Last-Modified")
                    .and_then(parse_validator_header);
                if status == 206 {
                    if let Some(ContentRange::Span {
                        total: Some(total), ..
                    }) = resp.header("Content-Range").and_then(parse_content_range)
                    {
                        drain_keepalive(&mut resp.into_reader());
                        return Ok(ProbeInfo {
                            hop: final_hop,
                            trust: final_trust,
                            len: total,
                            adler32,
                            etag,
                            last_modified,
                        });
                    }
                }
                if status == 200 {
                    if let Some(len) = resp
                        .header("Content-Length")
                        .and_then(|s| s.trim().parse::<u64>().ok())
                    {
                        return Ok(ProbeInfo {
                            hop: final_hop,
                            trust: final_trust,
                            len,
                            adler32,
                            etag,
                            last_modified,
                        });
                    }
                }
                let msg = format!(
                    "{}: server did not report file size in Content-Length or Content-Range (HTTP {status})",
                    resolved.original
                );
                self.emit(RemoteEvent::Failure {
                    url: final_hop.sanitized(),
                    kind: RemoteFailure::UnexpectedStatus(status),
                    retryable: false,
                    message: msg.clone(),
                });
                Err(Error::Remote(msg))
            }
            Err(HopFailure {
                err: ureq::Error::Status(416, resp),
                used_proxy,
                ..
            }) => {
                if let Some(ContentRange::Unsatisfied { total: Some(0) }) =
                    resp.header("Content-Range").and_then(parse_content_range)
                {
                    let adler32 = resp
                        .all("Digest")
                        .into_iter()
                        .find_map(parse_adler32_digest);
                    let etag = resp.header("ETag").and_then(parse_validator_header);
                    let last_modified = resp
                        .header("Last-Modified")
                        .and_then(parse_validator_header);
                    return Ok(ProbeInfo {
                        hop: door_hop.clone(),
                        trust: start_trust,
                        len: 0,
                        adler32,
                        etag,
                        last_modified,
                    });
                }
                Err(self.format_ureq_error(
                    &resolved.original,
                    &ureq::Error::Status(416, resp),
                    used_proxy,
                ))
            }
            Err(fail) => {
                Err(self.format_ureq_error(&resolved.original, &fail.err, fail.used_proxy))
            }
        }
    }

    fn format_ureq_error(&self, shown: &str, err: &ureq::Error, used_proxy: bool) -> Error {
        if let ureq::Error::Transport(t) = err {
            if let Some(plain) = downcast_plain_http(t) {
                return Error::Remote(format!("{shown}: {plain}"));
            }
            if let Some(bad_scheme) = downcast_disallowed_scheme(t) {
                return Error::Remote(format!("{shown}: {bad_scheme}"));
            }
            if let Some(bad_loc) = downcast_invalid_redirect_location(t) {
                return Error::Remote(format!("{shown}: {bad_loc}"));
            }
        }
        match err {
            ureq::Error::Status(404 | 410, _) => {
                Error::SourceChanged(format!("{shown}: remote file not found (HTTP 404/410)"))
            }
            ureq::Error::Status(412, _) => Error::SourceChanged(format!(
                "{shown}: remote file changed during reading (HTTP 412 Precondition Failed)"
            )),
            ureq::Error::Status(code @ (401 | 403), _) => {
                if !used_proxy {
                    if self.inner.bearer_token.is_some() {
                        return Error::Remote(format!(
                            "{shown}: access refused (HTTP {code}); bearer token was rejected or lacks authorization"
                        ));
                    }
                    let st = self
                        .inner
                        .proxy_state
                        .lock()
                        .expect("proxy_state mutex")
                        .status
                        .clone();
                    let hint = match st.state {
                        "none" => "no local grid proxy found (set $X509_USER_PROXY or run `voms-proxy-init`)",
                        "expired" => "local grid proxy is expired (renew with `voms-proxy-init`)",
                        _ => &st.message,
                    };
                    Error::Remote(format!("{shown}: access refused (HTTP {code}); {hint}"))
                } else if *code == 401 {
                    Error::Remote(format!(
                        "{shown}: storage rejected the grid proxy (HTTP 401); check or renew your proxy with `voms-proxy-init`"
                    ))
                } else {
                    Error::Remote(format!(
                        "{shown}: access refused (HTTP 403) — proxy lacks authorization or storage is busy"
                    ))
                }
            }
            ureq::Error::Status(code @ (301 | 302 | 303 | 307 | 308), resp) => {
                if resp.header("Location").is_some() {
                    Error::Remote(format!(
                        "{shown}: storage redirected more than {MAX_REDIRECTS} times (HTTP {code})"
                    ))
                } else {
                    Error::Remote(format!(
                        "{shown}: storage answered HTTP {code} {} without a Location header",
                        resp.status_text()
                    ))
                }
            }
            ureq::Error::Status(code, resp) => Error::Remote(format!(
                "{shown}: storage answered HTTP {code} {}",
                resp.status_text()
            )),
            ureq::Error::Transport(failure) => {
                if let Some(tls) = grid_trust::tls_error(failure) {
                    if let rustls::Error::AlertReceived(alert) = tls {
                        if grid_trust::refuses_certificate(*alert) {
                            let hint = if !used_proxy {
                                let st = self
                                    .inner
                                    .proxy_state
                                    .lock()
                                    .expect("proxy_state mutex")
                                    .status
                                    .clone();
                                match st.state {
                                    "none" => "; no local grid proxy found (set $X509_USER_PROXY or run `voms-proxy-init`)",
                                    "expired" => "; local grid proxy is expired (renew with `voms-proxy-init`)",
                                    _ => "; check your grid proxy with `hep-root proxy`",
                                }
                            } else {
                                "; storage rejected the client grid proxy (renew with `voms-proxy-init`)"
                            };
                            return Error::Remote(format!(
                                "{shown}: TLS client certificate rejected ({tls}){hint}"
                            ));
                        }
                    }
                    return Error::Remote(format!("{shown}: TLS error: {tls}"));
                }
                if grid_trust::timed_out(failure) {
                    return Error::Remote(format!("{shown}: connection or read timed out"));
                }
                Error::Remote(format!(
                    "{shown}: transport error ({})",
                    describe_transport(failure)
                ))
            }
        }
    }
}

/// Monotonic per-chain trust state latched across redirect hops and persisted alongside cached
/// redirect targets.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct HopTrust {
    proxy: bool,
    headers: bool,
    bearer: bool,
    require_https: bool,
}

/// Redirect trust boundary controlling when proxy certificates and custom headers may be sent.
#[derive(Debug, Clone)]
struct TrustScope {
    require_https: bool,
    allow_proxy: bool,
    initial_is_https: bool,
    initial_is_wlcg: bool,
    initial_host: String,
    initial_port: u16,
    extra_header_origins: Vec<Origin>,
}

impl TrustScope {
    fn from_resolved(
        resolved: &ResolvedUrl,
        allow_proxy: bool,
        extra_header_origins: Vec<Origin>,
    ) -> Self {
        let initial_is_https = resolved.scheme != RemoteScheme::Http;
        Self {
            require_https: initial_is_https,
            allow_proxy,
            initial_is_https,
            initial_is_wlcg: resolved.is_wlcg_door,
            initial_host: resolved.host.clone(),
            initial_port: resolved.port,
            extra_header_origins,
        }
    }

    fn initial_trust(&self) -> HopTrust {
        HopTrust {
            proxy: self.allow_proxy,
            headers: true,
            bearer: self.initial_is_https,
            require_https: self.require_https,
        }
    }

    /// Returns `true` if `hop` may receive the client's RFC 3820 grid proxy certificate.
    ///
    /// - Always requires HTTPS (`hop.is_https()`).
    /// - When the initial target was a WLCG/grid endpoint (`initial_is_wlcg`), permits the
    ///   initial origin, listed WLCG doors (`wlcg_doors::contains`), and same institutional site
    ///   (`wlcg_doors::same_site`, which excludes commercial clouds and multi-tenant user zones).
    /// - When the initial target was NOT a WLCG endpoint (explicit `with_proxy` on a private host),
    ///   restricts proxy presentation strictly to the exact initial origin `(host, port)`.
    fn allows_proxy(&self, hop: &Hop) -> bool {
        if !self.allow_proxy || !hop.is_https() {
            return false;
        }
        let host = hop.host();
        let port = hop.port();
        if host == self.initial_host && port == self.initial_port {
            return true;
        }
        if !self.initial_is_wlcg {
            return false;
        }
        let doors = &wlcg_doors::snapshot().doors;
        wlcg_doors::contains(doors, host, port)
            || wlcg_doors::same_site(doors, &self.initial_host, self.initial_port, host, port)
    }

    /// Returns `true` if `hop` may receive custom user headers.
    ///
    /// Scoped by default to the exact initial HTTPS origin `(scheme, host, port)` only; additional
    /// origins may be opted into via [`RemoteOptions::with_header_origins`].
    fn allows_headers(&self, hop: &Hop) -> bool {
        if hop.is_https()
            && self.initial_is_https
            && hop.host() == self.initial_host
            && hop.port() == self.initial_port
        {
            return true;
        }
        self.extra_header_origins.iter().any(|o| o.matches(hop))
    }
}

/// Error raised when an HTTPS/DAVS/ROOT door redirects to `http://` and the target answers plain
/// HTTP rather than TLS.
#[derive(Debug)]
struct PlainHttpRedirect(String);

impl std::fmt::Display for PlainHttpRedirect {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "storage door redirected to {} which answered plain HTTP instead of HTTPS",
            self.0
        )
    }
}

impl std::error::Error for PlainHttpRedirect {}

/// Error raised when a storage door redirects to a non-HTTP(S) scheme (such as `file://` or `ftp://`).
#[derive(Debug)]
struct DisallowedRedirectScheme(String);

impl std::fmt::Display for DisallowedRedirectScheme {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "storage door redirected to disallowed URI scheme '{}'",
            self.0
        )
    }
}

impl std::error::Error for DisallowedRedirectScheme {}

/// Error raised when a storage door returns a syntactically invalid or unsafe `Location` header.
#[derive(Debug)]
struct InvalidRedirectLocation(String);

impl std::fmt::Display for InvalidRedirectLocation {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "storage door returned invalid redirect: {}", self.0)
    }
}

impl std::error::Error for InvalidRedirectLocation {}

struct HopFailure {
    hop: Hop,
    used_proxy: bool,
    err: ureq::Error,
}

fn spoke_plain_http(failure: &ureq::Transport) -> bool {
    matches!(
        grid_trust::tls_error(failure),
        Some(rustls::Error::InvalidMessage(
            rustls::InvalidMessage::InvalidContentType
        ))
    )
}

fn downcast_plain_http(failure: &ureq::Transport) -> Option<&PlainHttpRedirect> {
    let source = std::error::Error::source(failure)?;
    source
        .downcast_ref::<std::io::Error>()
        .and_then(|io| io.get_ref())
        .and_then(|inner| inner.downcast_ref::<PlainHttpRedirect>())
}

fn downcast_disallowed_scheme(failure: &ureq::Transport) -> Option<&DisallowedRedirectScheme> {
    let source = std::error::Error::source(failure)?;
    source
        .downcast_ref::<std::io::Error>()
        .and_then(|io| io.get_ref())
        .and_then(|inner| inner.downcast_ref::<DisallowedRedirectScheme>())
}

fn downcast_invalid_redirect_location(
    failure: &ureq::Transport,
) -> Option<&InvalidRedirectLocation> {
    let source = std::error::Error::source(failure)?;
    source
        .downcast_ref::<std::io::Error>()
        .and_then(|io| io.get_ref())
        .and_then(|inner| inner.downcast_ref::<InvalidRedirectLocation>())
}

fn drain_keepalive(reader: &mut impl Read) {
    let _ = std::io::copy(
        &mut reader.take(KEEPALIVE_DRAIN_BYTES),
        &mut std::io::sink(),
    );
}

fn static_http_method(method: &str) -> &'static str {
    if method.eq_ignore_ascii_case("GET") {
        "GET"
    } else if method.eq_ignore_ascii_case("HEAD") {
        "HEAD"
    } else if method.eq_ignore_ascii_case("PROPFIND") {
        "PROPFIND"
    } else if method.eq_ignore_ascii_case("OPTIONS") {
        "OPTIONS"
    } else if method.eq_ignore_ascii_case("POST") {
        "POST"
    } else if method.eq_ignore_ascii_case("PUT") {
        "PUT"
    } else if method.eq_ignore_ascii_case("DELETE") {
        "DELETE"
    } else if method.eq_ignore_ascii_case("MKCOL") {
        "MKCOL"
    } else if method.eq_ignore_ascii_case("MOVE") {
        "MOVE"
    } else if method.eq_ignore_ascii_case("COPY") {
        "COPY"
    } else {
        "OTHER"
    }
}

fn is_idempotent_method(method: &str) -> bool {
    method.eq_ignore_ascii_case("GET")
        || method.eq_ignore_ascii_case("HEAD")
        || method.eq_ignore_ascii_case("OPTIONS")
        || method.eq_ignore_ascii_case("PROPFIND")
}

/// Request-body framing headers that must be stripped when a `303 See Other` switches to `GET`.
fn is_body_header(name: &str) -> bool {
    name.eq_ignore_ascii_case("content-type")
        || name.eq_ignore_ascii_case("content-length")
        || name.eq_ignore_ascii_case("content-encoding")
}

/// Strict allowlist of non-sensitive protocol framing headers forwarded by `request_text` across
/// untrusted redirects (e.g. WebDAV `PROPFIND` `Depth` and body `Content-Type` on `307`).
/// Every other header (including `Authorization`, `Cookie`, `X-Auth-Token`, `X-API-Key`,
/// `TransferHeaderAuthorization`, etc.) is treated as sensitive and stripped on untrusted hops.
fn is_untrusted_safe_protocol_header(name: &str, switched_to_get: bool) -> bool {
    if name.eq_ignore_ascii_case("depth")
        || name.eq_ignore_ascii_case("accept")
        || name.eq_ignore_ascii_case("accept-language")
        || name.eq_ignore_ascii_case("want-digest")
    {
        return true;
    }
    !switched_to_get && is_body_header(name)
}

fn should_send_request_header(name: &str, trusted_headers: bool, switched_to_get: bool) -> bool {
    if switched_to_get && is_body_header(name) {
        return false;
    }
    trusted_headers || is_untrusted_safe_protocol_header(name, switched_to_get)
}

fn classify_io_error(err: &std::io::Error) -> RemoteFailure {
    if matches!(
        err.kind(),
        std::io::ErrorKind::TimedOut | std::io::ErrorKind::WouldBlock
    ) {
        RemoteFailure::Timeout
    } else {
        RemoteFailure::Transport
    }
}

fn is_retryable_http_status(code: u16) -> bool {
    matches!(code, 408 | 429 | 500 | 502..=504 | 506..=599)
}

fn classify_ureq_error(err: &ureq::Error, used_proxy: bool) -> RemoteFailure {
    match err {
        ureq::Error::Status(404 | 410, _) => RemoteFailure::NotFound,
        ureq::Error::Status(401, _) => RemoteFailure::Unauthorized,
        ureq::Error::Status(403, _) => RemoteFailure::Forbidden { used_proxy },
        ureq::Error::Status(code, _) if is_retryable_http_status(*code) => {
            RemoteFailure::RetryableStatus(*code)
        }
        ureq::Error::Status(code @ (301 | 302 | 303 | 307 | 308), resp)
            if resp.header("Location").is_some() =>
        {
            RemoteFailure::RetryableStatus(*code)
        }
        ureq::Error::Status(code, _) => RemoteFailure::UnexpectedStatus(*code),
        ureq::Error::Transport(t) => {
            if let Some(plain) = downcast_plain_http(t) {
                return RemoteFailure::PlainHttpRedirect {
                    origin: plain.0.clone(),
                };
            }
            if downcast_disallowed_scheme(t).is_some()
                || downcast_invalid_redirect_location(t).is_some()
            {
                return RemoteFailure::Transport;
            }
            if let Some(tls) = grid_trust::tls_error(t) {
                if let rustls::Error::AlertReceived(alert) = tls {
                    if grid_trust::refuses_certificate(*alert) {
                        return RemoteFailure::TlsCertificateRejected;
                    }
                }
                return RemoteFailure::TlsError;
            }
            if grid_trust::timed_out(t) {
                return RemoteFailure::Timeout;
            }
            if t.kind() == ureq::ErrorKind::Dns {
                return RemoteFailure::Dns;
            }
            RemoteFailure::Transport
        }
    }
}

/// Remove embedded URLs/query strings (including case-insensitive `: http...`) from transport
/// diagnostic strings so signed query parameters and credentials never leak.
fn sanitize_transport_text(raw: &str) -> String {
    let lower = raw.to_ascii_lowercase();
    let trimmed = if let Some(idx) = lower.find(": http") {
        raw[..idx].trim()
    } else {
        raw.trim()
    };
    let lower_trimmed = trimmed.to_ascii_lowercase();
    if !lower_trimmed.contains("http://") && !lower_trimmed.contains("https://") {
        return trimmed.to_owned();
    }
    trimmed
        .split_whitespace()
        .map(|tok| {
            let tl = tok.to_ascii_lowercase();
            if tl.contains("http://") || tl.contains("https://") {
                let cleaned = tok.trim_matches(|c: char| matches!(c, '\'' | '"' | '(' | ')' | ','));
                sanitize_url(cleaned)
            } else {
                tok.to_owned()
            }
        })
        .collect::<Vec<_>>()
        .join(" ")
}

fn describe_transport(failure: &ureq::Transport) -> String {
    // Never echo raw `BadHeader` / `InvalidUrl` / `InvalidProxyUrl` messages, as `ureq` includes
    // the full failing header line (e.g. `Authorization: Bearer ...`) or unredacted URL.
    if matches!(
        failure.kind(),
        ureq::ErrorKind::BadHeader | ureq::ErrorKind::InvalidUrl | ureq::ErrorKind::InvalidProxyUrl
    ) {
        return failure.kind().to_string();
    }
    let mut parts = Vec::new();
    parts.push(failure.kind().to_string());
    if let Some(msg) = failure.message() {
        let clean = sanitize_transport_text(msg);
        if !clean.is_empty() && !parts.iter().any(|p| p == &clean) {
            parts.push(clean);
        }
    }
    if let Some(src) = std::error::Error::source(failure) {
        let mut cur = src;
        while let Some(next) = cur.source() {
            cur = next;
        }
        let s = cur.to_string();
        let clean = sanitize_transport_text(&s);
        if !clean.is_empty() && !parts.iter().any(|p| p == &clean) {
            parts.push(clean);
        }
    }
    parts.join(": ")
}

#[allow(clippy::result_large_err)]
fn follow_redirects(
    start: &Hop,
    start_trust: HopTrust,
    scope: &TrustScope,
    mut send: impl FnMut(
        &Hop,
        HopTrust,
        bool,
    ) -> (bool, std::result::Result<ureq::Response, ureq::Error>),
) -> std::result::Result<(Hop, HopTrust, ureq::Response), HopFailure> {
    let mut hop = start.clone();
    let mut trust = start_trust;
    let mut upgraded_from: Option<String> = None;
    let mut switched_to_get = false;

    for step in 0..=MAX_REDIRECTS {
        if hop.is_https() {
            trust.require_https = true;
        }
        // Monotonic trust latch: once any hop is untrusted (or downgraded), later hops can never
        // re-acquire proxy certificates, bearer tokens, or custom headers, even if redirected back
        // to initial_host.
        trust.proxy = trust.proxy && scope.allows_proxy(&hop);
        trust.headers = trust.headers && scope.allows_headers(&hop);
        trust.bearer = trust.bearer && hop.is_https() && scope.allows_headers(&hop);

        let (used_proxy, raw_res) = send(&hop, trust, switched_to_get);
        let checked = match (raw_res, upgraded_from.as_deref()) {
            (Err(ureq::Error::Transport(t)), Some(origin)) if spoke_plain_http(&t) => {
                Err(std::io::Error::other(PlainHttpRedirect(origin.to_owned())).into())
            }
            (other, _) => other,
        };
        let answer = match checked {
            Ok(resp) => resp,
            Err(err) => {
                return Err(HopFailure {
                    hop,
                    used_proxy,
                    err,
                });
            }
        };

        if step == MAX_REDIRECTS {
            return match ensure_not_redirect(answer) {
                Ok(resp) => Ok((hop, trust, resp)),
                Err(err) => Err(HopFailure {
                    hop,
                    used_proxy,
                    err,
                }),
            };
        }

        if matches!(answer.status(), 301 | 302 | 303 | 307 | 308) {
            if let Some(loc) = answer.header("Location") {
                let mut next = match hop.resolve_location(loc) {
                    Ok(n) => n,
                    Err(err) => {
                        return Err(HopFailure {
                            hop,
                            used_proxy,
                            err,
                        });
                    }
                };
                if answer.status() == 303 {
                    switched_to_get = true;
                }
                drain_keepalive(&mut answer.into_reader());
                upgraded_from = None;
                if trust.require_https && !next.is_https() {
                    // Downgrade attempt: permanently latch trust lost and probe over HTTPS.
                    trust.proxy = false;
                    trust.headers = false;
                    trust.bearer = false;
                    upgraded_from = Some(next.origin_string());
                    next = match next.upgrade_to_https() {
                        Some(upgraded) => upgraded,
                        None => {
                            return Err(HopFailure {
                                hop,
                                used_proxy,
                                err: std::io::Error::other(InvalidRedirectLocation(
                                    "unable to upgrade http redirect to https".into(),
                                ))
                                .into(),
                            });
                        }
                    };
                } else if next.is_https() {
                    trust.require_https = true;
                }
                hop = next;
                continue;
            }
        }

        return match ensure_not_redirect(answer) {
            Ok(resp) => Ok((hop, trust, resp)),
            Err(err) => Err(HopFailure {
                hop,
                used_proxy,
                err,
            }),
        };
    }

    unreachable!("redirect loop always returns at step == MAX_REDIRECTS")
}

#[allow(clippy::result_large_err)]
fn ensure_not_redirect(resp: ureq::Response) -> std::result::Result<ureq::Response, ureq::Error> {
    let code = resp.status();
    if (300..400).contains(&code) {
        Err(ureq::Error::Status(code, resp))
    } else {
        Ok(resp)
    }
}

fn is_retryable_ureq(err: &ureq::Error, used_proxy: bool) -> bool {
    match err {
        ureq::Error::Transport(t) if downcast_plain_http(t).is_some() => false,
        ureq::Error::Transport(t) if downcast_disallowed_scheme(t).is_some() => false,
        ureq::Error::Transport(t) if downcast_invalid_redirect_location(t).is_some() => false,
        ureq::Error::Transport(t) if grid_trust::tls_error(t).is_some() => false,
        ureq::Error::Transport(t) => matches!(
            t.kind(),
            ureq::ErrorKind::ConnectionFailed
                | ureq::ErrorKind::Dns
                | ureq::ErrorKind::BadStatus
                | ureq::ErrorKind::Io
        ),
        ureq::Error::Status(403, _) => used_proxy, // EOS frequently answers 403 transiently under load.
        ureq::Error::Status(code, _) if is_retryable_http_status(*code) => true,
        ureq::Error::Status(301 | 302 | 303 | 307 | 308, resp) => resp.header("Location").is_some(),
        _ => false,
    }
}

/// Convert civil date `(year, month 1..=12, day 1..=31)` to days since UNIX epoch (1970-01-01).
fn civil_to_epoch_days(year: i64, month: u32, day: u32) -> Option<i64> {
    if !(1..=12).contains(&month) || !(1..=31).contains(&day) {
        return None;
    }
    let y = year - i64::from(month <= 2);
    let era = y.div_euclid(400);
    let yoe = y.rem_euclid(400) as u64;
    let m = month as u64;
    let doy = (153 * (if m > 2 { m - 3 } else { m + 9 }) + 2) / 5 + (day as u64) - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    Some(era * 146_097 + (doe as i64) - 719_468)
}

/// Parse RFC 9110 `Retry-After` (delta-seconds or IMF-fixdate) capped at [`MAX_RETRY_AFTER`].
fn parse_retry_after(header: &str, now_unix: i64) -> Option<Duration> {
    let trimmed = header.trim();
    if let Ok(secs) = trimmed.parse::<u64>() {
        return Some(Duration::from_secs(secs).min(MAX_RETRY_AFTER));
    }
    // IMF-fixdate: "Wed, 21 Oct 2015 07:28:00 GMT"
    let parts: Vec<&str> = trimmed.split_whitespace().collect();
    if parts.len() != 6 || !parts[5].eq_ignore_ascii_case("GMT") {
        return None;
    }
    let day = parts[1].parse::<u32>().ok()?;
    let month = match parts[2].to_ascii_lowercase().as_str() {
        "jan" => 1,
        "feb" => 2,
        "mar" => 3,
        "apr" => 4,
        "may" => 5,
        "jun" => 6,
        "jul" => 7,
        "aug" => 8,
        "sep" => 9,
        "oct" => 10,
        "nov" => 11,
        "dec" => 12,
        _ => return None,
    };
    let year = parts[3].parse::<i64>().ok()?;
    let hms: Vec<&str> = parts[4].split(':').collect();
    if hms.len() != 3 {
        return None;
    }
    let hh = hms[0].parse::<i64>().ok()?;
    let mm = hms[1].parse::<i64>().ok()?;
    let ss = hms[2].parse::<i64>().ok()?;
    if !(0..=23).contains(&hh) || !(0..=59).contains(&mm) || !(0..=60).contains(&ss) {
        return None;
    }
    let days = civil_to_epoch_days(year, month, day)?;
    let target = days
        .checked_mul(86_400)?
        .checked_add(hh * 3600 + mm * 60 + ss)?;
    let delta = target.saturating_sub(now_unix).max(0) as u64;
    Some(Duration::from_secs(delta).min(MAX_RETRY_AFTER))
}

fn retry_after_from_ureq(err: &ureq::Error) -> Option<Duration> {
    match err {
        ureq::Error::Status(429 | 503, resp) => resp
            .header("Retry-After")
            .and_then(|v| parse_retry_after(v, voms_proxy::now())),
        _ => None,
    }
}

/// Apply bounded +/-25% jitter (`0.75x..=1.25x`) to a retry backoff delay.
fn jitter_duration(base: Duration) -> Duration {
    if base.is_zero() {
        return Duration::ZERO;
    }
    static ENTROPY: AtomicU64 = AtomicU64::new(0x9E37_79B9_7F4A_7C15);
    let nanos = SystemTime::now()
        .duration_since(SystemTime::UNIX_EPOCH)
        .map_or(0, |d| d.subsec_nanos() as u64);
    let mut x = ENTROPY.fetch_add(0x9E37_79B9_7F4A_7C15, Ordering::Relaxed) ^ nanos;
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^= x >> 31;
    let permille = 750 + (x % 501);
    let jittered_nanos = (base.as_nanos().saturating_mul(permille as u128)) / 1000;
    Duration::from_nanos(jittered_nanos.min(u64::MAX as u128) as u64)
}

fn retry_remote<T, E>(
    delays: &[Duration],
    deadline: Option<Instant>,
    retry_after: impl Fn(&E) -> Option<Duration>,
    should_retry: impl Fn(&E) -> bool,
    mut op: impl FnMut() -> std::result::Result<T, E>,
) -> std::result::Result<T, E> {
    let mut attempt = 0usize;
    loop {
        match op() {
            Ok(val) => return Ok(val),
            Err(err) => {
                if attempt < delays.len() && should_retry(&err) {
                    let wait = match retry_after(&err) {
                        Some(ra) => ra.min(MAX_RETRY_AFTER),
                        None => jitter_duration(delays[attempt]),
                    };
                    if let Some(dl) = deadline {
                        let Some(remaining) = dl.checked_duration_since(Instant::now()) else {
                            return Err(err);
                        };
                        if wait >= remaining {
                            return Err(err);
                        }
                    }
                    if !wait.is_zero() {
                        std::thread::sleep(wait);
                    }
                    attempt += 1;
                    continue;
                }
                return Err(err);
            }
        }
    }
}

fn parse_adler32_digest(header: &str) -> Option<String> {
    header.split(',').find_map(|piece| {
        let trimmed = piece.trim();
        let (k, v) = trimmed.split_once('=')?;
        if !k.trim().eq_ignore_ascii_case("adler32") {
            return None;
        }
        let hex = v.trim();
        if hex.is_empty() || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
            return None;
        }
        let val = u32::from_str_radix(hex, 16).ok()?;
        Some(format!("{val:08x}"))
    })
}

/// Execute `work` across `items` with at most `max_workers` scoped OS threads, preserving item order.
fn run_concurrent<T: Sync, R: Send>(
    items: &[T],
    max_workers: usize,
    work: impl Fn(&T) -> R + Sync,
) -> Vec<R> {
    let workers = max_workers.max(1).min(items.len());
    if workers <= 1 {
        return items.iter().map(work).collect();
    }
    let next = AtomicUsize::new(0);
    let results: Mutex<Vec<(usize, R)>> = Mutex::new(Vec::with_capacity(items.len()));
    std::thread::scope(|scope| {
        for _ in 0..workers {
            scope.spawn(|| loop {
                let idx = next.fetch_add(1, Ordering::Relaxed);
                let Some(item) = items.get(idx) else {
                    return;
                };
                let value = work(item);
                results.lock().expect("results mutex").push((idx, value));
            });
        }
    });
    let mut out = results.into_inner().expect("results mutex");
    out.sort_by_key(|(idx, _)| *idx);
    out.into_iter().map(|(_, val)| val).collect()
}

fn is_failover_eligible_failure(kind: &RemoteFailure) -> bool {
    matches!(
        kind,
        RemoteFailure::Transport
            | RemoteFailure::Timeout
            | RemoteFailure::Dns
            | RemoteFailure::RetryableStatus(_)
            | RemoteFailure::UnexpectedStatus(500..=599)
    )
}

struct StepError {
    err: Error,
    retryable: bool,
    retry_after: Option<Duration>,
    failover_eligible: bool,
}

impl StepError {
    fn new(
        err: Error,
        retryable: bool,
        retry_after: Option<Duration>,
        kind: &RemoteFailure,
    ) -> Self {
        let failover_eligible =
            !matches!(err, Error::SourceChanged(_)) && is_failover_eligible_failure(kind);
        Self {
            err,
            retryable,
            retry_after,
            failover_eligible,
        }
    }

    fn is_retryable(&self) -> bool {
        self.retryable
    }

    fn retry_after(&self) -> Option<Duration> {
        self.retry_after
    }
}

/// If `err` is `HTTP 416` carrying `Content-Range: bytes */<t>` where `t != expected_len`,
/// return `Some(t)` so callers immediately surface [`Error::SourceChanged`].
fn status_416_changed_len(err: &ureq::Error, expected_len: u64) -> Option<u64> {
    if let ureq::Error::Status(416, resp) = err {
        if let Some(ContentRange::Unsatisfied { total: Some(t) }) =
            resp.header("Content-Range").and_then(parse_content_range)
        {
            if t != expected_len {
                return Some(t);
            }
        }
    }
    None
}

enum MultiOutcome {
    Done(Vec<Vec<u8>>),
    TooMany,
    TooWide,
    Unsupported,
}

/// Split `ranges` into contiguous batches respecting both `max_count` and `max_bytes`
/// (always placing at least one range per batch so a single range > `max_bytes` still runs).
fn chunk_ranges(ranges: &[(u64, usize)], max_count: usize, max_bytes: u64) -> Vec<&[(u64, usize)]> {
    if ranges.is_empty() {
        return Vec::new();
    }
    let max_count = max_count.max(1);
    let max_bytes = max_bytes.max(1);
    let mut batches = Vec::new();
    let mut start = 0usize;
    let mut bytes = 0u64;
    for (i, &(_, len)) in ranges.iter().enumerate() {
        let len = len as u64;
        if i > start && (i - start >= max_count || bytes.saturating_add(len) > max_bytes) {
            batches.push(&ranges[start..i]);
            start = i;
            bytes = 0;
        }
        bytes = bytes.saturating_add(len);
    }
    batches.push(&ranges[start..]);
    batches
}

/// Split range indices into contiguous chunks respecting both `max_count` and `max_bytes`.
fn chunk_indices<'a>(
    indices: &'a [usize],
    ranges: &[(u64, usize)],
    max_count: usize,
    max_bytes: u64,
) -> Vec<&'a [usize]> {
    if indices.is_empty() {
        return Vec::new();
    }
    let max_count = max_count.max(1);
    let max_bytes = max_bytes.max(1);
    let mut chunks = Vec::new();
    let mut start = 0usize;
    let mut bytes = 0u64;
    for (i, &idx) in indices.iter().enumerate() {
        let len = ranges[idx].1 as u64;
        if i > start && (i - start >= max_count || bytes.saturating_add(len) > max_bytes) {
            chunks.push(&indices[start..i]);
            start = i;
            bytes = 0;
        }
        bytes = bytes.saturating_add(len);
    }
    chunks.push(&indices[start..]);
    chunks
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct CachedTarget {
    hop: Hop,
    trust: HopTrust,
}

#[derive(Clone)]
struct ActiveReplica {
    generation: u64,
    index: usize,
    shown: String,
    door_hop: Hop,
    door_trust: HopTrust,
    cached_target: CachedTarget,
    scope: TrustScope,
    etag: Option<String>,
    last_modified: Option<String>,
    adler32: Option<String>,
}

/// Bounded in-memory LRU cache of aligned fixed-size blocks (`Arc<[u8]>`).
struct BlockCache {
    block_size: usize,
    max_bytes: usize,
    total_bytes: usize,
    epoch: u64,
    tick: u64,
    entries: HashMap<u64, (Arc<[u8]>, u64)>,
    order: VecDeque<(u64, u64)>,
}

impl BlockCache {
    fn new(max_bytes: usize, read_ahead_bytes: usize) -> Self {
        let block_size = read_ahead_bytes.max(1).min(max_bytes.max(1));
        Self {
            block_size,
            max_bytes,
            total_bytes: 0,
            epoch: 0,
            tick: 0,
            entries: HashMap::new(),
            order: VecDeque::new(),
        }
    }

    fn get(&mut self, block_idx: u64) -> Option<Arc<[u8]>> {
        let entry = self.entries.get_mut(&block_idx)?;
        self.tick = self.tick.wrapping_add(1);
        entry.1 = self.tick;
        let data = Arc::clone(&entry.0);
        self.order.push_back((block_idx, self.tick));
        self.maybe_compact_order();
        Some(data)
    }

    fn get_all_present(&mut self, first_block: u64, last_block: u64) -> Option<Vec<Arc<[u8]>>> {
        for b in first_block..=last_block {
            if !self.entries.contains_key(&b) {
                return None;
            }
        }
        let count = usize::try_from(last_block.checked_sub(first_block)?.checked_add(1)?).ok()?;
        let mut out = Vec::with_capacity(count);
        for b in first_block..=last_block {
            out.push(self.get(b)?);
        }
        Some(out)
    }

    fn insert_if_epoch(&mut self, epoch: u64, block_idx: u64, data: Arc<[u8]>) {
        if epoch != self.epoch || data.is_empty() || data.len() > self.max_bytes {
            return;
        }
        if let Some((old, _)) = self.entries.remove(&block_idx) {
            self.total_bytes = self.total_bytes.saturating_sub(old.len());
        }
        while self.total_bytes.saturating_add(data.len()) > self.max_bytes {
            let mut evicted = false;
            while let Some((old_key, old_tick)) = self.order.pop_front() {
                if self.entries.get(&old_key).is_some_and(|e| e.1 == old_tick) {
                    if let Some((old_data, _)) = self.entries.remove(&old_key) {
                        self.total_bytes = self.total_bytes.saturating_sub(old_data.len());
                        evicted = true;
                        break;
                    }
                }
            }
            if !evicted {
                if let Some((&min_key, _)) = self.entries.iter().min_by_key(|(_, (_, t))| *t) {
                    if let Some((old_data, _)) = self.entries.remove(&min_key) {
                        self.total_bytes = self.total_bytes.saturating_sub(old_data.len());
                    }
                } else {
                    break;
                }
            }
        }
        self.tick = self.tick.wrapping_add(1);
        self.total_bytes = self.total_bytes.saturating_add(data.len());
        self.entries.insert(block_idx, (data, self.tick));
        self.order.push_back((block_idx, self.tick));
        self.maybe_compact_order();
    }

    fn invalidate(&mut self, new_epoch: u64) {
        self.epoch = new_epoch;
        self.entries.clear();
        self.order.clear();
        self.total_bytes = 0;
    }

    fn maybe_compact_order(&mut self) {
        let cap = self.entries.len().saturating_mul(4).max(64);
        if self.order.len() > cap {
            self.order
                .retain(|&(k, t)| self.entries.get(&k).is_some_and(|e| e.1 == t));
        }
    }
}

struct RemoteFileInner {
    client: RemoteClient,
    replica_urls: Vec<String>,
    failover_lock: Mutex<()>,
    active: Mutex<ActiveReplica>,
    resolved_sanitized: String,
    len: u64,
    adler32: Option<String>,
    initial_etag: Option<String>,
    initial_last_modified: Option<String>,
    spans: AtomicUsize,
    wire_bytes: AtomicU64,
    requests: AtomicU64,
    multipart_fallbacks: AtomicU64,
    cache_epoch: AtomicU64,
    block_cache: Option<Mutex<BlockCache>>,
    cache_block_size: usize,
    cache_max_bytes: usize,
    cache_hits: AtomicU64,
    cache_misses: AtomicU64,
    last_failure: Mutex<Option<RemoteFailure>>,
}

/// Remote ROOT file implementing [`ByteSource`] over HTTPS/WebDAV (including WLCG `root://` and
/// `davs://` doors with automatic local VOMS proxy authentication, optional WLCG Bearer tokens,
/// replica failover, and an optional bounded LRU block cache).
pub struct RemoteFile {
    inner: Box<RemoteFileInner>,
}

impl RemoteFile {
    /// Open a remote ROOT file using default [`RemoteOptions`] (auto-discovers local VOMS proxy).
    pub fn open(url: &str) -> Result<Self> {
        RemoteClient::default_client()?.open(url)
    }

    /// Open a remote ROOT file with custom [`RemoteOptions`].
    pub fn open_with(url: &str, options: RemoteOptions) -> Result<Self> {
        RemoteClient::new(options)?.open(url)
    }

    /// Open a remote ROOT file from an ordered slice of replica URLs using default
    /// [`RemoteOptions`].
    pub fn open_replicas(urls: &[&str]) -> Result<Self> {
        RemoteClient::default_client()?.open_replicas(urls)
    }

    /// Open a remote ROOT file from an ordered slice of replica URLs with custom [`RemoteOptions`].
    pub fn open_replicas_with(urls: &[&str], options: RemoteOptions) -> Result<Self> {
        RemoteClient::new(options)?.open_replicas(urls)
    }

    fn from_parts(
        client: RemoteClient,
        replica_urls: Vec<String>,
        replica_index: usize,
        resolved: ResolvedUrl,
        door_hop: Hop,
        probe: ProbeInfo,
        scope: TrustScope,
    ) -> Self {
        let initial_spans = client.inner.options.max_ranges_per_request.max(1);
        let resolved_sanitized = sanitize_url(&resolved.url);
        let door_trust = scope.initial_trust();
        let cache_max_bytes = client.inner.options.block_cache_bytes;
        let (block_cache, cache_block_size) = if cache_max_bytes > 0 {
            let cache = BlockCache::new(cache_max_bytes, client.inner.options.read_ahead_bytes);
            let bs = cache.block_size;
            (Some(Mutex::new(cache)), bs)
        } else {
            (None, 0)
        };
        let active = ActiveReplica {
            generation: 0,
            index: replica_index,
            shown: resolved.original,
            door_hop,
            door_trust,
            cached_target: CachedTarget {
                hop: probe.hop,
                trust: probe.trust,
            },
            scope,
            etag: probe.etag.clone(),
            last_modified: probe.last_modified.clone(),
            adler32: probe.adler32.clone(),
        };
        Self {
            inner: Box::new(RemoteFileInner {
                client,
                replica_urls,
                failover_lock: Mutex::new(()),
                active: Mutex::new(active),
                resolved_sanitized,
                len: probe.len,
                adler32: probe.adler32,
                initial_etag: probe.etag,
                initial_last_modified: probe.last_modified,
                spans: AtomicUsize::new(initial_spans),
                wire_bytes: AtomicU64::new(0),
                requests: AtomicU64::new(0),
                multipart_fallbacks: AtomicU64::new(0),
                cache_epoch: AtomicU64::new(0),
                block_cache,
                cache_block_size,
                cache_max_bytes,
                cache_hits: AtomicU64::new(0),
                cache_misses: AtomicU64::new(0),
                last_failure: Mutex::new(None),
            }),
        }
    }

    fn snapshot_active(&self) -> ActiveReplica {
        self.inner.active.lock().expect("active mutex").clone()
    }

    fn active_generation(&self) -> u64 {
        self.inner.active.lock().expect("active mutex").generation
    }

    fn invalidate_cache(&self) {
        let new_epoch = self.inner.cache_epoch.fetch_add(1, Ordering::AcqRel) + 1;
        if let Some(ref cache_mutex) = self.inner.block_cache {
            cache_mutex
                .lock()
                .expect("block_cache mutex")
                .invalidate(new_epoch);
        }
    }

    /// Sanitized HTTPS/HTTP door URL resolved for this file (credentials and query tokens stripped).
    pub fn resolved_url(&self) -> &str {
        &self.inner.resolved_sanitized
    }

    /// Zero-based index of the currently active replica URL (always `0` for single-URL files).
    pub fn active_replica_index(&self) -> usize {
        self.inner.active.lock().expect("active mutex").index
    }

    /// Returns `true` if this file is configured to present a loaded VOMS proxy certificate.
    pub fn uses_proxy(&self) -> bool {
        self.inner
            .active
            .lock()
            .expect("active mutex")
            .scope
            .allow_proxy
            && self.inner.client.has_proxy()
    }

    /// Optional Adler-32 checksum reported by the storage door in `Digest: adler32=...` on `HEAD`.
    pub fn adler32(&self) -> Option<&str> {
        self.inner.adler32.as_deref()
    }

    /// Optional Adler-32 checksum reported by the storage door at open (alias for [`Self::adler32`]).
    pub fn checksum(&self) -> Option<&str> {
        self.adler32()
    }

    /// Optional `ETag` validator captured when the remote file was opened.
    pub fn etag(&self) -> Option<&str> {
        self.inner.initial_etag.as_deref()
    }

    /// Optional `Last-Modified` validator captured when the remote file was opened.
    pub fn last_modified(&self) -> Option<&str> {
        self.inner.initial_last_modified.as_deref()
    }

    /// Total HTTP response body bytes pulled off the wire so far.
    pub fn wire_bytes(&self) -> u64 {
        self.inner.wire_bytes.load(Ordering::Relaxed)
    }

    /// Total HTTP range GET requests issued so far.
    pub fn requests(&self) -> u64 {
        self.inner.requests.load(Ordering::Relaxed)
    }

    /// Total number of times multi-range reads fell back to single-range requests.
    pub fn multipart_fallbacks(&self) -> u64 {
        self.inner.multipart_fallbacks.load(Ordering::Relaxed)
    }

    /// Total block-cache hits served from memory when [`RemoteOptions::block_cache_bytes`] is enabled.
    pub fn block_cache_hits(&self) -> u64 {
        self.inner.cache_hits.load(Ordering::Relaxed)
    }

    /// Total block-cache misses fetched from storage when [`RemoteOptions::block_cache_bytes`] is enabled.
    pub fn block_cache_misses(&self) -> u64 {
        self.inner.cache_misses.load(Ordering::Relaxed)
    }

    /// Structured classification of the most recent remote read failure on this file, cleared
    /// automatically on a successful read.
    pub fn last_failure(&self) -> Option<RemoteFailure> {
        self.inner
            .last_failure
            .lock()
            .expect("last_failure mutex")
            .clone()
    }

    fn set_last_failure(&self, kind: RemoteFailure) {
        *self.inner.last_failure.lock().expect("last_failure mutex") = Some(kind);
    }

    fn clear_last_failure(&self) {
        *self.inner.last_failure.lock().expect("last_failure mutex") = None;
    }

    fn check_deadline(&self, deadline: Option<Instant>) -> Result<()> {
        if deadline.is_some_and(|dl| Instant::now() >= dl) {
            let (url, shown) = {
                let guard = self.inner.active.lock().expect("active mutex");
                (guard.cached_target.hop.sanitized(), guard.shown.clone())
            };
            let err = Error::Remote(format!("{shown}: operation timed out"));
            self.inner.client.emit(RemoteEvent::Failure {
                url,
                kind: RemoteFailure::Timeout,
                retryable: false,
                message: err.to_string(),
            });
            self.set_last_failure(RemoteFailure::Timeout);
            return Err(err);
        }
        Ok(())
    }

    /// Attempt to fail over to the next replica URL after a transport or server error on
    /// `failed_generation`. Returns `Ok(true)` if the active replica advanced (either by this call
    /// or concurrently by another worker), `Ok(false)` if no remaining replica is reachable, or
    /// `Err(Error::SourceChanged)` if a reachable replica serves a different file length or
    /// Adler-32 checksum.
    fn try_failover(&self, failed_generation: u64, deadline: Option<Instant>) -> Result<bool> {
        if self.inner.replica_urls.len() <= 1 {
            return Ok(false);
        }
        let _failover_guard = self
            .inner
            .failover_lock
            .lock()
            .expect("failover_lock mutex");
        let (start_idx, expected_adler32) = {
            let active = self.inner.active.lock().expect("active mutex");
            if active.generation != failed_generation {
                return Ok(true);
            }
            (active.index + 1, active.adler32.clone())
        };
        if start_idx >= self.inner.replica_urls.len() {
            return Ok(false);
        }

        for next_idx in start_idx..self.inner.replica_urls.len() {
            self.check_deadline(deadline)?;
            let url = &self.inner.replica_urls[next_idx];
            match self.inner.client.open_single_replica(url, deadline) {
                Ok((resolved, door_hop, scope, probe)) => {
                    if probe.len != self.inner.len {
                        self.invalidate_cache();
                        return Err(Error::SourceChanged(format!(
                            "{}: failover replica {} length mismatch (got {} bytes, expected {} bytes)",
                            resolved.original, next_idx, probe.len, self.inner.len
                        )));
                    }
                    if let (Some(expected), Some(got)) =
                        (expected_adler32.as_deref(), probe.adler32.as_deref())
                    {
                        if got != expected {
                            self.invalidate_cache();
                            return Err(Error::SourceChanged(format!(
                                "{}: failover replica {} Adler-32 checksum mismatch (got {got}, expected {expected})",
                                resolved.original, next_idx
                            )));
                        }
                    }
                    let door_trust = scope.initial_trust();
                    let merged_adler32 = expected_adler32.or(probe.adler32);
                    {
                        let mut active = self.inner.active.lock().expect("active mutex");
                        active.generation = active.generation.wrapping_add(1);
                        active.index = next_idx;
                        active.shown = resolved.original;
                        active.door_hop = door_hop;
                        active.door_trust = door_trust;
                        active.cached_target = CachedTarget {
                            hop: probe.hop,
                            trust: probe.trust,
                        };
                        active.scope = scope;
                        active.etag = probe.etag;
                        active.last_modified = probe.last_modified;
                        active.adler32 = merged_adler32;
                    }
                    self.inner.spans.store(
                        self.inner
                            .client
                            .inner
                            .options
                            .max_ranges_per_request
                            .max(1),
                        Ordering::Relaxed,
                    );
                    self.invalidate_cache();
                    return Ok(true);
                }
                Err(_) => {
                    // Replica unreachable or missing; try the next replica in the list.
                    continue;
                }
            }
        }
        Ok(false)
    }

    fn check_response_validators(
        &self,
        active: &ActiveReplica,
        hop: &Hop,
        resp: &ureq::Response,
    ) -> std::result::Result<(), StepError> {
        if let Some(ref expected_etag) = active.etag {
            if let Some(got_etag) = resp.header("ETag").and_then(parse_validator_header) {
                if got_etag != *expected_etag {
                    return Err(self.record_failure(
                        hop,
                        RemoteFailure::Transport,
                        false,
                        Error::SourceChanged(format!(
                            "{}: remote file ETag changed during reading",
                            active.shown
                        )),
                    ));
                }
            }
        } else if let Some(ref expected_lm) = active.last_modified {
            if let Some(got_lm) = resp
                .header("Last-Modified")
                .and_then(parse_validator_header)
            {
                if got_lm != *expected_lm {
                    return Err(self.record_failure(
                        hop,
                        RemoteFailure::Transport,
                        false,
                        Error::SourceChanged(format!(
                            "{}: remote file Last-Modified changed during reading",
                            active.shown
                        )),
                    ));
                }
            }
        }
        Ok(())
    }

    /// Issue a `Range` GET against the cached disk-server target (preserving its monotonic
    /// [`HopTrust`]), falling back to the door URL if the cached redirect token expired or failed
    /// (without doubling `200`, `412`, changed-length `416`, or multi-range `400`/`416` answers).
    #[allow(clippy::result_large_err)]
    fn get_range_once(
        &self,
        active: &ActiveReplica,
        range_header: &str,
        range_count: usize,
        requested_bytes: u64,
    ) -> std::result::Result<(Hop, HopTrust, ureq::Response), HopFailure> {
        let strong_etag = active.etag.as_deref().filter(|t| is_strong_etag(t));
        let unmodified_since = if active.etag.is_none() {
            active.last_modified.as_deref()
        } else {
            None
        };
        let ask = |target: &CachedTarget| {
            self.inner.requests.fetch_add(1, Ordering::Relaxed);
            follow_redirects(
                &target.hop,
                target.trust,
                &active.scope,
                |hop, hop_trust, switched_to_get| {
                    let (agent, used_proxy) = self.inner.client.agent_for_hop(hop_trust);
                    let mut req = self.inner.client.apply_headers(
                        agent.request_url("GET", &hop.0),
                        hop_trust,
                        switched_to_get,
                    );
                    req = req.set("Range", range_header);
                    if let Some(tag) = strong_etag {
                        req = req.set("If-Match", tag);
                    } else if let Some(lm) = unmodified_since {
                        req = req.set("If-Unmodified-Since", lm);
                    }
                    let call_res = self.inner.client.call_hop(
                        hop,
                        "GET",
                        range_count,
                        requested_bytes,
                        || req.call(),
                    );
                    (used_proxy, call_res)
                },
            )
        };

        let start = active.cached_target.clone();
        let res = ask(&start);
        let is_412 = matches!(
            &res,
            Err(HopFailure {
                err: ureq::Error::Status(412, _),
                ..
            })
        );
        let is_416_changed = matches!(
            &res,
            Err(HopFailure { err, .. }) if status_416_changed_len(err, self.inner.len).is_some()
        );
        let is_multi_range_400_or_416 = range_count > 1
            && matches!(
                &res,
                Err(HopFailure {
                    err: ureq::Error::Status(400 | 416, _),
                    ..
                })
            );
        let should_fallback_to_door = start.hop != active.door_hop
            && !matches!(&res, Ok((_, _, r)) if matches!(r.status(), 206 | 200))
            && !is_412
            && !is_416_changed
            && !is_multi_range_400_or_416;
        if should_fallback_to_door {
            if let Err(ref fail) = res {
                let kind = classify_ureq_error(&fail.err, fail.used_proxy);
                let mapped =
                    self.inner
                        .client
                        .format_ureq_error(&active.shown, &fail.err, fail.used_proxy);
                self.inner.client.emit(RemoteEvent::Failure {
                    url: fail.hop.sanitized(),
                    kind,
                    retryable: true,
                    message: mapped.to_string(),
                });
            }
            let door_target = CachedTarget {
                hop: active.door_hop.clone(),
                trust: active.door_trust,
            };
            let fallback = ask(&door_target);
            if !matches!(&fallback, Ok((_, _, r)) if r.status() == 206) {
                let mut guard = self.inner.active.lock().expect("active mutex");
                if guard.generation == active.generation && guard.cached_target == start {
                    guard.cached_target = door_target;
                }
            }
            return fallback;
        }
        res
    }

    fn cache_target(&self, expected_generation: u64, hop: Hop, trust: HopTrust) {
        let mut guard = self.inner.active.lock().expect("active mutex");
        if guard.generation == expected_generation {
            guard.cached_target = CachedTarget { hop, trust };
        }
    }

    fn map_hop_failure(&self, shown: &str, fail: HopFailure) -> StepError {
        let retry_after = retry_after_from_ureq(&fail.err);
        let (kind, retryable, mapped) =
            self.inner
                .client
                .emit_ureq_failure(&fail.hop, shown, &fail.err, fail.used_proxy);
        self.set_last_failure(kind.clone());
        StepError::new(mapped, retryable, retry_after, &kind)
    }

    fn record_failure(
        &self,
        hop: &Hop,
        kind: RemoteFailure,
        retryable: bool,
        err: Error,
    ) -> StepError {
        self.inner.client.emit(RemoteEvent::Failure {
            url: hop.sanitized(),
            kind: kind.clone(),
            retryable,
            message: err.to_string(),
        });
        self.set_last_failure(kind.clone());
        StepError::new(err, retryable, None, &kind)
    }

    fn read_at_once(&self, offset: u64, buf: &mut [u8]) -> std::result::Result<u64, StepError> {
        let epoch = self.inner.cache_epoch.load(Ordering::Acquire);
        let active = self.snapshot_active();
        let last = offset + buf.len() as u64 - 1;
        let range = format!("bytes={offset}-{last}");
        let (to, to_trust, resp) = match self.get_range_once(&active, &range, 1, buf.len() as u64) {
            Ok(ok) => ok,
            Err(fail) => {
                if let Some(t) = status_416_changed_len(&fail.err, self.inner.len) {
                    return Err(self.record_failure(
                        &fail.hop,
                        RemoteFailure::UnexpectedStatus(416),
                        false,
                        Error::SourceChanged(format!(
                            "{}: remote file length changed (HTTP 416 reports total {t}, expected {})",
                            active.shown, self.inner.len
                        )),
                    ));
                }
                return Err(self.map_hop_failure(&active.shown, fail));
            }
        };
        let status = resp.status();
        let full_file_ok = status == 200 && offset == 0 && buf.len() as u64 == self.inner.len;
        if status == 206 || full_file_ok {
            self.check_response_validators(&active, &to, &resp)?;
            let mut expect_exact_eof_check = false;
            if status == 206 {
                let Some(cr_raw) = resp.header("Content-Range") else {
                    return Err(self.record_failure(
                        &to,
                        RemoteFailure::Transport,
                        false,
                        Error::Remote(format!(
                            "{}: missing Content-Range header on HTTP 206 for {range}",
                            active.shown
                        )),
                    ));
                };
                let req_end = offset.saturating_add(buf.len() as u64);
                match parse_content_range(cr_raw) {
                    Some(ContentRange::Span {
                        offset: got_off,
                        length: got_len,
                        total,
                    }) => {
                        if let Some(t) = total {
                            if t < req_end {
                                return Err(self.record_failure(
                                    &to,
                                    RemoteFailure::Transport,
                                    false,
                                    Error::SourceChanged(format!(
                                        "{}: remote file shrank (Content-Range reports total {t}, requested {range})",
                                        active.shown
                                    )),
                                ));
                            }
                        }
                        if got_off != offset || got_len != buf.len() as u64 {
                            return Err(self.record_failure(
                                &to,
                                RemoteFailure::Transport,
                                true,
                                Error::Remote(format!(
                                    "{}: Content-Range mismatch for {range}: server returned bytes {got_off}..{}",
                                    active.shown,
                                    got_off.saturating_add(got_len)
                                )),
                            ));
                        }
                        if let Some(t) = total {
                            if t != self.inner.len {
                                return Err(self.record_failure(
                                    &to,
                                    RemoteFailure::Transport,
                                    false,
                                    Error::SourceChanged(format!(
                                        "{}: remote file length changed (Content-Range reports total {t}, expected {})",
                                        active.shown, self.inner.len
                                    )),
                                ));
                            }
                        }
                    }
                    Some(ContentRange::Unsatisfied { total }) => {
                        if let Some(t) = total {
                            if t != self.inner.len {
                                return Err(self.record_failure(
                                    &to,
                                    RemoteFailure::Transport,
                                    false,
                                    Error::SourceChanged(format!(
                                        "{}: remote file length changed (Content-Range reports total {t}, requested {range})",
                                        active.shown
                                    )),
                                ));
                            }
                        }
                        return Err(self.record_failure(
                            &to,
                            RemoteFailure::Transport,
                            true,
                            Error::Remote(format!(
                                "{}: server returned unsatisfied Content-Range '{cr_raw}' on HTTP 206 for {range}",
                                active.shown
                            )),
                        ));
                    }
                    None => {
                        return Err(self.record_failure(
                            &to,
                            RemoteFailure::Transport,
                            true,
                            Error::Remote(format!(
                                "{}: invalid Content-Range header '{cr_raw}' on HTTP 206 for {range}",
                                active.shown
                            )),
                        ));
                    }
                }
                self.cache_target(active.generation, to.clone(), to_trust);
            } else {
                // Full-file HTTP 200: enforce exact length match with opened file size.
                if let Some(cl_raw) = resp.header("Content-Length") {
                    match cl_raw.trim().parse::<u64>() {
                        Ok(cl) if cl != self.inner.len => {
                            return Err(self.record_failure(
                                &to,
                                RemoteFailure::Transport,
                                false,
                                Error::SourceChanged(format!(
                                    "{}: remote file length changed (HTTP 200 Content-Length reports {cl}, expected {})",
                                    active.shown, self.inner.len
                                )),
                            ));
                        }
                        Ok(_) => {}
                        Err(_) => {
                            return Err(self.record_failure(
                                &to,
                                RemoteFailure::Transport,
                                false,
                                Error::Remote(format!(
                                    "{}: invalid Content-Length header on HTTP 200 for {range}",
                                    active.shown
                                )),
                            ));
                        }
                    }
                } else {
                    expect_exact_eof_check = true;
                }
            }
            let mut body = NotedReader::new(resp.into_reader());
            let read_res = body.read_exact(buf);
            if read_res.is_ok() {
                if expect_exact_eof_check {
                    let mut extra = [0u8; 1];
                    if matches!(body.read(&mut extra), Ok(1)) {
                        self.inner
                            .wire_bytes
                            .fetch_add(body.bytes_read, Ordering::Relaxed);
                        return Err(self.record_failure(
                            &to,
                            RemoteFailure::Transport,
                            false,
                            Error::SourceChanged(format!(
                                "{}: remote file grew beyond {} bytes on HTTP 200 response",
                                active.shown, self.inner.len
                            )),
                        ));
                    }
                } else {
                    drain_keepalive(&mut body);
                }
            }
            self.inner
                .wire_bytes
                .fetch_add(body.bytes_read, Ordering::Relaxed);
            read_res.map_err(|e| {
                let cause = body.failed.as_ref().unwrap_or(&e);
                let kind = classify_io_error(cause);
                self.record_failure(
                    &to,
                    kind,
                    true,
                    Error::Remote(format!(
                        "{}: failed reading range {range} ({})",
                        active.shown, cause
                    )),
                )
            })?;
            Ok(epoch)
        } else {
            Err(self.record_failure(
                &to,
                RemoteFailure::UnexpectedStatus(status),
                false,
                Error::Remote(format!(
                    "{}: requested {range}, got HTTP {status} (server ignored Range header)",
                    active.shown
                )),
            ))
        }
    }

    fn read_at_uncached(
        &self,
        offset: u64,
        buf: &mut [u8],
        deadline: Option<Instant>,
    ) -> Result<u64> {
        loop {
            self.check_deadline(deadline)?;
            let active_gen = self.active_generation();
            let res = retry_remote(
                &self.inner.client.inner.options.retry_delays,
                deadline,
                StepError::retry_after,
                StepError::is_retryable,
                || self.read_at_once(offset, buf),
            );
            match res {
                Ok(epoch) => return Ok(epoch),
                Err(step) => {
                    if matches!(step.err, Error::SourceChanged(_)) {
                        self.invalidate_cache();
                        return Err(step.err);
                    }
                    if step.failover_eligible && self.try_failover(active_gen, deadline)? {
                        continue;
                    }
                    return Err(step.err);
                }
            }
        }
    }

    fn read_at_cached(&self, offset: u64, buf: &mut [u8], deadline: Option<Instant>) -> Result<()> {
        let Some(ref cache_mutex) = self.inner.block_cache else {
            return self.read_at_uncached(offset, buf, deadline).map(|_| ());
        };
        let block_size = self.inner.cache_block_size;
        let block_size_u64 = block_size as u64;
        let first_block = offset / block_size_u64;
        let last_block = (offset + buf.len() as u64 - 1) / block_size_u64;
        let block_count = (last_block - first_block + 1) as usize;

        let mut blocks: Vec<Option<Arc<[u8]>>> = Vec::with_capacity(block_count);
        let mut hits = 0u64;
        {
            let mut cache = cache_mutex.lock().expect("block_cache mutex");
            for blk_idx in first_block..=last_block {
                let hit = cache.get(blk_idx);
                if hit.is_some() {
                    hits += 1;
                }
                blocks.push(hit);
            }
        }
        if hits > 0 {
            self.inner.cache_hits.fetch_add(hits, Ordering::Relaxed);
        }

        // Fetch contiguous runs of missing aligned blocks in a single HTTP request per run.
        let mut i = 0usize;
        while i < blocks.len() {
            if blocks[i].is_some() {
                i += 1;
                continue;
            }
            let run_start = i;
            while i < blocks.len() && blocks[i].is_none() {
                i += 1;
            }
            let run_end = i - 1;
            let first_missing = first_block + run_start as u64;
            let last_missing = first_block + run_end as u64;
            let run_off = first_missing * block_size_u64;
            let run_end_byte = last_missing
                .saturating_add(1)
                .saturating_mul(block_size_u64)
                .min(self.inner.len);
            let run_len = (run_end_byte - run_off) as usize;
            let mut run_buf = vec![0u8; run_len];
            let fetched_epoch = self.read_at_uncached(run_off, &mut run_buf, deadline)?;
            let missing_count = (run_end - run_start + 1) as u64;
            self.inner
                .cache_misses
                .fetch_add(missing_count, Ordering::Relaxed);

            let fetched_blocks: Vec<(u64, Arc<[u8]>)> = if run_start == run_end {
                vec![(first_missing, Arc::<[u8]>::from(run_buf))]
            } else {
                let mut v = Vec::with_capacity(run_end - run_start + 1);
                let mut pos = 0usize;
                for offset_idx in 0..=(run_end - run_start) {
                    let take = block_size.min(run_buf.len() - pos);
                    let arc = Arc::<[u8]>::from(&run_buf[pos..pos + take]);
                    v.push((first_missing + offset_idx as u64, arc));
                    pos += take;
                }
                v
            };

            let current_epoch = self.inner.cache_epoch.load(Ordering::Acquire);
            if fetched_epoch == current_epoch {
                let mut cache = cache_mutex.lock().expect("block_cache mutex");
                for (blk_idx, ref arc) in &fetched_blocks {
                    cache.insert_if_epoch(fetched_epoch, *blk_idx, Arc::clone(arc));
                }
            }
            for (offset_idx, (_, arc)) in fetched_blocks.into_iter().enumerate() {
                blocks[run_start + offset_idx] = Some(arc);
            }
        }

        let mut written = 0usize;
        for (idx, blk_opt) in blocks.into_iter().enumerate() {
            let blk = blk_opt.expect("every requested block fetched or cached");
            let blk_start = (first_block + idx as u64) * block_size_u64;
            let cur_off = offset + written as u64;
            let in_blk_start = (cur_off - blk_start) as usize;
            let remain = buf.len() - written;
            let take = remain.min(blk.len() - in_blk_start);
            buf[written..written + take].copy_from_slice(&blk[in_blk_start..in_blk_start + take]);
            written += take;
        }
        debug_assert_eq!(written, buf.len());
        Ok(())
    }

    fn try_read_range_from_cache(&self, offset: u64, len: usize) -> Option<Vec<u8>> {
        if len == 0 {
            return Some(Vec::new());
        }
        let cache_mutex = self.inner.block_cache.as_ref()?;
        if len > self.inner.cache_max_bytes {
            return None;
        }
        let block_size_u64 = self.inner.cache_block_size as u64;
        let first_block = offset / block_size_u64;
        let last_block = (offset + len as u64 - 1) / block_size_u64;
        let blocks = {
            let mut cache = cache_mutex.lock().expect("block_cache mutex");
            cache.get_all_present(first_block, last_block)?
        };
        self.inner
            .cache_hits
            .fetch_add(blocks.len() as u64, Ordering::Relaxed);
        let mut out = vec![0u8; len];
        let mut written = 0usize;
        for (idx, blk) in blocks.into_iter().enumerate() {
            let blk_start = (first_block + idx as u64) * block_size_u64;
            let cur_off = offset + written as u64;
            let in_blk_start = (cur_off - blk_start) as usize;
            let remain = len - written;
            let take = remain.min(blk.len() - in_blk_start);
            out[written..written + take].copy_from_slice(&blk[in_blk_start..in_blk_start + take]);
            written += take;
        }
        Some(out)
    }

    fn read_at_inner(&self, offset: u64, buf: &mut [u8], deadline: Option<Instant>) -> Result<()> {
        if buf.is_empty() {
            return Ok(());
        }
        let end = offset
            .checked_add(buf.len() as u64)
            .filter(|&e| e <= self.inner.len);
        if end.is_none() {
            let shown = self.describe();
            return Err(Error::format(
                offset,
                format!(
                    "read of {} bytes at byte {offset} runs past end of {shown} ({} bytes)",
                    buf.len(),
                    self.inner.len
                ),
            ));
        }
        self.check_deadline(deadline)?;
        if self.inner.block_cache.is_some() && buf.len() <= self.inner.cache_max_bytes {
            return self.read_at_cached(offset, buf, deadline);
        }
        self.read_at_uncached(offset, buf, deadline).map(|_| ())
    }

    fn fetch_many_once(
        &self,
        ranges: &[(u64, usize)],
    ) -> std::result::Result<MultiOutcome, StepError> {
        let non_empty: Vec<(u64, usize)> =
            ranges.iter().copied().filter(|(_, len)| *len > 0).collect();
        if non_empty.is_empty() {
            return Ok(MultiOutcome::Done(vec![Vec::new(); ranges.len()]));
        }
        if non_empty.len() < ranges.len() {
            let fetched = match self.fetch_many_once(&non_empty)? {
                MultiOutcome::Done(v) => v,
                other => return Ok(other),
            };
            let mut iter = fetched.into_iter();
            return Ok(MultiOutcome::Done(
                ranges
                    .iter()
                    .map(|&(_, len)| {
                        if len == 0 {
                            Vec::new()
                        } else {
                            iter.next().expect("every non-empty range fetched")
                        }
                    })
                    .collect(),
            ));
        }
        if let &[(offset, len)] = ranges {
            let mut buf = vec![0u8; len];
            self.read_at_once(offset, &mut buf)?;
            return Ok(MultiOutcome::Done(vec![buf]));
        }

        let active = self.snapshot_active();
        let asked_total: u64 = ranges.iter().map(|&(_, len)| len as u64).sum();
        if asked_total > self.inner.client.inner.options.max_batch_bytes {
            return Ok(MultiOutcome::TooWide);
        }
        let header = format!(
            "bytes={}",
            ranges
                .iter()
                .map(|&(at, len)| format!("{at}-{}", at + len as u64 - 1))
                .collect::<Vec<_>>()
                .join(",")
        );
        let (to, to_trust, resp) = match self.get_range_once(
            &active,
            &header,
            ranges.len(),
            asked_total,
        ) {
            Ok(ok) => ok,
            Err(fail) => {
                if let Some(t) = status_416_changed_len(&fail.err, self.inner.len) {
                    return Err(self.record_failure(
                            &fail.hop,
                            RemoteFailure::UnexpectedStatus(416),
                            false,
                            Error::SourceChanged(format!(
                                "{}: remote file length changed (HTTP 416 reports total {t}, expected {})",
                                active.shown, self.inner.len
                            )),
                        ));
                }
                if matches!(fail.err, ureq::Error::Status(400 | 416, _)) {
                    return Ok(MultiOutcome::TooMany);
                }
                return Err(self.map_hop_failure(&active.shown, fail));
            }
        };

        let status = resp.status();
        if status == 206 || status == 200 {
            self.check_response_validators(&active, &to, &resp)?;
        }

        let boundary = resp
            .header("Content-Type")
            .and_then(parse_boundary)
            .filter(|_| status == 206);

        let parts: Vec<Part> = match boundary {
            Some(boundary) => {
                let mut body = NotedReader::new(resp.into_reader());
                let parsed = parse_parts(&mut body, &boundary, asked_total);
                self.inner
                    .wire_bytes
                    .fetch_add(body.bytes_read, Ordering::Relaxed);
                match (parsed, body.failed) {
                    (Ok(parts), _) => {
                        for part in &parts {
                            if let Some(t) = part.total {
                                if t != self.inner.len {
                                    return Err(self.record_failure(
                                        &to,
                                        RemoteFailure::Transport,
                                        false,
                                        Error::SourceChanged(format!(
                                            "{}: remote file length changed (multipart Content-Range reports total {t}, expected {})",
                                            active.shown, self.inner.len
                                        )),
                                    ));
                                }
                            }
                        }
                        self.cache_target(active.generation, to.clone(), to_trust);
                        parts
                    }
                    (Err(_), Some(io_err)) => {
                        let kind = classify_io_error(&io_err);
                        return Err(self.record_failure(
                            &to,
                            kind,
                            true,
                            Error::Remote(format!(
                                "{}: connection interrupted during multipart range read ({io_err})",
                                active.shown
                            )),
                        ));
                    }
                    (Err(msg), None) if msg.contains("truncated") => {
                        return Err(self.record_failure(
                            &to,
                            RemoteFailure::Transport,
                            true,
                            Error::Remote(format!("{}: {msg}", active.shown)),
                        ));
                    }
                    (Err(_), None) => return Ok(MultiOutcome::Unsupported),
                }
            }
            None if status == 206 => {
                let Some(cr_raw) = resp.header("Content-Range") else {
                    return Err(self.record_failure(
                        &to,
                        RemoteFailure::Transport,
                        false,
                        Error::Remote(format!(
                            "{}: missing Content-Range header on HTTP 206 multi-range response",
                            active.shown
                        )),
                    ));
                };
                let (offset, length, total) = match parse_content_range(cr_raw) {
                    Some(ContentRange::Span {
                        offset,
                        length,
                        total,
                    }) => (offset, length, total),
                    Some(ContentRange::Unsatisfied { total }) => {
                        if let Some(t) = total {
                            if t != self.inner.len {
                                return Err(self.record_failure(
                                    &to,
                                    RemoteFailure::Transport,
                                    false,
                                    Error::SourceChanged(format!(
                                        "{}: remote file length changed (Content-Range reports total {t}, expected {})",
                                        active.shown, self.inner.len
                                    )),
                                ));
                            }
                        }
                        return Ok(MultiOutcome::Unsupported);
                    }
                    None => {
                        return Err(self.record_failure(
                            &to,
                            RemoteFailure::Transport,
                            true,
                            Error::Remote(format!(
                                "{}: invalid Content-Range header '{cr_raw}' on HTTP 206 multi-range response",
                                active.shown
                            )),
                        ));
                    }
                };
                if length
                    > asked_total
                        .saturating_mul(2)
                        .saturating_add(multipart::MAX_OVERHEAD_BYTES)
                {
                    return Ok(MultiOutcome::TooWide);
                }
                let Ok(len_usize) = usize::try_from(length) else {
                    return Ok(MultiOutcome::TooWide);
                };
                if let Some(t) = total {
                    if t != self.inner.len {
                        return Err(self.record_failure(
                            &to,
                            RemoteFailure::Transport,
                            false,
                            Error::SourceChanged(format!(
                                "{}: remote file length changed (Content-Range reports total {t}, expected {})",
                                active.shown, self.inner.len
                            )),
                        ));
                    }
                }
                let mut bytes = Vec::with_capacity(len_usize.min(1 << 20));
                let mut body = NotedReader::new(resp.into_reader());
                let read_res = body.by_ref().take(length).read_to_end(&mut bytes);
                if read_res.is_ok() && bytes.len() == len_usize {
                    drain_keepalive(&mut body);
                }
                self.inner
                    .wire_bytes
                    .fetch_add(body.bytes_read, Ordering::Relaxed);
                read_res.map_err(|e| {
                    let cause = body.failed.as_ref().unwrap_or(&e);
                    let kind = classify_io_error(cause);
                    self.record_failure(
                        &to,
                        kind,
                        true,
                        Error::Remote(format!(
                            "{}: connection interrupted during coalesced range read ({cause})",
                            active.shown
                        )),
                    )
                })?;
                if bytes.len() != len_usize {
                    return Err(self.record_failure(
                        &to,
                        RemoteFailure::Transport,
                        true,
                        Error::Remote(format!(
                            "{}: coalesced range body truncated (expected {len_usize} bytes, got {})",
                            active.shown,
                            bytes.len()
                        )),
                    ));
                }
                self.cache_target(active.generation, to.clone(), to_trust);
                vec![Part {
                    offset,
                    total,
                    bytes,
                }]
            }
            None => {
                if status == 200 {
                    if let Some(cl) = resp
                        .header("Content-Length")
                        .and_then(|s| s.trim().parse::<u64>().ok())
                    {
                        if cl != self.inner.len {
                            return Err(self.record_failure(
                                &to,
                                RemoteFailure::Transport,
                                false,
                                Error::SourceChanged(format!(
                                    "{}: remote file length changed (HTTP 200 Content-Length reports {cl}, expected {})",
                                    active.shown, self.inner.len
                                )),
                            ));
                        }
                    }
                    // Apache/nginx `MaxRanges` frequently answers `200 OK` when a Range header
                    // exceeds its span limit; step down (`64 -> 16`) before disabling multipart.
                    if ranges.len() > 16 {
                        return Ok(MultiOutcome::TooMany);
                    }
                }
                return Ok(MultiOutcome::Unsupported);
            }
        };

        // Pass 1: locate the covering part for every requested range and count references per part.
        let mut matches: Vec<(usize, usize, usize)> = Vec::with_capacity(ranges.len());
        let mut part_uses = vec![0usize; parts.len()];
        for &(at, len) in ranges {
            let found = parts.iter().enumerate().find_map(|(pi, p)| {
                let start = usize::try_from(at.checked_sub(p.offset)?).ok()?;
                let end = start.checked_add(len)?;
                (end <= p.bytes.len()).then_some((pi, start, end))
            });
            let Some((pi, start, end)) = found else {
                return Ok(MultiOutcome::Unsupported);
            };
            part_uses[pi] += 1;
            matches.push((pi, start, end));
        }

        // Pass 2: move `part.bytes` directly without cloning when a range uniquely matches a part.
        let mut slots: Vec<Option<Vec<u8>>> = parts.into_iter().map(|p| Some(p.bytes)).collect();
        let mut out = Vec::with_capacity(ranges.len());
        for (pi, start, end) in matches {
            let len_of_part = slots[pi].as_ref().expect("part still present").len();
            if part_uses[pi] == 1 && start == 0 && end == len_of_part {
                out.push(slots[pi].take().expect("uniquely matched part"));
            } else {
                let bytes = slots[pi].as_ref().expect("shared part still present");
                out.push(bytes[start..end].to_vec());
            }
        }
        Ok(MultiOutcome::Done(out))
    }

    fn fetch_many(
        &self,
        ranges: &[(u64, usize)],
        deadline: Option<Instant>,
    ) -> Result<MultiOutcome> {
        loop {
            self.check_deadline(deadline)?;
            let active_gen = self.active_generation();
            let res = retry_remote(
                &self.inner.client.inner.options.retry_delays,
                deadline,
                StepError::retry_after,
                StepError::is_retryable,
                || self.fetch_many_once(ranges),
            );
            match res {
                Ok(outcome) => return Ok(outcome),
                Err(step) => {
                    if matches!(step.err, Error::SourceChanged(_)) {
                        self.invalidate_cache();
                        return Err(step.err);
                    }
                    if step.failover_eligible && self.try_failover(active_gen, deadline)? {
                        continue;
                    }
                    return Err(step.err);
                }
            }
        }
    }

    fn one_at_a_time(
        &self,
        ranges: &[(u64, usize)],
        deadline: Option<Instant>,
    ) -> Result<Vec<Vec<u8>>> {
        let coalesced = joined(ranges, self.inner.client.inner.options.join_gap);
        let chunks = run_concurrent(
            &coalesced,
            self.inner.client.inner.options.max_concurrency,
            |&(at, len)| {
                let mut buf = vec![0u8; len];
                self.read_at_inner(at, &mut buf, deadline).map(|()| buf)
            },
        )
        .into_iter()
        .collect::<Result<Vec<Vec<u8>>>>()?;

        // Pass 1: locate covering coalesced span for each requested range and count references.
        let mut mapping: Vec<Option<(usize, usize, usize)>> = Vec::with_capacity(ranges.len());
        let mut chunk_uses = vec![0usize; coalesced.len()];
        for &(at, len) in ranges {
            if len == 0 {
                mapping.push(None);
                continue;
            }
            let ci = coalesced
                .partition_point(|&(s, _)| s <= at)
                .checked_sub(1)
                .expect("every requested range lies inside a coalesced span");
            let from = (at - coalesced[ci].0) as usize;
            chunk_uses[ci] += 1;
            mapping.push(Some((ci, from, from + len)));
        }

        // Pass 2: move `chunk` directly without cloning when a range uniquely matches a span.
        let mut slots: Vec<Option<Vec<u8>>> = chunks.into_iter().map(Some).collect();
        let mut out = Vec::with_capacity(ranges.len());
        for entry in mapping {
            match entry {
                None => out.push(Vec::new()),
                Some((ci, from, end)) => {
                    let span_len = slots[ci].as_ref().expect("chunk still present").len();
                    if chunk_uses[ci] == 1 && from == 0 && end == span_len {
                        out.push(slots[ci].take().expect("uniquely matched chunk"));
                    } else {
                        let bytes = slots[ci].as_ref().expect("shared chunk still present");
                        out.push(bytes[from..end].to_vec());
                    }
                }
            }
        }
        Ok(out)
    }

    fn fallback_one_at_a_time(
        &self,
        ranges: &[(u64, usize)],
        deadline: Option<Instant>,
    ) -> Result<Vec<Vec<u8>>> {
        self.inner
            .multipart_fallbacks
            .fetch_add(1, Ordering::Relaxed);
        let requested_bytes: u64 = ranges.iter().map(|&(_, len)| len as u64).sum();
        let url = self
            .inner
            .active
            .lock()
            .expect("active mutex")
            .cached_target
            .hop
            .sanitized();
        self.inner.client.emit(RemoteEvent::MultipartFallback {
            url,
            range_count: ranges.len(),
            requested_bytes,
        });
        self.one_at_a_time(ranges, deadline)
    }

    fn read_ranges_uncached(
        &self,
        ranges: &[(u64, usize)],
        deadline: Option<Instant>,
    ) -> Result<Vec<Vec<u8>>> {
        if ranges.len() <= 1 {
            return self.one_at_a_time(ranges, deadline);
        }
        let limit = self.inner.spans.load(Ordering::Relaxed);
        if limit <= 1 {
            return if self.inner.client.inner.options.max_ranges_per_request > 1 {
                self.fallback_one_at_a_time(ranges, deadline)
            } else {
                self.one_at_a_time(ranges, deadline)
            };
        }

        let batches = chunk_ranges(
            ranges,
            limit,
            self.inner.client.inner.options.max_batch_bytes,
        );
        let answers = run_concurrent(
            &batches,
            self.inner.client.inner.options.max_concurrency,
            |batch| self.fetch_many(batch, deadline),
        );
        let mut out: Vec<Option<Vec<u8>>> = Vec::with_capacity(ranges.len());
        let mut too_many_missing: Vec<usize> = Vec::new();
        let (mut max_too_many, mut saw_unsupported) = (0usize, false);
        for (batch, answer) in batches.iter().zip(answers) {
            let base = out.len();
            match answer? {
                MultiOutcome::Done(read) => out.extend(read.into_iter().map(Some)),
                MultiOutcome::TooMany => {
                    max_too_many = max_too_many.max(batch.len());
                    too_many_missing.extend(base..base + batch.len());
                    out.extend(batch.iter().map(|_| None));
                }
                MultiOutcome::TooWide => out.extend(batch.iter().map(|_| None)),
                MultiOutcome::Unsupported => {
                    saw_unsupported = true;
                    out.extend(batch.iter().map(|_| None));
                }
            }
        }
        if saw_unsupported {
            self.inner.spans.store(1, Ordering::Relaxed);
        } else if !too_many_missing.is_empty() {
            self.step_down_missing(ranges, max_too_many, &too_many_missing, &mut out, deadline)?;
        }
        let remaining: Vec<usize> = (0..ranges.len()).filter(|&i| out[i].is_none()).collect();
        if !remaining.is_empty() {
            let asked: Vec<(u64, usize)> = remaining.iter().map(|&i| ranges[i]).collect();
            for (idx, bytes) in remaining
                .into_iter()
                .zip(self.fallback_one_at_a_time(&asked, deadline)?)
            {
                out[idx] = Some(bytes);
            }
        }
        Ok(out
            .into_iter()
            .map(|slot| slot.expect("every requested range filled"))
            .collect())
    }

    fn step_down_missing(
        &self,
        ranges: &[(u64, usize)],
        max_failed: usize,
        missing: &[usize],
        out: &mut [Option<Vec<u8>>],
        deadline: Option<Instant>,
    ) -> Result<()> {
        let max_batch_bytes = self.inner.client.inner.options.max_batch_bytes;
        let mut pending: Vec<usize> = missing.to_vec();
        let mut failed_cap = max_failed;
        let mut saw_non_too_many = false;

        for step in STEP_DOWNS {
            if step >= failed_cap || pending.len() <= 1 {
                continue;
            }
            self.check_deadline(deadline)?;
            let probe_chunks = chunk_indices(&pending, ranges, step, max_batch_bytes);
            let probe_idxs = probe_chunks[0];
            if probe_idxs.len() >= failed_cap {
                continue;
            }
            let probe: Vec<(u64, usize)> = probe_idxs.iter().map(|&i| ranges[i]).collect();
            match self.fetch_many(&probe, deadline)? {
                MultiOutcome::Done(read) => {
                    self.inner.spans.fetch_min(step, Ordering::Relaxed);
                    for (&idx, bytes) in probe_idxs.iter().zip(read) {
                        out[idx] = Some(bytes);
                    }
                    let rest = &pending[probe_idxs.len()..];
                    if rest.is_empty() {
                        return Ok(());
                    }
                    let chunks = chunk_indices(rest, ranges, step, max_batch_bytes);
                    let sub_answers = run_concurrent(
                        &chunks,
                        self.inner.client.inner.options.max_concurrency,
                        |idxs| {
                            let sub: Vec<(u64, usize)> = idxs.iter().map(|&i| ranges[i]).collect();
                            self.fetch_many(&sub, deadline)
                        },
                    );
                    let mut saw_unsupported = false;
                    let mut next_too_many = Vec::new();
                    let mut next_max_too_many = 0usize;
                    for (idxs, answer) in chunks.iter().zip(sub_answers) {
                        match answer? {
                            MultiOutcome::Done(bytes) => {
                                for (&idx, b) in idxs.iter().zip(bytes) {
                                    out[idx] = Some(b);
                                }
                            }
                            MultiOutcome::Unsupported => saw_unsupported = true,
                            MultiOutcome::TooMany => {
                                next_max_too_many = next_max_too_many.max(idxs.len());
                                next_too_many.extend_from_slice(idxs);
                            }
                            MultiOutcome::TooWide => {
                                saw_non_too_many = true;
                            }
                        }
                    }
                    if saw_unsupported {
                        self.inner.spans.store(1, Ordering::Relaxed);
                        return Ok(());
                    }
                    if next_too_many.is_empty() {
                        return Ok(());
                    }
                    pending = next_too_many;
                    failed_cap = next_max_too_many;
                }
                MultiOutcome::TooMany => {
                    failed_cap = failed_cap.min(probe_idxs.len());
                    continue;
                }
                MultiOutcome::TooWide => {
                    saw_non_too_many = true;
                    break;
                }
                MultiOutcome::Unsupported => {
                    self.inner.spans.store(1, Ordering::Relaxed);
                    return Ok(());
                }
            }
        }
        if pending.len() > 1 && !saw_non_too_many {
            self.inner.spans.store(1, Ordering::Relaxed);
        }
        Ok(())
    }
}

impl ByteSource for RemoteFile {
    fn len(&self) -> u64 {
        self.inner.len
    }

    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<()> {
        let deadline = self.inner.client.operation_deadline();
        let res = self.read_at_inner(offset, buf, deadline);
        if res.is_ok() {
            self.clear_last_failure();
        }
        res
    }

    fn describe(&self) -> String {
        self.inner
            .active
            .lock()
            .expect("active mutex")
            .shown
            .clone()
    }

    fn read_ranges(&self, ranges: &[(u64, usize)]) -> Result<Vec<Vec<u8>>> {
        if ranges.is_empty() {
            return Ok(Vec::new());
        }
        let deadline = self.inner.client.operation_deadline();
        for &(offset, len) in ranges {
            if offset
                .checked_add(len as u64)
                .is_none_or(|e| e > self.inner.len)
            {
                let shown = self.describe();
                return Err(Error::format(
                    offset,
                    format!(
                        "read of {len} bytes at byte {offset} runs past end of {shown} ({} bytes)",
                        self.inner.len
                    ),
                ));
            }
        }
        if self.inner.block_cache.is_some() {
            if let &[(offset, len)] = ranges {
                let mut buf = vec![0u8; len];
                let res = self.read_at_inner(offset, &mut buf, deadline);
                if res.is_ok() {
                    self.clear_last_failure();
                }
                return res.map(|()| vec![buf]);
            }
            let mut slots: Vec<Option<Vec<u8>>> = Vec::with_capacity(ranges.len());
            let mut missing_indices = Vec::new();
            for (idx, &(offset, len)) in ranges.iter().enumerate() {
                if let Some(hit) = self.try_read_range_from_cache(offset, len) {
                    slots.push(Some(hit));
                } else {
                    slots.push(None);
                    missing_indices.push(idx);
                }
            }
            if missing_indices.is_empty() {
                self.clear_last_failure();
                return Ok(slots
                    .into_iter()
                    .map(|s| s.expect("all ranges satisfied from block cache"))
                    .collect());
            }
            let missing_ranges: Vec<(u64, usize)> =
                missing_indices.iter().map(|&i| ranges[i]).collect();
            let fetched = self.read_ranges_uncached(&missing_ranges, deadline)?;
            for (idx, data) in missing_indices.into_iter().zip(fetched) {
                slots[idx] = Some(data);
            }
            self.clear_last_failure();
            return Ok(slots
                .into_iter()
                .map(|s| s.expect("every requested range filled"))
                .collect());
        }
        let res = self.read_ranges_uncached(ranges, deadline);
        if res.is_ok() {
            self.clear_last_failure();
        }
        res
    }
}

/// Unified [`ByteSource`] representing either a local filesystem file or a remote HTTPS/WebDAV/WLCG
/// file.
pub enum AnySource {
    Local(LocalFile),
    Remote(RemoteFile),
}

impl AnySource {
    /// Open a local filesystem path, `file://` URL, or remote `root://`/`davs://`/`https://`/`http://`
    /// URL using default [`RemoteOptions`].
    pub fn open(location: &str) -> Result<Self> {
        if is_remote_url(location) {
            Ok(Self::Remote(RemoteFile::open(location)?))
        } else if let Some(local) = strip_file_url(location) {
            Ok(Self::Local(LocalFile::open(local)?))
        } else {
            Ok(Self::Local(LocalFile::open(Path::new(location))?))
        }
    }

    /// Open a local path or remote URL, reusing `client` (and its TLS connection pool + loaded
    /// VOMS proxy) when `location` is remote.
    pub fn open_with(location: &str, client: &RemoteClient) -> Result<Self> {
        if is_remote_url(location) {
            Ok(Self::Remote(client.open(location)?))
        } else if let Some(local) = strip_file_url(location) {
            Ok(Self::Local(LocalFile::open(local)?))
        } else {
            Ok(Self::Local(LocalFile::open(Path::new(location))?))
        }
    }

    /// Open a batch of local paths and/or remote URLs, constructing at most one [`RemoteClient`]
    /// if any input is remote.
    pub fn open_many<S: AsRef<str>>(locations: &[S], options: &RemoteOptions) -> Result<Vec<Self>> {
        let client = if locations.iter().any(|loc| is_remote_url(loc.as_ref())) {
            Some(RemoteClient::new(options.clone())?)
        } else {
            None
        };
        let mut out = Vec::with_capacity(locations.len());
        for loc in locations {
            let s = loc.as_ref();
            if let Some(ref c) = client {
                out.push(Self::open_with(s, c)?);
            } else if let Some(local) = strip_file_url(s) {
                out.push(Self::Local(LocalFile::open(local)?));
            } else {
                out.push(Self::Local(LocalFile::open(Path::new(s))?));
            }
        }
        Ok(out)
    }
}

impl ByteSource for AnySource {
    fn len(&self) -> u64 {
        match self {
            Self::Local(f) => f.len(),
            Self::Remote(f) => f.len(),
        }
    }

    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<()> {
        match self {
            Self::Local(f) => f.read_at(offset, buf),
            Self::Remote(f) => f.read_at(offset, buf),
        }
    }

    fn describe(&self) -> String {
        match self {
            Self::Local(f) => f.describe(),
            Self::Remote(f) => f.describe(),
        }
    }

    fn read_ranges(&self, ranges: &[(u64, usize)]) -> Result<Vec<Vec<u8>>> {
        match self {
            Self::Local(f) => f.read_ranges(ranges),
            Self::Remote(f) => f.read_ranges(ranges),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolves_wlcg_root_doors_and_normalizes_slashes() {
        let fnal =
            resolve_url("root://cmseos.fnal.gov//store/user/alice/events.root", None).unwrap();
        assert_eq!(fnal.scheme, RemoteScheme::Root);
        assert_eq!(
            fnal.url,
            "https://cmseos.fnal.gov:9000/store/user/alice/events.root"
        );
        assert_eq!(fnal.site.as_deref(), Some("fnal.gov"));
        assert!(fnal.is_wlcg_door);

        let eoscms = resolve_url("root://eoscms.cern.ch:1094//eos/cms/store/a.root", None).unwrap();
        assert_eq!(
            eoscms.url,
            "https://eoscms.cern.ch:443/eos/cms/store/a.root"
        );
        assert_eq!(eoscms.site.as_deref(), Some("cern.ch"));

        let opendata =
            resolve_url("root://eospublic.cern.ch/eos/opendata/cms/DY.root", None).unwrap();
        assert_eq!(
            opendata.url,
            "https://eospublic.cern.ch:443/eos/opendata/cms/DY.root"
        );

        // `#` inside root:// path must NOT truncate the path.
        let with_hash =
            resolve_url("root://cmseos.fnal.gov//store/dir/file#1.root?k=v", None).unwrap();
        assert_eq!(
            with_hash.url,
            "https://cmseos.fnal.gov:9000/store/dir/file%231.root?k=v"
        );
        assert!(with_hash.original.contains("file%231.root"));
        assert!(!with_hash.original.contains("k=v"));

        // Mixed-case `Https://` and `Davs://` door_override accepted.
        let overridden = resolve_url(
            "root://custom.invalid//store/x.root",
            Some("Https://localhost:8443"),
        )
        .unwrap();
        assert_eq!(overridden.url, "https://localhost:8443/store/x.root");
        assert!(!overridden.is_wlcg_door);

        let overridden_davs = resolve_url(
            "root://custom.invalid//store/x.root",
            Some("Davs://localhost:8443/"),
        )
        .unwrap();
        assert_eq!(overridden_davs.url, "https://localhost:8443/store/x.root");

        // Userinfo rejected on http, https, root, davs, and door_override (never echoes secret).
        for bad in [
            "http://alice:supersecret@127.0.0.1:8080/a.root",
            "https://alice:supersecret@example.org/a.root",
            "https://@example.org/a.root",
            "root://alice:supersecret@cmseos.fnal.gov//store/a.root",
            "davs://alice:supersecret@eoscms.cern.ch/eos/a.root",
        ] {
            let err = resolve_url(bad, None).unwrap_err().to_string();
            assert!(!err.contains("supersecret"), "secret leaked: {err}");
        }
        let ov_err = resolve_url(
            "root://custom.invalid//store/x.root",
            Some("https://user:supersecret@localhost:8443"),
        )
        .unwrap_err()
        .to_string();
        assert!(!ov_err.contains("supersecret"), "secret leaked: {ov_err}");

        // Port 0 and backslash rejected.
        assert!(resolve_url("https://example.org:0/a.root", None).is_err());
        assert!(resolve_url("https://evil.com\\@eoscms.cern.ch/a.root", None).is_err());
        assert!(resolve_url(
            "root://custom.invalid//store/x.root",
            Some("https://localhost:0")
        )
        .is_err());

        let unknown =
            resolve_url("root://cms-xrd-global.cern.ch//store/mc/a.root", None).unwrap_err();
        let msg = unknown.to_string();
        assert!(
            msg.contains("cms-xrd-global.cern.ch") && msg.contains("WLCG CRIC"),
            "{msg}"
        );
    }

    #[test]
    fn resolves_davs_https_http_and_sanitizes_tokens() {
        let davs = resolve_url(
            "davs://eoscms.cern.ch:443/eos/cms/file.root?auth=secret",
            None,
        )
        .unwrap();
        assert_eq!(
            davs.url,
            "https://eoscms.cern.ch:443/eos/cms/file.root?auth=secret"
        );
        assert_eq!(davs.original, "davs://eoscms.cern.ch:443/eos/cms/file.root");
        assert!(davs.is_wlcg_door);

        // Unlisted arbitrary davs:// and CERN user-app zones are NOT WLCG doors.
        let arbitrary_davs = resolve_url("davs://evil.example/data/file.root", None).unwrap();
        assert!(!arbitrary_davs.is_wlcg_door);
        let cern_user_app = resolve_url("davs://myuser.web.cern.ch/data/file.root", None).unwrap();
        assert!(!cern_user_app.is_wlcg_door);

        let public_https =
            resolve_url("https://example.org/data/file.root?token=abc", None).unwrap();
        assert_eq!(public_https.original, "https://example.org/data/file.root");
        assert!(!public_https.is_wlcg_door);

        let http = resolve_url("http://127.0.0.1:8080/a.root", None).unwrap();
        assert_eq!(http.scheme, RemoteScheme::Http);
        assert!(!http.is_wlcg_door);

        assert_eq!(
            sanitize_url("https://user:pass@host.cern.ch:443/p/f.root?sig=123#top"),
            "https://host.cern.ch:443/p/f.root"
        );
    }

    #[test]
    fn hop_resolve_location_table_rejects_hostile_inputs() {
        let base = Hop::parse_http("https://cmseos.fnal.gov:9000/store/dir/a.root").unwrap();

        // Valid relative and absolute HTTP(S) locations.
        let rel = base.resolve_location("b.root?tok=1#frag").unwrap();
        assert_eq!(
            rel.as_str(),
            "https://cmseos.fnal.gov:9000/store/dir/b.root?tok=1"
        );
        let root_rel = base.resolve_location("/other/c.root").unwrap();
        assert_eq!(
            root_rel.as_str(),
            "https://cmseos.fnal.gov:9000/other/c.root"
        );
        let proto_rel = base
            .resolve_location("//cmsdcadisk01.fnal.gov:1094/store/a.root")
            .unwrap();
        assert_eq!(
            proto_rel.as_str(),
            "https://cmsdcadisk01.fnal.gov:1094/store/a.root"
        );
        let query_rel = base.resolve_location("?sig=xyz").unwrap();
        assert_eq!(
            query_rel.as_str(),
            "https://cmseos.fnal.gov:9000/store/dir/a.root?sig=xyz"
        );

        // Hostile / malformed locations must all be rejected cleanly.
        let hostile = [
            "",
            "https://evil.example\\@cmseos.fnal.gov:9000/a.root",
            "https://cmseos.fnal.gov:9000\\@evil.example/a.root",
            "/\\evil.example/a.root",
            "\\\\evil.example/a.root",
            "https://evil.example/a b.root",
            "https://evil.example/a\r\nX-Inject: 1",
            "https://evil.example/a\t.root",
            "https://evil.example/a\0.root",
            "https://user:pass@cmseos.fnal.gov:9000/a.root",
            "https://:pass@cmseos.fnal.gov:9000/a.root",
            "https://@cmseos.fnal.gov:9000/a.root",
            "//user@cmseos.fnal.gov:9000/a.root",
            "https://cmseos.fnal.gov:0/a.root",
            "http://127.0.0.1:0/a.root",
            "file:///etc/passwd",
            "ftp://example.invalid/a.root",
            "javascript:alert(1)",
            "data:text/plain,hello",
        ];
        for loc in hostile {
            let err = base.resolve_location(loc).unwrap_err();
            assert!(
                !is_retryable_ureq(&err, true),
                "hostile Location {loc:?} must be non-retryable"
            );
        }
    }

    #[test]
    fn trust_scope_isolates_credentials_on_cross_site_and_http_redirects() {
        let hop = |s: &str| Hop::parse_http(s).unwrap();
        let fnal = resolve_url("root://cmseos.fnal.gov//store/a.root", None).unwrap();
        let scope = TrustScope::from_resolved(&fnal, true, vec![]);

        // Exact initial HTTPS origin allows both proxy and custom headers.
        assert!(scope.allows_proxy(&hop("https://cmseos.fnal.gov:9000/store/b.root")));
        assert!(scope.allows_headers(&hop("https://cmseos.fnal.gov:9000/store/b.root")));

        // Same-site disk server redirect keeps proxy cert, but drops custom headers by default!
        assert!(scope.allows_proxy(&hop(
            "https://cmsdcadisk01.fnal.gov:1094/store/a.root?tok=1"
        )));
        assert!(!scope.allows_headers(&hop(
            "https://cmsdcadisk01.fnal.gov:1094/store/a.root?tok=1"
        )));

        // Explicit `header_origins` opt-in permits custom headers on that exact origin.
        let opt_in_scope = TrustScope::from_resolved(
            &fnal,
            true,
            vec![Origin::parse("https://cmsdcadisk01.fnal.gov:1094").unwrap()],
        );
        assert!(opt_in_scope.allows_headers(&hop(
            "https://cmsdcadisk01.fnal.gov:1094/store/a.root?tok=1"
        )));
        assert!(
            !opt_in_scope.allows_headers(&hop("https://cmsdcadisk01.fnal.gov:8443/store/a.root"))
        );

        // Another listed WLCG door stays trusted for proxy; unlisted host/port does NOT!
        assert!(scope.allows_proxy(&hop("https://eoscms.cern.ch:443/eos/a.root")));
        assert!(!scope.allows_proxy(&hop("https://unlisted.cern.ch:12345/eos/a.root")));

        // CERN user-app / multi-tenant sub-zones NEVER inherit cern.ch site trust!
        let cern = resolve_url("root://eoscms.cern.ch//eos/cms/a.root", None).unwrap();
        let cern_scope = TrustScope::from_resolved(&cern, true, vec![]);
        assert!(!cern_scope.allows_proxy(&hop("https://attacker.web.cern.ch/a.root")));
        assert!(!cern_scope.allows_proxy(&hop("https://attacker.app.cern.ch/a.root")));

        // Non-WLCG host with explicit proxy must NEVER forward proxy to a WLCG door or sibling host!
        let corp = resolve_url("https://private.corp.example/a.root", None).unwrap();
        assert!(!corp.is_wlcg_door);
        let corp_scope = TrustScope::from_resolved(&corp, true, vec![]);
        assert!(corp_scope.allows_proxy(&hop("https://private.corp.example/b.root")));
        assert!(!corp_scope.allows_proxy(&hop("https://eoscms.cern.ch:443/eos/a.root")));
        assert!(!corp_scope.allows_proxy(&hop("https://other.corp.example/a.root")));

        // Shared-zone multi-operator hosts (opensciencegrid.org) never cross-trust each other!
        let osg = resolve_url(
            "davs://site-a.sites.opensciencegrid.org:1094/store/a.root",
            None,
        )
        .unwrap();
        let osg_scope = TrustScope::from_resolved(&osg, true, vec![]);
        assert!(osg_scope.allows_proxy(&hop(
            "https://site-a.sites.opensciencegrid.org:1094/store/a.root"
        )));
        assert!(!osg_scope.allows_proxy(&hop(
            "https://site-b.sites.opensciencegrid.org:1094/store/a.root"
        )));

        // Commercial cloud / multi-tenant hosts never cross-trust each other!
        let s3 = resolve_url("https://bucket-a.s3.amazonaws.com/a.root", None).unwrap();
        let s3_scope = TrustScope::from_resolved(&s3, true, vec![]);
        assert!(!s3_scope.allows_proxy(&hop("https://bucket-b.s3.amazonaws.com/a.root")));
        assert!(!s3_scope.allows_headers(&hop("https://bucket-b.s3.amazonaws.com/a.root")));
        assert!(!wlcg_doors::same_site(
            &wlcg_doors::snapshot().doors,
            "bucket-a.s3.amazonaws.com",
            443,
            "bucket-b.s3.amazonaws.com",
            443
        ));

        // Commercial cloud or unrelated domain is NOT trusted for proxy creds or custom headers.
        assert!(!scope.allows_proxy(&hop(
            "https://bucket.s3.amazonaws.com/a.root?X-Amz-Signature=1"
        )));
        assert!(!scope.allows_headers(&hop(
            "https://bucket.s3.amazonaws.com/a.root?X-Amz-Signature=1"
        )));
        assert!(!scope.allows_proxy(&hop("https://evil.example.com/a.root")));

        // Plain HTTP is NEVER trusted for proxy creds or default custom headers.
        assert!(!scope.allows_proxy(&hop("http://cmsdcadisk01.fnal.gov:1094/store/a.root")));
        let http_init = resolve_url("http://127.0.0.1:8080/a.root", None).unwrap();
        let http_scope = TrustScope::from_resolved(&http_init, false, vec![]);
        assert!(!http_scope.allows_headers(&hop("http://127.0.0.1:8080/a.root")));

        // Public HTTPS host never gets auto proxy creds, but allows headers on exact initial origin.
        let public = resolve_url("https://example.org/data/a.root", None).unwrap();
        let pub_scope = TrustScope::from_resolved(&public, false, vec![]);
        assert!(!pub_scope.allows_proxy(&hop("https://example.org/data/a.root")));
        assert!(pub_scope.allows_headers(&hop("https://example.org/data/a.root")));
        assert!(!pub_scope.allows_headers(&hop("https://example.org:8443/data/a.root")));
    }

    #[test]
    fn header_validation_redacts_secrets_and_transport_redacts_bad_header() {
        let err = validate_header("Authorization", "Bearer TOP_SECRET_TOKEN\r\nX-Evil: 1")
            .unwrap_err()
            .to_string();
        assert!(err.contains("Authorization"), "{err}");
        assert!(!err.contains("TOP_SECRET_TOKEN"), "secret leaked: {err}");
        assert!(!err.contains("X-Evil"), "injected header leaked: {err}");

        assert!(validate_header("", "value").is_err());
        assert!(validate_header("Bad Name", "SECRET_VAL").is_err());
        let name_err = validate_header("Bad\r\nName", "SECRET_VAL")
            .unwrap_err()
            .to_string();
        assert!(!name_err.contains("SECRET_VAL"), "{name_err}");
        assert!(validate_header("X-Auth-Token", "valid-token_123").is_ok());

        // `describe_transport` strips case-insensitive `: HTTP` and URLs with query tokens.
        assert_eq!(
            sanitize_transport_text("connect failed: HTTP://host/a?token=secret123"),
            "connect failed"
        );
        let cleaned = sanitize_transport_text("failed reaching HTTPS://user:pw@host/a?tok=secret");
        assert!(!cleaned.contains("secret"), "{cleaned}");
        assert!(!cleaned.contains("pw"), "{cleaned}");
    }

    #[test]
    fn parses_retry_after_and_bounds_jitter() {
        assert_eq!(parse_retry_after("5", 1_000), Some(Duration::from_secs(5)));
        assert_eq!(
            parse_retry_after("3600", 1_000),
            Some(MAX_RETRY_AFTER),
            "Retry-After must be capped"
        );
        // 2026-01-01T00:00:30Z minus 2026-01-01T00:00:00Z == 30s
        let base_unix = civil_to_epoch_days(2026, 1, 1).unwrap() * 86_400;
        assert_eq!(
            parse_retry_after("Thu, 01 Jan 2026 00:00:30 GMT", base_unix),
            Some(Duration::from_secs(30))
        );
        assert_eq!(
            parse_retry_after("Thu, 01 Jan 2026 00:00:00 GMT", base_unix + 10),
            Some(Duration::ZERO)
        );
        assert_eq!(parse_retry_after("not-a-date", base_unix), None);

        assert_eq!(jitter_duration(Duration::ZERO), Duration::ZERO);
        let base = Duration::from_millis(1000);
        for _ in 0..32 {
            let j = jitter_duration(base);
            assert!(
                j >= Duration::from_millis(750) && j <= Duration::from_millis(1250),
                "jitter out of bounds: {j:?}"
            );
        }
    }

    #[test]
    fn parses_adler32_digest_header() {
        assert_eq!(
            parse_adler32_digest("adler32=3DA0195").as_deref(),
            Some("03da0195")
        );
        assert_eq!(
            parse_adler32_digest("sha256=abc, ADLER32=00ff12ab").as_deref(),
            Some("00ff12ab")
        );
        assert_eq!(parse_adler32_digest("md5=1234"), None);
        assert_eq!(parse_adler32_digest("adler32=+1234"), None);
        assert_eq!(parse_adler32_digest("adler32="), None);
        assert_eq!(parse_adler32_digest("adler32=123456789"), None);
    }

    #[test]
    fn classifies_ureq_errors_and_retryability() {
        let status = |code: u16, loc: Option<&str>| -> ureq::Error {
            let raw = match loc {
                Some(l) => {
                    format!("HTTP/1.1 {code} Test\r\nLocation: {l}\r\nContent-Length: 0\r\n\r\n")
                }
                None => format!("HTTP/1.1 {code} Test\r\nContent-Length: 0\r\n\r\n"),
            };
            let resp: ureq::Response = raw.parse().unwrap();
            ureq::Error::Status(code, resp)
        };

        for code in [404, 410] {
            let e = status(code, None);
            assert_eq!(classify_ureq_error(&e, false), RemoteFailure::NotFound);
            assert!(!is_retryable_ureq(&e, false));
        }

        let e401 = status(401, None);
        assert_eq!(
            classify_ureq_error(&e401, true),
            RemoteFailure::Unauthorized
        );
        assert!(!is_retryable_ureq(&e401, true));

        let e403 = status(403, None);
        assert_eq!(
            classify_ureq_error(&e403, false),
            RemoteFailure::Forbidden { used_proxy: false }
        );
        assert!(!is_retryable_ureq(&e403, false));
        assert_eq!(
            classify_ureq_error(&e403, true),
            RemoteFailure::Forbidden { used_proxy: true }
        );
        assert!(is_retryable_ureq(&e403, true));

        for code in [408, 429, 500, 502, 503, 504] {
            let e = status(code, None);
            assert_eq!(
                classify_ureq_error(&e, false),
                RemoteFailure::RetryableStatus(code)
            );
            assert!(is_retryable_ureq(&e, false));
        }

        // 501, 505, and 412 MUST NOT be retried!
        for code in [412, 501, 505] {
            let e = status(code, None);
            assert_eq!(
                classify_ureq_error(&e, false),
                RemoteFailure::UnexpectedStatus(code)
            );
            assert!(!is_retryable_ureq(&e, false));
            assert!(!is_retryable_ureq(&e, true));
        }

        let e307_loc = status(307, Some("https://disk.example/a"));
        assert_eq!(
            classify_ureq_error(&e307_loc, false),
            RemoteFailure::RetryableStatus(307)
        );
        assert!(is_retryable_ureq(&e307_loc, false));

        let e307_noloc = status(307, None);
        assert_eq!(
            classify_ureq_error(&e307_noloc, false),
            RemoteFailure::UnexpectedStatus(307)
        );
        assert!(!is_retryable_ureq(&e307_noloc, false));

        let e304 = status(304, Some("https://disk.example/a"));
        assert_eq!(
            classify_ureq_error(&e304, false),
            RemoteFailure::UnexpectedStatus(304)
        );
        assert!(!is_retryable_ureq(&e304, false));

        let e405 = status(405, None);
        assert_eq!(
            classify_ureq_error(&e405, false),
            RemoteFailure::UnexpectedStatus(405)
        );
        assert!(!is_retryable_ureq(&e405, false));

        // PlainHttpRedirect preserves origin only and is non-retryable.
        let plain_err: ureq::Error =
            std::io::Error::other(PlainHttpRedirect("http://disk.example:1094".into())).into();
        assert_eq!(
            classify_ureq_error(&plain_err, true),
            RemoteFailure::PlainHttpRedirect {
                origin: "http://disk.example:1094".into()
            }
        );
        assert!(!is_retryable_ureq(&plain_err, true));

        // DisallowedRedirectScheme and InvalidRedirectLocation are non-retryable Transport.
        let bad_scheme_err: ureq::Error =
            std::io::Error::other(DisallowedRedirectScheme("file".into())).into();
        assert_eq!(
            classify_ureq_error(&bad_scheme_err, true),
            RemoteFailure::Transport
        );
        assert!(!is_retryable_ureq(&bad_scheme_err, true));

        let bad_loc_err: ureq::Error =
            std::io::Error::other(InvalidRedirectLocation("invalid port".into())).into();
        assert_eq!(
            classify_ureq_error(&bad_loc_err, true),
            RemoteFailure::Transport
        );
        assert!(!is_retryable_ureq(&bad_loc_err, true));

        // TimedOut IO error classifies as Timeout and is retryable.
        let timeout_err: ureq::Error =
            std::io::Error::new(std::io::ErrorKind::TimedOut, "timed out").into();
        assert_eq!(
            classify_ureq_error(&timeout_err, false),
            RemoteFailure::Timeout
        );
        assert!(is_retryable_ureq(&timeout_err, false));

        // Generic IO transport error classifies as Transport and is retryable.
        let conn_err: ureq::Error =
            std::io::Error::new(std::io::ErrorKind::ConnectionReset, "reset").into();
        assert_eq!(
            classify_ureq_error(&conn_err, false),
            RemoteFailure::Transport
        );
        assert!(is_retryable_ureq(&conn_err, false));

        // TLS errors: client-cert alert vs other rustls error (both non-retryable).
        let cert_alert: ureq::Error = std::io::Error::other(rustls::Error::AlertReceived(
            rustls::AlertDescription::CertificateRequired,
        ))
        .into();
        assert_eq!(
            classify_ureq_error(&cert_alert, false),
            RemoteFailure::TlsCertificateRejected
        );
        assert!(!is_retryable_ureq(&cert_alert, false));

        let other_tls: ureq::Error =
            std::io::Error::other(rustls::Error::General("handshake failed".into())).into();
        assert_eq!(
            classify_ureq_error(&other_tls, false),
            RemoteFailure::TlsError
        );
        assert!(!is_retryable_ureq(&other_tls, false));

        // Verify DNS error classification and retryability without making any real network call.
        let dns_agent = ureq::AgentBuilder::new()
            .resolver(|_addr: &str| Err(std::io::Error::other("synthetic dns failure")))
            .build();
        let dns_err = dns_agent.get("http://example.invalid/").call().unwrap_err();
        assert_eq!(classify_ureq_error(&dns_err, false), RemoteFailure::Dns);
        assert!(is_retryable_ureq(&dns_err, false));

        // BadHeader from ureq is non-retryable and redacted by `describe_transport`.
        let bad_hdr_err = dns_agent
            .get("http://example.invalid/")
            .set("Authorization", "Bearer SECRET_SHOULD_NOT_LEAK\r\n")
            .call()
            .unwrap_err();
        assert!(!is_retryable_ureq(&bad_hdr_err, true));
        if let ureq::Error::Transport(ref t) = bad_hdr_err {
            let desc = describe_transport(t);
            assert!(!desc.contains("SECRET_SHOULD_NOT_LEAK"), "{desc}");
        } else {
            panic!("expected Transport(BadHeader), got {bad_hdr_err:?}");
        }
    }

    #[test]
    fn chunks_ranges_by_count_and_batch_bytes() {
        let ranges = vec![(0, 40), (100, 40), (200, 40), (300, 150), (500, 30)];
        let chunks = chunk_ranges(&ranges, 10, 100);
        // [40, 40] = 80; adding 40 -> 120 > 100 so split; [40] = 40; adding 150 > 100 so split; [150] alone; [30].
        assert_eq!(chunks.len(), 4);
        assert_eq!(chunks[0], &ranges[0..2]);
        assert_eq!(chunks[1], &ranges[2..3]);
        assert_eq!(chunks[2], &ranges[3..4]);
        assert_eq!(chunks[3], &ranges[4..5]);
    }

    #[test]
    fn secret_string_and_credential_redact_debug() {
        let secret = SecretString::new("SUPER_SECRET_WLCG_JWT_TOKEN_999");
        assert_eq!(format!("{secret:?}"), "<redacted>");
        assert!(!format!("{secret:?}").contains("SUPER_SECRET"));
        assert_eq!(secret.expose(), "SUPER_SECRET_WLCG_JWT_TOKEN_999");
        assert_eq!(secret.len(), "SUPER_SECRET_WLCG_JWT_TOKEN_999".len());
        assert!(!secret.is_empty());

        let cred = Credential::Bearer(secret.clone());
        let cred_dbg = format!("{cred:?}");
        assert!(cred_dbg.contains("<redacted>"), "{cred_dbg}");
        assert!(!cred_dbg.contains("SUPER_SECRET"), "{cred_dbg}");

        let opts = RemoteOptions::new().with_bearer_token("SUPER_SECRET_WLCG_JWT_TOKEN_999");
        let opts_dbg = format!("{opts:?}");
        assert!(opts_dbg.contains("<redacted>"), "{opts_dbg}");
        assert!(!opts_dbg.contains("SUPER_SECRET"), "{opts_dbg}");

        let opts_none = RemoteOptions::new().with_credential(Credential::None);
        assert!(!opts_none.use_proxy);
        assert!(opts_none.proxy.is_none());
        assert!(opts_none.bearer_token.is_none());

        let opts_proxy =
            RemoteOptions::new().with_credential(Credential::Proxy(PathBuf::from("/tmp/p")));
        assert!(opts_proxy.use_proxy);
        assert_eq!(opts_proxy.proxy.as_deref(), Some("/tmp/p"));
        assert!(opts_proxy.bearer_token.is_none());

        let opts_bearer = RemoteOptions::new().with_credential(Credential::Bearer(secret));
        assert!(!opts_bearer.use_proxy);
        assert_eq!(
            opts_bearer.bearer_token.as_ref().map(SecretString::expose),
            Some("SUPER_SECRET_WLCG_JWT_TOKEN_999")
        );
    }

    #[test]
    fn wlcg_bearer_token_discovery_precedence_and_validation() {
        let dir = std::env::temp_dir().join(format!(
            "hep_root_bt_unit_{}_{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(SystemTime::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let xdg_dir = dir.join("xdg");
        let tmp_dir = dir.join("tmp");
        std::fs::create_dir_all(&xdg_dir).unwrap();
        std::fs::create_dir_all(&tmp_dir).unwrap();

        let uid = 42424u32;
        let file_tok_path = dir.join("explicit_token");
        let xdg_tok_path = xdg_dir.join(format!("bt_u{uid}"));
        let tmp_tok_path = tmp_dir.join(format!("bt_u{uid}"));

        std::fs::write(&file_tok_path, "  file.token.step2\r\n").unwrap();
        std::fs::write(&xdg_tok_path, "xdg.token.step3\n").unwrap();
        std::fs::write(&tmp_tok_path, "tmp.token.step4\n").unwrap();

        // 1. $BEARER_TOKEN wins over all file sources and trims leading/trailing whitespace.
        let t1 = discover_bearer_token_with(
            Some("  env.token.step1 \n"),
            Some(&file_tok_path),
            Some(&xdg_dir),
            Some(&tmp_dir),
            Some(uid),
        )
        .unwrap()
        .unwrap();
        assert_eq!(t1.expose(), "env.token.step1");

        // 2. Empty/whitespace $BEARER_TOKEN falls through to $BEARER_TOKEN_FILE.
        let t2 = discover_bearer_token_with(
            Some("   \n\t "),
            Some(&file_tok_path),
            Some(&xdg_dir),
            Some(&tmp_dir),
            Some(uid),
        )
        .unwrap()
        .unwrap();
        assert_eq!(t2.expose(), "file.token.step2");

        // 3. Absent $BEARER_TOKEN_FILE falls through to $XDG_RUNTIME_DIR/bt_u<uid>.
        let t3 = discover_bearer_token_with(None, None, Some(&xdg_dir), Some(&tmp_dir), Some(uid))
            .unwrap()
            .unwrap();
        assert_eq!(t3.expose(), "xdg.token.step3");

        // 4. Missing or blank $XDG_RUNTIME_DIR/bt_u<uid> falls through to /tmp/bt_u<uid>.
        std::fs::write(&xdg_tok_path, "   \n").unwrap();
        let t4 = discover_bearer_token_with(None, None, Some(&xdg_dir), Some(&tmp_dir), Some(uid))
            .unwrap()
            .unwrap();
        assert_eq!(t4.expose(), "tmp.token.step4");

        // 5. All absent -> Ok(None).
        let missing_dir = dir.join("absent");
        let none = discover_bearer_token_with(
            None,
            None,
            Some(&missing_dir),
            Some(&missing_dir),
            Some(uid),
        )
        .unwrap();
        assert!(none.is_none());

        // 6. Explicit $BEARER_TOKEN_FILE pointing to nonexistent or empty file returns Err (no silent fallback).
        assert!(discover_bearer_token_with(
            None,
            Some(&dir.join("does_not_exist")),
            Some(&xdg_dir),
            Some(&tmp_dir),
            Some(uid),
        )
        .is_err());
        let empty_file = dir.join("empty_token");
        std::fs::write(&empty_file, "  \n ").unwrap();
        assert!(discover_bearer_token_with(
            None,
            Some(&empty_file),
            Some(&xdg_dir),
            Some(&tmp_dir),
            Some(uid),
        )
        .is_err());

        // 7. Rejects CR/LF/control/whitespace/non-ASCII without ever echoing the token!
        for bad in [
            "SECRET_TOK_1\r\nX-Evil: 1",
            "SECRET_TOK_2\nsecondline",
            "SECRET_TOK_3\rfoo",
            "SECRET_TOK_4\0null",
            "SECRET_TOK_5\x07bell",
            "SECRET_TOK_6\x0bvtab",
            "SECRET_TOK_7\x7fdel",
            "SECRET_TOK_8 with_space",
            "SECRET_TOK_9_caf\u{00e9}",
        ] {
            let err = discover_bearer_token_with(Some(bad), None, None, None, None)
                .unwrap_err()
                .to_string();
            assert!(!err.contains("SECRET_TOK"), "token leaked in error: {err}");
            assert!(!err.contains("X-Evil"), "injected text leaked: {err}");
        }

        // 8. Rejects invalid token inside $BEARER_TOKEN_FILE without echoing its contents.
        let bad_file = dir.join("bad_token_file");
        std::fs::write(&bad_file, "FILE_SECRET_ABC\r\nX-Injected: yes\n").unwrap();
        let file_err = discover_bearer_token_with(None, Some(&bad_file), None, None, None)
            .unwrap_err()
            .to_string();
        assert!(
            !file_err.contains("FILE_SECRET_ABC") && !file_err.contains("X-Injected"),
            "file token leaked: {file_err}"
        );

        // 9. Rejects oversized token file (> 64 KiB) without unbounded allocation.
        let huge_file = dir.join("huge_token");
        std::fs::write(&huge_file, vec![b'A'; MAX_BEARER_TOKEN_BYTES + 128]).unwrap();
        assert!(discover_bearer_token_with(None, Some(&huge_file), None, None, None).is_err());

        // 10. On Unix, rejects symlink planted at default /tmp/bt_u<uid> location.
        #[cfg(unix)]
        {
            let sym_tmp = dir.join("sym_tmp");
            std::fs::create_dir_all(&sym_tmp).unwrap();
            let sym_path = sym_tmp.join(format!("bt_u{uid}"));
            std::os::unix::fs::symlink(&tmp_tok_path, &sym_path).unwrap();
            let sym_err = discover_bearer_token_with(None, None, None, Some(&sym_tmp), Some(uid))
                .unwrap_err()
                .to_string();
            assert!(
                sym_err.contains("not an ordinary regular file"),
                "{sym_err}"
            );
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn block_cache_lru_eviction_and_epoch_invalidation() {
        let mut cache = BlockCache::new(30, 10);
        assert_eq!(cache.block_size, 10);

        cache.insert_if_epoch(0, 0, Arc::from([0u8; 10]));
        cache.insert_if_epoch(0, 1, Arc::from([1u8; 10]));
        cache.insert_if_epoch(0, 2, Arc::from([2u8; 10]));
        assert_eq!(cache.total_bytes, 30);

        // Access block 0 so block 1 becomes least recently used.
        assert_eq!(cache.get(0).as_deref(), Some(&[0u8; 10][..]));
        // Inserting block 3 must evict block 1, keeping 0, 2, 3.
        cache.insert_if_epoch(0, 3, Arc::from([3u8; 10]));
        assert_eq!(cache.total_bytes, 30);
        assert!(cache.get(1).is_none());
        assert_eq!(cache.get(0).as_deref(), Some(&[0u8; 10][..]));
        assert_eq!(cache.get(2).as_deref(), Some(&[2u8; 10][..]));
        assert_eq!(cache.get(3).as_deref(), Some(&[3u8; 10][..]));

        // Stale epoch inserts are silently ignored.
        cache.insert_if_epoch(99, 4, Arc::from([4u8; 10]));
        assert!(cache.get(4).is_none());

        // get_all_present requires every block in the range to be present.
        assert!(cache.get_all_present(0, 3).is_none());
        assert_eq!(cache.get_all_present(2, 3).unwrap().len(), 2);

        // Invalidation clears everything and advances epoch.
        cache.invalidate(1);
        assert_eq!(cache.total_bytes, 0);
        assert!(cache.get(0).is_none());
        cache.insert_if_epoch(0, 0, Arc::from([9u8; 10]));
        assert!(cache.get(0).is_none(), "old epoch insert must be ignored");
        cache.insert_if_epoch(1, 0, Arc::from([7u8; 10]));
        assert_eq!(cache.get(0).as_deref(), Some(&[7u8; 10][..]));
    }
}
