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

use std::io::Read;
use std::path::Path;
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
            .field("ca_dir", &self.ca_dir)
            .field("headers", &self.headers.len())
            .field("header_origins", &self.header_origins)
            .field("door_override", &self.door_override)
            .field("retry_delays", &self.retry_delays)
            .field("max_ranges_per_request", &self.max_ranges_per_request)
            .field("max_batch_bytes", &self.max_batch_bytes)
            .field("max_concurrency", &self.max_concurrency)
            .field("join_gap", &self.join_gap)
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

    /// Open a remote ROOT file at `url`, probing its byte length via `HEAD` (with `Range: bytes=0-0`
    /// fallback if the server omits `Content-Length` or rejects `HEAD` with `400`/`403`/`405`/`501`).
    pub fn open(&self, url: &str) -> Result<RemoteFile> {
        let deadline = self.operation_deadline();
        let resolved = resolve_url(url, self.inner.options.door_override.as_deref())?;
        let door_hop = Hop::parse_http(&resolved.url)?;
        let use_proxy = self.should_use_proxy(&resolved);
        let scope =
            TrustScope::from_resolved(&resolved, use_proxy, self.inner.header_origins.clone());
        let probe = self.probe_length(&resolved, &door_hop, &scope, deadline)?;
        Ok(RemoteFile::from_parts(
            self.clone(),
            resolved,
            door_hop,
            probe,
            scope,
        ))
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
                            hop_trust.headers,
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
        send_custom_headers: bool,
        switched_to_get: bool,
    ) -> ureq::Request {
        if send_custom_headers {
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
                            hop_trust.headers,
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
        let adler32 = resp.header("Digest").and_then(parse_adler32_digest);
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
                            hop_trust.headers,
                            switched_to_get,
                        );
                        let call_res = self
                            .call_hop(hop, "GET", 1, 1, || req.set("Range", "bytes=0-0").call());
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
                let adler32 = resp.header("Digest").and_then(parse_adler32_digest);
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
                    let etag = resp.header("ETag").and_then(parse_validator_header);
                    let last_modified = resp
                        .header("Last-Modified")
                        .and_then(parse_validator_header);
                    return Ok(ProbeInfo {
                        hop: door_hop.clone(),
                        trust: start_trust,
                        len: 0,
                        adler32: None,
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
        // re-acquire proxy certificates or custom headers, even if redirected back to initial_host.
        trust.proxy = trust.proxy && scope.allows_proxy(&hop);
        trust.headers = trust.headers && scope.allows_headers(&hop);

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
        let val = u32::from_str_radix(v.trim(), 16).ok()?;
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

enum StepError {
    Retryable(Error, Option<Duration>),
    Fatal(Error),
}

impl StepError {
    fn is_retryable(&self) -> bool {
        matches!(self, Self::Retryable(_, _))
    }

    fn retry_after(&self) -> Option<Duration> {
        match self {
            Self::Retryable(_, ra) => *ra,
            Self::Fatal(_) => None,
        }
    }

    fn into_error(self) -> Error {
        match self {
            Self::Retryable(e, _) | Self::Fatal(e) => e,
        }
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

struct RemoteFileInner {
    client: RemoteClient,
    shown: String,
    door_hop: Hop,
    door_trust: HopTrust,
    resolved_sanitized: String,
    cached_target: Mutex<CachedTarget>,
    len: u64,
    adler32: Option<String>,
    etag: Option<String>,
    last_modified: Option<String>,
    scope: TrustScope,
    spans: AtomicUsize,
    wire_bytes: AtomicU64,
    requests: AtomicU64,
    multipart_fallbacks: AtomicU64,
    last_failure: Mutex<Option<RemoteFailure>>,
}

/// Remote ROOT file implementing [`ByteSource`] over HTTPS/WebDAV (including WLCG `root://` and
/// `davs://` doors with automatic local VOMS proxy authentication).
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

    fn from_parts(
        client: RemoteClient,
        resolved: ResolvedUrl,
        door_hop: Hop,
        probe: ProbeInfo,
        scope: TrustScope,
    ) -> Self {
        let initial_spans = client.inner.options.max_ranges_per_request.max(1);
        let resolved_sanitized = sanitize_url(&resolved.url);
        let door_trust = scope.initial_trust();
        Self {
            inner: Box::new(RemoteFileInner {
                client,
                shown: resolved.original,
                door_hop,
                door_trust,
                resolved_sanitized,
                cached_target: Mutex::new(CachedTarget {
                    hop: probe.hop,
                    trust: probe.trust,
                }),
                len: probe.len,
                adler32: probe.adler32,
                etag: probe.etag,
                last_modified: probe.last_modified,
                scope,
                spans: AtomicUsize::new(initial_spans),
                wire_bytes: AtomicU64::new(0),
                requests: AtomicU64::new(0),
                multipart_fallbacks: AtomicU64::new(0),
                last_failure: Mutex::new(None),
            }),
        }
    }

    /// Sanitized HTTPS/HTTP door URL resolved for this file (credentials and query tokens stripped).
    pub fn resolved_url(&self) -> &str {
        &self.inner.resolved_sanitized
    }

    /// Returns `true` if this file is configured to present a loaded VOMS proxy certificate.
    pub fn uses_proxy(&self) -> bool {
        self.inner.scope.allow_proxy && self.inner.client.has_proxy()
    }

    /// Optional Adler-32 checksum reported by the storage door in `Digest: adler32=...` on `HEAD`.
    pub fn adler32(&self) -> Option<&str> {
        self.inner.adler32.as_deref()
    }

    /// Optional `ETag` validator captured when the remote file was opened.
    pub fn etag(&self) -> Option<&str> {
        self.inner.etag.as_deref()
    }

    /// Optional `Last-Modified` validator captured when the remote file was opened.
    pub fn last_modified(&self) -> Option<&str> {
        self.inner.last_modified.as_deref()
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
            let url = self
                .inner
                .cached_target
                .lock()
                .expect("cached_target mutex")
                .hop
                .sanitized();
            let err = Error::Remote(format!("{}: operation timed out", self.inner.shown));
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

    fn check_response_validators(
        &self,
        hop: &Hop,
        resp: &ureq::Response,
    ) -> std::result::Result<(), StepError> {
        if let Some(ref expected_etag) = self.inner.etag {
            if let Some(got_etag) = resp.header("ETag").and_then(parse_validator_header) {
                if got_etag != *expected_etag {
                    return Err(self.record_failure(
                        hop,
                        RemoteFailure::Transport,
                        false,
                        Error::SourceChanged(format!(
                            "{}: remote file ETag changed during reading",
                            self.inner.shown
                        )),
                    ));
                }
            }
        } else if let Some(ref expected_lm) = self.inner.last_modified {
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
                            self.inner.shown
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
        range_header: &str,
        range_count: usize,
        requested_bytes: u64,
    ) -> std::result::Result<(Hop, HopTrust, ureq::Response), HopFailure> {
        let strong_etag = self.inner.etag.as_deref().filter(|t| is_strong_etag(t));
        let unmodified_since = if self.inner.etag.is_none() {
            self.inner.last_modified.as_deref()
        } else {
            None
        };
        let ask = |target: &CachedTarget| {
            self.inner.requests.fetch_add(1, Ordering::Relaxed);
            follow_redirects(
                &target.hop,
                target.trust,
                &self.inner.scope,
                |hop, hop_trust, switched_to_get| {
                    let (agent, used_proxy) = self.inner.client.agent_for_hop(hop_trust);
                    let mut req = self.inner.client.apply_headers(
                        agent.request_url("GET", &hop.0),
                        hop_trust.headers,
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

        let start = self
            .inner
            .cached_target
            .lock()
            .expect("cached_target mutex")
            .clone();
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
        let should_fallback_to_door = start.hop != self.inner.door_hop
            && !matches!(&res, Ok((_, _, r)) if matches!(r.status(), 206 | 200))
            && !is_412
            && !is_416_changed
            && !is_multi_range_400_or_416;
        if should_fallback_to_door {
            if let Err(ref fail) = res {
                let kind = classify_ureq_error(&fail.err, fail.used_proxy);
                let mapped = self.inner.client.format_ureq_error(
                    &self.inner.shown,
                    &fail.err,
                    fail.used_proxy,
                );
                self.inner.client.emit(RemoteEvent::Failure {
                    url: fail.hop.sanitized(),
                    kind,
                    retryable: true,
                    message: mapped.to_string(),
                });
            }
            let door_target = CachedTarget {
                hop: self.inner.door_hop.clone(),
                trust: self.inner.door_trust,
            };
            let fallback = ask(&door_target);
            if !matches!(&fallback, Ok((_, _, r)) if r.status() == 206) {
                let mut guard = self
                    .inner
                    .cached_target
                    .lock()
                    .expect("cached_target mutex");
                if *guard == start {
                    *guard = door_target;
                }
            }
            return fallback;
        }
        res
    }

    fn cache_target(&self, hop: Hop, trust: HopTrust) {
        *self
            .inner
            .cached_target
            .lock()
            .expect("cached_target mutex") = CachedTarget { hop, trust };
    }

    fn map_hop_failure(&self, fail: HopFailure) -> StepError {
        let retry_after = retry_after_from_ureq(&fail.err);
        let (kind, retryable, mapped) = self.inner.client.emit_ureq_failure(
            &fail.hop,
            &self.inner.shown,
            &fail.err,
            fail.used_proxy,
        );
        self.set_last_failure(kind);
        if retryable {
            StepError::Retryable(mapped, retry_after)
        } else {
            StepError::Fatal(mapped)
        }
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
        self.set_last_failure(kind);
        if retryable {
            StepError::Retryable(err, None)
        } else {
            StepError::Fatal(err)
        }
    }

    fn read_at_once(&self, offset: u64, buf: &mut [u8]) -> std::result::Result<(), StepError> {
        let last = offset + buf.len() as u64 - 1;
        let range = format!("bytes={offset}-{last}");
        let (to, to_trust, resp) = match self.get_range_once(&range, 1, buf.len() as u64) {
            Ok(ok) => ok,
            Err(fail) => {
                if let Some(t) = status_416_changed_len(&fail.err, self.inner.len) {
                    return Err(self.record_failure(
                        &fail.hop,
                        RemoteFailure::UnexpectedStatus(416),
                        false,
                        Error::SourceChanged(format!(
                            "{}: remote file length changed (HTTP 416 reports total {t}, expected {})",
                            self.inner.shown, self.inner.len
                        )),
                    ));
                }
                return Err(self.map_hop_failure(fail));
            }
        };
        let status = resp.status();
        let full_file_ok = status == 200 && offset == 0 && buf.len() as u64 == self.inner.len;
        if status == 206 || full_file_ok {
            self.check_response_validators(&to, &resp)?;
            let mut expect_exact_eof_check = false;
            if status == 206 {
                let Some(cr_raw) = resp.header("Content-Range") else {
                    return Err(self.record_failure(
                        &to,
                        RemoteFailure::Transport,
                        false,
                        Error::Remote(format!(
                            "{}: missing Content-Range header on HTTP 206 for {range}",
                            self.inner.shown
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
                                        self.inner.shown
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
                                    self.inner.shown,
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
                                        self.inner.shown, self.inner.len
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
                                        self.inner.shown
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
                                self.inner.shown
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
                                self.inner.shown
                            )),
                        ));
                    }
                }
                self.cache_target(to.clone(), to_trust);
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
                                    self.inner.shown, self.inner.len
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
                                    self.inner.shown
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
                                self.inner.shown, self.inner.len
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
                        self.inner.shown, cause
                    )),
                )
            })?;
            Ok(())
        } else {
            Err(self.record_failure(
                &to,
                RemoteFailure::UnexpectedStatus(status),
                false,
                Error::Remote(format!(
                    "{}: requested {range}, got HTTP {status} (server ignored Range header)",
                    self.inner.shown
                )),
            ))
        }
    }

    fn read_at_inner(&self, offset: u64, buf: &mut [u8], deadline: Option<Instant>) -> Result<()> {
        if buf.is_empty() {
            return Ok(());
        }
        let end = offset
            .checked_add(buf.len() as u64)
            .filter(|&e| e <= self.inner.len);
        if end.is_none() {
            return Err(Error::format(
                offset,
                format!(
                    "read of {} bytes at byte {offset} runs past end of {} ({} bytes)",
                    buf.len(),
                    self.inner.shown,
                    self.inner.len
                ),
            ));
        }
        self.check_deadline(deadline)?;
        retry_remote(
            &self.inner.client.inner.options.retry_delays,
            deadline,
            StepError::retry_after,
            StepError::is_retryable,
            || self.read_at_once(offset, buf),
        )
        .map_err(StepError::into_error)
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
        let (to, to_trust, resp) = match self.get_range_once(&header, ranges.len(), asked_total) {
            Ok(ok) => ok,
            Err(fail) => {
                if let Some(t) = status_416_changed_len(&fail.err, self.inner.len) {
                    return Err(self.record_failure(
                        &fail.hop,
                        RemoteFailure::UnexpectedStatus(416),
                        false,
                        Error::SourceChanged(format!(
                            "{}: remote file length changed (HTTP 416 reports total {t}, expected {})",
                            self.inner.shown, self.inner.len
                        )),
                    ));
                }
                if matches!(fail.err, ureq::Error::Status(400 | 416, _)) {
                    return Ok(MultiOutcome::TooMany);
                }
                return Err(self.map_hop_failure(fail));
            }
        };

        let status = resp.status();
        if status == 206 || status == 200 {
            self.check_response_validators(&to, &resp)?;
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
                                            self.inner.shown, self.inner.len
                                        )),
                                    ));
                                }
                            }
                        }
                        self.cache_target(to.clone(), to_trust);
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
                                self.inner.shown
                            )),
                        ));
                    }
                    (Err(msg), None) if msg.contains("truncated") => {
                        return Err(self.record_failure(
                            &to,
                            RemoteFailure::Transport,
                            true,
                            Error::Remote(format!("{}: {msg}", self.inner.shown)),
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
                            self.inner.shown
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
                                        self.inner.shown, self.inner.len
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
                                self.inner.shown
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
                                self.inner.shown, self.inner.len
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
                            self.inner.shown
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
                            self.inner.shown,
                            bytes.len()
                        )),
                    ));
                }
                self.cache_target(to.clone(), to_trust);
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
                                    self.inner.shown, self.inner.len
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
        self.check_deadline(deadline)?;
        retry_remote(
            &self.inner.client.inner.options.retry_delays,
            deadline,
            StepError::retry_after,
            StepError::is_retryable,
            || self.fetch_many_once(ranges),
        )
        .map_err(StepError::into_error)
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
            .cached_target
            .lock()
            .expect("cached_target mutex")
            .hop
            .sanitized();
        self.inner.client.emit(RemoteEvent::MultipartFallback {
            url,
            range_count: ranges.len(),
            requested_bytes,
        });
        self.one_at_a_time(ranges, deadline)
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
        self.inner.shown.clone()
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
                return Err(Error::format(
                    offset,
                    format!(
                        "read of {len} bytes at byte {offset} runs past end of {} ({} bytes)",
                        self.inner.shown, self.inner.len
                    ),
                ));
            }
        }
        if ranges.len() <= 1 {
            let res = self.one_at_a_time(ranges, deadline);
            if res.is_ok() {
                self.clear_last_failure();
            }
            return res;
        }
        let limit = self.inner.spans.load(Ordering::Relaxed);
        if limit <= 1 {
            let res = if self.inner.client.inner.options.max_ranges_per_request > 1 {
                self.fallback_one_at_a_time(ranges, deadline)
            } else {
                self.one_at_a_time(ranges, deadline)
            };
            if res.is_ok() {
                self.clear_last_failure();
            }
            return res;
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
        self.clear_last_failure();
        Ok(out
            .into_iter()
            .map(|slot| slot.expect("every requested range filled"))
            .collect())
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
}
