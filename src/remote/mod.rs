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

// `ureq::Error` carries the whole response; a failed request costs far more than moving it.
#![allow(clippy::result_large_err)]

pub mod multipart;

use std::fmt::Display;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant, SystemTime};

use crate::error::{Error, Result};
use crate::lru::Lru;
use crate::source::{is_remote_url, joined, strip_file_url, ByteSource, LocalFile};
use multipart::{parse_boundary, parse_content_range, parse_parts, ContentRange, NotedReader};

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
///
/// Its [`std::fmt::Debug`] implementation sanitizes `final_url` via [`sanitize_url`], matching
/// error and event output, because redirected storage-pool URLs often carry bearer-equivalent
/// signed query parameters.
#[derive(Clone, PartialEq, Eq)]
pub struct HeadInfo {
    /// Final URL after following any redirects, including any query parameters; sanitize via
    /// [`sanitize_url`] before logging.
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

impl std::fmt::Debug for HeadInfo {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HeadInfo")
            .field("final_url", &sanitize_url(&self.final_url))
            .field("len", &self.len)
            .field("adler32", &self.adler32)
            .field("etag", &self.etag)
            .field("last_modified", &self.last_modified)
            .finish()
    }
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

/// Extract the raw authority segment from `rest` (after `://` up to `/`, `?`, or `#`).
/// WHATWG URL parsing silently strips empty `@` userinfo and default ports, so inspect the raw text here.
fn raw_authority(rest: &str) -> &str {
    rest.split(['/', '?', '#']).next().unwrap_or(rest)
}

/// Return `":port"` if `parsed` specifies a non-default port or if `rest` explicitly spells out the default port.
fn written_port(parsed: &url::Url, rest: &str) -> String {
    let port = |p: u16| format!(":{p}");
    parsed.port().map(port).unwrap_or_else(|| {
        let default = parsed.port_or_known_default().map(port);
        default
            .filter(|default| raw_authority(rest).ends_with(default))
            .unwrap_or_default()
    })
}

/// Escape literal `#` characters in the path portion of a `root://` URL (after `/` and before `?`)
/// as `%23` so `url::Url::parse` does not truncate filenames containing `#`.
/// Rejects `#` inside the authority segment (before `/`).
fn escape_root_path_hash(rest: &str) -> Result<String> {
    let (authority, path_and_query) = rest.split_at(raw_authority(rest).len());
    if path_and_query.starts_with('#') {
        return Err(Error::Remote(
            "root:// URL authority must not contain '#'".into(),
        ));
    }
    let path_len = path_and_query.find('?').unwrap_or(path_and_query.len());
    let (path, query) = path_and_query.split_at(path_len);
    Ok(format!("{authority}{}{query}", path.replace('#', "%23")))
}

fn has_userinfo(parsed: &url::Url) -> bool {
    !parsed.username().is_empty() || parsed.password().is_some()
}

/// Reject a URL (`subject`, displayed as `shown`) containing embedded userinfo credentials.
fn refuse_userinfo(found: bool, subject: &str, shown: &str) -> Result<()> {
    if found {
        return Err(Error::Remote(format!(
            "{subject} '{shown}' must not embed userinfo credentials before '@'"
        )));
    }
    Ok(())
}

/// Single-parsed, validated HTTP(S) target URL passed directly to `ureq::Agent::request_url`.
///
/// Guarantees:
/// - `scheme` is strictly `"http"` or `"https"`,
/// - `host_str()` is `Some(non_empty)` (`url` refuses an empty host for these schemes),
/// - `port()` is never `Some(0)`,
/// - no embedded `username` or `password`,
/// - no `#fragment`.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Hop(url::Url);

impl Hop {
    /// Parse and validate an absolute `http://` or `https://` URL into a [`Hop`].
    fn parse_http(raw: &str) -> Result<Self> {
        let trimmed = raw.trim();
        let shown = sanitize_url(trimmed);
        let refuse = |why: &str| Err(Error::Remote(format!("URL '{shown}' {why}")));
        if trimmed.is_empty() || has_disallowed_url_chars(trimmed) {
            return refuse("contains disallowed characters");
        }
        let Some((scheme, rest)) = trimmed.split_once("://") else {
            return refuse("is missing an http:// or https:// scheme");
        };
        if !scheme.eq_ignore_ascii_case("http") && !scheme.eq_ignore_ascii_case("https") {
            return refuse(&format!("uses disallowed scheme '{scheme}'"));
        }
        refuse_userinfo(raw_authority(rest).contains('@'), "URL", &shown)?;
        Self::parse_endpoint(trimmed, "URL", ["URL", "URL"], &shown)
    }

    /// Parse an `http(s)` URL `text`, formatting errors with `subject` / `noun` and sanitized display `shown`.
    fn parse_endpoint(text: &str, subject: &str, noun: [&str; 2], shown: &str) -> Result<Self> {
        let mut parsed = url::Url::parse(text)
            .map_err(|_| Error::Remote(format!("malformed {} '{shown}'", noun[0])))?;
        refuse_userinfo(has_userinfo(&parsed), subject, shown)?;
        if parsed.port() == Some(0) {
            return Err(Error::Remote(format!("invalid port '0' in {}", noun[1])));
        }
        parsed.set_fragment(None);
        Ok(Self(parsed))
    }

    /// Resolve a redirect `Location` header relative to `self` using a single `url::Url::join`
    /// parse, rejecting `\`, ASCII control characters, space, userinfo, port `0`, and non-HTTP(S)
    /// schemes.
    fn resolve_location(&self, location: &str) -> std::result::Result<Self, ureq::Error> {
        let refuse = |why: &'static str| Err(InvalidRedirectLocation(why).into());
        if location.is_empty() {
            return refuse("redirect Location header is empty");
        }
        if has_disallowed_url_chars(location) {
            return refuse("redirect Location contains disallowed characters");
        }
        // Extract the portion after `//` for protocol-relative (`//...`) or schemed (`scheme://...`) locations.
        let rest = location.strip_prefix("//").or_else(|| {
            let (scheme, rest) = location.split_once("://")?;
            (!scheme.is_empty() && !scheme.contains(['/', '?', '#'])).then_some(rest)
        });
        if rest.is_some_and(|rest| raw_authority(rest).contains('@')) {
            return refuse("redirect Location must not embed userinfo");
        }
        let Ok(mut parsed) = self.0.join(location) else {
            return refuse("malformed redirect Location URL");
        };
        if !matches!(parsed.scheme(), "http" | "https") {
            return Err(DisallowedRedirectScheme(parsed.scheme().to_owned()).into());
        }
        if has_userinfo(&parsed) {
            return refuse("redirect Location must not embed userinfo");
        }
        if parsed.port() == Some(0) {
            return refuse("redirect Location specifies invalid port 0");
        }
        parsed.set_fragment(None);
        Ok(Self(parsed))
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
        self.0.origin().ascii_serialization()
    }

    /// Return `scheme://host[:port]/path` without query, fragment, or userinfo.
    fn sanitized(&self) -> String {
        format!("{}{}", self.origin_string(), self.0.path())
    }

    /// Upgrade an `http://` hop to `https://` while preserving host, explicit port, path, and query.
    fn upgrade_to_https(mut self) -> Self {
        self.0
            .set_scheme("https")
            .expect("http and https are interchangeable");
        self
    }
}

/// Exact HTTP(S) origin `(scheme, lowercase host, port)` used for custom-header allowlisting.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Origin(url::Origin);

impl Origin {
    fn parse(raw: &str) -> Result<Self> {
        let Hop(parsed) = Hop::parse_http(raw.trim().trim_end_matches('/'))?;
        if parsed.path() != "/" || parsed.query().is_some() {
            return Err(Error::Remote(format!(
                "header origin '{}' must contain only scheme://host[:port] without path or query",
                sanitize_url(raw)
            )));
        }
        Ok(Self(parsed.origin()))
    }

    fn matches(&self, hop: &Hop) -> bool {
        self.0 == hop.0.origin()
    }
}

/// Strip any `@userinfo`, `?query`, and `#fragment` from a URL so credentials and signed tokens
/// never appear in [`ByteSource::describe`] or error diagnostics.
pub fn sanitize_url(url: &str) -> String {
    let trimmed = url.trim();
    let Some((scheme, rest)) = trimmed.split_once("://") else {
        return trimmed.to_owned();
    };
    let is_root = scheme.eq_ignore_ascii_case("root");
    // `url` knows the ports and hosts of `http(s)` only, which `davs://` and `root://` stand for.
    let parsed = if is_root {
        let escaped = escape_root_path_hash(rest);
        url::Url::parse(&format!("https://{}", escaped.as_deref().unwrap_or(rest))).ok()
    } else if scheme.eq_ignore_ascii_case("davs") || scheme.eq_ignore_ascii_case("https") {
        url::Url::parse(&format!("https://{rest}")).ok()
    } else if scheme.eq_ignore_ascii_case("http") {
        url::Url::parse(&format!("http://{rest}")).ok()
    } else {
        None
    };
    if let Some((parsed, host)) = parsed.as_ref().and_then(|p| Some((p, p.host_str()?))) {
        let port = written_port(parsed, rest);
        return format!("{scheme}://{host}{port}{}", parsed.path());
    }

    // Defensive fallback for unknown or syntactically malformed URLs so credentials/queries never leak.
    let tail: &[char] = if is_root { &['?'] } else { &['?', '#'] };
    let shown = rest.split(tail).next().unwrap_or(rest);
    let (authority, path) = shown.split_at(shown.find('/').unwrap_or(shown.len()));
    let host_port = authority.rsplit_once('@').map_or(authority, |(_, hp)| hp);
    format!("{scheme}://{host_port}{path}")
}

/// Parse and validate a `door_override` origin (`https://host[:port]` or `davs://host[:port]`,
/// case-insensitive scheme, no userinfo, no port `0`, no path/query/fragment).
fn parse_door_override(door: &str) -> Result<(String, u16)> {
    let shown = sanitize_url(door);
    let refuse = |why: &str| Err(Error::Remote(format!("door_override '{shown}' {why}")));
    let trimmed = door.trim().trim_end_matches('/');
    if trimmed.is_empty() || has_disallowed_url_chars(trimmed) {
        return refuse("contains disallowed characters");
    }
    let rest = match trimmed.split_once("://") {
        Some((scheme, rest))
            if scheme.eq_ignore_ascii_case("https") || scheme.eq_ignore_ascii_case("davs") =>
        {
            rest
        }
        _ => return refuse("must start with https:// or davs://"),
    };
    refuse_userinfo(raw_authority(rest).contains('@'), "door_override", &shown)?;
    let hop = Hop::parse_endpoint(
        &format!("https://{rest}"),
        "door_override",
        ["door_override URL"; 2],
        &shown,
    )?;
    if hop.0.path() != "/" || hop.0.query().is_some() || rest.contains('#') {
        return refuse("must contain only scheme://host[:port] without path or query");
    }
    Ok((hop.host().to_owned(), hop.port()))
}

/// Parse and resolve a `root://`, `davs://`, `https://`, or `http://` URL into a concrete HTTP(S)
/// endpoint.
///
/// For `root://` URLs, `door_override` (if provided, e.g. `"https://localhost:8443"`) takes
/// precedence over the compiled-in [`wlcg_doors::snapshot`] registry.
pub fn resolve_url(url: &str, door_override: Option<&str>) -> Result<ResolvedUrl> {
    let trimmed = url.trim();
    let original = sanitize_url(trimmed);
    if has_disallowed_url_chars(trimmed) {
        return Err(Error::Remote(format!(
            "URL '{original}' contains disallowed whitespace, control characters, or backslash"
        )));
    }
    let Some((raw_scheme, rest)) = trimmed.split_once("://") else {
        return Err(Error::Remote(format!(
            "'{trimmed}' is not a remote URL (expected root://, davs://, https://, or http://)"
        )));
    };
    let scheme = match raw_scheme.to_ascii_lowercase().as_str() {
        "root" => RemoteScheme::Root,
        "davs" => RemoteScheme::Davs,
        "https" => RemoteScheme::Https,
        "http" => RemoteScheme::Http,
        _ => {
            return Err(Error::Unsupported(format!(
                "unsupported remote URL scheme '{raw_scheme}://' (supported: root://, davs://, https://, http://)"
            )));
        }
    };
    refuse_userinfo(raw_authority(rest).contains('@'), "URL", &original)?;

    // `url` parses hosts and ports of special schemes such as `https` only, not of `root` and `davs`.
    let text = match scheme {
        RemoteScheme::Root => format!("https://{}", escape_root_path_hash(rest)?),
        RemoteScheme::Davs => format!("https://{rest}"),
        RemoteScheme::Https | RemoteScheme::Http => trimmed.to_owned(),
    };
    let hop = Hop::parse_endpoint(&text, "URL", ["remote URL", "URL"], &original)?;
    let query = hop.0.query().map_or_else(String::new, |q| format!("?{q}"));

    let registry = wlcg_doors::snapshot();
    let (host, port, url) = if scheme == RemoteScheme::Root {
        let (host, port) = match door_override {
            Some(door) => parse_door_override(door)?,
            None => {
                let host = hop.host();
                let Some(door) = wlcg_doors::preferred(&registry.doors, host) else {
                    return Err(Error::Unsupported(format!(
                        "host '{host}' has no HTTPS/WebDAV door in the WLCG CRIC registry ({}); \
                         pass an explicit https:// or davs:// door URL, set door_override, \
                         resolve the LFN via rucio-client/cms-dbs, or use fsspec-xrootd for \
                         binary-only XRootD redirectors",
                        registry.taken
                    )));
                };
                (door.host.clone(), door.port)
            }
        };
        let path = hop.0.path().trim_start_matches('/');
        let url = format!("https://{host}:{port}/{path}{query}");
        (host, port, url)
    } else {
        let host = hop.host().to_owned();
        let written = written_port(&hop.0, rest);
        let url = format!(
            "{}://{host}{written}{}{query}",
            hop.0.scheme(),
            hop.0.path()
        );
        (host, hop.port(), url)
    };
    let over_tls = scheme != RemoteScheme::Http;
    Ok(ResolvedUrl {
        original,
        url,
        scheme,
        site: over_tls
            .then(|| wlcg_doors::site_for(&registry.doors, &host, port))
            .flatten(),
        is_wlcg_door: over_tls && wlcg_doors::is_known_site(&registry.doors, &host),
        host,
        port,
    })
}

/// RFC 9110 §5.6.2 HTTP token byte (`tchar`).
fn is_http_tchar(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b"!#$%&'*+-.^_`|~".contains(&b)
}

/// Returns `true` if `value` holds only RFC 9110 §5.5 / `ureq` header field-value bytes (no CR, LF,
/// NUL, DEL, control, or non-ASCII bytes).
fn is_valid_header_value(value: &str) -> bool {
    value.bytes().all(|b| matches!(b, b'\t' | b' '..=b'~'))
}

/// Validate a custom HTTP header name and value without ever echoing the header value in errors.
fn validate_header(name: &str, value: &str) -> Result<()> {
    if name.is_empty() {
        return Err(Error::Remote(
            "invalid custom HTTP header: header name must not be empty".into(),
        ));
    }
    if !name.bytes().all(is_http_tchar) {
        let printable = |c: char| if c.is_ascii_graphic() { c } else { '?' };
        let shown: String = name.chars().take(64).map(printable).collect();
        return Err(Error::Remote(format!(
            "invalid custom HTTP header name '{shown}'"
        )));
    }
    if !is_valid_header_value(value) {
        return Err(Error::Remote(format!(
            "invalid value for custom HTTP header '{name}' (contains control or non-ASCII characters)"
        )));
    }
    Ok(())
}

/// Returns `true` if `etag` is a strong RFC 9110 entity-tag (`"..."`, never weak `W/"..."`).
fn is_strong_etag(etag: &str) -> bool {
    etag.len() >= 2 && etag.starts_with('"') && etag.ends_with('"')
}

/// Content-identity validators reported by a storage door (`ETag`, `Last-Modified`, Adler-32 digest).
#[derive(Clone, Default)]
struct Validators {
    adler32: Option<String>,
    etag: Option<String>,
    last_modified: Option<String>,
}

impl Validators {
    /// Extract validators from `resp`, ignoring empty or malformed header values.
    fn of(resp: &ureq::Response) -> Self {
        Self {
            adler32: resp
                .all("Digest")
                .into_iter()
                .find_map(parse_adler32_digest),
            etag: validator_header(resp, "ETag"),
            last_modified: validator_header(resp, "Last-Modified"),
        }
    }

    /// Populate any unset validator fields from `other`.
    fn or(self, other: Self) -> Self {
        Self {
            adler32: self.adler32.or(other.adler32),
            etag: self.etag.or(other.etag),
            last_modified: self.last_modified.or(other.last_modified),
        }
    }
}

fn validator_header(resp: &ureq::Response, name: &str) -> Option<String> {
    let value = resp.header(name)?.trim();
    (!value.is_empty() && is_valid_header_value(value)).then(|| value.to_owned())
}

fn content_length(resp: &ureq::Response) -> Option<u64> {
    resp.header("Content-Length")?.trim().parse().ok()
}

fn content_range(resp: &ureq::Response) -> Option<ContentRange> {
    parse_content_range(resp.header("Content-Range")?)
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
/// delegating to [`voms_proxy::Places::here`] (which names no per-user proxy elsewhere).
fn current_uid() -> Option<u32> {
    let usual = voms_proxy::Places::here().usual_proxy?;
    usual.strip_prefix("/tmp/x509up_u")?.parse().ok()
}

/// Trim leading/trailing ASCII whitespace (`' '`, `'\t'`, `'\n'`, `'\r'`) from a raw bearer token.
fn trim_bearer_whitespace(raw: &str) -> &str {
    raw.trim_matches([' ', '\t', '\n', '\r'])
}

/// Trim and validate a bearer token without ever echoing the token value in errors.
fn normalize_and_validate_bearer_token(raw: &str, source: &str) -> Result<SecretString> {
    let trimmed = trim_bearer_whitespace(raw);
    let flaw = if trimmed.is_empty() {
        ": token must not be empty".to_owned()
    } else if trimmed.len() > MAX_BEARER_TOKEN_BYTES {
        format!(": token exceeds {MAX_BEARER_TOKEN_BYTES} byte limit")
    } else if !trimmed.bytes().all(|b| b.is_ascii_graphic()) {
        " (contains whitespace, control, or non-ASCII characters)".to_owned()
    } else {
        return Ok(SecretString::new(trimmed));
    };
    Err(Error::Remote(format!(
        "invalid bearer token from {source}{flaw}"
    )))
}

/// Read a bearer token from `path` (`source` names it in errors). At default shared locations, require an
/// owner-only regular file and treat missing or blank files as absent.
fn read_bearer_token_file(
    path: &Path,
    default_location: bool,
    source: &str,
) -> Result<Option<SecretString>> {
    let refuse = |why: &str| {
        Err(Error::Remote(format!(
            "refusing bearer token from {source}: {why}"
        )))
    };
    #[cfg(unix)]
    use std::os::unix::fs::MetadataExt;
    #[cfg(unix)]
    let is_foreign = |meta: &std::fs::Metadata| current_uid().is_some_and(|me| meta.uid() != me);
    #[cfg(unix)]
    let listed = if default_location {
        match std::fs::symlink_metadata(path) {
            Err(_) => return Ok(None),
            Ok(meta) if !meta.is_file() => return refuse("not an ordinary regular file"),
            Ok(meta) if is_foreign(&meta) => {
                return refuse("file is not owned by the current user");
            }
            Ok(meta) => Some(meta),
        }
    } else {
        None
    };

    let file = match std::fs::File::open(path) {
        Ok(file) => file,
        Err(_) if default_location => return Ok(None),
        Err(err) => {
            return Err(Error::Remote(format!(
                "failed to open bearer token from {source} '{}': {}",
                path.display(),
                err.kind()
            )));
        }
    };
    let opened = file.metadata().map_err(|err| {
        let kind = err.kind();
        Error::Remote(format!(
            "failed to inspect bearer token from {source}: {kind}"
        ))
    })?;
    if !opened.is_file() {
        return refuse("not an ordinary regular file");
    }
    #[cfg(unix)]
    if listed.is_some_and(|listed| {
        (opened.dev(), opened.ino()) != (listed.dev(), listed.ino()) || is_foreign(&opened)
    }) {
        return refuse("file identity or ownership changed");
    }

    let mut raw = Vec::new();
    let read = file
        .take(MAX_BEARER_TOKEN_BYTES as u64 + 1)
        .read_to_end(&mut raw);
    let invalid = |why: String| {
        Err(Error::Remote(format!(
            "invalid bearer token from {source}: file {why}"
        )))
    };
    let token = match (read, std::str::from_utf8(&raw)) {
        (Err(err), _) => Err(Error::Remote(format!(
            "failed to read bearer token from {source}: {}",
            err.kind()
        ))),
        _ if raw.len() > MAX_BEARER_TOKEN_BYTES => {
            invalid(format!("exceeds {MAX_BEARER_TOKEN_BYTES} byte limit"))
        }
        (_, Err(_)) => invalid("is not valid UTF-8".into()),
        (_, Ok(text)) if default_location && trim_bearer_whitespace(text).is_empty() => Ok(None),
        (_, Ok(text)) => normalize_and_validate_bearer_token(text, source).map(Some),
    };
    voms_proxy::wipe(&mut raw);
    token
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
    let is_blank = |text: &str| trim_bearer_whitespace(text).is_empty();
    let is_set = |path: &&Path| !path.to_str().is_some_and(is_blank);

    if let Some(raw) = bearer_token.filter(|raw| !is_blank(raw)) {
        return normalize_and_validate_bearer_token(raw, "$BEARER_TOKEN").map(Some);
    }
    if let Some(path) = bearer_token_file.filter(is_set) {
        return read_bearer_token_file(path, false, "$BEARER_TOKEN_FILE");
    }
    let Some(uid) = uid else {
        return Ok(None);
    };
    let name = format!("bt_u{uid}");
    if let Some(dir) = xdg_runtime_dir.filter(is_set) {
        let source = "$XDG_RUNTIME_DIR/bt_u<uid>";
        if let Some(token) = read_bearer_token_file(&dir.join(&name), true, source)? {
            return Ok(Some(token));
        }
    }
    match tmp_dir.filter(|dir| !dir.as_os_str().is_empty()) {
        Some(dir) => read_bearer_token_file(&dir.join(&name), true, "/tmp/bt_u<uid>"),
        None => Ok(None),
    }
}

/// Discover a WLCG Bearer / SciToken following the WLCG Bearer Token Discovery specification:
///
/// 1. `$BEARER_TOKEN` environment variable (non-empty after trimming);
/// 2. `$BEARER_TOKEN_FILE` path;
/// 3. `$XDG_RUNTIME_DIR/bt_u<uid>` (on Unix);
/// 4. `/tmp/bt_u<uid>` (on Unix).
pub fn discover_bearer_token() -> Result<Option<SecretString>> {
    let path_from = |name: &str| std::env::var_os(name).map(PathBuf::from);
    discover_bearer_token_with(
        std::env::var("BEARER_TOKEN").ok().as_deref(),
        path_from("BEARER_TOKEN_FILE").as_deref(),
        path_from("XDG_RUNTIME_DIR").as_deref(),
        cfg!(unix).then_some(Path::new("/tmp")),
        current_uid(),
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
        self.proxy = None;
        self.use_proxy = false;
        self.bearer_token = None;
        self.bearer_discovery = false;
        match credential {
            Credential::None => self,
            Credential::Proxy(path) => self.with_proxy(path.to_string_lossy()),
            Credential::Bearer(secret) => {
                self.bearer_token = Some(secret);
                self
            }
        }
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
    roots: &rustls::RootCertStore,
    proxy: Option<grid_trust::Loaded>,
    options: &RemoteOptions,
) -> Result<ureq::Agent> {
    let config = grid_trust::client_config(roots.clone(), proxy).map_err(Error::Remote)?;
    let per_host = options.max_concurrency.max(4);
    Ok(ureq::AgentBuilder::new()
        .tls_connector(grid_trust::tls_connector(
            Arc::new(config),
            options.read_timeout,
        ))
        .max_idle_connections(per_host.saturating_mul(8).max(100))
        .max_idle_connections_per_host(per_host)
        .redirects(0)
        .timeout_connect(options.connect_timeout)
        .timeout_read(options.read_timeout)
        .timeout_write(options.read_timeout)
        .build())
}

/// File-metadata fingerprint used to detect VOMS proxy renewal on disk.
#[derive(PartialEq, Eq)]
struct ProxyStamp {
    path: String,
    modified: Option<SystemTime>,
    len: u64,
    #[cfg(unix)]
    ino: u64,
}

fn proxy_stamp(path: &str) -> Option<ProxyStamp> {
    let meta = std::fs::metadata(path).ok()?;
    Some(ProxyStamp {
        path: path.to_owned(),
        modified: meta.modified().ok(),
        len: meta.len(),
        #[cfg(unix)]
        ino: std::os::unix::fs::MetadataExt::ino(&meta),
    })
}

struct ProxyState {
    agent: Option<ureq::Agent>,
    status: voms_proxy::Status,
    stamp: Option<ProxyStamp>,
}

impl ProxyState {
    /// Load the proxy referenced by `creds` if usable, returning any agent-construction error alongside the state.
    fn load(
        creds: &voms_proxy::Credentials,
        roots: &rustls::RootCertStore,
        options: &RemoteOptions,
    ) -> (Self, Option<Error>) {
        // Record the file fingerprint before reading so a concurrent renewal is detected on the next check.
        let stamp = creds.proxy.as_deref().and_then(proxy_stamp);
        let (status, loaded) = voms_proxy::examine(creds, voms_proxy::now());
        let built = loaded.map(|cert| build_agent(roots, Some(cert), options));
        let (agent, problem) = match built.transpose() {
            Ok(agent) => (agent, None),
            Err(err) => (None, Some(err)),
        };
        let state = Self {
            agent,
            status,
            stamp,
        };
        (state, problem)
    }
}

struct RemoteClientInner {
    roots: rustls::RootCertStore,
    plain_agent: ureq::Agent,
    proxy_state: Mutex<ProxyState>,
    initial_proxy_status: voms_proxy::Status,
    bearer_token: Option<SecretString>,
    header_origins: Vec<Origin>,
    options: RemoteOptions,
}

/// Resolved storage-door entry point and redirect trust policy for a remote URL.
#[derive(Clone)]
struct Door {
    /// Sanitized original URL, naming the file in errors.
    shown: String,
    /// Sanitized URL of the door itself.
    url: String,
    start: Target,
    scope: TrustScope,
}

struct ProbeInfo {
    target: Target,
    len: u64,
    validators: Validators,
}

/// Request specification applied to each hop along a redirect chain.
#[derive(Default)]
struct Ask<'a> {
    method: &'a str,
    /// HTTP method used after a `303 See Other` redirect (which also drops the request body).
    method_after_303: &'a str,
    /// Protocol headers sent on every hop.
    headers: &'a [(&'a str, &'a str)],
    /// Caller-supplied headers gated by [`should_send_request_header`].
    caller_headers: &'a [(&'a str, &'a str)],
    body: Option<&'a str>,
    range_count: usize,
    requested_bytes: u64,
}

type HopResult = std::result::Result<(Target, ureq::Response), HopFailure>;

/// Acquire `mutex`, panicking if poisoned (poisoning indicates an internal invariant failure).
fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().expect("mutex poisoned by an earlier panic")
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
        for (name, value) in &options.headers {
            validate_header(name, value)?;
        }
        let header_origins = options
            .header_origins
            .iter()
            .map(|raw| Origin::parse(raw))
            .collect::<Result<Vec<_>>>()?;
        let bearer_token = match &options.bearer_token {
            Some(secret) => Some(normalize_and_validate_bearer_token(
                secret.expose(),
                "RemoteOptions::bearer_token",
            )?),
            None if options.bearer_discovery => discover_bearer_token()?,
            None => None,
        };

        let creds = voms_proxy::Credentials::chosen(options.proxy.clone(), options.ca_dir.clone());
        let (roots, _) = grid_trust::roots(creds.authorities.as_deref());
        let (proxy_state, problem) = if options.use_proxy {
            ProxyState::load(&creds, &roots, &options)
        } else {
            let disabled = ProxyState {
                agent: None,
                status: voms_proxy::Status {
                    state: "none",
                    message: "Grid proxy authentication disabled".into(),
                    ..Default::default()
                },
                stamp: None,
            };
            (disabled, None)
        };
        if let Some(err) = problem {
            return Err(err);
        }
        if options.proxy.is_some() && proxy_state.agent.is_none() {
            return Err(Error::Remote(format!(
                "explicit grid proxy is not usable: {}",
                proxy_state.status.message
            )));
        }
        Ok(Self {
            inner: Arc::new(RemoteClientInner {
                plain_agent: build_agent(&roots, None, &options)?,
                roots,
                initial_proxy_status: proxy_state.status.clone(),
                proxy_state: Mutex::new(proxy_state),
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
        lock(&self.inner.proxy_state).status.clone()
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
        let options = &self.inner.options;
        if !options.use_proxy {
            return None;
        }
        let chosen =
            || voms_proxy::Credentials::chosen(options.proxy.clone(), options.ca_dir.clone());
        let mut state = lock(&self.inner.proxy_state);
        let stamp = match (&options.proxy, &state.stamp) {
            (Some(path), _) => proxy_stamp(path),
            (None, Some(stamp)) => proxy_stamp(&stamp.path),
            (None, None) => chosen().proxy.as_deref().and_then(proxy_stamp),
        };
        if stamp != state.stamp {
            (*state, _) = ProxyState::load(&chosen(), &self.inner.roots, options);
        }
        state.agent.clone()
    }

    fn operation_deadline(&self) -> Option<Instant> {
        // Treat timeouts that overflow `Instant` as no deadline rather than panicking.
        Instant::now().checked_add(self.inner.options.operation_timeout?)
    }

    fn resolve_door(&self, url: &str) -> Result<Door> {
        let resolved = resolve_url(url, self.inner.options.door_override.as_deref())?;
        let hop = Hop::parse_http(&resolved.url)?;
        let use_proxy = resolved.scheme != RemoteScheme::Http
            && self.has_proxy()
            && (resolved.is_wlcg_door || self.inner.options.proxy.is_some());
        let scope =
            TrustScope::from_resolved(&resolved, use_proxy, self.inner.header_origins.clone());
        let trust = scope.initial_trust();
        Ok(Door {
            url: sanitize_url(&resolved.url),
            shown: resolved.original,
            start: Target { hop, trust },
            scope,
        })
    }

    fn open_door(&self, url: &str, deadline: Option<Instant>) -> Result<(Door, ProbeInfo)> {
        let door = self.resolve_door(url)?;
        let probe = self.probe_length(&door, deadline)?;
        Ok((door, probe))
    }

    /// Open a remote ROOT file at `url`, probing its byte length via `HEAD` (with `Range: bytes=0-0`
    /// fallback if the server omits `Content-Length` or rejects `HEAD` with `400`/`403`/`405`/`501`).
    pub fn open(&self, url: &str) -> Result<RemoteFile> {
        let (door, probe) = self.open_door(url, self.operation_deadline())?;
        Ok(RemoteFile::new(self, &[url], 0, door, probe))
    }

    /// Open a remote ROOT file from an ordered slice of replica URLs for the same file.
    ///
    /// Probes replicas in order and opens the first reachable replica, recording its byte length
    /// and (when reported) Adler-32 checksum as identity invariants. If a subsequent read fails
    /// with a transport or server error (never [`Error::SourceChanged`]), reads transparently fail
    /// over to the next replica after verifying that its length and (when both replicas report
    /// one) Adler-32 checksum match.
    pub fn open_replicas(&self, urls: &[&str]) -> Result<RemoteFile> {
        let deadline = self.operation_deadline();
        let mut last_err = None;
        for (index, url) in urls.iter().enumerate() {
            if deadline.is_some_and(|dl| Instant::now() >= dl) {
                let timed_out = || Error::Remote("open_replicas timed out".into());
                return Err(last_err.unwrap_or_else(timed_out));
            }
            match self.open_door(url, deadline) {
                Ok((door, probe)) => return Ok(RemoteFile::new(self, urls, index, door, probe)),
                Err(err) => last_err = Some(err),
            }
        }
        Err(last_err.unwrap_or_else(|| {
            Error::Remote("open_replicas requires at least one replica URL".into())
        }))
    }

    /// Open a remote ROOT file whose exact `len` in bytes is already known, avoiding an initial
    /// `HEAD` round-trip.
    pub fn open_with_len(&self, url: &str, len: u64) -> Result<RemoteFile> {
        let door = self.resolve_door(url)?;
        let probe = ProbeInfo {
            target: door.start.clone(),
            len,
            validators: Validators::default(),
        };
        Ok(RemoteFile::new(self, &[url], 0, door, probe))
    }

    /// Issue a standalone `HEAD` metadata probe with `Want-Digest: adler32`, respecting
    /// `TrustScope`, redirects, `retry_delays`, and any registered observer.
    ///
    /// Unlike [`RemoteClient::open`], this never falls back to a `GET Range: bytes=0-0` request,
    /// so metadata checks pay strictly one `HEAD` round trip.
    pub fn head(&self, url: &str) -> Result<HeadInfo> {
        let deadline = self.operation_deadline();
        let door = self.resolve_door(url)?;
        let (target, len, validators) = self
            .head_door(&door, false, deadline)
            .map_err(|fail| self.describe_failure(&door.shown, &fail))?;
        Ok(HeadInfo {
            final_url: target.hop.as_str().to_owned(),
            len,
            adler32: validators.adler32,
            etag: validators.etag,
            last_modified: validators.last_modified,
        })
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
        if method.is_empty() || !method.bytes().all(is_http_tchar) {
            return Err(Error::Remote("invalid HTTP request method".into()));
        }
        for &(name, value) in headers {
            validate_header(name, value)?;
        }
        let deadline = self.operation_deadline();
        let door = self.resolve_door(url)?;
        let ask = Ask {
            method,
            method_after_303: "GET",
            caller_headers: headers,
            body,
            ..Ask::default()
        };
        let retryable = |fail: &HopFailure| {
            is_idempotent_method(method) && is_retryable_ureq(&fail.err, fail.used_proxy)
        };
        let (target, resp) = self
            .ask_door(&door, &ask, deadline, retryable, |_| true)
            .map_err(|fail| self.describe_failure(&door.shown, &fail))?;
        let status = resp.status();
        let mut text = Vec::new();
        let read = resp
            .into_reader()
            .take(MAX_TEXT_RESPONSE_BYTES + 1)
            .read_to_end(&mut text);
        let failure = match read {
            Err(err) => Some((
                classify_io_error(&err),
                format!("failed reading {method} response body ({err})"),
            )),
            Ok(_) if text.len() as u64 > MAX_TEXT_RESPONSE_BYTES => Some((
                RemoteFailure::Transport,
                format!(
                    "{method} response body exceeded {} MiB limit",
                    MAX_TEXT_RESPONSE_BYTES / (1024 * 1024)
                ),
            )),
            Ok(_) => None,
        };
        if let Some((kind, what)) = failure {
            let message = format!("{}: {what}", door.shown);
            self.emit_failure(&target.hop, kind, false, message.clone());
            return Err(Error::Remote(message));
        }
        let text = String::from_utf8(text)
            .unwrap_or_else(|e| String::from_utf8_lossy(e.as_bytes()).into_owned());
        Ok((target.hop.as_str().to_owned(), status, text))
    }

    fn emit(&self, event: RemoteEvent) {
        if let Some(observer) = &self.inner.options.observer {
            observer(&event);
        }
    }

    fn emit_failure(&self, hop: &Hop, kind: RemoteFailure, retryable: bool, message: String) {
        self.emit(RemoteEvent::Failure {
            url: hop.sanitized(),
            kind,
            retryable,
            message,
        });
    }

    /// Emit a failure event for `shown`, overriding retryability with `retryable`.
    fn emit_hop_failure(
        &self,
        shown: &str,
        fail: &HopFailure,
        retryable: bool,
    ) -> (RemoteFailure, Error) {
        let kind = classify_ureq_error(&fail.err, fail.used_proxy);
        let err = self.describe_failure(shown, fail);
        self.emit_failure(&fail.hop, kind.clone(), retryable, err.to_string());
        (kind, err)
    }

    fn agent_for_hop(&self, trust: HopTrust) -> (ureq::Agent, bool) {
        let proxied = trust.proxy.then(|| self.current_proxy_agent()).flatten();
        match proxied {
            Some(agent) => (agent, true),
            None => (self.inner.plain_agent.clone(), false),
        }
    }

    /// Attach client credentials and custom headers permitted by `trust`.
    fn apply_headers(
        &self,
        mut req: ureq::Request,
        trust: HopTrust,
        switched_to_get: bool,
    ) -> ureq::Request {
        if let Some(token) = self.inner.bearer_token.as_ref().filter(|_| trust.bearer) {
            // Allocate once with `concat` so wiping the buffer leaves no partial secret copy behind.
            let auth = ["Bearer ", token.expose()].concat();
            req = req.set("Authorization", &auth);
            voms_proxy::wipe(&mut auth.into_bytes());
        }
        if trust.headers {
            for (name, value) in &self.inner.options.headers {
                if !(switched_to_get && is_body_header(name)) {
                    req = req.set(name, value);
                }
            }
        }
        req
    }

    /// Send `ask` to `start`, following redirects within `scope`.
    fn send(&self, start: &Target, scope: &TrustScope, ask: &Ask) -> HopResult {
        follow_redirects(start, scope, |hop, trust, switched_to_get| {
            let (agent, used_proxy) = self.agent_for_hop(trust);
            let (method, body) = if switched_to_get {
                (ask.method_after_303, None)
            } else {
                (ask.method, ask.body)
            };
            let req = agent.request_url(method, &hop.0);
            let mut req = self.apply_headers(req, trust, switched_to_get);
            for (name, value) in ask.headers {
                req = req.set(name, value);
            }
            for (name, value) in ask.caller_headers {
                if should_send_request_header(name, trust.headers, switched_to_get) {
                    req = req.set(name, value);
                }
            }
            let sent = Instant::now();
            let answer = match body {
                Some(text) => req.send_string(text),
                None => req.call(),
            };
            let status = match &answer {
                Ok(resp) => Some(resp.status()),
                Err(ureq::Error::Status(code, _)) => Some(*code),
                Err(ureq::Error::Transport(_)) => None,
            };
            if let Some(status) = status {
                self.emit(RemoteEvent::Response {
                    url: hop.sanitized(),
                    method: static_http_method(method),
                    range_count: ask.range_count,
                    requested_bytes: ask.requested_bytes,
                    status,
                    elapsed: sent.elapsed(),
                });
            }
            (used_proxy, answer)
        })
    }

    /// Send `ask` to `door` with retries until success or permanent failure, emitting failures when `reported` is true.
    fn ask_door(
        &self,
        door: &Door,
        ask: &Ask,
        deadline: Option<Instant>,
        retryable: impl Fn(&HopFailure) -> bool,
        reported: impl Fn(&HopFailure) -> bool,
    ) -> HopResult {
        retry_remote(
            &self.inner.options.retry_delays,
            deadline,
            |fail: &HopFailure| retry_after_from_ureq(&fail.err),
            retryable,
            || {
                let answer = self.send(&door.start, &door.scope, ask);
                answer.inspect_err(|fail| {
                    if reported(fail) {
                        let retryable = is_retryable_ureq(&fail.err, fail.used_proxy);
                        self.emit_hop_failure(&door.shown, fail, retryable);
                    }
                })
            },
        )
    }

    /// Probe file length and validators via `HEAD`; when `fallback` allows falling back to a range GET,
    /// intermediate `HEAD` rejections that trigger fallback are not emitted as failures.
    fn head_door(
        &self,
        door: &Door,
        has_fallback: bool,
        deadline: Option<Instant>,
    ) -> std::result::Result<(Target, Option<u64>, Validators), HopFailure> {
        let ask = Ask {
            method: "HEAD",
            method_after_303: "HEAD",
            headers: &[("Want-Digest", "adler32")],
            ..Ask::default()
        };
        let (target, resp) = self.ask_door(
            door,
            &ask,
            deadline,
            |fail| is_retryable_ureq(&fail.err, fail.used_proxy),
            |fail| !(has_fallback && refuses_head(&fail.err)),
        )?;
        let len = content_length(&resp).filter(|_| (200..300).contains(&resp.status()));
        let validators = Validators::of(&resp);
        drain_keepalive(&mut resp.into_reader());
        Ok((target, len, validators))
    }

    fn probe_length(&self, door: &Door, deadline: Option<Instant>) -> Result<ProbeInfo> {
        match self.head_door(door, true, deadline) {
            Ok((target, Some(len), validators)) => Ok(ProbeInfo {
                target,
                len,
                validators,
            }),
            Ok((_, None, validators)) => {
                let probe = self.probe_length_via_range(door, true, deadline)?;
                Ok(ProbeInfo {
                    validators: probe.validators.or(validators),
                    ..probe
                })
            }
            Err(fail) if refuses_head(&fail.err) => {
                let retried_403 =
                    fail.used_proxy && matches!(fail.err, ureq::Error::Status(403, _));
                self.probe_length_via_range(door, !retried_403, deadline)
            }
            Err(fail) => Err(self.describe_failure(&door.shown, &fail)),
        }
    }

    fn probe_length_via_range(
        &self,
        door: &Door,
        retry_403: bool,
        deadline: Option<Instant>,
    ) -> Result<ProbeInfo> {
        let ask = Ask {
            method: "GET",
            method_after_303: "GET",
            headers: &[("Range", "bytes=0-0"), ("Want-Digest", "adler32")],
            range_count: 1,
            requested_bytes: 1,
            ..Ask::default()
        };
        let answer = self.ask_door(
            door,
            &ask,
            deadline,
            |fail| is_retryable_ureq(&fail.err, fail.used_proxy && retry_403),
            |fail| length_from_416(&fail.err) != Some(0),
        );
        let (target, resp) = match answer {
            Ok(answer) => answer,
            // An empty file has no byte 0 to ask for.
            Err(fail) if length_from_416(&fail.err) == Some(0) => {
                let resp = fail.err.into_response();
                return Ok(ProbeInfo {
                    target: door.start.clone(),
                    len: 0,
                    validators: resp.as_ref().map(Validators::of).unwrap_or_default(),
                });
            }
            Err(fail) => return Err(self.describe_failure(&door.shown, &fail)),
        };
        let status = resp.status();
        let len = match (status, content_range(&resp)) {
            (206, Some(ContentRange::Span { total, .. })) => total,
            (200, _) => content_length(&resp),
            _ => None,
        };
        let Some(len) = len else {
            let message = format!(
                "{}: server did not report file size in Content-Length or Content-Range (HTTP {status})",
                door.shown
            );
            let kind = RemoteFailure::UnexpectedStatus(status);
            self.emit_failure(&target.hop, kind, false, message.clone());
            return Err(Error::Remote(message));
        };
        let validators = Validators::of(&resp);
        if status == 206 {
            drain_keepalive(&mut resp.into_reader());
        }
        Ok(ProbeInfo {
            target,
            len,
            validators,
        })
    }

    /// Map a local grid proxy status to a structured [`RemoteFailure`] variant, if applicable.
    fn proxy_problem(&self) -> Option<&'static str> {
        match lock(&self.inner.proxy_state).status.state {
            "none" => {
                Some("no local grid proxy found (set $X509_USER_PROXY or run `voms-proxy-init`)")
            }
            "expired" => Some("local grid proxy is expired (renew with `voms-proxy-init`)"),
            _ => None,
        }
    }

    /// Classify a `ureq::Error` into `(RemoteFailure, Error)` for remote file `shown`.
    fn describe_failure(&self, shown: &str, fail: &HopFailure) -> Error {
        let what = match &fail.err {
            ureq::Error::Status(404 | 410, _) => {
                return Error::SourceChanged(format!("{shown}: remote file not found (HTTP 404/410)"));
            }
            ureq::Error::Status(412, _) => {
                return Error::SourceChanged(format!(
                    "{shown}: remote file changed during reading (HTTP 412 Precondition Failed)"
                ));
            }
            ureq::Error::Status(401, _) if fail.used_proxy => {
                "storage rejected the grid proxy (HTTP 401); check or renew your proxy with `voms-proxy-init`".into()
            }
            ureq::Error::Status(403, _) if fail.used_proxy => {
                "access refused (HTTP 403) — proxy lacks authorization or storage is busy".into()
            }
            ureq::Error::Status(code @ (401 | 403), _) => {
                let hint = if self.inner.bearer_token.is_some() {
                    "bearer token was rejected or lacks authorization".to_owned()
                } else {
                    self.proxy_problem().map_or_else(
                        || lock(&self.inner.proxy_state).status.message.clone(),
                        str::to_owned,
                    )
                };
                format!("access refused (HTTP {code}); {hint}")
            }
            ureq::Error::Status(code, resp) if is_followed_redirect(*code) => {
                if resp.header("Location").is_some() {
                    format!("storage redirected more than {MAX_REDIRECTS} times (HTTP {code})")
                } else {
                    let text = resp.status_text();
                    format!("storage answered HTTP {code} {text} without a Location header")
                }
            }
            ureq::Error::Status(code, resp) => {
                format!("storage answered HTTP {code} {}", resp.status_text())
            }
            ureq::Error::Transport(failure) => {
                if let Some(redirect) = refused_redirect(failure) {
                    redirect.to_string()
                } else if let Some(tls) = grid_trust::tls_error(failure) {
                    if !refuses_client_certificate(tls) {
                        format!("TLS error: {tls}")
                    } else {
                        let hint = if fail.used_proxy {
                            "storage rejected the client grid proxy (renew with `voms-proxy-init`)"
                        } else {
                            self.proxy_problem()
                                .unwrap_or("check your grid proxy with `hep-root proxy`")
                        };
                        format!("TLS client certificate rejected ({tls}); {hint}")
                    }
                } else if grid_trust::timed_out(failure) {
                    "connection or read timed out".into()
                } else {
                    format!("transport error ({})", describe_transport(failure))
                }
            }
        };
        Error::Remote(format!("{shown}: {what}"))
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

/// Request destination paired with the monotonic [`HopTrust`] level permitted for that hop.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Target {
    hop: Hop,
    trust: HopTrust,
}

/// Redirect trust boundary controlling when proxy certificates and custom headers may be sent.
#[derive(Debug, Clone)]
struct TrustScope {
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
        Self {
            allow_proxy,
            initial_is_https: resolved.scheme != RemoteScheme::Http,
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
            require_https: self.initial_is_https,
        }
    }

    fn is_initial(&self, hop: &Hop) -> bool {
        hop.host() == self.initial_host && hop.port() == self.initial_port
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
        let (host, port) = (hop.host(), hop.port());
        let doors = &wlcg_doors::snapshot().doors;
        let is_grid_storage = || {
            wlcg_doors::contains(doors, host, port)
                || wlcg_doors::same_site(doors, &self.initial_host, self.initial_port, host, port)
        };
        self.is_initial(hop) || self.initial_is_wlcg && is_grid_storage()
    }

    /// Returns `true` if `hop` may receive custom user headers.
    ///
    /// Scoped by default to the exact initial HTTPS origin `(scheme, host, port)` only; additional
    /// origins may be opted into via [`RemoteOptions::with_header_origins`].
    fn allows_headers(&self, hop: &Hop) -> bool {
        (self.initial_is_https && hop.is_https() && self.is_initial(hop))
            || self.extra_header_origins.iter().any(|o| o.matches(hop))
    }
}

/// Reason a redirect was rejected, wrapped inside the resulting `ureq::Error`.
#[derive(Debug)]
enum RefusedRedirect {
    /// An HTTPS/DAVS/ROOT door redirected to this `http://` origin, which answered plain HTTP rather
    /// than TLS.
    PlainHttpRedirect(String),
    /// A door redirected to a non-HTTP(S) scheme (such as `file://` or `ftp://`).
    DisallowedRedirectScheme(String),
    /// A door returned a syntactically invalid or unsafe `Location` header.
    InvalidRedirectLocation(&'static str),
}
use RefusedRedirect::{DisallowedRedirectScheme, InvalidRedirectLocation, PlainHttpRedirect};

impl std::fmt::Display for RefusedRedirect {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            PlainHttpRedirect(origin) => write!(
                f,
                "storage door redirected to {origin} which answered plain HTTP instead of HTTPS"
            ),
            DisallowedRedirectScheme(scheme) => write!(
                f,
                "storage door redirected to disallowed URI scheme '{scheme}'"
            ),
            InvalidRedirectLocation(why) => {
                write!(f, "storage door returned invalid redirect: {why}")
            }
        }
    }
}

impl std::error::Error for RefusedRedirect {}

impl From<RefusedRedirect> for ureq::Error {
    fn from(refused: RefusedRedirect) -> Self {
        std::io::Error::other(refused).into()
    }
}

fn refused_redirect(failure: &ureq::Transport) -> Option<&RefusedRedirect> {
    std::error::Error::source(failure)?
        .downcast_ref::<std::io::Error>()?
        .get_ref()?
        .downcast_ref()
}

struct HopFailure {
    hop: Hop,
    used_proxy: bool,
    err: ureq::Error,
}

fn spoke_plain_http(err: &ureq::Error) -> bool {
    let not_tls = rustls::Error::InvalidMessage(rustls::InvalidMessage::InvalidContentType);
    matches!(err, ureq::Error::Transport(t) if grid_trust::tls_error(t) == Some(&not_tls))
}

/// Return whether a transport error indicates client-certificate rejection by the TLS peer.
fn refuses_client_certificate(tls: &rustls::Error) -> bool {
    matches!(tls, rustls::Error::AlertReceived(alert) if grid_trust::refuses_certificate(*alert))
}

fn drain_keepalive(reader: &mut impl Read) {
    let _ = std::io::copy(
        &mut reader.take(KEEPALIVE_DRAIN_BYTES),
        &mut std::io::sink(),
    );
}

fn is_one_of(name: &str, known: &[&str]) -> bool {
    known.iter().any(|k| name.eq_ignore_ascii_case(k))
}

fn static_http_method(method: &str) -> &'static str {
    [
        "GET", "HEAD", "PROPFIND", "OPTIONS", "POST", "PUT", "DELETE", "MKCOL", "MOVE", "COPY",
    ]
    .into_iter()
    .find(|known| method.eq_ignore_ascii_case(known))
    .unwrap_or("OTHER")
}

fn is_idempotent_method(method: &str) -> bool {
    is_one_of(method, &["GET", "HEAD", "OPTIONS", "PROPFIND"])
}

/// Request-body framing headers that must be stripped when a `303 See Other` switches to `GET`.
fn is_body_header(name: &str) -> bool {
    is_one_of(
        name,
        &["content-type", "content-length", "content-encoding"],
    )
}

/// Decide whether caller header `name` may be sent on a hop. Drops body-framing headers after `303`.
/// Without `trusted_headers`, allows only non-sensitive protocol framing headers (e.g. WebDAV `PROPFIND`
/// `Depth` and `Content-Type` on `307`); strips all other headers (`Authorization`, `Cookie`, tokens, etc.).
fn should_send_request_header(name: &str, trusted_headers: bool, switched_to_get: bool) -> bool {
    if is_body_header(name) {
        return !switched_to_get;
    }
    trusted_headers || is_one_of(name, &["depth", "accept", "accept-language", "want-digest"])
}

fn classify_io_error(err: &std::io::Error) -> RemoteFailure {
    use std::io::ErrorKind::{TimedOut, WouldBlock};
    match err.kind() {
        TimedOut | WouldBlock => RemoteFailure::Timeout,
        _ => RemoteFailure::Transport,
    }
}

fn is_retryable_http_status(code: u16) -> bool {
    matches!(code, 408 | 429 | 500 | 502..=504 | 506..=599)
}

fn is_followed_redirect(code: u16) -> bool {
    matches!(code, 301 | 302 | 303 | 307 | 308)
}

/// Return whether a `HEAD` error indicates a server that supports `GET` only (fallback-eligible).
fn refuses_head(err: &ureq::Error) -> bool {
    matches!(err, ureq::Error::Status(400 | 403 | 405 | 501, _))
}

/// Extract total file length from an `HTTP 416` response carrying `Content-Range: bytes */<length>`.
fn length_from_416(err: &ureq::Error) -> Option<u64> {
    match err {
        ureq::Error::Status(416, resp) => match content_range(resp)? {
            ContentRange::Unsatisfied { total } => total,
            ContentRange::Span { .. } => None,
        },
        _ => None,
    }
}

fn classify_ureq_error(err: &ureq::Error, used_proxy: bool) -> RemoteFailure {
    match err {
        ureq::Error::Status(404 | 410, _) => RemoteFailure::NotFound,
        ureq::Error::Status(401, _) => RemoteFailure::Unauthorized,
        ureq::Error::Status(403, _) => RemoteFailure::Forbidden { used_proxy },
        ureq::Error::Status(code, _) if is_retryable_ureq(err, used_proxy) => {
            RemoteFailure::RetryableStatus(*code)
        }
        ureq::Error::Status(code, _) => RemoteFailure::UnexpectedStatus(*code),
        ureq::Error::Transport(t) => {
            if let Some(refused) = refused_redirect(t) {
                match refused {
                    PlainHttpRedirect(origin) => RemoteFailure::PlainHttpRedirect {
                        origin: origin.clone(),
                    },
                    _ => RemoteFailure::Transport,
                }
            } else if let Some(tls) = grid_trust::tls_error(t) {
                if refuses_client_certificate(tls) {
                    RemoteFailure::TlsCertificateRejected
                } else {
                    RemoteFailure::TlsError
                }
            } else if grid_trust::timed_out(t) {
                RemoteFailure::Timeout
            } else if t.kind() == ureq::ErrorKind::Dns {
                RemoteFailure::Dns
            } else {
                RemoteFailure::Transport
            }
        }
    }
}

/// Remove embedded URLs/query strings (including case-insensitive `: http...`) from transport
/// diagnostic strings so signed query parameters and credentials never leak.
fn sanitize_transport_text(raw: &str) -> String {
    let has_url = |text: &str| {
        let lower = text.to_ascii_lowercase();
        lower.contains("http://") || lower.contains("https://")
    };
    let end = raw.to_ascii_lowercase().find(": http");
    let trimmed = raw[..end.unwrap_or(raw.len())].trim();
    if !has_url(trimmed) {
        return trimmed.to_owned();
    }
    let words = trimmed.split_whitespace().map(|word| {
        if has_url(word) {
            sanitize_url(word.trim_matches(['\'', '"', '(', ')', ',']))
        } else {
            word.to_owned()
        }
    });
    words.collect::<Vec<_>>().join(" ")
}

fn describe_transport(failure: &ureq::Transport) -> String {
    let kind = failure.kind().to_string();
    // Never echo raw `BadHeader` / `InvalidUrl` / `InvalidProxyUrl` messages, as `ureq` includes
    // the full failing header line (e.g. `Authorization: Bearer ...`) or unredacted URL.
    if matches!(
        failure.kind(),
        ureq::ErrorKind::BadHeader | ureq::ErrorKind::InvalidUrl | ureq::ErrorKind::InvalidProxyUrl
    ) {
        return kind;
    }
    let root_cause =
        std::iter::successors(std::error::Error::source(failure), |err| err.source()).last();
    let details = [
        failure.message().map(str::to_owned),
        root_cause.map(ToString::to_string),
    ];
    let mut parts = vec![kind];
    for detail in details.into_iter().flatten() {
        let clean = sanitize_transport_text(&detail);
        if !clean.is_empty() && !parts.contains(&clean) {
            parts.push(clean);
        }
    }
    parts.join(": ")
}

/// Execute `send` on `start` and follow up to [`MAX_REDIRECTS`] redirects, passing each hop,
/// its monotonic [`HopTrust`], and whether a `303` switched the method to `GET`.
/// `send` returns `(response, used_proxy)`.
fn follow_redirects(
    start: &Target,
    scope: &TrustScope,
    mut send: impl FnMut(
        &Hop,
        HopTrust,
        bool,
    ) -> (bool, std::result::Result<ureq::Response, ureq::Error>),
) -> HopResult {
    let Target { mut hop, mut trust } = start.clone();
    let mut upgraded_from: Option<String> = None;
    let mut switched_to_get = false;

    for redirects_left in (0..=MAX_REDIRECTS).rev() {
        trust.require_https |= hop.is_https();
        // Monotonic trust latch: once any hop is untrusted (or downgraded), later hops can never
        // re-acquire proxy certificates, bearer tokens, or custom headers, even if redirected back
        // to initial_host.
        trust.proxy = trust.proxy && scope.allows_proxy(&hop);
        trust.headers = trust.headers && scope.allows_headers(&hop);
        trust.bearer = trust.bearer && hop.is_https() && scope.allows_headers(&hop);

        let (used_proxy, answer) = send(&hop, trust, switched_to_get);
        let fail = |hop, err| {
            Err(HopFailure {
                hop,
                used_proxy,
                err,
            })
        };
        let resp = match (answer, upgraded_from.take()) {
            (Ok(resp), _) => resp,
            (Err(err), Some(origin)) if spoke_plain_http(&err) => {
                return fail(hop, PlainHttpRedirect(origin).into());
            }
            (Err(err), _) => return fail(hop, err),
        };
        let status = resp.status();
        if !(300..400).contains(&status) {
            return Ok((Target { hop, trust }, resp));
        }
        let location = resp
            .header("Location")
            .filter(|_| is_followed_redirect(status) && redirects_left > 0);
        let next = match location.map(|location| hop.resolve_location(location)) {
            Some(Ok(next)) => next,
            Some(Err(err)) => return fail(hop, err),
            None => return fail(hop, ureq::Error::Status(status, resp)),
        };
        switched_to_get |= status == 303;
        drain_keepalive(&mut resp.into_reader());
        hop = if trust.require_https && !next.is_https() {
            // Downgrade attempt: permanently latch trust lost and probe over HTTPS.
            trust.proxy = false;
            trust.headers = false;
            trust.bearer = false;
            upgraded_from = Some(next.origin_string());
            next.upgrade_to_https()
        } else {
            next
        };
    }
    unreachable!("the last hop is never redirected")
}

fn is_retryable_ureq(err: &ureq::Error, used_proxy: bool) -> bool {
    use ureq::ErrorKind::{BadStatus, ConnectionFailed, Dns, Io};
    match err {
        ureq::Error::Transport(t) => {
            refused_redirect(t).is_none()
                && grid_trust::tls_error(t).is_none()
                && matches!(t.kind(), ConnectionFailed | Dns | BadStatus | Io)
        }
        ureq::Error::Status(403, _) => used_proxy, // EOS frequently answers 403 transiently under load.
        ureq::Error::Status(code, resp) => {
            is_retryable_http_status(*code)
                || is_followed_redirect(*code) && resp.header("Location").is_some()
        }
    }
}

/// Convert civil date `(year, month 1..=12, day 1..=31)` to days since UNIX epoch (1970-01-01).
fn civil_to_epoch_days(year: i64, month: u32, day: u32) -> Option<i64> {
    // Restrict to four-digit years per HTTP-date grammar so hostile years cannot overflow arithmetic below.
    if !(0..=9999).contains(&year) || !(1..=12).contains(&month) || !(1..=31).contains(&day) {
        return None;
    }
    let y = year - i64::from(month <= 2);
    let era = y.div_euclid(400);
    let yoe = y.rem_euclid(400);
    let doy = i64::from((153 * ((month + 9) % 12) + 2) / 5 + day - 1);
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    Some(era * 146_097 + doe - 719_468)
}

/// Parse RFC 9110 `Retry-After` (delta-seconds or IMF-fixdate) capped at [`MAX_RETRY_AFTER`].
fn parse_retry_after(header: &str, now_unix: i64) -> Option<Duration> {
    const MONTHS: [&str; 12] = [
        "jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec",
    ];
    if let Ok(secs) = header.trim().parse::<u64>() {
        return Some(Duration::from_secs(secs).min(MAX_RETRY_AFTER));
    }
    // IMF-fixdate: "Wed, 21 Oct 2015 07:28:00 GMT"
    let parts: Vec<&str> = header.split_whitespace().collect();
    let &[_, day, month, year, time, zone] = parts.as_slice() else {
        return None;
    };
    let month = MONTHS.iter().position(|m| month.eq_ignore_ascii_case(m))? as u32 + 1;
    let days = civil_to_epoch_days(year.parse().ok()?, month, day.parse().ok()?)?;
    let time: Vec<i64> = time
        .split(':')
        .map(|n| n.parse().ok())
        .collect::<Option<_>>()?;
    let &[hh @ 0..=23, mm @ 0..=59, ss @ 0..=60] = time.as_slice() else {
        return None;
    };
    if !zone.eq_ignore_ascii_case("GMT") {
        return None;
    }
    let until = days * 86_400 + hh * 3600 + mm * 60 + ss;
    let delta = until.saturating_sub(now_unix).max(0) as u64;
    Some(Duration::from_secs(delta).min(MAX_RETRY_AFTER))
}

fn retry_after_from_ureq(err: &ureq::Error) -> Option<Duration> {
    match err {
        ureq::Error::Status(429 | 503, resp) => {
            parse_retry_after(resp.header("Retry-After")?, voms_proxy::now())
        }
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
    let mut delays = delays.iter();
    loop {
        let err = match op() {
            Ok(val) => return Ok(val),
            Err(err) => err,
        };
        let Some(&delay) = delays.next().filter(|_| should_retry(&err)) else {
            return Err(err);
        };
        let wait = retry_after(&err).unwrap_or_else(|| jitter_duration(delay));
        if deadline.is_some_and(|dl| wait >= dl.saturating_duration_since(Instant::now())) {
            return Err(err);
        }
        std::thread::sleep(wait);
    }
}

fn parse_adler32_digest(header: &str) -> Option<String> {
    header.split(',').find_map(|piece| {
        let (algorithm, hex) = piece.split_once('=')?;
        let hex = hex.trim();
        // `from_str_radix` alone would accept a sign.
        if !algorithm.trim().eq_ignore_ascii_case("adler32") || hex.starts_with('+') {
            return None;
        }
        let sum = u32::from_str_radix(hex, 16).ok()?;
        Some(format!("{sum:08x}"))
    })
}

/// Execute `work` across `items` with at most `max_workers` scoped OS threads, preserving item order.
fn run_concurrent<T: Sync, R: Send>(
    items: &[T],
    max_workers: usize,
    work: impl Fn(&T) -> R + Sync,
) -> Vec<R> {
    let workers = max_workers.min(items.len());
    if workers <= 1 {
        return items.iter().map(work).collect();
    }
    let next = AtomicUsize::new(0);
    let results = Mutex::new(Vec::with_capacity(items.len()));
    std::thread::scope(|scope| {
        for _ in 0..workers {
            scope.spawn(|| {
                while let Some((idx, item)) = {
                    let idx = next.fetch_add(1, Ordering::Relaxed);
                    items.get(idx).map(|item| (idx, item))
                } {
                    let value = work(item);
                    lock(&results).push((idx, value));
                }
            });
        }
    });
    let mut out = results.into_inner().expect("every worker finished");
    out.sort_by_key(|(idx, _)| *idx);
    out.into_iter().map(|(_, value)| value).collect()
}

/// Return whether `kind` is a transient or server-side failure eligible for replica failover.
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

type Step<T> = std::result::Result<T, StepError>;

/// Reason a multi-range request was declined and requires fallback or step-down.
enum Refusal {
    TooMany,
    TooWide,
    Unsupported,
}

type Fetched<T> = Step<std::result::Result<T, Refusal>>;

/// Split `items` into contiguous batches of at most `max_count` items and `max_bytes` bytes (always
/// placing at least one item per batch so a single range > `max_bytes` still runs).
fn chunk_by_bytes<T>(
    items: &[T],
    max_count: usize,
    max_bytes: u64,
    len_of: impl Fn(&T) -> usize,
) -> Vec<&[T]> {
    let mut batches = Vec::new();
    let (mut start, mut bytes) = (0usize, 0u64);
    for (i, item) in items.iter().enumerate() {
        let len = len_of(item) as u64;
        if i > start && (i - start >= max_count || bytes.saturating_add(len) > max_bytes) {
            batches.push(&items[start..i]);
            (start, bytes) = (i, 0);
        }
        bytes = bytes.saturating_add(len);
    }
    if start < items.len() {
        batches.push(&items[start..]);
    }
    batches
}

/// Contiguous file slice `(offset, bytes)`.
type Span = (u64, Vec<u8>);

/// Extract each requested `(offset, len)` from `spans` using `find` to locate the covering span.
/// Moves a span's buffer without copying when it matches a single range exactly; returns `None` if any range is uncovered.
fn carve(
    mut spans: Vec<Span>,
    ranges: &[(u64, usize)],
    find: impl Fn(&[Span], u64, usize) -> Option<usize>,
) -> Option<Vec<Vec<u8>>> {
    let mut uses = vec![0usize; spans.len()];
    let mut cuts = Vec::with_capacity(ranges.len());
    for &(at, len) in ranges {
        if len == 0 {
            cuts.push(None);
            continue;
        }
        let idx = find(&spans, at, len)?;
        let from = (at - spans[idx].0) as usize;
        uses[idx] += 1;
        cuts.push(Some((idx, from, from + len)));
    }
    let mut out = Vec::with_capacity(ranges.len());
    for cut in cuts {
        out.push(match cut {
            None => Vec::new(),
            Some((idx, 0, end)) if uses[idx] == 1 && end == spans[idx].1.len() => {
                std::mem::take(&mut spans[idx].1)
            }
            Some((idx, from, end)) => spans[idx].1[from..end].to_vec(),
        });
    }
    Some(out)
}

/// Populate any `None` entries in `slots` by fetching their corresponding `ranges` via `read`.
fn fill_missing(
    ranges: &[(u64, usize)],
    mut slots: Vec<Option<Vec<u8>>>,
    read: impl FnOnce(&[(u64, usize)]) -> Result<Vec<Vec<u8>>>,
) -> Result<Vec<Vec<u8>>> {
    let missing: Vec<usize> = (0..slots.len()).filter(|&i| slots[i].is_none()).collect();
    if !missing.is_empty() {
        let asked: Vec<_> = missing.iter().map(|&i| ranges[i]).collect();
        for (i, bytes) in missing.into_iter().zip(read(&asked)?) {
            slots[i] = Some(bytes);
        }
    }
    let filled = slots
        .into_iter()
        .map(|slot| slot.expect("every range was read"));
    Ok(filled.collect())
}

/// Bounded in-memory LRU cache of aligned fixed-size blocks (`Arc<[u8]>`).
struct BlockCache {
    block_size: usize,
    max_bytes: usize,
    epoch: u64,
    blocks: Lru<Arc<[u8]>>,
}

impl BlockCache {
    fn new(max_bytes: usize, read_ahead_bytes: usize) -> Self {
        Self {
            block_size: read_ahead_bytes.max(1).min(max_bytes.max(1)),
            max_bytes,
            epoch: 0,
            blocks: Lru::default(),
        }
    }

    fn get_all_present(&mut self, first: u64, last: u64) -> Option<Vec<Arc<[u8]>>> {
        if !(first..=last).all(|block| self.blocks.contains(block)) {
            return None;
        }
        (first..=last).map(|block| self.blocks.get(block)).collect()
    }

    fn insert_if_epoch(&mut self, epoch: u64, block: u64, data: Arc<[u8]>) {
        if epoch == self.epoch && !data.is_empty() {
            let size = data.len();
            self.blocks
                .insert(block, data, size, usize::MAX, self.max_bytes);
        }
    }

    fn invalidate(&mut self, new_epoch: u64) {
        self.epoch = new_epoch;
        self.blocks = Lru::default();
    }
}

/// Thread-safe [`BlockCache`] wrapper caching immutable sizing parameters and atomic hit/miss counters outside the lock.
struct FileCache {
    blocks: Mutex<BlockCache>,
    block_size: u64,
    max_bytes: usize,
    hits: AtomicU64,
    misses: AtomicU64,
}

impl FileCache {
    fn new(options: &RemoteOptions) -> Self {
        let blocks = BlockCache::new(options.block_cache_bytes, options.read_ahead_bytes);
        Self {
            block_size: blocks.block_size as u64,
            max_bytes: blocks.max_bytes,
            blocks: Mutex::new(blocks),
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
        }
    }

    /// Inclusive `(first_block, last_block)` indices covering `len > 0` bytes starting at `offset`.
    fn blocks_of(&self, offset: u64, len: usize) -> (u64, u64) {
        let last = offset + len as u64 - 1;
        (offset / self.block_size, last / self.block_size)
    }

    /// Copy `out.len()` bytes starting at `offset` from contiguous cached `blocks`.
    fn copy_out<'a>(
        &self,
        blocks: impl IntoIterator<Item = &'a Arc<[u8]>>,
        offset: u64,
        mut out: &mut [u8],
    ) {
        let mut skip = (offset % self.block_size) as usize;
        for block in blocks {
            let len = out.len().min(block.len() - skip);
            let (filled, rest) = out.split_at_mut(len);
            filled.copy_from_slice(&block[skip..skip + len]);
            (skip, out) = (0, rest);
        }
        debug_assert!(out.is_empty());
    }
}

/// State of the currently active replica URL.
#[derive(Clone)]
struct ActiveReplica {
    generation: u64,
    index: usize,
    door: Door,
    /// Last redirected disk-server target cached for direct range GETs.
    cached_target: Target,
    validators: Validators,
}

struct RemoteFileInner {
    client: RemoteClient,
    replica_urls: Vec<String>,
    failover_lock: Mutex<()>,
    active: Mutex<ActiveReplica>,
    resolved_sanitized: String,
    len: u64,
    opened: Validators,
    spans: AtomicUsize,
    wire_bytes: AtomicU64,
    requests: AtomicU64,
    multipart_fallbacks: AtomicU64,
    cache: Option<FileCache>,
    last_failure: Mutex<Option<RemoteFailure>>,
}

/// Remote ROOT file implementing [`ByteSource`] over HTTPS/WebDAV (including WLCG `root://` and
/// `davs://` doors with automatic local VOMS proxy authentication, optional WLCG Bearer tokens,
/// replica failover, and an optional bounded LRU block cache).
pub struct RemoteFile {
    inner: Box<RemoteFileInner>,
}

/// Response validator and error-reporting context bound to the hop that answered a range request.
struct Responder<'a> {
    file: &'a RemoteFile,
    active: &'a ActiveReplica,
    hop: &'a Hop,
}

impl Responder<'_> {
    fn failed(&self, kind: RemoteFailure, retryable: bool, what: impl Display) -> StepError {
        let err = Error::Remote(format!("{}: {what}", self.active.door.shown));
        self.file.record_failure(self.hop, kind, retryable, err)
    }

    /// Record and return an `Error::SourceChanged` failure when the remote file's content/metadata changed.
    fn changed(&self, what: impl Display) -> StepError {
        let err = Error::SourceChanged(format!("{}: {what}", self.active.door.shown));
        self.file
            .record_failure(self.hop, RemoteFailure::Transport, false, err)
    }

    fn interrupted(&self, what: &str, cause: &std::io::Error) -> StepError {
        self.failed(
            classify_io_error(cause),
            true,
            format_args!("{what} ({cause})"),
        )
    }

    /// Verify an optional server-reported file length against the opened file length.
    fn check_len(&self, source: &str, reported: Option<u64>) -> Step<()> {
        let len = self.file.inner.len;
        match reported {
            Some(got) if got != len => Err(self.changed(format_args!(
                "remote file length changed ({source} {got}, expected {len})"
            ))),
            _ => Ok(()),
        }
    }

    /// Verify `ETag` and `Last-Modified` response headers against the validators captured at open.
    fn check_validators(&self, resp: &ureq::Response) -> Step<()> {
        let opened = &self.active.validators;
        let (name, expected) = match (&opened.etag, &opened.last_modified) {
            (Some(etag), _) => ("ETag", etag),
            (None, Some(modified)) => ("Last-Modified", modified),
            (None, None) => return Ok(()),
        };
        match validator_header(resp, name) {
            Some(got) if got != *expected => {
                Err(self.changed(format_args!("remote file {name} changed during reading")))
            }
            _ => Ok(()),
        }
    }

    /// Verify an `HTTP 206` `Content-Range` header matches the requested `offset` and `len`.
    fn check_single_range(
        &self,
        resp: &ureq::Response,
        offset: u64,
        len: u64,
        range: &str,
    ) -> Step<()> {
        let transport = RemoteFailure::Transport;
        let Some(raw) = resp.header("Content-Range") else {
            let what = format_args!("missing Content-Range header on HTTP 206 for {range}");
            return Err(self.failed(transport, false, what));
        };
        match parse_content_range(raw) {
            Some(ContentRange::Span {
                total: Some(total), ..
            }) if total < offset + len => Err(self.changed(format_args!(
                "remote file shrank (Content-Range reports total {total}, requested {range})"
            ))),
            Some(ContentRange::Span {
                offset: got,
                length,
                total,
            }) => {
                if (got, length) != (offset, len) {
                    let end = got.saturating_add(length);
                    let what = format_args!(
                        "Content-Range mismatch for {range}: server returned bytes {got}..{end}"
                    );
                    return Err(self.failed(transport, true, what));
                }
                self.check_len("Content-Range reports total", total)
            }
            Some(ContentRange::Unsatisfied { total: Some(total) })
                if total != self.file.inner.len =>
            {
                Err(self.changed(format_args!(
                    "remote file length changed (Content-Range reports total {total}, requested {range})"
                )))
            }
            Some(ContentRange::Unsatisfied { .. }) => {
                let what = format_args!(
                    "server returned unsatisfied Content-Range '{raw}' on HTTP 206 for {range}"
                );
                Err(self.failed(transport, true, what))
            }
            None => {
                let what =
                    format_args!("invalid Content-Range header '{raw}' on HTTP 206 for {range}");
                Err(self.failed(transport, true, what))
            }
        }
    }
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

    fn new(
        client: &RemoteClient,
        replica_urls: &[&str],
        index: usize,
        door: Door,
        probe: ProbeInfo,
    ) -> Self {
        let options = &client.inner.options;
        Self {
            inner: Box::new(RemoteFileInner {
                client: client.clone(),
                replica_urls: replica_urls.iter().map(|&url| url.to_owned()).collect(),
                failover_lock: Mutex::new(()),
                resolved_sanitized: door.url.clone(),
                len: probe.len,
                opened: probe.validators.clone(),
                spans: AtomicUsize::new(options.max_ranges_per_request.max(1)),
                wire_bytes: AtomicU64::new(0),
                requests: AtomicU64::new(0),
                multipart_fallbacks: AtomicU64::new(0),
                cache: (options.block_cache_bytes > 0).then(|| FileCache::new(options)),
                last_failure: Mutex::new(None),
                active: Mutex::new(ActiveReplica {
                    generation: 0,
                    index,
                    door,
                    cached_target: probe.target,
                    validators: probe.validators,
                }),
            }),
        }
    }

    fn active(&self) -> MutexGuard<'_, ActiveReplica> {
        lock(&self.inner.active)
    }

    fn options(&self) -> &RemoteOptions {
        &self.inner.client.inner.options
    }

    fn cache_epoch(&self) -> u64 {
        let cache = self.inner.cache.as_ref();
        cache.map_or(0, |cache| lock(&cache.blocks).epoch)
    }

    fn invalidate_cache(&self) {
        if let Some(cache) = &self.inner.cache {
            let mut blocks = lock(&cache.blocks);
            let next = blocks.epoch + 1;
            blocks.invalidate(next);
        }
    }

    /// Sanitized HTTPS/HTTP door URL resolved for this file (credentials and query tokens stripped).
    pub fn resolved_url(&self) -> &str {
        &self.inner.resolved_sanitized
    }

    /// Zero-based index of the currently active replica URL (always `0` for single-URL files).
    pub fn active_replica_index(&self) -> usize {
        self.active().index
    }

    /// Returns `true` if this file is configured to present a loaded VOMS proxy certificate.
    pub fn uses_proxy(&self) -> bool {
        self.active().door.scope.allow_proxy && self.inner.client.has_proxy()
    }

    /// Optional Adler-32 checksum reported by the storage door in `Digest: adler32=...` on `HEAD`.
    pub fn adler32(&self) -> Option<&str> {
        self.inner.opened.adler32.as_deref()
    }

    /// Optional Adler-32 checksum reported by the storage door at open (alias for [`Self::adler32`]).
    pub fn checksum(&self) -> Option<&str> {
        self.adler32()
    }

    /// Optional `ETag` validator captured when the remote file was opened.
    pub fn etag(&self) -> Option<&str> {
        self.inner.opened.etag.as_deref()
    }

    /// Optional `Last-Modified` validator captured when the remote file was opened.
    pub fn last_modified(&self) -> Option<&str> {
        self.inner.opened.last_modified.as_deref()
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
        let cache = self.inner.cache.as_ref();
        cache.map_or(0, |cache| cache.hits.load(Ordering::Relaxed))
    }

    /// Total block-cache misses fetched from storage when [`RemoteOptions::block_cache_bytes`] is enabled.
    pub fn block_cache_misses(&self) -> u64 {
        let cache = self.inner.cache.as_ref();
        cache.map_or(0, |cache| cache.misses.load(Ordering::Relaxed))
    }

    /// Structured classification of the most recent remote read failure on this file, cleared
    /// automatically on a successful read.
    pub fn last_failure(&self) -> Option<RemoteFailure> {
        lock(&self.inner.last_failure).clone()
    }

    fn check_deadline(&self, deadline: Option<Instant>) -> Result<()> {
        if deadline.is_none_or(|dl| Instant::now() < dl) {
            return Ok(());
        }
        let (hop, shown) = {
            let active = self.active();
            (active.cached_target.hop.clone(), active.door.shown.clone())
        };
        let err = Error::Remote(format!("{shown}: operation timed out"));
        Err(self
            .record_failure(&hop, RemoteFailure::Timeout, false, err)
            .err)
    }

    /// Attempt to fail over to the next replica URL after a transport or server error on
    /// `failed_generation`. Returns `Ok(true)` if the active replica advanced (either by this call
    /// or concurrently by another worker), `Ok(false)` if no remaining replica is reachable, or
    /// `Err(Error::SourceChanged)` if a reachable replica serves a different file length or
    /// Adler-32 checksum.
    fn try_failover(&self, failed_generation: u64, deadline: Option<Instant>) -> Result<bool> {
        let _one_at_a_time = lock(&self.inner.failover_lock);
        let (failed_index, expected_adler32) = {
            let active = self.active();
            if active.generation != failed_generation {
                return Ok(true);
            }
            (active.index, active.validators.adler32.clone())
        };
        let replicas = self.inner.replica_urls.iter().enumerate();
        for (index, url) in replicas.skip(failed_index + 1) {
            self.check_deadline(deadline)?;
            // Skip unreachable or missing replicas and continue trying the remaining list.
            let Ok((door, mut probe)) = self.inner.client.open_door(url, deadline) else {
                continue;
            };
            let expected_len = self.inner.len;
            let mismatch = match (&expected_adler32, &probe.validators.adler32) {
                _ if probe.len != expected_len => Some(format!(
                    "length mismatch (got {} bytes, expected {expected_len} bytes)",
                    probe.len
                )),
                (Some(expected), Some(got)) if got != expected => Some(format!(
                    "Adler-32 checksum mismatch (got {got}, expected {expected})"
                )),
                _ => None,
            };
            if let Some(what) = mismatch {
                self.invalidate_cache();
                let shown = door.shown;
                return Err(Error::SourceChanged(format!(
                    "{shown}: failover replica {index} {what}"
                )));
            }
            probe.validators.adler32 = expected_adler32.or(probe.validators.adler32);
            *self.active() = ActiveReplica {
                generation: failed_generation.wrapping_add(1),
                index,
                door,
                cached_target: probe.target,
                validators: probe.validators,
            };
            let spans = self.options().max_ranges_per_request.max(1);
            self.inner.spans.store(spans, Ordering::Relaxed);
            self.invalidate_cache();
            return Ok(true);
        }
        Ok(false)
    }

    /// Run `attempt` until it succeeds, retrying transient failures and then failing over to the next
    /// replica.
    fn with_failover<T>(
        &self,
        deadline: Option<Instant>,
        mut attempt: impl FnMut() -> Step<T>,
    ) -> Result<T> {
        loop {
            self.check_deadline(deadline)?;
            let generation = self.active().generation;
            let step = retry_remote(
                &self.options().retry_delays,
                deadline,
                |step: &StepError| step.retry_after,
                |step| step.retryable,
                &mut attempt,
            );
            let failed = match step {
                Ok(done) => return Ok(done),
                Err(failed) => failed,
            };
            if matches!(failed.err, Error::SourceChanged(_)) {
                self.invalidate_cache();
                return Err(failed.err);
            }
            if !failed.failover_eligible || !self.try_failover(generation, deadline)? {
                return Err(failed.err);
            }
        }
    }

    /// Issue a `Range` GET against the cached disk-server target (preserving its monotonic
    /// [`HopTrust`]), falling back to the door URL if the cached redirect token expired or failed
    /// (without doubling `200`, `412`, changed-length `416`, or multi-range `400`/`416` answers).
    fn get_range_once(
        &self,
        active: &ActiveReplica,
        range: &str,
        range_count: usize,
        requested_bytes: u64,
    ) -> HopResult {
        let mut headers = vec![("Range", range)];
        match (&active.validators.etag, &active.validators.last_modified) {
            (Some(etag), _) if is_strong_etag(etag) => headers.push(("If-Match", etag)),
            (None, Some(modified)) => headers.push(("If-Unmodified-Since", modified)),
            _ => {}
        }
        let ask = Ask {
            method: "GET",
            method_after_303: "GET",
            headers: &headers,
            range_count,
            requested_bytes,
            ..Ask::default()
        };
        let client = &self.inner.client;
        let send = |target: &Target| {
            self.inner.requests.fetch_add(1, Ordering::Relaxed);
            client.send(target, &active.door.scope, &ask)
        };

        let (cached, door) = (&active.cached_target, &active.door.start);
        let answer = send(cached);
        let is_final = match &answer {
            Ok((_, resp)) => matches!(resp.status(), 200 | 206),
            Err(fail) => match fail.err {
                ureq::Error::Status(412, _) => true,
                ureq::Error::Status(400 | 416, _) if range_count > 1 => true,
                _ => self.changed_len_from_416(&fail.err).is_some(),
            },
        };
        if is_final || cached.hop == door.hop {
            return answer;
        }
        if let Err(fail) = &answer {
            client.emit_hop_failure(&active.door.shown, fail, true);
        }
        let answer = send(door);
        if !matches!(&answer, Ok((_, resp)) if resp.status() == 206) {
            let mut current = self.active();
            if current.generation == active.generation && current.cached_target == *cached {
                current.cached_target = door.clone();
            }
        }
        answer
    }

    /// Cache the redirected disk-server `target` for `active`, unless a replica failover intervened.
    fn cache_target(&self, active: &ActiveReplica, target: &Target) {
        let mut current = self.active();
        if current.generation == active.generation {
            current.cached_target = target.clone();
        }
    }

    /// Return the total file length from an `HTTP 416` error if it differs from the opened file length.
    fn changed_len_from_416(&self, err: &ureq::Error) -> Option<u64> {
        length_from_416(err).filter(|&len| len != self.inner.len)
    }

    fn map_hop_failure(&self, active: &ActiveReplica, fail: &HopFailure) -> StepError {
        if let Some(got) = self.changed_len_from_416(&fail.err) {
            let err = Error::SourceChanged(format!(
                "{}: remote file length changed (HTTP 416 reports total {got}, expected {})",
                active.door.shown, self.inner.len
            ));
            return self.record_failure(
                &fail.hop,
                RemoteFailure::UnexpectedStatus(416),
                false,
                err,
            );
        }
        let retryable = is_retryable_ureq(&fail.err, fail.used_proxy);
        let shown = &active.door.shown;
        let (kind, err) = self.inner.client.emit_hop_failure(shown, fail, retryable);
        StepError {
            retry_after: retry_after_from_ureq(&fail.err),
            ..self.fail_step(kind, retryable, err)
        }
    }

    fn record_failure(
        &self,
        hop: &Hop,
        kind: RemoteFailure,
        retryable: bool,
        err: Error,
    ) -> StepError {
        let message = err.to_string();
        self.inner
            .client
            .emit_failure(hop, kind.clone(), retryable, message);
        self.fail_step(kind, retryable, err)
    }

    /// Record a step failure whose event has already been emitted to the observer.
    fn fail_step(&self, kind: RemoteFailure, retryable: bool, err: Error) -> StepError {
        let failover_eligible =
            !matches!(err, Error::SourceChanged(_)) && is_failover_eligible_failure(&kind);
        *lock(&self.inner.last_failure) = Some(kind);
        StepError {
            err,
            retryable,
            retry_after: None,
            failover_eligible,
        }
    }

    fn count_wire_bytes(&self, body: &NotedReader<impl Read>) {
        self.inner
            .wire_bytes
            .fetch_add(body.bytes_read, Ordering::Relaxed);
    }

    /// Fill `buf` from `offset` with one request. Returns the cache epoch the bytes belong to.
    fn read_at_once(&self, offset: u64, buf: &mut [u8]) -> Step<u64> {
        let epoch = self.cache_epoch();
        let active = self.active().clone();
        let len = buf.len() as u64;
        let range = format!("bytes={offset}-{}", offset + len - 1);
        let (target, resp) = self
            .get_range_once(&active, &range, 1, len)
            .map_err(|fail| self.map_hop_failure(&active, &fail))?;
        let responder = Responder {
            file: self,
            active: &active,
            hop: &target.hop,
        };
        let status = resp.status();
        if status != 206 && !(status == 200 && (offset, len) == (0, self.inner.len)) {
            return Err(responder.failed(
                RemoteFailure::UnexpectedStatus(status),
                false,
                format_args!("requested {range}, got HTTP {status} (server ignored Range header)"),
            ));
        }
        responder.check_validators(&resp)?;
        // Without Content-Length, verify a full-file HTTP 200 ends at the opened file length (no trailing bytes).
        let mut check_end = false;
        if status == 206 {
            responder.check_single_range(&resp, offset, len, &range)?;
            self.cache_target(&active, &target);
        } else if let Some(raw) = resp.header("Content-Length") {
            let Ok(got) = raw.trim().parse() else {
                let what = format_args!("invalid Content-Length header on HTTP 200 for {range}");
                return Err(responder.failed(RemoteFailure::Transport, false, what));
            };
            responder.check_len("HTTP 200 Content-Length reports", Some(got))?;
        } else {
            check_end = true;
        }

        let mut body = NotedReader::new(resp.into_reader());
        let read = body.read_exact(buf);
        let mut grew = false;
        if read.is_ok() && check_end {
            grew = matches!(body.read(&mut [0u8]), Ok(1));
        } else if read.is_ok() {
            drain_keepalive(&mut body);
        }
        self.count_wire_bytes(&body);
        if grew {
            return Err(responder.changed(format_args!(
                "remote file grew beyond {len} bytes on HTTP 200 response"
            )));
        }
        read.map_err(|err| {
            let cause = body.failed.as_ref().unwrap_or(&err);
            responder.interrupted(&format!("failed reading range {range}"), cause)
        })?;
        Ok(epoch)
    }

    fn read_at_uncached(
        &self,
        offset: u64,
        buf: &mut [u8],
        deadline: Option<Instant>,
    ) -> Result<u64> {
        self.with_failover(deadline, || self.read_at_once(offset, buf))
    }

    fn read_at_cached(
        &self,
        cache: &FileCache,
        offset: u64,
        buf: &mut [u8],
        deadline: Option<Instant>,
    ) -> Result<()> {
        let (first, last) = cache.blocks_of(offset, buf.len());
        let mut blocks: Vec<Option<Arc<[u8]>>> = {
            let mut held = lock(&cache.blocks);
            (first..=last).map(|block| held.blocks.get(block)).collect()
        };
        let missing: Vec<u64> = (first..=last)
            .zip(&blocks)
            .filter_map(|(block, held)| held.is_none().then_some(block))
            .collect();
        let hits = blocks.len() - missing.len();
        cache.hits.fetch_add(hits as u64, Ordering::Relaxed);

        // Fetch contiguous runs of missing aligned blocks in a single HTTP request per run.
        for run in missing.chunk_by(|a, b| a + 1 == *b) {
            let start = run[0] * cache.block_size;
            let len = run.len() as u64 * cache.block_size;
            let mut bytes = vec![0u8; len.min(self.inner.len - start) as usize];
            let epoch = self.read_at_uncached(start, &mut bytes, deadline)?;
            cache.misses.fetch_add(run.len() as u64, Ordering::Relaxed);
            let fetched: Vec<Arc<[u8]>> = bytes
                .chunks(cache.block_size as usize)
                .map(Arc::from)
                .collect();
            let mut held = lock(&cache.blocks);
            for (&block, data) in run.iter().zip(fetched) {
                held.insert_if_epoch(epoch, block, Arc::clone(&data));
                blocks[(block - first) as usize] = Some(data);
            }
        }
        cache.copy_out(blocks.iter().flatten(), offset, buf);
        Ok(())
    }

    /// Serve `[offset, offset + len)` directly from the block cache if every covering block is resident.
    fn try_read_range_from_cache(&self, offset: u64, len: usize) -> Option<Vec<u8>> {
        let cache = self.inner.cache.as_ref()?;
        if len == 0 {
            return Some(Vec::new());
        }
        if len > cache.max_bytes {
            return None;
        }
        let (first, last) = cache.blocks_of(offset, len);
        let blocks = lock(&cache.blocks).get_all_present(first, last)?;
        cache.hits.fetch_add(blocks.len() as u64, Ordering::Relaxed);
        let mut out = vec![0u8; len];
        cache.copy_out(&blocks, offset, &mut out);
        Some(out)
    }

    fn check_bounds(&self, offset: u64, len: usize) -> Result<()> {
        let size = self.inner.len;
        match offset.checked_add(len as u64) {
            Some(end) if end <= size => Ok(()),
            _ => Err(Error::format(
                offset,
                format_args!(
                    "read of {len} bytes at byte {offset} runs past end of {} ({size} bytes)",
                    self.describe()
                ),
            )),
        }
    }

    fn read_at_inner(&self, offset: u64, buf: &mut [u8], deadline: Option<Instant>) -> Result<()> {
        if buf.is_empty() {
            return Ok(());
        }
        self.check_bounds(offset, buf.len())?;
        self.check_deadline(deadline)?;
        match &self.inner.cache {
            Some(cache) if buf.len() <= cache.max_bytes => {
                self.read_at_cached(cache, offset, buf, deadline)
            }
            _ => self.read_at_uncached(offset, buf, deadline).map(drop),
        }
    }

    /// Issue a single multi-range HTTP request for `ranges` (or a single-range GET if only one is non-empty).
    fn fetch_many_once(&self, ranges: &[(u64, usize)]) -> Fetched<Vec<Vec<u8>>> {
        let asked: Vec<_> = ranges.iter().copied().filter(|r| r.1 > 0).collect();
        let spans = match asked[..] {
            [] => Vec::new(),
            [(offset, len)] => {
                let mut bytes = vec![0u8; len];
                self.read_at_once(offset, &mut bytes)?;
                vec![(offset, bytes)]
            }
            _ => match self.fetch_spans_once(&asked)? {
                Ok(spans) => spans,
                Err(refusal) => return Ok(Err(refusal)),
            },
        };
        let find = |spans: &[Span], at: u64, len: usize| {
            spans.iter().position(|(start, bytes)| {
                at.checked_sub(*start)
                    .and_then(|from| from.checked_add(len as u64))
                    .is_some_and(|end| end <= bytes.len() as u64)
            })
        };
        Ok(carve(spans, ranges, find).ok_or(Refusal::Unsupported))
    }

    /// Issue a multi-range `Range` GET for two or more ranges and return the server-supplied byte spans.
    fn fetch_spans_once(&self, ranges: &[(u64, usize)]) -> Fetched<Vec<Span>> {
        let active = self.active().clone();
        let asked_bytes: u64 = ranges.iter().map(|&(_, len)| len as u64).sum();
        if asked_bytes > self.options().max_batch_bytes {
            return Ok(Err(Refusal::TooWide));
        }
        let specs: Vec<String> = ranges
            .iter()
            .map(|&(at, len)| format!("{at}-{}", at + len as u64 - 1))
            .collect();
        let header = format!("bytes={}", specs.join(","));
        let (target, resp) = match self.get_range_once(&active, &header, ranges.len(), asked_bytes)
        {
            Ok(answer) => answer,
            Err(fail)
                if matches!(fail.err, ureq::Error::Status(400 | 416, _))
                    && self.changed_len_from_416(&fail.err).is_none() =>
            {
                return Ok(Err(Refusal::TooMany));
            }
            Err(fail) => return Err(self.map_hop_failure(&active, &fail)),
        };
        let responder = Responder {
            file: self,
            active: &active,
            hop: &target.hop,
        };
        match resp.status() {
            206 => responder.check_validators(&resp)?,
            200 => {
                responder.check_validators(&resp)?;
                responder.check_len("HTTP 200 Content-Length reports", content_length(&resp))?;
                // Apache/nginx `MaxRanges` frequently answers `200 OK` when a Range header
                // exceeds its span limit; step down (`64 -> 16`) before disabling multipart.
                return Ok(Err(if ranges.len() > 16 {
                    Refusal::TooMany
                } else {
                    Refusal::Unsupported
                }));
            }
            _ => return Ok(Err(Refusal::Unsupported)),
        }
        let spans = match resp.header("Content-Type").and_then(parse_boundary) {
            Some(boundary) => {
                self.read_parts(&responder, resp.into_reader(), &boundary, asked_bytes)?
            }
            None => self.read_coalesced(&responder, resp, asked_bytes)?,
        };
        if spans.is_ok() {
            self.cache_target(&active, &target);
        }
        Ok(spans)
    }

    /// Parse all byte spans from a `multipart/byteranges` response body.
    fn read_parts(
        &self,
        responder: &Responder,
        body: impl Read,
        boundary: &str,
        asked_bytes: u64,
    ) -> Fetched<Vec<Span>> {
        let mut body = NotedReader::new(body);
        let parsed = parse_parts(&mut body, boundary, asked_bytes);
        self.count_wire_bytes(&body);
        let parts = match (parsed, &body.failed) {
            (Ok(parts), _) => parts,
            (Err(_), Some(cause)) => {
                let what = "connection interrupted during multipart range read";
                return Err(responder.interrupted(what, cause));
            }
            (Err(what), None) if what.contains("truncated") => {
                return Err(responder.failed(RemoteFailure::Transport, true, what));
            }
            (Err(_), None) => return Ok(Err(Refusal::Unsupported)),
        };
        for part in &parts {
            responder.check_len("multipart Content-Range reports total", part.total)?;
        }
        let spans = parts.into_iter().map(|part| (part.offset, part.bytes));
        Ok(Ok(spans.collect()))
    }

    /// Read a coalesced single-span `HTTP 206` response covering multiple requested ranges.
    fn read_coalesced(
        &self,
        responder: &Responder,
        resp: ureq::Response,
        asked_bytes: u64,
    ) -> Fetched<Vec<Span>> {
        let source = "Content-Range reports total";
        let transport = RemoteFailure::Transport;
        let Some(raw) = resp.header("Content-Range") else {
            let what = "missing Content-Range header on HTTP 206 multi-range response";
            return Err(responder.failed(transport, false, what));
        };
        let (offset, length, total) = match parse_content_range(raw) {
            Some(ContentRange::Span {
                offset,
                length,
                total,
            }) => (offset, length, total),
            Some(ContentRange::Unsatisfied { total }) => {
                responder.check_len(source, total)?;
                return Ok(Err(Refusal::Unsupported));
            }
            None => {
                let what = format_args!(
                    "invalid Content-Range header '{raw}' on HTTP 206 multi-range response"
                );
                return Err(responder.failed(transport, true, what));
            }
        };
        let most = asked_bytes
            .saturating_mul(2)
            .saturating_add(multipart::MAX_OVERHEAD_BYTES);
        let Some(len) = usize::try_from(length).ok().filter(|_| length <= most) else {
            return Ok(Err(Refusal::TooWide));
        };
        responder.check_len(source, total)?;

        let mut bytes = Vec::with_capacity(len.min(1 << 20));
        let mut body = NotedReader::new(resp.into_reader());
        let read = body.by_ref().take(length).read_to_end(&mut bytes);
        if read.is_ok() && bytes.len() == len {
            drain_keepalive(&mut body);
        }
        self.count_wire_bytes(&body);
        read.map_err(|err| {
            let cause = body.failed.as_ref().unwrap_or(&err);
            let what = "connection interrupted during coalesced range read";
            responder.interrupted(what, cause)
        })?;
        if bytes.len() != len {
            let what = format_args!(
                "coalesced range body truncated (expected {len} bytes, got {})",
                bytes.len()
            );
            return Err(responder.failed(transport, true, what));
        }
        Ok(Ok(vec![(offset, bytes)]))
    }

    fn one_at_a_time(
        &self,
        ranges: &[(u64, usize)],
        deadline: Option<Instant>,
    ) -> Result<Vec<Vec<u8>>> {
        let coalesced = joined(ranges, self.options().join_gap);
        let read = run_concurrent(&coalesced, self.options().max_concurrency, |&(at, len)| {
            let mut bytes = vec![0u8; len];
            self.read_at_inner(at, &mut bytes, deadline)?;
            Ok((at, bytes))
        });
        let spans = read.into_iter().collect::<Result<Vec<Span>>>()?;
        // Spans are sorted and disjoint, so each range lies in the last span starting at or before `at`.
        let find = |spans: &[Span], at: u64, _| spans.partition_point(|s| s.0 <= at).checked_sub(1);
        Ok(carve(spans, ranges, find).expect("every requested range lies inside a coalesced span"))
    }

    fn fallback_one_at_a_time(
        &self,
        ranges: &[(u64, usize)],
        deadline: Option<Instant>,
    ) -> Result<Vec<Vec<u8>>> {
        self.inner
            .multipart_fallbacks
            .fetch_add(1, Ordering::Relaxed);
        let url = self.active().cached_target.hop.sanitized();
        self.inner.client.emit(RemoteEvent::MultipartFallback {
            url,
            range_count: ranges.len(),
            requested_bytes: ranges.iter().map(|&(_, len)| len as u64).sum(),
        });
        self.one_at_a_time(ranges, deadline)
    }

    fn read_ranges_uncached(
        &self,
        ranges: &[(u64, usize)],
        deadline: Option<Instant>,
    ) -> Result<Vec<Vec<u8>>> {
        let limit = self.inner.spans.load(Ordering::Relaxed);
        if ranges.len() <= 1 || self.options().max_ranges_per_request <= 1 {
            return self.one_at_a_time(ranges, deadline);
        }
        if limit <= 1 {
            return self.fallback_one_at_a_time(ranges, deadline);
        }

        let mut batch = Batch {
            file: self,
            ranges,
            deadline,
            read: vec![None; ranges.len()],
        };
        let all: Vec<usize> = (0..ranges.len()).collect();
        let round = batch.fetch(&batch.chunks(&all, limit))?;
        if round.unsupported {
            self.inner.spans.store(1, Ordering::Relaxed);
        } else if !round.too_many.is_empty() {
            batch.step_down(round)?;
        }
        fill_missing(ranges, batch.read, |missing| {
            self.fallback_one_at_a_time(missing, deadline)
        })
    }
}

/// State of an in-flight multi-range read; ranges are tracked by index into `ranges`.
struct Batch<'a> {
    file: &'a RemoteFile,
    ranges: &'a [(u64, usize)],
    deadline: Option<Instant>,
    read: Vec<Option<Vec<u8>>>,
}

/// Ranges remaining unread after a multi-range batch round.
#[derive(Default)]
struct Round {
    /// Range indices from batches rejected for exceeding server span limits.
    too_many: Vec<usize>,
    /// Largest rejected batch size (used to pick the next step-down batch size).
    largest_refused: usize,
    too_wide: bool,
    unsupported: bool,
}

impl Batch<'_> {
    fn chunks<'i>(&self, indices: &'i [usize], max_count: usize) -> Vec<&'i [usize]> {
        let max_bytes = self.file.options().max_batch_bytes;
        chunk_by_bytes(indices, max_count, max_bytes, |&i| self.ranges[i].1)
    }

    /// Execute each batch in `chunks` concurrently up to `max_concurrency`.
    fn fetch(&mut self, chunks: &[&[usize]]) -> Result<Round> {
        let workers = self.file.options().max_concurrency;
        let answers = run_concurrent(chunks, workers, |indices| {
            let asked: Vec<_> = indices.iter().map(|&i| self.ranges[i]).collect();
            self.file
                .with_failover(self.deadline, || self.file.fetch_many_once(&asked))
        });
        let mut round = Round::default();
        for (indices, answer) in chunks.iter().zip(answers) {
            match answer? {
                Ok(read) => {
                    for (&i, bytes) in indices.iter().zip(read) {
                        self.read[i] = Some(bytes);
                    }
                }
                Err(Refusal::TooMany) => {
                    round.too_many.extend_from_slice(indices);
                    round.largest_refused = round.largest_refused.max(indices.len());
                }
                Err(Refusal::TooWide) => round.too_wide = true,
                Err(Refusal::Unsupported) => round.unsupported = true,
            }
        }
        Ok(round)
    }

    /// Retry `too_many` ranges in progressively smaller batches (probing one batch first to discover
    /// an accepted batch size), falling back to single-range reads if no multi-range size succeeds.
    fn step_down(&mut self, mut refused: Round) -> Result<()> {
        let spans = &self.file.inner.spans;
        let mut too_wide = false;
        for step in STEP_DOWNS {
            if step >= refused.largest_refused || refused.too_many.len() <= 1 {
                continue;
            }
            self.file.check_deadline(self.deadline)?;
            let chunks = self.chunks(&refused.too_many, step);
            let probed = chunks[0].len();
            if probed >= refused.largest_refused {
                continue;
            }
            let probe = self.fetch(&chunks[..1])?;
            if !probe.too_many.is_empty() {
                refused.largest_refused = probed;
                continue;
            }
            if probe.too_wide {
                return Ok(());
            }
            let mut rest = Round::default();
            if !probe.unsupported {
                spans.fetch_min(step, Ordering::Relaxed);
                rest = self.fetch(&chunks[1..])?;
            }
            if probe.unsupported || rest.unsupported {
                spans.store(1, Ordering::Relaxed);
                return Ok(());
            }
            if rest.too_many.is_empty() {
                return Ok(());
            }
            too_wide |= rest.too_wide;
            refused = rest;
        }
        if refused.too_many.len() > 1 && !too_wide {
            spans.store(1, Ordering::Relaxed);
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
        self.read_at_inner(offset, buf, deadline)?;
        *lock(&self.inner.last_failure) = None;
        Ok(())
    }

    fn describe(&self) -> String {
        self.active().door.shown.clone()
    }

    fn read_ranges(&self, ranges: &[(u64, usize)]) -> Result<Vec<Vec<u8>>> {
        if ranges.is_empty() {
            return Ok(Vec::new());
        }
        let deadline = self.inner.client.operation_deadline();
        for &(offset, len) in ranges {
            self.check_bounds(offset, len)?;
        }
        let cached = ranges
            .iter()
            .map(|&(offset, len)| self.try_read_range_from_cache(offset, len))
            .collect();
        let read = fill_missing(ranges, cached, |missing| {
            self.read_ranges_uncached(missing, deadline)
        })?;
        *lock(&self.inner.last_failure) = None;
        Ok(read)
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
            Self::open_with(location, &RemoteClient::default_client()?)
        } else {
            Self::open_local(location)
        }
    }

    /// Open a local path or remote URL, reusing `client` (and its TLS connection pool + loaded
    /// VOMS proxy) when `location` is remote.
    pub fn open_with(location: &str, client: &RemoteClient) -> Result<Self> {
        if is_remote_url(location) {
            client.open(location).map(Self::Remote)
        } else {
            Self::open_local(location)
        }
    }

    fn open_local(location: &str) -> Result<Self> {
        match strip_file_url(location) {
            Some(path) => LocalFile::open(path),
            None => LocalFile::open(location),
        }
        .map(Self::Local)
    }

    /// Open a batch of local paths and/or remote URLs, constructing at most one [`RemoteClient`]
    /// if any input is remote.
    pub fn open_many<S: AsRef<str>>(locations: &[S], options: &RemoteOptions) -> Result<Vec<Self>> {
        let locations = locations.iter().map(AsRef::as_ref);
        if locations.clone().any(is_remote_url) {
            let client = RemoteClient::new(options.clone())?;
            locations.map(|loc| Self::open_with(loc, &client)).collect()
        } else {
            locations.map(Self::open_local).collect()
        }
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
        for hostile in [
            "Thu, 01 Jan 9223372036854775807 00:00:00 GMT",
            "Thu, 01 Jan -9223372036854775808 00:00:00 GMT",
            "Thu, 01 Jan 99999999999999 00:00:00 GMT",
            "Thu, 01 Jan 10000 00:00:00 GMT",
            "Thu, 00 Jan 2026 00:00:00 GMT",
            "Thu, 01 Jan 2026 24:00:00 GMT",
            "Thu, 01 Jan 2026 00:00 GMT",
            "Thu, 01 Jan 2026 00:00:00 CET",
            "-5",
            "18446744073709551616",
        ] {
            assert_eq!(parse_retry_after(hostile, base_unix), None, "{hostile}");
        }
        assert_eq!(
            parse_retry_after("Fri, 31 Dec 9999 23:59:60 GMT", i64::MIN),
            Some(MAX_RETRY_AFTER)
        );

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
            std::io::Error::other(InvalidRedirectLocation("invalid port")).into();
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
        let chunks = chunk_by_bytes(&ranges, 10, 100, |r| r.1);
        // [40, 40] = 80; adding 40 -> 120 > 100 so split; [40] = 40; adding 150 > 100 so split; [150] alone; [30].
        assert_eq!(chunks.len(), 4);
        assert_eq!(chunks[0], &ranges[0..2]);
        assert_eq!(chunks[1], &ranges[2..3]);
        assert_eq!(chunks[2], &ranges[3..4]);
        assert_eq!(chunks[3], &ranges[4..5]);
    }

    #[test]
    fn head_info_debug_redacts_signed_query_and_userinfo() {
        let info = HeadInfo {
            final_url: "https://user:pass@pool.example.org:1094/f.root?authz=SECRET&x=1".into(),
            len: Some(7),
            adler32: None,
            etag: None,
            last_modified: None,
        };
        let shown = format!("{info:?}");
        assert!(
            shown.contains("https://pool.example.org:1094/f.root"),
            "{shown}"
        );
        assert!(shown.contains("len: Some(7)"), "{shown}");
        assert!(!shown.contains("SECRET"), "{shown}");
        assert!(!shown.contains("user:pass"), "{shown}");
        assert!(info.final_url.ends_with("?authz=SECRET&x=1"));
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
        assert_eq!(cache.blocks.size(), 30);

        // Access block 0 so block 1 becomes least recently used.
        assert_eq!(cache.blocks.get(0).as_deref(), Some(&[0u8; 10][..]));
        // Inserting block 3 must evict block 1, keeping 0, 2, 3.
        cache.insert_if_epoch(0, 3, Arc::from([3u8; 10]));
        assert_eq!(cache.blocks.size(), 30);
        assert!(cache.blocks.get(1).is_none());
        assert_eq!(cache.blocks.get(0).as_deref(), Some(&[0u8; 10][..]));
        assert_eq!(cache.blocks.get(2).as_deref(), Some(&[2u8; 10][..]));
        assert_eq!(cache.blocks.get(3).as_deref(), Some(&[3u8; 10][..]));

        // Stale epoch inserts are silently ignored.
        cache.insert_if_epoch(99, 4, Arc::from([4u8; 10]));
        assert!(cache.blocks.get(4).is_none());

        // get_all_present requires every block in the range to be present.
        assert!(cache.get_all_present(0, 3).is_none());
        assert_eq!(cache.get_all_present(2, 3).unwrap().len(), 2);

        // Invalidation clears everything and advances epoch.
        cache.invalidate(1);
        assert_eq!(cache.blocks.size(), 0);
        assert!(cache.blocks.get(0).is_none());
        cache.insert_if_epoch(0, 0, Arc::from([9u8; 10]));
        assert!(
            cache.blocks.get(0).is_none(),
            "old epoch insert must be ignored"
        );
        cache.insert_if_epoch(1, 0, Arc::from([7u8; 10]));
        assert_eq!(cache.blocks.get(0).as_deref(), Some(&[7u8; 10][..]));
    }

    #[test]
    fn concurrent_invalidations_leave_the_block_cache_usable() {
        let options = RemoteOptions::new()
            .without_proxy()
            .with_block_cache_bytes(1000)
            .with_read_ahead_bytes(10);
        let client = RemoteClient::new(options).unwrap();
        // Nothing is requested: the length is given and no byte is read.
        let file = client.open_with_len("http://127.0.0.1:9/f", 100).unwrap();
        std::thread::scope(|scope| {
            for _ in 0..8 {
                scope.spawn(|| (0..2000).for_each(|_| file.invalidate_cache()));
            }
        });
        let epoch = file.cache_epoch();
        assert_eq!(epoch, 16_000);
        let cache = file.inner.cache.as_ref().unwrap();
        let block: Arc<[u8]> = Arc::from([7u8; 10]);
        lock(&cache.blocks).insert_if_epoch(epoch, 3, Arc::clone(&block));
        assert_eq!(file.try_read_range_from_cache(32, 5), Some(vec![7; 5]));
        file.invalidate_cache();
        lock(&cache.blocks).insert_if_epoch(epoch, 3, block);
        assert_eq!(file.try_read_range_from_cache(32, 5), None);
    }
}
