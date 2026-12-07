//! Remote ROOT file access over WLCG/EOS `root://`, `davs://`, `https://`, and `http://` URLs
//! (gated behind the optional `remote` Cargo feature).
//!
//! - **WLCG door translation** via [`wlcg_doors`]: maps `root://<host>[:port]//<path>` URLs
//!   (e.g. `root://cmseos.fnal.gov//store/...`, `root://eoscms.cern.ch//eos/...`,
//!   `root://eospublic.cern.ch//eos/opendata/...`) to their active CRIC HTTPS/WebDAV doors.
//! - **Automatic VOMS proxy discovery & mTLS** via [`voms_proxy`] and [`grid_trust`]: locates
//!   `$X509_USER_PROXY` or `/tmp/x509up_u<euid>`, verifies RFC 3820 proxy permissions and expiry,
//!   and trusts embedded WebPKI + CERN + IGTF CAs plus `$X509_CERT_DIR`.
//! - **Credential isolation**: grid proxy client certificates and custom headers are presented
//!   only over HTTPS to trusted storage endpoints (same institutional site or listed WLCG door)
//!   and are stripped automatically if redirected to third-party or plain-HTTP hosts.
//! - **High-throughput byte-range I/O**: batches up to 256 ranges per `multipart/byteranges`
//!   request across up to 6 concurrent connections (`std::thread::scope`), caches disk-server
//!   redirects, adapts batch sizes on `400`/`416`, and falls back to 64 KiB gap-joined concurrent
//!   single-range reads when a server does not support multipart responses.

pub mod multipart;

use std::io::Read;
use std::path::Path;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use crate::error::{Error, Result};
use crate::source::{is_remote_url, joined, strip_file_url, ByteSource, LocalFile};
use multipart::{
    parse_boundary, parse_content_range, parse_parts, ContentRange, NotedReader, Part,
};

/// Default maximum ranges requested in one `multipart/byteranges` GET.
const DEFAULT_MAX_RANGES: usize = 256;
/// Default maximum cumulative requested payload bytes per `multipart/byteranges` batch (128 MiB).
const DEFAULT_MAX_BATCH_BYTES: u64 = 128 * 1024 * 1024;
/// Step-down batch sizes attempted when a storage rejects a large `Range` header with 400 or 416.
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

/// Strip any `@userinfo`, `?query`, and `#fragment` from a URL so credentials and signed tokens
/// never appear in [`ByteSource::describe`] or error diagnostics.
pub fn sanitize_url(url: &str) -> String {
    let trimmed = url.trim();
    let Some((scheme, rest)) = trimmed.split_once("://") else {
        return trimmed.to_owned();
    };
    let rest_no_frag = rest.split('#').next().unwrap_or(rest);
    let rest_no_query = rest_no_frag.split('?').next().unwrap_or(rest_no_frag);
    let (authority, path) = match rest_no_query.find('/') {
        Some(idx) => (&rest_no_query[..idx], &rest_no_query[idx..]),
        None => (rest_no_query, ""),
    };
    let host_port = authority.rsplit_once('@').map_or(authority, |(_, hp)| hp);
    format!("{scheme}://{host_port}{path}")
}

/// Extract `scheme://host[:port]` without userinfo, path, query, or fragment.
fn url_origin(url: &str) -> String {
    let Some((scheme, rest)) = url.split_once("://") else {
        return url.to_owned();
    };
    let authority = rest.split(['/', '?', '#']).next().unwrap_or_default();
    let host_port = authority.rsplit_once('@').map_or(authority, |(_, hp)| hp);
    format!("{scheme}://{host_port}")
}

/// Split an authority (`[user@]host[:port]`) into `(has_userinfo, lowercase_host, Option<port>)`.
fn parse_authority(authority: &str) -> Result<(bool, String, Option<u16>)> {
    let (has_userinfo, host_port) = match authority.rsplit_once('@') {
        Some((_, hp)) => (true, hp),
        None => (false, authority),
    };
    if host_port.is_empty() {
        return Err(Error::Remote("remote URL is missing a hostname".into()));
    }
    if host_port.starts_with('[') {
        // Bracketed IPv6 literal: [::1] or [::1]:8443
        let Some(end) = host_port.find(']') else {
            return Err(Error::Remote(format!(
                "malformed IPv6 host in URL authority '{host_port}'"
            )));
        };
        let host = host_port[..=end].to_ascii_lowercase();
        let after = &host_port[end + 1..];
        let port = if after.is_empty() {
            None
        } else if let Some(p) = after.strip_prefix(':') {
            let parsed = p
                .parse::<u16>()
                .ok()
                .filter(|&n| n != 0)
                .ok_or_else(|| Error::Remote(format!("invalid port '{p}' in URL")))?;
            Some(parsed)
        } else {
            return Err(Error::Remote(format!(
                "malformed URL authority '{host_port}'"
            )));
        };
        return Ok((has_userinfo, host, port));
    }
    let (host, port) = match host_port.rsplit_once(':') {
        Some((h, p)) => {
            let parsed = p
                .parse::<u16>()
                .ok()
                .filter(|&n| n != 0)
                .ok_or_else(|| Error::Remote(format!("invalid port '{p}' in URL")))?;
            (h, Some(parsed))
        }
        None => (host_port, None),
    };
    let host = host.to_ascii_lowercase();
    if host.is_empty() {
        return Err(Error::Remote("remote URL has an empty hostname".into()));
    }
    Ok((has_userinfo, host, port))
}

/// Parse and resolve a `root://`, `davs://`, `https://`, or `http://` URL into a concrete HTTP(S)
/// endpoint.
///
/// For `root://` URLs, `door_override` (if provided, e.g. `"https://localhost:8443"`) takes
/// precedence over the compiled-in [`wlcg_doors::snapshot`] registry.
pub fn resolve_url(url: &str, door_override: Option<&str>) -> Result<ResolvedUrl> {
    let trimmed = url.trim();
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

    let rest_no_frag = rest.split('#').next().unwrap_or(rest);
    let (before_query, query) = match rest_no_frag.split_once('?') {
        Some((b, q)) => (b, Some(q)),
        None => (rest_no_frag, None),
    };
    let (authority, raw_path) = match before_query.find('/') {
        Some(idx) => (&before_query[..idx], &before_query[idx..]),
        None => (before_query, ""),
    };
    let (has_userinfo, host, port_opt) = parse_authority(authority)?;
    if has_userinfo && matches!(scheme, RemoteScheme::Root | RemoteScheme::Davs) {
        return Err(Error::Remote(format!(
            "URL '{}' must not embed userinfo credentials before '@'",
            sanitize_url(trimmed)
        )));
    }
    let original = sanitize_url(trimmed);
    let snap = wlcg_doors::snapshot();

    match scheme {
        RemoteScheme::Root => {
            let norm_path = format!("/{}", raw_path.trim_start_matches('/'));
            let (origin, target_host, target_port, target_site) = if let Some(ov) = door_override {
                let ov_trimmed = ov.trim().trim_end_matches('/');
                let ov_rest = ov_trimmed
                    .strip_prefix("https://")
                    .or_else(|| ov_trimmed.strip_prefix("HTTPS://"))
                    .or_else(|| ov_trimmed.strip_prefix("davs://"))
                    .or_else(|| ov_trimmed.strip_prefix("DAVS://"))
                    .ok_or_else(|| {
                        Error::Remote(format!(
                            "door_override '{ov}' must start with https:// or davs://"
                        ))
                    })?;
                let ov_auth = ov_rest.split(['/', '?', '#']).next().unwrap_or_default();
                let (_, oh, op) = parse_authority(ov_auth)?;
                let port = op.unwrap_or(443);
                let site = wlcg_doors::site_for(&snap.doors, &oh, port);
                (format!("https://{oh}:{port}"), oh, port, site)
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
                let origin = format!("https://{}:{}", door.host, door.port);
                (
                    origin,
                    door.host.clone(),
                    door.port,
                    Some(door.site.clone()),
                )
            };
            let full = match query {
                Some(q) => format!("{origin}{norm_path}?{q}"),
                None => format!("{origin}{norm_path}"),
            };
            Ok(ResolvedUrl {
                original,
                url: full,
                scheme,
                host: target_host,
                port: target_port,
                site: target_site,
                is_wlcg_door: true,
            })
        }
        RemoteScheme::Davs => {
            let port = port_opt.unwrap_or(443);
            let path = if raw_path.is_empty() { "/" } else { raw_path };
            let authority_out = match port_opt {
                Some(p) => format!("{host}:{p}"),
                None => host.clone(),
            };
            let full = match query {
                Some(q) => format!("https://{authority_out}{path}?{q}"),
                None => format!("https://{authority_out}{path}"),
            };
            let site = wlcg_doors::site_for(&snap.doors, &host, port);
            Ok(ResolvedUrl {
                original,
                url: full,
                scheme,
                host,
                port,
                site,
                is_wlcg_door: true,
            })
        }
        RemoteScheme::Https => {
            let port = port_opt.unwrap_or(443);
            let path = if raw_path.is_empty() { "/" } else { raw_path };
            let authority_out = match port_opt {
                Some(p) => format!("{host}:{p}"),
                None => host.clone(),
            };
            let full = match query {
                Some(q) => format!("https://{authority_out}{path}?{q}"),
                None => format!("https://{authority_out}{path}"),
            };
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
            let port = port_opt.unwrap_or(80);
            let path = if raw_path.is_empty() { "/" } else { raw_path };
            let authority_out = match port_opt {
                Some(p) => format!("{host}:{p}"),
                None => host.clone(),
            };
            let full = match query {
                Some(q) => format!("http://{authority_out}{path}?{q}"),
                None => format!("http://{authority_out}{path}"),
            };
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
    /// Extra HTTP headers (e.g. `Authorization: Bearer ...`), automatically dropped on
    /// cross-site or plain-HTTP redirects.
    pub headers: Vec<(String, String)>,
    /// Optional explicit `https://host:port` WebDAV door override for `root://` URLs.
    pub door_override: Option<String>,
    /// Retry backoff schedule for transient network/storage errors (`408`/`429`/`5xx`/EOS `403`).
    pub retry_delays: Vec<Duration>,
    /// Maximum byte ranges requested in one `multipart/byteranges` GET (default `256`).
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
            .field("door_override", &self.door_override)
            .field("retry_delays", &self.retry_delays)
            .field("max_ranges_per_request", &self.max_ranges_per_request)
            .field("max_batch_bytes", &self.max_batch_bytes)
            .field("max_concurrency", &self.max_concurrency)
            .field("join_gap", &self.join_gap)
            .field("connect_timeout", &self.connect_timeout)
            .field("read_timeout", &self.read_timeout)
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
) -> Result<ureq::Agent> {
    grid_trust::agent_with_timeouts(roots, proxy, connect_timeout, read_timeout)
        .map_err(Error::Remote)
}

struct RemoteClientInner {
    plain_agent: ureq::Agent,
    proxied_agent: Option<ureq::Agent>,
    proxy_status: voms_proxy::Status,
    explicit_proxy: bool,
    options: RemoteOptions,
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
        let explicit_proxy = options.proxy.is_some();
        let creds = voms_proxy::Credentials::chosen(options.proxy.clone(), options.ca_dir.clone());
        let (roots, _) = grid_trust::roots(creds.authorities.as_deref());

        let (proxy_status, loaded) = if options.use_proxy {
            voms_proxy::examine(&creds, voms_proxy::now())
        } else {
            let st = voms_proxy::Status {
                state: "none",
                message: "Grid proxy authentication disabled".into(),
                ..Default::default()
            };
            (st, None)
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
            )?),
            None => None,
        };
        let plain_agent = build_agent(roots, None, options.connect_timeout, options.read_timeout)?;

        Ok(Self {
            inner: Arc::new(RemoteClientInner {
                plain_agent,
                proxied_agent,
                proxy_status,
                explicit_proxy,
                options,
            }),
        })
    }

    /// Construct a client with default options (auto-discovering `$X509_USER_PROXY` /
    /// `/tmp/x509up_u<euid>` and `$X509_CERT_DIR`).
    pub fn default_client() -> Result<Self> {
        Self::new(RemoteOptions::default())
    }

    /// Diagnostic status of the discovered or configured VOMS proxy.
    pub fn proxy_status(&self) -> &voms_proxy::Status {
        &self.inner.proxy_status
    }

    /// Returns `true` if a valid RFC 3820 grid proxy is loaded and ready for WLCG doors.
    pub fn has_proxy(&self) -> bool {
        self.inner.proxied_agent.is_some()
    }

    /// Open a remote ROOT file at `url`, probing its byte length via `HEAD` (with `Range: bytes=0-0`
    /// fallback if the server omits `Content-Length`).
    pub fn open(&self, url: &str) -> Result<RemoteFile> {
        let resolved = resolve_url(url, self.inner.options.door_override.as_deref())?;
        let use_proxy = self.should_use_proxy(&resolved);
        let scope = TrustScope::from_resolved(&resolved, use_proxy);
        let (final_url, len, adler32) = self.probe_length(&resolved, &scope)?;
        Ok(RemoteFile::from_parts(
            self.clone(),
            resolved,
            final_url,
            len,
            adler32,
            scope,
        ))
    }

    /// Open a remote ROOT file whose exact `len` in bytes is already known, avoiding an initial
    /// `HEAD` round-trip.
    pub fn open_with_len(&self, url: &str, len: u64) -> Result<RemoteFile> {
        let resolved = resolve_url(url, self.inner.options.door_override.as_deref())?;
        let use_proxy = self.should_use_proxy(&resolved);
        let scope = TrustScope::from_resolved(&resolved, use_proxy);
        let door = resolved.url.clone();
        Ok(RemoteFile::from_parts(
            self.clone(),
            resolved,
            door,
            len,
            None,
            scope,
        ))
    }

    /// Issue a standalone `HEAD` metadata probe with `Want-Digest: adler32`, respecting
    /// `TrustScope`, redirects, `retry_delays`, and any registered observer.
    ///
    /// Unlike [`RemoteClient::open`], this never falls back to a `GET Range: bytes=0-0` request,
    /// so metadata checks pay strictly one `HEAD` round trip.
    pub fn head(&self, url: &str) -> Result<HeadInfo> {
        let resolved = resolve_url(url, self.inner.options.door_override.as_deref())?;
        let use_proxy = self.should_use_proxy(&resolved);
        let scope = TrustScope::from_resolved(&resolved, use_proxy);
        self.head_inner(&resolved, &scope, false)
            .map_err(|err| self.format_ureq_error(&resolved.original, &err, scope.allow_proxy))
    }

    /// Execute an HTTP or WebDAV text request (such as `PROPFIND`) using this client's TLS roots,
    /// grid proxy, connection pool, `TrustScope` redirect isolation, and observer.
    ///
    /// Follows `301`/`302`/`303`/`307`/`308` redirects under `TrustScope` (enforcing
    /// `PlainHttpRedirect` and rejecting non-HTTP schemes), retries transient errors for
    /// idempotent methods (`GET`, `HEAD`, `OPTIONS`, `PROPFIND`), and caps the response body at
    /// 64 MiB. Returns `(final_url, status, response_text)`.
    pub fn request_text(
        &self,
        method: &str,
        url: &str,
        headers: &[(&str, &str)],
        body: Option<&str>,
    ) -> Result<(String, u16, String)> {
        let resolved = resolve_url(url, self.inner.options.door_override.as_deref())?;
        let use_proxy = self.should_use_proxy(&resolved);
        let scope = TrustScope::from_resolved(&resolved, use_proxy);
        let method_label = static_http_method(method);
        let delays = if is_idempotent_method(method) {
            self.inner.options.retry_delays.as_slice()
        } else {
            &[]
        };
        let res = retry_remote(
            delays,
            |err| is_retryable_ureq(err, scope.allow_proxy),
            || {
                let attempt = follow_redirects(
                    &resolved.url,
                    scope.require_https,
                    |hop, switched_to_get| {
                        let (agent, trusted) = self.agent_for_hop(hop, &scope);
                        let active_method = if switched_to_get { "GET" } else { method };
                        let active_label = if switched_to_get { "GET" } else { method_label };
                        let active_body = if switched_to_get { None } else { body };
                        let mut req =
                            self.apply_headers(agent.request(active_method, hop), trusted);
                        for &(k, v) in headers {
                            if trusted || !is_sensitive_header(k) {
                                req = req.set(k, v);
                            }
                        }
                        self.call_hop(hop, active_label, 0, 0, || match active_body {
                            Some(payload) => req.send_string(payload),
                            None => req.call(),
                        })
                    },
                )
                .and_then(|(to, resp)| match ensure_not_redirect(resp) {
                    Ok(r) => Ok((to, r)),
                    Err(e) => Err((to, e)),
                });
                match attempt {
                    Ok(ok) => Ok(ok),
                    Err((failed_url, err)) => {
                        self.emit_ureq_failure(
                            &failed_url,
                            &resolved.original,
                            &err,
                            scope.allow_proxy,
                        );
                        Err(err)
                    }
                }
            },
        );
        let (final_url, resp) = match res {
            Ok(pair) => pair,
            Err(err) => {
                return Err(self.format_ureq_error(&resolved.original, &err, scope.allow_proxy))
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
                url: sanitize_url(&final_url),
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
                url: sanitize_url(&final_url),
                kind: RemoteFailure::Transport,
                retryable: false,
                message: msg.clone(),
            });
            return Err(Error::Remote(msg));
        }
        let text = String::from_utf8(buf)
            .unwrap_or_else(|e| String::from_utf8_lossy(e.as_bytes()).into_owned());
        Ok((final_url, status, text))
    }

    fn emit(&self, event: RemoteEvent) {
        if let Some(ref obs) = self.inner.options.observer {
            obs(&event);
        }
    }

    #[allow(clippy::result_large_err)]
    fn call_hop(
        &self,
        hop_url: &str,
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
                    url: sanitize_url(hop_url),
                    method,
                    range_count,
                    requested_bytes,
                    status: resp.status(),
                    elapsed,
                });
            }
            Err(ureq::Error::Status(code, _)) => {
                self.emit(RemoteEvent::Response {
                    url: sanitize_url(hop_url),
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
        failed_url: &str,
        shown: &str,
        err: &ureq::Error,
        used_proxy: bool,
    ) -> (RemoteFailure, bool, Error) {
        let kind = classify_ureq_error(err, used_proxy);
        let retryable = is_retryable_ureq(err, used_proxy);
        let mapped = self.format_ureq_error(shown, err, used_proxy);
        self.emit(RemoteEvent::Failure {
            url: sanitize_url(failed_url),
            kind: kind.clone(),
            retryable,
            message: mapped.to_string(),
        });
        (kind, retryable, mapped)
    }

    fn should_use_proxy(&self, resolved: &ResolvedUrl) -> bool {
        if self.inner.proxied_agent.is_none() || resolved.scheme == RemoteScheme::Http {
            return false;
        }
        resolved.is_wlcg_door || self.inner.explicit_proxy
    }

    fn agent_for_hop(&self, hop_url: &str, scope: &TrustScope) -> (&ureq::Agent, bool) {
        let send_headers = scope.allows_headers(hop_url);
        if scope.allows_proxy(hop_url) {
            if let Some(ref proxied) = self.inner.proxied_agent {
                return (proxied, send_headers);
            }
        }
        (&self.inner.plain_agent, send_headers)
    }

    fn apply_headers(&self, mut req: ureq::Request, send_custom_headers: bool) -> ureq::Request {
        if send_custom_headers {
            for (k, v) in &self.inner.options.headers {
                req = req.set(k, v);
            }
        }
        req
    }

    #[allow(clippy::result_large_err)]
    fn head_inner(
        &self,
        resolved: &ResolvedUrl,
        scope: &TrustScope,
        suppress_method_not_allowed: bool,
    ) -> std::result::Result<HeadInfo, ureq::Error> {
        let (final_url, resp) = retry_remote(
            &self.inner.options.retry_delays,
            |err| is_retryable_ureq(err, scope.allow_proxy),
            || {
                let attempt = follow_redirects(&resolved.url, scope.require_https, |hop, _| {
                    let (agent, trusted) = self.agent_for_hop(hop, scope);
                    let req = self.apply_headers(agent.head(hop), trusted);
                    self.call_hop(hop, "HEAD", 0, 0, || {
                        req.set("Want-Digest", "adler32").call()
                    })
                })
                .and_then(|(to, resp)| match ensure_not_redirect(resp) {
                    Ok(r) => Ok((to, r)),
                    Err(e) => Err((to, e)),
                });
                match attempt {
                    Ok(ok) => Ok(ok),
                    Err((failed_url, err)) => {
                        if !(suppress_method_not_allowed
                            && matches!(err, ureq::Error::Status(405 | 501, _)))
                        {
                            self.emit_ureq_failure(
                                &failed_url,
                                &resolved.original,
                                &err,
                                scope.allow_proxy,
                            );
                        }
                        Err(err)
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
        drain_keepalive(&mut resp.into_reader());
        Ok(HeadInfo {
            final_url,
            len,
            adler32,
        })
    }

    fn probe_length(
        &self,
        resolved: &ResolvedUrl,
        scope: &TrustScope,
    ) -> Result<(String, u64, Option<String>)> {
        match self.head_inner(resolved, scope, true) {
            Ok(HeadInfo {
                final_url,
                len: Some(len),
                adler32,
            }) => Ok((final_url, len, adler32)),
            Ok(HeadInfo { adler32, .. }) => {
                // HEAD succeeded without Content-Length; probe via GET Range: bytes=0-0.
                let (range_url, len) = self.probe_length_via_range(resolved, scope)?;
                Ok((range_url, len, adler32))
            }
            Err(ureq::Error::Status(405 | 501, _)) => {
                let (range_url, len) = self.probe_length_via_range(resolved, scope)?;
                Ok((range_url, len, None))
            }
            Err(err) => Err(self.format_ureq_error(&resolved.original, &err, scope.allow_proxy)),
        }
    }

    fn probe_length_via_range(
        &self,
        resolved: &ResolvedUrl,
        scope: &TrustScope,
    ) -> Result<(String, u64)> {
        let res = retry_remote(
            &self.inner.options.retry_delays,
            |err| is_retryable_ureq(err, scope.allow_proxy),
            || {
                let attempt = follow_redirects(&resolved.url, scope.require_https, |hop, _| {
                    let (agent, trusted) = self.agent_for_hop(hop, scope);
                    let req = self.apply_headers(agent.get(hop), trusted);
                    self.call_hop(hop, "GET", 1, 1, || req.set("Range", "bytes=0-0").call())
                })
                .and_then(|(to, resp)| match ensure_not_redirect(resp) {
                    Ok(r) => Ok((to, r)),
                    Err(e) => Err((to, e)),
                });
                match attempt {
                    Ok(ok) => Ok(ok),
                    Err((failed_url, err)) => {
                        let empty_file_416 = matches!(
                            &err,
                            ureq::Error::Status(416, resp)
                                if matches!(
                                    resp.header("Content-Range").and_then(parse_content_range),
                                    Some(ContentRange::Unsatisfied { total: Some(0) })
                                )
                        );
                        if !empty_file_416 {
                            self.emit_ureq_failure(
                                &failed_url,
                                &resolved.original,
                                &err,
                                scope.allow_proxy,
                            );
                        }
                        Err(err)
                    }
                }
            },
        );
        match res {
            Ok((final_url, resp)) => {
                let status = resp.status();
                if status == 206 {
                    if let Some(ContentRange::Span {
                        total: Some(total), ..
                    }) = resp.header("Content-Range").and_then(parse_content_range)
                    {
                        drain_keepalive(&mut resp.into_reader());
                        return Ok((final_url, total));
                    }
                }
                if status == 200 {
                    if let Some(len) = resp
                        .header("Content-Length")
                        .and_then(|s| s.trim().parse::<u64>().ok())
                    {
                        return Ok((final_url, len));
                    }
                }
                let msg = format!(
                    "{}: server did not report file size in Content-Length or Content-Range (HTTP {status})",
                    resolved.original
                );
                self.emit(RemoteEvent::Failure {
                    url: sanitize_url(&final_url),
                    kind: RemoteFailure::UnexpectedStatus(status),
                    retryable: false,
                    message: msg.clone(),
                });
                Err(Error::Remote(msg))
            }
            Err(ureq::Error::Status(416, resp)) => {
                if let Some(ContentRange::Unsatisfied { total: Some(0) }) =
                    resp.header("Content-Range").and_then(parse_content_range)
                {
                    return Ok((resolved.url.clone(), 0));
                }
                Err(self.format_ureq_error(
                    &resolved.original,
                    &ureq::Error::Status(416, resp),
                    scope.allow_proxy,
                ))
            }
            Err(err) => Err(self.format_ureq_error(&resolved.original, &err, scope.allow_proxy)),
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
        }
        match err {
            ureq::Error::Status(404 | 410, _) => {
                Error::SourceChanged(format!("{shown}: remote file not found (HTTP 404/410)"))
            }
            ureq::Error::Status(code @ (401 | 403), _) => {
                if !used_proxy {
                    let st = &self.inner.proxy_status;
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
                                let st = &self.inner.proxy_status;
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

/// Redirect trust boundary controlling when proxy certificates and custom headers may be sent.
#[derive(Debug, Clone)]
struct TrustScope {
    require_https: bool,
    allow_proxy: bool,
    initial_host: String,
    initial_port: u16,
}

impl TrustScope {
    fn from_resolved(resolved: &ResolvedUrl, allow_proxy: bool) -> Self {
        Self {
            require_https: resolved.scheme != RemoteScheme::Http,
            allow_proxy,
            initial_host: resolved.host.clone(),
            initial_port: resolved.port,
        }
    }

    fn is_trusted_https_target(&self, host: &str, port: u16) -> bool {
        if host == self.initial_host {
            return true;
        }
        let doors = &wlcg_doors::snapshot().doors;
        wlcg_doors::contains(doors, host, port)
            || wlcg_doors::same_site(doors, &self.initial_host, self.initial_port, host, port)
    }

    /// Returns `true` if `hop_url` may receive the client's RFC 3820 grid proxy certificate.
    fn allows_proxy(&self, hop_url: &str) -> bool {
        if !self.allow_proxy {
            return false;
        }
        let Some((scheme, rest)) = hop_url.split_once("://") else {
            return false;
        };
        if !scheme.eq_ignore_ascii_case("https") {
            return false;
        }
        let authority = rest.split(['/', '?', '#']).next().unwrap_or_default();
        let Ok((_, host, port_opt)) = parse_authority(authority) else {
            return false;
        };
        let port = port_opt.unwrap_or(443);
        self.is_trusted_https_target(&host, port)
    }

    /// Returns `true` if `hop_url` may receive custom user headers (same host, same institutional
    /// site, or listed WLCG door, and HTTPS whenever the origin required HTTPS).
    fn allows_headers(&self, hop_url: &str) -> bool {
        let Some((scheme, rest)) = hop_url.split_once("://") else {
            return false;
        };
        if self.require_https && !scheme.eq_ignore_ascii_case("https") {
            return false;
        }
        let authority = rest.split(['/', '?', '#']).next().unwrap_or_default();
        let Ok((_, host, port_opt)) = parse_authority(authority) else {
            return false;
        };
        let port = port_opt.unwrap_or(if scheme.eq_ignore_ascii_case("https") {
            443
        } else {
            80
        });
        if host == self.initial_host {
            return true;
        }
        if !scheme.eq_ignore_ascii_case("https") {
            return false;
        }
        self.is_trusted_https_target(&host, port)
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

fn is_sensitive_header(name: &str) -> bool {
    name.eq_ignore_ascii_case("authorization")
        || name.eq_ignore_ascii_case("proxy-authorization")
        || name.eq_ignore_ascii_case("cookie")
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

fn classify_ureq_error(err: &ureq::Error, used_proxy: bool) -> RemoteFailure {
    match err {
        ureq::Error::Status(404 | 410, _) => RemoteFailure::NotFound,
        ureq::Error::Status(401, _) => RemoteFailure::Unauthorized,
        ureq::Error::Status(403, _) => RemoteFailure::Forbidden { used_proxy },
        ureq::Error::Status(code @ (408 | 429 | 500..=599), _) => {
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
            if downcast_disallowed_scheme(t).is_some() {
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

fn describe_transport(failure: &ureq::Transport) -> String {
    let mut parts = Vec::new();
    parts.push(failure.kind().to_string());
    if let Some(msg) = failure.message() {
        if !msg.is_empty() {
            parts.push(msg.to_owned());
        }
    }
    if let Some(src) = std::error::Error::source(failure) {
        let mut cur = src;
        while let Some(next) = cur.source() {
            cur = next;
        }
        let s = cur.to_string();
        let clean = s.split(": http").next().unwrap_or(&s).trim();
        if !clean.is_empty() && !parts.iter().any(|p| p == clean) {
            parts.push(clean.to_owned());
        }
    }
    parts.join(": ")
}

fn resolve_relative_location(base: &str, location: &str) -> String {
    let scheme = location.find(':').map(|i| &location[..i]);
    if scheme.is_some_and(|s| {
        !s.is_empty()
            && s.chars()
                .all(|c| c.is_ascii_alphanumeric() || "+-.".contains(c))
    }) {
        return location.to_owned();
    }
    let after_scheme = base.find("://").map_or(0, |i| i + 3);
    let authority_end = base[after_scheme..]
        .find(['/', '?', '#'])
        .map_or(base.len(), |i| after_scheme + i);
    let path_end = base[authority_end..]
        .find(['?', '#'])
        .map_or(base.len(), |i| authority_end + i);
    if location.starts_with("//") {
        return format!("{}{location}", &base[..after_scheme.saturating_sub(2)]);
    }
    if location.starts_with('/') {
        return format!("{}{location}", &base[..authority_end]);
    }
    if location.starts_with('?') {
        return format!("{}{location}", &base[..path_end]);
    }
    let dir = base[authority_end..path_end]
        .rsplit_once('/')
        .map_or("", |(d, _)| d);
    format!("{}{dir}/{location}", &base[..authority_end])
}

#[allow(clippy::result_large_err)]
fn follow_redirects(
    start_url: &str,
    require_https: bool,
    send: impl Fn(&str, bool) -> std::result::Result<ureq::Response, ureq::Error>,
) -> std::result::Result<(String, ureq::Response), (String, ureq::Error)> {
    let mut url = start_url.to_owned();
    let mut upgraded_from: Option<String> = None;
    let mut switched_to_get = false;
    let send_checked = |target: &str, switched: bool, upgraded: Option<&str>| match (
        send(target, switched),
        upgraded,
    ) {
        (Err(ureq::Error::Transport(t)), Some(origin)) if spoke_plain_http(&t) => {
            Err(std::io::Error::other(PlainHttpRedirect(origin.to_owned())).into())
        }
        (other, _) => other,
    };
    for _ in 0..MAX_REDIRECTS {
        let answer = match send_checked(&url, switched_to_get, upgraded_from.as_deref()) {
            Ok(resp) => resp,
            Err(err) => return Err((url, err)),
        };
        if matches!(answer.status(), 301 | 302 | 303 | 307 | 308) {
            if let Some(loc) = answer.header("Location") {
                let mut next = resolve_relative_location(&url, loc);
                let is_https = next
                    .get(..8)
                    .is_some_and(|s| s.eq_ignore_ascii_case("https://"));
                let is_http = next
                    .get(..7)
                    .is_some_and(|s| s.eq_ignore_ascii_case("http://"));
                if !is_https && !is_http {
                    let bad_scheme = next.split_once(':').map_or("<unknown>", |(s, _)| s);
                    return Err((
                        url,
                        std::io::Error::other(DisallowedRedirectScheme(bad_scheme.to_owned()))
                            .into(),
                    ));
                }
                if answer.status() == 303 {
                    switched_to_get = true;
                }
                drain_keepalive(&mut answer.into_reader());
                upgraded_from = None;
                if require_https && is_http {
                    upgraded_from = Some(url_origin(&next));
                    next = format!("https://{}", &next[7..]);
                }
                url = next;
                continue;
            }
        }
        return Ok((url, answer));
    }
    match send_checked(&url, switched_to_get, upgraded_from.as_deref()) {
        Ok(final_resp) => Ok((url, final_resp)),
        Err(err) => Err((url, err)),
    }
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
        ureq::Error::Transport(t) if grid_trust::tls_error(t).is_some() => false,
        ureq::Error::Transport(t) => matches!(
            t.kind(),
            ureq::ErrorKind::ConnectionFailed
                | ureq::ErrorKind::Dns
                | ureq::ErrorKind::BadStatus
                | ureq::ErrorKind::BadHeader
                | ureq::ErrorKind::Io
        ),
        ureq::Error::Status(403, _) => used_proxy, // EOS frequently answers 403 transiently under load.
        ureq::Error::Status(408 | 429 | 500..=599, _) => true,
        ureq::Error::Status(301 | 302 | 303 | 307 | 308, resp) => resp.header("Location").is_some(),
        _ => false,
    }
}

fn retry_remote<T, E>(
    delays: &[Duration],
    should_retry: impl Fn(&E) -> bool,
    mut op: impl FnMut() -> std::result::Result<T, E>,
) -> std::result::Result<T, E> {
    let mut attempt = 0usize;
    loop {
        match op() {
            Ok(val) => return Ok(val),
            Err(err) => {
                if attempt < delays.len() && should_retry(&err) {
                    let wait = delays[attempt];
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
    Retryable(Error),
    Fatal(Error),
}

impl StepError {
    fn is_retryable(&self) -> bool {
        matches!(self, Self::Retryable(_))
    }

    fn into_error(self) -> Error {
        match self {
            Self::Retryable(e) | Self::Fatal(e) => e,
        }
    }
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

struct RemoteFileInner {
    client: RemoteClient,
    shown: String,
    door_url: String,
    resolved_sanitized: String,
    cached_url: Mutex<String>,
    len: u64,
    adler32: Option<String>,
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
        initial_cached: String,
        len: u64,
        adler32: Option<String>,
        scope: TrustScope,
    ) -> Self {
        let initial_spans = client.inner.options.max_ranges_per_request.max(1);
        let resolved_sanitized = sanitize_url(&resolved.url);
        Self {
            inner: Box::new(RemoteFileInner {
                client,
                shown: resolved.original,
                door_url: resolved.url,
                resolved_sanitized,
                cached_url: Mutex::new(initial_cached),
                len,
                adler32,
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

    /// Issue a `Range` GET against the cached disk-server URL, falling back to the door URL if the
    /// cached redirect token expired or failed (without doubling `200`, `400`, or `416` answers).
    #[allow(clippy::result_large_err)]
    fn get_range_once(
        &self,
        range_header: &str,
        range_count: usize,
        requested_bytes: u64,
    ) -> std::result::Result<(String, ureq::Response), (String, ureq::Error)> {
        let ask = |target: &str| {
            self.inner.requests.fetch_add(1, Ordering::Relaxed);
            follow_redirects(target, self.inner.scope.require_https, |hop, _| {
                let (agent, trusted) = self.inner.client.agent_for_hop(hop, &self.inner.scope);
                let req = self.inner.client.apply_headers(agent.get(hop), trusted);
                self.inner
                    .client
                    .call_hop(hop, "GET", range_count, requested_bytes, || {
                        req.set("Range", range_header).call()
                    })
            })
            .and_then(|(to, resp)| match ensure_not_redirect(resp) {
                Ok(r) => Ok((to, r)),
                Err(e) => Err((to, e)),
            })
        };

        let start = self
            .inner
            .cached_url
            .lock()
            .expect("cached_url mutex")
            .clone();
        let res = ask(&start);
        let should_fallback_to_door = start != self.inner.door_url
            && !matches!(&res, Ok((_, r)) if matches!(r.status(), 206 | 200))
            && !matches!(&res, Err((_, ureq::Error::Status(400 | 416, _))));
        if should_fallback_to_door {
            if let Err((ref failed_url, ref err)) = res {
                let kind = classify_ureq_error(err, self.uses_proxy());
                let mapped =
                    self.inner
                        .client
                        .format_ureq_error(&self.inner.shown, err, self.uses_proxy());
                self.inner.client.emit(RemoteEvent::Failure {
                    url: sanitize_url(failed_url),
                    kind,
                    retryable: true,
                    message: mapped.to_string(),
                });
            }
            let fallback = ask(&self.inner.door_url);
            if !matches!(&fallback, Ok((_, r)) if r.status() == 206) {
                let mut guard = self.inner.cached_url.lock().expect("cached_url mutex");
                if *guard == start {
                    *guard = self.inner.door_url.clone();
                }
            }
            return fallback;
        }
        res
    }

    fn cache_url(&self, to: String) {
        *self.inner.cached_url.lock().expect("cached_url mutex") = to;
    }

    fn map_ureq_step(&self, failed_url: &str, err: &ureq::Error) -> StepError {
        let (kind, retryable, mapped) = self.inner.client.emit_ureq_failure(
            failed_url,
            &self.inner.shown,
            err,
            self.uses_proxy(),
        );
        self.set_last_failure(kind);
        if retryable {
            StepError::Retryable(mapped)
        } else {
            StepError::Fatal(mapped)
        }
    }

    fn record_failure(
        &self,
        url: &str,
        kind: RemoteFailure,
        retryable: bool,
        err: Error,
    ) -> StepError {
        self.inner.client.emit(RemoteEvent::Failure {
            url: sanitize_url(url),
            kind: kind.clone(),
            retryable,
            message: err.to_string(),
        });
        self.set_last_failure(kind);
        if retryable {
            StepError::Retryable(err)
        } else {
            StepError::Fatal(err)
        }
    }

    fn read_at_once(&self, offset: u64, buf: &mut [u8]) -> std::result::Result<(), StepError> {
        let last = offset + buf.len() as u64 - 1;
        let range = format!("bytes={offset}-{last}");
        let (to, resp) = self
            .get_range_once(&range, 1, buf.len() as u64)
            .map_err(|(url, e)| self.map_ureq_step(&url, &e))?;
        let status = resp.status();
        let full_file_ok = status == 200 && offset == 0 && buf.len() as u64 == self.inner.len;
        if status == 206 || full_file_ok {
            if status == 206 {
                if let Some(cr_raw) = resp.header("Content-Range") {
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
                        }
                        Some(ContentRange::Unsatisfied { total }) => {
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
                }
                self.cache_url(to.clone());
            }
            let mut body = NotedReader::new(resp.into_reader());
            let read_res = body.read_exact(buf);
            if read_res.is_ok() {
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

    fn read_at_inner(&self, offset: u64, buf: &mut [u8]) -> Result<()> {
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
        retry_remote(
            &self.inner.client.inner.options.retry_delays,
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
        let (to, resp) = match self.get_range_once(&header, ranges.len(), asked_total) {
            Ok((to, resp)) => {
                if resp.status() == 206 {
                    self.cache_url(to.clone());
                }
                (to, resp)
            }
            Err((_, ureq::Error::Status(400 | 416, _))) => return Ok(MultiOutcome::TooMany),
            Err((url, e)) => return Err(self.map_ureq_step(&url, &e)),
        };

        let boundary = resp
            .header("Content-Type")
            .and_then(parse_boundary)
            .filter(|_| resp.status() == 206);

        let parts: Vec<Part> = match boundary {
            Some(boundary) => {
                let mut body = NotedReader::new(resp.into_reader());
                let parsed = parse_parts(&mut body, &boundary, asked_total);
                self.inner
                    .wire_bytes
                    .fetch_add(body.bytes_read, Ordering::Relaxed);
                match (parsed, body.failed) {
                    (Ok(parts), _) => parts,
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
            None if resp.status() == 206 => {
                let Some(ContentRange::Span { offset, length, .. }) =
                    resp.header("Content-Range").and_then(parse_content_range)
                else {
                    return Ok(MultiOutcome::Unsupported);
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
                vec![Part { offset, bytes }]
            }
            None => return Ok(MultiOutcome::Unsupported),
        };

        let matched = ranges
            .iter()
            .map(|&(at, len)| {
                parts
                    .iter()
                    .find_map(|p| {
                        let start = usize::try_from(at.checked_sub(p.offset)?).ok()?;
                        p.bytes.get(start..start.checked_add(len)?)
                    })
                    .map(<[u8]>::to_vec)
            })
            .collect::<Option<Vec<_>>>();
        Ok(matched.map_or(MultiOutcome::Unsupported, MultiOutcome::Done))
    }

    fn fetch_many(&self, ranges: &[(u64, usize)]) -> Result<MultiOutcome> {
        retry_remote(
            &self.inner.client.inner.options.retry_delays,
            StepError::is_retryable,
            || self.fetch_many_once(ranges),
        )
        .map_err(StepError::into_error)
    }

    fn one_at_a_time(&self, ranges: &[(u64, usize)]) -> Result<Vec<Vec<u8>>> {
        let coalesced = joined(ranges, self.inner.client.inner.options.join_gap);
        let chunks = run_concurrent(
            &coalesced,
            self.inner.client.inner.options.max_concurrency,
            |&(at, len)| {
                let mut buf = vec![0u8; len];
                self.read_at_inner(at, &mut buf).map(|()| buf)
            },
        )
        .into_iter()
        .collect::<Result<Vec<Vec<u8>>>>()?;

        Ok(ranges
            .iter()
            .map(|&(at, len)| {
                if len == 0 {
                    return Vec::new();
                }
                let (start, bytes) = coalesced
                    .iter()
                    .zip(&chunks)
                    .map(|(&(s, _), b)| (s, b))
                    .rfind(|&(s, _)| s <= at)
                    .expect("every requested range lies inside a coalesced span");
                let from = (at - start) as usize;
                bytes[from..from + len].to_vec()
            })
            .collect())
    }

    fn fallback_one_at_a_time(&self, ranges: &[(u64, usize)]) -> Result<Vec<Vec<u8>>> {
        self.inner
            .multipart_fallbacks
            .fetch_add(1, Ordering::Relaxed);
        let requested_bytes: u64 = ranges.iter().map(|&(_, len)| len as u64).sum();
        let url = sanitize_url(&self.inner.cached_url.lock().expect("cached_url mutex"));
        self.inner.client.emit(RemoteEvent::MultipartFallback {
            url,
            range_count: ranges.len(),
            requested_bytes,
        });
        self.one_at_a_time(ranges)
    }

    fn step_down_missing(
        &self,
        ranges: &[(u64, usize)],
        max_failed: usize,
        missing: &[usize],
        out: &mut [Option<Vec<u8>>],
    ) -> Result<()> {
        let max_batch_bytes = self.inner.client.inner.options.max_batch_bytes;
        let mut pending: Vec<usize> = missing.to_vec();
        let mut failed_cap = max_failed;
        let mut saw_non_too_many = false;

        for step in STEP_DOWNS {
            if step >= failed_cap || pending.len() <= 1 {
                continue;
            }
            let probe_chunks = chunk_indices(&pending, ranges, step, max_batch_bytes);
            let probe_idxs = probe_chunks[0];
            if probe_idxs.len() >= failed_cap {
                continue;
            }
            let probe: Vec<(u64, usize)> = probe_idxs.iter().map(|&i| ranges[i]).collect();
            match self.fetch_many(&probe)? {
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
                            self.fetch_many(&sub)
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
        let res = self.read_at_inner(offset, buf);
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
            let res = self.one_at_a_time(ranges);
            if res.is_ok() {
                self.clear_last_failure();
            }
            return res;
        }
        let limit = self.inner.spans.load(Ordering::Relaxed);
        if limit <= 1 {
            let res = if self.inner.client.inner.options.max_ranges_per_request > 1 {
                self.fallback_one_at_a_time(ranges)
            } else {
                self.one_at_a_time(ranges)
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
            |batch| self.fetch_many(batch),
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
            self.step_down_missing(ranges, max_too_many, &too_many_missing, &mut out)?;
        }
        let remaining: Vec<usize> = (0..ranges.len()).filter(|&i| out[i].is_none()).collect();
        if !remaining.is_empty() {
            let asked: Vec<(u64, usize)> = remaining.iter().map(|&i| ranges[i]).collect();
            for (idx, bytes) in remaining
                .into_iter()
                .zip(self.fallback_one_at_a_time(&asked)?)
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

        let overridden = resolve_url(
            "root://custom.invalid//store/x.root",
            Some("https://localhost:8443"),
        )
        .unwrap();
        assert_eq!(overridden.url, "https://localhost:8443/store/x.root");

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
    fn trust_scope_isolates_credentials_on_cross_site_and_http_redirects() {
        let fnal = resolve_url("root://cmseos.fnal.gov//store/a.root", None).unwrap();
        let scope = TrustScope::from_resolved(&fnal, true);
        // Same-site disk server redirect stays trusted.
        assert!(scope.allows_proxy("https://cmsdcadisk01.fnal.gov:1094/store/a.root?tok=1"));
        assert!(scope.allows_headers("https://cmsdcadisk01.fnal.gov:1094/store/a.root?tok=1"));
        // Another listed WLCG door stays trusted; an unlisted host/port on a different site does NOT!
        assert!(scope.allows_proxy("https://eoscms.cern.ch:443/eos/a.root"));
        assert!(!scope.allows_proxy("https://unlisted.cern.ch:12345/eos/a.root"));
        // Shared-zone multi-operator hosts (opensciencegrid.org) never cross-trust each other!
        let osg = resolve_url(
            "davs://site-a.sites.opensciencegrid.org:1094/store/a.root",
            None,
        )
        .unwrap();
        let osg_scope = TrustScope::from_resolved(&osg, true);
        assert!(
            osg_scope.allows_proxy("https://site-a.sites.opensciencegrid.org:1094/store/a.root")
        );
        assert!(
            !osg_scope.allows_proxy("https://site-b.sites.opensciencegrid.org:1094/store/a.root")
        );
        // Commercial cloud or unrelated domain is NOT trusted for proxy creds or custom headers.
        assert!(!scope.allows_proxy("https://bucket.s3.amazonaws.com/a.root?X-Amz-Signature=1"));
        assert!(!scope.allows_headers("https://bucket.s3.amazonaws.com/a.root?X-Amz-Signature=1"));
        assert!(!scope.allows_proxy("https://evil.example.com/a.root"));
        // Plain HTTP is NEVER trusted for proxy creds.
        assert!(!scope.allows_proxy("http://cmsdcadisk01.fnal.gov:1094/store/a.root"));
        // Public HTTPS host never gets auto proxy creds even on initial host.
        let public = resolve_url("https://example.org/data/a.root", None).unwrap();
        let pub_scope = TrustScope::from_resolved(&public, false);
        assert!(!pub_scope.allows_proxy("https://example.org/data/a.root"));
        assert!(pub_scope.allows_headers("https://example.org/data/a.root"));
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

        for code in [408, 429, 500, 503] {
            let e = status(code, None);
            assert_eq!(
                classify_ureq_error(&e, false),
                RemoteFailure::RetryableStatus(code)
            );
            assert!(is_retryable_ureq(&e, false));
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

        // DisallowedRedirectScheme is non-retryable Transport.
        let bad_scheme_err: ureq::Error =
            std::io::Error::other(DisallowedRedirectScheme("file".into())).into();
        assert_eq!(
            classify_ureq_error(&bad_scheme_err, true),
            RemoteFailure::Transport
        );
        assert!(!is_retryable_ureq(&bad_scheme_err, true));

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
