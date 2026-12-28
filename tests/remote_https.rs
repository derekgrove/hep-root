#![cfg(feature = "remote")]
#![forbid(unsafe_code)]

//! End-to-end integration tests for `hep-root`'s `remote` feature using a self-contained local
//! TLS/mTLS server (no external network required).

use std::collections::HashMap;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use hep_root::remote::{
    discover_bearer_token_with, resolve_url, sanitize_url, AnySource, Credential, HeadInfo,
    RemoteClient, RemoteEvent, RemoteFailure, RemoteFile, RemoteOptions, SecretString,
};
use hep_root::{
    chain_to_rntuple_file_with_remote, merge_files_with_remote, tree_to_rntuple_file_with_remote,
    ByteSource, ConvertOptions, Error, LocalFile, MergeOptions, RNTupleChain, RootFile, TreeChain,
};
use rustls::pki_types::pem::PemObject;
use rustls::pki_types::{CertificateDer, PrivateKeyDer, UnixTime};
use rustls::server::danger::{ClientCertVerified, ClientCertVerifier};
use rustls::{DigitallySignedStruct, DistinguishedName, Error as TlsError, SignatureScheme};

fn fixture_path(rel: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/vectors")
        .join(rel)
}

fn ca_dir_string() -> String {
    fixture_path("remote_tls/ca").to_string_lossy().into_owned()
}

/// Server-side client cert verifier that accepts RFC 3820 proxy chains (which carry critical
/// `ProxyCertInfo` extensions rejected by standard WebPKI verifiers) when they chain to our test
/// user certificate, and records whether a client cert was presented.
#[derive(Debug)]
struct ProxyRecordingVerifier {
    mandatory: bool,
    expected_ee_der: Vec<u8>,
    saw_client_cert: Arc<AtomicBool>,
    saw_valid_proxy_chain: Arc<AtomicBool>,
}

impl ClientCertVerifier for ProxyRecordingVerifier {
    fn offer_client_auth(&self) -> bool {
        true
    }

    fn client_auth_mandatory(&self) -> bool {
        self.mandatory
    }

    fn root_hint_subjects(&self) -> &[DistinguishedName] {
        &[]
    }

    fn verify_client_cert(
        &self,
        end_entity: &CertificateDer<'_>,
        intermediates: &[CertificateDer<'_>],
        _now: UnixTime,
    ) -> Result<ClientCertVerified, TlsError> {
        self.saw_client_cert.store(true, Ordering::SeqCst);
        let matches_ee = end_entity.as_ref() == self.expected_ee_der.as_slice()
            || intermediates
                .iter()
                .any(|c| c.as_ref() == self.expected_ee_der.as_slice());
        if matches_ee {
            self.saw_valid_proxy_chain.store(true, Ordering::SeqCst);
            Ok(ClientCertVerified::assertion())
        } else {
            Err(TlsError::General("unexpected client certificate".into()))
        }
    }

    fn verify_tls12_signature(
        &self,
        _message: &[u8],
        _cert: &CertificateDer<'_>,
        _dss: &DigitallySignedStruct,
    ) -> Result<rustls::client::danger::HandshakeSignatureValid, TlsError> {
        Ok(rustls::client::danger::HandshakeSignatureValid::assertion())
    }

    fn verify_tls13_signature(
        &self,
        _message: &[u8],
        _cert: &CertificateDer<'_>,
        _dss: &DigitallySignedStruct,
    ) -> Result<rustls::client::danger::HandshakeSignatureValid, TlsError> {
        Ok(rustls::client::danger::HandshakeSignatureValid::assertion())
    }

    #[allow(deprecated)]
    fn supported_verify_schemes(&self) -> Vec<SignatureScheme> {
        rustls::crypto::ring::default_provider()
            .signature_verification_algorithms
            .supported_schemes()
    }
}

#[derive(Clone, Debug)]
struct RecordedRequest {
    method: String,
    path: String,
    has_client_cert: bool,
    headers: HashMap<String, String>,
    body: Option<String>,
}

#[derive(Clone, Debug)]
enum MultiMode {
    /// Serve standard RFC 7233 `multipart/byteranges` (with optional max spans cap -> 400).
    Multipart {
        max_spans: Option<usize>,
        reverse_parts: bool,
    },
    /// Serve multipart/byteranges reporting a different total length in each part's `Content-Range`.
    MultipartWithTotal { reported_total: usize },
    /// Coalesce all requested spans into a single `206` part (optionally padded to trigger TooWide).
    SingleCoalesced { pad_extra: usize },
    /// Coalesce into a single `206` part reporting a different total length in `Content-Range`.
    SingleCoalescedWithTotal { reported_total: usize },
    /// Reply `206` without `multipart/byteranges` and without `Content-Range`.
    MissingContentRange206,
    /// Reply `200` when `spans.len() > max_spans`, otherwise serve `multipart/byteranges` (Apache `MaxRanges`).
    Status200AboveSpans { max_spans: usize },
    /// Reply `416` with `Content-Range: bytes */<reported_total>`.
    Status416ChangedTotal { reported_total: usize },
    /// Ignore multi-range and reply `200` (triggers client single-range fallback).
    Unsupported200,
    /// Low-offset batches return TooWide, while high-offset batches enforce `max_spans_high` via 400.
    TooWidePlusTooMany {
        split_offset: usize,
        max_spans_high: usize,
    },
    /// Enforces `max_spans_low` on low-offset batches and stricter `max_spans_high` when any span >= `high_offset`.
    RestStepDown {
        high_offset: usize,
        max_spans_low: usize,
        max_spans_high: usize,
    },
}

#[derive(Clone, Debug)]
enum SingleRangeMode {
    Normal,
    IgnoreRange200,
    ShiftedContentRange { shift: usize },
    ShrunkContentRange { reported_total: usize },
    ChangedTotal { reported_total: usize },
    MissingContentRange,
    FullFile200WrongLength { reported_len: usize },
    Status416ChangedTotal { reported_total: usize },
    CaseInsensitiveBytes,
}

#[derive(Clone)]
struct ServerConfigState {
    files: Arc<Mutex<HashMap<String, Vec<u8>>>>,
    multi_mode: Arc<Mutex<MultiMode>>,
    single_range_mode: Arc<Mutex<SingleRangeMode>>,
    chunked: Arc<AtomicBool>,
    omit_head_content_length: Arc<AtomicBool>,
    reject_head_405: Arc<AtomicBool>,
    reject_head_status: Arc<AtomicUsize>,
    require_client_cert_http: Arc<AtomicBool>,
    fail_first_n: Arc<AtomicUsize>,
    fail_status: Arc<AtomicUsize>,
    fail_retry_after: Arc<Mutex<Option<String>>>,
    truncate_multipart_first_n: Arc<AtomicUsize>,
    redirect_to: Arc<Mutex<Option<String>>>,
    redirect_raw: Arc<Mutex<Option<(u16, String)>>>,
    path_redirects: Arc<Mutex<HashMap<String, (u16, String)>>>,
    get_redirects: Arc<Mutex<HashMap<String, (u16, String)>>>,
    etag: Arc<Mutex<Option<String>>>,
    last_modified: Arc<Mutex<Option<String>>>,
    adler32: Arc<Mutex<Option<String>>>,
    require_bearer: Arc<Mutex<Option<String>>>,
    enforce_preconditions: Arc<AtomicBool>,
    handler_delay_ms: Arc<AtomicUsize>,
    propfind_xml: Arc<Mutex<Option<String>>>,
    seen_auth_headers: Arc<Mutex<Vec<String>>>,
    seen_depths: Arc<Mutex<Vec<String>>>,
    seen_bodies: Arc<Mutex<Vec<String>>>,
    recorded_requests: Arc<Mutex<Vec<RecordedRequest>>>,
    saw_client_cert: Arc<AtomicBool>,
    saw_valid_proxy_chain: Arc<AtomicBool>,
    connections: Arc<AtomicUsize>,
    requests: Arc<AtomicUsize>,
    head_requests: Arc<AtomicUsize>,
    get_requests: Arc<AtomicUsize>,
    propfind_requests: Arc<AtomicUsize>,
    multipart_requests: Arc<AtomicUsize>,
    stop: Arc<AtomicBool>,
}

struct TestHttpsServer {
    addr: SocketAddr,
    addr_v6: Option<SocketAddr>,
    state: ServerConfigState,
}

impl Drop for TestHttpsServer {
    fn drop(&mut self) {
        self.state.stop.store(true, Ordering::SeqCst);
        let _ = TcpStream::connect(self.addr);
        if let Some(v6) = self.addr_v6 {
            let _ = TcpStream::connect(v6);
        }
    }
}

impl TestHttpsServer {
    fn start(require_tls_client_cert: bool) -> Self {
        let chain: Vec<CertificateDer<'static>> =
            CertificateDer::pem_file_iter(fixture_path("remote_tls/server.pem"))
                .unwrap()
                .collect::<Result<Vec<_>, _>>()
                .unwrap();
        let key = PrivateKeyDer::from_pem_file(fixture_path("remote_tls/server.key")).unwrap();
        let user_cert = CertificateDer::from_pem_file(fixture_path("remote_tls/user.pem")).unwrap();

        let saw_client_cert = Arc::new(AtomicBool::new(false));
        let saw_valid_proxy_chain = Arc::new(AtomicBool::new(false));
        let verifier = Arc::new(ProxyRecordingVerifier {
            mandatory: require_tls_client_cert,
            expected_ee_der: user_cert.as_ref().to_vec(),
            saw_client_cert: Arc::clone(&saw_client_cert),
            saw_valid_proxy_chain: Arc::clone(&saw_valid_proxy_chain),
        });

        #[allow(deprecated)]
        let provider = Arc::new(rustls::crypto::ring::default_provider());
        let tls_cfg = Arc::new(
            rustls::ServerConfig::builder_with_provider(provider)
                .with_safe_default_protocol_versions()
                .unwrap()
                .with_client_cert_verifier(verifier)
                .with_single_cert(chain, key)
                .unwrap(),
        );

        // Bind both 127.0.0.1 and [::1] on the same port when IPv6 loopback is available so
        // `localhost` connects immediately on Windows (where `localhost` resolves to `[::1]`
        // first and a refused IPv6 connect otherwise stalls ~2s before falling back to IPv4).
        let (listener, listener_v6) = {
            let mut chosen = None;
            for _ in 0..8 {
                let v4 = TcpListener::bind("127.0.0.1:0").unwrap();
                let port = v4.local_addr().unwrap().port();
                if let Ok(v6) =
                    TcpListener::bind(SocketAddr::from(([0u16, 0, 0, 0, 0, 0, 0, 1], port)))
                {
                    chosen = Some((v4, Some(v6)));
                    break;
                }
            }
            chosen.unwrap_or_else(|| (TcpListener::bind("127.0.0.1:0").unwrap(), None))
        };
        let addr = listener.local_addr().unwrap();
        let addr_v6 = listener_v6.as_ref().and_then(|l| l.local_addr().ok());
        let state = ServerConfigState {
            files: Arc::new(Mutex::new(HashMap::new())),
            multi_mode: Arc::new(Mutex::new(MultiMode::Multipart {
                max_spans: None,
                reverse_parts: false,
            })),
            single_range_mode: Arc::new(Mutex::new(SingleRangeMode::Normal)),
            chunked: Arc::new(AtomicBool::new(false)),
            omit_head_content_length: Arc::new(AtomicBool::new(false)),
            reject_head_405: Arc::new(AtomicBool::new(false)),
            reject_head_status: Arc::new(AtomicUsize::new(0)),
            require_client_cert_http: Arc::new(AtomicBool::new(false)),
            fail_first_n: Arc::new(AtomicUsize::new(0)),
            fail_status: Arc::new(AtomicUsize::new(503)),
            fail_retry_after: Arc::new(Mutex::new(None)),
            truncate_multipart_first_n: Arc::new(AtomicUsize::new(0)),
            redirect_to: Arc::new(Mutex::new(None)),
            redirect_raw: Arc::new(Mutex::new(None)),
            path_redirects: Arc::new(Mutex::new(HashMap::new())),
            get_redirects: Arc::new(Mutex::new(HashMap::new())),
            etag: Arc::new(Mutex::new(None)),
            last_modified: Arc::new(Mutex::new(None)),
            adler32: Arc::new(Mutex::new(Some("00cafe42".into()))),
            require_bearer: Arc::new(Mutex::new(None)),
            enforce_preconditions: Arc::new(AtomicBool::new(false)),
            handler_delay_ms: Arc::new(AtomicUsize::new(0)),
            propfind_xml: Arc::new(Mutex::new(None)),
            seen_auth_headers: Arc::new(Mutex::new(Vec::new())),
            seen_depths: Arc::new(Mutex::new(Vec::new())),
            seen_bodies: Arc::new(Mutex::new(Vec::new())),
            recorded_requests: Arc::new(Mutex::new(Vec::new())),
            saw_client_cert,
            saw_valid_proxy_chain,
            connections: Arc::new(AtomicUsize::new(0)),
            requests: Arc::new(AtomicUsize::new(0)),
            head_requests: Arc::new(AtomicUsize::new(0)),
            get_requests: Arc::new(AtomicUsize::new(0)),
            propfind_requests: Arc::new(AtomicUsize::new(0)),
            multipart_requests: Arc::new(AtomicUsize::new(0)),
            stop: Arc::new(AtomicBool::new(false)),
        };

        let srv_state = state.clone();
        let tls_v4 = Arc::clone(&tls_cfg);
        std::thread::spawn(move || {
            for stream in listener.incoming().flatten() {
                if srv_state.stop.load(Ordering::SeqCst) {
                    break;
                }
                let tls_cfg = Arc::clone(&tls_v4);
                let st = srv_state.clone();
                std::thread::spawn(move || handle_tls_conn(stream, tls_cfg, st));
            }
        });
        if let Some(listener_v6) = listener_v6 {
            let srv_state_v6 = state.clone();
            let tls_v6 = Arc::clone(&tls_cfg);
            std::thread::spawn(move || {
                for stream in listener_v6.incoming().flatten() {
                    if srv_state_v6.stop.load(Ordering::SeqCst) {
                        break;
                    }
                    let tls_cfg = Arc::clone(&tls_v6);
                    let st = srv_state_v6.clone();
                    std::thread::spawn(move || handle_tls_conn(stream, tls_cfg, st));
                }
            });
        }

        Self {
            addr,
            addr_v6,
            state,
        }
    }

    fn put_file(&self, path: &str, bytes: Vec<u8>) {
        self.state
            .files
            .lock()
            .unwrap()
            .insert(path.to_owned(), bytes);
    }

    fn put_vector(&self, url_path: &str, fixture_rel: &str) {
        let bytes = std::fs::read(fixture_path(fixture_rel)).unwrap();
        self.put_file(url_path, bytes);
    }

    fn https_url(&self, path: &str) -> String {
        format!("https://localhost:{}{path}", self.addr.port())
    }

    fn ip_https_url(&self, path: &str) -> String {
        format!("https://127.0.0.1:{}{path}", self.addr.port())
    }

    fn davs_url(&self, path: &str) -> String {
        format!("davs://localhost:{}{path}", self.addr.port())
    }

    fn origin(&self) -> String {
        format!("https://localhost:{}", self.addr.port())
    }
}

fn parse_range_specs(header: &str, total: usize) -> Option<Vec<(usize, usize)>> {
    let raw = header.trim().strip_prefix("bytes=")?;
    let mut out = Vec::new();
    for piece in raw.split(',') {
        let (a, b) = piece.trim().split_once('-')?;
        let start = a.trim().parse::<usize>().ok()?;
        let end = b.trim().parse::<usize>().ok()?;
        if start > end || end >= total {
            return None;
        }
        out.push((start, end));
    }
    (!out.is_empty()).then_some(out)
}

fn write_http_body(
    tls: &mut rustls::StreamOwned<rustls::ServerConnection, TcpStream>,
    status_and_headers: &str,
    body: &[u8],
    chunked: bool,
) -> std::io::Result<()> {
    if chunked {
        let hdr = format!(
            "{status_and_headers}Transfer-Encoding: chunked\r\nConnection: keep-alive\r\n\r\n"
        );
        tls.write_all(hdr.as_bytes())?;
        if !body.is_empty() {
            let mid = body.len() / 2;
            for piece in [&body[..mid], &body[mid..]] {
                if !piece.is_empty() {
                    tls.write_all(format!("{:x}\r\n", piece.len()).as_bytes())?;
                    tls.write_all(piece)?;
                    tls.write_all(b"\r\n")?;
                }
            }
        }
        tls.write_all(b"0\r\n\r\n")?;
        tls.flush()
    } else {
        let hdr = format!(
            "{status_and_headers}Content-Length: {}\r\nConnection: keep-alive\r\n\r\n",
            body.len()
        );
        tls.write_all(hdr.as_bytes())?;
        tls.write_all(body)?;
        tls.flush()
    }
}

fn handle_tls_conn(
    stream: TcpStream,
    tls_cfg: Arc<rustls::ServerConfig>,
    state: ServerConfigState,
) {
    state.connections.fetch_add(1, Ordering::SeqCst);
    let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
    let Ok(conn) = rustls::ServerConnection::new(tls_cfg) else {
        return;
    };
    let mut tls = rustls::StreamOwned::new(conn, stream);
    loop {
        if state.stop.load(Ordering::SeqCst) {
            return;
        }
        let mut req_line = String::new();
        {
            let mut br = BufReader::new(&mut tls);
            if br.read_line(&mut req_line).unwrap_or(0) == 0 {
                return;
            }
            if state.stop.load(Ordering::SeqCst) {
                return;
            }
            let mut headers = HashMap::<String, String>::new();
            loop {
                let mut line = String::new();
                if br.read_line(&mut line).unwrap_or(0) == 0 {
                    return;
                }
                let trimmed = line.trim_end_matches(&['\r', '\n'][..]);
                if trimmed.is_empty() {
                    break;
                }
                if let Some((k, v)) = trimmed.split_once(':') {
                    headers.insert(k.trim().to_ascii_lowercase(), v.trim().to_owned());
                }
            }
            let req_body = if let Some(cl) = headers
                .get("content-length")
                .and_then(|s| s.parse::<usize>().ok())
                .filter(|&n| n > 0 && n <= 1 << 20)
            {
                let mut b = vec![0u8; cl];
                if br.read_exact(&mut b).is_err() {
                    return;
                }
                Some(String::from_utf8_lossy(&b).into_owned())
            } else {
                None
            };
            let has_peer_cert = br
                .get_ref()
                .conn
                .peer_certificates()
                .is_some_and(|c| !c.is_empty());
            drop(br);

            let parts: Vec<&str> = req_line.split_whitespace().collect();
            if parts.len() < 2 {
                return;
            }
            let method = parts[0];
            let raw_target = parts[1];
            let path = raw_target.split('?').next().unwrap_or(raw_target);
            state.requests.fetch_add(1, Ordering::SeqCst);
            match method {
                "HEAD" => {
                    state.head_requests.fetch_add(1, Ordering::SeqCst);
                }
                "GET" => {
                    state.get_requests.fetch_add(1, Ordering::SeqCst);
                }
                "PROPFIND" => {
                    state.propfind_requests.fetch_add(1, Ordering::SeqCst);
                }
                _ => {}
            }

            if let Some(auth) = headers.get("authorization") {
                state.seen_auth_headers.lock().unwrap().push(auth.clone());
            }
            if let Some(depth) = headers.get("depth") {
                state.seen_depths.lock().unwrap().push(depth.clone());
            }
            if let Some(ref b) = req_body {
                state.seen_bodies.lock().unwrap().push(b.clone());
            }
            state
                .recorded_requests
                .lock()
                .unwrap()
                .push(RecordedRequest {
                    method: method.to_owned(),
                    path: path.to_owned(),
                    has_client_cert: has_peer_cert,
                    headers: headers.clone(),
                    body: req_body,
                });

            // Optional path-specific redirect (and GET-only path redirect).
            if method == "GET" {
                if let Some((code, loc)) = state.get_redirects.lock().unwrap().get(path).cloned() {
                    let resp = format!(
                        "HTTP/1.1 {code} Redirect\r\nLocation: {loc}\r\nContent-Length: 0\r\nConnection: keep-alive\r\n\r\n"
                    );
                    if tls
                        .write_all(resp.as_bytes())
                        .and_then(|()| tls.flush())
                        .is_err()
                    {
                        return;
                    }
                    continue;
                }
            }
            if let Some((code, loc)) = state.path_redirects.lock().unwrap().get(path).cloned() {
                let resp = format!(
                    "HTTP/1.1 {code} Redirect\r\nLocation: {loc}\r\nContent-Length: 0\r\nConnection: keep-alive\r\n\r\n"
                );
                if tls
                    .write_all(resp.as_bytes())
                    .and_then(|()| tls.flush())
                    .is_err()
                {
                    return;
                }
                continue;
            }

            // Optional raw redirect (status + exact Location) mode.
            if let Some((code, loc)) = state.redirect_raw.lock().unwrap().clone() {
                let resp = format!(
                    "HTTP/1.1 {code} Redirect\r\nLocation: {loc}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                );
                let _ = tls.write_all(resp.as_bytes()).and_then(|()| tls.flush());
                return;
            }

            // Optional redirect mode.
            if let Some(target_origin) = state.redirect_to.lock().unwrap().clone() {
                let loc = format!("{target_origin}{raw_target}");
                let resp = format!(
                    "HTTP/1.1 307 Temporary Redirect\r\nLocation: {loc}\r\nContent-Length: 0\r\nConnection: keep-alive\r\n\r\n"
                );
                if tls
                    .write_all(resp.as_bytes())
                    .and_then(|()| tls.flush())
                    .is_err()
                {
                    return;
                }
                continue;
            }

            // Optional HTTP-layer mTLS enforcement (allows testing 403/401 diagnostics cleanly).
            if state.require_client_cert_http.load(Ordering::SeqCst) && !has_peer_cert {
                let resp =
                    b"HTTP/1.1 403 Forbidden\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
                let _ = tls.write_all(resp).and_then(|()| tls.flush());
                return;
            }

            // Optional HTTP-layer Bearer token enforcement.
            if let Some(expected_token) = state.require_bearer.lock().unwrap().clone() {
                let want = format!("Bearer {expected_token}");
                if headers.get("authorization").map(String::as_str) != Some(want.as_str()) {
                    let resp = b"HTTP/1.1 401 Unauthorized\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
                    let _ = tls.write_all(resp).and_then(|()| tls.flush());
                    return;
                }
            }

            // Optional transient failures on first N requests.
            let prev = state
                .fail_first_n
                .fetch_update(Ordering::SeqCst, Ordering::SeqCst, |v| v.checked_sub(1));
            if prev.is_ok() {
                let code = state.fail_status.load(Ordering::SeqCst);
                let ra_line = state
                    .fail_retry_after
                    .lock()
                    .unwrap()
                    .as_ref()
                    .map_or_else(String::new, |v| format!("Retry-After: {v}\r\n"));
                let resp = format!(
                    "HTTP/1.1 {code} Transient\r\n{ra_line}Content-Length: 0\r\nConnection: close\r\n\r\n"
                );
                let _ = tls.write_all(resp.as_bytes()).and_then(|()| tls.flush());
                return;
            }

            if method == "PROPFIND" {
                if let Some(xml) = state.propfind_xml.lock().unwrap().clone() {
                    let chunked = state.chunked.load(Ordering::SeqCst);
                    if write_http_body(
                        &mut tls,
                        "HTTP/1.1 207 Multi-Status\r\nContent-Type: application/xml; charset=utf-8\r\n",
                        xml.as_bytes(),
                        chunked,
                    )
                    .is_err()
                    {
                        return;
                    }
                    continue;
                }
            }

            let data = state.files.lock().unwrap().get(path).cloned();
            let Some(data) = data else {
                let resp =
                    b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
                let _ = tls.write_all(resp).and_then(|()| tls.flush());
                return;
            };

            let cur_etag = state.etag.lock().unwrap().clone();
            let cur_lm = state.last_modified.lock().unwrap().clone();
            let mut validator_hdrs = String::new();
            if let Some(ref e) = cur_etag {
                validator_hdrs.push_str(&format!("ETag: {e}\r\n"));
            }
            if let Some(ref lm) = cur_lm {
                validator_hdrs.push_str(&format!("Last-Modified: {lm}\r\n"));
            }

            if method == "HEAD" {
                let head_reject = state.reject_head_status.load(Ordering::SeqCst);
                if head_reject != 0 {
                    let resp = format!(
                        "HTTP/1.1 {head_reject} Rejected\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                    );
                    let _ = tls.write_all(resp.as_bytes()).and_then(|()| tls.flush());
                    return;
                }
                if state.reject_head_405.load(Ordering::SeqCst) {
                    let resp = b"HTTP/1.1 405 Method Not Allowed\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
                    let _ = tls.write_all(resp).and_then(|()| tls.flush());
                    return;
                }
                let cl_line = if state.omit_head_content_length.load(Ordering::SeqCst) {
                    String::new()
                } else {
                    format!("Content-Length: {}\r\n", data.len())
                };
                let digest_line = state
                    .adler32
                    .lock()
                    .unwrap()
                    .as_ref()
                    .map_or_else(String::new, |ck| format!("Digest: adler32={ck}\r\n"));
                let resp = format!(
                    "HTTP/1.1 200 OK\r\n{cl_line}{validator_hdrs}Accept-Ranges: bytes\r\n{digest_line}Connection: keep-alive\r\n\r\n"
                );
                if tls
                    .write_all(resp.as_bytes())
                    .and_then(|()| tls.flush())
                    .is_err()
                {
                    return;
                }
                continue;
            }

            if method != "GET" {
                let resp = b"HTTP/1.1 405 Method Not Allowed\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
                let _ = tls.write_all(resp).and_then(|()| tls.flush());
                return;
            }

            let delay_ms = state.handler_delay_ms.load(Ordering::SeqCst);
            if delay_ms > 0 {
                std::thread::sleep(Duration::from_millis(delay_ms as u64));
            }

            if state.enforce_preconditions.load(Ordering::SeqCst) {
                let if_match_failed = headers
                    .get("if-match")
                    .is_some_and(|want| cur_etag.as_deref() != Some(want.as_str()));
                let if_unmod_failed = headers
                    .get("if-unmodified-since")
                    .is_some_and(|want| cur_lm.as_deref() != Some(want.as_str()));
                if if_match_failed || if_unmod_failed {
                    let resp = b"HTTP/1.1 412 Precondition Failed\r\nContent-Length: 0\r\nConnection: keep-alive\r\n\r\n";
                    if tls.write_all(resp).and_then(|()| tls.flush()).is_err() {
                        return;
                    }
                    continue;
                }
            }

            let chunked = state.chunked.load(Ordering::SeqCst);

            if let Some(range_hdr) = headers.get("range") {
                let Some(mut spans) = parse_range_specs(range_hdr, data.len()) else {
                    let resp = format!(
                        "HTTP/1.1 416 Range Not Satisfiable\r\nContent-Range: bytes */{}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                        data.len()
                    );
                    let _ = tls.write_all(resp.as_bytes()).and_then(|()| tls.flush());
                    return;
                };
                if spans.len() == 1 {
                    let (start, end) = spans[0];
                    let slice = &data[start..=end];
                    let s_mode = state.single_range_mode.lock().unwrap().clone();
                    match s_mode {
                        SingleRangeMode::Normal => {
                            let digest_line = if headers.contains_key("want-digest") {
                                state
                                    .adler32
                                    .lock()
                                    .unwrap()
                                    .as_ref()
                                    .map_or_else(String::new, |ck| {
                                        format!("Digest: adler32={ck}\r\n")
                                    })
                            } else {
                                String::new()
                            };
                            let prefix = format!(
                                "HTTP/1.1 206 Partial Content\r\n{validator_hdrs}{digest_line}Content-Range: bytes {start}-{end}/{}\r\n",
                                data.len()
                            );
                            if write_http_body(&mut tls, &prefix, slice, chunked).is_err() {
                                return;
                            }
                            continue;
                        }
                        SingleRangeMode::CaseInsensitiveBytes => {
                            let prefix = format!(
                                "HTTP/1.1 206 Partial Content\r\n{validator_hdrs}Content-Range: Bytes {start}-{end}/{}\r\n",
                                data.len()
                            );
                            if write_http_body(&mut tls, &prefix, slice, chunked).is_err() {
                                return;
                            }
                            continue;
                        }
                        SingleRangeMode::IgnoreRange200 => {
                            let hdr = format!(
                                "HTTP/1.1 200 OK\r\n{validator_hdrs}Content-Length: {}\r\nConnection: close\r\n\r\n",
                                data.len()
                            );
                            let _ = tls
                                .write_all(hdr.as_bytes())
                                .and_then(|()| tls.write_all(&data))
                                .and_then(|()| tls.flush());
                            return;
                        }
                        SingleRangeMode::ShiftedContentRange { shift } => {
                            let prefix = format!(
                                "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes {}-{}/{}\r\n",
                                start + shift,
                                end + shift,
                                data.len() + shift
                            );
                            if write_http_body(&mut tls, &prefix, slice, false).is_err() {
                                return;
                            }
                            continue;
                        }
                        SingleRangeMode::ShrunkContentRange { reported_total } => {
                            let last = reported_total.saturating_sub(1);
                            let prefix = format!(
                                "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes 0-{last}/{reported_total}\r\n"
                            );
                            let shrunk_body = &data[..reported_total.min(data.len())];
                            if write_http_body(&mut tls, &prefix, shrunk_body, false).is_err() {
                                return;
                            }
                            continue;
                        }
                        SingleRangeMode::ChangedTotal { reported_total } => {
                            let prefix = format!(
                                "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes {start}-{end}/{reported_total}\r\n"
                            );
                            if write_http_body(&mut tls, &prefix, slice, false).is_err() {
                                return;
                            }
                            continue;
                        }
                        SingleRangeMode::MissingContentRange => {
                            let prefix = "HTTP/1.1 206 Partial Content\r\n";
                            if write_http_body(&mut tls, prefix, slice, false).is_err() {
                                return;
                            }
                            continue;
                        }
                        SingleRangeMode::FullFile200WrongLength { reported_len } => {
                            let hdr = format!(
                                "HTTP/1.1 200 OK\r\nContent-Length: {reported_len}\r\nConnection: close\r\n\r\n"
                            );
                            let _ = tls
                                .write_all(hdr.as_bytes())
                                .and_then(|()| tls.write_all(&data))
                                .and_then(|()| tls.flush());
                            return;
                        }
                        SingleRangeMode::Status416ChangedTotal { reported_total } => {
                            let resp = format!(
                                "HTTP/1.1 416 Range Not Satisfiable\r\nContent-Range: bytes */{reported_total}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                            );
                            let _ = tls.write_all(resp.as_bytes()).and_then(|()| tls.flush());
                            return;
                        }
                    }
                }

                // Multi-range GET!
                state.multipart_requests.fetch_add(1, Ordering::SeqCst);
                let send_multipart = |tls: &mut rustls::StreamOwned<
                    rustls::ServerConnection,
                    TcpStream,
                >,
                                      spans: Vec<(usize, usize)>,
                                      reported_total: usize,
                                      truncate_closing: bool|
                 -> std::io::Result<bool> {
                    let boundary = "HEP_ROOT_TEST_BOUNDARY";
                    let mut body = Vec::new();
                    for (start, end) in spans {
                        let part_hdr = format!(
                                "\r\n--{boundary}\r\nContent-Type: application/octet-stream\r\nContent-Range: bytes {start}-{end}/{reported_total}\r\n\r\n"
                            );
                        body.extend_from_slice(part_hdr.as_bytes());
                        body.extend_from_slice(&data[start..=end]);
                    }
                    if truncate_closing {
                        // Clean EOF without closing `--boundary--` line!
                        let hdr = format!(
                                "HTTP/1.1 206 Partial Content\r\n{validator_hdrs}Content-Type: multipart/byteranges; boundary={boundary}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                                body.len()
                            );
                        tls.write_all(hdr.as_bytes())?;
                        tls.write_all(&body)?;
                        tls.flush()?;
                        return Ok(false);
                    }
                    body.extend_from_slice(format!("\r\n--{boundary}--\r\n").as_bytes());
                    let prefix = format!(
                            "HTTP/1.1 206 Partial Content\r\n{validator_hdrs}Content-Type: multipart/byteranges; boundary={boundary}\r\n"
                        );
                    write_http_body(tls, &prefix, &body, chunked)?;
                    Ok(true)
                };

                let send_coalesced = |tls: &mut rustls::StreamOwned<
                    rustls::ServerConnection,
                    TcpStream,
                >,
                                      spans: &[(usize, usize)],
                                      pad_extra: usize,
                                      total_override: Option<usize>|
                 -> std::io::Result<()> {
                    let min_start = spans.iter().map(|&(s, _)| s).min().unwrap();
                    let max_end = spans.iter().map(|&(_, e)| e).max().unwrap();
                    let mut body = data[min_start..=max_end].to_vec();
                    if pad_extra > 0 {
                        body.resize(body.len() + pad_extra, 0);
                    }
                    let reported_end = min_start + body.len() - 1;
                    let total = total_override.unwrap_or_else(|| data.len().max(reported_end + 1));
                    let prefix = format!(
                            "HTTP/1.1 206 Partial Content\r\n{validator_hdrs}Content-Range: bytes {min_start}-{reported_end}/{total}\r\n"
                        );
                    write_http_body(tls, &prefix, &body, chunked)
                };

                let trunc = state
                    .truncate_multipart_first_n
                    .fetch_update(Ordering::SeqCst, Ordering::SeqCst, |v| v.checked_sub(1))
                    .is_ok();

                let mode = state.multi_mode.lock().unwrap().clone();
                match mode {
                    MultiMode::Multipart {
                        max_spans,
                        reverse_parts,
                    } => {
                        if max_spans.is_some_and(|m| spans.len() > m) {
                            let resp = b"HTTP/1.1 400 Bad Request\r\nContent-Length: 0\r\nConnection: keep-alive\r\n\r\n";
                            if tls.write_all(resp).and_then(|()| tls.flush()).is_err() {
                                return;
                            }
                            continue;
                        }
                        if reverse_parts {
                            spans.reverse();
                        }
                        match send_multipart(&mut tls, spans, data.len(), trunc) {
                            Ok(true) => {}
                            _ => return,
                        }
                    }
                    MultiMode::MultipartWithTotal { reported_total } => {
                        match send_multipart(&mut tls, spans, reported_total, false) {
                            Ok(true) => {}
                            _ => return,
                        }
                    }
                    MultiMode::SingleCoalesced { pad_extra } => {
                        if send_coalesced(&mut tls, &spans, pad_extra, None).is_err() {
                            return;
                        }
                    }
                    MultiMode::SingleCoalescedWithTotal { reported_total } => {
                        if send_coalesced(&mut tls, &spans, 0, Some(reported_total)).is_err() {
                            return;
                        }
                    }
                    MultiMode::MissingContentRange206 => {
                        if write_http_body(
                            &mut tls,
                            "HTTP/1.1 206 Partial Content\r\n",
                            b"abc",
                            false,
                        )
                        .is_err()
                        {
                            return;
                        }
                    }
                    MultiMode::Status200AboveSpans { max_spans } => {
                        if spans.len() > max_spans {
                            let hdr = format!(
                                "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                                data.len()
                            );
                            let _ = tls
                                .write_all(hdr.as_bytes())
                                .and_then(|()| tls.write_all(&data))
                                .and_then(|()| tls.flush());
                            return;
                        }
                        match send_multipart(&mut tls, spans, data.len(), false) {
                            Ok(true) => {}
                            _ => return,
                        }
                    }
                    MultiMode::Status416ChangedTotal { reported_total } => {
                        let resp = format!(
                            "HTTP/1.1 416 Range Not Satisfiable\r\nContent-Range: bytes */{reported_total}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                        );
                        let _ = tls.write_all(resp.as_bytes()).and_then(|()| tls.flush());
                        return;
                    }
                    MultiMode::Unsupported200 => {
                        let hdr = format!(
                            "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                            data.len()
                        );
                        let _ = tls
                            .write_all(hdr.as_bytes())
                            .and_then(|()| tls.write_all(&data))
                            .and_then(|()| tls.flush());
                        return;
                    }
                    MultiMode::TooWidePlusTooMany {
                        split_offset,
                        max_spans_high,
                    } => {
                        let is_low = spans.iter().all(|&(s, _)| s < split_offset);
                        if is_low {
                            if send_coalesced(&mut tls, &spans, 2 * 1024 * 1024, None).is_err() {
                                return;
                            }
                        } else if spans.len() > max_spans_high {
                            let resp = b"HTTP/1.1 400 Bad Request\r\nContent-Length: 0\r\nConnection: keep-alive\r\n\r\n";
                            if tls.write_all(resp).and_then(|()| tls.flush()).is_err() {
                                return;
                            }
                            continue;
                        } else {
                            match send_multipart(&mut tls, spans, data.len(), false) {
                                Ok(true) => {}
                                _ => return,
                            }
                        }
                    }
                    MultiMode::RestStepDown {
                        high_offset,
                        max_spans_low,
                        max_spans_high,
                    } => {
                        let has_high = spans.iter().any(|&(s, _)| s >= high_offset);
                        let cap = if has_high {
                            max_spans_high
                        } else {
                            max_spans_low
                        };
                        if spans.len() > cap {
                            let resp = b"HTTP/1.1 400 Bad Request\r\nContent-Length: 0\r\nConnection: keep-alive\r\n\r\n";
                            if tls.write_all(resp).and_then(|()| tls.flush()).is_err() {
                                return;
                            }
                            continue;
                        }
                        match send_multipart(&mut tls, spans, data.len(), false) {
                            Ok(true) => {}
                            _ => return,
                        }
                    }
                }
                continue;
            }

            if write_http_body(&mut tls, "HTTP/1.1 200 OK\r\n", &data, chunked).is_err() {
                return;
            }
        }
    }
}

/// Mint a real RFC 3820 proxy file in `dir` from the test user cert + key.
fn mint_rfc3820_proxy(dir: &Path, name: &str, now_offset_secs: i64, lifetime_secs: i64) -> PathBuf {
    let source = voms_proxy::user::Source::Pem {
        certificate: fixture_path("remote_tls/user.pem"),
        key: fixture_path("remote_tls/user.key"),
    };
    let user = source.read("").unwrap();
    let issued_at = voms_proxy::now() + now_offset_secs;
    let made = voms_proxy::make::proxy(&user, None, issued_at, lifetime_secs).unwrap();
    let out = dir.join(name);
    voms_proxy::make::write(&out, &made.text).unwrap();
    out
}

fn temp_test_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "hep_root_remote_{tag}_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn https_davs_and_root_door_override_match_local_file_exactly() {
    let srv = TestHttpsServer::start(false);
    srv.put_vector("/jagged.root", "stl_vectors.root");
    srv.put_vector("/rntuple.root", "rntuple_types.root");
    srv.put_vector("/fit.root", "roofit-6.38.root");

    let opts = RemoteOptions::new()
        .without_proxy()
        .with_ca_dir(ca_dir_string())
        .with_retry_delays(vec![]);

    // 1. HTTPS with query token stripped from describe().
    let rf_https = RootFile::open_url_with(
        &format!("{}?token=secret123", srv.https_url("/jagged.root")),
        opts.clone(),
    )
    .unwrap();
    assert!(!rf_https.source().describe().contains("secret123"));
    assert_eq!(rf_https.source().inner().adler32(), Some("00cafe42"));

    let rf_local =
        RootFile::open(LocalFile::open(fixture_path("stl_vectors.root")).unwrap()).unwrap();
    let t_rem = rf_https.tree_at("ntuple/Events").unwrap();
    let t_loc = rf_local.tree_at("ntuple/Events").unwrap();
    assert_eq!(t_rem.entries, t_loc.entries);
    for bname in ["jet_pt", "jet_eta", "mu_charge"] {
        let b_r = t_rem.branch(bname).unwrap();
        let b_l = t_loc.branch(bname).unwrap();
        let v_r = rf_https.read_range(b_r, 0, t_rem.entries).unwrap();
        let v_l = rf_local.read_range(b_l, 0, t_loc.entries).unwrap();
        assert_eq!(v_r.bytes, v_l.bytes, "branch {bname} bytes mismatch");
        assert_eq!(v_r.counts, v_l.counts, "branch {bname} counts mismatch");
    }

    // 2. davs:// reading RNTuple.
    let rf_davs = RootFile::open_url_with(&srv.davs_url("/rntuple.root"), opts.clone()).unwrap();
    let nt_r = rf_davs.rntuple_at("types").unwrap();
    let rf_rnt_loc =
        RootFile::open(LocalFile::open(fixture_path("rntuple_types.root")).unwrap()).unwrap();
    let nt_l = rf_rnt_loc.rntuple_at("types").unwrap();
    assert_eq!(nt_r.entries, nt_l.entries);
    let first_field = nt_r.top_fields()[0].name.clone();
    assert_eq!(
        rf_davs
            .read_field(&nt_r, &first_field, 0, nt_r.entries)
            .unwrap(),
        rf_rnt_loc
            .read_field(&nt_l, &first_field, 0, nt_l.entries)
            .unwrap()
    );

    // 3. root:// with door_override reading RooFitResult.
    let root_opts = opts.with_door_override(srv.origin());
    let rf_root = RootFile::open_url_with("root://cmseos.fnal.gov//fit.root", root_opts).unwrap();
    let fit_r = rf_root.fit_result_at("fit").unwrap();
    let fit_l = RootFile::open(LocalFile::open(fixture_path("roofit-6.38.root")).unwrap())
        .unwrap()
        .fit_result_at("fit")
        .unwrap();
    assert_eq!(fit_r.status, fit_l.status);
    assert_eq!(fit_r.min_nll, fit_l.min_nll);
    assert_eq!(fit_r.final_parameters.len(), fit_l.final_parameters.len());
}

#[test]
fn rfc3820_voms_proxy_mtls_and_expired_proxy_diagnostics() {
    let dir = temp_test_dir("mtls");
    let valid_proxy = mint_rfc3820_proxy(&dir, "valid.pem", -60, 3600);
    let expired_proxy = mint_rfc3820_proxy(&dir, "expired.pem", -7200, 3600);

    let srv = TestHttpsServer::start(false);
    srv.state
        .require_client_cert_http
        .store(true, Ordering::SeqCst);
    srv.put_vector("/protected.root", "roofit-6.38.root");

    // 1. Without a proxy -> fails fast with 403 and actionable hint.
    let t0 = Instant::now();
    let no_proxy_opts = RemoteOptions::new()
        .without_proxy()
        .with_ca_dir(ca_dir_string())
        .with_retry_delays(vec![Duration::from_secs(5)]);
    let err = RemoteFile::open_with(&srv.davs_url("/protected.root"), no_proxy_opts)
        .err()
        .expect("unauthenticated access to protected file must fail");
    assert!(
        t0.elapsed() < Duration::from_secs(2),
        "should not retry 403 without proxy"
    );
    let msg = err.to_string();
    assert!(msg.contains("403"), "unexpected error: {msg}");

    // 2. With valid RFC 3820 proxy -> mTLS succeeds and server confirms proxy chain!
    let proxy_opts = RemoteOptions::new()
        .with_proxy(valid_proxy.to_string_lossy().into_owned())
        .with_ca_dir(ca_dir_string())
        .with_retry_delays(vec![]);
    let rf = RootFile::open_url_with(&srv.davs_url("/protected.root"), proxy_opts).unwrap();
    assert!(rf.source().inner().uses_proxy());
    assert!(srv.state.saw_client_cert.load(Ordering::SeqCst));
    assert!(srv.state.saw_valid_proxy_chain.load(Ordering::SeqCst));
    assert_eq!(rf.fit_result_at("fit").unwrap().status, 0);

    // 3. Explicit expired proxy -> rejected immediately before any request.
    let exp_opts = RemoteOptions::new()
        .with_proxy(expired_proxy.to_string_lossy().into_owned())
        .with_ca_dir(ca_dir_string())
        .with_retry_delays(vec![]);
    let exp_err = RemoteClient::new(exp_opts)
        .err()
        .expect("explicit expired proxy must fail");
    assert!(exp_err.to_string().contains("expired"), "{exp_err}");

    // 4. Mandatory TLS-level client-cert enforcement also accepts RFC 3820 proxy!
    let strict_srv = TestHttpsServer::start(true);
    strict_srv.put_vector("/strict.root", "roofit-6.38.root");
    let strict_opts = RemoteOptions::new()
        .with_proxy(valid_proxy.to_string_lossy().into_owned())
        .with_ca_dir(ca_dir_string())
        .with_retry_delays(vec![]);
    let strict_rf =
        RootFile::open_url_with(&strict_srv.https_url("/strict.root"), strict_opts).unwrap();
    assert!(strict_srv
        .state
        .saw_valid_proxy_chain
        .load(Ordering::SeqCst));
    assert_eq!(strict_rf.fit_result_at("fit").unwrap().status, 0);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn multipart_byteranges_step_down_coalesced_and_fallback_modes() {
    let srv = TestHttpsServer::start(false);
    let payload: Vec<u8> = (0..128_000u32)
        .map(|i| (i.wrapping_mul(31) & 0xFF) as u8)
        .collect();
    srv.put_file("/blob.bin", payload.clone());

    let ranges: Vec<(u64, usize)> = (0..20).map(|i| (i * 5_000 + 17, 250)).collect();
    let expected: Vec<Vec<u8>> = ranges
        .iter()
        .map(|&(off, len)| payload[off as usize..off as usize + len].to_vec())
        .collect();

    let base_opts = RemoteOptions::new()
        .without_proxy()
        .with_ca_dir(ca_dir_string())
        .with_retry_delays(vec![]);

    // 1. Standard multipart/byteranges with out-of-order parts -> 1 HTTP GET!
    *srv.state.multi_mode.lock().unwrap() = MultiMode::Multipart {
        max_spans: None,
        reverse_parts: true,
    };
    let rf = RemoteFile::open_with(&srv.https_url("/blob.bin"), base_opts.clone()).unwrap();
    let before = rf.requests();
    let got = rf.read_ranges(&ranges).unwrap();
    assert_eq!(got, expected);
    assert_eq!(
        rf.requests() - before,
        1,
        "20 ranges should complete in 1 multipart request"
    );

    // 2. Server refuses > 16 spans with 400 -> client steps down 256 -> 64 -> 16 and completes!
    *srv.state.multi_mode.lock().unwrap() = MultiMode::Multipart {
        max_spans: Some(16),
        reverse_parts: false,
    };
    let rf_step = RemoteFile::open_with(&srv.https_url("/blob.bin"), base_opts.clone()).unwrap();
    let got_step = rf_step.read_ranges(&ranges).unwrap();
    assert_eq!(got_step, expected);

    // 3. Server coalesces into one 206 within budget -> succeeds!
    *srv.state.multi_mode.lock().unwrap() = MultiMode::SingleCoalesced { pad_extra: 0 };
    let rf_coal = RemoteFile::open_with(&srv.https_url("/blob.bin"), base_opts.clone()).unwrap();
    assert_eq!(rf_coal.read_ranges(&ranges).unwrap(), expected);

    // 4. Server sends oversized TooWide single-part 206 -> client falls back safely to single-range!
    *srv.state.multi_mode.lock().unwrap() = MultiMode::SingleCoalesced {
        pad_extra: 2 * 1024 * 1024,
    };
    let rf_wide = RemoteFile::open_with(&srv.https_url("/blob.bin"), base_opts.clone()).unwrap();
    assert_eq!(rf_wide.read_ranges(&ranges).unwrap(), expected);

    // 5. Server returns 200 (unsupported multi-range) -> falls back to 64 KiB gap-joined single-range!
    *srv.state.multi_mode.lock().unwrap() = MultiMode::Unsupported200;
    let rf_fb = RemoteFile::open_with(&srv.https_url("/blob.bin"), base_opts.clone()).unwrap();
    assert_eq!(rf_fb.read_ranges(&ranges).unwrap(), expected);

    // 6. Server rejects HEAD with 405 -> size probed via GET Range: bytes=0-0!
    *srv.state.multi_mode.lock().unwrap() = MultiMode::Multipart {
        max_spans: None,
        reverse_parts: false,
    };
    srv.state.reject_head_405.store(true, Ordering::SeqCst);
    let rf_nohead = RemoteFile::open_with(&srv.https_url("/blob.bin"), base_opts).unwrap();
    assert_eq!(rf_nohead.len(), payload.len() as u64);
    assert_eq!(rf_nohead.read_ranges(&ranges).unwrap(), expected);
}

#[test]
fn redirect_caching_credential_isolation_plain_http_upgrade_and_retries() {
    let dir = temp_test_dir("redirect");
    let valid_proxy = mint_rfc3820_proxy(&dir, "valid.pem", -60, 3600);

    // Door server (`localhost`) redirects to disk server (`127.0.0.1` — distinct host/site!).
    let door = TestHttpsServer::start(false);
    let disk = TestHttpsServer::start(false);
    disk.put_vector("/sample.root", "roofit-6.38.root");
    *door.state.redirect_to.lock().unwrap() =
        Some(format!("https://127.0.0.1:{}", disk.addr.port()));

    let opts = RemoteOptions::new()
        .with_proxy(valid_proxy.to_string_lossy().into_owned())
        .with_ca_dir(ca_dir_string())
        .with_header("Authorization", "Bearer top-secret-token")
        .with_retry_delays(vec![Duration::from_millis(10), Duration::from_millis(10)]);

    let rf = RootFile::open_url_with(&door.https_url("/sample.root"), opts.clone()).unwrap();
    assert_eq!(rf.fit_result_at("fit").unwrap().status, 0);
    // Door saw the proxy and auth header; cross-host disk server MUST NOT receive either!
    assert!(door.state.saw_client_cert.load(Ordering::SeqCst));
    assert!(!door.state.seen_auth_headers.lock().unwrap().is_empty());
    assert!(
        !disk.state.saw_client_cert.load(Ordering::SeqCst),
        "client proxy cert leaked across redirect to untrusted host!"
    );
    assert!(
        disk.state.seen_auth_headers.lock().unwrap().is_empty(),
        "Authorization header leaked across redirect to untrusted host!"
    );

    // Transient 503 recovery on disk server.
    let retry_srv = TestHttpsServer::start(false);
    retry_srv.put_vector("/retry.root", "roofit-6.38.root");
    retry_srv.state.fail_status.store(503, Ordering::SeqCst);
    retry_srv.state.fail_first_n.store(2, Ordering::SeqCst);
    let rf_retry =
        RootFile::open_url_with(&retry_srv.https_url("/retry.root"), opts.clone()).unwrap();
    assert_eq!(rf_retry.fit_result_at("fit").unwrap().status, 0);

    // Redirect to a plain-HTTP listener from an HTTPS origin upgrades to https:// and fails fast.
    let plain_listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let plain_port = plain_listener.local_addr().unwrap().port();
    std::thread::spawn(move || {
        for mut stream in plain_listener.incoming().flatten() {
            let _ = stream.read(&mut [0u8; 512]);
            let _ = stream.write_all(
                b"HTTP/1.1 400 Bad Request\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
            );
        }
    });
    let bad_door = TestHttpsServer::start(false);
    *bad_door.state.redirect_to.lock().unwrap() = Some(format!("http://127.0.0.1:{plain_port}"));
    let t0 = Instant::now();
    let plain_opts = RemoteOptions::new()
        .without_proxy()
        .with_ca_dir(ca_dir_string())
        .with_retry_delays(vec![Duration::from_secs(5)]);
    let err = RemoteFile::open_with(&bad_door.https_url("/x.root"), plain_opts)
        .err()
        .expect("redirect to plain HTTP must fail");
    assert!(
        t0.elapsed() < Duration::from_secs(2),
        "plain-HTTP redirect must fail fast"
    );
    assert!(err.to_string().contains("plain HTTP"), "{err}");

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn remote_chains_merge_and_tree_to_rntuple_pipelines() {
    let dir = temp_test_dir("pipelines");
    let srv = TestHttpsServer::start(false);
    srv.put_vector("/part1.root", "codecs-lz4.root");
    srv.put_vector("/part2.root", "codecs-lz4.root");
    srv.put_vector("/rnt1.root", "rntuple_types.root");
    srv.put_vector("/rnt2.root", "rntuple_types.root");

    let remote_opts = RemoteOptions::new()
        .without_proxy()
        .with_ca_dir(ca_dir_string())
        .with_retry_delays(vec![]);

    let u1 = srv.https_url("/part1.root");
    let u2 = srv.https_url("/part2.root");
    let r1 = srv.https_url("/rnt1.root");
    let r2 = srv.https_url("/rnt2.root");

    // 1. TreeChain over two remote HTTPS files.
    let tchain = TreeChain::open_any(&[&u1, &u2], "Events", &remote_opts).unwrap();
    let local_t = RootFile::open(LocalFile::open(fixture_path("codecs-lz4.root")).unwrap())
        .unwrap()
        .tree_at("Events")
        .unwrap();
    assert_eq!(tchain.entries(), local_t.entries * 2);
    let pts = tchain.read_range("f4", 0, tchain.entries()).unwrap();
    assert_eq!(pts.entries(), local_t.entries as usize * 2);

    // 2. RNTupleChain over two remote HTTPS files.
    let rchain = RNTupleChain::open_any(&[&r1, &r2], "types", &remote_opts).unwrap();
    let local_rnt = RootFile::open(LocalFile::open(fixture_path("rntuple_types.root")).unwrap())
        .unwrap()
        .rntuple_at("types")
        .unwrap();
    assert_eq!(rchain.entries(), local_rnt.entries * 2);

    // 3. Pure-Rust hadd-style merge directly from two remote HTTPS URLs (including fast basket copy!).
    let mut fw = hep_root::write::FileWriter::create(
        dir.join("fast_src.root"),
        &hep_root::write::Options::default(),
    )
    .unwrap();
    let fast_tree = hep_root::write::Tree::new(
        "Fast",
        vec![
            (
                "x".into(),
                hep_root::write::Column::F64(vec![1.0, 2.0, 3.0, 4.0]),
            ),
            (
                "n".into(),
                hep_root::write::Column::I32(vec![10, 20, 30, 40]),
            ),
        ],
    );
    fw.add_tree("", &fast_tree).unwrap();
    fw.finish().unwrap();
    srv.put_file(
        "/fast1.root",
        std::fs::read(dir.join("fast_src.root")).unwrap(),
    );
    srv.put_file(
        "/fast2.root",
        std::fs::read(dir.join("fast_src.root")).unwrap(),
    );
    let f1 = srv.https_url("/fast1.root");
    let f2 = srv.https_url("/fast2.root");

    let merged_path = dir.join("merged_remote.root");
    let report = merge_files_with_remote(
        &[&f1, &f2],
        &merged_path,
        &MergeOptions::default(),
        &remote_opts,
    )
    .unwrap();
    assert_eq!(report.files_merged, 2);
    assert_eq!(report.trees_merged, 1);
    assert_eq!(
        report.trees_fast_copied, 1,
        "raw compressed-basket copy should work over HTTPS"
    );
    let merged_rf = RootFile::open(LocalFile::open(&merged_path).unwrap()).unwrap();
    assert_eq!(merged_rf.tree_at("Fast").unwrap().entries, 8);

    // 4. Streaming TTree -> Format 1.0 RNTuple from a remote HTTPS file and remote chain!
    let rnt_single = dir.join("from_remote_single.root");
    let conv1 = tree_to_rntuple_file_with_remote(
        &u1,
        "Events",
        &rnt_single,
        Some("Events"),
        &ConvertOptions::default(),
        &remote_opts,
    )
    .unwrap();
    assert_eq!(conv1.entries, local_t.entries as u64);

    let rnt_chain_out = dir.join("from_remote_chain.root");
    let conv2 = chain_to_rntuple_file_with_remote(
        &[&u1, &u2],
        "Events",
        &rnt_chain_out,
        Some("Events"),
        &ConvertOptions::default(),
        &remote_opts,
    )
    .unwrap();
    assert_eq!(conv2.entries, local_t.entries as u64 * 2);

    // 5. AnySource handles local + remote seamlessly.
    let any_local = AnySource::open(&merged_path.to_string_lossy()).unwrap();
    assert_eq!(
        any_local.len(),
        std::fs::metadata(&merged_path).unwrap().len()
    );
    let any_remote = AnySource::open_with(&u1, &RemoteClient::new(remote_opts).unwrap()).unwrap();
    assert_eq!(
        any_remote.len(),
        std::fs::metadata(fixture_path("codecs-lz4.root"))
            .unwrap()
            .len()
    );

    // Sanity check resolve_url & sanitize_url re-exports.
    let res = resolve_url("root://cmseos.fnal.gov//store/a.root", None).unwrap();
    assert_eq!(res.url, "https://cmseos.fnal.gov:9000/store/a.root");
    assert_eq!(
        sanitize_url(&srv.ip_https_url("/a.root?sig=xyz")),
        srv.ip_https_url("/a.root")
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn head_probe_strictly_one_head_and_request_text_propfind_with_trust_scope() {
    let dir = temp_test_dir("head_propfind");
    let valid_proxy = mint_rfc3820_proxy(&dir, "valid.pem", -60, 3600);

    let srv = TestHttpsServer::start(false);
    let data = vec![0x42u8; 4096];
    srv.put_file("/meta.root", data.clone());
    *srv.state.propfind_xml.lock().unwrap() = Some(
        "<d:multistatus><d:response><d:href>/store/a.root</d:href></d:response></d:multistatus>"
            .into(),
    );

    let events: Arc<Mutex<Vec<RemoteEvent>>> = Arc::new(Mutex::new(Vec::new()));
    let ev_hook = Arc::clone(&events);
    let opts = RemoteOptions::new()
        .without_proxy()
        .with_ca_dir(ca_dir_string())
        .with_retry_delays(vec![])
        .with_observer(Arc::new(move |ev| ev_hook.lock().unwrap().push(ev.clone())));
    let client = RemoteClient::new(opts).unwrap();

    // 1. Standard HEAD -> strictly 1 HEAD, 0 GET.
    let url_with_tok = format!("{}?token=secret", srv.https_url("/meta.root"));
    let info = client.head(&url_with_tok).unwrap();
    assert_eq!(
        info,
        HeadInfo {
            final_url: url_with_tok.clone(),
            len: Some(4096),
            adler32: Some("00cafe42".into()),
            etag: None,
            last_modified: None,
        }
    );
    assert_eq!(srv.state.head_requests.load(Ordering::SeqCst), 1);
    assert_eq!(srv.state.get_requests.load(Ordering::SeqCst), 0);
    // Observer saw sanitized URL (no query token).
    {
        let evs = events.lock().unwrap();
        assert!(matches!(
            evs.last(),
            Some(RemoteEvent::Response { url, method: "HEAD", range_count: 0, requested_bytes: 0, status: 200, .. })
            if !url.contains("secret") && url.ends_with("/meta.root")
        ));
    }

    // 2. HEAD without Content-Length -> returns len: None, still strictly 1 HEAD and 0 GET!
    srv.state
        .omit_head_content_length
        .store(true, Ordering::SeqCst);
    let info_nocl = client.head(&srv.https_url("/meta.root")).unwrap();
    assert_eq!(info_nocl.len, None);
    assert_eq!(info_nocl.adler32.as_deref(), Some("00cafe42"));
    assert_eq!(srv.state.head_requests.load(Ordering::SeqCst), 2);
    assert_eq!(srv.state.get_requests.load(Ordering::SeqCst), 0);

    // 3. HEAD returning 405 -> errors immediately (no GET fallback), emits Response(405) + Failure.
    srv.state.reject_head_405.store(true, Ordering::SeqCst);
    events.lock().unwrap().clear();
    let err = client.head(&srv.https_url("/meta.root")).unwrap_err();
    assert!(matches!(err, Error::Remote(_)), "{err:?}");
    assert_eq!(srv.state.head_requests.load(Ordering::SeqCst), 3);
    assert_eq!(srv.state.get_requests.load(Ordering::SeqCst), 0);
    {
        let evs = events.lock().unwrap();
        assert!(evs.iter().any(|e| matches!(
            e,
            RemoteEvent::Response {
                method: "HEAD",
                status: 405,
                ..
            }
        )));
        assert!(evs.iter().any(|e| matches!(
            e,
            RemoteEvent::Failure {
                kind: RemoteFailure::UnexpectedStatus(405),
                retryable: false,
                ..
            }
        )));
    }

    // 4. WebDAV PROPFIND via request_text over the same client, including cross-host redirect isolation.
    let door = TestHttpsServer::start(false);
    let disk = TestHttpsServer::start(false);
    *disk.state.propfind_xml.lock().unwrap() =
        Some("<d:multistatus><d:response>/dir/ok.root</d:response></d:multistatus>".into());
    *door.state.redirect_to.lock().unwrap() =
        Some(format!("https://127.0.0.1:{}", disk.addr.port()));

    let prop_events: Arc<Mutex<Vec<RemoteEvent>>> = Arc::new(Mutex::new(Vec::new()));
    let prop_hook = Arc::clone(&prop_events);
    let prop_client = RemoteClient::new(
        RemoteOptions::new()
            .with_proxy(valid_proxy.to_string_lossy().into_owned())
            .with_ca_dir(ca_dir_string())
            .with_header("Authorization", "Bearer door-token")
            .with_retry_delays(vec![])
            .with_observer(Arc::new(move |ev| {
                prop_hook.lock().unwrap().push(ev.clone())
            })),
    )
    .unwrap();

    let (final_url, status, body) = prop_client
        .request_text(
            "PROPFIND",
            &door.https_url("/store/dir/"),
            &[
                ("Depth", "1"),
                ("Content-Type", "application/xml"),
                ("Cookie", "session=secret-cookie"),
            ],
            Some("<d:propfind/>"),
        )
        .unwrap();
    assert_eq!(status, 207);
    assert!(final_url.contains("127.0.0.1"));
    assert!(body.contains("/dir/ok.root"));
    assert_eq!(disk.state.propfind_requests.load(Ordering::SeqCst), 1);
    assert_eq!(disk.state.seen_depths.lock().unwrap().as_slice(), &["1"]);
    assert_eq!(
        disk.state.seen_bodies.lock().unwrap().as_slice(),
        &["<d:propfind/>"]
    );
    // Cross-host redirect stripped proxy cert and auth header on disk server!
    assert!(door.state.saw_client_cert.load(Ordering::SeqCst));
    assert!(!disk.state.saw_client_cert.load(Ordering::SeqCst));
    assert!(disk.state.seen_auth_headers.lock().unwrap().is_empty());
    assert!(prop_events.lock().unwrap().iter().any(|e| matches!(
        e,
        RemoteEvent::Response {
            method: "PROPFIND",
            status: 207,
            ..
        }
    )));

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn observer_events_multipart_fallbacks_and_last_failure_lifecycle() {
    let srv = TestHttpsServer::start(false);
    let payload: Vec<u8> = (0..64_000u32)
        .map(|i| (i.wrapping_mul(17) & 0xFF) as u8)
        .collect();
    srv.put_file("/obs.bin", payload.clone());

    let ranges: Vec<(u64, usize)> = (0..10).map(|i| (i * 4_000, 128)).collect();
    let expected: Vec<Vec<u8>> = ranges
        .iter()
        .map(|&(off, len)| payload[off as usize..off as usize + len].to_vec())
        .collect();

    let events: Arc<Mutex<Vec<RemoteEvent>>> = Arc::new(Mutex::new(Vec::new()));
    let hook = Arc::clone(&events);
    let opts = RemoteOptions::new()
        .without_proxy()
        .with_ca_dir(ca_dir_string())
        .with_retry_delays(vec![Duration::from_millis(5)])
        .with_observer(Arc::new(move |ev| hook.lock().unwrap().push(ev.clone())));

    // 1. Normal multipart: 0 fallbacks, observer records Response with sanitized URL.
    let rf = RemoteFile::open_with(
        &format!("{}?sig=secret", srv.https_url("/obs.bin")),
        opts.clone(),
    )
    .unwrap();
    assert_eq!(rf.read_ranges(&ranges).unwrap(), expected);
    assert_eq!(rf.multipart_fallbacks(), 0);
    assert_eq!(rf.last_failure(), None);
    {
        let evs = events.lock().unwrap();
        assert!(evs.iter().all(|e| match e {
            RemoteEvent::Response { url, .. }
            | RemoteEvent::Failure { url, .. }
            | RemoteEvent::MultipartFallback { url, .. } => !url.contains("secret"),
            _ => true,
        }));
        assert!(evs.iter().any(|e| matches!(
            e,
            RemoteEvent::Response {
                method: "GET",
                range_count: 10,
                requested_bytes: 1280,
                status: 206,
                ..
            }
        )));
    }

    // 2. Unsupported 200 on multi-range -> increments multipart_fallbacks() and fires MultipartFallback.
    *srv.state.multi_mode.lock().unwrap() = MultiMode::Unsupported200;
    events.lock().unwrap().clear();
    let rf_fb = RemoteFile::open_with(&srv.https_url("/obs.bin"), opts.clone()).unwrap();
    assert_eq!(rf_fb.read_ranges(&ranges).unwrap(), expected);
    assert_eq!(rf_fb.multipart_fallbacks(), 1);
    assert!(events.lock().unwrap().iter().any(|e| matches!(
        e,
        RemoteEvent::MultipartFallback {
            range_count: 10,
            requested_bytes: 1280,
            ..
        }
    )));

    // 3. Explicit max_ranges_per_request(1) does NOT count as a multipart fallback.
    let rf_single = RemoteFile::open_with(
        &srv.https_url("/obs.bin"),
        opts.clone().with_max_ranges_per_request(1),
    )
    .unwrap();
    assert_eq!(rf_single.read_ranges(&ranges).unwrap(), expected);
    assert_eq!(rf_single.multipart_fallbacks(), 0);

    // 4. Server returns 200 ignoring Range on partial read_at -> Error::Remote (not Error::Io!),
    //    last_failure() == Some(UnexpectedStatus(200)), cleared on next successful read!
    *srv.state.single_range_mode.lock().unwrap() = SingleRangeMode::IgnoreRange200;
    let mut small = [0u8; 32];
    let err200 = rf.read_at(100, &mut small).unwrap_err();
    assert!(
        matches!(err200, Error::Remote(_)),
        "expected Error::Remote, got {err200:?}"
    );
    assert_eq!(
        rf.last_failure(),
        Some(RemoteFailure::UnexpectedStatus(200))
    );

    *srv.state.single_range_mode.lock().unwrap() = SingleRangeMode::Normal;
    rf.read_at(100, &mut small).unwrap();
    assert_eq!(&small[..], &payload[100..132]);
    assert_eq!(
        rf.last_failure(),
        None,
        "successful read must clear last_failure"
    );

    // 5. Mandatory mTLS server without proxy -> Failure event with TlsCertificateRejected!
    let strict_srv = TestHttpsServer::start(true);
    strict_srv.put_file("/mtls.bin", payload);
    events.lock().unwrap().clear();
    let strict_err = RemoteFile::open_with(&strict_srv.https_url("/mtls.bin"), opts)
        .err()
        .unwrap();
    assert!(matches!(strict_err, Error::Remote(_)));
    assert!(
        events.lock().unwrap().iter().any(|e| matches!(
            e,
            RemoteEvent::Failure {
                kind: RemoteFailure::TlsCertificateRejected,
                retryable: false,
                ..
            }
        )),
        "expected TlsCertificateRejected event, got {:?}",
        events.lock().unwrap()
    );
}

#[test]
fn content_range_validation_mismatch_shrinkage_and_case_insensitive_bytes() {
    let srv = TestHttpsServer::start(false);
    let payload: Vec<u8> = (0..4096u32).map(|i| (i & 0xFF) as u8).collect();
    srv.put_file("/cr.bin", payload.clone());

    let opts = RemoteOptions::new()
        .without_proxy()
        .with_ca_dir(ca_dir_string())
        .with_retry_delays(vec![Duration::from_millis(5), Duration::from_millis(5)]);
    let rf = RemoteFile::open_with(&srv.https_url("/cr.bin"), opts).unwrap();

    // 1. Case-insensitive `Bytes` unit succeeds.
    *srv.state.single_range_mode.lock().unwrap() = SingleRangeMode::CaseInsensitiveBytes;
    let mut buf = [0u8; 64];
    rf.read_at(128, &mut buf).unwrap();
    assert_eq!(&buf[..], &payload[128..192]);

    // 2. Shifted Content-Range on 206 -> retried, fails with Error::Remote (never silently reads shifted bytes).
    *srv.state.single_range_mode.lock().unwrap() =
        SingleRangeMode::ShiftedContentRange { shift: 16 };
    let before = rf.requests();
    let err_shift = rf.read_at(128, &mut buf).unwrap_err();
    assert!(
        matches!(err_shift, Error::Remote(ref m) if m.contains("Content-Range mismatch")),
        "{err_shift:?}"
    );
    assert_eq!(
        rf.requests() - before,
        3,
        "mismatched Content-Range should retry across retry_delays"
    );
    assert_eq!(rf.last_failure(), Some(RemoteFailure::Transport));

    // 3. Shrunk total in Content-Range -> fails fast (no retry!) with Error::SourceChanged.
    *srv.state.single_range_mode.lock().unwrap() =
        SingleRangeMode::ShrunkContentRange { reported_total: 64 };
    let before_shrink = rf.requests();
    let err_shrink = rf.read_at(128, &mut buf).unwrap_err();
    assert!(
        matches!(err_shrink, Error::SourceChanged(_)),
        "expected SourceChanged, got {err_shrink:?}"
    );
    assert_eq!(
        rf.requests() - before_shrink,
        1,
        "SourceChanged must not retry"
    );
}

#[test]
fn chunked_keepalive_reuses_single_tls_socket_across_reads() {
    let srv = TestHttpsServer::start(false);
    srv.state.chunked.store(true, Ordering::SeqCst);
    let payload: Vec<u8> = (0..32_768u32)
        .map(|i| (i.wrapping_mul(13) & 0xFF) as u8)
        .collect();
    srv.put_file("/chunked.bin", payload.clone());
    *srv.state.propfind_xml.lock().unwrap() = Some("<ok/>".into());

    let client = RemoteClient::new(
        RemoteOptions::new()
            .without_proxy()
            .with_ca_dir(ca_dir_string())
            .with_max_concurrency(1)
            .with_retry_delays(vec![]),
    )
    .unwrap();
    let url = srv.https_url("/chunked.bin");
    let rf = client.open(&url).unwrap();

    // Multiple sequential single-range chunked 206 reads.
    for off in [0u64, 500, 4096, 16_000] {
        let mut buf = [0u8; 256];
        rf.read_at(off, &mut buf).unwrap();
        assert_eq!(&buf[..], &payload[off as usize..off as usize + 256]);
    }

    // Multiple sequential chunked multipart/byteranges reads.
    let ranges = vec![(10, 50), (2_000, 80), (10_000, 120)];
    let expected: Vec<Vec<u8>> = ranges
        .iter()
        .map(|&(o, l)| payload[o as usize..o as usize + l].to_vec())
        .collect();
    for _ in 0..3 {
        assert_eq!(rf.read_ranges(&ranges).unwrap(), expected);
    }

    // Chunked single-coalesced 206 read.
    *srv.state.multi_mode.lock().unwrap() = MultiMode::SingleCoalesced { pad_extra: 0 };
    assert_eq!(rf.read_ranges(&ranges).unwrap(), expected);

    // Chunked PROPFIND on the same client.
    let (_, st, txt) = client
        .request_text("PROPFIND", &url, &[("Depth", "0")], None)
        .unwrap();
    assert_eq!(st, 207);
    assert_eq!(txt, "<ok/>");

    assert_eq!(
        srv.state.connections.load(Ordering::SeqCst),
        1,
        "chunked keep-alive drain should reuse the single TLS socket across all requests"
    );
}

#[test]
fn truncated_multipart_without_closing_boundary_retries_without_disabling_multipart() {
    let srv = TestHttpsServer::start(false);
    let payload: Vec<u8> = (0..32_768u32)
        .map(|i| (i.wrapping_mul(7) & 0xFF) as u8)
        .collect();
    srv.put_file("/trunc.bin", payload.clone());
    // First multipart response omits `--boundary--` and closes cleanly (EOF with no IO error).
    srv.state
        .truncate_multipart_first_n
        .store(1, Ordering::SeqCst);

    let events: Arc<Mutex<Vec<RemoteEvent>>> = Arc::new(Mutex::new(Vec::new()));
    let hook = Arc::clone(&events);
    let opts = RemoteOptions::new()
        .without_proxy()
        .with_ca_dir(ca_dir_string())
        .with_retry_delays(vec![Duration::from_millis(5)])
        .with_observer(Arc::new(move |ev| hook.lock().unwrap().push(ev.clone())));
    let rf = RemoteFile::open_with(&srv.https_url("/trunc.bin"), opts).unwrap();

    let ranges = vec![(100, 64), (5_000, 64), (12_000, 64)];
    let expected: Vec<Vec<u8>> = ranges
        .iter()
        .map(|&(o, l)| payload[o as usize..o as usize + l].to_vec())
        .collect();

    assert_eq!(rf.read_ranges(&ranges).unwrap(), expected);
    assert_eq!(
        rf.multipart_fallbacks(),
        0,
        "truncated multipart should retry, not disable multipart"
    );
    assert_eq!(rf.last_failure(), None);
    assert!(events.lock().unwrap().iter().any(|e| matches!(
        e,
        RemoteEvent::Failure { kind: RemoteFailure::Transport, retryable: true, message, .. }
        if message.contains("closing boundary")
    )));

    // Subsequent multi-range read MUST still use a single multipart request!
    let reqs_before = rf.requests();
    assert_eq!(rf.read_ranges(&ranges).unwrap(), expected);
    assert_eq!(rf.requests() - reqs_before, 1);
}

#[test]
fn disallowed_redirect_schemes_and_unfollowed_304_fail_fast() {
    let srv = TestHttpsServer::start(false);
    let events: Arc<Mutex<Vec<RemoteEvent>>> = Arc::new(Mutex::new(Vec::new()));
    let hook = Arc::clone(&events);
    let opts = RemoteOptions::new()
        .without_proxy()
        .with_ca_dir(ca_dir_string())
        .with_retry_delays(vec![Duration::from_secs(5)])
        .with_observer(Arc::new(move |ev| hook.lock().unwrap().push(ev.clone())));
    let client = RemoteClient::new(opts).unwrap();

    for bad_loc in ["file:///etc/passwd", "ftp://example.invalid/data.root"] {
        *srv.state.redirect_raw.lock().unwrap() = Some((307, bad_loc.into()));
        events.lock().unwrap().clear();
        let t0 = Instant::now();
        let err = client.head(&srv.https_url("/bad.root")).unwrap_err();
        assert!(
            t0.elapsed() < Duration::from_secs(2),
            "disallowed scheme {bad_loc} must fail fast"
        );
        assert!(err.to_string().contains("disallowed URI scheme"), "{err}");
        assert!(events.lock().unwrap().iter().any(|e| matches!(
            e,
            RemoteEvent::Failure {
                kind: RemoteFailure::Transport,
                retryable: false,
                ..
            }
        )));
    }

    // 304 Not Modified with Location must NOT be followed as a redirect and must fail fast.
    *srv.state.redirect_raw.lock().unwrap() = Some((304, srv.https_url("/other.root")));
    events.lock().unwrap().clear();
    let t0 = Instant::now();
    let err_304 = client.head(&srv.https_url("/notmod.root")).unwrap_err();
    assert!(t0.elapsed() < Duration::from_secs(2), "304 must fail fast");
    assert!(err_304.to_string().contains("304"), "{err_304}");
    assert!(events.lock().unwrap().iter().any(|e| matches!(
        e,
        RemoteEvent::Failure {
            kind: RemoteFailure::UnexpectedStatus(304),
            retryable: false,
            ..
        }
    )));
}

#[test]
fn step_down_separates_too_wide_from_too_many_and_steps_down_rest_64_to_16() {
    let srv = TestHttpsServer::start(false);
    let payload: Vec<u8> = (0..600_000u32)
        .map(|i| (i.wrapping_mul(29) & 0xFF) as u8)
        .collect();
    srv.put_file("/step.bin", payload.clone());

    // Subtest A: batch 0 returns TooWide, batch 1 returns TooMany (>16) -> TooWide does NOT abort step-down!
    let events_a: Arc<Mutex<Vec<RemoteEvent>>> = Arc::new(Mutex::new(Vec::new()));
    let hook_a = Arc::clone(&events_a);
    *srv.state.multi_mode.lock().unwrap() = MultiMode::TooWidePlusTooMany {
        split_offset: 200_000,
        max_spans_high: 16,
    };
    let ranges_a: Vec<(u64, usize)> = (0..20)
        .map(|i| (i * 5_000, 100))
        .chain((0..20).map(|i| (250_000 + i * 5_000, 100)))
        .collect();
    let expected_a: Vec<Vec<u8>> = ranges_a
        .iter()
        .map(|&(o, l)| payload[o as usize..o as usize + l].to_vec())
        .collect();
    let rf_a = RemoteFile::open_with(
        &srv.https_url("/step.bin"),
        RemoteOptions::new()
            .without_proxy()
            .with_ca_dir(ca_dir_string())
            .with_max_ranges_per_request(20)
            .with_retry_delays(vec![])
            .with_observer(Arc::new(move |ev| hook_a.lock().unwrap().push(ev.clone()))),
    )
    .unwrap();
    assert_eq!(rf_a.read_ranges(&ranges_a).unwrap(), expected_a);
    {
        let evs = events_a.lock().unwrap();
        // Batch 1 stepped down to 16 ranges and succeeded via multipart!
        assert!(
            evs.iter().any(|e| matches!(
                e,
                RemoteEvent::Response {
                    method: "GET",
                    range_count: 16,
                    status: 206,
                    ..
                }
            )),
            "expected batch 1 to step down to 16 despite batch 0 TooWide"
        );
        // Only batch 0's 20 ranges fell back to single-range!
        assert!(
            evs.iter().any(|e| matches!(
                e,
                RemoteEvent::MultipartFallback {
                    range_count: 20,
                    ..
                }
            )),
            "expected only the 20 TooWide ranges to fall back"
        );
    }

    // Subtest B: 128 -> TooMany; step 64 probe (low offsets) -> Done; rest 64 (high offsets) -> TooMany;
    // steps down further 64 -> 16 and completes ALL 128 ranges with ZERO single-range fallbacks!
    let events_b: Arc<Mutex<Vec<RemoteEvent>>> = Arc::new(Mutex::new(Vec::new()));
    let hook_b = Arc::clone(&events_b);
    *srv.state.multi_mode.lock().unwrap() = MultiMode::RestStepDown {
        high_offset: 300_000,
        max_spans_low: 64,
        max_spans_high: 16,
    };
    let ranges_b: Vec<(u64, usize)> = (0..64)
        .map(|i| (i * 4_000, 64))
        .chain((0..64).map(|i| (300_000 + i * 4_000, 64)))
        .collect();
    let expected_b: Vec<Vec<u8>> = ranges_b
        .iter()
        .map(|&(o, l)| payload[o as usize..o as usize + l].to_vec())
        .collect();
    let rf_b = RemoteFile::open_with(
        &srv.https_url("/step.bin"),
        RemoteOptions::new()
            .without_proxy()
            .with_ca_dir(ca_dir_string())
            .with_max_ranges_per_request(128)
            .with_retry_delays(vec![])
            .with_observer(Arc::new(move |ev| hook_b.lock().unwrap().push(ev.clone()))),
    )
    .unwrap();
    assert_eq!(rf_b.read_ranges(&ranges_b).unwrap(), expected_b);
    assert_eq!(
        rf_b.multipart_fallbacks(),
        0,
        "64 -> 16 rest step-down should avoid single-range fallback"
    );
    {
        let evs = events_b.lock().unwrap();
        assert!(evs.iter().any(|e| matches!(
            e,
            RemoteEvent::Response {
                method: "GET",
                range_count: 64,
                status: 206,
                ..
            }
        )));
        assert!(evs.iter().any(|e| matches!(
            e,
            RemoteEvent::Response {
                method: "GET",
                range_count: 16,
                status: 206,
                ..
            }
        )));
    }
}

#[test]
fn cached_disk_server_does_not_double_400_or_200_and_resets_when_fallback_fails() {
    let door = TestHttpsServer::start(false);
    let disk = TestHttpsServer::start(false);
    let payload: Vec<u8> = (0..32_000u32).map(|i| (i & 0xFF) as u8).collect();
    disk.put_file("/redir.bin", payload.clone());
    *door.state.redirect_to.lock().unwrap() =
        Some(format!("https://127.0.0.1:{}", disk.addr.port()));

    let opts = RemoteOptions::new()
        .without_proxy()
        .with_ca_dir(ca_dir_string())
        .with_retry_delays(vec![]);
    let rf = RemoteFile::open_with(&door.https_url("/redir.bin"), opts).unwrap();
    let door_reqs_after_open = door.state.requests.load(Ordering::SeqCst);

    // 1. Cached disk returns 400 on > 4 spans -> must NOT bounce back to door!
    *disk.state.multi_mode.lock().unwrap() = MultiMode::Multipart {
        max_spans: Some(4),
        reverse_parts: false,
    };
    let ranges: Vec<(u64, usize)> = (0..6).map(|i| (i * 2_000, 64)).collect();
    let expected: Vec<Vec<u8>> = ranges
        .iter()
        .map(|&(o, l)| payload[o as usize..o as usize + l].to_vec())
        .collect();
    assert_eq!(rf.read_ranges(&ranges).unwrap(), expected);
    assert_eq!(
        door.state.requests.load(Ordering::SeqCst),
        door_reqs_after_open,
        "400 on cached disk URL must not double-request door_url"
    );

    // 2. Cached disk returns 200 ignoring Range -> must NOT bounce back to door!
    *disk.state.single_range_mode.lock().unwrap() = SingleRangeMode::IgnoreRange200;
    let mut small = [0u8; 32];
    assert!(rf.read_at(100, &mut small).is_err());
    assert_eq!(
        door.state.requests.load(Ordering::SeqCst),
        door_reqs_after_open,
        "200 on cached disk URL must not double-request door_url"
    );

    // 3. Cached disk fails (503) and door fallback also fails (503) -> cached_url resets to door_url!
    *disk.state.single_range_mode.lock().unwrap() = SingleRangeMode::Normal;
    disk.state.fail_status.store(503, Ordering::SeqCst);
    disk.state.fail_first_n.store(10, Ordering::SeqCst);
    door.state.fail_status.store(503, Ordering::SeqCst);
    door.state.fail_first_n.store(1, Ordering::SeqCst);
    // Disable redirect on door temporarily isn't needed: door returns 503 BEFORE redirect!
    // Wait: in handle_tls_conn, redirect_to runs BEFORE fail_first_n! Let's clear redirect_to so door fails 503.
    *door.state.redirect_to.lock().unwrap() = None;
    let disk_reqs_before_fail = disk.state.requests.load(Ordering::SeqCst);
    assert!(rf.read_at(100, &mut small).is_err());
    assert_eq!(
        disk.state.requests.load(Ordering::SeqCst),
        disk_reqs_before_fail + 1
    );
    // Now put the file directly on door and read again -> since cached_url reset to door_url, disk is NOT hit!
    door.put_file("/redir.bin", payload.clone());
    rf.read_at(100, &mut small).unwrap();
    assert_eq!(&small[..], &payload[100..132]);
    assert_eq!(
        disk.state.requests.load(Ordering::SeqCst),
        disk_reqs_before_fail + 1,
        "after fallback failure, cached_url must reset to door_url instead of retrying dead disk first"
    );
}

#[test]
fn c2_e1_hostile_redirect_locations_rejected_fast() {
    let door = TestHttpsServer::start(false);
    let attacker = TestHttpsServer::start(false);
    attacker.put_file("/pwn.root", vec![0xAA; 1024]);

    let events: Arc<Mutex<Vec<RemoteEvent>>> = Arc::new(Mutex::new(Vec::new()));
    let hook = Arc::clone(&events);
    let client = RemoteClient::new(
        RemoteOptions::new()
            .without_proxy()
            .with_ca_dir(ca_dir_string())
            .with_retry_delays(vec![Duration::from_secs(5)])
            .with_observer(Arc::new(move |ev| hook.lock().unwrap().push(ev.clone()))),
    )
    .unwrap();

    let ap = attacker.addr.port();
    let dp = door.addr.port();
    let hostile_locations = [
        format!("https://127.0.0.1:{ap}\\@localhost:{dp}/pwn.root"),
        format!("/\\127.0.0.1:{ap}/pwn.root"),
        format!("\\\\127.0.0.1:{ap}/pwn.root"),
        format!("https://user:secret@127.0.0.1:{ap}/pwn.root"),
        format!("https://@127.0.0.1:{ap}/pwn.root"),
        "https://127.0.0.1:0/pwn.root".into(),
        format!("https://127.0.0.1:{ap}/bad space.root"),
        format!("https://127.0.0.1:{ap}/bad\ttab.root"),
    ];

    for loc in hostile_locations {
        *door.state.redirect_raw.lock().unwrap() = Some((307, loc.clone()));
        events.lock().unwrap().clear();
        let t0 = Instant::now();
        let err = client.head(&door.https_url("/e1.root")).unwrap_err();
        assert!(
            t0.elapsed() < Duration::from_secs(2),
            "hostile Location {loc:?} must fail fast without retrying"
        );
        assert!(matches!(err, Error::Remote(_)), "{err:?}");
        assert!(
            !err.to_string().contains("secret"),
            "userinfo leaked in error: {err}"
        );
        assert!(events.lock().unwrap().iter().any(|e| matches!(
            e,
            RemoteEvent::Failure {
                kind: RemoteFailure::Transport,
                retryable: false,
                ..
            }
        )));
    }
    assert_eq!(
        attacker.state.requests.load(Ordering::SeqCst),
        0,
        "client must never connect to attacker host on rejected Location"
    );
}

#[test]
fn c2_e9_monotonic_redirect_trust_bounce_never_reacquires_creds() {
    let dir = temp_test_dir("e9_bounce");
    let valid_proxy = mint_rfc3820_proxy(&dir, "valid.pem", -60, 3600);

    let door = TestHttpsServer::start(false);
    let evil = TestHttpsServer::start(false);
    let payload: Vec<u8> = (0..4096u32).map(|i| (i & 0xFF) as u8).collect();
    door.put_file("/target.root", payload.clone());

    // door (/entry.root) -> evil (/bounce) -> door (/target.root)
    door.state.path_redirects.lock().unwrap().insert(
        "/entry.root".into(),
        (
            307,
            format!("https://127.0.0.1:{}/bounce", evil.addr.port()),
        ),
    );
    evil.state
        .path_redirects
        .lock()
        .unwrap()
        .insert("/bounce".into(), (307, door.https_url("/target.root")));

    let opts = RemoteOptions::new()
        .with_proxy(valid_proxy.to_string_lossy().into_owned())
        .with_ca_dir(ca_dir_string())
        .with_header("Authorization", "Bearer door-secret")
        .with_header("X-Auth-Token", "x-auth-secret")
        .with_retry_delays(vec![]);

    let rf = RemoteFile::open_with(&door.https_url("/entry.root"), opts).unwrap();
    // Follow-up range read uses the cached target (`door/target.root`) and must STILL not send creds!
    let mut buf = [0u8; 128];
    rf.read_at(64, &mut buf).unwrap();
    assert_eq!(&buf[..], &payload[64..192]);

    let door_reqs = door.state.recorded_requests.lock().unwrap().clone();
    let entry_reqs: Vec<_> = door_reqs
        .iter()
        .filter(|r| r.path == "/entry.root")
        .collect();
    let target_reqs: Vec<_> = door_reqs
        .iter()
        .filter(|r| r.path == "/target.root")
        .collect();
    assert!(!entry_reqs.is_empty());
    assert!(
        entry_reqs[0].has_client_cert
            && entry_reqs[0].headers.contains_key("authorization")
            && entry_reqs[0].headers.contains_key("x-auth-token"),
        "initial trusted hop should receive proxy cert and custom headers"
    );
    assert!(
        target_reqs.len() >= 2,
        "expected HEAD + GET against bounced target, got {}",
        target_reqs.len()
    );
    for req in target_reqs {
        assert!(
            !req.has_client_cert,
            "monotonic trust broken: bounced {req:?} re-acquired proxy client cert!"
        );
        assert!(
            !req.headers.contains_key("authorization"),
            "monotonic trust broken: bounced {req:?} re-acquired Authorization!"
        );
        assert!(
            !req.headers.contains_key("x-auth-token"),
            "monotonic trust broken: bounced {req:?} re-acquired X-Auth-Token!"
        );
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn c2_cached_url_bounce_never_reacquires_creds() {
    let dir = temp_test_dir("cached_bounce");
    let valid_proxy = mint_rfc3820_proxy(&dir, "valid.pem", -60, 3600);

    let door = TestHttpsServer::start(false);
    let evil = TestHttpsServer::start(false);
    let payload: Vec<u8> = (0..4096u32).map(|i| ((i * 3) & 0xFF) as u8).collect();
    evil.put_file("/cached.root", payload.clone());
    door.put_file("/secret.root", payload.clone());

    // HEAD /cached.root on door redirects to evil (/cached.root), which answers 200 OK so RemoteFile
    // caches evil as its target. Then on GET /cached.root, evil redirects back to door (/secret.root)!
    door.state.path_redirects.lock().unwrap().insert(
        "/cached.root".into(),
        (
            307,
            format!("https://127.0.0.1:{}/cached.root", evil.addr.port()),
        ),
    );
    evil.state
        .get_redirects
        .lock()
        .unwrap()
        .insert("/cached.root".into(), (307, door.https_url("/secret.root")));

    let opts = RemoteOptions::new()
        .with_proxy(valid_proxy.to_string_lossy().into_owned())
        .with_ca_dir(ca_dir_string())
        .with_header("Authorization", "Bearer cached-secret")
        .with_header("X-Auth-Token", "cached-x-auth")
        .with_retry_delays(vec![]);

    let rf = RemoteFile::open_with(&door.https_url("/cached.root"), opts).unwrap();
    let mut buf = [0u8; 64];
    rf.read_at(0, &mut buf).unwrap();
    assert_eq!(&buf[..], &payload[..64]);

    let door_reqs = door.state.recorded_requests.lock().unwrap().clone();
    let secret_reqs: Vec<_> = door_reqs
        .iter()
        .filter(|r| r.path == "/secret.root")
        .collect();
    assert_eq!(secret_reqs.len(), 1);
    assert!(
        !secret_reqs[0].has_client_cert,
        "cached untrusted URL bounce re-acquired client proxy cert!"
    );
    assert!(
        !secret_reqs[0].headers.contains_key("authorization"),
        "cached untrusted URL bounce re-acquired Authorization!"
    );
    assert!(
        !secret_reqs[0].headers.contains_key("x-auth-token"),
        "cached untrusted URL bounce re-acquired X-Auth-Token!"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn c2_http_upgrade_latches_require_https_and_blocks_downgrade() {
    // Plain HTTP listener 2 (downgrade target — refuses TLS / speaks plain HTTP).
    let plain2 = TcpListener::bind("127.0.0.1:0").unwrap();
    let plain2_port = plain2.local_addr().unwrap().port();
    std::thread::spawn(move || {
        for mut stream in plain2.incoming().flatten() {
            let _ = stream.read(&mut [0u8; 512]);
            let _ = stream.write_all(
                b"HTTP/1.1 400 Bad Request\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
            );
        }
    });

    // HTTPS middle hop that attempts to downgrade back to http://plain2.
    let https_mid = TestHttpsServer::start(false);
    *https_mid.state.redirect_to.lock().unwrap() = Some(format!("http://127.0.0.1:{plain2_port}"));

    // Plain HTTP listener 1 that upgrades to https_mid.
    let plain1 = TcpListener::bind("127.0.0.1:0").unwrap();
    let plain1_port = plain1.local_addr().unwrap().port();
    let mid_url = https_mid.https_url("/mid.root");
    std::thread::spawn(move || {
        for mut stream in plain1.incoming().flatten() {
            let _ = stream.read(&mut [0u8; 512]);
            let resp = format!(
                "HTTP/1.1 307 Temporary Redirect\r\nLocation: {mid_url}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
            );
            let _ = stream.write_all(resp.as_bytes());
        }
    });

    let t0 = Instant::now();
    let opts = RemoteOptions::new()
        .without_proxy()
        .with_ca_dir(ca_dir_string())
        .with_retry_delays(vec![Duration::from_secs(5)]);
    let err = RemoteFile::open_with(&format!("http://127.0.0.1:{plain1_port}/start.root"), opts)
        .err()
        .expect("http -> https -> http downgrade must fail");
    assert!(t0.elapsed() < Duration::from_secs(2), "must fail fast");
    assert!(err.to_string().contains("plain HTTP"), "{err}");
}

#[test]
fn r6_invalid_headers_fail_instantly_without_leaking_secret_values() {
    let srv = TestHttpsServer::start(false);
    srv.put_file("/a.root", vec![1u8; 64]);

    // 1. Invalid header in RemoteOptions fails immediately in RemoteClient::new without echoing secret.
    let t0 = Instant::now();
    let err = RemoteClient::new(
        RemoteOptions::new()
            .without_proxy()
            .with_ca_dir(ca_dir_string())
            .with_header("Authorization", "Bearer SECRET_TOKEN_12345\r\nX-Evil: 1")
            .with_retry_delays(vec![Duration::from_secs(5)]),
    )
    .err()
    .expect("CRLF in header value must fail");
    assert!(t0.elapsed() < Duration::from_secs(1));
    let msg = err.to_string();
    assert!(msg.contains("Authorization"), "{msg}");
    assert!(!msg.contains("SECRET_TOKEN_12345"), "secret leaked: {msg}");
    assert!(!msg.contains("X-Evil"), "injected header leaked: {msg}");

    // 2. Invalid header name fails immediately without echoing value.
    let err_name = RemoteClient::new(
        RemoteOptions::new()
            .without_proxy()
            .with_header("Bad Header Name", "SECRET_VAL_999"),
    )
    .err()
    .expect("invalid header name must fail");
    assert!(
        !err_name.to_string().contains("SECRET_VAL_999"),
        "{err_name}"
    );

    // 3. Invalid per-call header in request_text fails immediately before hitting server.
    let client = RemoteClient::new(
        RemoteOptions::new()
            .without_proxy()
            .with_ca_dir(ca_dir_string())
            .with_retry_delays(vec![Duration::from_secs(5)]),
    )
    .unwrap();
    let t1 = Instant::now();
    let err_rt = client
        .request_text(
            "GET",
            &srv.https_url("/a.root"),
            &[("X-Api-Key", "API_SECRET_XYZ\0")],
            None,
        )
        .unwrap_err();
    assert!(t1.elapsed() < Duration::from_secs(1));
    let rt_msg = err_rt.to_string();
    assert!(rt_msg.contains("X-Api-Key"), "{rt_msg}");
    assert!(
        !rt_msg.contains("API_SECRET_XYZ"),
        "secret leaked: {rt_msg}"
    );
    assert_eq!(
        srv.state.requests.load(Ordering::SeqCst),
        0,
        "invalid header must not hit server"
    );
}

#[test]
fn r7_file_mutation_etag_if_match_412_last_modified_and_content_range_checks() {
    let payload: Vec<u8> = (0..4096u32).map(|i| (i & 0xFF) as u8).collect();
    let base_opts = RemoteOptions::new()
        .without_proxy()
        .with_ca_dir(ca_dir_string())
        .with_retry_delays(vec![Duration::from_secs(5)]);

    // 1. Strong ETag -> sends If-Match -> 412 -> Error::SourceChanged (no retry, no door fallback!).
    let door = TestHttpsServer::start(false);
    let disk = TestHttpsServer::start(false);
    disk.put_file("/mut.bin", payload.clone());
    *disk.state.etag.lock().unwrap() = Some("\"v1\"".into());
    disk.state
        .enforce_preconditions
        .store(true, Ordering::SeqCst);
    *door.state.redirect_to.lock().unwrap() =
        Some(format!("https://127.0.0.1:{}", disk.addr.port()));

    let rf = RemoteFile::open_with(&door.https_url("/mut.bin"), base_opts.clone()).unwrap();
    assert_eq!(rf.etag(), Some("\"v1\""));
    let door_reqs_after_open = door.state.requests.load(Ordering::SeqCst);

    let mut buf = [0u8; 64];
    rf.read_at(0, &mut buf).unwrap();
    assert_eq!(&buf[..], &payload[..64]);
    assert_eq!(
        disk.state
            .recorded_requests
            .lock()
            .unwrap()
            .last()
            .unwrap()
            .headers
            .get("if-match")
            .map(String::as_str),
        Some("\"v1\"")
    );

    // Mutate file ETag on disk -> 412 must return Error::SourceChanged immediately without door bounce!
    *disk.state.etag.lock().unwrap() = Some("\"v2\"".into());
    let t0 = Instant::now();
    let reqs_before = rf.requests();
    let err412 = rf.read_at(64, &mut buf).unwrap_err();
    assert!(t0.elapsed() < Duration::from_secs(2), "412 must not retry");
    assert!(matches!(err412, Error::SourceChanged(_)), "{err412:?}");
    assert_eq!(
        rf.requests() - reqs_before,
        1,
        "412 must not retry or fall back to door"
    );
    assert_eq!(
        door.state.requests.load(Ordering::SeqCst),
        door_reqs_after_open,
        "412 must not fall back to door"
    );

    // Multi-range GET also fails fast with SourceChanged on 412.
    let err412_multi = rf.read_ranges(&[(0, 32), (100, 32)]).unwrap_err();
    assert!(
        matches!(err412_multi, Error::SourceChanged(_)),
        "{err412_multi:?}"
    );

    // 2. Weak ETag `W/"v1"` -> must NOT send If-Match; passive ETag change -> SourceChanged.
    let weak_srv = TestHttpsServer::start(false);
    weak_srv.put_file("/weak.bin", payload.clone());
    *weak_srv.state.etag.lock().unwrap() = Some("W/\"v1\"".into());
    weak_srv
        .state
        .enforce_preconditions
        .store(true, Ordering::SeqCst);
    let rf_weak =
        RemoteFile::open_with(&weak_srv.https_url("/weak.bin"), base_opts.clone()).unwrap();
    assert_eq!(rf_weak.etag(), Some("W/\"v1\""));
    rf_weak.read_at(0, &mut buf).unwrap();
    assert!(
        !weak_srv
            .state
            .recorded_requests
            .lock()
            .unwrap()
            .last()
            .unwrap()
            .headers
            .contains_key("if-match"),
        "RFC 9110 forbids sending weak ETag in If-Match"
    );
    *weak_srv.state.etag.lock().unwrap() = Some("W/\"v2\"".into());
    let err_weak = rf_weak.read_at(0, &mut buf).unwrap_err();
    assert!(matches!(err_weak, Error::SourceChanged(_)), "{err_weak:?}");

    // 3. Last-Modified only -> sends If-Unmodified-Since -> 412 -> SourceChanged.
    let lm_srv = TestHttpsServer::start(false);
    lm_srv.put_file("/lm.bin", payload.clone());
    *lm_srv.state.last_modified.lock().unwrap() = Some("Wed, 21 Oct 2025 07:28:00 GMT".into());
    lm_srv
        .state
        .enforce_preconditions
        .store(true, Ordering::SeqCst);
    let rf_lm = RemoteFile::open_with(&lm_srv.https_url("/lm.bin"), base_opts.clone()).unwrap();
    assert_eq!(rf_lm.last_modified(), Some("Wed, 21 Oct 2025 07:28:00 GMT"));
    rf_lm.read_at(0, &mut buf).unwrap();
    assert_eq!(
        lm_srv
            .state
            .recorded_requests
            .lock()
            .unwrap()
            .last()
            .unwrap()
            .headers
            .get("if-unmodified-since")
            .map(String::as_str),
        Some("Wed, 21 Oct 2025 07:28:00 GMT")
    );
    *lm_srv.state.last_modified.lock().unwrap() = Some("Thu, 22 Oct 2025 07:28:00 GMT".into());
    let err_lm = rf_lm.read_at(0, &mut buf).unwrap_err();
    assert!(matches!(err_lm, Error::SourceChanged(_)), "{err_lm:?}");

    // 4. Content-Range missing / total mismatch (single, multipart, coalesced), 200 length mismatch, 416 changed total.
    let cr_srv = TestHttpsServer::start(false);
    cr_srv.put_file("/cr.bin", payload.clone());
    let rf_cr = RemoteFile::open_with(&cr_srv.https_url("/cr.bin"), base_opts).unwrap();

    // Missing Content-Range on single-range 206 -> fails fast!
    *cr_srv.state.single_range_mode.lock().unwrap() = SingleRangeMode::MissingContentRange;
    let err_missing = rf_cr.read_at(0, &mut buf).unwrap_err();
    assert!(
        matches!(err_missing, Error::Remote(ref m) if m.contains("missing Content-Range")),
        "{err_missing:?}"
    );

    // Single-range 206 total changed (grew to 8192 while requested bytes 0..64 match!) -> SourceChanged!
    *cr_srv.state.single_range_mode.lock().unwrap() = SingleRangeMode::ChangedTotal {
        reported_total: 8192,
    };
    let err_single_total = rf_cr.read_at(0, &mut buf).unwrap_err();
    assert!(
        matches!(err_single_total, Error::SourceChanged(_)),
        "{err_single_total:?}"
    );

    // Full-file 200 with mismatched Content-Length -> SourceChanged!
    *cr_srv.state.single_range_mode.lock().unwrap() =
        SingleRangeMode::FullFile200WrongLength { reported_len: 8192 };
    let mut whole = vec![0u8; payload.len()];
    let err_200_len = rf_cr.read_at(0, &mut whole).unwrap_err();
    assert!(
        matches!(err_200_len, Error::SourceChanged(_)),
        "{err_200_len:?}"
    );

    // Single-range 416 with changed total -> SourceChanged!
    *cr_srv.state.single_range_mode.lock().unwrap() = SingleRangeMode::Status416ChangedTotal {
        reported_total: 512,
    };
    let err_416_single = rf_cr.read_at(0, &mut buf).unwrap_err();
    assert!(
        matches!(err_416_single, Error::SourceChanged(_)),
        "{err_416_single:?}"
    );

    // Multipart 206 with mismatched total in parts -> SourceChanged!
    *cr_srv.state.single_range_mode.lock().unwrap() = SingleRangeMode::Normal;
    *cr_srv.state.multi_mode.lock().unwrap() = MultiMode::MultipartWithTotal {
        reported_total: 8192,
    };
    let err_mp_total = rf_cr.read_ranges(&[(0, 32), (200, 32)]).unwrap_err();
    assert!(
        matches!(err_mp_total, Error::SourceChanged(_)),
        "{err_mp_total:?}"
    );

    // Single-coalesced 206 with mismatched total -> SourceChanged!
    *cr_srv.state.multi_mode.lock().unwrap() = MultiMode::SingleCoalescedWithTotal {
        reported_total: 8192,
    };
    let err_coal_total = rf_cr.read_ranges(&[(0, 32), (100, 32)]).unwrap_err();
    assert!(
        matches!(err_coal_total, Error::SourceChanged(_)),
        "{err_coal_total:?}"
    );

    // Multi-range 206 missing Content-Range -> Error::Remote!
    *cr_srv.state.multi_mode.lock().unwrap() = MultiMode::MissingContentRange206;
    let err_mp_missing = rf_cr.read_ranges(&[(0, 32), (100, 32)]).unwrap_err();
    assert!(
        matches!(err_mp_missing, Error::Remote(ref m) if m.contains("missing Content-Range")),
        "{err_mp_missing:?}"
    );

    // Multi-range 416 with changed total -> SourceChanged (NOT TooMany)!
    *cr_srv.state.multi_mode.lock().unwrap() = MultiMode::Status416ChangedTotal {
        reported_total: 512,
    };
    let err_416_multi = rf_cr.read_ranges(&[(0, 32), (100, 32)]).unwrap_err();
    assert!(
        matches!(err_416_multi, Error::SourceChanged(_)),
        "{err_416_multi:?}"
    );
}

#[test]
fn r8_custom_headers_scoped_to_initial_origin_and_303_drops_content_type() {
    let dir = temp_test_dir("r8_scope");
    let valid_proxy = mint_rfc3820_proxy(&dir, "valid.pem", -60, 3600);

    let door = TestHttpsServer::start(false);
    let disk = TestHttpsServer::start(false);
    let payload = vec![0x5Au8; 1024];
    disk.put_file("/item.bin", payload.clone());
    door.put_file("/after303.txt", b"ok-after-303".to_vec());

    // 1. All custom headers (`X-Auth-Token`, `X-API-Key`, `TransferHeaderAuthorization`, `Authorization`)
    //    AND non-WLCG explicit proxy cert are stripped on redirect to a different origin (even same host, different port!).
    *door.state.redirect_to.lock().unwrap() =
        Some(format!("https://localhost:{}", disk.addr.port()));

    let opts = RemoteOptions::new()
        .with_proxy(valid_proxy.to_string_lossy().into_owned())
        .with_ca_dir(ca_dir_string())
        .with_header("Authorization", "Bearer tok1")
        .with_header("X-Auth-Token", "tok2")
        .with_header("X-API-Key", "tok3")
        .with_header("TransferHeaderAuthorization", "tok4")
        .with_retry_delays(vec![]);
    let rf = RemoteFile::open_with(&door.https_url("/item.bin"), opts.clone()).unwrap();
    let mut buf = [0u8; 32];
    rf.read_at(0, &mut buf).unwrap();
    assert_eq!(&buf[..], &payload[..32]);

    // Door saw all 4 headers + proxy cert; disk (different port!) received NONE of them.
    let door_first = door.state.recorded_requests.lock().unwrap()[0].clone();
    assert!(door_first.has_client_cert);
    for h in [
        "authorization",
        "x-auth-token",
        "x-api-key",
        "transferheaderauthorization",
    ] {
        assert!(door_first.headers.contains_key(h), "door missing {h}");
    }
    for req in disk.state.recorded_requests.lock().unwrap().iter() {
        assert!(
            !req.has_client_cert,
            "non-WLCG explicit proxy leaked to different port on localhost!"
        );
        for h in [
            "authorization",
            "x-auth-token",
            "x-api-key",
            "transferheaderauthorization",
        ] {
            assert!(
                !req.headers.contains_key(h),
                "sensitive custom header {h} leaked across origin redirect!"
            );
        }
    }

    // 2. Explicit `with_header_origins` allows forwarding custom headers to that opted-in origin.
    disk.state.recorded_requests.lock().unwrap().clear();
    let opt_in = opts.with_header_origins(vec![format!("https://localhost:{}", disk.addr.port())]);
    let rf_opt = RemoteFile::open_with(&door.https_url("/item.bin"), opt_in).unwrap();
    rf_opt.read_at(0, &mut buf).unwrap();
    assert_eq!(
        disk.state.recorded_requests.lock().unwrap()[0]
            .headers
            .get("x-auth-token")
            .map(String::as_str),
        Some("tok2")
    );

    // 3. `303 See Other` switches POST -> GET and drops Content-Type and body (even on same origin!).
    *door.state.redirect_to.lock().unwrap() = None;
    door.state.recorded_requests.lock().unwrap().clear();
    door.state
        .path_redirects
        .lock()
        .unwrap()
        .insert("/submit".into(), (303, "/after303.txt".into()));
    let client = RemoteClient::new(
        RemoteOptions::new()
            .without_proxy()
            .with_ca_dir(ca_dir_string())
            .with_header("Content-Type", "application/json")
            .with_retry_delays(vec![]),
    )
    .unwrap();
    let (_, status, body) = client
        .request_text(
            "POST",
            &door.https_url("/submit"),
            &[
                ("Content-Type", "application/json"),
                ("X-Auth-Token", "same-origin-tok"),
            ],
            Some("{\"k\":1}"),
        )
        .unwrap();
    assert_eq!(status, 200);
    assert_eq!(body, "ok-after-303");
    let after303 = door
        .state
        .recorded_requests
        .lock()
        .unwrap()
        .iter()
        .find(|r| r.path == "/after303.txt")
        .cloned()
        .expect("follow-up GET after 303");
    assert_eq!(after303.method, "GET");
    assert!(after303.body.is_none());
    assert!(
        !after303.headers.contains_key("content-type"),
        "303 switch to GET must drop Content-Type"
    );
    assert_eq!(
        after303.headers.get("x-auth-token").map(String::as_str),
        Some("same-origin-tok")
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn r15_head_501_400_403_fallback_per_hop_403_retry_after_deadline_door_fallback_and_proxy_reload() {
    let dir = temp_test_dir("r15_resilience");
    let valid_proxy = mint_rfc3820_proxy(&dir, "valid.pem", -60, 3600);
    let payload: Vec<u8> = (0..4096u32).map(|i| ((i * 11) & 0xFF) as u8).collect();

    // 1. HEAD returning 501, 403 (S3/GCS presigned GET), or 400 falls back IMMEDIATELY to GET Range: 0-0!
    for head_code in [501usize, 403, 400] {
        let srv = TestHttpsServer::start(false);
        srv.put_file("/presigned.bin", payload.clone());
        srv.state
            .reject_head_status
            .store(head_code, Ordering::SeqCst);
        let t0 = Instant::now();
        let rf = RemoteFile::open_with(
            &srv.https_url("/presigned.bin"),
            RemoteOptions::new()
                .without_proxy()
                .with_ca_dir(ca_dir_string())
                .with_retry_delays(vec![Duration::from_secs(5)]),
        )
        .unwrap();
        assert!(
            t0.elapsed() < Duration::from_secs(2),
            "HEAD {head_code} must fall back immediately without retrying"
        );
        assert_eq!(srv.state.head_requests.load(Ordering::SeqCst), 1);
        assert_eq!(rf.len(), payload.len() as u64);
    }

    // 2. Per-hop `used_proxy` on 403: door (with proxy!) -> untrusted disk (NO proxy!) -> 403 must NOT retry!
    let door = TestHttpsServer::start(false);
    let disk = TestHttpsServer::start(false);
    disk.put_file("/deny.bin", payload.clone());
    disk.state
        .require_client_cert_http
        .store(true, Ordering::SeqCst);
    *door.state.redirect_to.lock().unwrap() =
        Some(format!("https://127.0.0.1:{}", disk.addr.port()));

    let events: Arc<Mutex<Vec<RemoteEvent>>> = Arc::new(Mutex::new(Vec::new()));
    let hook = Arc::clone(&events);
    let t0 = Instant::now();
    let err = RemoteFile::open_with(
        &door.https_url("/deny.bin"),
        RemoteOptions::new()
            .with_proxy(valid_proxy.to_string_lossy().into_owned())
            .with_ca_dir(ca_dir_string())
            .with_retry_delays(vec![Duration::from_secs(5)])
            .with_observer(Arc::new(move |ev| hook.lock().unwrap().push(ev.clone()))),
    )
    .err()
    .expect("403 from untrusted disk without proxy must fail");
    assert!(
        t0.elapsed() < Duration::from_secs(2),
        "403 on untrusted hop (no proxy sent) must NOT retry as EOS 403"
    );
    assert!(err.to_string().contains("403"), "{err}");
    assert!(events.lock().unwrap().iter().any(|e| matches!(
        e,
        RemoteEvent::Failure {
            kind: RemoteFailure::Forbidden { used_proxy: false },
            retryable: false,
            ..
        }
    )));

    // 3. Retry-After: 0 on 429 retries immediately instead of sleeping retry_delays[0] (5s)!
    let ra_srv = TestHttpsServer::start(false);
    ra_srv.put_file("/ra.bin", payload.clone());
    ra_srv.state.fail_status.store(429, Ordering::SeqCst);
    ra_srv.state.fail_first_n.store(1, Ordering::SeqCst);
    *ra_srv.state.fail_retry_after.lock().unwrap() = Some("0".into());
    let t0 = Instant::now();
    let rf_ra = RemoteFile::open_with(
        &ra_srv.https_url("/ra.bin"),
        RemoteOptions::new()
            .without_proxy()
            .with_ca_dir(ca_dir_string())
            .with_retry_delays(vec![Duration::from_secs(5)]),
    )
    .unwrap();
    assert!(
        t0.elapsed() < Duration::from_secs(2),
        "Retry-After: 0 should override 5s backoff"
    );
    assert_eq!(rf_ra.len(), payload.len() as u64);

    // 4. Operation deadline aborts long retry schedule immediately.
    let dl_srv = TestHttpsServer::start(false);
    dl_srv.put_file("/dl.bin", payload.clone());
    dl_srv.state.fail_status.store(503, Ordering::SeqCst);
    dl_srv.state.fail_first_n.store(10, Ordering::SeqCst);
    let t0 = Instant::now();
    let err_dl = RemoteFile::open_with(
        &dl_srv.https_url("/dl.bin"),
        RemoteOptions::new()
            .without_proxy()
            .with_ca_dir(ca_dir_string())
            .with_retry_delays(vec![Duration::from_secs(3), Duration::from_secs(3)])
            .with_operation_timeout(Duration::from_millis(120)),
    )
    .err()
    .expect("503 past operation_timeout must fail");
    assert!(
        t0.elapsed() < Duration::from_millis(1500),
        "operation_timeout must bound retries, took {:?}",
        t0.elapsed()
    );
    assert!(err_dl.to_string().contains("503"), "{err_dl}");

    // 5. Single-range (`range_count == 1`) 400 on cached disk DOES fall back to door!
    let fb_door = TestHttpsServer::start(false);
    let fb_disk = TestHttpsServer::start(false);
    fb_disk.put_file("/tok.bin", payload.clone());
    fb_door.put_file("/tok.bin", payload.clone());
    *fb_door.state.redirect_to.lock().unwrap() =
        Some(format!("https://127.0.0.1:{}", fb_disk.addr.port()));
    let rf_fb = RemoteFile::open_with(
        &fb_door.https_url("/tok.bin"),
        RemoteOptions::new()
            .without_proxy()
            .with_ca_dir(ca_dir_string())
            .with_retry_delays(vec![]),
    )
    .unwrap();
    // Now expire the cached disk token (400) and have door serve directly.
    *fb_door.state.redirect_to.lock().unwrap() = None;
    fb_disk.state.fail_status.store(400, Ordering::SeqCst);
    fb_disk.state.fail_first_n.store(5, Ordering::SeqCst);
    let mut buf = [0u8; 64];
    rf_fb.read_at(10, &mut buf).unwrap();
    assert_eq!(&buf[..], &payload[10..74]);

    // 6. Proxy file reload on atomic replacement (expired -> valid renewal on same RemoteClient!).
    let reload_path = dir.join("renewable.pem");
    let initial = mint_rfc3820_proxy(&dir, "renewable.pem", -60, 3600);
    assert_eq!(initial, reload_path);
    let client = RemoteClient::new(
        RemoteOptions::new()
            .with_proxy(reload_path.to_string_lossy().into_owned())
            .with_ca_dir(ca_dir_string())
            .with_retry_delays(vec![]),
    )
    .unwrap();
    assert!(client.has_proxy());

    // Replace with an expired proxy -> client detects file change and stops presenting it.
    let _ = mint_rfc3820_proxy(&dir, "renewable.pem", -7200, 3600);
    assert!(!client.has_proxy());
    assert_eq!(client.current_proxy_status().state, "expired");

    // Renew with a fresh valid proxy -> client reloads and succeeds on mandatory mTLS!
    let _ = mint_rfc3820_proxy(&dir, "renewable.pem", -30, 3600);
    assert!(client.has_proxy());
    assert_eq!(client.current_proxy_status().state, "valid");
    let strict_srv = TestHttpsServer::start(true);
    strict_srv.put_file("/renewed.bin", payload.clone());
    let rf_renew = client.open(&strict_srv.https_url("/renewed.bin")).unwrap();
    rf_renew.read_at(0, &mut buf).unwrap();
    assert_eq!(&buf[..], &payload[..64]);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn p7_connection_pool_reuses_six_tls_sockets_and_steps_down_200_from_64_to_16() {
    let payload: Vec<u8> = (0..400_000u32)
        .map(|i| (i.wrapping_mul(37) & 0xFF) as u8)
        .collect();

    // 1. Pooled TLS connection reuse under `max_concurrency = 6` across 3 rounds of 6 parallel GETs!
    let pool_srv = TestHttpsServer::start(false);
    pool_srv.put_file("/pool.bin", payload.clone());
    pool_srv.state.handler_delay_ms.store(15, Ordering::SeqCst);

    let rf_pool = RemoteFile::open_with(
        &pool_srv.https_url("/pool.bin"),
        RemoteOptions::new()
            .without_proxy()
            .with_ca_dir(ca_dir_string())
            .with_max_concurrency(6)
            .with_max_ranges_per_request(1)
            .with_join_gap(0)
            .with_retry_delays(vec![]),
    )
    .unwrap();

    // 6 widely spaced ranges so join_gap=0 runs 6 concurrent single-range GETs per round.
    let six_ranges: Vec<(u64, usize)> = (0..6).map(|i| (i * 40_000, 128)).collect();
    let expected_six: Vec<Vec<u8>> = six_ranges
        .iter()
        .map(|&(o, l)| payload[o as usize..o as usize + l].to_vec())
        .collect();
    for _ in 0..3 {
        assert_eq!(rf_pool.read_ranges(&six_ranges).unwrap(), expected_six);
    }
    assert_eq!(pool_srv.state.get_requests.load(Ordering::SeqCst), 18);
    let conns = pool_srv.state.connections.load(Ordering::SeqCst);
    assert!(
        conns <= 6,
        "expected <= 6 pooled TLS connections across 18 parallel GETs (3 rounds x 6), got {conns}"
    );

    // 2. Default max_ranges_per_request == 64; server returning 200 on > 16 spans steps down 64 -> 16!
    assert_eq!(RemoteOptions::default().max_ranges_per_request, 64);
    let apache_srv = TestHttpsServer::start(false);
    apache_srv.put_file("/apache.bin", payload.clone());
    *apache_srv.state.multi_mode.lock().unwrap() = MultiMode::Status200AboveSpans { max_spans: 16 };

    let events: Arc<Mutex<Vec<RemoteEvent>>> = Arc::new(Mutex::new(Vec::new()));
    let hook = Arc::clone(&events);
    let rf_apache = RemoteFile::open_with(
        &apache_srv.https_url("/apache.bin"),
        RemoteOptions::new()
            .without_proxy()
            .with_ca_dir(ca_dir_string())
            .with_retry_delays(vec![])
            .with_observer(Arc::new(move |ev| hook.lock().unwrap().push(ev.clone()))),
    )
    .unwrap();

    let forty_ranges: Vec<(u64, usize)> = (0..40).map(|i| (i * 8_000 + 13, 64)).collect();
    let expected_forty: Vec<Vec<u8>> = forty_ranges
        .iter()
        .map(|&(o, l)| payload[o as usize..o as usize + l].to_vec())
        .collect();
    assert_eq!(
        rf_apache.read_ranges(&forty_ranges).unwrap(),
        expected_forty
    );
    assert_eq!(
        rf_apache.multipart_fallbacks(),
        0,
        "200 on > 16 spans should step down to 16-span multipart without disabling multipart"
    );
    assert!(events.lock().unwrap().iter().any(|e| matches!(
        e,
        RemoteEvent::Response {
            method: "GET",
            range_count: 16,
            status: 206,
            ..
        }
    )));
}

#[test]
fn f6_bearer_token_https_only_origin_scoping_redirect_strip_and_redaction() {
    let dir = temp_test_dir("f6_bearer");
    let payload: Vec<u8> = (0..4096u32).map(|i| ((i * 19) & 0xFF) as u8).collect();

    // 1. Invalid bearer tokens with control chars/CR/LF/NUL fail fast without echoing secret!
    for bad in [
        "SECRET_BEARER_1\r\nX-Injected: 1",
        "SECRET_BEARER_2\nsecond",
        "SECRET_BEARER_3\0",
        "SECRET_BEARER_4\x07",
        "   \n  ",
    ] {
        let err = RemoteClient::new(
            RemoteOptions::new()
                .without_proxy()
                .with_ca_dir(ca_dir_string())
                .with_bearer_token(bad),
        )
        .err()
        .expect("invalid bearer token must fail");
        let msg = err.to_string();
        assert!(!msg.contains("SECRET_BEARER"), "token leaked: {msg}");
        assert!(!msg.contains("X-Injected"), "injected header leaked: {msg}");
    }

    // 2. Discover bearer token from synthetic temp file (never touching real env or /tmp/bt_u*)
    //    and authenticate via `Credential::Bearer` over HTTPS to initial origin only.
    let token_path = dir.join("scitoken.txt");
    std::fs::write(&token_path, "  eyJhbGciOiJSUzI1NiJ9.wlcg-test-token \n").unwrap();
    let discovered: SecretString =
        discover_bearer_token_with(None, Some(&token_path), None, None, None)
            .unwrap()
            .expect("should discover synthetic bearer token");
    assert_eq!(format!("{discovered:?}"), "<redacted>");
    assert_eq!(
        format!("{:?}", SecretString::new("DO_NOT_LEAK_THIS")),
        "<redacted>"
    );
    assert!(
        RemoteOptions::new()
            .with_bearer_discovery()
            .bearer_discovery
    );

    let door = TestHttpsServer::start(false);
    let disk_same_host_diff_port = TestHttpsServer::start(false);
    let evil = TestHttpsServer::start(false);

    door.put_file("/protected.bin", payload.clone());
    *door.state.require_bearer.lock().unwrap() =
        Some("eyJhbGciOiJSUzI1NiJ9.wlcg-test-token".into());

    let cred_opts = RemoteOptions::new()
        .with_credential(Credential::Bearer(discovered))
        .with_ca_dir(ca_dir_string())
        .with_retry_delays(vec![]);
    let client = RemoteClient::new(cred_opts.clone()).unwrap();
    assert!(client.has_bearer_token());
    assert!(!client.has_proxy());

    let rf = client.open(&door.https_url("/protected.bin")).unwrap();
    let mut buf = [0u8; 64];
    rf.read_at(0, &mut buf).unwrap();
    assert_eq!(&buf[..], &payload[..64]);
    assert!(door
        .state
        .seen_auth_headers
        .lock()
        .unwrap()
        .iter()
        .all(|h| h == "Bearer eyJhbGciOiJSUzI1NiJ9.wlcg-test-token"));

    // 3. Wrong bearer token -> 401 error message NEVER echoes the token!
    let bad_opts = RemoteOptions::new()
        .without_proxy()
        .with_ca_dir(ca_dir_string())
        .with_bearer_token("WRONG_SECRET_TOKEN_XYZ")
        .with_retry_delays(vec![]);
    let err401 = RemoteFile::open_with(&door.https_url("/protected.bin"), bad_opts)
        .err()
        .expect("wrong bearer token must get 401");
    let msg401 = err401.to_string();
    assert!(msg401.contains("401"), "{msg401}");
    assert!(
        !msg401.contains("WRONG_SECRET_TOKEN_XYZ"),
        "401 error leaked bearer token: {msg401}"
    );

    // 4. Redirect to another origin (even same host, different port!) permanently strips
    //    `Authorization: Bearer ...`.
    *door.state.require_bearer.lock().unwrap() = None;
    disk_same_host_diff_port.put_file("/redir.bin", payload.clone());
    door.state.path_redirects.lock().unwrap().insert(
        "/redir.bin".into(),
        (307, disk_same_host_diff_port.https_url("/redir.bin")),
    );
    let rf_redir = RemoteFile::open_with(&door.https_url("/redir.bin"), cred_opts.clone()).unwrap();
    rf_redir.read_at(0, &mut buf).unwrap();
    assert_eq!(&buf[..], &payload[..64]);
    assert!(
        disk_same_host_diff_port
            .state
            .seen_auth_headers
            .lock()
            .unwrap()
            .is_empty(),
        "Bearer token leaked across redirect to different port!"
    );

    // 5. Bounce redirect (`door -> evil -> door`) MUST NEVER re-acquire Bearer token (monotonic HopTrust)!
    door.put_file("/bounced_target.bin", payload.clone());
    door.state.path_redirects.lock().unwrap().insert(
        "/bounce_start.bin".into(),
        (
            307,
            format!("https://127.0.0.1:{}/bounce", evil.addr.port()),
        ),
    );
    evil.state.path_redirects.lock().unwrap().insert(
        "/bounce".into(),
        (307, door.https_url("/bounced_target.bin")),
    );
    let rf_bounce =
        RemoteFile::open_with(&door.https_url("/bounce_start.bin"), cred_opts.clone()).unwrap();
    rf_bounce.read_at(128, &mut buf).unwrap();
    assert_eq!(&buf[..], &payload[128..192]);
    assert!(evil.state.seen_auth_headers.lock().unwrap().is_empty());
    let bounced_reqs: Vec<_> = door
        .state
        .recorded_requests
        .lock()
        .unwrap()
        .iter()
        .filter(|r| r.path == "/bounced_target.bin")
        .cloned()
        .collect();
    assert!(bounced_reqs.len() >= 2);
    for req in bounced_reqs {
        assert!(
            !req.headers.contains_key("authorization"),
            "monotonic HopTrust broken: bounced request re-acquired Bearer token: {req:?}"
        );
    }

    // 6. Explicit HTTPS `header_origins` allows forwarding Bearer token to that opted-in origin.
    disk_same_host_diff_port
        .state
        .seen_auth_headers
        .lock()
        .unwrap()
        .clear();
    let opt_in_opts = cred_opts
        .clone()
        .with_header_origins(vec![disk_same_host_diff_port.origin()]);
    let rf_opt_in = RemoteFile::open_with(&door.https_url("/redir.bin"), opt_in_opts).unwrap();
    rf_opt_in.read_at(0, &mut buf).unwrap();
    assert_eq!(
        disk_same_host_diff_port
            .state
            .seen_auth_headers
            .lock()
            .unwrap()
            .first()
            .map(String::as_str),
        Some("Bearer eyJhbGciOiJSUzI1NiJ9.wlcg-test-token")
    );

    // 7. Plain HTTP MUST NEVER receive `Authorization: Bearer ...`, even if listed in `header_origins`!
    let plain_listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let plain_port = plain_listener.local_addr().unwrap().port();
    let plain_seen_auth = Arc::new(Mutex::new(Vec::<String>::new()));
    let plain_seen_clone = Arc::clone(&plain_seen_auth);
    let plain_payload = payload.clone();
    std::thread::spawn(move || {
        for stream in plain_listener.incoming().flatten().take(4) {
            let mut br = BufReader::new(stream);
            let mut req_line = String::new();
            if br.read_line(&mut req_line).unwrap_or(0) == 0 {
                continue;
            }
            let mut headers = HashMap::new();
            loop {
                let mut line = String::new();
                if br.read_line(&mut line).unwrap_or(0) == 0 {
                    break;
                }
                let trimmed = line.trim_end_matches(&['\r', '\n'][..]);
                if trimmed.is_empty() {
                    break;
                }
                if let Some((k, v)) = trimmed.split_once(':') {
                    headers.insert(k.trim().to_ascii_lowercase(), v.trim().to_owned());
                }
            }
            if let Some(auth) = headers.get("authorization") {
                plain_seen_clone.lock().unwrap().push(auth.clone());
            }
            let mut stream = br.into_inner();
            if req_line.starts_with("HEAD ") {
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    plain_payload.len()
                );
                let _ = stream.write_all(resp.as_bytes());
            } else {
                let resp = format!(
                    "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes 0-63/{}\r\nContent-Length: 64\r\nConnection: close\r\n\r\n",
                    plain_payload.len()
                );
                let _ = stream.write_all(resp.as_bytes());
                let _ = stream.write_all(&plain_payload[..64]);
            }
        }
    });

    let plain_origin = format!("http://127.0.0.1:{plain_port}");
    let plain_opts = RemoteOptions::new()
        .without_proxy()
        .with_bearer_token("NEVER_SEND_OVER_HTTP")
        .with_header_origins(vec![plain_origin.clone()])
        .with_retry_delays(vec![]);
    let rf_plain = RemoteFile::open_with(&format!("{plain_origin}/plain.bin"), plain_opts).unwrap();
    rf_plain.read_at(0, &mut buf).unwrap();
    assert_eq!(&buf[..], &payload[..64]);
    assert!(
        plain_seen_auth.lock().unwrap().is_empty(),
        "Bearer token MUST NEVER be sent over plain HTTP! Saw: {:?}",
        plain_seen_auth.lock().unwrap()
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn f6_checksum_want_digest_adler32_on_head_and_range_probe() {
    let srv = TestHttpsServer::start(false);
    let payload: Vec<u8> = (0..2048u32).map(|i| (i & 0xFF) as u8).collect();
    srv.put_file("/ck.bin", payload);
    *srv.state.adler32.lock().unwrap() = Some("3DA0195".into());

    let client = RemoteClient::new(
        RemoteOptions::new()
            .without_proxy()
            .with_ca_dir(ca_dir_string())
            .with_retry_delays(vec![]),
    )
    .unwrap();

    // 1. HEAD requests `Want-Digest: adler32` and `RemoteFile::checksum()` returns normalized hex.
    let head = client.head(&srv.https_url("/ck.bin")).unwrap();
    assert_eq!(head.adler32.as_deref(), Some("03da0195"));
    let rf = client.open(&srv.https_url("/ck.bin")).unwrap();
    assert_eq!(rf.checksum(), Some("03da0195"));
    assert_eq!(rf.adler32(), Some("03da0195"));
    {
        let reqs = srv.state.recorded_requests.lock().unwrap();
        assert!(reqs
            .iter()
            .filter(|r| r.method == "HEAD")
            .all(|r| { r.headers.get("want-digest").map(String::as_str) == Some("adler32") }));
    }

    // 2. When server omits `Digest`, `checksum()` returns `None`.
    *srv.state.adler32.lock().unwrap() = None;
    let rf_none = client.open(&srv.https_url("/ck.bin")).unwrap();
    assert_eq!(rf_none.checksum(), None);

    // 3. When HEAD is rejected (405), fallback GET Range: 0-0 also sends Want-Digest and captures checksum!
    *srv.state.adler32.lock().unwrap() = Some("deadbeef".into());
    srv.state.reject_head_405.store(true, Ordering::SeqCst);
    let rf_fb = client.open(&srv.https_url("/ck.bin")).unwrap();
    assert_eq!(rf_fb.checksum(), Some("deadbeef"));
    let last_get = srv
        .state
        .recorded_requests
        .lock()
        .unwrap()
        .iter()
        .rev()
        .find(|r| r.method == "GET")
        .cloned()
        .expect("range probe GET");
    assert_eq!(
        last_get.headers.get("want-digest").map(String::as_str),
        Some("adler32")
    );
}

#[test]
fn f6_replica_failover_on_503_and_shutdown_and_source_changed_guards() {
    let payload: Vec<u8> = (0..16_384u32)
        .map(|i| (i.wrapping_mul(41) & 0xFF) as u8)
        .collect();
    let base_opts = RemoteOptions::new()
        .without_proxy()
        .with_ca_dir(ca_dir_string())
        .with_retry_delays(vec![]);

    // 0. Empty replica slice fails cleanly.
    assert!(RemoteFile::open_replicas_with(&[], base_opts.clone()).is_err());

    // 1. Mid-read 503 failover (with distinct per-replica ETags, matching len + adler32).
    let r1 = TestHttpsServer::start(false);
    let r2 = TestHttpsServer::start(false);
    r1.put_file("/data.bin", payload.clone());
    r2.put_file("/data.bin", payload.clone());
    *r1.state.adler32.lock().unwrap() = Some("aabbccdd".into());
    *r2.state.adler32.lock().unwrap() = Some("aabbccdd".into());
    *r1.state.etag.lock().unwrap() = Some("\"replica-1-etag\"".into());
    *r2.state.etag.lock().unwrap() = Some("\"replica-2-etag\"".into());
    r1.state.enforce_preconditions.store(true, Ordering::SeqCst);
    r2.state.enforce_preconditions.store(true, Ordering::SeqCst);

    let u1 = r1.https_url("/data.bin");
    let u2 = r2.https_url("/data.bin");
    let rf = RemoteFile::open_replicas_with(&[&u1, &u2], base_opts.clone()).unwrap();
    assert_eq!(rf.active_replica_index(), 0);
    assert_eq!(rf.checksum(), Some("aabbccdd"));

    let mut buf = [0u8; 256];
    rf.read_at(0, &mut buf).unwrap();
    assert_eq!(&buf[..], &payload[..256]);
    assert_eq!(r2.state.requests.load(Ordering::SeqCst), 0);

    // Replica 1 starts returning 503 -> next read seamlessly fails over to Replica 2!
    r1.state.fail_status.store(503, Ordering::SeqCst);
    r1.state.fail_first_n.store(100, Ordering::SeqCst);
    rf.read_at(1024, &mut buf).unwrap();
    assert_eq!(&buf[..], &payload[1024..1280]);
    assert_eq!(rf.active_replica_index(), 1);

    // Multi-range read on Replica 2 works directly without touching failed Replica 1 again.
    let r1_reqs_after_failover = r1.state.requests.load(Ordering::SeqCst);
    let multi = rf.read_ranges(&[(500, 64), (8_000, 64)]).unwrap();
    assert_eq!(multi[0], payload[500..564]);
    assert_eq!(multi[1], payload[8_000..8_064]);
    assert_eq!(
        r1.state.requests.load(Ordering::SeqCst),
        r1_reqs_after_failover,
        "subsequent reads must go directly to replica 2"
    );

    // 2. Failover when Replica 1 shuts down completely mid-read (transport error).
    let s1 = TestHttpsServer::start(false);
    let s2 = TestHttpsServer::start(false);
    s1.put_file("/shut.bin", payload.clone());
    s2.put_file("/shut.bin", payload.clone());
    let su1 = s1.https_url("/shut.bin");
    let su2 = s2.https_url("/shut.bin");
    let rf_shut = RemoteFile::open_replicas_with(&[&su1, &su2], base_opts.clone()).unwrap();
    rf_shut.read_at(0, &mut buf).unwrap();
    assert_eq!(&buf[..], &payload[..256]);
    drop(s1); // Shut down replica 1!
    rf_shut.read_at(4096, &mut buf).unwrap();
    assert_eq!(&buf[..], &payload[4096..4352]);
    assert_eq!(rf_shut.active_replica_index(), 1);

    // 3. Initial open skips unreachable/503 replica 1 and opens replica 2.
    let dead1 = TestHttpsServer::start(false);
    dead1.state.fail_status.store(503, Ordering::SeqCst);
    dead1.state.fail_first_n.store(10, Ordering::SeqCst);
    let du1 = dead1.https_url("/shut.bin");
    let rf_skip = RemoteFile::open_replicas_with(&[&du1, &su2], base_opts.clone()).unwrap();
    assert_eq!(rf_skip.active_replica_index(), 1);
    rf_skip.read_at(0, &mut buf).unwrap();
    assert_eq!(&buf[..], &payload[..256]);

    // 4. Refuses failover with `Error::SourceChanged` when Replica 2 has a different length!
    let len_r1 = TestHttpsServer::start(false);
    let len_r2 = TestHttpsServer::start(false);
    len_r1.put_file("/len.bin", payload.clone());
    len_r2.put_file("/len.bin", vec![0xAAu8; payload.len() + 512]);
    *len_r1.state.adler32.lock().unwrap() = None;
    *len_r2.state.adler32.lock().unwrap() = None;
    let lu1 = len_r1.https_url("/len.bin");
    let lu2 = len_r2.https_url("/len.bin");
    let rf_len = RemoteFile::open_replicas_with(&[&lu1, &lu2], base_opts.clone()).unwrap();
    len_r1.state.fail_status.store(503, Ordering::SeqCst);
    len_r1.state.fail_first_n.store(10, Ordering::SeqCst);
    let err_len = rf_len.read_at(0, &mut buf).unwrap_err();
    assert!(
        matches!(err_len, Error::SourceChanged(ref m) if m.contains("length mismatch")),
        "expected SourceChanged on replica length mismatch, got {err_len:?}"
    );

    // 5. Refuses failover with `Error::SourceChanged` when Replica 2 has a different Adler-32!
    let ck_r1 = TestHttpsServer::start(false);
    let ck_r2 = TestHttpsServer::start(false);
    ck_r1.put_file("/ck.bin", payload.clone());
    ck_r2.put_file("/ck.bin", payload.clone());
    *ck_r1.state.adler32.lock().unwrap() = Some("11111111".into());
    *ck_r2.state.adler32.lock().unwrap() = Some("22222222".into());
    let cu1 = ck_r1.https_url("/ck.bin");
    let cu2 = ck_r2.https_url("/ck.bin");
    let rf_ck = RemoteFile::open_replicas_with(&[&cu1, &cu2], base_opts.clone()).unwrap();
    ck_r1.state.fail_status.store(503, Ordering::SeqCst);
    ck_r1.state.fail_first_n.store(10, Ordering::SeqCst);
    let err_ck = rf_ck.read_at(0, &mut buf).unwrap_err();
    assert!(
        matches!(err_ck, Error::SourceChanged(ref m) if m.contains("Adler-32 checksum mismatch")),
        "expected SourceChanged on replica checksum mismatch, got {err_ck:?}"
    );

    // 6. Does NOT fail over when Replica 1 returns `Error::SourceChanged` (e.g., 412 ETag changed)!
    let mut_r1 = TestHttpsServer::start(false);
    let mut_r2 = TestHttpsServer::start(false);
    mut_r1.put_file("/mut.bin", payload.clone());
    mut_r2.put_file("/mut.bin", payload.clone());
    *mut_r1.state.etag.lock().unwrap() = Some("\"v1\"".into());
    mut_r1
        .state
        .enforce_preconditions
        .store(true, Ordering::SeqCst);
    let mu1 = mut_r1.https_url("/mut.bin");
    let mu2 = mut_r2.https_url("/mut.bin");
    let rf_mut = RemoteFile::open_replicas_with(&[&mu1, &mu2], base_opts.clone()).unwrap();
    *mut_r1.state.etag.lock().unwrap() = Some("\"v2\"".into());
    let err_mut = rf_mut.read_at(0, &mut buf).unwrap_err();
    assert!(matches!(err_mut, Error::SourceChanged(_)), "{err_mut:?}");
    assert_eq!(
        mut_r2.state.requests.load(Ordering::SeqCst),
        0,
        "SourceChanged on replica 1 must NEVER silently fail over to replica 2"
    );

    // 7. Failover succeeds when only one replica reports Adler-32 and lengths match.
    let opt_r1 = TestHttpsServer::start(false);
    let opt_r2 = TestHttpsServer::start(false);
    opt_r1.put_file("/opt.bin", payload.clone());
    opt_r2.put_file("/opt.bin", payload.clone());
    *opt_r1.state.adler32.lock().unwrap() = Some("feedface".into());
    *opt_r2.state.adler32.lock().unwrap() = None;
    let ou1 = opt_r1.https_url("/opt.bin");
    let ou2 = opt_r2.https_url("/opt.bin");
    let rf_opt = RemoteFile::open_replicas_with(&[&ou1, &ou2], base_opts.clone()).unwrap();
    opt_r1.state.fail_status.store(503, Ordering::SeqCst);
    opt_r1.state.fail_first_n.store(10, Ordering::SeqCst);
    rf_opt.read_at(512, &mut buf).unwrap();
    assert_eq!(&buf[..], &payload[512..768]);
    assert_eq!(rf_opt.active_replica_index(), 1);

    // 8. Concurrent `read_ranges` failover with 3 replicas: when replica 1 fails under parallel
    //    workers, `failover_lock` + generation guard fail over ONCE to replica 2 (never skipping to replica 3)!
    let c1 = TestHttpsServer::start(false);
    let c2 = TestHttpsServer::start(false);
    let c3 = TestHttpsServer::start(false);
    c1.put_file("/conc.bin", payload.clone());
    c2.put_file("/conc.bin", payload.clone());
    c3.put_file("/conc.bin", payload.clone());
    let cu1 = c1.https_url("/conc.bin");
    let cu2 = c2.https_url("/conc.bin");
    let cu3 = c3.https_url("/conc.bin");
    let rf_conc = RemoteFile::open_replicas_with(
        &[&cu1, &cu2, &cu3],
        base_opts
            .clone()
            .with_max_concurrency(4)
            .with_max_ranges_per_request(1)
            .with_join_gap(0),
    )
    .unwrap();
    c1.state.fail_status.store(503, Ordering::SeqCst);
    c1.state.fail_first_n.store(100, Ordering::SeqCst);
    let conc_ranges = vec![(0, 64), (4096, 64), (8192, 64), (12288, 64)];
    let got_conc = rf_conc.read_ranges(&conc_ranges).unwrap();
    for (got, &(off, len)) in got_conc.iter().zip(&conc_ranges) {
        assert_eq!(got.as_slice(), &payload[off as usize..off as usize + len]);
    }
    assert_eq!(rf_conc.active_replica_index(), 1);
    assert_eq!(
        c3.state.requests.load(Ordering::SeqCst),
        0,
        "concurrent failover must advance once to replica 2 without skipping to replica 3"
    );

    // 9. Failover skips dead replica 2 (503) and lands on healthy replica 3.
    let t1 = TestHttpsServer::start(false);
    let t2 = TestHttpsServer::start(false);
    let t3 = TestHttpsServer::start(false);
    t1.put_file("/three.bin", payload.clone());
    t2.put_file("/three.bin", payload.clone());
    t3.put_file("/three.bin", payload.clone());
    t2.state.fail_status.store(503, Ordering::SeqCst);
    t2.state.fail_first_n.store(100, Ordering::SeqCst);
    let tu1 = t1.https_url("/three.bin");
    let tu2 = t2.https_url("/three.bin");
    let tu3 = t3.https_url("/three.bin");
    let rf_three = RemoteFile::open_replicas_with(&[&tu1, &tu2, &tu3], base_opts).unwrap();
    t1.state.fail_status.store(503, Ordering::SeqCst);
    t1.state.fail_first_n.store(100, Ordering::SeqCst);
    rf_three.read_at(2048, &mut buf).unwrap();
    assert_eq!(&buf[..], &payload[2048..2304]);
    assert_eq!(rf_three.active_replica_index(), 2);
}

#[test]
fn f6_bounded_block_cache_coalescing_lru_eviction_and_invalidation() {
    let srv = TestHttpsServer::start(false);
    let payload: Vec<u8> = (0..200_000u32)
        .map(|i| (i.wrapping_mul(23) ^ (i >> 5)) as u8)
        .collect();
    srv.put_file("/cached.bin", payload.clone());

    // 1. Repeated and nearby small `read_at` calls within a 64 KiB block take strictly 1 HTTP GET!
    let cache_opts = RemoteOptions::new()
        .without_proxy()
        .with_ca_dir(ca_dir_string())
        .with_block_cache_bytes(128 * 1024)
        .with_read_ahead_bytes(64 * 1024)
        .with_retry_delays(vec![]);
    let rf = RemoteFile::open_with(&srv.https_url("/cached.bin"), cache_opts).unwrap();

    let mut small = [0u8; 64];
    for &off in &[
        0u64, 0, 16, 128, 1024, 4096, 10_000, 32_768, 60_000, 65_472, 16, 128,
    ] {
        rf.read_at(off, &mut small).unwrap();
        assert_eq!(&small[..], &payload[off as usize..off as usize + 64]);
    }
    assert_eq!(
        rf.requests(),
        1,
        "12 small reads within first 64 KiB block must issue only 1 HTTP GET"
    );
    assert_eq!(rf.block_cache_misses(), 1);
    assert_eq!(rf.block_cache_hits(), 11);

    // 2. Straddling read across block 0 / block 1 fetches only block 1 (1 extra GET) and `read_ranges`
    //    hits both cached blocks with 0 extra HTTP requests!
    let mut straddle = [0u8; 128];
    rf.read_at(65_500, &mut straddle).unwrap();
    assert_eq!(&straddle[..], &payload[65_500..65_628]);
    assert_eq!(rf.requests(), 2);

    let cached_ranges = rf
        .read_ranges(&[(100, 32), (65_600, 48), (65_520, 40)])
        .unwrap();
    assert_eq!(cached_ranges[0], payload[100..132]);
    assert_eq!(cached_ranges[1], payload[65_600..65_648]);
    assert_eq!(cached_ranges[2], payload[65_520..65_560]);
    assert_eq!(
        rf.requests(),
        2,
        "read_ranges inside cached blocks must perform 0 HTTP requests"
    );

    // 3. Bounded LRU eviction: 2048-byte budget with 1024-byte blocks holds at most 2 blocks.
    let lru_opts = RemoteOptions::new()
        .without_proxy()
        .with_ca_dir(ca_dir_string())
        .with_block_cache_bytes(2048)
        .with_read_ahead_bytes(1024)
        .with_retry_delays(vec![]);
    let rf_lru = RemoteFile::open_with(&srv.https_url("/cached.bin"), lru_opts).unwrap();
    let mut b = [0u8; 16];
    rf_lru.read_at(0, &mut b).unwrap(); // miss block 0 -> req 1
    rf_lru.read_at(1024, &mut b).unwrap(); // miss block 1 -> req 2
    rf_lru.read_at(10, &mut b).unwrap(); // hit block 0 (block 1 is now LRU!) -> req 2
    assert_eq!(rf_lru.requests(), 2);
    rf_lru.read_at(2048, &mut b).unwrap(); // miss block 2 -> evicts block 1, keeps block 0 -> req 3
    assert_eq!(rf_lru.requests(), 3);
    rf_lru.read_at(20, &mut b).unwrap(); // block 0 STILL cached -> req 3!
    assert_eq!(rf_lru.requests(), 3);
    rf_lru.read_at(1040, &mut b).unwrap(); // block 1 was evicted -> miss -> req 4!
    assert_eq!(rf_lru.requests(), 4);
    assert_eq!(&b[..], &payload[1040..1056]);

    // 4. Cache invalidates cleanly on replica failover!
    let r1 = TestHttpsServer::start(false);
    let r2 = TestHttpsServer::start(false);
    r1.put_file("/inv.bin", payload.clone());
    r2.put_file("/inv.bin", payload.clone());
    let u1 = r1.https_url("/inv.bin");
    let u2 = r2.https_url("/inv.bin");
    let rf_rep = RemoteFile::open_replicas_with(
        &[&u1, &u2],
        RemoteOptions::new()
            .without_proxy()
            .with_ca_dir(ca_dir_string())
            .with_block_cache_bytes(64 * 1024)
            .with_read_ahead_bytes(4096)
            .with_retry_delays(vec![]),
    )
    .unwrap();
    rf_rep.read_at(0, &mut b).unwrap(); // caches block 0 from r1
    assert_eq!(r1.state.get_requests.load(Ordering::SeqCst), 1);
    assert_eq!(r2.state.get_requests.load(Ordering::SeqCst), 0);

    // Fail r1 and read uncached block at offset 20_000 -> fails over to r2 AND invalidates cache!
    r1.state.fail_status.store(503, Ordering::SeqCst);
    r1.state.fail_first_n.store(100, Ordering::SeqCst);
    rf_rep.read_at(20_000, &mut b).unwrap();
    assert_eq!(&b[..], &payload[20_000..20_016]);
    assert_eq!(rf_rep.active_replica_index(), 1);
    let r2_gets_after_failover = r2.state.get_requests.load(Ordering::SeqCst);
    assert_eq!(r2_gets_after_failover, 1);

    // Re-reading offset 0 MUST miss cache (invalidated on failover!) and hit r2!
    rf_rep.read_at(0, &mut b).unwrap();
    assert_eq!(&b[..], &payload[0..16]);
    assert_eq!(
        r2.state.get_requests.load(Ordering::SeqCst),
        r2_gets_after_failover + 1,
        "block cache must invalidate cached blocks from replica 1 upon failover"
    );

    // 5. Cache invalidates cleanly on `Error::SourceChanged` (ETag mutation)!
    let sc_srv = TestHttpsServer::start(false);
    sc_srv.put_file("/sc.bin", payload.clone());
    *sc_srv.state.etag.lock().unwrap() = Some("\"v1\"".into());
    sc_srv
        .state
        .enforce_preconditions
        .store(true, Ordering::SeqCst);
    let rf_sc = RemoteFile::open_with(
        &sc_srv.https_url("/sc.bin"),
        RemoteOptions::new()
            .without_proxy()
            .with_ca_dir(ca_dir_string())
            .with_block_cache_bytes(64 * 1024)
            .with_read_ahead_bytes(4096)
            .with_retry_delays(vec![]),
    )
    .unwrap();
    rf_sc.read_at(0, &mut b).unwrap(); // populates block 0 in cache
    *sc_srv.state.etag.lock().unwrap() = Some("\"v2\"".into());
    // Uncached block triggers 412 SourceChanged and clears the cache.
    let err1 = rf_sc.read_at(20_000, &mut b).unwrap_err();
    assert!(matches!(err1, Error::SourceChanged(_)), "{err1:?}");
    // Re-reading previously cached offset 0 must ALSO hit server (not stale cache) and return SourceChanged!
    let err2 = rf_sc.read_at(0, &mut b).unwrap_err();
    assert!(matches!(err2, Error::SourceChanged(_)), "{err2:?}");

    // 6. End-to-end RootFile read with block cache enabled matches local file identically.
    srv.put_vector("/root_cached.root", "stl_vectors.root");
    let rf_root = RootFile::open_url_with(
        &srv.https_url("/root_cached.root"),
        RemoteOptions::new()
            .without_proxy()
            .with_ca_dir(ca_dir_string())
            .with_block_cache_bytes(256 * 1024)
            .with_read_ahead_bytes(64 * 1024)
            .with_retry_delays(vec![]),
    )
    .unwrap();
    let rf_local =
        RootFile::open(LocalFile::open(fixture_path("stl_vectors.root")).unwrap()).unwrap();
    let t_rem = rf_root.tree_at("ntuple/Events").unwrap();
    let t_loc = rf_local.tree_at("ntuple/Events").unwrap();
    assert_eq!(t_rem.entries, t_loc.entries);
    let v_r = rf_root
        .read_range(t_rem.branch("jet_pt").unwrap(), 0, t_rem.entries)
        .unwrap();
    let v_l = rf_local
        .read_range(t_loc.branch("jet_pt").unwrap(), 0, t_loc.entries)
        .unwrap();
    assert_eq!(v_r.bytes, v_l.bytes);
    assert_eq!(v_r.counts, v_l.counts);
    assert!(rf_root.source().inner().block_cache_hits() > 0);
}

/// Loopback plain-HTTP server that replies with raw bytes returned by `answer(method, path, range)`
/// and immediately closes the connection.
struct ScriptedServer {
    addr: SocketAddr,
    stop: Arc<AtomicBool>,
    requests: Arc<AtomicUsize>,
}

impl ScriptedServer {
    fn start(answer: impl Fn(&str, &str, &str) -> Vec<u8> + Send + Sync + 'static) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let server = Self {
            addr: listener.local_addr().unwrap(),
            stop: Arc::new(AtomicBool::new(false)),
            requests: Arc::new(AtomicUsize::new(0)),
        };
        let (stop, requests) = (Arc::clone(&server.stop), Arc::clone(&server.requests));
        let answer = Arc::new(answer);
        std::thread::spawn(move || {
            for stream in listener.incoming().flatten() {
                if stop.load(Ordering::SeqCst) {
                    break;
                }
                let (answer, requests) = (Arc::clone(&answer), Arc::clone(&requests));
                std::thread::spawn(move || {
                    let mut lines = BufReader::new(&stream).lines().map_while(Result::ok);
                    let Some(request) = lines.next() else {
                        return;
                    };
                    let mut range = String::new();
                    for header in lines.take_while(|line| !line.is_empty()) {
                        if let Some(value) = header.strip_prefix("Range: ") {
                            range = value.to_owned();
                        }
                    }
                    let mut words = request.split(' ');
                    let (method, path) = (words.next().unwrap(), words.next().unwrap());
                    requests.fetch_add(1, Ordering::SeqCst);
                    let _ = (&stream).write_all(&answer(method, path, &range));
                });
            }
        });
        server
    }

    fn url(&self) -> String {
        format!("http://{}/f.root", self.addr)
    }

    fn requests(&self) -> usize {
        self.requests.load(Ordering::SeqCst)
    }
}

impl Drop for ScriptedServer {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        let _ = TcpStream::connect(self.addr);
    }
}

fn raw_answer(status: &str, headers: &str, body: &[u8]) -> Vec<u8> {
    let head = format!("HTTP/1.1 {status}\r\nConnection: close\r\n{headers}\r\n");
    [head.as_bytes(), body].concat()
}

/// Build an `HTTP 206` response with `body` and matching `Content-Length`.
fn partial_answer(content_range: &str, body: &[u8]) -> Vec<u8> {
    let headers = format!(
        "Content-Range: {content_range}\r\nContent-Length: {}\r\n",
        body.len()
    );
    raw_answer("206 Partial Content", &headers, body)
}

fn hostile_test_client(retries: usize) -> RemoteClient {
    let options = RemoteOptions::new()
        .without_proxy()
        .with_max_concurrency(1)
        .with_retry_delays(vec![Duration::ZERO; retries]);
    RemoteClient::new(options).unwrap()
}

/// Assert that `result` failed with the expected error variant (`changed == true` for [`Error::SourceChanged`]).
fn expect_failure<T>(name: &str, result: Result<T, Error>, changed: bool, message: &str) {
    let err = result.err().unwrap_or_else(|| panic!("{name}: succeeded"));
    let is_expected_kind = match err {
        Error::SourceChanged(_) => changed,
        Error::Remote(_) => !changed,
        _ => false,
    };
    assert!(is_expected_kind, "{name}: {err:?}");
    assert!(err.to_string().contains(message), "{name}: {err}");
}

#[test]
fn hostile_answers_to_a_single_range_are_never_taken_for_file_bytes() {
    let file: Vec<u8> = (0..100).collect();
    let part = &file[10..20];
    // Each case answers `Range: bytes=10-19` on a 100-byte file.
    let cases: [(&str, Vec<u8>, bool, &str); 19] = [
        (
            "short range",
            partial_answer("bytes 10-18/100", &file[10..19]),
            false,
            "mismatch",
        ),
        (
            "long range",
            partial_answer("bytes 10-20/100", &file[10..21]),
            false,
            "mismatch",
        ),
        (
            "shifted range",
            partial_answer("bytes 11-20/100", &file[11..21]),
            false,
            "mismatch",
        ),
        (
            "start of file",
            partial_answer("bytes 0-9/100", &file[..10]),
            false,
            "mismatch",
        ),
        (
            "a range of 2^64 bytes",
            partial_answer("bytes 0-18446744073709551615/*", part),
            false,
            "invalid Content-Range",
        ),
        (
            "a range of nearly 2^64 bytes",
            partial_answer("bytes 10-18446744073709551614/*", part),
            false,
            "mismatch",
        ),
        (
            "backward range",
            partial_answer("bytes 19-10/100", part),
            false,
            "invalid Content-Range",
        ),
        (
            "range past its total",
            partial_answer("bytes 10-19/19", part),
            false,
            "invalid Content-Range",
        ),
        (
            "grown file",
            partial_answer("bytes 10-19/101", part),
            true,
            "length changed",
        ),
        (
            "shrunk file",
            partial_answer("bytes 0-9/10", &file[..10]),
            true,
            "shrank",
        ),
        (
            "unsatisfied",
            partial_answer("bytes */100", part),
            false,
            "unsatisfied",
        ),
        (
            "unsatisfied, new length",
            partial_answer("bytes */7", part),
            true,
            "length changed",
        ),
        (
            "other unit",
            partial_answer("lines 10-19/100", part),
            false,
            "invalid Content-Range",
        ),
        (
            "no Content-Range",
            raw_answer("206 Partial Content", "Content-Length: 10\r\n", part),
            false,
            "missing Content-Range",
        ),
        (
            "cut body",
            raw_answer(
                "206 Partial Content",
                "Content-Range: bytes 10-19/100\r\nContent-Length: 10\r\n",
                &part[..9],
            ),
            false,
            "failed reading range",
        ),
        (
            "body shorter than its range",
            partial_answer("bytes 10-19/100", &part[..9]),
            false,
            "failed reading range",
        ),
        (
            "cut chunk",
            raw_answer(
                "206 Partial Content",
                "Content-Range: bytes 10-19/100\r\nTransfer-Encoding: chunked\r\n",
                b"a\r\n12345",
            ),
            false,
            "failed reading range",
        ),
        (
            "whole file",
            raw_answer("200 OK", "Content-Length: 100\r\n", &file),
            false,
            "server ignored Range header",
        ),
        (
            "part as HTTP 200",
            raw_answer("200 OK", "Content-Length: 10\r\n", part),
            false,
            "server ignored Range header",
        ),
    ];
    let client = hostile_test_client(0);
    for (name, answer, changed, message) in cases {
        let server = ScriptedServer::start(move |_, _, _| answer.clone());
        let source = client.open_with_len(&server.url(), 100).unwrap();
        let read = source.read_at(10, &mut [0; 10]);
        expect_failure(name, read, changed, message);
        assert_eq!(server.requests(), 1, "{name}");
        assert!(source.last_failure().is_some(), "{name}");
    }

    // Trailing bytes past the requested span are ignored, and unknown `*` totals are accepted.
    for range in ["bytes 10-19/100", "bytes 10-19/*", "BYTES  10 - 19 / 100"] {
        let answer = partial_answer(range, &file[10..60]);
        let server = ScriptedServer::start(move |_, _, _| answer.clone());
        let source = client.open_with_len(&server.url(), 100).unwrap();
        let mut read = [0; 10];
        source.read_at(10, &mut read).unwrap();
        assert_eq!(read, part, "{range}");
    }
}

#[test]
fn whole_file_http_200_must_have_the_length_of_the_opened_file() {
    let file: Vec<u8> = (0..100).collect();
    let longer = [&file[..], b"x"].concat();
    let length = |len: &str| format!("Content-Length: {len}\r\n");
    let cases: [(&str, Vec<u8>, bool, &str); 6] = [
        (
            "shorter",
            raw_answer("200 OK", &length("99"), &file[..99]),
            true,
            "length changed",
        ),
        (
            "longer",
            raw_answer("200 OK", &length("101"), &longer),
            true,
            "length changed",
        ),
        (
            "cut",
            raw_answer("200 OK", &length("100"), &file[..99]),
            false,
            "failed reading range",
        ),
        (
            "shorter, undeclared",
            raw_answer("200 OK", "", &file[..99]),
            false,
            "failed reading range",
        ),
        (
            "longer, undeclared",
            raw_answer("200 OK", "", &longer),
            true,
            "grew beyond",
        ),
        (
            "empty",
            raw_answer("200 OK", &length("0"), b""),
            true,
            "length changed",
        ),
    ];
    let client = hostile_test_client(0);
    for (name, answer, changed, message) in cases {
        let server = ScriptedServer::start(move |_, _, _| answer.clone());
        let source = client.open_with_len(&server.url(), 100).unwrap();
        expect_failure(name, source.read_at(0, &mut [0; 100]), changed, message);
    }
    for headers in [length("100"), String::new()] {
        let answer = raw_answer("200 OK", &headers, &file);
        let server = ScriptedServer::start(move |_, _, _| answer.clone());
        let source = client.open_with_len(&server.url(), 100).unwrap();
        let mut read = [0; 100];
        source.read_at(0, &mut read).unwrap();
        assert_eq!(read[..], file);
    }
}

#[test]
fn hostile_multipart_answers_fall_back_or_fail_but_never_return_wrong_bytes() {
    /// Expected outcome for a multi-range test case: either `Ok(expected_request_count)` or arguments for [`expect_failure`].
    type Expected = Result<usize, (bool, &'static str)>;
    const BOUNDARY: &str = "Content-Type: multipart/byteranges; boundary=B\r\n";
    let file: Vec<u8> = (0..100).collect();
    let part = |range: &str, bytes: &[u8]| {
        let head = format!("\r\n--B\r\nContent-Range: bytes {range}\r\n\r\n");
        [head.as_bytes(), bytes].concat()
    };
    let (first, second) = (
        part("10-19/100", &file[10..20]),
        part("50-54/100", &file[50..55]),
    );
    let end = b"\r\n--B--\r\n".to_vec();
    let body =
        |pieces: &[&Vec<u8>]| -> Vec<u8> { pieces.iter().copied().flatten().copied().collect() };
    let multipart = |body: Vec<u8>| raw_answer("206 Partial Content", BOUNDARY, &body);

    // Each case answers `Range: bytes=10-19,50-54` on a 100-byte file. `Ok(n)` verifies the ranges
    // are read accurately in `n` total requests (falling back to single-range GETs when `n > 1`).
    let cases: Vec<(&str, Vec<u8>, Expected)> = vec![
        ("as asked", multipart(body(&[&first, &second, &end])), Ok(1)),
        (
            "other order",
            multipart(body(&[&second, &first, &end])),
            Ok(1),
        ),
        (
            "a part twice",
            multipart(body(&[&first, &first, &second, &end])),
            Ok(1),
        ),
        (
            "one part around both",
            multipart(body(&[&part("5-60/100", &file[5..61]), &end])),
            Ok(1),
        ),
        (
            "unknown totals",
            multipart(body(&[
                &part("10-19/*", &file[10..20]),
                &part("50-54/*", &file[50..55]),
                &end,
            ])),
            Ok(1),
        ),
        ("a part missing", multipart(body(&[&first, &end])), Ok(3)),
        ("no parts", multipart(end.clone()), Ok(3)),
        (
            "a part cut in two",
            multipart(body(&[
                &part("10-14/100", &file[10..15]),
                &part("15-19/100", &file[15..20]),
                &second,
                &end,
            ])),
            Ok(3),
        ),
        (
            "a part one byte short",
            multipart(body(&[&part("10-19/100", &file[10..19]), &second, &end])),
            Ok(3),
        ),
        (
            "a part two bytes short",
            multipart(body(&[&part("10-19/100", &file[10..18]), &second, &end])),
            Ok(3),
        ),
        (
            "a part one byte long",
            multipart(body(&[&part("10-19/100", &file[10..21]), &second, &end])),
            Ok(3),
        ),
        (
            "the last part short",
            multipart(body(&[&first, &part("50-54/100", &file[50..54]), &end])),
            Ok(3),
        ),
        (
            "shifted parts",
            multipart(body(&[&part("11-20/100", &file[11..21]), &second, &end])),
            Ok(3),
        ),
        (
            "invalid part range",
            multipart(body(&[&part("19-10/100", &file[10..20]), &second, &end])),
            Ok(3),
        ),
        (
            "a part of 2^63 bytes",
            multipart(body(&[&part("0-9223372036854775807/*", b"x"), &end])),
            Ok(3),
        ),
        (
            "other boundary",
            multipart(b"\r\n--C\r\n\r\n".to_vec()),
            Ok(3),
        ),
        ("not multipart at all", multipart(file.clone()), Ok(3)),
        (
            "no final boundary",
            multipart(body(&[&first, &second])),
            Err((false, "truncated")),
        ),
        (
            "cut in a part",
            multipart(body(&[&first, &part("50-54/100", &file[50..52])])),
            Err((false, "truncated")),
        ),
        (
            "empty body",
            multipart(Vec::new()),
            Err((false, "truncated")),
        ),
        (
            "grown file",
            multipart(body(&[&part("10-19/101", &file[10..20]), &second, &end])),
            Err((true, "length changed")),
        ),
        (
            "one range around both",
            partial_answer("bytes 10-54/100", &file[10..55]),
            Ok(1),
        ),
        (
            "one range with the first only",
            partial_answer("bytes 10-19/100", &file[10..20]),
            Ok(3),
        ),
        (
            "one range, cut",
            partial_answer("bytes 10-54/100", &file[10..54]),
            Err((false, "truncated")),
        ),
        (
            "one range of a grown file",
            partial_answer("bytes 10-54/101", &file[10..55]),
            Err((true, "length changed")),
        ),
        (
            "one huge range",
            partial_answer("bytes 0-99999999/*", b"x"),
            Ok(3),
        ),
        (
            "one invalid range",
            partial_answer("bytes 54-10/100", &file[10..55]),
            Err((false, "invalid Content-Range")),
        ),
        (
            "HTTP 200",
            raw_answer("200 OK", "Content-Length: 100\r\n", &file),
            Ok(3),
        ),
        (
            "HTTP 200 of a grown file",
            raw_answer("200 OK", "Content-Length: 101\r\n", &file),
            Err((true, "length changed")),
        ),
        (
            "HTTP 416 with the length",
            raw_answer("416 No", "Content-Range: bytes */100\r\n", b""),
            Ok(3),
        ),
        (
            "HTTP 416 with another length",
            raw_answer("416 No", "Content-Range: bytes */9\r\n", b""),
            Err((true, "length changed")),
        ),
    ];
    let client = {
        let options = RemoteOptions::new()
            .without_proxy()
            .with_max_concurrency(1)
            .with_join_gap(0)
            .with_retry_delays(Vec::new());
        RemoteClient::new(options).unwrap()
    };
    for (name, answer, expected) in cases {
        let served = file.clone();
        let server = ScriptedServer::start(move |_, _, range| match range {
            "bytes=10-19,50-54" => answer.clone(),
            "bytes=10-19" => partial_answer("bytes 10-19/100", &served[10..20]),
            "bytes=50-54" => partial_answer("bytes 50-54/100", &served[50..55]),
            other => panic!("unexpected {other}"),
        });
        let source = client.open_with_len(&server.url(), 100).unwrap();
        let read = source.read_ranges(&[(10, 10), (50, 5)]);
        match expected {
            Ok(requests) => {
                let read = read.unwrap_or_else(|err| panic!("{name}: {err}"));
                assert_eq!(read, [&file[10..20], &file[50..55]], "{name}");
                assert_eq!(server.requests(), requests, "{name}");
                assert_eq!(
                    source.multipart_fallbacks(),
                    u64::from(requests > 1),
                    "{name}"
                );
            }
            Err((changed, message)) => {
                expect_failure(name, read, changed, message);
                assert_eq!(server.requests(), 1, "{name}");
            }
        }
    }
}

#[test]
fn redirect_loops_end_after_four_hops_and_a_cut_body_is_retried() {
    // Test self-redirect, unbounded redirect chain, and 2-node redirect cycle.
    let to_itself = ScriptedServer::start(|_, path, _| {
        raw_answer("302 Found", &format!("Location: {path}\r\n"), b"")
    });
    let ever_further = ScriptedServer::start(|_, path, _| {
        raw_answer(
            "307 Temporary Redirect",
            &format!("Location: {path}/x\r\n"),
            b"",
        )
    });
    let other = Arc::new(Mutex::new(String::new()));
    let location = Arc::clone(&other);
    let ping = ScriptedServer::start(move |_, _, _| {
        let url = location.lock().unwrap().clone();
        raw_answer(
            "301 Moved Permanently",
            &format!("Location: {url}\r\n"),
            b"",
        )
    });
    let back = ping.url();
    let pong = ScriptedServer::start(move |_, _, _| {
        raw_answer(
            "308 Permanent Redirect",
            &format!("Location: {back}\r\n"),
            b"",
        )
    });
    *other.lock().unwrap() = pong.url();

    let message = "storage redirected more than 4 times";
    for retries in [0, 1] {
        let client = hostile_test_client(retries);
        let expected = 5 * (retries + 1);
        for (name, server) in [("to itself", &to_itself), ("ever further", &ever_further)] {
            let before = server.requests();
            expect_failure(name, client.open(&server.url()), false, message);
            assert_eq!(server.requests() - before, expected, "{name}");
        }
        let before = ping.requests() + pong.requests();
        expect_failure("ping-pong", client.head(&ping.url()), false, message);
        assert_eq!(ping.requests() + pong.requests() - before, expected);
    }

    // Verify mid-body connection resets are retried up to the configured retry limit.
    let tries = AtomicUsize::new(0);
    let flaky = ScriptedServer::start(move |_, _, _| {
        let body: &[u8] = if tries.fetch_add(1, Ordering::SeqCst) % 3 < 2 {
            b"ab"
        } else {
            b"abcd"
        };
        let headers = "Content-Range: bytes 4-7/9\r\nContent-Length: 4\r\n";
        raw_answer("206 Partial Content", headers, body)
    });
    let mut read = [0; 4];
    let source = hostile_test_client(2)
        .open_with_len(&flaky.url(), 9)
        .unwrap();
    source.read_at(4, &mut read).unwrap();
    assert_eq!((&read, flaky.requests()), (b"abcd", 3));
    let source = hostile_test_client(1)
        .open_with_len(&flaky.url(), 9)
        .unwrap();
    expect_failure(
        "cut twice",
        source.read_at(4, &mut read),
        false,
        "failed reading range",
    );
}

#[test]
fn hostile_retry_after_dates_and_unbounded_operation_timeouts_do_not_panic() {
    let tries = AtomicUsize::new(0);
    let server = ScriptedServer::start(move |_, _, _| {
        let year = ["9223372036854775807", "-9223372036854775808"];
        match year.get(tries.fetch_add(1, Ordering::SeqCst)) {
            Some(year) => {
                let retry_after = format!("Retry-After: Thu, 01 Jan {year} 00:00:00 GMT\r\n");
                raw_answer("503 Service Unavailable", &retry_after, b"")
            }
            None => raw_answer("200 OK", "Content-Length: 9\r\n", b""),
        }
    });
    let options = RemoteOptions::new()
        .without_proxy()
        .with_retry_delays(vec![Duration::ZERO; 2])
        .with_operation_timeout(Duration::MAX);
    let client = RemoteClient::new(options).unwrap();
    assert_eq!(client.open(&server.url()).unwrap().len(), 9);
    assert_eq!(server.requests(), 3);
}
