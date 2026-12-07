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
    resolve_url, sanitize_url, AnySource, HeadInfo, RemoteClient, RemoteEvent, RemoteFailure,
    RemoteFile, RemoteOptions,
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
enum MultiMode {
    /// Serve standard RFC 7233 `multipart/byteranges` (with optional max spans cap -> 400).
    Multipart {
        max_spans: Option<usize>,
        reverse_parts: bool,
    },
    /// Coalesce all requested spans into a single `206` part (optionally padded to trigger TooWide).
    SingleCoalesced { pad_extra: usize },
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
    require_client_cert_http: Arc<AtomicBool>,
    fail_first_n: Arc<AtomicUsize>,
    fail_status: Arc<AtomicUsize>,
    truncate_multipart_first_n: Arc<AtomicUsize>,
    redirect_to: Arc<Mutex<Option<String>>>,
    redirect_raw: Arc<Mutex<Option<(u16, String)>>>,
    propfind_xml: Arc<Mutex<Option<String>>>,
    seen_auth_headers: Arc<Mutex<Vec<String>>>,
    seen_depths: Arc<Mutex<Vec<String>>>,
    seen_bodies: Arc<Mutex<Vec<String>>>,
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
    state: ServerConfigState,
}

impl Drop for TestHttpsServer {
    fn drop(&mut self) {
        self.state.stop.store(true, Ordering::SeqCst);
        let _ = TcpStream::connect(self.addr);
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

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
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
            require_client_cert_http: Arc::new(AtomicBool::new(false)),
            fail_first_n: Arc::new(AtomicUsize::new(0)),
            fail_status: Arc::new(AtomicUsize::new(503)),
            truncate_multipart_first_n: Arc::new(AtomicUsize::new(0)),
            redirect_to: Arc::new(Mutex::new(None)),
            redirect_raw: Arc::new(Mutex::new(None)),
            propfind_xml: Arc::new(Mutex::new(None)),
            seen_auth_headers: Arc::new(Mutex::new(Vec::new())),
            seen_depths: Arc::new(Mutex::new(Vec::new())),
            seen_bodies: Arc::new(Mutex::new(Vec::new())),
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
        std::thread::spawn(move || {
            for stream in listener.incoming().flatten() {
                if srv_state.stop.load(Ordering::SeqCst) {
                    break;
                }
                let tls_cfg = Arc::clone(&tls_cfg);
                let st = srv_state.clone();
                std::thread::spawn(move || handle_tls_conn(stream, tls_cfg, st));
            }
        });

        Self { addr, state }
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
        let mut req_line = String::new();
        {
            let mut br = BufReader::new(&mut tls);
            if br.read_line(&mut req_line).unwrap_or(0) == 0 {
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
            if let Some(b) = req_body {
                state.seen_bodies.lock().unwrap().push(b);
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

            // Optional transient failures on first N requests.
            let prev = state
                .fail_first_n
                .fetch_update(Ordering::SeqCst, Ordering::SeqCst, |v| v.checked_sub(1));
            if prev.is_ok() {
                let code = state.fail_status.load(Ordering::SeqCst);
                let resp = format!(
                    "HTTP/1.1 {code} Transient\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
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

            if method == "HEAD" {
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
                let resp = format!(
                    "HTTP/1.1 200 OK\r\n{cl_line}Accept-Ranges: bytes\r\nDigest: adler32=00cafe42\r\nConnection: keep-alive\r\n\r\n"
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
                            let prefix = format!(
                                "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes {start}-{end}/{}\r\n",
                                data.len()
                            );
                            if write_http_body(&mut tls, &prefix, slice, chunked).is_err() {
                                return;
                            }
                            continue;
                        }
                        SingleRangeMode::CaseInsensitiveBytes => {
                            let prefix = format!(
                                "HTTP/1.1 206 Partial Content\r\nContent-Range: Bytes {start}-{end}/{}\r\n",
                                data.len()
                            );
                            if write_http_body(&mut tls, &prefix, slice, chunked).is_err() {
                                return;
                            }
                            continue;
                        }
                        SingleRangeMode::IgnoreRange200 => {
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
                    }
                }

                // Multi-range GET!
                state.multipart_requests.fetch_add(1, Ordering::SeqCst);
                let send_multipart = |tls: &mut rustls::StreamOwned<
                    rustls::ServerConnection,
                    TcpStream,
                >,
                                      spans: Vec<(usize, usize)>,
                                      truncate_closing: bool|
                 -> std::io::Result<bool> {
                    let boundary = "HEP_ROOT_TEST_BOUNDARY";
                    let mut body = Vec::new();
                    for (start, end) in spans {
                        let part_hdr = format!(
                                "\r\n--{boundary}\r\nContent-Type: application/octet-stream\r\nContent-Range: bytes {start}-{end}/{}\r\n\r\n",
                                data.len()
                            );
                        body.extend_from_slice(part_hdr.as_bytes());
                        body.extend_from_slice(&data[start..=end]);
                    }
                    if truncate_closing {
                        // Clean EOF without closing `--boundary--` line!
                        let hdr = format!(
                                "HTTP/1.1 206 Partial Content\r\nContent-Type: multipart/byteranges; boundary={boundary}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                                body.len()
                            );
                        tls.write_all(hdr.as_bytes())?;
                        tls.write_all(&body)?;
                        tls.flush()?;
                        return Ok(false);
                    }
                    body.extend_from_slice(format!("\r\n--{boundary}--\r\n").as_bytes());
                    let prefix = format!(
                            "HTTP/1.1 206 Partial Content\r\nContent-Type: multipart/byteranges; boundary={boundary}\r\n"
                        );
                    write_http_body(tls, &prefix, &body, chunked)?;
                    Ok(true)
                };

                let send_coalesced = |tls: &mut rustls::StreamOwned<
                    rustls::ServerConnection,
                    TcpStream,
                >,
                                      spans: &[(usize, usize)],
                                      pad_extra: usize|
                 -> std::io::Result<()> {
                    let min_start = spans.iter().map(|&(s, _)| s).min().unwrap();
                    let max_end = spans.iter().map(|&(_, e)| e).max().unwrap();
                    let mut body = data[min_start..=max_end].to_vec();
                    if pad_extra > 0 {
                        body.resize(body.len() + pad_extra, 0);
                    }
                    let reported_end = min_start + body.len() - 1;
                    let total = data.len().max(reported_end + 1);
                    let prefix = format!(
                            "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes {min_start}-{reported_end}/{total}\r\n"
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
                        match send_multipart(&mut tls, spans, trunc) {
                            Ok(true) => {}
                            _ => return,
                        }
                    }
                    MultiMode::SingleCoalesced { pad_extra } => {
                        if send_coalesced(&mut tls, &spans, pad_extra).is_err() {
                            return;
                        }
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
                            if send_coalesced(&mut tls, &spans, 2 * 1024 * 1024).is_err() {
                                return;
                            }
                        } else if spans.len() > max_spans_high {
                            let resp = b"HTTP/1.1 400 Bad Request\r\nContent-Length: 0\r\nConnection: keep-alive\r\n\r\n";
                            if tls.write_all(resp).and_then(|()| tls.flush()).is_err() {
                                return;
                            }
                            continue;
                        } else {
                            match send_multipart(&mut tls, spans, false) {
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
                        match send_multipart(&mut tls, spans, false) {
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
