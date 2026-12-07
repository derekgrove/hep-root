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
    resolve_url, sanitize_url, AnySource, RemoteClient, RemoteFile, RemoteOptions,
};
use hep_root::{
    chain_to_rntuple_file_with_remote, merge_files_with_remote, tree_to_rntuple_file_with_remote,
    ByteSource, ConvertOptions, LocalFile, MergeOptions, RNTupleChain, RootFile, TreeChain,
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
            || intermediates.iter().any(|c| c.as_ref() == self.expected_ee_der.as_slice());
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
    Multipart { max_spans: Option<usize>, reverse_parts: bool },
    /// Coalesce all requested spans into a single `206` part (optionally padded to trigger TooWide).
    SingleCoalesced { pad_extra: usize },
    /// Ignore multi-range and reply `200` (triggers client single-range fallback).
    Unsupported200,
}

#[derive(Clone)]
struct ServerConfigState {
    files: Arc<Mutex<HashMap<String, Vec<u8>>>>,
    multi_mode: Arc<Mutex<MultiMode>>,
    reject_head_405: Arc<AtomicBool>,
    require_client_cert_http: Arc<AtomicBool>,
    fail_first_n: Arc<AtomicUsize>,
    fail_status: Arc<AtomicUsize>,
    redirect_to: Arc<Mutex<Option<String>>>,
    seen_auth_headers: Arc<Mutex<Vec<String>>>,
    saw_client_cert: Arc<AtomicBool>,
    saw_valid_proxy_chain: Arc<AtomicBool>,
    requests: Arc<AtomicUsize>,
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
            reject_head_405: Arc::new(AtomicBool::new(false)),
            require_client_cert_http: Arc::new(AtomicBool::new(false)),
            fail_first_n: Arc::new(AtomicUsize::new(0)),
            fail_status: Arc::new(AtomicUsize::new(503)),
            redirect_to: Arc::new(Mutex::new(None)),
            seen_auth_headers: Arc::new(Mutex::new(Vec::new())),
            saw_client_cert,
            saw_valid_proxy_chain,
            requests: Arc::new(AtomicUsize::new(0)),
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
        self.state.files.lock().unwrap().insert(path.to_owned(), bytes);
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

fn handle_tls_conn(
    stream: TcpStream,
    tls_cfg: Arc<rustls::ServerConfig>,
    state: ServerConfigState,
) {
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

            if let Some(auth) = headers.get("authorization") {
                state.seen_auth_headers.lock().unwrap().push(auth.clone());
            }

            // Optional redirect mode.
            if let Some(target_origin) = state.redirect_to.lock().unwrap().clone() {
                let loc = format!("{target_origin}{raw_target}");
                let resp = format!(
                    "HTTP/1.1 307 Temporary Redirect\r\nLocation: {loc}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                );
                let _ = tls.write_all(resp.as_bytes()).and_then(|()| tls.flush());
                return;
            }

            // Optional HTTP-layer mTLS enforcement (allows testing 403/401 diagnostics cleanly).
            if state.require_client_cert_http.load(Ordering::SeqCst) && !has_peer_cert {
                let resp = b"HTTP/1.1 403 Forbidden\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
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

            let data = state.files.lock().unwrap().get(path).cloned();
            let Some(data) = data else {
                let resp = b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
                let _ = tls.write_all(resp).and_then(|()| tls.flush());
                return;
            };

            if method == "HEAD" {
                if state.reject_head_405.load(Ordering::SeqCst) {
                    let resp = b"HTTP/1.1 405 Method Not Allowed\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
                    let _ = tls.write_all(resp).and_then(|()| tls.flush());
                    return;
                }
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nAccept-Ranges: bytes\r\nDigest: adler32=00cafe42\r\nConnection: keep-alive\r\n\r\n",
                    data.len()
                );
                if tls.write_all(resp.as_bytes()).and_then(|()| tls.flush()).is_err() {
                    return;
                }
                continue;
            }

            if method != "GET" {
                let resp = b"HTTP/1.1 405 Method Not Allowed\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
                let _ = tls.write_all(resp).and_then(|()| tls.flush());
                return;
            }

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
                    let hdr = format!(
                        "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes {start}-{end}/{}\r\nContent-Length: {}\r\nConnection: keep-alive\r\n\r\n",
                        data.len(),
                        slice.len()
                    );
                    if tls
                        .write_all(hdr.as_bytes())
                        .and_then(|()| tls.write_all(slice))
                        .and_then(|()| tls.flush())
                        .is_err()
                    {
                        return;
                    }
                    continue;
                }

                // Multi-range GET!
                state.multipart_requests.fetch_add(1, Ordering::SeqCst);
                let mode = state.multi_mode.lock().unwrap().clone();
                match mode {
                    MultiMode::Multipart { max_spans, reverse_parts } => {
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
                        body.extend_from_slice(format!("\r\n--{boundary}--\r\n").as_bytes());
                        let hdr = format!(
                            "HTTP/1.1 206 Partial Content\r\nContent-Type: multipart/byteranges; boundary={boundary}\r\nContent-Length: {}\r\nConnection: keep-alive\r\n\r\n",
                            body.len()
                        );
                        if tls
                            .write_all(hdr.as_bytes())
                            .and_then(|()| tls.write_all(&body))
                            .and_then(|()| tls.flush())
                            .is_err()
                        {
                            return;
                        }
                    }
                    MultiMode::SingleCoalesced { pad_extra } => {
                        let min_start = spans.iter().map(|&(s, _)| s).min().unwrap();
                        let max_end = spans.iter().map(|&(_, e)| e).max().unwrap();
                        let mut body = data[min_start..=max_end].to_vec();
                        if pad_extra > 0 {
                            body.resize(body.len() + pad_extra, 0);
                        }
                        let reported_end = min_start + body.len() - 1;
                        let total = data.len().max(reported_end + 1);
                        let hdr = format!(
                            "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes {min_start}-{reported_end}/{total}\r\nContent-Length: {}\r\nConnection: keep-alive\r\n\r\n",
                            body.len()
                        );
                        if tls
                            .write_all(hdr.as_bytes())
                            .and_then(|()| tls.write_all(&body))
                            .and_then(|()| tls.flush())
                            .is_err()
                        {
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
                }
                continue;
            }

            let hdr = format!(
                "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: keep-alive\r\n\r\n",
                data.len()
            );
            if tls
                .write_all(hdr.as_bytes())
                .and_then(|()| tls.write_all(&data))
                .and_then(|()| tls.flush())
                .is_err()
            {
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

    let rf_local = RootFile::open(LocalFile::open(fixture_path("stl_vectors.root")).unwrap()).unwrap();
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
    let rf_rnt_loc = RootFile::open(LocalFile::open(fixture_path("rntuple_types.root")).unwrap()).unwrap();
    let nt_l = rf_rnt_loc.rntuple_at("types").unwrap();
    assert_eq!(nt_r.entries, nt_l.entries);
    let first_field = nt_r.top_fields()[0].name.clone();
    assert_eq!(
        rf_davs.read_field(&nt_r, &first_field, 0, nt_r.entries).unwrap(),
        rf_rnt_loc.read_field(&nt_l, &first_field, 0, nt_l.entries).unwrap()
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
    srv.state.require_client_cert_http.store(true, Ordering::SeqCst);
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
    assert!(t0.elapsed() < Duration::from_secs(2), "should not retry 403 without proxy");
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
    let exp_err = RemoteClient::new(exp_opts).err().expect("explicit expired proxy must fail");
    assert!(exp_err.to_string().contains("expired"), "{exp_err}");

    // 4. Mandatory TLS-level client-cert enforcement also accepts RFC 3820 proxy!
    let strict_srv = TestHttpsServer::start(true);
    strict_srv.put_vector("/strict.root", "roofit-6.38.root");
    let strict_opts = RemoteOptions::new()
        .with_proxy(valid_proxy.to_string_lossy().into_owned())
        .with_ca_dir(ca_dir_string())
        .with_retry_delays(vec![]);
    let strict_rf = RootFile::open_url_with(&strict_srv.https_url("/strict.root"), strict_opts).unwrap();
    assert!(strict_srv.state.saw_valid_proxy_chain.load(Ordering::SeqCst));
    assert_eq!(strict_rf.fit_result_at("fit").unwrap().status, 0);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn multipart_byteranges_step_down_coalesced_and_fallback_modes() {
    let srv = TestHttpsServer::start(false);
    let payload: Vec<u8> = (0..128_000u32).map(|i| (i.wrapping_mul(31) & 0xFF) as u8).collect();
    srv.put_file("/blob.bin", payload.clone());

    let ranges: Vec<(u64, usize)> = (0..20)
        .map(|i| (i * 5_000 + 17, 250))
        .collect();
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
    assert_eq!(rf.requests() - before, 1, "20 ranges should complete in 1 multipart request");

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
    *door.state.redirect_to.lock().unwrap() = Some(format!("https://127.0.0.1:{}", disk.addr.port()));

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
    let rf_retry = RootFile::open_url_with(&retry_srv.https_url("/retry.root"), opts.clone()).unwrap();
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
    assert!(t0.elapsed() < Duration::from_secs(2), "plain-HTTP redirect must fail fast");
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
            ("x".into(), hep_root::write::Column::F64(vec![1.0, 2.0, 3.0, 4.0])),
            ("n".into(), hep_root::write::Column::I32(vec![10, 20, 30, 40])),
        ],
    );
    fw.add_tree("", &fast_tree).unwrap();
    fw.finish().unwrap();
    srv.put_file("/fast1.root", std::fs::read(dir.join("fast_src.root")).unwrap());
    srv.put_file("/fast2.root", std::fs::read(dir.join("fast_src.root")).unwrap());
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
    assert_eq!(report.trees_fast_copied, 1, "raw compressed-basket copy should work over HTTPS");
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
    assert_eq!(any_local.len(), std::fs::metadata(&merged_path).unwrap().len());
    let any_remote = AnySource::open_with(&u1, &RemoteClient::new(remote_opts).unwrap()).unwrap();
    assert_eq!(any_remote.len(), std::fs::metadata(fixture_path("codecs-lz4.root")).unwrap().len());

    // Sanity check resolve_url & sanitize_url re-exports.
    let res = resolve_url("root://cmseos.fnal.gov//store/a.root", None).unwrap();
    assert_eq!(res.url, "https://cmseos.fnal.gov:9000/store/a.root");
    assert_eq!(sanitize_url(&srv.ip_https_url("/a.root?sig=xyz")), srv.ip_https_url("/a.root"));

    let _ = std::fs::remove_dir_all(&dir);
}
