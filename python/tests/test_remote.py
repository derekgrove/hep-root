"""Tests for native GIL-free WLCG/HTTPS/DAVS/root:// remote I/O in hep_root."""

from __future__ import annotations

import http.server
import io
import os
import socketserver
import ssl
import tempfile
import threading
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

import hep_root
from hep_root import cli

VECTORS = Path(__file__).resolve().parents[2] / "tests" / "vectors"
TLS_DIR = VECTORS / "remote_tls"
CA_DIR = str(TLS_DIR / "ca")

try:
    import pyarrow.parquet as pq
except ImportError:
    pq = None


class _RangeRequestHandler(http.server.BaseHTTPRequestHandler):
    files: dict[str, bytes] = {}
    multipart_hits: int = 0

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        return

    def _lookup(self) -> bytes | None:
        path = self.path.split("?", 1)[0]
        return self.files.get(path)

    def do_HEAD(self) -> None:
        data = self._lookup()
        if data is None:
            self.send_response(404)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        self.send_response(200)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Accept-Ranges", "bytes")
        self.end_headers()

    def do_GET(self) -> None:
        data = self._lookup()
        if data is None:
            self.send_response(404)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        rng = self.headers.get("Range")
        if rng and rng.startswith("bytes="):
            specs = [p.strip() for p in rng[len("bytes=") :].split(",") if p.strip()]
            spans: list[tuple[int, int]] = []
            for sp in specs:
                a_s, b_s = sp.split("-", 1)
                a, b = int(a_s), int(b_s)
                if a > b or b >= len(data):
                    self.send_response(416)
                    self.send_header("Content-Range", f"bytes */{len(data)}")
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                spans.append((a, b))
            if len(spans) == 1:
                a, b = spans[0]
                chunk = data[a : b + 1]
                self.send_response(206)
                self.send_header("Content-Range", f"bytes {a}-{b}/{len(data)}")
                self.send_header("Content-Length", str(len(chunk)))
                self.end_headers()
                self.wfile.write(chunk)
                return
            type(self).multipart_hits += 1
            boundary = "PY_HEP_ROOT_BOUNDARY"
            body = bytearray()
            for a, b in spans:
                body.extend(
                    f"\r\n--{boundary}\r\n"
                    f"Content-Type: application/octet-stream\r\n"
                    f"Content-Range: bytes {a}-{b}/{len(data)}\r\n\r\n".encode("ascii")
                )
                body.extend(data[a : b + 1])
            body.extend(f"\r\n--{boundary}--\r\n".encode("ascii"))
            self.send_response(206)
            self.send_header("Content-Type", f"multipart/byteranges; boundary={boundary}")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        self.send_response(200)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


class _ThreadedHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True


def _start_server(files: dict[str, bytes], *, use_tls: bool) -> tuple[_ThreadedHTTPServer, type[_RangeRequestHandler]]:
    class Handler(_RangeRequestHandler):
        pass

    Handler.files = dict(files)
    Handler.multipart_hits = 0
    server = _ThreadedHTTPServer(("127.0.0.1", 0), Handler)
    if use_tls:
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ctx.load_cert_chain(certfile=str(TLS_DIR / "server.pem"), keyfile=str(TLS_DIR / "server.key"))
        server.socket = ctx.wrap_socket(server.socket, server_side=True)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, Handler


class RemoteNativeTests(unittest.TestCase):
    def test_resolve_url_and_proxy_status(self) -> None:
        fnal = hep_root.resolve_url("root://cmseos.fnal.gov//store/user/alice/events.root")
        self.assertEqual(fnal["scheme"], "root")
        self.assertEqual(fnal["url"], "https://cmseos.fnal.gov:9000/store/user/alice/events.root")
        self.assertEqual(fnal["site"], "fnal.gov")
        self.assertTrue(fnal["is_wlcg_door"])

        opendata = hep_root.resolve_url("root://eospublic.cern.ch//eos/opendata/cms/DY.root")
        self.assertEqual(opendata["url"], "https://eospublic.cern.ch:443/eos/opendata/cms/DY.root")

        overridden = hep_root.resolve_url(
            "root://custom.invalid//store/a.root", door="https://localhost:8443"
        )
        self.assertEqual(overridden["url"], "https://localhost:8443/store/a.root")

        with self.assertRaises(NotImplementedError):
            hep_root.resolve_url("root://cms-xrd-global.cern.ch//store/mc/a.root")

        st = hep_root.proxy_status("/nonexistent/hep_root_missing_proxy.pem")
        self.assertIsInstance(st, hep_root.ProxyStatus)
        self.assertEqual(st.state, "missing")
        self.assertFalse(st.usable)

    def test_https_davs_and_root_door_override_open_and_pipelines(self) -> None:
        files = {
            "/stl.root": (VECTORS / "stl_vectors.root").read_bytes(),
            "/codecs.root": (VECTORS / "codecs-lz4.root").read_bytes(),
            "/rntuple.root": (VECTORS / "rntuple_types.root").read_bytes(),
            "/roofit.root": (VECTORS / "roofit-6.38.root").read_bytes(),
        }
        server, _ = _start_server(files, use_tls=True)
        port = server.server_address[1]
        base_https = f"https://localhost:{port}"
        base_davs = f"davs://localhost:{port}"
        opts = {"ca_dir": CA_DIR, "use_proxy": False, "retries": 0}
        try:
            # 1. Native GIL-free HTTPS open with token stripping.
            with hep_root.open(f"{base_https}/stl.root?sig=secret_token", storage_options=opts) as rf:
                self.assertNotIn("secret_token", rf.path)
                remote_pt = rf.tree("ntuple/Events").array("jet_pt")
            with hep_root.open(VECTORS / "stl_vectors.root") as lf:
                local_pt = lf.tree("ntuple/Events").array("jet_pt")
            np.testing.assert_array_equal(remote_pt.offsets, local_pt.offsets)
            np.testing.assert_array_equal(remote_pt.values, local_pt.values)

            # 2. davs:// open reading RNTuple.
            with hep_root.open(f"{base_davs}/rntuple.root", storage_options=opts) as rf:
                nt = rf.rntuple("types")
                self.assertEqual(nt.entries, 30)
                first = nt.top_fields[0]
                remote_col = nt.array(first)
            with hep_root.open(VECTORS / "rntuple_types.root") as lf:
                local_col = lf.rntuple("types").array(first)
            np.testing.assert_array_equal(remote_col, local_col)

            # 3. root:// with door override reading RooFitResult.
            root_opts = {**opts, "door": base_https}
            with hep_root.open("root://cmseos.fnal.gov//roofit.root", storage_options=root_opts) as rf:
                fit = rf.fit_result("fit")
                self.assertEqual(fit.status, 0)

            # 4. TreeChain & RNTupleChain over remote HTTPS URLs.
            tchain = hep_root.TreeChain(
                [f"{base_https}/codecs.root", f"{base_https}/codecs.root"],
                "Events",
                storage_options=opts,
            )
            self.assertEqual(tchain.entries, 14)
            self.assertEqual(len(tchain.array("f4")), 14)

            rchain = hep_root.RNTupleChain(
                [f"{base_https}/rntuple.root", f"{base_https}/rntuple.root"],
                "types",
                storage_options=opts,
            )
            self.assertEqual(rchain.entries, 60)

            # 5. merge, tree_to_rntuple, and rntuple_to_parquet directly from remote HTTPS URLs!
            with tempfile.TemporaryDirectory() as td:
                merged_out = Path(td) / "merged.root"
                rep = hep_root.merge(
                    [f"{base_https}/codecs.root", f"{base_https}/codecs.root"],
                    merged_out,
                    storage_options=opts,
                )
                self.assertEqual(rep.files_merged, 2)
                with hep_root.open(merged_out) as mf:
                    self.assertEqual(mf.tree("Events").entries, 14)

                rnt_out = Path(td) / "from_remote.root"
                crep = hep_root.tree_to_rntuple(
                    [f"{base_https}/codecs.root", f"{base_https}/codecs.root"],
                    "Events",
                    rnt_out,
                    storage_options=opts,
                )
                self.assertEqual(crep.entries, 14)

                if pq is not None:
                    pq_out = Path(td) / "remote_rnt.parquet"
                    n_rows = hep_root.rntuple_to_parquet(
                        f"{base_https}/rntuple.root",
                        "types",
                        pq_out,
                        fields=[first],
                        storage_options=opts,
                    )
                    self.assertEqual(n_rows, 30)
                    tbl = pq.read_table(pq_out)
                    self.assertEqual(tbl.num_rows, 30)
        finally:
            server.shutdown()
            server.server_close()

    def test_cli_remote_http_and_url_spec_parsing(self) -> None:
        self.assertEqual(
            cli._split_spec("root://cmseos.fnal.gov:1094//store/a.root:dir/Events", require_key=True),
            ("root://cmseos.fnal.gov:1094//store/a.root", "dir/Events"),
        )
        with self.assertRaises(ValueError):
            cli._split_spec("root://cmseos.fnal.gov:1094//store/a.root", require_key=True)

        files = {
            "/codecs.root": (VECTORS / "codecs-lz4.root").read_bytes(),
            "/roofit.root": (VECTORS / "roofit-6.38.root").read_bytes(),
        }
        server, _ = _start_server(files, use_tls=False)
        port = server.server_address[1]
        base = f"http://127.0.0.1:{port}"
        try:
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli.main(["ls", f"{base}/codecs.root"])
            self.assertEqual(rc, 0)
            self.assertIn("Events;1", buf.getvalue())

            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli.main(["fit", f"{base}/roofit.root", "fit"])
            self.assertEqual(rc, 0)
            self.assertIn("0 (converged)", buf.getvalue())

            with tempfile.TemporaryDirectory() as td:
                merged = Path(td) / "cli_merged.root"
                buf = io.StringIO()
                with redirect_stdout(buf):
                    rc = cli.main(["merge", str(merged), f"{base}/codecs.root", f"{base}/codecs.root"])
                self.assertEqual(rc, 0)
                with hep_root.open(merged) as mf:
                    self.assertEqual(mf.tree("Events").entries, 14)

                rnt = Path(td) / "cli_rnt.root"
                buf = io.StringIO()
                with redirect_stdout(buf):
                    rc = cli.main(["to-rntuple", f"{base}/codecs.root:Events", str(rnt)])
                self.assertEqual(rc, 0)
                with hep_root.open(rnt) as rf:
                    self.assertEqual(rf.rntuple("Events").entries, 7)

            # CLI proxy command runs cleanly (exit 0 if valid proxy exists, 1 if missing).
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli.main(["proxy", "/nonexistent/hep_root_cli_proxy.pem"])
            self.assertEqual(rc, 1)
            self.assertIn("state:    missing", buf.getvalue())
        finally:
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    unittest.main()
