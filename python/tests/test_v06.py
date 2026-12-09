"""Comprehensive v0.6.0 test suite for the Python `hep-root` package.

Exercises:
- In-memory (`bytes`, `bytearray`, `memoryview`), file-like (`BytesIO`, binary file),
  custom `read_ranges`/`cat_ranges`, local HTTP partial-range server, and optional `fsspec`;
- Deeper RooFit/RooStats (`RooDataHist`, `RooDataSet`, `RooHistPdf`, `RooFormulaVar`,
  `ModelConfig`, `HypoTestResult`, `HypoTestInverterResult`, and `Workspace.diff`);
- Pure-Rust `hadd`-style `merge` (fast basket copy, re-encode, metadata conflict);
- `tree_to_rntuple` (single & multi-file, `RVec`, skip unsupported) and optional Parquet
  round-trips (`rntuple_to_parquet` / `parquet_to_rntuple`);
- Parallel decompression threads (`threads=1` vs `threads=4`) on `RootFile`, `TreeChain`,
  and `RNTupleChain`;
- `FileUpdater` & `FileWriter` parity (`write_profile` 1D/2D/3D, `write_graph`, `write_named`);
- Full `hep_root.cli` coverage across `--version` and all 6 subcommands.
"""

from __future__ import annotations

import contextlib
import http.server
import io
import math
import os
import re
import shutil
import socketserver
import tempfile
import threading
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np

import hep_root
import hep_root.cli

VECTORS = Path(__file__).resolve().parents[2] / "tests" / "vectors"

try:
    import pyarrow as pa
    import pyarrow.parquet as pq
except ImportError:
    pa = None
    pq = None

try:
    import fsspec
except ImportError:
    fsspec = None


class _RangeHTTPRequestHandler(http.server.BaseHTTPRequestHandler):
    """Minimal HTTP/1.1 Range-capable static file handler for testing partial HTTP reads."""

    file_bytes: bytes = b""
    reject_head: bool = False
    range_requests: list[tuple[int, int]] = []

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return None

    def do_HEAD(self) -> None:  # noqa: N802
        if self.reject_head:
            self.send_response(405)
            self.end_headers()
            return
        self.send_response(200)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(len(self.file_bytes)))
        self.end_headers()

    def do_GET(self) -> None:  # noqa: N802
        rng = self.headers.get("Range")
        total = len(self.file_bytes)
        if rng:
            m = re.match(r"bytes=(\d+)-(\d*)$", rng.strip())
            if m:
                start = int(m.group(1))
                end = int(m.group(2)) if m.group(2) else total - 1
                end = min(end, total - 1)
                chunk = self.file_bytes[start : end + 1]
                self.range_requests.append((start, end + 1))
                self.send_response(206)
                self.send_header("Content-Range", f"bytes {start}-{end}/{total}")
                self.send_header("Content-Length", str(len(chunk)))
                self.end_headers()
                self.wfile.write(chunk)
                return
        self.send_response(200)
        self.send_header("Content-Length", str(total))
        self.end_headers()
        try:
            self.wfile.write(self.file_bytes)
        except (BrokenPipeError, ConnectionResetError):
            pass


class _ReusableTCPServer(socketserver.ThreadingTCPServer):
    allow_reuse_address = True


class TestSourcesAndRemote(unittest.TestCase):
    def test_bytes_bytearray_memoryview_and_file_like(self) -> None:
        raw = (VECTORS / "objects.root").read_bytes()

        for payload in (raw, bytearray(raw), memoryview(raw)):
            with hep_root.open(payload) as f:
                self.assertEqual(f.path, "memory")
                h1 = f.histogram("h1/d")
                self.assertEqual(h1.dimension, 1)
                self.assertGreater(h1.entries, 0)

        with hep_root.RootFile.from_bytes(raw, threads=2, name="in_mem_named") as f:
            self.assertEqual(f.path, "in_mem_named")
            self.assertEqual(f.decompression_threads, 2)
            self.assertEqual(f.histogram("h1/d").dimension, 1)

        with hep_root.open(io.BytesIO(raw)) as f:
            self.assertEqual(f.histogram("h1/d").dimension, 1)
            self.assertGreater(f.stats().bytes, 0)

        with open(VECTORS / "objects.root", "rb") as raw_fh:
            with hep_root.open(raw_fh) as f:
                self.assertEqual(f.histogram("h1/d").dimension, 1)

    def test_custom_read_ranges_and_cat_ranges_and_short_read_error(self) -> None:
        raw = (VECTORS / "tree_v05.root").read_bytes()

        class ReadRangesOnly:
            def __init__(self, data: bytes) -> None:
                self._data = data
                self.size = len(data)
                self.calls = 0

            def read_ranges(self, ranges: list[tuple[int, int]]) -> list[bytes]:
                self.calls += 1
                return [self._data[off : off + ln] for off, ln in ranges]

        rr = ReadRangesOnly(raw)
        with hep_root.open(rr) as f:
            t = f.tree("Events")
            idx = t.array("idx")
            self.assertEqual(len(idx), t.entries)
        self.assertGreater(rr.calls, 0)

        class CatRangesOnly:
            def __init__(self, data: bytes) -> None:
                self._data = data
                self.size = len(data)
                self.calls = 0

            def cat_ranges(self, starts: list[int], ends: list[int]) -> list[bytes]:
                self.calls += 1
                return [self._data[s:e] for s, e in zip(starts, ends)]

        cr = CatRangesOnly(raw)
        with hep_root.open(cr) as f:
            t = f.tree("Events")
            idx = t.array("idx")
            self.assertEqual(len(idx), t.entries)
        self.assertGreater(cr.calls, 0)

        class ShortReader:
            size = 4096

            def seek(self, offset: int) -> int:
                return offset

            def read(self, n: int) -> bytes:
                return b"root"  # shorter than requested header/first read

        with self.assertRaises(ValueError):
            hep_root.open(ShortReader())

    def test_http_partial_range_reads_transfer_less_than_file_size(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "wide.root"
            n = 20_000
            rng = np.random.default_rng(7)
            with hep_root.FileWriter(p, compression="none", basket_size=16_384) as fw:
                fw.write_tree(
                    "",
                    "Events",
                    {
                        "target": np.arange(n, dtype=np.int32),
                        "heavy_a": rng.normal(size=n).astype(np.float64),
                        "heavy_b": rng.normal(size=n).astype(np.float64),
                        "heavy_c": rng.normal(size=n).astype(np.float64),
                        "heavy_d": rng.normal(size=n).astype(np.float64),
                    },
                )
            raw = p.read_bytes()
            self.assertGreater(len(raw), 500_000)

            for reject_head in (False, True):
                handler_cls = type(
                    f"RangeHandler_{reject_head}",
                    (_RangeHTTPRequestHandler,),
                    {"file_bytes": raw, "reject_head": reject_head, "range_requests": []},
                )
                server = _ReusableTCPServer(("127.0.0.1", 0), handler_cls)
                port = server.server_address[1]
                thread = threading.Thread(target=server.serve_forever, daemon=True)
                thread.start()
                try:
                    url = f"http://127.0.0.1:{port}/wide.root"
                    with mock.patch.dict(os.environ, {"no_proxy": "127.0.0.1,localhost", "NO_PROXY": "127.0.0.1,localhost"}):
                        with hep_root.open(url) as f:
                            self.assertEqual(f.path, url)
                            t = f.tree("Events")
                            arr = t.array("target")
                            self.assertEqual(arr.tolist(), list(range(n)))
                            stats = f.stats()
                            self.assertGreater(stats.bytes, 0)
                            self.assertLess(
                                stats.bytes,
                                len(raw) // 2,
                                f"expected partial HTTP range read, transferred {stats.bytes} / {len(raw)} bytes",
                            )
                    self.assertGreater(len(handler_cls.range_requests), 0)
                finally:
                    server.shutdown()
                    server.server_close()

    @unittest.skipIf(fsspec is None, "fsspec not installed")
    def test_fsspec_memory_url_and_file_object(self) -> None:
        raw = (VECTORS / "tree_v05.root").read_bytes()
        fs = fsspec.filesystem("memory")
        mem_path = "/hep_root_test_v06.root"
        with fs.open(mem_path, "wb") as out:
            out.write(raw)
        try:
            with hep_root.open(f"memory://{mem_path}") as f:
                t = f.tree("Events")
                self.assertGreater(t.entries, 0)
                self.assertEqual(len(t.array("idx")), t.entries)

            with fs.open(mem_path, "rb") as fh:
                with hep_root.open(fh) as f:
                    t = f.tree("Events")
                    cols = t.arrays(["idx", "leaf_f16_plain"])
                    self.assertEqual(len(cols["idx"]), t.entries)
        finally:
            fs.rm(mem_path)


class TestDeeperRoofitAndRoostats(unittest.TestCase):
    def test_classify_v06_roofit_roostats_kinds(self) -> None:
        expected = {
            "RooDataHist": "DataHist",
            "RooDataSet": "DataSet",
            "RooHistPdf": "HistPdf",
            "RooFormulaVar": "FormulaVar",
            "RooStats::ModelConfig": "ModelConfig",
            "RooStats::HypoTestResult": "HypoTestResult",
            "RooStats::HypoTestInverterResult": "HypoTestInverterResult",
        }
        for cls_name, label in expected.items():
            self.assertEqual(hep_root.classify(cls_name), label)

    def test_roofit_v06_fixture_and_workspace_diff(self) -> None:
        with hep_root.open(VECTORS / "roofit_v06.root") as f:
            w = f.workspace("w")
            w_alt = f.workspace("w_alt")

            # Extended workspace fields
            self.assertEqual(len(w.data_hists), 3)
            self.assertEqual(len(w.data_sets), 4)
            self.assertEqual(len(w.hist_pdfs), 1)
            self.assertEqual(len(w.formulas), 2)
            self.assertEqual(len(w.model_configs), 1)
            self.assertEqual(len(w.hypo_test_results), 1)
            self.assertEqual(len(w.hypo_test_inverter_results), 1)

            obs = w.data_hist("data_obs")
            self.assertIsNotNone(obs)
            assert obs is not None
            self.assertEqual(len(obs.axes), 2)
            self.assertEqual(obs.axes[0].kind, "Real")
            self.assertEqual(obs.axes[0].name, "pt")
            self.assertFalse(obs.axes[0].uniform)
            self.assertEqual(obs.axes[1].kind, "Category")
            self.assertEqual(obs.axes[1].name, "channel")
            self.assertEqual(obs.num_bins, len(obs.weights))
            self.assertEqual(len(obs.bin_errors), obs.num_bins)

            ds = w.data_set("ds_vec_wgt")
            self.assertIsNotNone(ds)
            assert ds is not None
            self.assertEqual(ds.store_class, "RooVectorDataStore")
            self.assertIsNotNone(ds.weights)
            self.assertIsNotNone(ds.real_column("mass"))
            self.assertIsNotNone(ds.category_column("channel"))

            hp = w.hist_pdf("sig_pdf")
            self.assertIsNotNone(hp)
            assert hp is not None
            self.assertEqual(hp.interpolation_order, 1)
            self.assertTrue(hp.unit_norm)
            self.assertEqual(hp.pdf_observables, ["mass"])

            fv = w.formula("sig_yield")
            self.assertIsNotNone(fv)
            assert fv is not None
            self.assertEqual(fv.dependents, ["r", "sig_nom", "lumi"])
            self.assertTrue(len(fv.expression) > 0)

            mc = w.model_config("ModelConfig")
            self.assertIsNotNone(mc)
            assert mc is not None
            self.assertEqual(mc.pdf_name, "model")
            self.assertEqual(mc.poi, ["r"])
            self.assertEqual(mc.nuisance_parameters, ["lumi", "jes", "bkg_slope"])
            self.assertEqual(mc.observables, ["mass", "channel"])

            # Standalone readers
            sdh = f.data_hist("standalone_dh")
            self.assertEqual(sdh.num_bins, 4)
            self.assertAlmostEqual(float(sdh.errors_low[3]), 1.5)
            self.assertAlmostEqual(float(sdh.errors_high[3]), 2.5)

            sdh_range = f.data_hist("standalone_dh_range")
            self.assertEqual(sdh_range.axes[0].bins, 1)

            sds_vec = f.data_set("standalone_ds_vec")
            self.assertEqual(sds_vec.store_class, "RooVectorDataStore")
            self.assertEqual(len(sds_vec.real_column("mass")), 6)  # type: ignore[arg-type]

            sds_tree = f.data_set("standalone_ds_tree")
            self.assertEqual(sds_tree.store_class, "RooTreeDataStore")
            self.assertGreater(sds_tree.entries, 0)

            shp = f.hist_pdf("standalone_histpdf")
            self.assertGreater(shp.data_hist.num_bins, 0)

            sfv = f.formula_var("standalone_formula")
            self.assertEqual(sfv.dependents, ["r", "lumi", "jes"])

            smc = f.model_config("standalone_mc")
            self.assertEqual(smc.pdf_name, "model")
            self.assertEqual(smc.poi, [])

            htr = f.hypo_test_result("standalone_htr")
            self.assertIsNotNone(htr.null_distribution)
            self.assertIsNotNone(htr.alt_distribution)
            self.assertAlmostEqual(htr.cl_s, htr.cls_b / htr.cl_b, places=15)

            htr_alt = f.hypo_test_result("standalone_htr_alt")
            self.assertNotEqual(htr.background_is_alt, htr_alt.background_is_alt)
            self.assertAlmostEqual(htr_alt.cl_s, htr_alt.cls_b / htr_alt.cl_b, places=15)

            # Check CLb == 0 edge case on HypoTestResult.cl_s
            zero_clb = hep_root.HypoTestResult(
                name="z",
                title="",
                null_pvalue=0.0,
                alternate_pvalue=0.2,
                null_pvalue_error=0.0,
                alternate_pvalue_error=0.0,
                test_statistic_data=0.0,
                pvalue_is_right_tail=True,
                background_is_alt=False,
                null_distribution=None,
                alt_distribution=None,
            )
            self.assertEqual(zero_clb.cl_s, -1.0)

            for key in ("standalone_htir_asym", "standalone_htir_toy"):
                htir = f.hypo_test_inverter_result(key)
                self.assertTrue(htir.use_cls)
                self.assertGreater(len(htir.points), 0)
                self.assertTrue(math.isfinite(htir.upper_limit))
                self.assertTrue(math.isfinite(htir.expected_limit))
                self.assertLessEqual(htir.expected_limit_minus_2sigma, htir.expected_limit_plus_2sigma)

            # Workspace.diff: self-diff is empty, w vs w_alt matches Rust Workspace::diff field-for-field!
            self.assertTrue(w.diff(w).is_empty())
            self.assertTrue(w_alt.diff(w_alt).is_empty())

            py_diff = w.diff(w_alt)
            rs_diff = f.diff_workspace("w", f, "w_alt")
            self.assertFalse(py_diff.is_empty())
            self.assertEqual(py_diff, rs_diff)
            self.assertTrue(any(v.name == "extra_var" for v in py_diff.variables_added))
            self.assertTrue(any(v.name == "bkg_slope" for v in py_diff.variables_removed))
            self.assertTrue(any(d.name == "r" and d.value_changed for d in py_diff.variables_changed))
            self.assertTrue(any(c.name == "cat_added" for c in py_diff.categories_added))
            self.assertTrue(any(n.name == "probe_node" and n.new_class == "RooExponential" for n in py_diff.nodes_changed))
            self.assertTrue(any(ds.name == "asimov" for ds in py_diff.datasets_changed))
            self.assertTrue(any(s.name == "prefit" for s in py_diff.snapshots_changed))

            # Class mismatch raises KeyError
            with self.assertRaises(KeyError):
                f.data_hist("w")


class TestMergeConvertParquetThreadsAndUpdater(unittest.TestCase):
    def test_merge_fast_copy_reencode_and_conflict(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p1 = Path(tmp) / "part1.root"
            p2 = Path(tmp) / "part2.root"
            out_fast = Path(tmp) / "merged_fast.root"
            out_reenc = Path(tmp) / "merged_reenc.root"

            for idx, path in enumerate((p1, p2), start=1):
                with hep_root.FileWriter(path, compression="lz4") as fw:
                    fw.mkdir("sub")
                    fw.write_histogram("sub", "h", [(2, 0.0, 2.0)], [10.0 * idx, 20.0 * idx], variances=[1.0, 2.0])
                    fw.write_profile(
                        "sub",
                        "p1",
                        (2, 0.0, 2.0),
                        [0.0, 2.0 * idx, 6.0 * idx, 0.0],
                        [0.0, 4.0 * idx, 18.0 * idx, 0.0],
                        [0.0, 1.0, 2.0, 0.0],
                    )
                    fw.write_graph("sub", "g", [float(idx)], [10.0 * idx])
                    fw.write_parameter("", "tag_id", idx)
                    fw.write_named("", "author", f"part{idx}")
                    fw.write_tree(
                        "",
                        "Events",
                        {
                            "id": np.array([idx * 10, idx * 10 + 1], dtype=np.int32),
                            "pt": np.array([1.5 * idx, 2.5 * idx], dtype=np.float32),
                        },
                    )
                    fw.write_rntuple("", "nt", {"x": np.array([float(idx), float(idx) + 0.5])})

            rep_fast = hep_root.merge([p1, p2], out_fast, compression="lz4", fast_tree_copy=True)
            self.assertEqual(rep_fast.files_merged, 2)
            self.assertEqual(rep_fast.trees_merged, 1)
            self.assertEqual(rep_fast.trees_fast_copied, 1)
            self.assertEqual(rep_fast.rntuples_merged, 1)
            self.assertGreaterEqual(rep_fast.objects_merged, 4)

            with hep_root.open(out_fast) as f:
                np.testing.assert_allclose(f.histogram("sub/h").values(), [30.0, 60.0])
                self.assertEqual(f.graph("sub/g").x.tolist(), [1.0, 2.0])
                self.assertEqual(f.parameter("tag_id").value, 3)
                self.assertEqual(f.named("author"), ("author", "part1"))
                self.assertEqual(f.tree("Events").array("id").tolist(), [10, 11, 20, 21])
                self.assertEqual(f.rntuple("nt").array("x").tolist(), [1.0, 1.5, 2.0, 2.5])

            rep_reenc = hep_root.merge([p1, p2], out_reenc, compression="zstd", fast_tree_copy=False)
            self.assertEqual(rep_reenc.trees_reencoded, 1)
            with hep_root.open(out_reenc) as f:
                self.assertEqual(f.tree("Events").array("id").tolist(), [10, 11, 20, 21])

            with self.assertRaises(NotImplementedError):
                hep_root.merge([p1, p2], Path(tmp) / "err.root", metadata_conflict="error")

    def test_tree_to_rntuple_single_and_chain(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out1 = Path(tmp) / "conv_single.root"
            rep1 = hep_root.tree_to_rntuple(
                VECTORS / "tree_v05.root",
                "Events",
                out1,
                ntuple_name="EventsNT",
                compression="zstd",
                branches=["idx", "vvf", "s_std", "vs_std"],
                jagged_container="rvec",
            )
            self.assertGreater(rep1.entries, 0)
            self.assertEqual(rep1.fields_converted, ["idx", "vvf", "s_std", "vs_std"])
            self.assertEqual(rep1.branches_skipped, [])
            with hep_root.open(VECTORS / "tree_v05.root") as src, hep_root.open(out1) as dst:
                t = src.tree("Events")
                nt = dst.rntuple("EventsNT")
                self.assertEqual(nt.entries, t.entries)
                self.assertEqual(nt.array("idx").tolist(), t.array("idx").tolist())
                self.assertEqual(nt.array("vvf", library="py"), t.array("vvf", library="py"))
                self.assertEqual(nt.array("s_std", library="py"), t.array("s_std"))
                self.assertEqual(nt.array("vs_std", library="py"), t.array("vs_std"))

            # Multi-file chain conversion
            out_chain = Path(tmp) / "conv_chain.root"
            rep_chain = hep_root.tree_to_rntuple(
                [VECTORS / "codecs-lz4.root", VECTORS / "codecs-zstd.root"],
                "Events",
                out_chain,
                cluster_entries=3,
                compression="lz4",
            )
            self.assertGreater(rep_chain.clusters, 1)
            with hep_root.open(out_chain) as f:
                nt = f.rntuple("Events")
                self.assertEqual(nt.entries, rep_chain.entries)
                self.assertEqual(nt.clusters, rep_chain.clusters)

    @unittest.skipIf(pa is None, "pyarrow not installed")
    def test_rntuple_parquet_roundtrip_rich_types_and_empty(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            src_root = Path(tmp) / "rich_nt.root"
            pq_path = Path(tmp) / "rich.parquet"
            dst_root = Path(tmp) / "back_nt.root"

            data = {
                "flag": np.array([True, False, True, False, True], dtype=bool),
                "id": np.array([1, 2, 3, 4, 5], dtype=np.int32),
                "pt": np.array([10.5, 20.5, 30.5, 40.5, 50.5], dtype=np.float32),
                "tag": ["a", "b", "", "café", "e"],
                "jets": [[1.0, 2.0], [], [3.0], [4.0, 5.0, 6.0], [7.0]],
                "nested": [[[1, 2]], [], [[3], [4, 5]], [[6]], []],
                "vec3": np.array(
                    [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0], [0.0, 1.0, 2.0], [3.0, 4.0, 5.0]],
                    dtype=np.float32,
                ),
                "rec": [{"x": float(i), "k": f"r{i}"} for i in range(5)],
                "opt": [1.25, None, None, 4.5, None],
            }
            hep_root.write_rntuple(src_root, "Events", data, compression="zstd")

            n_written = hep_root.rntuple_to_parquet(src_root, "Events", pq_path, batch_size=2, compression="zstd")
            self.assertEqual(n_written, 5)
            tbl = pq.read_table(pq_path)
            self.assertEqual(tbl.num_rows, 5)

            n_back = hep_root.parquet_to_rntuple(pq_path, dst_root, "EventsBack", cluster_entries=3)
            self.assertEqual(n_back, 5)

            with hep_root.open(dst_root) as f:
                nt = f.rntuple("EventsBack")
                self.assertEqual(nt.entries, 5)
                self.assertEqual(nt.array("flag").tolist(), data["flag"].tolist())
                self.assertEqual(nt.array("id").tolist(), data["id"].tolist())
                np.testing.assert_allclose(nt.array("pt"), data["pt"])
                self.assertEqual(nt.array("tag", library="py"), data["tag"])
                self.assertEqual(nt.array("jets", library="py"), data["jets"])
                self.assertEqual(nt.array("nested", library="py"), data["nested"])
                np.testing.assert_allclose(nt.array("vec3"), data["vec3"])
                self.assertEqual(nt.array("rec", library="py"), data["rec"])
                self.assertEqual(nt.array("opt", library="py"), data["opt"])

            # Multi-row-group Parquet where RG0 has 0 nulls and RG1 has a null
            rg_pq = Path(tmp) / "rg_nulls.parquet"
            rg_root = Path(tmp) / "rg_nulls.root"
            t0 = pa.table({"a": pa.array([1.0, 2.0], type=pa.float64()), "b": pa.array([10, 20], type=pa.int32())})
            t1 = pa.table({"a": pa.array([None, 4.0], type=pa.float64()), "b": pa.array([30, 40], type=pa.int32())})
            with pq.ParquetWriter(rg_pq, t0.schema) as pw:
                pw.write_table(t0)
                pw.write_table(t1)
            self.assertEqual(hep_root.parquet_to_rntuple(rg_pq, rg_root, "RG"), 4)
            with hep_root.open(rg_root) as f:
                nt = f.rntuple("RG")
                self.assertEqual(nt.array("a", library="py"), [1.0, 2.0, None, 4.0])
                self.assertEqual(nt.array("b").tolist(), [10, 20, 30, 40])

            # 0-entry RNTuple -> Parquet -> RNTuple round-trip
            empty_root = Path(tmp) / "empty.root"
            empty_pq = Path(tmp) / "empty.parquet"
            empty_back = Path(tmp) / "empty_back.root"
            with hep_root.RNTupleWriter(empty_root, "Empty", {"x": "f64", "s": "string"}):
                pass
            self.assertEqual(hep_root.rntuple_to_parquet(empty_root, "Empty", empty_pq), 0)
            self.assertEqual(hep_root.parquet_to_rntuple(empty_pq, empty_back, "Empty"), 0)
            with hep_root.open(empty_back) as f:
                self.assertEqual(f.rntuple("Empty").entries, 0)

    def test_parallel_decompression_threads_and_coalesced_reads(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "parallel.root"
            n = 15_000
            x = np.arange(n, dtype=np.int32)
            y = (np.arange(n, dtype=np.float64) * 0.25)
            z = np.sin(y).astype(np.float32)

            with hep_root.FileWriter(p, compression="zstd", basket_size=8_192) as fw:
                fw.write_tree("", "Events", {"x": x, "y": y, "z": z})
                fw.write_rntuple("", "NT", {"x": x, "y": y, "z": z}, cluster_entries=3_000, compression="zstd")

            with hep_root.open(p, threads=1) as f1, hep_root.open(p, threads=4) as f4:
                self.assertEqual(f1.decompression_threads, 1)
                self.assertEqual(f4.decompression_threads, 4)

                t1 = f1.tree("Events").arrays(["x", "y", "z"])
                t4 = f4.tree("Events").arrays(["x", "y", "z"])
                for k in ("x", "y", "z"):
                    np.testing.assert_array_equal(t1[k], t4[k])

                nt1 = f1.rntuple("NT").arrays(["x", "y", "z"])
                nt4 = f4.rntuple("NT").arrays(["x", "y", "z"])
                for k in ("x", "y", "z"):
                    np.testing.assert_array_equal(nt1[k], nt4[k])

                f4.decompression_threads = 2
                self.assertEqual(f4.decompression_threads, 2)

            tc = hep_root.TreeChain([p, p], "Events", threads=4)
            self.assertEqual(tc.decompression_threads, 4)
            tc.decompression_threads = 1
            self.assertEqual(tc.decompression_threads, 1)
            np.testing.assert_array_equal(tc.array("x"), np.concatenate([x, x]))
            tc_multi = tc.arrays(["x", "y", "z"], start=10, stop=n + 25)
            np.testing.assert_array_equal(tc_multi["x"], np.concatenate([x, x])[10 : n + 25])
            np.testing.assert_array_equal(tc_multi["y"], np.concatenate([y, y])[10 : n + 25])
            np.testing.assert_array_equal(tc_multi["z"], np.concatenate([z, z])[10 : n + 25])

            nc = hep_root.RNTupleChain([p, p], "NT", threads=4)
            self.assertEqual(nc.decompression_threads, 4)
            nc.decompression_threads = 2
            self.assertEqual(nc.decompression_threads, 2)
            np.testing.assert_array_equal(nc.array("x"), np.concatenate([x, x]))
            nc_multi = nc.arrays(["x", "y", "z"], start=10, stop=n + 25)
            np.testing.assert_array_equal(nc_multi["x"], np.concatenate([x, x])[10 : n + 25])
            np.testing.assert_array_equal(nc_multi["y"], np.concatenate([y, y])[10 : n + 25])
            np.testing.assert_array_equal(nc_multi["z"], np.concatenate([z, z])[10 : n + 25])

    def test_file_updater_parity_profiles_1d_2d_3d_graph_named(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "parity.root"
            # 1D: 2 bins -> 4 cells; 2D: 2x2 -> 4x4=16 cells; 3D: 2x2x2 -> 4x4x4=64 cells
            c1 = [0.0, 10.0, 20.0, 0.0]
            s1 = [0.0, 50.0, 200.0, 0.0]
            e1 = [0.0, 2.0, 2.0, 0.0]

            c2 = np.zeros((4, 4), dtype=np.float64)
            s2 = np.zeros((4, 4), dtype=np.float64)
            e2 = np.zeros((4, 4), dtype=np.float64)
            c2[1, 2] = 12.0
            s2[1, 2] = 50.0
            e2[1, 2] = 3.0

            c3 = np.zeros((4, 4, 4), dtype=np.float64)
            s3 = np.zeros((4, 4, 4), dtype=np.float64)
            e3 = np.zeros((4, 4, 4), dtype=np.float64)
            c3[1, 1, 2] = 15.0
            s3[1, 1, 2] = 75.0
            e3[1, 1, 2] = 3.0

            with hep_root.FileWriter(p, compression="lz4") as fw:
                # Backward-compatible 1D single-axis form
                fw.write_profile("", "fw_p1", (2, 0.0, 2.0), c1, s1, e1, title="fw 1d")
                fw.write_profile("", "fw_p2", [(2, 0.0, 2.0), (2, 0.0, 4.0)], c2, s2, e2, title="fw 2d", error_mode="Spread")
                fw.write_profile("", "fw_p3", [(2, 0.0, 2.0), (2, 0.0, 4.0), (2, 0.0, 6.0)], c3, s3, e3, title="fw 3d")
                fw.write_graph("", "fw_g", [1.0, 2.0], [3.0, 4.0], ey_low=[0.1, 0.2], ex_low=[0.0, 0.0])
                fw.write_named("", "fw_named", "created by FileWriter")

            with hep_root.FileUpdater(p, compression="zstd") as upd:
                upd.mkdir("upd")
                upd.write_profile("upd", "u_p1", [(2, 0.0, 2.0)], c1, s1, e1, title="upd 1d")
                upd.write_profile("upd", "u_p2", [(2, 0.0, 2.0), (2, 0.0, 4.0)], c2, s2, e2, title="upd 2d")
                upd.write_profile("upd", "u_p3", [(2, 0.0, 2.0), (2, 0.0, 4.0), (2, 0.0, 6.0)], c3, s3, e3, title="upd 3d")
                upd.write_graph(
                    "upd",
                    "u_g",
                    [1.0, 2.0],
                    [5.0, 6.0],
                    ex_low=[0.1, 0.1],
                    ex_high=[0.2, 0.2],
                    ey_low=[0.3, 0.3],
                    ey_high=[0.4, 0.4],
                )
                upd.write_named("upd", "u_named", "added by FileUpdater")

            with hep_root.open(p) as f:
                np.testing.assert_allclose(f.profile("fw_p1").values(), [5.0, 10.0])
                self.assertEqual(f.profile("fw_p2").error_mode, "Spread")
                self.assertAlmostEqual(float(f.profile("fw_p2").values()[0, 1]), 4.0)
                self.assertAlmostEqual(float(f.profile("fw_p3").values()[0, 0, 1]), 5.0)
                self.assertEqual(f.named("fw_named"), ("fw_named", "created by FileWriter"))

                np.testing.assert_allclose(f.profile("upd/u_p1").values(), [5.0, 10.0])
                self.assertAlmostEqual(float(f.profile("upd/u_p2").values()[0, 1]), 4.0)
                self.assertAlmostEqual(float(f.profile("upd/u_p3").values()[0, 0, 1]), 5.0)
                ug = f.graph("upd/u_g")
                self.assertEqual(ug.class_name, "TGraphAsymmErrors")
                self.assertEqual(ug.y.tolist(), [5.0, 6.0])
                self.assertEqual(f.named("upd/u_named"), ("u_named", "added by FileUpdater"))


class TestCli(unittest.TestCase):
    def _run_cli(self, argv: list[str]) -> tuple[int, str, str]:
        out_buf = io.StringIO()
        err_buf = io.StringIO()
        with contextlib.redirect_stdout(out_buf), contextlib.redirect_stderr(err_buf):
            rc = hep_root.cli.main(argv)
        return rc, out_buf.getvalue(), err_buf.getvalue()

    def test_version_ls_fit_eff_diff_merge_to_rntuple(self) -> None:
        # --version
        rc, out, _ = self._run_cli(["--version"])
        self.assertEqual(rc, 0)
        self.assertEqual(out.strip(), f"hep-root {hep_root.__version__}")

        # ls
        rc, out, _ = self._run_cli(["ls", str(VECTORS / "tree_v05.root")])
        self.assertEqual(rc, 0)
        self.assertIn("Events;1", out)
        self.assertIn("entries=", out)

        rc, out, _ = self._run_cli(["ls", str(VECTORS / "objects.root"), "--dir", "eff"])
        self.assertEqual(rc, 0)
        self.assertIn("eff/e1", out)

        # fit (auto-discover and explicit key)
        rc, out, _ = self._run_cli(["fit", str(VECTORS / "roofit-6.38.root")])
        self.assertEqual(rc, 0)
        self.assertIn("0 (converged)", out)
        self.assertIn("minNll:", out)
        self.assertIn("mean", out)

        rc, out, _ = self._run_cli(["fit", str(VECTORS / "roofit-6.38.root"), "fit", "--top", "3"])
        self.assertEqual(rc, 0)
        self.assertIn("3 (full accurate)", out)

        # eff (auto-discover and explicit key)
        rc, out, _ = self._run_cli(["eff", str(VECTORS / "objects.root"), "eff/e1"])
        self.assertEqual(rc, 0)
        self.assertIn("Efficiency: e1 (key: eff/e1)", out)
        self.assertIn("Wilson", out)

        rc, out, _ = self._run_cli(["eff", str(VECTORS / "objects.root")])
        self.assertEqual(rc, 0)
        self.assertIn("Efficiency: e1 (key: eff/e1)", out)

        # diff identical -> No differences found
        rc, out, _ = self._run_cli(["diff", str(VECTORS / "tree_v05.root"), str(VECTORS / "tree_v05.root"), "--exit-code"])
        self.assertEqual(rc, 0)
        self.assertIn("No differences found.", out)

        with tempfile.TemporaryDirectory() as tmp:
            # diff different histograms & keys + workspace diff
            fa = Path(tmp) / "a.root"
            fb = Path(tmp) / "b.root"
            with hep_root.FileWriter(fa) as fw:
                fw.write_histogram("", "h", [(2, 0.0, 2.0)], [1.0, 2.0])
                fw.write_parameter("", "p", 1)
            with hep_root.FileWriter(fb) as fw:
                fw.write_histogram("", "h", [(2, 0.0, 2.0)], [1.0, 5.0])
                fw.write_parameter("", "p", 2)
                fw.write_obj_string("", "extra", "new")

            rc, out, _ = self._run_cli(["diff", str(fa), str(fb)])
            self.assertEqual(rc, 0)
            self.assertIn("~ h", out)
            self.assertIn("+ extra", out)

            rc, out, _ = self._run_cli(["diff", str(fa), str(fb), "--exit-code"])
            self.assertEqual(rc, 1)

            # --tol suppresses small histogram/parameter differences
            fc = Path(tmp) / "c.root"
            with hep_root.FileWriter(fc) as fw:
                fw.write_histogram("", "h", [(2, 0.0, 2.0)], [1.0, 2.0 + 1e-6])
                fw.write_parameter("", "p", 1)
            rc, out, _ = self._run_cli(["diff", str(fa), str(fc), "--tol", "1e-4", "--exit-code"])
            self.assertEqual(rc, 0)
            self.assertIn("No differences found.", out)

            # ls --max-depth and eff --all-bins
            rc, out, _ = self._run_cli(["ls", str(VECTORS / "objects.root"), "--max-depth", "0"])
            self.assertEqual(rc, 0)
            self.assertNotIn("eff/e1", out)
            rc, out, _ = self._run_cli(["eff", str(VECTORS / "objects.root"), "eff/e1", "--all-bins"])
            self.assertEqual(rc, 0)
            self.assertIn("underflow", out)
            self.assertIn("overflow", out)

            # merge --skip-unsupported on a file containing RooFit keys + a histogram
            mixed = Path(tmp) / "mixed.root"
            shutil.copy2(VECTORS / "roofit-6.38.root", mixed)
            with hep_root.FileUpdater(mixed) as upd:
                upd.write_histogram("", "h_yield", [(2, 0.0, 2.0)], [3.0, 5.0])
            merged_skip = Path(tmp) / "merged_skip.root"
            rc, out, _ = self._run_cli(["merge", str(merged_skip), str(mixed), str(mixed), "--skip-unsupported"])
            self.assertEqual(rc, 0)
            self.assertIn("skipped", out)
            with hep_root.open(merged_skip) as f:
                np.testing.assert_allclose(f.histogram("h_yield").values(), [6.0, 10.0])

            # diff workspaces (w vs w_alt via two files, or roofit-6.38 vs roofit-6.34)
            rc, out, _ = self._run_cli(["diff", str(VECTORS / "roofit-6.38.root"), str(VECTORS / "roofit-6.34.root")])
            self.assertEqual(rc, 0)

            # merge CLI
            merged = Path(tmp) / "cli_merged.root"
            rc, out, _ = self._run_cli(["merge", str(merged), str(fa), str(fa), "--compression", "lz4"])
            self.assertEqual(rc, 0)
            self.assertIn("Merged 2 files", out)
            with hep_root.open(merged) as f:
                np.testing.assert_allclose(f.histogram("h").values(), [2.0, 4.0])

            # to-rntuple CLI
            conv = Path(tmp) / "cli_conv.root"
            rc, out, _ = self._run_cli(
                [
                    "to-rntuple",
                    f"{VECTORS / 'codecs-lz4.root'}:Events",
                    f"{VECTORS / 'codecs-zstd.root'}:Events",
                    f"{conv}:Combined",
                    "--rvec",
                    "--cluster-entries",
                    "4",
                ]
            )
            self.assertEqual(rc, 0)
            self.assertIn("Converted", out)
            with hep_root.open(conv) as f:
                self.assertGreater(f.rntuple("Combined").entries, 0)

            # Missing file error
            rc, _, err = self._run_cli(["ls", str(Path(tmp) / "nope.root")])
            self.assertEqual(rc, 1)
            self.assertIn("error:", err)

    def test_missing_optional_pyarrow_and_fsspec_error_messages(self) -> None:
        with mock.patch.dict("sys.modules", {"pyarrow": None, "pyarrow.parquet": None}):
            with self.assertRaisesRegex(ImportError, "rntuple_to_parquet requires pyarrow"):
                hep_root.rntuple_to_parquet("in.root", "Events", "out.parquet")
            with self.assertRaisesRegex(ImportError, "parquet_to_rntuple requires pyarrow"):
                hep_root.parquet_to_rntuple("in.parquet", "out.root")
        with mock.patch.dict("sys.modules", {"fsspec": None}):
            with self.assertRaisesRegex(ImportError, "requires fsspec"):
                hep_root.open("s3://bucket/file.root")


if __name__ == "__main__":
    unittest.main()
