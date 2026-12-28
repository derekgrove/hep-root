"""End-to-end test suite for the Python `hep-root` package.

Works with NumPy alone; automatically exercises PyArrow, Awkward Array, Polars,
uproot, and PyROOT cross-checks whenever those optional packages are installed.
"""

from __future__ import annotations

import concurrent.futures
import math
import os
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np
import hep_root

VECTORS = Path(__file__).resolve().parents[2] / "tests" / "vectors"

try:
    import pyarrow as pa
except ImportError:
    pa = None

try:
    import awkward as ak
except ImportError:
    ak = None

try:
    import pandas as pd
except ImportError:
    pd = None

try:
    import polars as pl
except ImportError:
    pl = None

try:
    import uproot
except ImportError:
    uproot = None

try:
    import ROOT
    ROOT.gROOT.SetBatch(True)
except Exception:
    ROOT = None


class TestRoofitWithoutRoot(unittest.TestCase):
    def test_fit_result_variables_and_workspace_638_and_634(self) -> None:
        for fname in ("roofit-6.38.root", "roofit-6.34.root"):
            with hep_root.open(VECTORS / fname) as f:
                fit = f.fit_result("fit")
                self.assertEqual(fit.status, 0)
                self.assertEqual(fit.covariance_quality, 3)
                self.assertTrue(math.isfinite(fit.min_nll))
                mean = fit.parameter("mean")
                self.assertIsNotNone(mean)
                assert mean is not None
                self.assertTrue(mean.has_error)
                self.assertTrue(mean.has_asym_error)
                n = len(fit.final_parameters)
                self.assertEqual(fit.correlation.shape, (n, n))
                self.assertEqual(fit.covariance.shape, (n, n))
                self.assertAlmostEqual(fit.correlation_between("mean", "mean") or 0.0, 1.0, places=12)
                self.assertEqual(fit.to_dict()["status"], 0)

                params = f.variables("params")
                plist = f.variables("plist")
                self.assertEqual([v.name for v in params], [v.name for v in fit.final_parameters])
                self.assertEqual(len(plist), len(params))

                ws = f.workspace("w")
                self.assertEqual(ws.name, "w")
                self.assertGreaterEqual(len(ws.nodes), 10)
                self.assertGreaterEqual(len(ws.variables), 10)
                self.assertGreaterEqual(len(ws.categories), 1)
                self.assertGreaterEqual(len(ws.datasets), 3)
                self.assertGreaterEqual(len(ws.embedded_datasets), 1)
                self.assertGreaterEqual(len(ws.snapshots), 1)
                self.assertGreaterEqual(len(ws.named_sets), 2)
                self.assertIsNotNone(ws.class_of("mean"))
                self.assertIsNotNone(ws.variable("mean"))

                if ROOT is not None:
                    rf = ROOT.TFile.Open(str(VECTORS / fname))
                    rfit = rf.Get("fit")
                    self.assertEqual(fit.status, rfit.status())
                    self.assertAlmostEqual(fit.min_nll, rfit.minNll(), places=12)
                    rf.Close()


class TestEfficiencyAndAnalysisObjects(unittest.TestCase):
    def test_efficiencies_histograms_profiles_and_graphs(self) -> None:
        with hep_root.open(VECTORS / "objects.root") as f:
            for path in ("eff/e1", "eff/e1w", "eff/e2", "eff/e2w", "eff/e3", "deep/a/b/e"):
                eff = f.efficiency(path)
                vals = eff.values()
                lo = eff.errors_low()
                hi = eff.errors_high()
                self.assertEqual(vals.shape, lo.shape)
                self.assertEqual(vals.shape, hi.shape)
                self.assertEqual(vals.ndim, eff.dimension)

            h1 = f.histogram("h1/d")
            self.assertEqual(h1.dimension, 1)
            self.assertEqual(h1.values().shape, (h1.axes[0].bins,))
            self.assertEqual(h1.values(flow=True).shape, (h1.axes[0].bins + 2,))
            self.assertEqual(h1.errors().shape, h1.values().shape)

            h2 = f.histogram("h2/f")
            self.assertEqual(h2.dimension, 2)
            self.assertEqual(h2.values().shape, (h2.axes[0].bins, h2.axes[1].bins))

            h3 = f.histogram("h3/d")
            self.assertEqual(h3.dimension, 3)
            self.assertEqual(h3.values().shape, (h3.axes[0].bins, h3.axes[1].bins, h3.axes[2].bins))

            p1 = f.profile("profiles/mean")
            self.assertEqual(p1.values().shape, (p1.histogram.axes[0].bins,))
            p2 = f.profile("profiles2d/mean")
            self.assertEqual(p2.values().shape, (p2.histogram.axes[0].bins, p2.histogram.axes[1].bins))

            g = f.graph("graphs/asymm")
            self.assertIsNone(g.z)
            self.assertEqual(len(g.x), len(g.y))
            self.assertEqual(len(g.ex_low), len(g.x))

            # Buffered histogram must be refused cleanly with NotImplementedError
            with self.assertRaises(NotImplementedError):
                f.histogram("buffered")

    def test_v05_analysis_objects_and_generic_streamed(self) -> None:
        with hep_root.open(VECTORS / "analysis_objects.root") as f:
            self.assertEqual(hep_root.classify("TProfile3D"), "Profile3D")
            self.assertEqual(hep_root.classify("TGraph2DErrors"), "Graph2D")

            self.assertAlmostEqual(float(f.parameter("params/p_double").value), -123.625)
            self.assertEqual(f.parameter("params/p_bool_true").value, True)
            self.assertEqual(f.parameter("params/p_bool_false").value, False)
            self.assertIsInstance(f.obj_string("meta/str"), str)
            name, title = f.named("meta/named")
            self.assertTrue(len(name) > 0 and len(title) > 0)

            vec = f.vector("linalg/vec_d")
            self.assertGreater(len(vec.values), 0)
            mat = f.matrix("linalg/sym_f")
            self.assertTrue(mat.symmetric)
            self.assertEqual(mat.values.shape, (mat.rows, mat.cols))
            np.testing.assert_allclose(mat.values, mat.values.T)

            p3 = f.profile("profiles3d/mean")
            self.assertEqual(p3.histogram.dimension, 3)
            self.assertEqual(p3.values().ndim, 3)

            g2 = f.graph("graphs2d/asymm")
            self.assertIsNotNone(g2.z)
            assert g2.z is not None
            self.assertEqual(len(g2.x), len(g2.z))

            sp = f.sparse_histogram("sparse/s3d_i")
            self.assertEqual(sp.coordinates.ndim, 2)
            self.assertEqual(sp.coordinates.shape[1], 3)

            nd = f.nd_histogram("nd/h2_d")
            self.assertEqual(nd.contents.ndim, 2)

            lst = f.collection("colls/list")
            self.assertGreater(len(lst), 0)
            mp = f.map("colls/map")
            self.assertGreater(len(mp), 0)

            bundle = f.streamed("track_bundle")
            self.assertEqual(bundle["_class"], "TrackBundle")

    def test_streamed_objects_that_point_back_at_each_other(self) -> None:
        """Pointers share one dict: copying the target at each pointer grew without limit for these files."""

        def containers(value: object) -> list[object]:
            found: dict[int, object] = {}
            stack = [value]
            while stack:
                item = stack.pop()
                if isinstance(item, (dict, list)) and id(item) not in found:
                    found[id(item)] = item
                    stack.extend(item.values() if isinstance(item, dict) else item)
            return list(found.values())

        for file, key, class_name in (
            ("roofit-6.38.root", "w", "RooWorkspace"),
            ("roofit_v06.root", "standalone_histpdf", "RooHistPdf"),
            ("roofit_v06.root", "standalone_formula", "RooFormulaVar"),
            ("tree_v05.root", "Events", "TTree"),
        ):
            with self.subTest(key=key), hep_root.open(VECTORS / file) as f:
                value = f.streamed(key)
                self.assertEqual(value["_class"], class_name)
                self.assertLess(len(containers(value)), 20_000)
                self.assertTrue(hep_root._ext.contains_itself(value))

        with hep_root.open(VECTORS / "tree_v05.root") as f:
            split = f.streamed("Events")["fBranches"]["objects"][10]
            member = split["_bases"][0]["fBranches"]["objects"][0]
            self.assertIs(member["fBranchCount"], split)

    def test_self_referencing_rows_are_refused_by_columnar_libraries(self) -> None:
        shared = {"x": 1.0}
        plain = [{"_class": "A", "a": shared, "b": [shared, shared]}]
        node: dict[str, object] = {"_class": "Node"}
        node["next"] = [node]
        for tag, convert in (("objects", hep_root._convert_tree_branch), ("streamed", hep_root._convert_rntuple_field)):
            for library in ("ak", "arrow"):
                if (ak if library == "ak" else pa) is None:
                    continue
                with self.subTest(tag=tag, library=library):
                    self.assertEqual(convert((tag, plain), library).tolist()[0]["b"], [shared, shared])
                    with self.assertRaisesRegex(ValueError, "refer back to themselves"):
                        convert((tag, [node]), library)
            self.assertIs(convert((tag, [node]), "py")[0], node)
            self.assertIs(convert((tag, [node]), "np")[0], node)
            if pd is not None:
                self.assertIs(convert((tag, [node]), "pd").iloc[0], node)


class TestTreeReadingAndEcosystemInterop(unittest.TestCase):
    def test_tree_v05_nested_strings_compressed_floats_and_libraries(self) -> None:
        with hep_root.open(VECTORS / "tree_v05.root") as f:
            listing = f.list_trees()
            self.assertEqual(listing["trees"][0]["path"], "Events")
            t = f.tree("Events")
            self.assertGreater(t.entries, 0)

            # Nested vectors (depth 2 and depth 3)
            vvf = t.array("vvf", library="np")
            self.assertIsInstance(vvf, hep_root.NestedArray)
            self.assertEqual(vvf.depth, 2)
            self.assertEqual(len(vvf), t.entries)

            vvvi = t.array("vvvi", library="np")
            self.assertIsInstance(vvvi, hep_root.NestedArray)
            self.assertEqual(vvvi.depth, 3)

            # Strings (std::string, TString, TLeafC, vector<string>, vector<TString>)
            s_std = t.array("s_std")
            s_cstr = t.array("s_cstr")
            vs_std = t.array("vs_std")
            self.assertEqual(len(s_std), t.entries)
            self.assertEqual(len(s_cstr), t.entries)
            self.assertEqual(len(vs_std), t.entries)

            # Compressed Float16_t / Double32_t + batch arrays + iterate
            batch = t.arrays(["idx", "leaf_f16_plain", "leaf_d32_range", "ps/d32_range16", "vvf", "s_cstr"], library="np")
            self.assertEqual(len(batch["idx"]), t.entries)
            chunks = list(t.iterate(["idx"], step_size=3, library="np"))
            self.assertEqual(sum(len(c["idx"]) for c in chunks), t.entries)

            # PyArrow & Awkward & Polars interop when installed
            if pa is not None:
                tbl = t.arrays(["idx", "vvf", "vvvi", "s_cstr", "vs_std"], library="arrow")
                self.assertIsInstance(tbl, pa.Table)
                self.assertEqual(tbl.num_rows, t.entries)
                self.assertEqual(tbl["vvf"].to_pylist(), vvf.to_list())
                self.assertEqual(tbl["vvvi"].to_pylist(), vvvi.to_list())

            if ak is not None:
                ak_vvf = t.array("vvf", library="ak")
                self.assertEqual(ak.to_list(ak_vvf), vvf.to_list())

            if pl is not None:
                df = t.arrays(["idx", "vvf", "s_cstr"], library="polars")
                self.assertEqual(df.height, t.entries)

            stats = f.stats()
            self.assertGreater(stats.requests, 0)
            self.assertGreater(stats.bytes, 0)

    def test_unsplit_tree_objects_and_multithreaded_gil_release(self) -> None:
        with hep_root.open(VECTORS / "analysis_objects.root") as f:
            t = f.tree("events")
            lvs = t.array("lv", start=0, stop=3)
            self.assertEqual(len(lvs), 3)
            self.assertEqual(lvs[0]["_class"], "TLorentzVector")
            vtracks = t.array("vtrack", start=0, stop=3)
            self.assertEqual(len(vtracks), 3)

            # Verify multi-threaded reads run safely with GIL detached
            def _read_one(branch: str) -> int:
                return len(t.array(branch))

            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
                lens = list(pool.map(_read_one, ["lv", "v3", "track", "vtrack"]))
            self.assertEqual(lens, [t.entries] * 4)


class TestRNTupleReadWriteAndOracles(unittest.TestCase):
    def test_chunked_and_streamer_rntuples_read_cleanly(self) -> None:
        # Both of these fixtures currently fail in uproot 5.7!
        with hep_root.open(VECTORS / "rntuple_chunked.root") as f:
            nt = f.rntuple("chunked")
            self.assertEqual(nt.entries, 1)
            self.assertEqual(nt.array("small").tolist(), [42])
            big = nt.array("big", library="np")
            self.assertIsInstance(big, hep_root.JaggedArray)
            self.assertEqual(len(big[0]), 1000)

        with hep_root.open(VECTORS / "rntuple_streamer.root") as f:
            nt = f.rntuple("streamer")
            self.assertEqual(nt.entries, 5)
            objs = nt.array("obj", library="py")
            self.assertEqual([o["a"] for o in objs], [0, 1, 2, 3, 4])
            self.assertEqual([o["v"] for o in objs], [[i] * i for i in range(5)])

        with hep_root.open(VECTORS / "rntuple_projected.root") as f:
            nt = f.rntuple("projected")
            if pa is not None:
                tbl = nt.arrays(["met", "jet_pt", "jets"], library="arrow")
                self.assertEqual(tbl.num_rows, nt.entries)
            if ak is not None:
                jets = nt.array("jets", library="ak")
                self.assertEqual(len(jets), nt.entries)

    def test_write_rntuple_standalone_streaming_and_from_arrow(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p1 = Path(tmp) / "one_shot.root"
            hep_root.write_rntuple(
                p1,
                "Events",
                {
                    "id": np.array([10, 20, 30], dtype=np.int32),
                    "pt": np.array([1.5, 2.5, 3.5], dtype=np.float32),
                    "jets": [[10.0, 20.0], [], [30.0]],
                    "nested": [[[1], [2, 3]], [], [[4]]],
                    "label": ["a", "", "café"],
                    "opt": [1.25, None, 3.75],
                    "arr": np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=np.float32),
                    "rec": [{"x": 1.0, "tag": "r0"}, {"x": 2.0, "tag": "r1"}, {"x": 3.0, "tag": "r2"}],
                },
                description="Python one-shot RNTuple",
                compression="zstd",
            )
            with hep_root.open(p1) as f:
                nt = f.rntuple("Events")
                self.assertEqual(nt.entries, 3)
                self.assertEqual(nt.array("id").tolist(), [10, 20, 30])
                self.assertEqual(nt.array("jets", library="py"), [[10.0, 20.0], [], [30.0]])
                self.assertEqual(nt.array("nested", library="py"), [[[1], [2, 3]], [], [[4]]])
                self.assertEqual(nt.array("label", library="py"), ["a", "", "café"])
                self.assertEqual(nt.array("opt", library="py"), [1.25, None, 3.75])
                self.assertEqual(nt.array("rec", library="py")[2], {"x": 3.0, "tag": "r2"})

            if uproot is not None:
                uf = uproot.open(str(p1))
                uarr = uf["Events"].arrays(library="ak")
                self.assertEqual(ak.to_list(uarr["id"]), [10, 20, 30])
                self.assertEqual(ak.to_list(uarr["jets"]), [[10.0, 20.0], [], [30.0]])
                self.assertEqual(ak.to_list(uarr["opt"]), [1.25, None, 3.75])

            if ROOT is not None and ROOT.gROOT.GetVersionInt() >= 63600:
                reader = ROOT.RNTupleReader.Open("Events", str(p1))
                self.assertEqual(reader.GetNEntries(), 3)
                vid = reader.GetView["std::int32_t"]("id")
                self.assertEqual([int(vid(i)) for i in range(3)], [10, 20, 30])
                del vid
                del reader

            # Streaming multi-cluster RNTupleWriter
            p2 = Path(tmp) / "streaming_nt.root"
            with hep_root.RNTupleWriter(
                p2,
                "nt",
                {"k": "i32", "v": "vector<f64>", "s": "string"},
                compression="lz4",
            ) as w:
                w.fill({"k": 1, "v": [1.0, 2.0], "s": "c0"})
                w.commit_cluster()
                w.fill_batch({"k": np.array([2, 3], dtype=np.int32), "v": [[], [3.5]], "s": ["c1", "c2"]})
            with hep_root.open(p2) as f:
                nt = f.rntuple("nt")
                self.assertEqual(nt.entries, 3)
                self.assertEqual(nt.clusters, 2)
                self.assertEqual(nt.array("k").tolist(), [1, 2, 3])
                self.assertEqual(nt.array("s", library="py"), ["c0", "c1", "c2"])

            # Direct pyarrow.Table -> RNTuple
            if pa is not None:
                p3 = Path(tmp) / "from_arrow.root"
                tbl = pa.table({"a": pa.array([1, 2, 3], type=pa.int64()), "b": pa.array(["x", "y", "z"])})
                hep_root.write_rntuple(p3, "tbl", tbl, compression="none")
                with hep_root.open(p3) as f:
                    back = f.rntuple("tbl").arrays(library="arrow")
                    self.assertEqual(back["a"].to_pylist(), [1, 2, 3])
                    self.assertEqual(back["b"].to_pylist(), ["x", "y", "z"])


class TestFileWriterUpdaterLarge64AndChains(unittest.TestCase):
    def test_file_writer_streaming_tree_efficiency_updater_and_chains(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "analysis.root"
            with hep_root.open(VECTORS / "objects.root") as src:
                orig_eff = src.efficiency("eff/e1")

            with hep_root.FileWriter(p, compression="lz4", basket_size=128) as fw:
                fw.mkdir("meta")
                fw.write_parameter("meta", "lumi", 138.25)
                fw.write_parameter("meta", "era", 2024)
                fw.write_parameter("meta", "is_mc", True)
                fw.write_obj_string("meta", "tag", "hep-root-py")
                fw.write_histogram(
                    "meta",
                    "yields",
                    [(3, 0.0, 3.0)],
                    [10.0, 20.0, 30.0],
                    variances=[1.0, 4.0, 9.0],
                    x_title="bin",
                    labels=[[(1, "a"), (2, "b"), (3, "c")]],
                )
                fw.write_efficiency("", orig_eff, name="eff_copy")
                fw.write_tree(
                    "",
                    "Events",
                    {
                        "nJet": np.array([2, 0, 1], dtype=np.int32),
                        "Jet_pt": hep_root.counted("nJet", [[55.0, 32.5], [], [80.0]], dtype=np.float32),
                        "vtx": np.array([[0.1, 0.2, 0.3], [0.0, 0.0, 0.0], [1.0, 2.0, 3.0]], dtype=np.float64),
                        "vec_i32": hep_root.vector([[1, 2], [], [3]], dtype=np.int32),
                        "s_std": ["e0", "", "e2"],
                        "s_tstr": hep_root.tstring(["t0", "t1", "t2"]),
                        "tags": [["a", "b"], [], ["c"]],
                    },
                )
                # Streaming generator multi-basket tree
                fw.write_tree_stream(
                    "",
                    "StreamedTree",
                    {"i": "i32", "v": "vector<f32>"},
                    (
                        {
                            "i": np.arange(k, k + 10, dtype=np.int32),
                            "v": hep_root.vector([[float(x)] for x in range(k, k + 10)], dtype=np.float32),
                        }
                        for k in range(0, 30, 10)
                    ),
                )
                fw.write_rntuple("", "nt", {"x": np.array([1.0, 2.0, 3.0])})

            # Safe in-place UPDATE mode
            with hep_root.FileUpdater(p, compression="zstd") as upd:
                upd.mkdir("added")
                upd.write_parameter("added", "scale", 2.5)
                upd.write_rntuple("added", "nt2", {"k": np.array([7, 8], dtype=np.int32)})

            with hep_root.open(p) as f:
                self.assertAlmostEqual(float(f.parameter("meta/lumi").value), 138.25)
                self.assertEqual(f.parameter("meta/era").value, 2024)
                self.assertEqual(f.parameter("meta/is_mc").value, True)
                self.assertEqual(f.obj_string("meta/tag"), "hep-root-py")
                self.assertAlmostEqual(float(f.parameter("added/scale").value), 2.5)
                np.testing.assert_allclose(f.efficiency("eff_copy").values(), orig_eff.values())

                ev = f.tree("Events")
                self.assertEqual(ev.entries, 3)
                self.assertEqual(ev.array("Jet_pt").to_list(), [[55.0, 32.5], [], [80.0]])
                self.assertEqual(ev.array("s_std"), ["e0", "", "e2"])
                self.assertEqual(ev.array("s_tstr"), ["t0", "t1", "t2"])
                self.assertEqual(ev.array("tags"), [["a", "b"], [], ["c"]])

                st = f.tree("StreamedTree")
                self.assertEqual(st.entries, 30)
                self.assertEqual(st.array("i").tolist(), list(range(30)))

                self.assertEqual(f.rntuple("nt").array("x").tolist(), [1.0, 2.0, 3.0])
                self.assertEqual(f.rntuple("added/nt2").array("k").tolist(), [7, 8])

            # 64-bit TFile
            p64 = Path(tmp) / "large64.root"
            with hep_root.FileWriter(p64, compression="zlib", large_file_threshold=1) as fw:
                fw.write_parameter("", "p64", 99)
            with hep_root.open(p64) as f64:
                self.assertGreaterEqual(f64.version, 1_000_000)
                self.assertEqual(f64.parameter("p64").value, 99)

            # Chains across 2 files
            p_copy = Path(tmp) / "analysis_2.root"
            shutil.copyfile(p, p_copy)
            tc = hep_root.TreeChain([p, p_copy], "StreamedTree")
            self.assertEqual(tc.entries, 60)
            self.assertEqual(tc.file_entries, [30, 30])
            self.assertEqual(tc.array("i").tolist(), list(range(30)) * 2)
            self.assertGreater(tc.stats().bytes, 0)

            nc = hep_root.RNTupleChain([p, p_copy], "nt")
            self.assertEqual(nc.entries, 6)
            self.assertEqual(nc.array("x").tolist(), [1.0, 2.0, 3.0, 1.0, 2.0, 3.0])

            # Error handling
            with self.assertRaises(OSError):
                hep_root.open(Path(tmp) / "missing.root")
            with hep_root.open(p) as f:
                with self.assertRaises(KeyError):
                    f.histogram("no_such_key")
                with self.assertRaises(KeyError):
                    f.tree("Events").array("no_such_branch")
            bad = Path(tmp) / "corrupt.root"
            bad.write_bytes(b"not a root file")
            with self.assertRaises(ValueError):
                hep_root.open(bad)


if __name__ == "__main__":
    unittest.main()
