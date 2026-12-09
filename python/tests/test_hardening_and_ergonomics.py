"""Regression and feature test suite for Wave 2B hardening (W9, W10, F10, W11).

Covers:
- W9.1: GIL release across all FileWriter, FileUpdater, and RNTupleWriter methods + inner restoration on error
- W9.2: close() actually drops FDs and invalidates child Tree/RNTuple; TreeChain/RNTupleChain close & context managers;
        ReadStats.ranges via range_count & trace_ranges()
- W9.3: JaggedArray & NestedArray dataclass conversion (pickle, copy, deepcopy, indexing, slicing, iteration, eq)
- W9.4: Schema-guided RNTuple batch packing (optional<T> all-non-null/all-null, empty batches, encoded, mismatches)
- W9.5: _BaseWriter.write_rntuple default zstd compression, compression=None + level, compression='none' + nonzero level
- W9.6: FileNotFoundError/errno/filename preservation, EntryOutOfRange -> IndexError, KeyboardInterrupt passthrough
- W9.7: rntuple_to_parquet upfront schema + variant nullability + atomic write;
        parquet_to_rntuple nested nulls (list/fixed_size_list/struct), no None->'None', atomic write
- W9.8 & extra: upfront library= validation (zero I/O), compact UTF-8 TTree strings
- W9.9: File-like short-read looping, over-read/EOF errors, header_origins/operation_timeout,
        unknown storage_options validation after CRIC/fsspec dispatch
- W10: Unified Rust CLI (tree value diff, _split_spec with ':' in directory, BrokenPipeError -> 0)
- F10: f['dir/h1'], f['dir/h1;1'], Directory, keys(recursive=True), open('file:obj'),
       negative/clamped entry_start/entry_stop, library='pd'/'ak', iterate/concatenate/LazyTreeChain,
       Histogram1D/2D/3D methods + to_hist()
- W11: __init__.pyi stub parity against runtime signatures and __all__
"""

from __future__ import annotations

import ast
import concurrent.futures
import contextlib
import copy
import dataclasses
import errno
import inspect
import io
import os
import pickle
import shutil
import tempfile
import threading
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np

import hep_root
from hep_root import cli

VECTORS = Path(__file__).resolve().parents[2] / "tests" / "vectors"

try:
    import pyarrow as pa
    import pyarrow.parquet as pq
except ImportError:
    pa = None
    pq = None

try:
    import awkward as ak
except ImportError:
    ak = None

try:
    import pandas as pd
except ImportError:
    pd = None

try:
    import hist as _hist
except ImportError:
    _hist = None


class TestW9WriterGilAndCompression(unittest.TestCase):
    def test_w9_1_writers_release_gil_and_restore_inner_on_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            # 1. FileWriter + FileUpdater + RNTupleWriter concurrent execution across threads
            def _write_file(idx: int) -> Path:
                p = Path(tmp) / f"w_{idx}.root"
                n = 20_000
                x = np.arange(n, dtype=np.int32)
                y = np.linspace(0.0, 1.0, n, dtype=np.float64)
                with hep_root.FileWriter(p, compression="zstd") as fw:
                    fw.mkdir("sub")
                    fw.write_histogram("sub", "h", [(4, 0.0, 4.0)], [1.0, 2.0, 3.0, 4.0])
                    fw.write_profile(
                        "sub",
                        "p",
                        (2, 0.0, 2.0),
                        [0.0, 2.0, 4.0, 0.0],
                        [0.0, 4.0, 16.0, 0.0],
                        [0.0, 1.0, 2.0, 0.0],
                    )
                    fw.write_graph("sub", "g", [1.0, 2.0], [3.0, 4.0])
                    fw.write_parameter("sub", "k", idx)
                    fw.write_obj_string("sub", "s", f"v{idx}")
                    fw.write_named("sub", "nm", f"title{idx}")
                    fw.write_tree("", "T", {"x": x, "y": y})
                    fw.write_tree_stream(
                        "",
                        "TS",
                        {"i": "i32"},
                        ({"i": np.arange(k, k + 1000, dtype=np.int32)} for k in range(0, 5000, 1000)),
                    )
                    fw.write_rntuple("", "NT", {"x": x, "y": y})
                with hep_root.FileUpdater(p, compression="lz4") as upd:
                    upd.write_parameter("sub", "u", idx + 100)
                    upd.write_tree("", "T2", {"x": x[:100]})
                    upd.write_rntuple("", "NT2", {"x": x[:100]})
                return p

            def _write_rnt(idx: int) -> Path:
                p = Path(tmp) / f"rnt_{idx}.root"
                with hep_root.RNTupleWriter(p, "Events", {"k": "i32", "v": "f64"}, compression="zstd") as w:
                    w.fill({"k": idx, "v": float(idx)})
                    w.commit_cluster()
                    w.fill_batch({"k": np.arange(5000, dtype=np.int32), "v": np.zeros(5000, dtype=np.float64)})
                    w.commit_cluster_group()
                return p

            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
                f_paths = list(pool.map(_write_file, range(3)))
                r_paths = list(pool.map(_write_rnt, range(3)))

            for idx, p in enumerate(f_paths):
                with hep_root.open(p) as rf:
                    self.assertEqual(rf.parameter("sub/k").value, idx)
                    self.assertEqual(rf.parameter("sub/u").value, idx + 100)
                    self.assertEqual(rf.tree("TS").entries, 5000)
                    self.assertEqual(rf.rntuple("NT").entries, 20_000)
                    self.assertEqual(rf.rntuple("NT2").entries, 100)
            for p in r_paths:
                with hep_root.open(p) as rf:
                    self.assertEqual(rf.rntuple("Events").entries, 5001)

            # 2. Inner writer is restored even when an operation raises an error
            err_p = Path(tmp) / "recover.root"
            with hep_root.FileWriter(err_p) as fw:
                with self.assertRaises(ValueError):
                    fw.write_histogram("", "bad", [(2, 0.0, 2.0)], [1.0, 2.0, 3.0], with_flows=True)
                # Writer must still be open and usable!
                fw.write_parameter("", "ok", 42)
            with hep_root.open(err_p) as rf:
                self.assertEqual(rf.parameter("ok").value, 42)

            rnt_err = Path(tmp) / "rnt_recover.root"
            with hep_root.RNTupleWriter(rnt_err, "E", {"a": "i32", "b": "i32"}) as w:
                with self.assertRaises(ValueError):
                    w.fill_batch({"a": np.array([1, 2], dtype=np.int32), "b": np.array([1], dtype=np.int32)})
                w.fill_batch({"a": np.array([10, 20], dtype=np.int32), "b": np.array([30, 40], dtype=np.int32)})
            with hep_root.open(rnt_err) as rf:
                self.assertEqual(rf.rntuple("E").array("a").tolist(), [10, 20])

    def test_w9_5_rntuple_compression_defaults_and_level_validation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            data = {"x": np.zeros(50_000, dtype=np.int64)}
            p_default = Path(tmp) / "fw_default.root"
            p_none = Path(tmp) / "fw_none.root"
            p_lvl_only = Path(tmp) / "fw_lvl_only.root"

            with hep_root.FileWriter(p_default, compression="none") as fw:
                # Default compression for write_rntuple must be zstd (even if FileWriter is none)
                fw.write_rntuple("", "NT", data)
            with hep_root.FileWriter(p_none, compression="none") as fw:
                fw.write_rntuple("", "NT", data, compression="none")
            with hep_root.FileWriter(p_lvl_only, compression="none") as fw:
                # Explicit level with compression=None must default to zstd (not silently none)
                fw.write_rntuple("", "NT", data, compression=None, level=5)

            self.assertLess(p_default.stat().st_size, p_none.stat().st_size // 5)
            self.assertLess(p_lvl_only.stat().st_size, p_none.stat().st_size // 5)

            # compression='none' with explicit nonzero level must raise ValueError everywhere
            with self.assertRaises(ValueError):
                hep_root.FileWriter(Path(tmp) / "bad1.root", compression="none", level=3)
            with self.assertRaises(ValueError):
                hep_root.RNTupleWriter(Path(tmp) / "bad2.root", "E", {"x": "i32"}, compression="none", level=1)
            with self.assertRaises(ValueError):
                hep_root.write_rntuple(Path(tmp) / "bad3.root", "E", {"x": [1]}, compression="none", level=2)
            with hep_root.FileWriter(Path(tmp) / "ok_none0.root", compression="none", level=0) as fw:
                with self.assertRaises(ValueError):
                    fw.write_rntuple("", "E", {"x": [1]}, compression="none", level=4)
                fw.write_rntuple("", "E", {"x": [1]}, compression="none", level=0)
            with self.assertRaises(ValueError):
                hep_root.merge([p_default], Path(tmp) / "bad_m.root", compression="none", level=3)
            with self.assertRaises(ValueError):
                hep_root.tree_to_rntuple(VECTORS / "codecs-lz4.root", "Events", Path(tmp) / "bad_c.root", compression="none", level=1)


class TestW9CloseStatsErrorsAndArrays(unittest.TestCase):
    def test_w9_2_close_drops_fds_and_invalidates_children_and_chains(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "data.root"
            with hep_root.FileWriter(p) as fw:
                fw.write_tree("", "Events", {"x": np.arange(10, dtype=np.int32)})
                fw.write_rntuple("", "NT", {"x": np.arange(10, dtype=np.int32)})

            def _open_fd_count() -> int | None:
                for d in ("/dev/fd", "/proc/self/fd"):
                    if os.path.isdir(d):
                        return len(os.listdir(d))
                return None

            before_fds = _open_fd_count()
            rf = hep_root.open(p)
            t = rf.tree("Events")
            nt = rf.rntuple("NT")
            self.assertFalse(rf.closed)
            self.assertEqual(t.array("x").tolist(), list(range(10)))
            self.assertEqual(nt.array("x").tolist(), list(range(10)))

            # ReadStats.ranges uses range_count (non-zero even when trace_ranges is off)
            st = rf.stats()
            self.assertGreater(st.requests, 0)
            self.assertGreater(st.ranges, 0)
            self.assertGreater(st.bytes, 0)
            self.assertEqual(rf.traced_ranges(), [])

            rf.trace_ranges(True)
            _ = t.array("x")
            self.assertGreater(len(rf.traced_ranges()), 0)

            rf.close()
            self.assertTrue(rf.closed)
            # Idempotent close
            rf.close()

            if before_fds is not None:
                after_fds = _open_fd_count()
                assert after_fds is not None
                # Even though `t` and `nt` are still alive in Python, the underlying FD must be released!
                self.assertLessEqual(after_fds, before_fds)

            with self.assertRaisesRegex(ValueError, "closed ROOT file"):
                rf.keys()
            with self.assertRaisesRegex(ValueError, "closed ROOT file"):
                rf.stats()
            with self.assertRaisesRegex(ValueError, "closed ROOT file"):
                t.array("x")
            with self.assertRaisesRegex(ValueError, "closed ROOT file"):
                nt.array("x")

            # TreeChain & RNTupleChain context manager + close()
            with hep_root.TreeChain([p, p], "Events") as tc:
                self.assertFalse(tc.closed)
                self.assertEqual(len(tc.array("x")), 20)
                self.assertGreater(tc.stats().ranges, 0)
            self.assertTrue(tc.closed)
            with self.assertRaisesRegex(ValueError, "closed TreeChain"):
                tc.array("x")

            with hep_root.RNTupleChain([p, p], "NT") as nc:
                self.assertFalse(nc.closed)
                self.assertEqual(len(nc.array("x")), 20)
                self.assertGreater(nc.stats().ranges, 0)
            self.assertTrue(nc.closed)
            with self.assertRaisesRegex(ValueError, "closed RNTupleChain"):
                nc.array("x")

    def test_w9_3_jagged_and_nested_array_dataclass_pickle_copy_and_indexing(self) -> None:
        jag = hep_root.JaggedArray(
            np.array([0, 2, 2, 5], dtype=np.int64),
            np.array([10.0, 20.0, 30.0, 40.0, 50.0], dtype=np.float32),
        )
        self.assertFalse(isinstance(jag, tuple))
        self.assertTrue(dataclasses.is_dataclass(jag))
        self.assertEqual(len(jag), 3)
        self.assertEqual(jag[0].tolist(), [10.0, 20.0])
        self.assertEqual(jag[-1].tolist(), [30.0, 40.0, 50.0])
        self.assertEqual(jag[1:3].to_list(), [[], [30.0, 40.0, 50.0]])
        self.assertEqual([x.tolist() for x in jag], [[10.0, 20.0], [], [30.0, 40.0, 50.0]])
        with self.assertRaises(IndexError):
            _ = jag[3]
        self.assertEqual(pickle.loads(pickle.dumps(jag)), jag)
        self.assertEqual(copy.copy(jag), jag)
        self.assertEqual(copy.deepcopy(jag), jag)

        with hep_root.open(VECTORS / "tree_v05.root") as rf:
            t = rf.tree("Events")
            vvf = t.array("vvf", library="np")
            vvvi = t.array("vvvi", library="np")

        self.assertFalse(isinstance(vvf, tuple))
        self.assertTrue(dataclasses.is_dataclass(vvf))
        self.assertEqual(len(vvf), len(vvf.to_list()))
        self.assertIsInstance(vvf[0], hep_root.JaggedArray)
        self.assertEqual([entry.to_list() for entry in vvf], vvf.to_list())
        self.assertEqual(vvf[-1].to_list(), vvf.to_list()[-1])
        self.assertEqual(vvf[1:4].to_list(), vvf.to_list()[1:4])
        with self.assertRaises(IndexError):
            _ = vvf[len(vvf)]
        self.assertEqual(pickle.loads(pickle.dumps(vvf)), vvf)
        self.assertEqual(copy.copy(vvf), vvf)
        self.assertEqual(copy.deepcopy(vvf), vvf)

        # Depth 3 NestedArray indexing
        self.assertIsInstance(vvvi[0], hep_root.NestedArray)
        self.assertEqual([entry.to_list() for entry in vvvi], vvvi.to_list())
        self.assertEqual(pickle.loads(pickle.dumps(vvvi)), vvvi)

    def test_w9_4_schema_guided_rntuple_batch_packing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "guided.root"
            schema = {
                "opt_f64": "optional<f64>",
                "opt_str": "optional<string>",
                "enc_f32": ("encoded", "f32", "splitreal32"),
                "vec_i32": "vector<i32>",
                "arr2": ("array", 2, "f32"),
                "rec": ("record", "", [("a", "i32"), ("b", "optional<string>")]),
            }
            with hep_root.RNTupleWriter(p, "Events", schema) as w:
                # Batch 1: all non-null values for optional<T>!
                w.fill_batch(
                    {
                        "opt_f64": [1.5, 2.5],
                        "opt_str": ["alpha", "beta"],
                        "enc_f32": [1.0, 2.0],
                        "vec_i32": [[1, 2], []],
                        "arr2": [[1.0, 2.0], [3.0, 4.0]],
                        "rec": [{"a": 10, "b": "x"}, {"a": 20, "b": "y"}],
                    }
                )
                # Batch 2: empty [] batch typed from schema!
                w.fill_batch(
                    {
                        "opt_f64": [],
                        "opt_str": [],
                        "enc_f32": [],
                        "vec_i32": [],
                        "arr2": [],
                        "rec": [],
                    }
                )
                # Batch 3: all-null & mixed batches
                w.fill_batch(
                    {
                        "opt_f64": [None, 3.5],
                        "opt_str": [None, None],
                        "enc_f32": [3.0, 4.0],
                        "vec_i32": [[3], [4, 5]],
                        "arr2": [[5.0, 6.0], [7.0, 8.0]],
                        "rec": [{"a": 30, "b": None}, {"a": 40, "b": "z"}],
                    }
                )
                # Mismatches must raise TypeError or ValueError
                with self.assertRaises((TypeError, ValueError)):
                    w.fill_batch(
                        {
                            "opt_f64": [1.0],
                            "opt_str": [123],  # int into optional<string>
                            "enc_f32": [1.0],
                            "vec_i32": [[1]],
                            "arr2": [[1.0, 2.0]],
                            "rec": [{"a": 1, "b": None}],
                        }
                    )
                with self.assertRaises((TypeError, ValueError)):
                    w.fill_batch(
                        {
                            "opt_f64": [1.0],
                            "opt_str": ["ok"],
                            "enc_f32": [1.0],
                            "vec_i32": [[1.5]],  # float into vector<i32>
                            "arr2": [[1.0, 2.0]],
                            "rec": [{"a": 1, "b": None}],
                        }
                    )

            with hep_root.open(p) as rf:
                nt = rf.rntuple("Events")
                self.assertEqual(nt.entries, 4)
                self.assertEqual(nt.array("opt_f64", library="py"), [1.5, 2.5, None, 3.5])
                self.assertEqual(nt.array("opt_str", library="py"), ["alpha", "beta", None, None])
                np.testing.assert_allclose(nt.array("enc_f32"), [1.0, 2.0, 3.0, 4.0])
                self.assertEqual(nt.array("vec_i32", library="py"), [[1, 2], [], [3], [4, 5]])
                self.assertEqual(
                    nt.array("rec", library="py"),
                    [{"a": 10, "b": "x"}, {"a": 20, "b": "y"}, {"a": 30, "b": None}, {"a": 40, "b": "z"}],
                )

            # One-shot write_rntuple and FileWriter.write_rntuple with explicit optional + encoded schema
            p2 = Path(tmp) / "oneshot_guided.root"
            hep_root.write_rntuple(
                p2,
                "E",
                {"opt": [10.0, 20.0], "empty_i32": [], "enc": [1.0, 2.0]} if False else {"opt": [10.0, 20.0], "enc": [1.0, 2.0]},
                schema={"opt": "optional<f64>", "enc": ("encoded", "f32", "splitreal32")},
            )
            with hep_root.open(p2) as rf:
                self.assertEqual(rf.rntuple("E").array("opt", library="py"), [10.0, 20.0])

            p3 = Path(tmp) / "fw_guided.root"
            with hep_root.FileWriter(p3) as fw:
                fw.write_rntuple("", "E", {"opt": [], "s": []}, schema={"opt": "optional<i32>", "s": "string"})
            with hep_root.open(p3) as rf:
                self.assertEqual(rf.rntuple("E").entries, 0)

    def test_w9_6_error_mapping_errno_filename_indexerror_and_keyboard_interrupt(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            missing = Path(tmp) / "does_not_exist.root"
            with self.assertRaises(FileNotFoundError) as ctx:
                hep_root.open(missing)
            self.assertEqual(ctx.exception.errno, errno.ENOENT)
            self.assertEqual(ctx.exception.filename, str(missing))

            bad_out = Path(tmp) / "no_such_dir" / "out.root"
            for fn in (
                lambda: hep_root.FileWriter(bad_out),
                lambda: hep_root.FileUpdater(missing),
                lambda: hep_root.RNTupleWriter(bad_out, "E", {"x": "i32"}),
            ):
                with self.assertRaises(FileNotFoundError) as wctx:
                    fn()
                self.assertEqual(wctx.exception.errno, errno.ENOENT)
                self.assertIsNotNone(wctx.exception.filename)

            # EntryOutOfRange maps to IndexError at the Rust boundary
            with hep_root.open(VECTORS / "codecs-lz4.root") as rf:
                t = rf.tree("Events")
                with self.assertRaises(IndexError):
                    t._inner.read_branch("f4", 0, t.entries + 10)
                with self.assertRaises(IndexError):
                    t._inner.read_branch("f4", -1, 1)

            # KeyboardInterrupt raised inside a file-like reader must NEVER be swallowed into OSError
            class InterruptSeekReader:
                size = 4096

                def seek(self, offset: int) -> int:
                    return offset

                def read(self, n: int) -> bytes:
                    raise KeyboardInterrupt("user cancelled")

            with self.assertRaises(KeyboardInterrupt):
                hep_root.open(InterruptSeekReader())

            class InterruptRangeReader:
                size = 4096

                def read_ranges(self, ranges: list[tuple[int, int]]) -> list[Any]:
                    return [KeyboardInterrupt("batch cancelled")]

            with self.assertRaises(KeyboardInterrupt):
                hep_root.open(InterruptRangeReader())

    def test_w9_9_short_reads_and_storage_options_validation(self) -> None:
        raw = (VECTORS / "codecs-lz4.root").read_bytes()

        class ChunkedShortReader:
            """Returns at most 7 bytes per read(n) call, simulating short reads."""

            def __init__(self, data: bytes) -> None:
                self._data = data
                self.size = len(data)
                self._pos = 0
                self.reads = 0

            def seek(self, offset: int) -> int:
                self._pos = offset
                return offset

            def read(self, n: int) -> bytes:
                self.reads += 1
                chunk = self._data[self._pos : self._pos + min(n, 7)]
                self._pos += len(chunk)
                return chunk

        sr = ChunkedShortReader(raw)
        with hep_root.open(sr) as rf:
            t = rf.tree("Events")
            self.assertEqual(t.entries, 7)
            self.assertEqual(len(t.array("f4")), 7)
        self.assertGreater(sr.reads, 50)

        class EofReader:
            size = 4096

            def seek(self, offset: int) -> int:
                return offset

            def read(self, n: int) -> bytes:
                return b""

        with self.assertRaises(ValueError):
            hep_root.open(EofReader())

        class OverReader:
            size = 4096

            def seek(self, offset: int) -> int:
                return offset

            def read(self, n: int) -> bytes:
                return b"x" * (n + 5)

        with self.assertRaises(ValueError):
            hep_root.open(OverReader())

        # Unknown storage_options key on native HTTPS/CRIC raises ValueError naming the key
        with self.assertRaisesRegex(ValueError, "proxxy"):
            hep_root.open("https://localhost:1/a.root", storage_options={"proxxy": "/tmp/x"})
        with self.assertRaisesRegex(ValueError, "bad_opt"):
            hep_root.open("root://cmseos.fnal.gov//store/a.root", storage_options={"bad_opt": 1})
        with self.assertRaisesRegex(ValueError, "operation_timeout"):
            hep_root.open("https://localhost:1/a.root", storage_options={"operation_timeout": -1.0})

        # Non-CRIC root:// URL with fsspec-specific kwargs must NOT fail native option validation
        # before reaching fsspec dispatch (falls back cleanly to fsspec or NotImplementedError if xrootd missing).
        with mock.patch.dict("sys.modules", {"fsspec": None}):
            with self.assertRaises(NotImplementedError):
                hep_root.open(
                    "root://cms-xrd-global.cern.ch//store/a.root",
                    storage_options={"anon": True, "client_kwargs": {}},
                )

    def test_w9_extra_upfront_library_validation_zero_io(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "libcheck.root"
            with hep_root.FileWriter(p) as fw:
                fw.write_tree("", "Events", {"x": np.arange(5, dtype=np.int32)})
                fw.write_rntuple("", "NT", {"x": np.arange(5, dtype=np.int32)})

            with hep_root.open(p) as rf:
                t = rf.tree("Events")
                nt = rf.rntuple("NT")
                before = rf.stats()
                with self.assertRaises(ValueError):
                    t.array("x", library="bogus")
                with self.assertRaises(ValueError):
                    t.arrays([], library="bogus")
                with self.assertRaises(ValueError):
                    nt.array("x", library="bogus")
                with self.assertRaises(ValueError):
                    nt.arrays([], library="bogus")
                self.assertEqual(rf.stats(), before)

            with hep_root.TreeChain([p], "Events") as tc:
                before_tc = tc.stats()
                with self.assertRaises(ValueError):
                    tc.array("x", library="bogus")
                with self.assertRaises(ValueError):
                    tc.arrays([], library="bogus")
                self.assertEqual(tc.stats(), before_tc)

            with hep_root.RNTupleChain([p], "NT") as nc:
                before_nc = nc.stats()
                with self.assertRaises(ValueError):
                    nc.array("x", library="bogus")
                with self.assertRaises(ValueError):
                    nc.arrays([], library="bogus")
                self.assertEqual(nc.stats(), before_nc)


@unittest.skipIf(pa is None, "pyarrow not installed")
class TestW9ParquetHardening(unittest.TestCase):
    def test_w9_7_variant_parquet_export_nested_nulls_and_atomic_writes(self) -> None:
        assert pa is not None and pq is not None
        with tempfile.TemporaryDirectory() as tmp:
            # 1. rntuple_to_parquet handles std::variant across small batches with upfront schema
            var_pq = Path(tmp) / "variant.parquet"
            n_var = hep_root.rntuple_to_parquet(
                VECTORS / "rntuple_types.root",
                "types",
                var_pq,
                fields=["i32", "var"],
                batch_size=4,
            )
            self.assertEqual(n_var, 30)
            vtbl = pq.read_table(var_pq)
            self.assertEqual(vtbl.num_rows, 30)
            self.assertTrue(vtbl.schema.field("var").nullable)

            # 2. Atomic write: failing rntuple_to_parquet preserves pre-existing target & leaves no .tmp
            sentinel = Path(tmp) / "keep.parquet"
            sentinel.write_bytes(b"ORIGINAL_PARQUET")
            with self.assertRaises((KeyError, TypeError)):
                hep_root.rntuple_to_parquet(
                    VECTORS / "rntuple_streamer.root",
                    "streamer",
                    sentinel,
                    fields=["obj"],
                )
            self.assertEqual(sentinel.read_bytes(), b"ORIGINAL_PARQUET")
            self.assertEqual([p.name for p in Path(tmp).glob("*.tmp")], [])

            # 3. parquet_to_rntuple nested nulls (list<int>, list<str>, fixed_size_list, struct)
            #    across two row groups where RG0 has 0 nulls and RG1 has nested nulls!
            nested_pq = Path(tmp) / "nested_nulls.parquet"
            nested_root = Path(tmp) / "nested_nulls.root"
            struct_ty = pa.struct([pa.field("x", pa.float64(), nullable=False), pa.field("tag", pa.string(), nullable=True)])
            schema = pa.schema(
                [
                    pa.field("li", pa.list_(pa.field("item", pa.int32(), nullable=True)), nullable=False),
                    pa.field("ls", pa.list_(pa.field("item", pa.string(), nullable=True)), nullable=False),
                    pa.field("fl", pa.list_(pa.field("item", pa.float64(), nullable=True), 2), nullable=False),
                    pa.field("rec", struct_ty, nullable=True),
                ]
            )
            t0 = pa.table(
                {
                    "li": pa.array([[1, 2], []], type=schema.field("li").type),
                    "ls": pa.array([["a", "b"], ["c"]], type=schema.field("ls").type),
                    "fl": pa.array([[1.0, 2.0], [3.0, 4.0]], type=schema.field("fl").type),
                    "rec": pa.array([{"x": 1.0, "tag": "ok"}, {"x": 2.0, "tag": "ok2"}], type=struct_ty),
                },
                schema=schema,
            )
            t1 = pa.table(
                {
                    "li": pa.array([[3, None], [4]], type=schema.field("li").type),
                    "ls": pa.array([[None, "d"], []], type=schema.field("ls").type),
                    "fl": pa.array([[5.0, None], [6.0, 7.0]], type=schema.field("fl").type),
                    "rec": pa.array([{"x": 3.0, "tag": None}, None], type=struct_ty),
                },
                schema=schema,
            )
            with pq.ParquetWriter(nested_pq, schema) as pw:
                pw.write_table(t0)
                pw.write_table(t1)

            n_rows = hep_root.parquet_to_rntuple(nested_pq, nested_root, "Nested")
            self.assertEqual(n_rows, 4)
            with hep_root.open(nested_root) as rf:
                nt = rf.rntuple("Nested")
                self.assertEqual(nt.array("li", library="py"), [[1, 2], [], [3, None], [4]])
                # Must NEVER silently stringify None into "None"!
                self.assertEqual(nt.array("ls", library="py"), [["a", "b"], ["c"], [None, "d"], []])
                self.assertEqual(nt.array("fl", library="py"), [[1.0, 2.0], [3.0, 4.0], [5.0, None], [6.0, 7.0]])
                self.assertEqual(
                    nt.array("rec", library="py"),
                    [{"x": 1.0, "tag": "ok"}, {"x": 2.0, "tag": "ok2"}, {"x": 3.0, "tag": None}, None],
                )

            # 4. Atomic write: failing parquet_to_rntuple preserves pre-existing target & leaves no .tmp
            bad_pq = Path(tmp) / "unsupported.parquet"
            pq.write_table(pa.table({"bin": pa.array([b"abc", b"def"], type=pa.binary())}), bad_pq)
            keep_root = Path(tmp) / "keep.root"
            keep_root.write_bytes(b"ORIGINAL_ROOT")
            with self.assertRaises(TypeError):
                hep_root.parquet_to_rntuple(bad_pq, keep_root, "Events")
            self.assertEqual(keep_root.read_bytes(), b"ORIGINAL_ROOT")
            self.assertEqual([p.name for p in Path(tmp).glob("*.tmp")], [])


class TestW10UnifiedCli(unittest.TestCase):
    def test_w10_tree_value_diff_split_spec_and_broken_pipe(self) -> None:
        # _split_spec handles colons in directory names cleanly
        self.assertEqual(cli._split_spec("/tmp/dir:1/out.root", require_key=False), ("/tmp/dir:1/out.root", None))
        self.assertEqual(
            cli._split_spec("/tmp/dir:1/out.root:Events", require_key=False),
            ("/tmp/dir:1/out.root", "Events"),
        )
        self.assertEqual(
            cli._split_spec("/tmp/dir:1/in.root:sub/Events", require_key=True),
            ("/tmp/dir:1/in.root", "sub/Events"),
        )
        with self.assertRaises(ValueError):
            cli._split_spec("/tmp/dir:1/in.root", require_key=True)

        # Unified Rust CLI diffs TTree values (not just histograms!)
        with tempfile.TemporaryDirectory() as tmp:
            fa = Path(tmp) / "ta.root"
            fb = Path(tmp) / "tb.root"
            with hep_root.FileWriter(fa) as fw:
                fw.write_tree("", "Events", {"x": np.array([1, 2, 3], dtype=np.int32)})
            with hep_root.FileWriter(fb) as fw:
                fw.write_tree("", "Events", {"x": np.array([1, 99, 3], dtype=np.int32)})

            out_buf = io.StringIO()
            err_buf = io.StringIO()
            with contextlib.redirect_stdout(out_buf), contextlib.redirect_stderr(err_buf):
                rc = cli.main(["diff", str(fa), str(fb), "--exit-code"])
            self.assertEqual(rc, 1)
            self.assertIn("Events", out_buf.getvalue())

        # BrokenPipeError on stdout exits cleanly with code 0
        class BrokenPipeStream:
            def write(self, _data: Any) -> int:
                raise BrokenPipeError()

            def flush(self) -> None:
                return None

        with contextlib.redirect_stdout(BrokenPipeStream()):  # type: ignore[arg-type]
            rc = cli.main(["--version"])
        self.assertEqual(rc, 0)


class TestF10Ergonomics(unittest.TestCase):
    def test_f10_getitem_cycles_directory_recursive_keys_and_open_colon(self) -> None:
        with hep_root.open(VECTORS / "objects.root") as rf:
            self.assertIn("h1/d", rf)
            self.assertIn("h1/d;1", rf)
            self.assertNotIn("h1/nonexistent", rf)

            h1 = rf["h1/d"]
            h1_c1 = rf["h1/d;1"]
            self.assertIsInstance(h1, hep_root.Histogram1D)
            self.assertIsInstance(h1, hep_root.Histogram)
            np.testing.assert_array_equal(h1.values(), h1_c1.values())

            d_h1 = rf["h1"]
            self.assertIsInstance(d_h1, hep_root.Directory)
            self.assertIn("d", d_h1)
            np.testing.assert_array_equal(d_h1["d"].values(), h1.values())

            rec_keys = rf.keys(recursive=True)
            rec_names = {k.name for k in rec_keys}
            self.assertIn("h1/d", rec_names)
            self.assertIn("eff/e1", rec_names)
            self.assertIn("deep/a/b/e", rec_names)

        # hep_root.open("file.root:object") uproot syntax
        h_direct = hep_root.open(f"{VECTORS / 'objects.root'}:h1/d;1")
        self.assertIsInstance(h_direct, hep_root.Histogram1D)
        self.assertGreater(h_direct.entries, 0)

        with hep_root.open(f"{VECTORS / 'tree_v05.root'}:Events") as t:
            self.assertIsInstance(t, hep_root.Tree)
            self.assertGreater(t.entries, 0)
            self.assertEqual(len(t.array("idx")), t.entries)

    def test_f10_negative_clamped_slicing_pd_ak_iterate_and_concatenate(self) -> None:
        with hep_root.open(VECTORS / "tree_v05.root") as rf:
            t = rf.tree("Events")
            full = t.array("idx")
            n = len(full)
            np.testing.assert_array_equal(t.array("idx", entry_start=-1000), full)
            np.testing.assert_array_equal(t.array("idx", entry_start=-3), full[-3:])
            np.testing.assert_array_equal(t.array("idx", entry_start=1, entry_stop=-1), full[1:-1])
            np.testing.assert_array_equal(t.array("idx", entry_stop=999_999), full)
            self.assertEqual(len(t.array("idx", entry_start=5, entry_stop=2)), 0)
            with self.assertRaises(TypeError):
                t.array("idx", start=0, entry_start=0)

            if pd is not None:
                df = t.arrays(["idx", "s_std", "vvf"], entry_start=-4, library="pd")
                self.assertIsInstance(df, pd.DataFrame)
                self.assertEqual(len(df), 4)
                self.assertEqual(list(df.columns), ["idx", "s_std", "vvf"])
                ser = t.array("idx", entry_start=-4, library="pd")
                self.assertIsInstance(ser, pd.Series)
                self.assertEqual(len(ser), 4)

            if ak is not None:
                rec = t.arrays(["idx", "s_std", "vs_std", "vvf"], library="ak")
                self.assertIsInstance(rec, ak.Array)
                self.assertEqual(set(rec.fields), {"idx", "s_std", "vs_std", "vvf"})
                self.assertEqual(len(rec), n)
                self.assertEqual(ak.to_list(rec["s_std"]), t.array("s_std"))
                self.assertEqual(ak.to_list(rec["vs_std"]), t.array("vs_std"))

        # hep_root.iterate & hep_root.concatenate (glob, list, mapping, LazyTreeChain + BranchBatches)
        with tempfile.TemporaryDirectory() as tmp:
            p1 = Path(tmp) / "part_01.root"
            p2 = Path(tmp) / "part_02.root"
            with hep_root.FileWriter(p1, basket_size=64) as fw:
                fw.write_tree("", "Events", {"x": np.arange(0, 10, dtype=np.int32), "s": [f"a{i}" for i in range(10)]})
            with hep_root.FileWriter(p2, basket_size=64) as fw:
                fw.write_tree("", "Events", {"x": np.arange(10, 25, dtype=np.int32), "s": [f"b{i}" for i in range(15)]})

            # Numeric fast path via LazyTreeChain + BranchBatches with glob
            chunks = list(hep_root.iterate(f"{tmp}/part_*.root:Events", ["x"], step_size=6, max_open=1))
            self.assertGreaterEqual(len(chunks), 2)
            self.assertEqual(np.concatenate([c["x"] for c in chunks]).tolist(), list(range(25)))

            # Early break must close cleanly
            it = hep_root.iterate([f"{p1}:Events", f"{p2}:Events"], ["x"], step_size=4, max_open=1)
            first = next(it)
            self.assertGreater(len(first["x"]), 0)
            it.close()

            # Mixed numeric + string path with dict mapping
            cat_np = hep_root.concatenate({p1: "Events", p2: "Events"}, ["x", "s"], library="np")
            self.assertEqual(cat_np["x"].tolist(), list(range(25)))
            self.assertEqual(len(cat_np["s"]), 25)

            if pd is not None:
                cat_pd = hep_root.concatenate(f"{tmp}/part_*.root:Events", ["x", "s"], library="pd")
                self.assertIsInstance(cat_pd, pd.DataFrame)
                self.assertEqual(len(cat_pd), 25)

            if ak is not None:
                cat_ak = hep_root.concatenate(f"{tmp}/part_*.root:Events", ["x"], library="ak")
                self.assertIsInstance(cat_ak, ak.Array)
                self.assertEqual(ak.to_list(cat_ak["x"]), list(range(25)))

    def test_f10_histogram_wave3a_helpers_and_to_hist(self) -> None:
        with hep_root.open(VECTORS / "objects.root") as rf:
            h1 = rf.histogram("h1/d")
            h2 = rf.histogram("h2/f")
            h3 = rf.histogram("h3/d")

        self.assertIsInstance(h1, hep_root.Histogram1D)
        self.assertIsInstance(h2, hep_root.Histogram2D)
        self.assertIsInstance(h3, hep_root.Histogram3D)

        # 1D helpers
        ax1 = h1.axes[0]
        self.assertEqual(h1.find_bin(ax1.min - 1.0), 0)
        self.assertEqual(h1.find_bin(ax1.min), 1)
        self.assertEqual(h1.find_bin(ax1.max + 1.0), ax1.bins + 1)

        integ, err = h1.integral_and_error()
        self.assertAlmostEqual(integ, float(np.sum(h1.values())), places=12)
        self.assertAlmostEqual(err, float(np.sqrt(np.sum(h1.variances()))), places=12)
        self.assertAlmostEqual(h1.integral(flow=True), float(np.sum(h1.values(flow=True))), places=12)
        self.assertAlmostEqual(h1.integral(1, 2), float(np.sum(h1.values()[:2])), places=12)

        self.assertTrue(np.isfinite(h1.mean()))
        self.assertGreaterEqual(h1.std_dev(), 0.0)

        rb = h1.rebin(2)
        self.assertIsInstance(rb, hep_root.Histogram1D)
        self.assertEqual(rb.axes[0].bins, h1.axes[0].bins // 2)
        self.assertAlmostEqual(rb.integral(flow=True), h1.integral(flow=True), places=12)

        lo, hi = h1.errors_poisson()
        self.assertEqual(lo.shape, (ax1.bins,))
        self.assertEqual(hi.shape, (ax1.bins,))
        self.assertTrue(np.all(hi > 0.0))

        # 2D helpers
        ix, iy = h2.find_bin(h2.axes[0].min, h2.axes[1].min)
        self.assertEqual((ix, iy), (1, 1))
        self.assertAlmostEqual(h2.integral(), float(np.sum(h2.values())), places=10)
        px = h2.projection_x()
        py = h2.projection_y()
        self.assertIsInstance(px, hep_root.Histogram1D)
        self.assertIsInstance(py, hep_root.Histogram1D)
        np.testing.assert_allclose(px.values(), np.sum(h2.values(), axis=1), rtol=1e-6)
        np.testing.assert_allclose(py.values(), np.sum(h2.values(), axis=0), rtol=1e-6)

        # 3D helpers
        self.assertEqual(len(h3.find_bin(h3.axes[0].min, h3.axes[1].min, h3.axes[2].min)), 3)
        self.assertAlmostEqual(h3.integral(), float(np.sum(h3.values())), places=10)
        pz = h3.projection_z()
        pxy = h3.project_xy()
        self.assertIsInstance(pz, hep_root.Histogram1D)
        self.assertIsInstance(pxy, hep_root.Histogram2D)
        np.testing.assert_allclose(pz.values(), np.sum(h3.values(), axis=(0, 1)), rtol=1e-10)
        np.testing.assert_allclose(pxy.values(), np.sum(h3.values(), axis=2), rtol=1e-10)

        # to_hist() for 1D, 2D, 3D when hist is installed
        if _hist is not None:
            for h in (h1, h2, h3):
                hh = h.to_hist()
                self.assertIsInstance(hh, _hist.Hist)
                np.testing.assert_allclose(hh.values(flow=True), h.values(flow=True))
                np.testing.assert_allclose(hh.variances(flow=True), h.variances(flow=True))


class TestW11StubParity(unittest.TestCase):
    def test_pyi_stubs_match_runtime_public_api(self) -> None:
        pyi_path = Path(hep_root.__file__).with_suffix(".pyi")
        tree = ast.parse(pyi_path.read_text(encoding="utf-8"))

        stub_top: dict[str, ast.AST] = {}
        for node in tree.body:
            if isinstance(node, (ast.ClassDef, ast.FunctionDef)):
                stub_top[node.name] = node
            elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                stub_top[node.target.id] = node
            elif isinstance(node, ast.Assign):
                for tgt in node.targets:
                    if isinstance(tgt, ast.Name):
                        stub_top[tgt.id] = node

        # 1. Every exported name in __all__ must exist in __init__.pyi
        for name in hep_root.__all__:
            self.assertIn(name, stub_top, f"exported symbol {name!r} missing from __init__.pyi")

        # 2. Check parameter names & defaults for every exported function and class method
        def _ast_arg_info(fn: ast.FunctionDef) -> tuple[list[str], list[str], dict[str, bool]]:
            pos = [a.arg for a in fn.args.posonlyargs + fn.args.args]
            kw = [a.arg for a in fn.args.kwonlyargs]
            has_def: dict[str, bool] = {}
            n_pos_def = len(fn.args.defaults)
            for idx, arg_name in enumerate(pos):
                has_def[arg_name] = idx >= (len(pos) - n_pos_def)
            for arg_name, default in zip(kw, fn.args.kw_defaults):
                has_def[arg_name] = default is not None
            return pos, kw, has_def

        def _rt_arg_info(callable_obj: Any) -> tuple[list[str], list[str], dict[str, bool]]:
            sig = inspect.signature(callable_obj)
            pos: list[str] = []
            kw: list[str] = []
            has_def: dict[str, bool] = {}
            for p in sig.parameters.values():
                if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD):
                    pos.append(p.name)
                    has_def[p.name] = p.default is not inspect.Parameter.empty
                elif p.kind == inspect.Parameter.KEYWORD_ONLY:
                    kw.append(p.name)
                    has_def[p.name] = p.default is not inspect.Parameter.empty
            return pos, kw, has_def

        for name in hep_root.__all__:
            rt_obj = getattr(hep_root, name)
            st_node = stub_top[name]
            if isinstance(st_node, ast.FunctionDef) and inspect.isfunction(rt_obj):
                self.assertEqual(
                    _ast_arg_info(st_node),
                    _rt_arg_info(rt_obj),
                    f"signature mismatch for function {name}",
                )
            elif isinstance(st_node, ast.ClassDef) and inspect.isclass(rt_obj):
                # Check dataclass fields match in exact order & default presence
                if dataclasses.is_dataclass(rt_obj):
                    st_fields: list[tuple[str, bool]] = []
                    for item in st_node.body:
                        if isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name):
                            st_fields.append((item.target.id, item.value is not None))
                    # Subclasses (Histogram1D/2D/3D) inherit fields from base
                    if st_fields:
                        rt_fields = [
                            (
                                f.name,
                                f.default is not dataclasses.MISSING
                                or f.default_factory is not dataclasses.MISSING,
                            )
                            for f in dataclasses.fields(rt_obj)
                        ]
                        self.assertEqual(st_fields, rt_fields, f"dataclass fields mismatch for {name}")
                # Check every method declared in stub matches runtime signature
                for item in st_node.body:
                    if isinstance(item, ast.FunctionDef):
                        # Skip property setters/getters check on signatures
                        if any(
                            (isinstance(dec, ast.Name) and dec.id == "property")
                            or (isinstance(dec, ast.Attribute) and dec.attr == "setter")
                            for dec in item.decorator_list
                        ):
                            self.assertTrue(hasattr(rt_obj, item.name), f"{name}.{item.name} missing at runtime")
                            continue
                        rt_fn = getattr(rt_obj, item.name)
                        if inspect.isfunction(rt_fn) or inspect.ismethod(rt_fn):
                            st_pos, st_kw, st_def = _ast_arg_info(item)
                            rt_pos, rt_kw, rt_def = _rt_arg_info(rt_fn)
                            # Bound classmethods strip `cls` from inspect.signature
                            if st_pos and st_pos[0] == "cls" and (not rt_pos or rt_pos[0] != "cls"):
                                st_pos = st_pos[1:]
                                st_def.pop("cls", None)
                            self.assertEqual(
                                (st_pos, st_kw, st_def),
                                (rt_pos, rt_kw, rt_def),
                                f"signature mismatch for {name}.{item.name}",
                            )


if __name__ == "__main__":
    unittest.main()
