"""Edge cases of the Python API: unusual NumPy and Arrow memory layouts, nulls, NaN and Inf, empty and truncated files."""

from __future__ import annotations

import os
import stat
import tempfile
import unittest
from pathlib import Path
from typing import Any

import numpy as np

import hep_root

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

VECTORS = Path(__file__).resolve().parents[2] / "tests" / "vectors"


class _TemporaryDirectoryTest(unittest.TestCase):
    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.dir = Path(directory.name)

    def tree_of(self, **columns: Any) -> dict[str, Any]:
        """Write a TTree with ``columns`` and return its arrays read back."""
        path = self.dir / "tree.root"
        with hep_root.FileWriter(path) as writer:
            writer.write_tree("", "t", columns)
        with hep_root.open(path) as file:
            return file.tree("t").arrays(list(columns))

    def rntuple_of(self, schema: Any = None, **columns: Any) -> tuple[dict[str, str], dict[str, Any]]:
        """Write an RNTuple with ``columns`` and return ``(cpp_types_by_path, values_by_name)``."""
        path = self.dir / "ntuple.root"
        hep_root.write_rntuple(path, "n", columns, schema=schema)
        with hep_root.open(path) as file:
            ntuple = file.rntuple("n")
            types = {field["path"]: field["type_name"] for field in ntuple.fields}
            return types, {name: ntuple.array(name, library="py") for name in columns}


def _layouts(values: np.ndarray) -> dict[str, np.ndarray]:
    """Return views/copies of ``values`` across all common NumPy memory layouts."""
    doubled = np.repeat(values, 2, axis=0)
    readonly = values.copy()
    readonly.flags.writeable = False
    offset = np.zeros(values.nbytes + 1, dtype=np.uint8)
    unaligned = offset[1:].view(values.dtype).reshape(values.shape)
    unaligned[...] = values
    return {
        "native": values,
        "big-endian": values.astype(values.dtype.newbyteorder(">")),
        "strided": doubled[::2],
        "reversed": values[::-1].copy()[::-1],
        "readonly": readonly,
        "unaligned": unaligned,
        "fortran": np.asfortranarray(values),
    }


class TestNumpyLayouts(_TemporaryDirectoryTest):
    def test_tree_columns(self) -> None:
        for dtype in (np.int16, np.uint32, np.int64, np.float32, np.float64):
            flat = np.arange(12, dtype=dtype)
            for layout, scalars in _layouts(flat).items():
                with self.subTest(dtype=dtype.__name__, layout=layout):
                    fixed = _layouts(flat.reshape(4, 3))[layout]
                    jagged = hep_root.JaggedArray(np.array([0, 5, 5, 9, 12]), scalars)
                    read = self.tree_of(fixed=fixed, jagged=jagged)
                    self.assertEqual(read["fixed"].to_list(), flat.reshape(4, 3).tolist())
                    self.assertEqual(read["jagged"].offsets.tolist(), [0, 5, 5, 9, 12])
                    for name in ("fixed", "jagged"):
                        np.testing.assert_array_equal(read[name].values, flat)
                        self.assertEqual(read[name].values.dtype, np.dtype(dtype))
                    np.testing.assert_array_equal(self.tree_of(x=scalars)["x"], flat)

    def test_rntuple_columns(self) -> None:
        for dtype, name in ((np.int16, "i16"), (np.uint64, "u64"), (np.float32, "f32"), (np.float64, "f64")):
            flat = np.arange(12, dtype=dtype)
            for layout, scalars in _layouts(flat).items():
                fixed = _layouts(flat.reshape(4, 3))[layout]
                for schema in (None, {"x": name}):
                    with self.subTest(dtype=name, layout=layout, schema=schema):
                        self.assertEqual(self.rntuple_of(schema, x=scalars)[1]["x"], flat.tolist())
                for schema in (None, {"x": ("array", 3, name)}, {"x": ("vector", name)}):
                    with self.subTest(dtype=name, layout=layout, schema=schema):
                        self.assertEqual(self.rntuple_of(schema, x=fixed)[1]["x"], flat.reshape(4, 3).tolist())

    def test_rows_of_no_columns(self) -> None:
        rows = self.rntuple_of({"x": "vector<f32>"}, x=np.empty((3, 0), dtype=np.float32))[1]["x"]
        self.assertEqual(rows, [[], [], []])

    def test_histogram_contents(self) -> None:
        contents = np.arange(6, dtype=np.float64).reshape(2, 3)
        path = self.dir / "hist.root"
        for layout, values in _layouts(contents).items():
            with self.subTest(layout=layout):
                with hep_root.FileWriter(path) as writer:
                    writer.write_histogram("", "h", [(2, 0.0, 1.0), (3, 0.0, 1.0)], values, variances=values)
                with hep_root.open(path) as file:
                    hist = file.histogram("h")
                np.testing.assert_array_equal(hist.values(), contents)
                np.testing.assert_array_equal(hist.variances(), contents)


@unittest.skipIf(pa is None, "pyarrow is not installed")
class TestArrowColumns(_TemporaryDirectoryTest):
    def test_null_rows_are_not_written_as_empty_ones(self) -> None:
        columns = {
            "lists": pa.array([[1, 2], None, [], [3]], type=pa.large_list(pa.int32())),
            "pairs": pa.array([[1.0, 2.0], None, [3.0, 4.0], None], type=pa.list_(pa.float64(), 2)),
            "records": pa.array([{"a": 1}, None, {"a": 2}, {"a": 3}]),
            "items": pa.array([[1, None], [], [None], [2]], type=pa.list_(pa.int64())),
            "words": pa.array(["a", None, "", "b"]),
        }
        types, read = self.rntuple_of(**columns)
        self.assertEqual(read, {name: column.to_pylist() for name, column in columns.items()})
        for name in ("lists", "pairs", "records", "words"):
            self.assertTrue(types[name].startswith("std::optional<"), types[name])
        self.assertFalse(types["items"].startswith("std::optional<"), types["items"])

    def test_slices_and_chunks(self) -> None:
        lists = pa.array([[9], [1, 2], [], [3]], type=pa.list_(pa.int32()))
        pairs = pa.array([[9, 9], [1, 2], [3, 4], [5, 6]], type=pa.list_(pa.int32(), 2))
        for column in (lists, pairs):
            expected = column.to_pylist()[1:]
            for part in (column[1:], pa.chunked_array([column[1:3], column[3:]])):
                with self.subTest(type=str(column.type), chunks=getattr(part, "num_chunks", 0)):
                    self.assertEqual(self.rntuple_of(x=part)[1]["x"], expected)
        self.assertEqual(self.tree_of(x=pa.chunked_array([lists[1:3], lists[3:]]))["x"].to_list(), [[1, 2], [], [3]])

    @unittest.skipUnless(hasattr(pa, "ListViewArray"), "this pyarrow has no list views")
    def test_list_views(self) -> None:
        values = pa.array([1, 2, 3], type=pa.int32())
        # Out-of-order and overlapping slices (valid for Arrow list views, invalid for standard list arrays).
        views = pa.ListViewArray.from_arrays(pa.array([2, 0, 1, 0], pa.int32()), pa.array([1, 2, 2, 0], pa.int32()), values)
        expected = [[3], [1, 2], [2, 3], []]
        self.assertEqual(self.rntuple_of(x=views)[1]["x"], expected)
        self.assertEqual(self.rntuple_of({"x": "vector<i32>"}, x=views[1:])[1]["x"], expected[1:])
        self.assertEqual(self.tree_of(x=views)["x"].to_list(), expected)

        in_order = pa.array([[1.0], [2.0, 3.0], None, []], type=pa.list_view(pa.float64()))
        pq.write_table(pa.table({"x": in_order}), self.dir / "views.parquet")
        hep_root.parquet_to_rntuple(self.dir / "views.parquet", self.dir / "views.root", "n")
        with hep_root.open(self.dir / "views.root") as file:
            self.assertEqual(file.rntuple("n").array("x", library="py"), in_order.to_pylist())

    def test_optional_records_with_required_fields_reach_parquet(self) -> None:
        record = pa.struct([pa.field("a", pa.int64(), nullable=False)])
        table = pa.table({"r": pa.array([{"a": 1}, None, {"a": 3}], type=record)})
        source, ntuple, copy = (self.dir / name for name in ("in.parquet", "n.root", "out.parquet"))
        pq.write_table(table, source)
        hep_root.parquet_to_rntuple(source, ntuple, "n")
        self.assertEqual(hep_root.rntuple_to_parquet(ntuple, "n", copy), 3)
        self.assertEqual(pq.read_table(copy).to_pydict(), table.to_pydict())

    def test_converted_files_have_ordinary_permissions_and_leave_nothing_behind(self) -> None:
        pq.write_table(pa.table({"x": [1, 2]}), self.dir / "in.parquet")
        hep_root.parquet_to_rntuple(self.dir / "in.parquet", self.dir / "n.root", "n")
        hep_root.rntuple_to_parquet(self.dir / "n.root", "n", self.dir / "out.parquet")
        pq.write_table(pa.table({"when": pa.array([0], pa.timestamp("s"))}), self.dir / "unsupported.parquet")
        with self.assertRaisesRegex(TypeError, "unsupported Arrow/Parquet type"):
            hep_root.parquet_to_rntuple(self.dir / "unsupported.parquet", self.dir / "never.root", "n")
        with self.assertRaises(KeyError):
            hep_root.rntuple_to_parquet(self.dir / "n.root", "n", self.dir / "never.parquet", fields=["nope"])
        self.assertEqual(
            sorted(os.listdir(self.dir)), ["in.parquet", "n.root", "out.parquet", "unsupported.parquet"]
        )
        (self.dir / "ordinary").write_bytes(b"")
        ordinary = stat.S_IMODE((self.dir / "ordinary").stat().st_mode)
        for name in ("n.root", "out.parquet"):
            self.assertEqual(stat.S_IMODE((self.dir / name).stat().st_mode), ordinary, name)


@unittest.skipIf(pa is None or ak is None, "awkward and pyarrow are not both installed")
class TestAwkwardColumns(_TemporaryDirectoryTest):
    def test_columns_without_a_schema(self) -> None:
        rows = {
            "numbers": [1, 2, 3],
            "lists": [[1.5, 2.5], [], [3.5]],
            "words": ["a", "", "é"],
            "lists_of_words": [["a", "b"], [], ["c"]],
            "records": [{"a": 1, "b": 0.5}, {"a": 2, "b": 1.5}, {"a": 3, "b": 2.5}],
            "missing": [1, None, 3],
        }
        columns = {name: ak.Array(values) for name, values in rows.items()}
        self.assertEqual(self.rntuple_of(**columns)[1], rows)

    def test_columns_with_a_schema(self) -> None:
        column = ak.Array([[1, 2], [], [3]])
        self.assertEqual(self.rntuple_of({"x": "vector<f32>"}, x=column)[1]["x"], [[1.0, 2.0], [], [3.0]])


class TestSpecialValues(_TemporaryDirectoryTest):
    def test_nan_and_infinite_weights(self) -> None:
        weights = np.array([1.0, np.nan, np.inf, -np.inf, -0.0])
        path = self.dir / "hist.root"
        with hep_root.FileWriter(path) as writer:
            writer.write_histogram("", "h", [(5, 0.0, 5.0)], weights, variances=np.abs(weights))
            writer.write_tree("", "t", {"w": weights, "w32": weights.astype(np.float32)})
            writer.write_rntuple("", "n", {"w": weights})
        with hep_root.open(path) as file:
            hist = file.histogram("h")
            np.testing.assert_array_equal(hist.values(), weights)
            np.testing.assert_array_equal(hist.variances(), np.abs(weights))
            np.testing.assert_array_equal(hist.errors(), np.sqrt(np.abs(weights)))
            self.assertTrue(np.isnan(hist.integral()))
            self.assertEqual(hist.integral((1, 1)), 1.0)
            self.assertEqual(hist.integral((3, 3)), np.inf)
            np.testing.assert_array_equal(hist.rebin(5).values(), [np.nan])
            for read in (file.tree("t").array("w"), file.rntuple("n").array("w")):
                self.assertEqual(read.tobytes(), weights.tobytes())
            np.testing.assert_array_equal(file.tree("t").array("w32"), weights.astype(np.float32))

    def test_timeouts_and_retries_out_of_range(self) -> None:
        url = "http://127.0.0.1:9/f.root"
        for option in ("timeout", "connect_timeout", "read_timeout", "operation_timeout"):
            for seconds in (1e20, 1e300):
                with self.subTest(option=option, seconds=seconds), self.assertRaisesRegex(ValueError, "too long"):
                    hep_root.open(url, storage_options={option: seconds})


class TestEmptyAndTruncated(_TemporaryDirectoryTest):
    def test_no_entries(self) -> None:
        path = self.dir / "empty.root"
        columns = {
            "x": np.empty(0, dtype=np.float32),
            "fixed": np.empty((0, 3), dtype=np.int32),
            "jagged": hep_root.JaggedArray(np.zeros(1, dtype=np.int64), np.empty(0, dtype=np.int16)),
        }
        with hep_root.FileWriter(path) as writer:
            writer.write_tree("", "t", columns)
            writer.write_rntuple("", "n", columns)
        with hep_root.open(path) as file:
            for reader in (file.tree("t"), file.rntuple("n")):
                with self.subTest(reader=type(reader).__name__):
                    self.assertEqual(reader.entries, 0)
                    read = reader.arrays()
                    self.assertEqual(sorted(read), sorted(columns))
                    self.assertEqual((read["x"].dtype, read["x"].shape), (np.dtype(np.float32), (0,)))
                    fixed, jagged = read["fixed"], read["jagged"]
                    fixed_values = fixed.values if isinstance(fixed, hep_root.JaggedArray) else fixed
                    self.assertEqual((fixed_values.dtype, fixed_values.size), (np.dtype(np.int32), 0))
                    self.assertEqual((jagged.values.dtype, jagged.to_list()), (np.dtype(np.int16), []))
                    self.assertEqual(sum(len(batch["x"]) for batch in reader.iterate(["x"])), 0)
                    self.assertEqual(reader.arrays(library="py"), {"x": [], "fixed": [], "jagged": []})
        for chain in (hep_root.TreeChain([path, path], "t"), hep_root.RNTupleChain([path, path], "n")):
            self.assertEqual(chain.entries, 0)
            self.assertEqual(len(chain.array("x")), 0)

    def test_truncated_files_raise_ordinary_errors(self) -> None:
        def read_everything(raw: bytes) -> None:
            with hep_root.open(raw) as file:
                for key in file.keys(recursive=True):
                    item = file[key.name]
                    if hasattr(item, "arrays"):
                        item.arrays(library="py")

        for name in ("tree_v05.root", "objects.root", "rntuple_codecs.root", "roofit_v06.root"):
            raw = (VECTORS / name).read_bytes()
            for length in sorted({0, 1, 4, 63, 64, 100, 300, *range(0, len(raw), len(raw) // 40 + 1), len(raw) - 1}):
                with self.subTest(file=name, length=length):
                    try:
                        read_everything(raw[:length])
                    except (ValueError, OSError, KeyError, TypeError):
                        continue
                    self.assertGreater(length, 300, "a file this short cannot be read")


if __name__ == "__main__":
    unittest.main()
