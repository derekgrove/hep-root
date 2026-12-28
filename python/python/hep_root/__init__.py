"""Pure-Rust ROOT file I/O for Python without a ROOT installation.

Provides reading, writing, updating, merging, and format conversion for CERN ROOT files,
designed to interoperate with NumPy, PyArrow, Awkward Array, Polars, and Scikit-HEP:

- RooFit, CMS Combine, and RooStats reading (``RooWorkspace`` and ``Workspace.diff``,
  ``RooFitResult``, ``RooArgSet``/``RooArgList``, ``RooDataHist``, ``RooDataSet``,
  ``RooHistPdf``, ``RooFormulaVar``, ``ModelConfig``, ``HypoTestResult``,
  ``HypoTestInverterResult``);
- Reading and writing ``TH1``-``TH3``, ``TProfile``-``TProfile3D``, ``TEfficiency`` (with
  ROOT-compatible intervals across all 9 statistic options), ``TGraph*``, and metadata keys;
- ``hadd``-style merging (:func:`merge`), streaming ``TTree`` to Format 1.0
  ``ROOT::RNTuple`` conversion (:func:`tree_to_rntuple`), and Parquet/RNTuple conversion
  (:func:`rntuple_to_parquet`, :func:`parquet_to_rntuple`);
- Format 1.0 ``ROOT::RNTuple`` reading and writing, streaming 64-bit ``FileWriter``,
  append-only ``FileUpdater``, and ``open(...)`` / chains / merge / conversion over local paths,
  native WLCG/EOS ``root://``, ``davs://``, and ``https://`` URLs (with automatic local VOMS
  proxy discovery and ``multipart/byteranges`` coalescing), bytes, and file-like/``fsspec``
  objects;
- GIL-free multi-threaded decompression and bulk columnar decoding.
"""

from __future__ import annotations

import glob as _glob
import math as _math
import os as _os
import struct as _struct
import tempfile as _tempfile
import urllib.parse as _urlparse
import urllib.request as _urlrequest
from dataclasses import dataclass, field, replace as _dc_replace
from typing import Any, Iterable, Iterator, Mapping, NamedTuple, Sequence

import numpy as _np

from . import _hep_root as _ext
from ._hep_root import __version__, classify
from .cli import _split_spec as _split_object_spec


# ---------------------------------------------------------------------------
# Public value types


class ReadStats(NamedTuple):
    """Positioned I/O statistics recorded by a reader or chain."""

    requests: int
    ranges: int
    bytes: int


@dataclass(frozen=True)
class KeyInfo:
    """Metadata of one ``TKey`` in a ROOT directory."""

    name: str
    title: str
    class_name: str
    cycle: int
    kind: str
    seek_key: int
    nbytes: int
    obj_len: int


@dataclass(frozen=True)
class BranchInfo:
    """Metadata of one ``TTree`` branch."""

    name: str
    path: str
    class_name: str
    leaf_type: str
    entries: int
    is_string: bool
    is_string_vector: bool
    is_nested: bool
    is_object: bool
    has_subbranches: bool


@dataclass(frozen=True)
class MergeReport:
    """Summary returned by :func:`merge`."""

    files_merged: int
    objects_merged: int
    trees_merged: int
    trees_fast_copied: int
    trees_reencoded: int
    rntuples_merged: int
    directories_created: int
    objects_skipped: list[tuple[str, str]] = field(default_factory=list)


@dataclass(frozen=True)
class ConvertReport:
    """Summary returned by :func:`tree_to_rntuple`."""

    entries: int
    fields_converted: list[str]
    branches_skipped: list[tuple[str, str]]
    clusters: int


@dataclass(frozen=True)
class ProxyStatus:
    """Diagnostic status of an RFC 3820 VOMS grid proxy certificate."""

    state: str
    usable: bool
    path: str | None
    rule: str | None
    tried: list[str]
    identity: str | None
    expires: str | None
    seconds_left: int | None
    organisation: str | None
    attributes_expire: str | None
    attributes_left: int | None
    warning: str | None
    message: str
    renew: bool


def proxy_status(proxy: str | None = None) -> ProxyStatus:
    """Inspect the local (or explicitly specified) RFC 3820 VOMS grid proxy certificate."""
    return ProxyStatus(**_ext.proxy_status(proxy))


def resolve_url(url: str, *, door: str | None = None) -> dict[str, Any]:
    """Resolve a ``root://``, ``davs://``, ``https://``, or ``http://`` URL via WLCG CRIC doors."""
    return dict(_ext.resolve_url(url, door))


@dataclass(frozen=True, slots=True)
class JaggedArray:
    """1D variable-length numeric array: ``int64`` ``offsets`` (length ``n + 1``) + flat ``values``."""

    offsets: _np.ndarray
    values: _np.ndarray

    def __len__(self) -> int:
        return max(0, len(self.offsets) - 1)

    def __getitem__(self, index: int | slice) -> Any:
        n = len(self)
        if isinstance(index, slice):
            start, stop, step = index.indices(n)
            if step == 1:
                if start >= stop:
                    return JaggedArray(_np.zeros(1, dtype=_np.int64), self.values[:0])
                base = int(self.offsets[start])
                end = int(self.offsets[stop])
                sub_offs = _np.asarray(self.offsets[start : stop + 1], dtype=_np.int64) - base
                return JaggedArray(sub_offs, self.values[base:end])
            rows = [self[i] for i in range(start, stop, step)]
            offs = _np.zeros(len(rows) + 1, dtype=_np.int64)
            pos = 0
            for i, row in enumerate(rows):
                pos += len(row)
                offs[i + 1] = pos
            flat = _np.concatenate(rows) if rows and pos > 0 else self.values[:0]
            return JaggedArray(offs, flat)
        if not isinstance(index, (int, _np.integer)) or isinstance(index, bool):
            raise TypeError(f"JaggedArray indices must be integers or slices, not {type(index).__name__}")
        idx = int(index)
        if idx < 0:
            idx += n
        if idx < 0 or idx >= n:
            raise IndexError(idx)
        return self.values[int(self.offsets[idx]) : int(self.offsets[idx + 1])]

    def __iter__(self) -> Iterator[_np.ndarray]:
        for i in range(len(self)):
            yield self.values[int(self.offsets[i]) : int(self.offsets[i + 1])]

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, JaggedArray):
            return NotImplemented
        return bool(_np.array_equal(self.offsets, other.offsets) and _np.array_equal(self.values, other.values))

    def to_list(self) -> list[list[Any]]:
        return [self[i].tolist() for i in range(len(self))]

    def to_arrow(self) -> Any:
        import pyarrow as pa

        return pa.LargeListArray.from_arrays(pa.array(self.offsets, type=pa.int64()), pa.array(self.values))

    def to_awkward(self) -> Any:
        import awkward as ak

        return ak.Array(ak.contents.ListOffsetArray(ak.index.Index64(self.offsets), ak.contents.NumpyArray(self.values)))

    def to_polars(self) -> Any:
        import polars as pl

        return pl.from_arrow(self.to_arrow())


@dataclass(frozen=True, slots=True)
class NestedArray:
    """Multi-level jagged numeric array (``std::vector<std::vector<T>>`` and deeper)."""

    offsets: list[_np.ndarray]
    values: _np.ndarray

    @property
    def depth(self) -> int:
        return len(self.offsets)

    def __len__(self) -> int:
        return max(0, len(self.offsets[0]) - 1) if self.offsets else 0

    def _entry(self, idx: int) -> Any:
        lo = int(self.offsets[0][idx])
        hi = int(self.offsets[0][idx + 1])
        if len(self.offsets) == 1:
            return self.values[lo:hi]
        sub_offsets: list[_np.ndarray] = []
        cur_lo, cur_hi = lo, hi
        for level_offs in self.offsets[1:]:
            base = int(level_offs[cur_lo])
            next_hi = int(level_offs[cur_hi])
            sub_offsets.append(_np.asarray(level_offs[cur_lo : cur_hi + 1], dtype=_np.int64) - base)
            cur_lo, cur_hi = base, next_hi
        sub_vals = self.values[cur_lo:cur_hi]
        if len(sub_offsets) == 1:
            return JaggedArray(sub_offsets[0], sub_vals)
        return NestedArray(sub_offsets, sub_vals)

    def __getitem__(self, index: int | slice) -> Any:
        n = len(self)
        if isinstance(index, slice):
            start, stop, step = index.indices(n)
            if step == 1 and self.offsets:
                if start >= stop:
                    return NestedArray([_np.zeros(1, dtype=_np.int64) for _ in self.offsets], self.values[:0])
                sub_offsets: list[_np.ndarray] = []
                cur_lo, cur_hi = start, stop
                for level_offs in self.offsets:
                    base = int(level_offs[cur_lo])
                    next_hi = int(level_offs[cur_hi])
                    sub_offsets.append(_np.asarray(level_offs[cur_lo : cur_hi + 1], dtype=_np.int64) - base)
                    cur_lo, cur_hi = base, next_hi
                return NestedArray(sub_offsets, self.values[cur_lo:cur_hi])
            return [self._entry(i) for i in range(start, stop, step)]
        if not isinstance(index, (int, _np.integer)) or isinstance(index, bool):
            raise TypeError(f"NestedArray indices must be integers or slices, not {type(index).__name__}")
        idx = int(index)
        if idx < 0:
            idx += n
        if idx < 0 or idx >= n:
            raise IndexError(idx)
        return self._entry(idx)

    def __iter__(self) -> Iterator[Any]:
        for i in range(len(self)):
            yield self._entry(i)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, NestedArray):
            return NotImplemented
        if len(self.offsets) != len(other.offsets):
            return False
        return bool(
            all(_np.array_equal(a, b) for a, b in zip(self.offsets, other.offsets))
            and _np.array_equal(self.values, other.values)
        )

    def to_list(self) -> list[Any]:
        def _slice(level: int, start: int, stop: int) -> list[Any]:
            offs = self.offsets[level]
            if level == len(self.offsets) - 1:
                return [self.values[int(offs[i]) : int(offs[i + 1])].tolist() for i in range(start, stop)]
            return [_slice(level + 1, int(offs[i]), int(offs[i + 1])) for i in range(start, stop)]

        return _slice(0, 0, len(self))

    def to_arrow(self) -> Any:
        import pyarrow as pa

        arr: Any = pa.array(self.values)
        for offs in reversed(self.offsets):
            arr = pa.LargeListArray.from_arrays(pa.array(offs, type=pa.int64()), arr)
        return arr

    def to_awkward(self) -> Any:
        import awkward as ak

        node: Any = ak.contents.NumpyArray(self.values)
        for offs in reversed(self.offsets):
            node = ak.contents.ListOffsetArray(ak.index.Index64(offs), node)
        return ak.Array(node)

    def to_polars(self) -> Any:
        import polars as pl

        return pl.from_arrow(self.to_arrow())


# ---------------------------------------------------------------------------
# RooFit & RooStats value types


@dataclass(frozen=True)
class Variable:
    """A ``RooRealVar`` read from a ``RooFitResult``, ``RooArgSet``/``RooArgList``, or ``RooWorkspace``."""

    name: str
    title: str
    value: float
    error: float
    has_error: bool
    error_low: float
    error_high: float
    has_asym_error: bool
    min: float
    max: float
    constant: bool


@dataclass(frozen=True)
class FitResult:
    """A ``RooFitResult`` read without ROOT."""

    name: str
    title: str
    status: int
    covariance_quality: int
    min_nll: float
    edm: float
    invalid_nll: int
    status_history: list[tuple[str, int]]
    constant_parameters: list[Variable]
    initial_parameters: list[Variable]
    final_parameters: list[Variable]
    correlation: _np.ndarray
    covariance: _np.ndarray
    global_correlations: _np.ndarray

    def parameter(self, name: str) -> Variable | None:
        for v in self.final_parameters:
            if v.name == name:
                return v
        return None

    def correlation_between(self, a: str, b: str) -> float | None:
        names = [v.name for v in self.final_parameters]
        if a not in names or b not in names or self.correlation.ndim != 2:
            return None
        return float(self.correlation[names.index(a), names.index(b)])

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "title": self.title,
            "status": self.status,
            "covariance_quality": self.covariance_quality,
            "min_nll": self.min_nll,
            "edm": self.edm,
            "invalid_nll": self.invalid_nll,
            "status_history": list(self.status_history),
            "constant_parameters": [v.__dict__ for v in self.constant_parameters],
            "initial_parameters": [v.__dict__ for v in self.initial_parameters],
            "final_parameters": [v.__dict__ for v in self.final_parameters],
            "correlation": self.correlation.tolist(),
            "covariance": self.covariance.tolist(),
            "global_correlations": self.global_correlations.tolist(),
        }


@dataclass(frozen=True)
class Node:
    class_name: str
    name: str
    title: str


@dataclass(frozen=True)
class Category:
    name: str
    title: str
    states: list[tuple[str, int]]
    index: int


@dataclass(frozen=True)
class Dataset:
    class_name: str
    name: str
    title: str
    entries: int | None
    tree: str | None
    sum_entries: float | None
    weight_variable: str | None


@dataclass(frozen=True)
class NamedSet:
    name: str
    members: list[str]
    variables: list[Variable]


@dataclass(frozen=True)
class DataHistAxis:
    """One axis of a ``RooDataHist`` (``kind == 'Real'`` or ``'Category'``)."""

    kind: str
    name: str
    title: str
    bins: int
    min: float | None
    max: float | None
    edges: _np.ndarray | None
    uniform: bool
    states: list[tuple[str, int]]

    def __len__(self) -> int:
        return self.bins


@dataclass(frozen=True)
class DataHist:
    """A ``RooDataHist`` binned RooFit dataset."""

    name: str
    title: str
    axes: list[DataHistAxis]
    weights: _np.ndarray
    sumw2: _np.ndarray
    errors_low: _np.ndarray
    errors_high: _np.ndarray
    bin_volumes: _np.ndarray
    bin_errors: _np.ndarray
    sum_entries: float

    @property
    def num_bins(self) -> int:
        return int(self.weights.size)


@dataclass(frozen=True)
class DataColumn:
    """One observable column of a ``RooDataSet`` (``kind == 'Real'`` or ``'Category'``)."""

    kind: str
    name: str
    title: str
    values: _np.ndarray | None
    states: list[tuple[str, int]]
    indices: _np.ndarray | None


@dataclass(frozen=True)
class DataSetData:
    """A ``RooDataSet`` with extracted observable column arrays and optional event weights."""

    name: str
    title: str
    store_class: str
    entries: int
    sum_entries: float | None
    weight_variable: str | None
    columns: list[DataColumn]
    weights: _np.ndarray | None
    weight_errors_low: _np.ndarray | None
    weight_errors_high: _np.ndarray | None

    def column(self, name: str) -> DataColumn | None:
        for col in self.columns:
            if col.name == name:
                return col
        return None

    def real_column(self, name: str) -> _np.ndarray | None:
        col = self.column(name)
        if col is not None and col.kind == "Real":
            return col.values
        return None

    def category_column(self, name: str) -> tuple[list[tuple[str, int]], _np.ndarray] | None:
        col = self.column(name)
        if col is not None and col.kind == "Category" and col.indices is not None:
            return (col.states, col.indices)
        return None


@dataclass(frozen=True)
class HistPdf:
    """A ``RooHistPdf`` histogram-based probability density function."""

    name: str
    title: str
    data_hist: DataHist
    interpolation_order: int
    unit_norm: bool
    cdf_boundaries: bool
    pdf_observables: list[str]
    hist_observables: list[str]


@dataclass(frozen=True)
class FormulaVar:
    """A ``RooFormulaVar`` formula-defined real-valued function."""

    name: str
    title: str
    expression: str
    dependents: list[str]
    servers: list[str]


@dataclass(frozen=True)
class ModelConfig:
    """A ``RooStats::ModelConfig`` statistical model specification."""

    name: str
    title: str
    pdf_name: str
    prior_pdf_name: str
    data_name: str
    proto_data_name: str
    snapshot_name: str
    poi_set: str
    nuisance_set: str
    observables_set: str
    global_observables_set: str
    conditional_observables_set: str
    constraint_parameters_set: str
    external_constraints_set: str
    poi: list[str]
    nuisance_parameters: list[str]
    observables: list[str]
    global_observables: list[str]


@dataclass(frozen=True)
class SamplingDistribution:
    """A ``RooStats::SamplingDistribution`` test-statistic or p-value sample distribution."""

    name: str
    title: str
    var_name: str
    values: _np.ndarray
    weights: _np.ndarray


@dataclass(frozen=True)
class HypoTestResult:
    """A ``RooStats::HypoTestResult`` result of a single hypothesis test."""

    name: str
    title: str
    null_pvalue: float
    alternate_pvalue: float
    null_pvalue_error: float
    alternate_pvalue_error: float
    test_statistic_data: float
    pvalue_is_right_tail: bool
    background_is_alt: bool
    null_distribution: SamplingDistribution | None
    alt_distribution: SamplingDistribution | None

    @property
    def cl_b(self) -> float:
        """``CLb()``: confidence level of the background-only hypothesis."""
        return self.null_pvalue if not self.background_is_alt else self.alternate_pvalue

    @property
    def cls_b(self) -> float:
        """``CLsplusb()``: confidence level of the signal+background hypothesis."""
        return self.alternate_pvalue if not self.background_is_alt else self.null_pvalue

    @property
    def cl_s(self) -> float:
        """``CLs()``: ``CLsplusb() / CLb()``, or ``-1.0`` when ``CLb() == 0.0`` (matching ROOT)."""
        clb = self.cl_b
        return -1.0 if clb == 0.0 else self.cls_b / clb


@dataclass(frozen=True)
class HypoTestInverterPoint:
    """One scanned parameter point in a :class:`HypoTestInverterResult`."""

    x: float
    result: HypoTestResult
    expected_pvalues: SamplingDistribution | None


@dataclass(frozen=True)
class HypoTestInverterResult:
    """A ``RooStats::HypoTestInverterResult`` scan with observed and expected limits."""

    name: str
    title: str
    confidence_level: float
    use_cls: bool
    is_two_sided: bool
    upper_limit: float
    upper_limit_error: float
    lower_limit: float
    lower_limit_error: float
    points: list[HypoTestInverterPoint]
    expected_limit: float
    expected_limit_minus_2sigma: float
    expected_limit_minus_1sigma: float
    expected_limit_plus_1sigma: float
    expected_limit_plus_2sigma: float


@dataclass(frozen=True)
class VariableDiff:
    """Difference in a single ``RooRealVar`` between two workspaces."""

    name: str
    old: Variable
    new: Variable
    value_changed: bool
    error_changed: bool
    range_changed: bool
    constant_changed: bool


@dataclass(frozen=True)
class CategoryDiff:
    """Difference in a single ``RooCategory`` between two workspaces."""

    name: str
    old: Category
    new: Category
    states_changed: bool
    index_changed: bool


@dataclass(frozen=True)
class NodeDiff:
    """Difference in a workspace node's class name."""

    name: str
    old_class: str
    new_class: str


@dataclass(frozen=True)
class DatasetDiff:
    """Difference in a workspace dataset."""

    name: str
    old: Dataset
    new: Dataset


@dataclass(frozen=True)
class SnapshotDiff:
    """Difference in a workspace snapshot."""

    name: str
    members_added: list[str]
    members_removed: list[str]
    variables_changed: list[VariableDiff]


@dataclass(frozen=True)
class WorkspaceDiff:
    """Structural and numerical diff between two ``RooWorkspace``s (:meth:`Workspace.diff`)."""

    variables_added: list[Variable] = field(default_factory=list)
    variables_removed: list[Variable] = field(default_factory=list)
    variables_changed: list[VariableDiff] = field(default_factory=list)
    categories_added: list[Category] = field(default_factory=list)
    categories_removed: list[Category] = field(default_factory=list)
    categories_changed: list[CategoryDiff] = field(default_factory=list)
    nodes_added: list[Node] = field(default_factory=list)
    nodes_removed: list[Node] = field(default_factory=list)
    nodes_changed: list[NodeDiff] = field(default_factory=list)
    datasets_added: list[Dataset] = field(default_factory=list)
    datasets_removed: list[Dataset] = field(default_factory=list)
    datasets_changed: list[DatasetDiff] = field(default_factory=list)
    snapshots_added: list[NamedSet] = field(default_factory=list)
    snapshots_removed: list[NamedSet] = field(default_factory=list)
    snapshots_changed: list[SnapshotDiff] = field(default_factory=list)

    def is_empty(self) -> bool:
        """Whether the two workspaces have no differences."""
        return (
            not self.variables_added
            and not self.variables_removed
            and not self.variables_changed
            and not self.categories_added
            and not self.categories_removed
            and not self.categories_changed
            and not self.nodes_added
            and not self.nodes_removed
            and not self.nodes_changed
            and not self.datasets_added
            and not self.datasets_removed
            and not self.datasets_changed
            and not self.snapshots_added
            and not self.snapshots_removed
            and not self.snapshots_changed
        )


def _float_bits_eq(a: float, b: float) -> bool:
    if _math.isnan(a) and _math.isnan(b):
        return True
    if a == 0.0 and b == 0.0:
        return True
    return _struct.pack("<d", float(a)) == _struct.pack("<d", float(b))


def _opt_float_bits_eq(a: float | None, b: float | None) -> bool:
    if a is None and b is None:
        return True
    if a is None or b is None:
        return False
    return _float_bits_eq(a, b)


def _arr_float_bits_eq(a: _np.ndarray, b: _np.ndarray) -> bool:
    if a.shape != b.shape:
        return False
    af = _np.asarray(a, dtype=_np.float64).ravel()
    bf = _np.asarray(b, dtype=_np.float64).ravel()
    if af.size == 0:
        return True
    nan_both = _np.isnan(af) & _np.isnan(bf)
    zero_both = (af == 0.0) & (bf == 0.0)
    bits_eq = af.view(_np.uint64) == bf.view(_np.uint64)
    return bool(_np.all(nan_both | zero_both | bits_eq))


def _opt_arr_float_bits_eq(a: _np.ndarray | None, b: _np.ndarray | None) -> bool:
    if a is None and b is None:
        return True
    if a is None or b is None:
        return False
    return _arr_float_bits_eq(a, b)


def _diff_variable(old: Variable, new: Variable) -> VariableDiff | None:
    value_changed = not _float_bits_eq(old.value, new.value)
    error_changed = (
        not _float_bits_eq(old.error, new.error)
        or old.has_error != new.has_error
        or not _float_bits_eq(old.error_low, new.error_low)
        or not _float_bits_eq(old.error_high, new.error_high)
        or old.has_asym_error != new.has_asym_error
    )
    range_changed = not _float_bits_eq(old.min, new.min) or not _float_bits_eq(old.max, new.max)
    constant_changed = old.constant != new.constant
    if value_changed or error_changed or range_changed or constant_changed:
        return VariableDiff(
            name=old.name,
            old=old,
            new=new,
            value_changed=value_changed,
            error_changed=error_changed,
            range_changed=range_changed,
            constant_changed=constant_changed,
        )
    return None


def _data_hist_eq(a: DataHist, b: DataHist) -> bool:
    if a.name != b.name or len(a.axes) != len(b.axes):
        return False
    for x, y in zip(a.axes, b.axes):
        if x.kind != y.kind or x.name != y.name:
            return False
        if x.kind == "Real":
            if (
                x.bins != y.bins
                or not _opt_float_bits_eq(x.min, y.min)
                or not _opt_float_bits_eq(x.max, y.max)
                or not _opt_arr_float_bits_eq(x.edges, y.edges)
                or x.uniform != y.uniform
            ):
                return False
        else:
            if x.states != y.states:
                return False
    return (
        _arr_float_bits_eq(a.weights, b.weights)
        and _arr_float_bits_eq(a.sumw2, b.sumw2)
        and _arr_float_bits_eq(a.errors_low, b.errors_low)
        and _arr_float_bits_eq(a.errors_high, b.errors_high)
        and _arr_float_bits_eq(a.bin_volumes, b.bin_volumes)
        and _float_bits_eq(a.sum_entries, b.sum_entries)
    )


def _data_set_eq(a: DataSetData, b: DataSetData) -> bool:
    if (
        a.name != b.name
        or a.store_class != b.store_class
        or a.entries != b.entries
        or not _opt_float_bits_eq(a.sum_entries, b.sum_entries)
        or a.weight_variable != b.weight_variable
        or not _opt_arr_float_bits_eq(a.weights, b.weights)
        or not _opt_arr_float_bits_eq(a.weight_errors_low, b.weight_errors_low)
        or not _opt_arr_float_bits_eq(a.weight_errors_high, b.weight_errors_high)
        or len(a.columns) != len(b.columns)
    ):
        return False
    for x, y in zip(a.columns, b.columns):
        if x.kind != y.kind or x.name != y.name:
            return False
        if x.kind == "Real":
            if not _opt_arr_float_bits_eq(x.values, y.values):
                return False
        else:
            if x.states != y.states:
                return False
            if (x.indices is None) != (y.indices is None):
                return False
            if x.indices is not None and y.indices is not None and not _np.array_equal(x.indices, y.indices):
                return False
    return True


@dataclass(frozen=True)
class Workspace:
    """Contents of a ``RooWorkspace`` read without ROOT."""

    name: str
    title: str
    nodes: list[Node]
    variables: list[Variable]
    categories: list[Category]
    datasets: list[Dataset]
    embedded_datasets: list[Dataset]
    snapshots: list[NamedSet]
    named_sets: list[NamedSet]
    generic_objects: list[Node]
    data_hists: list[DataHist] = field(default_factory=list)
    data_sets: list[DataSetData] = field(default_factory=list)
    hist_pdfs: list[HistPdf] = field(default_factory=list)
    formulas: list[FormulaVar] = field(default_factory=list)
    model_configs: list[ModelConfig] = field(default_factory=list)
    hypo_test_results: list[HypoTestResult] = field(default_factory=list)
    hypo_test_inverter_results: list[HypoTestInverterResult] = field(default_factory=list)

    def class_of(self, name: str) -> str | None:
        for obj in (*self.nodes, *self.generic_objects, *self.datasets, *self.embedded_datasets):
            if obj.name == name:
                return obj.class_name
        return None

    def variable(self, name: str) -> Variable | None:
        for v in self.variables:
            if v.name == name:
                return v
        return None

    def data_hist(self, name: str) -> DataHist | None:
        for d in self.data_hists:
            if d.name == name:
                return d
        return None

    def data_set(self, name: str) -> DataSetData | None:
        for d in self.data_sets:
            if d.name == name:
                return d
        return None

    def hist_pdf(self, name: str) -> HistPdf | None:
        for p in self.hist_pdfs:
            if p.name == name:
                return p
        return None

    def formula(self, name: str) -> FormulaVar | None:
        for f in self.formulas:
            if f.name == name:
                return f
        return None

    def model_config(self, name: str) -> ModelConfig | None:
        for m in self.model_configs:
            if m.name == name:
                return m
        return None

    def hypo_test_result(self, name: str) -> HypoTestResult | None:
        for r in self.hypo_test_results:
            if r.name == name:
                return r
        return None

    def hypo_test_inverter_result(self, name: str) -> HypoTestInverterResult | None:
        for r in self.hypo_test_inverter_results:
            if r.name == name:
                return r
        return None

    def diff(self, other: Workspace) -> WorkspaceDiff:
        """Compare ``self`` (baseline) against ``other`` (modified), matching ``hep_root::Workspace::diff``."""
        variables_added: list[Variable] = []
        variables_removed: list[Variable] = []
        variables_changed: list[VariableDiff] = []
        old_vars = {v.name: v for v in self.variables}
        new_vars = {v.name: v for v in other.variables}
        for v in other.variables:
            if v.name not in old_vars:
                variables_added.append(v)
        for v in self.variables:
            nv = new_vars.get(v.name)
            if nv is None:
                variables_removed.append(v)
            else:
                vd = _diff_variable(v, nv)
                if vd is not None:
                    variables_changed.append(vd)

        categories_added: list[Category] = []
        categories_removed: list[Category] = []
        categories_changed: list[CategoryDiff] = []
        old_cats = {c.name: c for c in self.categories}
        new_cats = {c.name: c for c in other.categories}
        for c in other.categories:
            if c.name not in old_cats:
                categories_added.append(c)
        for c in self.categories:
            nc = new_cats.get(c.name)
            if nc is None:
                categories_removed.append(c)
            else:
                states_changed = c.states != nc.states
                index_changed = c.index != nc.index
                if states_changed or index_changed:
                    categories_changed.append(
                        CategoryDiff(
                            name=c.name,
                            old=c,
                            new=nc,
                            states_changed=states_changed,
                            index_changed=index_changed,
                        )
                    )

        nodes_added: list[Node] = []
        nodes_removed: list[Node] = []
        nodes_changed: list[NodeDiff] = []
        old_nodes = {n.name: n for n in self.nodes}
        new_nodes = {n.name: n for n in other.nodes}
        for n in other.nodes:
            if n.name not in old_nodes:
                nodes_added.append(n)
        for n in self.nodes:
            nn = new_nodes.get(n.name)
            if nn is None:
                nodes_removed.append(n)
            elif n.class_name != nn.class_name:
                nodes_changed.append(NodeDiff(name=n.name, old_class=n.class_name, new_class=nn.class_name))

        datasets_added: list[Dataset] = []
        datasets_removed: list[Dataset] = []
        datasets_changed: list[DatasetDiff] = []
        old_ds = {d.name: d for d in self.datasets}
        new_ds = {d.name: d for d in other.datasets}
        for d in other.datasets:
            if d.name not in old_ds:
                datasets_added.append(d)
        for d in self.datasets:
            nd = new_ds.get(d.name)
            if nd is None:
                datasets_removed.append(d)
            else:
                meta_changed = (
                    d.class_name != nd.class_name
                    or d.entries != nd.entries
                    or not _opt_float_bits_eq(d.sum_entries, nd.sum_entries)
                    or d.weight_variable != nd.weight_variable
                )
                dh_a, dh_b = self.data_hist(d.name), other.data_hist(d.name)
                if dh_a is not None and dh_b is not None:
                    dh_changed = not _data_hist_eq(dh_a, dh_b)
                else:
                    dh_changed = (dh_a is None) != (dh_b is None)
                ds_a, ds_b = self.data_set(d.name), other.data_set(d.name)
                if ds_a is not None and ds_b is not None:
                    ds_changed = not _data_set_eq(ds_a, ds_b)
                else:
                    ds_changed = (ds_a is None) != (ds_b is None)
                if meta_changed or dh_changed or ds_changed:
                    datasets_changed.append(DatasetDiff(name=d.name, old=d, new=nd))

        snapshots_added: list[NamedSet] = []
        snapshots_removed: list[NamedSet] = []
        snapshots_changed: list[SnapshotDiff] = []
        old_snaps = {s.name: s for s in self.snapshots}
        new_snaps = {s.name: s for s in other.snapshots}
        for s in other.snapshots:
            if s.name not in old_snaps:
                snapshots_added.append(s)
        for s in self.snapshots:
            ns = new_snaps.get(s.name)
            if ns is None:
                snapshots_removed.append(s)
            else:
                old_m = set(s.members)
                new_m = set(ns.members)
                members_added = [m for m in ns.members if m not in old_m]
                members_removed = [m for m in s.members if m not in new_m]
                new_sv = {v.name: v for v in ns.variables}
                snap_vars_changed: list[VariableDiff] = []
                for v in s.variables:
                    nv = new_sv.get(v.name)
                    if nv is not None:
                        vd = _diff_variable(v, nv)
                        if vd is not None:
                            snap_vars_changed.append(vd)
                if members_added or members_removed or snap_vars_changed:
                    snapshots_changed.append(
                        SnapshotDiff(
                            name=s.name,
                            members_added=members_added,
                            members_removed=members_removed,
                            variables_changed=snap_vars_changed,
                        )
                    )

        return WorkspaceDiff(
            variables_added=variables_added,
            variables_removed=variables_removed,
            variables_changed=variables_changed,
            categories_added=categories_added,
            categories_removed=categories_removed,
            categories_changed=categories_changed,
            nodes_added=nodes_added,
            nodes_removed=nodes_removed,
            nodes_changed=nodes_changed,
            datasets_added=datasets_added,
            datasets_removed=datasets_removed,
            datasets_changed=datasets_changed,
            snapshots_added=snapshots_added,
            snapshots_removed=snapshots_removed,
            snapshots_changed=snapshots_changed,
        )


@dataclass(frozen=True)
class Axis:
    name: str
    title: str
    bins: int
    min: float
    max: float
    edges: _np.ndarray
    variable_edges: bool
    labels: list[tuple[int, str]]


def _reshape_cells(flat: _np.ndarray, axes: list[Axis], dim: int, flow: bool) -> _np.ndarray:
    if flat.size == 0:
        return flat
    if dim == 1:
        return flat if flow else flat[1 : axes[0].bins + 1]
    if dim == 2:
        nx, ny = axes[0].bins + 2, axes[1].bins + 2
        grid = flat.reshape((ny, nx)).T  # (nx, ny)
        return grid if flow else grid[1:-1, 1:-1]
    nx, ny, nz = axes[0].bins + 2, axes[1].bins + 2, axes[2].bins + 2
    grid = flat.reshape((nz, ny, nx)).transpose(2, 1, 0)  # (nx, ny, nz)
    return grid if flow else grid[1:-1, 1:-1, 1:-1]


def _default_bin_range(axis: Axis, flow: bool) -> tuple[int, int]:
    return (0, axis.bins + 1) if flow else (1, axis.bins)


def _coerce_bin_range(rng: tuple[int, int] | None, axis: Axis, flow: bool) -> tuple[int, int]:
    if rng is None:
        return _default_bin_range(axis, flow)
    lo, hi = rng
    return (int(lo), int(hi))


@dataclass(frozen=True)
class Histogram:
    """A ``TH1``, ``TH2``, or ``TH3`` histogram."""

    class_name: str
    name: str
    title: str
    dimension: int
    entries: float
    axes: list[Axis]
    contents: _np.ndarray
    sumw2: _np.ndarray
    stats: _np.ndarray
    bin_error_option: str

    def values(self, *, flow: bool = False) -> _np.ndarray:
        """Bin contents shaped ``(nx,)``, ``(nx, ny)``, or ``(nx, ny, nz)``."""
        return _reshape_cells(self.contents, self.axes, self.dimension, flow)

    def variances(self, *, flow: bool = False) -> _np.ndarray:
        """Bin variances (``fSumw2`` when present, else ``|contents|``)."""
        raw = self.sumw2 if self.sumw2.size == self.contents.size else _np.abs(self.contents)
        return _reshape_cells(raw, self.axes, self.dimension, flow)

    def errors(self, *, flow: bool = False) -> _np.ndarray:
        return _np.sqrt(self.variances(flow=flow))

    def find_bin(
        self,
        x: float,
        y: float | None = None,
        z: float | None = None,
    ) -> int | tuple[int, int] | tuple[int, int, int]:
        """1-based bin index (or tuple of indices) containing ``x`` / ``(x, y)`` / ``(x, y, z)``.

        Matches ROOT's ``TAxis::FindFixBin`` (``0`` = underflow, ``1..=bins`` = in-range,
        ``bins + 1`` = overflow).
        """
        return _ext.hist_find_bin(self, float(x), None if y is None else float(y), None if z is None else float(z))

    def _resolve_integral_ranges(
        self,
        x_bins: int | tuple[int, int] | None,
        y_bins: int | tuple[int, int] | None,
        z_bins: tuple[int, int] | None,
        flow: bool,
    ) -> tuple[tuple[int, int], tuple[int, int] | None, tuple[int, int] | None]:
        if self.dimension == 1:
            if isinstance(x_bins, int) and not isinstance(x_bins, bool):
                last = self.axes[0].bins if y_bins is None else int(y_bins)  # type: ignore[arg-type]
                return ((x_bins, last), None, None)
            xb = _coerce_bin_range(x_bins, self.axes[0], flow)  # type: ignore[arg-type]
            return (xb, None, None)
        if self.dimension == 2:
            xb = _coerce_bin_range(x_bins, self.axes[0], flow)  # type: ignore[arg-type]
            yb = _coerce_bin_range(y_bins, self.axes[1], flow)  # type: ignore[arg-type]
            return (xb, yb, None)
        xb = _coerce_bin_range(x_bins, self.axes[0], flow)  # type: ignore[arg-type]
        yb = _coerce_bin_range(y_bins, self.axes[1], flow)  # type: ignore[arg-type]
        zb = _coerce_bin_range(z_bins, self.axes[2], flow)
        return (xb, yb, zb)

    def integral_and_error(
        self,
        x_bins: int | tuple[int, int] | None = None,
        y_bins: int | tuple[int, int] | None = None,
        z_bins: tuple[int, int] | None = None,
        *,
        flow: bool = False,
    ) -> tuple[float, float]:
        """Return ``(integral, error)`` over the inclusive 1-based bin range(s), matching ROOT's ``IntegralAndError``."""
        xb, yb, zb = self._resolve_integral_ranges(x_bins, y_bins, z_bins, flow)
        return _ext.hist_integral_and_error(self, xb, yb, zb)

    def integral(
        self,
        x_bins: int | tuple[int, int] | None = None,
        y_bins: int | tuple[int, int] | None = None,
        z_bins: tuple[int, int] | None = None,
        *,
        flow: bool = False,
    ) -> float:
        """Sum of bin contents over the inclusive 1-based bin range(s), matching ROOT's ``Integral``."""
        return self.integral_and_error(x_bins, y_bins, z_bins, flow=flow)[0]

    def mean(self) -> float:
        """Mean of a 1D histogram, matching ROOT's ``TH1::GetMean``."""
        return float(_ext.hist_mean_std(self)[0])

    def std_dev(self) -> float:
        """Standard deviation of a 1D histogram, matching ROOT's ``TH1::GetStdDev``."""
        return float(_ext.hist_mean_std(self)[1])

    def rebin(self, group: int) -> Histogram1D:
        """Merge consecutive groups of ``group`` in-range bins, matching ROOT's ``TH1::Rebin``."""
        h = _dict_to_hist(_ext.hist_rebin(self, int(group)))
        assert isinstance(h, Histogram1D)
        return h

    def errors_poisson(self, level: float = 0.682689492) -> tuple[_np.ndarray, _np.ndarray]:
        """Asymmetric Garwood Poisson confidence errors ``(errors_low, errors_high)`` for 1D in-range bins."""
        return _ext.hist_errors_poisson(self, float(level))

    def projection_x(
        self,
        y_bins: tuple[int, int] | None = None,
        z_bins: tuple[int, int] | None = None,
        *,
        flow: bool = False,
    ) -> Histogram1D:
        """Project a 2D or 3D histogram onto its x axis (matching ROOT's ``TH2::ProjectionX`` / ``TH3::Project3D("x")``)."""
        if self.dimension < 2:
            raise ValueError("projection_x() requires a 2D or 3D histogram")
        yb = _coerce_bin_range(y_bins, self.axes[1], flow)
        zb = _coerce_bin_range(z_bins, self.axes[2], flow) if self.dimension >= 3 else None
        h = _dict_to_hist(_ext.hist_projection_x(self, yb, zb))
        assert isinstance(h, Histogram1D)
        return h

    def projection_y(
        self,
        x_bins: tuple[int, int] | None = None,
        z_bins: tuple[int, int] | None = None,
        *,
        flow: bool = False,
    ) -> Histogram1D:
        """Project a 2D or 3D histogram onto its y axis (matching ROOT's ``TH2::ProjectionY`` / ``TH3::Project3D("y")``)."""
        if self.dimension < 2:
            raise ValueError("projection_y() requires a 2D or 3D histogram")
        xb = _coerce_bin_range(x_bins, self.axes[0], flow)
        zb = _coerce_bin_range(z_bins, self.axes[2], flow) if self.dimension >= 3 else None
        h = _dict_to_hist(_ext.hist_projection_y(self, xb, zb))
        assert isinstance(h, Histogram1D)
        return h

    def projection_z(
        self,
        x_bins: tuple[int, int] | None = None,
        y_bins: tuple[int, int] | None = None,
        *,
        flow: bool = False,
    ) -> Histogram1D:
        """Project a 3D histogram onto its z axis (matching ROOT's ``TH3::Project3D("z")``)."""
        if self.dimension != 3:
            raise ValueError("projection_z() requires a 3D histogram")
        xb = _coerce_bin_range(x_bins, self.axes[0], flow)
        yb = _coerce_bin_range(y_bins, self.axes[1], flow)
        h = _dict_to_hist(_ext.hist_projection_z(self, xb, yb))
        assert isinstance(h, Histogram1D)
        return h

    def project_xy(
        self,
        z_bins: tuple[int, int] | None = None,
        *,
        flow: bool = False,
    ) -> Histogram2D:
        """Project a 3D histogram onto its ``(x, y)`` plane."""
        if self.dimension != 3:
            raise ValueError("project_xy() requires a 3D histogram")
        zb = _coerce_bin_range(z_bins, self.axes[2], flow)
        h = _dict_to_hist(_ext.hist_project_xy(self, zb))
        assert isinstance(h, Histogram2D)
        return h

    def to_hist(self) -> Any:
        """Convert to a Scikit-HEP ``hist.Hist`` object (requires optional ``hist``)."""
        try:
            import hist as _hist
        except ImportError as exc:
            raise ImportError("Histogram.to_hist() requires hist: pip install hist") from exc

        default_names = ("x", "y", "z")
        hist_axes = []
        for idx in range(self.dimension):
            ax = self.axes[idx]
            ax_name = ax.name or default_names[idx]
            ax_label = ax.title or ax_name
            if ax.variable_edges:
                hist_axes.append(_hist.axis.Variable(ax.edges, name=ax_name, label=ax_label))
            else:
                hist_axes.append(_hist.axis.Regular(ax.bins, ax.min, ax.max, name=ax_name, label=ax_label))

        has_weights = self.sumw2.size == self.contents.size and self.contents.size > 0
        storage = _hist.storage.Weight() if has_weights else _hist.storage.Double()
        out = _hist.Hist(*hist_axes, storage=storage, name=self.name, label=self.title or self.name)
        view = out.view(flow=True)
        if has_weights:
            view["value"][...] = self.values(flow=True)
            view["variance"][...] = self.variances(flow=True)
        else:
            view[...] = self.values(flow=True)
        return out


@dataclass(frozen=True)
class Histogram1D(Histogram):
    """A one-dimensional ``TH1*`` histogram."""


@dataclass(frozen=True)
class Histogram2D(Histogram):
    """A two-dimensional ``TH2*`` histogram."""


@dataclass(frozen=True)
class Histogram3D(Histogram):
    """A three-dimensional ``TH3*`` histogram."""


@dataclass(frozen=True)
class Profile:
    """A ``TProfile``, ``TProfile2D``, or ``TProfile3D``."""

    histogram: Histogram
    bin_entries: _np.ndarray
    bin_sumw2: _np.ndarray
    error_mode: str
    _values: _np.ndarray
    _errors: _np.ndarray
    _effective_entries: _np.ndarray
    range: tuple[float, float]
    profile_stats: tuple[float, float]

    def values(self, *, flow: bool = False) -> _np.ndarray:
        return _reshape_cells(self._values, self.histogram.axes, self.histogram.dimension, flow)

    def errors(self, *, flow: bool = False) -> _np.ndarray:
        return _reshape_cells(self._errors, self.histogram.axes, self.histogram.dimension, flow)

    def effective_entries(self, *, flow: bool = False) -> _np.ndarray:
        return _reshape_cells(self._effective_entries, self.histogram.axes, self.histogram.dimension, flow)


@dataclass(frozen=True)
class Efficiency:
    """A ``TEfficiency`` with exact ROOT confidence intervals."""

    class_name: str
    name: str
    title: str
    dimension: int
    passed: Histogram
    total: Histogram
    statistic: str
    confidence_level: float
    beta_alpha: float
    beta_beta: float
    beta_bin_parameters: list[tuple[float, float]]
    weight: float
    uses_weights: bool
    is_bayesian: bool
    posterior_mode: bool
    shortest_interval: bool
    uses_bin_prior: bool
    _values: _np.ndarray
    _errors_low: _np.ndarray
    _errors_high: _np.ndarray

    def values(self, *, flow: bool = False) -> _np.ndarray:
        return _reshape_cells(self._values, self.total.axes, self.dimension, flow)

    def errors_low(self, *, flow: bool = False) -> _np.ndarray:
        return _reshape_cells(self._errors_low, self.total.axes, self.dimension, flow)

    def errors_high(self, *, flow: bool = False) -> _np.ndarray:
        return _reshape_cells(self._errors_high, self.total.axes, self.dimension, flow)


@dataclass(frozen=True)
class Graph:
    """A ``TGraph*`` (1D) or ``TGraph2D*`` (2D)."""

    class_name: str
    name: str
    title: str
    x: _np.ndarray
    y: _np.ndarray
    z: _np.ndarray | None
    ex_low: _np.ndarray
    ex_high: _np.ndarray
    ey_low: _np.ndarray
    ey_high: _np.ndarray
    ez_low: _np.ndarray | None
    ez_high: _np.ndarray | None
    minimum: float
    maximum: float


@dataclass(frozen=True)
class Parameter:
    class_name: str
    name: str
    value: bool | int | float


@dataclass(frozen=True)
class Vector:
    class_name: str
    row_lower_bound: int
    values: _np.ndarray


@dataclass(frozen=True)
class Matrix:
    class_name: str
    rows: int
    cols: int
    row_lower_bound: int
    col_lower_bound: int
    symmetric: bool
    tolerance: float
    values: _np.ndarray


@dataclass(frozen=True)
class SparseHistogram:
    class_name: str
    name: str
    title: str
    axes: list[Axis]
    entries: float
    tsumw: float
    tsumw2: float
    tsumwx: _np.ndarray
    tsumwx2: _np.ndarray
    coordinates: _np.ndarray
    contents: _np.ndarray
    sumw2: _np.ndarray | None


@dataclass(frozen=True)
class NdHistogram:
    class_name: str
    name: str
    title: str
    axes: list[Axis]
    entries: float
    tsumw: float
    tsumw2: float
    tsumwx: _np.ndarray
    tsumwx2: _np.ndarray
    contents: _np.ndarray
    sumw2: _np.ndarray


# ---------------------------------------------------------------------------
# Internal conversion helpers (Rust dicts / tagged tuples -> dataclasses / arrays)


def _dict_to_var(d: dict[str, Any]) -> Variable:
    return Variable(**d)


def _dict_to_axis(d: dict[str, Any]) -> Axis:
    return Axis(**d)


def _dict_to_hist(d: dict[str, Any]) -> Histogram:
    dim = d["dimension"]
    cls: type[Histogram] = Histogram1D if dim == 1 else (Histogram2D if dim == 2 else (Histogram3D if dim == 3 else Histogram))
    return cls(
        class_name=d["class_name"],
        name=d["name"],
        title=d["title"],
        dimension=dim,
        entries=d["entries"],
        axes=[_dict_to_axis(a) for a in d["axes"]],
        contents=d["contents"],
        sumw2=d["sumw2"],
        stats=d["stats"],
        bin_error_option=d["bin_error_option"],
    )


def _dict_to_data_hist(d: dict[str, Any]) -> DataHist:
    return DataHist(
        name=d["name"],
        title=d["title"],
        axes=[DataHistAxis(**a) for a in d["axes"]],
        weights=d["weights"],
        sumw2=d["sumw2"],
        errors_low=d["errors_low"],
        errors_high=d["errors_high"],
        bin_volumes=d["bin_volumes"],
        bin_errors=d["bin_errors"],
        sum_entries=d["sum_entries"],
    )


def _dict_to_data_set(d: dict[str, Any]) -> DataSetData:
    return DataSetData(
        name=d["name"],
        title=d["title"],
        store_class=d["store_class"],
        entries=d["entries"],
        sum_entries=d["sum_entries"],
        weight_variable=d["weight_variable"],
        columns=[DataColumn(**c) for c in d["columns"]],
        weights=d["weights"],
        weight_errors_low=d["weight_errors_low"],
        weight_errors_high=d["weight_errors_high"],
    )


def _dict_to_hist_pdf(d: dict[str, Any]) -> HistPdf:
    return HistPdf(
        name=d["name"],
        title=d["title"],
        data_hist=_dict_to_data_hist(d["data_hist"]),
        interpolation_order=d["interpolation_order"],
        unit_norm=d["unit_norm"],
        cdf_boundaries=d["cdf_boundaries"],
        pdf_observables=d["pdf_observables"],
        hist_observables=d["hist_observables"],
    )


def _dict_to_formula_var(d: dict[str, Any]) -> FormulaVar:
    return FormulaVar(**d)


def _dict_to_model_config(d: dict[str, Any]) -> ModelConfig:
    return ModelConfig(**d)


def _dict_to_sampling_dist(d: dict[str, Any] | None) -> SamplingDistribution | None:
    return SamplingDistribution(**d) if d is not None else None


def _dict_to_hypo_test_result(d: dict[str, Any]) -> HypoTestResult:
    return HypoTestResult(
        name=d["name"],
        title=d["title"],
        null_pvalue=d["null_pvalue"],
        alternate_pvalue=d["alternate_pvalue"],
        null_pvalue_error=d["null_pvalue_error"],
        alternate_pvalue_error=d["alternate_pvalue_error"],
        test_statistic_data=d["test_statistic_data"],
        pvalue_is_right_tail=d["pvalue_is_right_tail"],
        background_is_alt=d["background_is_alt"],
        null_distribution=_dict_to_sampling_dist(d["null_distribution"]),
        alt_distribution=_dict_to_sampling_dist(d["alt_distribution"]),
    )


def _dict_to_hypo_test_inverter_result(d: dict[str, Any]) -> HypoTestInverterResult:
    return HypoTestInverterResult(
        name=d["name"],
        title=d["title"],
        confidence_level=d["confidence_level"],
        use_cls=d["use_cls"],
        is_two_sided=d["is_two_sided"],
        upper_limit=d["upper_limit"],
        upper_limit_error=d["upper_limit_error"],
        lower_limit=d["lower_limit"],
        lower_limit_error=d["lower_limit_error"],
        points=[
            HypoTestInverterPoint(
                x=pt["x"],
                result=_dict_to_hypo_test_result(pt["result"]),
                expected_pvalues=_dict_to_sampling_dist(pt["expected_pvalues"]),
            )
            for pt in d["points"]
        ],
        expected_limit=d["expected_limit"],
        expected_limit_minus_2sigma=d["expected_limit_minus_2sigma"],
        expected_limit_minus_1sigma=d["expected_limit_minus_1sigma"],
        expected_limit_plus_1sigma=d["expected_limit_plus_1sigma"],
        expected_limit_plus_2sigma=d["expected_limit_plus_2sigma"],
    )


def _dict_to_workspace_diff(d: dict[str, Any]) -> WorkspaceDiff:
    def _vd(x: dict[str, Any]) -> VariableDiff:
        return VariableDiff(
            name=x["name"],
            old=_dict_to_var(x["old"]),
            new=_dict_to_var(x["new"]),
            value_changed=x["value_changed"],
            error_changed=x["error_changed"],
            range_changed=x["range_changed"],
            constant_changed=x["constant_changed"],
        )

    return WorkspaceDiff(
        variables_added=[_dict_to_var(v) for v in d["variables_added"]],
        variables_removed=[_dict_to_var(v) for v in d["variables_removed"]],
        variables_changed=[_vd(v) for v in d["variables_changed"]],
        categories_added=[Category(**c) for c in d["categories_added"]],
        categories_removed=[Category(**c) for c in d["categories_removed"]],
        categories_changed=[
            CategoryDiff(
                name=c["name"],
                old=Category(**c["old"]),
                new=Category(**c["new"]),
                states_changed=c["states_changed"],
                index_changed=c["index_changed"],
            )
            for c in d["categories_changed"]
        ],
        nodes_added=[Node(**n) for n in d["nodes_added"]],
        nodes_removed=[Node(**n) for n in d["nodes_removed"]],
        nodes_changed=[NodeDiff(**n) for n in d["nodes_changed"]],
        datasets_added=[Dataset(**ds) for ds in d["datasets_added"]],
        datasets_removed=[Dataset(**ds) for ds in d["datasets_removed"]],
        datasets_changed=[
            DatasetDiff(name=ds["name"], old=Dataset(**ds["old"]), new=Dataset(**ds["new"]))
            for ds in d["datasets_changed"]
        ],
        snapshots_added=[
            NamedSet(ns["name"], ns["members"], [_dict_to_var(v) for v in ns["variables"]])
            for ns in d["snapshots_added"]
        ],
        snapshots_removed=[
            NamedSet(ns["name"], ns["members"], [_dict_to_var(v) for v in ns["variables"]])
            for ns in d["snapshots_removed"]
        ],
        snapshots_changed=[
            SnapshotDiff(
                name=s["name"],
                members_added=s["members_added"],
                members_removed=s["members_removed"],
                variables_changed=[_vd(v) for v in s["variables_changed"]],
            )
            for s in d["snapshots_changed"]
        ],
    )


_LIBRARY_ALIASES: dict[str, str] = {
    "np": "np",
    "numpy": "np",
    "arrow": "arrow",
    "pyarrow": "arrow",
    "ak": "ak",
    "awkward": "ak",
    "polars": "polars",
    "pl": "polars",
    "pd": "pd",
    "pandas": "pd",
    "py": "py",
    "python": "py",
}


def _normalize_library(library: str) -> str:
    if not isinstance(library, str):
        raise ValueError(f"unsupported library {library!r} (expected 'np', 'arrow', 'ak', 'polars', 'pd', or 'py')")
    norm = _LIBRARY_ALIASES.get(library.lower())
    if norm is None:
        raise ValueError(f"unsupported library {library!r} (expected 'np', 'arrow', 'ak', 'polars', 'pd', or 'py')")
    return norm


def _compact_strings_for_lib(lib: str) -> bool:
    return lib in ("arrow", "ak", "polars")


def _resolve_entry_slice(
    n_entries: int,
    start: int | None,
    stop: int | None,
    entry_start: int | None,
    entry_stop: int | None,
) -> tuple[int, int]:
    if start is not None and entry_start is not None:
        raise TypeError("specify either 'start' or 'entry_start', not both")
    if stop is not None and entry_stop is not None:
        raise TypeError("specify either 'stop' or 'entry_stop', not both")
    lo = entry_start if entry_start is not None else (0 if start is None else start)
    hi = entry_stop if entry_stop is not None else stop
    s, e, _ = slice(lo, hi).indices(max(0, int(n_entries)))
    if e < s:
        e = s
    return s, e


def _arrow_from_utf8_buffers(offsets: _np.ndarray, raw: bytes) -> Any:
    import pyarrow as pa

    return pa.Array.from_buffers(
        pa.large_string(),
        max(0, len(offsets) - 1),
        [None, pa.py_buffer(offsets), pa.py_buffer(raw)],
    )


def _convert_tree_branch(tagged: tuple[str, Any], library: str) -> Any:
    tag, payload = tagged
    lib = _normalize_library(library)

    if tag == "flat":
        if lib == "np":
            return payload
        if lib == "py":
            return payload.tolist()
        if lib == "arrow":
            import pyarrow as pa

            return pa.array(payload)
        if lib == "ak":
            import awkward as ak

            return ak.from_numpy(payload)
        if lib == "pd":
            import pandas as pd

            return pd.Series(payload)
        import polars as pl

        return pl.Series(values=payload)

    if tag == "jagged":
        jag = JaggedArray(payload[0], payload[1])
        if lib == "np":
            return jag
        if lib == "py":
            return jag.to_list()
        if lib == "arrow":
            return jag.to_arrow()
        if lib == "ak":
            return jag.to_awkward()
        if lib == "pd":
            import pandas as pd

            return pd.Series(jag.to_list())
        return jag.to_polars()

    if tag == "nested":
        nested = NestedArray(payload[0], payload[1])
        if lib == "np":
            return nested
        if lib == "py":
            return nested.to_list()
        if lib == "arrow":
            return nested.to_arrow()
        if lib == "ak":
            return nested.to_awkward()
        if lib == "pd":
            import pandas as pd

            return pd.Series(nested.to_list())
        return nested.to_polars()

    if tag == "strings_utf8":
        offs, raw = payload
        if lib == "arrow":
            return _arrow_from_utf8_buffers(offs, raw)
        if lib == "ak":
            import awkward as ak

            return ak.from_arrow(_arrow_from_utf8_buffers(offs, raw))
        if lib == "polars":
            import polars as pl

            return pl.from_arrow(_arrow_from_utf8_buffers(offs, raw))
        decoded = _decode_rntuple_strings(offs, raw)
        if lib == "pd":
            import pandas as pd

            return pd.Series(decoded)
        return decoded

    if tag == "string_vectors_utf8":
        list_offs, str_offs, raw = payload
        if lib in ("arrow", "ak", "polars"):
            import pyarrow as pa

            inner = _arrow_from_utf8_buffers(str_offs, raw)
            arr = pa.LargeListArray.from_arrays(pa.array(list_offs, type=pa.int64()), inner)
            if lib == "arrow":
                return arr
            if lib == "ak":
                import awkward as ak

                return ak.from_arrow(arr)
            import polars as pl

            return pl.from_arrow(arr)
        flat_strs = _decode_rntuple_strings(str_offs, raw)
        rows = [flat_strs[int(list_offs[i]) : int(list_offs[i + 1])] for i in range(len(list_offs) - 1)]
        if lib == "pd":
            import pandas as pd

            return pd.Series(rows)
        return rows

    if tag in ("strings", "string_vectors", "objects"):
        if lib in ("np", "py"):
            return payload
        if tag == "objects" and lib != "pd":
            _refuse_cycles(payload)
        if lib == "arrow":
            import pyarrow as pa

            return pa.array(payload)
        if lib == "ak":
            import awkward as ak

            return ak.Array(payload)
        if lib == "pd":
            import pandas as pd

            return pd.Series(payload)
        import polars as pl

        return pl.Series(values=payload)

    raise ValueError(f"unexpected branch payload tag {tag!r}")


def _refuse_cycles(rows: list[Any]) -> list[Any]:
    """Awkward, Arrow and Polars follow references for ever (and crash) when an object contains itself."""
    if _ext.contains_itself(rows):
        raise ValueError("these objects refer back to themselves; read them with library='py', 'np' or 'pd'")
    return rows


def _decode_rntuple_strings(offsets: _np.ndarray, raw: bytes) -> list[str]:
    return [raw[int(offsets[i]) : int(offsets[i + 1])].decode("utf-8", "replace") for i in range(len(offsets) - 1)]


def _rntuple_to_py(tagged: tuple[str, Any]) -> list[Any]:
    tag, payload = tagged
    if tag == "values":
        return payload.tolist()
    if tag == "strings":
        return _decode_rntuple_strings(payload[0], payload[1])
    if tag == "collection":
        offs, inner = payload
        flat = _rntuple_to_py(inner)
        return [flat[int(offs[i]) : int(offs[i + 1])] for i in range(len(offs) - 1)]
    if tag == "array":
        size, inner = payload
        flat = _rntuple_to_py(inner)
        return [flat[i * size : (i + 1) * size] for i in range(len(flat) // size)]
    if tag == "optional":
        valid, inner = payload
        held = _rntuple_to_py(inner)
        out: list[Any] = []
        idx = 0
        for ok in valid:
            if ok:
                out.append(held[idx])
                idx += 1
            else:
                out.append(None)
        return out
    if tag == "record":
        n, fields = payload
        cols = [(name, _rntuple_to_py(fd)) for name, fd in fields]
        return [{name: col[i] for name, col in cols} for i in range(n)]
    if tag == "variant":
        tags, alts = payload
        decoded = [_rntuple_to_py(a) for a in alts]
        pos = [0] * len(alts)
        out = []
        for t in tags:
            ti = int(t)
            if ti == 0:
                out.append(None)
            else:
                k = ti - 1
                out.append(decoded[k][pos[k]])
                pos[k] += 1
        return out
    if tag == "streamed":
        return payload
    raise ValueError(f"unexpected RNTuple FieldData tag {tag!r}")


def _rntuple_to_arrow(tagged: tuple[str, Any]) -> Any:
    import pyarrow as pa

    tag, payload = tagged
    if tag == "values":
        return pa.array(payload)
    if tag == "strings":
        offs, raw = payload
        # Zero-copy Arrow LargeStringArray directly from UTF-8 bytes + int64 offsets!
        return pa.Array.from_buffers(
            pa.large_string(),
            len(offs) - 1,
            [None, pa.py_buffer(offs), pa.py_buffer(raw)],
        )
    if tag == "collection":
        offs, inner = payload
        return pa.LargeListArray.from_arrays(pa.array(offs, type=pa.int64()), _rntuple_to_arrow(inner))
    if tag == "array":
        size, inner = payload
        return pa.FixedSizeListArray.from_arrays(_rntuple_to_arrow(inner), size)
    if tag == "optional":
        valid, inner = payload
        inner_arr = _rntuple_to_arrow(inner)
        held_py = inner_arr.to_pylist()
        out_py: list[Any] = []
        idx = 0
        for ok in valid:
            if ok:
                out_py.append(held_py[idx])
                idx += 1
            else:
                out_py.append(None)
        return pa.array(out_py, type=inner_arr.type)
    if tag == "record":
        n, fields = payload
        if not fields:
            return pa.array([{} for _ in range(n)])
        arrays = [_rntuple_to_arrow(fd) for _, fd in fields]
        names = [name for name, _ in fields]
        return pa.StructArray.from_arrays(arrays, names=names)
    return pa.array(_refuse_cycles(_rntuple_to_py(tagged)))


def _convert_rntuple_field(tagged: tuple[str, Any], library: str) -> Any:
    tag, payload = tagged
    lib = _normalize_library(library)
    if lib == "py":
        return _rntuple_to_py(tagged)
    if lib == "np":
        if tag == "values":
            return payload
        if tag == "strings":
            return _decode_rntuple_strings(payload[0], payload[1])
        if tag == "collection" and payload[1][0] == "values":
            return JaggedArray(payload[0], payload[1][1])
        if tag == "array" and payload[1][0] == "values":
            size, inner_arr = payload[0], payload[1][1]
            return inner_arr.reshape((-1, size))
        if tag == "streamed":
            return payload
        return _rntuple_to_py(tagged)
    if lib == "arrow":
        return _rntuple_to_arrow(tagged)
    if lib == "ak":
        import awkward as ak

        if tag == "values":
            return ak.from_numpy(payload)
        if tag == "collection" and payload[1][0] == "values":
            return JaggedArray(payload[0], payload[1][1]).to_awkward()
        if tag in ("variant", "streamed"):
            return ak.Array(_refuse_cycles(_rntuple_to_py(tagged)))
        return ak.from_arrow(_rntuple_to_arrow(tagged))
    if lib == "pd":
        import pandas as pd

        if tag == "values":
            return pd.Series(payload)
        return pd.Series(_rntuple_to_py(tagged))
    import polars as pl

    return pl.from_arrow(_rntuple_to_arrow(tagged))


def _wrap_table(columns: dict[str, Any], library: str) -> Any:
    lib = _normalize_library(library)
    if lib == "arrow":
        import pyarrow as pa

        return pa.table(columns)
    if lib == "polars":
        import polars as pl

        return pl.DataFrame(columns)
    if lib == "pd":
        import pandas as pd

        return pd.DataFrame(columns)
    if lib == "ak":
        import awkward as ak

        if not columns:
            return ak.Array([])
        return ak.Array(columns)
    return columns


# ---------------------------------------------------------------------------
# Zero-dependency stdlib HTTP/HTTPS range reader


def _sanitize_url(url: str) -> str:
    parsed = _urlparse.urlsplit(url)
    if parsed.username is not None or parsed.password is not None:
        host = parsed.hostname or ""
        if ":" in host:
            host = f"[{host}]"
        netloc = f"{host}:{parsed.port}" if parsed.port is not None else host
        return _urlparse.urlunsplit((parsed.scheme, netloc, parsed.path, parsed.query, parsed.fragment))
    return url


class _HttpRangeFile:
    """Zero-dependency HTTP/HTTPS random-access range reader using Python stdlib ``urllib.request``."""

    _COALESCE_GAP = 16 * 1024
    _MAX_COALESCED = 16 * 1024 * 1024

    _KNOWN_OPTIONS = frozenset({"headers", "timeout", "ssl_context", "proxies"})

    def __init__(self, url: str, storage_options: Mapping[str, Any] | None = None) -> None:
        opts = dict(storage_options) if storage_options else {}
        for k in opts:
            if k not in self._KNOWN_OPTIONS:
                raise ValueError(f"unknown storage_options key {k!r}")
        self.url = url
        self.description = _sanitize_url(url)
        self._headers: dict[str, str] = {str(k): str(v) for k, v in dict(opts.get("headers", {})).items()}
        self._timeout: float | None = opts.get("timeout", 60.0)
        self._ssl_context: Any = opts.get("ssl_context", None)
        self._proxies: Mapping[str, str] | None = opts.get("proxies", None)
        self._pos = 0
        self.size = self._probe_size()

    def _open_request(self, req: _urlrequest.Request) -> Any:
        if self._proxies is not None:
            handlers: list[Any] = [_urlrequest.ProxyHandler(dict(self._proxies))]
            if self._ssl_context is not None:
                handlers.append(_urlrequest.HTTPSHandler(context=self._ssl_context))
            opener = _urlrequest.build_opener(*handlers)
            if self._timeout is not None:
                return opener.open(req, timeout=self._timeout)
            return opener.open(req)
        kwargs: dict[str, Any] = {}
        if self._timeout is not None:
            kwargs["timeout"] = self._timeout
        if self._ssl_context is not None:
            kwargs["context"] = self._ssl_context
        return _urlrequest.urlopen(req, **kwargs)

    def _probe_size(self) -> int:
        # 1. Try HEAD for Content-Length.
        try:
            req = _urlrequest.Request(self.url, method="HEAD", headers=dict(self._headers))
            with self._open_request(req) as resp:
                cl = resp.headers.get("Content-Length")
                if cl is not None and cl.strip().isdigit():
                    return int(cl.strip())
        except OSError:
            pass
        # 2. Fallback to a 1-byte Range GET and parse Content-Range: bytes 0-0/<total>.
        headers = dict(self._headers)
        headers["Range"] = "bytes=0-0"
        req = _urlrequest.Request(self.url, method="GET", headers=headers)
        with self._open_request(req) as resp:
            cr = resp.headers.get("Content-Range")
            if cr and "/" in cr:
                total = cr.rsplit("/", 1)[1].strip()
                if total.isdigit():
                    return int(total)
            cl = resp.headers.get("Content-Length")
            if cl is not None and cl.strip().isdigit():
                return int(cl.strip())
        raise OSError(f"HTTP server for {self.description!r} did not report Content-Length or Content-Range")

    def _fetch_span(self, offset: int, length: int) -> bytes:
        if length == 0:
            return b""
        end = offset + length - 1
        headers = dict(self._headers)
        headers["Range"] = f"bytes={offset}-{end}"
        req = _urlrequest.Request(self.url, method="GET", headers=headers)
        with self._open_request(req) as resp:
            status = getattr(resp, "status", 200)
            body = resp.read()
            if status == 206:
                if len(body) != length:
                    raise OSError(
                        f"HTTP partial read of {self.description!r} at {offset}+{length} returned {len(body)} bytes"
                    )
                return body
            if status == 200:
                if offset + length > len(body):
                    raise OSError(
                        f"HTTP response for {self.description!r} has {len(body)} bytes, shorter than {offset + length}"
                    )
                return body[offset : offset + length]
            raise OSError(f"unexpected HTTP status {status} reading {self.description!r}")

    def seek(self, offset: int, whence: int = _os.SEEK_SET) -> int:
        if whence == _os.SEEK_SET:
            self._pos = offset
        elif whence == _os.SEEK_CUR:
            self._pos += offset
        elif whence == _os.SEEK_END:
            self._pos = self.size + offset
        else:
            raise ValueError(f"invalid whence: {whence}")
        return self._pos

    def tell(self) -> int:
        return self._pos

    def read(self, size: int = -1) -> bytes:
        if size < 0:
            size = max(0, self.size - self._pos)
        data = self._fetch_span(self._pos, size)
        self._pos += len(data)
        return data

    def read_ranges(self, ranges: Sequence[tuple[int, int]]) -> list[bytes]:
        if not ranges:
            return []
        if len(ranges) == 1:
            off, ln = ranges[0]
            return [self._fetch_span(off, ln)]
        # Coalesce nearby ranges into bounded HTTP Range requests, then slice back in caller order.
        indexed = sorted(enumerate(ranges), key=lambda kv: kv[1][0])
        spans: list[tuple[int, int, list[tuple[int, int, int]]]] = []
        for idx, (off, ln) in indexed:
            end = off + ln
            if spans:
                s_start, s_end, members = spans[-1]
                new_end = max(s_end, end)
                if off <= s_end + self._COALESCE_GAP and (new_end - s_start) <= self._MAX_COALESCED:
                    spans[-1] = (s_start, new_end, members)
                    members.append((idx, off, ln))
                    continue
            spans.append((off, end, [(idx, off, ln)]))

        out: list[bytes] = [b""] * len(ranges)
        for s_start, s_end, members in spans:
            buf = self._fetch_span(s_start, s_end - s_start)
            for idx, off, ln in members:
                rel = off - s_start
                out[idx] = buf[rel : rel + ln]
        return out

    def close(self) -> None:
        return None


def _detect_file_like_size(obj: Any) -> int:
    size_attr = getattr(obj, "size", None)
    if isinstance(size_attr, int) and size_attr >= 0:
        return size_attr
    if callable(getattr(obj, "seek", None)) and callable(getattr(obj, "tell", None)):
        pos = obj.tell()
        obj.seek(0, _os.SEEK_END)
        end = obj.tell()
        obj.seek(pos, _os.SEEK_SET)
        return int(end)
    if callable(getattr(obj, "__len__", None)):
        return int(len(obj))
    raise TypeError(
        f"cannot determine byte length of {type(obj).__name__}; pass a seekable file-like object or set .size"
    )


def _file_like_description(obj: Any) -> str:
    for attr in ("description", "path", "name"):
        val = getattr(obj, attr, None)
        if isinstance(val, str) and val:
            return val
    return type(obj).__name__


# ---------------------------------------------------------------------------
# Readers: RootFile, Tree, RNTuple, TreeChain, RNTupleChain


class Tree:
    """A ``TTree`` opened from a :class:`RootFile`."""

    def __init__(self, inner: _ext._Tree) -> None:
        self._inner = inner
        self._owned_file: RootFile | None = None

    def close(self) -> None:
        if self._owned_file is not None:
            rf = self._owned_file
            self._owned_file = None
            rf.close()

    def __enter__(self) -> Tree:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
        return None

    @property
    def name(self) -> str:
        return self._inner.name

    @property
    def title(self) -> str:
        return self._inner.title

    @property
    def entries(self) -> int:
        return self._inner.entries

    @property
    def branches(self) -> list[BranchInfo]:
        return [BranchInfo(**b) for b in self._inner.branches()]

    def branch_names(self) -> list[str]:
        return [b["path"] for b in self._inner.branches()]

    def array(
        self,
        branch: str,
        *,
        start: int | None = None,
        stop: int | None = None,
        entry_start: int | None = None,
        entry_stop: int | None = None,
        library: str = "np",
    ) -> Any:
        """Read one branch over ``start..stop`` (or ``entry_start..entry_stop``) with the Python GIL released."""
        lib = _normalize_library(library)
        s, e = _resolve_entry_slice(self.entries, start, stop, entry_start, entry_stop)
        raw = self._inner.read_branch(branch, s, e, _compact_strings_for_lib(lib))
        return _convert_tree_branch(raw, lib)

    def arrays(
        self,
        branches: Sequence[str] | None = None,
        *,
        start: int | None = None,
        stop: int | None = None,
        entry_start: int | None = None,
        entry_stop: int | None = None,
        library: str = "np",
    ) -> Any:
        """Read multiple branches over ``start..stop`` in one GIL-detached coalesced pass.

        Returns a ``dict`` for ``library='np'|'py'``, an ``awkward.Array`` record for
        ``library='ak'``, a ``pyarrow.Table`` for ``library='arrow'``, a ``pandas.DataFrame``
        for ``library='pd'``, and a ``polars.DataFrame`` for ``library='polars'``.
        """
        lib = _normalize_library(library)
        s, e = _resolve_entry_slice(self.entries, start, stop, entry_start, entry_stop)
        names = (
            list(branches)
            if branches is not None
            else [b["path"] for b in self._inner.branches() if not b["has_subbranches"]]
        )
        raw = self._inner.read_branches(names, s, e, _compact_strings_for_lib(lib))
        cols = {name: _convert_tree_branch(raw[name], lib) for name in names}
        return _wrap_table(cols, lib)

    def iterate(
        self,
        branches: Sequence[str] | None = None,
        *,
        step_size: int = 100_000,
        start: int | None = None,
        stop: int | None = None,
        entry_start: int | None = None,
        entry_stop: int | None = None,
        library: str = "np",
    ) -> Iterator[Any]:
        """Yield chunks of ``step_size`` entries over ``start..stop`` using ``BranchBatches`` when possible."""
        lib = _normalize_library(library)
        s, e = _resolve_entry_slice(self.entries, start, stop, entry_start, entry_stop)
        if s >= e:
            return
        all_meta = {b["path"]: b for b in self._inner.branches()}
        names = (
            list(branches)
            if branches is not None
            else [p for p, b in all_meta.items() if not b["has_subbranches"]]
        )
        step = max(1, int(step_size))
        all_numeric = bool(names) and all(
            (m := all_meta.get(n)) is not None
            and not m["is_string"]
            and not m["is_string_vector"]
            and not m["is_nested"]
            and not m["is_object"]
            for n in names
        )
        if all_numeric:
            it = self._inner.iter_numeric_batches(names, s, e, step, True)
            try:
                for raw in it:
                    cols = {name: _convert_tree_branch(raw[name], lib) for name in names}
                    yield _wrap_table(cols, lib)
            finally:
                it.close()
            return
        pos = s
        while pos < e:
            nxt = min(pos + step, e)
            yield self.arrays(names, start=pos, stop=nxt, library=lib)
            pos = nxt


class RNTuple:
    """A Format 1.0 ``ROOT::RNTuple`` opened from a :class:`RootFile`."""

    def __init__(self, inner: _ext._RNTuple) -> None:
        self._inner = inner
        self._owned_file: RootFile | None = None

    def close(self) -> None:
        if self._owned_file is not None:
            rf = self._owned_file
            self._owned_file = None
            rf.close()

    def __enter__(self) -> RNTuple:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
        return None

    @property
    def name(self) -> str:
        return self._inner.name

    @property
    def description(self) -> str:
        return self._inner.description

    @property
    def entries(self) -> int:
        return self._inner.entries

    @property
    def clusters(self) -> int:
        return self._inner.clusters

    @property
    def fields(self) -> list[dict[str, Any]]:
        return self._inner.fields()

    @property
    def top_fields(self) -> list[str]:
        return self._inner.top_fields()

    def array(
        self,
        field: str,
        *,
        start: int | None = None,
        stop: int | None = None,
        entry_start: int | None = None,
        entry_stop: int | None = None,
        library: str = "np",
    ) -> Any:
        """Read one field (or dotted subfield) over ``start..stop`` with the GIL released."""
        lib = _normalize_library(library)
        s, e = _resolve_entry_slice(self.entries, start, stop, entry_start, entry_stop)
        return _convert_rntuple_field(self._inner.read_field(field, s, e), lib)

    def arrays(
        self,
        fields: Sequence[str] | None = None,
        *,
        start: int | None = None,
        stop: int | None = None,
        entry_start: int | None = None,
        entry_stop: int | None = None,
        library: str = "np",
    ) -> Any:
        """Read multiple fields over ``start..stop`` in one GIL-detached coalesced pass."""
        lib = _normalize_library(library)
        s, e = _resolve_entry_slice(self.entries, start, stop, entry_start, entry_stop)
        names = list(fields) if fields is not None else self.top_fields
        raw = self._inner.read_fields(names, s, e)
        cols = {name: _convert_rntuple_field(raw[name], lib) for name in names}
        return _wrap_table(cols, lib)

    def iterate(
        self,
        fields: Sequence[str] | None = None,
        *,
        step_size: int = 100_000,
        start: int | None = None,
        stop: int | None = None,
        entry_start: int | None = None,
        entry_stop: int | None = None,
        library: str = "np",
    ) -> Iterator[Any]:
        lib = _normalize_library(library)
        s, e = _resolve_entry_slice(self.entries, start, stop, entry_start, entry_stop)
        step = max(1, int(step_size))
        pos = s
        while pos < e:
            nxt = min(pos + step, e)
            yield self.arrays(fields, start=pos, stop=nxt, library=lib)
            pos = nxt


class Directory:
    """View of a ``TDirectory`` inside an opened :class:`RootFile`."""

    def __init__(self, file: RootFile, path: str) -> None:
        self._file = file
        self._path = path.strip("/")
        self._owned_file: RootFile | None = None

    def close(self) -> None:
        if self._owned_file is not None:
            rf = self._owned_file
            self._owned_file = None
            rf.close()

    def __enter__(self) -> Directory:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
        return None

    @property
    def path(self) -> str:
        return self._path

    def _join(self, sub: str) -> str:
        sub = sub.lstrip("/")
        return f"{self._path}/{sub}" if self._path else sub

    def keys(self, *, latest: bool = True, recursive: bool = False, max_depth: int = 32) -> list[KeyInfo]:
        return self._file.keys(self._path, latest=latest, recursive=recursive, max_depth=max_depth)

    def __getitem__(self, key: str) -> Any:
        return self._file[self._join(key)]

    def __contains__(self, key: object) -> bool:
        if not isinstance(key, str):
            return False
        return self._join(key) in self._file

    def __repr__(self) -> str:
        return f"Directory({self._path!r})"


class RootFile:
    """An opened ROOT ``TFile`` (32-bit or 64-bit) with GIL-free readers.

    Supports local paths, in-memory byte buffers (``bytes``/``bytearray``/``memoryview``),
    Python file-like objects, ``root://``/``davs://``/``http://``/``https://`` range URLs,
    and ``fsspec`` URLs/files.
    """

    _inner: _ext._RootFile
    _owned_handle: Any

    def __init__(
        self,
        source: Any,
        *,
        threads: int = 0,
        storage_options: Mapping[str, Any] | None = None,
    ) -> None:
        self._owned_handle = None
        if isinstance(source, (bytes, bytearray, memoryview)):
            self._inner = _ext._RootFile.from_bytes(source, threads, "memory")
            return
        if isinstance(source, _os.PathLike):
            self._inner = _ext._RootFile(_os.fspath(source), threads)
            return
        if isinstance(source, str):
            lower = source.lower()
            opts_dict = dict(storage_options) if storage_options else None
            if lower.startswith(("root://", "davs://", "https://", "http://")):
                if lower.startswith(("http://", "https://")) and opts_dict and (
                    "ssl_context" in opts_dict or "proxies" in opts_dict
                ):
                    http_file = _HttpRangeFile(source, storage_options=opts_dict)
                    self._owned_handle = http_file
                    self._inner = _ext._RootFile.from_file_like(
                        http_file, http_file.size, http_file.description, threads
                    )
                    return
                if lower.startswith("root://"):
                    door_override: str | None = None
                    if opts_dict is not None:
                        raw_door = opts_dict.get("door_override")
                        if raw_door is None:
                            raw_door = opts_dict.get("door")
                        if raw_door is not None:
                            door_override = str(raw_door)
                    # Determine whether native remote handles this `root://` URL BEFORE validating
                    # native `storage_options`, so `fsspec`-specific kwargs (e.g. `anon`,
                    # `client_kwargs`) fall through cleanly for non-CRIC redirectors.
                    try:
                        _ext.resolve_url(source, door_override)
                    except NotImplementedError as native_err:
                        try:
                            import fsspec
                        except ImportError:
                            raise native_err from None
                        try:
                            of = fsspec.open(source, "rb", **(opts_dict or {}))
                            handle = of.open()
                        except Exception:
                            raise native_err from None
                        try:
                            size = _detect_file_like_size(handle)
                            self._inner = _ext._RootFile.from_file_like(handle, size, _sanitize_url(source), threads)
                        except Exception:
                            handle.close()
                            raise
                        self._owned_handle = handle
                        return
                self._inner = _ext._RootFile.from_url(source, threads, opts_dict)
                return
            if lower.startswith("file://"):
                parsed = _urlparse.urlparse(source)
                local_path = _urlrequest.url2pathname(parsed.path)
                self._inner = _ext._RootFile(local_path, threads)
                return
            if "://" in source:
                try:
                    import fsspec
                except ImportError as exc:
                    raise ImportError(
                        f"opening remote URL {source!r} requires fsspec: pip install fsspec"
                    ) from exc
                opts = dict(storage_options) if storage_options else {}
                of = fsspec.open(source, "rb", **opts)
                handle = of.open()
                try:
                    size = _detect_file_like_size(handle)
                    self._inner = _ext._RootFile.from_file_like(handle, size, _sanitize_url(source), threads)
                except Exception:
                    handle.close()
                    raise
                self._owned_handle = handle
                return
            self._inner = _ext._RootFile(source, threads)
            return
        # File-like / fsspec / custom range-readable object
        size = _detect_file_like_size(source)
        desc = _file_like_description(source)
        self._inner = _ext._RootFile.from_file_like(source, size, desc, threads)

    @classmethod
    def from_bytes(
        cls,
        data: bytes | bytearray | memoryview,
        *,
        threads: int = 0,
        name: str = "memory",
    ) -> RootFile:
        """Open a ROOT file directly from an in-memory ``bytes``/``bytearray``/``memoryview``."""
        obj = cls.__new__(cls)
        obj._owned_handle = None
        obj._inner = _ext._RootFile.from_bytes(data, threads, name)
        return obj

    @classmethod
    def from_file_like(
        cls,
        obj: Any,
        size: int | None = None,
        *,
        description: str | None = None,
        threads: int = 0,
    ) -> RootFile:
        """Open a ROOT file from any Python file-like or range-readable object."""
        byte_len = _detect_file_like_size(obj) if size is None else int(size)
        desc = _file_like_description(obj) if description is None else description
        rf = cls.__new__(cls)
        rf._owned_handle = None
        rf._inner = _ext._RootFile.from_file_like(obj, byte_len, desc, threads)
        return rf

    def close(self) -> None:
        self._inner.close()
        handle = self._owned_handle
        if handle is not None:
            self._owned_handle = None
            close_fn = getattr(handle, "close", None)
            if callable(close_fn):
                close_fn()

    @property
    def closed(self) -> bool:
        return bool(self._inner.closed)

    def __enter__(self) -> RootFile:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
        return None

    @property
    def path(self) -> str:
        return self._inner.path

    @property
    def version(self) -> int:
        return self._inner.version

    @property
    def decompression_threads(self) -> int:
        return self._inner.decompression_threads

    @decompression_threads.setter
    def decompression_threads(self, threads: int) -> None:
        self._inner.decompression_threads = threads

    def trace_ranges(self, enabled: bool = True) -> None:
        """Enable or disable per-range history recording on this file."""
        self._inner.trace_ranges(bool(enabled))

    def traced_ranges(self) -> list[tuple[int, int]]:
        """Return ``[(offset, length), ...]`` recorded while :meth:`trace_ranges` was enabled."""
        return self._inner.traced_ranges()

    def stats(self) -> ReadStats:
        return ReadStats(*self._inner.stats())

    def keys(
        self,
        directory: str = "",
        *,
        latest: bool = True,
        recursive: bool = False,
        max_depth: int = 32,
    ) -> list[KeyInfo]:
        if not recursive:
            return [KeyInfo(**k) for k in self._inner.keys(directory, latest)]
        if max_depth < 0:
            raise ValueError(f"max_depth must be non-negative, got {max_depth}")
        start_dir = directory.strip("/")
        visited: set[int] = set()
        out: list[KeyInfo] = []

        def _walk(cur_dir: str, depth: int) -> None:
            for kdict in self._inner.keys(cur_dir, latest):
                info = KeyInfo(**kdict)
                full = f"{cur_dir}/{info.name}" if cur_dir else info.name
                out.append(_dc_replace(info, name=full))
                if info.kind == "Directory" and info.seek_key not in visited and depth < max_depth:
                    visited.add(info.seek_key)
                    _walk(full, depth + 1)

        _walk(start_dir, 0)
        return out

    def __contains__(self, key: object) -> bool:
        if not isinstance(key, str):
            return False
        try:
            self._inner.key_at(key)
            return True
        except KeyError:
            return False

    def __getitem__(self, key: str) -> Any:
        """Read an object at ``key`` (e.g. ``f['dir/h1']`` or ``f['dir/h1;1']``)."""
        info = KeyInfo(**self._inner.key_at(key))
        kind = info.kind
        if kind == "Tree":
            return self.tree(key)
        if kind == "RNTuple":
            return self.rntuple(key)
        if kind == "Directory":
            return Directory(self, key.split(";", 1)[0])
        if kind in ("Histogram1D", "Histogram2D", "Histogram3D"):
            return self.histogram(key)
        if kind in ("Profile1D", "Profile2D", "Profile3D"):
            return self.profile(key)
        if kind == "Efficiency":
            return self.efficiency(key)
        if kind in ("Graph", "Graph2D"):
            return self.graph(key)
        if kind == "FitResult":
            return self.fit_result(key)
        if kind == "Variables":
            return self.variables(key)
        if kind == "Workspace":
            return self.workspace(key)
        if kind == "DataHist":
            return self.data_hist(key)
        if kind == "DataSet":
            return self.data_set(key)
        if kind == "HistPdf":
            return self.hist_pdf(key)
        if kind == "FormulaVar":
            return self.formula_var(key)
        if kind == "ModelConfig":
            return self.model_config(key)
        if kind == "HypoTestResult":
            return self.hypo_test_result(key)
        if kind == "HypoTestInverterResult":
            return self.hypo_test_inverter_result(key)
        if kind == "Parameter":
            return self.parameter(key)
        if kind == "ObjString":
            return self.obj_string(key)
        if kind == "Named":
            return self.named(key)
        if kind == "Vector":
            return self.vector(key)
        if kind == "Matrix":
            return self.matrix(key)
        if kind == "Collection":
            return self.collection(key)
        if kind == "Map":
            return self.map(key)
        if kind == "SparseHistogram":
            return self.sparse_histogram(key)
        if kind == "NdHistogram":
            return self.nd_histogram(key)
        return self.streamed(key)

    def list_trees(self) -> dict[str, Any]:
        return self._inner.list_trees()

    def tree(self, path: str) -> Tree:
        return Tree(self._inner.tree(path))

    def rntuple(self, path: str) -> RNTuple:
        return RNTuple(self._inner.rntuple(path))

    def fit_result(self, path: str) -> FitResult:
        d = self._inner.fit_result(path)
        return FitResult(
            name=d["name"],
            title=d["title"],
            status=d["status"],
            covariance_quality=d["covariance_quality"],
            min_nll=d["min_nll"],
            edm=d["edm"],
            invalid_nll=d["invalid_nll"],
            status_history=d["status_history"],
            constant_parameters=[_dict_to_var(v) for v in d["constant_parameters"]],
            initial_parameters=[_dict_to_var(v) for v in d["initial_parameters"]],
            final_parameters=[_dict_to_var(v) for v in d["final_parameters"]],
            correlation=d["correlation"],
            covariance=d["covariance"],
            global_correlations=d["global_correlations"],
        )

    def variables(self, path: str) -> list[Variable]:
        return [_dict_to_var(v) for v in self._inner.variables(path)]

    def workspace(self, path: str) -> Workspace:
        d = self._inner.workspace(path)
        return Workspace(
            name=d["name"],
            title=d["title"],
            nodes=[Node(**n) for n in d["nodes"]],
            variables=[_dict_to_var(v) for v in d["variables"]],
            categories=[Category(**c) for c in d["categories"]],
            datasets=[Dataset(**ds) for ds in d["datasets"]],
            embedded_datasets=[Dataset(**ds) for ds in d["embedded_datasets"]],
            snapshots=[
                NamedSet(ns["name"], ns["members"], [_dict_to_var(v) for v in ns["variables"]])
                for ns in d["snapshots"]
            ],
            named_sets=[
                NamedSet(ns["name"], ns["members"], [_dict_to_var(v) for v in ns["variables"]])
                for ns in d["named_sets"]
            ],
            generic_objects=[Node(**n) for n in d["generic_objects"]],
            data_hists=[_dict_to_data_hist(x) for x in d["data_hists"]],
            data_sets=[_dict_to_data_set(x) for x in d["data_sets"]],
            hist_pdfs=[_dict_to_hist_pdf(x) for x in d["hist_pdfs"]],
            formulas=[_dict_to_formula_var(x) for x in d["formulas"]],
            model_configs=[_dict_to_model_config(x) for x in d["model_configs"]],
            hypo_test_results=[_dict_to_hypo_test_result(x) for x in d["hypo_test_results"]],
            hypo_test_inverter_results=[
                _dict_to_hypo_test_inverter_result(x) for x in d["hypo_test_inverter_results"]
            ],
        )

    def diff_workspace(self, path: str, other: RootFile, other_path: str | None = None) -> WorkspaceDiff:
        """Compare workspace at ``path`` in ``self`` against ``other_path`` (defaults to ``path``) in ``other``."""
        d = self._inner.diff_workspace(path, other._inner, path if other_path is None else other_path)
        return _dict_to_workspace_diff(d)

    def data_hist(self, path: str) -> DataHist:
        return _dict_to_data_hist(self._inner.data_hist(path))

    def data_set(self, path: str) -> DataSetData:
        return _dict_to_data_set(self._inner.data_set(path))

    def hist_pdf(self, path: str) -> HistPdf:
        return _dict_to_hist_pdf(self._inner.hist_pdf(path))

    def formula_var(self, path: str) -> FormulaVar:
        return _dict_to_formula_var(self._inner.formula_var(path))

    def model_config(self, path: str) -> ModelConfig:
        return _dict_to_model_config(self._inner.model_config(path))

    def hypo_test_result(self, path: str) -> HypoTestResult:
        return _dict_to_hypo_test_result(self._inner.hypo_test_result(path))

    def hypo_test_inverter_result(self, path: str) -> HypoTestInverterResult:
        return _dict_to_hypo_test_inverter_result(self._inner.hypo_test_inverter_result(path))

    def efficiency(self, path: str) -> Efficiency:
        d = self._inner.efficiency(path)
        return Efficiency(
            class_name=d["class_name"],
            name=d["name"],
            title=d["title"],
            dimension=d["dimension"],
            passed=_dict_to_hist(d["passed"]),
            total=_dict_to_hist(d["total"]),
            statistic=d["statistic"],
            confidence_level=d["confidence_level"],
            beta_alpha=d["beta_alpha"],
            beta_beta=d["beta_beta"],
            beta_bin_parameters=d["beta_bin_parameters"],
            weight=d["weight"],
            uses_weights=d["uses_weights"],
            is_bayesian=d["is_bayesian"],
            posterior_mode=d["posterior_mode"],
            shortest_interval=d["shortest_interval"],
            uses_bin_prior=d["uses_bin_prior"],
            _values=d["values"],
            _errors_low=d["errors_low"],
            _errors_high=d["errors_high"],
        )

    def histogram(self, path: str) -> Histogram:
        return _dict_to_hist(self._inner.histogram(path))

    def profile(self, path: str) -> Profile:
        d = self._inner.profile(path)
        return Profile(
            histogram=_dict_to_hist(d["histogram"]),
            bin_entries=d["bin_entries"],
            bin_sumw2=d["bin_sumw2"],
            error_mode=d["error_mode"],
            _values=d["values"],
            _errors=d["errors"],
            _effective_entries=d["effective_entries"],
            range=d["range"],
            profile_stats=d["profile_stats"],
        )

    def graph(self, path: str) -> Graph:
        return Graph(**self._inner.graph(path))

    def parameter(self, path: str) -> Parameter:
        return Parameter(**self._inner.parameter(path))

    def obj_string(self, path: str) -> str:
        return self._inner.obj_string(path)

    def named(self, path: str) -> tuple[str, str]:
        return self._inner.named(path)

    def vector(self, path: str) -> Vector:
        return Vector(**self._inner.vector(path))

    def matrix(self, path: str) -> Matrix:
        return Matrix(**self._inner.matrix(path))

    def sparse_histogram(self, path: str) -> SparseHistogram:
        d = self._inner.sparse_histogram(path)
        return SparseHistogram(
            class_name=d["class_name"],
            name=d["name"],
            title=d["title"],
            axes=[_dict_to_axis(a) for a in d["axes"]],
            entries=d["entries"],
            tsumw=d["tsumw"],
            tsumw2=d["tsumw2"],
            tsumwx=d["tsumwx"],
            tsumwx2=d["tsumwx2"],
            coordinates=d["coordinates"],
            contents=d["contents"],
            sumw2=d["sumw2"],
        )

    def nd_histogram(self, path: str) -> NdHistogram:
        d = self._inner.nd_histogram(path)
        return NdHistogram(
            class_name=d["class_name"],
            name=d["name"],
            title=d["title"],
            axes=[_dict_to_axis(a) for a in d["axes"]],
            entries=d["entries"],
            tsumw=d["tsumw"],
            tsumw2=d["tsumw2"],
            tsumwx=d["tsumwx"],
            tsumwx2=d["tsumwx2"],
            contents=d["contents"],
            sumw2=d["sumw2"],
        )

    def collection(self, path: str) -> list[tuple[dict[str, Any] | None, str]]:
        return self._inner.collection(path)

    def map(self, path: str) -> list[tuple[dict[str, Any] | None, dict[str, Any] | None]]:
        return self._inner.map(path)

    def streamed(self, path: str) -> dict[str, Any]:
        """Decode any ``TStreamerInfo``-described ``TKey`` into nested Python dicts/lists/arrays.

        An object that several others point to is one shared dict, so objects that point back at each other
        (for example in a ``RooWorkspace``) give dicts that contain themselves.
        """
        return self._inner.streamed(path)


def _split_open_spec(spec: str) -> tuple[str, str | None]:
    """Split ``<file.root>:<object>`` for :func:`open`, allowing ``/`` in ``<object>``.

    Returns ``(spec, None)`` when ``spec`` has no object suffix (or exists literally on disk).
    """
    if not spec:
        return spec, None
    search_start = 0
    search_end = len(spec)
    scheme_pos = spec.find("://")
    is_url = scheme_pos != -1
    if is_url:
        after_scheme = scheme_pos + 3
        slash = spec.find("/", after_scheme)
        if slash == -1:
            return spec, None
        search_start = slash
        qpos = spec.find("?", search_start)
        if qpos != -1:
            search_end = qpos
    elif _os.path.exists(spec):
        return spec, None

    rel = spec[search_start:search_end].rfind(":")
    if rel == -1:
        return spec, None
    idx = search_start + rel
    left = spec[:idx]
    right = spec[idx + 1 :]
    if search_start == 0 and len(left) == 1 and left[0].isalpha() and right.startswith(("\\", "/")):
        return spec, None
    if not left or not right:
        return spec, None
    # Guard against a colon inside a non-existent directory component like `/nonexistent/dir:1/missing.root`.
    if not is_url and ("/" in right or "\\" in right):
        if _os.path.isdir(left) or (not _os.path.isfile(left) and right.lower().endswith(".root")):
            return spec, None
    return left, right


def open(
    source: Any,
    *,
    threads: int = 0,
    storage_options: Mapping[str, Any] | None = None,
) -> Any:
    """Open a ROOT file (or ``file.root:object`` directly) from a local path,
    ``root://``/``davs://``/``https://``/``http://`` URL (natively in Rust with automatic
    local VOMS proxy auth), bytes/memoryview, file-like object, or ``fsspec`` URL."""
    if isinstance(source, str):
        file_part, obj_path = _split_open_spec(source)
        if obj_path is not None:
            rf = RootFile(file_part, threads=threads, storage_options=storage_options)
            try:
                obj = rf[obj_path]
            except BaseException:
                rf.close()
                raise
            if isinstance(obj, (Tree, RNTuple, Directory)):
                obj._owned_file = rf
                return obj
            rf.close()
            return obj
    return RootFile(source, threads=threads, storage_options=storage_options)


class TreeChain:
    """Multi-file ``TTree`` chain over an ordered sequence of local paths and/or remote URLs."""

    def __init__(
        self,
        paths: Sequence[str | _os.PathLike[str]],
        tree_path: str,
        *,
        threads: int = 0,
        storage_options: Mapping[str, Any] | None = None,
    ) -> None:
        opts = dict(storage_options) if storage_options else None
        self._inner = _ext._TreeChain([_os.fspath(p) for p in paths], tree_path, threads, opts)

    def close(self) -> None:
        self._inner.close()

    @property
    def closed(self) -> bool:
        return bool(self._inner.closed)

    def __enter__(self) -> TreeChain:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
        return None

    @property
    def entries(self) -> int:
        return self._inner.entries

    @property
    def file_entries(self) -> list[int]:
        return self._inner.file_entries

    @property
    def decompression_threads(self) -> int:
        return self._inner.decompression_threads

    @decompression_threads.setter
    def decompression_threads(self, threads: int) -> None:
        self._inner.decompression_threads = threads

    def stats(self) -> ReadStats:
        return ReadStats(*self._inner.stats())

    def array(
        self,
        branch: str,
        *,
        start: int | None = None,
        stop: int | None = None,
        entry_start: int | None = None,
        entry_stop: int | None = None,
        library: str = "np",
    ) -> Any:
        lib = _normalize_library(library)
        s, e = _resolve_entry_slice(self.entries, start, stop, entry_start, entry_stop)
        raw = self._inner.read_branch(branch, s, e, _compact_strings_for_lib(lib))
        return _convert_tree_branch(raw, lib)

    def arrays(
        self,
        branches: Sequence[str],
        *,
        start: int | None = None,
        stop: int | None = None,
        entry_start: int | None = None,
        entry_stop: int | None = None,
        library: str = "np",
    ) -> Any:
        lib = _normalize_library(library)
        s, e = _resolve_entry_slice(self.entries, start, stop, entry_start, entry_stop)
        names = list(branches)
        raw = self._inner.read_branches(names, s, e, _compact_strings_for_lib(lib))
        cols = {b: _convert_tree_branch(raw[b], lib) for b in names}
        return _wrap_table(cols, lib)


class LazyTreeChain:
    """FD-bounded, lazily opened multi-file ``TTree`` chain backed by ``hep_root::LazyTreeChain``."""

    def __init__(
        self,
        paths: Sequence[str | _os.PathLike[str]],
        tree_path: str,
        *,
        max_open: int = 16,
        threads: int = 0,
        storage_options: Mapping[str, Any] | None = None,
    ) -> None:
        opts = dict(storage_options) if storage_options else None
        self._inner = _ext._LazyTreeChain([_os.fspath(p) for p in paths], tree_path, int(max_open), threads, opts)

    def close(self) -> None:
        self._inner.close()

    @property
    def closed(self) -> bool:
        return bool(self._inner.closed)

    def __enter__(self) -> LazyTreeChain:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
        return None

    @property
    def entries(self) -> int:
        return self._inner.entries()

    @property
    def max_open(self) -> int:
        return self._inner.max_open

    @property
    def open_count(self) -> int:
        return self._inner.open_count

    @property
    def decompression_threads(self) -> int:
        return self._inner.decompression_threads

    @decompression_threads.setter
    def decompression_threads(self, threads: int) -> None:
        self._inner.decompression_threads = threads

    def stats(self) -> ReadStats:
        return ReadStats(*self._inner.stats())

    def array(
        self,
        branch: str,
        *,
        start: int | None = None,
        stop: int | None = None,
        entry_start: int | None = None,
        entry_stop: int | None = None,
        library: str = "np",
    ) -> Any:
        lib = _normalize_library(library)
        s, e = _resolve_entry_slice(self.entries, start, stop, entry_start, entry_stop)
        raw = self._inner.read_branches([branch], s, e)
        return _convert_tree_branch(raw[branch], lib)

    def arrays(
        self,
        branches: Sequence[str],
        *,
        start: int | None = None,
        stop: int | None = None,
        entry_start: int | None = None,
        entry_stop: int | None = None,
        library: str = "np",
    ) -> Any:
        lib = _normalize_library(library)
        s, e = _resolve_entry_slice(self.entries, start, stop, entry_start, entry_stop)
        names = list(branches)
        raw = self._inner.read_branches(names, s, e)
        cols = {b: _convert_tree_branch(raw[b], lib) for b in names}
        return _wrap_table(cols, lib)

    def iterate(
        self,
        branches: Sequence[str],
        *,
        step_size: int = 100_000,
        library: str = "np",
    ) -> Iterator[Any]:
        lib = _normalize_library(library)
        names = list(branches)
        if not names:
            return
        it = self._inner.iter_branches(names, max(1, int(step_size)))
        try:
            for raw in it:
                cols = {b: _convert_tree_branch(raw[b], lib) for b in names}
                yield _wrap_table(cols, lib)
        finally:
            it.close()


class RNTupleChain:
    """Multi-file Format 1.0 ``ROOT::RNTuple`` chain over local paths and/or remote URLs."""

    def __init__(
        self,
        paths: Sequence[str | _os.PathLike[str]],
        ntuple_path: str,
        *,
        threads: int = 0,
        storage_options: Mapping[str, Any] | None = None,
    ) -> None:
        opts = dict(storage_options) if storage_options else None
        self._inner = _ext._RNTupleChain([_os.fspath(p) for p in paths], ntuple_path, threads, opts)

    def close(self) -> None:
        self._inner.close()

    @property
    def closed(self) -> bool:
        return bool(self._inner.closed)

    def __enter__(self) -> RNTupleChain:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
        return None

    @property
    def entries(self) -> int:
        return self._inner.entries

    @property
    def file_entries(self) -> list[int]:
        return self._inner.file_entries

    @property
    def decompression_threads(self) -> int:
        return self._inner.decompression_threads

    @decompression_threads.setter
    def decompression_threads(self, threads: int) -> None:
        self._inner.decompression_threads = threads

    def stats(self) -> ReadStats:
        return ReadStats(*self._inner.stats())

    def array(
        self,
        field: str,
        *,
        start: int | None = None,
        stop: int | None = None,
        entry_start: int | None = None,
        entry_stop: int | None = None,
        library: str = "np",
    ) -> Any:
        lib = _normalize_library(library)
        s, e = _resolve_entry_slice(self.entries, start, stop, entry_start, entry_stop)
        return _convert_rntuple_field(self._inner.read_field(field, s, e), lib)

    def arrays(
        self,
        fields: Sequence[str],
        *,
        start: int | None = None,
        stop: int | None = None,
        entry_start: int | None = None,
        entry_stop: int | None = None,
        library: str = "np",
    ) -> Any:
        lib = _normalize_library(library)
        s, e = _resolve_entry_slice(self.entries, start, stop, entry_start, entry_stop)
        names = list(fields)
        raw = self._inner.read_fields(names, s, e)
        cols = {f: _convert_rntuple_field(raw[f], lib) for f in names}
        return _wrap_table(cols, lib)


def _expand_file_pattern(path: str) -> list[str]:
    if "://" in path:
        return [path]
    if any(ch in path for ch in ("*", "?", "[")):
        matches = sorted(_glob.glob(path, recursive=True))
        if not matches:
            raise FileNotFoundError(f"glob pattern matched no files: {path!r}")
        return matches
    return [path]


def _parse_files_spec(files: Any) -> list[tuple[str, str]]:
    """Parse uproot-style file/tree specifications into ``[(file_path, tree_path), ...]``."""
    out: list[tuple[str, str]] = []
    if isinstance(files, Mapping):
        for k, tree_path in files.items():
            fpath = _os.fspath(k)
            for expanded in _expand_file_pattern(fpath):
                out.append((expanded, str(tree_path)))
        return out
    items: Sequence[Any]
    if isinstance(files, (str, _os.PathLike)):
        items = [files]
    elif isinstance(files, Iterable):
        items = list(files)
    else:
        raise TypeError(f"unsupported files specification type: {type(files).__name__}")
    for item in items:
        raw = _os.fspath(item)
        fpath, tpath = _split_object_spec(raw, require_key=True)
        assert tpath is not None
        for expanded in _expand_file_pattern(fpath):
            out.append((expanded, tpath))
    return out


def _concat_np_values(values: list[Any]) -> Any:
    if not values:
        return _np.empty(0)
    first = values[0]
    if isinstance(first, _np.ndarray):
        return _np.concatenate(values)
    if isinstance(first, JaggedArray):
        offs_parts = [_np.zeros(1, dtype=_np.int64)]
        total = 0
        val_parts = []
        for jag in values:
            if len(jag) > 0:
                offs_parts.append(_np.asarray(jag.offsets[1:], dtype=_np.int64) + total)
                total += len(jag.values)
                val_parts.append(jag.values)
        offs = _np.concatenate(offs_parts)
        flat = _np.concatenate(val_parts) if val_parts else first.values[:0]
        return JaggedArray(offs, flat)
    if isinstance(first, NestedArray):
        depth = first.depth
        level_parts: list[list[_np.ndarray]] = [[_np.zeros(1, dtype=_np.int64)] for _ in range(depth)]
        totals = [0] * depth
        val_parts = []
        for nested in values:
            if len(nested) > 0:
                for lvl in range(depth):
                    lo = _np.asarray(nested.offsets[lvl][1:], dtype=_np.int64) + totals[lvl]
                    level_parts[lvl].append(lo)
                    totals[lvl] = int(lo[-1]) if lo.size > 0 else totals[lvl]
                val_parts.append(nested.values)
        offs = [_np.concatenate(parts) for parts in level_parts]
        flat = _np.concatenate(val_parts) if val_parts else first.values[:0]
        return NestedArray(offs, flat)
    if isinstance(first, list):
        merged: list[Any] = []
        for v in values:
            merged.extend(v)
        return merged
    return values


def _concat_chunks(chunks: list[Any], names: list[str], lib: str) -> Any:
    if lib == "arrow":
        import pyarrow as pa

        if not chunks:
            return pa.table({})
        return pa.concat_tables(chunks)
    if lib == "polars":
        import polars as pl

        if not chunks:
            return pl.DataFrame()
        return pl.concat(chunks)
    if lib == "pd":
        import pandas as pd

        if not chunks:
            return pd.DataFrame()
        return pd.concat(chunks, ignore_index=True)
    if lib == "ak":
        import awkward as ak

        if not chunks:
            return ak.Array([])
        return ak.concatenate(chunks, axis=0)
    if not chunks:
        return {}
    return {name: _concat_np_values([c[name] for c in chunks]) for name in names}


def _inspect_branch_selection(
    first_file: str,
    first_tree: str,
    branches: Sequence[str] | None,
    threads: int,
    storage_options: Mapping[str, Any] | None,
) -> tuple[list[str], bool]:
    with RootFile(first_file, threads=threads, storage_options=storage_options) as rf:
        t = rf.tree(first_tree)
        all_meta = {b.path: b for b in t.branches}
        names = (
            list(branches)
            if branches is not None
            else [p for p, b in all_meta.items() if not b.has_subbranches]
        )
        all_numeric = bool(names) and all(
            (m := all_meta.get(n)) is not None
            and not m.is_string
            and not m.is_string_vector
            and not m.is_nested
            and not m.is_object
            for n in names
        )
        return names, all_numeric


def iterate(
    files: Any,
    branches: Sequence[str] | None = None,
    *,
    step_size: int = 100_000,
    library: str = "np",
    max_open: int = 16,
    threads: int = 0,
    storage_options: Mapping[str, Any] | None = None,
) -> Iterator[Any]:
    """Lazily iterate over batches of ``TTree`` entries across one or more files.

    Accepts ``'file.root:Events'``, globs (``'data/*.root:Events'``), sequences of
    ``'file:tree'`` specs, or ``{file: tree}`` mappings. Uses :class:`LazyTreeChain`
    and ``BranchBatches`` (cluster-aligned, tail-basket reuse, FD-bounded) for numeric
    branches sharing a tree path, and streams file-by-file otherwise.
    """
    lib = _normalize_library(library)
    pairs = _parse_files_spec(files)
    if not pairs:
        return
    step = max(1, int(step_size))
    same_tree = len({tpath for _, tpath in pairs}) == 1
    first_path, first_tree = pairs[0]
    names, all_numeric = _inspect_branch_selection(first_path, first_tree, branches, threads, storage_options)
    if same_tree and all_numeric:
        paths = [p for p, _ in pairs]
        with LazyTreeChain(
            paths,
            first_tree,
            max_open=max_open,
            threads=threads,
            storage_options=storage_options,
        ) as chain:
            yield from chain.iterate(names, step_size=step, library=lib)
        return
    for fpath, tpath in pairs:
        with RootFile(fpath, threads=threads, storage_options=storage_options) as rf:
            yield from rf.tree(tpath).iterate(names, step_size=step, library=lib)


def concatenate(
    files: Any,
    branches: Sequence[str] | None = None,
    *,
    library: str = "np",
    max_open: int = 16,
    threads: int = 0,
    storage_options: Mapping[str, Any] | None = None,
) -> Any:
    """Read and concatenate ``TTree`` branches across multiple files with bounded open FDs.

    Accepts the same ``files`` specifications as :func:`iterate`.
    """
    lib = _normalize_library(library)
    pairs = _parse_files_spec(files)
    if not pairs:
        return _wrap_table({}, lib)
    same_tree = len({tpath for _, tpath in pairs}) == 1
    first_path, first_tree = pairs[0]
    names, all_numeric = _inspect_branch_selection(first_path, first_tree, branches, threads, storage_options)
    if same_tree and all_numeric:
        paths = [p for p, _ in pairs]
        with LazyTreeChain(
            paths,
            first_tree,
            max_open=max_open,
            threads=threads,
            storage_options=storage_options,
        ) as chain:
            return chain.arrays(names, library=lib)
    chunks: list[Any] = []
    for fpath, tpath in pairs:
        with RootFile(fpath, threads=threads, storage_options=storage_options) as rf:
            t = rf.tree(tpath)
            if t.entries > 0 or not chunks:
                chunks.append(t.arrays(names, library=lib))
    return _concat_chunks(chunks, names, lib)


# ---------------------------------------------------------------------------
# Merging, TTree -> RNTuple conversion, and Parquet <-> RNTuple interop


def merge(
    inputs: Sequence[str | _os.PathLike[str]],
    output: str | _os.PathLike[str],
    *,
    compression: str = "lz4",
    level: int | None = None,
    metadata_conflict: str = "keep_first",
    fast_tree_copy: bool = True,
    basket_size: int | None = None,
    large_file_threshold: int | None = None,
    tree_batch_entries: int | None = None,
    time: int | None = None,
    unsupported_policy: str = "error",
    storage_options: Mapping[str, Any] | None = None,
) -> MergeReport:
    """Merge multiple ROOT files (local paths and/or remote URLs, ``hadd``-style) with the GIL released."""
    opts = dict(storage_options) if storage_options else None
    d = _ext.merge_files(
        [_os.fspath(p) for p in inputs],
        _os.fspath(output),
        compression,
        level,
        metadata_conflict,
        fast_tree_copy,
        basket_size,
        large_file_threshold,
        tree_batch_entries,
        time,
        unsupported_policy,
        opts,
    )
    return MergeReport(**d)


def tree_to_rntuple(
    inputs: str | _os.PathLike[str] | Sequence[str | _os.PathLike[str]],
    tree_path: str,
    output: str | _os.PathLike[str],
    *,
    ntuple_name: str | None = None,
    compression: str = "zstd",
    level: int | None = None,
    cluster_entries: int = 65536,
    page_size: int | None = None,
    batch_entries: int = 65536,
    checksums: bool = True,
    branches: Sequence[str] | None = None,
    jagged_container: str = "vector",
    unsupported_policy: str = "error",
    description: str | None = None,
    storage_options: Mapping[str, Any] | None = None,
) -> ConvertReport:
    """Streamingly convert a ``TTree`` (local path(s) or remote URL(s)) into a Format 1.0 ``ROOT::RNTuple``."""
    branch_list = list(branches) if branches is not None else None
    out_path = _os.fspath(output)
    opts = dict(storage_options) if storage_options else None
    if isinstance(inputs, (str, _os.PathLike)):
        d = _ext.tree_to_rntuple_file(
            _os.fspath(inputs),
            tree_path,
            out_path,
            ntuple_name,
            compression,
            level,
            cluster_entries,
            page_size,
            batch_entries,
            checksums,
            branch_list,
            jagged_container,
            unsupported_policy,
            description,
            opts,
        )
    else:
        d = _ext.chain_to_rntuple_file(
            [_os.fspath(p) for p in inputs],
            tree_path,
            out_path,
            ntuple_name,
            compression,
            level,
            cluster_entries,
            page_size,
            batch_entries,
            checksums,
            branch_list,
            jagged_container,
            unsupported_policy,
            description,
            opts,
        )
    return ConvertReport(**d)


def _atomic_temp_path(target_path: str) -> str:
    abs_target = _os.path.abspath(target_path)
    parent = _os.path.dirname(abs_target) or "."
    base = _os.path.basename(abs_target)
    fd, tmp_path = _tempfile.mkstemp(prefix=f".{base}.", suffix=".tmp", dir=parent)
    _os.close(fd)
    return tmp_path


def _arrow_field_from_tagged(name: str, tagged: tuple[str, Any]) -> Any:
    import pyarrow as pa

    tag, payload = tagged
    if tag == "values":
        return pa.field(name, pa.from_numpy_dtype(payload.dtype), nullable=False)
    if tag == "strings":
        return pa.field(name, pa.large_string(), nullable=False)
    if tag == "collection":
        _, inner = payload
        child = _arrow_field_from_tagged("item", inner)
        return pa.field(name, pa.large_list(child), nullable=False)
    if tag == "array":
        size, inner = payload
        child = _arrow_field_from_tagged("item", inner)
        return pa.field(name, pa.list_(child, int(size)), nullable=False)
    if tag == "optional":
        _, inner = payload
        inner_field = _arrow_field_from_tagged(name, inner)
        return pa.field(name, inner_field.type, nullable=True)
    if tag == "record":
        _, fields = payload
        sub = [_arrow_field_from_tagged(fn, fd) for fn, fd in fields]
        return pa.field(name, pa.struct(sub), nullable=False)
    if tag == "variant":
        _, alts = payload
        alt_fields = [_arrow_field_from_tagged(f"_{i}", a) for i, a in enumerate(alts)]
        if not alt_fields:
            return pa.field(name, pa.null(), nullable=True)
        first_type = alt_fields[0].type
        if all(af.type == first_type for af in alt_fields[1:]):
            return pa.field(name, first_type, nullable=True)
        struct_fields = [pa.field("tag", pa.int32(), nullable=False)] + [
            pa.field(f"_{i}", af.type, nullable=True) for i, af in enumerate(alt_fields)
        ]
        return pa.field(name, pa.struct(struct_fields), nullable=True)
    if tag == "streamed":
        raise TypeError(f"RNTuple streamer field {name!r} cannot be exported to Parquet")
    raise ValueError(f"unexpected RNTuple FieldData tag {tag!r}")


def _rntuple_to_arrow_typed(tagged: tuple[str, Any], expected_type: Any) -> Any:
    import pyarrow as pa

    tag, payload = tagged
    if tag == "values":
        return pa.array(payload, type=expected_type)
    if tag == "strings":
        offs, raw = payload
        return _arrow_from_utf8_buffers(offs, raw)
    if tag == "collection":
        offs, inner = payload
        return pa.LargeListArray.from_arrays(
            pa.array(offs, type=pa.int64()),
            _rntuple_to_arrow_typed(inner, expected_type.value_type),
        )
    if tag == "array":
        size, inner = payload
        return pa.FixedSizeListArray.from_arrays(
            _rntuple_to_arrow_typed(inner, expected_type.value_type),
            int(size),
        )
    if tag == "optional":
        valid, inner = payload
        inner_arr = _rntuple_to_arrow_typed(inner, expected_type)
        held_py = inner_arr.to_pylist()
        out_py: list[Any] = []
        idx = 0
        for ok in valid:
            if ok:
                out_py.append(held_py[idx])
                idx += 1
            else:
                out_py.append(None)
        return pa.array(out_py, type=expected_type)
    if tag == "record":
        n, fields = payload
        if not fields:
            return pa.array([{} for _ in range(n)], type=expected_type)
        arrays = [
            _rntuple_to_arrow_typed(fd, expected_type.field(i).type)
            for i, (_, fd) in enumerate(fields)
        ]
        struct_fields = [expected_type.field(i) for i in range(len(fields))]
        return pa.StructArray.from_arrays(arrays, fields=struct_fields)
    if tag == "variant":
        tags, alts = payload
        if (
            pa.types.is_struct(expected_type)
            and expected_type.num_fields == len(alts) + 1
            and expected_type.field(0).name == "tag"
        ):
            decoded_alts = [
                _rntuple_to_arrow_typed(a, expected_type.field(i + 1).type).to_pylist()
                for i, a in enumerate(alts)
            ]
            pos = [0] * len(alts)
            n = len(tags)
            tag_vals: list[int] = []
            alt_cols: list[list[Any]] = [[None] * n for _ in alts]
            valid_mask = _np.empty(n, dtype=bool)
            for row_idx, t in enumerate(tags):
                ti = int(t)
                tag_vals.append(ti)
                if ti == 0:
                    valid_mask[row_idx] = False
                else:
                    valid_mask[row_idx] = True
                    k = ti - 1
                    alt_cols[k][row_idx] = decoded_alts[k][pos[k]]
                    pos[k] += 1
            arrays = [pa.array(tag_vals, type=pa.int32())] + [
                pa.array(alt_cols[i], type=expected_type.field(i + 1).type)
                for i in range(len(alts))
            ]
            struct_fields = [expected_type.field(i) for i in range(expected_type.num_fields)]
            mask = pa.array(~valid_mask, type=pa.bool_()) if not bool(_np.all(valid_mask)) else None
            return pa.StructArray.from_arrays(arrays, fields=struct_fields, mask=mask)
        return pa.array(_rntuple_to_py(tagged), type=expected_type)
    return pa.array(_rntuple_to_py(tagged), type=expected_type)


def rntuple_to_parquet(
    input_path: Any,
    ntuple_path: str,
    output_parquet: str | _os.PathLike[str],
    *,
    fields: Sequence[str] | None = None,
    batch_size: int = 65536,
    compression: str = "zstd",
    threads: int = 0,
    storage_options: Mapping[str, Any] | None = None,
) -> int:
    """Streamingly export a Format 1.0 ``ROOT::RNTuple`` to an Apache Parquet file.

    Derives the Arrow schema upfront from the RNTuple field metadata (including variant
    nullability) and writes atomically via a sibling temporary file + ``os.replace``.
    Requires optional ``pyarrow`` (``pip install pyarrow``). Returns the number of entries written.
    """
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise ImportError("rntuple_to_parquet requires pyarrow: pip install pyarrow") from exc

    out_path = _os.fspath(output_parquet)
    step = max(1, int(batch_size))
    with RootFile(input_path, threads=threads, storage_options=storage_options) as rf:
        nt = rf.rntuple(ntuple_path)
        names = list(fields) if fields is not None else nt.top_fields
        # Derive Arrow schema upfront from zero-entry typed field probe + RNTuple field tree.
        _ = nt.fields
        probe = nt._inner.read_fields(names, 0, 0)
        pa_fields = [_arrow_field_from_tagged(name, probe[name]) for name in names]
        pa_schema = pa.schema(pa_fields)

        def _read_arrow_batch(start: int, stop: int) -> Any:
            raw = nt._inner.read_fields(names, start, stop)
            pa_arrays = [
                _rntuple_to_arrow_typed(raw[name], pa_schema.field(i).type)
                for i, name in enumerate(names)
            ]
            return pa.Table.from_arrays(pa_arrays, schema=pa_schema)

        tmp_path = _atomic_temp_path(out_path)
        writer = None
        try:
            writer = pq.ParquetWriter(tmp_path, pa_schema, compression=compression)
            if nt.entries == 0:
                tbl = _read_arrow_batch(0, 0)
                writer.write_table(tbl)
                total = 0
            else:
                total = 0
                pos = 0
                while pos < nt.entries:
                    nxt = min(pos + step, nt.entries)
                    tbl = _read_arrow_batch(pos, nxt)
                    writer.write_table(tbl)
                    total += tbl.num_rows
                    pos = nxt
            writer.close()
            writer = None
            _os.replace(tmp_path, out_path)
            return total
        except BaseException:
            if writer is not None:
                try:
                    writer.close()
                except Exception:
                    pass
            try:
                if _os.path.exists(tmp_path):
                    _os.unlink(tmp_path)
            except OSError:
                pass
            raise


def _is_arrow_nested_type(pa_type: Any) -> bool:
    import pyarrow as pa

    if pa.types.is_dictionary(pa_type):
        return _is_arrow_nested_type(pa_type.value_type)
    return bool(
        pa.types.is_list(pa_type)
        or pa.types.is_large_list(pa_type)
        or getattr(pa.types, "is_list_view", lambda _: False)(pa_type)
        or getattr(pa.types, "is_large_list_view", lambda _: False)(pa_type)
        or pa.types.is_fixed_size_list(pa_type)
        or pa.types.is_struct(pa_type)
    )


def _collect_schema_nullable_paths(pa_field: Any, path: tuple[str, ...], out: set[tuple[str, ...]]) -> None:
    import pyarrow as pa

    if pa_field.nullable:
        out.add(path)
    t = pa_field.type
    if pa.types.is_dictionary(t):
        t = t.value_type
    if (
        pa.types.is_list(t)
        or pa.types.is_large_list(t)
        or getattr(pa.types, "is_list_view", lambda _: False)(t)
        or getattr(pa.types, "is_large_list_view", lambda _: False)(t)
        or pa.types.is_fixed_size_list(t)
    ):
        _collect_schema_nullable_paths(t.value_field, path + ("item",), out)
    elif pa.types.is_struct(t):
        for i in range(t.num_fields):
            sub = t.field(i)
            _collect_schema_nullable_paths(sub, path + (sub.name,), out)


def _inspect_arrow_nulls(col: Any, path: tuple[str, ...], null_paths: set[tuple[str, ...]]) -> None:
    import pyarrow as pa
    import pyarrow.compute as pc

    if isinstance(col, pa.ChunkedArray):
        col = col.combine_chunks()
    if pa.types.is_dictionary(col.type):
        col = col.dictionary_decode()
    if col.null_count > 0:
        null_paths.add(path)
        col = col.filter(pc.is_valid(col))
    t = col.type
    if (
        pa.types.is_list(t)
        or pa.types.is_large_list(t)
        or getattr(pa.types, "is_list_view", lambda _: False)(t)
        or getattr(pa.types, "is_large_list_view", lambda _: False)(t)
    ):
        if getattr(pa.types, "is_list_view", lambda _: False)(t) or getattr(
            pa.types, "is_large_list_view", lambda _: False
        )(t):
            col = col.cast(pa.large_list(t.value_type))
        if len(col) > 0:
            offs = _np.asarray(col.offsets.to_numpy(zero_copy_only=False), dtype=_np.int64)
            base = int(offs[0])
            end = int(offs[-1])
            vals = col.values.slice(base, end - base)
        else:
            vals = col.values.slice(0, 0)
        _inspect_arrow_nulls(vals, path + ("item",), null_paths)
    elif pa.types.is_fixed_size_list(t):
        size = int(t.list_size)
        vals = col.values
        if col.offset != 0 or len(vals) != len(col) * size:
            vals = vals.slice(col.offset * size, len(col) * size)
        _inspect_arrow_nulls(vals, path + ("item",), null_paths)
    elif pa.types.is_struct(t):
        for i in range(t.num_fields):
            sub = t.field(i)
            _inspect_arrow_nulls(col.field(i), path + (sub.name,), null_paths)


def _detect_parquet_null_paths(pf: Any) -> set[tuple[str, ...]]:
    arrow_schema = pf.schema_arrow
    meta = pf.metadata
    null_paths: set[tuple[str, ...]] = set()
    if meta.num_rows == 0:
        for i in range(len(arrow_schema)):
            f = arrow_schema.field(i)
            _collect_schema_nullable_paths(f, (f.name,), null_paths)
        return null_paths

    for i in range(len(arrow_schema)):
        f = arrow_schema.field(i)
        is_nested = _is_arrow_nested_type(f.type)
        if not is_nested and not f.nullable:
            continue
        found_null = False
        stats_missing = False
        prefix = f"{f.name}."
        for rg in range(meta.num_row_groups):
            rg_meta = meta.row_group(rg)
            matched_any = False
            for c_idx in range(rg_meta.num_columns):
                col_meta = rg_meta.column(c_idx)
                p = col_meta.path_in_schema
                if p == f.name or p.startswith(prefix):
                    matched_any = True
                    st = col_meta.statistics
                    if st is None or not st.has_null_count:
                        stats_missing = True
                    elif st.null_count > 0:
                        found_null = True
            if not matched_any:
                stats_missing = True
        if is_nested:
            # For nested types, leaf stats combine ancestor & element nulls, so inspect Arrow chunks
            # whenever any leaf reported nulls or missing stats to pinpoint the exact nullable level(s).
            if found_null or stats_missing:
                for rg in range(meta.num_row_groups):
                    col = pf.read_row_group(rg, columns=[f.name]).column(0)
                    _inspect_arrow_nulls(col, (f.name,), null_paths)
        else:
            if found_null:
                null_paths.add((f.name,))
            elif stats_missing:
                for rg in range(meta.num_row_groups):
                    if pf.read_row_group(rg, columns=[f.name]).column(0).null_count > 0:
                        null_paths.add((f.name,))
                        break
    return null_paths


def _arrow_type_to_rntuple_spec(
    pa_type: Any,
    *,
    nullable: bool = False,
    path: tuple[str, ...] = (),
    null_paths: set[tuple[str, ...]] | None = None,
    need_cpp_type: bool = False,
) -> Any:
    import pyarrow as pa

    if pa.types.is_dictionary(pa_type):
        return _arrow_type_to_rntuple_spec(
            pa_type.value_type,
            nullable=nullable,
            path=path,
            null_paths=null_paths,
            need_cpp_type=need_cpp_type,
        )

    is_nullable = (path in null_paths) if null_paths is not None else nullable
    child_need_cpp_type = need_cpp_type or is_nullable

    spec: Any
    if pa.types.is_boolean(pa_type):
        spec = "bool"
    elif pa.types.is_int8(pa_type):
        spec = "i8"
    elif pa.types.is_uint8(pa_type):
        spec = "u8"
    elif pa.types.is_int16(pa_type):
        spec = "i16"
    elif pa.types.is_uint16(pa_type):
        spec = "u16"
    elif pa.types.is_int32(pa_type):
        spec = "i32"
    elif pa.types.is_uint32(pa_type):
        spec = "u32"
    elif pa.types.is_int64(pa_type):
        spec = "i64"
    elif pa.types.is_uint64(pa_type):
        spec = "u64"
    elif pa.types.is_float32(pa_type):
        spec = "f32"
    elif pa.types.is_float64(pa_type):
        spec = "f64"
    elif (
        pa.types.is_string(pa_type)
        or pa.types.is_large_string(pa_type)
        or getattr(pa.types, "is_string_view", lambda _: False)(pa_type)
    ):
        spec = "string"
    elif (
        pa.types.is_list(pa_type)
        or pa.types.is_large_list(pa_type)
        or getattr(pa.types, "is_list_view", lambda _: False)(pa_type)
        or getattr(pa.types, "is_large_list_view", lambda _: False)(pa_type)
    ):
        inner = _arrow_type_to_rntuple_spec(
            pa_type.value_type,
            nullable=False,
            path=path + ("item",),
            null_paths=null_paths,
            need_cpp_type=child_need_cpp_type,
        )
        spec = ("vector", inner)
    elif pa.types.is_fixed_size_list(pa_type):
        inner = _arrow_type_to_rntuple_spec(
            pa_type.value_type,
            nullable=False,
            path=path + ("item",),
            null_paths=null_paths,
            need_cpp_type=child_need_cpp_type,
        )
        spec = ("array", int(pa_type.list_size), inner)
    elif pa.types.is_struct(pa_type):
        sub_specs = [
            (
                pa_type.field(i).name,
                _arrow_type_to_rntuple_spec(
                    pa_type.field(i).type,
                    nullable=False,
                    path=path + (pa_type.field(i).name,),
                    null_paths=null_paths,
                    need_cpp_type=False,
                ),
            )
            for i in range(pa_type.num_fields)
        ]
        # RNTuple Format 1.0 requires a non-empty C++ type name inside `std::optional<T>`
        # (so readers distinguish optional collections from untyped collections); keep
        # non-optional structs untyped (`""`) so ROOT reads them without a C++ dictionary.
        rec_type = ""
        if child_need_cpp_type:
            sanitized = "_".join(
                "".join(ch if (ch.isalnum() or ch == "_") else "_" for ch in part)
                for part in path
            ).strip("_") or "anon"
            rec_type = f"hep_root_record_{sanitized}"
        spec = ("record", rec_type, sub_specs)
    else:
        raise TypeError(f"unsupported Arrow/Parquet type for RNTuple: {pa_type}")

    if is_nullable:
        return ("optional", spec)
    return spec


def _pack_arrow_for_spec(col: Any, spec: Any) -> tuple[Any, ...]:
    import pyarrow as pa
    import pyarrow.compute as pc

    spec = _canonical_field_spec(spec)
    if isinstance(spec, tuple) and spec[0] == "encoded":
        return _pack_arrow_for_spec(col, spec[1])

    if isinstance(col, pa.ChunkedArray):
        col = col.combine_chunks()
    if pa.types.is_dictionary(col.type):
        col = col.dictionary_decode()

    if isinstance(spec, tuple) and spec[0] == "optional":
        inner_spec = spec[1]
        if col.null_count == 0:
            valid = _np.ones(len(col), dtype=bool)
            held = col
        else:
            valid_mask = pc.is_valid(col)
            valid = _np.ascontiguousarray(valid_mask.to_numpy(zero_copy_only=False), dtype=bool)
            held = col.filter(valid_mask)
        return ("optional", valid, _pack_arrow_for_spec(held, inner_spec))

    if col.null_count > 0:
        raise ValueError(f"unexpected null value(s) ({col.null_count}) in non-optional RNTuple field {spec!r}")

    if isinstance(spec, tuple) and spec[0] in ("vector", "rvec"):
        inner_spec = spec[1]
        t = col.type
        if not (
            pa.types.is_list(t)
            or pa.types.is_large_list(t)
            or getattr(pa.types, "is_list_view", lambda _: False)(t)
            or getattr(pa.types, "is_large_list_view", lambda _: False)(t)
        ):
            raise TypeError(f"expected Arrow list array for {spec!r}, got {t}")
        if getattr(pa.types, "is_list_view", lambda _: False)(t) or getattr(
            pa.types, "is_large_list_view", lambda _: False
        )(t):
            col = col.cast(pa.large_list(t.value_type))
        offs = _np.ascontiguousarray(col.offsets.to_numpy(zero_copy_only=False), dtype=_np.int64)
        base = int(offs[0]) if offs.size > 0 else 0
        end = int(offs[-1]) if offs.size > 0 else 0
        if base != 0:
            offs = offs - base
        vals = col.values.slice(base, end - base)
        return ("collection", offs, _pack_arrow_for_spec(vals, inner_spec))

    if isinstance(spec, tuple) and spec[0] == "array":
        size = int(spec[1])
        inner_spec = spec[2]
        if not pa.types.is_fixed_size_list(col.type) or int(col.type.list_size) != size:
            raise TypeError(f"expected Arrow fixed_size_list({size}) for {spec!r}, got {col.type}")
        vals = col.values
        if col.offset != 0 or len(vals) != len(col) * size:
            vals = vals.slice(col.offset * size, len(col) * size)
        return ("array", size, _pack_arrow_for_spec(vals, inner_spec))

    if isinstance(spec, tuple) and spec[0] == "record":
        sub_specs = spec[2]
        if not pa.types.is_struct(col.type):
            raise TypeError(f"expected Arrow struct array for {spec!r}, got {col.type}")
        if col.type.num_fields != len(sub_specs):
            raise ValueError(
                f"Arrow struct has {col.type.num_fields} fields, expected {len(sub_specs)}"
            )
        sub_data = [
            (fname, _pack_arrow_for_spec(col.field(idx), fspec))
            for idx, (fname, fspec) in enumerate(sub_specs)
        ]
        return ("record", len(col), sub_data)

    if spec == "string":
        t = col.type
        if not (
            pa.types.is_string(t)
            or pa.types.is_large_string(t)
            or getattr(pa.types, "is_string_view", lambda _: False)(t)
        ):
            raise TypeError(f"expected Arrow string array for 'string', got {t}")
        vals = col.to_pylist()
        if any(not isinstance(s, str) for s in vals):
            raise ValueError("unexpected non-string/null value in non-optional string column")
        return ("strings", vals)

    target_dt = _RNTUPLE_SCALAR_DTYPES.get(spec)
    if target_dt is None:
        raise ValueError(f"unsupported RNTuple field spec {spec!r}")
    t = col.type
    if not (pa.types.is_boolean(t) or pa.types.is_integer(t) or pa.types.is_floating(t)):
        raise TypeError(f"expected Arrow numeric/bool array for {spec!r}, got {t}")
    if spec == "bool" and not pa.types.is_boolean(t):
        raise TypeError(f"expected Arrow bool array for 'bool', got {t}")
    if target_dt.kind in ("i", "u") and (pa.types.is_floating(t) or pa.types.is_boolean(t)):
        raise TypeError(f"cannot pack Arrow {t} array into integer RNTuple field {spec!r}")
    if target_dt.kind == "f" and pa.types.is_boolean(t):
        raise TypeError(f"cannot pack Arrow {t} array into floating RNTuple field {spec!r}")
    arr = _np.ascontiguousarray(col.to_numpy(zero_copy_only=False))
    return ("values", _coerce_scalar_ndarray(arr, spec, target_dt))


def parquet_to_rntuple(
    input_parquet: str | _os.PathLike[str],
    output_root: str | _os.PathLike[str],
    ntuple_name: str = "Events",
    *,
    compression: str = "zstd",
    level: int | None = None,
    cluster_entries: int = 65536,
    page_size: int | None = None,
    checksums: bool = True,
    description: str | None = None,
) -> int:
    """Streamingly import an Apache Parquet file into a Format 1.0 ``ROOT::RNTuple``.

    Preserves nullability across both top-level and nested list/array/struct fields and writes
    atomically via a sibling temporary file + ``os.replace``.
    Requires optional ``pyarrow`` (``pip install pyarrow``). Returns the number of entries written.
    """
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise ImportError("parquet_to_rntuple requires pyarrow: pip install pyarrow") from exc

    pf = pq.ParquetFile(_os.fspath(input_parquet))
    arrow_schema = pf.schema_arrow
    null_paths = _detect_parquet_null_paths(pf)

    field_specs: list[tuple[str, Any]] = [
        (f.name, _arrow_type_to_rntuple_spec(f.type, path=(f.name,), null_paths=null_paths))
        for f in arrow_schema
    ]

    out_path = _os.fspath(output_root)
    tmp_path = _atomic_temp_path(out_path)
    writer = None
    try:
        total = 0
        writer = _ext._RNTupleWriter(
            tmp_path,
            ntuple_name,
            field_specs,
            description,
            compression,
            level,
            page_size,
            cluster_entries,
            checksums,
        )
        for rg in range(pf.num_row_groups):
            tbl = pf.read_row_group(rg)
            if tbl.num_rows == 0:
                continue
            packed = [_pack_arrow_for_spec(tbl.column(fname), fspec) for fname, fspec in field_specs]
            writer.fill_batch(packed)
            total += tbl.num_rows
        writer.finish()
        writer = None
        _os.replace(tmp_path, out_path)
        return total
    except BaseException:
        if writer is not None:
            try:
                del writer
            except Exception:
                pass
        try:
            if _os.path.exists(tmp_path):
                _os.unlink(tmp_path)
        except OSError:
            pass
        raise


# ---------------------------------------------------------------------------
# Writers: FileWriter, FileUpdater, RNTupleWriter, write_rntuple


@dataclass(frozen=True)
class _CountedCol:
    counter: str
    data: Any
    dtype: Any = None


@dataclass(frozen=True)
class _VectorCol:
    data: Any
    dtype: Any = None


@dataclass(frozen=True)
class _TStringCol:
    data: Sequence[str]


def counted(counter: str, data: Any, *, dtype: Any = None) -> _CountedCol:
    """Mark a jagged column as a NanoAOD-style counted array ``x[counter]/T`` when writing a ``TTree``."""
    return _CountedCol(counter=counter, data=data, dtype=dtype)


def vector(data: Any, *, dtype: Any = None) -> _VectorCol:
    """Mark a jagged column as an unsplit ``std::vector<T>`` when writing a ``TTree``."""
    return _VectorCol(data=data, dtype=dtype)


def tstring(data: Sequence[str]) -> _TStringCol:
    """Mark a string column as ``TString`` (rather than ``std::string``) when writing a ``TTree``."""
    return _TStringCol(data=data)


def _unpack_jagged(data: Any, dtype: Any = None) -> tuple[_np.ndarray, _np.ndarray]:
    if isinstance(data, JaggedArray):
        counts = _np.diff(data.offsets).astype(_np.int64, copy=False)
        vals = (
            _np.ascontiguousarray(data.values, dtype=dtype)
            if dtype is not None
            else _np.ascontiguousarray(data.values)
        )
        return counts, vals
    # Support Awkward Array & PyArrow ListArray seamlessly without requiring them.
    mod = type(data).__module__
    if mod.startswith("awkward"):
        import awkward as ak

        counts = _np.ascontiguousarray(ak.num(data, axis=1), dtype=_np.int64)
        flat = _np.ascontiguousarray(ak.to_numpy(ak.flatten(data, axis=1)), dtype=dtype)
        return counts, flat
    if mod.startswith("pyarrow"):
        offs = _np.asarray(data.offsets.to_numpy(zero_copy_only=False), dtype=_np.int64)
        base = int(offs[0]) if offs.size > 0 else 0
        end = int(offs[-1]) if offs.size > 0 else 0
        counts = _np.diff(offs)
        vals = data.values.slice(base, end - base) if base != 0 or end != len(data.values) else data.values
        flat = _np.ascontiguousarray(vals.to_numpy(zero_copy_only=False), dtype=dtype)
        return counts, flat
    rows = list(data)
    counts = _np.array([len(r) for r in rows], dtype=_np.int64)
    if sum(counts) == 0:
        flat = _np.empty(0, dtype=dtype or _np.float64)
    else:
        flat = _np.concatenate([_np.asarray(r, dtype=dtype) for r in rows if len(r) > 0])
        if dtype is not None:
            flat = _np.ascontiguousarray(flat, dtype=dtype)
        else:
            flat = _np.ascontiguousarray(flat)
    return counts, flat


def _encode_tree_column(col: Any) -> tuple[Any, ...]:
    if isinstance(col, _CountedCol):
        counts, flat = _unpack_jagged(col.data, col.dtype)
        return ("counted", col.counter, counts, flat)
    if isinstance(col, _VectorCol):
        counts, flat = _unpack_jagged(col.data, col.dtype)
        return ("vector", counts, flat)
    if isinstance(col, _TStringCol):
        return ("tstring", [str(s) for s in col.data])
    if isinstance(col, JaggedArray):
        counts, flat = _unpack_jagged(col)
        return ("vector", counts, flat)
    mod = type(col).__module__
    if mod.startswith("awkward"):
        import awkward as ak

        if col.ndim == 1:
            return ("scalar", _np.ascontiguousarray(ak.to_numpy(col)))
        counts, flat = _unpack_jagged(col)
        return ("vector", counts, flat)
    if mod.startswith("pyarrow"):
        import pyarrow as pa

        if pa.types.is_string(col.type) or pa.types.is_large_string(col.type):
            return ("string", col.to_pylist())
        if pa.types.is_list(col.type) or pa.types.is_large_list(col.type):
            if pa.types.is_string(col.type.value_type) or pa.types.is_large_string(col.type.value_type):
                return ("vector_string", col.to_pylist())
            counts, flat = _unpack_jagged(col)
            return ("vector", counts, flat)
        return ("scalar", _np.ascontiguousarray(col.to_numpy(zero_copy_only=False)))
    if mod.startswith("polars"):
        return _encode_tree_column(col.to_arrow())
    if isinstance(col, _np.ndarray):
        if col.ndim == 1:
            if col.dtype.kind in ("U", "S"):
                return ("string", col.tolist())
            return ("scalar", _np.ascontiguousarray(col))
        if col.ndim == 2:
            return ("fixed", int(col.shape[1]), _np.ascontiguousarray(col).reshape(-1))
        raise ValueError(f"unsupported NumPy ndarray dimension {col.ndim} for TTree column")
    if isinstance(col, Sequence):
        items = list(col)
        if not items:
            return ("scalar", _np.empty(0, dtype=_np.float64))
        first = items[0]
        if isinstance(first, str):
            return ("string", items)
        if isinstance(first, (list, tuple, _np.ndarray)):
            if any(len(x) > 0 and isinstance(x[0], str) for x in items):
                return ("vector_string", [[str(s) for s in row] for row in items])
            counts, flat = _unpack_jagged(items)
            return ("vector", counts, flat)
        return ("scalar", _np.ascontiguousarray(items))
    raise TypeError(f"unsupported TTree column type: {type(col).__name__}")


_RNTUPLE_SCALAR_DTYPES: dict[str, _np.dtype[Any]] = {
    "bool": _np.dtype(bool),
    "char": _np.dtype(_np.int8),
    "byte": _np.dtype(_np.uint8),
    "i8": _np.dtype(_np.int8),
    "u8": _np.dtype(_np.uint8),
    "i16": _np.dtype(_np.int16),
    "u16": _np.dtype(_np.uint16),
    "i32": _np.dtype(_np.int32),
    "u32": _np.dtype(_np.uint32),
    "i64": _np.dtype(_np.int64),
    "u64": _np.dtype(_np.uint64),
    "f32": _np.dtype(_np.float32),
    "f64": _np.dtype(_np.float64),
}

_RNTUPLE_SCALAR_ALIASES: dict[str, str] = {
    "bool": "bool",
    "char": "char",
    "byte": "byte",
    "i8": "i8",
    "int8": "i8",
    "u8": "u8",
    "uint8": "u8",
    "i16": "i16",
    "int16": "i16",
    "u16": "u16",
    "uint16": "u16",
    "i32": "i32",
    "int32": "i32",
    "int": "i32",
    "u32": "u32",
    "uint32": "u32",
    "i64": "i64",
    "int64": "i64",
    "u64": "u64",
    "uint64": "u64",
    "f32": "f32",
    "float32": "f32",
    "float": "f32",
    "f64": "f64",
    "float64": "f64",
    "double": "f64",
    "str": "string",
    "string": "string",
    "std::string": "string",
}


def _canonical_field_spec(spec: Any) -> Any:
    if isinstance(spec, str):
        t = spec.strip()
        if t.startswith("vector<") and t.endswith(">"):
            return ("vector", _canonical_field_spec(t[7:-1]))
        if t.startswith("rvec<") and t.endswith(">"):
            return ("rvec", _canonical_field_spec(t[5:-1]))
        if t.startswith("optional<") and t.endswith(">"):
            return ("optional", _canonical_field_spec(t[9:-1]))
        alias = _RNTUPLE_SCALAR_ALIASES.get(t.lower())
        if alias is not None:
            return alias
        raise ValueError(f"unknown RNTuple field type {spec!r}")
    if isinstance(spec, tuple) and len(spec) >= 2:
        tag = spec[0]
        if tag in ("vector", "rvec", "optional"):
            if len(spec) != 2:
                raise ValueError(f"RNTuple field spec {tag!r} expects 2 elements")
            return (tag, _canonical_field_spec(spec[1]))
        if tag == "array":
            if len(spec) != 3:
                raise ValueError("RNTuple 'array' field spec expects ('array', size, inner)")
            return ("array", int(spec[1]), _canonical_field_spec(spec[2]))
        if tag == "record":
            if len(spec) != 3:
                raise ValueError("RNTuple 'record' field spec expects ('record', type_name, fields)")
            return ("record", str(spec[1]), [(str(fn), _canonical_field_spec(fs)) for fn, fs in spec[2]])
        if tag == "encoded":
            if len(spec) != 3:
                raise ValueError("RNTuple 'encoded' field spec expects ('encoded', inner, encoding)")
            return ("encoded", _canonical_field_spec(spec[1]), str(spec[2]))
        raise ValueError(f"unknown RNTuple field spec tag {tag!r}")
    raise TypeError(f"RNTuple field spec must be a type string or tagged tuple, got {type(spec).__name__}")


def _coerce_scalar_ndarray(arr: _np.ndarray, spec: str, target_dt: _np.dtype[Any]) -> _np.ndarray:
    if arr.ndim != 1:
        raise ValueError(f"expected 1D array for scalar RNTuple field {spec!r}, got {arr.ndim}D")
    if arr.size == 0:
        return _np.empty(0, dtype=target_dt)
    if arr.dtype.kind in ("U", "S", "V", "c"):
        raise TypeError(f"cannot pack array of dtype {arr.dtype} into RNTuple field {spec!r}")
    if arr.dtype == _np.dtype(object):
        items = arr.tolist()
        return _pack_scalar_sequence(items, spec, target_dt)
    if spec == "bool":
        if arr.dtype != _np.dtype(bool):
            raise TypeError(f"cannot pack array of dtype {arr.dtype} into 'bool' RNTuple field")
        return _np.ascontiguousarray(arr, dtype=bool)
    if target_dt.kind in ("i", "u"):
        if arr.dtype.kind in ("f", "b"):
            raise TypeError(f"cannot pack array of dtype {arr.dtype} into integer RNTuple field {spec!r}")
        if arr.dtype != target_dt:
            info = _np.iinfo(target_dt)
            lo = int(arr.min())
            hi = int(arr.max())
            if lo < info.min or hi > info.max:
                raise ValueError(
                    f"values [{lo}, {hi}] out of range for RNTuple field {spec!r} ([{info.min}, {info.max}])"
                )
        return _np.ascontiguousarray(arr, dtype=target_dt)
    # Floating target (f32/f64)
    if arr.dtype.kind == "b":
        raise TypeError(f"cannot pack bool array into floating RNTuple field {spec!r}")
    return _np.ascontiguousarray(arr, dtype=target_dt)


def _pack_scalar_sequence(items: list[Any], spec: str, target_dt: _np.dtype[Any]) -> _np.ndarray:
    if not items:
        return _np.empty(0, dtype=target_dt)
    if any(x is None for x in items):
        raise ValueError(f"unexpected None value in non-optional RNTuple field {spec!r}")
    if spec == "bool":
        if not all(isinstance(x, (bool, _np.bool_)) for x in items):
            raise TypeError(f"expected bool values for RNTuple field 'bool'")
        return _np.asarray(items, dtype=bool)
    if target_dt.kind in ("i", "u"):
        info = _np.iinfo(target_dt)
        for x in items:
            if isinstance(x, bool) or not isinstance(x, (int, _np.integer)):
                raise TypeError(
                    f"expected integer values for RNTuple field {spec!r}, got {type(x).__name__}"
                )
            iv = int(x)
            if iv < info.min or iv > info.max:
                raise ValueError(
                    f"value {iv} out of range for RNTuple field {spec!r} ([{info.min}, {info.max}])"
                )
        return _np.asarray(items, dtype=target_dt)
    for x in items:
        if isinstance(x, bool) or not isinstance(x, (int, float, _np.integer, _np.floating)):
            raise TypeError(
                f"expected numeric values for RNTuple field {spec!r}, got {type(x).__name__}"
            )
    return _np.asarray(items, dtype=target_dt)


def _pack_rntuple_for_spec(col: Any, spec: Any) -> tuple[Any, ...]:
    """Pack a columnar batch against an explicit RNTuple field specification."""
    canon = _canonical_field_spec(spec)
    if isinstance(canon, tuple) and canon[0] == "encoded":
        return _pack_rntuple_for_spec(col, canon[1])

    mod = type(col).__module__
    if mod.startswith("polars"):
        return _pack_arrow_for_spec(col.to_arrow(), canon)
    if mod.startswith("awkward"):
        import awkward as ak

        return _pack_arrow_for_spec(ak.to_arrow(col), canon)
    if mod.startswith("pyarrow"):
        return _pack_arrow_for_spec(col, canon)

    if isinstance(canon, tuple) and canon[0] == "optional":
        inner_spec = canon[1]
        if isinstance(col, _np.ndarray):
            if col.dtype == _np.dtype(object):
                items = col.tolist()
                valid = _np.array([x is not None for x in items], dtype=bool)
                held: Any = [x for x in items if x is not None]
            else:
                valid = _np.ones(len(col), dtype=bool)
                held = col
            return ("optional", valid, _pack_rntuple_for_spec(held, inner_spec))
        if isinstance(col, (JaggedArray, NestedArray)):
            valid = _np.ones(len(col), dtype=bool)
            return ("optional", valid, _pack_rntuple_for_spec(col, inner_spec))
        if isinstance(col, Sequence) and not isinstance(col, (str, bytes, bytearray)):
            items = list(col)
            valid = _np.array([x is not None for x in items], dtype=bool)
            held = [x for x in items if x is not None]
            return ("optional", valid, _pack_rntuple_for_spec(held, inner_spec))
        raise TypeError(f"unsupported column type {type(col).__name__} for optional field {spec!r}")

    if isinstance(canon, tuple) and canon[0] in ("vector", "rvec"):
        inner_spec = canon[1]
        if isinstance(col, JaggedArray):
            offs = _np.ascontiguousarray(col.offsets, dtype=_np.int64)
            return ("collection", offs, _pack_rntuple_for_spec(col.values, inner_spec))
        if isinstance(col, NestedArray):
            if col.depth == 0:
                raise ValueError("empty NestedArray has depth 0")
            offs = _np.ascontiguousarray(col.offsets[0], dtype=_np.int64)
            inner_obj: Any = col.values if col.depth == 1 else NestedArray(col.offsets[1:], col.values)
            return ("collection", offs, _pack_rntuple_for_spec(inner_obj, inner_spec))
        if isinstance(col, _np.ndarray):
            if col.ndim == 2:
                n_rows, width = int(col.shape[0]), int(col.shape[1])
                offs = _np.arange(0, (n_rows + 1) * width, width, dtype=_np.int64)
                return ("collection", offs, _pack_rntuple_for_spec(col.reshape(-1), inner_spec))
            if col.ndim == 1 and col.size == 0:
                return ("collection", _np.zeros(1, dtype=_np.int64), _pack_rntuple_for_spec([], inner_spec))
            raise TypeError(f"cannot pack {col.ndim}D ndarray into collection field {spec!r}")
        if isinstance(col, Sequence) and not isinstance(col, (str, bytes, bytearray)):
            items = list(col)
            offs = _np.zeros(len(items) + 1, dtype=_np.int64)
            flat_items: list[Any] = []
            for i, row in enumerate(items):
                if row is None:
                    raise ValueError(f"unexpected None row in non-optional collection field {spec!r}")
                if isinstance(row, (str, bytes, bytearray)) or not isinstance(row, (Sequence, _np.ndarray, JaggedArray, NestedArray)):
                    raise TypeError(
                        f"expected sequence element in collection field {spec!r}, got {type(row).__name__}"
                    )
                r = row.tolist() if isinstance(row, _np.ndarray) else list(row)
                flat_items.extend(r)
                offs[i + 1] = len(flat_items)
            return ("collection", offs, _pack_rntuple_for_spec(flat_items, inner_spec))
        raise TypeError(f"unsupported column type {type(col).__name__} for collection field {spec!r}")

    if isinstance(canon, tuple) and canon[0] == "array":
        size = int(canon[1])
        inner_spec = canon[2]
        if isinstance(col, _np.ndarray):
            if col.ndim >= 2:
                if int(col.shape[1]) != size:
                    raise ValueError(f"array field {spec!r} expects width {size}, got {col.shape[1]}")
                flat_arr = _np.ascontiguousarray(col).reshape((col.shape[0] * size, *col.shape[2:]))
                return ("array", size, _pack_rntuple_for_spec(flat_arr, inner_spec))
            if col.ndim == 1 and col.size == 0:
                return ("array", size, _pack_rntuple_for_spec([], inner_spec))
            raise ValueError(f"array field {spec!r} expects 2D+ array, got {col.ndim}D")
        if isinstance(col, Sequence) and not isinstance(col, (str, bytes, bytearray)):
            items = list(col)
            flat_items = []
            for row in items:
                if row is None:
                    raise ValueError(f"unexpected None row in non-optional array field {spec!r}")
                if isinstance(row, (str, bytes, bytearray)) or not isinstance(row, (Sequence, _np.ndarray)):
                    raise TypeError(
                        f"expected fixed-size sequence for array field {spec!r}, got {type(row).__name__}"
                    )
                r = row.tolist() if isinstance(row, _np.ndarray) else list(row)
                if len(r) != size:
                    raise ValueError(f"array field {spec!r} expects length {size}, got {len(r)}")
                flat_items.extend(r)
            return ("array", size, _pack_rntuple_for_spec(flat_items, inner_spec))
        raise TypeError(f"unsupported column type {type(col).__name__} for array field {spec!r}")

    if isinstance(canon, tuple) and canon[0] == "record":
        sub_specs = canon[2]
        if isinstance(col, Mapping):
            sub_data = []
            n_rows: int | None = None
            for fname, fspec in sub_specs:
                if fname not in col:
                    raise ValueError(f"missing record field {fname!r}")
                sub_col = col[fname]
                sub_len = len(sub_col)
                if n_rows is None:
                    n_rows = sub_len
                elif sub_len != n_rows:
                    raise ValueError(f"record field {fname!r} length {sub_len} != {n_rows}")
                sub_data.append((fname, _pack_rntuple_for_spec(sub_col, fspec)))
            return ("record", n_rows or 0, sub_data)
        if isinstance(col, Sequence) and not isinstance(col, (str, bytes, bytearray)):
            items = list(col)
            sub_cols: list[list[Any]] = [[] for _ in sub_specs]
            for row in items:
                if isinstance(row, Mapping):
                    for idx, (fname, _) in enumerate(sub_specs):
                        if fname not in row:
                            raise ValueError(f"missing record field {fname!r}")
                        sub_cols[idx].append(row[fname])
                elif isinstance(row, Sequence) and not isinstance(row, (str, bytes, bytearray)):
                    if len(row) != len(sub_specs):
                        raise ValueError(f"record expects {len(sub_specs)} fields, got {len(row)}")
                    for idx, val in enumerate(row):
                        sub_cols[idx].append(val)
                else:
                    raise TypeError(
                        f"expected dict or sequence for record entry, got {type(row).__name__}"
                    )
            sub_data = [
                (fname, _pack_rntuple_for_spec(sub_cols[idx], fspec))
                for idx, (fname, fspec) in enumerate(sub_specs)
            ]
            return ("record", len(items), sub_data)
        raise TypeError(f"unsupported column type {type(col).__name__} for record field {spec!r}")

    if canon == "string":
        if isinstance(col, _np.ndarray):
            if col.ndim != 1:
                raise ValueError(f"expected 1D array for 'string' field, got {col.ndim}D")
            if col.size == 0:
                return ("strings", [])
            if col.dtype.kind == "U":
                return ("strings", col.tolist())
            if col.dtype.kind == "S":
                return ("strings", [b.decode("utf-8") for b in col.tolist()])
            if col.dtype == _np.dtype(object):
                col = col.tolist()
            else:
                raise TypeError(f"cannot pack array of dtype {col.dtype} into 'string' field")
        if isinstance(col, Sequence) and not isinstance(col, (str, bytes, bytearray)):
            items = list(col)
            for x in items:
                if x is None:
                    raise ValueError("unexpected None value in non-optional 'string' field")
                if not isinstance(x, str):
                    raise TypeError(f"expected str values for 'string' field, got {type(x).__name__}")
            return ("strings", items)
        raise TypeError(f"unsupported column type {type(col).__name__} for 'string' field")

    target_dt = _RNTUPLE_SCALAR_DTYPES.get(canon)
    if target_dt is not None:
        if isinstance(col, _np.ndarray):
            return ("values", _coerce_scalar_ndarray(col, canon, target_dt))
        if isinstance(col, Sequence) and not isinstance(col, (str, bytes, bytearray)):
            return ("values", _pack_scalar_sequence(list(col), canon, target_dt))
        raise TypeError(f"unsupported column type {type(col).__name__} for scalar field {spec!r}")

    raise ValueError(f"unsupported RNTuple field spec {spec!r}")


def _dtype_to_rntuple_type(dt: _np.dtype[Any]) -> str:
    mapping = {
        _np.dtype(bool): "bool",
        _np.dtype(_np.int8): "i8",
        _np.dtype(_np.uint8): "u8",
        _np.dtype(_np.int16): "i16",
        _np.dtype(_np.uint16): "u16",
        _np.dtype(_np.int32): "i32",
        _np.dtype(_np.uint32): "u32",
        _np.dtype(_np.int64): "i64",
        _np.dtype(_np.uint64): "u64",
        _np.dtype(_np.float32): "f32",
        _np.dtype(_np.float64): "f64",
    }
    if dt in mapping:
        return mapping[dt]
    raise TypeError(f"unsupported NumPy dtype for RNTuple: {dt}")


def _infer_and_pack_rntuple(col: Any) -> tuple[Any, tuple[Any, ...]]:
    """Infer an RNTuple FieldSpec and pack a columnar batch from NumPy, PyArrow, Awkward, Polars, or Python lists."""
    mod = type(col).__module__
    if mod.startswith("polars"):
        return _infer_and_pack_rntuple(col.to_arrow())
    if mod.startswith("awkward"):
        import awkward as ak

        return _infer_and_pack_rntuple(ak.to_arrow(col))
    if mod.startswith("pyarrow"):
        import pyarrow as pa

        if isinstance(col, pa.ChunkedArray):
            col = col.combine_chunks()
        t = col.type
        if pa.types.is_string(t) or pa.types.is_large_string(t):
            if col.null_count > 0:
                valid = _np.ascontiguousarray(~col.is_null().to_numpy(zero_copy_only=False), dtype=bool)
                held = [s for s in col.to_pylist() if s is not None]
                return ("optional", "string"), ("optional", valid, ("strings", held))
            return "string", ("strings", col.to_pylist())
        if pa.types.is_list(t) or pa.types.is_large_list(t):
            offs = _np.ascontiguousarray(col.offsets.to_numpy(zero_copy_only=False), dtype=_np.int64)
            base = int(offs[0]) if offs.size > 0 else 0
            end = int(offs[-1]) if offs.size > 0 else 0
            if base != 0:
                offs = offs - base
            vals = col.values.slice(base, end - base) if base != 0 or end != len(col.values) else col.values
            inner_spec, inner_data = _infer_and_pack_rntuple(vals)
            return ("vector", inner_spec), ("collection", offs, inner_data)
        if pa.types.is_fixed_size_list(t):
            vals = col.values
            if col.offset != 0 or len(vals) != len(col) * t.list_size:
                vals = vals.slice(col.offset * t.list_size, len(col) * t.list_size)
            inner_spec, inner_data = _infer_and_pack_rntuple(vals)
            return ("array", t.list_size, inner_spec), ("array", t.list_size, inner_data)
        if pa.types.is_struct(t):
            sub_specs = []
            sub_data = []
            for idx in range(t.num_fields):
                f = t.field(idx)
                fs, fd = _infer_and_pack_rntuple(col.field(idx))
                sub_specs.append((f.name, fs))
                sub_data.append((f.name, fd))
            return ("record", "", sub_specs), ("record", len(col), sub_data)
        if col.null_count > 0:
            valid = _np.ascontiguousarray(~col.is_null().to_numpy(zero_copy_only=False), dtype=bool)
            held_arr = _np.ascontiguousarray(col.drop_null().to_numpy(zero_copy_only=False))
            dt_name = _dtype_to_rntuple_type(held_arr.dtype)
            return ("optional", dt_name), ("optional", valid, ("values", held_arr))
        arr = _np.ascontiguousarray(col.to_numpy(zero_copy_only=False))
        return _dtype_to_rntuple_type(arr.dtype), ("values", arr)
    if isinstance(col, JaggedArray):
        vals = _np.ascontiguousarray(col.values)
        offs = _np.ascontiguousarray(col.offsets, dtype=_np.int64)
        return ("vector", _dtype_to_rntuple_type(vals.dtype)), ("collection", offs, ("values", vals))
    if isinstance(col, NestedArray):
        vals = _np.ascontiguousarray(col.values)
        spec: Any = _dtype_to_rntuple_type(vals.dtype)
        data: tuple[Any, ...] = ("values", vals)
        for offs in reversed(col.offsets):
            o = _np.ascontiguousarray(offs, dtype=_np.int64)
            spec = ("vector", spec)
            data = ("collection", o, data)
        return spec, data
    if isinstance(col, _np.ndarray):
        if col.ndim == 1:
            if col.dtype.kind in ("U", "S"):
                return "string", ("strings", col.tolist())
            arr = _np.ascontiguousarray(col)
            return _dtype_to_rntuple_type(arr.dtype), ("values", arr)
        if col.ndim == 2:
            arr = _np.ascontiguousarray(col).reshape(-1)
            dt = _dtype_to_rntuple_type(arr.dtype)
            return ("array", int(col.shape[1]), dt), ("array", int(col.shape[1]), ("values", arr))
        raise ValueError(f"unsupported NumPy ndarray dimension {col.ndim} for RNTuple field")
    if isinstance(col, Sequence):
        items = list(col)
        if not items:
            return "f64", ("values", _np.empty(0, dtype=_np.float64))
        if any(x is None for x in items):
            valid = _np.array([x is not None for x in items], dtype=bool)
            held = [x for x in items if x is not None]
            inner_spec, inner_data = _infer_and_pack_rntuple(held)
            return ("optional", inner_spec), ("optional", valid, inner_data)
        first = items[0]
        if isinstance(first, str):
            return "string", ("strings", items)
        if isinstance(first, dict):
            keys = list(first.keys())
            sub_specs, sub_data = [], []
            for k in keys:
                fs, fd = _infer_and_pack_rntuple([row[k] for row in items])
                sub_specs.append((k, fs))
                sub_data.append((k, fd))
            return ("record", "", sub_specs), ("record", len(items), sub_data)
        if isinstance(first, (list, tuple, _np.ndarray)):
            offs = _np.zeros(len(items) + 1, dtype=_np.int64)
            flat_items: list[Any] = []
            for i, row in enumerate(items):
                r = list(row)
                flat_items.extend(r)
                offs[i + 1] = len(flat_items)
            inner_spec, inner_data = _infer_and_pack_rntuple(flat_items)
            return ("vector", inner_spec), ("collection", offs, inner_data)
        arr = _np.ascontiguousarray(items)
        return _dtype_to_rntuple_type(arr.dtype), ("values", arr)
    raise TypeError(f"unsupported RNTuple column type: {type(col).__name__}")


def _normalize_rntuple_columns(data: Any) -> dict[str, Any]:
    mod = type(data).__module__
    if mod.startswith("pyarrow"):
        return {name: data.column(name) for name in data.column_names}
    if mod.startswith("polars"):
        return {name: data[name] for name in data.columns}
    if isinstance(data, Mapping):
        return dict(data)
    raise TypeError("expected a dict/mapping of columns, a pyarrow.Table, or a polars.DataFrame")


def _hist_to_eff_tuple(h: Histogram) -> tuple[Any, ...]:
    axes_specs: list[Any] = []
    for a in h.axes[: h.dimension]:
        if a.variable_edges:
            axes_specs.append(a.edges.tolist())
        else:
            axes_specs.append((a.bins, a.min, a.max))
    sumw2 = h.sumw2.tolist() if h.sumw2.size > 0 else None
    return (h.class_name, h.name, h.title, axes_specs, h.contents.tolist(), sumw2, h.entries, True)


def _normalize_profile_axes(axes: Any) -> list[Any]:
    # Single 1D fixed axis: (bins, min, max)
    if (
        isinstance(axes, tuple)
        and len(axes) == 3
        and isinstance(axes[0], int)
        and not isinstance(axes[0], bool)
        and isinstance(axes[1], (int, float))
        and isinstance(axes[2], (int, float))
    ):
        return [axes]
    # Single 1D variable axis: [e0, e1, ...]
    if (
        isinstance(axes, (list, _np.ndarray))
        and len(axes) >= 2
        and all(isinstance(x, (int, float, _np.number)) and not isinstance(x, bool) for x in axes)
    ):
        return [[float(x) for x in axes]]
    return list(axes)


def _flatten_grid_values(data: Any, dim: int) -> list[float]:
    arr = _np.asarray(data, dtype=_np.float64)
    if dim == 2 and arr.ndim == 2:
        arr = arr.T.reshape(-1)
    elif dim == 3 and arr.ndim == 3:
        arr = arr.transpose(2, 1, 0).reshape(-1)
    else:
        arr = arr.reshape(-1)
    return arr.tolist()


class _BaseWriter:
    _inner: Any

    def __enter__(self) -> Any:
        return self

    def __exit__(self, exc_type: Any, _exc: Any, _tb: Any) -> None:
        if exc_type is None:
            self.finish()

    def mkdir(self, path: str) -> None:
        self._inner.mkdir(path)

    def write_histogram(
        self,
        directory: str,
        name: str,
        axes: Sequence[Any],
        values: Any,
        *,
        variances: Any = None,
        title: str = "",
        cls: str | None = None,
        entries: float | None = None,
        with_flows: bool = False,
        x_title: str | None = None,
        y_title: str | None = None,
        z_title: str | None = None,
        labels: Sequence[Sequence[tuple[int, str]]] | None = None,
    ) -> None:
        axes_list = list(axes)
        dim = len(axes_list)
        class_name = cls or f"TH{dim}D"
        vals = _flatten_grid_values(values, dim)
        sumw2 = _flatten_grid_values(variances, dim) if variances is not None else None
        lbls: list[list[tuple[int, str]]] | None = None
        if labels is not None:
            lbls = [[], [], []]
            for i, axis_labels in enumerate(labels[:3]):
                lbls[i] = [(int(b), str(s)) for b, s in axis_labels]
        self._inner.write_histogram(
            directory,
            class_name,
            name,
            title,
            axes_list,
            vals,
            sumw2,
            entries,
            with_flows,
            x_title,
            y_title,
            z_title,
            lbls,
        )

    def write_profile(
        self,
        directory: str,
        name: str,
        axes: Any,
        contents: Any,
        sumw2: Any,
        bin_entries: Any,
        *,
        title: str = "",
        bin_sumw2: Any = None,
        error_mode: str | None = None,
        min: float | None = None,
        max: float | None = None,
        entries: float | None = None,
        x_title: str | None = None,
        y_title: str | None = None,
        z_title: str | None = None,
        labels: Sequence[Sequence[tuple[int, str]]] | None = None,
    ) -> None:
        """Write a 1D ``TProfile``, 2D ``TProfile2D``, or 3D ``TProfile3D``.

        ``axes`` may be a single 1D axis spec (``(bins, min, max)`` or ``[e0, e1, ...]``)
        or a sequence of 1, 2, or 3 axis specs.
        """
        axes_list = _normalize_profile_axes(axes)
        dim = len(axes_list)
        lbls: list[list[tuple[int, str]]] | None = None
        if labels is not None:
            lbls = [[], [], []]
            for i, axis_labels in enumerate(labels[:3]):
                lbls[i] = [(int(b), str(s)) for b, s in axis_labels]
        self._inner.write_profile(
            directory,
            name,
            title,
            axes_list,
            _flatten_grid_values(contents, dim),
            _flatten_grid_values(sumw2, dim),
            _flatten_grid_values(bin_entries, dim),
            _flatten_grid_values(bin_sumw2, dim) if bin_sumw2 is not None else None,
            error_mode,
            min,
            max,
            entries,
            x_title,
            y_title,
            z_title,
            lbls,
        )

    def write_graph(
        self,
        directory: str,
        name: str,
        x: Sequence[float],
        y: Sequence[float],
        *,
        title: str = "",
        ex_low: Sequence[float] | None = None,
        ex_high: Sequence[float] | None = None,
        ey_low: Sequence[float] | None = None,
        ey_high: Sequence[float] | None = None,
    ) -> None:
        self._inner.write_graph(
            directory,
            name,
            title,
            list(x),
            list(y),
            list(ex_low) if ex_low is not None else None,
            list(ex_high) if ex_high is not None else None,
            list(ey_low) if ey_low is not None else None,
            list(ey_high) if ey_high is not None else None,
        )

    def write_efficiency(self, directory: str, efficiency: Efficiency, *, name: str | None = None) -> None:
        self._inner.write_efficiency(
            directory,
            name or efficiency.name,
            efficiency.title,
            _hist_to_eff_tuple(efficiency.passed),
            _hist_to_eff_tuple(efficiency.total),
            efficiency.statistic,
            efficiency.confidence_level,
            efficiency.beta_alpha,
            efficiency.beta_beta,
            efficiency.beta_bin_parameters,
            efficiency.weight,
            efficiency.uses_weights,
            efficiency.is_bayesian,
            efficiency.posterior_mode,
            efficiency.shortest_interval,
            efficiency.uses_bin_prior,
        )

    def write_parameter(self, directory: str, name: str, value: bool | int | float) -> None:
        self._inner.write_parameter(directory, name, value)

    def write_obj_string(self, directory: str, name: str, value: str) -> None:
        self._inner.write_obj_string(directory, name, value)

    def write_named(self, directory: str, name: str, title: str = "") -> None:
        self._inner.write_named(directory, name, title)

    def write_tree(self, directory: str, name: str, columns: Mapping[str, Any], *, title: str = "") -> None:
        encoded = [(col_name, _encode_tree_column(col)) for col_name, col in columns.items()]
        self._inner.write_tree(directory, name, encoded, title)

    def write_tree_stream(
        self,
        directory: str,
        name: str,
        schema: Mapping[str, Any] | Sequence[tuple[str, Any]],
        batches: Iterable[Mapping[str, Any] | Sequence[Any]],
        *,
        title: str = "",
    ) -> None:
        spec_list = list(schema.items()) if isinstance(schema, Mapping) else list(schema)
        names = [n for n, _ in spec_list]

        def _gen() -> Iterator[list[tuple[Any, ...]]]:
            for batch in batches:
                if isinstance(batch, Mapping):
                    yield [_encode_tree_column(batch[n]) for n in names]
                else:
                    yield [_encode_tree_column(c) for c in batch]

        self._inner.write_tree_stream(directory, name, spec_list, _gen(), title)

    def write_rntuple(
        self,
        directory: str,
        name: str,
        data: Any,
        *,
        schema: Mapping[str, Any] | Sequence[tuple[str, Any]] | None = None,
        description: str | None = None,
        compression: str | None = "zstd",
        level: int | None = None,
        page_size: int | None = None,
        cluster_entries: int | None = None,
        checksums: bool | None = None,
    ) -> None:
        cols = _normalize_rntuple_columns(data)
        fields_spec: list[tuple[str, Any]] = []
        packed: list[tuple[Any, ...]] = []
        schema_map = dict(schema) if isinstance(schema, Mapping) else (dict(schema) if schema is not None else {})
        unknown_schema = [k for k in schema_map if k not in cols]
        if unknown_schema:
            raise ValueError(f"schema names unknown column(s) not in data: {unknown_schema!r}")
        for fname, col in cols.items():
            if fname in schema_map:
                spec = schema_map[fname]
                packed_col = _pack_rntuple_for_spec(col, spec)
                fields_spec.append((fname, spec))
            else:
                inferred_spec, packed_col = _infer_and_pack_rntuple(col)
                fields_spec.append((fname, inferred_spec))
            packed.append(packed_col)
        self._inner.write_rntuple_stream(
            directory,
            name,
            fields_spec,
            [packed],
            description,
            compression,
            level,
            page_size,
            cluster_entries,
            checksums,
        )

    def finish(self) -> None:
        self._inner.finish()

    close = finish


class FileWriter(_BaseWriter):
    """Streaming 32-bit / 64-bit (>2 GiB) ROOT file writer."""

    def __init__(
        self,
        path: str | _os.PathLike[str],
        *,
        compression: str = "lz4",
        level: int | None = None,
        basket_size: int | None = None,
        large_file_threshold: int | None = None,
        time: int | None = None,
    ) -> None:
        self._inner = _ext._FileWriter(
            _os.fspath(path), compression, level, basket_size, large_file_threshold, time
        )


class FileUpdater(_BaseWriter):
    """Safe in-place ROOT ``UPDATE`` mode writer (validates before mutating; leaves untouched records verbatim)."""

    def __init__(
        self,
        path: str | _os.PathLike[str],
        *,
        compression: str = "lz4",
        level: int | None = None,
        basket_size: int | None = None,
        large_file_threshold: int | None = None,
        time: int | None = None,
    ) -> None:
        self._inner = _ext._FileUpdater(
            _os.fspath(path), compression, level, basket_size, large_file_threshold, time
        )


class RNTupleWriter:
    """Streaming standalone Format 1.0 ``ROOT::RNTuple`` writer."""

    def __init__(
        self,
        path: str | _os.PathLike[str],
        name: str,
        schema: Mapping[str, Any] | Sequence[tuple[str, Any]],
        *,
        description: str | None = None,
        compression: str | None = "zstd",
        level: int | None = None,
        page_size: int | None = None,
        cluster_entries: int | None = None,
        checksums: bool | None = None,
    ) -> None:
        fields = list(schema.items()) if isinstance(schema, Mapping) else list(schema)
        self._field_names = [n for n, _ in fields]
        self._field_specs = [(n, s) for n, s in fields]
        self._inner = _ext._RNTupleWriter(
            _os.fspath(path), name, fields, description, compression, level, page_size, cluster_entries, checksums
        )

    def __enter__(self) -> RNTupleWriter:
        return self

    def __exit__(self, exc_type: Any, _exc: Any, _tb: Any) -> None:
        if exc_type is None:
            self.finish()

    @property
    def entries(self) -> int:
        return self._inner.entries

    def fill(self, row: Mapping[str, Any] | Sequence[Any]) -> None:
        """Append one entry (mapping field names to values, or a sequence in schema order)."""
        vals = [row[n] for n in self._field_names] if isinstance(row, Mapping) else list(row)
        self._inner.fill(vals)

    def fill_batch(self, batch: Any) -> None:
        """Append a columnar batch (dict, ``pyarrow.Table``, or ``polars.DataFrame``) packed against the declared schema."""
        cols = _normalize_rntuple_columns(batch)
        packed = [_pack_rntuple_for_spec(cols[n], spec) for n, spec in self._field_specs]
        self._inner.fill_batch(packed)

    def commit_cluster(self) -> None:
        self._inner.commit_cluster()

    def commit_cluster_group(self) -> None:
        self._inner.commit_cluster_group()

    def finish(self) -> None:
        self._inner.finish()

    close = finish


def write_rntuple(
    path: str | _os.PathLike[str],
    name: str,
    data: Any,
    *,
    schema: Mapping[str, Any] | Sequence[tuple[str, Any]] | None = None,
    description: str | None = None,
    compression: str | None = "zstd",
    level: int | None = None,
    page_size: int | None = None,
    cluster_entries: int | None = None,
    checksums: bool | None = None,
) -> None:
    """Write a Format 1.0 ``ROOT::RNTuple`` file in one call from a dict, ``pyarrow.Table``, or ``polars.DataFrame``."""
    cols = _normalize_rntuple_columns(data)
    schema_map = dict(schema) if isinstance(schema, Mapping) else (dict(schema) if schema is not None else {})
    unknown_schema = [k for k in schema_map if k not in cols]
    if unknown_schema:
        raise ValueError(f"schema names unknown column(s) not in data: {unknown_schema!r}")
    fields_spec: list[tuple[str, Any]] = []
    packed: list[tuple[Any, ...]] = []
    for fname, col in cols.items():
        if fname in schema_map:
            spec = schema_map[fname]
            packed_col = _pack_rntuple_for_spec(col, spec)
            fields_spec.append((fname, spec))
        else:
            inferred_spec, packed_col = _infer_and_pack_rntuple(col)
            fields_spec.append((fname, inferred_spec))
        packed.append(packed_col)
    writer = _ext._RNTupleWriter(
        _os.fspath(path),
        name,
        fields_spec,
        description,
        compression,
        level,
        page_size,
        cluster_entries,
        checksums,
    )
    writer.fill_batch(packed)
    writer.finish()


__all__ = [
    "__version__",
    "Axis",
    "BranchInfo",
    "Category",
    "CategoryDiff",
    "ConvertReport",
    "DataColumn",
    "DataHist",
    "DataHistAxis",
    "DataSetData",
    "Dataset",
    "DatasetDiff",
    "Directory",
    "Efficiency",
    "FileUpdater",
    "FileWriter",
    "FitResult",
    "FormulaVar",
    "Graph",
    "HistPdf",
    "Histogram",
    "Histogram1D",
    "Histogram2D",
    "Histogram3D",
    "HypoTestInverterPoint",
    "HypoTestInverterResult",
    "HypoTestResult",
    "JaggedArray",
    "KeyInfo",
    "LazyTreeChain",
    "Matrix",
    "MergeReport",
    "ModelConfig",
    "NamedSet",
    "NdHistogram",
    "NestedArray",
    "Node",
    "NodeDiff",
    "Parameter",
    "Profile",
    "ProxyStatus",
    "RNTuple",
    "RNTupleChain",
    "RNTupleWriter",
    "ReadStats",
    "RootFile",
    "SamplingDistribution",
    "SnapshotDiff",
    "SparseHistogram",
    "Tree",
    "TreeChain",
    "Variable",
    "VariableDiff",
    "Vector",
    "Workspace",
    "WorkspaceDiff",
    "classify",
    "concatenate",
    "counted",
    "iterate",
    "merge",
    "open",
    "parquet_to_rntuple",
    "proxy_status",
    "resolve_url",
    "rntuple_to_parquet",
    "tree_to_rntuple",
    "tstring",
    "vector",
    "write_rntuple",
]
