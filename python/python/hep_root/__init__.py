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
import os as _os
import re as _re
import urllib.parse as _urlparse
import urllib.request as _urlrequest
from contextlib import contextmanager as _contextmanager, suppress as _suppress
from dataclasses import dataclass, field, replace as _dc_replace
from itertools import pairwise as _pairwise
from secrets import token_hex as _token_hex
from typing import Any, Callable, Iterable, Iterator, Mapping, NamedTuple, Self, Sequence

import numpy as _np

from . import _hep_root as _ext
from ._hep_root import __version__, classify
from .cli import _split_open_spec, _split_spec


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
    return _ext.proxy_status(proxy)


def resolve_url(url: str, *, door: str | None = None) -> dict[str, Any]:
    """Resolve a ``root://``, ``davs://``, ``https://``, or ``http://`` URL via WLCG CRIC doors."""
    return _ext.resolve_url(url, door)


# Both jagged array types store one or more offset arrays (outermost first) plus flat leaf values.


def _list_position(index: Any, length: int, class_name: str) -> int:
    if not isinstance(index, (int, _np.integer)) or isinstance(index, bool):
        raise TypeError(f"{class_name} indices must be integers or slices, not {type(index).__name__}")
    position = int(index) + (length if index < 0 else 0)
    if not 0 <= position < length:
        raise IndexError(position)
    return position


def _slice_lists(
    offsets: Sequence[_np.ndarray], values: _np.ndarray, start: int, stop: int
) -> tuple[list[_np.ndarray], _np.ndarray]:
    """Slice outermost rows ``start..stop``, rebasing offsets at every level to start at zero."""
    if start >= stop:
        return [_np.zeros(1, dtype=_np.int64) for _ in offsets], values[:0]
    sliced = []
    for level in offsets:
        first, last = int(level[start]), int(level[stop])
        sliced.append(_np.asarray(level[start : stop + 1], dtype=_np.int64) - first)
        start, stop = first, last
    return sliced, values[start:stop]


def _split_rows(offsets: _np.ndarray, items: Any) -> list[Any]:
    return [items[start:stop] for start, stop in _pairwise(offsets.tolist())]


def _arrow_lists(offsets: Sequence[_np.ndarray], values: Any) -> Any:
    import pyarrow as pa

    for level in reversed(offsets):
        values = pa.LargeListArray.from_arrays(pa.array(level, type=pa.int64()), values)
    return values


def _awkward_lists(offsets: Sequence[_np.ndarray], values: _np.ndarray) -> Any:
    import awkward as ak

    layout = ak.contents.NumpyArray(values)
    for level in reversed(offsets):
        layout = ak.contents.ListOffsetArray(ak.index.Index64(level), layout)
    return ak.Array(layout)


@dataclass(frozen=True, slots=True)
class JaggedArray:
    """1D variable-length numeric array: ``int64`` ``offsets`` (length ``n + 1``) + flat ``values``."""

    offsets: _np.ndarray
    values: _np.ndarray

    def __len__(self) -> int:
        return max(0, len(self.offsets) - 1)

    def __getitem__(self, index: int | slice) -> Any:
        if not isinstance(index, slice):
            position = _list_position(index, len(self), "JaggedArray")
            return self.values[int(self.offsets[position]) : int(self.offsets[position + 1])]
        start, stop, step = index.indices(len(self))
        if step == 1:
            (offsets,), values = _slice_lists([self.offsets], self.values, start, stop)
            return JaggedArray(offsets, values)
        rows = [self[i] for i in range(start, stop, step)]
        offsets = _np.cumsum([0, *map(len, rows)], dtype=_np.int64)
        return JaggedArray(offsets, _np.concatenate([self.values[:0], *rows]))

    def __iter__(self) -> Iterator[_np.ndarray]:
        return (self.values[start:stop] for start, stop in _pairwise(self.offsets.tolist()))

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, JaggedArray):
            return NotImplemented
        return _np.array_equal(self.offsets, other.offsets) and _np.array_equal(self.values, other.values)

    def to_list(self) -> list[list[Any]]:
        return _split_rows(self.offsets, self.values.tolist())

    def to_arrow(self) -> Any:
        import pyarrow as pa

        return _arrow_lists([self.offsets], pa.array(self.values))

    def to_awkward(self) -> Any:
        return _awkward_lists([self.offsets], self.values)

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

    def __getitem__(self, index: int | slice) -> Any:
        if isinstance(index, slice):
            start, stop, step = index.indices(len(self))
            if step == 1 and self.offsets:
                return NestedArray(*_slice_lists(self.offsets, self.values, start, stop))
            return [self[i] for i in range(start, stop, step)]
        position = _list_position(index, len(self), "NestedArray")
        outer, *inner = self.offsets
        start, stop = int(outer[position]), int(outer[position + 1])
        if not inner:
            return self.values[start:stop]
        offsets, values = _slice_lists(inner, self.values, start, stop)
        return JaggedArray(offsets[0], values) if len(offsets) == 1 else NestedArray(offsets, values)

    def __iter__(self) -> Iterator[Any]:
        return (self[i] for i in range(len(self)))

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, NestedArray):
            return NotImplemented
        return (
            len(self.offsets) == len(other.offsets)
            and all(map(_np.array_equal, self.offsets, other.offsets))
            and _np.array_equal(self.values, other.values)
        )

    def to_list(self) -> list[Any]:
        rows = self.values.tolist()
        for level in reversed(self.offsets):
            rows = _split_rows(level, rows)
        return rows

    def to_arrow(self) -> Any:
        import pyarrow as pa

        return _arrow_lists(self.offsets, pa.array(self.values))

    def to_awkward(self) -> Any:
        return _awkward_lists(self.offsets, self.values)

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
        return _by_name(self.final_parameters, name)

    def correlation_between(self, a: str, b: str) -> float | None:
        names = [v.name for v in self.final_parameters]
        if a not in names or b not in names or self.correlation.ndim != 2:
            return None
        return float(self.correlation[names.index(a), names.index(b)])

    def to_dict(self) -> dict[str, Any]:
        def plain(value: Any) -> Any:
            if isinstance(value, _np.ndarray):
                return value.tolist()
            if isinstance(value, list):
                return [item.__dict__ if isinstance(item, Variable) else item for item in value]
            return value

        return {name: plain(value) for name, value in self.__dict__.items()}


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
        return _by_name(self.columns, name)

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
        return not any(self.__dict__.values())


def _by_name(items: Iterable[Any], name: str) -> Any:
    return next((item for item in items if item.name == name), None)


def _same(a: Any, b: Any, *attributes: str) -> bool:
    """Whether these attributes are equal, with NaN equal to NaN."""

    def same_value(x: Any, y: Any) -> bool:
        if isinstance(x, _np.ndarray) and isinstance(y, _np.ndarray):
            return _np.array_equal(x, y, equal_nan=True)
        if x is None or y is None:
            return x is y
        return bool(x == y or (x != x and y != y))

    return all(same_value(getattr(a, name), getattr(b, name)) for name in attributes)


def _diff_variable(old: Variable, new: Variable) -> VariableDiff | None:
    changes = {
        "value_changed": not _same(old, new, "value"),
        "error_changed": not _same(old, new, "error", "has_error", "error_low", "error_high", "has_asym_error"),
        "range_changed": not _same(old, new, "min", "max"),
        "constant_changed": old.constant != new.constant,
    }
    return VariableDiff(name=old.name, old=old, new=new, **changes) if any(changes.values()) else None


def _diff_category(old: Category, new: Category) -> CategoryDiff | None:
    changes = {"states_changed": old.states != new.states, "index_changed": old.index != new.index}
    return CategoryDiff(name=old.name, old=old, new=new, **changes) if any(changes.values()) else None


def _diff_node(old: Node, new: Node) -> NodeDiff | None:
    if old.class_name == new.class_name:
        return None
    return NodeDiff(name=old.name, old_class=old.class_name, new_class=new.class_name)


def _diff_snapshot(old: NamedSet, new: NamedSet) -> SnapshotDiff | None:
    old_members, new_members = set(old.members), set(new.members)
    changes = {
        "members_added": [member for member in new.members if member not in old_members],
        "members_removed": [member for member in old.members if member not in new_members],
        "variables_changed": _diff_by_name(old.variables, new.variables, _diff_variable)[2],
    }
    return SnapshotDiff(name=old.name, **changes) if any(changes.values()) else None


def _diff_by_name(old: list[Any], new: list[Any], compare: Callable[[Any, Any], Any]) -> tuple[list[Any], ...]:
    """Return ``(added, removed, changed)`` by name, calling ``compare`` on matched pairs."""
    old_names = {item.name for item in old}
    new_items = {item.name: item for item in new}
    added = [item for item in new if item.name not in old_names]
    removed = [item for item in old if item.name not in new_items]
    compared = [compare(item, new_items[item.name]) for item in old if item.name in new_items]
    return added, removed, [diff for diff in compared if diff is not None]


def _same_data_hist(a: DataHist | None, b: DataHist | None) -> bool:
    if a is None or b is None:
        return a is b
    return (
        _same(a, b, "name", "weights", "sumw2", "errors_low", "errors_high", "bin_volumes", "sum_entries")
        and len(a.axes) == len(b.axes)
        and all(
            _same(x, y, "kind", "name", "bins", "min", "max", "edges", "uniform", "states")
            for x, y in zip(a.axes, b.axes)
        )
    )


def _same_data_set(a: DataSetData | None, b: DataSetData | None) -> bool:
    if a is None or b is None:
        return a is b
    return (
        _same(a, b, "name", "store_class", "entries", "sum_entries", "weight_variable")
        and _same(a, b, "weights", "weight_errors_low", "weight_errors_high")
        and len(a.columns) == len(b.columns)
        and all(_same(x, y, "kind", "name", "values", "states", "indices") for x, y in zip(a.columns, b.columns))
    )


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
        found = _by_name((*self.nodes, *self.generic_objects, *self.datasets, *self.embedded_datasets), name)
        return None if found is None else found.class_name

    def variable(self, name: str) -> Variable | None:
        return _by_name(self.variables, name)

    def data_hist(self, name: str) -> DataHist | None:
        return _by_name(self.data_hists, name)

    def data_set(self, name: str) -> DataSetData | None:
        return _by_name(self.data_sets, name)

    def hist_pdf(self, name: str) -> HistPdf | None:
        return _by_name(self.hist_pdfs, name)

    def formula(self, name: str) -> FormulaVar | None:
        return _by_name(self.formulas, name)

    def model_config(self, name: str) -> ModelConfig | None:
        return _by_name(self.model_configs, name)

    def hypo_test_result(self, name: str) -> HypoTestResult | None:
        return _by_name(self.hypo_test_results, name)

    def hypo_test_inverter_result(self, name: str) -> HypoTestInverterResult | None:
        return _by_name(self.hypo_test_inverter_results, name)

    def diff(self, other: Workspace) -> WorkspaceDiff:
        """Compare ``self`` (baseline) against ``other`` (modified), matching ``hep_root::Workspace::diff``."""

        def diff_dataset(old: Dataset, new: Dataset) -> DatasetDiff | None:
            unchanged = (
                _same(old, new, "class_name", "entries", "sum_entries", "weight_variable")
                and _same_data_hist(self.data_hist(old.name), other.data_hist(old.name))
                and _same_data_set(self.data_set(old.name), other.data_set(old.name))
            )
            return None if unchanged else DatasetDiff(name=old.name, old=old, new=new)

        return WorkspaceDiff(
            *_diff_by_name(self.variables, other.variables, _diff_variable),
            *_diff_by_name(self.categories, other.categories, _diff_category),
            *_diff_by_name(self.nodes, other.nodes, _diff_node),
            *_diff_by_name(self.datasets, other.datasets, diff_dataset),
            *_diff_by_name(self.snapshots, other.snapshots, _diff_snapshot),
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
    # Bin index along x varies fastest (transpose from ROOT's x-major flat layout).
    grid = flat.reshape([axis.bins + 2 for axis in reversed(axes[:dim])]).T
    return grid if flow else grid[(slice(1, -1),) * dim]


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

    def _bins(self, axis: int, bins: Any, flow: bool) -> tuple[int, int] | None:
        """Resolve an inclusive bin range for ``axis``, defaulting to all bins, or ``None`` if out of dimension."""
        if axis >= self.dimension:
            return None
        if bins is None:
            count = self.axes[axis].bins
            return (0, count + 1) if flow else (1, count)
        first, last = bins
        return int(first), int(last)

    def integral_and_error(
        self,
        x_bins: int | tuple[int, int] | None = None,
        y_bins: int | tuple[int, int] | None = None,
        z_bins: tuple[int, int] | None = None,
        *,
        flow: bool = False,
    ) -> tuple[float, float]:
        """Return ``(integral, error)`` over the inclusive 1-based bin range(s), matching ROOT's ``IntegralAndError``."""
        if self.dimension == 1 and isinstance(x_bins, int) and not isinstance(x_bins, bool):
            x_bins = (x_bins, self.axes[0].bins if y_bins is None else int(y_bins))  # type: ignore[arg-type]
        ranges = [self._bins(axis, bins, flow) for axis, bins in enumerate((x_bins, y_bins, z_bins))]
        return _ext.hist_integral_and_error(self, *ranges)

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
        return _ext.hist_mean_std(self)[0]

    def std_dev(self) -> float:
        """Standard deviation of a 1D histogram, matching ROOT's ``TH1::GetStdDev``."""
        return _ext.hist_mean_std(self)[1]

    def rebin(self, group: int) -> Histogram1D:
        """Merge consecutive groups of ``group`` in-range bins, matching ROOT's ``TH1::Rebin``."""
        return _ext.hist_rebin(self, int(group))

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
        return _ext.hist_project(self, "x", self._bins(1, y_bins, flow), self._bins(2, z_bins, flow))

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
        return _ext.hist_project(self, "y", self._bins(0, x_bins, flow), self._bins(2, z_bins, flow))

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
        return _ext.hist_project(self, "z", self._bins(0, x_bins, flow), self._bins(1, y_bins, flow))

    def project_xy(
        self,
        z_bins: tuple[int, int] | None = None,
        *,
        flow: bool = False,
    ) -> Histogram2D:
        """Project a 3D histogram onto its ``(x, y)`` plane."""
        if self.dimension != 3:
            raise ValueError("project_xy() requires a 3D histogram")
        return _ext.hist_project(self, "xy", self._bins(2, z_bins, flow))

    def to_hist(self) -> Any:
        """Convert to a Scikit-HEP ``hist.Hist`` object (requires optional ``hist``)."""
        try:
            import hist as _hist
        except ImportError as exc:
            raise ImportError("Histogram.to_hist() requires hist: pip install hist") from exc

        hist_axes = []
        for axis, letter in zip(self.axes[: self.dimension], "xyz"):
            name = axis.name or letter
            label = axis.title or name
            if axis.variable_edges:
                hist_axes.append(_hist.axis.Variable(axis.edges, name=name, label=label))
            else:
                hist_axes.append(_hist.axis.Regular(axis.bins, axis.min, axis.max, name=name, label=label))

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
# From the extension's tagged tuples to arrays of the chosen library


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

# Libraries that accept Arrow-style contiguous UTF-8 string buffers plus offsets.
_ARROW_BASED = ("arrow", "ak", "polars")


def _normalize_library(library: str) -> str:
    known = _LIBRARY_ALIASES.get(library.lower()) if isinstance(library, str) else None
    if known is None:
        raise ValueError(f"unsupported library {library!r} (expected 'np', 'arrow', 'ak', 'polars', 'pd', or 'py')")
    return known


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
    wanted = slice(start if entry_start is None else entry_start, stop if entry_stop is None else entry_stop)
    first, last, _ = wanted.indices(max(0, int(n_entries)))
    return first, max(first, last)


def _batch_ranges(start: int, stop: int, step_size: int) -> Iterator[tuple[int, int]]:
    step = max(1, int(step_size))
    return ((first, min(first + step, stop)) for first in range(start, stop, step))


def _refuse_cycles(rows: list[Any]) -> list[Any]:
    """Reject cyclic Python dicts/lists before passing them to Awkward, Arrow, or Polars (which recurse infinitely)."""
    if _ext.contains_itself(rows):
        raise ValueError("these objects refer back to themselves; read them with library='py', 'np' or 'pd'")
    return rows


def _from_values(values: Any, lib: str) -> Any:
    """Convert a NumPy array or Python list into the target ``lib`` column type."""
    if lib == "np":
        return values
    if lib == "py":
        return values.tolist() if isinstance(values, _np.ndarray) else values
    if lib == "arrow":
        import pyarrow as pa

        return pa.array(values)
    if lib == "ak":
        import awkward as ak

        return ak.from_numpy(values) if isinstance(values, _np.ndarray) else ak.Array(values)
    if lib == "pd":
        import pandas as pd

        return pd.Series(values)
    import polars as pl

    return pl.Series(values=values)


def _from_lists(lists: JaggedArray | NestedArray, lib: str) -> Any:
    if lib == "np":
        return lists
    if lib == "ak":
        return lists.to_awkward()
    if lib in _ARROW_BASED:
        return _from_arrow(lists.to_arrow(), lib)
    return _from_values(lists.to_list(), lib)


def _from_arrow(array: Any, lib: str) -> Any:
    if lib == "ak":
        import awkward as ak

        return ak.from_arrow(array)
    if lib == "polars":
        import polars as pl

        return pl.from_arrow(array)
    return array


def _arrow_strings(offsets: _np.ndarray, raw: bytes) -> Any:
    import pyarrow as pa

    buffers = [None, pa.py_buffer(offsets), pa.py_buffer(raw)]
    return pa.Array.from_buffers(pa.large_string(), max(0, len(offsets) - 1), buffers)


def _convert_tree_branch(tagged: tuple[str, Any], lib: str) -> Any:
    tag, payload = tagged
    if tag == "jagged":
        return _from_lists(JaggedArray(*payload), lib)
    if tag == "nested":
        return _from_lists(NestedArray(*payload), lib)
    if tag == "strings_utf8":
        return _from_arrow(_arrow_strings(*payload), lib)
    if tag == "string_vectors_utf8":
        list_offsets, string_offsets, raw = payload
        return _from_arrow(_arrow_lists([list_offsets], _arrow_strings(string_offsets, raw)), lib)
    if tag == "objects" and lib in _ARROW_BASED:
        _refuse_cycles(payload)
    return _from_values(payload, lib)


def _rntuple_to_py(tagged: tuple[str, Any]) -> list[Any]:
    tag, payload = tagged
    if tag == "values":
        return payload.tolist()
    if tag == "strings":
        offsets, raw = payload
        return [chunk.decode("utf-8", "replace") for chunk in _split_rows(offsets, raw)]
    if tag == "collection":
        offsets, items = payload
        return _split_rows(offsets, _rntuple_to_py(items))
    if tag == "array":
        size, items = payload
        flat = _rntuple_to_py(items)
        return [flat[i * size : (i + 1) * size] for i in range(len(flat) // size)]
    if tag == "optional":
        valid, items = payload
        held = iter(_rntuple_to_py(items))
        return [next(held) if ok else None for ok in valid]
    if tag == "record":
        length, fields = payload
        columns = {name: _rntuple_to_py(values) for name, values in fields}
        return [{name: column[i] for name, column in columns.items()} for i in range(length)]
    if tag == "variant":
        choices, alternatives = payload
        held_by = [iter(_rntuple_to_py(values)) for values in alternatives]
        return [next(held_by[choice - 1]) if choice else None for choice in choices.tolist()]
    return payload  # the dicts of a "streamed" field


def _spread(held: Any, valid: _np.ndarray) -> Any:
    """Scatter non-null ``values`` into an Arrow array according to boolean validity mask ``valid``."""
    import pyarrow as pa

    if pa.types.is_nested(held.type):
        # `take` would propagate nulls into child struct fields even when those fields are non-nullable.
        rows = iter(held.to_pylist())
        return pa.array([next(rows) if ok else None for ok in valid], type=held.type)
    return held.take(pa.array(_np.cumsum(valid, dtype=_np.int64) - 1, mask=~valid))


def _rntuple_to_arrow(tagged: tuple[str, Any], pa_type: Any = None) -> Any:
    """Convert a tagged Rust payload into an Arrow array, using ``pa_type`` if provided by :func:`_arrow_field_from_tagged`."""
    import pyarrow as pa

    tag, payload = tagged
    if tag == "values":
        return pa.array(payload, type=pa_type)
    if tag == "strings":
        return _arrow_strings(*payload)
    if tag in ("collection", "array"):
        offsets_or_size, items = payload
        values = _rntuple_to_arrow(items, None if pa_type is None else pa_type.value_type)
        if tag == "collection":
            return _arrow_lists([offsets_or_size], values)
        return pa.FixedSizeListArray.from_arrays(values, int(offsets_or_size))
    if tag == "optional":
        valid, items = payload
        return _spread(_rntuple_to_arrow(items, pa_type), valid)
    if tag == "record" and payload[1]:
        if pa_type is None:
            names, columns = zip(*payload[1])
            return pa.StructArray.from_arrays([_rntuple_to_arrow(column) for column in columns], names=names)
        fields = [pa_type.field(i) for i in range(pa_type.num_fields)]
        arrays = [_rntuple_to_arrow(column, f.type) for f, (_, column) in zip(fields, payload[1])]
        return pa.StructArray.from_arrays(arrays, fields=fields)
    if tag == "variant" and pa_type is not None and _is_variant_struct(pa_type, len(payload[1])):
        # Field "tag" selects which alternative column holds the active value for each row.
        choices, alternatives = payload
        fields = [pa_type.field(i) for i in range(pa_type.num_fields)]
        arrays = [pa.array(choices, type=pa.int32())]
        for i, values in enumerate(alternatives, start=1):
            arrays.append(_spread(_rntuple_to_arrow(values, fields[i].type), choices == i))
        return pa.StructArray.from_arrays(arrays, fields=fields, mask=pa.array(choices == 0))
    return pa.array(_refuse_cycles(_rntuple_to_py(tagged)), type=pa_type)


def _is_variant_struct(pa_type: Any, alternatives: int) -> bool:
    return _arrow_is(pa_type, "struct") and pa_type.num_fields == alternatives + 1 and pa_type.field(0).name == "tag"


def _convert_rntuple_field(tagged: tuple[str, Any], lib: str) -> Any:
    tag, payload = tagged
    if tag == "values" and lib != "polars":
        return _from_values(payload, lib)
    if tag == "collection" and payload[1][0] == "values" and lib in ("np", "ak"):
        offsets, (_, values) = payload
        return _from_lists(JaggedArray(offsets, values), lib)
    if tag == "array" and payload[1][0] == "values" and lib == "np":
        size, (_, values) = payload
        return values.reshape((-1, size))
    if lib in ("arrow", "polars") or (lib == "ak" and tag not in ("variant", "streamed")):
        return _from_arrow(_rntuple_to_arrow(tagged), lib)
    rows = _rntuple_to_py(tagged)
    return _from_values(_refuse_cycles(rows) if lib == "ak" else rows, lib)


def _wrap_table(columns: dict[str, Any], lib: str) -> Any:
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

        return ak.Array(columns or [])
    return columns


# ---------------------------------------------------------------------------
# Zero-dependency stdlib HTTP/HTTPS range reader


def _sanitize_url(url: str) -> str:
    parsed = _urlparse.urlsplit(url)
    if parsed.username is None and parsed.password is None:
        return url
    host = parsed.hostname or ""
    if ":" in host:
        host = f"[{host}]"
    netloc = f"{host}:{parsed.port}" if parsed.port is not None else host
    return _urlparse.urlunsplit(parsed._replace(netloc=netloc))


class _HttpRangeFile:
    """Zero-dependency HTTP/HTTPS random-access range reader using Python stdlib ``urllib.request``."""

    _COALESCE_GAP = 16 * 1024
    _MAX_COALESCED = 16 * 1024 * 1024

    _KNOWN_OPTIONS = frozenset({"headers", "timeout", "ssl_context", "proxies"})

    def __init__(self, url: str, options: Mapping[str, Any]) -> None:
        for key in options:
            if key not in self._KNOWN_OPTIONS:
                raise ValueError(f"unknown storage_options key {key!r}")
        self.url = url
        self.description = _sanitize_url(url)
        self._headers = {str(name): str(value) for name, value in dict(options.get("headers", {})).items()}
        self._timeout: float | None = options.get("timeout", 60.0)
        self._ssl_context: Any = options.get("ssl_context")
        self._proxies: Mapping[str, str] | None = options.get("proxies")
        self.size = self._probe_size()

    def _request(self, method: str, byte_range: str | None = None) -> Any:
        headers = self._headers if byte_range is None else {**self._headers, "Range": f"bytes={byte_range}"}
        request = _urlrequest.Request(self.url, method=method, headers=headers)
        options: dict[str, Any] = {} if self._timeout is None else {"timeout": self._timeout}
        if self._proxies is not None:
            handlers: list[Any] = [_urlrequest.ProxyHandler(dict(self._proxies))]
            if self._ssl_context is not None:
                handlers.append(_urlrequest.HTTPSHandler(context=self._ssl_context))
            return _urlrequest.build_opener(*handlers).open(request, **options)
        if self._ssl_context is not None:
            options["context"] = self._ssl_context
        return _urlrequest.urlopen(request, **options)

    def _probe_size(self) -> int:
        def number(text: str | None) -> int | None:
            text = (text or "").strip()
            return int(text) if text.isdigit() else None

        try:
            with self._request("HEAD") as response:
                size = number(response.headers.get("Content-Length"))
        except OSError:
            size = None
        if size is None:
            # A server without HEAD may still tell the size with the first byte: "Content-Range: bytes 0-0/<size>".
            with self._request("GET", "0-0") as response:
                _, slash, total = (response.headers.get("Content-Range") or "").rpartition("/")
                size = number(total) if slash else None
                if size is None:
                    size = number(response.headers.get("Content-Length"))
        if size is None:
            raise OSError(f"HTTP server for {self.description!r} did not report Content-Length or Content-Range")
        return size

    def _fetch_span(self, offset: int, length: int) -> bytes:
        if length == 0:
            return b""
        with self._request("GET", f"{offset}-{offset + length - 1}") as response:
            status = getattr(response, "status", 200)
            body = response.read()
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

    def read_ranges(self, ranges: Sequence[tuple[int, int]]) -> list[bytes]:
        # Join nearby ranges into bounded requests, then slice the answers back in the caller's order.
        spans: list[Any] = []  # [start, stop, the indices of the ranges inside]
        for index in sorted(range(len(ranges)), key=lambda i: ranges[i][0]):
            offset, length = ranges[index]
            stop = offset + length
            last = spans[-1] if spans else None
            if (
                last
                and offset <= last[1] + self._COALESCE_GAP
                and max(last[1], stop) - last[0] <= self._MAX_COALESCED
            ):
                last[1] = max(last[1], stop)
                last[2].append(index)
            else:
                spans.append([offset, stop, [index]])

        out = [b""] * len(ranges)
        for start, stop, members in spans:
            data = self._fetch_span(start, stop - start)
            for index in members:
                offset, length = ranges[index]
                out[index] = data[offset - start : offset - start + length]
        return out

    def close(self) -> None:
        """There is nothing to close: every request has its own connection."""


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
    names = (getattr(obj, attribute, None) for attribute in ("description", "path", "name"))
    return next((name for name in names if isinstance(name, str) and name), type(obj).__name__)


# ---------------------------------------------------------------------------
# Readers: RootFile, Tree, RNTuple, TreeChain, RNTupleChain


class _FileView:
    """Base view for file sub-objects that closes the parent :class:`RootFile` if :func:`open` created it exclusively."""

    _owned_file: RootFile | None = None

    def close(self) -> None:
        owned, self._owned_file = self._owned_file, None
        if owned is not None:
            owned.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


class _Source:
    """An open file or chain of files."""

    _inner: Any

    def close(self) -> None:
        self._inner.close()

    @property
    def closed(self) -> bool:
        return self._inner.closed

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    @property
    def decompression_threads(self) -> int:
        return self._inner.decompression_threads

    @decompression_threads.setter
    def decompression_threads(self, threads: int) -> None:
        self._inner.decompression_threads = threads

    def stats(self) -> ReadStats:
        return ReadStats(*self._inner.stats())


class _BranchReader:
    """Shared numeric/columnar reading interface for :class:`Tree` and tree chains."""

    _inner: Any
    entries: Any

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
        first, last = _resolve_entry_slice(self.entries, start, stop, entry_start, entry_stop)
        return _convert_tree_branch(self._inner.read_branch(branch, first, last, lib in _ARROW_BASED), lib)

    def _read(self, names: list[str], first: int, last: int, lib: str) -> Any:
        return self._table(self._inner.read_branches(names, first, last, lib in _ARROW_BASED), names, lib)

    def _table(self, columns: dict[str, Any], names: list[str], lib: str) -> Any:
        return _wrap_table({name: _convert_tree_branch(columns[name], lib) for name in names}, lib)

    def _tables(self, batches: Any, names: list[str], lib: str) -> Iterator[Any]:
        try:
            for columns in batches:
                yield self._table(columns, names, lib)
        finally:
            batches.close()


class _FieldReader:
    """Shared field-reading interface for :class:`RNTuple` and :class:`RNTupleChain`."""

    _inner: Any
    entries: Any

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
        first, last = _resolve_entry_slice(self.entries, start, stop, entry_start, entry_stop)
        return _convert_rntuple_field(self._inner.read_field(field, first, last), lib)

    def _read(self, names: list[str], first: int, last: int, lib: str) -> Any:
        columns = self._inner.read_fields(names, first, last)
        return _wrap_table({name: _convert_rntuple_field(columns[name], lib) for name in names}, lib)


def _data_branches(branches: list[BranchInfo]) -> list[str]:
    return [branch.path for branch in branches if not branch.has_subbranches]


class Tree(_BranchReader, _FileView):
    """A ``TTree`` opened from a :class:`RootFile`."""

    def __init__(self, inner: _ext._Tree) -> None:
        self._inner = inner
        self._branches_cache: tuple[BranchInfo, ...] | None = None

    @property
    def name(self) -> str:
        return self._inner.name

    @property
    def title(self) -> str:
        return self._inner.title

    @property
    def entries(self) -> int:
        return self._inner.entries

    def _cached_branches(self) -> tuple[BranchInfo, ...]:
        if self._branches_cache is None:
            self._branches_cache = tuple(self._inner.branches())
        return self._branches_cache

    @property
    def branches(self) -> list[BranchInfo]:
        return list(self._cached_branches())

    def branch_names(self) -> list[str]:
        return [branch.path for branch in self._cached_branches()]

    def _select(self, names: Sequence[str] | None) -> tuple[list[str], bool]:
        """Resolve branch names (defaulting to all data-holding branches) and check if all are numeric."""
        branches = self._cached_branches()
        names = _data_branches(branches) if names is None else list(names)
        numeric = {
            branch.path
            for branch in branches
            if not (branch.is_string or branch.is_string_vector or branch.is_nested or branch.is_object)
        }
        return names, bool(names) and numeric.issuperset(names)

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
        first, last = _resolve_entry_slice(self.entries, start, stop, entry_start, entry_stop)
        names = _data_branches(self._cached_branches()) if branches is None else list(branches)
        return self._read(names, first, last, lib)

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
        first, last = _resolve_entry_slice(self.entries, start, stop, entry_start, entry_stop)
        if first >= last:
            return
        names, all_numeric = self._select(branches)
        if all_numeric:
            step = max(1, int(step_size))
            yield from self._tables(self._inner.iter_numeric_batches(names, first, last, step), names, lib)
        else:
            for start, stop in _batch_ranges(first, last, step_size):
                yield self._read(names, start, stop, lib)


class RNTuple(_FieldReader, _FileView):
    """A Format 1.0 ``ROOT::RNTuple`` opened from a :class:`RootFile`."""

    def __init__(self, inner: _ext._RNTuple) -> None:
        self._inner = inner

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
        first, last = _resolve_entry_slice(self.entries, start, stop, entry_start, entry_stop)
        return self._read(self.top_fields if fields is None else list(fields), first, last, lib)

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
        first, last = _resolve_entry_slice(self.entries, start, stop, entry_start, entry_stop)
        names = self.top_fields if fields is None else list(fields)
        for start, stop in _batch_ranges(first, last, step_size):
            yield self._read(names, start, stop, lib)


class Directory(_FileView):
    """View of a ``TDirectory`` inside an opened :class:`RootFile`."""

    def __init__(self, file: RootFile, path: str) -> None:
        self._file = file
        self._path = path.strip("/")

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
        return isinstance(key, str) and self._join(key) in self._file

    def __repr__(self) -> str:
        return f"Directory({self._path!r})"


# The method of ``RootFile`` that reads each kind of object; ``streamed`` reads all others.
_READERS = {
    "Tree": "tree",
    "RNTuple": "rntuple",
    "Histogram1D": "histogram",
    "Histogram2D": "histogram",
    "Histogram3D": "histogram",
    "Profile1D": "profile",
    "Profile2D": "profile",
    "Profile3D": "profile",
    "Efficiency": "efficiency",
    "Graph": "graph",
    "Graph2D": "graph",
    "FitResult": "fit_result",
    "Variables": "variables",
    "Workspace": "workspace",
    "DataHist": "data_hist",
    "DataSet": "data_set",
    "HistPdf": "hist_pdf",
    "FormulaVar": "formula_var",
    "ModelConfig": "model_config",
    "HypoTestResult": "hypo_test_result",
    "HypoTestInverterResult": "hypo_test_inverter_result",
    "Parameter": "parameter",
    "ObjString": "obj_string",
    "Named": "named",
    "Vector": "vector",
    "Matrix": "matrix",
    "Collection": "collection",
    "Map": "map",
    "SparseHistogram": "sparse_histogram",
    "NdHistogram": "nd_histogram",
}


class RootFile(_Source):
    """An opened ROOT ``TFile`` (32-bit or 64-bit) with GIL-free readers.

    Supports local paths, in-memory byte buffers (``bytes``/``bytearray``/``memoryview``),
    Python file-like objects, ``root://``/``davs://``/``http://``/``https://`` range URLs,
    and ``fsspec`` URLs/files.
    """

    _inner: _ext._RootFile
    # Owned backing handle (e.g. an fsspec file) to close alongside this RootFile.
    _owned_handle: Any = None

    def __init__(
        self,
        source: Any,
        *,
        threads: int = 0,
        storage_options: Mapping[str, Any] | None = None,
    ) -> None:
        if isinstance(source, (bytes, bytearray, memoryview)):
            self._inner = _ext._RootFile.from_bytes(source, threads, "memory")
        elif isinstance(source, _os.PathLike):
            self._inner = _ext._RootFile(_os.fspath(source), threads)
        elif isinstance(source, str) and "://" in source:
            self._open_url(source, threads, dict(storage_options or {}))
        elif isinstance(source, str):
            self._inner = _ext._RootFile(source, threads)
        else:
            self._open_file_like(source, _file_like_description(source), threads)

    def _open_url(self, url: str, threads: int, options: dict[str, Any]) -> None:
        scheme = url.split("://", 1)[0].lower()
        if scheme == "file":
            self._inner = _ext._RootFile(_urlrequest.url2pathname(_urlparse.urlparse(url).path), threads)
            return
        if scheme in ("http", "https") and ("ssl_context" in options or "proxies" in options):
            self._open_owned(_HttpRangeFile(url, options), url, threads)
            return
        if scheme == "root":
            # Check native remote eligibility before validating options so fsspec-specific options
            # (e.g. `anon` or `client_kwargs`) pass through cleanly when falling back to fsspec.
            door = options.get("door_override")
            door = options.get("door") if door is None else door
            try:
                _ext.resolve_url(url, None if door is None else str(door))
            except NotImplementedError as native_error:
                try:
                    handle = self._open_with_fsspec(url, options)
                except Exception:
                    raise native_error from None
                self._open_owned(handle, url, threads)
                return
        if scheme in ("root", "davs", "http", "https"):
            self._inner = _ext._RootFile.from_url(url, threads, options)
        else:
            self._open_owned(self._open_with_fsspec(url, options), url, threads)

    @staticmethod
    def _open_with_fsspec(url: str, options: dict[str, Any]) -> Any:
        try:
            import fsspec
        except ImportError as exc:
            raise ImportError(f"opening remote URL {url!r} requires fsspec: pip install fsspec") from exc
        return fsspec.open(url, "rb", **options).open()

    def _open_owned(self, handle: Any, url: str, threads: int) -> None:
        try:
            self._open_file_like(handle, _sanitize_url(url), threads)
        except Exception:
            handle.close()
            raise
        self._owned_handle = handle

    def _open_file_like(self, obj: Any, description: str, threads: int, size: int | None = None) -> None:
        size = _detect_file_like_size(obj) if size is None else int(size)
        self._inner = _ext._RootFile.from_file_like(obj, size, description, threads)

    @classmethod
    def from_bytes(
        cls,
        data: bytes | bytearray | memoryview,
        *,
        threads: int = 0,
        name: str = "memory",
    ) -> RootFile:
        """Open a ROOT file directly from an in-memory ``bytes``/``bytearray``/``memoryview``."""
        file = cls.__new__(cls)
        file._inner = _ext._RootFile.from_bytes(data, threads, name)
        return file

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
        file = cls.__new__(cls)
        file._open_file_like(obj, _file_like_description(obj) if description is None else description, threads, size)
        return file

    def close(self) -> None:
        self._inner.close()
        handle, self._owned_handle = self._owned_handle, None
        close_handle = getattr(handle, "close", None)
        if callable(close_handle):
            close_handle()

    @property
    def path(self) -> str:
        return self._inner.path

    @property
    def version(self) -> int:
        return self._inner.version

    def trace_ranges(self, enabled: bool = True) -> None:
        """Enable or disable per-range history recording on this file."""
        self._inner.trace_ranges(bool(enabled))

    def traced_ranges(self) -> list[tuple[int, int]]:
        """Return ``[(offset, length), ...]`` recorded while :meth:`trace_ranges` was enabled."""
        return self._inner.traced_ranges()

    def keys(
        self,
        directory: str = "",
        *,
        latest: bool = True,
        recursive: bool = False,
        max_depth: int = 32,
    ) -> list[KeyInfo]:
        if not recursive:
            return self._inner.keys(directory, latest)
        if max_depth < 0:
            raise ValueError(f"max_depth must be non-negative, got {max_depth}")
        visited: set[int] = set()

        def walk(directory: str, depth: int) -> Iterator[KeyInfo]:
            for key in self._inner.keys(directory, latest):
                path = f"{directory}/{key.name}" if directory else key.name
                yield _dc_replace(key, name=path)
                if key.kind == "Directory" and key.seek_key not in visited and depth < max_depth:
                    visited.add(key.seek_key)
                    yield from walk(path, depth + 1)

        return list(walk(directory.strip("/"), 0))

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
        kind = self._inner.key_at(key).kind
        if kind == "Directory":
            return Directory(self, key.split(";", 1)[0])
        return getattr(self, _READERS.get(kind, "streamed"))(key)

    def list_trees(self) -> dict[str, Any]:
        return self._inner.list_trees()

    def tree(self, path: str) -> Tree:
        return Tree(self._inner.tree(path))

    def rntuple(self, path: str) -> RNTuple:
        return RNTuple(self._inner.rntuple(path))

    def fit_result(self, path: str) -> FitResult:
        return self._inner.fit_result(path)

    def variables(self, path: str) -> list[Variable]:
        return self._inner.variables(path)

    def workspace(self, path: str) -> Workspace:
        return self._inner.workspace(path)

    def diff_workspace(self, path: str, other: RootFile, other_path: str | None = None) -> WorkspaceDiff:
        """Compare workspace at ``path`` in ``self`` against ``other_path`` (defaults to ``path``) in ``other``."""
        return self._inner.diff_workspace(path, other._inner, path if other_path is None else other_path)

    def data_hist(self, path: str) -> DataHist:
        return self._inner.data_hist(path)

    def data_set(self, path: str) -> DataSetData:
        return self._inner.data_set(path)

    def hist_pdf(self, path: str) -> HistPdf:
        return self._inner.hist_pdf(path)

    def formula_var(self, path: str) -> FormulaVar:
        return self._inner.formula_var(path)

    def model_config(self, path: str) -> ModelConfig:
        return self._inner.model_config(path)

    def hypo_test_result(self, path: str) -> HypoTestResult:
        return self._inner.hypo_test_result(path)

    def hypo_test_inverter_result(self, path: str) -> HypoTestInverterResult:
        return self._inner.hypo_test_inverter_result(path)

    def efficiency(self, path: str) -> Efficiency:
        return self._inner.efficiency(path)

    def histogram(self, path: str) -> Histogram:
        return self._inner.histogram(path)

    def profile(self, path: str) -> Profile:
        return self._inner.profile(path)

    def graph(self, path: str) -> Graph:
        return self._inner.graph(path)

    def parameter(self, path: str) -> Parameter:
        return self._inner.parameter(path)

    def obj_string(self, path: str) -> str:
        return self._inner.obj_string(path)

    def named(self, path: str) -> tuple[str, str]:
        return self._inner.named(path)

    def vector(self, path: str) -> Vector:
        return self._inner.vector(path)

    def matrix(self, path: str) -> Matrix:
        return self._inner.matrix(path)

    def sparse_histogram(self, path: str) -> SparseHistogram:
        return self._inner.sparse_histogram(path)

    def nd_histogram(self, path: str) -> NdHistogram:
        return self._inner.nd_histogram(path)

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


def open(
    source: Any,
    *,
    threads: int = 0,
    storage_options: Mapping[str, Any] | None = None,
) -> Any:
    """Open a ROOT file (or ``file.root:object`` directly) from a local path,
    ``root://``/``davs://``/``https://``/``http://`` URL (natively in Rust with automatic
    local VOMS proxy auth), bytes/memoryview, file-like object, or ``fsspec`` URL."""
    path = None
    if isinstance(source, str):
        source, path = _split_open_spec(source)
    file = RootFile(source, threads=threads, storage_options=storage_options)
    if path is None:
        return file
    try:
        obj = file[path]
    except BaseException:
        file.close()
        raise
    if isinstance(obj, _FileView):
        obj._owned_file = file
    else:
        file.close()
    return obj


class _TreeChain(_BranchReader, _Source):
    @property
    def entries(self) -> int:
        return self._inner.entries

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
        first, last = _resolve_entry_slice(self.entries, start, stop, entry_start, entry_stop)
        return self._read(list(branches), first, last, lib)


class TreeChain(_TreeChain):
    """Multi-file ``TTree`` chain over an ordered sequence of local paths and/or remote URLs."""

    def __init__(
        self,
        paths: Sequence[str | _os.PathLike[str]],
        tree_path: str,
        *,
        threads: int = 0,
        storage_options: Mapping[str, Any] | None = None,
    ) -> None:
        options = dict(storage_options or {})
        self._inner = _ext._TreeChain([_os.fspath(p) for p in paths], tree_path, threads, options)

    @property
    def file_entries(self) -> list[int]:
        return self._inner.file_entries


class LazyTreeChain(_TreeChain):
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
        options = dict(storage_options or {})
        self._inner = _ext._LazyTreeChain([_os.fspath(p) for p in paths], tree_path, int(max_open), threads, options)

    @property
    def max_open(self) -> int:
        return self._inner.max_open

    @property
    def open_count(self) -> int:
        return self._inner.open_count

    def iterate(
        self,
        branches: Sequence[str],
        *,
        step_size: int = 100_000,
        library: str = "np",
    ) -> Iterator[Any]:
        lib = _normalize_library(library)
        names = list(branches)
        if names:
            yield from self._tables(self._inner.iter_branches(names, max(1, int(step_size))), names, lib)


class RNTupleChain(_FieldReader, _Source):
    """Multi-file Format 1.0 ``ROOT::RNTuple`` chain over local paths and/or remote URLs."""

    def __init__(
        self,
        paths: Sequence[str | _os.PathLike[str]],
        ntuple_path: str,
        *,
        threads: int = 0,
        storage_options: Mapping[str, Any] | None = None,
    ) -> None:
        options = dict(storage_options or {})
        self._inner = _ext._RNTupleChain([_os.fspath(p) for p in paths], ntuple_path, threads, options)

    @property
    def entries(self) -> int:
        return self._inner.entries

    @property
    def file_entries(self) -> list[int]:
        return self._inner.file_entries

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
        first, last = _resolve_entry_slice(self.entries, start, stop, entry_start, entry_stop)
        return self._read(list(fields), first, last, lib)


def _expand_file_pattern(path: str) -> list[str]:
    if "://" in path or not any(char in path for char in "*?["):
        return [path]
    matches = sorted(_glob.glob(path, recursive=True))
    if not matches:
        raise FileNotFoundError(f"glob pattern matched no files: {path!r}")
    return matches


def _parse_files_spec(files: Any) -> list[tuple[str, str]]:
    """Parse uproot-style file/tree specifications into ``[(file_path, tree_path), ...]``."""
    specs: Iterable[tuple[str, Any]]
    if isinstance(files, Mapping):
        specs = ((_os.fspath(path), str(tree)) for path, tree in files.items())
    elif isinstance(files, (str, _os.PathLike, Iterable)):
        items = [files] if isinstance(files, (str, _os.PathLike)) else list(files)
        specs = (_split_spec(_os.fspath(item), require_key=True) for item in items)
    else:
        raise TypeError(f"unsupported files specification type: {type(files).__name__}")
    return [(path, tree) for pattern, tree in specs for path in _expand_file_pattern(pattern)]


def _concat_lists(parts: list[Any]) -> tuple[list[_np.ndarray], _np.ndarray]:
    """Concatenate multi-level offsets and flat values across multiple jagged or nested arrays."""
    offsets = []
    for level in zip(*([part.offsets] if isinstance(part, JaggedArray) else part.offsets for part in parts)):
        starts = _np.cumsum([0, *(int(part[-1]) for part in level)])
        shifted = (_np.asarray(part[1:], dtype=_np.int64) + start for part, start in zip(level, starts))
        offsets.append(_np.concatenate([_np.zeros(1, dtype=_np.int64), *shifted]))
    return offsets, _np.concatenate([part.values for part in parts])


def _concat_columns(parts: list[Any]) -> Any:
    first = parts[0]
    if isinstance(first, _np.ndarray):
        return _np.concatenate(parts)
    if isinstance(first, list):
        return [row for part in parts for row in part]
    offsets, values = _concat_lists([part for part in parts if len(part)] or parts[:1])
    return JaggedArray(offsets[0], values) if isinstance(first, JaggedArray) else NestedArray(offsets, values)


def _concat_tables(tables: list[Any], names: list[str], lib: str) -> Any:
    if lib == "arrow":
        import pyarrow as pa

        return pa.concat_tables(tables)
    if lib == "polars":
        import polars as pl

        return pl.concat(tables)
    if lib == "pd":
        import pandas as pd

        return pd.concat(tables, ignore_index=True)
    if lib == "ak":
        import awkward as ak

        return ak.concatenate(tables, axis=0)
    return {name: _concat_columns([table[name] for table in tables]) for name in names}


def _select_branches(
    files: list[tuple[str, str]],
    branches: Sequence[str] | None,
    options: dict[str, Any],
) -> tuple[list[str], bool]:
    """Resolve branch names from the first file and check whether :class:`LazyTreeChain` can read them."""
    path, tree = files[0]
    with RootFile(path, **options) as file:
        names, all_numeric = file.tree(tree)._select(branches)
    return names, all_numeric and all(other == tree for _, other in files)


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
    options: dict[str, Any] = {"threads": threads, "storage_options": storage_options}
    names, lazy = _select_branches(pairs, branches, options)
    if lazy:
        with LazyTreeChain([path for path, _ in pairs], pairs[0][1], max_open=max_open, **options) as chain:
            yield from chain.iterate(names, step_size=step_size, library=lib)
        return
    for path, tree in pairs:
        with RootFile(path, **options) as file:
            yield from file.tree(tree).iterate(names, step_size=step_size, library=lib)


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
    options: dict[str, Any] = {"threads": threads, "storage_options": storage_options}
    names, lazy = _select_branches(pairs, branches, options)
    if lazy:
        with LazyTreeChain([path for path, _ in pairs], pairs[0][1], max_open=max_open, **options) as chain:
            return chain.arrays(names, library=lib)
    tables: list[Any] = []
    for path, tree_path in pairs:
        with RootFile(path, **options) as file:
            tree = file.tree(tree_path)
            if tree.entries > 0 or not tables:
                tables.append(tree.arrays(names, library=lib))
    return _concat_tables(tables, names, lib)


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
    return _ext.merge_files(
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
        dict(storage_options or {}),
    )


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
    single = isinstance(inputs, (str, _os.PathLike))
    return _ext.tree_to_rntuple_file(
        [_os.fspath(p) for p in ([inputs] if single else inputs)],
        not single,
        tree_path,
        _os.fspath(output),
        ntuple_name,
        compression,
        level,
        cluster_entries,
        page_size,
        batch_entries,
        checksums,
        None if branches is None else list(branches),
        jagged_container,
        unsupported_policy,
        description,
        dict(storage_options or {}),
    )


@_contextmanager
def _atomic_output(path: str) -> Iterator[str]:
    """Yield a sibling temporary path that atomically replaces ``path`` upon normal exit."""
    directory, name = _os.path.split(_os.path.abspath(path))
    temporary = _os.path.join(directory, f".{name}.{_token_hex(4)}.tmp")
    try:
        yield temporary
        _os.replace(temporary, path)
    except BaseException:
        with _suppress(OSError):
            _os.unlink(temporary)
        raise


def _arrow_field_from_tagged(name: str, tagged: tuple[str, Any]) -> Any:
    """Infer an Arrow field for a tagged RNTuple payload, marking optional and variant fields nullable."""
    import pyarrow as pa

    tag, payload = tagged
    if tag == "values":
        pa_type = pa.from_numpy_dtype(payload.dtype)
    elif tag == "strings":
        pa_type = pa.large_string()
    elif tag == "collection":
        pa_type = pa.large_list(_arrow_field_from_tagged("item", payload[1]))
    elif tag == "array":
        pa_type = pa.list_(_arrow_field_from_tagged("item", payload[1]), int(payload[0]))
    elif tag == "optional":
        pa_type = _arrow_field_from_tagged(name, payload[1]).type
    elif tag == "record":
        pa_type = pa.struct([_arrow_field_from_tagged(*named) for named in payload[1]])
    elif tag == "variant":
        held = [_arrow_field_from_tagged(f"_{i}", alternative) for i, alternative in enumerate(payload[1])]
        if not held:
            pa_type = pa.null()
        elif all(other.type == held[0].type for other in held):
            pa_type = held[0].type
        else:
            held = [other.with_nullable(True) for other in held]
            pa_type = pa.struct([pa.field("tag", pa.int32(), nullable=False), *held])
    else:
        raise TypeError(f"RNTuple streamer field {name!r} cannot be exported to Parquet")
    return pa.field(name, pa_type, nullable=tag in ("optional", "variant"))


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

    with RootFile(input_path, threads=threads, storage_options=storage_options) as file:
        ntuple = file.rntuple(ntuple_path)
        names = ntuple.top_fields if fields is None else list(fields)
        no_entries = ntuple._inner.read_fields(names, 0, 0)
        schema = pa.schema([_arrow_field_from_tagged(name, no_entries[name]) for name in names])
        with (
            _atomic_output(_os.fspath(output_parquet)) as temporary,
            pq.ParquetWriter(temporary, schema, compression=compression) as writer,
        ):
            for first, last in _batch_ranges(0, max(1, ntuple.entries), batch_size):
                columns = ntuple._inner.read_fields(names, first, min(last, ntuple.entries))
                arrays = [_rntuple_to_arrow(columns[f.name], f.type) for f in schema]
                writer.write_table(pa.Table.from_arrays(arrays, schema=schema))
        return ntuple.entries


_ARROW_LISTS = ("list", "large_list", "list_view", "large_list_view")
_ARROW_STRINGS = ("string", "large_string", "string_view")

_ARROW_SCALAR_SPECS = {
    "bool": "bool",
    "int8": "i8",
    "uint8": "u8",
    "int16": "i16",
    "uint16": "u16",
    "int32": "i32",
    "uint32": "u32",
    "int64": "i64",
    "uint64": "u64",
    "float": "f32",
    "double": "f64",
}


def _arrow_is(pa_type: Any, *kinds: str) -> bool:
    """Return whether ``pa_type`` matches any of the named Arrow type predicates available in this pyarrow version."""
    import pyarrow as pa

    return any(getattr(pa.types, f"is_{kind}", lambda _: False)(pa_type) for kind in kinds)


def _value_type(pa_type: Any) -> Any:
    """Unwrap dictionary encoding to return the underlying Arrow value type."""
    return pa_type.value_type if _arrow_is(pa_type, "dictionary") else pa_type


def _plain_arrow(column: Any) -> Any:
    """Combine chunks and decode dictionary encoding into a single contiguous Arrow array."""
    import pyarrow as pa

    if isinstance(column, pa.ChunkedArray):
        column = column.combine_chunks()
    return column.dictionary_decode() if _arrow_is(column.type, "dictionary") else column


def _arrow_list_parts(column: Any) -> tuple[_np.ndarray, Any]:
    """Extract zero-based ``int64`` offsets and sliced child values from an Arrow list or list-view array."""
    import pyarrow.compute as pc

    if _arrow_is(column.type, "list_view", "large_list_view"):
        # Views can overlap and be in any order; pyarrow's own cast to lists gets their offsets wrong.
        lengths = pc.list_value_length(column).fill_null(0)
        return _np.append(0, _np.cumsum(lengths)), column.flatten()
    offsets = _np.ascontiguousarray(column.offsets.to_numpy(zero_copy_only=False), dtype=_np.int64)
    first, last = (int(offsets[0]), int(offsets[-1])) if offsets.size else (0, 0)
    return offsets - first if first else offsets, column.values.slice(first, last - first)


def _arrow_array_items(column: Any) -> Any:
    """Extract the sliced child value array of an Arrow fixed-size-list array."""
    size = column.type.list_size
    return column.values.slice(column.offset * size, len(column) * size)


def _find_nulls(column: Any, path: tuple[str, ...], null_paths: set[tuple[str, ...]]) -> None:
    """Record the path of every nesting level in an Arrow column that contains at least one null."""
    import pyarrow.compute as pc

    column = _plain_arrow(column)
    if column.null_count > 0:
        null_paths.add(path)
        column = column.filter(pc.is_valid(column))
    if _arrow_is(column.type, *_ARROW_LISTS):
        _find_nulls(_arrow_list_parts(column)[1], (*path, "item"), null_paths)
    elif _arrow_is(column.type, "fixed_size_list"):
        _find_nulls(_arrow_array_items(column), (*path, "item"), null_paths)
    elif _arrow_is(column.type, "struct"):
        for i in range(column.type.num_fields):
            _find_nulls(column.field(i), (*path, column.type.field(i).name), null_paths)


def _find_nullable(pa_field: Any, path: tuple[str, ...], null_paths: set[tuple[str, ...]]) -> None:
    """Record the path of every nesting level declared nullable in an Arrow field schema."""
    if pa_field.nullable:
        null_paths.add(path)
    pa_type = _value_type(pa_field.type)
    if _arrow_is(pa_type, *_ARROW_LISTS, "fixed_size_list"):
        _find_nullable(pa_type.value_field, (*path, "item"), null_paths)
    elif _arrow_is(pa_type, "struct"):
        for i in range(pa_type.num_fields):
            _find_nullable(pa_type.field(i), (*path, pa_type.field(i).name), null_paths)


def _parquet_null_count(row_group: Any, name: str) -> int | None:
    """Sum leaf null counts from Parquet row-group statistics, returning ``None`` if any leaf lacks statistics."""
    leaves = [row_group.column(i) for i in range(row_group.num_columns)]
    leaves = [leaf for leaf in leaves if leaf.path_in_schema == name or leaf.path_in_schema.startswith(f"{name}.")]
    statistics = [leaf.statistics for leaf in leaves]
    if not leaves or any(known is None or not known.has_null_count for known in statistics):
        return None
    return sum(known.null_count for known in statistics)


def _parquet_null_paths(file: Any) -> set[tuple[str, ...]]:
    """Identify every nesting level in a Parquet file containing nulls (or nullable schema paths when empty)."""
    null_paths: set[tuple[str, ...]] = set()
    for f in file.schema_arrow:
        path = (f.name,)
        if file.metadata.num_rows == 0:
            _find_nullable(f, path, null_paths)
            continue
        nested = _arrow_is(_value_type(f.type), *_ARROW_LISTS, "fixed_size_list", "struct")
        if not nested and not f.nullable:
            continue
        groups = range(file.metadata.num_row_groups)
        counts = [_parquet_null_count(file.metadata.row_group(group), f.name) for group in groups]
        if any(counts) and not nested:
            null_paths.add(path)
        elif any(count != 0 for count in counts):
            # Statistics are absent or aggregate across nesting levels; inspect actual column data.
            for group in groups:
                _find_nulls(file.read_row_group(group, columns=[f.name]).column(0), path, null_paths)
    return null_paths


def _arrow_type_to_rntuple_spec(
    pa_type: Any,
    path: tuple[str, ...],
    null_paths: set[tuple[str, ...]],
    need_cpp_type: bool = False,
) -> Any:
    """Convert an Arrow type into an RNTuple field spec, wrapping paths in ``null_paths`` as ``optional``."""
    pa_type = _value_type(pa_type)
    optional = path in null_paths
    need_cpp_type = need_cpp_type or optional

    spec: Any
    if str(pa_type) in _ARROW_SCALAR_SPECS:
        spec = _ARROW_SCALAR_SPECS[str(pa_type)]
    elif _arrow_is(pa_type, *_ARROW_STRINGS):
        spec = "string"
    elif _arrow_is(pa_type, *_ARROW_LISTS, "fixed_size_list"):
        items = _arrow_type_to_rntuple_spec(pa_type.value_type, (*path, "item"), null_paths, need_cpp_type)
        fixed = _arrow_is(pa_type, "fixed_size_list")
        spec = ("array", int(pa_type.list_size), items) if fixed else ("vector", items)
    elif _arrow_is(pa_type, "struct"):
        # RNTuple Format 1.0 requires a non-empty C++ type name inside `std::optional<T>`
        # (so readers distinguish optional collections from untyped collections); keep
        # non-optional structs untyped (`""`) so ROOT reads them without a C++ dictionary.
        type_name = ""
        if need_cpp_type:
            joined = _re.sub(r"\W", "_", "_".join(path)).strip("_")
            type_name = f"hep_root_record_{joined or 'anon'}"
        fields = [pa_type.field(i) for i in range(pa_type.num_fields)]
        spec = (
            "record",
            type_name,
            [(f.name, _arrow_type_to_rntuple_spec(f.type, (*path, f.name), null_paths)) for f in fields],
        )
    else:
        raise TypeError(f"unsupported Arrow/Parquet type for RNTuple: {pa_type}")
    return ("optional", spec) if optional else spec


def _pack_arrow_for_spec(column: Any, spec: Any) -> tuple[Any, ...]:
    """Pack an Arrow array against a canonical RNTuple field specification."""
    import pyarrow.compute as pc

    kind = spec[0] if isinstance(spec, tuple) else spec
    if kind == "encoded":
        return _pack_arrow_for_spec(column, spec[1])
    column = _plain_arrow(column)
    pa_type = column.type
    if kind == "optional":
        valid = pc.is_valid(column)
        held = column.filter(valid) if column.null_count else column
        mask = _np.ascontiguousarray(valid.to_numpy(zero_copy_only=False), dtype=bool)
        return ("optional", mask, _pack_arrow_for_spec(held, spec[1]))
    if column.null_count > 0:
        raise ValueError(f"unexpected null value(s) ({column.null_count}) in non-optional RNTuple field {spec!r}")
    if kind in ("vector", "rvec"):
        if not _arrow_is(pa_type, *_ARROW_LISTS):
            raise TypeError(f"expected Arrow list array for {spec!r}, got {pa_type}")
        offsets, items = _arrow_list_parts(column)
        return ("collection", offsets, _pack_arrow_for_spec(items, spec[1]))
    if kind == "array":
        _, size, items_spec = spec
        if not _arrow_is(pa_type, "fixed_size_list") or pa_type.list_size != size:
            raise TypeError(f"expected Arrow fixed_size_list({size}) for {spec!r}, got {pa_type}")
        return ("array", size, _pack_arrow_for_spec(_arrow_array_items(column), items_spec))
    if kind == "record":
        fields = spec[2]
        if not _arrow_is(pa_type, "struct"):
            raise TypeError(f"expected Arrow struct array for {spec!r}, got {pa_type}")
        if pa_type.num_fields != len(fields):
            raise ValueError(f"Arrow struct has {pa_type.num_fields} fields, expected {len(fields)}")
        data = [(name, _pack_arrow_for_spec(column.field(i), inner)) for i, (name, inner) in enumerate(fields)]
        return ("record", len(column), data)
    if kind == "string":
        if not _arrow_is(pa_type, *_ARROW_STRINGS):
            raise TypeError(f"expected Arrow string array for 'string', got {pa_type}")
        return ("strings", column.to_pylist())

    dtype = _RNTUPLE_SCALAR_DTYPES[spec]
    if not _arrow_is(pa_type, "boolean", "integer", "floating"):
        raise TypeError(f"expected Arrow numeric/bool array for {spec!r}, got {pa_type}")
    if spec == "bool" and not _arrow_is(pa_type, "boolean"):
        raise TypeError(f"expected Arrow bool array for 'bool', got {pa_type}")
    if dtype.kind in "iu" and not _arrow_is(pa_type, "integer"):
        raise TypeError(f"cannot pack Arrow {pa_type} array into integer RNTuple field {spec!r}")
    if dtype.kind == "f" and _arrow_is(pa_type, "boolean"):
        raise TypeError(f"cannot pack Arrow {pa_type} array into floating RNTuple field {spec!r}")
    return ("values", _coerce_scalar_ndarray(column.to_numpy(zero_copy_only=False), spec, dtype))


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

    file = pq.ParquetFile(_os.fspath(input_parquet))
    null_paths = _parquet_null_paths(file)
    specs = [(f.name, _arrow_type_to_rntuple_spec(f.type, (f.name,), null_paths)) for f in file.schema_arrow]
    with _atomic_output(_os.fspath(output_root)) as temporary:
        writer = _ext._RNTupleWriter(
            temporary,
            ntuple_name,
            specs,
            description,
            compression,
            level,
            page_size,
            cluster_entries,
            checksums,
        )
        try:
            for group in range(file.num_row_groups):
                table = file.read_row_group(group)
                if table.num_rows > 0:
                    writer.fill_batch([_pack_arrow_for_spec(table.column(name), spec) for name, spec in specs])
            writer.finish()
        finally:
            del writer  # Close file handle before os.replace/unlink (required on Windows).
    return file.metadata.num_rows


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
    """Flatten a sequence of lists into `(per_row_lengths, flattened_items)`."""
    module = type(data).__module__
    counts: Any
    if isinstance(data, JaggedArray):
        counts, flat = _np.diff(data.offsets), data.values
    elif module.startswith("awkward"):
        import awkward as ak

        counts, flat = ak.num(data, axis=1), ak.to_numpy(ak.flatten(data, axis=1))
    elif module.startswith("pyarrow"):
        offsets, items = _arrow_list_parts(_plain_arrow(data))
        counts, flat = _np.diff(offsets), items.to_numpy(zero_copy_only=False)
    else:
        rows = [_np.asarray(row, dtype=dtype) for row in data]
        counts = [len(row) for row in rows]
        filled = [row for row in rows if len(row)]
        flat = _np.concatenate(filled) if filled else _np.empty(0, dtype=dtype or _np.float64)
    return _np.ascontiguousarray(counts, dtype=_np.int64), _np.ascontiguousarray(flat, dtype=dtype)


def _is_sequence(value: Any) -> bool:
    return isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray))


def _encode_tree_column(col: Any) -> tuple[Any, ...]:
    if isinstance(col, _CountedCol):
        return ("counted", col.counter, *_unpack_jagged(col.data, col.dtype))
    if isinstance(col, _VectorCol):
        return ("vector", *_unpack_jagged(col.data, col.dtype))
    if isinstance(col, _TStringCol):
        return ("tstring", [str(s) for s in col.data])
    if isinstance(col, JaggedArray):
        return ("vector", *_unpack_jagged(col))
    module = type(col).__module__
    if module.startswith("polars"):
        return _encode_tree_column(col.to_arrow())
    if module.startswith("awkward"):
        import awkward as ak

        if col.ndim == 1:
            return ("scalar", _np.ascontiguousarray(ak.to_numpy(col)))
        return ("vector", *_unpack_jagged(col))
    if module.startswith("pyarrow"):
        if _arrow_is(col.type, *_ARROW_STRINGS):
            return ("string", col.to_pylist())
        if not _arrow_is(col.type, *_ARROW_LISTS):
            return ("scalar", _np.ascontiguousarray(col.to_numpy(zero_copy_only=False)))
        if _arrow_is(col.type.value_type, *_ARROW_STRINGS):
            return ("vector_string", col.to_pylist())
        return ("vector", *_unpack_jagged(col))
    if isinstance(col, _np.ndarray):
        if col.ndim == 1 and col.dtype.kind in "US":
            return ("string", col.tolist())
        if col.ndim == 1:
            return ("scalar", _np.ascontiguousarray(col))
        if col.ndim == 2:
            return ("fixed", col.shape[1], _np.ascontiguousarray(col).reshape(-1))
        raise ValueError(f"unsupported NumPy ndarray dimension {col.ndim} for TTree column")
    if isinstance(col, Sequence):
        items = list(col)
        if not items:
            return ("scalar", _np.empty(0, dtype=_np.float64))
        if isinstance(items[0], str):
            return ("string", items)
        if not isinstance(items[0], (list, tuple, _np.ndarray)):
            return ("scalar", _np.ascontiguousarray(items))
        if any(len(row) > 0 and isinstance(row[0], str) for row in items):
            return ("vector_string", [[str(s) for s in row] for row in items])
        return ("vector", *_unpack_jagged(items))
    raise TypeError(f"unsupported TTree column type: {type(col).__name__}")


_RNTUPLE_SCALAR_DTYPES: dict[str, _np.dtype[Any]] = {
    "bool": _np.dtype(_np.bool_),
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

_RNTUPLE_TYPE_ALIASES: dict[str, str] = {
    **{name: name for name in _RNTUPLE_SCALAR_DTYPES},
    "int8": "i8",
    "uint8": "u8",
    "int16": "i16",
    "uint16": "u16",
    "int32": "i32",
    "int": "i32",
    "uint32": "u32",
    "int64": "i64",
    "uint64": "u64",
    "float32": "f32",
    "float": "f32",
    "float64": "f64",
    "double": "f64",
    "str": "string",
    "string": "string",
    "std::string": "string",
}

_RNTUPLE_TUPLE_SPECS = {
    "array": "('array', size, inner)",
    "record": "('record', type_name, fields)",
    "encoded": "('encoded', inner, encoding)",
}


def _canonical_field_spec(spec: Any) -> Any:
    if isinstance(spec, str):
        text = spec.strip()
        for wrapper in ("vector", "rvec", "optional"):
            if text.startswith(f"{wrapper}<") and text.endswith(">"):
                return (wrapper, _canonical_field_spec(text[len(wrapper) + 1 : -1]))
        if text.lower() in _RNTUPLE_TYPE_ALIASES:
            return _RNTUPLE_TYPE_ALIASES[text.lower()]
        raise ValueError(f"unknown RNTuple field type {spec!r}")
    if not isinstance(spec, tuple) or len(spec) < 2:
        raise TypeError(f"RNTuple field spec must be a type string or tagged tuple, got {type(spec).__name__}")
    tag, *rest = spec
    if tag in ("vector", "rvec", "optional"):
        if len(rest) != 1:
            raise ValueError(f"RNTuple field spec {tag!r} expects 2 elements")
        return (tag, _canonical_field_spec(rest[0]))
    if tag not in _RNTUPLE_TUPLE_SPECS:
        raise ValueError(f"unknown RNTuple field spec tag {tag!r}")
    if len(rest) != 2:
        raise ValueError(f"RNTuple {tag!r} field spec expects {_RNTUPLE_TUPLE_SPECS[tag]}")
    if tag == "array":
        return (tag, int(rest[0]), _canonical_field_spec(rest[1]))
    if tag == "record":
        return (tag, str(rest[0]), [(str(name), _canonical_field_spec(inner)) for name, inner in rest[1]])
    return (tag, _canonical_field_spec(rest[0]), str(rest[1]))


def _coerce_scalar_ndarray(arr: _np.ndarray, spec: str, dtype: _np.dtype[Any]) -> _np.ndarray:
    """Coerce a NumPy array to ``dtype`` for RNTuple field ``spec``, rejecting lossy conversions."""
    if arr.ndim != 1:
        raise ValueError(f"expected 1D array for scalar RNTuple field {spec!r}, got {arr.ndim}D")
    kind = arr.dtype.kind
    if arr.size == 0:
        return _np.empty(0, dtype=dtype)
    if kind in "USVc":
        raise TypeError(f"cannot pack array of dtype {arr.dtype} into RNTuple field {spec!r}")
    if kind == "O":
        return _pack_scalar_sequence(arr.tolist(), spec, dtype)
    if spec == "bool" and kind != "b":
        raise TypeError(f"cannot pack array of dtype {arr.dtype} into 'bool' RNTuple field")
    if dtype.kind in "iu":
        if kind in "fb":
            raise TypeError(f"cannot pack array of dtype {arr.dtype} into integer RNTuple field {spec!r}")
        if arr.dtype != dtype:
            low, high, limits = int(arr.min()), int(arr.max()), _np.iinfo(dtype)
            if low < limits.min or high > limits.max:
                raise ValueError(
                    f"values [{low}, {high}] out of range for RNTuple field {spec!r} ([{limits.min}, {limits.max}])"
                )
    if dtype.kind == "f" and kind == "b":
        raise TypeError(f"cannot pack bool array into floating RNTuple field {spec!r}")
    return _np.ascontiguousarray(arr, dtype=dtype)


def _pack_scalar_sequence(items: list[Any], spec: str, dtype: _np.dtype[Any]) -> _np.ndarray:
    if any(item is None for item in items):
        raise ValueError(f"unexpected None value in non-optional RNTuple field {spec!r}")
    if spec == "bool":
        if not all(isinstance(item, (bool, _np.bool_)) for item in items):
            raise TypeError("expected bool values for RNTuple field 'bool'")
        return _np.asarray(items, dtype=dtype)
    if dtype.kind in "iu":
        limits = _np.iinfo(dtype)
        for item in items:
            if isinstance(item, bool) or not isinstance(item, (int, _np.integer)):
                raise TypeError(f"expected integer values for RNTuple field {spec!r}, got {type(item).__name__}")
            if not limits.min <= item <= limits.max:
                raise ValueError(
                    f"value {int(item)} out of range for RNTuple field {spec!r} ([{limits.min}, {limits.max}])"
                )
        return _np.asarray(items, dtype=dtype)
    for item in items:
        if isinstance(item, bool) or not isinstance(item, (int, float, _np.integer, _np.floating)):
            raise TypeError(f"expected numeric values for RNTuple field {spec!r}, got {type(item).__name__}")
    return _np.asarray(items, dtype=dtype)


def _split_optional(items: list[Any]) -> tuple[_np.ndarray, list[Any]]:
    """Split ``items`` into a boolean validity mask and the list of non-``None`` values."""
    return _np.array([item is not None for item in items], dtype=bool), [item for item in items if item is not None]


def _flatten_rows(rows: list[Any], kind: str, expected: str, spec: Any) -> tuple[_np.ndarray, list[Any]]:
    """Convert a sequence of lists into `(int64_offsets, flattened_items)`."""
    items: list[Any] = []
    offsets = [0]
    for row in rows:
        if row is None:
            raise ValueError(f"unexpected None row in non-optional {kind} field {spec!r}")
        if not isinstance(row, (_np.ndarray, JaggedArray, NestedArray)) and not _is_sequence(row):
            raise TypeError(f"expected {expected} {kind} field {spec!r}, got {type(row).__name__}")
        items.extend(row.tolist() if isinstance(row, _np.ndarray) else row)
        offsets.append(len(items))
    return _np.array(offsets, dtype=_np.int64), items


def _pack_rntuple_for_spec(col: Any, spec: Any) -> tuple[Any, ...]:
    """Pack a columnar batch against an explicit RNTuple field specification."""
    canon = _canonical_field_spec(spec)
    kind = canon[0] if isinstance(canon, tuple) else canon
    if kind == "encoded":
        return _pack_rntuple_for_spec(col, canon[1])
    if (column := _as_arrow(col)) is not None:
        return _pack_arrow_for_spec(column, canon)
    if isinstance(col, _np.ndarray) and col.dtype.kind == "O" and col.ndim == 1:
        col = col.tolist()

    if kind == "optional":
        if isinstance(col, (_np.ndarray, JaggedArray, NestedArray)):
            valid, held = _np.ones(len(col), dtype=bool), col
        elif _is_sequence(col):
            valid, held = _split_optional(col)
        else:
            raise TypeError(f"unsupported column type {type(col).__name__} for optional field {spec!r}")
        return ("optional", valid, _pack_rntuple_for_spec(held, canon[1]))

    if kind in ("vector", "rvec"):
        items: Any
        if isinstance(col, JaggedArray):
            offsets, items = col.offsets, col.values
        elif isinstance(col, NestedArray):
            if col.depth == 0:
                raise ValueError("empty NestedArray has depth 0")
            offsets, *inner = col.offsets
            items = NestedArray(inner, col.values) if inner else col.values
        elif isinstance(col, _np.ndarray) and col.ndim == 2:
            offsets, items = _np.arange(col.shape[0] + 1) * col.shape[1], col.reshape(-1)
        elif isinstance(col, _np.ndarray) and col.shape != (0,):
            raise TypeError(f"cannot pack {col.ndim}D ndarray into collection field {spec!r}")
        elif isinstance(col, _np.ndarray) or _is_sequence(col):
            offsets, items = _flatten_rows(list(col), "collection", "sequence element in", spec)
        else:
            raise TypeError(f"unsupported column type {type(col).__name__} for collection field {spec!r}")
        return (
            "collection",
            _np.ascontiguousarray(offsets, dtype=_np.int64),
            _pack_rntuple_for_spec(items, canon[1]),
        )

    if kind == "array":
        size = canon[1]
        if isinstance(col, _np.ndarray) and col.ndim >= 2:
            if col.shape[1] != size:
                raise ValueError(f"array field {spec!r} expects width {size}, got {col.shape[1]}")
            items = col.reshape((col.shape[0] * size, *col.shape[2:]))
        elif isinstance(col, _np.ndarray) and col.shape != (0,):
            raise ValueError(f"array field {spec!r} expects 2D+ array, got {col.ndim}D")
        elif isinstance(col, _np.ndarray) or _is_sequence(col):
            offsets, items = _flatten_rows(list(col), "array", "fixed-size sequence for", spec)
            for length in _np.diff(offsets):
                if length != size:
                    raise ValueError(f"array field {spec!r} expects length {size}, got {length}")
        else:
            raise TypeError(f"unsupported column type {type(col).__name__} for array field {spec!r}")
        return ("array", size, _pack_rntuple_for_spec(items, canon[2]))

    if kind == "record":
        fields = canon[2]
        if isinstance(col, Mapping):
            columns, length = _record_columns(col, fields)
        elif _is_sequence(col):
            columns, length = _record_columns_of_rows(col, fields), len(col)
        else:
            raise TypeError(f"unsupported column type {type(col).__name__} for record field {spec!r}")
        data = [(name, _pack_rntuple_for_spec(column, inner)) for column, (name, inner) in zip(columns, fields)]
        return ("record", length, data)

    if kind == "string":
        if isinstance(col, _np.ndarray):
            if col.ndim != 1:
                raise ValueError(f"expected 1D array for 'string' field, got {col.ndim}D")
            if col.size and col.dtype.kind not in "US":
                raise TypeError(f"cannot pack array of dtype {col.dtype} into 'string' field")
            return ("strings", [s.decode("utf-8") if isinstance(s, bytes) else s for s in col.tolist()])
        if not _is_sequence(col):
            raise TypeError(f"unsupported column type {type(col).__name__} for 'string' field")
        for item in col:
            if item is None:
                raise ValueError("unexpected None value in non-optional 'string' field")
            if not isinstance(item, str):
                raise TypeError(f"expected str values for 'string' field, got {type(item).__name__}")
        return ("strings", list(col))

    dtype = _RNTUPLE_SCALAR_DTYPES[canon]
    if isinstance(col, _np.ndarray):
        return ("values", _coerce_scalar_ndarray(col, canon, dtype))
    if _is_sequence(col):
        return ("values", _pack_scalar_sequence(list(col), canon, dtype))
    raise TypeError(f"unsupported column type {type(col).__name__} for scalar field {spec!r}")


def _record_columns(columns: Mapping[str, Any], fields: list[tuple[str, Any]]) -> tuple[list[Any], int]:
    """Extract aligned per-field columns from a mapping and return `(columns, row_count)`."""
    length = None
    for name, _ in fields:
        if name not in columns:
            raise ValueError(f"missing record field {name!r}")
        length = len(columns[name]) if length is None else length
        if len(columns[name]) != length:
            raise ValueError(f"record field {name!r} length {len(columns[name])} != {length}")
    return [columns[name] for name, _ in fields], length or 0


def _record_columns_of_rows(rows: Sequence[Any], fields: list[tuple[str, Any]]) -> list[list[Any]]:
    """Transpose row-oriented dicts or tuples into per-field column lists."""
    columns: list[list[Any]] = [[] for _ in fields]
    for row in rows:
        if isinstance(row, Mapping):
            for column, (name, _) in zip(columns, fields):
                if name not in row:
                    raise ValueError(f"missing record field {name!r}")
                column.append(row[name])
        elif _is_sequence(row):
            if len(row) != len(fields):
                raise ValueError(f"record expects {len(fields)} fields, got {len(row)}")
            for column, value in zip(columns, row):
                column.append(value)
        else:
            raise TypeError(f"expected dict or sequence for record entry, got {type(row).__name__}")
    return columns


def _as_arrow(col: Any) -> Any:
    """Convert an Arrow, Polars, or Awkward column to an Arrow array, or return ``None`` for other types."""
    module = type(col).__module__
    if module.startswith("awkward"):
        import awkward as ak

        return ak.to_arrow(col, extensionarray=False)
    if module.startswith("polars"):
        return col.to_arrow()
    return col if module.startswith("pyarrow") else None


_DTYPE_TO_RNTUPLE_TYPE = {dtype: name for name, dtype in _RNTUPLE_SCALAR_DTYPES.items() if name not in ("char", "byte")}


def _infer_scalars(values: _np.ndarray) -> tuple[str, tuple[str, _np.ndarray]]:
    name = _DTYPE_TO_RNTUPLE_TYPE.get(values.dtype.newbyteorder("="))
    if name is None:
        raise TypeError(f"unsupported NumPy dtype for RNTuple: {values.dtype}")
    return name, ("values", _np.ascontiguousarray(values))


def _infer_and_pack_rntuple(col: Any, name: str) -> tuple[Any, tuple[Any, ...]]:
    """Infer an RNTuple FieldSpec and pack a columnar batch from NumPy, PyArrow, Awkward, Polars, or Python lists."""
    if (column := _as_arrow(col)) is not None:
        null_paths: set[tuple[str, ...]] = set()
        _find_nulls(column, (name,), null_paths)
        spec = _arrow_type_to_rntuple_spec(column.type, (name,), null_paths)
        return spec, _pack_arrow_for_spec(column, spec)
    if isinstance(col, (JaggedArray, NestedArray)):
        spec, data = _infer_scalars(col.values)
        for level in reversed([col.offsets] if isinstance(col, JaggedArray) else col.offsets):
            spec = ("vector", spec)
            data = ("collection", _np.ascontiguousarray(level, dtype=_np.int64), data)
        return spec, data
    if isinstance(col, _np.ndarray):
        if col.ndim == 1 and col.dtype.kind in "US":
            return "string", _pack_rntuple_for_spec(col, "string")
        if col.ndim == 1:
            return _infer_scalars(col)
        if col.ndim == 2:
            spec, data = _infer_scalars(col.reshape(-1))
            return ("array", col.shape[1], spec), ("array", col.shape[1], data)
        raise ValueError(f"unsupported NumPy ndarray dimension {col.ndim} for RNTuple field")
    if not isinstance(col, Sequence):
        raise TypeError(f"unsupported RNTuple column type: {type(col).__name__}")

    items = list(col)
    if not items:
        return _infer_scalars(_np.empty(0, dtype=_np.float64))
    if any(item is None for item in items):
        valid, held = _split_optional(items)
        spec, data = _infer_and_pack_rntuple(held, name)
        return ("optional", spec), ("optional", valid, data)
    first = items[0]
    if isinstance(first, str):
        return "string", ("strings", items)
    if isinstance(first, dict):
        fields = [(key, *_infer_and_pack_rntuple([row[key] for row in items], key)) for key in first]
        specs = [(key, spec) for key, spec, _ in fields]
        return ("record", "", specs), ("record", len(items), [(key, data) for key, _, data in fields])
    if isinstance(first, (list, tuple, _np.ndarray)):
        offsets = _np.cumsum([0, *map(len, items)], dtype=_np.int64)
        spec, data = _infer_and_pack_rntuple([item for row in items for item in row], name)
        return ("vector", spec), ("collection", offsets, data)
    return _infer_scalars(_np.asarray(items))


def _columns_by_name(data: Any) -> dict[str, Any]:
    module = type(data).__module__
    if module.startswith("pyarrow"):
        return {name: data.column(name) for name in data.column_names}
    if module.startswith("polars"):
        return {name: data[name] for name in data.columns}
    if isinstance(data, Mapping):
        return dict(data)
    raise TypeError("expected a dict/mapping of columns, a pyarrow.Table, or a polars.DataFrame")


def _pack_columns(
    data: Any, schema: Mapping[str, Any] | Sequence[tuple[str, Any]] | None
) -> tuple[list[tuple[str, Any]], list[tuple[Any, ...]]]:
    """Build `(field_specs, packed_columns)` using explicit ``schema`` entries where given and inferring the rest."""
    columns = _columns_by_name(data)
    known = dict(schema or {})
    unknown_columns = [name for name in known if name not in columns]
    if unknown_columns:
        raise ValueError(f"schema names unknown column(s) not in data: {unknown_columns!r}")
    fields, packed = [], []
    for name, col in columns.items():
        if name in known:
            spec, data = known[name], _pack_rntuple_for_spec(col, known[name])
        else:
            spec, data = _infer_and_pack_rntuple(col, name)
        fields.append((name, spec))
        packed.append(data)
    return fields, packed


def _hist_to_eff_tuple(h: Histogram) -> tuple[Any, ...]:
    axes = [a.edges.tolist() if a.variable_edges else (a.bins, a.min, a.max) for a in h.axes[: h.dimension]]
    sumw2 = h.sumw2.tolist() if h.sumw2.size > 0 else None
    return (h.class_name, h.name, h.title, axes, h.contents.tolist(), sumw2, h.entries)


def _normalize_profile_axes(axes: Any) -> list[Any]:
    def all_numbers(values: Any) -> bool:
        return all(isinstance(x, (int, float, _np.number)) and not isinstance(x, bool) for x in values)

    # Single 1D fixed axis: (bins, min, max)
    if isinstance(axes, tuple) and len(axes) == 3 and isinstance(axes[0], int) and all_numbers(axes):
        return [axes]
    # Single 1D variable axis: [e0, e1, ...]
    if isinstance(axes, (list, _np.ndarray)) and len(axes) >= 2 and all_numbers(axes):
        return [[float(x) for x in axes]]
    return list(axes)


def _flatten_grid_values(data: Any, dim: int) -> list[float]:
    grid = _np.asarray(data, dtype=_np.float64)
    # Bin index along x varies fastest (transpose from ROOT's x-major flat layout).
    return (grid.T if grid.ndim == dim else grid).reshape(-1).tolist()


def _normalize_labels(labels: Sequence[Sequence[tuple[int, str]]] | None) -> list[list[tuple[int, str]]] | None:
    """Normalize optional axis bin labels into a 3-element list covering `(x, y, z)`."""
    if labels is None:
        return None
    given = [[(int(number), str(label)) for number, label in axis] for axis in labels[:3]]
    return given + [[] for _ in range(3 - len(given))]


class _Writer:
    _inner: Any

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type: Any, _exc: Any, _tb: Any) -> None:
        if exc_type is None:
            self.finish()

    def finish(self) -> None:
        self._inner.finish()

    close = finish


class _BaseWriter(_Writer):
    _update: bool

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
            _os.fspath(path), self._update, compression, level, basket_size, large_file_threshold, time
        )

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
        axes = list(axes)
        dim = len(axes)
        self._inner.write_histogram(
            directory,
            cls or f"TH{dim}D",
            name,
            title,
            axes,
            _flatten_grid_values(values, dim),
            None if variances is None else _flatten_grid_values(variances, dim),
            entries,
            with_flows,
            x_title,
            y_title,
            z_title,
            _normalize_labels(labels),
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
        axes = _normalize_profile_axes(axes)
        dim = len(axes)
        self._inner.write_profile(
            directory,
            name,
            title,
            axes,
            _flatten_grid_values(contents, dim),
            _flatten_grid_values(sumw2, dim),
            _flatten_grid_values(bin_entries, dim),
            None if bin_sumw2 is None else _flatten_grid_values(bin_sumw2, dim),
            error_mode,
            min,
            max,
            entries,
            x_title,
            y_title,
            z_title,
            _normalize_labels(labels),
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
        errors = [None if error is None else list(error) for error in (ex_low, ex_high, ey_low, ey_high)]
        self._inner.write_graph(directory, name, title, list(x), list(y), *errors)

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
        specs = list(schema.items() if isinstance(schema, Mapping) else schema)
        names = [name for name, _ in specs]

        def encoded() -> Iterator[list[tuple[Any, ...]]]:
            for batch in batches:
                columns = [batch[name] for name in names] if isinstance(batch, Mapping) else batch
                yield [_encode_tree_column(col) for col in columns]

        self._inner.write_tree_stream(directory, name, specs, encoded(), title)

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
        fields, packed = _pack_columns(data, schema)
        self._inner.write_rntuple_stream(
            directory,
            name,
            fields,
            [packed],
            description,
            compression,
            level,
            page_size,
            cluster_entries,
            checksums,
        )


class FileWriter(_BaseWriter):
    """Streaming 32-bit / 64-bit (>2 GiB) ROOT file writer."""

    _update = False


class FileUpdater(_BaseWriter):
    """Safe in-place ROOT ``UPDATE`` mode writer (validates before mutating; leaves untouched records verbatim)."""

    _update = True


class RNTupleWriter(_Writer):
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
        self._fields = list(schema.items() if isinstance(schema, Mapping) else schema)
        self._inner = _ext._RNTupleWriter(
            _os.fspath(path),
            name,
            self._fields,
            description,
            compression,
            level,
            page_size,
            cluster_entries,
            checksums,
        )

    @property
    def entries(self) -> int:
        return self._inner.entries

    def fill(self, row: Mapping[str, Any] | Sequence[Any]) -> None:
        """Append one entry (mapping field names to values, or a sequence in schema order)."""
        self._inner.fill([row[name] for name, _ in self._fields] if isinstance(row, Mapping) else list(row))

    def fill_batch(self, batch: Any) -> None:
        """Append a columnar batch (dict, ``pyarrow.Table``, or ``polars.DataFrame``) packed against the declared schema."""
        columns = _columns_by_name(batch)
        self._inner.fill_batch([_pack_rntuple_for_spec(columns[name], spec) for name, spec in self._fields])

    def commit_cluster(self) -> None:
        self._inner.commit_cluster()

    def commit_cluster_group(self) -> None:
        self._inner.commit_cluster_group()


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
    fields, packed = _pack_columns(data, schema)
    writer = _ext._RNTupleWriter(
        _os.fspath(path),
        name,
        fields,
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
