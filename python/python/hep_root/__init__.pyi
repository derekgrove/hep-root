from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Iterable, Iterator, Literal, Mapping, NamedTuple, Sequence, TypeAlias

import numpy as np

__version__: str

_Library: TypeAlias = Literal[
    "np",
    "numpy",
    "arrow",
    "pyarrow",
    "ak",
    "awkward",
    "polars",
    "pl",
    "pd",
    "pandas",
    "py",
    "python",
]

def classify(class_name: str) -> str: ...

class ReadStats(NamedTuple):
    requests: int
    ranges: int
    bytes: int

@dataclass(frozen=True)
class KeyInfo:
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
    files_merged: int
    objects_merged: int
    trees_merged: int
    trees_fast_copied: int
    trees_reencoded: int
    rntuples_merged: int
    directories_created: int
    objects_skipped: list[tuple[str, str]] = ...

@dataclass(frozen=True)
class ConvertReport:
    entries: int
    fields_converted: list[str]
    branches_skipped: list[tuple[str, str]]
    clusters: int

@dataclass(frozen=True)
class ProxyStatus:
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

def proxy_status(proxy: str | None = None) -> ProxyStatus: ...
def resolve_url(url: str, *, door: str | None = None) -> dict[str, Any]: ...

@dataclass(frozen=True, slots=True)
class JaggedArray:
    offsets: np.ndarray
    values: np.ndarray
    def __len__(self) -> int: ...
    def __getitem__(self, index: int | slice) -> Any: ...
    def __iter__(self) -> Iterator[np.ndarray]: ...
    def __eq__(self, other: object) -> bool: ...
    def to_list(self) -> list[list[Any]]: ...
    def to_arrow(self) -> Any: ...
    def to_awkward(self) -> Any: ...
    def to_polars(self) -> Any: ...

@dataclass(frozen=True, slots=True)
class NestedArray:
    offsets: list[np.ndarray]
    values: np.ndarray
    @property
    def depth(self) -> int: ...
    def __len__(self) -> int: ...
    def __getitem__(self, index: int | slice) -> Any: ...
    def __iter__(self) -> Iterator[Any]: ...
    def __eq__(self, other: object) -> bool: ...
    def to_list(self) -> list[Any]: ...
    def to_arrow(self) -> Any: ...
    def to_awkward(self) -> Any: ...
    def to_polars(self) -> Any: ...

@dataclass(frozen=True)
class Variable:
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
    correlation: np.ndarray
    covariance: np.ndarray
    global_correlations: np.ndarray
    def parameter(self, name: str) -> Variable | None: ...
    def correlation_between(self, a: str, b: str) -> float | None: ...
    def to_dict(self) -> dict[str, Any]: ...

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
    kind: str
    name: str
    title: str
    bins: int
    min: float | None
    max: float | None
    edges: np.ndarray | None
    uniform: bool
    states: list[tuple[str, int]]
    def __len__(self) -> int: ...

@dataclass(frozen=True)
class DataHist:
    name: str
    title: str
    axes: list[DataHistAxis]
    weights: np.ndarray
    sumw2: np.ndarray
    errors_low: np.ndarray
    errors_high: np.ndarray
    bin_volumes: np.ndarray
    bin_errors: np.ndarray
    sum_entries: float
    @property
    def num_bins(self) -> int: ...

@dataclass(frozen=True)
class DataColumn:
    kind: str
    name: str
    title: str
    values: np.ndarray | None
    states: list[tuple[str, int]]
    indices: np.ndarray | None

@dataclass(frozen=True)
class DataSetData:
    name: str
    title: str
    store_class: str
    entries: int
    sum_entries: float | None
    weight_variable: str | None
    columns: list[DataColumn]
    weights: np.ndarray | None
    weight_errors_low: np.ndarray | None
    weight_errors_high: np.ndarray | None
    def column(self, name: str) -> DataColumn | None: ...
    def real_column(self, name: str) -> np.ndarray | None: ...
    def category_column(self, name: str) -> tuple[list[tuple[str, int]], np.ndarray] | None: ...

@dataclass(frozen=True)
class HistPdf:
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
    name: str
    title: str
    expression: str
    dependents: list[str]
    servers: list[str]

@dataclass(frozen=True)
class ModelConfig:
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
    name: str
    title: str
    var_name: str
    values: np.ndarray
    weights: np.ndarray

@dataclass(frozen=True)
class HypoTestResult:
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
    def cl_b(self) -> float: ...
    @property
    def cls_b(self) -> float: ...
    @property
    def cl_s(self) -> float: ...

@dataclass(frozen=True)
class HypoTestInverterPoint:
    x: float
    result: HypoTestResult
    expected_pvalues: SamplingDistribution | None

@dataclass(frozen=True)
class HypoTestInverterResult:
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
    name: str
    old: Variable
    new: Variable
    value_changed: bool
    error_changed: bool
    range_changed: bool
    constant_changed: bool

@dataclass(frozen=True)
class CategoryDiff:
    name: str
    old: Category
    new: Category
    states_changed: bool
    index_changed: bool

@dataclass(frozen=True)
class NodeDiff:
    name: str
    old_class: str
    new_class: str

@dataclass(frozen=True)
class DatasetDiff:
    name: str
    old: Dataset
    new: Dataset

@dataclass(frozen=True)
class SnapshotDiff:
    name: str
    members_added: list[str]
    members_removed: list[str]
    variables_changed: list[VariableDiff]

@dataclass(frozen=True)
class WorkspaceDiff:
    variables_added: list[Variable] = ...
    variables_removed: list[Variable] = ...
    variables_changed: list[VariableDiff] = ...
    categories_added: list[Category] = ...
    categories_removed: list[Category] = ...
    categories_changed: list[CategoryDiff] = ...
    nodes_added: list[Node] = ...
    nodes_removed: list[Node] = ...
    nodes_changed: list[NodeDiff] = ...
    datasets_added: list[Dataset] = ...
    datasets_removed: list[Dataset] = ...
    datasets_changed: list[DatasetDiff] = ...
    snapshots_added: list[NamedSet] = ...
    snapshots_removed: list[NamedSet] = ...
    snapshots_changed: list[SnapshotDiff] = ...
    def is_empty(self) -> bool: ...

@dataclass(frozen=True)
class Workspace:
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
    data_hists: list[DataHist] = ...
    data_sets: list[DataSetData] = ...
    hist_pdfs: list[HistPdf] = ...
    formulas: list[FormulaVar] = ...
    model_configs: list[ModelConfig] = ...
    hypo_test_results: list[HypoTestResult] = ...
    hypo_test_inverter_results: list[HypoTestInverterResult] = ...
    def class_of(self, name: str) -> str | None: ...
    def variable(self, name: str) -> Variable | None: ...
    def data_hist(self, name: str) -> DataHist | None: ...
    def data_set(self, name: str) -> DataSetData | None: ...
    def hist_pdf(self, name: str) -> HistPdf | None: ...
    def formula(self, name: str) -> FormulaVar | None: ...
    def model_config(self, name: str) -> ModelConfig | None: ...
    def hypo_test_result(self, name: str) -> HypoTestResult | None: ...
    def hypo_test_inverter_result(self, name: str) -> HypoTestInverterResult | None: ...
    def diff(self, other: Workspace) -> WorkspaceDiff: ...

@dataclass(frozen=True)
class Axis:
    name: str
    title: str
    bins: int
    min: float
    max: float
    edges: np.ndarray
    variable_edges: bool
    labels: list[tuple[int, str]]

@dataclass(frozen=True)
class Histogram:
    class_name: str
    name: str
    title: str
    dimension: int
    entries: float
    axes: list[Axis]
    contents: np.ndarray
    sumw2: np.ndarray
    stats: np.ndarray
    bin_error_option: str
    def values(self, *, flow: bool = False) -> np.ndarray: ...
    def variances(self, *, flow: bool = False) -> np.ndarray: ...
    def errors(self, *, flow: bool = False) -> np.ndarray: ...
    def find_bin(
        self,
        x: float,
        y: float | None = None,
        z: float | None = None,
    ) -> int | tuple[int, int] | tuple[int, int, int]: ...
    def integral_and_error(
        self,
        x_bins: int | tuple[int, int] | None = None,
        y_bins: int | tuple[int, int] | None = None,
        z_bins: tuple[int, int] | None = None,
        *,
        flow: bool = False,
    ) -> tuple[float, float]: ...
    def integral(
        self,
        x_bins: int | tuple[int, int] | None = None,
        y_bins: int | tuple[int, int] | None = None,
        z_bins: tuple[int, int] | None = None,
        *,
        flow: bool = False,
    ) -> float: ...
    def mean(self) -> float: ...
    def std_dev(self) -> float: ...
    def rebin(self, group: int) -> Histogram1D: ...
    def errors_poisson(self, level: float = 0.682689492) -> tuple[np.ndarray, np.ndarray]: ...
    def projection_x(
        self,
        y_bins: tuple[int, int] | None = None,
        z_bins: tuple[int, int] | None = None,
        *,
        flow: bool = False,
    ) -> Histogram1D: ...
    def projection_y(
        self,
        x_bins: tuple[int, int] | None = None,
        z_bins: tuple[int, int] | None = None,
        *,
        flow: bool = False,
    ) -> Histogram1D: ...
    def projection_z(
        self,
        x_bins: tuple[int, int] | None = None,
        y_bins: tuple[int, int] | None = None,
        *,
        flow: bool = False,
    ) -> Histogram1D: ...
    def project_xy(
        self,
        z_bins: tuple[int, int] | None = None,
        *,
        flow: bool = False,
    ) -> Histogram2D: ...
    def to_hist(self) -> Any: ...

@dataclass(frozen=True)
class Histogram1D(Histogram): ...

@dataclass(frozen=True)
class Histogram2D(Histogram): ...

@dataclass(frozen=True)
class Histogram3D(Histogram): ...

@dataclass(frozen=True)
class Profile:
    histogram: Histogram
    bin_entries: np.ndarray
    bin_sumw2: np.ndarray
    error_mode: str
    _values: np.ndarray
    _errors: np.ndarray
    _effective_entries: np.ndarray
    range: tuple[float, float]
    profile_stats: tuple[float, float]
    def values(self, *, flow: bool = False) -> np.ndarray: ...
    def errors(self, *, flow: bool = False) -> np.ndarray: ...
    def effective_entries(self, *, flow: bool = False) -> np.ndarray: ...

@dataclass(frozen=True)
class Efficiency:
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
    _values: np.ndarray
    _errors_low: np.ndarray
    _errors_high: np.ndarray
    def values(self, *, flow: bool = False) -> np.ndarray: ...
    def errors_low(self, *, flow: bool = False) -> np.ndarray: ...
    def errors_high(self, *, flow: bool = False) -> np.ndarray: ...

@dataclass(frozen=True)
class Graph:
    class_name: str
    name: str
    title: str
    x: np.ndarray
    y: np.ndarray
    z: np.ndarray | None
    ex_low: np.ndarray
    ex_high: np.ndarray
    ey_low: np.ndarray
    ey_high: np.ndarray
    ez_low: np.ndarray | None
    ez_high: np.ndarray | None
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
    values: np.ndarray

@dataclass(frozen=True)
class Matrix:
    class_name: str
    rows: int
    cols: int
    row_lower_bound: int
    col_lower_bound: int
    symmetric: bool
    tolerance: float
    values: np.ndarray

@dataclass(frozen=True)
class SparseHistogram:
    class_name: str
    name: str
    title: str
    axes: list[Axis]
    entries: float
    tsumw: float
    tsumw2: float
    tsumwx: np.ndarray
    tsumwx2: np.ndarray
    coordinates: np.ndarray
    contents: np.ndarray
    sumw2: np.ndarray | None

@dataclass(frozen=True)
class NdHistogram:
    class_name: str
    name: str
    title: str
    axes: list[Axis]
    entries: float
    tsumw: float
    tsumw2: float
    tsumwx: np.ndarray
    tsumwx2: np.ndarray
    contents: np.ndarray
    sumw2: np.ndarray

class Tree:
    def __init__(self, inner: Any) -> None: ...
    def close(self) -> None: ...
    def __enter__(self) -> Tree: ...
    def __exit__(self, *exc: object) -> None: ...
    @property
    def name(self) -> str: ...
    @property
    def title(self) -> str: ...
    @property
    def entries(self) -> int: ...
    @property
    def branches(self) -> list[BranchInfo]: ...
    def branch_names(self) -> list[str]: ...
    def array(
        self,
        branch: str,
        *,
        start: int | None = None,
        stop: int | None = None,
        entry_start: int | None = None,
        entry_stop: int | None = None,
        library: _Library = "np",
    ) -> Any: ...
    def arrays(
        self,
        branches: Sequence[str] | None = None,
        *,
        start: int | None = None,
        stop: int | None = None,
        entry_start: int | None = None,
        entry_stop: int | None = None,
        library: _Library = "np",
    ) -> Any: ...
    def iterate(
        self,
        branches: Sequence[str] | None = None,
        *,
        step_size: int = 100_000,
        start: int | None = None,
        stop: int | None = None,
        entry_start: int | None = None,
        entry_stop: int | None = None,
        library: _Library = "np",
    ) -> Iterator[Any]: ...

class RNTuple:
    def __init__(self, inner: Any) -> None: ...
    def close(self) -> None: ...
    def __enter__(self) -> RNTuple: ...
    def __exit__(self, *exc: object) -> None: ...
    @property
    def name(self) -> str: ...
    @property
    def description(self) -> str: ...
    @property
    def entries(self) -> int: ...
    @property
    def clusters(self) -> int: ...
    @property
    def fields(self) -> list[dict[str, Any]]: ...
    @property
    def top_fields(self) -> list[str]: ...
    def array(
        self,
        field: str,
        *,
        start: int | None = None,
        stop: int | None = None,
        entry_start: int | None = None,
        entry_stop: int | None = None,
        library: _Library = "np",
    ) -> Any: ...
    def arrays(
        self,
        fields: Sequence[str] | None = None,
        *,
        start: int | None = None,
        stop: int | None = None,
        entry_start: int | None = None,
        entry_stop: int | None = None,
        library: _Library = "np",
    ) -> Any: ...
    def iterate(
        self,
        fields: Sequence[str] | None = None,
        *,
        step_size: int = 100_000,
        start: int | None = None,
        stop: int | None = None,
        entry_start: int | None = None,
        entry_stop: int | None = None,
        library: _Library = "np",
    ) -> Iterator[Any]: ...

class Directory:
    def __init__(self, file: RootFile, path: str) -> None: ...
    def close(self) -> None: ...
    def __enter__(self) -> Directory: ...
    def __exit__(self, *exc: object) -> None: ...
    @property
    def path(self) -> str: ...
    def keys(self, *, latest: bool = True, recursive: bool = False, max_depth: int = 32) -> list[KeyInfo]: ...
    def __getitem__(self, key: str) -> Any: ...
    def __contains__(self, key: object) -> bool: ...
    def __repr__(self) -> str: ...

class RootFile:
    def __init__(self, source: Any, *, threads: int = 0, storage_options: Mapping[str, Any] | None = None) -> None: ...
    @classmethod
    def from_bytes(cls, data: bytes | bytearray | memoryview, *, threads: int = 0, name: str = "memory") -> RootFile: ...
    @classmethod
    def from_file_like(cls, obj: Any, size: int | None = None, *, description: str | None = None, threads: int = 0) -> RootFile: ...
    def close(self) -> None: ...
    @property
    def closed(self) -> bool: ...
    def __enter__(self) -> RootFile: ...
    def __exit__(self, *exc: object) -> None: ...
    @property
    def path(self) -> str: ...
    @property
    def version(self) -> int: ...
    @property
    def decompression_threads(self) -> int: ...
    @decompression_threads.setter
    def decompression_threads(self, threads: int) -> None: ...
    def trace_ranges(self, enabled: bool = True) -> None: ...
    def traced_ranges(self) -> list[tuple[int, int]]: ...
    def stats(self) -> ReadStats: ...
    def keys(self, directory: str = "", *, latest: bool = True, recursive: bool = False, max_depth: int = 32) -> list[KeyInfo]: ...
    def __contains__(self, key: object) -> bool: ...
    def __getitem__(self, key: str) -> Any: ...
    def list_trees(self) -> dict[str, Any]: ...
    def tree(self, path: str) -> Tree: ...
    def rntuple(self, path: str) -> RNTuple: ...
    def fit_result(self, path: str) -> FitResult: ...
    def variables(self, path: str) -> list[Variable]: ...
    def workspace(self, path: str) -> Workspace: ...
    def diff_workspace(self, path: str, other: RootFile, other_path: str | None = None) -> WorkspaceDiff: ...
    def data_hist(self, path: str) -> DataHist: ...
    def data_set(self, path: str) -> DataSetData: ...
    def hist_pdf(self, path: str) -> HistPdf: ...
    def formula_var(self, path: str) -> FormulaVar: ...
    def model_config(self, path: str) -> ModelConfig: ...
    def hypo_test_result(self, path: str) -> HypoTestResult: ...
    def hypo_test_inverter_result(self, path: str) -> HypoTestInverterResult: ...
    def efficiency(self, path: str) -> Efficiency: ...
    def histogram(self, path: str) -> Histogram: ...
    def profile(self, path: str) -> Profile: ...
    def graph(self, path: str) -> Graph: ...
    def parameter(self, path: str) -> Parameter: ...
    def obj_string(self, path: str) -> str: ...
    def named(self, path: str) -> tuple[str, str]: ...
    def vector(self, path: str) -> Vector: ...
    def matrix(self, path: str) -> Matrix: ...
    def sparse_histogram(self, path: str) -> SparseHistogram: ...
    def nd_histogram(self, path: str) -> NdHistogram: ...
    def collection(self, path: str) -> list[tuple[dict[str, Any] | None, str]]: ...
    def map(self, path: str) -> list[tuple[dict[str, Any] | None, dict[str, Any] | None]]: ...
    def streamed(self, path: str) -> dict[str, Any]: ...

def open(source: Any, *, threads: int = 0, storage_options: Mapping[str, Any] | None = None) -> Any: ...

class TreeChain:
    def __init__(self, paths: Sequence[str | os.PathLike[str]], tree_path: str, *, threads: int = 0, storage_options: Mapping[str, Any] | None = None) -> None: ...
    def close(self) -> None: ...
    @property
    def closed(self) -> bool: ...
    def __enter__(self) -> TreeChain: ...
    def __exit__(self, *exc: object) -> None: ...
    @property
    def entries(self) -> int: ...
    @property
    def file_entries(self) -> list[int]: ...
    @property
    def decompression_threads(self) -> int: ...
    @decompression_threads.setter
    def decompression_threads(self, threads: int) -> None: ...
    def stats(self) -> ReadStats: ...
    def array(
        self,
        branch: str,
        *,
        start: int | None = None,
        stop: int | None = None,
        entry_start: int | None = None,
        entry_stop: int | None = None,
        library: _Library = "np",
    ) -> Any: ...
    def arrays(
        self,
        branches: Sequence[str],
        *,
        start: int | None = None,
        stop: int | None = None,
        entry_start: int | None = None,
        entry_stop: int | None = None,
        library: _Library = "np",
    ) -> Any: ...

class LazyTreeChain:
    def __init__(self, paths: Sequence[str | os.PathLike[str]], tree_path: str, *, max_open: int = 16, threads: int = 0, storage_options: Mapping[str, Any] | None = None) -> None: ...
    def close(self) -> None: ...
    @property
    def closed(self) -> bool: ...
    def __enter__(self) -> LazyTreeChain: ...
    def __exit__(self, *exc: object) -> None: ...
    @property
    def entries(self) -> int: ...
    @property
    def max_open(self) -> int: ...
    @property
    def open_count(self) -> int: ...
    @property
    def decompression_threads(self) -> int: ...
    @decompression_threads.setter
    def decompression_threads(self, threads: int) -> None: ...
    def stats(self) -> ReadStats: ...
    def array(
        self,
        branch: str,
        *,
        start: int | None = None,
        stop: int | None = None,
        entry_start: int | None = None,
        entry_stop: int | None = None,
        library: _Library = "np",
    ) -> Any: ...
    def arrays(
        self,
        branches: Sequence[str],
        *,
        start: int | None = None,
        stop: int | None = None,
        entry_start: int | None = None,
        entry_stop: int | None = None,
        library: _Library = "np",
    ) -> Any: ...
    def iterate(self, branches: Sequence[str], *, step_size: int = 100_000, library: _Library = "np") -> Iterator[Any]: ...

class RNTupleChain:
    def __init__(self, paths: Sequence[str | os.PathLike[str]], ntuple_path: str, *, threads: int = 0, storage_options: Mapping[str, Any] | None = None) -> None: ...
    def close(self) -> None: ...
    @property
    def closed(self) -> bool: ...
    def __enter__(self) -> RNTupleChain: ...
    def __exit__(self, *exc: object) -> None: ...
    @property
    def entries(self) -> int: ...
    @property
    def file_entries(self) -> list[int]: ...
    @property
    def decompression_threads(self) -> int: ...
    @decompression_threads.setter
    def decompression_threads(self, threads: int) -> None: ...
    def stats(self) -> ReadStats: ...
    def array(
        self,
        field: str,
        *,
        start: int | None = None,
        stop: int | None = None,
        entry_start: int | None = None,
        entry_stop: int | None = None,
        library: _Library = "np",
    ) -> Any: ...
    def arrays(
        self,
        fields: Sequence[str],
        *,
        start: int | None = None,
        stop: int | None = None,
        entry_start: int | None = None,
        entry_stop: int | None = None,
        library: _Library = "np",
    ) -> Any: ...

def iterate(
    files: Any,
    branches: Sequence[str] | None = None,
    *,
    step_size: int = 100_000,
    library: _Library = "np",
    max_open: int = 16,
    threads: int = 0,
    storage_options: Mapping[str, Any] | None = None,
) -> Iterator[Any]: ...

def concatenate(
    files: Any,
    branches: Sequence[str] | None = None,
    *,
    library: _Library = "np",
    max_open: int = 16,
    threads: int = 0,
    storage_options: Mapping[str, Any] | None = None,
) -> Any: ...

def merge(
    inputs: Sequence[str | os.PathLike[str]],
    output: str | os.PathLike[str],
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
) -> MergeReport: ...

def tree_to_rntuple(
    inputs: str | os.PathLike[str] | Sequence[str | os.PathLike[str]],
    tree_path: str,
    output: str | os.PathLike[str],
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
) -> ConvertReport: ...

def rntuple_to_parquet(
    input_path: Any,
    ntuple_path: str,
    output_parquet: str | os.PathLike[str],
    *,
    fields: Sequence[str] | None = None,
    batch_size: int = 65536,
    compression: str = "zstd",
    threads: int = 0,
    storage_options: Mapping[str, Any] | None = None,
) -> int: ...

def parquet_to_rntuple(
    input_parquet: str | os.PathLike[str],
    output_root: str | os.PathLike[str],
    ntuple_name: str = "Events",
    *,
    compression: str = "zstd",
    level: int | None = None,
    cluster_entries: int = 65536,
    page_size: int | None = None,
    checksums: bool = True,
    description: str | None = None,
) -> int: ...

def counted(counter: str, data: Any, *, dtype: Any = None) -> Any: ...
def vector(data: Any, *, dtype: Any = None) -> Any: ...
def tstring(data: Sequence[str]) -> Any: ...

class FileWriter:
    def __init__(self, path: str | os.PathLike[str], *, compression: str = "lz4", level: int | None = None, basket_size: int | None = None, large_file_threshold: int | None = None, time: int | None = None) -> None: ...
    def __enter__(self) -> FileWriter: ...
    def __exit__(self, exc_type: Any, _exc: Any, _tb: Any) -> None: ...
    def mkdir(self, path: str) -> None: ...
    def write_histogram(self, directory: str, name: str, axes: Sequence[Any], values: Any, *, variances: Any = None, title: str = "", cls: str | None = None, entries: float | None = None, with_flows: bool = False, x_title: str | None = None, y_title: str | None = None, z_title: str | None = None, labels: Sequence[Sequence[tuple[int, str]]] | None = None) -> None: ...
    def write_profile(self, directory: str, name: str, axes: Any, contents: Any, sumw2: Any, bin_entries: Any, *, title: str = "", bin_sumw2: Any = None, error_mode: str | None = None, min: float | None = None, max: float | None = None, entries: float | None = None, x_title: str | None = None, y_title: str | None = None, z_title: str | None = None, labels: Sequence[Sequence[tuple[int, str]]] | None = None) -> None: ...
    def write_graph(self, directory: str, name: str, x: Sequence[float], y: Sequence[float], *, title: str = "", ex_low: Sequence[float] | None = None, ex_high: Sequence[float] | None = None, ey_low: Sequence[float] | None = None, ey_high: Sequence[float] | None = None) -> None: ...
    def write_efficiency(self, directory: str, efficiency: Efficiency, *, name: str | None = None) -> None: ...
    def write_parameter(self, directory: str, name: str, value: bool | int | float) -> None: ...
    def write_obj_string(self, directory: str, name: str, value: str) -> None: ...
    def write_named(self, directory: str, name: str, title: str = "") -> None: ...
    def write_tree(self, directory: str, name: str, columns: Mapping[str, Any], *, title: str = "") -> None: ...
    def write_tree_stream(self, directory: str, name: str, schema: Mapping[str, Any] | Sequence[tuple[str, Any]], batches: Iterable[Mapping[str, Any] | Sequence[Any]], *, title: str = "") -> None: ...
    def write_rntuple(self, directory: str, name: str, data: Any, *, schema: Mapping[str, Any] | Sequence[tuple[str, Any]] | None = None, description: str | None = None, compression: str | None = "zstd", level: int | None = None, page_size: int | None = None, cluster_entries: int | None = None, checksums: bool | None = None) -> None: ...
    def finish(self) -> None: ...
    def close(self) -> None: ...

class FileUpdater:
    def __init__(self, path: str | os.PathLike[str], *, compression: str = "lz4", level: int | None = None, basket_size: int | None = None, large_file_threshold: int | None = None, time: int | None = None) -> None: ...
    def __enter__(self) -> FileUpdater: ...
    def __exit__(self, exc_type: Any, _exc: Any, _tb: Any) -> None: ...
    def mkdir(self, path: str) -> None: ...
    def write_histogram(self, directory: str, name: str, axes: Sequence[Any], values: Any, *, variances: Any = None, title: str = "", cls: str | None = None, entries: float | None = None, with_flows: bool = False, x_title: str | None = None, y_title: str | None = None, z_title: str | None = None, labels: Sequence[Sequence[tuple[int, str]]] | None = None) -> None: ...
    def write_profile(self, directory: str, name: str, axes: Any, contents: Any, sumw2: Any, bin_entries: Any, *, title: str = "", bin_sumw2: Any = None, error_mode: str | None = None, min: float | None = None, max: float | None = None, entries: float | None = None, x_title: str | None = None, y_title: str | None = None, z_title: str | None = None, labels: Sequence[Sequence[tuple[int, str]]] | None = None) -> None: ...
    def write_graph(self, directory: str, name: str, x: Sequence[float], y: Sequence[float], *, title: str = "", ex_low: Sequence[float] | None = None, ex_high: Sequence[float] | None = None, ey_low: Sequence[float] | None = None, ey_high: Sequence[float] | None = None) -> None: ...
    def write_efficiency(self, directory: str, efficiency: Efficiency, *, name: str | None = None) -> None: ...
    def write_parameter(self, directory: str, name: str, value: bool | int | float) -> None: ...
    def write_obj_string(self, directory: str, name: str, value: str) -> None: ...
    def write_named(self, directory: str, name: str, title: str = "") -> None: ...
    def write_tree(self, directory: str, name: str, columns: Mapping[str, Any], *, title: str = "") -> None: ...
    def write_tree_stream(self, directory: str, name: str, schema: Mapping[str, Any] | Sequence[tuple[str, Any]], batches: Iterable[Mapping[str, Any] | Sequence[Any]], *, title: str = "") -> None: ...
    def write_rntuple(self, directory: str, name: str, data: Any, *, schema: Mapping[str, Any] | Sequence[tuple[str, Any]] | None = None, description: str | None = None, compression: str | None = "zstd", level: int | None = None, page_size: int | None = None, cluster_entries: int | None = None, checksums: bool | None = None) -> None: ...
    def finish(self) -> None: ...
    def close(self) -> None: ...

class RNTupleWriter:
    def __init__(self, path: str | os.PathLike[str], name: str, schema: Mapping[str, Any] | Sequence[tuple[str, Any]], *, description: str | None = None, compression: str | None = "zstd", level: int | None = None, page_size: int | None = None, cluster_entries: int | None = None, checksums: bool | None = None) -> None: ...
    def __enter__(self) -> RNTupleWriter: ...
    def __exit__(self, exc_type: Any, _exc: Any, _tb: Any) -> None: ...
    @property
    def entries(self) -> int: ...
    def fill(self, row: Mapping[str, Any] | Sequence[Any]) -> None: ...
    def fill_batch(self, batch: Any) -> None: ...
    def commit_cluster(self) -> None: ...
    def commit_cluster_group(self) -> None: ...
    def finish(self) -> None: ...
    def close(self) -> None: ...

def write_rntuple(path: str | os.PathLike[str], name: str, data: Any, *, schema: Mapping[str, Any] | Sequence[tuple[str, Any]] | None = None, description: str | None = None, compression: str | None = "zstd", level: int | None = None, page_size: int | None = None, cluster_entries: int | None = None, checksums: bool | None = None) -> None: ...
