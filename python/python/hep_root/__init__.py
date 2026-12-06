"""Pure-Rust ROOT file I/O for Python — complementing ``uproot`` and ``awkward``.

``hep-root`` is not intended to replace ``uproot``, ``awkward``, ``hist``, or ``coffea``;
instead it fills concrete gaps in the Python HEP ecosystem without requiring a ROOT
installation:

- Reading ``RooWorkspace``, ``RooFitResult``, and ``RooArgSet``/``RooArgList``
  (``FitDiagnostics``, CMS Combine workspaces) with no PyROOT dependency;
- Reading ``TEfficiency`` (with exact ROOT confidence intervals for all 9 statistic options);
- Writing Format 1.0 ``ROOT::RNTuple`` files, safe in-place ``UPDATE`` mode, and streaming
  multi-basket ``TTree`` / 64-bit ``TFile`` writing, plus reading RNTuple chunked blobs and
  ``Structure::Streamer`` fields;
- GIL-free bulk reading straight into NumPy, PyArrow, Awkward Array, and Polars via
  zero-copy buffer handoff from contiguous Rust buffers.
"""

from __future__ import annotations

import os as _os
from dataclasses import dataclass
from typing import Any, Iterable, Iterator, Mapping, NamedTuple, Sequence

import numpy as _np

from . import _hep_root as _ext
from ._hep_root import __version__, classify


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


class JaggedArray(NamedTuple):
    """1D variable-length numeric array: ``int64`` ``offsets`` (length ``n + 1``) + flat ``values``."""

    offsets: _np.ndarray
    values: _np.ndarray

    def __len__(self) -> int:
        return max(0, len(self.offsets) - 1)

    def __getitem__(self, index: int) -> _np.ndarray:
        n = len(self)
        if index < 0:
            index += n
        if index < 0 or index >= n:
            raise IndexError(index)
        return self.values[int(self.offsets[index]) : int(self.offsets[index + 1])]

    def __iter__(self) -> Iterator[_np.ndarray]:
        for i in range(len(self)):
            yield self.values[int(self.offsets[i]) : int(self.offsets[i + 1])]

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


class NestedArray(NamedTuple):
    """Multi-level jagged numeric array (``std::vector<std::vector<T>>`` and deeper)."""

    offsets: list[_np.ndarray]
    values: _np.ndarray

    @property
    def depth(self) -> int:
        return len(self.offsets)

    def __len__(self) -> int:
        return max(0, len(self.offsets[0]) - 1) if self.offsets else 0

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
# Internal conversion helpers (Rust tagged tuples -> np / arrow / ak / polars)


def _dict_to_var(d: dict[str, Any]) -> Variable:
    return Variable(**d)


def _dict_to_axis(d: dict[str, Any]) -> Axis:
    return Axis(**d)


def _dict_to_hist(d: dict[str, Any]) -> Histogram:
    return Histogram(
        class_name=d["class_name"],
        name=d["name"],
        title=d["title"],
        dimension=d["dimension"],
        entries=d["entries"],
        axes=[_dict_to_axis(a) for a in d["axes"]],
        contents=d["contents"],
        sumw2=d["sumw2"],
        stats=d["stats"],
        bin_error_option=d["bin_error_option"],
    )


def _convert_tree_branch(tagged: tuple[str, Any], library: str) -> Any:
    tag, payload = tagged
    lib = library.lower()
    if lib not in ("np", "numpy", "arrow", "pyarrow", "ak", "awkward", "polars", "pl", "py", "python"):
        raise ValueError(f"unsupported library {library!r} (expected 'np', 'arrow', 'ak', 'polars', or 'py')")

    if tag == "flat":
        if lib in ("np", "numpy"):
            return payload
        if lib in ("py", "python"):
            return payload.tolist()
        if lib in ("arrow", "pyarrow"):
            import pyarrow as pa

            return pa.array(payload)
        if lib in ("ak", "awkward"):
            import awkward as ak

            return ak.from_numpy(payload)
        import polars as pl

        return pl.Series(values=payload)

    if tag == "jagged":
        jag = JaggedArray(payload[0], payload[1])
        if lib in ("np", "numpy"):
            return jag
        if lib in ("py", "python"):
            return jag.to_list()
        if lib in ("arrow", "pyarrow"):
            return jag.to_arrow()
        if lib in ("ak", "awkward"):
            return jag.to_awkward()
        return jag.to_polars()

    if tag == "nested":
        nested = NestedArray(payload[0], payload[1])
        if lib in ("np", "numpy"):
            return nested
        if lib in ("py", "python"):
            return nested.to_list()
        if lib in ("arrow", "pyarrow"):
            return nested.to_arrow()
        if lib in ("ak", "awkward"):
            return nested.to_awkward()
        return nested.to_polars()

    if tag in ("strings", "string_vectors", "objects"):
        if lib in ("np", "numpy", "py", "python"):
            return payload
        if lib in ("arrow", "pyarrow"):
            import pyarrow as pa

            return pa.array(payload)
        if lib in ("ak", "awkward"):
            import awkward as ak

            return ak.Array(payload)
        import polars as pl

        return pl.Series(values=payload)

    raise ValueError(f"unexpected branch payload tag {tag!r}")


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
    if tag == "record":
        n, fields = payload
        if not fields:
            return pa.array([{} for _ in range(n)])
        arrays = [_rntuple_to_arrow(fd) for _, fd in fields]
        names = [name for name, _ in fields]
        return pa.StructArray.from_arrays(arrays, names=names)
    return pa.array(_rntuple_to_py(tagged))


def _convert_rntuple_field(tagged: tuple[str, Any], library: str) -> Any:
    tag, payload = tagged
    lib = library.lower()
    if lib in ("py", "python"):
        return _rntuple_to_py(tagged)
    if lib in ("np", "numpy"):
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
    if lib in ("arrow", "pyarrow"):
        return _rntuple_to_arrow(tagged)
    if lib in ("ak", "awkward"):
        import awkward as ak

        if tag == "values":
            return ak.from_numpy(payload)
        if tag == "collection" and payload[1][0] == "values":
            return JaggedArray(payload[0], payload[1][1]).to_awkward()
        if tag in ("variant", "streamed"):
            return ak.Array(_rntuple_to_py(tagged))
        return ak.from_arrow(_rntuple_to_arrow(tagged))
    if lib in ("polars", "pl"):
        import polars as pl

        return pl.from_arrow(_rntuple_to_arrow(tagged))
    raise ValueError(f"unsupported library {library!r} (expected 'np', 'arrow', 'ak', 'polars', or 'py')")


def _wrap_table(columns: dict[str, Any], library: str) -> Any:
    lib = library.lower()
    if lib in ("arrow", "pyarrow"):
        import pyarrow as pa

        return pa.table(columns)
    if lib in ("polars", "pl"):
        import polars as pl

        return pl.DataFrame(columns)
    return columns


# ---------------------------------------------------------------------------
# Readers: RootFile, Tree, RNTuple, TreeChain, RNTupleChain


class Tree:
    """A ``TTree`` opened from a :class:`RootFile`."""

    def __init__(self, inner: _ext._Tree) -> None:
        self._inner = inner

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

    def array(self, branch: str, *, start: int = 0, stop: int | None = None, library: str = "np") -> Any:
        """Read one branch over ``start..stop`` with the Python GIL released."""
        return _convert_tree_branch(self._inner.read_branch(branch, start, stop), library)

    def arrays(
        self,
        branches: Sequence[str] | None = None,
        *,
        start: int = 0,
        stop: int | None = None,
        library: str = "np",
    ) -> Any:
        """Read multiple branches over ``start..stop`` in one GIL-detached pass.

        Returns a ``dict`` for ``library='np'|'ak'|'py'``, a ``pyarrow.Table`` for
        ``library='arrow'``, and a ``polars.DataFrame`` for ``library='polars'``.
        """
        names = list(branches) if branches is not None else [
            b["path"] for b in self._inner.branches() if not b["has_subbranches"]
        ]
        raw = self._inner.read_branches(names, start, stop)
        cols = {name: _convert_tree_branch(raw[name], library) for name in names}
        return _wrap_table(cols, library)

    def iterate(
        self,
        branches: Sequence[str] | None = None,
        *,
        step_size: int = 100_000,
        start: int = 0,
        stop: int | None = None,
        library: str = "np",
    ) -> Iterator[Any]:
        """Yield chunks of ``step_size`` entries over ``start..stop``."""
        end = self.entries if stop is None else min(stop, self.entries)
        pos = start
        while pos < end:
            nxt = min(pos + max(1, step_size), end)
            yield self.arrays(branches, start=pos, stop=nxt, library=library)
            pos = nxt


class RNTuple:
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

    def array(self, field: str, *, start: int = 0, stop: int | None = None, library: str = "np") -> Any:
        """Read one field (or dotted subfield) over ``start..stop`` with the GIL released."""
        return _convert_rntuple_field(self._inner.read_field(field, start, stop), library)

    def arrays(
        self,
        fields: Sequence[str] | None = None,
        *,
        start: int = 0,
        stop: int | None = None,
        library: str = "np",
    ) -> Any:
        """Read multiple fields over ``start..stop`` in one GIL-detached pass."""
        names = list(fields) if fields is not None else self.top_fields
        raw = self._inner.read_fields(names, start, stop)
        cols = {name: _convert_rntuple_field(raw[name], library) for name in names}
        return _wrap_table(cols, library)

    def iterate(
        self,
        fields: Sequence[str] | None = None,
        *,
        step_size: int = 100_000,
        start: int = 0,
        stop: int | None = None,
        library: str = "np",
    ) -> Iterator[Any]:
        end = self.entries if stop is None else min(stop, self.entries)
        pos = start
        while pos < end:
            nxt = min(pos + max(1, step_size), end)
            yield self.arrays(fields, start=pos, stop=nxt, library=library)
            pos = nxt


class RootFile:
    """An opened ROOT ``TFile`` (32-bit or 64-bit) with GIL-free readers."""

    def __init__(self, path: str | _os.PathLike[str]) -> None:
        self._inner = _ext._RootFile(_os.fspath(path))

    def __enter__(self) -> RootFile:
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    @property
    def path(self) -> str:
        return self._inner.path

    @property
    def version(self) -> int:
        return self._inner.version

    def stats(self) -> ReadStats:
        return ReadStats(*self._inner.stats())

    def keys(self, directory: str = "", *, latest: bool = True) -> list[KeyInfo]:
        return [KeyInfo(**k) for k in self._inner.keys(directory, latest)]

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
        )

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
        """Decode any ``TStreamerInfo``-described ``TKey`` into nested Python dicts/lists/arrays."""
        return self._inner.streamed(path)


def open(path: str | _os.PathLike[str]) -> RootFile:
    """Open a local ROOT file for reading."""
    return RootFile(path)


class TreeChain:
    """Multi-file ``TTree`` chain over an ordered sequence of ROOT files."""

    def __init__(self, paths: Sequence[str | _os.PathLike[str]], tree_path: str) -> None:
        self._inner = _ext._TreeChain([_os.fspath(p) for p in paths], tree_path)

    @property
    def entries(self) -> int:
        return self._inner.entries

    @property
    def file_entries(self) -> list[int]:
        return self._inner.file_entries

    def stats(self) -> ReadStats:
        return ReadStats(*self._inner.stats())

    def array(self, branch: str, *, start: int = 0, stop: int | None = None, library: str = "np") -> Any:
        return _convert_tree_branch(self._inner.read_branch(branch, start, stop), library)

    def arrays(
        self,
        branches: Sequence[str],
        *,
        start: int = 0,
        stop: int | None = None,
        library: str = "np",
    ) -> Any:
        cols = {b: self.array(b, start=start, stop=stop, library=library) for b in branches}
        return _wrap_table(cols, library)


class RNTupleChain:
    """Multi-file Format 1.0 ``ROOT::RNTuple`` chain over an ordered sequence of ROOT files."""

    def __init__(self, paths: Sequence[str | _os.PathLike[str]], ntuple_path: str) -> None:
        self._inner = _ext._RNTupleChain([_os.fspath(p) for p in paths], ntuple_path)

    @property
    def entries(self) -> int:
        return self._inner.entries

    @property
    def file_entries(self) -> list[int]:
        return self._inner.file_entries

    def stats(self) -> ReadStats:
        return ReadStats(*self._inner.stats())

    def array(self, field: str, *, start: int = 0, stop: int | None = None, library: str = "np") -> Any:
        return _convert_rntuple_field(self._inner.read_field(field, start, stop), library)

    def arrays(
        self,
        fields: Sequence[str],
        *,
        start: int = 0,
        stop: int | None = None,
        library: str = "np",
    ) -> Any:
        cols = {f: self.array(f, start=start, stop=stop, library=library) for f in fields}
        return _wrap_table(cols, library)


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
        vals = _np.ascontiguousarray(data.values, dtype=dtype) if dtype is not None else _np.ascontiguousarray(data.values)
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
        counts = _np.diff(offs)
        flat = _np.ascontiguousarray(data.values.to_numpy(zero_copy_only=False), dtype=dtype)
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
            inner_spec, inner_data = _infer_and_pack_rntuple(col.values)
            return ("vector", inner_spec), ("collection", offs, inner_data)
        if pa.types.is_fixed_size_list(t):
            inner_spec, inner_data = _infer_and_pack_rntuple(col.values)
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
        vals = _np.asarray(values, dtype=_np.float64)
        if dim == 2 and vals.ndim == 2:
            vals = vals.T.reshape(-1)
        elif dim == 3 and vals.ndim == 3:
            vals = vals.transpose(2, 1, 0).reshape(-1)
        else:
            vals = vals.reshape(-1)
        sumw2 = None
        if variances is not None:
            v = _np.asarray(variances, dtype=_np.float64)
            if dim == 2 and v.ndim == 2:
                v = v.T.reshape(-1)
            elif dim == 3 and v.ndim == 3:
                v = v.transpose(2, 1, 0).reshape(-1)
            else:
                v = v.reshape(-1)
            sumw2 = v.tolist()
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
            vals.tolist(),
            sumw2,
            entries,
            with_flows,
            x_title,
            y_title,
            z_title,
            lbls,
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
        compression: str | None = None,
        level: int | None = None,
        page_size: int | None = None,
        cluster_entries: int | None = None,
        checksums: bool | None = None,
    ) -> None:
        cols = _normalize_rntuple_columns(data)
        fields_spec: list[tuple[str, Any]] = []
        packed: list[tuple[Any, ...]] = []
        schema_map = dict(schema) if isinstance(schema, Mapping) else (dict(schema) if schema is not None else {})
        for fname, col in cols.items():
            inferred_spec, packed_col = _infer_and_pack_rntuple(col)
            fields_spec.append((fname, schema_map.get(fname, inferred_spec)))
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

    def write_profile(
        self,
        directory: str,
        name: str,
        axis: Any,
        contents: Sequence[float],
        sumw2: Sequence[float],
        bin_entries: Sequence[float],
        *,
        title: str = "",
        bin_sumw2: Sequence[float] | None = None,
    ) -> None:
        self._inner.write_profile(
            directory,
            name,
            title,
            axis,
            list(contents),
            list(sumw2),
            list(bin_entries),
            list(bin_sumw2) if bin_sumw2 is not None else None,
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
        compression: str = "zstd",
        level: int | None = None,
        page_size: int | None = None,
        cluster_entries: int | None = None,
        checksums: bool | None = None,
    ) -> None:
        fields = list(schema.items()) if isinstance(schema, Mapping) else list(schema)
        self._field_names = [n for n, _ in fields]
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
        """Append a columnar batch (dict, ``pyarrow.Table``, or ``polars.DataFrame``)."""
        cols = _normalize_rntuple_columns(batch)
        packed = [_infer_and_pack_rntuple(cols[n])[1] for n in self._field_names]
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
    compression: str = "zstd",
    level: int | None = None,
    page_size: int | None = None,
    cluster_entries: int | None = None,
    checksums: bool | None = None,
) -> None:
    """Write a Format 1.0 ``ROOT::RNTuple`` file in one call from a dict, ``pyarrow.Table``, or ``polars.DataFrame``."""
    cols = _normalize_rntuple_columns(data)
    schema_map = dict(schema) if isinstance(schema, Mapping) else (dict(schema) if schema is not None else {})
    fields_spec: list[tuple[str, Any]] = []
    packed: list[tuple[Any, ...]] = []
    for fname, col in cols.items():
        inferred_spec, packed_col = _infer_and_pack_rntuple(col)
        fields_spec.append((fname, schema_map.get(fname, inferred_spec)))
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
    "Dataset",
    "Efficiency",
    "FileUpdater",
    "FileWriter",
    "FitResult",
    "Graph",
    "Histogram",
    "JaggedArray",
    "KeyInfo",
    "Matrix",
    "NamedSet",
    "NdHistogram",
    "NestedArray",
    "Node",
    "Parameter",
    "Profile",
    "RNTuple",
    "RNTupleChain",
    "RNTupleWriter",
    "ReadStats",
    "RootFile",
    "SparseHistogram",
    "Tree",
    "TreeChain",
    "Variable",
    "Vector",
    "Workspace",
    "classify",
    "counted",
    "open",
    "tstring",
    "vector",
    "write_rntuple",
]
