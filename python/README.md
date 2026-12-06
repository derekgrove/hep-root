# hep-root (Python)

Pure-Rust ROOT file I/O for Python (`#![forbid(unsafe_code)]`, zero ROOT installation, zero C/C++ build dependencies).

> **Scope & relationship to the Scikit-HEP ecosystem:** `hep-root` is **not** intended to replace
> [`uproot`](https://uproot.readthedocs.io/), [`awkward`](https://awkward-array.org/),
> [`hist`](https://hist.readthedocs.io/), or [`coffea`](https://coffeateam.github.io/coffea/), which remain the
> standard general-purpose Python HEP analysis stack. Instead, `hep-root` is designed to **complement** them by
> filling specific, practical gaps in Python where users would otherwise need a full ROOT/PyROOT installation or hit
> unsupported layouts.

## Where `hep-root` fills real gaps in Python

- **Reading `RooWorkspace`, `RooFitResult`, and `RooArgSet` / `RooArgList` without installing ROOT**
  (`FitDiagnostics`, CMS Combine workspaces): `uproot` does not read RooFit objects, so Python scripts normally
  require a full PyROOT or CMS Combine environment just to inspect fit results, covariance/correlation matrices,
  nuisance sets, or workspace contents. `hep-root` reads them directly from the file's `TStreamerInfo` records with
  bounded memory usage.
- **Reading `TEfficiency` with exact ROOT intervals**: `uproot 5.7` fails to deserialize `TEfficiency` (its
  member-wise `fBeta_bin_params` vector). `hep-root` reads 1D, 2D, and 3D `TEfficiency` objects and reproduces
  `TEfficiency::GetEfficiency`, `GetEfficiencyErrorLow`, and `GetEfficiencyErrorUp` across all 9 statistic options
  (Clopper-Pearson, Normal, Wilson, Agresti-Coull, Feldman-Cousins, Bayesian Jeffrey/Uniform/custom, mid-P).
- **Writing Format 1.0 `ROOT::RNTuple`s, safe in-place `UPDATE` mode, and multi-basket `TTree` / 64-bit `TFile`
  writing**: `uproot` does not yet write Format 1.0 RNTuples, and `hep-root` also handles Format 1.0 RNTuple
  reading cases where `uproot 5.7` currently fails or disagrees with ROOT (multi-key chunked blobs,
  `Structure::Streamer` fields, quantized doubles, representation switches, and multi-cluster variants). All written
  files (uncompressed, zlib, LZ4, zstd, 64-bit >2 GiB, `UPDATE` mode) are verified against official CERN ROOT
  (`TFile::Map`, `hadd`, `RDataFrame`, `RNTupleReader`, PyROOT) and `uproot`.
- **Native-speed bulk reading straight into NumPy, PyArrow, Awkward Array, and Polars**: every I/O, decompression
  (zlib, LZ4, zstd, LZMA), and decode call releases the Python GIL (`py.detach`) and hands Rust's contiguous
  little-endian buffers to NumPy with zero extra copy — plugging straight into PyArrow, Awkward Array, and Polars.

## Installation

```bash
pip install hep-root         # NumPy only (no ROOT, no Rust compiler required)
pip install "hep-root[all]"  # With optional Awkward Array, PyArrow, and Polars interop
```

Requires Python 3.11 or later. Prebuilt `abi3` wheels cover Linux (`manylinux_2_28` `x86_64` and `aarch64`) and
macOS (`universal2`).

## Quick Start

### 1. Inspect RooFit `FitResult`s and `RooWorkspace`s without ROOT

```python
import hep_root

with hep_root.open("fitDiagnostics.root") as f:
    fit = f.fit_result("fit_s")
    print(f"status={fit.status}, covQual={fit.covariance_quality}, minNll={fit.min_nll:.4f}")
    r = fit.parameter("r")
    print(f"r = {r.value:.4f} +{r.error_high:.4f} {r.error_low:.4f}")
    print("correlation matrix shape:", fit.correlation.shape)  # 2D numpy.ndarray

    nuisances = f.variables("nuisances_prefit")
    print(f"{len(nuisances)} prefit nuisances")

with hep_root.open("workspace.root") as f:
    ws = f.workspace("w")
    print(f"{len(ws.nodes)} nodes, {len(ws.variables)} variables, {len(ws.datasets)} datasets")
```

### 2. Read `TEfficiency`, histograms, profiles (1D–3D), graphs (1D–2D), and analysis objects

```python
import hep_root

with hep_root.open("objects.root") as f:
    eff = f.efficiency("eff/e1")
    print(eff.statistic, eff.values(), eff.errors_low(), eff.errors_high())

    h2 = f.histogram("h2/f")          # TH1/TH2/TH3 (values() shaped (nx,), (nx, ny), (nx, ny, nz))
    p3 = f.profile("profiles3d/mean") # TProfile / TProfile2D / TProfile3D
    g2 = f.graph("graphs2d/asymm")    # TGraph* / TGraph2D*
    param = f.parameter("params/p_double")
    mat = f.matrix("linalg/sym_f")    # TMatrixT / TMatrixTSym (including float)
    raw = f.streamed("track_bundle")  # Any TStreamerInfo-described object
```

### 3. Write Format 1.0 `ROOT::RNTuple`s, multi-basket `TTree`s, and safe `UPDATE` mode

```python
import numpy as np
import hep_root

# One-liner Format 1.0 RNTuple from a dict, pyarrow.Table, or polars.DataFrame
hep_root.write_rntuple(
    "events_rntuple.root",
    "Events",
    {
        "run": np.array([1001, 1001, 1002], dtype=np.int32),
        "Jet_pt": [[55.0, 32.5], [], [80.0]],
        "label": ["sig", "bkg", "sig"],
    },
    compression="zstd",
)

# Streaming multi-basket TTree + objects + RNTuple inside one TFile (auto 64-bit past 2 GiB)
with hep_root.FileWriter("analysis.root", compression="lz4") as fw:
    fw.write_tree(
        "",
        "Events",
        {
            "nJet": np.array([2, 0, 1], dtype=np.int32),
            "Jet_pt": hep_root.counted("nJet", [[55.0, 32.5], [], [80.0]], dtype=np.float32),
            "vtx": np.array([[0.1, 0.2, 0.3], [0.0, 0.0, 0.0], [1.0, 2.0, 3.0]], dtype=np.float64),
            "tags": [["a", "b"], [], ["c"]],
        },
    )
    fw.write_parameter("meta", "lumi", 138.25)

# Safe in-place UPDATE mode (validates first, preserves untouched records verbatim)
with hep_root.FileUpdater("analysis.root", compression="lz4") as upd:
    upd.mkdir("extra")
    upd.write_parameter("extra", "era", 2024)
    upd.write_rntuple("extra", "summary", {"x": np.array([1.0, 2.0])})
```

### 4. GIL-free bulk reads into NumPy, PyArrow, Awkward Array, or Polars

```python
import hep_root

with hep_root.open("nano.root") as f:
    events = f.tree("Events")
    # Zero-copy NumPy / PyArrow / Awkward / Polars
    pt_np = events.array("Jet_pt", library="np")           # JaggedArray(offsets, values)
    tbl = events.arrays(["Jet_pt", "Muon_pt"], library="arrow")   # pyarrow.Table
    df = events.arrays(["Jet_pt", "Muon_pt"], library="polars")   # polars.DataFrame
    ak_arr = events.array("Jet_pt", library="ak")                 # awkward.Array

# Multi-file chain with aggregated I/O statistics
chain = hep_root.TreeChain(["part1.root", "part2.root"], "Events")
pts = chain.array("Jet_pt", library="arrow")
print(chain.stats())  # ReadStats(requests=..., ranges=..., bytes=...)
```

## Verification

The Python package shares the same Rust core and test vectors verified against CERN ROOT 6.38, ROOT 6.34, `hadd`,
`TFile::Map`, and `uproot` on every commit (see the repository [README](https://gitlab.cern.ch/dgrove/hep-root) and
`tests/vectors/verify_all.sh`). Run the Python test suite locally with:

```bash
python3 -m unittest discover -v python/tests
```

Source: <https://gitlab.cern.ch/dgrove/hep-root>. Licensed under the MIT license.
