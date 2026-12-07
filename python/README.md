# hep-root (Python)

[![GitHub CI + ROOT Oracle](https://github.com/derekgrove/hep-root/actions/workflows/ci.yml/badge.svg)](https://github.com/derekgrove/hep-root/actions/workflows/ci.yml)
[![CERN GitLab CI](https://gitlab.cern.ch/dgrove/hep-root/badges/main/pipeline.svg)](https://gitlab.cern.ch/dgrove/hep-root/-/pipelines)
[![PyPI](https://img.shields.io/pypi/v/hep-root.svg)](https://pypi.org/project/hep-root/)

Pure-Rust ROOT file I/O for Python (`#![forbid(unsafe_code)]`, zero ROOT installation, zero C/C++ build dependencies).

> **Scope & relationship to the Scikit-HEP ecosystem:** `hep-root` is **not** intended to replace
> [`uproot`](https://uproot.readthedocs.io/), [`awkward`](https://awkward-array.org/),
> [`hist`](https://hist.readthedocs.io/), or [`coffea`](https://coffeateam.github.io/coffea/), which remain the
> standard general-purpose Python HEP analysis stack. Instead, `hep-root` is designed to **complement** them by
> filling specific, practical gaps in Python where users would otherwise need a full ROOT/PyROOT installation or hit
> unsupported layouts.

## Where `hep-root` fills real gaps in Python

| Capability (zero ROOT / C++ installation) | `hep-root` 0.6 | `uproot` 5.7 |
| :--- | :---: | :---: |
| **Pure-Rust `hadd`-style file merging** (`hep_root.merge`, fast raw-basket `TTree` copy, `TH1`–`TH3`, `TProfile`–`3D`, `TEfficiency`, Format 1.0 `RNTuple`, auto 64-bit) | Yes *(0 diffs vs `hadd`)* | No |
| **Deeper RooFit / CMS Combine & RooStats reading** (`RooFitResult`, `RooWorkspace`, `RooDataHist`, `RooDataSet`, `RooHistPdf`, `RooFormulaVar`, `ModelConfig`, `HypoTestResult`, `HypoTestInverterResult`, `Workspace.diff`) | Yes *(0 diffs vs PyROOT 6.38)* | No |
| **`TTree` → Format 1.0 `ROOT::RNTuple` streaming conversion** + RNTuple ↔ Parquet interop (`pyarrow`) | Yes *(0 diffs vs ROOT 6.38)* | No |
| **Format 1.0 `ROOT::RNTuple` writing & full-spec reading** (chunked blobs, `Structure::Streamer`, quantized reals, representation switches, multi-cluster, `UPDATE` mode) | Yes *(0 diffs vs ROOT 6.38)* | Partial read / No write |
| **`TEfficiency` (1D–3D)** read & write, with exact ROOT intervals for all 9 statistic options | Yes | No *(fails to deserialize)* |
| **Zero-ROOT CLI (`hep-root`)** + multi-threaded GIL-free Rust core + remote/in-memory `open(...)` | Rust + Python + CLI | Python only |

*Every claim above is checked automatically against official CERN ROOT 6.38 (`hadd`, `TFile::Map`, PyROOT, `RDataFrame`, `RNTupleReader`) and `uproot` 5.7 via [`tests/vectors/verify_all.sh`](https://github.com/derekgrove/hep-root/blob/main/tests/vectors/verify_all.sh) ([GitHub CI](https://github.com/derekgrove/hep-root/actions/workflows/ci.yml) · [CERN GitLab CI](https://gitlab.cern.ch/dgrove/hep-root/-/pipelines)).*

- **Pure-Rust `hadd`-style merging (`hep_root.merge`)**: merge directories, `TH1`–`TH3`, `TProfile`–`TProfile3D`,
  `TEfficiency`, `TGraph*`, `TTree`s (with zero-decompress raw compressed-basket copying when codecs/schemas match),
  Format 1.0 `ROOT::RNTuple`s, and metadata keys (`TParameter`, `TObjString`, `TNamed`) without installing ROOT.
- **Deeper RooFit / CMS Combine & RooStats reading without ROOT**: extract `RooFitResult` (matrices, pulls,
  parameters), `RooArgSet`/`RooArgList`, `RooDataHist` (axes, bin weights, `sumw2`), `RooDataSet` (columns & event
  weights from both `RooVectorDataStore` and `RooTreeDataStore`), `RooHistPdf`, `RooFormulaVar`, `ModelConfig`,
  `HypoTestResult` (`CLs`, `CLb`, `CLs+b`), `HypoTestInverterResult` (observed/expected limits & ±1σ/±2σ bands), and
  `Workspace.diff(other)` directly from the file's `TStreamerInfo` records with bounded memory.
- **Zero-ROOT `TTree` → Format 1.0 `ROOT::RNTuple` & Parquet interop**: stream `TTree`s or multi-file lists straight
  to Format 1.0 `RNTuple`s (`hep_root.tree_to_rntuple`), and convert between Format 1.0 `RNTuple` and Apache Parquet
  (`hep_root.rntuple_to_parquet`, `hep_root.parquet_to_rntuple` with optional `pyarrow`).
- **Reading `TEfficiency` with exact ROOT intervals**: `uproot 5.7` fails to deserialize `TEfficiency`. `hep-root`
  reads and writes 1D–3D `TEfficiency` objects and reproduces `GetEfficiency`, `GetEfficiencyErrorLow`, and
  `GetEfficiencyErrorUp` across all 9 statistic options.
- **Multi-threaded GIL-free bulk reads + remote/in-memory `open(...)`**: `hep_root.open(...)` accepts local paths,
  `bytes`/`memoryview`, Python file-like / `fsspec` range-readable objects, and `http://`/`https://` URLs. All I/O,
  multi-threaded decompression (`threads=...`), and decoding release the Python GIL and hand contiguous Rust buffers
  to NumPy, PyArrow, Awkward Array, and Polars.
- **Instant zero-ROOT CLI (`hep-root`)**: installed automatically as a console script (`hep-root ls`, `fit`, `eff`,
  `diff`, `merge`, `to-rntuple`).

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
    data_obs = ws.data_hist("data_obs")
    print(f"{len(ws.nodes)} nodes, {len(ws.variables)} variables, data_obs sum={data_obs.sum_entries}")
    inv = f.hypo_test_inverter_result("standalone_htir_asym")
    print(f"obs limit={inv.upper_limit:.3f}, exp median={inv.expected_limit:.3f}")
```

### 1b. Merge files (`hadd`-style), convert `TTree` → `RNTuple` / Parquet, and read remote/in-memory files

```python
import hep_root

# Pure-Rust hadd-style merge (fast raw compressed-basket copy when schemas/codecs match)
report = hep_root.merge(["part1.root", "part2.root"], "merged.root", compression="zstd")
print(report)

# Streaming TTree -> Format 1.0 RNTuple, and RNTuple <-> Parquet (requires optional pyarrow)
hep_root.tree_to_rntuple("events.root", "Events", "events_rntuple.root", compression="zstd")
hep_root.rntuple_to_parquet("events_rntuple.root", "Events", "events.parquet")
hep_root.parquet_to_rntuple("events.parquet", "roundtrip_rntuple.root", ntuple_name="Events")

# Open directly from in-memory bytes, file-like / fsspec objects, or HTTPS range URLs
with hep_root.open("https://example.org/fitDiagnostics.root", threads=4) as remote:
    fit = remote.fit_result("fit_s")
    print(fit.status, remote.stats())  # Only the byte ranges needed were fetched
```

### 1c. Instant zero-ROOT CLI

```bash
hep-root ls events.root
hep-root fit fitDiagnostics.root fit_s
hep-root eff trigger_eff.root eff/e1
hep-root diff workspace_a.root workspace_b.root
hep-root merge merged.root part1.root part2.root --compression zstd
hep-root to-rntuple events.root:Events events_rntuple.root:Events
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

## Verification & benchmarks

The Python package shares the same Rust core and test vectors verified against CERN ROOT 6.38, ROOT 6.34, `hadd`,
`TFile::Map`, and `uproot` 5.7 on every commit via [GitHub Actions](https://github.com/derekgrove/hep-root/actions/workflows/ci.yml)
and [CERN GitLab CI](https://gitlab.cern.ch/dgrove/hep-root/-/pipelines) (see `tests/vectors/verify_all.sh`). Run the
Python test suite and reproducible `uproot` benchmark locally with:

```bash
python3 -m unittest discover -v python/tests
python3 tests/vectors/bench_vs_uproot.py
```

Source: <https://gitlab.cern.ch/dgrove/hep-root> (mirror: <https://github.com/derekgrove/hep-root>). Licensed under the MIT license.
