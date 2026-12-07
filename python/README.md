# hep-root (Python)

[![GitHub CI + ROOT Oracle](https://github.com/derekgrove/hep-root/actions/workflows/ci.yml/badge.svg)](https://github.com/derekgrove/hep-root/actions/workflows/ci.yml)
[![CERN GitLab CI](https://gitlab.cern.ch/dgrove/hep-root/badges/main/pipeline.svg)](https://gitlab.cern.ch/dgrove/hep-root/-/pipelines)
[![PyPI](https://img.shields.io/pypi/v/hep-root.svg)](https://pypi.org/project/hep-root/)

Python bindings and CLI for [`hep-root`](https://gitlab.cern.ch/dgrove/hep-root), a pure-Rust (`#![forbid(unsafe_code)]`, zero C/C++ build dependencies) library for reading, writing, updating, merging, and converting CERN ROOT files without a ROOT installation.

In Python, `hep-root` is intended to sit alongside the Scikit-HEP stack ([`uproot`](https://uproot.readthedocs.io/), [`awkward`](https://awkward-array.org/), [`hist`](https://hist.readthedocs.io/), [`coffea`](https://coffeateam.github.io/coffea/)). Alongside general `TTree` and histogram I/O, it covers several operations that otherwise require a local ROOT or PyROOT environment:

- `hadd`-style file merging (`hep_root.merge`) across directories, `TH1`–`TH3`, `TProfile`–`TProfile3D`, `TEfficiency`, 1D `TGraph*`, `TTree` (using raw compressed-basket copying when schemas and codecs match), Format 1.0 `ROOT::RNTuple`, and metadata keys (`TParameter`, `TObjString`, `TNamed`).
- Inspection of RooFit, CMS Combine, and RooStats objects (`RooFitResult`, `RooArgSet`/`RooArgList`, `RooDataHist`, `RooDataSet`, `RooHistPdf`, `RooFormulaVar`, `ModelConfig`, `HypoTestResult`, `HypoTestInverterResult`, `RooWorkspace`, and `Workspace.diff`).
- Format 1.0 `ROOT::RNTuple` reading and writing, streaming `TTree` to `RNTuple` conversion (`hep_root.tree_to_rntuple`), and streaming `RNTuple`/Parquet conversion (`hep_root.rntuple_to_parquet`, `hep_root.parquet_to_rntuple` with optional `pyarrow`).
- 1D–3D `TEfficiency` reading and writing, reproducing ROOT's `GetEfficiency`, `GetEfficiencyErrorLow`, and `GetEfficiencyErrorUp` across all 9 statistic options.
- GIL-free multi-threaded decompression and decoding into NumPy, PyArrow, Awkward Array, or Polars, from local paths, native WLCG/EOS `root://` / `davs://` / `https://` / `http://` URLs (with automatic local VOMS proxy discovery, embedded CERN/IGTF CAs, and `multipart/byteranges` coalescing — no C++ `xrootd` library required), `bytes`/`memoryview`, or Python file-like / `fsspec` objects.
- A command-line tool (`hep-root`) installed as a console script (`ls`, `fit`, `eff`, `diff`, `merge`, `to-rntuple`, `proxy`), working seamlessly on both local paths and remote URLs.

## Installation

```bash
pip install hep-root         # NumPy only (no ROOT or Rust toolchain required)
pip install "hep-root[all]"  # Adds optional awkward, pyarrow, polars, and fsspec support
```

Requires Python 3.11 or later. Prebuilt `abi3` wheels are published for Linux (`manylinux_2_28` `x86_64` and `aarch64`) and macOS (`universal2`); other platforms build from the source distribution.

## Usage

### 1. RooFit, CMS Combine, and RooStats objects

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
    print(f"{len(ws.nodes)} nodes, {len(ws.variables)} variables, sumEntries={data_obs.sum_entries}")

    inv = f.hypo_test_inverter_result("limit_scan")
    print(f"observed={inv.upper_limit:.3f}, expected median={inv.expected_limit:.3f}")
```

### 2. Histograms, profiles, efficiencies, graphs, and streamed objects

```python
import hep_root

with hep_root.open("objects.root") as f:
    eff = f.efficiency("eff/e1")
    print(eff.statistic, eff.values(), eff.errors_low(), eff.errors_high())

    h2 = f.histogram("h2/f")          # TH1/TH2/TH3; values() shaped (nx,), (nx, ny), or (nx, ny, nz)
    p3 = f.profile("profiles3d/mean") # TProfile / TProfile2D / TProfile3D
    g2 = f.graph("graphs2d/asymm")    # TGraph* / TGraph2D*
    param = f.parameter("params/p_double")
    mat = f.matrix("linalg/sym_f")    # TMatrixT / TMatrixTSym (float or double)
    raw = f.streamed("track_bundle")  # Arbitrary TStreamerInfo-described object
```

### 3. Bulk columnar reads, chains, and remote/in-memory sources

```python
import hep_root

with hep_root.open("nano.root", threads=4) as f:
    events = f.tree("Events")
    pt_np = events.array("Jet_pt", library="np")                 # JaggedArray(offsets, values)
    tbl = events.arrays(["Jet_pt", "Muon_pt"], library="arrow")  # pyarrow.Table
    df = events.arrays(["Jet_pt", "Muon_pt"], library="polars")  # polars.DataFrame
    ak_arr = events.array("Jet_pt", library="ak")                # awkward.Array

# Multi-file chain with coalesced per-file reads and aggregated I/O statistics
chain = hep_root.TreeChain(["part1.root", "part2.root"], "Events", threads=4)
cols = chain.arrays(["Jet_pt", "Muon_pt"], library="arrow")
print(chain.stats())  # ReadStats(requests=..., ranges=..., bytes=...)

# Remote WLCG / EOS / HTTPS range reads (zero C++ XRootD install; auto-discovers $X509_USER_PROXY
# or /tmp/x509up_u<uid> and translates root:// doors via WLCG CRIC with multipart/byteranges)
with hep_root.open("root://cmseos.fnal.gov//store/user/alice/fitDiagnostics.root", threads=4) as remote:
    fit = remote.fit_result("fit_s")
    print(fit.status, remote.stats())

# Remote URLs also work directly in TreeChain, RNTupleChain, merge, tree_to_rntuple, and CLI:
rchain = hep_root.TreeChain(
    ["root://eoscms.cern.ch//eos/cms/.../part1.root", "root://eoscms.cern.ch//eos/cms/.../part2.root"],
    "Events",
    threads=4,
)
print(hep_root.proxy_status())  # Inspect local VOMS proxy DN, VO, and expiry
```

### 4. Writing, updating, merging, and format conversion

```python
import numpy as np
import hep_root

# Write a Format 1.0 RNTuple from a dict, pyarrow.Table, or polars.DataFrame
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

# Streaming multi-basket TTree + objects inside one TFile (auto-upgrades to 64-bit past 2 GiB)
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

# Append-only in-place UPDATE mode (validates first, leaves untouched records verbatim)
with hep_root.FileUpdater("analysis.root", compression="lz4") as upd:
    upd.mkdir("extra")
    upd.write_parameter("extra", "era", 2024)
    upd.write_rntuple("extra", "summary", {"x": np.array([1.0, 2.0])})

# Merge ROOT files (pass unsupported_policy="skip" to skip non-mergeable auxiliary keys)
report = hep_root.merge(["part1.root", "part2.root"], "merged.root", compression="zstd")
print(report)

# Streaming TTree -> Format 1.0 RNTuple, and RNTuple <-> Parquet (requires optional pyarrow)
hep_root.tree_to_rntuple("events.root", "Events", "events_rntuple.root", compression="zstd")
hep_root.rntuple_to_parquet("events_rntuple.root", "Events", "events.parquet")
hep_root.parquet_to_rntuple("events.parquet", "roundtrip_rntuple.root", ntuple_name="Events")
```

### 5. Command-line interface

```bash
hep-root ls events.root
hep-root fit fitDiagnostics.root fit_s
hep-root eff trigger_eff.root eff/e1 --all-bins
hep-root diff workspace_a.root workspace_b.root --tol 1e-6 --exit-code
hep-root merge merged.root part1.root part2.root --compression zstd --skip-unsupported
hep-root to-rntuple events.root:Events events_rntuple.root:Events --compression zstd
```

The Python CLI accepts local paths and remote HTTP(S)/`fsspec` URLs for inspection commands (`ls`, `fit`, `eff`, `diff`). `TreeChain`, `RNTupleChain`, `merge`, and `tree_to_rntuple` operate on local filesystem paths.

## Verification and benchmarks

The Python package shares the Rust core and test vectors checked against CERN ROOT 6.38, ROOT 6.34, `hadd`, `TFile::Map`, and `uproot` 5.7 in CI ([GitHub Actions](https://github.com/derekgrove/hep-root/actions/workflows/ci.yml) and [CERN GitLab CI](https://gitlab.cern.ch/dgrove/hep-root/-/pipelines); see [`tests/vectors/verify_all.sh`](https://gitlab.cern.ch/dgrove/hep-root/-/blob/main/tests/vectors/verify_all.sh)). Run the Python tests and `uproot` benchmark locally from a repository checkout:

```bash
python3 -m unittest discover -v python/tests
python3 tests/vectors/bench_vs_uproot.py
```

Source: <https://gitlab.cern.ch/dgrove/hep-root> (mirror: <https://github.com/derekgrove/hep-root>). Licensed under the MIT license.
