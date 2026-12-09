# hep-root

[![GitHub CI + ROOT Oracle](https://github.com/derekgrove/hep-root/actions/workflows/ci.yml/badge.svg)](https://github.com/derekgrove/hep-root/actions/workflows/ci.yml)
[![CERN GitLab CI](https://gitlab.cern.ch/dgrove/hep-root/badges/main/pipeline.svg)](https://gitlab.cern.ch/dgrove/hep-root/-/pipelines)
[![crates.io](https://img.shields.io/crates/v/hep-root.svg)](https://crates.io/crates/hep-root)
[![docs.rs](https://docs.rs/hep-root/badge.svg)](https://docs.rs/hep-root)
[![PyPI](https://img.shields.io/pypi/v/hep-root.svg)](https://pypi.org/project/hep-root/)

`hep-root` is a pure-Rust library (`#![forbid(unsafe_code)]`, zero C/C++ build dependencies in default builds) for reading, writing, updating, merging, and converting CERN ROOT files without a ROOT installation. It is distributed as a Rust crate (`cargo add hep-root`, MSRV `1.87`; optional `features = ["remote"]` adds native WLCG/EOS `root://`, `davs://`, and `https://` I/O on Rust `1.91+`), an optional command-line utility (`cargo install hep-root --features cli,remote`), and a Python package (`pip install hep-root`, with `remote` enabled out of the box; see [`python/README.md`](https://gitlab.cern.ch/dgrove/hep-root/-/blob/main/python/README.md)).

The default Rust crate is detector-independent and carries no experiment-specific data formats, kinematics math, or network stack. In Rust, downstream libraries build domain layers on top of it (for example [`cms-edm`](https://crates.io/crates/cms-edm) for CMS EDM objects and data tiers, and [`hep-hist`](https://crates.io/crates/hep-hist) for UHI histogram conversion), while the optional `remote` feature integrates [`grid-trust`](https://crates.io/crates/grid-trust), [`voms-proxy`](https://crates.io/crates/voms-proxy), and [`wlcg-doors`](https://crates.io/crates/wlcg-doors) for direct grid file I/O using the user's local VOMS proxy. In Python, it is intended to sit alongside [`uproot`](https://uproot.readthedocs.io/), [`awkward`](https://awkward-array.org/), and [`hist`](https://hist.readthedocs.io/), providing direct support for workflows that otherwise require a local ROOT or PyROOT environment: `hadd`-style file merging, Format 1.0 `ROOT::RNTuple` writing and `TTree`-to-`RNTuple` conversion, `TEfficiency` interval evaluation, native `root://`/`davs://`/`https://` reading with VOMS proxy auth, and inspection of RooFit, CMS Combine, and RooStats workspaces.

## Capabilities

- **Trees and chains**: reads 32-bit and 64-bit `TFile`s from local disk or any byte-range `ByteSource` (ROOT 5.22 through 6.38, in `None`, `zlib`, `LZ4`, `zstd`, and `LZMA` compression, plus embedded baskets). Supports flat scalars (including `TLeafG` `Long_t`/`ULong_t`), fixed-size arrays, counted jagged arrays, split collection members, `Float16_t` and `Double32_t`, unsplit and split `std::vector<T>` and nested numeric vectors, scalar and vector strings (`std::string`, `TString`, `TLeafC`, including split string branches), and unsplit object branches; unsupported branch classes such as `TBranchObject` are surfaced explicitly in `Tree::unread_branches`. Provides `DirHandle` directory navigation (`root_dir`, `dir_at`, `;cycle` paths), basket-aligned `BranchBatches` streaming (`iter_branches`), eager `TreeChain` / `RNTupleChain`, and FD-bounded `LazyTreeChain` (with `glob`), all with coalesced I/O and multi-threaded decompression.
- **Format 1.0 `ROOT::RNTuple`**: reads and writes Format 1.0 RNTuples (ROOT 6.34+), including XXH3-64 checksum verification, chunked multi-key blobs, schema extensions, projected fields, multiple column representations, quantized/truncated real encodings, `Structure::Streamer` fields, cluster-cached `RNTupleBatches` streaming (`rntuple_batches`), `RNTupleStorageReport` (`storage_report()`), and byte-budgeted cluster commits (`cluster_bytes`), as well as streaming `TTree`/`TreeChain` to Format 1.0 `ROOT::RNTuple` conversion (and atomic `RNTuple`/Parquet conversion in Python via `pyarrow`).
- **Histograms and analysis objects**: reads `TH1`–`TH3` (all 6 content kinds, including Geant4 `tools::wroot` layouts) with built-in analysis helpers (`find_bin`, `integral`, `integral_and_error`, `mean`, `std_dev`, `rebin`, `errors_poisson`, `projection_x`/`y`/`z`, `project_xy`/`xz`/`yz`, plus `.to_hist()` in Python), `TProfile`–`TProfile3D`, `TEfficiency` (1D–3D, reproducing `GetEfficiency` and lower/upper errors across all 9 ROOT statistic options), `TGraph*` and `TGraph2D*`, `TParameter<T>`, `TObjString`, `TNamed`, `TVectorT`, `TMatrixT`/`TMatrixTSym`, `TList`/`THashList`/`TObjArray`/`TMap`, `THn*`/`THnSparse*`, and arbitrary `TStreamerInfo`-described objects via the public `members` engine.
- **RooFit, CMS Combine, and RooStats**: parses `RooFitResult`, `RooArgSet`/`RooArgList`, `RooDataHist`, `RooDataSet` (`RooVectorDataStore` and inline/external `RooTreeDataStore`), `RooHistPdf`, `RooFormulaVar`, `ModelConfig`, `HypoTestResult`, `HypoTestInverterResult` (observed limits and expected median/±1σ/±2σ bands), `RooWorkspace`, and structural workspace diffs (`Workspace::diff`), with memory budgets and on-demand stack hopping for deeply nested Combine object graphs.
- **Writing, updating, and merging**: provides an in-memory `Directory` builder, streaming `FileWriter` with automatic 64-bit layout upgrade past 2 GiB, append-only in-place `FileUpdater` (`UPDATE` mode), and `hadd`-style `merge_files` / `merge_sources` with raw compressed-basket copying for matching `TTree`s, `TargetCompression` (`Preserve` vs `Force`), numeric `TParameter<T>` addition, and configurable policies for metadata conflicts and non-mergeable object classes.
- **Remote WLCG/EOS grid I/O (`features = ["remote"]`, enabled in Python wheels)**: opens `root://`, `davs://`, `https://`, and `http://` URLs natively in Rust across `open`, `TreeChain`, `RNTupleChain`, `merge`, `tree_to_rntuple`, and the unified Rust/Python CLI. Translates `root://host//path` URLs to their CRIC HTTPS/WebDAV doors via `wlcg-doors`, discovers the local RFC 3820 VOMS proxy (`$X509_USER_PROXY` / `/tmp/x509up_u<uid>`) via `voms-proxy`, trusts embedded WebPKI + CERN + IGTF CAs via `grid-trust`, isolates credentials and custom headers (`header_origins`) on redirects, enforces per-request `operation_timeout`s, and coalesces multi-range reads via `multipart/byteranges` (64 ranges per batch by default).

## Quick start

### Rust

Reading columns from a `TTree` and inspecting a `RooWorkspace`:

```rust,no_run
use hep_root::{LocalFile, RootFile};

fn main() -> Result<(), hep_root::Error> {
    let file = RootFile::open(LocalFile::open("nano.root")?)?;
    let events = file.tree("Events")?;
    let pt = events.branch("Muon_pt").expect("Muon_pt branch");
    let values = file.read_range(pt, 0, events.entries)?;
    let n_muons: usize = values.counts.as_ref().map_or(0, |c| c.iter().sum());
    println!("{n_muons} muons across {} events", events.entries);

    let ws_file = RootFile::open(LocalFile::open("workspace.root")?)?;
    let ws = ws_file.workspace_at("w")?;
    if let Some(data) = ws.data_hist("data_obs") {
        println!("data_obs: {} bins, sumEntries = {:.3}", data.num_bins(), data.sum_entries);
    }
    Ok(())
}
```

Merging ROOT files and converting a `TTree` to Format 1.0 `ROOT::RNTuple`:

```rust,no_run
use hep_root::write::Compression;
use hep_root::{merge_files, tree_to_rntuple_file, ConvertOptions, MergeOptions};

fn main() -> Result<(), hep_root::Error> {
    let mrep = merge_files(&["part1.root", "part2.root"], "merged.root", &MergeOptions::default())?;
    println!("merged {} trees ({} fast-copied)", mrep.trees_merged, mrep.trees_fast_copied);

    let copts = ConvertOptions::default().with_compression(Compression::Zstd(3));
    let crep = tree_to_rntuple_file("events.root", "Events", "events_rntuple.root", None, &copts)?;
    println!("converted {} entries ({} fields)", crep.entries, crep.fields_converted.len());
    Ok(())
}
```

### Python

```python
import hep_root

# Accepts local paths, "file.root:object" specs, root:// / davs:// / https:// URLs
# (using your local VOMS proxy), bytes/memoryview, file-like objects, or fsspec URLs.
with hep_root.open("fitDiagnostics.root") as f:
    fit = f["fit_s"]
    print(fit.status, fit.parameter("r"))

for batch in hep_root.iterate("data/*.root:Events", ["Jet_pt", "Muon_pt"], step_size=100_000, library="ak"):
    print(len(batch))

hep_root.merge(["part1.root", "part2.root"], "merged.root", compression="zstd")
hep_root.tree_to_rntuple("events.root", "Events", "events_rntuple.root", compression="zstd")
```

See [`python/README.md`](https://gitlab.cern.ch/dgrove/hep-root/-/blob/main/python/README.md) for NumPy, PyArrow, Awkward Array, Pandas, Polars, `hist`, Parquet, and `FileWriter`/`FileUpdater` usage.

### Command-line interface (`hep-root`)

Installed via `cargo install hep-root --features cli,remote` (or `--features cli` for local-only MSRV `1.87`) or `pip install hep-root`:

```sh
hep-root ls events.root
hep-root ls root://eospublic.cern.ch//eos/opendata/cms/derived-data/AOD2NanoAODOutreachTool/DYJetsToLL.root
hep-root fit fitDiagnostics.root fit_s
hep-root eff trigger_eff.root eff/e1
hep-root diff workspace_a.root workspace_b.root
hep-root merge merged.root part1.root part2.root --compression zstd
hep-root to-rntuple events.root:Events events_rntuple.root:Events --compression zstd
hep-root proxy
```

## Scope and limitations

`hep-root` refuses unknown class versions, un-flushed buffered histograms (`fBuffer[0] > 0`), and unsupported format features with `Error::Unsupported` rather than silently misinterpreting bytes. Current boundaries include:

- **Read-only object classes**: `TGraph2D*`, `TVectorT`, `TMatrixT`/`TMatrixTSym`, `TList`/`THashList`/`TObjArray`/`TMap`, `THn*`/`THnSparse*`, and RooFit/RooStats objects can be read but are not written by `hep_root::write`.
- **`TTree` writing**: `FileWriter` / `TreeWriter` write scalars, fixed arrays, counted arrays, 1D `std::vector<T>`, `std::string`, `TString`, and `std::vector<std::string>`. Nested vectors, packed floats, and split structs are read-only.
- **`TTree` reading**: `TBranchObject` branches are surfaced in `Tree::unread_branches` rather than silently omitted; member-wise nested STL containers, `std::map` branches, and friend trees (`TFriendElement`) are not read and return `Error::Unsupported`.
- **`RNTuple` format**: pre-release `ROOT::Experimental::RNTuple` (0.x), sharded clusters, and non-file-range locators (DAOS) are refused. The writer covers the standard scalar, string, `std::vector`/`RVec`, `std::array`, `std::optional`, and record types with plain/split encodings; `std::variant`, `std::bitset`, projected fields, schema extensions, `Structure::Streamer`, and truncated/quantized real encodings are read-only.
- **`FileUpdater` and `merge_files`**: `FileUpdater` is append-only (new keys, new cycles, new directories) and does not delete existing keys or append baskets/clusters to an existing `TTree`/`RNTuple`. `merge_files` merges `TH1`–`TH3`, `TProfile`–`3D`, `TEfficiency`, 1D `TGraph*`, `TTree`, Format 1.0 `RNTuple`, and metadata keys (`TParameter`, `TObjString`, `TNamed`); non-mergeable classes (such as `TProcessID`, `TList`, `TCanvas`, `RooWorkspace`) error by default or can be skipped with `UnsupportedObjectPolicy::Skip` (`--skip-unsupported`).
- **Transport**: the default Rust crate implements `LocalFile` and `MemorySource` with zero network dependencies (MSRV `1.87`). Enabling `features = ["remote"]` (Rust `1.91+`, enabled by default in Python wheels) adds native `root://`, `davs://`, `https://`, and `http://` support over WLCG HTTPS/WebDAV doors with automatic local VOMS proxy auth and `multipart/byteranges` coalescing. Binary-only XRootD redirectors without a CRIC WebDAV door (such as global redirectors `root://cms-xrd-global.cern.ch//...`) require resolving replicas via a catalog (`rucio-client` / `cms-dbs`), passing an explicit `https://`/`davs://` door URL, or installing optional `fsspec-xrootd` in Python.

## Documentation

| Document | Contents |
| :--- | :--- |
| [docs/reading.md](docs/reading.md) | `TTree` layouts, `TreeChain`/`RNTupleChain`, parallel decompression, `ByteSource`, histograms, profiles, efficiencies, graphs, analysis objects, and the `members` streamer engine |
| [docs/rntuple.md](docs/rntuple.md) | Format 1.0 `ROOT::RNTuple` reading and writing, `TTree`-to-`RNTuple` conversion, and Parquet/Arrow interop |
| [docs/roofit.md](docs/roofit.md) | RooFit, CMS Combine, and RooStats object extraction, workspace diffing, and memory/stack bounds |
| [docs/writing-and-merging.md](docs/writing-and-merging.md) | `Directory`, streaming 64-bit `FileWriter`, `FileUpdater`, `merge_files`, and CLI options |
| [python/README.md](https://gitlab.cern.ch/dgrove/hep-root/-/blob/main/python/README.md) | Python installation, `open(...)` sources, NumPy/Arrow/Awkward/Polars/Parquet usage, and Python CLI |
| [docs/benchmarks.md](docs/benchmarks.md) | Reproducible benchmark scripts, methodology, caveats, and reference measurements |
| [docs/verification.md](docs/verification.md) | Test suites, live CERN ROOT 6.38 and `uproot` oracles, hostile-input allocator tests, and `cargo-fuzz` targets |

Rust API reference documentation is published at [docs.rs/hep-root](https://docs.rs/hep-root).

## Benchmarks

Benchmark harnesses comparing `hep-root` against `uproot`, compiled C++ CERN ROOT / `hadd`, and standalone Rust are checked into the repository and assert identical checksums before timing. Reference numbers below were recorded on an Apple M5 (10 logical cores, macOS arm64) with 100,000 entries (8 flat and 2 jagged branches, 64 KiB basket/page target, median of 3 repeats after 1 warm-up); full tables and methodological notes are in [docs/benchmarks.md](docs/benchmarks.md).

**Python: `hep-root` 0.6.0 vs `uproot` 5.7.5** ([`tests/vectors/bench_vs_uproot.py`](tests/vectors/bench_vs_uproot.py); note that `uproot` runs with its default single-threaded executor):

| Workload | `uproot` 5.7.5 (1T) | `hep-root` 1T | `hep-root` 4T |
| :--- | ---: | ---: | ---: |
| TTree flat (LZ4, `np`) | 5.6 ms (750 MB/s) | 3.1 ms (1350 MB/s) | 2.2 ms (1910 MB/s) |
| TTree flat (ZLIB, `np`) | 18.6 ms (226 MB/s) | 12.8 ms (327 MB/s) | 4.5 ms (933 MB/s) |
| TTree flat+jagged (ZSTD, `ak`) | 21.8 ms (298 MB/s) | 20.1 ms (322 MB/s) | 11.6 ms (560 MB/s) |
| TTree flat+jagged (ZLIB, `ak`) | 38.9 ms (167 MB/s) | 30.0 ms (216 MB/s) | 12.3 ms (528 MB/s) |
| RNTuple v1.0 (ZSTD, `ak`) | 24.2 ms (316 MB/s) | 18.9 ms (404 MB/s) | 11.1 ms (686 MB/s) |
| RNTuple v1.0 (ZLIB, `ak`) | 29.0 ms (263 MB/s) | 16.4 ms (466 MB/s) | 9.8 ms (776 MB/s) |

**Rust: `hep-root` 0.6.0 vs compiled CERN ROOT 6.38.04** ([`tests/vectors/bench_vs_root.py`](tests/vectors/bench_vs_root.py), ACLiC `-O2` C++):

| Workload | ROOT 6.38.04 | `hep-root` 0.6.0 |
| :--- | ---: | ---: |
| TTree read, 10 cols (LZ4, 1T / 4T `RDataFrame`*) | 13.3 ms / 19.4 ms | 7.1 ms / 4.1 ms |
| TTree read, 10 cols (ZLIB, 1T / 4T `RDataFrame`*) | 36.5 ms / 42.6 ms | 23.6 ms / 8.2 ms |
| RNTuple v1.0 read, 9 fields (LZ4, 1T / 4T `RDataFrame`*) | 6.8 ms / 9.9 ms | 8.8 ms / 5.7 ms |
| RNTuple v1.0 read, 9 fields (ZSTD, 1T / 4T `RDataFrame`*) | 7.9 ms / 10.8 ms | 14.6 ms / 7.4 ms |
| Merge 4× LZ4 TTree, 27.8 MB (cold CLI†: `hadd -f` / `hadd -fk`) | 777.6 ms / 272.0 ms | 19.2 ms |
| `RooWorkspace` + `HypoTestInverterResult` (warm in-process) | 0.53 ms | 1.26 ms |
| `RooFitResult` inspect (cold CLI†) | 362.1 ms | 3.3 ms |

*\*At 100,000 entries (5–7 MB), `RDataFrame` graph construction and task scheduling dominate ROOT's 4T wall time, making it slower than 1T `TTree::GetEntry` / `RNTupleReader`. Single-threaded RNTuple LZ4/Zstd favors ROOT's native C `liblz4`/`libzstd` over pure-Rust `lz4_flex`/`ruzstd`.*
*†Cold CLI timings include process and Cling startup (~250–350 ms for ROOT/hadd); on multi-gigabyte datasets, steady-state I/O and compression dominate instead.*

To reproduce locally:

```sh
python3 tests/vectors/bench_vs_uproot.py --entries 100000 --repeats 3 --threads 4
python3 tests/vectors/bench_vs_root.py --entries 100000 --repeats 3 --threads 4
cargo run --release --example bench_rust -- --entries 100000 --repeats 3 --threads 4
```

## Verification

Run the pure-Rust test suite without ROOT or Python:

```sh
cargo test --all-targets --features cli,remote --locked
cargo test --doc --features remote --locked
```

With local ROOT and `uproot` installed, `./tests/vectors/verify_all.sh` runs the cross-tool oracle suite (`TFile::Map`, `hadd`, `TTree::Scan`/`Draw`, PyROOT, `RDataFrame`, `ROOT::RNTupleReader`, RooFit/RooStats, and `uproot`). The same suite runs in CI on every push inside an official CERN ROOT 6.38 container. See [docs/verification.md](docs/verification.md) and [tests/vectors/README.md](tests/vectors/README.md) for fixture provenance and regeneration instructions.

Source: <https://gitlab.cern.ch/dgrove/hep-root> (mirror: <https://github.com/derekgrove/hep-root>). Licensed under the MIT license.
