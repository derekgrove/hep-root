# hep-root

[![GitHub CI + ROOT Oracle](https://github.com/derekgrove/hep-root/actions/workflows/ci.yml/badge.svg)](https://github.com/derekgrove/hep-root/actions/workflows/ci.yml)
[![CERN GitLab CI](https://gitlab.cern.ch/dgrove/hep-root/badges/main/pipeline.svg)](https://gitlab.cern.ch/dgrove/hep-root/-/pipelines)
[![crates.io](https://img.shields.io/crates/v/hep-root.svg)](https://crates.io/crates/hep-root)
[![docs.rs](https://docs.rs/hep-root/badge.svg)](https://docs.rs/hep-root)
[![PyPI](https://img.shields.io/pypi/v/hep-root.svg)](https://pypi.org/project/hep-root/)

ROOT files in pure Rust (`#![forbid(unsafe_code)]`, zero C/C++ build dependencies): no ROOT installation, no C++.
Available as a Rust crate (`cargo add hep-root`, MSRV `1.87`), an optional zero-ROOT CLI (`cargo install hep-root --features cli`), and a Python package (`pip install hep-root`, [Python README](python/README.md)).

## At a glance: complementing `uproot` without ROOT

`hep-root` powers pure-Rust HEP tools and is designed to **complement — not replace — [`uproot`](https://uproot.readthedocs.io/)** in Python. Alongside general-purpose `TTree` and histogram I/O, it covers workflows where `uproot` 5.7 does not currently support the operation and users would otherwise need a full ROOT / PyROOT installation:

| Capability (zero ROOT / C++ installation) | `hep-root` 0.6 | `uproot` 5.7 |
| :--- | :---: | :---: |
| **Pure-Rust `hadd`-style file merging** (`TH1`–`TH3`, `TProfile`–`3D`, `TEfficiency`, fast raw-basket `TTree` copy, Format 1.0 `RNTuple`, auto 64-bit) | Yes *(0 diffs vs `hadd`)* | No |
| **Deeper RooFit / CMS Combine & RooStats reading** (`RooFitResult`, `RooWorkspace`, `RooDataHist`, `RooDataSet`, `RooHistPdf`, `RooFormulaVar`, `ModelConfig`, `HypoTestResult`, `HypoTestInverterResult`, `Workspace::diff`) | Yes *(0 diffs vs PyROOT 6.38)* | No |
| **`TTree` → Format 1.0 `ROOT::RNTuple` streaming conversion** (+ RNTuple ↔ Parquet interop) | Yes *(0 diffs vs ROOT 6.38)* | No |
| **Format 1.0 `ROOT::RNTuple` writing & full-spec reading** (chunked blobs, `Structure::Streamer`, quantized reals, representation switches, multi-cluster, `UPDATE` mode) | Yes *(0 diffs vs ROOT 6.38)* | Partial read / No write |
| **`TEfficiency` (1D–3D)** read & write, with exact ROOT intervals for all 9 statistic options | Yes | No *(fails to deserialize)* |
| **Zero-ROOT CLI (`hep-root`)** (`ls`, `fit`, `eff`, `diff`, `merge`, `to-rntuple`) + multi-threaded `#![forbid(unsafe_code)]` Rust core & GIL-free Python wheels | Rust + Python + CLI | Python only |

*Every claim above is checked automatically on every commit against official CERN ROOT 6.38 (`hadd`, `TFile::Map`, PyROOT, `RDataFrame`, `RNTupleReader`) and `uproot` 5.7 via [`./tests/vectors/verify_all.sh`](tests/vectors/verify_all.sh) ([GitHub CI](https://github.com/derekgrove/hep-root/actions/workflows/ci.yml) · [CERN GitLab CI](https://gitlab.cern.ch/dgrove/hep-root/-/pipelines)).*

## Quick start

### Rust

```rust
use hep_root::{LocalFile, RootFile};

fn main() -> Result<(), hep_root::Error> {
    // Multi-threaded TTree reading (nested vectors, strings, packed floats, all ROOT codecs)
    let file = RootFile::open(LocalFile::open("tests/vectors/tree_v05.root")?)?;
    let events = file.tree("Events")?;
    let nested = file.read_nested_range(events.branch("vvf").unwrap(), 0, 3)?;
    assert_eq!(nested.depth(), 2);

    // Deeper RooFit / CMS Combine & RooStats reading without PyROOT
    let rf = RootFile::open(LocalFile::open("tests/vectors/roofit_v06.root")?)?;
    let ws = rf.workspace_at("w")?;
    let ws_alt = rf.workspace_at("w_alt")?;
    assert!(!ws.data_hist("data_obs").unwrap().weights.is_empty());
    assert!(!ws.diff(&ws_alt).is_empty());
    assert!(rf.hypo_test_inverter_result_at("standalone_htir_asym")?.upper_limit.is_finite());
    Ok(())
}
```

Merging (`hadd`-style) and streaming `TTree` → Format 1.0 `ROOT::RNTuple`:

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

# Open local paths, bytes/memoryview, file-like/fsspec objects, or HTTPS URLs (partial range reads)
with hep_root.open("fitDiagnostics.root") as f:
    fit = f.fit_result("fit_s")
    print(fit.status, fit.parameter("r"))

hep_root.merge(["part1.root", "part2.root"], "merged.root", compression="zstd")
hep_root.tree_to_rntuple("events.root", "Events", "events_rntuple.root", compression="zstd")
```

See [`python/README.md`](python/README.md) for NumPy, PyArrow, Awkward Array, Polars, Parquet, and `FileUpdater` examples.

### Zero-ROOT CLI (`hep-root`)

Installed via `cargo install hep-root --features cli` or `pip install hep-root`:

```sh
hep-root ls events.root
hep-root fit fitDiagnostics.root fit_s
hep-root eff trigger_eff.root eff/e1
hep-root diff workspace_a.root workspace_b.root
hep-root merge merged.root part1.root part2.root --compression zstd
hep-root to-rntuple events.root:Events events_rntuple.root:Events --compression zstd
```

## Documentation

| Guide | Topics |
| :--- | :--- |
| [Reading files & objects](docs/reading.md) | `TTree` layouts, `TreeChain`/`RNTupleChain`, parallel decompression, remote `ByteSource`, `TH1`–`TH3`, `TProfile`–`3D`, `TEfficiency`, `TGraph*`, streamer engine |
| [Format 1.0 `ROOT::RNTuple`](docs/rntuple.md) | Full-spec RNTuple reading & writing, `TTree`→`RNTuple` streaming converter, Parquet/Arrow interop |
| [RooFit, Combine & RooStats](docs/roofit.md) | `RooFitResult`, `RooWorkspace`, `RooDataHist`, `RooDataSet`, `RooHistPdf`, `RooFormulaVar`, `ModelConfig`, `HypoTestResult`, `HypoTestInverterResult`, `Workspace::diff` |
| [Writing, updating, merging & CLI](docs/writing-and-merging.md) | Streaming 64-bit `FileWriter`, safe `UPDATE` mode `FileUpdater`, pure-Rust `hadd`-style `merge_files`, CLI reference |
| [Python package](python/README.md) | `abi3` wheels (`pip install hep-root`), remote/in-memory `open(...)`, NumPy / Arrow / Awkward / Polars / Parquet |
| [Benchmarks](docs/benchmarks.md) | Reproducible `uproot`, compiled CERN ROOT 6.38 / `hadd`, and pure-Rust harnesses + full tables |
| [Verification & fuzzing](docs/verification.md) | Live CERN ROOT 6.38 & `uproot` oracles (`verify_all.sh`), hostile-input bounds, 13 `cargo-fuzz` targets |

Full Rust API docs live at [docs.rs/hep-root](https://docs.rs/hep-root).

## Benchmarking

All benchmark harnesses are checked into the repo so anyone can reproduce and verify them locally (bit-exact outputs/checksums are asserted before timing). Reference summaries on Apple M5 (`--entries 100000 --repeats 3 --threads 4`; full methodology and all tables in [`docs/benchmarks.md`](docs/benchmarks.md)):

**Python: `hep-root` 0.6.0 vs `uproot` 5.7.5** (`tests/vectors/bench_vs_uproot.py`, apples-to-apples `np`/`ak`):

| Workload | `uproot` 5.7.5 | `hep-root` 1T | `hep-root` 4T | Speedup (1T / 4T) |
| :--- | ---: | ---: | ---: | ---: |
| TTree flat (LZ4, np) | 5.6 ms (750 MB/s) | 3.1 ms (1350 MB/s) | 2.2 ms (1910 MB/s) | 1.80x / 2.55x |
| TTree flat (ZLIB, np) | 18.6 ms (226 MB/s) | 12.8 ms (327 MB/s) | 4.5 ms (933 MB/s) | 1.45x / 4.13x |
| TTree flat+jagged (ZSTD, ak) | 21.8 ms (298 MB/s) | 20.1 ms (322 MB/s) | 11.6 ms (560 MB/s) | 1.08x / 1.88x |
| TTree flat+jagged (ZLIB, ak) | 38.9 ms (167 MB/s) | 30.0 ms (216 MB/s) | 12.3 ms (528 MB/s) | 1.29x / 3.16x |
| RNTuple v1.0 (ZSTD, ak) | 24.2 ms (316 MB/s) | 18.9 ms (404 MB/s) | 11.1 ms (686 MB/s) | 1.28x / 2.17x |
| RNTuple v1.0 (ZLIB, ak) | 29.0 ms (263 MB/s) | 16.4 ms (466 MB/s) | 9.8 ms (776 MB/s) | 1.77x / 2.95x |

**Pure Rust: `hep-root` 0.6.0 vs compiled CERN ROOT 6.38.04 & `hadd`** (`tests/vectors/bench_vs_root.py`, ACLiC `-O2` C++):

| Workload | ROOT 6.38.04 | `hep-root` 0.6.0 | Speedup |
| :--- | ---: | ---: | ---: |
| TTree read, 10 cols (LZ4, 1T / 4T) | 13.3 ms / 19.4 ms | 7.1 ms / 4.1 ms | 1.86x / 4.75x |
| TTree read, 10 cols (ZLIB, 1T / 4T) | 36.5 ms / 42.6 ms | 23.6 ms / 8.2 ms | 1.55x / 5.19x |
| RNTuple v1.0 read, 9 fields (LZ4, 1T / 4T) | 6.8 ms / 9.9 ms | 8.8 ms / 5.7 ms | 0.77x / 1.74x |
| RNTuple v1.0 read, 9 fields (ZSTD, 1T / 4T) | 7.9 ms / 10.8 ms | 14.6 ms / 7.4 ms | 0.54x / 1.46x |
| Merge 4× LZ4 TTree (27.8 MB, CLI vs `hadd -f` / `-fk`) | 777.6 ms / 272.0 ms | 19.2 ms | 40.6x / 14.2x |
| `RooWorkspace` + `RooStats` read (warm in-process) | 0.53 ms | 1.26 ms | 0.42x |
| `RooFitResult` inspect (cold CLI startup + read) | 362.1 ms | 3.3 ms | 111.4x |

Reproduce on your own hardware:

```sh
python3 tests/vectors/bench_vs_uproot.py --entries 100000 --repeats 3 --threads 4
python3 tests/vectors/bench_vs_root.py --entries 100000 --repeats 3 --threads 4
cargo run --release --example bench_rust -- --entries 100000 --repeats 3 --threads 4
```

## Verification

Run the pure-Rust suite (`cargo test --all-targets --features cli --locked && cargo test --doc --locked`) or the full cross-tool oracle against local ROOT / `uproot` (`./tests/vectors/verify_all.sh`). See [`docs/verification.md`](docs/verification.md) and [`tests/vectors/README.md`](tests/vectors/README.md) for details.

Source: <https://gitlab.cern.ch/dgrove/hep-root> (mirror: <https://github.com/derekgrove/hep-root>). Licensed under the MIT license.
