# Reproducible Benchmarks

All three benchmark harnesses are checked into this repository (and included in the crate archive) so anyone can run and verify every number on their own hardware:

- **Python (`hep-root` vs `uproot`)**: [`tests/vectors/bench_vs_uproot.py`](../tests/vectors/bench_vs_uproot.py)
- **Compiled CERN ROOT C++ / `hadd` vs pure-Rust `hep-root`**: [`tests/vectors/bench_vs_root.py`](../tests/vectors/bench_vs_root.py)
- **Pure Rust standalone (no Python or ROOT required)**: [`examples/bench_rust.rs`](../examples/bench_rust.rs)

> Positioning: `hep-root` is built to **complement — not replace — `uproot` and `awkward`**. Every benchmark verifies bit-exact numerical agreement before recording timings, runs 1 warm-up + median of repeats on freshly generated deterministic multi-basket / multi-cluster files, and reports throughput in uncompressed decoded MB/s.

## 1. Python: `hep-root` (1T & multi-threaded) vs `uproot`

### Run it yourself

```sh
pip install hep-root uproot awkward lz4 zstandard
python3 tests/vectors/bench_vs_uproot.py --entries 100000 --repeats 3 --threads 4
```

Options: `--entries N` (default `250000`), `--repeats R` (default `5`), `--threads T` (`0` = auto), `--basket-size BYTES` (default `65536`), `--codecs lz4,zstd,zlib`, `--keep-files DIR`.

### Reference run

- **Hardware / OS**: Apple M5 (10 logical cores), macOS (arm64)
- **Versions**: Python 3.13.12 · `hep-root` 0.6.0 · `uproot` 5.7.5 · `awkward` 2.11.0 · `numpy` 2.4.2
- **Workload**: 100,000 entries (8 flat branches + 2 jagged jet branches, fixed RNG seed `20260600`), 64 KiB basket/page target, 3 timed repeats after 1 warm-up; apples-to-apples `library="np"` on flat `TTree` and `library="ak"` on jagged `TTree` and Format 1.0 `RNTuple`.

| Workload | File (MB) | `uproot` 5.7.5 | `hep-root` 1T | `hep-root` 4T | Speedup (1T / 4T) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| TTree flat (LZ4, np) | 6.95 | 5.6 ms (750 MB/s) | 3.1 ms (1350 MB/s) | 2.2 ms (1910 MB/s) | 1.80x / 2.55x |
| TTree flat (ZSTD, np) | 6.77 | 6.5 ms (645 MB/s) | 6.3 ms (665 MB/s) | 2.7 ms (1535 MB/s) | 1.03x / 2.38x |
| TTree flat (ZLIB, np) | 5.85 | 18.6 ms (226 MB/s) | 12.8 ms (327 MB/s) | 4.5 ms (933 MB/s) | 1.45x / 4.13x |
| TTree flat+jagged (LZ4, ak) | 6.95 | 12.6 ms (515 MB/s) | 10.8 ms (603 MB/s) | 7.0 ms (929 MB/s) | 1.17x / 1.80x |
| TTree flat+jagged (ZSTD, ak) | 6.77 | 21.8 ms (298 MB/s) | 20.1 ms (322 MB/s) | 11.6 ms (560 MB/s) | 1.08x / 1.88x |
| TTree flat+jagged (ZLIB, ak) | 5.85 | 38.9 ms (167 MB/s) | 30.0 ms (216 MB/s) | 12.3 ms (528 MB/s) | 1.29x / 3.16x |
| RNTuple v1.0 (LZ4, ak) | 5.00 | 17.8 ms (429 MB/s) | 11.9 ms (643 MB/s) | 10.0 ms (760 MB/s) | 1.50x / 1.77x |
| RNTuple v1.0 (ZSTD, ak) | 4.93 | 24.2 ms (316 MB/s) | 18.9 ms (404 MB/s) | 11.1 ms (686 MB/s) | 1.28x / 2.17x |
| RNTuple v1.0 (ZLIB, ak) | 4.51 | 29.0 ms (263 MB/s) | 16.4 ms (466 MB/s) | 9.8 ms (776 MB/s) | 1.77x / 2.95x |

## 2. Compiled CERN ROOT C++ / `hadd` vs Pure-Rust `hep-root`

### Run it yourself

```sh
python3 tests/vectors/bench_vs_root.py --entries 100000 --repeats 3 --threads 4
```

Requires `cargo`, `root`, and `hadd` on `PATH` (or pass `--root` / `--hadd`). The script compiles its C++ ROOT benchmark macro once via ACLiC (`-O2`, zero Cling interpreter overhead inside the timed loops), runs both ROOT and `hep-root` on the exact same `.root` files, and asserts identical event sums, jet counts, floating sums, merged entries, and RooFit values before reporting timings.

### Reference run

- **Hardware / OS**: Apple M5 (10 logical cores), macOS (arm64)
- **Versions**: CERN ROOT `6.38.04` (compiled ACLiC `-O2` C++ / `hadd`) vs `hep-root` `0.6.0` (pure Rust `--release`)
- **Workload**: 100,000 entries (8 flat + 2 jagged branches), 3 timed repeats after 1 warm-up, 64 KiB basket/page target, MT=4 threads. Warm 1T uses `TTree::GetEntry` / `ROOT::RNTupleReader`; warm 4T uses compiled `ROOT::RDataFrame::ForeachSlot` with `EnableImplicitMT(4)`.

#### Warm in-process reads

| Workload | ROOT 1T (ms / MB/s) | `hep-root` 1T (ms / MB/s) | ROOT 4T `RDataFrame` (ms / MB/s) | `hep-root` 4T (ms / MB/s) | Speedup (1T / 4T) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| TTree (LZ4) | 13.3 ms (489 MB/s) | 7.1 ms (911 MB/s) | 19.4 ms (334 MB/s) | 4.1 ms (1587 MB/s) | 1.86x / 4.75x |
| TTree (ZSTD) | 14.4 ms (449 MB/s) | 12.6 ms (515 MB/s) | 20.2 ms (321 MB/s) | 5.7 ms (1133 MB/s) | 1.15x / 3.53x |
| TTree (ZLIB) | 36.5 ms (178 MB/s) | 23.6 ms (275 MB/s) | 42.6 ms (152 MB/s) | 8.2 ms (791 MB/s) | 1.55x / 5.19x |
| RNTuple v1.0 (LZ4) | 6.8 ms (1128 MB/s) | 8.8 ms (864 MB/s) | 9.9 ms (773 MB/s) | 5.7 ms (1346 MB/s) | 0.77x / 1.74x |
| RNTuple v1.0 (ZSTD) | 7.9 ms (963 MB/s) | 14.6 ms (523 MB/s) | 10.8 ms (706 MB/s) | 7.4 ms (1031 MB/s) | 0.54x / 1.46x |
| RNTuple v1.0 (ZLIB) | 16.2 ms (470 MB/s) | 13.8 ms (552 MB/s) | 10.7 ms (716 MB/s) | 9.7 ms (791 MB/s) | 1.17x / 1.10x |

#### Merging & RooFit/RooStats workflows

| Workflow | ROOT / `hadd` | `hep-root` (pure Rust) | Speedup |
| :--- | ---: | ---: | ---: |
| Merge 4× LZ4 TTree (27.8 MB, CLI end-to-end vs `hadd -f`) | 777.6 ms | 19.2 ms | 40.56x |
| Merge 4× LZ4 TTree (27.8 MB, CLI end-to-end vs `hadd -f -fk` fast-copy) | 272.0 ms | 19.2 ms | 14.19x |
| `RooWorkspace` + `HypoTestInverterResult` read (warm in-process) | 0.53 ms | 1.26 ms | 0.42x |
| `RooFitResult` inspect (cold CLI startup + read) | 362.1 ms | 3.3 ms | 111.4x |

*Note: Single-threaded RNTuple LZ4/Zstd favors ROOT's C++ `RNTupleReader` (native C `liblz4`/`libzstd` vs pure-Rust `lz4_flex`/`ruzstd`), while multi-threaded reads and CLI merging/inspection favor `hep-root` (parallel basket/page decompression and zero Cling/runtime startup).*

## 3. Pure Rust Standalone: Parallel Decompression, Fast Raw-Basket Merge, and `TTree` → `RNTuple`

### Run it yourself

```sh
cargo run --release --example bench_rust -- --entries 100000 --repeats 3 --threads 4
```

### Reference run

- **Hardware / Version**: Apple M5 (10 logical cores), `hep-root` 0.6.0, 100,000 entries, 64 KiB baskets/pages, 3 repeats after 1 warm-up (1T vs 4T output asserted bit-exact).

| Read workload | File (MB) | 1T (ms / MB/s) | 4T (ms / MB/s) | Parallel scaling |
| :--- | ---: | ---: | ---: | ---: |
| TTree `read_branches` (LZ4, 10 cols) | 6.95 | 8.4 ms (773 MB/s) | 4.9 ms (1315 MB/s) | 1.70x |
| RNTuple `read_fields` (LZ4, 9 fields) | 4.99 | 9.0 ms (844 MB/s) | 5.1 ms (1490 MB/s) | 1.77x |
| TTree `read_branches` (ZSTD, 10 cols) | 6.77 | 11.4 ms (568 MB/s) | 5.0 ms (1310 MB/s) | 2.31x |
| RNTuple `read_fields` (ZSTD, 9 fields) | 5.08 | 13.8 ms (555 MB/s) | 6.5 ms (1182 MB/s) | 2.13x |
| TTree `read_branches` (ZLIB, 10 cols) | 5.81 | 22.7 ms (286 MB/s) | 7.4 ms (876 MB/s) | 3.07x |
| RNTuple `read_fields` (ZLIB, 9 fields) | 4.50 | 12.4 ms (618 MB/s) | 6.1 ms (1242 MB/s) | 2.01x |

| Pipeline operation | Output (MB) | Median time | Throughput (decoded) |
| :--- | ---: | ---: | ---: |
| `merge_files` (2× LZ4 TTree, fast raw-basket copy) | 13.89 | 5.4 ms | 2419 MB/s (6.65x vs re-encode) |
| `merge_files` (2× LZ4 TTree, decode/re-encode) | 14.28 | 35.7 ms | 364 MB/s |
| `tree_to_rntuple_file` (LZ4 TTree → Zstd RNTuple) | 5.19 | 78.5 ms | 83 MB/s |

## Notes on Methodology

- All files sit in temporary storage and are warmed once before timing, so numbers measure decompression + decoding + layout construction rather than cold disk latency.
- Actual wall-clock ratios vary by CPU architecture, compression level, branch count, basket/page size, and storage latency — always benchmark on your own files and target machine.
