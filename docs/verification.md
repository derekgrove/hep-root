# Verification, Fuzzing, and Benchmarking

Every test vector, fixture-generator ROOT macro, ROOT-dumped ground-truth file, hostile-input test, cross-tool oracle script, benchmark script, and fuzz target is checked into this repository so every claim can be reproduced directly.

## 1. Pure-Rust Test Suite (No ROOT or Python Required)

Runs all unit, integration, CLI, byte-for-byte `write_reference.root` parity, memory-bounded hostile-input (`file_hostile`, `roofit_hostile`, `decompress_memory`, `v05_hostile`, `v06_hostile`), sparse >2 GiB 64-bit, and README doc tests:

```sh
cargo test --all-targets --features cli --locked
cargo test --doc --locked
cargo clippy --all-targets --features cli --locked -- -D warnings
RUSTDOCFLAGS="-D warnings" cargo doc --no-deps --locked
```

## 2. Live Cross-Tool Oracle Suite (`verify_all.sh`)

Builds the release examples and CLI, generates fresh `.root` files across all codecs (`None`, `zlib`, `LZ4`, `zstd`), 64-bit layout, safe `UPDATE` mode, pure-Rust `merge_files`, and `tree_to_rntuple`, and verifies everything against local ROOT (`TFile::Map`, `hadd`, `TTree::Scan`/`Draw`, PyROOT, `RDataFrame`, `ROOT::RNTupleReader`, RooFit/RooStats) and `uproot`, plus Python wheel tests and CLI smoke checks:

```sh
./tests/vectors/verify_all.sh
```

Both **GitHub Actions** ([`.github/workflows/ci.yml`](../.github/workflows/ci.yml)) and **CERN GitLab CI** ([`.gitlab-ci.yml`](../.gitlab-ci.yml)) run the full Rust suite, `clippy -D warnings`, Rust `1.87` MSRV check, Python 3.11–3.14 wheel tests (NumPy-only and with `awkward`/`pyarrow`/`fsspec`), and `./tests/vectors/verify_all.sh --require-oracles` inside an official CERN ROOT 6.38 container (`rootproject/root:6.38.00-ubuntu25.10`) with `uproot` on every push and PR.

## 3. Test Against Your Own `.root` Files

```sh
python3 tests/vectors/compare_with_uproot.py /path/to/your_histograms.root
cargo build --release --example rntuple_json
python3 tests/vectors/compare_rntuple.py target/release/examples/rntuple_json --root "$(which root)" /path/to/your_rntuple.root
cargo build --release --example roofit_json
python3 tests/vectors/compare_roofit_with_root.py target/release/examples/roofit_json /path/to/your_workspace.root
```

## 4. Hostile-Input Bounds & Fuzzing (`cargo-fuzz`)

Memory-bounded counting-allocator tests (`tests/file_hostile.rs`, `tests/roofit_hostile.rs`, `tests/decompress_memory.rs`, `tests/v05_hostile.rs`, `tests/v06_hostile.rs`) assert strict peak-allocation bounds and zero panics across corrupted headers, directory cycles, huge declared counts, DAG pointer bombs, truncated compression blocks, and parallel error paths.

13 `cargo-fuzz` targets live under `fuzz/fuzz_targets/` (`file_tree`, `analysis`, `update`, `rntuple`, `roofit`, `roofit_deep`, `merge`, `convert`, `histogram`, `profile`, `efficiency`, `graph`, `decompress`):

```sh
cargo +nightly fuzz run merge -- -max_total_time=60 -rss_limit_mb=1024
cargo +nightly fuzz run roofit_deep -- -max_total_time=60 -rss_limit_mb=1024
cargo +nightly fuzz run convert -- -max_total_time=60 -rss_limit_mb=1024
```

## 5. Reproducible Benchmarking

See [`docs/benchmarks.md`](benchmarks.md) for methodology, full tables, and all three preserved harnesses:

- Python (`hep-root` vs `uproot`, verifying bit-exact numerical agreement before timing): [`tests/vectors/bench_vs_uproot.py`](../tests/vectors/bench_vs_uproot.py)
- Compiled CERN ROOT 6.38 C++ / `hadd` vs pure-Rust `hep-root`: [`tests/vectors/bench_vs_root.py`](../tests/vectors/bench_vs_root.py)
- Pure Rust standalone (parallel reads, fast raw-basket `merge_files` vs re-encode, `tree_to_rntuple_file`): [`examples/bench_rust.rs`](../examples/bench_rust.rs)

```sh
python3 tests/vectors/bench_vs_uproot.py --entries 100000 --repeats 3 --threads 4
python3 tests/vectors/bench_vs_root.py --entries 100000 --repeats 3 --threads 4
cargo run --release --example bench_rust -- --entries 100000 --repeats 3 --threads 4
```

See [`tests/vectors/README.md`](../tests/vectors/README.md) for the provenance of every committed fixture and how to regenerate them with ROOT.
