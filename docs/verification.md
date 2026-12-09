# Verification and Fuzzing

Test vectors, ROOT fixture-generator macros, ground-truth value dumps, hostile-input tests, cross-tool oracle scripts, and fuzz targets are checked into the repository. See [`tests/vectors/README.md`](../tests/vectors/README.md) for the provenance of every committed fixture and how to regenerate them with ROOT.

## 1. Pure-Rust test suite

Runs unit, integration, CLI, local TLS/mTLS VOMS-proxy remote I/O (`tests/remote_https.rs`), byte-for-byte `write_reference.root` parity, memory-bounded hostile-input (`file_hostile`, `roofit_hostile`, `decompress_memory`, `v05_hostile`, `v06_hostile`), sparse >2 GiB 64-bit, and README doc tests without ROOT or Python:

```sh
cargo test --all-targets --features cli --locked
cargo test --all-targets --features cli,remote --locked
cargo test --doc --features remote --locked
cargo clippy --all-targets --features cli,remote --locked -- -D warnings
RUSTDOCFLAGS="-D warnings" cargo doc --features remote --no-deps --locked
```

## 2. Cross-tool oracle suite (`verify_all.sh`)

Builds the release examples and CLI, generates fresh `.root` files across codecs (`None`, `zlib`, `LZ4`, `zstd`), 64-bit layout, `UPDATE` mode, `merge_files`, and `tree_to_rntuple`, and checks every output against local ROOT (`TFile::Map`, `hadd`, `TTree::Scan`/`Draw`, PyROOT, `RDataFrame`, `ROOT::RNTupleReader`, RooFit/RooStats) and `uproot`, together with Python package and CLI tests:

```sh
./tests/vectors/verify_all.sh
```

[GitHub Actions](../.github/workflows/ci.yml) and [CERN GitLab CI](../.gitlab-ci.yml) run the Rust test suite (across Linux, macOS, and Windows), `clippy -D warnings` (core and Python extension), `rustdoc -D warnings`, Rust `1.87` MSRV verification, a 32-bit `i686-unknown-linux-gnu` compile check, compile checks for all 15 `cargo-fuzz` targets, advisory `cargo audit`, Python 3.11–3.14 wheel tests (NumPy-only, full ecosystem with `awkward`, `pyarrow`, `polars`, `fsspec`, `pandas`, and `hist`, plus `stubtest`), and `./tests/vectors/verify_all.sh --require-oracles` inside an official CERN ROOT 6.38 container (`rootproject/root:6.38.00-ubuntu25.10`) on every push and pull request.

## 3. Checking against arbitrary `.root` files

The oracle comparison scripts can be run against any local `.root` file:

```sh
python3 tests/vectors/compare_with_uproot.py /path/to/histograms.root
cargo build --release --example rntuple_json
python3 tests/vectors/compare_rntuple.py target/release/examples/rntuple_json --root "$(which root)" /path/to/rntuple.root
cargo build --release --example roofit_json
python3 tests/vectors/compare_roofit_with_root.py target/release/examples/roofit_json /path/to/workspace.root
```

## 4. Hostile-input bounds and fuzzing (`cargo-fuzz`)

Counting-allocator tests (`tests/file_hostile.rs`, `tests/roofit_hostile.rs`, `tests/decompress_memory.rs`, `tests/v05_hostile.rs`, `tests/v06_hostile.rs`) enforce peak-allocation bounds and panic-free error returns across corrupted headers, directory cycles, inflated element counts, cyclic pointer-amplification graphs, truncated compressed blocks, and parallel error paths.

15 `cargo-fuzz` targets live under `fuzz/fuzz_targets/` (`file_tree`, `analysis`, `update`, `rntuple`, `roofit`, `roofit_deep`, `merge`, `convert`, `histogram`, `profile`, `efficiency`, `graph`, `decompress`, `remote_multipart`, `chain_branches`):

```sh
cargo +nightly fuzz run merge -- -max_total_time=60 -rss_limit_mb=1024
cargo +nightly fuzz run roofit_deep -- -max_total_time=60 -rss_limit_mb=1024
cargo +nightly fuzz run convert -- -max_total_time=60 -rss_limit_mb=1024
cargo +nightly fuzz run remote_multipart -- -max_total_time=60 -rss_limit_mb=1024
cargo +nightly fuzz run chain_branches -- -max_total_time=60 -rss_limit_mb=1024
```
