# Reading ROOT Files, Trees, Histograms, and Analysis Objects

`hep-root` opens 32-bit and 64-bit `TFile` archives from local disk (`LocalFile`), in-memory buffers (`MemorySource`), or any byte-range implementation of `ByteSource`.

## Trees (`TTree`, `TNtuple`, `TNtupleD`)

The tree reader supports layouts written by ROOT 5.22 through 6.38, at top level or nested inside `TDirectory` hierarchies, across all compression codecs ROOT writes (`None`, `zlib`, `LZ4`, `zstd`, `LZMA`, plus uncompressed embedded baskets stored inside the tree record). LZMA streams are decoded with a dictionary cap of 64 MiB (the largest dictionary ROOT requests); streams declaring a larger dictionary are refused.

Supported branch layouts:

- Flat scalar numeric and boolean branches (all 11 kinds, including `TLeafG` `Long_t`/`ULong_t`) and fixed-size arrays (`x[N]/T`).
- Counted jagged arrays (`Jet_pt[nJet]/F`) and split collection members.
- Packed floats (`Float16_t` and range- or bit-quantized `Double32_t`).
- Unsplit and split `std::vector<T>` and nested numeric vectors (`std::vector<std::vector<T>>` and deeper, up to `MAX_VECTOR_DEPTH`).
- Strings (`std::string`, `TString`, `TLeafC`, `std::vector<std::string>`, `std::vector<TString>`, including split string branches).
- Unsplit object and `std::vector<Object>` branches, returned as memory-bounded `StreamedObject` records (`read_object_entry`, `read_object_range`).

Unsupported branch classes such as `TBranchObject` are surfaced explicitly in `Tree::unread_branches` rather than silently omitted; member-wise nested STL containers, `std::map` branches, and friend trees (`TFriendElement`) return `Error::Unsupported`.

Directories can be traversed via `RootFile::root_dir` / `RootFile::dir_at` (`DirHandle`), and explicit key cycles can be addressed with `dir/name;cycle` paths (e.g. `key_at("dir/h1;1")`).

Baskets covering a requested entry range are fetched in coalesced byte-range reads. `read_branches` coalesces reads across multiple numeric branches in one pass, and `iter_branches` returns a basket-aligned `BranchBatches` streaming iterator. `Values` exposes typed little-endian accessors (`to_f32_vec`, `to_f64_vec`, `to_i32_vec`, `jagged_f32`, `iter_entries`, and corresponding types for each `Kind`):

```rust,no_run
use hep_root::{LocalFile, RootFile};

fn main() -> Result<(), hep_root::Error> {
    let file = RootFile::open(LocalFile::open("events.root")?)?;
    let events = file.tree("Events")?;

    let pt = events.branch("Jet_pt").expect("Jet_pt branch");
    let eta = events.branch("Jet_eta").expect("Jet_eta branch");
    let cols = file.read_branches(&[pt, eta], 0, events.entries)?;
    println!("read {} jets", cols[0].jagged_f32()?.iter().map(Vec::len).sum::<usize>());

    if let Some(nested_branch) = events.branch("constituent_pt") {
        let nested = file.read_nested_range(nested_branch, 0, 100)?;
        println!("nested vector depth: {}", nested.depth());
    }
    Ok(())
}
```

## Multi-file chains, parallel decompression, and remote `ByteSource`

- **`TreeChain<S>`, `LazyTreeChain<S>`, and `RNTupleChain<S>`**: read contiguous global entry ranges across an ordered list (or `glob` pattern) of files over any `ByteSource`, coalescing per-file reads and aggregating `ReadStats`. `LazyTreeChain` additionally caps the number of simultaneously open file handles via an LRU cache (`max_open`, default 16) so chains of hundreds or thousands of files never exhaust OS file descriptors. Single-column (`read_range`, `read_field`), multi-column (`read_branches`, `read_fields`), and basket-aligned streaming (`iter_range`, `iter_branches`, `iter_field`) accessors are provided.
- **Parallel decompression**: `read_range`, `read_branches`, `read_field`, `read_fields`, and their chain equivalents decompress multi-basket or multi-page batches across `std::thread::scope` workers with deterministic ordering and bounded memory. Thread count is controlled with `set_decompression_threads(n)` (`0` = automatic up to `min(available_parallelism, 8)`, `1` = single-threaded, `N > 1` = up to `N` threads) on `RootFile`, `TreeChain`, `LazyTreeChain`, or `RNTupleChain`.
- **Custom byte-range sources**: implement `ByteSource` for custom range-addressable storage. `RootFile::stats` always tracks request count (`requests`), range count (`range_count`), and total bytes read (`bytes`); full per-range `(offset, len)` history (`ReadStats::ranges`) is opt-in via `RootFile::trace_ranges(true)` so long-lived sessions never grow unboundedly. `source::joined` merges nearby ranges across short gaps.
- **Native WLCG / EOS remote I/O (`features = ["remote"]`, Rust `1.91+`)**: adds `remote::RemoteClient`, `remote::RemoteFile`, `remote::RemoteOptions`, `remote::AnySource`, `remote::HeadInfo`, `remote::RemoteFailure`, and `remote::RemoteEvent` backed by `grid-trust`, `voms-proxy`, and `wlcg-doors`:
  - Translates `root://<host>[:port]//<path>` URLs (e.g. `root://cmseos.fnal.gov//store/...`, `root://eoscms.cern.ch//eos/...`, `root://eospublic.cern.ch//eos/...`) to their active WLCG CRIC HTTPS/WebDAV doors, and reads `davs://`, `https://`, and `http://` URLs directly.
  - Auto-discovers `$X509_USER_PROXY` or `/tmp/x509up_u<uid>` and trusts embedded WebPKI, CERN, and IGTF CA anchors plus `$X509_CERT_DIR`. Client certificates and custom headers are strictly scoped to HTTPS requests within the trusted WLCG site (or explicit `RemoteOptions::with_header_origins` allowlists) and stripped on cross-site or plain-HTTP redirects.
  - Exposes standalone `HEAD` metadata probes (`RemoteClient::head`), reusable `TrustScope`-checked HTTP/WebDAV text requests (`RemoteClient::request_text`, e.g. `PROPFIND`), per-request overall timeouts (`RemoteOptions::with_operation_timeout`), structured failure classification (`RemoteFailure`, `RemoteFile::last_failure`), and an optional observer hook (`RemoteOptions::with_observer`, `RemoteFile::multipart_fallbacks`).
  - Batches up to 64 byte ranges by default (`DEFAULT_MAX_RANGES = 64`) per `multipart/byteranges` GET across up to 6 concurrent connections (`std::thread::scope`), caches disk-server redirects, adapts batch sizes on `400`/`416`, and falls back to 64 KiB gap-joined single-range reads when a server does not support multipart responses.
  - Works seamlessly across `RootFile::open_url` / `open_any`, `TreeChain::open_any`, `RNTupleChain::open_any`, `merge_files`, `tree_to_rntuple_file`, `chain_to_rntuple_file`, and the CLI (`--features cli,remote`).
  - Enabled by default in the Python wheels (`pip install hep-root`), with automatic `fsspec` fallback for binary-only XRootD redirectors not in WLCG CRIC (or other schemes such as `s3://`/`gs://`).

```rust,no_run
use hep_root::{LocalFile, TreeChain};

fn main() -> Result<(), hep_root::Error> {
    let sources = vec![LocalFile::open("part1.root")?, LocalFile::open("part2.root")?];
    let chain = TreeChain::open(sources, "Events")?;
    chain.set_decompression_threads(4);

    let total = chain.entries();
    let cols = chain.read_branches(&["run", "luminosityBlock", "event"], 0, total)?;
    println!("{} entries, {} bytes read", cols[0].to_i32_vec()?.len(), chain.stats().bytes);
    Ok(())
}
```

## Histograms, profiles, efficiencies, graphs, and analysis objects

Objects saved at any directory depth are read for ROOT 5.22 through 6.38 and for Geant4's `tools::wroot` writer. Unknown class versions and histograms written with un-flushed buffers (`fBuffer[0] > 0`) are refused with `Error::Unsupported`.

- **`TH1`, `TH2`, `TH3`** (`C`, `S`, `I`, `L`, `F`, `D`): all cells including underflow and overflow in ROOT's global-bin order (`ix + (nx + 2) * (iy + (ny + 2) * iz)`), `fSumw2`, stored statistics (`fTsumw`, `fTsumw2`, `fTsumwx`, ...), bin error option, axis titles, bin labels, variable bin edges, and axis drawing attributes (`histogram_at`, `histogram2d_at`, `histogram3d_at`, `any_histogram_at`), plus analysis helpers (`find_bin`, `integral`, `integral_and_error`, `mean`, `std_dev`, `rebin`, `errors_poisson`, `projection_x`/`y`/`z`, `project_xy`/`xz`/`yz`).
- **`TProfile`, `TProfile2D`, `TProfile3D`**: bin contents, errors, and effective entries matching ROOT across all error modes (`profile_at`, `profile2d_at`, `profile3d_at`).
- **`TEfficiency` (1D–3D)**: passed and total histograms, statistic option, confidence level, global and per-bin Beta priors, weight, flags, and `Efficiency::interval` reproducing `TEfficiency::GetEfficiency`, `GetEfficiencyErrorLow`, and `GetEfficiencyErrorUp` across all 9 statistic options (`efficiency_at`).
- **`TGraph*` and `TGraph2D*`**: `TGraph`, `TGraphErrors`, `TGraphAsymmErrors` (`graph_at`), and `TGraph2D`, `TGraph2DErrors`, `TGraph2DAsymmErrors` (`graph2d_at`).
- **Metadata, linear algebra, containers, and N-dimensional histograms**: `TParameter<T>` (all numeric and `bool` instantiations; `parameter_at`), `TObjString` (`obj_string_at`), `TNamed` (`named_at`), `TVectorT<float/double>` (`vector_at`), `TMatrixT<float/double>` and `TMatrixTSym<float/double>` (`matrix_at`), `TList`/`THashList`/`TObjArray` (`collection_at`), `TMap` (`map_at`), `THnSparse*` (`sparse_histogram_at`), and `THn*` (`nd_histogram_at`).
- **Generic streamer engine**: `members::StreamerTable`, `RootFile::streamer_table`, `read_streamed`, `read_streamed_at`, and `read_object_range` decode arbitrary `TStreamerInfo`-described objects into memory-bounded `Object`/`Value` trees.

```rust,no_run
use hep_root::{classify, LocalFile, ObjectKind, RootFile};

fn main() -> Result<(), hep_root::Error> {
    let file = RootFile::open(LocalFile::open("plots.root")?)?;
    for key in hep_root::file::latest_cycles(&file.directory_keys_at("control")?) {
        match classify(&key.class_name) {
            ObjectKind::Histogram { dimension: 2 } => {
                let h = file.histogram2d(key)?;
                println!("{}: {}x{} bins, {} entries", h.name, h.x_axis.bins, h.y_axis.bins, h.entries);
            }
            ObjectKind::Profile { dimension: 3 } => {
                let p = file.profile3d(key)?;
                println!("{}: {}x{}x{} bins", p.histogram.name, p.histogram.x_axis.bins, p.histogram.y_axis.bins, p.histogram.z_axis.bins);
            }
            ObjectKind::Efficiency => {
                let e = file.efficiency(key)?;
                println!("{}: {:?}", e.name, e.statistic);
            }
            other => println!("{}: {other:?}", key.name),
        }
    }
    Ok(())
}
```
