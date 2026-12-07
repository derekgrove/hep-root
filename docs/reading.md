# Reading ROOT Files, Trees, Histograms, and Analysis Objects

`hep-root` opens 32-bit and 64-bit `TFile`s from local disk or any byte-range source (`ByteSource`), with zero C/C++ dependencies and `#![forbid(unsafe_code)]`.

## Trees (`TTree`, `TNtuple`, `TNtupleD`)

Reads trees from ROOT 5.22 to 6.38 (top-level or nested inside `TDirectory`s), in every codec ROOT writes (`None`, `zlib`, `LZ4`, `zstd`, `LZMA`, plus uncompressed embedded baskets kept inside the tree record). An LZMA stream is decoded with a dictionary cap of 64 MiB (the most ROOT asks for); anything larger is refused.

Supported branch layouts:

- Flat scalar numeric and boolean branches (all 11 kinds) and fixed-size arrays (`x[N]/T`)
- Counted jagged arrays (`Jet_pt[nJet]/F`) and split collection members
- `Float16_t` and range/bit-quantized `Double32_t`
- Unsplit `std::vector<T>` and nested numeric vectors (`std::vector<std::vector<T>>` and deeper)
- Full strings (`std::string`, `TString`, `TLeafC`, `std::vector<std::string>`, `std::vector<TString>`)
- Unsplit object and `std::vector<Object>` branches as bounded `StreamedObject` records (`read_object_entry`, `read_object_range`)

Baskets over a requested entry range are fetched in coalesced reads, and `Values` exposes typed little-endian unpackers (`to_f32_vec`, `to_f64_vec`, `to_i32_vec`, `jagged_f32`, `iter_entries`, ...):

```rust
use hep_root::{LocalFile, RootFile};

fn main() -> Result<(), hep_root::Error> {
    let file = RootFile::open(LocalFile::open("tests/vectors/tree_v05.root")?)?;
    let events = file.tree("Events")?;
    let vvf = events.branch("vvf").unwrap();
    let nested = file.read_nested_range(vvf, 0, 3)?;
    assert_eq!(nested.depth(), 2);
    let strings = file.read_strings(events.branch("s_cstr").unwrap(), 0, 3)?;
    assert_eq!(strings.len(), 3);
    let vstrings = file.read_string_vectors(events.branch("vs_std").unwrap(), 0, 3)?;
    assert_eq!(vstrings.len(), 3);
    Ok(())
}
```

## Multi-file datasets, parallel decompression, and remote `ByteSource`

- **`TreeChain<S>` and `RNTupleChain<S>`**: read contiguous global entry ranges across an ordered list of files over any `ByteSource`, coalescing per-file reads and aggregating `ReadStats`.
- **Parallel Rust decompression**: bulk `TTree` (`read_range`, `read_branches`) and `RNTuple` (`read_field`, `read_fields`) reads decompress multi-basket/multi-page batches in parallel across pure-Rust `std::thread::scope` workers with deterministic ordering and bounded memory. Configure via `set_decompression_threads(n)` (`0` = auto, `1` = single-threaded, `N > 1` = up to `N` threads) on `RootFile`, `TreeChain`, or `RNTupleChain`.
- **Custom byte-range sources**: implement `ByteSource` for HTTPS, XRootD, S3, or in-memory buffers; `RootFile::stats` reports request count, byte ranges, and total bytes read, and `source::joined` coalesces nearby ranges across short gaps. In Python, `hep_root.open(...)` natively accepts local paths, `bytes`/`memoryview`, file-like/`fsspec` objects, and `http://`/`https://` URLs.

```rust
use hep_root::{LocalFile, TreeChain};

fn main() -> Result<(), hep_root::Error> {
    let sources = vec![
        LocalFile::open("tests/vectors/tree_v05.root")?,
        LocalFile::open("tests/vectors/tree_v05.root")?,
    ];
    let chain = TreeChain::open(sources, "Events")?;
    chain.set_decompression_threads(4);
    let total = chain.entries();
    let idx = chain.read_range("idx", 0, total)?;
    assert_eq!(idx.to_i32_vec()?.len() as i64, total);
    Ok(())
}
```

## Histograms, profiles, efficiencies, graphs, analysis objects, and streamer engine

Reads objects saved at any directory depth (ROOT 5.22–6.38 plus Geant4's `tools::wroot`; unknown class versions and un-flushed buffered histograms with `fBuffer[0] > 0` are refused with `Error::Unsupported`):

- **`TH1`, `TH2`, `TH3`** (`C`, `S`, `I`, `L`, `F`, `D`): all cells including underflow/overflow in ROOT's global-bin order (`ix + (nx + 2) * (iy + (ny + 2) * iz)`), `fSumw2`, stored statistics (`fTsumw`, `fTsumw2`, `fTsumwx`, ...), bin error option, axis titles, bin labels, variable edges, and drawing attributes (`histogram_at`, `histogram2d_at`, `histogram3d_at`, `any_histogram_at`).
- **`TProfile`, `TProfile2D`, `TProfile3D`**: bin contents, errors, and effective entries matching ROOT in every error mode (`profile_at`, `profile2d_at`, `profile3d_at`).
- **`TEfficiency` (1D–3D)**: passed/total histograms, statistic option, confidence level, global and per-bin Beta priors, weight, flags, and `Efficiency::interval` matching `TEfficiency::GetEfficiency`, `GetEfficiencyErrorLow`, and `GetEfficiencyErrorUp` across all 9 statistic options (`efficiency_at`).
- **`TGraph*` and `TGraph2D*`**: `TGraph`, `TGraphErrors`, `TGraphAsymmErrors` (`graph_at`), and `TGraph2D`, `TGraph2DErrors`, `TGraph2DAsymmErrors` (`graph2d_at`).
- **Metadata, linear algebra, containers, N-D histograms**: `TParameter<T>` (all numeric and `bool` instantiations; `parameter_at`), `TObjString` (`obj_string_at`), `TNamed` (`named_at`), `TVectorT<float/double>` (`vector_at`), `TMatrixT<float/double>` and `TMatrixTSym<float/double>` (`matrix_at`), `TList`/`THashList`/`TObjArray` (`collection_at`), `TMap` (`map_at`), `THnSparse*` (`sparse_histogram_at`), and `THn*` (`nd_histogram_at`).
- **Generic streamer engine**: `members::StreamerTable`, `RootFile::streamer_table`, `read_streamed`, `read_streamed_at`, and `read_object_range` parse any `TStreamerInfo`-described object into bounded `Object`/`Value` trees.

```rust
use hep_root::{classify, LocalFile, ObjectKind, RootFile};

fn main() -> Result<(), hep_root::Error> {
    let file = RootFile::open(LocalFile::open("tests/vectors/analysis_objects.root")?)?;
    for key in hep_root::file::latest_cycles(&file.directory_keys_at("params")?) {
        if classify(&key.class_name) == ObjectKind::Parameter {
            let p = file.parameter(key)?;
            assert!(!p.name.is_empty());
        }
    }
    let prof = file.profile3d_at("profiles3d/mean")?;
    assert_eq!(prof.histogram.x_axis.bins, 2);
    let g2d = file.graph2d_at("graphs2d/asymm")?;
    assert_eq!(g2d.z.len(), g2d.x.len());
    let tracked = file.read_streamed_at("track_bundle")?;
    assert_eq!(tracked.root().class.as_str(), "TrackBundle");
    Ok(())
}
```

`hep-root` is detector-independent and carries no experiment-specific formats or kinematics math; [`cms-edm`](https://crates.io/crates/cms-edm) builds CMS data tiers and EDM objects on top of it. Minimum Rust version: `1.87`.
