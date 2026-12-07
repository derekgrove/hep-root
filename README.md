# hep-root

[![GitHub CI + ROOT Oracle](https://github.com/derekgrove/hep-root/actions/workflows/ci.yml/badge.svg)](https://github.com/derekgrove/hep-root/actions/workflows/ci.yml)
[![CERN GitLab CI](https://gitlab.cern.ch/dgrove/hep-root/badges/main/pipeline.svg)](https://gitlab.cern.ch/dgrove/hep-root/-/pipelines)
[![crates.io](https://img.shields.io/crates/v/hep-root.svg)](https://crates.io/crates/hep-root)
[![docs.rs](https://docs.rs/hep-root/badge.svg)](https://docs.rs/hep-root)
[![PyPI](https://img.shields.io/pypi/v/hep-root.svg)](https://pypi.org/project/hep-root/)

ROOT files in pure Rust (`#![forbid(unsafe_code)]`, zero C/C++ build dependencies): no ROOT installation, no C++.
Available as a Rust crate (`cargo add hep-root`), an optional zero-ROOT CLI (`cargo install hep-root --features cli`), and a Python package (`pip install hep-root`, [Python README](python/README.md)).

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

*Every claim above is checked automatically on every commit against official CERN ROOT 6.38 (`hadd`, `TFile::Map`, PyROOT, `RDataFrame`, `RNTupleReader`) and `uproot` 5.7 via [`./tests/vectors/verify_all.sh`](tests/vectors/verify_all.sh) ([GitHub CI](https://github.com/derekgrove/hep-root/actions/workflows/ci.yml) · [CERN GitLab CI](https://gitlab.cern.ch/dgrove/hep-root/-/pipelines) · [details](#verification-and-reproducibility)).*

## Overview

hep-root opens 32-bit and 64-bit `TFile`s and reads:

- **trees** (ROOT 5.22 to 6.38, also inside directories): flat and fixed-size numeric branches, counted jagged arrays,
  split members, `Float16_t` and range/bit-quantized `Double32_t`, unsplit `std::vector<T>`, nested numeric vectors
  (`std::vector<std::vector<T>>` and deeper), full strings (`std::string`, `TString`, `TLeafC`,
  `std::vector<std::string>`, `std::vector<TString>`), and unsplit object / `std::vector<Object>` branches as pure
  data records;
- **RNTuples** (Format 1.0, including multi-key chunked blobs and `Structure::Streamer` fields; [below](#rntuples));
- **histograms, profiles, efficiencies, graphs, analysis objects, and generic streamed objects** saved anywhere in
  the file's directories ([below](#histograms-analysis-objects-and-streamer-engine));
- **RooFit & RooStats** fit results, variable sets, workspaces (`Workspace::diff`), `RooDataHist`, `RooDataSet`,
  `RooHistPdf`, `RooFormulaVar`, `ModelConfig`, `HypoTestResult`, and `HypoTestInverterResult`
  ([below](#roofit-roostats-and-workspaces));
- **multi-file datasets & parallel decompression** across ordered files via `TreeChain` and `RNTupleChain`, with
  pure-Rust multi-threaded basket/page decompression (`RootFile::set_decompression_threads`) and single-pass
  multi-branch/multi-field reads (`read_branches`, `read_fields`) ([below](#multi-file-datasets-and-parallel-decompression)).

It writes 32-bit and 64-bit (>2 GiB) ROOT files, updates existing files safely in place (`UPDATE` mode), merges
multiple `.root` files cleanly without ROOT (`merge_files` / `merge_sources`, with fast raw compressed-basket
copying), streams `TTree`s and `TreeChain`s directly to Format 1.0 `ROOT::RNTuple`s (`tree_to_rntuple` /
`chain_to_rntuple`), and writes multi-basket `TTree`s, Format 1.0 `ROOT::RNTuple`s, histograms, profiles (`1D`–`3D`),
graphs, `TEfficiency`, `TParameter<T>`, `TObjString`, and `TNamed` with pure-Rust uncompressed, zlib, LZ4, or zstd
compression that ROOT (6.34 and 6.38), `uproot`, `hadd`, and CMS Combine read
([merging and converting](#merging-and-converting-files), [writing](#writing-and-updating-files),
[verification](#verification-and-reproducibility)).

Compressed records are read in every codec ROOT writes (zlib, LZ4, zstd, LZMA), and so is the last basket of a
branch when ROOT kept it, uncompressed, inside the tree record instead of the file. An LZMA stream is decoded with a
dictionary of at most 64 MiB, the most ROOT asks for; one that declares more is refused. A whole run of entries of a
branch comes back in one call, with its baskets fetched in as few coalesced reads as possible, and `Values` exposes
typed unpackers (`to_f32_vec`, `to_f64_vec`, `to_i32_vec`, `jagged_f32`, `iter_entries`, ...) so callers do not
duplicate little-endian byte unpacking.

```rust,no_run
use hep_root::{LocalFile, RootFile};

fn main() -> Result<(), hep_root::Error> {
    let file = RootFile::open(LocalFile::open("nano.root")?)?;
    let events = file.tree("Events")?;
    let pt = events.branch("Muon_pt").expect("a NanoAOD file has Muon_pt");
    // Every entry's values as little-endian bytes, with typed helpers and jagged iterators.
    let values = file.read_range(pt, 0, events.entries)?;
    let pts = values.to_f32_vec()?;
    println!("{} muons in {} events", pts.len(), events.entries);
    for (event, muons) in values.jagged_f32()?.into_iter().enumerate().take(3) {
        println!("event {event}: {muons:?}");
    }
    Ok(())
}
```

Nested numeric vectors, string branches (including `TLeafC`, `std::vector<std::string>`, and `std::vector<TString>`),
and unsplit object branches read over ranges likewise:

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

Files can also be read from anywhere that serves byte ranges (an HTTPS door, an XRootD client): implement
`ByteSource` for it, and `RootFile::stats` says how many reads and bytes a job cost. `source::joined` joins byte
ranges across short gaps as the reader does, for a source that fetches ahead.

It knows nothing of any experiment and carries no runtime physics or kinematics math;
[`cms-edm`](https://crates.io/crates/cms-edm) adds CMS's data tiers and EDM objects on top of it. Minimum Rust
version: 1.87.

## Histograms, analysis objects, and streamer engine

Besides trees, hep-root reads the objects an analysis usually saves next to them, at any depth in the file:

- `TH1`, `TH2`, and `TH3` of every content kind (`C`, `S`, `I`, `L`, `F`, `D`): every cell with underflow and overflow
  in ROOT's global-bin order (`ix + (nx + 2) * (iy + (ny + 2) * iz)`), integer contents widened to `f64`, `fSumw2`,
  the stored statistics (`fTsumw`, `fTsumw2`, `fTsumwx`, ...), the bin error option, and each axis with its title,
  bin labels, variable edges, and drawing attributes (`histogram_at`, `histogram2d_at`, `histogram3d_at`, or
  `any_histogram_at`);
- `TProfile`, `TProfile2D`, and `TProfile3D`, with the bin content, error, and effective entries ROOT gives in each
  error mode (`profile_at`, `profile2d_at`, `profile3d_at`);
- `TEfficiency`: its passed and total histograms, statistic option, confidence level, Beta priors (global and per
  bin), weight, and flags, and per bin the efficiency and its lower and upper errors matching
  `TEfficiency::GetEfficiency`, `GetEfficiencyErrorLow`, and `GetEfficiencyErrorUp` for every statistic option
  (`efficiency_at`, `Efficiency::interval`);
- `TGraph`, `TGraphErrors`, `TGraphAsymmErrors` (`graph_at`), and `TGraph2D`, `TGraph2DErrors`,
  `TGraph2DAsymmErrors` (`graph2d_at`);
- metadata, linear algebra, containers, and N-dimensional histograms: `TParameter<T>` (all numeric and `bool`
  instantiations; `parameter_at`), `TObjString` (`obj_string_at`), `TNamed` (`named_at`), `TVectorT<float/double>`
  (`vector_at`), `TMatrixT<float/double>` and `TMatrixTSym<float/double>` (`matrix_at`), `TList`/`THashList`/
  `TObjArray` (`collection_at`), `TMap` (`map_at`), `THnSparse*` (`sparse_histogram_at`), and `THn*`
  (`nd_histogram_at`);
- **generic streamer engine** (`members::StreamerTable`, `RootFile::streamer_table`, `read_streamed`,
  `read_streamed_at`, and `read_object_range` for unsplit `TTree` object and `std::vector<Object>` branches): parses
  any `TStreamerInfo`-described object into bounded structured `Object`/`Value` trees using a cached per-file
  `StreamerTable`.

`classify` tells an explorer what a key holds from its class name alone. The histogram/profile/graph layouts read
are those ROOT 5.22 to 6.38 write (plus Geant4's `tools::wroot`); any other class version is refused with
`Error::Unsupported` naming it, and so is a histogram whose fills are still in its buffer (`fBuffer[0]` positive).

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

`examples/objects_json.rs` prints every supported histogram, profile, efficiency, graph, parameter, `TObjString`, and
`TNamed` of a file as one JSON line, and `tests/vectors/compare_with_uproot.py` checks those lines against uproot.

## RNTuples

`rntuple_at` opens a Format 1.0 RNTuple (`ROOT::RNTuple`, ROOT 6.34+): its name, description, entries, clusters,
embedded streamer infos, and field tree. `read_field` reads any field (or subfield by dotted name) over an entry
range, fetching only needed pages in one coalesced read per level of nesting. Values return as `FieldData`: numbers
as `Values`, strings, collections, records, optionals, fixed-size arrays, variants, and `FieldData::Streamed` for
`Structure::Streamer` fields (decoded through `members::StreamerTable`). Every checksum is verified, every column
encoding is decoded (split, zigzag, delta, half-precision, truncated and quantized reals, bits), multi-key chunked
blobs exceeding `max_key_size` are reassembled transparently, and schema extensions, projected fields, and multiple
column representations read as ROOT reads them.

```rust
use hep_root::{FieldData, LocalFile, RootFile};

fn main() -> Result<(), hep_root::Error> {
    let file = RootFile::open(LocalFile::open("tests/vectors/rntuple_projected.root")?)?;
    let ntuple = file.rntuple_at("projected")?;
    let jet_pt = file.read_field(&ntuple, "jet_pt", 0, ntuple.entries)?.into_values().expect("numbers");
    assert_eq!(jet_pt.counts.as_deref(), Some(&[0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3][..]));
    let FieldData::Collection { offsets, items } = file.read_field(&ntuple, "jets", 4, 8)? else { unreachable!() };
    assert_eq!(offsets, [0, 0, 1, 3, 6]);
    assert!(matches!(*items, FieldData::Record { len: 6, .. }));
    Ok(())
}
```

Pure-Rust Format 1.0 **writing** is provided by `rntuple::RNTupleFileWriter` (standalone files) and
`FileWriter::create_rntuple` / `FileUpdater::create_rntuple` (alongside `TTree`s and histograms in the same
`TFile`), supporting scalars, strings, `std::vector` / `ROOT::RVec` (including nested collections), records/structs,
`std::pair`/`std::tuple`, fixed arrays, optionals, multi-cluster and multi-cluster-group streaming writes, standard
column encodings (plain, split, zigzag, delta, index32/64), XXH3-64 checksums, and `None`/`Zlib`/`Lz4`/`Zstd`
compression.

Refused with `Error::Unsupported`, naming what: the pre-release format (`ROOT::Experimental::RNTuple`), a format
epoch above 1, unknown feature flags, sharded clusters, and non-file-range locators (DAOS).
`examples/rntuple_json.rs` prints every RNTuple of a file as JSON lines, and `tests/vectors/compare_rntuple.py`
compares them with uproot and ROOT's `RNTupleReader`.

## Multi-file datasets and parallel decompression

`TreeChain<S>` and `RNTupleChain<S>` iterate or read contiguous global entry ranges across an ordered sequence of
files over any `ByteSource`, coalescing reads per file and aggregating `ReadStats` across all opened files. Bulk
`TTree` (`read_range`, `read_branches`) and `RNTuple` (`read_field`, `read_fields`) reads automatically decompress
multi-basket/multi-page batches in parallel across pure-Rust `std::thread::scope` workers with deterministic ordering
and bounded memory (configurable via `set_decompression_threads(n)`: `0` = auto, `1` = single-threaded, `N > 1` = up
to `N` threads):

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

## RooFit, RooStats, and workspaces

hep-root extracts what CMS Combine, RooFit, and RooStats save, without PyROOT or CMSSW and without evaluating
anything:

- **`RooFitResult`** (`fit_result_at`; the `fit_s` and `fit_b` of a `FitDiagnostics` file): status, covariance
  quality, minimum NLL, EDM, invalid NLL evaluations, status history, constant/initial/final parameters, correlation
  and covariance matrices, and global correlations;
- **`RooArgSet` / `RooArgList`** (`variables_at`; `nuisances_prefit`, `norm_fit_s`, ...): each `RooRealVar`'s name,
  title, value, symmetric/asymmetric errors, range, and constant flag;
- **`RooDataHist`** (`data_hist_at`, or `workspace.data_hist("data_obs")`): continuous uniform/variable axes and
  category axes, per-bin weights/contents, `sumw2`, errors (`bin_errors`), bin volumes, and Kahan `sum_entries`;
- **`RooDataSet`** (`data_set_at`, or `workspace.data_set(name)`): typed column arrays (real `f64` and category `i32`
  with state labels) and event weights/errors from both `RooVectorDataStore` and `RooTreeDataStore` (external tree
  keys and inline embedded baskets);
- **`RooHistPdf` & `RooFormulaVar`** (`hist_pdf_at`, `formula_var_at`, or on `Workspace`): underlying `RooDataHist`
  histograms + interpolation/normalization flags, and formula expression strings + dependent/server lists;
- **`RooStats`** (`model_config_at`, `hypo_test_result_at`, `hypo_test_inverter_result_at`, or on `Workspace`):
  `ModelConfig` (PDF, POI, nuisances, observables, global observables, snapshot), `HypoTestResult` (`CLs`, `CLb`,
  `CLs+b`, p-values, sampling distributions), and `HypoTestInverterResult` (observed limits, expected median & ±1σ/±2σ
  bands, scan points);
- **`RooWorkspace` & `Workspace::diff`** (`workspace_at`, `ws_a.diff(&ws_b)`): full node, variable, category,
  dataset, snapshot, named set, formula, `RooHistPdf`, and `RooStats` inventory plus structured diffs between
  workspaces.

```rust
use hep_root::{LocalFile, RootFile};

fn main() -> Result<(), hep_root::Error> {
    let file = RootFile::open(LocalFile::open("tests/vectors/roofit_v06.root")?)?;
    let ws = file.workspace_at("w")?;
    let ws_alt = file.workspace_at("w_alt")?;
    let data_obs = ws.data_hist("data_obs").expect("binned data_obs template");
    assert!(!data_obs.weights.is_empty());
    assert!(!ws.diff(&ws_alt).is_empty());
    let inv = file.hypo_test_inverter_result_at("standalone_htir_asym")?;
    assert!(inv.upper_limit.is_finite());
    Ok(())
}
```

Each object is read member by member from the file's cached streamer infos (`streamer_table`) with strict byte-count
and memory-budget checks (~64 bytes per input byte plus 1 MiB, including back-reference DAG extraction budgets).
`fit_result`, `variables`, `workspace`, and standalone RooFit/RooStats parsers run on a dedicated thread with a
161 MiB reserved stack to handle deep cyclic Combine workspaces (3,247+ levels). `examples/roofit_json.rs` and
`tests/vectors/compare_roofit_with_root.py` verify every value against PyROOT 6.38.

## Merging and converting files

- **Pure-Rust `hadd`-style file merger** (`merge_files`, `merge_sources`, `MergeOptions`): merges multiple `.root`
  files while preserving nested directories and auto-upgrading to 64-bit `TFile` past 2 GiB. Sums compatible
  `TH1`–`TH3` (validating axes/edges/labels and promoting `fSumw2`), `TProfile`–`TProfile3D`, and `TEfficiency`
  (1D–3D); concatenates `TGraph*`; appends `TTree`s using **fast raw compressed-basket copying** (no
  decompress/recompress) when schemas and compression match with automatic bounded-batch decode/re-encode fallback;
  appends Format 1.0 `ROOT::RNTuple`s across clusters with schema validation; and resolves metadata keys
  (`TParameter<T>`, `TObjString`, `TNamed`) via `MetadataConflictPolicy::KeepFirst` or `ErrorOnMismatch`.
- **Streaming `TTree` → Format 1.0 `ROOT::RNTuple` converter** (`tree_to_rntuple`, `tree_to_rntuple_file`,
  `chain_to_rntuple`, `chain_to_rntuple_file`, `ConvertOptions`): streams scalars (including `Float16_t` and
  `Double32_t`), fixed arrays, counted jagged arrays, `std::vector<T>`, nested numeric vectors, strings, and
  `std::vector<std::string>` in bounded batches directly into Format 1.0 `ROOT::RNTuple`s with configurable codec
  (`None`/`Zlib`/`Lz4`/`Zstd`), cluster size, and `StdVector`/`RVec` container choice.

```rust,no_run
use hep_root::write::Compression;
use hep_root::{merge_files, tree_to_rntuple_file, ConvertOptions, MergeOptions, MetadataConflictPolicy};

fn main() -> Result<(), hep_root::Error> {
    let mopts = MergeOptions::default()
        .with_compression(Compression::Zstd(3))
        .with_metadata_conflict(MetadataConflictPolicy::KeepFirst);
    let mrep = merge_files(&["part1.root", "part2.root"], "merged.root", &mopts)?;
    println!("merged {} trees ({} fast-copied)", mrep.trees_merged, mrep.trees_fast_copied);

    let copts = ConvertOptions::default()
        .with_compression(Compression::Zstd(3))
        .with_cluster_entries(65_536);
    let crep = tree_to_rntuple_file("events.root", "Events", "events_rntuple.root", None, &copts)?;
    println!("converted {} entries ({} fields)", crep.entries, crep.fields_converted.len());
    Ok(())
}
```

## Instant zero-ROOT CLI (`hep-root`)

Build or install the optional pure-Rust CLI (`--features cli`, zero extra dependencies for library or CLI users) or
use the matching Python console script installed by `pip install hep-root`:

```sh
cargo install hep-root --features cli

hep-root ls events.root
hep-root fit fitDiagnostics.root fit_s
hep-root eff trigger_eff.root eff/e1
hep-root diff workspace_a.root workspace_b.root
hep-root merge merged.root part1.root part2.root --compression zstd
hep-root to-rntuple events.root:Events events_rntuple.root:Events --compression zstd
```

## Writing and updating files

`hep_root::write` writes and updates ROOT files in pure Rust with `Compression::None`, `Zlib(1..=9)`, `Lz4(1..=9)`,
or `Zstd(1..=22)`:

- **In-memory builder (`Directory`)**: build directories, histograms (`TH1C`–`TH3D`), profiles (`TProfile`,
  `TProfile2D`, `TProfile3D`), graphs (`TGraph`, `TGraphErrors`, `TGraphAsymmErrors`), `TEfficiency`, `TParameter<T>`,
  `TObjString`, `TNamed`, and `TTree`s and emit via `Directory::write_file` or `Directory::to_bytes` (preserving
  byte-for-byte parity with ROOT 6.38 in `tests/write.rs`).
- **Streaming `Write + Seek` & 64-bit large files (`FileWriter<W>`, `TreeWriter`, `RNTupleStream`)**: stream objects,
  multi-basket `TTree`s (automatic basket flushing by `Options::basket_size`), and Format 1.0 `ROOT::RNTuple`s
  directly to disk or any `Write + Seek` target without buffering the full file in memory, automatically upgrading
  to ROOT's 64-bit `TFile`/`TKey`/`TDirectory`/`TFree` layout past 2 GiB (`Options::large_file_threshold`).
- **Rich `TTree` columns**: scalar numeric/boolean columns, fixed-size arrays (`x[N]/T`), NanoAOD-style counted
  jagged arrays (`Jet_pt[nJet]/F`), unsplit `std::vector<T>` (all 11 numeric/boolean kinds), `std::string`,
  `TString`, and `std::vector<std::string>`.
- **Safe `UPDATE` mode (`FileUpdater<W>`)**: validates an existing 32-bit or 64-bit `.root` file before modifying
  any byte, leaves untouched object records verbatim, appends new directories/keys/cycles/`TTree`s/`RNTuple`s,
  records replaced metadata slots in `TFree`, and merges missing `TStreamerInfo`s cleanly.

```rust,no_run
use hep_root::columns::Kind;
use hep_root::rntuple::{EntryValue, FieldSpec, RNTupleSchema, RNTupleWriteOptions};
use hep_root::write::{
    Axis, BranchKind, BranchSpec, Column, Compression, FileUpdater, FileWriter, Histogram, HistogramClass, Options,
    Parameter,
};

fn main() -> Result<(), hep_root::write::WriteError> {
    let mut opts = Options::default();
    opts.compression = Compression::Lz4(1);

    let mut fw = FileWriter::create("analysis.root", &opts)?;
    let mut tw = fw.create_tree(
        "",
        "Events",
        "multi-basket events",
        vec![
            BranchSpec::new("nJet", BranchKind::Scalar(Kind::I32)),
            BranchSpec::new("Jet_pt", BranchKind::CountedArray { kind: Kind::F32, counter: "nJet".into() }),
            BranchSpec::new("label", BranchKind::StdString),
        ],
    )?;
    tw.fill_batch(&[
        Column::I32(vec![2, 0]),
        Column::counted_f32("nJet", vec![vec![55.0, 32.5], vec![]]),
        Column::StdString(vec!["sig".into(), "bkg".into()]),
    ])?;
    tw.finish()?;

    let schema = RNTupleSchema::new().field("pt", FieldSpec::vector(FieldSpec::F32));
    let mut nt = fw.create_rntuple("", "nt", schema, RNTupleWriteOptions::default())?;
    nt.fill(&[EntryValue::from(vec![55.0f32, 32.5])])?;
    nt.finish()?;
    fw.finish()?;

    // Safely append a new directory and objects in UPDATE mode.
    let mut upd = FileUpdater::open("analysis.root", &opts)?;
    upd.mkdir("meta")?;
    upd.add_parameter("meta", &Parameter::f64("lumi", 138.25))?;
    let h = Histogram::new(HistogramClass::TH1D, "yield", "yield", Axis::Fixed { bins: 2, min: 0.0, max: 2.0 });
    upd.add_histogram("meta", &h.with_values(&[10.0, 20.0]))?;
    upd.finish()?;
    Ok(())
}
```

## Python bindings

Python `abi3` wheels (`pip install hep-root`) live in [`python/`](python/README.md), built with PyO3 and maturin
without adding any dependencies to the Rust crate. They are intended to **complement, not replace**, `uproot` and
`awkward` — targeting pure-Rust `hadd`-style merging, deeper RooFit/RooStats reading without ROOT, `TEfficiency`,
Format 1.0 `ROOT::RNTuple` writing & `TTree`→`RNTuple`/Parquet conversion, safe `UPDATE` mode, remote/in-memory
`open(...)` (`bytes`/`memoryview`/file-like/`fsspec`/HTTPS), multi-threaded GIL-free bulk reads into NumPy, PyArrow,
Awkward Array, and Polars, and the `hep-root` CLI.

## Verification and reproducibility

Every test vector, fixture-generator ROOT macro, ROOT-dumped ground-truth file, hostile-input test, cross-tool oracle
script, benchmark script, and fuzz target is checked into this repository so any claim can be reproduced directly:

- **Pure-Rust test suite (no ROOT or Python required)** — runs all unit, integration, CLI, byte-for-byte
  `write_reference.root` parity, memory-bounded hostile-input (`file_hostile`, `roofit_hostile`, `decompress_memory`,
  `v05_hostile`, `v06_hostile`), sparse >2 GiB 64-bit, and README doc tests:

  ```sh
  cargo test --all-targets --features cli --locked
  cargo test --doc --locked
  ```

- **Live cross-tool oracle suite against your own ROOT and/or `uproot` installation** — builds the release examples
  and CLI, runs `write_vectors` + `v06_vectors`, cross-checks all writers, `hep_root::merge_files` vs real `hadd`,
  `tree_to_rntuple` vs `RNTupleReader`/`RDataFrame`, deeper RooFit/RooStats vs PyROOT 6.38, and Format 1.0 RNTuples
  with `TFile::Map`, `TTree::Scan`/`Draw`, PyROOT/`RDataFrame`, `ROOT::RNTupleReader`, and `uproot`, plus Python wheel
  and CLI smoke checks, printing a final summary table:

  ```sh
  ./tests/vectors/verify_all.sh
  ```

  Both **GitHub Actions** ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)) and **CERN GitLab CI**
  ([`.gitlab-ci.yml`](.gitlab-ci.yml)) run the pure-Rust suite, `clippy -D warnings`, Rust `1.87` MSRV, Python
  3.11–3.14 wheel tests, and `verify_all.sh --require-oracles` inside an official CERN ROOT 6.38 container
  (`rootproject/root:6.38.00-ubuntu25.10`) with `uproot` on every push and PR.

- **Reproducible throughput benchmark against `uproot`** (verifies bit-exact equality before timing single- and
  multi-threaded `hep-root` vs `uproot`):

  ```sh
  python3 tests/vectors/bench_vs_uproot.py
  ```

- **Test `hep-root` against your own `.root` files**:

  ```sh
  python3 tests/vectors/compare_with_uproot.py /path/to/your_histograms.root
  cargo build --release --example rntuple_json
  python3 tests/vectors/compare_rntuple.py target/release/examples/rntuple_json --root "$(which root)" /path/to/your_rntuple.root
  cargo build --release --example roofit_json
  python3 tests/vectors/compare_roofit_with_root.py target/release/examples/roofit_json /path/to/your_workspace.root
  ```

- **Fuzzing (`cargo-fuzz`, nightly Rust)** — 13 fuzz targets under `fuzz/fuzz_targets/` (`file_tree`, `analysis`,
  `update`, `rntuple`, `roofit`, `roofit_deep`, `merge`, `convert`, `histogram`, `profile`, `efficiency`, `graph`,
  `decompress`):

  ```sh
  cargo +nightly fuzz run merge -- -max_total_time=60 -rss_limit_mb=1024
  ```

See [`tests/vectors/README.md`](tests/vectors/README.md) for the provenance of every fixture and how to regenerate
them with ROOT.

Source: <https://gitlab.cern.ch/dgrove/hep-root> (mirror: <https://github.com/derekgrove/hep-root>). Licensed under the MIT license.
