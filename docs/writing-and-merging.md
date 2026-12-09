# Writing, Updating, Merging, and CLI Reference

## Writing and updating files (`hep_root::write`)

`hep_root::write` produces 32-bit and 64-bit (>2 GiB) ROOT files in pure Rust using `Compression::None`, `Zlib(1..=9)`, `Lz4(1..=9)`, or `Zstd(1..=22)`.

- **In-memory builder (`Directory`)**: constructs nested directories, `TH1C`–`TH3D` (with axis titles and bin labels), `TProfile`/`TProfile2D`/`TProfile3D`, `TGraph`/`TGraphErrors`/`TGraphAsymmErrors`, `TEfficiency`, `TParameter<T>`, `TObjString`, `TNamed`, and `TTree`s via `Directory::write_file` or `Directory::to_bytes`. Uncompressed records are checked byte for byte against ROOT 6.38 in `tests/write.rs`.
- **Streaming `Write + Seek` (`FileWriter<W>`, `TreeWriter`, `RNTupleStream`)**: writes objects, multi-basket `TTree`s (flushing baskets at `Options::basket_size`), and Format 1.0 `ROOT::RNTuple`s without holding the full output file in memory, switching automatically to ROOT's 64-bit `TFile`/`TKey`/`TDirectory`/`TFree` layout past `Options::large_file_threshold` (default 2 GiB).
- **Writable `TTree` column types**: all 11 scalar numeric and boolean kinds, fixed-size arrays (`x[N]/T`), counted jagged arrays (`Jet_pt[nJet]/F`), unsplit 1D `std::vector<T>`, `std::string`, `TString`, and `std::vector<std::string>`. Nested vectors, packed floats, and split structs are not written.
- **Append-only `UPDATE` mode (`FileUpdater<W>`)**: validates an existing 32-bit or 64-bit `.root` file before modifying any byte, preserves untouched object records verbatim, appends new directories, keys, cycles, `TTree`s, and `RNTuple`s at `fEND`, marks replaced key-list/metadata regions in `TFree`, and merges any missing `TStreamerInfo` records. `FileUpdater` does not delete keys or append entries to an existing `TTree`/`RNTuple`.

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
        "events",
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

    // Append a directory and objects in UPDATE mode.
    let mut upd = FileUpdater::open("analysis.root", &opts)?;
    upd.mkdir("meta")?;
    upd.add_parameter("meta", &Parameter::f64("lumi", 138.25))?;
    let h = Histogram::new(HistogramClass::TH1D, "yield", "yield", Axis::Fixed { bins: 2, min: 0.0, max: 2.0 });
    upd.add_histogram("meta", &h.with_values(&[10.0, 20.0]))?;
    upd.finish()?;
    Ok(())
}
```

## `hadd`-style file merging (`hep_root::merge`)

`merge_files` and `merge_sources` merge multiple `.root` inputs into one output file, preserving nested directory trees, replacing existing outputs atomically (refusing if `output` matches any local input), streaming histograms/profiles/efficiencies/graphs as a running fold with a bounded open-FD pool (handling hundreds of local files without hitting OS `ulimit -n`), and upgrading to 64-bit `TFile` layout past `large_file_threshold` (validated `<= 2_000_000_000`):

- **Histograms (`TH1`–`TH3`, all kinds)**: verifies matching dimension, axes, edges, and bin labels; supports merging compatible mixed float/double histograms (`TH1F`+`TH1D`, `TH2F`+`TH2D`, `TH3F`+`TH3D`) into the first input's class like `hadd`; sums bin contents, entries, and stored statistics (preserving exact signed-MC statistics when `tsumw == 0` and `tsumw2 > 0`); promotes missing `fSumw2` to match ROOT `TH1::Add`.
- **Profiles (`TProfile`, `TProfile2D`, `TProfile3D`)**: verifies matching axes, labels, error modes, and ranges; sums `sum_wy`, `sum_wy2`, `bin_entries`, `bin_sumw2`, entries, and statistics.
- **Efficiencies (`TEfficiency` 1D–3D)**: verifies matching statistic option, confidence level, Beta priors, weight, and flags; sums passed and total histograms.
- **Graphs (`TGraph`, `TGraphErrors`, `TGraphAsymmErrors`)**: concatenates points across matching graph classes.
- **Trees (`TTree`, `TNtuple`, `TNtupleD`)**: matches branches across inputs by full path (independent of branch order), supports all 8 integer counted-array counter kinds (`I8`–`U64`) and `TLeafG`, preserves input `fBasketSize`, and refuses trees containing unreadable branch classes (`Tree::unread_branches`).
  - **Fast raw-basket copying & schema-agnostic structural merge**: under default `TargetCompression::Inherit` (matching `hadd -fk`), inherits the first input's compression codec (falling back to `Zstd(3)` for LZMA/unknown codecs for re-encoded objects) and copies validated `ZL`, `L4`, `ZS`, `XZ` (LZMA), and uncompressed `TBasket` payloads verbatim without decompressing or recompressing. The schema-agnostic fast-copy path patches input 0's decompressed `TTree`/`TNtuple`/`TNtupleD` record structurally — rebasing all `TBufferFile` class tags and object back-references (`TLeaf::fLeafCount`, `TTree::fLeaves`, `TBranchElement::fBranchCount`/`fBranchCount2`, `fAliases`, `fUserInfo`), materializing any embedded `fBaskets` onto disk, splicing cluster range arrays (`fClusterRangeEnd`/`fClusterSize`), updating `TLeaf::fMaximum` and `TBranchElement::fMaximum`, preserving `fWeight`, class name, drawing attributes, aliases, and `fUserInfo`, and merging input `TStreamerInfo` records — enabling fast merges of split structs, `TClonesArray`, nested STL vectors, and CMS NanoAOD `MetaData`/`ParameterSets`/`Runs`/`LuminosityBlocks` trees.
  - **Streaming re-encode fallback**: under `TargetCompression::Fixed(c)` (`MergeOptions::with_compression` / `--compression`) when codecs differ, or when `--no-fast-copy` is requested, re-encodes supported branches via cluster-aligned `BranchBatches` streaming (`RootFile::iter_branches`) so every input basket is fetched at most once. Supports tree filtering via `skip_trees` (`-T`), `include_trees`, and `exclude_trees`.
- **Format 1.0 `ROOT::RNTuple`**: matches top-level fields by name (independent of field order) and verifies writable schemas across inputs.
  - **Sealed-page zero-recompress merge**: when inputs share matching top-level field order, physical column types/encodings, single representations, and `cluster_entries == 0` under `TargetCompression::Inherit` (or a matching `TargetCompression::Fixed` codec family), copies raw compressed page payloads directly into the output file cluster-by-cluster (verifying every page's XXH3-64 checksum and compression block header) without decompressing or re-encoding.
  - **Decode + re-encode fallback**: automatically falls back to coalesced multi-field reads (`read_fields`) and re-encoding when top-level fields are reordered, explicit target compression differs, deferred/multi-representation columns are present, or custom `cluster_entries` re-chunking is requested.
- **Parameters (`TParameter<T>`)**: merged with `hadd`-compatible `TParameter::EStatusBits` semantics — default sum (`+`), `kMultiply` (`*`), `kMax`, `kMin`, `kFirst`, `kLast`, and ROOT's `Bool_t` specialization (`&` for `kMultiply`/`kMin`, `|` for default/`kMax`), with checked integer overflow returning `Error::Unsupported`, preserving mode bits and clearing `kIsConst` whenever input values differ. Type mismatches return `Error::Unsupported`.
- **Metadata (`TObjString`, `TNamed`)**: deduplicated via `MetadataConflictPolicy::KeepFirst` (default) or `MetadataConflictPolicy::ErrorOnMismatch`.
- **Non-mergeable objects, trees, and RNTuples**: non-mergeable classes (for example `TProcessID`, `TList`, `TCanvas`, `THnSparse`, `TGraph2D`, `RooWorkspace`) as well as `TTree`s/`RNTuple`s with unsupported or unread branches/fields return `Error::Unsupported` under `UnsupportedObjectPolicy::Error` (default), or are skipped and recorded in `MergeReport::objects_skipped` under `UnsupportedObjectPolicy::Skip`.

```rust,no_run
use hep_root::write::Compression;
use hep_root::{
    merge_files, MergeOptions, MetadataConflictPolicy, TargetCompression, UnsupportedObjectPolicy,
};

fn main() -> Result<(), hep_root::Error> {
    // Default TargetCompression::Inherit preserves input compression and fast-copies
    // validated baskets (including mixed codecs / LZMA) like `hadd -fk`.
    let opts = MergeOptions::default()
        .with_target_compression(TargetCompression::Inherit)
        .with_metadata_conflict(MetadataConflictPolicy::KeepFirst)
        .with_unsupported_policy(UnsupportedObjectPolicy::Skip);
    let report = merge_files(&["part1.root", "part2.root"], "merged.root", &opts)?;
    println!(
        "merged {} trees ({} fast-copied), skipped {} unsupported keys",
        report.trees_merged,
        report.trees_fast_copied,
        report.objects_skipped.len(),
    );

    // Or force a specific target compression codec (re-encoding mismatched baskets):
    let reenc_opts = MergeOptions::default().with_compression(Compression::Zstd(3));
    let _ = merge_files(&["part1.root", "part2.root"], "reencoded.root", &reenc_opts)?;
    Ok(())
}
```

## Command-line interface (`hep-root`)

Installed as a native Rust binary (`cargo install hep-root --features cli,remote`, or `--features cli` for local-only MSRV `1.87`) or as a Python console script (`pip install hep-root`). Both share the same Rust CLI implementation (`hep_root::cli::run`), subcommands, and flags and accept local paths as well as remote `root://`, `davs://`, `https://`, and `http://` URLs (using your local VOMS proxy automatically) across all subcommands.

| Command | Summary |
| :--- | :--- |
| `hep-root ls <file.root> [--dir PATH] [--all-cycles] [--no-recursive] [--max-depth N]` | List keys, class names, cycles, sizes, and tree/RNTuple entry counts |
| `hep-root fit <fitDiagnostics.root> [key] [--top N]` | Summarize `RooFitResult` status, `covQual`, `minNll`, parameter values/errors, top pulls, and off-diagonal correlations |
| `hep-root eff <file.root> [key] [--all-bins]` | Print `TEfficiency` bin tables with ROOT-compatible confidence intervals |
| `hep-root diff <a.root> <b.root> [--tol EPS] [--exit-code]` | 3-state comparison (same / different / not-compared) of directory keys, `TTree` and `RNTuple` values, histograms, profiles, efficiencies (including Beta bin priors), graphs (including error bars), metadata, `RooWorkspace`s, and raw object bytes fallback; under `--exit-code`, exits `0` when all items match, `1` when differences are found, or `2` on incomplete comparison or error |
| `hep-root merge <out.root> <in1.root> ... [--compression C] [--level N] [--on-conflict P] [--skip-unsupported] [--no-fast-copy] [-T\|--no-trees] [--include-tree T] [--exclude-tree T] [--large-file-threshold B]` | Merge ROOT files (`hadd`-style); without `--compression`, inherits input compression and fast-copies baskets verbatim like `hadd -fk` |
| `hep-root to-rntuple <in.root>:<tree> ... <out.root>[:<name>] [--compression C] [--level N] [--cluster-entries N] [--branches a,b] [--skip-unsupported] [--rvec] [--large-file-threshold B]` | Stream one or more `TTree`s into a Format 1.0 `ROOT::RNTuple` |
| `hep-root proxy [PATH]` | Inspect the local (or specified) RFC 3820 VOMS grid proxy certificate |
