# Writing, Updating, Merging (`hadd`-Style), and CLI

## Writing and Updating Files (`hep_root::write`)

`hep_root::write` writes 32-bit and 64-bit (>2 GiB) ROOT files in pure Rust with `Compression::None`, `Zlib(1..=9)`, `Lz4(1..=9)`, or `Zstd(1..=22)`:

- **In-memory builder (`Directory`)**: nested directories, histograms (`TH1C`–`TH3D` with axis titles and bin labels), profiles (`TProfile`, `TProfile2D`, `TProfile3D`), graphs (`TGraph`, `TGraphErrors`, `TGraphAsymmErrors`), `TEfficiency`, `TParameter<T>`, `TObjString`, `TNamed`, and `TTree`s via `Directory::write_file` or `Directory::to_bytes` (preserving byte-for-byte parity with ROOT 6.38 in `tests/write.rs`).
- **Streaming `Write + Seek` & auto 64-bit upgrade (`FileWriter<W>`, `TreeWriter`, `RNTupleStream`)**: stream objects, multi-basket `TTree`s (flushed automatically at `Options::basket_size`), and Format 1.0 `ROOT::RNTuple`s without buffering the full file in RAM, automatically upgrading to ROOT's 64-bit `TFile`/`TKey`/`TDirectory`/`TFree` layout past `Options::large_file_threshold` (default 2 GiB).
- **Rich `TTree` columns**: all 11 scalar numeric/boolean kinds, fixed arrays (`x[N]/T`), counted jagged arrays (`Jet_pt[nJet]/F`), unsplit `std::vector<T>`, `std::string`, `TString`, and `std::vector<std::string>`.
- **Safe `UPDATE` mode (`FileUpdater<W>`)**: validates an existing 32-bit or 64-bit `.root` file before modifying any byte, leaves untouched object records verbatim, appends new directories/keys/cycles/`TTree`s/`RNTuple`s, records replaced metadata slots in `TFree`, and merges missing `TStreamerInfo` records cleanly.

```rust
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

## Pure-Rust `hadd`-Style File Merger (`hep_root::merge`)

`merge_files` and `merge_sources` merge multiple `.root` files cleanly without ROOT, preserving nested directories and auto-upgrading to 64-bit `TFile` past 2 GiB:

- **Histograms (`TH1`–`TH3`, all kinds)**: validates matching class, axes, edges, and bin labels; sums contents, entries, and stored statistics; promotes `fSumw2` matching ROOT `TH1::Add`.
- **Profiles (`TProfile`, `TProfile2D`, `TProfile3D`)**: validates matching axes/labels/error modes/ranges; sums `sum_wy`, `sum_wy2`, `bin_entries`, `bin_sumw2`, entries, and statistics.
- **Efficiencies (`TEfficiency` 1D–3D)**: validates compatible statistic options, confidence levels, Beta priors, weights, and flags; sums `passed` and `total` histograms.
- **Graphs (`TGraph*`)**: concatenates points across compatible graph classes.
- **Trees (`TTree`/`TNtuple*`)**: uses **fast raw compressed-basket copying** (no decompress/recompress) when branch schemas and compression codecs match (respecting ROOT's key-length offset rules for variable-size baskets), with automatic bounded-batch decode/re-encode fallback when layouts or codecs differ.
- **Format 1.0 `ROOT::RNTuple`**: validates identical schemas across files and appends clusters cleanly.
- **Metadata keys (`TParameter<T>`, `TObjString`, `TNamed`)**: resolved via `MetadataConflictPolicy::KeepFirst` (default) or `MetadataConflictPolicy::ErrorOnMismatch`.

```rust
use hep_root::write::Compression;
use hep_root::{merge_files, MergeOptions, MetadataConflictPolicy};

fn main() -> Result<(), hep_root::Error> {
    let opts = MergeOptions::default()
        .with_compression(Compression::Zstd(3))
        .with_metadata_conflict(MetadataConflictPolicy::KeepFirst);
    let report = merge_files(&["part1.root", "part2.root"], "merged.root", &opts)?;
    println!("merged {} trees ({} fast-copied)", report.trees_merged, report.trees_fast_copied);
    Ok(())
}
```

## Zero-ROOT CLI (`hep-root`)

Available both as an optional zero-dependency Rust binary (`cargo install hep-root --features cli`) and as a Python console entry point installed automatically with `pip install hep-root`:

| Command | Purpose |
| :--- | :--- |
| `hep-root ls <file.root>` | List keys, classes, cycles, compressed/uncompressed sizes, and tree/RNTuple entry counts |
| `hep-root fit <fitDiagnostics.root> [key]` | Summarize `RooFitResult` status, `covQual`, `minNll`, POI values/errors, top nuisance pulls, and correlations |
| `hep-root eff <file.root> [key]` | Print `TEfficiency` table with exact ROOT confidence intervals |
| `hep-root diff <a.root> <b.root>` | Diff directory keys, histograms, profiles, efficiencies, metadata, and `RooWorkspace`s |
| `hep-root merge <out.root> <in1.root> <in2.root> ...` | Pure-Rust `hadd`-style merge (`--compression`, `--on-conflict`, `--no-fast-copy`) |
| `hep-root to-rntuple <in.root>:<tree> <out.root>[:<name>]` | Stream `TTree` / multi-file chain into Format 1.0 `ROOT::RNTuple` |
