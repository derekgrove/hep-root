# hep-root

ROOT files in pure Rust: no ROOT installation, no C++. hep-root opens a TFile and reads

- trees, also inside directories: branches of numbers, flat or jagged (counted arrays, split members,
  `std::vector`), and scalar `std::string` and `TString` values;
- RNTuples ([below](#rntuples));
- the histograms, profiles, efficiencies and graphs saved anywhere in the file's directories
  ([below](#histograms-profiles-efficiencies-and-graphs));
- RooFit fit results, sets of variables and the contents of workspaces
  ([below](#roofit-fit-results-and-workspaces)).

It writes files of histograms, profiles, graphs and flat trees that ROOT, uproot, `hadd` and CMS Combine read
([below](#writing-files)).

Compressed records are read in every codec ROOT writes (zlib, LZ4, zstd, LZMA), and so is the last basket of a
branch when ROOT kept it, uncompressed, inside the tree record instead of the file. An LZMA stream is decoded with a
dictionary of at most 64 MiB, the most ROOT asks for; one that declares more is refused. Use it to get event columns
out of NanoAOD files or analysis ntuples from Rust, quickly: a whole run of entries of a branch comes back in one
call, with its baskets fetched in as few reads as possible.

```rust,no_run
use hep_root::{LocalFile, RootFile};

fn main() -> Result<(), hep_root::Error> {
    let file = RootFile::open(LocalFile::open("nano.root")?)?;
    let events = file.tree("Events")?;
    let pt = events.branch("Muon_pt").expect("a NanoAOD file has Muon_pt");
    // Every entry's values as little-endian bytes, and how many each entry holds.
    let values = file.read_range(pt, 0, events.entries)?;
    println!("{} muons in {} events", values.counts.map_or(0, |c| c.iter().sum()), events.entries);
    Ok(())
}
```

A histogram is found by its path, as a tree is:

```rust,no_run
use hep_root::{LocalFile, RootFile};

fn main() -> Result<(), hep_root::Error> {
    let file = RootFile::open(LocalFile::open("shapes.root")?)?;
    let h = file.histogram_at("bin1/ttbar")?;
    println!("{} bins: {:?} ± {:?}", h.bins, h.values(), h.errors());
    Ok(())
}
```

Files can also be read from anywhere that serves byte ranges (an HTTPS door, an XRootD client):
implement `ByteSource` for it, and `RootFile::stats` says how many reads and bytes a job cost.
`source::joined` joins byte ranges across short gaps as the reader does, for a source that fetches ahead.

It knows nothing of any experiment; [`cms-edm`](https://crates.io/crates/cms-edm) adds CMS's
data tiers and EDM objects on top of it. Not read in trees: vectors of strings, nested vectors
and vectors of arbitrary objects. Minimum Rust version: 1.87.

## Histograms, profiles, efficiencies and graphs

Besides trees, hep-root reads the objects an analysis usually saves next to them, at any depth in the file:

- `TH1`, `TH2` and `TH3` of every content kind (`C`, `S`, `I`, `L`, `F`, `D`): every cell with underflow and overflow
  in ROOT's global-bin order (`ix + (nx + 2) * (iy + (ny + 2) * iz)`), integer contents widened to `f64`, `fSumw2`,
  the stored statistics (`fTsumw`, `fTsumw2`, `fTsumwx`, ...), the bin error option, and each axis with its title,
  bin labels, variable edges and drawing attributes (`histogram_at`, `histogram2d_at`, `histogram3d_at`, or
  `any_histogram_at` for whichever it is);
- `TProfile` and `TProfile2D`, with the bin content and error ROOT gives in each error mode (`profile_at`,
  `profile2d_at`);
- `TEfficiency`: its passed and total histograms, statistic option, confidence level, Beta priors (global and per
  bin), weight and flags, and per bin the efficiency and its lower and upper errors as `TEfficiency::GetEfficiency`,
  `GetEfficiencyErrorLow` and `GetEfficiencyErrorUp` give them, for every statistic option (`efficiency_at`,
  `Efficiency::interval`);
- `TGraph`, `TGraphErrors` and `TGraphAsymmErrors` (`graph_at`).

`classify` tells an explorer what a key holds from its class name alone: a tree, an RNTuple, a histogram of some
dimension, a profile, an efficiency, a graph, a directory, a fit result, a set of variables, a workspace, a class
recognised but not read (a canvas, a function, `THnSparse`, `TH2Poly`, other RooFit objects, ...) or an unknown one.
The layouts read are those ROOT 5.22 to 6.38 write
(the class versions of each release are listed in the `histogram` module), and the histograms and profiles Geant4
writes with its own ROOT writer (`tools::wroot`); any other class version is refused with
`Error::Unsupported` naming it, and so is a histogram whose fills are still in its buffer (`fBuffer[0]` positive).

```rust,no_run
use hep_root::{classify, LocalFile, ObjectKind, RootFile};

fn main() -> Result<(), hep_root::Error> {
    let file = RootFile::open(LocalFile::open("plots.root")?)?;
    for key in hep_root::file::latest_cycles(&file.directory_keys_at("control")?) {
        match classify(&key.class_name) {
            ObjectKind::Histogram { dimension: 2 } => {
                let h = file.histogram2d(key)?;
                println!("{}: {} x {} bins, {} entries", h.name, h.x_axis.bins, h.y_axis.bins, h.entries);
            }
            ObjectKind::Profile { dimension: 1 } => println!("{}: means {:?}", key.name, file.profile(key)?.values()),
            ObjectKind::Efficiency => println!("{}: {:?}", key.name, file.efficiency(key)?.statistic),
            ObjectKind::Graph => println!("{}: {} points", key.name, file.graph(key)?.x.len()),
            other => println!("{}: {other:?}", key.name),
        }
    }
    Ok(())
}
```

`examples/objects_json.rs` prints every such object of a file as one JSON line, and
`tests/vectors/compare_with_uproot.py` checks those lines against uproot.

## RNTuples

`rntuple_at` opens an RNTuple (`ROOT::RNTuple`, the format ROOT 6.34 and later write): its name, description,
entries, clusters and the tree of its fields, each with its C++ type. `read_field` reads one field (or a subfield, by
its dotted name) over a range of entries, fetching only the pages those entries need, in one coalesced read per level
of nesting. The values come back as `FieldData`: numbers as `Values` (as the tree reader returns them), strings,
collections as offsets and items, records as their members, optionals with their validity, fixed-size arrays and
variants with their tags. Every checksum is verified, every column encoding is decoded (split, zigzag, delta,
half-precision, truncated and quantized reals, bits), and fields added while writing, projected fields and fields
with several column representations read as ROOT reads them.

```rust
use hep_root::{FieldData, LocalFile, RootFile};

fn main() -> Result<(), hep_root::Error> {
    let file = RootFile::open(LocalFile::open("tests/vectors/rntuple_projected.root")?)?;
    let ntuple = file.rntuple_at("projected")?;
    for (path, field) in ntuple.walk() {
        println!("{path}: {}", field.type_name);
    }
    // A collection of numbers, as the tree reader returns a jagged branch: items and their counts.
    let jet_pt = file.read_field(&ntuple, "jet_pt", 0, ntuple.entries)?.into_values().expect("numbers");
    assert_eq!(jet_pt.counts.as_deref(), Some(&[0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3][..]));
    // A collection of records: offsets, then each member over all the items.
    let FieldData::Collection { offsets, items } = file.read_field(&ntuple, "jets", 4, 8)? else { unreachable!() };
    assert_eq!(offsets, [0, 0, 1, 3, 6]);
    assert!(matches!(*items, FieldData::Record { len: 6, .. }));
    Ok(())
}
```

Refused with `Error::Unsupported`, naming what: the pre-release format (`ROOT::Experimental::RNTuple`), a format
epoch above 1, feature flags (format 1.0 defines none), sharded clusters, locators that are not file ranges (DAOS),
blobs split over several keys (longer than the anchor's maximum key size, 1 GiB by default), and the values of
fields stored by the ROOT streamer or of types this reader does not interpret; the other fields of the RNTuple read
as usual. `examples/rntuple_json.rs` prints every RNTuple of a file as JSON lines, and
`tests/vectors/compare_rntuple.py` compares them with uproot and with ROOT's own `RNTupleReader`.

## RooFit fit results and workspaces

hep-root reads what CMS Combine and RooFit save, without evaluating anything:

- `RooFitResult` (`fit_result_at`; the `fit_s` and `fit_b` of a `FitDiagnostics` file): status, covariance quality,
  minimum NLL, EDM, invalid NLL evaluations, the status of each step, the constant, initial and final parameters, and
  the correlation and covariance matrices and global correlations;
- `RooArgSet` and `RooArgList` of `RooRealVar`s (`variables_at`; `nuisances_prefit`, `norm_fit_s`, ...): each
  variable's name, title, value, error, asymmetric errors, range and constant flag, as `getVal()`, `getError()`,
  `getAsymErrorLo()`, ... give them;
- `RooWorkspace` (`workspace_at`; what `text2workspace.py` writes): every node it owns (class, name, title), its
  variables, its categories and their states, its datasets and embedded datasets with their entries, its snapshots and
  named sets with their members, and its generic objects (a `ModelConfig`, ...).

These objects are read member by member as the file's own streamer infos describe them (`streamer_infos`), with the
RooFit classes whose `Streamer` is written by hand read as ROOT reads them, and each object must end exactly at its
byte count. A class, version or layout not read is `Error::Unsupported` naming it: a workspace is listed whole or
refused, never in part. What one object can make the reader allocate is bounded by its size (about 64 bytes per
byte of the object, plus 1 MiB), whatever the file's streamer infos say. A dataset's `sum_entries` is ROOT's
`sumEntries()` where it can be read with the same bits (a `RooDataHist`'s bin weights, a `RooDataSet`'s saved sum or,
without weights, its entries), and `None` elsewhere. Workspaces that ROOT 5.22 to 5.28 wrote are read too, but ROOT 6
itself fails to read their sets of variables, so what is read from them was not compared with ROOT
(`tests/vectors/README.md`).

Each of `fit_result`, `variables` and `workspace` (and their `_at` forms) reads the file's streamer-info record
again; for many objects of one file, read `streamer_infos` once and call `roofit::parse_fit_result`,
`parse_variables` or `parse_workspace` on each key's `read_object`. These three run on a thread of their own with a
161 MiB stack reserved (address space, of which only what is used is committed): a workspace's objects point to one
another and are read where they are first met, so the reader recurses as deep as the graph, 3,247 levels in a public
Combine workspace, at up to 12 KiB a level in an unoptimised build. Where no such thread can be started, they return
`Error::Unsupported` saying so.

```rust,no_run
use hep_root::{LocalFile, RootFile};

fn main() -> Result<(), hep_root::Error> {
    let file = RootFile::open(LocalFile::open("fitDiagnostics.root")?)?;
    let fit = file.fit_result_at("fit_s")?;
    println!("status {}, covariance quality {}, NLL {}", fit.status, fit.covariance_quality, fit.min_nll);
    if let Some(r) = fit.parameter("r") {
        println!("r = {} {:+} {:+}", r.value, r.error_low, r.error_high);
    }
    for v in file.variables_at("nuisances_prefit")? {
        println!("{}: {} ± {}", v.name, v.value, v.error);
    }
    let w = RootFile::open(LocalFile::open("workspace.root")?)?.workspace_at("w")?;
    println!("{} nodes, {} datasets, sets {:?}", w.nodes.len(), w.datasets.len(), w.named_sets.iter().map(|s| &s.name).collect::<Vec<_>>());
    Ok(())
}
```

`examples/roofit_json.rs` prints every fit result, set of variables and workspace of a file as one JSON line, and
`tests/vectors/compare_roofit_with_root.py` checks those lines against PyROOT.

## Writing files

`hep_root::write` writes ROOT files without ROOT: nested directories; histograms of one, two and three dimensions
and every content kind (`TH1C` to `TH3D`: fixed or variable bins, with or without sums of squared weights, titles
and bin labels on any axis they bin); profiles (`TProfile`, `TProfile2D`); graphs (`TGraph`, `TGraphErrors`,
`TGraphAsymmErrors`); and flat trees of numbers (one value per entry, `bool`, 8- to 64-bit integers, `f32`, `f64`),
uncompressed or zlib-compressed. ROOT (6.34 and 6.38), uproot, `hadd` and CMS Combine read them, and ROOT can open
them in update mode; the records are laid out as ROOT 6.38 writes them, and `tests/write.rs` compares them byte for
byte with a file ROOT wrote for the same content. Statistics not given are those `TH1::ResetStats` computes from the
bins. A histogram's `contents` hold the underflow and overflow cells, in ROOT's global-bin order, as the readers'
do, so one read is written back with `Histogram::from(&h)` (likewise `Profile::from`, `Graph::from`): its class,
numbers, the statistics ROOT stored with it, its axis titles and bin labels, its bin error option (and a profile's
bin entries and error mode, a graph's points and errors); drawing attributes, attached functions and a graph's
histogram are not written. Files are built in memory and written in one go, with 32-bit positions: up to
2,000,000,000 bytes in all, and 1 GiB for one object or one column of a tree.

```rust,no_run
use hep_root::write::{Axis, Column, Directory, Histogram, HistogramClass, Options, Tree};

fn main() -> Result<(), hep_root::write::WriteError> {
    let mut file = Directory::new();
    let bin1 = file.add_directory("bin1", Directory::new())?;
    let ttbar = Histogram::new(HistogramClass::TH1D, "ttbar", "ttbar", Axis::Variable(vec![0.0, 50.0, 200.0]));
    bin1.add_histogram(ttbar.with_values(&[120.0, 31.5]).with_variances(&[14.0, 3.2]))?;
    file.add_tree(Tree::new("limit", vec![("limit".into(), Column::F64(vec![1.25])), ("iToy".into(), Column::I32(vec![0]))]))?;
    file.write_file("shapes.root", &Options::default())?;
    Ok(())
}
```

Source: <https://gitlab.cern.ch/dgrove/hep-root>. Licensed under the MIT license.
