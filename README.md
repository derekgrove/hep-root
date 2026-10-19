# hep-root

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


A detector-independent, safe Rust reader for ROOT files. It reads TFile/TKey/TTree/TBasket, directory trees,
compressed baskets, flat and jagged numeric branches, split basic-type members and `std::vector` values.
It does not identify CMS or other experiments. CMS's tier, event index and EDM object readers live in `cms-edm`.
`RootFile::read_string` reads scalar `std::string` and `TString` metadata leaves as UTF-8, including empty, long
and embedded-NUL strings. `strings::is_string` identifies supported scalar branches. Numeric column inventory
stays numeric-only; callers request metadata strings explicitly. String vectors, RNTuples, nested vectors and
vectors of arbitrary objects remain unsupported. Invalid UTF-8 or malformed string boundaries are errors.

The crate was extracted from Sagitta's original `cms-root` (now `cms-edm`) during the experiment interface migration, after
its basket-cache capacity update. Parsing and decoded numeric values are preserved; the generic batched-entry
basket routine moved from CMS event indexing to the neutral reader. `RootFile::retain_basket` allows a reader to
keep an already-read basket without exposing cache internals.

`ByteSource` supports local or positioned remote reads; `RootFile::stats` records their cost. The minimum Rust version is 1.87, independent of the containing workspace. Run `cargo test -p hep-root` for tests including a
committed ROOT fixture with empty, one-element and multiple-element numeric vectors.

The scalar string wire layout follows ROOT’s [TBufferFile string readers](https://root.cern.ch/doc/master/TBufferFile_8cxx_source.html).
`tests/vectors/make_string_fixture.C` regenerates the independent ROOT-made scalar string fixture.

Part of [hep-crates](https://gitlab.cern.ch/dgrove/hep-crates), Rust tools for high-energy
physics that are published one crate per tool. Licensed under the MIT license.
