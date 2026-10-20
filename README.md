# hep-root

A pure-Rust reader for ROOT files: no ROOT installation, no C++. It opens a TFile, finds its
trees (also inside directories), and reads branches of numbers, flat or jagged (counted arrays,
split members, `std::vector`), plus scalar `std::string` and `TString` values. Compressed baskets
are read in every codec ROOT writes (zlib, LZ4, zstd, LZMA). Use it to get event columns out of
NanoAOD files or analysis ntuples from Rust, quickly: a whole run of entries of a branch comes
back in one call, with its baskets fetched in as few reads as possible.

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

Files can also be read from anywhere that serves byte ranges (an HTTPS door, an XRootD client):
implement `ByteSource` for it, and `RootFile::stats` says how many reads and bytes a job cost.

It knows nothing of any experiment; [`cms-edm`](https://crates.io/crates/cms-edm) adds CMS's
data tiers and EDM objects on top of it. Not read: RNTuples, vectors of strings, nested vectors
and vectors of arbitrary objects. Minimum Rust version: 1.87.

Part of [hep-crates](https://gitlab.cern.ch/dgrove/hep-crates), Rust tools for high-energy
physics that are published one crate per tool. Licensed under the MIT license.
