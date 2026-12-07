# Format 1.0 `ROOT::RNTuple` Reading, Writing, and Conversion

## Reading Format 1.0 RNTuples

`rntuple_at` opens any Format 1.0 `ROOT::RNTuple` (ROOT 6.34+): its name, description, entry count, clusters, embedded streamer infos, and field tree. `read_field` and `read_fields` read any field (or subfield by dotted name) over an entry range, fetching only needed pages in one coalesced read per level of nesting and decompressing/decoding pages in parallel across threads.

Values return as `FieldData`:

- Numbers (`Values`), strings (`Strings`), collections (`Collection`), records (`Record`), optionals (`Optional`), fixed-size arrays (`Array`), variants (`Variant`), and `Structure::Streamer` objects (`Streamed`, decoded via `members::StreamerTable`).
- Every XXH3-64 checksum is verified, every Format 1.0 column encoding is decoded (plain, split, zigzag, delta, half-precision, truncated and quantized reals, bits), multi-key chunked blobs exceeding `max_key_size` are reassembled transparently, and schema extensions, projected fields, and multiple column representations read identically to ROOT 6.38.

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

Refused cleanly with `Error::Unsupported` naming the feature: the pre-release format (`ROOT::Experimental::RNTuple`), format epoch above 1, unknown feature flags, sharded clusters, and non-file-range locators (DAOS).

## Writing Format 1.0 RNTuples

Pure-Rust Format 1.0 writing is provided by:

- `rntuple::RNTupleFileWriter` for standalone files, and
- `FileWriter::create_rntuple` / `FileUpdater::create_rntuple` for writing RNTuples alongside `TTree`s and histograms in the same `TFile`.

Supported schemas include scalars, strings, `std::vector` / `ROOT::RVec` (including nested collections), records/structs, `std::pair`/`std::tuple`, fixed arrays, optionals, multi-cluster and multi-cluster-group streaming writes, standard column encodings (plain, split, zigzag, delta, index32/64), XXH3-64 checksums, and `None`/`Zlib`/`Lz4`/`Zstd` compression.

## Streaming `TTree` / `TreeChain` → Format 1.0 `ROOT::RNTuple`

`tree_to_rntuple`, `tree_to_rntuple_file`, `chain_to_rntuple`, and `chain_to_rntuple_file` stream `TTree`s (or multi-file `TreeChain`s) directly into Format 1.0 `ROOT::RNTuple`s in bounded entry batches (`ConvertOptions`):

- Converts all 11 scalar numeric/boolean types (including `Float16_t` → `F32` and `Double32_t` → `F64`), fixed arrays, counted jagged arrays, `std::vector<T>`, nested numeric vectors, strings (`std::string`, `TString`, `TLeafC`), and `std::vector<std::string>` / `std::vector<TString>`.
- Configurable compression (`None`, `Zlib`, `Lz4`, `Zstd`), `cluster_entries`, `page_size`, `batch_entries`, branch subset filtering, jagged container (`JaggedContainer::StdVector` or `JaggedContainer::RVec`), and `UnsupportedBranchPolicy::{Error, Skip}`.

```rust
use hep_root::write::Compression;
use hep_root::{tree_to_rntuple_file, ConvertOptions};

fn main() -> Result<(), hep_root::Error> {
    let opts = ConvertOptions::default()
        .with_compression(Compression::Zstd(3))
        .with_cluster_entries(65_536);
    let report = tree_to_rntuple_file("events.root", "Events", "events_rntuple.root", None, &opts)?;
    println!("converted {} entries ({} fields)", report.entries, report.fields_converted.len());
    Ok(())
}
```

## Parquet / Arrow interop (Python)

With optional `pyarrow`, the Python package adds streaming Parquet conversion alongside `tree_to_rntuple`:

```python
import hep_root

hep_root.tree_to_rntuple("events.root", "Events", "events_rntuple.root", compression="zstd")
hep_root.rntuple_to_parquet("events_rntuple.root", "Events", "events.parquet")
hep_root.parquet_to_rntuple("events.parquet", "roundtrip_rntuple.root", ntuple_name="Events")
```
