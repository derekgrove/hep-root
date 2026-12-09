# Format 1.0 `ROOT::RNTuple` Reading, Writing, and Conversion

## Reading Format 1.0 RNTuples

`rntuple_at` opens a Format 1.0 `ROOT::RNTuple` (written by ROOT 6.34 and later), returning its name, description, entry count, clusters, embedded streamer infos, and field tree. `read_field` and `read_fields` read top-level or dotted-path subfields over an entry range, fetching only the required pages in one coalesced read per level of collection nesting (two when pages span chunked multi-key blobs) and decompressing pages in parallel. `RootFile::rntuple_batches` (`RNTupleBatches`) streams multi-field batches while retaining the active cluster's decoded pages across batches, and `RNTuple::storage_report` (`RNTupleStorageReport`) inspects per-field/per-column compressed and uncompressed storage footprints.

Decoded values are returned as `FieldData`:

- Numbers (`Values`), strings (`Strings`), collections (`Collection`), records (`Record`), optionals (`Optional`), fixed-size arrays (`Array`), variants (`Variant`), and `Structure::Streamer` objects (`Streamed`, decoded via `members::StreamerTable`).
- Every XXH3-64 checksum carried by the format (anchor, header/footer envelopes, and per-page checksums when present) is verified.
- All Format 1.0 column encodings are decoded (plain, split, zigzag, delta, half-precision, truncated and quantized reals, bits), multi-key chunked blobs exceeding `fMaxKeySize` are reassembled transparently, and schema extensions, projected fields, and multiple column representations match ROOT 6.38.

```rust,no_run
use hep_root::{FieldData, LocalFile, RootFile};

fn main() -> Result<(), hep_root::Error> {
    let file = RootFile::open(LocalFile::open("events_rntuple.root")?)?;
    let ntuple = file.rntuple_at("Events")?;

    let cols = file.read_fields(&ntuple, &["event", "Jet_pt"], 0, ntuple.entries.min(1000))?;
    if let FieldData::Collection { offsets, items } = &cols[1] {
        println!("{} events, {} jets", offsets.len() - 1, items.len());
    }
    Ok(())
}
```

The pre-release `ROOT::Experimental::RNTuple` format (0.x), format epochs above 1, unknown feature flags, sharded clusters, and non-file-range locators (such as DAOS) are refused with `Error::Unsupported`.

## Writing Format 1.0 RNTuples

Format 1.0 writing is available through:

- `rntuple::RNTupleFileWriter` for standalone files, and
- `FileWriter::create_rntuple` / `FileUpdater::create_rntuple` for writing RNTuples alongside `TTree`s and histograms in the same `TFile`.

Supported writable schemas cover fundamental scalar types (`bool`, `char`, `std::byte`, 8–64-bit signed/unsigned integers, `float`, `double`), `std::string`, `std::vector<T>`, `ROOT::VecOps::RVec<T>` (including nested collections), records/structs (`std::pair`, `std::tuple`, named or untyped records), fixed-size arrays (`std::array<T, N>`), and `std::optional<T>`, with plain or split/zigzag/delta encodings, multi-cluster and multi-cluster-group streaming writes (with configurable `cluster_entries` and `cluster_bytes` byte-budget auto-commits), per-page XXH3-64 checksums, and `None`/`Zlib`/`Lz4`/`Zstd` compression.

`std::variant`, `std::bitset`, projected fields, schema extensions, `Structure::Streamer`, and truncated/quantized/half-precision real column encodings are currently read-only.

## Streaming `TTree` / `TreeChain` to Format 1.0 `ROOT::RNTuple`

`tree_to_rntuple`, `tree_to_rntuple_file`, `chain_to_rntuple`, and `chain_to_rntuple_file` convert `TTree`s or multi-file `TreeChain`s into Format 1.0 `ROOT::RNTuple`s in bounded entry batches (`ConvertOptions`):

- Converts all 11 scalar numeric and boolean types (unpacking `Float16_t` to `f32` and `Double32_t` to `f64`), fixed-size arrays, counted jagged arrays, `std::vector<T>`, nested numeric vectors, strings (`std::string`, `TString`, `TLeafC`), and string vectors (`std::vector<std::string>`, `std::vector<TString>`).
- Configurable options include `compression` (`None`, `Zlib`, `Lz4`, `Zstd`), `cluster_entries`, `page_size`, `batch_entries`, branch subset selection, jagged container type (`JaggedContainer::StdVector` or `JaggedContainer::RVec`), and `UnsupportedBranchPolicy::{Error, Skip}`.

```rust,no_run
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

## Parquet and Arrow interop (Python)

With optional `pyarrow`, the Python package provides streaming conversion between Format 1.0 `ROOT::RNTuple` and Apache Parquet — deriving the Arrow schema upfront from the RNTuple fields, preserving nested nullability across row groups when importing from Parquet, and writing atomically via a sibling temporary file plus `os.replace`:

```python
import hep_root

hep_root.tree_to_rntuple("events.root", "Events", "events_rntuple.root", compression="zstd")
hep_root.rntuple_to_parquet("events_rntuple.root", "Events", "events.parquet")
hep_root.parquet_to_rntuple("events.parquet", "roundtrip_rntuple.root", ntuple_name="Events")
```
