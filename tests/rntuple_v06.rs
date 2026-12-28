//! Integration tests for Wave 3 RNTuple performance & feature completeness:
//! - P5: native-width RNTuple numeric & string decoding/encoding (plain & split, multi-page, multi-cluster)
//! - P6: deterministic parallel page compression (`compression_threads = 1` vs `4` vs `0`)
//! - F12: size-based cluster commits (`cluster_bytes`), field descriptions & type aliases, and
//!   zero-recompress sealed cluster appending (`append_sealed_cluster`)
//! - P3/F8: persistent cluster-cached `FieldReader` & `RNTupleBatches` (each page fetched once),
//!   single-alternative `std::variant` sub-path reads, and `RNTuple::storage_report()`.

use std::io::Cursor;

use hep_root::columns::Kind;
use hep_root::rntuple::{
    ColumnEncoding, ColumnType, EntryValue, FieldData, FieldSpec, RNTupleFileWriter, RNTupleSchema,
    RNTupleWriteOptions, SealedColumn, SealedPage, DEFAULT_CLUSTER_BYTES,
};
use hep_root::source::{LocalFile, MemorySource};
use hep_root::write::Compression;
use hep_root::{RootFile, Values};

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Rng(seed)
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        self.0 = x;
        x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        x ^ (x >> 31)
    }

    fn next_f64(&mut self) -> f64 {
        let bits = self.next_u64() & 0x00FF_FFFF_FFFF_0000;
        f64::from_bits(0x4000_0000_0000_0000 | bits)
    }

    fn next_f32(&mut self) -> f32 {
        let bits = (self.next_u64() as u32) & 0x00FF_FF00;
        f32::from_bits(0x4000_0000 | bits)
    }
}

fn fixture_path(name: &str) -> String {
    format!("{}/tests/vectors/{name}", env!("CARGO_MANIFEST_DIR"))
}

fn open_bytes(bytes: Vec<u8>) -> RootFile<MemorySource> {
    RootFile::open(MemorySource(bytes)).unwrap()
}

fn build_large_batch(entries: usize, seed: u64) -> (RNTupleSchema, Vec<FieldData>) {
    let mut rng = Rng::new(seed);
    let schema = RNTupleSchema::new()
        .with_description("wave3 large test")
        .field("x", FieldSpec::F64)
        .field("y", FieldSpec::F32)
        .field("k", FieldSpec::I64)
        .field("n", FieldSpec::I32)
        .field("s16", FieldSpec::I16)
        .field("u8v", FieldSpec::U8)
        .field("flag", FieldSpec::Bool)
        .field("label", FieldSpec::String)
        .field(
            "jets",
            FieldSpec::rvec(FieldSpec::untyped_record(vec![
                ("pt", FieldSpec::F32),
                ("eta", FieldSpec::F32),
            ])),
        );

    let mut x_bytes = Vec::with_capacity(entries * 8);
    let mut y_bytes = Vec::with_capacity(entries * 4);
    let mut k_bytes = Vec::with_capacity(entries * 8);
    let mut n_bytes = Vec::with_capacity(entries * 4);
    let mut s16_bytes = Vec::with_capacity(entries * 2);
    let mut u8_bytes = Vec::with_capacity(entries);
    let mut flag_bytes = Vec::with_capacity(entries);

    let mut str_offsets = Vec::with_capacity(entries + 1);
    let mut str_bytes = Vec::with_capacity(entries * 20);
    str_offsets.push(0u64);

    let mut jet_offsets = Vec::with_capacity(entries + 1);
    let mut jet_pt_bytes = Vec::with_capacity(entries * 8);
    let mut jet_eta_bytes = Vec::with_capacity(entries * 8);
    jet_offsets.push(0u64);

    for i in 0..entries {
        x_bytes.extend_from_slice(&rng.next_f64().to_le_bytes());
        y_bytes.extend_from_slice(&rng.next_f32().to_le_bytes());
        k_bytes.extend_from_slice(&(rng.next_u64() as i64).to_le_bytes());
        n_bytes.extend_from_slice(&(rng.next_u64() as i32).to_le_bytes());
        s16_bytes.extend_from_slice(&(rng.next_u64() as i16).to_le_bytes());
        u8_bytes.push((rng.next_u64() & 0xFF) as u8);
        flag_bytes.push((rng.next_u64() & 1) as u8);

        let s = format!("evt{i:05}_{:012x}", rng.next_u64() & 0xFFFF_FFFF_FFFF);
        str_bytes.extend_from_slice(s.as_bytes());
        str_offsets.push(str_bytes.len() as u64);

        let nj = (rng.next_u64() % 4) as usize;
        for _ in 0..nj {
            jet_pt_bytes.extend_from_slice(&rng.next_f32().to_le_bytes());
            jet_eta_bytes.extend_from_slice(&rng.next_f32().to_le_bytes());
        }
        jet_offsets.push((jet_pt_bytes.len() / 4) as u64);
    }

    let n_jets = jet_pt_bytes.len() / 4;
    let batch = vec![
        FieldData::Values(Values {
            kind: Kind::F64,
            bytes: x_bytes,
            counts: None,
        }),
        FieldData::Values(Values {
            kind: Kind::F32,
            bytes: y_bytes,
            counts: None,
        }),
        FieldData::Values(Values {
            kind: Kind::I64,
            bytes: k_bytes,
            counts: None,
        }),
        FieldData::Values(Values {
            kind: Kind::I32,
            bytes: n_bytes,
            counts: None,
        }),
        FieldData::Values(Values {
            kind: Kind::I16,
            bytes: s16_bytes,
            counts: None,
        }),
        FieldData::Values(Values {
            kind: Kind::U8,
            bytes: u8_bytes,
            counts: None,
        }),
        FieldData::Values(Values {
            kind: Kind::Bool,
            bytes: flag_bytes,
            counts: None,
        }),
        FieldData::Strings {
            offsets: str_offsets,
            bytes: str_bytes,
        },
        FieldData::Collection {
            offsets: jet_offsets,
            items: Box::new(FieldData::Record {
                len: n_jets,
                fields: vec![
                    (
                        "pt".into(),
                        FieldData::Values(Values {
                            kind: Kind::F32,
                            bytes: jet_pt_bytes,
                            counts: None,
                        }),
                    ),
                    (
                        "eta".into(),
                        FieldData::Values(Values {
                            kind: Kind::F32,
                            bytes: jet_eta_bytes,
                            counts: None,
                        }),
                    ),
                ],
            }),
        },
    ];
    (schema, batch)
}

/// P5: Every plain & split numeric type, bool, char, byte, and string round-trips bit-identically
/// across multi-page, multi-cluster, and partial-cluster ranges via both fill() and fill_batch().
#[test]
fn p5_every_plain_and_split_type_roundtrips_bit_identically_across_pages_and_clusters() {
    use ColumnEncoding::{Default as Split, Explicit, Plain};

    let schema = RNTupleSchema::new()
        .field("b", FieldSpec::Bool)
        .field("ch", FieldSpec::Char)
        .field("by", FieldSpec::Byte)
        .field("i8", FieldSpec::I8)
        .field("u8", FieldSpec::U8)
        .field("i16_p", FieldSpec::I16.with_encoding(Plain))
        .field("i16_s", FieldSpec::I16.with_encoding(Split))
        .field("u16_p", FieldSpec::U16.with_encoding(Plain))
        .field("u16_s", FieldSpec::U16.with_encoding(Split))
        .field("i32_p", FieldSpec::I32.with_encoding(Plain))
        .field("i32_s", FieldSpec::I32.with_encoding(Split))
        .field("u32_p", FieldSpec::U32.with_encoding(Plain))
        .field("u32_s", FieldSpec::U32.with_encoding(Split))
        .field("i64_p", FieldSpec::I64.with_encoding(Plain))
        .field("i64_s", FieldSpec::I64.with_encoding(Split))
        .field("u64_p", FieldSpec::U64.with_encoding(Plain))
        .field("u64_s", FieldSpec::U64.with_encoding(Split))
        .field("f32_p", FieldSpec::F32.with_encoding(Plain))
        .field("f32_s", FieldSpec::F32.with_encoding(Split))
        .field("f64_p", FieldSpec::F64.with_encoding(Plain))
        .field("f64_s", FieldSpec::F64.with_encoding(Split))
        .field("str_p", FieldSpec::String.with_encoding(Plain))
        .field("str_s", FieldSpec::String.with_encoding(Split))
        // Cross-width explicit encodings to exercise native-writer / native-reader conversion paths.
        .field(
            "i32_as_i16",
            FieldSpec::I32.with_encoding(Explicit(ColumnType::SplitInt16)),
        )
        .field(
            "f64_as_f32",
            FieldSpec::F64.with_encoding(Explicit(ColumnType::SplitReal32)),
        )
        .field(
            "i32_as_bit",
            FieldSpec::I32.with_encoding(Explicit(ColumnType::Bit)),
        );

    let n = 500usize;
    let mut rng = Rng::new(0x55AA_1234);
    let opts = RNTupleWriteOptions::default()
        .with_compression(Compression::Zstd(1))
        .with_page_size(64)
        .with_cluster_entries(120);

    let mut w = RNTupleFileWriter::new(
        Cursor::new(Vec::new()),
        "p5.root",
        "p5",
        schema.clone(),
        opts.clone(),
    )
    .unwrap();
    let mut expected_rows = Vec::with_capacity(n);
    for i in 0..n {
        let r = rng.next_u64();
        let b = (r & 1) != 0;
        let ch = (r >> 1) as i8;
        let by = (r >> 9) as u8;
        let i8v = match i {
            0 => i8::MIN,
            1 => i8::MAX,
            _ => (r >> 17) as i8,
        };
        let u8v = match i {
            0 => 0,
            1 => u8::MAX,
            _ => (r >> 25) as u8,
        };
        let i16v = match i {
            0 => i16::MIN,
            1 => i16::MAX,
            2 => -1,
            3 => 0,
            _ => (r >> 3) as i16,
        };
        let u16v = match i {
            0 => 0,
            1 => u16::MAX,
            _ => (r >> 11) as u16,
        };
        let i32v = match i {
            0 => i32::MIN,
            1 => i32::MAX,
            2 => -1,
            3 => 0,
            _ => (r >> 5) as i32,
        };
        let u32v = match i {
            0 => 0,
            1 => u32::MAX,
            _ => (r >> 13) as u32,
        };
        let i64v = match i {
            0 => i64::MIN,
            1 => i64::MAX,
            2 => -1,
            3 => 0,
            _ => r as i64,
        };
        let u64v = match i {
            0 => 0,
            1 => u64::MAX,
            _ => r,
        };
        let f32v = match i {
            0 => -0.0f32,
            1 => 0.0,
            2 => f32::INFINITY,
            3 => f32::NEG_INFINITY,
            4 => f32::from_bits(0x7FC0_1234), // quiet NaN with payload
            _ => rng.next_f32(),
        };
        let f64v = match i {
            0 => -0.0f64,
            1 => 0.0,
            2 => f64::INFINITY,
            3 => f64::NEG_INFINITY,
            4 => f64::from_bits(0x7FF8_0000_0000_ABCD), // quiet NaN with payload
            _ => rng.next_f64(),
        };
        let s = match i % 5 {
            0 => String::new(),
            1 => format!("café_{i}"),
            _ => format!("s{i:04}_{:08x}", r as u32),
        };
        let narrow_i32 = i16v as i32;
        let narrow_f64 = (i as f32 * 0.25 - 50.0) as f64;
        let bit_i32 = b as i32;
        let row = vec![
            EntryValue::Bool(b),
            EntryValue::Char(ch),
            EntryValue::Byte(by),
            EntryValue::I8(i8v),
            EntryValue::U8(u8v),
            EntryValue::I16(i16v),
            EntryValue::I16(i16v),
            EntryValue::U16(u16v),
            EntryValue::U16(u16v),
            EntryValue::I32(i32v),
            EntryValue::I32(i32v),
            EntryValue::U32(u32v),
            EntryValue::U32(u32v),
            EntryValue::I64(i64v),
            EntryValue::I64(i64v),
            EntryValue::U64(u64v),
            EntryValue::U64(u64v),
            EntryValue::F32(f32v),
            EntryValue::F32(f32v),
            EntryValue::F64(f64v),
            EntryValue::F64(f64v),
            EntryValue::String(s.clone()),
            EntryValue::String(s),
            EntryValue::I32(narrow_i32),
            EntryValue::F64(narrow_f64),
            EntryValue::I32(bit_i32),
        ];
        w.fill(&row).unwrap();
        expected_rows.push((f32v.to_bits(), f64v.to_bits()));
    }
    let bytes = w.finish().unwrap().into_inner();
    let file = open_bytes(bytes);
    let nt = file.rntuple_at("p5").unwrap();
    assert_eq!(nt.entries, n as u64);
    assert_eq!(nt.clusters.len(), 5); // 120 * 4 + 20

    // Verify plain vs split pairs match BIT-FOR-BIT (including -0.0 and NaN payloads!) across
    // full range, partial ranges crossing page & cluster boundaries, single entry, and empty range.
    let pairs = [
        ("i16_p", "i16_s"),
        ("u16_p", "u16_s"),
        ("i32_p", "i32_s"),
        ("u32_p", "u32_s"),
        ("i64_p", "i64_s"),
        ("u64_p", "u64_s"),
        ("f32_p", "f32_s"),
        ("f64_p", "f64_s"),
        ("str_p", "str_s"),
    ];
    for (first, last) in [
        (0, 500u64),
        (0, 10),
        (3, 137),
        (119, 241),
        (499, 500),
        (77, 77),
    ] {
        for &(p, s) in &pairs {
            let dp = file.read_field(&nt, p, first, last).unwrap();
            let ds = file.read_field(&nt, s, first, last).unwrap();
            assert_eq!(dp, ds, "{p} vs {s} on {first}..{last}");
        }
    }
    // Verify exact f32/f64 bit patterns including -0.0 and NaN payload!
    let FieldData::Values(f32_vals) = file.read_field(&nt, "f32_s", 0, 500).unwrap() else {
        panic!()
    };
    let FieldData::Values(f64_vals) = file.read_field(&nt, "f64_s", 0, 500).unwrap() else {
        panic!()
    };
    for (i, &(exp32, exp64)) in expected_rows.iter().enumerate() {
        let got32 = u32::from_le_bytes(f32_vals.bytes[i * 4..i * 4 + 4].try_into().unwrap());
        let got64 = u64::from_le_bytes(f64_vals.bytes[i * 8..i * 8 + 8].try_into().unwrap());
        assert_eq!(got32, exp32, "f32 bit mismatch at entry {i}");
        assert_eq!(got64, exp64, "f64 bit mismatch at entry {i}");
    }

    // Round-trip all 26 columns directly via fill_batch -> read_fields bit-for-bit!
    let all_names: Vec<&str> = schema
        .fields
        .iter()
        .map(|(name, _)| name.as_str())
        .collect();
    let full = file.read_fields(&nt, &all_names, 0, n as u64).unwrap();
    let mut w2 = RNTupleFileWriter::new(
        Cursor::new(Vec::new()),
        "p5_batch.root",
        "p5",
        schema.clone(),
        opts,
    )
    .unwrap();
    w2.fill_batch(&full).unwrap();
    let bytes2 = w2.finish().unwrap().into_inner();
    let file2 = open_bytes(bytes2);
    let nt2 = file2.rntuple_at("p5").unwrap();
    let full2 = file2.read_fields(&nt2, &all_names, 0, n as u64).unwrap();
    assert_eq!(
        full2, full,
        "fill_batch native-width round-trip must be bit-identical"
    );
}

/// P6-rntuple: parallel page compression (`compression_threads = 1` vs `4` vs `0`) produces
/// byte-identical RNTuple files across all codecs and checksum settings on multi-page (>256 KiB) data.
#[test]
fn p6_parallel_page_compression_produces_byte_identical_output() {
    let entries = 20_000usize;
    let (schema, batch) = build_large_batch(entries, 0xCAFE_1234);

    for (label, codec, checksums) in [
        ("none", Compression::None, true),
        ("zlib", Compression::Zlib(1), true),
        ("lz4", Compression::Lz4(1), true),
        ("zstd", Compression::Zstd(1), true),
        ("zstd_nocksum", Compression::Zstd(1), false),
    ] {
        let write_with_threads = |threads: usize| -> Vec<u8> {
            let opts = RNTupleWriteOptions::default()
                .with_compression(codec)
                .with_page_size(16 * 1024)
                .with_cluster_entries(7_000)
                .with_compression_threads(threads)
                .with_checksums(checksums)
                .with_time(1_795_700_525)
                .with_uuid([0x77; 16]);
            let mut w = RNTupleFileWriter::new(
                Cursor::new(Vec::new()),
                "par_comp.root",
                "events",
                schema.clone(),
                opts,
            )
            .unwrap();
            w.fill_batch(&batch).unwrap();
            w.finish().unwrap().into_inner()
        };

        let seq = write_with_threads(1);
        assert!(
            seq.len() > 256 * 1024,
            "{label}: file should exceed 256 KiB to engage parallel compression"
        );
        let par4 = write_with_threads(4);
        let auto = write_with_threads(0);
        assert_eq!(
            par4, seq,
            "{label}: compression_threads=4 must be byte-identical to threads=1"
        );
        assert_eq!(
            auto, seq,
            "{label}: compression_threads=0 (auto) must be byte-identical to threads=1"
        );

        // Verify the resulting file reads back identically!
        let rf = open_bytes(par4);
        let nt = rf.rntuple_at("events").unwrap();
        let names: Vec<&str> = schema.fields.iter().map(|(n, _)| n.as_str()).collect();
        let got = rf.read_fields(&nt, &names, 0, entries as u64).unwrap();
        assert_eq!(
            got, batch,
            "{label}: parallel-compressed file data mismatch"
        );
    }
}

/// F12: `cluster_bytes` automatically flushes multiple clusters in both `fill()` and `fill_batch()`,
/// matching exact cluster boundaries across scalar, string, vector, record, and optional schemas;
/// `FieldSpec::with_description` & `with_type_alias` round-trip in header metadata.
#[test]
fn f12_cluster_bytes_auto_commit_and_field_descriptions_and_type_aliases() {
    assert_eq!(
        RNTupleWriteOptions::default().cluster_bytes,
        DEFAULT_CLUSTER_BYTES
    );

    let schema = RNTupleSchema::new()
        .with_description("F12 metadata & cluster_bytes test")
        .field(
            "pt",
            FieldSpec::F64
                .with_encoding(ColumnEncoding::Explicit(ColumnType::SplitReal32))
                .with_type_alias("Double32_t")
                .with_description("transverse momentum [GeV]"),
        )
        .field(
            "id",
            FieldSpec::I32
                .with_description("event number")
                .with_encoding(ColumnEncoding::Plain),
        )
        .field("tag", FieldSpec::String.with_description("trigger tag"))
        .field(
            "opt_w",
            FieldSpec::optional(FieldSpec::F64.with_description("optional weight"))
                .with_description("present on odd events"),
        )
        .field(
            "trk",
            FieldSpec::record(
                "Track",
                vec![
                    ("px", FieldSpec::F32.with_description("x momentum")),
                    (
                        "py",
                        FieldSpec::F32
                            .with_type_alias("Float_t")
                            .with_description("y momentum"),
                    ),
                ],
            )
            .with_description("leading track"),
        );

    let n = 400usize;
    let threshold = 4 * 1024usize; // 4 KiB uncompressed per cluster -> many clusters!
    let opts = RNTupleWriteOptions::default()
        .with_compression(Compression::Zstd(1))
        .with_page_size(1024)
        .with_cluster_bytes(threshold)
        .with_time(1_795_700_525)
        .with_uuid([0x12; 16]);

    // 1. Write row-by-row via fill().
    let mut w_row = RNTupleFileWriter::new(
        Cursor::new(Vec::new()),
        "f12.root",
        "f12",
        schema.clone(),
        opts.clone(),
    )
    .unwrap();
    for i in 0..n {
        let opt = (i % 2 == 1).then_some(i as f64 * 0.125);
        w_row
            .fill(&[
                EntryValue::F64((i as f32 * 0.5) as f64),
                EntryValue::I32(i as i32),
                EntryValue::from(format!("HLT_Mu{:03}_{}", i % 10, "x".repeat(i % 15))),
                EntryValue::from(opt),
                EntryValue::Record(vec![
                    EntryValue::F32(i as f32),
                    EntryValue::F32(-(i as f32)),
                ]),
            ])
            .unwrap();
    }
    let bytes_row = w_row.finish().unwrap().into_inner();
    let rf_row = open_bytes(bytes_row.clone());
    let nt_row = rf_row.rntuple_at("f12").unwrap();
    assert_eq!(nt_row.entries, n as u64);
    assert!(
        nt_row.clusters.len() >= 4,
        "expected >= 4 clusters with 4 KiB threshold, got {}",
        nt_row.clusters.len()
    );

    // Check field descriptions and type aliases round-tripped cleanly.
    assert_eq!(nt_row.description, "F12 metadata & cluster_bytes test");
    let f_pt = nt_row.field("pt").unwrap();
    assert_eq!(
        (
            f_pt.type_name.as_str(),
            f_pt.type_alias.as_str(),
            f_pt.description.as_str()
        ),
        ("double", "Double32_t", "transverse momentum [GeV]")
    );
    assert_eq!(
        nt_row.columns[f_pt.columns[0]].column_type,
        ColumnType::SplitReal32
    );
    let f_id = nt_row.field("id").unwrap();
    assert_eq!(f_id.description, "event number");
    assert_eq!(
        nt_row.columns[f_id.columns[0]].column_type,
        ColumnType::Int32
    );
    assert_eq!(nt_row.field("tag").unwrap().description, "trigger tag");
    assert_eq!(
        nt_row.field("opt_w").unwrap().description,
        "present on odd events"
    );
    assert_eq!(
        nt_row.field("opt_w._0").unwrap().description,
        "optional weight"
    );
    assert_eq!(nt_row.field("trk").unwrap().description, "leading track");
    assert_eq!(nt_row.field("trk.px").unwrap().description, "x momentum");
    assert_eq!(
        (
            nt_row.field("trk.py").unwrap().type_alias.as_str(),
            nt_row.field("trk.py").unwrap().description.as_str()
        ),
        ("Float_t", "y momentum")
    );

    // 2. Write the EXACT same data in ONE fill_batch() call with the same cluster_bytes threshold:
    //    must produce the EXACT same cluster boundaries and bit-identical file!
    let names: Vec<&str> = schema
        .fields
        .iter()
        .map(|(name, _)| name.as_str())
        .collect();
    let batch = rf_row.read_fields(&nt_row, &names, 0, n as u64).unwrap();
    let mut w_batch = RNTupleFileWriter::new(
        Cursor::new(Vec::new()),
        "f12.root",
        "f12",
        schema.clone(),
        opts,
    )
    .unwrap();
    w_batch.fill_batch(&batch).unwrap();
    let bytes_batch = w_batch.finish().unwrap().into_inner();
    let rf_batch = open_bytes(bytes_batch.clone());
    let nt_batch = rf_batch.rntuple_at("f12").unwrap();
    let row_clusters: Vec<(u64, u64)> = nt_row
        .clusters
        .iter()
        .map(|c| (c.first_entry, c.entries))
        .collect();
    let batch_clusters: Vec<(u64, u64)> = nt_batch
        .clusters
        .iter()
        .map(|c| (c.first_entry, c.entries))
        .collect();
    assert_eq!(
        batch_clusters, row_clusters,
        "fill_batch and fill must split clusters identically under cluster_bytes"
    );
    assert_eq!(
        bytes_batch, bytes_row,
        "fill_batch and fill with identical options must produce byte-identical output"
    );

    // 3. cluster_bytes = 0 disables byte-based auto-commit (stays single cluster).
    let opts_unbounded = RNTupleWriteOptions::default().with_cluster_bytes(0);
    let mut w_one = RNTupleFileWriter::new(
        Cursor::new(Vec::new()),
        "one.root",
        "f12",
        schema.clone(),
        opts_unbounded,
    )
    .unwrap();
    w_one.fill_batch(&batch).unwrap();
    let nt_one = open_bytes(w_one.finish().unwrap().into_inner())
        .rntuple_at("f12")
        .unwrap();
    assert_eq!(nt_one.clusters.len(), 1);
    assert_eq!(nt_one.clusters[0].entries, n as u64);

    // 4. Single giant entry exceeding cluster_bytes makes forward progress and commits cleanly!
    let giant_schema = RNTupleSchema::new().field("blob", FieldSpec::String);
    let mut w_giant = RNTupleFileWriter::new(
        Cursor::new(Vec::new()),
        "giant.root",
        "g",
        giant_schema,
        RNTupleWriteOptions::default().with_cluster_bytes(100),
    )
    .unwrap();
    let giant_batch = vec![FieldData::Strings {
        offsets: vec![0, 500, 1000, 1010],
        bytes: vec![b'A'; 1010],
    }];
    w_giant.fill_batch(&giant_batch).unwrap();
    let nt_giant = open_bytes(w_giant.finish().unwrap().into_inner())
        .rntuple_at("g")
        .unwrap();
    assert_eq!(
        nt_giant
            .clusters
            .iter()
            .map(|c| c.entries)
            .collect::<Vec<_>>(),
        vec![1, 1, 1]
    );
}

/// F12: `RNTupleFileWriter::append_sealed_cluster` copies pre-compressed pages across mixed codecs
/// (`Zstd` + `Zlib` + freshly filled `Lz4`) without recompression and preserves exact values & checksums.
#[test]
fn f12_append_sealed_cluster_copies_raw_pages_across_mixed_codecs() {
    let schema = RNTupleSchema::new()
        .field("id", FieldSpec::I32)
        .field("x", FieldSpec::F64)
        .field("tags", FieldSpec::vector(FieldSpec::String));

    let make_src = |range: std::ops::Range<i32>, comp: Compression| -> Vec<u8> {
        let opts = RNTupleWriteOptions::default()
            .with_compression(comp)
            .with_page_size(128)
            .with_checksums(true);
        let mut w = RNTupleFileWriter::new(
            Cursor::new(Vec::new()),
            "src.root",
            "ev",
            schema.clone(),
            opts,
        )
        .unwrap();
        for i in range {
            let tags: Vec<String> = (0..(i as usize % 3)).map(|k| format!("t{i}_{k}")).collect();
            w.fill(&[
                EntryValue::I32(i),
                EntryValue::F64(i as f64 * 1.5),
                EntryValue::from(tags),
            ])
            .unwrap();
        }
        w.finish().unwrap().into_inner()
    };

    let src0_bytes = make_src(0..40, Compression::Zstd(1));
    let src1_bytes = make_src(40..75, Compression::Zlib(4));
    let rf0 = open_bytes(src0_bytes.clone());
    let rf1 = open_bytes(src1_bytes.clone());
    let nt0 = rf0.rntuple_at("ev").unwrap();
    let nt1 = rf1.rntuple_at("ev").unwrap();

    let extract_sealed =
        |raw: &[u8], nt: &hep_root::RNTuple, cluster_idx: usize| -> Vec<SealedColumn> {
            let cluster = &nt.clusters[cluster_idx];
            nt.columns
                .iter()
                .map(|col| {
                    let pages = cluster
                        .pages(col.id)
                        .iter()
                        .map(|p| {
                            let start = p.locator.offset as usize;
                            let total_len =
                                p.locator.size as usize + if p.checksum { 8 } else { 0 };
                            let uncompressed_len =
                                ((p.elements as u64 * col.bits as u64) + 7) as usize / 8;
                            SealedPage {
                                elements: p.elements,
                                checksum: p.checksum,
                                payload: raw[start..start + total_len].to_vec(),
                                uncompressed_len,
                            }
                        })
                        .collect();
                    SealedColumn {
                        compression: cluster.compression(col.id),
                        pages,
                    }
                })
                .collect()
        };

    let sealed0 = extract_sealed(&src0_bytes, &nt0, 0);
    let sealed1 = extract_sealed(&src1_bytes, &nt1, 0);

    // Combine: sealed Zstd cluster (0..40) + sealed Zlib cluster (40..75) + freshly filled Lz4 cluster (75..100)!
    let mut dst = RNTupleFileWriter::new(
        Cursor::new(Vec::new()),
        "merged_sealed.root",
        "ev",
        schema.clone(),
        RNTupleWriteOptions::default()
            .with_compression(Compression::Lz4(1))
            .with_page_size(128),
    )
    .unwrap();
    dst.append_sealed_cluster(nt0.clusters[0].entries, &sealed0)
        .unwrap();
    dst.append_sealed_cluster(nt1.clusters[0].entries, &sealed1)
        .unwrap();
    for i in 75..100i32 {
        let tags: Vec<String> = (0..(i as usize % 3)).map(|k| format!("t{i}_{k}")).collect();
        dst.fill(&[
            EntryValue::I32(i),
            EntryValue::F64(i as f64 * 1.5),
            EntryValue::from(tags),
        ])
        .unwrap();
    }
    let merged_bytes = dst.finish().unwrap().into_inner();
    let rf_m = open_bytes(merged_bytes);
    let nt_m = rf_m.rntuple_at("ev").unwrap();

    assert_eq!(nt_m.entries, 100);
    assert_eq!(nt_m.clusters.len(), 3);
    assert_eq!(
        nt_m.clusters.iter().map(|c| c.entries).collect::<Vec<_>>(),
        vec![40, 35, 25]
    );
    // Per-cluster compression metadata preserved intact!
    assert_eq!(nt_m.clusters[0].compression(0), 501); // Zstd
    assert_eq!(nt_m.clusters[1].compression(0), 104); // Zlib
    assert_eq!(nt_m.clusters[2].compression(0), 401); // Lz4

    let ids = rf_m
        .read_field(&nt_m, "id", 0, 100)
        .unwrap()
        .into_values()
        .unwrap()
        .to_i32_vec()
        .unwrap();
    assert_eq!(ids, (0..100i32).collect::<Vec<_>>());
    let xs = rf_m
        .read_field(&nt_m, "x", 0, 100)
        .unwrap()
        .into_values()
        .unwrap()
        .to_f64_vec()
        .unwrap();
    assert_eq!(xs, (0..100).map(|i| i as f64 * 1.5).collect::<Vec<_>>());
    let FieldData::Collection { offsets, items } = rf_m.read_field(&nt_m, "tags", 0, 100).unwrap()
    else {
        panic!()
    };
    let FieldData::Strings {
        offsets: so,
        bytes: sb,
    } = *items
    else {
        panic!()
    };
    let got_tags: Vec<Vec<String>> = offsets
        .windows(2)
        .map(|w| {
            (w[0] as usize..w[1] as usize)
                .map(|k| {
                    String::from_utf8(sb[so[k] as usize..so[k + 1] as usize].to_vec()).unwrap()
                })
                .collect()
        })
        .collect();
    let expected_tags: Vec<Vec<String>> = (0..100i32)
        .map(|i| (0..(i as usize % 3)).map(|k| format!("t{i}_{k}")).collect())
        .collect();
    assert_eq!(got_tags, expected_tags);
}

/// P3-rntuple & F8: persistent `FieldReader` and `RNTupleBatches` fetch each on-disk page EXACTLY ONCE
/// across sequential 1,000-entry batches (vs repeated re-fetches with uncached `read_fields`).
#[test]
fn p3_f8_persistent_batch_reader_fetches_each_page_once() {
    let entries = 25_000usize;
    let (schema, expected) = build_large_batch(entries, 0xABCD_EF01);
    let opts = RNTupleWriteOptions::default()
        .with_compression(Compression::Zstd(1))
        .with_page_size(64 * 1024) // ~8,192 f64s or 16,384 f32s per page => spans many 1,000-entry batches!
        .with_cluster_entries(10_000) // 3 clusters: 10k, 10k, 5k
        .with_checksums(true);
    let mut w = RNTupleFileWriter::new(
        Cursor::new(Vec::new()),
        "batches.root",
        "events",
        schema,
        opts,
    )
    .unwrap();
    w.fill_batch(&expected).unwrap();
    let raw = w.finish().unwrap().into_inner();

    let paths = ["x", "y", "n", "label", "jets._0.pt", "jets._0.eta"];

    // 1. Measure total on-disk bytes of all pages belonging to the requested columns.
    let rf_cached = open_bytes(raw.clone());
    let nt = rf_cached.rntuple_at("events").unwrap();
    assert_eq!(nt.clusters.len(), 3);
    let mut unique_cols = std::collections::BTreeSet::new();
    for p in &paths {
        let mut parts = p.split('.');
        let mut cur = parts.next().unwrap().to_string();
        if let Some(f) = nt.field(&cur) {
            unique_cols.extend(&f.columns);
        }
        for seg in parts {
            cur.push('.');
            cur.push_str(seg);
            if let Some(f) = nt.field(&cur) {
                unique_cols.extend(&f.columns);
            }
        }
    }
    let exact_page_bytes: u64 = nt
        .clusters
        .iter()
        .flat_map(|c| unique_cols.iter().flat_map(move |&col_id| c.pages(col_id)))
        .map(|p| p.locator.size + if p.checksum { 8 } else { 0 })
        .sum();

    // 2. Read sequentially in batches of 1,000 entries using `RNTupleBatches`!
    let before_cached = rf_cached.stats().bytes;
    let mut batches = rf_cached.rntuple_batches(&nt, &paths, 1_000).unwrap();
    assert_eq!(batches.size_hint(), (25, Some(25)));
    let mut got_all: Vec<Option<FieldData>> = vec![None; paths.len()];
    let mut batch_count = 0usize;
    let mut seen_clusters = Vec::new();
    while let Some(res) = batches.next() {
        let chunk = res.unwrap();
        batch_count += 1;
        if let Some(c) = batches.reader().cached_cluster() {
            if seen_clusters.last() != Some(&c) {
                seen_clusters.push(c);
            }
        }
        for (dst, src) in got_all.iter_mut().zip(chunk) {
            match dst {
                Some(acc) => {
                    // Use FieldReader-produced data concatenation via read_fields reference below.
                    *acc = merge_fd(acc.clone(), src);
                }
                None => *dst = Some(src),
            }
        }
    }
    let bytes_cached = rf_cached.stats().bytes - before_cached;
    assert_eq!(batch_count, 25);
    assert_eq!(batches.remaining_entries(), 0);
    assert!(batches.next().is_none()); // FusedIterator
    assert_eq!(seen_clusters, vec![0, 1, 2]);
    assert!(batches.reader().cached_pages() > 0);
    batches.reader_mut().clear_cache();
    assert_eq!(batches.reader().cached_pages(), 0);
    assert_eq!(batches.reader().cached_cluster(), None);

    // Every single page was fetched EXACTLY ONCE (within coalescing gap bytes <= exact_page_bytes + small gaps;
    // since pages in a column are fetched on demand, check bytes_cached <= exact_page_bytes + coalescing overhead,
    // and strictly MUCH smaller than uncached 25-batch reading!).
    let rf_uncached = open_bytes(raw.clone());
    let nt_u = rf_uncached.rntuple_at("events").unwrap();
    let before_uncached = rf_uncached.stats().bytes;
    for start in (0..entries as u64).step_by(1_000) {
        let _ = rf_uncached
            .read_fields(&nt_u, &paths, start, (start + 1_000).min(entries as u64))
            .unwrap();
    }
    let bytes_uncached = rf_uncached.stats().bytes - before_uncached;

    // Coalescing may bridge <= 8 KiB gaps between adjacent needed pages on first touch, so check both
    // that cached reading beats uncached by > 3x AND verify single-column exact byte equality!
    assert!(
        bytes_cached * 3 < bytes_uncached,
        "cached batch reader ({bytes_cached} B) must read >3x fewer bytes than uncached ({bytes_uncached} B); exact pages={exact_page_bytes} B"
    );

    // Verify exact byte equality on single column `x` (no gap bridging across columns!)
    let rf_single = open_bytes(raw);
    let nt_s = rf_single.rntuple_at("events").unwrap();
    let x_col = nt_s.field("x").unwrap().columns[0];
    let x_exact_bytes: u64 = nt_s
        .clusters
        .iter()
        .flat_map(|c| c.pages(x_col))
        .map(|p| p.locator.size + if p.checksum { 8 } else { 0 })
        .sum();
    let before_s = rf_single.stats().bytes;
    let mut reader = rf_single.rntuple_reader(&nt_s);
    let mut x_acc = Vec::new();
    for start in (0..entries as u64).step_by(1_000) {
        let end = (start + 1_000).min(entries as u64);
        let FieldData::Values(v) = reader.read_field("x", start, end).unwrap() else {
            panic!()
        };
        x_acc.extend_from_slice(&v.bytes);
    }
    let bytes_s = rf_single.stats().bytes - before_s;
    assert_eq!(
        bytes_s, x_exact_bytes,
        "FieldReader must fetch every page of `x` EXACTLY ONCE across 25 sequential batches!"
    );
    let FieldData::Values(ref expected_x) = expected[0] else {
        panic!()
    };
    assert_eq!(x_acc, expected_x.bytes);

    // Verify every field yielded by RNTupleBatches matches full one-shot read_fields bit-for-bit.
    let reference = rf_cached
        .read_fields(&nt, &paths, 0, entries as u64)
        .unwrap();
    let got_final: Vec<FieldData> = got_all.into_iter().map(Option::unwrap).collect();
    assert_eq!(got_final, reference);

    // Verify rntuple_batches_range over a subrange crossing cluster boundaries (8_500..12_345).
    let range_iter = rf_cached
        .rntuple_batches_range(&nt, &["x", "label"], 8_500, 12_345, 1_000)
        .unwrap();
    let mut got_r: Vec<Option<FieldData>> = vec![None, None];
    for res in range_iter {
        for (dst, src) in got_r.iter_mut().zip(res.unwrap()) {
            *dst = Some(match dst.take() {
                Some(acc) => merge_fd(acc, src),
                None => src,
            });
        }
    }
    let ref_r = rf_cached
        .read_fields(&nt, &["x", "label"], 8_500, 12_345)
        .unwrap();
    assert_eq!(
        got_r.into_iter().map(Option::unwrap).collect::<Vec<_>>(),
        ref_r
    );

    // Verify FieldReader works on Structure::Streamer fixture too.
    let sf =
        RootFile::open(LocalFile::open(fixture_path("rntuple_streamer.root")).unwrap()).unwrap();
    let snt = sf.rntuple_at("streamer").unwrap();
    let mut sr = sf.rntuple_reader(&snt);
    for i in 0..5u64 {
        let one = sr.read_field("obj", i, i + 1).unwrap();
        assert_eq!(one, sf.read_field(&snt, "obj", i, i + 1).unwrap());
    }
}

fn merge_fd(mut a: FieldData, b: FieldData) -> FieldData {
    match (&mut a, b) {
        (FieldData::Values(va), FieldData::Values(vb)) => {
            va.bytes.extend(vb.bytes);
            a
        }
        (
            FieldData::Strings {
                offsets: ao,
                bytes: ab,
            },
            FieldData::Strings {
                offsets: bo,
                bytes: bb,
            },
        ) => {
            let base = *ao.last().unwrap_or(&0);
            ao.extend(bo.into_iter().skip(1).map(|o| o + base));
            ab.extend(bb);
            a
        }
        (
            FieldData::Collection {
                offsets: ao,
                items: ai,
            },
            FieldData::Collection {
                offsets: bo,
                items: bi,
            },
        ) => {
            let base = *ao.last().unwrap_or(&0);
            ao.extend(bo.into_iter().skip(1).map(|o| o + base));
            let merged = merge_fd((**ai).clone(), *bi);
            **ai = merged;
            a
        }
        (
            FieldData::Record {
                len: al,
                fields: af,
            },
            FieldData::Record {
                len: bl,
                fields: bf,
            },
        ) => {
            *al += bl;
            for ((_, fa), (_, fb)) in af.iter_mut().zip(bf) {
                *fa = merge_fd(fa.clone(), fb);
            }
            a
        }
        _ => panic!("unexpected FieldData shape in test helper"),
    }
}

/// F8: `RNTuple::storage_report()` returns exact compressed, checksum, and uncompressed byte totals
/// with zero extra I/O and no double-counting of projected/alias fields; `std::variant` sub-path
/// fetches only the switch column and chosen alternative's pages.
#[test]
fn f8_storage_report_and_variant_subpath_io_isolation() {
    // 1. Uncompressed synthetic RNTuple: exact uncompressed == compressed byte counts!
    let schema = RNTupleSchema::new()
        .field("b", FieldSpec::Bool)
        .field("i32", FieldSpec::I32.with_encoding(ColumnEncoding::Plain))
        .field("s", FieldSpec::String.with_encoding(ColumnEncoding::Plain))
        .field(
            "pts",
            FieldSpec::vector(FieldSpec::untyped_record(vec![
                ("x", FieldSpec::F32),
                ("y", FieldSpec::F64),
            ])),
        );
    let write_rep = |comp: Compression, checksums: bool| {
        let opts = RNTupleWriteOptions::default()
            .with_compression(comp)
            .with_checksums(checksums)
            .with_cluster_entries(50);
        let mut w = RNTupleFileWriter::new(
            Cursor::new(Vec::new()),
            "rep.root",
            "rep",
            schema.clone(),
            opts,
        )
        .unwrap();
        for i in 0..100usize {
            let pts: Vec<EntryValue> = (0..(i % 4))
                .map(|k| {
                    EntryValue::Record(vec![EntryValue::F32(k as f32), EntryValue::F64(i as f64)])
                })
                .collect();
            w.fill(&[
                EntryValue::Bool(i % 2 == 0),
                EntryValue::I32(i as i32),
                EntryValue::from("abcd"), // 4 bytes each -> 400 char bytes
                EntryValue::List(pts),
            ])
            .unwrap();
        }
        let rf = open_bytes(w.finish().unwrap().into_inner());
        let nt = rf.rntuple_at("rep").unwrap();
        let reqs_before = rf.stats().requests;
        let report = nt.storage_report();
        assert_eq!(
            rf.stats().requests,
            reqs_before,
            "storage_report must perform zero I/O"
        );
        report
    };

    let uncomp = write_rep(Compression::None, true);
    assert_eq!((uncomp.entries, uncomp.clusters), (100, 2));
    assert_eq!(
        uncomp.total_compressed_bytes,
        uncomp.total_uncompressed_bytes
    );
    assert_eq!(uncomp.total_checksum_bytes, uncomp.total_pages * 8);
    assert!((uncomp.compression_ratio() - 1.0).abs() < 1e-12);
    // Exact per-field uncompressed bytes:
    // b: 2 clusters * ceil(50/8) = 2 * 7 = 14 bytes
    assert_eq!(uncomp.field("b").unwrap().uncompressed_bytes, 14);
    // i32: 100 * 4 = 400 bytes
    assert_eq!(uncomp.field("i32").unwrap().uncompressed_bytes, 400);
    // s: 100 * 8 (Index64) + 100 * 4 (Char) = 1200 bytes
    assert_eq!(uncomp.field("s").unwrap().uncompressed_bytes, 1200);
    // pts: index = 100 * 8 = 800; items = 150 (25 * (0+1+2+3)) -> x = 600, y = 1200 -> total 2600
    let pts_rep = uncomp.field("pts").unwrap();
    assert_eq!(pts_rep.own_uncompressed_bytes, 800);
    assert_eq!(uncomp.field("pts._0.x").unwrap().uncompressed_bytes, 600);
    assert_eq!(uncomp.field("pts._0.y").unwrap().uncompressed_bytes, 1200);
    assert_eq!(pts_rep.uncompressed_bytes, 800 + 600 + 1200);
    // Top-level field sum equals total (no double-counting)!
    assert_eq!(
        uncomp
            .top_fields()
            .iter()
            .map(|f| f.uncompressed_bytes)
            .sum::<u64>(),
        uncomp.total_uncompressed_bytes
    );

    // Compressed Zstd without checksums: compressed < uncompressed, ratio > 1, checksum_bytes == 0.
    let comp = write_rep(Compression::Zstd(1), false);
    assert_eq!(
        comp.total_uncompressed_bytes,
        uncomp.total_uncompressed_bytes
    );
    assert!(comp.total_compressed_bytes < comp.total_uncompressed_bytes);
    assert!(comp.compression_ratio() > 1.0);
    assert_eq!(comp.total_checksum_bytes, 0);
    assert_eq!(
        comp.top_fields()
            .iter()
            .map(|f| f.compressed_bytes)
            .sum::<u64>(),
        comp.total_compressed_bytes
    );

    // 2. Real ROOT 6.38 fixtures: projected fields do NOT double-count storage, and empty RNTuple has 0 bytes!
    let proj_file =
        RootFile::open(LocalFile::open(fixture_path("rntuple_projected.root")).unwrap()).unwrap();
    let proj_nt = proj_file.rntuple_at("projected").unwrap();
    let proj_rep = proj_nt.storage_report();
    let missing_et = proj_rep.field("missing_et").unwrap();
    assert!(missing_et.is_projected);
    assert_eq!(
        (missing_et.compressed_bytes, missing_et.uncompressed_bytes),
        (0, 0)
    );
    assert!(proj_rep.field("met").unwrap().uncompressed_bytes > 0);
    assert_eq!(
        proj_rep
            .top_fields()
            .iter()
            .map(|f| f.compressed_bytes)
            .sum::<u64>(),
        proj_rep.total_compressed_bytes
    );

    let empty_file =
        RootFile::open(LocalFile::open(fixture_path("rntuple_empty.root")).unwrap()).unwrap();
    let empty_rep = empty_file.rntuple_at("empty").unwrap().storage_report();
    assert_eq!(
        (
            empty_rep.entries,
            empty_rep.total_pages,
            empty_rep.total_compressed_bytes
        ),
        (0, 0, 0)
    );
    assert_eq!(empty_rep.compression_ratio(), 1.0);

    // 3. Variant sub-path I/O isolation on real ROOT 6.38 `rntuple_types.root`:
    //    reading `var._1` reads fewer bytes / excludes `var._0` and `var._2` page offsets!
    let types_file =
        RootFile::open(LocalFile::open(fixture_path("rntuple_types.root")).unwrap()).unwrap();
    let types_nt = types_file.rntuple_at("types").unwrap();
    types_file.trace_ranges(true);
    let before = types_file.stats().ranges.len();
    let _ = types_file.read_field(&types_nt, "var._1", 0, 10).unwrap();
    let ranges_alt1: Vec<(u64, u64)> = types_file.stats().ranges[before..]
        .iter()
        .map(|r| (r.offset, r.offset + r.length))
        .collect();
    // Compare against reading the full variant: full variant needs switch + _0 + _1 + _2;
    // verify var._0's pages and var._2's pages were NOT directly requested as standalone ranges
    // when they lie outside coalesced gaps (check exact pages on cluster 0).
    let var_f = types_nt.field("var").unwrap();
    let alt1_f = types_nt.field("var._1").unwrap();
    let expected_spans: Vec<(u64, usize)> = var_f
        .columns
        .iter()
        .chain(&alt1_f.columns)
        .flat_map(|&c| types_nt.clusters[0].pages(c))
        .map(|p| {
            (
                p.locator.offset,
                (p.locator.size + if p.checksum { 8 } else { 0 }) as usize,
            )
        })
        .collect();
    // Two waves (switch column first, then alt1 index column, then alt1 char column), so every
    // range fetched MUST start at a page of `var` or `var._1` (never at `var._0` or `var._2`)!
    let alt0_col = types_nt.field("var._0").unwrap().columns[0];
    let alt2_col = types_nt.field("var._2").unwrap().columns[0];
    let forbidden_starts: Vec<u64> = types_nt.clusters[0]
        .pages(alt0_col)
        .iter()
        .chain(types_nt.clusters[0].pages(alt2_col))
        .map(|p| p.locator.offset)
        .collect();
    assert!(!expected_spans.is_empty());
    assert!(!ranges_alt1.is_empty());
    for &(start, _) in &ranges_alt1 {
        assert!(
            !forbidden_starts.contains(&start),
            "var._1 fetched a range starting at unread alternative page offset {start}"
        );
    }
}

/// Generate temporary RNTuple files in `std::env::temp_dir()/hep_root_wave3_oracle` for direct
/// verification with ROOT 6.38.04's `ROOT::RNTupleReader`.
#[test]
#[ignore]
fn generate_wave3_root638_oracle_files() {
    let dir = std::env::temp_dir().join("hep_root_wave3_oracle");
    std::fs::create_dir_all(&dir).unwrap();

    // 1. F12 cluster_bytes multi-cluster + field descriptions + type_alias + parallel compression
    {
        let schema = RNTupleSchema::new()
            .with_description("wave3 cluster_bytes + descriptions")
            .field(
                "pt",
                FieldSpec::F64
                    .with_encoding(ColumnEncoding::Explicit(ColumnType::SplitReal32))
                    .with_type_alias("Double32_t")
                    .with_description("transverse momentum [GeV]"),
            )
            .field("id", FieldSpec::I32.with_description("event id"))
            .field("tag", FieldSpec::String.with_description("trigger label"))
            .field(
                "opt_w",
                FieldSpec::optional(FieldSpec::F64).with_description("optional weight"),
            )
            .field(
                "vals",
                FieldSpec::rvec(FieldSpec::F32).with_description("jet pts"),
            );

        let opts = RNTupleWriteOptions::default()
            .with_compression(Compression::Zstd(1))
            .with_compression_threads(4)
            .with_page_size(1024)
            .with_cluster_bytes(4 * 1024)
            .with_checksums(true);

        let mut w =
            RNTupleFileWriter::create(dir.join("cluster_bytes.root"), "events", schema, opts)
                .unwrap();
        for i in 0..400usize {
            let opt = (i % 2 == 1).then_some(i as f64 * 0.25);
            let vals: Vec<f32> = (0..(i % 4)).map(|k| i as f32 + 0.5 * k as f32).collect();
            w.fill(&[
                EntryValue::F64((i as f32 * 0.5) as f64),
                EntryValue::I32(i as i32),
                EntryValue::from(format!("evt_{i:03}")),
                EntryValue::from(opt),
                EntryValue::from(vals),
            ])
            .unwrap();
        }
        w.finish().unwrap();
    }

    // 2. Sealed mixed-codec clusters (Zstd + Zlib + Lz4)
    {
        let schema = RNTupleSchema::new()
            .field("id", FieldSpec::I32)
            .field("x", FieldSpec::F64)
            .field("s", FieldSpec::String);

        let make = |range: std::ops::Range<i32>, comp: Compression| -> Vec<u8> {
            let mut w = RNTupleFileWriter::new(
                Cursor::new(Vec::new()),
                "tmp.root",
                "ev",
                schema.clone(),
                RNTupleWriteOptions::default()
                    .with_compression(comp)
                    .with_page_size(128),
            )
            .unwrap();
            for i in range {
                w.fill(&[
                    EntryValue::I32(i),
                    EntryValue::F64(i as f64 * 1.25),
                    EntryValue::from(format!("s{i}")),
                ])
                .unwrap();
            }
            w.finish().unwrap().into_inner()
        };
        let b0 = make(0..30, Compression::Zstd(1));
        let b1 = make(30..60, Compression::Zlib(4));
        let extract = |raw: &[u8]| -> (u64, Vec<SealedColumn>) {
            let rf = open_bytes(raw.to_vec());
            let nt = rf.rntuple_at("ev").unwrap();
            let c = &nt.clusters[0];
            let cols = nt
                .columns
                .iter()
                .map(|col| SealedColumn {
                    compression: c.compression(col.id),
                    pages: c
                        .pages(col.id)
                        .iter()
                        .map(|p| {
                            let st = p.locator.offset as usize;
                            let len = p.locator.size as usize + if p.checksum { 8 } else { 0 };
                            SealedPage {
                                elements: p.elements,
                                checksum: p.checksum,
                                payload: raw[st..st + len].to_vec(),
                                uncompressed_len: ((p.elements as u64 * col.bits as u64) + 7)
                                    as usize
                                    / 8,
                            }
                        })
                        .collect(),
                })
                .collect();
            (c.entries, cols)
        };
        let (n0, c0) = extract(&b0);
        let (n1, c1) = extract(&b1);
        let mut w = RNTupleFileWriter::create(
            dir.join("sealed_mixed.root"),
            "ev",
            schema,
            RNTupleWriteOptions::default()
                .with_compression(Compression::Lz4(1))
                .with_page_size(128),
        )
        .unwrap();
        w.append_sealed_cluster(n0, &c0).unwrap();
        w.append_sealed_cluster(n1, &c1).unwrap();
        for i in 60..90i32 {
            w.fill(&[
                EntryValue::I32(i),
                EntryValue::F64(i as f64 * 1.25),
                EntryValue::from(format!("s{i}")),
            ])
            .unwrap();
        }
        w.finish().unwrap();
    }
}
