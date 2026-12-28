//! Integration tests for pure-Rust multi-threaded basket & RNTuple page decompression,
//! multi-branch coalesced bulk reads (`RootFile::read_branches`), multi-field RNTuple reads
//! (`RootFile::read_fields`), and `TreeChain`/`RNTupleChain` thread propagation.

use std::io::Cursor;

use hep_root::bulk::Values;
use hep_root::columns::Kind;
use hep_root::rntuple::{
    FieldData, FieldSpec, RNTupleFileWriter, RNTupleSchema, RNTupleWriteOptions,
};
use hep_root::source::{LocalFile, MemorySource};
use hep_root::write::{Column, Compression, Directory, Options, Tree};
use hep_root::{Error, RNTupleChain, RootFile, TreeChain};

/// Deterministic high-entropy PRNG so compressed baskets/pages remain large (>256 KiB) and
/// reliably engage the scoped parallel decompression pool.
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
        // 5 high-entropy bytes + 3 constant bytes per double (~65% compressed ratio across Zlib,
        // Lz4, and Zstd in both row-major TTree and byte-split RNTuple layouts), so every basket
        // and page genuinely compresses while staying well above 256 KiB on disk.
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

/// Build a multi-basket `TTree` (>256 KiB compressed across scalar, fixed-array, counted-jagged,
/// unsplit `std::vector`, `std::string`, and `std::vector<std::string>` branches).
fn build_large_tree_bytes(compression: Compression, seed: u64, entries: usize) -> Vec<u8> {
    let mut rng = Rng::new(seed);
    let mut xs = Vec::with_capacity(entries);
    let mut ks = Vec::with_capacity(entries);
    let mut fixed = Vec::with_capacity(entries * 3);
    let mut njet = Vec::with_capacity(entries);
    let mut jet_pt = Vec::with_capacity(entries);
    let mut vec_i32 = Vec::with_capacity(entries);
    let mut labels = Vec::with_capacity(entries);
    let mut tags = Vec::with_capacity(entries);

    for i in 0..entries {
        xs.push(rng.next_f64());
        ks.push(rng.next_u64() as i64);
        fixed.push(rng.next_f32());
        fixed.push(rng.next_f32());
        fixed.push(rng.next_f32());

        let nj = (rng.next_u64() % 5) as usize;
        njet.push(nj as i32);
        let mut pts = Vec::with_capacity(nj);
        for _ in 0..nj {
            pts.push(rng.next_f32());
        }
        jet_pt.push(pts);

        let nv = (rng.next_u64() % 4) as usize;
        let mut vi = Vec::with_capacity(nv);
        for _ in 0..nv {
            vi.push(rng.next_u64() as i32);
        }
        vec_i32.push(vi);

        let r1 = rng.next_u64();
        let r2 = rng.next_u64();
        labels.push(format!("evt{i:06}_{r1:016x}_{r2:08x}"));

        let nt = (rng.next_u64() % 3) as usize;
        let mut row_tags = Vec::with_capacity(nt);
        for t in 0..nt {
            row_tags.push(format!("t{t}_{:012x}", rng.next_u64() & 0xFFFF_FFFF_FFFF));
        }
        tags.push(row_tags);
    }

    let mut dir = Directory::new();
    let tree = Tree::new(
        "Events",
        vec![
            ("x".into(), Column::F64(xs)),
            ("k".into(), Column::I64(ks)),
            ("vec3".into(), Column::fixed_f32(3, fixed)),
            ("nJet".into(), Column::I32(njet)),
            ("Jet_pt".into(), Column::counted_f32("nJet", jet_pt)),
            ("v_i32".into(), Column::vec_i32(vec_i32)),
            ("label".into(), Column::StdString(labels)),
            ("tags".into(), Column::VectorString(tags)),
        ],
    );
    dir.add_tree(tree).unwrap();

    let mut opts = Options::default();
    opts.compression = compression;
    opts.basket_size = 16_384; // Forces many baskets across both flat and variable branches.
    opts.time = Some(1_795_700_525);
    opts.uuid = Some([seed as u8; 16]);
    dir.to_bytes("parallel_tree.root", &opts).unwrap()
}

/// Build a multi-page, multi-cluster Format 1.0 `ROOT::RNTuple` (>256 KiB compressed).
fn build_large_rntuple_bytes(
    compression: Compression,
    checksums: bool,
    seed: u64,
    entries: usize,
) -> Vec<u8> {
    let mut rng = Rng::new(seed);
    let schema = RNTupleSchema::new()
        .with_description("parallel decompression test")
        .field("x", FieldSpec::F64)
        .field("k", FieldSpec::I64)
        .field("flag", FieldSpec::Bool)
        .field("label", FieldSpec::String)
        .field(
            "jets",
            FieldSpec::rvec(FieldSpec::untyped_record(vec![
                ("pt", FieldSpec::F32),
                ("eta", FieldSpec::F32),
            ])),
        )
        .field("opt", FieldSpec::optional(FieldSpec::I32));

    let opts = RNTupleWriteOptions::default()
        .with_compression(compression)
        .with_page_size(16 * 1024)
        .with_cluster_entries((entries / 3).max(1) as u64)
        .with_checksums(checksums)
        .with_time(1_795_700_525)
        .with_uuid([seed as u8; 16]);

    let mut x_bytes = Vec::with_capacity(entries * 8);
    let mut k_bytes = Vec::with_capacity(entries * 8);
    let mut flag_bytes = Vec::with_capacity(entries);

    let mut str_offsets = Vec::with_capacity(entries + 1);
    let mut str_bytes = Vec::with_capacity(entries * 24);
    str_offsets.push(0u64);

    let mut jet_offsets = Vec::with_capacity(entries + 1);
    let mut jet_pt_bytes = Vec::with_capacity(entries * 8);
    let mut jet_eta_bytes = Vec::with_capacity(entries * 8);
    jet_offsets.push(0u64);

    let mut opt_valid = Vec::with_capacity(entries);
    let mut opt_bytes = Vec::with_capacity(entries * 2);

    for i in 0..entries {
        x_bytes.extend_from_slice(&rng.next_f64().to_le_bytes());
        k_bytes.extend_from_slice(&(rng.next_u64() as i64).to_le_bytes());
        flag_bytes.push((rng.next_u64() & 1) as u8);

        let s = format!("nt{i:05}_{:016x}", rng.next_u64());
        str_bytes.extend_from_slice(s.as_bytes());
        str_offsets.push(str_bytes.len() as u64);

        let nj = (rng.next_u64() % 4) as usize;
        for _ in 0..nj {
            jet_pt_bytes.extend_from_slice(&rng.next_f32().to_le_bytes());
            jet_eta_bytes.extend_from_slice(&rng.next_f32().to_le_bytes());
        }
        jet_offsets.push((jet_pt_bytes.len() / 4) as u64);

        let present = (rng.next_u64() & 1) == 1;
        opt_valid.push(present);
        if present {
            opt_bytes.extend_from_slice(&(rng.next_u64() as i32).to_le_bytes());
        }
    }

    let n_jets = jet_pt_bytes.len() / 4;
    let batch = vec![
        FieldData::Values(Values {
            kind: Kind::F64,
            bytes: x_bytes,
            counts: None,
        }),
        FieldData::Values(Values {
            kind: Kind::I64,
            bytes: k_bytes,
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
        FieldData::Optional {
            valid: opt_valid,
            items: Box::new(FieldData::Values(Values {
                kind: Kind::I32,
                bytes: opt_bytes,
                counts: None,
            })),
        },
    ];

    let mut writer = RNTupleFileWriter::new(
        Cursor::new(Vec::new()),
        "parallel_ntuple.root",
        "events",
        schema,
        opts,
    )
    .unwrap();
    writer.fill_batch(&batch).unwrap();
    writer.finish().unwrap().into_inner()
}

fn on_disk_basket_bytes(branch: &hep_root::Branch) -> usize {
    let n = branch.write_basket.max(0) as usize;
    branch
        .basket_bytes
        .iter()
        .take(n)
        .map(|&b| b.max(0) as usize)
        .sum()
}

fn on_disk_column_bytes(nt: &hep_root::RNTuple, col_id: usize) -> usize {
    nt.clusters
        .iter()
        .flat_map(|c| c.pages(col_id))
        .map(|p| p.locator.size as usize)
        .sum()
}

#[test]
fn ttree_parallel_decompression_matches_single_threaded_across_all_codecs() {
    let codecs = [
        ("none", Compression::None),
        ("zlib", Compression::Zlib(1)),
        ("lz4", Compression::Lz4(1)),
        ("zstd", Compression::Zstd(1)),
    ];

    for (label, codec) in codecs {
        let entries = 60_000usize;
        let bytes = build_large_tree_bytes(codec, 0x1234_5678, entries);
        let file = RootFile::open(MemorySource(bytes)).unwrap();
        assert_eq!(file.decompression_threads(), 0);
        let tree = file.tree("Events").unwrap();
        assert_eq!(tree.entries, entries as i64);

        let b_x = tree.branch("x").unwrap();
        let b_k = tree.branch("k").unwrap();
        let b_vec3 = tree.branch("vec3").unwrap();
        let b_njet = tree.branch("nJet").unwrap();
        let b_jpt = tree.branch("Jet_pt").unwrap();
        let b_vi32 = tree.branch("v_i32").unwrap();
        let b_label = tree.branch("label").unwrap();
        let b_tags = tree.branch("tags").unwrap();

        // Confirm every tested codec genuinely has many baskets totaling >256 KiB so the parallel pool engages.
        assert!(
            b_x.write_basket >= 16,
            "{label}: expected >= 16 baskets for x, got {}",
            b_x.write_basket
        );
        assert!(
            on_disk_basket_bytes(b_x) >= 256 * 1024,
            "{label}: expected >= 256 KiB compressed on-disk baskets for x, got {}",
            on_disk_basket_bytes(b_x)
        );
        if !matches!(codec, Compression::None) {
            assert!(
                file.read_basket(b_x, 0).unwrap().key.compressed(),
                "{label}: expected baskets of x to be compressed on disk"
            );
        }
        assert!(
            on_disk_basket_bytes(b_label) >= 256 * 1024,
            "{label}: expected >= 256 KiB compressed on-disk baskets for label, got {}",
            on_disk_basket_bytes(b_label)
        );

        let numeric_branches = [b_x, b_k, b_vec3, b_njet, b_jpt, b_vi32];

        // Baseline: single-threaded (threads = 1).
        file.set_decompression_threads(1);
        assert_eq!(file.decompression_threads(), 1);
        let ref_single: Vec<Values> = numeric_branches
            .iter()
            .map(|b| file.read_range(b, 0, tree.entries).unwrap())
            .collect();
        let ref_bulk = file
            .read_branches(&numeric_branches, 0, tree.entries)
            .unwrap();
        assert_eq!(
            ref_bulk, ref_single,
            "{label}: read_branches must equal per-branch read_range"
        );

        let ref_partial = file
            .read_branches(&numeric_branches, 1_337, 29_999)
            .unwrap();
        let ref_strings = file.read_strings(b_label, 0, tree.entries).unwrap();
        let ref_str_vecs = file.read_string_vectors(b_tags, 0, tree.entries).unwrap();

        // Compare bit-for-bit against threads = 2, 4, 0 (auto).
        for threads in [2usize, 4, 0] {
            file.set_decompression_threads(threads);
            assert_eq!(file.decompression_threads(), threads);

            for (i, b) in numeric_branches.iter().enumerate() {
                let got = file.read_range(b, 0, tree.entries).unwrap();
                assert_eq!(
                    got, ref_single[i],
                    "{label} threads={threads} branch={}",
                    b.name
                );
            }
            let got_bulk = file
                .read_branches(&numeric_branches, 0, tree.entries)
                .unwrap();
            assert_eq!(
                got_bulk, ref_bulk,
                "{label} threads={threads} read_branches full"
            );

            let got_partial = file
                .read_branches(&numeric_branches, 1_337, 29_999)
                .unwrap();
            assert_eq!(
                got_partial, ref_partial,
                "{label} threads={threads} read_branches partial"
            );

            let got_strings = file.read_strings(b_label, 0, tree.entries).unwrap();
            assert_eq!(
                got_strings, ref_strings,
                "{label} threads={threads} read_strings"
            );

            let got_str_vecs = file.read_string_vectors(b_tags, 0, tree.entries).unwrap();
            assert_eq!(
                got_str_vecs, ref_str_vecs,
                "{label} threads={threads} read_string_vectors"
            );
        }
    }
}

#[test]
fn read_branches_coalesces_deduplicates_handles_embedded_and_edge_cases() {
    // 1. Coalescing & duplicate-branch deduplication on a multi-basket file.
    let bytes = build_large_tree_bytes(Compression::Zstd(1), 0xCAFE_BABE, 20_000);
    let f_single = RootFile::open(MemorySource(bytes.clone())).unwrap();
    let f_dup = RootFile::open(MemorySource(bytes.clone())).unwrap();
    let f_multi = RootFile::open(MemorySource(bytes)).unwrap();

    let t_s = f_single.tree("Events").unwrap();
    let t_d = f_dup.tree("Events").unwrap();
    let t_m = f_multi.tree("Events").unwrap();

    let before_s = f_single.stats();
    let one = f_single
        .read_branches(&[t_s.branch("x").unwrap()], 0, t_s.entries)
        .unwrap();
    let delta_s = f_single.stats().bytes - before_s.bytes;

    let before_d = f_dup.stats();
    let bx = t_d.branch("x").unwrap();
    let two = f_dup.read_branches(&[bx, bx], 0, t_d.entries).unwrap();
    let delta_d = f_dup.stats().bytes - before_d.bytes;
    assert_eq!(two.len(), 2);
    assert_eq!(two[0], one[0]);
    assert_eq!(two[1], one[0]);
    assert_eq!(
        delta_d, delta_s,
        "duplicate branch in read_branches should read on-disk baskets only once"
    );

    // Empty branch slice and empty entry ranges.
    assert!(f_multi.read_branches(&[], 0, 0).unwrap().is_empty());
    assert!(f_multi.read_branches(&[], 5, 10).unwrap().is_empty());
    assert!(f_multi.read_branches(&[], 10, 5).is_err());
    assert!(f_multi.read_branches(&[], -1, 0).is_err());

    let empty_vals = f_multi
        .read_branches(
            &[t_m.branch("x").unwrap(), t_m.branch("Jet_pt").unwrap()],
            100,
            100,
        )
        .unwrap();
    assert_eq!(empty_vals.len(), 2);
    assert!(empty_vals[0].is_empty() && empty_vals[0].counts.is_none());
    assert!(empty_vals[1].is_empty() && empty_vals[1].counts == Some(Vec::new()));

    // Invalid range and unsupported branch refusal.
    assert!(matches!(
        f_multi.read_branches(&[t_m.branch("x").unwrap()], -1, 5),
        Err(Error::EntryOutOfRange { .. })
    ));
    assert!(matches!(
        f_multi.read_branches(&[t_m.branch("x").unwrap()], 0, t_m.entries + 1),
        Err(Error::EntryOutOfRange { .. })
    ));
    assert!(matches!(
        f_multi.read_branches(
            &[t_m.branch("x").unwrap(), t_m.branch("label").unwrap()],
            0,
            10
        ),
        Err(Error::Unsupported(_))
    ));

    // 2. Embedded baskets + on-disk baskets mixed (`embedded_basket.root`).
    let emb_file =
        RootFile::open(LocalFile::open(fixture_path("embedded_basket.root")).unwrap()).unwrap();
    let emb_tree = emb_file.tree("Events").unwrap();
    let emb_branches: Vec<&hep_root::Branch> = emb_tree.branches.iter().collect();
    assert!(!emb_branches.is_empty());
    emb_file.set_decompression_threads(1);
    let expected: Vec<Values> = emb_branches
        .iter()
        .map(|b| emb_file.read_range(b, 0, emb_tree.entries).unwrap())
        .collect();
    for threads in [1, 2, 4, 0] {
        emb_file.set_decompression_threads(threads);
        let got = emb_file
            .read_branches(&emb_branches, 0, emb_tree.entries)
            .unwrap();
        assert_eq!(got, expected, "embedded_basket.root threads={threads}");
    }
}

#[test]
fn nested_vectors_parallel_matches_single_threaded() {
    let file = RootFile::open(LocalFile::open(fixture_path("tree_v05.root")).unwrap()).unwrap();
    let tree = file.tree_at("Events").unwrap();

    for name in ["vvf", "vvi", "vvb", "vvvi"] {
        let branch = tree.branch(name).unwrap();
        file.set_decompression_threads(1);
        let expected = file.read_nested_range(branch, 0, tree.entries).unwrap();
        for threads in [2, 4, 0] {
            file.set_decompression_threads(threads);
            let got = file.read_nested_range(branch, 0, tree.entries).unwrap();
            assert_eq!(got, expected, "tree_v05 {name} threads={threads}");
        }
    }

    // Scale up a real multi-basket nested vector branch (>256 KiB of on-disk baskets) by tiling
    // `vvf`'s real ROOT-written on-disk compressed baskets so `read_nested_range` genuinely engages
    // the parallel worker pool.
    let base = tree.branch("vvf").unwrap();
    let n_src = base.write_basket as usize;
    assert!(n_src >= 2);
    let src_bytes: usize = base.basket_bytes[..n_src].iter().map(|&b| b as usize).sum();
    let repeats = (260 * 1024usize).div_ceil(src_bytes.max(1));

    let mut scaled = base.clone();
    scaled.basket_bytes.clear();
    scaled.basket_seek.clear();
    scaled.basket_entry.clear();
    scaled.embedded_baskets.clear();
    let mut cursor = 0i64;
    for _ in 0..repeats {
        for i in 0..n_src {
            let count = base.basket_entry[i + 1] - base.basket_entry[i];
            scaled.basket_bytes.push(base.basket_bytes[i]);
            scaled.basket_seek.push(base.basket_seek[i]);
            scaled.basket_entry.push(cursor);
            cursor += count;
        }
    }
    scaled.basket_entry.push(cursor);
    scaled.write_basket = scaled.basket_seek.len() as i32;
    scaled.entries = cursor;
    assert!(on_disk_basket_bytes(&scaled) >= 256 * 1024);

    file.set_decompression_threads(1);
    let expected_scaled = file.read_nested_range(&scaled, 0, scaled.entries).unwrap();
    for threads in [2, 4, 0] {
        file.set_decompression_threads(threads);
        let got = file.read_nested_range(&scaled, 0, scaled.entries).unwrap();
        assert_eq!(
            got, expected_scaled,
            "scaled nested vector threads={threads}"
        );
    }
}

#[test]
fn rntuple_parallel_decompression_and_read_fields_match_single_threaded() {
    let codecs = [
        ("zlib", Compression::Zlib(1)),
        ("lz4", Compression::Lz4(1)),
        ("zstd", Compression::Zstd(1)),
    ];

    for (label, codec) in codecs {
        let entries = 60_000usize;
        let bytes = build_large_rntuple_bytes(codec, true, 0xFACE_B00C, entries);
        let file = RootFile::open(MemorySource(bytes)).unwrap();
        let nt = file.rntuple_at("events").unwrap();
        assert_eq!(nt.entries, entries as u64);
        assert!(
            nt.clusters.len() >= 3,
            "{label}: expected multi-cluster RNTuple, got {}",
            nt.clusters.len()
        );

        let x_col = nt.field("x").unwrap().columns[0];
        let x_bytes = on_disk_column_bytes(&nt, x_col);
        assert!(
            x_bytes >= 256 * 1024,
            "{label}: expected >= 256 KiB compressed pages for x, got {x_bytes}"
        );
        let first_page = nt.clusters[0].pages(x_col)[0];
        assert!(
            first_page.locator.size < first_page.elements as u64 * 8,
            "{label}: expected RNTuple pages of x to be compressed on disk"
        );

        let paths = [
            "x",
            "k",
            "flag",
            "label",
            "jets",
            "jets._0.pt",
            "jets._0.eta",
            "opt",
        ];

        file.set_decompression_threads(1);
        let ref_individual: Vec<FieldData> = paths
            .iter()
            .map(|p| file.read_field(&nt, p, 0, nt.entries).unwrap())
            .collect();
        let ref_multi = file.read_fields(&nt, &paths, 0, nt.entries).unwrap();
        assert_eq!(
            ref_multi, ref_individual,
            "{label}: read_fields must match per-field read_field"
        );

        let ref_partial = file.read_fields(&nt, &paths, 11_500, 25_250).unwrap();

        for threads in [2usize, 4, 0] {
            file.set_decompression_threads(threads);
            for (i, p) in paths.iter().enumerate() {
                let got = file.read_field(&nt, p, 0, nt.entries).unwrap();
                assert_eq!(
                    got, ref_individual[i],
                    "{label} threads={threads} field={p}"
                );
            }
            let got_multi = file.read_fields(&nt, &paths, 0, nt.entries).unwrap();
            assert_eq!(
                got_multi, ref_multi,
                "{label} threads={threads} read_fields full"
            );

            let got_partial = file.read_fields(&nt, &paths, 11_500, 25_250).unwrap();
            assert_eq!(
                got_partial, ref_partial,
                "{label} threads={threads} read_fields partial"
            );
        }
    }

    // Verify read_fields edge cases and shared-page deduplication.
    let bytes = build_large_rntuple_bytes(Compression::Zstd(1), true, 0x7777, 12_000);
    let f1 = RootFile::open(MemorySource(bytes.clone())).unwrap();
    let f2 = RootFile::open(MemorySource(bytes)).unwrap();
    let nt1 = f1.rntuple_at("events").unwrap();
    let nt2 = f2.rntuple_at("events").unwrap();

    let b1 = f1.stats().bytes;
    let single = f1.read_fields(&nt1, &["x"], 0, nt1.entries).unwrap();
    let d1 = f1.stats().bytes - b1;

    let b2 = f2.stats().bytes;
    let dup = f2.read_fields(&nt2, &["x", "x"], 0, nt2.entries).unwrap();
    let d2 = f2.stats().bytes - b2;
    assert_eq!(dup[0], single[0]);
    assert_eq!(dup[1], single[0]);
    assert_eq!(
        d2, d1,
        "duplicate field path in read_fields should fetch pages only once"
    );

    assert!(f1
        .read_fields(&nt1, &[], 0, nt1.entries)
        .unwrap()
        .is_empty());
    let empty = f1.read_fields(&nt1, &["x", "jets._0.pt"], 5, 5).unwrap();
    assert_eq!(empty.len(), 2);
    assert!(empty[0].is_empty() && empty[1].is_empty());
    assert!(matches!(
        f1.read_fields(&nt1, &["no_such_field"], 0, 1),
        Err(Error::KeyNotFound(_))
    ));
    assert!(matches!(
        f1.read_fields(&nt1, &["x"], 10, 5),
        Err(Error::EntryOutOfRange { .. })
    ));
    assert!(matches!(
        f1.read_fields(&nt1, &[], 0, nt1.entries + 1),
        Err(Error::EntryOutOfRange { .. })
    ));
}

#[test]
fn tree_chain_and_rntuple_chain_parallel_and_thread_propagation() {
    // --- TreeChain ---
    let t_sources = vec![
        MemorySource(build_large_tree_bytes(Compression::Zlib(1), 101, 18_000)),
        MemorySource(build_large_tree_bytes(Compression::Lz4(1), 202, 18_000)),
        MemorySource(build_large_tree_bytes(Compression::Zstd(1), 303, 18_000)),
    ];
    let chain = TreeChain::open(t_sources, "Events").unwrap();
    assert_eq!(chain.decompression_threads(), 0);
    assert!(chain.files().iter().all(|f| f.decompression_threads() == 0));

    chain.set_decompression_threads(1);
    assert_eq!(chain.decompression_threads(), 1);
    assert!(chain.files().iter().all(|f| f.decompression_threads() == 1));

    let ref_x = chain.read_range("x", 0, chain.entries()).unwrap();
    let ref_jpt = chain.read_range("Jet_pt", 5_000, 48_000).unwrap();
    let ref_lbl = chain.read_strings("label", 0, chain.entries()).unwrap();

    for threads in [2usize, 4, 0] {
        chain.set_decompression_threads(threads);
        assert_eq!(chain.decompression_threads(), threads);
        assert!(chain
            .files()
            .iter()
            .all(|f| f.decompression_threads() == threads));

        assert_eq!(chain.read_range("x", 0, chain.entries()).unwrap(), ref_x);
        assert_eq!(chain.read_range("Jet_pt", 5_000, 48_000).unwrap(), ref_jpt);
        assert_eq!(
            chain.read_strings("label", 0, chain.entries()).unwrap(),
            ref_lbl
        );
    }

    // Empty TreeChain thread propagation.
    let empty_tc = TreeChain::<MemorySource>::from_files(vec![], "Events").unwrap();
    assert_eq!(empty_tc.decompression_threads(), 0);
    empty_tc.set_decompression_threads(4);
    assert_eq!(empty_tc.decompression_threads(), 4);

    // --- RNTupleChain ---
    let n_sources = vec![
        MemorySource(build_large_rntuple_bytes(
            Compression::Zlib(1),
            true,
            404,
            15_000,
        )),
        MemorySource(build_large_rntuple_bytes(
            Compression::Lz4(1),
            true,
            505,
            15_000,
        )),
        MemorySource(build_large_rntuple_bytes(
            Compression::Zstd(1),
            true,
            606,
            15_000,
        )),
    ];
    let nt_chain = RNTupleChain::open(n_sources, "events").unwrap();
    assert_eq!(nt_chain.decompression_threads(), 0);
    assert!(nt_chain
        .files()
        .iter()
        .all(|f| f.decompression_threads() == 0));

    nt_chain.set_decompression_threads(1);
    assert_eq!(nt_chain.decompression_threads(), 1);
    assert!(nt_chain
        .files()
        .iter()
        .all(|f| f.decompression_threads() == 1));

    let ref_nt_x = nt_chain.read_field("x", 0, nt_chain.entries()).unwrap();
    let ref_nt_jets = nt_chain.read_field("jets._0.pt", 4_000, 41_000).unwrap();
    let ref_nt_lbl = nt_chain.read_field("label", 0, nt_chain.entries()).unwrap();

    for threads in [2usize, 4, 0] {
        nt_chain.set_decompression_threads(threads);
        assert_eq!(nt_chain.decompression_threads(), threads);
        assert!(nt_chain
            .files()
            .iter()
            .all(|f| f.decompression_threads() == threads));

        assert_eq!(
            nt_chain.read_field("x", 0, nt_chain.entries()).unwrap(),
            ref_nt_x
        );
        assert_eq!(
            nt_chain.read_field("jets._0.pt", 4_000, 41_000).unwrap(),
            ref_nt_jets
        );
        assert_eq!(
            nt_chain.read_field("label", 0, nt_chain.entries()).unwrap(),
            ref_nt_lbl
        );
    }

    // Empty RNTupleChain thread propagation.
    let empty_nc = RNTupleChain::<MemorySource>::from_files(vec![], "events").unwrap();
    assert_eq!(empty_nc.decompression_threads(), 0);
    empty_nc.set_decompression_threads(3);
    assert_eq!(empty_nc.decompression_threads(), 3);
}

#[test]
fn corrupt_basket_returns_deterministic_first_error_under_multithreading() {
    let mut bytes = build_large_tree_bytes(Compression::Zstd(1), 0xDEAD_BEEF, 60_000);
    let probe = RootFile::open(MemorySource(bytes.clone())).unwrap();
    let tree = probe.tree("Events").unwrap();
    let bx = tree.branch("x").unwrap();
    assert!(bx.write_basket >= 14);
    assert!(on_disk_basket_bytes(bx) >= 256 * 1024);
    assert!(probe.read_basket(bx, 3).unwrap().key.compressed());
    assert!(probe.read_basket(bx, 11).unwrap().key.compressed());

    // Corrupt TWO distinct baskets (index 3 and index 11): basket 3 MUST always be reported first.
    for &idx in &[3usize, 11usize] {
        let seek = bx.basket_seek[idx] as usize;
        let nbytes = bx.basket_bytes[idx] as usize;
        let payload_offset = seek + nbytes - 16;
        for b in &mut bytes[payload_offset..payload_offset + 12] {
            *b ^= 0xFF;
        }
    }

    let file = RootFile::open(MemorySource(bytes)).unwrap();
    let tree = file.tree("Events").unwrap();
    let bx = tree.branch("x").unwrap();
    let bk = tree.branch("k").unwrap();

    file.set_decompression_threads(1);
    let seq_err = file
        .read_range(bx, 0, tree.entries)
        .unwrap_err()
        .to_string();
    assert!(
        seq_err.contains("basket 3"),
        "expected error in basket 3, got: {seq_err}"
    );
    let seq_bulk_err = file
        .read_branches(&[bx, bk], 0, tree.entries)
        .unwrap_err()
        .to_string();
    assert_eq!(seq_bulk_err, seq_err);

    // Repeat across thread counts and iterations to catch any non-determinism.
    for threads in [2usize, 4, 8, 0] {
        file.set_decompression_threads(threads);
        for _ in 0..8 {
            let par_err = file
                .read_range(bx, 0, tree.entries)
                .unwrap_err()
                .to_string();
            assert_eq!(
                par_err, seq_err,
                "non-deterministic error for threads={threads}"
            );

            let par_bulk_err = file
                .read_branches(&[bx, bk], 0, tree.entries)
                .unwrap_err()
                .to_string();
            assert_eq!(
                par_bulk_err, seq_bulk_err,
                "non-deterministic bulk error for threads={threads}"
            );
        }
    }
}

#[test]
fn corrupt_rntuple_page_returns_deterministic_first_error_under_multithreading() {
    // Case 1: XXH3-64 checksum mismatch on two pages (page 2 and page 9 of column x in cluster 0).
    {
        let mut bytes = build_large_rntuple_bytes(Compression::Zstd(1), true, 0x1111_2222, 60_000);
        let probe = RootFile::open(MemorySource(bytes.clone())).unwrap();
        let nt = probe.rntuple_at("events").unwrap();
        let x_col = nt.field("x").unwrap().columns[0];
        let pages = nt.clusters[0].pages(x_col);
        assert!(
            pages.len() >= 6,
            "expected >= 6 pages in cluster 0, got {}",
            pages.len()
        );
        assert!(on_disk_column_bytes(&nt, x_col) >= 256 * 1024);

        // Corrupt page 2 in cluster 0 AND page 1 in cluster 1.
        let p_first = nt.clusters[0].pages(x_col)[2];
        let p_later = nt.clusters[1].pages(x_col)[1];
        for p in [p_first, p_later] {
            let off = p.locator.offset as usize + (p.locator.size as usize / 2);
            bytes[off] ^= 0xAA;
        }

        let file = RootFile::open(MemorySource(bytes)).unwrap();
        let nt = file.rntuple_at("events").unwrap();

        file.set_decompression_threads(1);
        let seq_err = file
            .read_field(&nt, "x", 0, nt.entries)
            .unwrap_err()
            .to_string();
        assert!(
            seq_err.contains("page 2") && seq_err.contains("cluster 0"),
            "expected checksum error on page 2 in cluster 0, got: {seq_err}"
        );
        let seq_multi_err = file
            .read_fields(&nt, &["x", "k"], 0, nt.entries)
            .unwrap_err()
            .to_string();
        assert_eq!(seq_multi_err, seq_err);

        for threads in [2usize, 4, 8, 0] {
            file.set_decompression_threads(threads);
            for _ in 0..8 {
                let par_err = file
                    .read_field(&nt, "x", 0, nt.entries)
                    .unwrap_err()
                    .to_string();
                assert_eq!(
                    par_err, seq_err,
                    "non-deterministic checksum error for threads={threads}"
                );

                let par_multi_err = file
                    .read_fields(&nt, &["x", "k"], 0, nt.entries)
                    .unwrap_err()
                    .to_string();
                assert_eq!(
                    par_multi_err, seq_multi_err,
                    "non-deterministic multi-field error for threads={threads}"
                );
            }
        }
    }

    // Case 2: Decompression failure without checksums on two compressed pages.
    {
        let mut bytes = build_large_rntuple_bytes(Compression::Zlib(1), false, 0x3333_4444, 60_000);
        let probe = RootFile::open(MemorySource(bytes.clone())).unwrap();
        let nt = probe.rntuple_at("events").unwrap();
        let x_col = nt.field("x").unwrap().columns[0];
        assert!(nt.clusters.len() >= 3);
        assert!(on_disk_column_bytes(&nt, x_col) >= 256 * 1024);

        // Corrupt compressed payload inside cluster 0 page 3 and cluster 2 page 0.
        let p_first = nt.clusters[0].pages(x_col)[3];
        let p_later = nt.clusters[2].pages(x_col)[0];
        for p in [p_first, p_later] {
            let start = p.locator.offset as usize + 12;
            let end = (start + 16).min(p.locator.offset as usize + p.locator.size as usize);
            for b in &mut bytes[start..end] {
                *b ^= 0xFF;
            }
        }

        let file = RootFile::open(MemorySource(bytes)).unwrap();
        let nt = file.rntuple_at("events").unwrap();

        file.set_decompression_threads(1);
        let seq_err = file
            .read_field(&nt, "x", 0, nt.entries)
            .unwrap_err()
            .to_string();
        assert!(
            seq_err.contains("page 3") && seq_err.contains("cluster 0"),
            "expected decompression error on page 3 in cluster 0, got: {seq_err}"
        );

        for threads in [2usize, 4, 8, 0] {
            file.set_decompression_threads(threads);
            for _ in 0..8 {
                let par_err = file
                    .read_field(&nt, "x", 0, nt.entries)
                    .unwrap_err()
                    .to_string();
                assert_eq!(
                    par_err, seq_err,
                    "non-deterministic decompression error for threads={threads}"
                );
            }
        }
    }
}
