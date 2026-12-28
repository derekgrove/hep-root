//! Comprehensive pure-Rust tests for streaming `TTree` / `TreeChain` → Format 1.0 `ROOT::RNTuple`
//! conversion (`src/convert.rs`).

use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use hep_root::columns::{self, Kind, Shape};
use hep_root::convert::{
    chain_to_rntuple, chain_to_rntuple_file, infer_rntuple_schema, tree_to_rntuple,
    tree_to_rntuple_file, ConvertOptions, ConvertReport, JaggedContainer, UnsupportedBranchPolicy,
};
use hep_root::rntuple::{FieldData, FieldSpec, RNTuple};
use hep_root::source::MemorySource;
use hep_root::write::{
    BranchKind, BranchSpec, Column, Compression, Directory, FileWriter, Options, Tree as WriteTree,
};
use hep_root::{ByteSource, Error, LocalFile, RootFile, Tree, TreeChain};

static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

fn fixture_path(name: &str) -> PathBuf {
    PathBuf::from(format!(
        "{}/tests/vectors/{name}",
        env!("CARGO_MANIFEST_DIR")
    ))
}

fn open_fixture(name: &str) -> RootFile<LocalFile> {
    RootFile::open(LocalFile::open(fixture_path(name)).unwrap()).unwrap()
}

fn open_bytes(bytes: Vec<u8>) -> RootFile<MemorySource> {
    RootFile::open(MemorySource(bytes)).unwrap()
}

fn temp_root_path(tag: &str) -> PathBuf {
    let n = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    std::env::temp_dir().join(format!("hep_root_convert_{tag}_{pid}_{n}.root"))
}

struct TempFileGuard(PathBuf);

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// Convert `tree_path` from `src` into an in-memory `FileWriter` and open the result.
fn convert_in_memory<S: ByteSource>(
    src: &RootFile<S>,
    tree_path: &str,
    dir: &str,
    ntuple_name: Option<&str>,
    options: &ConvertOptions,
) -> (RootFile<MemorySource>, ConvertReport, Vec<u8>) {
    let mut fw = FileWriter::new(
        Cursor::new(Vec::new()),
        "converted.root",
        &options.write_options,
    )
    .unwrap();
    let report = tree_to_rntuple(src, tree_path, &mut fw, dir, ntuple_name, options).unwrap();
    let bytes = fw.finish().unwrap().into_inner();
    let dst = open_bytes(bytes.clone());
    (dst, report, bytes)
}

/// Reconstruct the expected nested `FieldData` from a `NestedValues` read from `TTree`.
fn nested_to_expected(nv: hep_root::NestedValues) -> FieldData {
    let depth = nv.depth();
    let mut data = FieldData::Values(hep_root::Values {
        kind: nv.kind,
        bytes: nv.bytes,
        counts: None,
    });
    for level in (0..depth).rev() {
        let offsets = nv.offsets[level].iter().map(|&o| o as u64).collect();
        data = FieldData::Collection {
            offsets,
            items: Box::new(data),
        };
    }
    data
}

/// Reconstruct expected `FieldData::Strings` from `Vec<String>`.
fn strings_to_expected(rows: Vec<String>) -> FieldData {
    let mut offsets = Vec::with_capacity(rows.len() + 1);
    let mut bytes = Vec::new();
    offsets.push(0u64);
    for s in rows {
        bytes.extend_from_slice(s.as_bytes());
        offsets.push(bytes.len() as u64);
    }
    FieldData::Strings { offsets, bytes }
}

/// Reconstruct expected `FieldData::Collection { items: Strings }` from `Vec<Vec<String>>`.
fn string_vecs_to_expected(rows: Vec<Vec<String>>) -> FieldData {
    let mut vec_offsets = Vec::with_capacity(rows.len() + 1);
    let mut str_offsets = Vec::new();
    let mut bytes = Vec::new();
    vec_offsets.push(0u64);
    str_offsets.push(0u64);
    let mut total = 0u64;
    for row in rows {
        total += row.len() as u64;
        vec_offsets.push(total);
        for s in row {
            bytes.extend_from_slice(s.as_bytes());
            str_offsets.push(bytes.len() as u64);
        }
    }
    FieldData::Collection {
        offsets: vec_offsets,
        items: Box::new(FieldData::Strings {
            offsets: str_offsets,
            bytes,
        }),
    }
}

/// Verify that every converted field in `nt` matches the corresponding branch of `src_tree` bit-for-bit.
fn assert_tree_matches_rntuple<S1: ByteSource, S2: ByteSource>(
    src_file: &RootFile<S1>,
    src_tree: &Tree,
    dst_file: &RootFile<S2>,
    nt: &RNTuple,
    branch_to_field: &[(&str, &str)],
) {
    assert_eq!(nt.entries, src_tree.entries as u64, "entry count mismatch");
    let inv = columns::inventory(src_tree);
    let walk = src_tree.walk();

    for &(branch_path, field_name) in branch_to_field {
        let branch = src_tree
            .branch(branch_path)
            .unwrap_or_else(|| panic!("source branch {branch_path:?} missing"));
        let idx = walk
            .iter()
            .position(|(_, b)| std::ptr::eq(*b, branch))
            .unwrap();
        let shape = &inv[idx].shape;
        let got = dst_file
            .read_field(nt, field_name, 0, nt.entries)
            .unwrap_or_else(|e| panic!("failed reading RNTuple field {field_name:?}: {e}"));

        let n = src_tree.entries;
        match shape {
            Shape::Scalar => {
                let vals = src_file.read_range(branch, 0, n).unwrap();
                let want = FieldData::Values(hep_root::Values {
                    kind: vals.kind,
                    bytes: vals.bytes,
                    counts: None,
                });
                assert_eq!(
                    got, want,
                    "scalar mismatch for {branch_path} -> {field_name}"
                );
            }
            Shape::Fixed(size) => {
                let vals = src_file.read_range(branch, 0, n).unwrap();
                let want = FieldData::Array {
                    size: *size,
                    items: Box::new(FieldData::Values(hep_root::Values {
                        kind: vals.kind,
                        bytes: vals.bytes,
                        counts: None,
                    })),
                };
                assert_eq!(
                    got, want,
                    "fixed array mismatch for {branch_path} -> {field_name}"
                );
            }
            Shape::Jagged { .. } | Shape::Vector(_) => {
                let vals = src_file.read_range(branch, 0, n).unwrap();
                let counts = vals.counts.expect("jagged/vector counts");
                let mut offsets = vec![0u64];
                let mut acc = 0u64;
                for c in counts {
                    acc += c as u64;
                    offsets.push(acc);
                }
                let want = FieldData::Collection {
                    offsets,
                    items: Box::new(FieldData::Values(hep_root::Values {
                        kind: vals.kind,
                        bytes: vals.bytes,
                        counts: None,
                    })),
                };
                assert_eq!(
                    got, want,
                    "jagged/vector mismatch for {branch_path} -> {field_name}"
                );
            }
            Shape::JaggedFixed { len, .. } => {
                let vals = src_file.read_range(branch, 0, n).unwrap();
                let counts = vals.counts.expect("jagged fixed counts");
                let mut offsets = vec![0u64];
                let mut acc = 0u64;
                for c in counts {
                    assert_eq!(c % *len, 0);
                    acc += (c / *len) as u64;
                    offsets.push(acc);
                }
                let want = FieldData::Collection {
                    offsets,
                    items: Box::new(FieldData::Array {
                        size: *len,
                        items: Box::new(FieldData::Values(hep_root::Values {
                            kind: vals.kind,
                            bytes: vals.bytes,
                            counts: None,
                        })),
                    }),
                };
                assert_eq!(
                    got, want,
                    "jagged fixed mismatch for {branch_path} -> {field_name}"
                );
            }
            Shape::NestedVector { .. } => {
                let nv = src_file.read_nested_range(branch, 0, n).unwrap();
                let want = nested_to_expected(nv);
                assert_eq!(
                    got, want,
                    "nested vector mismatch for {branch_path} -> {field_name}"
                );
            }
            Shape::String => {
                let rows = src_file.read_strings(branch, 0, n).unwrap();
                let want = strings_to_expected(rows);
                assert_eq!(
                    got, want,
                    "string mismatch for {branch_path} -> {field_name}"
                );
            }
            Shape::VectorString => {
                let rows = src_file.read_string_vectors(branch, 0, n).unwrap();
                let want = string_vecs_to_expected(rows);
                assert_eq!(
                    got, want,
                    "string vector mismatch for {branch_path} -> {field_name}"
                );
            }
            other => panic!("unexpected shape {other:?} for {branch_path}"),
        }
    }
}

// ===========================================================================
// 1. Committed real ROOT/uproot fixtures: exact value-by-value round-trips
// ===========================================================================

#[test]
fn convert_tree_v05_nested_vectors_strings_packed_floats_and_split_branches() {
    let src = open_fixture("tree_v05.root");
    let tree = src.tree_at("Events").unwrap();

    // Small batch_entries (3) and cluster_entries (4) on 10 entries -> 3 clusters (4, 4, 2)
    let opts = ConvertOptions::default()
        .with_batch_entries(3)
        .with_cluster_entries(4)
        .with_page_size(128);

    let (schema, inferred_fields, inferred_skipped) =
        infer_rntuple_schema(&src, &tree, &opts).unwrap();
    assert!(
        inferred_skipped.is_empty(),
        "tree_v05 should skip nothing: {inferred_skipped:?}"
    );
    assert_eq!(schema.description, tree.title);
    assert_eq!(schema.fields.len(), inferred_fields.len());

    let (dst, report, _) = convert_in_memory(&src, "Events", "", None, &opts);
    assert_eq!(report.entries, 10);
    assert_eq!(report.clusters, 3);
    assert!(report.branches_skipped.is_empty());
    assert_eq!(report.fields_converted, inferred_fields);

    let nt = dst.rntuple_at("Events").unwrap();
    assert_eq!(nt.entries, 10);
    assert_eq!(nt.clusters.len(), 3);
    assert_eq!(
        nt.clusters.iter().map(|c| c.entries).collect::<Vec<_>>(),
        vec![4, 4, 2]
    );
    assert_eq!(nt.description, tree.title);

    // Every leaf branch of tree_v05.root, including split struct ps/*, split collection items/*,
    // nested vectors (depth 2 & 3), scalar/vector strings (with embedded NULs & Unicode), and flat Float16/Double32.
    let pairs: &[(&str, &str)] = &[
        ("vvf", "vvf"),
        ("vvi", "vvi"),
        ("vvb", "vvb"),
        ("vvvi", "vvvi"),
        ("s_std", "s_std"),
        ("s_tstr", "s_tstr"),
        ("s_cstr", "s_cstr"),
        ("vs_std", "vs_std"),
        ("vs_tstr", "vs_tstr"),
        ("f16_plain", "f16_plain"),
        ("f16_range12", "f16_range12"),
        ("f16_pi", "f16_pi"),
        ("f16_trunc10", "f16_trunc10"),
        ("f16_trunc15", "f16_trunc15"),
        ("d32_plain", "d32_plain"),
        ("d32_range16", "d32_range16"),
        ("d32_range32", "d32_range32"),
        ("d32_twopi", "d32_twopi"),
        ("d32_trunc14", "d32_trunc14"),
        ("d32_trunc15", "d32_trunc15"),
        ("d32_arr[2]", "d32_arr[2]"),
        ("items", "items"),
        ("items.pt", "items_pt"),
        ("items.plain_f16", "items_plain_f16"),
        ("items.eta", "items_eta"),
        ("items.phi", "items_phi"),
        ("items.pair_d32[2]", "items_pair_d32[2]"),
        ("leaf_f16_plain", "leaf_f16_plain"),
        ("leaf_f16_range", "leaf_f16_range"),
        ("leaf_d32_plain", "leaf_d32_plain"),
        ("leaf_d32_range", "leaf_d32_range"),
        ("idx", "idx"),
    ];
    assert_eq!(report.fields_converted.len(), pairs.len());
    assert_tree_matches_rntuple(&src, &tree, &dst, &nt, pairs);

    // Check RVec container mode on tree_v05.root
    let rvec_opts = ConvertOptions::default()
        .with_jagged_container(JaggedContainer::RVec)
        .with_description("custom description");
    let (dst_rv, report_rv, _) =
        convert_in_memory(&src, "Events", "sub", Some("EventsRVec"), &rvec_opts);
    assert_eq!(report_rv.entries, 10);
    assert_eq!(report_rv.clusters, 1);
    let nt_rv = dst_rv.rntuple_at("sub/EventsRVec").unwrap();
    assert_eq!(nt_rv.description, "custom description");
    assert_eq!(
        nt_rv.field("items_pt").unwrap().type_name,
        "ROOT::VecOps::RVec<float>"
    );
    assert_eq!(
        nt_rv.field("items_pair_d32[2]").unwrap().type_name,
        "ROOT::VecOps::RVec<std::array<double,2>>"
    );
    // Nested numeric vectors and string vectors use std::vector
    assert_eq!(
        nt_rv.field("vvf").unwrap().type_name,
        "std::vector<std::vector<float>>"
    );
    assert_eq!(
        nt_rv.field("vs_std").unwrap().type_name,
        "std::vector<std::string>"
    );
    assert_tree_matches_rntuple(&src, &tree, &dst_rv, &nt_rv, pairs);
}

#[test]
fn convert_stl_vectors_all_eleven_kinds_and_nested_dir() {
    let src = open_fixture("stl_vectors.root");
    let tree = src.tree_at("ntuple/Events").unwrap();

    let opts = ConvertOptions::default()
        .with_batch_entries(2)
        .with_cluster_entries(3);
    let (dst, report, _) =
        convert_in_memory(&src, "ntuple/Events", "converted/ntuple", None, &opts);
    assert_eq!(report.entries, 6);
    assert_eq!(report.clusters, 2);
    assert!(report.branches_skipped.is_empty());

    let nt = dst.rntuple_at("converted/ntuple/Events").unwrap();
    assert_eq!(nt.clusters.len(), 2);
    let pairs: Vec<(&str, &str)> = report
        .fields_converted
        .iter()
        .map(|n| (n.as_str(), n.as_str()))
        .collect();
    assert_eq!(pairs.len(), 20);
    assert_tree_matches_rntuple(&src, &tree, &dst, &nt, &pairs);

    // Check RVec mode converts all 1D vector<T> and counted jagged c_pt[nC] to RVec<T>
    let rvec_opts = ConvertOptions::default().with_jagged_container(JaggedContainer::RVec);
    let (schema, _, _) = infer_rntuple_schema(&src, &tree, &rvec_opts).unwrap();
    let spec_of = |name: &str| {
        schema
            .fields
            .iter()
            .find(|(n, _)| n == name)
            .unwrap()
            .1
            .clone()
    };
    assert_eq!(spec_of("jet_pt"), FieldSpec::rvec(FieldSpec::F32));
    assert_eq!(spec_of("mu_tight"), FieldSpec::rvec(FieldSpec::Bool));
    assert_eq!(spec_of("i8"), FieldSpec::rvec(FieldSpec::I8));
    assert_eq!(spec_of("u8"), FieldSpec::rvec(FieldSpec::U8));
    assert_eq!(spec_of("c_pt"), FieldSpec::rvec(FieldSpec::F32));
    assert_eq!(spec_of("pv"), FieldSpec::array(3, FieldSpec::F32));
    assert_eq!(
        spec_of("jet_const"),
        FieldSpec::vector(FieldSpec::vector(FieldSpec::F32))
    );
    assert_eq!(spec_of("label"), FieldSpec::String);
    assert_eq!(spec_of("tags"), FieldSpec::vector(FieldSpec::String));
}

#[test]
fn convert_scalar_strings_preserves_unicode_long_and_embedded_nuls() {
    let src = open_fixture("scalar_strings.root");
    let tree = src.tree_at("MetaData").unwrap();
    let opts = ConvertOptions::default()
        .with_batch_entries(2)
        .with_cluster_entries(2);
    let (dst, report, _) = convert_in_memory(&src, "MetaData", "", None, &opts);
    assert_eq!(report.entries, 5);
    assert_eq!(report.clusters, 3);
    assert_eq!(report.fields_converted, vec!["text", "title", "tags"]);

    let nt = dst.rntuple_at("MetaData").unwrap();
    assert_tree_matches_rntuple(
        &src,
        &tree,
        &dst,
        &nt,
        &[("text", "text"), ("title", "title"), ("tags", "tags")],
    );
}

#[test]
fn convert_uproot_flat_and_multiple_trees_into_one_file_writer() {
    let src = open_fixture("uproot_flat.root");
    let t_analysis = src.tree_at("analysis").unwrap();
    let t_events = src.tree_at("ntuple/Events").unwrap();

    let opts = ConvertOptions::default().with_jagged_container(JaggedContainer::RVec);
    let mut fw =
        FileWriter::new(Cursor::new(Vec::new()), "multi.root", &opts.write_options).unwrap();
    let r1 = tree_to_rntuple(&src, "analysis", &mut fw, "", None, &opts).unwrap();
    let r2 = tree_to_rntuple(
        &src,
        "ntuple/Events",
        &mut fw,
        "ntuple",
        Some("EventsNT"),
        &opts,
    )
    .unwrap();
    let bytes = fw.finish().unwrap().into_inner();
    let dst = open_bytes(bytes);

    assert_eq!(r1.entries, 5);
    assert_eq!(r2.entries, 4);

    let nt1 = dst.rntuple_at("analysis").unwrap();
    let pairs1: Vec<(&str, &str)> = r1
        .fields_converted
        .iter()
        .map(|s| (s.as_str(), s.as_str()))
        .collect();
    assert_tree_matches_rntuple(&src, &t_analysis, &dst, &nt1, &pairs1);

    let nt2 = dst.rntuple_at("ntuple/EventsNT").unwrap();
    let pairs2: Vec<(&str, &str)> = r2
        .fields_converted
        .iter()
        .map(|s| (s.as_str(), s.as_str()))
        .collect();
    assert_tree_matches_rntuple(&src, &t_events, &dst, &nt2, &pairs2);
}

#[test]
fn convert_codecs_lz4_all_four_output_codecs_and_empty_tree() {
    let src = open_fixture("codecs-lz4.root");
    let tree = src.tree_at("Events").unwrap();
    let empty_tree = src.tree_at("Empty").unwrap();

    for codec in [
        Compression::None,
        Compression::Zlib(4),
        Compression::Lz4(4),
        Compression::Zstd(3),
    ] {
        let opts = ConvertOptions::default()
            .with_compression(codec)
            .with_batch_entries(3)
            .with_cluster_entries(3);
        let (dst, report, _) = convert_in_memory(&src, "Events", "", None, &opts);
        assert_eq!(report.entries, 7, "{codec:?}");
        assert_eq!(report.clusters, 3, "{codec:?}");
        assert!(report.branches_skipped.is_empty());

        let nt = dst.rntuple_at("Events").unwrap();
        assert_eq!(nt.clusters.len(), 3);
        let pairs: Vec<(&str, &str)> = report
            .fields_converted
            .iter()
            .map(|s| (s.as_str(), s.as_str()))
            .collect();
        assert_tree_matches_rntuple(&src, &tree, &dst, &nt, &pairs);
    }

    // Empty tree (0 entries) must produce a valid 0-entry Format 1.0 RNTuple
    let opts = ConvertOptions::default();
    let (dst, report, _) = convert_in_memory(&src, "Empty", "", None, &opts);
    assert_eq!(report.entries, 0);
    assert_eq!(report.clusters, 0);
    assert_eq!(report.fields_converted, vec!["x", "nlist", "list"]);
    let nt = dst.rntuple_at("Empty").unwrap();
    assert_eq!(nt.entries, 0);
    assert!(nt.clusters.is_empty());
    assert_tree_matches_rntuple(
        &src,
        &empty_tree,
        &dst,
        &nt,
        &[("x", "x"), ("nlist", "nlist"), ("list", "list")],
    );
}

#[test]
fn convert_embedded_basket_multi_cluster_multi_page_and_file_helper() {
    let input = fixture_path("embedded_basket.root");
    let output = temp_root_path("embedded");
    let _guard = TempFileGuard(output.clone());

    let mut write_opts = Options::default();
    write_opts.time = Some(1_795_700_525);
    write_opts.uuid = Some([0x42; 16]);
    write_opts.large_file_threshold = 4096; // force 64-bit TFile auto-upgrade

    let opts = ConvertOptions::default()
        .with_compression(Compression::Zlib(3))
        .with_batch_entries(17)
        .with_cluster_entries(23)
        .with_page_size(256)
        .with_write_options(write_opts);

    let report =
        tree_to_rntuple_file(&input, "Events", &output, Some("EventsConverted"), &opts).unwrap();
    assert_eq!(report.entries, 100);
    assert_eq!(report.clusters, 5); // 23 + 23 + 23 + 23 + 8
    assert_eq!(report.fields_converted, vec!["x", "n", "pt", "xyz", "ids"]);

    let src = RootFile::open(LocalFile::open(&input).unwrap()).unwrap();
    let tree = src.tree_at("Events").unwrap();
    let dst = RootFile::open(LocalFile::open(&output).unwrap()).unwrap();
    assert_eq!(dst.header().uuid, [0x42; 16]);
    let nt = dst.rntuple_at("EventsConverted").unwrap();
    assert_eq!(nt.clusters.len(), 5);
    assert_eq!(
        nt.clusters.iter().map(|c| c.entries).collect::<Vec<_>>(),
        vec![23, 23, 23, 23, 8]
    );
    assert_tree_matches_rntuple(
        &src,
        &tree,
        &dst,
        &nt,
        &[
            ("x", "x"),
            ("n", "n"),
            ("pt", "pt"),
            ("xyz", "xyz"),
            ("ids", "ids"),
        ],
    );
}

// ===========================================================================
// 2. Branch subset selection, UnsupportedBranchPolicy, and collision handling
// ===========================================================================

#[test]
fn branch_subset_preserves_order_and_handles_missing_and_duplicates() {
    let src = open_fixture("tree_v05.root");
    let tree = src.tree_at("Events").unwrap();

    // Subset in custom order, mixing top-level, split-struct path, and split-collection member
    let opts = ConvertOptions::default().with_branches([
        "idx",
        "items.pt",
        "ps/f16_range12",
        "s_std",
        "vvvi",
    ]);
    let (dst, report, _) = convert_in_memory(&src, "Events", "", None, &opts);
    assert_eq!(
        report.fields_converted,
        vec!["idx", "items_pt", "ps_f16_range12", "s_std", "vvvi"]
    );
    let nt = dst.rntuple_at("Events").unwrap();
    assert_tree_matches_rntuple(
        &src,
        &tree,
        &dst,
        &nt,
        &[
            ("idx", "idx"),
            ("items.pt", "items_pt"),
            ("ps/f16_range12", "ps_f16_range12"),
            ("s_std", "s_std"),
            ("vvvi", "vvvi"),
        ],
    );

    // Missing branch returns BranchNotFound even under Skip policy
    let missing_opts = ConvertOptions::default()
        .with_branches(["idx", "does_not_exist"])
        .with_unsupported_policy(UnsupportedBranchPolicy::Skip);
    assert!(matches!(
        infer_rntuple_schema(&src, &tree, &missing_opts),
        Err(Error::BranchNotFound(ref name)) if name == "does_not_exist"
    ));

    // Duplicate selection collides cleanly
    let dup_opts = ConvertOptions::default().with_branches(["idx", "idx"]);
    let err = infer_rntuple_schema(&src, &tree, &dup_opts).unwrap_err();
    assert!(
        matches!(err, Error::Unsupported(ref m) if m.contains("collision")),
        "got {err:?}"
    );
}

#[test]
fn unsupported_branch_policy_error_vs_skip() {
    // 1. Real fixture with unsplit object and vector<Object> branches (analysis_objects.root)
    let src = open_fixture("analysis_objects.root");
    let tree = src.tree_at("events").unwrap();

    let err_opts = ConvertOptions::default(); // default: UnsupportedBranchPolicy::Error
    let err = infer_rntuple_schema(&src, &tree, &err_opts).unwrap_err();
    assert!(
        matches!(err, Error::Unsupported(ref msg) if msg.contains("lv") && msg.contains("TLorentzVector")),
        "expected unsupported error naming branch and class, got {err:?}"
    );

    let skip_opts = ConvertOptions::default()
        .with_unsupported_policy(UnsupportedBranchPolicy::Skip)
        .with_cluster_entries(2);
    let (schema, fields, skipped) = infer_rntuple_schema(&src, &tree, &skip_opts).unwrap();
    assert!(schema.fields.is_empty());
    assert!(fields.is_empty());
    assert_eq!(skipped.len(), 10);
    assert_eq!(skipped[0].0, "lv");

    // Converting an all-skipped tree with entries > 0 still records exact entry and cluster counts
    let (dst, report, _) = convert_in_memory(&src, "events", "", None, &skip_opts);
    assert_eq!(report.entries, tree.entries as u64);
    assert_eq!(report.fields_converted.len(), 0);
    assert_eq!(report.branches_skipped.len(), 10);
    let nt = dst.rntuple_at("events").unwrap();
    assert_eq!(nt.entries, tree.entries as u64);
    assert_eq!(nt.clusters.len(), report.clusters);

    // 2. Mixed supported + unsupported selection on tree_v05.root (container branch explicitly requested)
    let src2 = open_fixture("tree_v05.root");
    let tree2 = src2.tree_at("Events").unwrap();
    let mixed_err = ConvertOptions::default().with_branches(["idx", "ps", "vvf"]);
    assert!(matches!(
        infer_rntuple_schema(&src2, &tree2, &mixed_err),
        Err(Error::Unsupported(_))
    ));

    let mixed_skip = mixed_err.with_unsupported_policy(UnsupportedBranchPolicy::Skip);
    let (dst2, report2, _) = convert_in_memory(&src2, "Events", "", None, &mixed_skip);
    assert_eq!(report2.fields_converted, vec!["idx", "vvf"]);
    assert_eq!(report2.branches_skipped.len(), 1);
    assert_eq!(report2.branches_skipped[0].0, "ps");
    let nt2 = dst2.rntuple_at("Events").unwrap();
    assert_tree_matches_rntuple(
        &src2,
        &tree2,
        &dst2,
        &nt2,
        &[("idx", "idx"), ("vvf", "vvf")],
    );
}

#[test]
fn sanitized_field_name_collision_fails_cleanly() {
    // Write a TTree with branches "a.b" and "a_b" which both sanitize to "a_b".
    let mut dir = Directory::new();
    dir.add_tree(WriteTree::new(
        "t",
        vec![
            ("a.b".into(), Column::I32(vec![1, 2, 3])),
            ("a_b".into(), Column::I32(vec![4, 5, 6])),
        ],
    ))
    .unwrap();
    let bytes = dir.to_bytes("collide.root", &Options::default()).unwrap();
    let src = open_bytes(bytes);
    let tree = src.tree_at("t").unwrap();

    let err = infer_rntuple_schema(&src, &tree, &ConvertOptions::default()).unwrap_err();
    assert!(
        matches!(err, Error::Unsupported(ref msg) if msg.contains("collision") && msg.contains("a.b") && msg.contains("a_b")),
        "expected collision error naming both branches, got {err:?}"
    );
}

#[test]
fn invalid_options_rejected_before_creating_output_file() {
    let input = fixture_path("codecs-lz4.root");
    let output = temp_root_path("should_not_exist");
    let _guard = TempFileGuard(output.clone());

    let bad_batch = ConvertOptions::default().with_batch_entries(0);
    assert!(matches!(
        tree_to_rntuple_file(&input, "Events", &output, None, &bad_batch),
        Err(Error::Unsupported(_))
    ));
    assert!(
        !Path::new(&output).exists(),
        "output file must not be created on invalid batch_entries"
    );

    let bad_page = ConvertOptions::default().with_page_size(0);
    assert!(matches!(
        tree_to_rntuple_file(&input, "Events", &output, None, &bad_page),
        Err(Error::Unsupported(_))
    ));
    assert!(
        !Path::new(&output).exists(),
        "output file must not be created on invalid page_size"
    );
}

// ===========================================================================
// 3. Multi-file TreeChain conversion (in-memory & file helpers, schema checks)
// ===========================================================================

fn make_synthetic_tree_bytes(
    name: &str,
    ids: Vec<i32>,
    pts: Vec<f32>,
    tags: Vec<String>,
    reverse_order: bool,
) -> Vec<u8> {
    let mut specs = vec![
        BranchSpec {
            name: "id".into(),
            kind: BranchKind::Scalar(Kind::I32),
        },
        BranchSpec {
            name: "pt".into(),
            kind: BranchKind::Scalar(Kind::F32),
        },
        BranchSpec {
            name: "tag".into(),
            kind: BranchKind::StdString,
        },
    ];
    let mut cols = vec![Column::I32(ids), Column::F32(pts), Column::StdString(tags)];
    if reverse_order {
        specs.reverse();
        cols.reverse();
    }
    let mut fw =
        FileWriter::new(Cursor::new(Vec::new()), "part.root", &Options::default()).unwrap();
    let mut tw = fw
        .create_tree("", name, "synthetic chain part", specs)
        .unwrap();
    tw.fill_batch(&cols).unwrap();
    tw.finish().unwrap();
    fw.finish().unwrap().into_inner()
}

#[test]
fn chain_to_rntuple_real_fixtures_and_file_helper() {
    let inputs = [
        fixture_path("codecs-none.root"),
        fixture_path("codecs-zlib.root"),
        fixture_path("codecs-lz4.root"),
    ];
    let output = temp_root_path("chain_codecs");
    let _guard = TempFileGuard(output.clone());

    let opts = ConvertOptions::default()
        .with_compression(Compression::Lz4(4))
        .with_batch_entries(4)
        .with_cluster_entries(5);
    let report =
        chain_to_rntuple_file(&inputs, "Events", &output, Some("ChainedEvents"), &opts).unwrap();
    assert_eq!(report.entries, 21); // 7 * 3
    assert_eq!(report.clusters, 5); // 5 + 5 + 5 + 5 + 1
    assert!(report.branches_skipped.is_empty());

    let sources: Vec<LocalFile> = inputs.iter().map(|p| LocalFile::open(p).unwrap()).collect();
    let chain = TreeChain::open(sources, "Events").unwrap();
    let dst = RootFile::open(LocalFile::open(&output).unwrap()).unwrap();
    let nt = dst.rntuple_at("ChainedEvents").unwrap();
    assert_eq!(nt.entries, 21);
    assert_eq!(nt.clusters.len(), 5);
    assert_eq!(
        nt.clusters.iter().map(|c| c.entries).collect::<Vec<_>>(),
        vec![5, 5, 5, 5, 1]
    );

    // Compare every field against TreeChain reads
    for field_name in &report.fields_converted {
        let got = dst.read_field(&nt, field_name, 0, 21).unwrap();
        let chain_vals = chain.read_range(field_name, 0, 21).unwrap();
        let want = if let Some(counts) = chain_vals.counts {
            let mut offsets = vec![0u64];
            let mut acc = 0u64;
            for c in counts {
                acc += c as u64;
                offsets.push(acc);
            }
            FieldData::Collection {
                offsets,
                items: Box::new(FieldData::Values(hep_root::Values {
                    kind: chain_vals.kind,
                    bytes: chain_vals.bytes,
                    counts: None,
                })),
            }
        } else {
            FieldData::Values(chain_vals)
        };
        assert_eq!(got, want, "chain mismatch on field {field_name}");
    }
}

#[test]
fn chain_to_rntuple_handles_empty_middle_file_and_reordered_branches() {
    let b0 = make_synthetic_tree_bytes(
        "Events",
        vec![1, 2, 3],
        vec![1.5, 2.5, 3.5],
        vec!["a".into(), "b".into(), "c".into()],
        false,
    );
    let b1 = make_synthetic_tree_bytes("Events", vec![], vec![], vec![], false);
    let b2 = make_synthetic_tree_bytes(
        "Events",
        vec![4, 5],
        vec![4.5, 5.5],
        vec!["d".into(), "e".into()],
        true,
    );

    let chain = TreeChain::open(
        vec![MemorySource(b0), MemorySource(b1), MemorySource(b2)],
        "Events",
    )
    .unwrap();
    assert_eq!(chain.entries(), 5);

    let opts = ConvertOptions::default()
        .with_batch_entries(2)
        .with_cluster_entries(3);
    let mut fw =
        FileWriter::new(Cursor::new(Vec::new()), "chained.root", &opts.write_options).unwrap();
    let report = chain_to_rntuple(&chain, &mut fw, "out", None, &opts).unwrap();
    let bytes = fw.finish().unwrap().into_inner();
    assert_eq!(report.entries, 5);
    assert_eq!(report.clusters, 2);
    assert_eq!(report.fields_converted, vec!["id", "pt", "tag"]);

    let dst = open_bytes(bytes);
    let nt = dst.rntuple_at("out/Events").unwrap();
    assert_eq!(nt.entries, 5);
    assert_eq!(nt.clusters.len(), 2);

    let got_ids = dst
        .read_field(&nt, "id", 0, 5)
        .unwrap()
        .into_values()
        .unwrap()
        .to_i32_vec()
        .unwrap();
    assert_eq!(got_ids, vec![1, 2, 3, 4, 5]);
    let got_pts = dst
        .read_field(&nt, "pt", 0, 5)
        .unwrap()
        .into_values()
        .unwrap()
        .to_f32_vec()
        .unwrap();
    assert_eq!(got_pts, vec![1.5, 2.5, 3.5, 4.5, 5.5]);
    let got_tags = dst.read_field(&nt, "tag", 0, 5).unwrap();
    assert_eq!(
        got_tags,
        strings_to_expected(vec![
            "a".into(),
            "b".into(),
            "c".into(),
            "d".into(),
            "e".into()
        ])
    );
}

#[test]
fn chain_to_rntuple_rejects_empty_chain_and_schema_mismatches() {
    // 1. Empty chain
    let empty_chain: TreeChain<MemorySource> = TreeChain::from_files(vec![], "Events").unwrap();
    let mut fw =
        FileWriter::new(Cursor::new(Vec::new()), "empty.root", &Options::default()).unwrap();
    assert!(matches!(
        chain_to_rntuple(&empty_chain, &mut fw, "", None, &ConvertOptions::default()),
        Err(Error::Unsupported(_))
    ));
    let empty_paths: [&Path; 0] = [];
    let out = temp_root_path("empty_chain");
    let _guard = TempFileGuard(out.clone());
    assert!(matches!(
        chain_to_rntuple_file(
            &empty_paths,
            "Events",
            &out,
            None,
            &ConvertOptions::default()
        ),
        Err(Error::Unsupported(_))
    ));
    assert!(!out.exists());

    // 2. Type mismatch across files (id: i32 vs id: i64)
    let mut d0 = Directory::new();
    d0.add_tree(WriteTree::new(
        "Events",
        vec![("id".into(), Column::I32(vec![1, 2]))],
    ))
    .unwrap();
    let mut d1 = Directory::new();
    d1.add_tree(WriteTree::new(
        "Events",
        vec![("id".into(), Column::I64(vec![3, 4]))],
    ))
    .unwrap();
    let chain = TreeChain::open(
        vec![
            MemorySource(d0.to_bytes("f0.root", &Options::default()).unwrap()),
            MemorySource(d1.to_bytes("f1.root", &Options::default()).unwrap()),
        ],
        "Events",
    )
    .unwrap();
    let mut fw = FileWriter::new(
        Cursor::new(Vec::new()),
        "mismatch.root",
        &Options::default(),
    )
    .unwrap();
    let err = chain_to_rntuple(&chain, &mut fw, "", None, &ConvertOptions::default()).unwrap_err();
    assert!(
        matches!(err, Error::Unsupported(ref m) if m.contains("schema mismatch")),
        "got {err:?}"
    );

    // 3. Extra/missing branch across files
    let mut d2 = Directory::new();
    d2.add_tree(WriteTree::new(
        "Events",
        vec![
            ("id".into(), Column::I32(vec![3, 4])),
            ("extra".into(), Column::F64(vec![1.0, 2.0])),
        ],
    ))
    .unwrap();
    let chain2 = TreeChain::open(
        vec![
            MemorySource(d0.to_bytes("f0.root", &Options::default()).unwrap()),
            MemorySource(d2.to_bytes("f2.root", &Options::default()).unwrap()),
        ],
        "Events",
    )
    .unwrap();
    let mut fw2 = FileWriter::new(
        Cursor::new(Vec::new()),
        "mismatch2.root",
        &Options::default(),
    )
    .unwrap();
    assert!(matches!(
        chain_to_rntuple(&chain2, &mut fw2, "", None, &ConvertOptions::default()),
        Err(Error::Unsupported(_))
    ));
}

#[test]
fn deterministic_output_with_fixed_time_and_uuid() {
    let src = open_fixture("codecs-lz4.root");
    let mut write_opts = Options::default();
    write_opts.time = Some(1_795_700_525);
    write_opts.uuid = Some([0xAB; 16]);
    let opts = ConvertOptions::default()
        .with_compression(Compression::Zstd(3))
        .with_write_options(write_opts);

    let (_, r1, bytes1) = convert_in_memory(&src, "Events", "", None, &opts);
    let (_, r2, bytes2) = convert_in_memory(&src, "Events", "", None, &opts);
    assert_eq!(r1, r2);
    assert_eq!(
        bytes1, bytes2,
        "fixed time + uuid must produce byte-for-byte identical output"
    );
}

#[test]
fn convert_single_cluster_when_cluster_entries_zero_and_no_checksums() {
    let src = open_fixture("embedded_basket.root");
    let tree = src.tree_at("Events").unwrap();
    let opts = ConvertOptions::default()
        .with_cluster_entries(0)
        .with_batch_entries(13)
        .with_checksums(false);
    let (dst, report, _) = convert_in_memory(&src, "Events", "/nested/path/", None, &opts);
    assert_eq!(report.entries, 100);
    assert_eq!(report.clusters, 1);

    let nt = dst.rntuple_at("nested/path/Events").unwrap();
    assert_eq!(nt.clusters.len(), 1);
    assert_eq!(nt.clusters[0].entries, 100);
    assert!(
        nt.clusters[0].pages(0).iter().all(|p| !p.checksum),
        "checksums=false must omit page checksums"
    );
    assert_tree_matches_rntuple(
        &src,
        &tree,
        &dst,
        &nt,
        &[
            ("x", "x"),
            ("n", "n"),
            ("pt", "pt"),
            ("xyz", "xyz"),
            ("ids", "ids"),
        ],
    );
}

#[test]
fn convert_all_eleven_kinds_as_fixed_and_counted_arrays() {
    let n = 4usize;
    let counts = vec![2usize, 0, 1, 3];
    let n_cnt = vec![2i32, 0, 1, 3];
    let total: usize = counts.iter().sum();

    let kinds = [
        ("bool", Kind::Bool),
        ("i8", Kind::I8),
        ("u8", Kind::U8),
        ("i16", Kind::I16),
        ("u16", Kind::U16),
        ("i32", Kind::I32),
        ("u32", Kind::U32),
        ("i64", Kind::I64),
        ("u64", Kind::U64),
        ("f32", Kind::F32),
        ("f64", Kind::F64),
    ];

    let make_bytes = |kind: Kind, len: usize| -> Vec<u8> {
        let mut out = Vec::with_capacity(len * kind.size());
        for i in 0..len {
            match kind {
                Kind::Bool => out.push(u8::from(i % 2 == 0)),
                Kind::I8 => out.push((i as i8 - 5) as u8),
                Kind::U8 => out.push(200u8.wrapping_add(i as u8)),
                Kind::I16 => out.extend_from_slice(&((i as i16) * -300 + 7).to_le_bytes()),
                Kind::U16 => out.extend_from_slice(&(60_000u16 + i as u16).to_le_bytes()),
                Kind::I32 => out.extend_from_slice(&((i as i32) * -100_000 + 13).to_le_bytes()),
                Kind::U32 => out.extend_from_slice(&(4_000_000_000u32 + i as u32).to_le_bytes()),
                Kind::I64 => {
                    out.extend_from_slice(&((i as i64) * -10_000_000_000 + 17).to_le_bytes())
                }
                Kind::U64 => out.extend_from_slice(&((1u64 << 50) + i as u64).to_le_bytes()),
                Kind::F32 => out.extend_from_slice(&((i as f32) * 1.25 - 3.5).to_le_bytes()),
                Kind::F64 => out.extend_from_slice(&((i as f64) * -0.375 + 2.5).to_le_bytes()),
            }
        }
        out
    };

    let mut specs = vec![BranchSpec {
        name: "cnt".into(),
        kind: BranchKind::Scalar(Kind::I32),
    }];
    let mut cols = vec![Column::I32(n_cnt)];
    for &(tag, kind) in &kinds {
        specs.push(BranchSpec {
            name: format!("arr_{tag}"),
            kind: BranchKind::FixedArray { kind, len: 3 },
        });
        cols.push(Column::FixedArray {
            kind,
            len: 3,
            values: make_bytes(kind, n * 3),
        });

        specs.push(BranchSpec {
            name: format!("jag_{tag}"),
            kind: BranchKind::CountedArray {
                kind,
                counter: "cnt".into(),
            },
        });
        cols.push(Column::Counted {
            kind,
            counter: "cnt".into(),
            counts: counts.clone(),
            values: make_bytes(kind, total),
        });
    }

    let mut fw = FileWriter::new(
        Cursor::new(Vec::new()),
        "all_kinds.root",
        &Options::default(),
    )
    .unwrap();
    let mut tw = fw.create_tree("", "Events", "all 11 kinds", specs).unwrap();
    tw.fill_batch(&cols).unwrap();
    tw.finish().unwrap();
    let src = open_bytes(fw.finish().unwrap().into_inner());
    let tree = src.tree_at("Events").unwrap();

    let opts = ConvertOptions::default()
        .with_batch_entries(2)
        .with_cluster_entries(2)
        .with_jagged_container(JaggedContainer::RVec);
    let (dst, report, _) = convert_in_memory(&src, "Events", "", None, &opts);
    assert_eq!(report.entries, 4);
    assert_eq!(report.clusters, 2);
    assert_eq!(report.fields_converted.len(), 1 + kinds.len() * 2);

    let nt = dst.rntuple_at("Events").unwrap();
    let pairs: Vec<(&str, &str)> = report
        .fields_converted
        .iter()
        .map(|s| (s.as_str(), s.as_str()))
        .collect();
    assert_tree_matches_rntuple(&src, &tree, &dst, &nt, &pairs);
}

#[test]
fn convert_streaming_10k_entries_across_many_batches_and_clusters() {
    let n = 10_000usize;
    let ids: Vec<i32> = (0..n as i32).collect();
    let weights: Vec<f64> = (0..n).map(|i| (i as f64) * 0.125 - 500.0).collect();
    let mut v_counts = Vec::with_capacity(n);
    let mut v_bytes = Vec::new();
    let mut labels = Vec::with_capacity(n);
    for i in 0..n {
        let c = i % 4;
        v_counts.push(c);
        for j in 0..c {
            let val = (i as f32) + (j as f32) * 0.5;
            v_bytes.extend_from_slice(&val.to_le_bytes());
        }
        labels.push(format!("evt-{i}"));
    }

    let specs = vec![
        BranchSpec {
            name: "id".into(),
            kind: BranchKind::Scalar(Kind::I32),
        },
        BranchSpec {
            name: "weight".into(),
            kind: BranchKind::Scalar(Kind::F64),
        },
        BranchSpec {
            name: "pts".into(),
            kind: BranchKind::Vector(Kind::F32),
        },
        BranchSpec {
            name: "label".into(),
            kind: BranchKind::StdString,
        },
    ];
    let cols = vec![
        Column::I32(ids),
        Column::F64(weights),
        Column::Vector {
            kind: Kind::F32,
            counts: v_counts,
            values: v_bytes,
        },
        Column::StdString(labels),
    ];

    let mut wopts = Options::default();
    wopts.basket_size = 4096;
    let mut fw = FileWriter::new(Cursor::new(Vec::new()), "big.root", &wopts).unwrap();
    let mut tw = fw
        .create_tree("", "Events", "10k streaming test", specs)
        .unwrap();
    tw.fill_batch(&cols).unwrap();
    tw.finish().unwrap();
    let src = open_bytes(fw.finish().unwrap().into_inner());
    let tree = src.tree_at("Events").unwrap();

    let opts = ConvertOptions::default()
        .with_compression(Compression::Zstd(3))
        .with_batch_entries(1000)
        .with_cluster_entries(2500)
        .with_page_size(4096);
    let (dst, report, _) = convert_in_memory(&src, "Events", "", None, &opts);
    assert_eq!(report.entries, 10_000);
    assert_eq!(report.clusters, 4);

    let nt = dst.rntuple_at("Events").unwrap();
    assert_eq!(nt.clusters.len(), 4);
    assert_eq!(
        nt.clusters.iter().map(|c| c.entries).collect::<Vec<_>>(),
        vec![2500, 2500, 2500, 2500]
    );
    assert_tree_matches_rntuple(
        &src,
        &tree,
        &dst,
        &nt,
        &[
            ("id", "id"),
            ("weight", "weight"),
            ("pts", "pts"),
            ("label", "label"),
        ],
    );
}

#[test]
fn convert_atomic_replacement_same_input_refusal_and_threshold_validation() {
    let dir = std::env::temp_dir().join(format!(
        "hep_root_convert_c1_c9_{}_{}",
        std::process::id(),
        TMP_COUNTER.fetch_add(1, Ordering::Relaxed)
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let in1 = dir.join("in1.root");
    let in2 = dir.join("in2.root");
    let out = dir.join("target_out.root");

    let mut d1 = Directory::new();
    d1.add_tree(WriteTree::new(
        "Events",
        vec![("x".into(), Column::I32(vec![10, 20]))],
    ))
    .unwrap();
    d1.write_file(&in1, &Options::default()).unwrap();

    let mut d2 = Directory::new();
    d2.add_tree(WriteTree::new(
        "Events",
        vec![("x".into(), Column::I32(vec![30, 40]))],
    ))
    .unwrap();
    d2.write_file(&in2, &Options::default()).unwrap();

    let orig_in1 = std::fs::read(&in1).unwrap();
    let orig_in2 = std::fs::read(&in2).unwrap();

    let count_tmp_files = |d: &Path| -> usize {
        std::fs::read_dir(d)
            .unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| e.file_name().to_string_lossy().contains(".tmp"))
            .count()
    };

    // 1. tree_to_rntuple_file refuses output == input (direct path and file:// URL)
    let err =
        tree_to_rntuple_file(&in1, "Events", &in1, None, &ConvertOptions::default()).unwrap_err();
    assert!(
        matches!(err, Error::Unsupported(_)),
        "expected Unsupported, got {err:?}"
    );
    assert_eq!(
        std::fs::read(&in1).unwrap(),
        orig_in1,
        "input must remain untouched"
    );
    assert_eq!(count_tmp_files(&dir), 0);

    let file_url = format!("file://{}", in1.display());
    let err_url = tree_to_rntuple_file(&file_url, "Events", &in1, None, &ConvertOptions::default())
        .unwrap_err();
    assert!(
        matches!(err_url, Error::Unsupported(_)),
        "expected Unsupported for file:// same input, got {err_url:?}"
    );
    assert_eq!(std::fs::read(&in1).unwrap(), orig_in1);

    // 2. chain_to_rntuple_file refuses output == any input
    let err_chain = chain_to_rntuple_file(
        &[&in1, &in2],
        "Events",
        &in2,
        None,
        &ConvertOptions::default(),
    )
    .unwrap_err();
    assert!(
        matches!(err_chain, Error::Unsupported(_)),
        "expected Unsupported, got {err_chain:?}"
    );
    assert_eq!(std::fs::read(&in2).unwrap(), orig_in2);
    assert_eq!(count_tmp_files(&dir), 0);

    // 3. On Unix, symlink pointing to an input is also refused
    #[cfg(unix)]
    {
        let link = dir.join("alias_to_in1.root");
        std::os::unix::fs::symlink(&in1, &link).unwrap();
        let err_sym = tree_to_rntuple_file(&in1, "Events", &link, None, &ConvertOptions::default())
            .unwrap_err();
        assert!(
            matches!(err_sym, Error::Unsupported(_)),
            "expected symlink same-input refusal, got {err_sym:?}"
        );
        assert_eq!(std::fs::read(&in1).unwrap(), orig_in1);
        let _ = std::fs::remove_file(&link);
    }

    // 4. Failing conversion leaves existing output untouched and leaves no .tmp files
    let sentinel = b"existing-output-must-survive".to_vec();
    std::fs::write(&out, &sentinel).unwrap();
    let err_missing =
        tree_to_rntuple_file(&in1, "NoSuchTree", &out, None, &ConvertOptions::default())
            .unwrap_err();
    assert!(
        matches!(err_missing, Error::KeyNotFound(_)),
        "got {err_missing:?}"
    );
    assert_eq!(std::fs::read(&out).unwrap(), sentinel);
    assert_eq!(count_tmp_files(&dir), 0);

    // 5. C9: large_file_threshold > MAX_FILE_SIZE is rejected before modifying output
    let mut bad_wopts = Options::default();
    bad_wopts.large_file_threshold = hep_root::write::MAX_FILE_SIZE + 1;
    let bad_opts = ConvertOptions::default().with_write_options(bad_wopts);
    let err_thresh = tree_to_rntuple_file(&in1, "Events", &out, None, &bad_opts).unwrap_err();
    assert!(
        matches!(err_thresh, Error::Unsupported(_)),
        "expected threshold error, got {err_thresh:?}"
    );
    assert_eq!(std::fs::read(&out).unwrap(), sentinel);
    assert_eq!(count_tmp_files(&dir), 0);

    // 6. Successful conversion atomically replaces existing output & records target filename (not temp name)
    let rep = chain_to_rntuple_file(
        &[&in1, &in2],
        "Events",
        &out,
        None,
        &ConvertOptions::default(),
    )
    .unwrap();
    assert_eq!(rep.entries, 4);
    assert_eq!(count_tmp_files(&dir), 0);

    let rf = RootFile::open(LocalFile::open(&out).unwrap()).unwrap();
    let nt = rf.rntuple_at("Events").unwrap();
    assert_eq!(nt.entries, 4);
    let vals = rf
        .read_field(&nt, "x", 0, 4)
        .unwrap()
        .into_values()
        .unwrap()
        .to_i32_vec()
        .unwrap();
    assert_eq!(vals, vec![10, 20, 30, 40]);

    // Verify the top TFile key inside the output file recorded "target_out.root", NOT a temp filename.
    let raw = std::fs::read(&out).unwrap();
    let header_window = &raw[..raw.len().min(512)];
    assert!(
        header_window
            .windows(b"target_out.root".len())
            .any(|w| w == b"target_out.root"),
        "expected TFile top key to record target_out.root"
    );
    assert!(
        !header_window.windows(b".tmp".len()).any(|w| w == b".tmp"),
        "TFile top key must not record a temporary filename"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn tree_to_rntuple_streams_via_branch_batches_fetching_each_basket_once() {
    // 8 branches (> DEFAULT_BASKET_CACHE = 6), 16 KiB baskets (> 8 KiB coalescing gap),
    // and small unaligned batch_entries = 100: BranchBatches must fetch each on-disk basket ONCE!
    let n = 20_000usize;
    let c0: Vec<f64> = (0..n)
        .map(|i| (i as f64) * 0.25 + ((i * 73) % 97) as f64)
        .collect();
    let c1: Vec<f32> = (0..n)
        .map(|i| (i as f32) * -0.5 + ((i * 31) % 89) as f32)
        .collect();
    let c2: Vec<i32> = (0..n)
        .map(|i| (i as i32).wrapping_mul(2654435761u32 as i32))
        .collect();
    let c3: Vec<u64> = (0..n)
        .map(|i| (i as u64).wrapping_mul(6364136223846793005).wrapping_add(1))
        .collect();
    let c4: Vec<i64> = (0..n)
        .map(|i| -((i as i64).wrapping_mul(1442695040888963407)))
        .collect();
    let c5: Vec<u32> = (0..n)
        .map(|i| (i as u32).wrapping_mul(1664525).wrapping_add(1013904223))
        .collect();
    let c6: Vec<Vec<f32>> = (0..n)
        .map(|i| {
            (0..(i % 4 + 1))
                .map(|k| i as f32 + 0.125 * k as f32)
                .collect()
        })
        .collect();
    let c7: Vec<Vec<i32>> = (0..n)
        .map(|i| {
            (0..(i % 3 + 1))
                .map(|k| (i as i32) * 10 + k as i32)
                .collect()
        })
        .collect();

    let mut dir = Directory::new();
    dir.add_tree(WriteTree::new(
        "Events",
        vec![
            ("c0".into(), Column::F64(c0.clone())),
            ("c1".into(), Column::F32(c1.clone())),
            ("c2".into(), Column::I32(c2.clone())),
            ("c3".into(), Column::U64(c3.clone())),
            ("c4".into(), Column::I64(c4.clone())),
            ("c5".into(), Column::U32(c5.clone())),
            ("c6".into(), Column::vec_f32(c6.clone())),
            ("c7".into(), Column::vec_i32(c7.clone())),
        ],
    ))
    .unwrap();
    let mut wopts = Options::default();
    wopts.compression = Compression::Lz4(1);
    wopts.basket_size = 16_384;
    let raw = dir.to_bytes("many_baskets_conv.root", &wopts).unwrap();

    let src = open_bytes(raw);
    let tree = src.tree("Events").unwrap();
    let mut basket_spans = Vec::new();
    for b in &tree.branches {
        assert!(
            b.write_basket >= 4,
            "expected multiple baskets on {}",
            b.name
        );
        for i in 0..b.write_basket as usize {
            basket_spans.push((b.basket_seek[i] as u64, b.basket_bytes[i] as u64));
        }
    }
    let exact_basket_bytes: u64 = basket_spans.iter().map(|&(_, len)| len).sum();
    let tree_key = src.tree_key("Events").unwrap();

    src.trace_ranges(true);
    let before_bytes = src.stats().bytes;
    let before_ranges = src.stats().ranges.len();

    let opts = ConvertOptions::default()
        .with_compression(Compression::None)
        .with_batch_entries(100)
        .with_cluster_entries(5_000);
    let (dst, rep, _) = convert_in_memory(&src, "Events", "", None, &opts);
    assert_eq!(rep.entries, n as u64);

    let stats = src.stats();
    let transferred = stats.bytes - before_bytes;
    let read_ranges = &stats.ranges[before_ranges..];
    for &(seek, len) in &basket_spans {
        let end = seek + len;
        let hits = read_ranges
            .iter()
            .filter(|r| r.offset <= seek && r.offset + r.length >= end)
            .count();
        assert_eq!(
            hits, 1,
            "convert fetched basket {seek}..{end} {hits} times (expected 1)"
        );
    }
    // Total bytes transferred during tree_to_rntuple equals the TTree metadata key + exact basket sum.
    assert!(
        transferred <= exact_basket_bytes + u64::from(tree_key.nbytes) + 4096,
        "convert transferred {transferred} bytes vs exact basket sum {exact_basket_bytes} + tree key {}",
        tree_key.nbytes
    );

    let nt = dst.rntuple_at("Events").unwrap();
    assert_eq!(nt.entries, n as u64);
    assert_eq!(
        dst.read_field(&nt, "c0", 0, n as u64)
            .unwrap()
            .into_values()
            .unwrap()
            .to_f64_vec()
            .unwrap(),
        c0
    );
    assert_eq!(
        dst.read_field(&nt, "c2", 0, n as u64)
            .unwrap()
            .into_values()
            .unwrap()
            .to_i32_vec()
            .unwrap(),
        c2
    );
}
