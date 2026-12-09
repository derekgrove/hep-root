//! Multi-file `TreeChain` and `RNTupleChain` tests, plus cross-workstream integration tests
//! (`FileWriter::create_rntuple`, `FileUpdater::create_rntuple`, and `Parameter`/`ObjString` round-trips).

use std::io::Cursor;

use hep_root::rntuple::{EntryValue, FieldData, FieldSpec, RNTupleSchema, RNTupleWriteOptions};
use hep_root::source::MemorySource;
use hep_root::write::{
    Axis, Column, Compression, FileUpdater, FileWriter, Histogram, HistogramClass, ObjString, Options, Parameter, Tree,
};
use hep_root::{Error, LocalFile, RNTupleChain, RootFile, TreeChain};

fn vector_path(name: &str) -> String {
    format!("{}/tests/vectors/{name}", env!("CARGO_MANIFEST_DIR"))
}

fn make_tree_file(n_entries: usize, offset: i32) -> Vec<u8> {
    let ids: Vec<i32> = (0..n_entries).map(|i| offset + i as i32).collect();
    let pts: Vec<Vec<f32>> = (0..n_entries).map(|i| (0..(i % 3)).map(|k| (offset + i as i32) as f32 + 0.5 * k as f32).collect()).collect();
    let labels: Vec<String> = (0..n_entries).map(|i| format!("ev_{}", offset + i as i32)).collect();
    let tags: Vec<Vec<String>> = (0..n_entries).map(|i| (0..(i % 2 + 1)).map(|k| format!("t{}_{k}", offset + i as i32)).collect()).collect();

    let mut fw = FileWriter::new(Cursor::new(Vec::new()), "part.root", &Options::default()).unwrap();
    fw.add_tree(
        "sub",
        &Tree::new(
            "Events",
            vec![
                ("id".into(), Column::I32(ids)),
                ("jet_pt".into(), Column::vec_f32(pts)),
                ("label".into(), Column::StdString(labels)),
                ("tags".into(), Column::VectorString(tags)),
            ],
        ),
    )
    .unwrap();
    fw.finish().unwrap().into_inner()
}

#[test]
fn tree_chain_reads_across_multiple_and_empty_files_with_stats() {
    let f0 = make_tree_file(4, 0);
    let f1 = make_tree_file(0, 4); // empty middle file
    let f2 = make_tree_file(5, 10);
    let f3 = make_tree_file(3, 100);

    let chain = TreeChain::open(
        vec![MemorySource(f0), MemorySource(f1), MemorySource(f2), MemorySource(f3)],
        "sub/Events",
    )
    .unwrap();

    assert_eq!(chain.entries(), 12);
    assert_eq!(chain.file_entries(), &[4, 0, 5, 3]);
    assert_eq!(chain.file_for(0), Some((0, 0)));
    assert_eq!(chain.file_for(3), Some((0, 3)));
    assert_eq!(chain.file_for(4), Some((2, 0))); // skips empty file 1
    assert_eq!(chain.file_for(8), Some((2, 4)));
    assert_eq!(chain.file_for(9), Some((3, 0)));
    assert_eq!(chain.file_for(12), None);
    assert_eq!(chain.file_for(-1), None);

    // Cross-file scalar range read (entries 2..11 spans files 0, 2, 3)
    let ids = chain.read_range("id", 2, 11).unwrap().to_i32_vec().unwrap();
    assert_eq!(ids, vec![2, 3, 10, 11, 12, 13, 14, 100, 101]);

    // Cross-file jagged vector read
    let pts = chain.read_range("jet_pt", 1, 10).unwrap().jagged_f32().unwrap();
    assert_eq!(pts.len(), 9);
    assert_eq!(pts[0], vec![1.0]); // file 0 entry 1
    assert_eq!(pts[1], vec![2.0, 2.5]); // file 0 entry 2
    assert_eq!(pts[2], Vec::<f32>::new()); // file 0 entry 3
    assert_eq!(pts[3], Vec::<f32>::new()); // file 2 entry 0 (offset 10)
    assert_eq!(pts[4], vec![11.0]); // file 2 entry 1
    assert_eq!(pts[8], Vec::<f32>::new()); // file 3 entry 0 (offset 100)

    // Cross-file scalar strings and vector<string>
    let labels = chain.read_strings("label", 3, 10).unwrap();
    assert_eq!(labels, vec!["ev_3", "ev_10", "ev_11", "ev_12", "ev_13", "ev_14", "ev_100"]);
    let tags = chain.read_string_vectors("tags", 3, 6).unwrap();
    assert_eq!(tags, vec![vec!["t3_0", "t3_1"], vec!["t10_0"], vec!["t11_0", "t11_1"]]);

    // Batch iteration across entire chain
    let batches: Vec<Vec<i32>> = chain.iter_range("id", 5).map(|r| r.unwrap().to_i32_vec().unwrap()).collect();
    assert_eq!(batches, vec![vec![0, 1, 2, 3, 10], vec![11, 12, 13, 14, 100], vec![101, 102]]);

    // Aggregated ReadStats match sum of per-file stats (including atomic range_count, tracing off by default)
    let total = chain.stats();
    let per = chain.file_stats();
    assert_eq!(per.len(), 4);
    assert_eq!(total.requests, per.iter().map(|(_, s)| s.requests).sum::<u64>());
    assert_eq!(total.range_count, per.iter().map(|(_, s)| s.range_count).sum::<u64>());
    assert_eq!(total.bytes, per.iter().map(|(_, s)| s.bytes).sum::<u64>());
    assert!(total.requests > 0 && total.range_count > 0 && total.bytes > 0);
    assert!(total.ranges.is_empty());

    // Out-of-range error
    assert!(matches!(chain.read_range("id", 0, 13), Err(Error::EntryOutOfRange { .. })));
    assert!(matches!(chain.read_range("id", 5, 3), Err(Error::EntryOutOfRange { .. })));
    // Empty slice returns empty Values of the right kind
    let empty = chain.read_range("id", 4, 4).unwrap();
    assert_eq!(empty.len(), 0);
    assert_eq!(empty.to_i32_vec().unwrap(), Vec::<i32>::new());
}

#[test]
fn tree_chain_reads_nested_vectors_and_unsplit_objects_across_real_fixtures() {
    // Chain tree_v05.root twice for nested vectors
    let chain = TreeChain::open(
        vec![LocalFile::open(vector_path("tree_v05.root")).unwrap(), LocalFile::open(vector_path("tree_v05.root")).unwrap()],
        "Events",
    )
    .unwrap();
    let single = RootFile::open(LocalFile::open(vector_path("tree_v05.root")).unwrap()).unwrap();
    let t = single.tree("Events").unwrap();
    let n = t.entries;
    assert_eq!(chain.entries(), 2 * n);

    let one = single.read_nested_range(t.branch("vvf").unwrap(), 0, n).unwrap();
    let both = chain.read_nested_range("vvf", 0, 2 * n).unwrap();
    assert_eq!(both.entries(), 2 * one.entries());
    let mut expected = one.to_f32_vec().unwrap();
    expected.extend_from_slice(&expected.clone());
    assert_eq!(both.to_f32_vec().unwrap(), expected);

    // Chain analysis_objects.root twice for unsplit TLorentzVector objects
    let obj_chain = TreeChain::open(
        vec![
            LocalFile::open(vector_path("analysis_objects.root")).unwrap(),
            LocalFile::open(vector_path("analysis_objects.root")).unwrap(),
        ],
        "events",
    )
    .unwrap();
    let total = obj_chain.entries();
    let objs = obj_chain.read_object_range("lv", 0, total).unwrap();
    assert_eq!(objs.len(), total as usize);
    assert_eq!(objs[0].root(), objs[(total / 2) as usize].root());
}

#[test]
fn tree_chain_rejects_mismatched_branch_types_across_files() {
    let mut fw1 = FileWriter::new(Cursor::new(Vec::new()), "a.root", &Options::default()).unwrap();
    fw1.add_tree("", &Tree::new("t", vec![("x".into(), Column::I32(vec![1, 2]))])).unwrap();
    let b1 = fw1.finish().unwrap().into_inner();

    let mut fw2 = FileWriter::new(Cursor::new(Vec::new()), "b.root", &Options::default()).unwrap();
    fw2.add_tree("", &Tree::new("t", vec![("x".into(), Column::F64(vec![3.0, 4.0]))])).unwrap();
    let b2 = fw2.finish().unwrap().into_inner();

    let chain = TreeChain::open(vec![MemorySource(b1), MemorySource(b2)], "t").unwrap();
    assert!(matches!(chain.read_range("x", 0, 4), Err(Error::Unsupported(_))));
}

#[test]
fn rntuple_chain_and_file_writer_and_updater_integration() {
    // 1. Write a multi-object TFile containing a histogram, a tree, a parameter, an ObjString, AND an RNTuple via FileWriter::create_rntuple!
    let schema = RNTupleSchema::new()
        .with_description("integrated ntuple")
        .field("id", FieldSpec::I32)
        .field("pts", FieldSpec::rvec(FieldSpec::F32))
        .field("name", FieldSpec::String);

    let mut opts = Options::default();
    opts.compression = Compression::Lz4(4);
    let mut fw = FileWriter::new(Cursor::new(Vec::new()), "mixed.root", &opts).unwrap();
    fw.add_histogram(
        "",
        &Histogram::new(HistogramClass::TH1D, "h", "h", Axis::Fixed { bins: 2, min: 0.0, max: 2.0 }).with_values(&[1.0, 2.0]),
    )
    .unwrap();
    fw.add_parameter("", &Parameter::f64("lumi", 138.0)).unwrap();
    fw.add_obj_string("", "tag", &ObjString::with_unique_id("v0.5.0", 7)).unwrap();
    {
        let mut nt = fw.create_rntuple("data", "events", schema.clone(), RNTupleWriteOptions::default().with_compression(Compression::Zstd(1))).unwrap();
        for i in 0..5i32 {
            nt.fill(&[
                EntryValue::I32(i),
                EntryValue::List((0..i).map(|k| EntryValue::F32(k as f32 + 0.5)).collect()),
                EntryValue::String(format!("e{i}")),
            ])
            .unwrap();
        }
        nt.commit_cluster().unwrap();
        nt.finish().unwrap();
    }
    let file1_bytes = fw.finish().unwrap().into_inner();

    // Verify all objects in file1 read back cleanly, including Parameter & ObjString round-trip conversions!
    let rf1 = RootFile::open(MemorySource(file1_bytes.clone())).unwrap();
    assert_eq!(rf1.histogram_at("h").unwrap().values(), &[1.0, 2.0]);
    let p = rf1.parameter_at("lumi").unwrap();
    let os = rf1.obj_string_at("tag").unwrap();
    let wp = Parameter::try_from(&p).unwrap();
    let wos = ObjString::from(&os);
    assert_eq!(wp, Parameter::f64("lumi", 138.0));
    assert_eq!(wos, ObjString::with_unique_id("v0.5.0", 7));

    // 2. Append a second RNTuple via FileUpdater::create_rntuple!
    let mut updater = FileUpdater::new(Cursor::new(file1_bytes.clone()), &Options::default()).unwrap();
    {
        let mut nt = updater
            .create_rntuple("data", "events_extra", schema.clone(), RNTupleWriteOptions::default().with_compression(Compression::Zlib(1)))
            .unwrap();
        for i in 10..14i32 {
            nt.fill(&[
                EntryValue::I32(i),
                EntryValue::List(vec![EntryValue::F32(i as f32)]),
                EntryValue::String(format!("u{i}")),
            ])
            .unwrap();
        }
        nt.finish().unwrap();
    }
    let file2_bytes = updater.finish().unwrap().into_inner();

    // 3. Read across a multi-file RNTupleChain combining file1's data/events + file2's data/events (and empty file)
    let mut fw_empty = FileWriter::new(Cursor::new(Vec::new()), "empty.root", &Options::default()).unwrap();
    fw_empty.create_rntuple("data", "events", schema, RNTupleWriteOptions::default()).unwrap().finish().unwrap();
    let empty_bytes = fw_empty.finish().unwrap().into_inner();

    let chain = RNTupleChain::open(
        vec![MemorySource(file1_bytes), MemorySource(empty_bytes), MemorySource(file2_bytes.clone())],
        "data/events",
    )
    .unwrap();
    assert_eq!(chain.entries(), 10);
    assert_eq!(chain.file_entries(), &[5, 0, 5]);
    assert_eq!(chain.file_for(4), Some((0, 4)));
    assert_eq!(chain.file_for(5), Some((2, 0)));
    assert_eq!(chain.file_for(10), None);

    let ids = chain.read_field("id", 2, 8).unwrap().into_values().unwrap().to_i32_vec().unwrap();
    assert_eq!(ids, vec![2, 3, 4, 0, 1, 2]);
    let pts = chain.read_field("pts", 3, 7).unwrap().into_values().unwrap().jagged_f32().unwrap();
    assert_eq!(pts, vec![vec![0.5, 1.5, 2.5], vec![0.5, 1.5, 2.5, 3.5], vec![], vec![0.5]]);

    let FieldData::Strings { offsets, bytes } = chain.read_field("name", 3, 7).unwrap() else { panic!("expected strings") };
    let names: Vec<&str> = offsets.windows(2).map(|w| std::str::from_utf8(&bytes[w[0] as usize..w[1] as usize]).unwrap()).collect();
    assert_eq!(names, vec!["e3", "e4", "e0", "e1"]);

    // Batch iterator
    let batched: Vec<Vec<i32>> = chain
        .iter_field("id", 4)
        .map(|r| r.unwrap().into_values().unwrap().to_i32_vec().unwrap())
        .collect();
    assert_eq!(batched, vec![vec![0, 1, 2, 3], vec![4, 0, 1, 2], vec![3, 4]]);

    // Verify FileUpdater's appended RNTuple reads cleanly too
    let rf2 = RootFile::open(MemorySource(file2_bytes)).unwrap();
    let extra = rf2.rntuple_at("data/events_extra").unwrap();
    assert_eq!(extra.entries, 4);
    assert_eq!(rf2.read_field(&extra, "id", 0, 4).unwrap().into_values().unwrap().to_i32_vec().unwrap(), vec![10, 11, 12, 13]);

    // Multi-field coalesced read matches individual read_field calls across files
    let multi = chain.read_fields(&["id", "pts", "name"], 2, 8).unwrap();
    assert_eq!(multi.len(), 3);
    assert_eq!(multi[0], chain.read_field("id", 2, 8).unwrap());
    assert_eq!(multi[1], chain.read_field("pts", 2, 8).unwrap());
    assert_eq!(multi[2], chain.read_field("name", 2, 8).unwrap());
    assert!(chain.read_fields(&[], 0, 5).unwrap().is_empty());
    let empty_multi = chain.read_fields(&["id", "pts"], 3, 3).unwrap();
    assert_eq!(empty_multi[0].clone().into_values().unwrap().to_i32_vec().unwrap().len(), 0);

    // Stats aggregation
    let stats = chain.stats();
    assert_eq!(stats.bytes, chain.file_stats().iter().map(|(_, s)| s.bytes).sum::<u64>());
    assert_eq!(stats.range_count, chain.file_stats().iter().map(|(_, s)| s.range_count).sum::<u64>());
    assert!(stats.range_count > 0 && stats.ranges.is_empty());
}

#[test]
fn tree_chain_read_branches_matches_single_reads() {
    let f0 = make_tree_file(4, 0);
    let f1 = make_tree_file(0, 4); // empty middle file
    let f2 = make_tree_file(5, 10);
    let f3 = make_tree_file(3, 100);
    let chain = TreeChain::open(
        vec![MemorySource(f0), MemorySource(f1), MemorySource(f2), MemorySource(f3)],
        "sub/Events",
    )
    .unwrap();
    let n = chain.entries();
    assert_eq!(n, 12);

    let cols = chain.read_branches(&["id", "jet_pt"], 2, 11).unwrap();
    assert_eq!(cols.len(), 2);
    assert_eq!(cols[0], chain.read_range("id", 2, 11).unwrap());
    assert_eq!(cols[1], chain.read_range("jet_pt", 2, 11).unwrap());

    assert!(chain.read_branches(&[], 0, n).unwrap().is_empty());
    let empty = chain.read_branches(&["id", "jet_pt"], 5, 5).unwrap();
    assert_eq!(empty.len(), 2);
    assert!(empty[0].bytes.is_empty());
    assert!(empty[1].bytes.is_empty());
}
