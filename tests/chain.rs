//! Multi-file `TreeChain` and `RNTupleChain` tests, plus cross-workstream integration tests
//! (`FileWriter::create_rntuple`, `FileUpdater::create_rntuple`, and `Parameter`/`ObjString` round-trips).

use std::io::Cursor;

use hep_root::rntuple::{EntryValue, FieldData, FieldSpec, RNTupleSchema, RNTupleWriteOptions};
use hep_root::source::MemorySource;
use hep_root::write::{
    Axis, Column, Compression, FileUpdater, FileWriter, Histogram, HistogramClass, ObjString,
    Options, Parameter, Tree,
};
use hep_root::{Error, LocalFile, RNTupleChain, RootFile, TreeChain};

fn vector_path(name: &str) -> String {
    format!("{}/tests/vectors/{name}", env!("CARGO_MANIFEST_DIR"))
}

fn make_tree_file(n_entries: usize, offset: i32) -> Vec<u8> {
    let ids: Vec<i32> = (0..n_entries).map(|i| offset + i as i32).collect();
    let pts: Vec<Vec<f32>> = (0..n_entries)
        .map(|i| {
            (0..(i % 3))
                .map(|k| (offset + i as i32) as f32 + 0.5 * k as f32)
                .collect()
        })
        .collect();
    let labels: Vec<String> = (0..n_entries)
        .map(|i| format!("ev_{}", offset + i as i32))
        .collect();
    let tags: Vec<Vec<String>> = (0..n_entries)
        .map(|i| {
            (0..(i % 2 + 1))
                .map(|k| format!("t{}_{k}", offset + i as i32))
                .collect()
        })
        .collect();

    let mut fw =
        FileWriter::new(Cursor::new(Vec::new()), "part.root", &Options::default()).unwrap();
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
        vec![
            MemorySource(f0),
            MemorySource(f1),
            MemorySource(f2),
            MemorySource(f3),
        ],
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
    let pts = chain
        .read_range("jet_pt", 1, 10)
        .unwrap()
        .jagged_f32()
        .unwrap();
    assert_eq!(pts.len(), 9);
    assert_eq!(pts[0], vec![1.0]); // file 0 entry 1
    assert_eq!(pts[1], vec![2.0, 2.5]); // file 0 entry 2
    assert_eq!(pts[2], Vec::<f32>::new()); // file 0 entry 3
    assert_eq!(pts[3], Vec::<f32>::new()); // file 2 entry 0 (offset 10)
    assert_eq!(pts[4], vec![11.0]); // file 2 entry 1
    assert_eq!(pts[8], Vec::<f32>::new()); // file 3 entry 0 (offset 100)

    // Cross-file scalar strings and vector<string>
    let labels = chain.read_strings("label", 3, 10).unwrap();
    assert_eq!(
        labels,
        vec!["ev_3", "ev_10", "ev_11", "ev_12", "ev_13", "ev_14", "ev_100"]
    );
    let tags = chain.read_string_vectors("tags", 3, 6).unwrap();
    assert_eq!(
        tags,
        vec![vec!["t3_0", "t3_1"], vec!["t10_0"], vec!["t11_0", "t11_1"]]
    );

    // Batch iteration across entire chain
    let batches: Vec<Vec<i32>> = chain
        .iter_range("id", 5)
        .map(|r| r.unwrap().to_i32_vec().unwrap())
        .collect();
    assert_eq!(
        batches,
        vec![
            vec![0, 1, 2, 3, 10],
            vec![11, 12, 13, 14, 100],
            vec![101, 102]
        ]
    );

    // Aggregated ReadStats match sum of per-file stats (including atomic range_count, tracing off by default)
    let total = chain.stats();
    let per = chain.file_stats();
    assert_eq!(per.len(), 4);
    assert_eq!(
        total.requests,
        per.iter().map(|(_, s)| s.requests).sum::<u64>()
    );
    assert_eq!(
        total.range_count,
        per.iter().map(|(_, s)| s.range_count).sum::<u64>()
    );
    assert_eq!(total.bytes, per.iter().map(|(_, s)| s.bytes).sum::<u64>());
    assert!(total.requests > 0 && total.range_count > 0 && total.bytes > 0);
    assert!(total.ranges.is_empty());

    // Out-of-range error
    assert!(matches!(
        chain.read_range("id", 0, 13),
        Err(Error::EntryOutOfRange { .. })
    ));
    assert!(matches!(
        chain.read_range("id", 5, 3),
        Err(Error::EntryOutOfRange { .. })
    ));
    // Empty slice returns empty Values of the right kind
    let empty = chain.read_range("id", 4, 4).unwrap();
    assert_eq!(empty.len(), 0);
    assert_eq!(empty.to_i32_vec().unwrap(), Vec::<i32>::new());
}

#[test]
fn tree_chain_reads_nested_vectors_and_unsplit_objects_across_real_fixtures() {
    // Chain tree_v05.root twice for nested vectors
    let chain = TreeChain::open(
        vec![
            LocalFile::open(vector_path("tree_v05.root")).unwrap(),
            LocalFile::open(vector_path("tree_v05.root")).unwrap(),
        ],
        "Events",
    )
    .unwrap();
    let single = RootFile::open(LocalFile::open(vector_path("tree_v05.root")).unwrap()).unwrap();
    let t = single.tree("Events").unwrap();
    let n = t.entries;
    assert_eq!(chain.entries(), 2 * n);

    let one = single
        .read_nested_range(t.branch("vvf").unwrap(), 0, n)
        .unwrap();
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
    fw1.add_tree(
        "",
        &Tree::new("t", vec![("x".into(), Column::I32(vec![1, 2]))]),
    )
    .unwrap();
    let b1 = fw1.finish().unwrap().into_inner();

    let mut fw2 = FileWriter::new(Cursor::new(Vec::new()), "b.root", &Options::default()).unwrap();
    fw2.add_tree(
        "",
        &Tree::new("t", vec![("x".into(), Column::F64(vec![3.0, 4.0]))]),
    )
    .unwrap();
    let b2 = fw2.finish().unwrap().into_inner();

    let chain = TreeChain::open(vec![MemorySource(b1), MemorySource(b2)], "t").unwrap();
    assert!(matches!(
        chain.read_range("x", 0, 4),
        Err(Error::Unsupported(_))
    ));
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
        &Histogram::new(
            HistogramClass::TH1D,
            "h",
            "h",
            Axis::Fixed {
                bins: 2,
                min: 0.0,
                max: 2.0,
            },
        )
        .with_values(&[1.0, 2.0]),
    )
    .unwrap();
    fw.add_parameter("", &Parameter::f64("lumi", 138.0))
        .unwrap();
    fw.add_obj_string("", "tag", &ObjString::with_unique_id("v0.5.0", 7))
        .unwrap();
    {
        let mut nt = fw
            .create_rntuple(
                "data",
                "events",
                schema.clone(),
                RNTupleWriteOptions::default().with_compression(Compression::Zstd(1)),
            )
            .unwrap();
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
    let mut updater =
        FileUpdater::new(Cursor::new(file1_bytes.clone()), &Options::default()).unwrap();
    {
        let mut nt = updater
            .create_rntuple(
                "data",
                "events_extra",
                schema.clone(),
                RNTupleWriteOptions::default().with_compression(Compression::Zlib(1)),
            )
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
    let mut fw_empty =
        FileWriter::new(Cursor::new(Vec::new()), "empty.root", &Options::default()).unwrap();
    fw_empty
        .create_rntuple("data", "events", schema, RNTupleWriteOptions::default())
        .unwrap()
        .finish()
        .unwrap();
    let empty_bytes = fw_empty.finish().unwrap().into_inner();

    let chain = RNTupleChain::open(
        vec![
            MemorySource(file1_bytes),
            MemorySource(empty_bytes),
            MemorySource(file2_bytes.clone()),
        ],
        "data/events",
    )
    .unwrap();
    assert_eq!(chain.entries(), 10);
    assert_eq!(chain.file_entries(), &[5, 0, 5]);
    assert_eq!(chain.file_for(4), Some((0, 4)));
    assert_eq!(chain.file_for(5), Some((2, 0)));
    assert_eq!(chain.file_for(10), None);

    let ids = chain
        .read_field("id", 2, 8)
        .unwrap()
        .into_values()
        .unwrap()
        .to_i32_vec()
        .unwrap();
    assert_eq!(ids, vec![2, 3, 4, 0, 1, 2]);
    let pts = chain
        .read_field("pts", 3, 7)
        .unwrap()
        .into_values()
        .unwrap()
        .jagged_f32()
        .unwrap();
    assert_eq!(
        pts,
        vec![
            vec![0.5, 1.5, 2.5],
            vec![0.5, 1.5, 2.5, 3.5],
            vec![],
            vec![0.5]
        ]
    );

    let FieldData::Strings { offsets, bytes } = chain.read_field("name", 3, 7).unwrap() else {
        panic!("expected strings")
    };
    let names: Vec<&str> = offsets
        .windows(2)
        .map(|w| std::str::from_utf8(&bytes[w[0] as usize..w[1] as usize]).unwrap())
        .collect();
    assert_eq!(names, vec!["e3", "e4", "e0", "e1"]);

    // Batch iterator
    let batched: Vec<Vec<i32>> = chain
        .iter_field("id", 4)
        .map(|r| r.unwrap().into_values().unwrap().to_i32_vec().unwrap())
        .collect();
    assert_eq!(
        batched,
        vec![vec![0, 1, 2, 3], vec![4, 0, 1, 2], vec![3, 4]]
    );

    // Verify FileUpdater's appended RNTuple reads cleanly too
    let rf2 = RootFile::open(MemorySource(file2_bytes)).unwrap();
    let extra = rf2.rntuple_at("data/events_extra").unwrap();
    assert_eq!(extra.entries, 4);
    assert_eq!(
        rf2.read_field(&extra, "id", 0, 4)
            .unwrap()
            .into_values()
            .unwrap()
            .to_i32_vec()
            .unwrap(),
        vec![10, 11, 12, 13]
    );

    // Multi-field coalesced read matches individual read_field calls across files
    let multi = chain.read_fields(&["id", "pts", "name"], 2, 8).unwrap();
    assert_eq!(multi.len(), 3);
    assert_eq!(multi[0], chain.read_field("id", 2, 8).unwrap());
    assert_eq!(multi[1], chain.read_field("pts", 2, 8).unwrap());
    assert_eq!(multi[2], chain.read_field("name", 2, 8).unwrap());
    assert!(chain.read_fields(&[], 0, 5).unwrap().is_empty());
    let empty_multi = chain.read_fields(&["id", "pts"], 3, 3).unwrap();
    assert_eq!(
        empty_multi[0]
            .clone()
            .into_values()
            .unwrap()
            .to_i32_vec()
            .unwrap()
            .len(),
        0
    );

    // Stats aggregation
    let stats = chain.stats();
    assert_eq!(
        stats.bytes,
        chain.file_stats().iter().map(|(_, s)| s.bytes).sum::<u64>()
    );
    assert_eq!(
        stats.range_count,
        chain
            .file_stats()
            .iter()
            .map(|(_, s)| s.range_count)
            .sum::<u64>()
    );
    assert!(stats.range_count > 0 && stats.ranges.is_empty());
}

#[test]
fn tree_chain_read_branches_matches_single_reads() {
    let f0 = make_tree_file(4, 0);
    let f1 = make_tree_file(0, 4); // empty middle file
    let f2 = make_tree_file(5, 10);
    let f3 = make_tree_file(3, 100);
    let chain = TreeChain::open(
        vec![
            MemorySource(f0),
            MemorySource(f1),
            MemorySource(f2),
            MemorySource(f3),
        ],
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

struct TempDir(std::path::PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        static COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let id = COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "hep_root_{tag}_{}_{}_{}",
            std::process::id(),
            id,
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        TempDir(dir)
    }

    fn path(&self) -> &std::path::Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn make_small_tree_file(n_entries: usize, offset: i32) -> Vec<u8> {
    let ids: Vec<i32> = (0..n_entries).map(|i| offset + i as i32).collect();
    let pts: Vec<Vec<f32>> = (0..n_entries)
        .map(|i| {
            (0..(i % 3))
                .map(|k| (offset + i as i32) as f32 + 0.5 * k as f32)
                .collect()
        })
        .collect();
    let mut opts = Options::default();
    opts.compression = Compression::None;
    let mut fw = FileWriter::new(Cursor::new(Vec::new()), "small.root", &opts).unwrap();
    fw.add_tree(
        "sub",
        &Tree::new(
            "Events",
            vec![
                ("id".into(), Column::I32(ids)),
                ("jet_pt".into(), Column::vec_f32(pts)),
            ],
        ),
    )
    .unwrap();
    fw.finish().unwrap().into_inner()
}

#[test]
fn tree_chain_glob_and_iter_branches_across_files() {
    // 1. Glob over existing multi-codec fixture files (`*` wildcard, sorted order).
    let pattern = format!("{}/tests/vectors/codecs-*.root", env!("CARGO_MANIFEST_DIR"));
    let chain = TreeChain::glob(&pattern, "Events").unwrap();
    assert_eq!(chain.files().len(), 5);
    assert_eq!(chain.entries(), 35);

    let full = chain.read_branches(&["f4", "pt"], 0, 35).unwrap();
    let mut got_f4 = Vec::new();
    let mut got_pt = Vec::new();
    let mut batches = 0usize;
    for batch in chain.iter_branches(&["f4", "pt"], 3) {
        let cols = batch.unwrap();
        assert_eq!(cols.len(), 2);
        got_f4.extend(cols[0].to_f32_vec().unwrap());
        got_pt.extend(cols[1].jagged_f32().unwrap());
        batches += 1;
    }
    assert!(batches >= 5);
    assert_eq!(got_f4, full[0].to_f32_vec().unwrap());
    assert_eq!(got_pt, full[1].jagged_f32().unwrap());

    // 2. Multi-segment glob with `?` and `*`, ignoring hidden dotfiles, sorted deterministically.
    let tmp = TempDir::new("glob");
    let d1 = tmp.path().join("run_1");
    let d2 = tmp.path().join("run_2");
    let d_skip = tmp.path().join("run_10");
    std::fs::create_dir_all(&d1).unwrap();
    std::fs::create_dir_all(&d2).unwrap();
    std::fs::create_dir_all(&d_skip).unwrap();
    std::fs::write(d1.join("part_a.root"), make_small_tree_file(3, 10)).unwrap();
    std::fs::write(d1.join("part_b.root"), make_small_tree_file(0, 20)).unwrap(); // empty middle file
    std::fs::write(d1.join(".hidden.root"), make_small_tree_file(99, 999)).unwrap(); // dotfile excluded
    std::fs::write(d2.join("part_c.root"), make_small_tree_file(4, 100)).unwrap();
    std::fs::write(d_skip.join("part_z.root"), make_small_tree_file(5, 500)).unwrap(); // `?` won't match "10"

    let multi_pat = format!("{}/run_?/part_*.root", tmp.path().display());
    let gchain = TreeChain::glob(&multi_pat, "sub/Events").unwrap();
    assert_eq!(gchain.files().len(), 3);
    assert_eq!(gchain.entries(), 7);
    let mut ids = Vec::new();
    let mut pts = Vec::new();
    for batch in gchain.iter_branches(&["id", "jet_pt"], 2) {
        let cols = batch.unwrap();
        ids.extend(cols[0].to_i32_vec().unwrap());
        pts.extend(cols[1].jagged_f32().unwrap());
    }
    assert_eq!(ids, vec![10, 11, 12, 100, 101, 102, 103]);
    assert_eq!(pts.len(), 7);

    // Non-matching glob fails with Error::Io (NotFound).
    let missing = format!("{}/no_match_*.root", tmp.path().display());
    assert!(matches!(
        TreeChain::glob(&missing, "sub/Events"),
        Err(Error::Io(_))
    ));

    // TreeChain::iter_branches catches cross-file type mismatch cleanly.
    let mut fw1 = FileWriter::new(Cursor::new(Vec::new()), "a.root", &Options::default()).unwrap();
    fw1.add_tree(
        "",
        &Tree::new("t", vec![("x".into(), Column::I32(vec![1, 2]))]),
    )
    .unwrap();
    let b1 = fw1.finish().unwrap().into_inner();
    let mut fw2 = FileWriter::new(Cursor::new(Vec::new()), "b.root", &Options::default()).unwrap();
    fw2.add_tree(
        "",
        &Tree::new("t", vec![("x".into(), Column::F64(vec![3.0, 4.0]))]),
    )
    .unwrap();
    let b2 = fw2.finish().unwrap().into_inner();
    let bad_chain = TreeChain::open(vec![MemorySource(b1), MemorySource(b2)], "t").unwrap();
    let mut it = bad_chain.iter_branches(&["x"], 10);
    assert_eq!(
        it.next().unwrap().unwrap()[0].to_i32_vec().unwrap(),
        vec![1, 2]
    );
    assert!(matches!(it.next().unwrap(), Err(Error::Unsupported(_))));
    assert!(it.next().is_none(), "iterator must fuse after error");
}

#[test]
fn lazy_tree_chain_over_320_files_never_exceeds_max_open_4() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;

    use hep_root::chain::LazyTreeChain;
    use hep_root::ByteSource;

    struct HandleTracker {
        live: AtomicUsize,
        peak: AtomicUsize,
        opens: AtomicUsize,
    }

    impl HandleTracker {
        fn new() -> Arc<Self> {
            Arc::new(HandleTracker {
                live: AtomicUsize::new(0),
                peak: AtomicUsize::new(0),
                opens: AtomicUsize::new(0),
            })
        }
    }

    struct TrackedLocalFile {
        inner: LocalFile,
        tracker: Arc<HandleTracker>,
    }

    impl TrackedLocalFile {
        fn open(path: &std::path::Path, tracker: Arc<HandleTracker>) -> hep_root::Result<Self> {
            let inner = LocalFile::open(path)?;
            let now = tracker.live.fetch_add(1, Ordering::SeqCst) + 1;
            tracker.opens.fetch_add(1, Ordering::SeqCst);
            let mut prev = tracker.peak.load(Ordering::SeqCst);
            while now > prev {
                match tracker.peak.compare_exchange_weak(
                    prev,
                    now,
                    Ordering::SeqCst,
                    Ordering::SeqCst,
                ) {
                    Ok(_) => break,
                    Err(actual) => prev = actual,
                }
            }
            Ok(TrackedLocalFile { inner, tracker })
        }
    }

    impl Drop for TrackedLocalFile {
        fn drop(&mut self) {
            self.tracker.live.fetch_sub(1, Ordering::SeqCst);
        }
    }

    impl ByteSource for TrackedLocalFile {
        fn len(&self) -> u64 {
            self.inner.len()
        }

        fn read_at(&self, offset: u64, buf: &mut [u8]) -> hep_root::Result<()> {
            self.inner.read_at(offset, buf)
        }

        fn describe(&self) -> String {
            self.inner.describe()
        }
    }

    // Create 320 temporary small ROOT files (exceeding macOS default ulimit -n = 256!).
    const N_FILES: usize = 320;
    let tmp = TempDir::new("lazy320");
    let mut paths = Vec::with_capacity(N_FILES);
    let mut expected_ids = Vec::new();
    let mut expected_pts = Vec::new();
    let mut expected_counts = Vec::with_capacity(N_FILES);

    for i in 0..N_FILES {
        // Mix file lengths including occasional 0-entry files.
        let n_entries = if i % 40 == 17 { 0 } else { (i % 4) + 1 };
        let offset = (i as i32) * 10;
        let bytes = make_small_tree_file(n_entries, offset);
        let p = tmp.path().join(format!("part_{i:04}.root"));
        std::fs::write(&p, &bytes).unwrap();
        paths.push(p);
        expected_counts.push(n_entries as i64);
        for k in 0..n_entries {
            expected_ids.push(offset + k as i32);
            expected_pts.push(
                (0..(k % 3))
                    .map(|j| (offset + k as i32) as f32 + 0.5 * j as f32)
                    .collect::<Vec<f32>>(),
            );
        }
    }
    let total_entries = expected_ids.len() as i64;
    assert!(total_entries > 700);

    // 1. Tracked opener chain with max_open = 4: proves live open handles NEVER exceed 4!
    let tracker = HandleTracker::new();
    let openers: Vec<Box<dyn Fn() -> hep_root::Result<TrackedLocalFile> + Send + Sync>> = paths
        .iter()
        .map(|p| {
            let p = p.clone();
            let tr = Arc::clone(&tracker);
            Box::new(move || TrackedLocalFile::open(&p, Arc::clone(&tr)))
                as Box<dyn Fn() -> hep_root::Result<TrackedLocalFile> + Send + Sync>
        })
        .collect();
    let tracked = LazyTreeChain::from_openers(openers, "sub/Events", 4);
    assert_eq!(tracked.len(), N_FILES);
    assert_eq!(tracked.max_open(), 4);
    assert_eq!(
        tracker.live.load(Ordering::SeqCst),
        0,
        "no files opened until needed"
    );
    assert_eq!(tracker.opens.load(Ordering::SeqCst), 0);

    // entries() across all 320 files stays strictly <= 4 open handles.
    assert_eq!(tracked.entries().unwrap(), total_entries);
    assert!(
        tracker.peak.load(Ordering::SeqCst) <= 4,
        "peak={}",
        tracker.peak.load(Ordering::SeqCst)
    );
    assert!(tracked.open_count() <= 4);

    // read_range across a cross-file slice spanning many files.
    let slice_ids = tracked
        .read_range("id", 100, 350)
        .unwrap()
        .to_i32_vec()
        .unwrap();
    assert_eq!(slice_ids, expected_ids[100..350]);
    assert!(tracker.peak.load(Ordering::SeqCst) <= 4);
    assert!(tracked.open_count() <= 4);

    // read_branches across ALL 320 files.
    let all_cols = tracked
        .read_branches(&["id", "jet_pt"], 0, total_entries)
        .unwrap();
    assert_eq!(all_cols[0].to_i32_vec().unwrap(), expected_ids);
    assert_eq!(all_cols[1].jagged_f32().unwrap(), expected_pts);
    assert!(
        tracker.peak.load(Ordering::SeqCst) <= 4,
        "peak={}",
        tracker.peak.load(Ordering::SeqCst)
    );
    assert!(tracked.open_count() <= 4);

    // iter_branches across ALL 320 files using BranchBatches engine.
    let mut iter_ids = Vec::with_capacity(expected_ids.len());
    let mut iter_pts = Vec::with_capacity(expected_pts.len());
    for batch in tracked.iter_branches(&["id", "jet_pt"], 2) {
        let cols = batch.unwrap();
        iter_ids.extend(cols[0].to_i32_vec().unwrap());
        iter_pts.extend(cols[1].jagged_f32().unwrap());
        assert!(tracker.live.load(Ordering::SeqCst) <= 4);
    }
    assert_eq!(iter_ids, expected_ids);
    assert_eq!(iter_pts, expected_pts);
    assert!(
        tracker.peak.load(Ordering::SeqCst) <= 4,
        "peak={}",
        tracker.peak.load(Ordering::SeqCst)
    );
    assert!(tracked.stats().bytes > 0 && tracked.stats().requests > 0);
    drop(tracked);
    assert_eq!(
        tracker.live.load(Ordering::SeqCst),
        0,
        "all handles closed on drop"
    );

    // 2. LazyTreeChain::glob & LazyTreeChain::open_local over all 320 files with max_open = 4!
    let glob_pat = format!("{}/part_*.root", tmp.path().display());
    let glob_chain = LazyTreeChain::glob(&glob_pat, "sub/Events", 4).unwrap();
    assert_eq!(glob_chain.len(), N_FILES);
    assert_eq!(glob_chain.open_count(), 0);
    // Stream via iter_branches directly WITHOUT calling entries() first!
    let mut g_ids = Vec::with_capacity(expected_ids.len());
    for batch in glob_chain.iter_branches(&["id"], 10) {
        g_ids.extend(batch.unwrap()[0].to_i32_vec().unwrap());
        assert!(glob_chain.open_count() <= 4);
    }
    assert_eq!(g_ids, expected_ids);
    assert_eq!(glob_chain.entries().unwrap(), total_entries);

    let local_chain = LazyTreeChain::open_local(&paths, "sub/Events", 4).unwrap();
    assert_eq!(local_chain.entries().unwrap(), total_entries);
    assert_eq!(
        local_chain
            .read_range("id", 0, 25)
            .unwrap()
            .to_i32_vec()
            .unwrap(),
        expected_ids[..25]
    );
    assert!(local_chain.open_count() <= 4);

    // 3. Extreme bound max_open = 1 AND with_entries_hint (0 opens for entries(), validates lazily!).
    let tracker1 = HandleTracker::new();
    let openers1: Vec<Box<dyn Fn() -> hep_root::Result<TrackedLocalFile> + Send + Sync>> = paths
        [..20]
        .iter()
        .map(|p| {
            let p = p.clone();
            let tr = Arc::clone(&tracker1);
            Box::new(move || TrackedLocalFile::open(&p, Arc::clone(&tr)))
                as Box<dyn Fn() -> hep_root::Result<TrackedLocalFile> + Send + Sync>
        })
        .collect();
    let hinted = LazyTreeChain::from_openers(openers1, "sub/Events", 1)
        .with_entries_hint(expected_counts[..20].to_vec())
        .unwrap();
    let hinted_total: i64 = expected_counts[..20].iter().sum();
    assert_eq!(hinted.entries().unwrap(), hinted_total);
    assert_eq!(
        tracker1.opens.load(Ordering::SeqCst),
        0,
        "entries_hint must avoid opening any file"
    );
    // Reading entries from the tail opens file 0 for schema, evicts it, then opens tail files, keeping peak <= 1!
    let tail_start = hinted_total - 5;
    let tail_ids = hinted
        .read_range("id", tail_start, hinted_total)
        .unwrap()
        .to_i32_vec()
        .unwrap();
    assert_eq!(
        tail_ids,
        expected_ids[tail_start as usize..hinted_total as usize]
    );
    assert_eq!(
        tracker1.peak.load(Ordering::SeqCst),
        1,
        "max_open=1 must never exceed 1 live handle"
    );

    // Wrong entries hint is detected lazily on open.
    let mut bad_hints = expected_counts[..3].to_vec();
    bad_hints[1] += 5;
    let bad_hinted = LazyTreeChain::open_local(&paths[..3], "sub/Events", 2)
        .unwrap()
        .with_entries_hint(bad_hints)
        .unwrap();
    assert!(matches!(
        bad_hinted.read_range("id", 0, 5),
        Err(Error::SourceChanged(_))
    ));

    // 4. Lazy schema compatibility validation against file 0.
    let schema_dir = TempDir::new("lazy_schema");
    let p0 = schema_dir.path().join("s0.root");
    let p1 = schema_dir.path().join("s1.root");
    let p2 = schema_dir.path().join("s2.root");
    let mut fw0 = FileWriter::new(Cursor::new(Vec::new()), "s0.root", &Options::default()).unwrap();
    fw0.add_tree(
        "",
        &Tree::new("t", vec![("x".into(), Column::I32(vec![1, 2]))]),
    )
    .unwrap();
    std::fs::write(&p0, fw0.finish().unwrap().into_inner()).unwrap();
    let mut fw1 = FileWriter::new(Cursor::new(Vec::new()), "s1.root", &Options::default()).unwrap();
    fw1.add_tree(
        "",
        &Tree::new("t", vec![("x".into(), Column::I32(vec![3, 4]))]),
    )
    .unwrap();
    std::fs::write(&p1, fw1.finish().unwrap().into_inner()).unwrap();
    let mut fw2 = FileWriter::new(Cursor::new(Vec::new()), "s2.root", &Options::default()).unwrap();
    fw2.add_tree(
        "",
        &Tree::new("t", vec![("x".into(), Column::F64(vec![5.0, 6.0]))]),
    )
    .unwrap();
    std::fs::write(&p2, fw2.finish().unwrap().into_inner()).unwrap();

    // Opening succeeds lazily; reading files 0..1 succeeds; reaching file 2 fails schema validation!
    let mismatch = LazyTreeChain::open_local([&p0, &p1, &p2], "t", 2).unwrap();
    assert_eq!(
        mismatch
            .read_range("x", 0, 4)
            .unwrap()
            .to_i32_vec()
            .unwrap(),
        vec![1, 2, 3, 4]
    );
    assert!(matches!(
        mismatch.read_range("x", 0, 6),
        Err(Error::Unsupported(_))
    ));
    let mut mit = mismatch.iter_branches(&["x"], 10);
    assert_eq!(
        mit.next().unwrap().unwrap()[0].to_i32_vec().unwrap(),
        vec![1, 2]
    );
    assert_eq!(
        mit.next().unwrap().unwrap()[0].to_i32_vec().unwrap(),
        vec![3, 4]
    );
    assert!(matches!(mit.next().unwrap(), Err(Error::Unsupported(_))));
    assert!(mit.next().is_none());
}
