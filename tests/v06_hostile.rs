//! Hostile and adversarial input tests for all v0.6.0 subsystems:
//! 1. Pure-Rust merger (`merge_sources`): hostile/truncated/mutated files, directory cycles, huge key counts,
//!    incompatible schemas/classes, huge histogram/profile/efficiency bin counts, corrupt/truncated baskets on
//!    both fast-copy and re-encode paths, `ErrorOnMismatch` metadata conflicts, empty input list.
//! 2. Deeper RooFit / RooStats parsers (`parse_data_hist`, `parse_data_set`, `parse_hist_pdf`, `parse_formula_var`,
//!    `parse_model_config`, `parse_hypo_test_result`, `parse_hypo_test_inverter_result`, `parse_workspace`,
//!    `Workspace::diff`): huge array/bin/column/sampling counts, pointer cycles, corrupt inline `RooTreeDataStore`
//!    embedded `TBasket`s, truncated/bit-flipped `roofit_v06.root` objects & mutated `StreamerInfo`s, degenerate diffs.
//! 3. `TTree` → Format 1.0 `RNTuple` converter (`tree_to_rntuple`, `chain_to_rntuple`): corrupt baskets, huge entry
//!    counts, huge jagged counts, nested vector depth > `MAX_VECTOR_DEPTH`, truncated compressed streams, mismatched
//!    `TreeChain` schemas, 0 `batch_entries`, unsupported branches under `Error` vs `Skip`.
//! 4. Parallel decompression (`threads = 4`) across zlib/lz4/zstd/lzma `TBasket`s (`read_branches`) and RNTuple
//!    pages (`read_fields`): bad checksums, truncated blocks, huge declared uncompressed lengths — deterministic
//!    errors matching single-threaded mode with bounded peak memory and zero panics.
//!
//! Uses a counting global allocator (single test entry point so nothing else allocates concurrently while measuring).

use std::alloc::{GlobalAlloc, Layout, System};
use std::io::Cursor;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

use hep_root::bulk::Values;
use hep_root::columns::{Kind, MAX_VECTOR_DEPTH};
use hep_root::convert::{
    chain_to_rntuple, infer_rntuple_schema, tree_to_rntuple, ConvertOptions,
    UnsupportedBranchPolicy,
};
use hep_root::file::{parse_directory, parse_header};
use hep_root::rntuple::{
    xxh3, FieldData, FieldSpec, RNTupleFileWriter, RNTupleSchema, RNTupleWriteOptions,
};
use hep_root::roofit::{self, Category, Dataset, NamedSet, Node, Variable, Workspace};
use hep_root::source::MemorySource;
use hep_root::streamer_info::{
    parse_streamer_infos, stl, types, Counter, ElementKind, StreamerElement, StreamerInfo,
};
use hep_root::write::{
    Axis, Column, Compression, Directory, Efficiency, FileWriter, Graph, Histogram, HistogramClass,
    Named, ObjString, Options, Parameter, Profile, Tree as WriteTree,
};
use hep_root::{
    merge_sources, EfficiencyStatistic, Error, MergeOptions, MetadataConflictPolicy,
    ProfileErrorMode, RootFile, TreeChain,
};

struct Counting;

static HELD: AtomicUsize = AtomicUsize::new(0);
static MOST: AtomicUsize = AtomicUsize::new(0);
static LARGEST_ALLOC: AtomicUsize = AtomicUsize::new(0);

fn took(bytes: usize) {
    LARGEST_ALLOC.fetch_max(bytes, Relaxed);
    MOST.fetch_max(HELD.fetch_add(bytes, Relaxed) + bytes, Relaxed);
}

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        took(layout.size());
        System.alloc(layout)
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        took(layout.size());
        System.alloc_zeroed(layout)
    }

    unsafe fn realloc(&self, pointer: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        HELD.fetch_sub(layout.size(), Relaxed);
        took(size);
        System.realloc(pointer, layout, size)
    }

    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        HELD.fetch_sub(layout.size(), Relaxed);
        System.dealloc(pointer, layout)
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

fn measure<T>(run: impl FnOnce() -> T) -> (T, usize, usize) {
    let before = HELD.load(Relaxed);
    MOST.store(before, Relaxed);
    LARGEST_ALLOC.store(0, Relaxed);
    let out = run();
    let peak = MOST.load(Relaxed).saturating_sub(before);
    let largest = LARGEST_ALLOC.load(Relaxed);
    (out, peak, largest)
}

const MIB: usize = 1 << 20;

fn fixture(name: &str) -> Vec<u8> {
    std::fs::read(format!(
        "{}/tests/vectors/{name}",
        env!("CARGO_MANIFEST_DIR")
    ))
    .unwrap()
}

fn fixed_write_opts(compression: Compression) -> Options {
    let mut o = Options::default();
    o.compression = compression;
    o.time = Some(1_795_700_525);
    o.uuid = Some([0x42; 16]);
    o
}

fn fixed_merge_opts(compression: Compression) -> MergeOptions {
    MergeOptions::default()
        .with_compression(compression)
        .with_time(1_795_700_525)
        .with_uuid([0x24; 16])
}

fn open_mem(bytes: Vec<u8>) -> RootFile<MemorySource> {
    RootFile::open(MemorySource(bytes)).unwrap()
}

fn put_u32_be(buf: &mut [u8], at: usize, value: u32) {
    buf[at..at + 4].copy_from_slice(&value.to_be_bytes());
}

fn put_i32_be(buf: &mut [u8], at: usize, value: i32) {
    buf[at..at + 4].copy_from_slice(&value.to_be_bytes());
}

fn put_i64_be(buf: &mut [u8], at: usize, value: i64) {
    buf[at..at + 8].copy_from_slice(&value.to_be_bytes());
}

fn put_u24_le(buf: &mut [u8], at: usize, value: u32) {
    buf[at] = (value & 0xff) as u8;
    buf[at + 1] = ((value >> 8) & 0xff) as u8;
    buf[at + 2] = ((value >> 16) & 0xff) as u8;
}

fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack.windows(needle.len()).position(|w| w == needle)
}

// ---------------------------------------------------------------------------
// Streamed ROOT record builders for hand-crafted RooFit/RooStats hostile inputs
// ---------------------------------------------------------------------------

fn se(kind: ElementKind, name: &str, type_code: i32, type_name: &str) -> StreamerElement {
    StreamerElement {
        kind,
        name: name.into(),
        title: String::new(),
        type_code,
        type_name: type_name.into(),
        size: 0,
        array_length: 0,
        array_dim: 0,
        max_index: [0; 5],
        counter: None,
        base_version: None,
        stl: None,
    }
}

fn se_base(name: &str, type_code: i32, base_version: i32) -> StreamerElement {
    let mut e = se(ElementKind::Base, name, type_code, "BASE");
    e.base_version = Some(base_version);
    e
}

fn se_counter_dbl(name: &str, counter: &str, class: &str, version: i32) -> StreamerElement {
    let mut e = se(
        ElementKind::BasicPointer,
        name,
        types::OFFSET_P + types::DOUBLE,
        "Double_t*",
    );
    e.counter = Some(Counter {
        name: counter.into(),
        class: class.into(),
        version,
    });
    e
}

fn si(class: &str, version: i32, elements: Vec<StreamerElement>) -> StreamerInfo {
    StreamerInfo {
        class: class.into(),
        version,
        checksum: 0,
        elements,
    }
}

fn rec(version: u16, body: &[u8]) -> Vec<u8> {
    let mut out = (0x4000_0000u32 | (body.len() as u32 + 2))
        .to_be_bytes()
        .to_vec();
    out.extend(version.to_be_bytes());
    out.extend(body);
    out
}

fn tstr(s: &str) -> Vec<u8> {
    let mut out = vec![s.len() as u8];
    out.extend_from_slice(s.as_bytes());
    out
}

fn tobject_bytes() -> Vec<u8> {
    let mut out = 1u16.to_be_bytes().to_vec();
    out.extend(0u32.to_be_bytes());
    out.extend(0x0300_0000u32.to_be_bytes());
    out
}

fn tnamed_bytes(name: &str, title: &str) -> Vec<u8> {
    let mut body = tobject_bytes();
    body.extend(tstr(name));
    body.extend(tstr(title));
    rec(1, &body)
}

fn ptr_new(class: &str, obj_bytes: &[u8]) -> Vec<u8> {
    let mut body = 0xFFFF_FFFFu32.to_be_bytes().to_vec();
    body.extend_from_slice(class.as_bytes());
    body.push(0);
    body.extend_from_slice(obj_bytes);
    let mut out = (0x4000_0000u32 | body.len() as u32).to_be_bytes().to_vec();
    out.extend(body);
    out
}

fn tobjarray_bytes(items: &[Vec<u8>]) -> Vec<u8> {
    let mut body = tobject_bytes();
    body.extend(tstr(""));
    body.extend((items.len() as i32).to_be_bytes());
    body.extend(0i32.to_be_bytes());
    for it in items {
        body.extend_from_slice(it);
    }
    rec(3, &body)
}

// ---------------------------------------------------------------------------
// High-entropy deterministic PRNG & large compressed builders for parallel tests
// ---------------------------------------------------------------------------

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

fn build_parallel_tree_bytes(compression: Compression, entries: usize, seed: u64) -> Vec<u8> {
    let mut rng = Rng::new(seed);
    let mut xs = Vec::with_capacity(entries);
    let mut ks = Vec::with_capacity(entries);
    for _ in 0..entries {
        xs.push(rng.next_f64());
        ks.push((rng.next_u64() & 0x00FF_FFFF_FFFF_0000) as i64);
    }
    let mut dir = Directory::new();
    dir.add_tree(WriteTree::new(
        "Events",
        vec![("x".into(), Column::F64(xs)), ("k".into(), Column::I64(ks))],
    ))
    .unwrap();
    let mut opts = fixed_write_opts(compression);
    opts.basket_size = 16_384;
    dir.to_bytes("par_hostile.root", &opts).unwrap()
}

fn build_parallel_rntuple_bytes(
    compression: Compression,
    checksums: bool,
    entries: usize,
    seed: u64,
) -> Vec<u8> {
    let mut rng = Rng::new(seed);
    let schema = RNTupleSchema::new()
        .with_description("parallel hostile")
        .field("x", FieldSpec::F64)
        .field("k", FieldSpec::I64);
    let opts = RNTupleWriteOptions::default()
        .with_compression(compression)
        .with_page_size(16 * 1024)
        .with_cluster_entries((entries / 3).max(1) as u64)
        .with_checksums(checksums)
        .with_time(1_795_700_525)
        .with_uuid([seed as u8; 16]);
    let mut x_bytes = Vec::with_capacity(entries * 8);
    let mut k_bytes = Vec::with_capacity(entries * 8);
    for _ in 0..entries {
        x_bytes.extend_from_slice(&rng.next_f64().to_le_bytes());
        k_bytes.extend_from_slice(&((rng.next_u64() & 0x00FF_FFFF_FFFF_0000) as i64).to_le_bytes());
    }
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
    ];
    let mut writer = RNTupleFileWriter::new(
        Cursor::new(Vec::new()),
        "par_nt.root",
        "events",
        schema,
        opts,
    )
    .unwrap();
    writer.fill_batch(&batch).unwrap();
    writer.finish().unwrap().into_inner()
}

// ===========================================================================
// 1. Merger (`merge_sources`) hostile tests
// ===========================================================================

fn test_merger_hostile() {
    // 1a. Empty input list
    {
        let empty: &[RootFile<MemorySource>] = &[];
        let (res, peak, largest) = measure(|| {
            merge_sources(
                empty,
                Cursor::new(Vec::new()),
                "empty.root",
                &fixed_merge_opts(Compression::None),
            )
        });
        assert!(matches!(res, Err(Error::Unsupported(_))));
        assert!(
            peak < MIB && largest < MIB,
            "merge empty: peak={peak}, largest={largest}"
        );
    }

    // 1b. Directory cycle loops (self-cycle, parent-cycle, mutual cycle) & depth > MAX_DIR_DEPTH
    {
        // Build file with root -> sub -> child
        let mut fw = FileWriter::new(
            Cursor::new(Vec::new()),
            "dirs.root",
            &fixed_write_opts(Compression::None),
        )
        .unwrap();
        fw.mkdir("sub/child").unwrap();
        fw.add_parameter("sub/child", &Parameter::i32("p", 1))
            .unwrap();
        let base = fw.finish().unwrap().into_inner();
        let orig = open_mem(base.clone());
        let hdr = parse_header(&base).unwrap();
        let root_dir_off = (hdr.begin + hdr.nbytes_name as u64) as usize;
        let root_dir = parse_directory(&base[root_dir_off..], root_dir_off as u64).unwrap();
        let sub_key = orig.key("sub").unwrap().clone();
        let sub_dir_off = (sub_key.seek_key + sub_key.key_len as u64) as usize;
        let sub_dir = parse_directory(&base[sub_dir_off..], sub_dir_off as u64).unwrap();

        // Patch sub's TDirectory::fSeekKeys & fNbytesKeys to point to root's KeysList -> self-cycle!
        // TDirectory layout: version(2) datime_c(4) datime_m(4) nbytes_keys(4) nbytes_name(4) seek_dir(4/8) seek_parent(4/8) seek_keys(4/8)
        let mut self_cycle = base.clone();
        let large_dir = (sub_dir.version as i16) > 1000;
        put_u32_be(&mut self_cycle, sub_dir_off + 10, root_dir.nbytes_keys);
        if large_dir {
            self_cycle[sub_dir_off + 34..sub_dir_off + 42]
                .copy_from_slice(&root_dir.seek_keys.to_be_bytes());
        } else {
            put_u32_be(&mut self_cycle, sub_dir_off + 26, root_dir.seek_keys as u32);
        }
        let rf = open_mem(self_cycle);
        let (res, peak, largest) = measure(|| {
            merge_sources(
                &[rf],
                Cursor::new(Vec::new()),
                "out.root",
                &fixed_merge_opts(Compression::None),
            )
        });
        assert!(
            matches!(res, Err(Error::Format { ref message, .. }) if message.contains("cycle")),
            "self-cycle: {res:?}"
        );
        assert!(
            peak < 2 * MIB && largest < MIB,
            "self-cycle alloc: peak={peak}, largest={largest}"
        );

        // Patch child's TKey::fSeekKey inside sub's KeysList to point back to root (header.begin = 100) -> parent-cycle!
        let child_key = orig
            .directory_keys(&sub_key)
            .unwrap()
            .into_iter()
            .find(|k| k.name == "child")
            .unwrap();
        let mut parent_cycle = base.clone();
        let kl_start = sub_dir.seek_keys as usize;
        let kl_end = kl_start + sub_dir.nbytes_keys as usize;
        let needle = (child_key.seek_key as u32).to_be_bytes();
        let rel = find_subslice(&parent_cycle[kl_start..kl_end], &needle)
            .expect("locate child fSeekKey in KeysList");
        put_u32_be(&mut parent_cycle, kl_start + rel, hdr.begin as u32);
        let rf_parent = open_mem(parent_cycle);
        let (res, peak, largest) = measure(|| {
            merge_sources(
                &[rf_parent],
                Cursor::new(Vec::new()),
                "out.root",
                &fixed_merge_opts(Compression::None),
            )
        });
        assert!(
            matches!(res, Err(Error::Format { ref message, .. }) if message.contains("cycle")),
            "parent-cycle: {res:?}"
        );
        assert!(
            peak < 2 * MIB && largest < MIB,
            "parent-cycle alloc: peak={peak}, largest={largest}"
        );

        // Patch child's fSeekKeys to point back to sub's KeysList -> 2-node mutual cycle (sub -> child -> child...)
        let mut mutual = base.clone();
        let child_dir_off = (child_key.seek_key + child_key.key_len as u64) as usize;
        let child_dir = parse_directory(&base[child_dir_off..], child_dir_off as u64).unwrap();
        put_u32_be(&mut mutual, child_dir_off + 10, sub_dir.nbytes_keys);
        if (child_dir.version as i16) > 1000 {
            mutual[child_dir_off + 34..child_dir_off + 42]
                .copy_from_slice(&sub_dir.seek_keys.to_be_bytes());
        } else {
            put_u32_be(&mut mutual, child_dir_off + 26, sub_dir.seek_keys as u32);
        }
        let rf_mut = open_mem(mutual);
        let (res, peak, largest) = measure(|| {
            merge_sources(
                &[rf_mut],
                Cursor::new(Vec::new()),
                "out.root",
                &fixed_merge_opts(Compression::None),
            )
        });
        assert!(
            matches!(res, Err(Error::Format { ref message, .. }) if message.contains("cycle")),
            "mutual-cycle: {res:?}"
        );
        assert!(peak < 2 * MIB && largest < MIB);

        // Exceeding MAX_DIR_DEPTH (65 nested subdirectories)
        let mut deep_fw = FileWriter::new(
            Cursor::new(Vec::new()),
            "deep.root",
            &fixed_write_opts(Compression::None),
        )
        .unwrap();
        let deep_path = (0..65)
            .map(|i| format!("d{i}"))
            .collect::<Vec<_>>()
            .join("/");
        deep_fw.mkdir(&deep_path).unwrap();
        let deep_rf = open_mem(deep_fw.finish().unwrap().into_inner());
        let (res, peak, largest) = measure(|| {
            merge_sources(
                &[deep_rf],
                Cursor::new(Vec::new()),
                "out.root",
                &fixed_merge_opts(Compression::None),
            )
        });
        assert!(
            matches!(res, Err(Error::Unsupported(ref m)) if m.contains("depth")),
            "deep dir: {res:?}"
        );
        assert!(peak < 4 * MIB && largest < MIB);
    }

    // 1c. Huge key count in subdirectory KeysList (claims u32::MAX keys in small buffer)
    {
        let mut fw = FileWriter::new(
            Cursor::new(Vec::new()),
            "hugekeys.root",
            &fixed_write_opts(Compression::None),
        )
        .unwrap();
        fw.add_parameter("sub", &Parameter::i32("x", 1)).unwrap();
        let mut bytes = fw.finish().unwrap().into_inner();
        let orig = open_mem(bytes.clone());
        let sub_key = orig.key("sub").unwrap().clone();
        let sub_dir_off = (sub_key.seek_key + sub_key.key_len as u64) as usize;
        let sub_dir = parse_directory(&bytes[sub_dir_off..], sub_dir_off as u64).unwrap();
        // Read list TKey header to find fKeylen, then overwrite the u32 key count immediately after it.
        let kl_off = sub_dir.seek_keys as usize;
        let list_key_len = u16::from_be_bytes([bytes[kl_off + 14], bytes[kl_off + 15]]) as usize;
        put_u32_be(&mut bytes, kl_off + list_key_len, u32::MAX);
        let rf = open_mem(bytes);
        let (res, peak, largest) = measure(|| {
            merge_sources(
                &[rf],
                Cursor::new(Vec::new()),
                "out.root",
                &fixed_merge_opts(Compression::None),
            )
        });
        assert!(
            matches!(res, Err(Error::Format { .. })),
            "huge key count: {res:?}"
        );
        assert!(
            peak < 2 * MIB && largest < MIB,
            "huge key count alloc: peak={peak}, largest={largest}"
        );
    }

    // 1d. Incompatible histograms, profiles, efficiencies, graphs, trees, RNTuples, metadata conflicts
    {
        type MemWriter = FileWriter<Cursor<Vec<u8>>>;
        let wrap = |build: &dyn Fn(&mut MemWriter)| -> RootFile<MemorySource> {
            let mut fw = FileWriter::new(
                Cursor::new(Vec::new()),
                "in.root",
                &fixed_write_opts(Compression::None),
            )
            .unwrap();
            build(&mut fw);
            open_mem(fw.finish().unwrap().into_inner())
        };
        let ax2 = Axis::Fixed {
            bins: 2,
            min: 0.0,
            max: 2.0,
        };
        let ax3 = Axis::Fixed {
            bins: 3,
            min: 0.0,
            max: 3.0,
        };

        let mismatch_pairs: Vec<(
            &str,
            RootFile<MemorySource>,
            RootFile<MemorySource>,
            MergeOptions,
        )> = vec![
            (
                "hist_bins",
                wrap(&|fw| {
                    fw.add_histogram(
                        "",
                        &Histogram::new(HistogramClass::TH1D, "h", "", ax2.clone()),
                    )
                    .unwrap();
                }),
                wrap(&|fw| {
                    fw.add_histogram(
                        "",
                        &Histogram::new(HistogramClass::TH1D, "h", "", ax3.clone()),
                    )
                    .unwrap();
                }),
                fixed_merge_opts(Compression::None),
            ),
            (
                "hist_class",
                wrap(&|fw| {
                    fw.add_histogram(
                        "",
                        &Histogram::new(HistogramClass::TH1I, "h", "", ax2.clone()),
                    )
                    .unwrap();
                }),
                wrap(&|fw| {
                    fw.add_histogram(
                        "",
                        &Histogram::new(HistogramClass::TH1D, "h", "", ax2.clone()),
                    )
                    .unwrap();
                }),
                fixed_merge_opts(Compression::None),
            ),
            (
                "profile_mode",
                wrap(&|fw| {
                    fw.add_profile("", &Profile::new("p", "", ax2.clone()))
                        .unwrap();
                }),
                wrap(&|fw| {
                    let mut p = Profile::new("p", "", ax2.clone());
                    p.error_mode = ProfileErrorMode::Spread;
                    fw.add_profile("", &p).unwrap();
                }),
                fixed_merge_opts(Compression::None),
            ),
            (
                "eff_stat",
                wrap(&|fw| {
                    let e = Efficiency::new(
                        "e",
                        "",
                        Histogram::new(HistogramClass::TH1D, "p", "", ax2.clone()),
                        Histogram::new(HistogramClass::TH1D, "t", "", ax2.clone()),
                    );
                    fw.add_efficiency("", &e).unwrap();
                }),
                wrap(&|fw| {
                    let mut e = Efficiency::new(
                        "e",
                        "",
                        Histogram::new(HistogramClass::TH1D, "p", "", ax2.clone()),
                        Histogram::new(HistogramClass::TH1D, "t", "", ax2.clone()),
                    );
                    e.statistic = EfficiencyStatistic::Wilson;
                    fw.add_efficiency("", &e).unwrap();
                }),
                fixed_merge_opts(Compression::None),
            ),
            (
                "graph_class",
                wrap(&|fw| {
                    fw.add_graph("", &Graph::new("g", "", vec![1.0], vec![2.0]))
                        .unwrap();
                }),
                wrap(&|fw| {
                    fw.add_graph(
                        "",
                        &Graph::with_errors("g", "", vec![1.0], vec![2.0], vec![0.1], vec![0.1]),
                    )
                    .unwrap();
                }),
                fixed_merge_opts(Compression::None),
            ),
            (
                "tree_schema",
                wrap(&|fw| {
                    fw.add_tree(
                        "",
                        &WriteTree::new("t", vec![("x".into(), Column::F64(vec![1.0]))]),
                    )
                    .unwrap();
                }),
                wrap(&|fw| {
                    fw.add_tree(
                        "",
                        &WriteTree::new("t", vec![("x".into(), Column::I32(vec![1]))]),
                    )
                    .unwrap();
                }),
                fixed_merge_opts(Compression::None),
            ),
            (
                "rntuple_schema",
                wrap(&|fw| {
                    let s = RNTupleSchema::new().field("x", FieldSpec::I32);
                    fw.create_rntuple("", "nt", s, RNTupleWriteOptions::default())
                        .unwrap()
                        .finish()
                        .unwrap();
                }),
                wrap(&|fw| {
                    let s = RNTupleSchema::new().field("x", FieldSpec::F64);
                    fw.create_rntuple("", "nt", s, RNTupleWriteOptions::default())
                        .unwrap()
                        .finish()
                        .unwrap();
                }),
                fixed_merge_opts(Compression::None),
            ),
            (
                "param_type_mismatch",
                wrap(&|fw| {
                    fw.add_parameter("", &Parameter::i32("k", 1)).unwrap();
                }),
                wrap(&|fw| {
                    fw.add_parameter("", &Parameter::f64("k", 2.0)).unwrap();
                }),
                fixed_merge_opts(Compression::None),
            ),
            (
                "objstring_conflict",
                wrap(&|fw| {
                    fw.add_obj_string("", "s", &ObjString::new("alpha"))
                        .unwrap();
                }),
                wrap(&|fw| {
                    fw.add_obj_string("", "s", &ObjString::new("beta")).unwrap();
                }),
                fixed_merge_opts(Compression::None)
                    .with_metadata_conflict(MetadataConflictPolicy::ErrorOnMismatch),
            ),
            (
                "named_conflict",
                wrap(&|fw| {
                    fw.add_named("", &Named::new("n", "t1")).unwrap();
                }),
                wrap(&|fw| {
                    fw.add_named("", &Named::new("n", "t2")).unwrap();
                }),
                fixed_merge_opts(Compression::None)
                    .with_metadata_conflict(MetadataConflictPolicy::ErrorOnMismatch),
            ),
        ];

        for (label, f0, f1, opts) in mismatch_pairs {
            let (res, peak, largest) =
                measure(|| merge_sources(&[f0, f1], Cursor::new(Vec::new()), "m.root", &opts));
            assert!(
                matches!(res, Err(Error::Unsupported(_))),
                "{label}: expected Unsupported, got {res:?}"
            );
            assert!(
                peak < 2 * MIB && largest < MIB,
                "{label}: peak={peak}, largest={largest}"
            );
        }
    }

    // 1e. Huge bin counts in histograms, profiles, and efficiencies inside small uncompressed keys
    {
        let sentinel_bins: i32 = 137;
        let ax = Axis::Fixed {
            bins: sentinel_bins as usize,
            min: 0.0,
            max: 137.0,
        };
        type MemWriter = FileWriter<Cursor<Vec<u8>>>;
        let build_and_patch = |label: &str, build: &dyn Fn(&mut MemWriter)| {
            let mut fw = FileWriter::new(
                Cursor::new(Vec::new()),
                "bigbins.root",
                &fixed_write_opts(Compression::None),
            )
            .unwrap();
            build(&mut fw);
            let mut bytes = fw.finish().unwrap().into_inner();
            let orig = open_mem(bytes.clone());
            let key = orig.keys().iter().find(|k| k.name == "obj").unwrap();
            let start = (key.seek_key + key.key_len as u64) as usize;
            let end = (key.seek_key + key.nbytes as u64) as usize;
            // Patch fNcells (= 139) and/or fNbins (= 137) inside the serialized object to i32::MAX!
            for needle_val in [sentinel_bins + 2, sentinel_bins] {
                let mut mutated = bytes.clone();
                if let Some(rel) = find_subslice(&mutated[start..end], &needle_val.to_be_bytes()) {
                    put_i32_be(&mut mutated, start + rel, i32::MAX);
                    let rf = open_mem(mutated);
                    let (res, peak, largest) = measure(|| {
                        merge_sources(
                            &[rf],
                            Cursor::new(Vec::new()),
                            "out.root",
                            &fixed_merge_opts(Compression::None),
                        )
                    });
                    assert!(
                        res.is_err(),
                        "{label} (patched {needle_val} -> i32::MAX) must fail"
                    );
                    assert!(
                        peak < 4 * MIB && largest < 2 * MIB,
                        "{label}: peak={peak}, largest={largest}"
                    );
                }
            }
            // Also mutate TArrayD::fN (last occurrence of 139) to i32::MAX
            if let Some(rel) = bytes[start..end]
                .windows(4)
                .rposition(|w| w == (sentinel_bins + 2).to_be_bytes())
            {
                put_i32_be(&mut bytes, start + rel, i32::MAX);
                let rf = open_mem(bytes);
                let (res, peak, largest) = measure(|| {
                    merge_sources(
                        &[rf],
                        Cursor::new(Vec::new()),
                        "out.root",
                        &fixed_merge_opts(Compression::None),
                    )
                });
                assert!(
                    res.is_err(),
                    "{label} (patched TArrayD::fN -> i32::MAX) must fail"
                );
                assert!(
                    peak < 4 * MIB && largest < 2 * MIB,
                    "{label} TArrayD: peak={peak}, largest={largest}"
                );
            }
        };

        build_and_patch("TH1D", &|fw| {
            fw.add_histogram(
                "",
                &Histogram::new(HistogramClass::TH1D, "obj", "", ax.clone()),
            )
            .unwrap();
        });
        build_and_patch("TProfile", &|fw| {
            fw.add_profile("", &Profile::new("obj", "", ax.clone()))
                .unwrap();
        });
        build_and_patch("TEfficiency", &|fw| {
            let e = Efficiency::new(
                "obj",
                "",
                Histogram::new(HistogramClass::TH1D, "p", "", ax.clone()),
                Histogram::new(HistogramClass::TH1D, "t", "", ax.clone()),
            );
            fw.add_efficiency("", &e).unwrap();
        });
    }

    // 1f. Truncated / corrupt compressed baskets during BOTH fast-copy and re-encode paths
    {
        let mut dir = Directory::new();
        let xs: Vec<f64> = (0..4000).map(|i| (i as f64) * 1.125 + 0.3).collect();
        dir.add_tree(WriteTree::new(
            "Events",
            vec![("x".into(), Column::F64(xs))],
        ))
        .unwrap();
        let mut wopts = fixed_write_opts(Compression::Lz4(1));
        wopts.basket_size = 4096;
        let tree_bytes = dir.to_bytes("tb.root", &wopts).unwrap();
        let probe = open_mem(tree_bytes.clone());
        let tree = probe.tree("Events").unwrap();
        let bx = tree.branch("x").unwrap();
        assert!(bx.write_basket >= 2);
        let seek0 = bx.basket_seek[0] as usize;
        let nbytes0 = bx.basket_bytes[0] as usize;
        let key_len0 =
            u16::from_be_bytes([tree_bytes[seek0 + 14], tree_bytes[seek0 + 15]]) as usize;

        // Variant 1: corrupt compressed block header (bogus magic + huge comp size) -> fast-copy falls back & re-encode fails
        let mut corrupt_hdr = tree_bytes.clone();
        corrupt_hdr[seek0 + key_len0] = b'B';
        corrupt_hdr[seek0 + key_len0 + 1] = b'A';
        put_u24_le(&mut corrupt_hdr, seek0 + key_len0 + 3, 0xFF_FFFF);

        // Variant 2: corrupt compressed payload bytes after 9-byte header
        let mut corrupt_body = tree_bytes.clone();
        for b in &mut corrupt_body[seek0 + key_len0 + 9..seek0 + nbytes0] {
            *b ^= 0xFF;
        }

        // Variant 3: truncate compressed file mid-basket (keeping TTree metadata intact? No, mutate basket seek past EOF by truncating tail)
        // Here put basket 0's payload bytes into a corrupt state and also test truncated file directly.
        let mut truncated_file = tree_bytes.clone();
        truncated_file.truncate(seek0 + key_len0 + 5);

        for (label, bytes, expect_err_fast) in [
            ("corrupt_hdr", corrupt_hdr, true),
            ("corrupt_body", corrupt_body, false), // fast-copy copies verified 9-byte envelope without decompressing, re-encode MUST error!
        ] {
            // Re-encode path (fast_tree_copy = false AND different output codec Zstd)
            for opts in [
                fixed_merge_opts(Compression::Lz4(1)).with_fast_tree_copy(false),
                fixed_merge_opts(Compression::Zstd(1)).with_fast_tree_copy(true),
            ] {
                let rf = open_mem(bytes.clone());
                let (res, peak, largest) =
                    measure(|| merge_sources(&[rf], Cursor::new(Vec::new()), "m.root", &opts));
                assert!(res.is_err(), "{label} re-encode must fail");
                assert!(
                    peak < 4 * MIB && largest < 2 * MIB,
                    "{label} re-encode: peak={peak}, largest={largest}"
                );
            }
            // Fast-copy path (same codec Lz4, fast_tree_copy = true)
            let rf = open_mem(bytes);
            let opts = fixed_merge_opts(Compression::Lz4(1)).with_fast_tree_copy(true);
            let (res, peak, largest) =
                measure(|| merge_sources(&[rf], Cursor::new(Vec::new()), "m.root", &opts));
            if expect_err_fast {
                assert!(res.is_err(), "{label} fast-copy must fail");
            }
            assert!(
                peak < 4 * MIB && largest < 2 * MIB,
                "{label} fast-copy: peak={peak}, largest={largest}"
            );
        }
        // Truncated file fails at RootFile::open cleanly
        let (res, peak, _) = measure(|| RootFile::open(MemorySource(truncated_file)));
        assert!(res.is_err());
        assert!(peak < 2 * MIB);
    }

    // 1h. 0-field RNTuple with huge cluster.entries + tree_batch_entries = usize::MAX
    {
        // Build a valid 0-field RNTuple with 1 cluster of 7 entries (uncompressed), then patch cluster entries to 1 << 50
        let mut fw = FileWriter::new(
            Cursor::new(Vec::new()),
            "empty_rnt.root",
            &fixed_write_opts(Compression::None),
        )
        .unwrap();
        let mut rns = fw
            .create_rntuple(
                "",
                "nt",
                RNTupleSchema::new(),
                RNTupleWriteOptions::default().with_compression(Compression::None),
            )
            .unwrap();
        for _ in 0..7 {
            rns.fill(&[]).unwrap();
        }
        rns.finish().unwrap();
        let mut rbytes = fw.finish().unwrap().into_inner();
        let orig = open_mem(rbytes.clone());
        let nt = orig.rntuple_at("nt").unwrap();
        // Patch the 0-field cluster's 56-bit entry count (7) in BOTH the footer AND the page list envelope,
        // re-sealing both envelopes' trailing XXH3-64 checksums so RootFile::rntuple_at accepts 2^50 entries!
        let f_off = nt.anchor.seek_footer as usize;
        let f_len = nt.anchor.len_footer as usize;
        let huge = 1u64 << 50;
        let rel = find_subslice(&rbytes[f_off..f_off + f_len - 8], &7u64.to_le_bytes())
            .expect("find entry_span in footer");
        // Cluster group record layout: min_entry(8), entry_span(8) at rel, num_clusters(4) at rel+8,
        // page_list_length(8) at rel+12, Locator { size(4) at rel+20, offset(8) at rel+24 }.
        let pl_size = u32::from_le_bytes(
            rbytes[f_off + rel + 20..f_off + rel + 24]
                .try_into()
                .unwrap(),
        ) as usize;
        let pl_off = u64::from_le_bytes(
            rbytes[f_off + rel + 24..f_off + rel + 32]
                .try_into()
                .unwrap(),
        ) as usize;
        assert!(pl_size >= 16 && pl_off + pl_size <= rbytes.len());
        rbytes[f_off + rel..f_off + rel + 8].copy_from_slice(&huge.to_le_bytes());
        let f_sum = xxh3(&rbytes[f_off..f_off + f_len - 8]);
        rbytes[f_off + f_len - 8..f_off + f_len].copy_from_slice(&f_sum.to_le_bytes());

        let pl_rel = find_subslice(&rbytes[pl_off..pl_off + pl_size - 8], &7u64.to_le_bytes())
            .expect("find cluster entries in page list");
        rbytes[pl_off + pl_rel..pl_off + pl_rel + 8].copy_from_slice(&huge.to_le_bytes());
        let pl_sum = xxh3(&rbytes[pl_off..pl_off + pl_size - 8]);
        rbytes[pl_off + pl_size - 8..pl_off + pl_size].copy_from_slice(&pl_sum.to_le_bytes());

        let rf = open_mem(rbytes);
        let patched_nt = rf.rntuple_at("nt").unwrap();
        assert_eq!(
            patched_nt.entries, huge,
            "expected patched 0-field RNTuple with 2^50 entries"
        );
        let opts = fixed_merge_opts(Compression::None)
            .with_rntuple_options(RNTupleWriteOptions::default().with_cluster_entries(64));
        let (res, peak, largest) =
            measure(|| merge_sources(&[rf], Cursor::new(Vec::new()), "m.root", &opts));
        assert!(
            res.is_err(),
            "0-field RNTuple with huge cluster.entries must fail without hanging"
        );
        assert!(
            peak < 4 * MIB && largest < 2 * MIB,
            "0-field huge cluster: peak={peak}, largest={largest}"
        );

        // Merging a small tree with tree_batch_entries = usize::MAX must never wrap negative or loop infinitely.
        let mut d = Directory::new();
        d.add_tree(WriteTree::new(
            "t",
            vec![("x".into(), Column::I32(vec![1, 2, 3]))],
        ))
        .unwrap();
        let rf_max = open_mem(
            d.to_bytes("bmax.root", &fixed_write_opts(Compression::None))
                .unwrap(),
        );
        let opts_max = fixed_merge_opts(Compression::None)
            .with_fast_tree_copy(false)
            .with_tree_batch_entries(usize::MAX);
        let (res, peak, largest) =
            measure(|| merge_sources(&[rf_max], Cursor::new(Vec::new()), "m.root", &opts_max));
        assert!(
            res.is_ok(),
            "tree_batch_entries = usize::MAX must succeed cleanly: {res:?}"
        );
        assert!(peak < 4 * MIB && largest < 2 * MIB);
    }

    // 1g. Hostile / truncated / mutated TFiles sweep through RootFile::open + merge_sources
    {
        let base_files = [
            fixture("histograms.root"),
            fixture("codecs-lz4.root"),
            fixture("rntuple_types.root"),
        ];
        let pats: &[u32] = &[0x7FFF_FFFF, 0xFFFF_FFFF, 0x0000_0000];
        let opts_fast = fixed_merge_opts(Compression::Lz4(1)).with_fast_tree_copy(true);
        let opts_reenc = fixed_merge_opts(Compression::None).with_fast_tree_copy(false);
        for base in &base_files {
            for cut in (0..base.len().min(200))
                .step_by(29)
                .chain((200..base.len()).step_by(2048))
            {
                let slice = base[..cut].to_vec();
                let (_, peak, largest) = measure(|| {
                    if let Ok(rf) = RootFile::open(MemorySource(slice)) {
                        let _ = merge_sources(&[rf], Cursor::new(Vec::new()), "m.root", &opts_fast);
                    }
                });
                assert!(
                    peak < 16 * MIB && largest < 8 * MIB,
                    "merge trunc {cut}: peak={peak}, largest={largest}"
                );
            }
            for off in (0..base.len().saturating_sub(4)).step_by(389) {
                for &pat in pats {
                    let mut m = base.clone();
                    put_u32_be(&mut m, off, pat);
                    let (_, peak, largest) = measure(|| {
                        if let Ok(rf) = RootFile::open(MemorySource(m)) {
                            let _ = merge_sources(
                                &[rf],
                                Cursor::new(Vec::new()),
                                "m.root",
                                &opts_reenc,
                            );
                        }
                    });
                    assert!(
                        peak < 16 * MIB && largest < 8 * MIB,
                        "merge mut {off} {pat:#x}: peak={peak}, largest={largest}"
                    );
                }
            }
        }
    }
}

// ===========================================================================
// 2. Deeper RooFit / RooStats hostile tests
// ===========================================================================

fn test_roofit_deep_hostile() {
    // 2a. Huge _arrSize / _wgt / _sumw2 counts in small buffers (RooDataHist + RooHistPdf + RooFormulaVar + ModelConfig)
    {
        let infos = vec![
            si("RooArgSet", 3, {
                let mut e = se(ElementKind::Stl, "_list", types::STL, "vector<RooAbsArg*>");
                e.stl = Some((stl::VECTOR, 64));
                vec![e]
            }),
            si(
                "RooAbsData",
                7,
                vec![
                    se_base("TNamed", types::TNAMED, 1),
                    se(ElementKind::Object, "_vars", types::OBJECT, "RooArgSet"),
                ],
            ),
            si(
                "RooDataHist",
                5,
                vec![
                    se_base("RooAbsData", types::BASE, 7),
                    se(ElementKind::BasicType, "_arrSize", types::INT, "int"),
                    se_counter_dbl("_wgt", "_arrSize", "RooDataHist", 5),
                    se_counter_dbl("_sumw2", "_arrSize", "RooDataHist", 5),
                ],
            ),
            si(
                "RooHistPdf",
                4,
                vec![
                    se_base("TNamed", types::TNAMED, 1),
                    se(
                        ElementKind::ObjectPointer,
                        "_dataHist",
                        types::OBJECT_POINTER,
                        "RooDataHist*",
                    ),
                    se(ElementKind::BasicType, "_intOrder", types::INT, "int"),
                    se(
                        ElementKind::Object,
                        "_pdfObsList",
                        types::OBJECT,
                        "RooArgSet",
                    ),
                    se(
                        ElementKind::Object,
                        "_histObsList",
                        types::OBJECT,
                        "RooArgSet",
                    ),
                ],
            ),
        ];

        // RooDataHist claiming _arrSize = i32::MAX with _wgt present flag = 1 in a tiny buffer
        let mut abs_body = tnamed_bytes("dh_bomb", "bomb");
        abs_body.extend(rec(3, &rec(9, &0i32.to_be_bytes()))); // empty _vars
        let mut dh_body = rec(7, &abs_body);
        dh_body.extend(i32::MAX.to_be_bytes()); // _arrSize = i32::MAX
        dh_body.push(1); // _wgt present
        dh_body.extend([0u8; 16]); // truncated doubles
        dh_body.push(1); // _sumw2 present
        let dh_obj = rec(5, &dh_body);

        let (res, peak, largest) = measure(|| roofit::parse_data_hist(&infos, &dh_obj, 0));
        assert!(res.is_err(), "huge _arrSize/_wgt must fail");
        assert!(
            peak < 2 * MIB && largest < MIB,
            "RooDataHist bomb: peak={peak}, largest={largest}"
        );

        // RooDataHist with negative _arrSize
        let mut dh_neg_body = rec(7, &abs_body);
        dh_neg_body.extend((-10i32).to_be_bytes());
        dh_neg_body.push(0);
        dh_neg_body.push(0);
        let dh_neg = rec(5, &dh_neg_body);
        let (res, peak, _) = measure(|| roofit::parse_data_hist(&infos, &dh_neg, 0));
        assert!(res.is_err());
        assert!(peak < 2 * MIB);

        // RooHistPdf wrapping the hostile RooDataHist
        let mut hp_body = tnamed_bytes("hp_bomb", "");
        hp_body.extend(ptr_new("RooDataHist", &dh_obj));
        hp_body.extend(1i32.to_be_bytes());
        hp_body.extend(rec(3, &rec(9, &0i32.to_be_bytes())));
        hp_body.extend(rec(3, &rec(9, &0i32.to_be_bytes())));
        let hp_obj = rec(4, &hp_body);
        let (res, peak, largest) = measure(|| roofit::parse_hist_pdf(&infos, &hp_obj, 0));
        assert!(res.is_err());
        assert!(
            peak < 2 * MIB && largest < MIB,
            "RooHistPdf bomb: peak={peak}, largest={largest}"
        );
    }

    // 2b. Huge RooVectorDataStore column lengths & self-referential pointer cycles
    {
        let mut vec_arg = se(ElementKind::Stl, "_list", types::STL, "vector<RooAbsArg*>");
        vec_arg.stl = Some((stl::VECTOR, 64));
        let mut vec_col = se(
            ElementKind::Stl,
            "_realStoreList",
            types::STL,
            "vector<RealVector*>",
        );
        vec_col.stl = Some((stl::VECTOR, 64));
        let mut vec_dbl = se(ElementKind::Stl, "_vec", types::STL, "vector<double>");
        vec_dbl.stl = Some((stl::VECTOR, types::DOUBLE));
        let mut comp_map = se(
            ElementKind::Stl,
            "_dataMap",
            types::STL,
            "map<string,RooAbsDataStore*>",
        );
        comp_map.stl = Some((stl::MAP, 61));

        let infos = vec![
            si("RooArgSet", 3, vec![vec_arg]),
            si("RooAbsReal", 1, vec![se_base("TNamed", types::TNAMED, 1)]),
            si(
                "RealVector",
                1,
                vec![
                    se(
                        ElementKind::ObjectPointer,
                        "_nativeReal",
                        types::OBJECT_POINTER,
                        "RooAbsReal*",
                    ),
                    vec_dbl,
                ],
            ),
            si(
                "RooVectorDataStore",
                2,
                vec![se_base("TNamed", types::TNAMED, 1), vec_col],
            ),
            si(
                "RooCompositeDataStore",
                1,
                vec![se_base("TNamed", types::TNAMED, 1), comp_map],
            ),
            si(
                "RooAbsData",
                7,
                vec![
                    se_base("TNamed", types::TNAMED, 1),
                    se(ElementKind::Object, "_vars", types::OBJECT, "RooArgSet"),
                    se(
                        ElementKind::ObjectPointer,
                        "_dstore",
                        types::OBJECT_POINTER,
                        "RooAbsDataStore*",
                    ),
                ],
            ),
            si(
                "RooDataSet",
                2,
                vec![
                    se_base("RooAbsData", types::BASE, 7),
                    se(
                        ElementKind::Object,
                        "_varsNoWgt",
                        types::OBJECT,
                        "RooArgSet",
                    ),
                ],
            ),
        ];

        // Huge RealVector::_vec count (i32::MAX) in 32 bytes
        let mut rv_body = ptr_new("RooAbsReal", &rec(1, &tnamed_bytes("x", "")));
        let mut huge_vec = i32::MAX.to_be_bytes().to_vec();
        huge_vec.extend([0u8; 16]);
        rv_body.extend(rec(9, &huge_vec));
        let rv_ptr = ptr_new("RealVector", &rec(1, &rv_body));

        let mut list_body = 1i32.to_be_bytes().to_vec();
        list_body.extend(rv_ptr);
        let mut vstore_body = tnamed_bytes("vds", "");
        vstore_body.extend(rec(9, &list_body));
        let vstore_ptr = ptr_new("RooVectorDataStore", &rec(2, &vstore_body));

        let mut abs_body = tnamed_bytes("ds_bomb", "");
        abs_body.extend(rec(3, &rec(9, &0i32.to_be_bytes())));
        abs_body.extend(vstore_ptr);
        let mut ds_body = rec(7, &abs_body);
        ds_body.extend(rec(3, &rec(9, &0i32.to_be_bytes())));
        let ds_obj = rec(2, &ds_body);
        let (res, peak, largest) = measure(|| roofit::parse_data_set(&infos, &ds_obj, 0));
        assert!(res.is_err(), "huge RooVectorDataStore::_vec must fail");
        assert!(
            peak < 2 * MIB && largest < MIB,
            "RooVectorDataStore bomb: peak={peak}, largest={largest}"
        );

        // Self-referential pointer cycle: RooDataSet::_dstore points back to RooDataSet itself (tag = origin + 2 = 2)!
        let mut cyc_abs = tnamed_bytes("ds_cyc", "");
        cyc_abs.extend(rec(3, &rec(9, &0i32.to_be_bytes())));
        cyc_abs.extend(2u32.to_be_bytes()); // back-ref to top-level object at offset 0 (0 + 2)
        let mut cyc_ds = rec(7, &cyc_abs);
        cyc_ds.extend(rec(3, &rec(9, &0i32.to_be_bytes())));
        let cyc_obj = rec(2, &cyc_ds);
        let (res, peak, largest) = measure(|| roofit::parse_data_set(&infos, &cyc_obj, 0));
        assert!(res.is_err(), "self-referential _dstore must fail");
        assert!(
            peak < 2 * MIB && largest < MIB,
            "self-ref cycle: peak={peak}, largest={largest}"
        );

        // Self-referential RooCompositeDataStore cycle inside RooWorkspace data list (tests store_entries depth guard!)
        // Calculate exact offset of RooCompositeDataStore object inside the buffer so its map value points back to itself!
        let mut ws_infos = infos.clone();
        let mut ws_map_store = se(
            ElementKind::Stl,
            "_dataMap",
            types::STL,
            "map<string,RooAbsDataStore*>",
        );
        ws_map_store.stl = Some((stl::MAP, 61));
        let _ = ws_map_store;
        // Build RooDataSet whose _dstore is a RooCompositeDataStore whose _dataMap entry points to itself
        // Position of _dstore pointer inside rec(2, rec(7, tnamed + empty_argset + _dstore_ptr) + empty_argset):
        // Outer rec(2) header = 6 bytes; inner rec(7) header = 6 bytes; tnamed("c", "") = 6 + 10 + 2 + 1 = 19 bytes;
        // empty_argset = rec(3, rec(9, 4B)) = 6 + 6 + 4 = 16 bytes.
        // So ptr_new("RooCompositeDataStore", ...) starts at byte offset 6 + 6 + 19 + 16 = 47.
        // Inside ptr_new, object map registers start+2 = 49 (before byte count) — let's verify by computing dynamically!
        let mut prefix_abs = tnamed_bytes("c", "");
        prefix_abs.extend(rec(3, &rec(9, &0i32.to_be_bytes())));
        let dstore_start = 6 + 6 + prefix_abs.len();
        let self_ref_tag = (dstore_start as u32) + 2;
        let mut map_body = 1i32.to_be_bytes().to_vec();
        map_body.extend(tstr("loop"));
        map_body.extend(self_ref_tag.to_be_bytes());
        let mut cstore_body = tnamed_bytes("cs", "");
        cstore_body.extend(rec(9, &map_body));
        let cstore_ptr = ptr_new("RooCompositeDataStore", &rec(1, &cstore_body));
        prefix_abs.extend(cstore_ptr);
        let mut ds_c_body = rec(7, &prefix_abs);
        ds_c_body.extend(rec(3, &rec(9, &0i32.to_be_bytes())));
        let ds_c_obj = rec(2, &ds_c_body);
        // Even if wrapped in a workspace or parsed directly as dataset, must terminate cleanly with Err!
        ws_infos.push(si(
            "RooWorkspace",
            8,
            vec![
                se_base("TNamed", types::TNAMED, 1),
                se(
                    ElementKind::Object,
                    "_dataList",
                    types::OBJECT,
                    "RooLinkedList",
                ),
            ],
        ));
        let (res, peak, largest) = measure(|| roofit::parse_data_set(&ws_infos, &ds_c_obj, 0));
        assert!(res.is_err());
        assert!(
            peak < 2 * MIB && largest < MIB,
            "composite cycle: peak={peak}, largest={largest}"
        );
    }

    // 2c. Corrupt inline RooTreeDataStore embedded TBasket headers
    {
        let mut vec_arg = se(ElementKind::Stl, "_list", types::STL, "vector<RooAbsArg*>");
        vec_arg.stl = Some((stl::VECTOR, 64));
        let infos = vec![
            si("RooArgSet", 3, vec![vec_arg]),
            si("RooAbsReal", 1, vec![se_base("TNamed", types::TNAMED, 1)]),
            si(
                "RooAbsData",
                7,
                vec![
                    se_base("TNamed", types::TNAMED, 1),
                    se(ElementKind::Object, "_vars", types::OBJECT, "RooArgSet"),
                    se(
                        ElementKind::ObjectPointer,
                        "_dstore",
                        types::OBJECT_POINTER,
                        "RooAbsDataStore*",
                    ),
                ],
            ),
            si(
                "RooDataSet",
                2,
                vec![
                    se_base("RooAbsData", types::BASE, 7),
                    se(
                        ElementKind::Object,
                        "_varsNoWgt",
                        types::OBJECT,
                        "RooArgSet",
                    ),
                    se(
                        ElementKind::ObjectPointer,
                        "_wgtVar",
                        types::OBJECT_POINTER,
                        "RooRealVar*",
                    ),
                ],
            ),
            si(
                "RooTreeDataStore",
                2,
                vec![
                    se_base("TNamed", types::TNAMED, 1),
                    se(
                        ElementKind::ObjectPointer,
                        "_tree",
                        types::OBJECT_POINTER,
                        "TTree*",
                    ),
                    se(
                        ElementKind::ObjectPointer,
                        "_wgtVar",
                        types::OBJECT_POINTER,
                        "RooRealVar*",
                    ),
                ],
            ),
            si(
                "TTree",
                20,
                vec![
                    se_base("TNamed", types::TNAMED, 1),
                    se(
                        ElementKind::BasicType,
                        "fEntries",
                        types::LONG64,
                        "Long64_t",
                    ),
                    se(ElementKind::Object, "fBranches", types::OBJECT, "TObjArray"),
                ],
            ),
            si(
                "TBranch",
                13,
                vec![
                    se_base("TNamed", types::TNAMED, 1),
                    se(ElementKind::BasicType, "fWriteBasket", types::INT, "int"),
                    se(ElementKind::Object, "fLeaves", types::OBJECT, "TObjArray"),
                    se(ElementKind::Object, "fBaskets", types::OBJECT, "TObjArray"),
                ],
            ),
            si(
                "TLeaf",
                2,
                vec![
                    se_base("TNamed", types::TNAMED, 1),
                    se(ElementKind::BasicType, "fLen", types::INT, "int"),
                    se(ElementKind::BasicType, "fIsUnsigned", types::BOOL, "bool"),
                ],
            ),
            si("TLeafD", 1, vec![se_base("TLeaf", types::BASE, 2)]),
        ];

        let build_inline_ds = |tree_entries: i64,
                               key_len: i16,
                               nev_buf: i32,
                               last: i32,
                               flag: u8,
                               extra_bytes: &[u8]|
         -> Vec<u8> {
            let mut basket = Vec::new();
            basket.extend(0i32.to_be_bytes()); // fNbytes
            basket.extend(2i16.to_be_bytes()); // key version
            basket.extend(16i32.to_be_bytes()); // fObjlen
            basket.extend(0u32.to_be_bytes()); // fDatime
            basket.extend(key_len.to_be_bytes()); // fKeylen
            basket.extend(1i16.to_be_bytes()); // fCycle
            basket.extend([0u8; 8]); // seeks
            basket.extend(tstr("TBasket"));
            basket.extend(tstr("x"));
            basket.extend(tstr(""));
            basket.extend(3u16.to_be_bytes()); // TBasket version
            basket.extend(32000i32.to_be_bytes()); // fBufferSize
            basket.extend(0i32.to_be_bytes()); // fNevBufSize
            basket.extend(nev_buf.to_be_bytes()); // fNevBuf
            basket.extend(last.to_be_bytes()); // fLast
            basket.push(flag);
            basket.extend_from_slice(extra_bytes);

            let mut leaf_base = tnamed_bytes("x", "x");
            leaf_base.extend(1i32.to_be_bytes());
            leaf_base.push(0u8);
            let leaf_ptr = ptr_new("TLeafD", &rec(1, &rec(2, &leaf_base)));

            let mut br_body = tnamed_bytes("x", "x");
            br_body.extend(0i32.to_be_bytes());
            br_body.extend(tobjarray_bytes(&[leaf_ptr]));
            br_body.extend(tobjarray_bytes(&[ptr_new("TBasket", &basket)]));
            let br_ptr = ptr_new("TBranch", &rec(13, &br_body));

            let mut t_body = tnamed_bytes("t", "t");
            t_body.extend(tree_entries.to_be_bytes());
            t_body.extend(tobjarray_bytes(&[br_ptr]));
            let t_ptr = ptr_new("TTree", &rec(20, &t_body));

            let mut st_body = tnamed_bytes("ds", "ds");
            st_body.extend(t_ptr);
            st_body.extend(0u32.to_be_bytes());
            let st_ptr = ptr_new("RooTreeDataStore", &rec(2, &st_body));

            let mut set_vec = 1i32.to_be_bytes().to_vec();
            set_vec.extend(ptr_new("RooAbsReal", &rec(1, &tnamed_bytes("x", "x"))));
            let argset = rec(3, &rec(9, &set_vec));

            let mut abs_body = tnamed_bytes("ds", "ds");
            abs_body.extend(&argset);
            abs_body.extend(st_ptr);
            let mut ds_body = rec(7, &abs_body);
            ds_body.extend(&argset);
            ds_body.extend(0u32.to_be_bytes());
            rec(2, &ds_body)
        };

        let cases = [
            ("neg_fNevBuf", build_inline_ds(2, 8, -5, 24, 12, &[0u8; 24])),
            (
                "huge_fNevBuf",
                build_inline_ds(2, 8, i32::MAX, 24, 12, &[0u8; 24]),
            ),
            (
                "huge_fLast",
                build_inline_ds(2, 8, 2, i32::MAX, 12, &[0u8; 24]),
            ),
            ("neg_fKeylen", build_inline_ds(2, -4, 2, 24, 12, &[0u8; 24])),
            (
                "keylen_gt_last",
                build_inline_ds(2, 32, 2, 16, 12, &[0u8; 24]),
            ),
            (
                "huge_tree_entries",
                build_inline_ds(i64::MAX, 8, 2, 24, 12, &[0u8; 24]),
            ),
            (
                "neg_tree_entries",
                build_inline_ds(-1, 8, 2, 24, 12, &[0u8; 24]),
            ),
            // flag = 11 -> variable-size entries with fEntryOffset table, truncated!
            (
                "trunc_offsets",
                build_inline_ds(2, 8, 500, 24, 11, &[0u8; 24]),
            ),
            // flag = 11 with bad offset (< fKeylen)
            ("bad_offset_before_key", {
                let mut extra = vec![0u8; 24]; // keylen(8) + 2*8 data
                extra.extend(2i32.to_be_bytes()); // n_offsets = 2
                extra.extend(0i32.to_be_bytes()); // offset 0 < key_len 8
                extra.extend(8i32.to_be_bytes());
                build_inline_ds(2, 8, 2, 24, 11, &extra)
            }),
        ];
        for (label, obj) in cases {
            let (res, peak, largest) = measure(|| roofit::parse_data_set(&infos, &obj, 0));
            assert!(res.is_err(), "inline TBasket case {label} must fail");
            assert!(
                peak < 2 * MIB && largest < MIB,
                "inline TBasket {label}: peak={peak}, largest={largest}"
            );
        }
    }

    // 2d. Huge fXValues / fSamplingDist counts in HypoTestResult / HypoTestInverterResult
    {
        let mut vec_dbl = se(
            ElementKind::Stl,
            "fSamplingDist",
            types::STL,
            "vector<double>",
        );
        vec_dbl.stl = Some((stl::VECTOR, types::DOUBLE));
        let mut vec_w = se(
            ElementKind::Stl,
            "fSampleWeights",
            types::STL,
            "vector<double>",
        );
        vec_w.stl = Some((stl::VECTOR, types::DOUBLE));
        let mut vec_x = se(ElementKind::Stl, "fXValues", types::STL, "vector<double>");
        vec_x.stl = Some((stl::VECTOR, types::DOUBLE));

        let infos = vec![
            si(
                "RooStats::SamplingDistribution",
                2,
                vec![
                    se_base("TNamed", types::TNAMED, 1),
                    vec_dbl,
                    vec_w,
                    se(ElementKind::Object, "fVarName", types::TSTRING, "TString"),
                ],
            ),
            si(
                "RooStats::HypoTestResult",
                3,
                vec![
                    se_base("TNamed", types::TNAMED, 1),
                    se(
                        ElementKind::BasicType,
                        "fNullPValue",
                        types::DOUBLE,
                        "double",
                    ),
                    se(
                        ElementKind::BasicType,
                        "fAlternatePValue",
                        types::DOUBLE,
                        "double",
                    ),
                    se(
                        ElementKind::BasicType,
                        "fTestStatisticData",
                        types::DOUBLE,
                        "double",
                    ),
                    se(
                        ElementKind::BasicType,
                        "fPValueIsRightTail",
                        types::BOOL,
                        "bool",
                    ),
                    se(
                        ElementKind::BasicType,
                        "fBackgroundIsAlt",
                        types::BOOL,
                        "bool",
                    ),
                    se(
                        ElementKind::ObjectPointer,
                        "fNullDistr",
                        types::OBJECT_POINTER,
                        "RooStats::SamplingDistribution*",
                    ),
                    se(
                        ElementKind::ObjectPointer,
                        "fAltDistr",
                        types::OBJECT_POINTER,
                        "RooStats::SamplingDistribution*",
                    ),
                ],
            ),
            si(
                "RooStats::HypoTestInverterResult",
                5,
                vec![
                    se_base("TNamed", types::TNAMED, 1),
                    se(
                        ElementKind::BasicType,
                        "fConfidenceLevel",
                        types::DOUBLE,
                        "double",
                    ),
                    se(ElementKind::BasicType, "fUseCLs", types::BOOL, "bool"),
                    se(ElementKind::BasicType, "fIsTwoSided", types::BOOL, "bool"),
                    se(
                        ElementKind::BasicType,
                        "fUpperLimit",
                        types::DOUBLE,
                        "double",
                    ),
                    se(
                        ElementKind::BasicType,
                        "fLowerLimit",
                        types::DOUBLE,
                        "double",
                    ),
                    vec_x,
                    se(ElementKind::Object, "fYObjects", types::OBJECT, "TList"),
                ],
            ),
        ];

        // HypoTestResult with fNullDistr claiming i32::MAX samples
        let mut sd_body = tnamed_bytes("sd", "");
        let mut huge_dbl = i32::MAX.to_be_bytes().to_vec();
        huge_dbl.extend([0u8; 16]);
        sd_body.extend(rec(9, &huge_dbl)); // fSamplingDist
        sd_body.extend(rec(9, &0i32.to_be_bytes())); // fSampleWeights
        sd_body.extend(tstr("q"));
        let mut htr_body = tnamed_bytes("htr", "");
        htr_body.extend(0.05f64.to_be_bytes());
        htr_body.extend(0.5f64.to_be_bytes());
        htr_body.extend(1.2f64.to_be_bytes());
        htr_body.push(1);
        htr_body.push(1);
        htr_body.extend(ptr_new("RooStats::SamplingDistribution", &rec(2, &sd_body)));
        htr_body.extend(0u32.to_be_bytes());
        let htr_obj = rec(3, &htr_body);
        let (res, peak, largest) = measure(|| roofit::parse_hypo_test_result(&infos, &htr_obj, 0));
        assert!(res.is_err(), "huge fSamplingDist must fail");
        assert!(
            peak < 2 * MIB && largest < MIB,
            "HypoTestResult bomb: peak={peak}, largest={largest}"
        );

        // HypoTestInverterResult claiming i32::MAX fXValues
        let mut htir_body = tnamed_bytes("htir", "");
        htir_body.extend(0.95f64.to_be_bytes());
        htir_body.push(1);
        htir_body.push(0);
        htir_body.extend(f64::NAN.to_be_bytes());
        htir_body.extend(f64::NAN.to_be_bytes());
        htir_body.extend(rec(9, &huge_dbl)); // fXValues
        let mut tlist_body = tobject_bytes();
        tlist_body.extend(tstr(""));
        tlist_body.extend(0i32.to_be_bytes());
        htir_body.extend(rec(5, &tlist_body));
        let htir_obj = rec(5, &htir_body);
        let (res, peak, largest) =
            measure(|| roofit::parse_hypo_test_inverter_result(&infos, &htir_obj, 0));
        assert!(res.is_err(), "huge fXValues must fail");
        assert!(
            peak < 2 * MIB && largest < MIB,
            "HypoTestInverterResult bomb: peak={peak}, largest={largest}"
        );

        // DAG back-reference amplification bomb: 1 SamplingDistribution (2000 doubles = 16 KB) referenced by 1
        // HypoTestResult, pointed to 2000 times via 4-byte back-refs in fYObjects (~40 KB total -> would clone
        // >64 MiB and run O(N^2) = 1.6e10 iterations without ExtractBudget + O(N log N) TailIndex!).
        let n_samples = 2_000usize;
        let n_refs = 2_000usize;
        let mut sd_real = tnamed_bytes("sd", "");
        let mut sd_vec = (n_samples as i32).to_be_bytes().to_vec();
        for i in 0..n_samples {
            sd_vec.extend((i as f64).to_be_bytes());
        }
        sd_real.extend(rec(9, &sd_vec));
        sd_real.extend(rec(9, &0i32.to_be_bytes()));
        sd_real.extend(tstr("q"));
        let mut htr_real = tnamed_bytes("htr", "");
        htr_real.extend(0.05f64.to_be_bytes());
        htr_real.extend(0.5f64.to_be_bytes());
        htr_real.extend(1.2f64.to_be_bytes());
        htr_real.push(1);
        htr_real.push(1);
        let sd_ptr = ptr_new("RooStats::SamplingDistribution", &rec(2, &sd_real));
        htr_real.extend(&sd_ptr);
        htr_real.extend(0u32.to_be_bytes());
        let htr_rec = rec(3, &htr_real);

        let mut x_vec = (n_refs as i32).to_be_bytes().to_vec();
        for i in 0..n_refs {
            x_vec.extend((i as f64).to_be_bytes());
        }
        let mut dag_prefix = tnamed_bytes("htir_dag", "");
        dag_prefix.extend(0.95f64.to_be_bytes());
        dag_prefix.push(1);
        dag_prefix.push(0);
        dag_prefix.extend(f64::NAN.to_be_bytes());
        dag_prefix.extend(f64::NAN.to_be_bytes());
        dag_prefix.extend(rec(9, &x_vec));
        // TList header before first object pointer: rec(5) = 6 bytes, tobject = 10, tstr("") = 1, n = 4
        let tlist_hdr_len = 6 + 10 + 1 + 4;
        // Outer rec(5) = 6 bytes; first HTR pointer starts at 6 + dag_prefix.len() + tlist_hdr_len
        let first_htr_off = 6 + dag_prefix.len() + tlist_hdr_len;
        let htr_ref_tag = (first_htr_off as u32) + 2;
        let mut tl_body = tobject_bytes();
        tl_body.extend(tstr(""));
        tl_body.extend((n_refs as i32).to_be_bytes());
        tl_body.extend(ptr_new("RooStats::HypoTestResult", &htr_rec));
        tl_body.push(0u8); // option string len 0 in TList
        for _ in 1..n_refs {
            tl_body.extend(htr_ref_tag.to_be_bytes());
            tl_body.push(0u8);
        }
        dag_prefix.extend(rec(5, &tl_body));
        let dag_obj = rec(5, &dag_prefix);
        let (res, peak, largest) =
            measure(|| roofit::parse_hypo_test_inverter_result(&infos, &dag_obj, 0));
        assert!(
            matches!(res, Err(Error::Format { ref message, .. }) if message.contains("memory budget")),
            "HypoTestInverterResult back-ref DAG amplification must hit ExtractBudget, got {res:?}"
        );
        assert!(
            peak < 8 * MIB && largest < 4 * MIB,
            "HTIR DAG bomb: peak={peak}, largest={largest}"
        );
    }

    // 2e. Truncated / bit-flipped slices of roofit_v06.root objects & mutated StreamerInfos
    {
        let raw_file = fixture("roofit_v06.root");
        let rf = open_mem(raw_file.clone());
        let infos = rf.streamer_infos().unwrap();

        // Also capture the raw StreamerInfo TList record bytes for mutation testing!
        let hdr = rf.header();
        let si_raw = rf.read(hdr.seek_info, hdr.nbytes_info as usize).unwrap();
        let si_key =
            hep_root::file::parse_key(&mut hep_root::cursor::Cursor::new(&si_raw, 0)).unwrap();
        let si_origin = si_key.key_len as u64;
        let si_body = &si_raw[si_key.key_len as usize..];
        let si_bytes = if si_key.compressed() {
            hep_root::decompress::decompress(si_body, si_key.obj_len as usize).unwrap()
        } else {
            si_body[..si_key.obj_len as usize].to_vec()
        };

        let objects: &[(&str, &str)] = &[
            ("standalone_dh", "RooDataHist"),
            ("standalone_ds_vec", "RooDataSet"),
            ("standalone_histpdf", "RooHistPdf"),
            ("standalone_formula", "RooFormulaVar"),
            ("standalone_mc", "RooStats::ModelConfig"),
            ("standalone_htr", "RooStats::HypoTestResult"),
            ("standalone_htir_asym", "RooStats::HypoTestInverterResult"),
            ("standalone_htir_toy", "RooStats::HypoTestInverterResult"),
            ("w", "RooWorkspace"),
        ];
        let dispatch = |cls: &str, infos: &[StreamerInfo], bytes: &[u8], origin: u64| match cls {
            "RooDataHist" => {
                let _ = roofit::parse_data_hist(infos, bytes, origin);
            }
            "RooDataSet" => {
                let _ = roofit::parse_data_set(infos, bytes, origin);
            }
            "RooHistPdf" => {
                let _ = roofit::parse_hist_pdf(infos, bytes, origin);
            }
            "RooFormulaVar" => {
                let _ = roofit::parse_formula_var(infos, bytes, origin);
            }
            "RooStats::ModelConfig" => {
                let _ = roofit::parse_model_config(infos, bytes, origin);
            }
            "RooStats::HypoTestResult" => {
                let _ = roofit::parse_hypo_test_result(infos, bytes, origin);
            }
            "RooStats::HypoTestInverterResult" => {
                let _ = roofit::parse_hypo_test_inverter_result(infos, bytes, origin);
            }
            "RooWorkspace" => {
                let _ = roofit::parse_workspace(infos, bytes, origin);
            }
            _ => {}
        };

        let pats: &[u32] = &[0x7FFF_FFFF, 0xFFFF_FFFF, 0x4000_0000, 0x0000_0000];
        for &(name, cls) in objects {
            let key = rf.key_at(name).unwrap();
            let (obj, origin) = rf.read_object(&key).unwrap();
            // Truncation sweep
            let step = (obj.len() / 24).max(1);
            for cut in (0..obj.len()).step_by(step) {
                let (_, peak, largest) = measure(|| dispatch(cls, &infos, &obj[..cut], origin));
                assert!(
                    peak < 16 * MIB && largest < 8 * MIB,
                    "{name} trunc {cut}: peak={peak}, largest={largest}"
                );
            }
            // Bit-flip & hostile u32 sweep
            let mstep = (obj.len() / 20).max(4);
            for off in (0..obj.len().saturating_sub(4)).step_by(mstep) {
                for &pat in pats {
                    let mut m = obj.clone();
                    put_u32_be(&mut m, off, pat);
                    let (_, peak, largest) = measure(|| dispatch(cls, &infos, &m, origin));
                    assert!(
                        peak < 16 * MIB && largest < 8 * MIB,
                        "{name} mut@{off} {pat:#x}: peak={peak}, largest={largest}"
                    );
                }
            }
        }

        // Mutated StreamerInfos driving real objects (both raw StreamerInfo mutations and struct mutations)
        let dh_key = rf.key_at("standalone_dh").unwrap();
        let (dh_obj, dh_origin) = rf.read_object(&dh_key).unwrap();
        let si_step = (si_bytes.len() / 25).max(8);
        for off in (0..si_bytes.len().saturating_sub(4)).step_by(si_step) {
            let mut msi = si_bytes.clone();
            msi[off] ^= 0xFF;
            let (_, peak, largest) = measure(|| {
                if let Ok(mutated_infos) = parse_streamer_infos(&msi, si_origin) {
                    let _ = roofit::parse_data_hist(&mutated_infos, &dh_obj, dh_origin);
                }
            });
            assert!(
                peak < 16 * MIB && largest < 8 * MIB,
                "mutated StreamerInfo @{off}: peak={peak}, largest={largest}"
            );
        }
        // Directly mutated StreamerInfo struct with bogus huge array_length
        let mut evil_infos = infos.clone();
        for info in &mut evil_infos {
            for el in &mut info.elements {
                if el.name == "_arrSize" {
                    el.type_code = types::OFFSET_L + types::DOUBLE;
                    el.array_length = i32::MAX;
                }
            }
        }
        let (res, peak, largest) =
            measure(|| roofit::parse_data_hist(&evil_infos, &dh_obj, dh_origin));
        assert!(res.is_err());
        assert!(
            peak < 8 * MIB && largest < 4 * MIB,
            "evil StreamerInfo: peak={peak}, largest={largest}"
        );
    }

    // 2f. Workspace::diff on empty, disjoint, and duplicate-named workspaces (including NaN/Inf values)
    {
        let empty_ws = |name: &str| Workspace {
            name: name.into(),
            title: String::new(),
            nodes: Vec::new(),
            variables: Vec::new(),
            categories: Vec::new(),
            datasets: Vec::new(),
            embedded_datasets: Vec::new(),
            snapshots: Vec::new(),
            named_sets: Vec::new(),
            generic_objects: Vec::new(),
            data_hists: Vec::new(),
            data_sets: Vec::new(),
            hist_pdfs: Vec::new(),
            formulas: Vec::new(),
            model_configs: Vec::new(),
            hypo_test_results: Vec::new(),
            hypo_test_inverter_results: Vec::new(),
        };
        let make_var = |name: &str, value: f64| Variable {
            name: name.into(),
            title: String::new(),
            value,
            error: 0.1,
            has_error: true,
            error_low: 0.0,
            error_high: 0.0,
            has_asym_error: false,
            min: f64::NEG_INFINITY,
            max: f64::INFINITY,
            constant: false,
        };
        let ((), peak, largest) = measure(|| {
            let e1 = empty_ws("e1");
            let e2 = empty_ws("e2");
            assert!(e1.diff(&e2).is_empty());

            // Disjoint workspaces
            let mut w_a = empty_ws("a");
            w_a.variables.push(make_var("x", 1.0));
            w_a.categories.push(Category {
                name: "c1".into(),
                title: String::new(),
                states: vec![("s0".into(), 0)],
                index: 0,
            });
            w_a.nodes.push(Node {
                class_name: "RooRealVar".into(),
                name: "x".into(),
                title: String::new(),
            });
            w_a.datasets.push(Dataset {
                class_name: "RooDataSet".into(),
                name: "d1".into(),
                title: String::new(),
                entries: Some(5),
                tree: None,
                sum_entries: Some(5.0),
                weight_variable: None,
            });
            w_a.snapshots.push(NamedSet {
                name: "snap1".into(),
                members: vec!["x".into()],
                variables: vec![make_var("x", 1.0)],
            });

            let mut w_b = empty_ws("b");
            w_b.variables.push(make_var("y", f64::NAN));
            w_b.categories.push(Category {
                name: "c2".into(),
                title: String::new(),
                states: vec![("s1".into(), 1)],
                index: 1,
            });
            w_b.nodes.push(Node {
                class_name: "RooGaussian".into(),
                name: "y".into(),
                title: String::new(),
            });
            w_b.datasets.push(Dataset {
                class_name: "RooDataHist".into(),
                name: "d2".into(),
                title: String::new(),
                entries: Some(3),
                tree: None,
                sum_entries: Some(f64::NAN),
                weight_variable: None,
            });
            w_b.snapshots.push(NamedSet {
                name: "snap2".into(),
                members: vec!["y".into()],
                variables: vec![make_var("y", f64::NAN)],
            });

            let d_ab = w_a.diff(&w_b);
            assert_eq!(d_ab.variables_added.len(), 1);
            assert_eq!(d_ab.variables_removed.len(), 1);
            assert_eq!(d_ab.categories_added.len(), 1);
            assert_eq!(d_ab.categories_removed.len(), 1);
            assert_eq!(d_ab.nodes_added.len(), 1);
            assert_eq!(d_ab.nodes_removed.len(), 1);
            assert_eq!(d_ab.datasets_added.len(), 1);
            assert_eq!(d_ab.datasets_removed.len(), 1);
            assert_eq!(d_ab.snapshots_added.len(), 1);
            assert_eq!(d_ab.snapshots_removed.len(), 1);
            assert!(w_b.diff(&w_b).is_empty(), "NaN self-diff must be empty");

            // Duplicate-named entries in both workspaces
            let mut dup1 = empty_ws("dup1");
            dup1.variables.push(make_var("dup", 1.0));
            dup1.variables.push(make_var("dup", 2.0));
            dup1.nodes.push(Node {
                class_name: "RooRealVar".into(),
                name: "dup".into(),
                title: String::new(),
            });
            dup1.nodes.push(Node {
                class_name: "RooGaussian".into(),
                name: "dup".into(),
                title: String::new(),
            });
            dup1.snapshots.push(NamedSet {
                name: "s".into(),
                members: vec!["dup".into(), "dup".into()],
                variables: vec![make_var("dup", 1.0), make_var("dup", 2.0)],
            });
            let mut dup2 = dup1.clone();
            dup2.variables[1].value = 3.0;
            let dd = dup1.diff(&dup2);
            assert!(!dd.is_empty());
        });
        assert!(
            peak < 2 * MIB && largest < MIB,
            "Workspace::diff: peak={peak}, largest={largest}"
        );
    }
}

// ===========================================================================
// 3. TTree -> Format 1.0 RNTuple converter hostile tests
// ===========================================================================

fn test_convert_hostile() {
    // 3a. 0 batch_entries and invalid page_size validation
    {
        let src = open_mem(fixture("codecs-lz4.root"));
        let tree = src.tree_at("Events").unwrap();
        let bad_opts = [
            ConvertOptions::default().with_batch_entries(0),
            ConvertOptions::default().with_page_size(0),
            ConvertOptions::default().with_page_size((1 << 28) + 1),
        ];
        for opts in &bad_opts {
            let (res, peak, largest) = measure(|| infer_rntuple_schema(&src, &tree, opts));
            assert!(matches!(res, Err(Error::Unsupported(_))));
            assert!(peak < MIB && largest < MIB);

            let (res2, peak2, _) = measure(|| {
                let mut fw = FileWriter::new(
                    Cursor::new(Vec::new()),
                    "o.root",
                    &fixed_write_opts(Compression::None),
                )
                .unwrap();
                tree_to_rntuple(&src, "Events", &mut fw, "", None, opts)
            });
            assert!(matches!(res2, Err(Error::Unsupported(_))));
            assert!(peak2 < MIB);

            let chain =
                TreeChain::open(vec![MemorySource(fixture("codecs-lz4.root"))], "Events").unwrap();
            let (res3, peak3, _) = measure(|| {
                let mut fw = FileWriter::new(
                    Cursor::new(Vec::new()),
                    "o.root",
                    &fixed_write_opts(Compression::None),
                )
                .unwrap();
                chain_to_rntuple(&chain, &mut fw, "", None, opts)
            });
            assert!(matches!(res3, Err(Error::Unsupported(_))));
            assert!(peak3 < MIB);
        }
    }

    // 3b. Corrupt baskets & truncated compressed streams in tree_to_rntuple
    {
        let mut dir = Directory::new();
        let xs: Vec<f64> = (0..2000).map(|i| (i as f64) * 0.75 + 1.0).collect();
        dir.add_tree(WriteTree::new(
            "Events",
            vec![("x".into(), Column::F64(xs))],
        ))
        .unwrap();
        let mut wopts = fixed_write_opts(Compression::Zstd(1));
        wopts.basket_size = 4096;
        let raw = dir.to_bytes("conv_corrupt.root", &wopts).unwrap();
        let probe = open_mem(raw.clone());
        let bx = probe.tree("Events").unwrap().branch("x").unwrap().clone();
        let seek0 = bx.basket_seek[0] as usize;
        let nbytes0 = bx.basket_bytes[0] as usize;
        let key_len0 = u16::from_be_bytes([raw[seek0 + 14], raw[seek0 + 15]]) as usize;

        // Flip compressed bytes inside basket 0
        let mut flipped = raw.clone();
        for b in &mut flipped[seek0 + key_len0 + 9..seek0 + nbytes0] {
            *b ^= 0xFF;
        }
        // Truncated compressed stream (inflate declared comp length inside 9-byte header past basket end)
        let mut trunc_stream = raw.clone();
        put_u24_le(&mut trunc_stream, seek0 + key_len0 + 3, 0x0F_FFFF);

        for (label, bytes) in [
            ("corrupt_basket", flipped),
            ("truncated_stream", trunc_stream),
        ] {
            let rf = open_mem(bytes);
            let (res, peak, largest) = measure(|| {
                let mut fw = FileWriter::new(
                    Cursor::new(Vec::new()),
                    "o.root",
                    &fixed_write_opts(Compression::None),
                )
                .unwrap();
                tree_to_rntuple(
                    &rf,
                    "Events",
                    &mut fw,
                    "",
                    None,
                    &ConvertOptions::default().with_batch_entries(128),
                )
            });
            assert!(res.is_err(), "convert {label} must fail");
            assert!(
                peak < 4 * MIB && largest < 2 * MIB,
                "convert {label}: peak={peak}, largest={largest}"
            );
        }
    }

    // 3c. Huge entry counts (both with branches AND 0-field / all-skipped trees!)
    {
        // Case 1: Tree with scalar branch whose fEntries is patched to i64::MAX
        let sentinel_entries: i64 = 7;
        let mut dir = Directory::new();
        dir.add_tree(WriteTree::new(
            "T",
            vec![("x".into(), Column::I32(vec![1; sentinel_entries as usize]))],
        ))
        .unwrap();
        let mut raw = dir
            .to_bytes("huge_ent.root", &fixed_write_opts(Compression::None))
            .unwrap();
        let probe = open_mem(raw.clone());
        let tkey = probe.key("T").unwrap();
        let tstart = (tkey.seek_key + tkey.key_len as u64) as usize;
        let tend = (tkey.seek_key + tkey.nbytes as u64) as usize;
        let rel = find_subslice(&raw[tstart..tend], &sentinel_entries.to_be_bytes())
            .expect("find TTree::fEntries");
        put_i64_be(&mut raw, tstart + rel, i64::MAX);
        let rf = open_mem(raw);
        assert_eq!(rf.tree("T").unwrap().entries, i64::MAX);
        let (res, peak, largest) = measure(|| {
            let mut fw = FileWriter::new(
                Cursor::new(Vec::new()),
                "o.root",
                &fixed_write_opts(Compression::None),
            )
            .unwrap();
            tree_to_rntuple(
                &rf,
                "T",
                &mut fw,
                "",
                None,
                &ConvertOptions::default().with_batch_entries(64),
            )
        });
        assert!(res.is_err(), "huge fEntries with branch must fail");
        assert!(
            peak < 4 * MIB && largest < 2 * MIB,
            "huge fEntries: peak={peak}, largest={largest}"
        );

        // Case 2: All-skipped tree (analysis_objects.root `events` has only unsupported branches!)
        let obj_probe = open_mem(fixture("analysis_objects.root"));
        let otree = obj_probe.tree("events").unwrap();
        let orig_entries = otree.entries;
        assert!(orig_entries > 0);
        let (res_err, peak_e, _) = measure(|| {
            let mut fw = FileWriter::new(
                Cursor::new(Vec::new()),
                "o.root",
                &fixed_write_opts(Compression::None),
            )
            .unwrap();
            tree_to_rntuple(
                &obj_probe,
                "events",
                &mut fw,
                "",
                None,
                &ConvertOptions::default(),
            )
        });
        assert!(matches!(res_err, Err(Error::Unsupported(_))));
        assert!(peak_e < 4 * MIB);

        let (res_skip, peak_s, _) = measure(|| {
            let mut fw = FileWriter::new(
                Cursor::new(Vec::new()),
                "o.root",
                &fixed_write_opts(Compression::None),
            )
            .unwrap();
            let rep = tree_to_rntuple(
                &obj_probe,
                "events",
                &mut fw,
                "",
                None,
                &ConvertOptions::default().with_unsupported_policy(UnsupportedBranchPolicy::Skip),
            )?;
            let _ = fw.finish();
            Ok::<_, Error>(rep)
        });
        let rep = res_skip.unwrap();
        assert_eq!(rep.entries, orig_entries as u64);
        assert!(rep.fields_converted.is_empty());
        assert!(!rep.branches_skipped.is_empty());
        assert!(peak_s < 4 * MIB);

        // Now patch an uncompressed tree so its fEntries is huge (10_000_000_000) AND we convert with `branches: Some(vec![])` (0 fields)!
        let mut dir0 = Directory::new();
        dir0.add_tree(WriteTree::new(
            "T0",
            vec![("x".into(), Column::I32(vec![1, 2, 3, 4, 5]))],
        ))
        .unwrap();
        let mut raw0 = dir0
            .to_bytes(
                "huge_empty_fields.root",
                &fixed_write_opts(Compression::None),
            )
            .unwrap();
        let p0 = open_mem(raw0.clone());
        let k0 = p0.key("T0").unwrap();
        let s0 = (k0.seek_key + k0.key_len as u64) as usize;
        let e0 = (k0.seek_key + k0.nbytes as u64) as usize;
        let r0 = find_subslice(&raw0[s0..e0], &5i64.to_be_bytes()).expect("find fEntries=5");
        put_i64_be(&mut raw0, s0 + r0, 10_000_000_000i64);
        let rf0 = open_mem(raw0);
        assert_eq!(rf0.tree("T0").unwrap().entries, 10_000_000_000);
        let opts_empty_fields = ConvertOptions::default()
            .with_branches(Vec::<String>::new())
            .with_cluster_entries(64)
            .with_batch_entries(64);
        let (res0, peak0, largest0) = measure(|| {
            let mut fw = FileWriter::new(
                Cursor::new(Vec::new()),
                "o.root",
                &fixed_write_opts(Compression::None),
            )
            .unwrap();
            tree_to_rntuple(&rf0, "T0", &mut fw, "", None, &opts_empty_fields)
        });
        assert!(
            res0.is_err(),
            "0-field tree claiming 10B entries without data must fail cleanly without hanging/OOM"
        );
        assert!(
            peak0 < 4 * MIB && largest0 < 2 * MIB,
            "0-field huge fEntries: peak={peak0}, largest={largest0}"
        );
    }

    // 3d. Huge jagged counts (both counted jagged arrays and unsplit std::vector<float>)
    {
        // Counted jagged array: patch nJet basket value from 0x11223344-like sentinel (or 3) to i32::MAX
        let mut dir = Directory::new();
        dir.add_tree(WriteTree::new(
            "J",
            vec![
                ("nJet".into(), Column::I32(vec![2, 3])),
                (
                    "Jet_pt".into(),
                    Column::counted_f32("nJet", vec![vec![1.0, 2.0], vec![3.0, 4.0, 5.0]]),
                ),
                (
                    "vf".into(),
                    Column::vec_f32(vec![vec![1.0, 2.0], vec![3.0]]),
                ),
            ],
        ))
        .unwrap();
        let raw = dir
            .to_bytes("jag.root", &fixed_write_opts(Compression::None))
            .unwrap();
        let probe = open_mem(raw.clone());
        let t = probe.tree("J").unwrap();

        // Corrupt Jet_pt's TBasket fEntryOffset table so entry 0 claims a huge byte span (i32::MAX)
        let bj = t.branch("Jet_pt").unwrap();
        let jseek = bj.basket_seek[0] as usize;
        let jbytes = bj.basket_bytes[0] as usize;
        let jkl = u16::from_be_bytes([raw[jseek + 14], raw[jseek + 15]]) as usize;
        // Entry offset table sits at the tail of the basket (last 4*(nev+1) bytes before/with table length);
        // patching the second offset entry to i32::MAX claims ~536M floats in entry 0.
        let mut bad_count = raw.clone();
        let off_end = jseek + jbytes;
        assert!(off_end >= jseek + jkl + 12);
        put_i32_be(&mut bad_count, off_end - 8, i32::MAX);
        let rf_cnt = open_mem(bad_count);
        let (res, peak, largest) = measure(|| {
            let mut fw = FileWriter::new(
                Cursor::new(Vec::new()),
                "o.root",
                &fixed_write_opts(Compression::None),
            )
            .unwrap();
            tree_to_rntuple(&rf_cnt, "J", &mut fw, "", None, &ConvertOptions::default())
        });
        assert!(res.is_err(), "huge counted jagged entry offset must fail");
        assert!(
            peak < 4 * MIB && largest < 2 * MIB,
            "huge Jet_pt offset: peak={peak}, largest={largest}"
        );

        // Corrupt unsplit std::vector<float> basket: overwrite element count (2i32) inside basket payload to i32::MAX
        let bv = t.branch("vf").unwrap();
        let vseek = bv.basket_seek[0] as usize;
        let vbytes = bv.basket_bytes[0] as usize;
        let vkl = u16::from_be_bytes([raw[vseek + 14], raw[vseek + 15]]) as usize;
        let mut bad_vec = raw.clone();
        // In unsplit vector<float> basket, entry 0 starts at vseek + vkl with 6-byte versioned header + 4-byte count (2)
        if let Some(rel) = find_subslice(&bad_vec[vseek + vkl..vseek + vbytes], &2i32.to_be_bytes())
        {
            put_i32_be(&mut bad_vec, vseek + vkl + rel, i32::MAX);
            let rf_vec = open_mem(bad_vec);
            let (res, peak, largest) = measure(|| {
                let mut fw = FileWriter::new(
                    Cursor::new(Vec::new()),
                    "o.root",
                    &fixed_write_opts(Compression::None),
                )
                .unwrap();
                tree_to_rntuple(&rf_vec, "J", &mut fw, "", None, &ConvertOptions::default())
            });
            assert!(res.is_err(), "huge std::vector<float> count must fail");
            assert!(
                peak < 4 * MIB && largest < 2 * MIB,
                "huge vector count: peak={peak}, largest={largest}"
            );
        }
    }

    // 3e. Nested vector depth > MAX_VECTOR_DEPTH (both Error and Skip policies)
    {
        // Build a synthetic Tree with a branch claiming vector<vector<...<float>...>> of depth MAX_VECTOR_DEPTH + 2
        let src = open_mem(fixture("tree_v05.root"));
        let mut tree = src.tree_at("Events").unwrap();
        let deep_class = format!(
            "{}float{}",
            "vector<".repeat(MAX_VECTOR_DEPTH + 2),
            ">".repeat(MAX_VECTOR_DEPTH + 2)
        );
        let deep_branch = tree
            .branches
            .iter_mut()
            .find(|b| b.name == "vvf")
            .expect("vvf branch in tree_v05");
        deep_branch.class_name = deep_class;
        let (res_err, peak_e, _) = measure(|| {
            infer_rntuple_schema(
                &src,
                &tree,
                &ConvertOptions::default().with_branches(["vvf"]),
            )
        });
        assert!(
            matches!(res_err, Err(Error::Unsupported(_))),
            "depth > MAX_VECTOR_DEPTH under Error: {res_err:?}"
        );
        assert!(peak_e < 2 * MIB);

        let (res_skip, peak_s, _) = measure(|| {
            infer_rntuple_schema(
                &src,
                &tree,
                &ConvertOptions::default()
                    .with_branches(["vvf"])
                    .with_unsupported_policy(UnsupportedBranchPolicy::Skip),
            )
        });
        let (schema, fields, skipped) = res_skip.unwrap();
        assert!(schema.fields.is_empty() && fields.is_empty() && skipped.len() == 1);
        assert!(peak_s < 2 * MIB);
    }

    // 3f. Mismatched TreeChain schemas
    {
        let make = |col: Column| -> MemorySource {
            let mut d = Directory::new();
            d.add_tree(WriteTree::new("E", vec![("a".into(), col)]))
                .unwrap();
            MemorySource(
                d.to_bytes("c.root", &fixed_write_opts(Compression::None))
                    .unwrap(),
            )
        };
        let chain = TreeChain::open(
            vec![make(Column::F64(vec![1.0])), make(Column::F32(vec![1.0]))],
            "E",
        )
        .unwrap();
        let (res, peak, largest) = measure(|| {
            let mut fw = FileWriter::new(
                Cursor::new(Vec::new()),
                "o.root",
                &fixed_write_opts(Compression::None),
            )
            .unwrap();
            chain_to_rntuple(&chain, &mut fw, "", None, &ConvertOptions::default())
        });
        assert!(
            matches!(res, Err(Error::Unsupported(_))),
            "TreeChain schema mismatch: {res:?}"
        );
        assert!(peak < 2 * MIB && largest < MIB);
    }
}

// ===========================================================================
// 4. Parallel decompression (`threads = 4`) hostile tests
// ===========================================================================

fn test_parallel_decompression_hostile() {
    // 4a. Corrupt compressed TBaskets across Zlib, Lz4, Zstd with threads = 4 and read_branches
    for (label, codec) in [
        ("zlib", Compression::Zlib(1)),
        ("lz4", Compression::Lz4(1)),
        ("zstd", Compression::Zstd(1)),
    ] {
        // 30_000 entries -> ~180 KiB compressed across 15+ baskets for `x` (> PARALLEL_MIN_BYTES = 64 KiB)
        let base = build_parallel_tree_bytes(codec, 30_000, 0xCAFE_1234);
        let probe = open_mem(base.clone());
        let tree = probe.tree("Events").unwrap();
        let bx = tree.branch("x").unwrap();
        assert!(
            bx.write_basket >= 10,
            "{label}: baskets={}",
            bx.write_basket
        );
        assert!(
            on_disk_basket_bytes(bx) >= 128 * 1024,
            "{label}: bytes={}",
            on_disk_basket_bytes(bx)
        );

        let idx_a = 2usize;
        let idx_b = 7usize;

        // Mode 1: Corrupt compressed payload in two baskets (idx_a and idx_b) -> must deterministically report idx_a!
        {
            let mut m = base.clone();
            for &idx in &[idx_a, idx_b] {
                let seek = bx.basket_seek[idx] as usize;
                let nbytes = bx.basket_bytes[idx] as usize;
                let kl = u16::from_be_bytes([m[seek + 14], m[seek + 15]]) as usize;
                let start = (seek + kl + 10).min(seek + nbytes);
                let end = (start + 24).min(seek + nbytes);
                for b in &mut m[start..end] {
                    *b ^= 0xFF;
                }
            }
            let rf = open_mem(m);
            let t = rf.tree("Events").unwrap();
            let b_x = t.branch("x").unwrap();
            let b_k = t.branch("k").unwrap();

            rf.set_decompression_threads(1);
            let seq_err = rf
                .read_branches(&[b_x, b_k], 0, t.entries)
                .unwrap_err()
                .to_string();
            assert!(
                seq_err.contains(&format!("basket {idx_a}")),
                "{label} seq: {seq_err}"
            );

            rf.set_decompression_threads(4);
            for _ in 0..4 {
                let (res, peak, largest) = measure(|| rf.read_branches(&[b_x, b_k], 0, t.entries));
                assert_eq!(
                    res.unwrap_err().to_string(),
                    seq_err,
                    "{label} parallel payload determinism"
                );
                assert!(
                    peak < 16 * MIB && largest < 8 * MIB,
                    "{label} par payload: peak={peak}, largest={largest}"
                );
            }
        }

        // Mode 2: Truncated block (9-byte header declares comp > remaining basket bytes)
        {
            let mut m = base.clone();
            let seek = bx.basket_seek[idx_a] as usize;
            let kl = u16::from_be_bytes([m[seek + 14], m[seek + 15]]) as usize;
            put_u24_le(&mut m, seek + kl + 3, 0xFF_FFFF);
            let rf = open_mem(m);
            let t = rf.tree("Events").unwrap();
            let b_x = t.branch("x").unwrap();
            let b_k = t.branch("k").unwrap();

            rf.set_decompression_threads(1);
            let seq_err = rf
                .read_branches(&[b_x, b_k], 0, t.entries)
                .unwrap_err()
                .to_string();
            rf.set_decompression_threads(4);
            let (res, peak, largest) = measure(|| rf.read_branches(&[b_x, b_k], 0, t.entries));
            assert_eq!(
                res.unwrap_err().to_string(),
                seq_err,
                "{label} parallel trunc determinism"
            );
            assert!(
                peak < 16 * MIB && largest < 8 * MIB,
                "{label} par trunc: peak={peak}, largest={largest}"
            );
        }

        // Mode 3: Huge declared uncompressed length in TBasket fObjlen (0x7FFF_FFFF) AND 9-byte header uncomp (0xFF_FFFF)
        {
            let mut m = base.clone();
            let seek = bx.basket_seek[idx_a] as usize;
            let kl = u16::from_be_bytes([m[seek + 14], m[seek + 15]]) as usize;
            put_u32_be(&mut m, seek + 6, 0x7FFF_FFFF); // TKey::fObjlen
            put_u24_le(&mut m, seek + kl + 6, 0xFF_FFFF); // block uncomp = 16 MiB
            let rf = open_mem(m);
            let t = rf.tree("Events").unwrap();
            let b_x = t.branch("x").unwrap();
            let b_k = t.branch("k").unwrap();

            rf.set_decompression_threads(1);
            let seq_err = rf
                .read_branches(&[b_x, b_k], 0, t.entries)
                .unwrap_err()
                .to_string();
            rf.set_decompression_threads(4);
            let (res, peak, largest) = measure(|| rf.read_branches(&[b_x, b_k], 0, t.entries));
            assert_eq!(
                res.unwrap_err().to_string(),
                seq_err,
                "{label} parallel huge-uncomp determinism"
            );
            // Documented decompress() bound: at most 2 * BLOCK_LIMIT (32 MiB) for a 0xFF_FFFF block + 2 GiB fObjlen,
            // plus small worker buffers — strictly bounded and never allocating the 2.15 GiB fObjlen!
            assert!(
                peak < 40 * MIB && largest <= 16 * MIB,
                "{label} par huge-uncomp: peak={peak}, largest={largest}"
            );
        }
    }

    // 4b. Corrupt compressed LZMA (XZ) TBaskets with threads = 4 and read_branches
    //     Builds real XZ-compressed TBaskets from tests/vectors/block.xz (3168 = 396 * 8 bytes uncompressed)
    //     and scales across >= 128 KiB on-disk baskets so the 4-thread parallel pool genuinely runs LZMA!
    {
        let xz_stream = fixture("block-crc32.xz");
        let plain_len = fixture("block.bin").len();
        assert_eq!(plain_len, 3168);
        assert_eq!(plain_len % 8, 0);
        let entries_per_basket = (plain_len / 8) as i64;

        // Build a base uncompressed tree with 1 basket of 396 f64s so we can reuse its exact TBasket header.
        let mut dir = Directory::new();
        dir.add_tree(WriteTree::new(
            "Events",
            vec![
                (
                    "x".into(),
                    Column::F64(vec![1.0; entries_per_basket as usize]),
                ),
                (
                    "k".into(),
                    Column::I64(vec![7; entries_per_basket as usize]),
                ),
            ],
        ))
        .unwrap();
        let mut lzma_bytes = dir
            .to_bytes("par_lzma.root", &fixed_write_opts(Compression::None))
            .unwrap();
        let probe = open_mem(lzma_bytes.clone());
        let tree = probe.tree("Events").unwrap();
        let b_x = tree.branch("x").unwrap().clone();
        let b_k = tree.branch("k").unwrap().clone();
        let seek0 = b_x.basket_seek[0] as usize;
        let kl0 = u16::from_be_bytes([lzma_bytes[seek0 + 14], lzma_bytes[seek0 + 15]]) as usize;
        let hdr_template = lzma_bytes[seek0..seek0 + kl0].to_vec();

        let make_xz_basket = |stream: &[u8], seek_pos: u64| -> Vec<u8> {
            let mut block = Vec::with_capacity(9 + stream.len());
            block.extend_from_slice(b"XZ\0");
            block.extend_from_slice(&(stream.len() as u32).to_le_bytes()[..3]);
            block.extend_from_slice(&(plain_len as u32).to_le_bytes()[..3]);
            block.extend_from_slice(stream);

            let mut bk = hdr_template.clone();
            let total_nbytes = (kl0 + block.len()) as u32;
            put_u32_be(&mut bk, 0, total_nbytes); // fNbytes
            put_u32_be(&mut bk, 6, plain_len as u32); // fObjlen
                                                      // fVersion > 1000 uses 64-bit fSeekKey at offset 18..26; 32-bit uses 18..22
            let ver = i16::from_be_bytes([bk[4], bk[5]]);
            if ver > 1000 {
                bk[18..26].copy_from_slice(&seek_pos.to_be_bytes());
            } else {
                put_u32_be(&mut bk, 18, seek_pos as u32);
            }
            bk.extend_from_slice(&block);
            bk
        };

        let good_seek = lzma_bytes.len() as i64;
        let good_bk = make_xz_basket(&xz_stream, good_seek as u64);
        let good_nbytes = good_bk.len() as i32;
        lzma_bytes.extend_from_slice(&good_bk);

        let mut bad_stream = xz_stream.clone();
        bad_stream[40] ^= 0xFF; // corrupt XZ payload bytes
        let bad_seek = lzma_bytes.len() as i64;
        let bad_bk = make_xz_basket(&bad_stream, bad_seek as u64);
        let bad_nbytes = bad_bk.len() as i32;
        lzma_bytes.extend_from_slice(&bad_bk);

        // Scale cloned branch metadata to >= 128 KiB of on-disk LZMA baskets, placing bad LZMA at index 3 and 9!
        let repeats = (140 * 1024usize).div_ceil(good_nbytes as usize).max(16);
        let mut sc_x = b_x.clone();
        sc_x.basket_bytes.clear();
        sc_x.basket_seek.clear();
        sc_x.basket_entry.clear();
        sc_x.embedded_baskets.clear();
        let mut sc_k = b_k.clone();
        sc_k.basket_bytes.clear();
        sc_k.basket_seek.clear();
        sc_k.basket_entry.clear();
        sc_k.embedded_baskets.clear();
        let mut cur = 0i64;
        for idx in 0..repeats {
            let is_bad = idx == 3 || idx == 9;
            sc_x.basket_bytes
                .push(if is_bad { bad_nbytes } else { good_nbytes });
            sc_x.basket_seek
                .push(if is_bad { bad_seek } else { good_seek });
            sc_x.basket_entry.push(cur);

            sc_k.basket_bytes.push(b_k.basket_bytes[0]);
            sc_k.basket_seek.push(b_k.basket_seek[0]);
            sc_k.basket_entry.push(cur);
            cur += entries_per_basket;
        }
        sc_x.basket_entry.push(cur);
        sc_x.write_basket = repeats as i32;
        sc_x.entries = cur;
        sc_k.basket_entry.push(cur);
        sc_k.write_basket = repeats as i32;
        sc_k.entries = cur;
        assert!(on_disk_basket_bytes(&sc_x) >= 128 * 1024);

        let rf = open_mem(lzma_bytes);
        assert!(rf.read_basket(&sc_x, 0).unwrap().key.compressed());
        rf.set_decompression_threads(1);
        let seq_err = rf
            .read_branches(&[&sc_x, &sc_k], 0, sc_x.entries)
            .unwrap_err()
            .to_string();
        assert!(seq_err.contains("basket 3"), "lzma seq: {seq_err}");

        rf.set_decompression_threads(4);
        for _ in 0..4 {
            let (res, peak, largest) =
                measure(|| rf.read_branches(&[&sc_x, &sc_k], 0, sc_x.entries));
            assert_eq!(
                res.unwrap_err().to_string(),
                seq_err,
                "lzma parallel determinism"
            );
            // Note: block.xz declares an 8 MiB dictionary; 4 threads may allocate up to ~4 * 8 MiB dictionaries
            // simultaneously before early-stopping on basket 3.
            assert!(
                peak < 64 * MIB && largest <= 64 * MIB,
                "lzma par: peak={peak}, largest={largest}"
            );
        }
    }

    // 4c. Corrupt RNTuple pages with threads = 4 and read_fields:
    //     bad checksums, truncated blocks, huge declared uncompressed lengths
    for (label, codec) in [
        ("zlib", Compression::Zlib(1)),
        ("lz4", Compression::Lz4(1)),
        ("zstd", Compression::Zstd(1)),
    ] {
        // Case 1: Bad XXH3-64 checksum on 2 pages (cluster 0 page 2 & cluster 1 page 1)
        {
            let mut bytes = build_parallel_rntuple_bytes(codec, true, 30_000, 0x5555_AAAA);
            let probe = open_mem(bytes.clone());
            let nt = probe.rntuple_at("events").unwrap();
            let x_col = nt.field("x").unwrap().columns[0];
            assert!(on_disk_column_bytes(&nt, x_col) >= 128 * 1024);
            let p1 = nt.clusters[0].pages(x_col)[2];
            let p2 = nt.clusters[1].pages(x_col)[1];
            for p in [p1, p2] {
                let off = p.locator.offset as usize + p.locator.size as usize; // trailing 8-byte checksum
                bytes[off] ^= 0x55;
            }
            let rf = open_mem(bytes);
            let nt = rf.rntuple_at("events").unwrap();
            rf.set_decompression_threads(1);
            let seq_err = rf
                .read_fields(&nt, &["x", "k"], 0, nt.entries)
                .unwrap_err()
                .to_string();
            assert!(
                seq_err.contains("page 2") && seq_err.contains("cluster 0"),
                "{label} rnt cksum seq: {seq_err}"
            );

            rf.set_decompression_threads(4);
            for _ in 0..4 {
                let (res, peak, largest) =
                    measure(|| rf.read_fields(&nt, &["x", "k"], 0, nt.entries));
                assert_eq!(
                    res.unwrap_err().to_string(),
                    seq_err,
                    "{label} rnt cksum par determinism"
                );
                assert!(
                    peak < 16 * MIB && largest < 8 * MIB,
                    "{label} rnt cksum: peak={peak}, largest={largest}"
                );
            }
        }

        // Case 2: Truncated compressed block (comp > locator.size) with valid re-sealed page checksum!
        {
            let mut bytes = build_parallel_rntuple_bytes(codec, true, 30_000, 0x6666_BBBB);
            let probe = open_mem(bytes.clone());
            let nt = probe.rntuple_at("events").unwrap();
            let x_col = nt.field("x").unwrap().columns[0];
            let p = nt.clusters[0].pages(x_col)[2];
            let off = p.locator.offset as usize;
            let sz = p.locator.size as usize;
            put_u24_le(&mut bytes, off + 3, 0xFF_FFFF); // truncated compressed length
            let cksum = xxh3(&bytes[off..off + sz]);
            bytes[off + sz..off + sz + 8].copy_from_slice(&cksum.to_le_bytes());

            let rf = open_mem(bytes);
            let nt = rf.rntuple_at("events").unwrap();
            rf.set_decompression_threads(1);
            let seq_err = rf
                .read_fields(&nt, &["x", "k"], 0, nt.entries)
                .unwrap_err()
                .to_string();
            rf.set_decompression_threads(4);
            let (res, peak, largest) = measure(|| rf.read_fields(&nt, &["x", "k"], 0, nt.entries));
            assert_eq!(
                res.unwrap_err().to_string(),
                seq_err,
                "{label} rnt trunc par determinism"
            );
            assert!(
                peak < 16 * MIB && largest < 8 * MIB,
                "{label} rnt trunc: peak={peak}, largest={largest}"
            );
        }

        // Case 3: Huge declared uncompressed length in 9-byte ROOT block header (0xFF_FFFF = 16 MiB) with valid checksum!
        {
            let mut bytes = build_parallel_rntuple_bytes(codec, true, 30_000, 0x7777_CCCC);
            let probe = open_mem(bytes.clone());
            let nt = probe.rntuple_at("events").unwrap();
            let x_col = nt.field("x").unwrap().columns[0];
            let p = nt.clusters[0].pages(x_col)[1];
            let off = p.locator.offset as usize;
            let sz = p.locator.size as usize;
            put_u24_le(&mut bytes, off + 6, 0xFF_FFFF); // declared uncompressed = 16 MiB
            let cksum = xxh3(&bytes[off..off + sz]);
            bytes[off + sz..off + sz + 8].copy_from_slice(&cksum.to_le_bytes());

            let rf = open_mem(bytes);
            let nt = rf.rntuple_at("events").unwrap();
            rf.set_decompression_threads(1);
            let seq_err = rf
                .read_fields(&nt, &["x", "k"], 0, nt.entries)
                .unwrap_err()
                .to_string();
            rf.set_decompression_threads(4);
            let (res, peak, largest) = measure(|| rf.read_fields(&nt, &["x", "k"], 0, nt.entries));
            assert_eq!(
                res.unwrap_err().to_string(),
                seq_err,
                "{label} rnt huge-uncomp par determinism"
            );
            // Documented decompress() bound: at most 2 * BLOCK_LIMIT (32 MiB) for a 0xFF_FFFF block, plus worker buffers.
            assert!(
                peak < 40 * MIB && largest <= 16 * MIB,
                "{label} rnt huge-uncomp: peak={peak}, largest={largest}"
            );
        }
    }
}

#[test]
fn hostile_v06_subsystems_never_oom_or_panic() {
    test_merger_hostile();
    test_roofit_deep_hostile();
    test_convert_hostile();
    test_parallel_decompression_hostile();
}
