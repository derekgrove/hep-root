//! Byte-level corruption sweep across a comprehensive ROOT file: exercises reading, merging,
//! converting, and updating on every mutated byte, verifying no panics, bounded memory usage,
//! and strict checksum rejection on RNTuple pages and envelopes.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::io::Cursor;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicUsize, Ordering};

use hep_root::columns::Kind;
use hep_root::convert::{tree_to_rntuple, ConvertOptions};
use hep_root::rntuple::{
    xxh3, FieldData, FieldSpec, RNTupleFileWriter, RNTupleSchema, RNTupleWriteOptions,
};
use hep_root::source::MemorySource;
use hep_root::write::{
    Axis, Column, Compression, CycleSpec, Efficiency, FileUpdater, FileWriter, Graph, Histogram,
    HistogramClass, Named, Options, Parameter, Profile, Tree,
};
use hep_root::{merge_sources, MergeOptions, RootFile, Values};

/// Tracks per-thread live allocation bytes and peak allocation watermark.
struct Counting;

thread_local! {
    static HELD: Cell<isize> = const { Cell::new(0) };
    static MOST: Cell<isize> = const { Cell::new(0) };
}

fn hold(bytes: isize) {
    let held = HELD.get() + bytes;
    HELD.set(held);
    MOST.set(MOST.get().max(held));
}

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        hold(layout.size() as isize);
        System.alloc(layout)
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        hold(layout.size() as isize);
        System.alloc_zeroed(layout)
    }

    unsafe fn realloc(&self, pointer: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        hold(size as isize - layout.size() as isize);
        System.realloc(pointer, layout, size)
    }

    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        hold(-(layout.size() as isize));
        System.dealloc(pointer, layout)
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

/// Per-thread memory cap for operations on a small few-kilobyte corrupted file.
const MOST_MEMORY: isize = 24 << 20;

/// Run `check` across `bytes` with each byte at `places` mutated in turn (parallelized across cores).
/// Fails with the failing offset and mutated byte on any panic or allocation exceeding `MOST_MEMORY`.
fn sweep(
    bytes: &[u8],
    places: impl IntoIterator<Item = usize>,
    check: impl Fn(usize, Vec<u8>) + Sync,
) {
    let places: Vec<usize> = places.into_iter().collect();
    let next = AtomicUsize::new(0);
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get().min(8));
    std::thread::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(|| loop {
                let Some(&at) = places.get(next.fetch_add(1, Ordering::Relaxed)) else {
                    return;
                };
                let old = bytes[at];
                for new in [old ^ 0x80, 0xff, 1] {
                    if new == old {
                        continue;
                    }
                    let mut corrupted = bytes.to_vec();
                    corrupted[at] = new;
                    MOST.set(HELD.get());
                    let before = HELD.get();
                    let done = catch_unwind(AssertUnwindSafe(|| check(at, corrupted)));
                    let most = MOST.get() - before;
                    assert!(done.is_ok(), "byte {at}: {old:#04x} -> {new:#04x} panics");
                    assert!(
                        most < MOST_MEMORY,
                        "byte {at}: {old:#04x} -> {new:#04x} takes {most} bytes"
                    );
                }
            });
        }
    });
}

fn open(bytes: &[u8]) -> hep_root::Result<RootFile<MemorySource>> {
    RootFile::open(MemorySource(bytes.to_vec()))
}

fn options(compression: Compression) -> Options {
    let mut options = Options::default();
    options.compression = compression;
    options.time = Some(1_795_700_525);
    options.uuid = Some([0x42; 16]);
    options
}

fn axis() -> Axis {
    Axis::Fixed {
        bins: 2,
        min: 0.0,
        max: 2.0,
    }
}

fn histogram(name: &str) -> Histogram {
    Histogram::new(HistogramClass::TH1D, name, "title", axis())
        .with_values(&[1.0, 2.0])
        .with_variances(&[1.5, 2.5])
}

fn numbers(kind: Kind, bytes: Vec<u8>) -> FieldData {
    FieldData::Values(Values {
        kind,
        bytes,
        counts: None,
    })
}

/// Build an RNTuple schema covering every writable field representation and three sample entries.
fn ntuple() -> (RNTupleSchema, Vec<FieldData>) {
    let schema = RNTupleSchema::new()
        .field("i", FieldSpec::I32)
        .field("v", FieldSpec::vector(FieldSpec::F32))
        .field("s", FieldSpec::String)
        .field("o", FieldSpec::optional(FieldSpec::Bool));
    let floats: Vec<u8> = (0..4u8).flat_map(|x| f32::from(x).to_le_bytes()).collect();
    let batch = vec![
        numbers(Kind::I32, (0..12).collect()),
        FieldData::Collection {
            offsets: vec![0, 1, 1, 4],
            items: Box::new(numbers(Kind::F32, floats)),
        },
        FieldData::Strings {
            offsets: vec![0, 2, 2, 5],
            bytes: b"abcde".to_vec(),
        },
        FieldData::Optional {
            valid: vec![true, false, true],
            items: Box::new(numbers(Kind::Bool, vec![1, 0])),
        },
    ];
    (schema, batch)
}

fn ntuple_options() -> RNTupleWriteOptions {
    RNTupleWriteOptions::default()
        .with_compression(Compression::None)
        .with_time(1_795_700_525)
        .with_uuid([0x24; 16])
}

/// Build an uncompressed ROOT file containing every supported object type so each byte carries structure.
fn file_of_everything() -> Vec<u8> {
    let options = options(Compression::None);
    let mut file = FileWriter::new(Cursor::new(Vec::new()), "all.root", &options).unwrap();
    file.add_histogram("", &histogram("h")).unwrap();
    let mut plane = Histogram::new_2d(HistogramClass::TH2F, "h2", "", axis(), axis());
    plane.contents[5] = 3.0;
    file.add_histogram("dir/sub", &plane).unwrap();
    let mut profile = Profile::new("p", "", axis());
    profile.histogram.contents = vec![0.0, 4.0, 5.0, 0.0];
    profile.histogram.sumw2 = vec![0.0, 9.0, 11.0, 0.0];
    profile.bin_entries = vec![0.0, 2.0, 3.0, 0.0];
    file.add_profile("dir", &profile).unwrap();
    let graph = Graph::new("g", "", vec![1.0, 2.0], vec![3.0, 4.0]);
    file.add_graph("", &graph).unwrap();
    let total = Histogram::new(HistogramClass::TH1D, "t", "", axis()).with_values(&[4.0, 5.0]);
    let passed = Histogram::new(HistogramClass::TH1D, "s", "", axis()).with_values(&[1.0, 5.0]);
    let efficiency = Efficiency::new("e", "", passed, total);
    file.add_efficiency("", &efficiency).unwrap();
    file.add_parameter("", &Parameter::f64("x", 1.5)).unwrap();
    file.add_named("", &Named::new("n", "text")).unwrap();
    let strings = |words: [&str; 3]| words.map(String::from).to_vec();
    let tree = Tree::new(
        "tree",
        vec![
            ("n".into(), Column::I32(vec![1, 0, 2])),
            ("x".into(), Column::F64(vec![0.5, -1.0, 2.0])),
            (
                "jagged".into(),
                Column::Counted {
                    counter: "n".into(),
                    kind: Kind::U16,
                    counts: vec![1, 0, 2],
                    values: vec![1, 0, 2, 0, 3, 0],
                },
            ),
            (
                "vector".into(),
                Column::Vector {
                    kind: Kind::I8,
                    counts: vec![0, 2, 1],
                    values: vec![1, 2, 3],
                },
            ),
            ("text".into(), Column::StdString(strings(["a", "", "bc"]))),
        ],
    );
    file.add_tree("dir", &tree).unwrap();
    let (schema, batch) = ntuple();
    let mut stream = file
        .create_rntuple("", "ntuple", schema, ntuple_options())
        .unwrap();
    stream.fill_batch(&batch).unwrap();
    stream.finish().unwrap();
    file.finish().unwrap().into_inner()
}

/// Exercise every reader entry point on `bytes`, ignoring ordinary errors while ensuring no panic or OOM.
fn read_everything(bytes: &[u8]) {
    let Ok(file) = open(bytes) else { return };
    let _ = file.streamer_infos();
    let _ = file.trees_listing();
    let mut directories = vec![(String::new(), 0)];
    let mut seen = 0;
    while let Some((path, depth)) = directories.pop() {
        for key in file.directory_keys_at(&path).unwrap_or_default() {
            seen += 1;
            if seen > 40 {
                return;
            }
            let path = format!("{path}/{}", key.name);
            if key.class_name.starts_with("TDirectory") && depth < 4 {
                directories.push((path.clone(), depth + 1));
            }
            let _ = file.read_object(&key);
            let _ = file.read_streamed(&key);
            let _ = file.any_histogram(&key);
            let _ = file.profile(&key);
            let _ = file.graph(&key);
            let _ = file.parameter(&key);
            let _ = file.named(&key);
            if let Ok(efficiency) = file.efficiency(&key) {
                let _ = efficiency.intervals();
            }
            if let Ok(tree) = file.tree_at(&path) {
                read_tree(&file, &tree);
            }
            if let Ok(ntuple) = file.rntuple(&key) {
                for (path, _) in ntuple.walk().into_iter().take(12) {
                    let _ = file.read_field(&ntuple, &path, 0, ntuple.entries.min(50));
                }
            }
        }
    }
}

fn read_tree(file: &RootFile<MemorySource>, tree: &hep_root::Tree) {
    let _ = hep_root::columns::inventory(tree);
    for (_, branch) in tree.walk().into_iter().take(12) {
        let end = branch.entries.clamp(0, 50);
        let _ = file.read_branches(&[branch], 0, end);
        let _ = file.read_strings(branch, 0, end);
        for entry in [-1, 0, 2, branch.entries] {
            let _ = file.read_values(branch, entry);
        }
    }
}

/// Sample every `step`th byte offset in `bytes`, subsampling the 44 KiB `StreamerInfo` section at 1-in-20.
fn places(bytes: &[u8], step: usize) -> impl Iterator<Item = usize> {
    let file = open(bytes).unwrap();
    let start = file.header().seek_info as usize;
    let classes = start..start + file.header().nbytes_info as usize;
    let places = (0..bytes.len()).step_by(step);
    places.filter(move |at| !classes.contains(at) || (at / step).is_multiple_of(20))
}

#[test]
fn a_file_with_a_corrupted_byte_reads_as_an_error_or_a_value() {
    let bytes = file_of_everything();
    read_everything(&bytes);
    sweep(&bytes, places(&bytes, 3), |_, corrupted| {
        read_everything(&corrupted)
    });
}

/// Exercise merge (both raw-copy and re-encode), convert, and update against `corrupted`, returning how many succeeded.
fn write_from(bytes: &[u8], corrupted: Vec<u8>) -> usize {
    let mut written = 0;
    let merge = MergeOptions::new()
        .with_time(1_795_700_525)
        .with_uuid([1; 16]);
    let reencode = merge.clone().with_fast_tree_copy(false);
    let Ok(file) = open(&corrupted) else {
        return written;
    };
    let files = [open(bytes).unwrap(), file];
    for options in [&merge, &reencode] {
        let merged = merge_sources(&files, Cursor::new(Vec::new()), "m.root", options);
        if let Ok((merged, _)) = merged {
            open(&merged.into_inner()).expect("a merged file opens");
            written += 1;
        }
    }
    let options = self::options(Compression::None);
    let mut out = FileWriter::new(Cursor::new(Vec::new()), "c.root", &options).unwrap();
    let convert = ConvertOptions::default().with_write_options(options.clone());
    if tree_to_rntuple(&files[1], "dir/tree", &mut out, "", None, &convert).is_ok() {
        let converted = out.finish().unwrap().into_inner();
        open(&converted).expect("a converted file opens");
        written += 1;
    }
    if let Ok(mut updater) = FileUpdater::new(Cursor::new(corrupted), &options) {
        let _ = updater.delete("", "h", CycleSpec::All);
        let _ = updater.replace_histogram("dir/sub", &histogram("h2"));
        let _ = updater.add_histogram("new", &histogram("h"));
        if let Ok(updated) = updater.finish() {
            open(&updated.into_inner()).expect("an updated file opens");
            written += 1;
        }
    }
    written
}

#[test]
fn a_file_with_a_corrupted_byte_is_merged_converted_and_updated_or_refused() {
    let bytes = file_of_everything();
    assert_eq!(write_from(&bytes, bytes.clone()), 4);
    sweep(&bytes, places(&bytes, 11), |_, corrupted| {
        write_from(&bytes, corrupted);
    });
}

#[test]
#[ignore = "two minutes: every byte, where the tests above take some"]
fn a_file_with_any_corrupted_byte() {
    let bytes = file_of_everything();
    sweep(&bytes, 0..bytes.len(), |_, corrupted| {
        read_everything(&corrupted);
        write_from(&bytes, corrupted);
    });
}

#[test]
fn every_truncated_file_is_refused() {
    let bytes = file_of_everything();
    for length in 0..bytes.len() {
        assert!(
            open(&bytes[..length]).is_err(),
            "{length} of {} bytes open",
            bytes.len()
        );
    }
}

/// Build a ROOT file containing a single checksummed RNTuple.
fn ntuple_file(compression: Compression) -> Vec<u8> {
    let (schema, batch) = ntuple();
    let options = ntuple_options().with_compression(compression);
    let out = Cursor::new(Vec::new());
    let mut writer = RNTupleFileWriter::new(out, "n.root", "ntuple", schema, options).unwrap();
    writer.fill_batch(&batch).unwrap();
    writer.finish().unwrap().into_inner()
}

const FIELDS: [&str; 4] = ["i", "v", "s", "o"];

fn read_fields(file: &RootFile<MemorySource>) -> Vec<hep_root::Result<FieldData>> {
    let key = file.key("ntuple").unwrap();
    let ntuple = file.rntuple(key).unwrap();
    FIELDS
        .iter()
        .map(|field| file.read_field(&ntuple, field, 0, 3))
        .collect()
}

#[test]
fn a_corrupted_page_is_an_error_and_never_other_values() {
    for compression in [Compression::None, Compression::Zstd(3)] {
        let bytes = ntuple_file(compression);
        let file = open(&bytes).unwrap();
        let ntuple = file.rntuple(file.key("ntuple").unwrap()).unwrap();
        let expected: Vec<FieldData> = read_fields(&file).into_iter().map(Result::unwrap).collect();
        assert_eq!(expected, self::ntuple().1);
        let mut pages = 0;
        for cluster in &ntuple.clusters {
            for column in 0..ntuple.columns.len() {
                for page in cluster.pages(column) {
                    assert!(page.checksum);
                    pages += 1;
                    let start = page.locator.offset as usize;
                    // The page and the checksum after it.
                    sweep(
                        &bytes,
                        start..start + page.locator.size as usize + 8,
                        |at, bytes| {
                            let read = read_fields(&open(&bytes).unwrap());
                            let bad = read.iter().filter(|field| field.is_err()).count();
                            assert_eq!(bad, 1, "byte {at} is in a page of one field");
                            for (field, expected) in read.iter().zip(&expected) {
                                assert!(
                                    field.as_ref().is_ok_and(|field| field == expected)
                                        || field.is_err()
                                );
                            }
                        },
                    );
                }
            }
        }
        assert_eq!(pages, 7, "one of each column");
    }
}

#[test]
fn a_corrupted_envelope_is_refused_by_its_checksum() {
    let bytes = ntuple_file(Compression::None);
    for (start, length) in envelopes(&bytes) {
        sweep(&bytes, start..start + length, |at, corrupted| {
            let file = open(&corrupted).unwrap();
            let read = file.rntuple(file.key("ntuple").unwrap());
            assert!(read.is_err(), "byte {at} of the envelope at {start}");
        });
    }
}

/// Locate `(offset, length)` for the RNTuple header, footer, and page-list envelopes in `bytes`.
fn envelopes(bytes: &[u8]) -> [(usize, usize); 3] {
    let file = open(bytes).unwrap();
    let anchor = file.rntuple(file.key("ntuple").unwrap()).unwrap().anchor;
    let header = (anchor.seek_header as usize, anchor.nbytes_header as usize);
    let footer = (anchor.seek_footer as usize, anchor.nbytes_footer as usize);
    // Envelope header layout: 16-bit envelope type (`3` = page list) + 48-bit byte length.
    let word = |at: usize| u64::from_le_bytes(bytes[at..at + 8].try_into().unwrap());
    let pages = (100..bytes.len() - 16)
        .filter(|&at| word(at) & 0xffff == 3)
        .map(|at| (at, (word(at) >> 16) as usize))
        .find(|&(at, length)| {
            (24..bytes.len() - at).contains(&length)
                && xxh3(&bytes[at..at + length - 8]) == word(at + length - 8)
        })
        .expect("a page list");
    [header, footer, pages]
}

#[test]
fn corrupted_envelopes_with_right_checksums_never_panic() {
    let bytes = ntuple_file(Compression::None);
    let envelopes = envelopes(&bytes);
    let word = |bytes: &[u8], at: usize| u64::from_le_bytes(bytes[at..at + 8].try_into().unwrap());
    let old_header = word(&bytes, envelopes[0].0 + envelopes[0].1 - 8);
    let accepted = AtomicUsize::new(0);
    for (start, length) in envelopes {
        // Checksum covers everything between the envelope type/length header and the trailing checksum.
        sweep(&bytes, start + 8..start + length - 8, |_, mut corrupted| {
            // Recompute the header checksum first because footer and page list embed it.
            for (at, length) in envelopes {
                let sum = at + length - 8;
                let new = xxh3(&corrupted[at..sum]).to_le_bytes();
                corrupted[sum..sum + 8].copy_from_slice(&new);
                if at == envelopes[0].0 {
                    for (at, _) in &envelopes[1..] {
                        for at in [at + 8, at + 16] {
                            if word(&corrupted, at) == old_header {
                                corrupted[at..at + 8].copy_from_slice(&new);
                            }
                        }
                    }
                }
            }
            let file = open(&corrupted).unwrap();
            let Ok(ntuple) = file.rntuple(file.key("ntuple").unwrap()) else {
                return;
            };
            accepted.fetch_add(1, Ordering::Relaxed);
            let _ = ntuple.storage_report();
            for (path, _) in ntuple.walk() {
                let _ = file.read_field(&ntuple, &path, 0, ntuple.entries.min(50));
            }
        });
    }
    let accepted = accepted.into_inner();
    assert!(accepted > 100, "{accepted} reached the reading of fields");
}
