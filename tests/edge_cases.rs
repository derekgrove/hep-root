//! Edge-case integration tests: non-finite weights, zero-entry trees and RNTuples,
//! maximum and over-limit directory nesting, cyclic directories, and out-of-range entry slices.

use std::io::Cursor;

use hep_root::columns::Kind;
use hep_root::convert::{chain_to_rntuple, ConvertOptions};
use hep_root::rntuple::{FieldData, FieldSpec, RNTupleSchema, RNTupleWriteOptions};
use hep_root::source::MemorySource;
use hep_root::write::{
    Axis, BranchKind, BranchSpec, Column, Compression, FileWriter, Histogram, HistogramClass,
    Options, Profile, Tree,
};
use hep_root::{merge_sources, Branch, MergeOptions, MergeReport, RootFile, TreeChain, Values};

type File = RootFile<MemorySource>;

fn options() -> Options {
    let mut options = Options::default();
    options.time = Some(1_795_700_525);
    options.uuid = Some([0x42; 16]);
    options
}

/// Create a ROOT file in memory populated by `fill`.
fn file(fill: impl FnOnce(&mut FileWriter<Cursor<Vec<u8>>>)) -> File {
    let mut writer = FileWriter::new(Cursor::new(Vec::new()), "f.root", &options()).unwrap();
    fill(&mut writer);
    let bytes = writer.finish().unwrap().into_inner();
    RootFile::open(MemorySource(bytes)).unwrap()
}

fn merge(files: &[File], fast: bool) -> hep_root::Result<(File, MergeReport)> {
    let options = MergeOptions::new().with_fast_tree_copy(fast);
    let (out, report) = merge_sources(files, Cursor::new(Vec::new()), "m.root", &options)?;
    let merged = RootFile::open(MemorySource(out.into_inner()))?;
    Ok((merged, report))
}

fn axis(bins: usize) -> Axis {
    Axis::Fixed {
        bins,
        min: 0.0,
        max: bins as f64,
    }
}

/// Map floats to bit patterns with a canonical NaN sentinel (exact NaN payload after summation is platform-dependent).
fn bits(values: &[f64]) -> Vec<u64> {
    let bits = |value: &f64| if value.is_nan() { f64::NAN } else { *value }.to_bits();
    values.iter().map(bits).collect()
}

const NAN: f64 = f64::NAN;
const INF: f64 = f64::INFINITY;

#[test]
fn weights_that_are_not_finite_are_kept_and_add_up_as_floats_do() {
    let histogram = |contents: [f64; 6], sumw2: [f64; 6]| {
        let mut h = Histogram::new(HistogramClass::TH1D, "h", "", axis(4));
        h.contents = contents.to_vec();
        h.sumw2 = sumw2.to_vec();
        h.entries = Some(6.0);
        h
    };
    let first = histogram(
        [NAN, 1.0, INF, INF, -0.0, 5e-324],
        [1.0, NAN, INF, 2.0, 0.0, 1e308],
    );
    let second = histogram(
        [1.0, NAN, 1.0, -INF, -0.0, 5e-324],
        [1.0, 1.0, INF, 3.0, 0.0, 1e308],
    );
    let files = [&first, &second].map(|h| file(|f| f.add_histogram("", h).unwrap()));

    // Written and read back bit for bit.
    let read = files[0].histogram(files[0].key("h").unwrap()).unwrap();
    assert_eq!(bits(&read.contents), bits(&first.contents));
    assert_eq!(bits(&read.sumw2), bits(&first.sumw2));
    assert!(read.integral(0..=5).is_nan());
    assert_eq!(read.integral(2..=5), INF);
    assert_eq!(read.integral(4..=5), 5e-324);

    let (merged, _) = merge(&files, true).unwrap();
    let sum = merged.histogram(merged.key("h").unwrap()).unwrap();
    // Accumulation starts at +0.0, so adding two -0.0 values yields +0.0 (whereas hadd starts from file 0 and keeps -0.0).
    let contents = [NAN, NAN, INF, NAN, 0.0, 1e-323];
    assert_eq!(bits(&sum.contents), bits(&contents));
    assert_eq!(bits(&sum.sumw2), bits(&[2.0, NAN, INF, 5.0, 0.0, INF]));
    assert_eq!(sum.entries, 12.0);
}

#[test]
fn projections_of_weights_that_are_not_finite_spoil_only_their_own_bins() {
    let mut h = Histogram::new_2d(HistogramClass::TH2D, "h", "", axis(3), axis(2));
    // Global cell index for (x, y) is `x + 5 * y`; flow bins sit at x in {0, 4} and y in {0, 3}.
    h.contents = (0..20).map(f64::from).collect();
    h.contents[5 + 1] = NAN;
    h.contents[5 + 2] = INF;
    h.contents[2] = NAN; // below y: in no projection of the bins of y
    let f = file(|f| f.add_histogram("", &h).unwrap());
    let read = f.histogram2d(f.key("h").unwrap()).unwrap();
    let on_x = read.projection_x(1..=2);
    assert_eq!(bits(&on_x.contents), bits(&[15.0, NAN, INF, 21.0, 23.0]));
    let on_y = read.projection_y(1..=3);
    assert!(on_y.contents[0].is_nan());
    assert!(on_y.contents[1].is_nan());
    assert_eq!(on_y.contents[2..], [11.0 + 12.0 + 13.0, 16.0 + 17.0 + 18.0]);
    assert_eq!(read.integral(3..=3, 1..=2), 8.0 + 13.0);
}

#[test]
fn profiles_with_empty_and_infinite_bins_merge() {
    let profile = |sum: f64| {
        let mut p = Profile::new("p", "", axis(2));
        p.histogram.contents = vec![0.0, sum, 0.0, 0.0];
        p.histogram.sumw2 = vec![0.0, sum * sum, 0.0, 0.0];
        p.bin_entries = vec![0.0, 1.0, 0.0, 0.0];
        p
    };
    let files = [3.0, INF].map(|sum| file(|f| f.add_profile("", &profile(sum)).unwrap()));
    let (merged, _) = merge(&files, true).unwrap();
    let p = merged.profile(merged.key("p").unwrap()).unwrap();
    assert_eq!(p.bin_value(1), INF);
    assert!(p.bin_error(1).is_nan(), "{}", p.bin_error(1));
    assert_eq!((p.bin_value(2), p.bin_error(2)), (0.0, 0.0));
}

fn columns(entries: i32) -> Vec<(String, Column)> {
    let n = entries as usize;
    let counts: Vec<usize> = (0..n).map(|i| i % 3).collect();
    let total: usize = counts.iter().sum();
    let counter = counts.iter().map(|&count| count as i32).collect();
    let words = (0..n).map(|i| "x".repeat(i % 4)).collect();
    vec![
        ("n".into(), Column::I32(counter)),
        (
            "jagged".into(),
            Column::Counted {
                counter: "n".into(),
                kind: Kind::U8,
                counts,
                values: (0..total).map(|i| i as u8).collect(),
            },
        ),
        ("word".into(), Column::StdString(words)),
    ]
}

fn tree_file(entries: i32) -> File {
    file(|f| f.add_tree("", &Tree::new("t", columns(entries))).unwrap())
}

fn ntuple_file(entries: u8) -> File {
    file(|f| {
        let schema = RNTupleSchema::new()
            .field("x", FieldSpec::U8)
            .field("v", FieldSpec::vector(FieldSpec::U8));
        let numbers = |bytes: Vec<u8>| {
            FieldData::Values(Values {
                kind: Kind::U8,
                bytes,
                counts: None,
            })
        };
        let options = RNTupleWriteOptions::default();
        let mut stream = f.create_rntuple("", "nt", schema, options).unwrap();
        if entries > 0 {
            let items = FieldData::Collection {
                offsets: (0..=u64::from(entries)).collect(),
                items: Box::new(numbers((0..entries).collect())),
            };
            let batch = [numbers((0..entries).collect()), items];
            stream.fill_batch(&batch).unwrap();
        }
        stream.finish().unwrap();
    })
}

#[test]
fn trees_without_entries_merge_with_each_other_and_with_filled_ones() {
    for fast in [true, false] {
        for entries in [&[0, 0, 0][..], &[0, 7], &[7, 0], &[0, 1, 0, 5, 0]] {
            let files: Vec<File> = entries.iter().map(|&n| tree_file(n)).collect();
            let (merged, report) = merge(&files, fast).unwrap();
            assert_eq!(report.trees_merged, 1);
            let tree = merged.tree("t").unwrap();
            assert_eq!(tree.entries, i64::from(entries.iter().sum::<i32>()));
            let names: Vec<&str> = tree.branches.iter().map(|b| b.name.as_str()).collect();
            assert_eq!(names, ["n", "jagged", "word"]);
            let expected: Vec<String> = entries
                .iter()
                .flat_map(|&n| (0..n as usize).map(|i| "x".repeat(i % 4)))
                .collect();
            let words = merged
                .read_strings(tree.branch("word").unwrap(), 0, tree.entries)
                .unwrap();
            assert_eq!(words, expected, "{entries:?} fast: {fast}");
            let jagged = merged
                .read_range(tree.branch("jagged").unwrap(), 0, tree.entries)
                .unwrap();
            let counts = entries.iter().flat_map(|&n| (0..n as usize).map(|i| i % 3));
            assert_eq!(jagged.counts, Some(counts.collect::<Vec<_>>()));
        }
    }
}

#[test]
fn rntuples_without_entries_merge_with_each_other_and_with_filled_ones() {
    for entries in [&[0, 0][..], &[0, 7], &[7, 0], &[0, 1, 0, 5, 0]] {
        let files: Vec<File> = entries.iter().map(|&n| ntuple_file(n)).collect();
        let (merged, report) = merge(&files, true).unwrap();
        assert_eq!(report.rntuples_merged, 1);
        let ntuple = merged.rntuple(merged.key("nt").unwrap()).unwrap();
        let expected: Vec<u8> = entries.iter().flat_map(|&n| 0..n).collect();
        assert_eq!(ntuple.entries, expected.len() as u64);
        let x = merged.read_field(&ntuple, "x", 0, ntuple.entries).unwrap();
        assert_eq!(x.into_values().unwrap().bytes, expected);
        let v = merged.read_field(&ntuple, "v", 0, ntuple.entries).unwrap();
        let FieldData::Collection { offsets, items } = v else {
            panic!("a collection expected")
        };
        assert!(offsets.iter().copied().eq(0..=ntuple.entries));
        assert_eq!(items.into_values().unwrap().bytes, expected);
        // One past the end is not an entry.
        assert!(merged
            .read_field(&ntuple, "x", 0, ntuple.entries + 1)
            .is_err());
    }
}

#[test]
fn a_chain_of_trees_without_entries_converts_to_an_rntuple_without_entries() {
    let chain = TreeChain::from_files(vec![tree_file(0), tree_file(0)], "t").unwrap();
    let converted = file(|f| {
        let options = ConvertOptions::default().with_write_options(options());
        chain_to_rntuple(&chain, f, "", None, &options).unwrap();
    });
    let ntuple = converted.rntuple(converted.key("t").unwrap()).unwrap();
    assert_eq!(ntuple.entries, 0);
    assert_eq!(ntuple.top_fields().len(), 3);
    for field in ntuple.top_fields() {
        let read = converted.read_field(&ntuple, &field.name, 0, 0).unwrap();
        assert!(read.is_empty(), "{}", field.name);
    }
}

#[test]
fn entries_outside_a_tree_are_errors() {
    let f = tree_file(5);
    let tree = f.tree("t").unwrap();
    let read = |branch: &Branch, first, last| match branch.name.as_str() {
        "word" => f.read_strings(branch, first, last).map(|read| read.len()),
        _ => f.read_range(branch, first, last).map(|read| read.len()),
    };
    for branch in &tree.branches {
        assert_eq!(read(branch, 5, 5).unwrap(), 0);
        let end = i64::MAX;
        for (first, last) in [(-1, 2), (0, 6), (6, 6), (3, 2), (i64::MIN, end), (5, end)] {
            let read = read(branch, first, last);
            assert!(read.is_err(), "{} {first}..{last}: {read:?}", branch.name);
        }
        for entry in [-1, 5, i64::MAX, i64::MIN] {
            assert!(f.read_entry(branch, entry).is_err(), "entry {entry}");
        }
    }
}

/// Build a ROOT file containing an empty histogram nested `depth` directories deep.
fn nested(depth: usize) -> (File, String) {
    let path = vec!["d"; depth].join("/");
    let h = Histogram::new(HistogramClass::TH1D, "h", "", axis(1));
    (file(|f| f.add_histogram(&path, &h).unwrap()), path)
}

#[test]
fn directories_are_merged_to_a_depth_of_64_and_refused_beyond() {
    let (deep, path) = nested(64);
    let (merged, report) = merge(&[deep], true).unwrap();
    assert_eq!(report.directories_created, 64);
    assert!(merged.histogram_at(&format!("{path}/h")).is_ok());
    assert_eq!(merged.directory_keys_at(&path).unwrap().len(), 1);

    let (deeper, path) = nested(65);
    assert!(deeper.histogram_at(&format!("{path}/h")).is_ok());
    let refused = merge(&[deeper], true).err().expect("too deep").to_string();
    assert!(refused.contains("nesting depth (64)"), "{refused}");
}

#[test]
fn a_directory_inside_itself_is_listed_without_end_nowhere() {
    let (f, _) = nested(2);
    let outer = f.key("d").unwrap().clone();
    let inner = f.key_at("d/d").unwrap();
    // Rewrite the inner directory key to point back to the outer directory.
    let list = f.read(0, f.header().end as usize).unwrap();
    let mut bytes = list.clone();
    let position = |key: &hep_root::file::Key| key.seek_key.to_be_bytes()[4..].to_vec();
    let (from, to) = (position(&inner), position(&outer));
    let places: Vec<usize> = (0..bytes.len() - 4)
        .filter(|&at| list[at..at + 4] == from)
        .collect();
    assert!(!places.is_empty());
    for at in places {
        bytes[at..at + 4].copy_from_slice(&to);
    }
    let f = RootFile::open(MemorySource(bytes)).unwrap();
    let listing = f.trees_listing().unwrap();
    assert!(listing.unopened > 0, "{listing:?}");
    let deep = vec!["d"; 200].join("/");
    assert!(
        f.dir_at(&deep).is_ok(),
        "each step is one more read of the same"
    );
    let refused = merge(&[f], true).err().expect("a cycle").to_string();
    assert!(refused.contains("cycle"), "{refused}");
}

#[test]
fn a_tree_written_in_batches_of_nothing_is_a_tree_without_entries() {
    let f = file(|f| {
        let specs = vec![
            BranchSpec::new("x", BranchKind::Scalar(Kind::F64)),
            BranchSpec::new("s", BranchKind::StdString),
        ];
        let mut tree = f.create_tree("", "t", "", specs).unwrap();
        for _ in 0..3 {
            let nothing = [Column::F64(vec![]), Column::StdString(vec![])];
            tree.fill_batch(&nothing).unwrap();
        }
        tree.finish().unwrap();
    });
    let tree = f.tree("t").unwrap();
    assert_eq!((tree.entries, f.tree_entries("t").unwrap()), (0, 0));
    assert!(tree.branches.iter().all(|branch| branch.write_basket == 0));
    assert!(tree.cluster_ranges(10).next().is_none());
    let mut batches = f.iter_branches(&tree, &tree.branches.iter().collect::<Vec<_>>()[..1], 10);
    assert!(batches.as_mut().unwrap().next().is_none());
}

#[test]
fn every_codec_keeps_values_that_do_not_compress_and_empty_ones() {
    let codecs = [
        Compression::None,
        Compression::Zlib(9),
        Compression::Lz4(4),
        Compression::Zstd(5),
    ];
    // Deterministic pseudo-random test values from a multiplicative LCG.
    let mut state = 1u64;
    let noise: Vec<u64> = std::iter::repeat_with(|| {
        state = state.wrapping_mul(0x9e37_79b9_7f4a_7c15).rotate_left(31) ^ 0x5bd1;
        state
    })
    .take(3000)
    .collect();
    for codec in codecs {
        let mut options = options();
        options.compression = codec;
        let mut f = FileWriter::new(Cursor::new(Vec::new()), "f.root", &options).unwrap();
        let columns = vec![
            ("noise".into(), Column::U64(noise.clone())),
            ("empty".into(), Column::StdString(vec![String::new(); 3000])),
        ];
        f.add_tree("", &Tree::new("t", columns)).unwrap();
        let f = RootFile::open(MemorySource(f.finish().unwrap().into_inner())).unwrap();
        let tree = f.tree("t").unwrap();
        let read = f.read_branches(&[&tree.branches[0]], 0, 3000).unwrap();
        assert_eq!(read[0].to_u64_vec().unwrap(), noise, "{codec:?}");
        let empty = f.read_strings(&tree.branches[1], 0, 3000).unwrap();
        assert!(empty.len() == 3000 && empty.iter().all(String::is_empty));
    }
}
