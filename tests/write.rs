//! Files written with `hep_root::write`: compared object by object with what ROOT 6.38.04 writes for the same content
//! (`write_reference.root`, made by `make_write_reference.C`), read back with hep-root's own readers, and refused
//! when what is added is inconsistent.

use std::collections::BTreeMap;

use hep_root::file::Key;
use hep_root::source::MemorySource;
use hep_root::write::{Axis, Column, Compression, Directory, Histogram, HistogramClass, Options, Tree, WriteError};
use hep_root::{ByteSource, Histogram1D, LocalFile, RootFile};

#[path = "common/content.rs"]
mod content;
use content::{copied_histograms, every_type, reference_content};

const REFERENCE: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/vectors/write_reference.root");

fn fixed() -> Options {
    let mut o = Options::default();
    o.uuid = Some([0x5a; 16]);
    o.time = Some(1_795_700_525);
    o
}

fn open(bytes: Vec<u8>) -> RootFile<MemorySource> {
    RootFile::open(MemorySource(bytes)).unwrap()
}

/// Every key of the file by path (directories included), the highest cycle of each name.
fn walk<S: ByteSource>(file: &RootFile<S>, dir: &str, out: &mut BTreeMap<String, Key>) {
    let keys = file.directory_keys_at(dir).unwrap();
    for key in hep_root::file::latest_cycles(&keys) {
        let path = if dir.is_empty() { key.name.clone() } else { format!("{dir}/{}", key.name) };
        if key.class_name == "TDirectory" {
            walk(file, &path, out);
        }
        out.insert(path, key.clone());
    }
}

/// Equal bytes, or a failure naming the first byte that differs.
fn same(expected: &[u8], got: &[u8], what: &str) {
    if let Some(k) = (0..expected.len().min(got.len())).find(|&k| expected[k] != got[k]) {
        let near = |b: &[u8]| b[k.saturating_sub(8)..(k + 8).min(b.len())].to_vec();
        panic!("{what}: byte {k} differs: ROOT wrote {:?} around it, this crate {:?}", near(expected), near(got));
    }
    assert_eq!(expected.len(), got.len(), "{what}: lengths");
}

#[test]
fn every_object_is_byte_for_byte_what_root_writes() {
    let root = RootFile::open(LocalFile::open(REFERENCE).unwrap()).unwrap();
    let mine = open(reference_content().to_bytes("write_reference.root", &fixed()).unwrap());
    let (mut theirs, mut ours) = (BTreeMap::new(), BTreeMap::new());
    walk(&root, "", &mut theirs);
    walk(&mine, "", &mut ours);
    let listing = |m: &BTreeMap<String, Key>| m.iter().map(|(p, k)| (p.clone(), k.class_name.clone(), k.title.clone(), k.cycle)).collect::<Vec<_>>();
    assert_eq!(listing(&theirs), listing(&ours));
    let mut compared = 0;
    for (path, key) in &theirs {
        let other = &ours[path];
        if key.class_name == "TDirectory" {
            continue;
        }
        let (mut expected, _) = root.read_object(key).unwrap();
        let (got, _) = mine.read_object(other).unwrap();
        if key.class_name == "TTree" {
            // the baskets lie elsewhere in the two files: put our positions into ROOT's record, then compare the
            // baskets themselves too (all but their time stamp and positions)
            let (t, u) = (root.tree_at(path).unwrap(), mine.tree_at(path).unwrap());
            for (a, b) in t.branches.iter().zip(&u.branches) {
                assert_eq!((a.basket_seek.len(), &a.basket_bytes), (b.basket_seek.len(), &b.basket_bytes), "{path}/{}", a.name);
                for (&sa, &sb) in a.basket_seek.iter().zip(&b.basket_seek).filter(|(s, _)| **s != 0) {
                    let at: Vec<usize> = expected.windows(8).enumerate().filter(|(_, w)| *w == sa.to_be_bytes()).map(|(i, _)| i).collect();
                    assert_eq!(at.len(), 1, "{path}/{}: basket position {sa} found once in ROOT's record", a.name);
                    expected[at[0]..at[0] + 8].copy_from_slice(&sb.to_be_bytes());
                    let n = a.basket_bytes[0] as usize;
                    let (x, y) = (root.read(sa as u64, n).unwrap(), mine.read(sb as u64, n).unwrap());
                    let what = format!("{path}/{} basket", a.name);
                    same(&x[..10], &y[..10], &what);
                    same(&x[14..18], &y[14..18], &what);
                    same(&x[34..], &y[34..], &what);
                    compared += 1;
                }
            }
        }
        same(&expected, &got, &format!("{path} ({})", key.class_name));
        compared += 1;
    }
    // 10 + 11 baskets, 3 trees, 5 histograms
    assert_eq!(compared, 21 + 3 + 5);
    let x = root.read(root.header().seek_info, root.header().nbytes_info as usize).unwrap();
    let y = mine.read(mine.header().seek_info, mine.header().nbytes_info as usize).unwrap();
    same(&x[..10], &y[..10], "StreamerInfo key");
    same(&x[14..18], &y[14..18], "StreamerInfo key");
    same(&x[26..], &y[26..], "StreamerInfo");
}

#[test]
fn histograms_read_back_with_hep_root() {
    let file = open(reference_content().to_bytes("x.root", &fixed()).unwrap());
    let h = file.histogram_at("th1f").unwrap();
    assert_eq!((h.class_name.as_str(), h.title.as_str(), h.bins, h.x_min, h.x_max), ("TH1F", "a TH1F", 2, 0.0, 2.0));
    assert_eq!((h.values(), h.variances(), h.edges.len()), (&[1.0, 2.5][..], vec![0.25, 0.0625], 0));
    // effective entries, as TH1::ResetStats gives them: 3.5^2 / 0.3125
    assert_eq!(h.entries, 39.2);

    let h = file.histogram_at("th1f_plain").unwrap();
    assert_eq!((h.contents.as_slice(), h.sumw2.len()), (&[0.0, 4.0, 0.1f32 as f64, -2.0, 9.0][..], 0));
    assert_eq!(h.errors(), [2.0, (0.1f32 as f64).sqrt(), 2.0f64.sqrt()]);

    let h = file.histogram_at("th1d_var").unwrap();
    assert_eq!((h.class_name.as_str(), h.bins, h.edges.as_slice(), h.x_min, h.x_max, h.entries), ("TH1D", 3, &[0.0, 1.0, 3.0, 6.0][..], 0.0, 6.0, 42.0));
    assert!(h.contents[0].is_nan() && h.contents[4] == f64::INFINITY);
    assert_eq!(h.values(), [1.0, 2.0, 3.0]);

    let h = file.histogram_at("shapes_fit_b/A/th1d").unwrap();
    assert_eq!((h.contents.as_slice(), h.sumw2.as_slice()), (&[0.5, 3.0, -1.25, 2.0][..], &[0.25, 2.25, 0.5625, 1.0][..]));
    assert_eq!(file.histogram_at("/shapes_fit_b/A/total").unwrap().values(), [1.0, 2.5]);
}

#[test]
fn histograms_read_with_hep_root_are_written_back_unchanged() {
    let fixture = RootFile::open(LocalFile::open(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/vectors/histograms.root")).unwrap()).unwrap();
    let paths = ["top", "binA/sig", "binA/bkg", "binB/bkg", "outer/inner/var"];
    let mut top = Directory::new();
    let (mut a, mut b, mut inner) = (Directory::new(), Directory::new(), Directory::new());
    for path in paths {
        let h = Histogram::from(&fixture.histogram_at(path).unwrap());
        match path.split('/').next().unwrap() {
            "binA" => a.add_histogram(h).unwrap(),
            "binB" => b.add_histogram(h).unwrap(),
            "outer" => inner.add_histogram(h).unwrap(),
            _ => top.add_histogram(h).unwrap(),
        }
    }
    top.add_directory("binA", a).unwrap();
    top.add_directory("binB", b).unwrap();
    top.add_directory("outer", Directory::new()).unwrap().add_directory("inner", inner).unwrap();
    for compression in [Compression::None, Compression::Zlib(6)] {
        let mut options = fixed();
        options.compression = compression;
        let copy = open(top.to_bytes("copy.root", &options).unwrap());
        for path in paths {
            assert_eq!(copy.histogram_at(path).unwrap(), fixture.histogram_at(path).unwrap(), "{path}");
        }
    }
}

/// What `Histogram::from` carries from a histogram read to the one written, as text (NaN is not equal to itself).
fn carried(h: &Histogram1D) -> String {
    let stats = [h.tsumw, h.tsumw2, h.tsumwx, h.tsumwx2];
    let axis = (h.bins, h.x_min, h.x_max, &h.edges, &h.x_axis.title, &h.y_axis.title);
    format!("{:?}", (&h.name, &h.title, axis, h.entries, &h.contents, &h.sumw2, stats, h.bin_error_option))
}

/// Every one-dimensional histogram of objects.root, of all six content kinds, copied through the reader and the
/// writer: the copy reads back with the same numbers, statistics, axis titles and bin error option. An integer kind
/// becomes a `TH1D`, and bin labels are not written.
#[test]
fn every_kind_of_histogram_read_is_written_back_with_what_the_writer_carries() {
    let fixture = RootFile::open(LocalFile::open(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/vectors/objects.root")).unwrap()).unwrap();
    let (paths, copies) = copied_histograms();
    assert_eq!(paths, ["h1/c", "h1/s", "h1/i", "h1/l", "h1/f", "h1/d", "flushed"]);
    let copy = open(copies.to_bytes("copied.root", &fixed()).unwrap());
    let mut seen = Vec::new();
    for path in &paths {
        let (original, copied) = (fixture.histogram_at(path).unwrap(), copy.histogram_at(path).unwrap());
        assert_eq!(carried(&copied), carried(&original), "{path}");
        assert_eq!(copied.class_name, if original.class_name == "TH1F" { "TH1F" } else { "TH1D" }, "{path}");
        assert!(copied.x_axis.labels.is_empty(), "{path}");
        seen.push((original.class_name.clone(), original.bin_error_option, !original.x_axis.labels.is_empty(), !original.sumw2.is_empty(), !original.edges.is_empty()));
    }
    // what the seven cover: every kind, the three bin error options, labels (dropped), fSumw2, variable bins
    use hep_root::BinErrorOption::{Normal, Poisson, Poisson2};
    let expected = [
        ("TH1C", Normal, true, false, false),
        ("TH1S", Normal, false, true, true),
        ("TH1I", Poisson, false, false, false),
        ("TH1L", Poisson2, false, false, false),
        ("TH1F", Normal, false, true, false),
        ("TH1D", Normal, true, false, false),
        ("TH1D", Normal, false, true, false),
    ];
    assert_eq!(seen, expected.map(|(class, option, labels, sumw2, edges)| (class.to_string(), option, labels, sumw2, edges)));
    // the TH1L count of 2^53 + 1 was rounded to a double when read, and that double is written
    assert_eq!(copy.histogram_at("h1/l").unwrap().contents, fixture.histogram_at("h1/l").unwrap().contents);
}

/// The statistics a histogram was read with describe its bins: new bins drop them, and they are computed again.
#[test]
fn given_statistics_are_stored_and_dropped_with_the_bins_they_described() {
    let fixture = RootFile::open(LocalFile::open(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/vectors/objects.root")).unwrap()).unwrap();
    let read = fixture.histogram_at("h1/f").unwrap();
    let h = Histogram::from(&read);
    assert_eq!(h.stats, Some([46.0, 209.0, 116.25, 362.0625]));
    assert_eq!(h.statistics(), (15.0, [46.0, 209.0, 116.25, 362.0625]));
    // the same bins without the given sums: TH1::ResetStats' sums, which are not those of the fills
    let mut reset = h.clone();
    reset.stats = None;
    assert_ne!(reset.statistics().1, h.statistics().1);
    let doubled: Vec<f64> = read.values().iter().map(|v| 2.0 * v).collect();
    let scaled = h.clone().with_values(&doubled);
    assert_eq!((scaled.stats, scaled.entries), (None, Some(15.0)));
    assert_eq!(scaled.statistics().1[0], doubled.iter().sum::<f64>());
    assert_eq!(h.clone().with_variances(&[1.0; 4]).stats, None);
    // given sums and no fEntries: the effective entries of those sums
    let mut given = Histogram::new(HistogramClass::TH1D, "g", "", Axis::Fixed { bins: 1, min: 0.0, max: 1.0 });
    given.sumw2 = vec![0.0, 4.0, 0.0];
    given.stats = Some([6.0, 4.0, 3.0, 1.5]);
    assert_eq!(given.statistics(), (9.0, [6.0, 4.0, 3.0, 1.5]));
    let file = open({
        let mut top = Directory::new();
        top.add_histogram(given).unwrap();
        top.to_bytes("g.root", &fixed()).unwrap()
    });
    let g = file.histogram_at("g").unwrap();
    assert_eq!((g.entries, g.tsumw, g.tsumw2, g.tsumwx, g.tsumwx2), (9.0, 6.0, 4.0, 3.0, 1.5));
}

#[test]
fn every_column_type_reads_back() {
    for compression in [Compression::None, Compression::Zlib(1)] {
        let mut options = fixed();
        options.compression = compression;
        let mut top = Directory::new();
        top.add_tree(Tree::new("types", every_type())).unwrap();
        let many: Vec<f64> = (0..100_000).map(|i| i as f64 * 0.25).collect();
        top.add_directory("deep", Directory::new()).unwrap().add_tree(Tree::new("many", vec![("x".into(), Column::F64(many.clone()))])).unwrap();
        let file = open(top.to_bytes("t.root", &options).unwrap());
        let tree = file.tree("types").unwrap();
        assert_eq!((tree.entries, tree.title.as_str(), tree.branches.len()), (3, "types", 11));
        let le = |name: &str| file.read_range(tree.branch(name).unwrap(), 0, 3).unwrap().bytes;
        assert_eq!(le("o"), [1, 0, 1]);
        assert_eq!(le("i8"), [128, 0, 127]);
        assert_eq!(le("u8"), [0, 200, 255]);
        assert_eq!(le("i16"), [-32768i16, 1, 32767].iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>());
        assert_eq!(le("u16"), [0u16, 1, 65535].iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>());
        assert_eq!(le("i32"), [i32::MIN, 0, i32::MAX].iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>());
        assert_eq!(le("u32"), [0, 1, u32::MAX].iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>());
        assert_eq!(le("i64"), [i64::MIN, 0, i64::MAX].iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>());
        assert_eq!(le("u64"), [0, 1, u64::MAX].iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>());
        assert_eq!(le("f32"), [-1.5f32, 0.0, 3.25e38].iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>());
        assert_eq!(le("f64"), [-1e300f64, 0.5, 1e-300].iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>());
        for (name, kind) in [("o", "bool"), ("u8", "uint8"), ("u16", "uint16"), ("u32", "uint32"), ("u64", "uint64"), ("f64", "double")] {
            assert_eq!(file.read_range(tree.branch(name).unwrap(), 0, 3).unwrap().kind.name(), kind, "{name}");
        }
        let deep = file.tree_at("deep/many").unwrap();
        assert_eq!(deep.entries, 100_000);
        let x = file.read_range(deep.branch("x").unwrap(), 0, 100_000).unwrap();
        assert_eq!(x.bytes, many.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>());
        let part = file.read_range(deep.branch("x").unwrap(), 99_998, 100_000).unwrap();
        assert_eq!(part.bytes, [many[99_998], many[99_999]].iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>());
    }
}

#[test]
fn an_empty_tree_has_no_baskets() {
    let mut top = Directory::new();
    top.add_tree(Tree::new("empty", vec![("x".into(), Column::F64(vec![])), ("n".into(), Column::I32(vec![]))])).unwrap();
    let file = open(top.to_bytes("e.root", &fixed()).unwrap());
    let tree = file.tree("empty").unwrap();
    assert_eq!((tree.entries, tree.branches[0].write_basket, tree.branches[0].basket_seek.iter().all(|&s| s == 0)), (0, 0, true));
    assert!(file.read_range(tree.branch("x").unwrap(), 0, 0).unwrap().bytes.is_empty());
}

#[test]
fn output_is_a_function_of_content_and_options() {
    let content = reference_content();
    let a = content.to_bytes("d.root", &fixed()).unwrap();
    assert_eq!(a, content.to_bytes("d.root", &fixed()).unwrap());
    let mut other = fixed();
    other.uuid = Some([0x11; 16]);
    let b = content.to_bytes("d.root", &other).unwrap();
    assert_eq!(a.len(), b.len());
    // the header's UUID and one per directory record (the top one and two subdirectories)
    let differing = a.iter().zip(&b).filter(|(x, y)| x != y).count();
    assert_eq!(differing, 16 * 4);
    assert_eq!(open(b).header().uuid, [0x11; 16]);
    // two files written without a fixed UUID get different ones
    let (x, y) = (content.to_bytes("d.root", &Options::default()).unwrap(), content.to_bytes("d.root", &Options::default()).unwrap());
    assert_ne!(open(x).header().uuid, open(y).header().uuid);
}

#[test]
fn compression_keeps_every_object_and_shrinks_the_file() {
    let mut content = reference_content();
    content.add_tree(Tree::new("big", vec![("x".into(), Column::F64((0..20_000).map(|i| (i % 7) as f64).collect()))])).unwrap();
    let plain = open(content.to_bytes("c.root", &fixed()).unwrap());
    let mut options = fixed();
    options.compression = Compression::Zlib(9);
    let bytes = content.to_bytes("c.root", &options).unwrap();
    assert!(bytes.len() < plain.header().end as usize / 3, "{} compressed, {} not", bytes.len(), plain.header().end);
    let packed = open(bytes);
    assert_eq!(packed.header().compress, 109);
    let (mut a, mut b) = (BTreeMap::new(), BTreeMap::new());
    walk(&plain, "", &mut a);
    walk(&packed, "", &mut b);
    assert_eq!(a.keys().collect::<Vec<_>>(), b.keys().collect::<Vec<_>>());
    let mut squeezed = 0;
    for (path, key) in &a {
        if key.class_name == "TDirectory" || key.class_name == "TTree" {
            continue;
        }
        assert_eq!(plain.read_object(key).unwrap().0, packed.read_object(&b[path]).unwrap().0, "{path}");
        squeezed += b[path].compressed() as usize;
    }
    assert_eq!(squeezed, 5, "every histogram is above 256 bytes and compresses");
    let tree = packed.tree("big").unwrap();
    assert!(tree.branches[0].zip_bytes < tree.branches[0].tot_bytes / 10);
    let x = packed.read_range(tree.branch("x").unwrap(), 0, 20_000).unwrap();
    assert_eq!(x.bytes, (0..20_000).flat_map(|i| ((i % 7) as f64).to_le_bytes()).collect::<Vec<u8>>());
}

fn invalid(e: WriteError) -> String {
    match e {
        WriteError::Invalid(m) => m,
        other => panic!("not Invalid: {other}"),
    }
}

#[test]
fn inconsistent_histograms_are_refused() {
    let axis = Axis::Fixed { bins: 2, min: 0.0, max: 2.0 };
    let h = |axis: Axis| Histogram::new(HistogramClass::TH1D, "h", "", axis);
    let add = |h: Histogram| Directory::new().add_histogram(h).map_err(invalid).unwrap_err();
    assert!(add(h(Axis::Fixed { bins: 0, min: 0.0, max: 1.0 })).contains("at least one bin"));
    assert!(add(h(Axis::Fixed { bins: 1, min: 1.0, max: 1.0 })).contains("not finite and increasing"));
    assert!(add(h(Axis::Fixed { bins: 1, min: 0.0, max: f64::INFINITY })).contains("not finite and increasing"));
    assert!(add(h(Axis::Variable(vec![1.0]))).contains("at least two edges"));
    assert!(add(h(Axis::Variable(vec![0.0, 2.0, 2.0]))).contains("edge 1 is 2 and edge 2 is 2"));
    assert!(add(h(Axis::Variable(vec![0.0, f64::NAN]))).contains("not finite"));
    assert!(add(h(axis.clone()).with_values(&[1.0])).contains("3 contents for 2 bins"));
    assert!(add(h(axis.clone()).with_variances(&[1.0, 2.0, 3.0])).contains("5 sums of squared weights for 2 bins"));
    let mut f = h(axis.clone());
    f.class = HistogramClass::TH1F;
    assert!(add(f.clone().with_values(&[1e39, 0.0])).contains("does not fit a TH1F"));
    // non-finite contents are written as given
    Directory::new().add_histogram(f.with_values(&[f64::NAN, f64::NEG_INFINITY])).unwrap();
    let mut slash = h(axis.clone());
    slash.name = "a/b".into();
    assert!(add(slash).contains("cannot contain '/'"));
    let mut empty = h(axis.clone());
    empty.name.clear();
    assert!(add(empty).contains("empty name"));
    let mut long = h(axis.clone());
    long.title = "t".repeat(40_000);
    assert!(add(long).contains("a key holds at most"));
}

#[test]
fn inconsistent_trees_and_directories_are_refused() {
    let add = |t: Tree| Directory::new().add_tree(t).map_err(invalid).unwrap_err();
    assert!(add(Tree::new("t", vec![])).contains("no columns"));
    assert!(add(Tree::new("t", vec![("a".into(), Column::F64(vec![1.0, 2.0])), ("b".into(), Column::I32(vec![1]))])).contains("column \"b\" has 1 values, column \"a\" has 2"));
    assert!(add(Tree::new("t", vec![("a".into(), Column::F64(vec![])), ("a".into(), Column::I32(vec![]))])).contains("two columns are named \"a\""));
    assert!(add(Tree::new("t", vec![("a/b".into(), Column::F64(vec![]))])).contains("cannot contain '/'"));
    assert!(add(Tree::new("t", vec![("".into(), Column::F64(vec![]))])).contains("empty name"));

    let mut dir = Directory::new();
    dir.add_tree(Tree::new("x", vec![("a".into(), Column::F64(vec![]))])).unwrap();
    let h = Histogram::new(HistogramClass::TH1D, "x", "", Axis::Fixed { bins: 1, min: 0.0, max: 1.0 });
    assert!(invalid(dir.add_histogram(h).unwrap_err()).contains("already holds an item of that name"));
    assert!(invalid(dir.add_directory("x", Directory::new()).unwrap_err()).contains("already holds"));
    assert_eq!(dir.len(), 1);

    let mut options = Options::default();
    options.time = Some(0);
    assert!(invalid(dir.to_bytes("f.root", &options).unwrap_err()).contains("1995 to 2058"));
    options.time = None;
    options.compression = Compression::Zlib(10);
    assert!(invalid(dir.to_bytes("f.root", &options).unwrap_err()).contains("zlib level 10"));
}

#[test]
fn objects_past_roots_byte_counts_are_refused() {
    use hep_root::write::MAX_OBJECT_SIZE;
    assert_eq!(MAX_OBJECT_SIZE, 1_073_741_822);
    // 2^27 doubles are 1 GiB, one byte count too many (the zeroed pages are never touched)
    let h = Histogram::new(HistogramClass::TH1D, "h", "", Axis::Fixed { bins: (1 << 27) - 2, min: 0.0, max: 1.0 });
    assert!(invalid(Directory::new().add_histogram(h).unwrap_err()).contains("an object holds at most 1073741822"));
    let t = Tree::new("t", vec![("x".into(), Column::F64(vec![0.0; 1 << 27]))]);
    assert!(invalid(Directory::new().add_tree(t).unwrap_err()).contains("written as one basket, which holds at most 1073741822"));
    // the largest column is accepted
    Directory::new().add_tree(Tree::new("t", vec![("x".into(), Column::U8(vec![0; MAX_OBJECT_SIZE]))])).unwrap();
}

#[test]
fn a_file_on_disk_names_itself_after_its_path() {
    let path = std::env::temp_dir().join(format!("hep-root-write-{}.root", std::process::id()));
    reference_content().write_file(&path, &fixed()).unwrap();
    let file = RootFile::open(LocalFile::open(&path).unwrap()).unwrap();
    assert_eq!(file.keys().len(), 7);
    let name = path.file_name().unwrap().to_str().unwrap();
    assert_eq!(file.read(100 + 26 + 6 + 1, name.len()).unwrap(), name.as_bytes());
    std::fs::remove_file(&path).unwrap();
}

#[test]
fn a_hundred_thousand_one_bin_histograms_in_one_directory() {
    let start = std::time::Instant::now();
    let mut dir = Directory::new();
    for i in 0..100_000 {
        let h = Histogram::new(HistogramClass::TH1F, format!("h{i}"), format!("h{i}"), Axis::Fixed { bins: 1, min: 0.0, max: 1.0 });
        dir.add_histogram(h.with_values(&[i as f64]).with_variances(&[1.0])).unwrap();
    }
    let mut top = Directory::new();
    top.add_directory("bins", dir).unwrap();
    let bytes = top.to_bytes("many.root", &fixed()).unwrap();
    let written = start.elapsed();
    let file = open(bytes);
    let keys = file.directory_keys_at("bins").unwrap();
    assert_eq!(keys.len(), 100_000);
    for (i, key) in keys.iter().enumerate() {
        let h = file.histogram(key).unwrap();
        assert_eq!((h.name.as_str(), h.values()[0], h.sumw2[1]), (format!("h{i}").as_str(), i as f64, 1.0));
    }
    assert_eq!(file.histogram_at("bins/h99999").unwrap().values(), [99_999.0]);
    eprintln!("100000 histograms: built and written in {written:?}, read back by {:?} ({} MB)", start.elapsed(), file.header().end / 1_000_000);
}

#[test]
fn a_basket_above_16_mib_is_compressed_in_several_blocks() {
    // 2,500,000 doubles: 20 MB, two of ROOT's 24-bit compression blocks
    let values: Vec<f64> = (0..2_500_000).map(|i| (i % 1000) as f64).collect();
    let mut top = Directory::new();
    top.add_tree(Tree::new("t", vec![("x".into(), Column::F64(values.clone()))])).unwrap();
    let mut options = fixed();
    options.compression = Compression::Zlib(1);
    let file = open(top.to_bytes("b.root", &options).unwrap());
    let tree = file.tree("t").unwrap();
    let b = &tree.branches[0];
    let raw = file.read(b.basket_seek[0] as u64, b.basket_bytes[0] as usize).unwrap();
    let keylen = u16::from_be_bytes([raw[14], raw[15]]) as usize;
    let first = u32::from_le_bytes([raw[keylen + 3], raw[keylen + 4], raw[keylen + 5], 0]) as usize;
    assert_eq!(&raw[keylen + 9 + first..keylen + 11 + first], b"ZL", "a second block follows the first");
    assert_eq!(b.tot_bytes as usize, keylen + 20_000_000);
    let x = file.read_range(b, 0, 2_500_000).unwrap();
    assert_eq!(x.bytes, values.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>());
}
