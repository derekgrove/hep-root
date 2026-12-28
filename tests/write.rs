//! Files written with `hep_root::write`: compared object by object with what ROOT 6.38.04 writes for the same content
//! (`write_reference.root`, made by `make_write_reference.C`), read back with hep-root's own readers, and refused
//! when what is added is inconsistent.

use std::collections::BTreeMap;

use hep_root::file::Key;
use hep_root::source::MemorySource;
use hep_root::write::{
    Axis, Column, Compression, Directory, Graph, Histogram, HistogramClass, Options, Profile, Tree,
    WriteError,
};
use hep_root::{classify, AnyHistogram, ByteSource, LocalFile, ObjectKind, RootFile};

#[path = "common/content.rs"]
mod content;
use content::{copied_objects, every_type, reference_content};

const REFERENCE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/vectors/write_reference.root"
);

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
        let path = if dir.is_empty() {
            key.name.clone()
        } else {
            format!("{dir}/{}", key.name)
        };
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
        panic!(
            "{what}: byte {k} differs: ROOT wrote {:?} around it, this crate {:?}",
            near(expected),
            near(got)
        );
    }
    assert_eq!(expected.len(), got.len(), "{what}: lengths");
}

/// The statistics of a histogram as ROOT stores them, in the runs that lie together in its record: `fEntries`,
/// `fTsumw`, `fTsumw2`, `fTsumwx`, `fTsumwx2`, then those of `TH2` or `TH3`.
fn stored_sums(h: &AnyHistogram) -> Vec<Vec<f64>> {
    match h {
        AnyHistogram::One(h) => vec![vec![h.entries, h.tsumw, h.tsumw2, h.tsumwx, h.tsumwx2]],
        AnyHistogram::Two(h) => vec![
            vec![h.entries, h.tsumw, h.tsumw2, h.tsumwx, h.tsumwx2],
            vec![h.tsumwy, h.tsumwy2, h.tsumwxy],
        ],
        AnyHistogram::Three(h) => vec![
            vec![h.entries, h.tsumw, h.tsumw2, h.tsumwx, h.tsumwx2],
            vec![
                h.tsumwy, h.tsumwy2, h.tsumwxy, h.tsumwz, h.tsumwz2, h.tsumwxz, h.tsumwyz,
            ],
        ],
    }
}

/// ROOT 6.38.04 wrote the reference on arm64, where its compiler fuses a multiplication into the addition that
/// follows (`stats[1] += err * err` of `TH1::GetStats` rounds once); this crate rounds each operation, as ROOT does on
/// x86-64. Where the sums computed from the bins differ for that reason, each by at most 2 units in the last place,
/// put ours into ROOT's record; returns whether any differed.
fn fused_sums_patched(expected: &mut [u8], got: &[u8], runs: Vec<Vec<f64>>, path: &str) -> bool {
    let mut patched = false;
    for run in runs {
        let bytes: Vec<u8> = run.iter().flat_map(|x| x.to_be_bytes()).collect();
        let at: Vec<usize> = expected
            .windows(bytes.len())
            .enumerate()
            .filter(|(_, w)| *w == bytes)
            .map(|(i, _)| i)
            .collect();
        assert_eq!(
            at.len(),
            1,
            "{path}: the sums {run:?} found once in ROOT's record"
        );
        let ours = &got[at[0]..at[0] + bytes.len()];
        for (k, (theirs, mine)) in run
            .iter()
            .zip(
                ours.chunks(8)
                    .map(|c| f64::from_be_bytes(c.try_into().unwrap())),
            )
            .enumerate()
        {
            let ulps = (theirs.to_bits() as i64 - mine.to_bits() as i64).abs();
            assert!(
                ulps <= 2 && theirs.signum() == mine.signum(),
                "{path}: sum {k} of {run:?}: ROOT {theirs:e}, this crate {mine:e}"
            );
            patched |= ulps > 0;
        }
        expected[at[0]..at[0] + bytes.len()].copy_from_slice(ours);
    }
    patched
}

#[test]
fn every_object_is_byte_for_byte_what_root_writes() {
    let root = RootFile::open(LocalFile::open(REFERENCE).unwrap()).unwrap();
    let mine = open(
        reference_content()
            .to_bytes("write_reference.root", &fixed())
            .unwrap(),
    );
    let (mut theirs, mut ours) = (BTreeMap::new(), BTreeMap::new());
    walk(&root, "", &mut theirs);
    walk(&mine, "", &mut ours);
    let listing = |m: &BTreeMap<String, Key>| {
        m.iter()
            .map(|(p, k)| (p.clone(), k.class_name.clone(), k.title.clone(), k.cycle))
            .collect::<Vec<_>>()
    };
    assert_eq!(listing(&theirs), listing(&ours));
    let (mut compared, mut fused) = (BTreeMap::new(), Vec::new());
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
                assert_eq!(
                    (a.basket_seek.len(), &a.basket_bytes),
                    (b.basket_seek.len(), &b.basket_bytes),
                    "{path}/{}",
                    a.name
                );
                for (&sa, &sb) in a
                    .basket_seek
                    .iter()
                    .zip(&b.basket_seek)
                    .filter(|(s, _)| **s != 0)
                {
                    let at: Vec<usize> = expected
                        .windows(8)
                        .enumerate()
                        .filter(|(_, w)| *w == sa.to_be_bytes())
                        .map(|(i, _)| i)
                        .collect();
                    assert_eq!(
                        at.len(),
                        1,
                        "{path}/{}: basket position {sa} found once in ROOT's record",
                        a.name
                    );
                    expected[at[0]..at[0] + 8].copy_from_slice(&sb.to_be_bytes());
                    let n = a.basket_bytes[0] as usize;
                    let (x, y) = (
                        root.read(sa as u64, n).unwrap(),
                        mine.read(sb as u64, n).unwrap(),
                    );
                    let what = format!("{path}/{} basket", a.name);
                    same(&x[..10], &y[..10], &what);
                    same(&x[14..18], &y[14..18], &what);
                    same(&x[34..], &y[34..], &what);
                    *compared.entry("TBasket".to_string()).or_insert(0) += 1;
                }
            }
        }
        let histogram = matches!(classify(&key.class_name), ObjectKind::Histogram { .. })
            && expected.len() == got.len();
        if histogram
            && fused_sums_patched(
                &mut expected,
                &got,
                stored_sums(&root.any_histogram(key).unwrap()),
                path,
            )
        {
            fused.push(path.as_str());
        }
        same(&expected, &got, &format!("{path} ({})", key.class_name));
        *compared.entry(key.class_name.clone()).or_insert(0) += 1;
    }
    let count = |classes: &[&str]| {
        classes
            .iter()
            .map(|c| compared.get(*c).copied().unwrap_or(0))
            .sum::<usize>()
    };
    // 10 + 11 baskets and 3 trees; 24 histograms: 11 of one dimension, 7 of two, 6 of three; 4 graphs, 3 profiles
    assert_eq!(count(&["TBasket", "TTree"]), 21 + 3);
    assert_eq!(
        (
            count(&["TH1C", "TH1S", "TH1I", "TH1L", "TH1F", "TH1D"]),
            count(&["TH2C", "TH2S", "TH2I", "TH2L", "TH2F", "TH2D"])
        ),
        (11, 7)
    );
    assert_eq!(count(&["TH3C", "TH3S", "TH3I", "TH3L", "TH3F", "TH3D"]), 6);
    assert_eq!(count(&["TGraph", "TGraphErrors", "TGraphAsymmErrors"]), 4);
    assert_eq!(count(&["TProfile", "TProfile2D"]), 3);
    // the square roots of 32767 and 32768 (the TH1S and TH3S counts) and of 0.75 (a cell of th3d_var), squared
    // again and summed: one rounding fewer on arm64. Every other record is byte for byte ROOT's.
    assert_eq!(fused, ["kinds/th1s", "kinds/th3s", "th3d_var"]);
    let x = root
        .read(root.header().seek_info, root.header().nbytes_info as usize)
        .unwrap();
    let y = mine
        .read(mine.header().seek_info, mine.header().nbytes_info as usize)
        .unwrap();
    same(&x[..10], &y[..10], "StreamerInfo key");
    same(&x[14..18], &y[14..18], "StreamerInfo key");
    same(&x[26..], &y[26..], "StreamerInfo");
}

#[test]
fn histograms_read_back_with_hep_root() {
    let file = open(reference_content().to_bytes("x.root", &fixed()).unwrap());
    let h = file.histogram_at("th1f").unwrap();
    assert_eq!(
        (
            h.class_name.as_str(),
            h.title.as_str(),
            h.bins,
            h.x_min,
            h.x_max
        ),
        ("TH1F", "a TH1F", 2, 0.0, 2.0)
    );
    assert_eq!(
        (h.values(), h.variances(), h.edges.len()),
        (&[1.0, 2.5][..], vec![0.25, 0.0625], 0)
    );
    // effective entries, as TH1::ResetStats gives them: 3.5^2 / 0.3125
    assert_eq!(h.entries, 39.2);

    let h = file.histogram_at("th1f_plain").unwrap();
    assert_eq!(
        (h.contents.as_slice(), h.sumw2.len()),
        (&[0.0, 4.0, 0.1f32 as f64, -2.0, 9.0][..], 0)
    );
    assert_eq!(h.errors(), [2.0, (0.1f32 as f64).sqrt(), 2.0f64.sqrt()]);

    let h = file.histogram_at("th1d_var").unwrap();
    assert_eq!(
        (
            h.class_name.as_str(),
            h.bins,
            h.edges.as_slice(),
            h.x_min,
            h.x_max,
            h.entries
        ),
        ("TH1D", 3, &[0.0, 1.0, 3.0, 6.0][..], 0.0, 6.0, 42.0)
    );
    assert!(h.contents[0].is_nan() && h.contents[4] == f64::INFINITY);
    assert_eq!(h.values(), [1.0, 2.0, 3.0]);

    let h = file.histogram_at("shapes_fit_b/A/th1d").unwrap();
    assert_eq!(
        (h.contents.as_slice(), h.sumw2.as_slice()),
        (&[0.5, 3.0, -1.25, 2.0][..], &[0.25, 2.25, 0.5625, 1.0][..])
    );
    assert_eq!(
        file.histogram_at("/shapes_fit_b/A/total").unwrap().values(),
        [1.0, 2.5]
    );
}

#[test]
fn histograms_read_with_hep_root_are_written_back_unchanged() {
    let fixture = RootFile::open(
        LocalFile::open(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/vectors/histograms.root"
        ))
        .unwrap(),
    )
    .unwrap();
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
    top.add_directory("outer", Directory::new())
        .unwrap()
        .add_directory("inner", inner)
        .unwrap();
    for compression in [Compression::None, Compression::Zlib(6)] {
        let mut options = fixed();
        options.compression = compression;
        let copy = open(top.to_bytes("copy.root", &options).unwrap());
        for path in paths {
            assert_eq!(
                copy.histogram_at(path).unwrap(),
                fixture.histogram_at(path).unwrap(),
                "{path}"
            );
        }
    }
}

/// Every histogram, profile and graph of objects.root (each kind of each dimension) copied through the reader and
/// the writer reads back as the reader read the original, every field the reader returns equal (compared as text:
/// NaN is not equal to itself). The drawing attributes, which the conversions do not carry, are ROOT's defaults in
/// objects.root, so they are equal too.
#[test]
fn every_histogram_profile_and_graph_read_is_written_back_unchanged() {
    let fixture = RootFile::open(
        LocalFile::open(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/vectors/objects.root"
        ))
        .unwrap(),
    )
    .unwrap();
    let (paths, copies) = copied_objects();
    let copy = open(copies.to_bytes("copied.root", &fixed()).unwrap());
    let mut kinds = BTreeMap::new();
    for path in &paths {
        let key = fixture.key_at(path).unwrap();
        let (original, copied) = match classify(&key.class_name) {
            ObjectKind::Histogram { .. } => (
                format!("{:?}", fixture.any_histogram_at(path).unwrap()),
                format!("{:?}", copy.any_histogram_at(path).unwrap()),
            ),
            ObjectKind::Profile { dimension: 1 } => (
                format!("{:?}", fixture.profile_at(path).unwrap()),
                format!("{:?}", copy.profile_at(path).unwrap()),
            ),
            ObjectKind::Profile { .. } => (
                format!("{:?}", fixture.profile2d_at(path).unwrap()),
                format!("{:?}", copy.profile2d_at(path).unwrap()),
            ),
            _ => (
                format!("{:?}", fixture.graph_at(path).unwrap()),
                format!("{:?}", copy.graph_at(path).unwrap()),
            ),
        };
        assert_eq!(copied, original, "{path}");
        assert_eq!(
            copy.key_at(path).unwrap().class_name,
            key.class_name,
            "{path}"
        );
        *kinds.entry(key.class_name.clone()).or_insert(0) += 1;
    }
    // the seven 1D histograms (labels on h1/c and h1/d, the three bin error options), 6 + 1 2D (labels on h2/f's
    // y axis), 6 3D (a label on h3/d's z axis), 8 + 1 + 1 profiles, 8 2D profiles, 6 + 1 graphs (one fitted, one with
    // its fHistogram: neither the function nor the histogram is read or written)
    let expected = [
        ("TGraph", 4),
        ("TGraphAsymmErrors", 1),
        ("TGraphErrors", 2),
        ("TH1C", 1),
        ("TH1D", 2),
        ("TH1F", 1),
        ("TH1I", 1),
        ("TH1L", 1),
        ("TH1S", 1),
        ("TH2C", 1),
        ("TH2D", 2),
        ("TH2F", 1),
        ("TH2I", 1),
        ("TH2L", 1),
        ("TH2S", 1),
        ("TH3C", 1),
        ("TH3D", 1),
        ("TH3F", 1),
        ("TH3I", 1),
        ("TH3L", 1),
        ("TH3S", 1),
        ("TProfile", 10),
        ("TProfile2D", 8),
    ];
    assert_eq!(
        kinds,
        expected
            .iter()
            .map(|(c, n)| (c.to_string(), *n))
            .collect::<BTreeMap<_, _>>()
    );
    let labelled = |path: &str| {
        copy.any_histogram_at(path)
            .unwrap()
            .axes()
            .map(|a| a.labels.clone())
    };
    assert_eq!(
        labelled("h1/d")[0],
        [
            (2, "second".to_string()),
            (5, "fifth".into()),
            (4, "fourth".into())
        ]
    );
    assert_eq!(labelled("h2/f")[1], [(2, "middle".to_string())]);
    assert_eq!(labelled("h3/d")[2], [(1, "low".to_string())]);
    // the TH1L count of 2^53 + 1 was rounded to a double when read, and that double is written
    assert_eq!(
        copy.histogram_at("h1/l").unwrap().contents,
        fixture.histogram_at("h1/l").unwrap().contents
    );
}

/// The statistics a histogram was read with describe its bins: new bins drop them, and they are computed again.
#[test]
fn given_statistics_are_stored_and_dropped_with_the_bins_they_described() {
    let fixture = RootFile::open(
        LocalFile::open(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/vectors/objects.root"
        ))
        .unwrap(),
    )
    .unwrap();
    let read = fixture.histogram_at("h1/f").unwrap();
    let h = Histogram::from(&read);
    assert_eq!(h.stats, Some(vec![46.0, 209.0, 116.25, 362.0625]));
    assert_eq!(h.statistics(), (15.0, vec![46.0, 209.0, 116.25, 362.0625]));
    // the same bins without the given sums: TH1::ResetStats' sums, which are not those of the fills
    let mut reset = h.clone();
    reset.stats = None;
    assert_ne!(reset.statistics().1, h.statistics().1);
    let doubled: Vec<f64> = read.values().iter().map(|v| 2.0 * v).collect();
    let scaled = h.clone().with_values(&doubled);
    assert_eq!((&scaled.stats, scaled.entries), (&None, Some(15.0)));
    assert_eq!(scaled.statistics().1[0], doubled.iter().sum::<f64>());
    assert_eq!(h.clone().with_variances(&[1.0; 4]).stats, None);
    // given sums and no fEntries: the effective entries of those sums
    let mut given = Histogram::new(
        HistogramClass::TH1D,
        "g",
        "",
        Axis::Fixed {
            bins: 1,
            min: 0.0,
            max: 1.0,
        },
    );
    given.sumw2 = vec![0.0, 4.0, 0.0];
    given.stats = Some(vec![6.0, 4.0, 3.0, 1.5]);
    assert_eq!(given.statistics(), (9.0, vec![6.0, 4.0, 3.0, 1.5]));
    let file = open({
        let mut top = Directory::new();
        top.add_histogram(given).unwrap();
        top.to_bytes("g.root", &fixed()).unwrap()
    });
    let g = file.histogram_at("g").unwrap();
    assert_eq!(
        (g.entries, g.tsumw, g.tsumw2, g.tsumwx, g.tsumwx2),
        (9.0, 6.0, 4.0, 3.0, 1.5)
    );
}

#[test]
fn every_column_type_reads_back() {
    for compression in [Compression::None, Compression::Zlib(1)] {
        let mut options = fixed();
        options.compression = compression;
        let mut top = Directory::new();
        top.add_tree(Tree::new("types", every_type())).unwrap();
        let many: Vec<f64> = (0..100_000).map(|i| i as f64 * 0.25).collect();
        top.add_directory("deep", Directory::new())
            .unwrap()
            .add_tree(Tree::new(
                "many",
                vec![("x".into(), Column::F64(many.clone()))],
            ))
            .unwrap();
        let file = open(top.to_bytes("t.root", &options).unwrap());
        let tree = file.tree("types").unwrap();
        assert_eq!(
            (tree.entries, tree.title.as_str(), tree.branches.len()),
            (3, "types", 11)
        );
        let le = |name: &str| {
            file.read_range(tree.branch(name).unwrap(), 0, 3)
                .unwrap()
                .bytes
        };
        assert_eq!(le("o"), [1, 0, 1]);
        assert_eq!(le("i8"), [128, 0, 127]);
        assert_eq!(le("u8"), [0, 200, 255]);
        assert_eq!(
            le("i16"),
            [-32768i16, 1, 32767]
                .iter()
                .flat_map(|x| x.to_le_bytes())
                .collect::<Vec<u8>>()
        );
        assert_eq!(
            le("u16"),
            [0u16, 1, 65535]
                .iter()
                .flat_map(|x| x.to_le_bytes())
                .collect::<Vec<u8>>()
        );
        assert_eq!(
            le("i32"),
            [i32::MIN, 0, i32::MAX]
                .iter()
                .flat_map(|x| x.to_le_bytes())
                .collect::<Vec<u8>>()
        );
        assert_eq!(
            le("u32"),
            [0, 1, u32::MAX]
                .iter()
                .flat_map(|x| x.to_le_bytes())
                .collect::<Vec<u8>>()
        );
        assert_eq!(
            le("i64"),
            [i64::MIN, 0, i64::MAX]
                .iter()
                .flat_map(|x| x.to_le_bytes())
                .collect::<Vec<u8>>()
        );
        assert_eq!(
            le("u64"),
            [0, 1, u64::MAX]
                .iter()
                .flat_map(|x| x.to_le_bytes())
                .collect::<Vec<u8>>()
        );
        assert_eq!(
            le("f32"),
            [-1.5f32, 0.0, 3.25e38]
                .iter()
                .flat_map(|x| x.to_le_bytes())
                .collect::<Vec<u8>>()
        );
        assert_eq!(
            le("f64"),
            [-1e300f64, 0.5, 1e-300]
                .iter()
                .flat_map(|x| x.to_le_bytes())
                .collect::<Vec<u8>>()
        );
        for (name, kind) in [
            ("o", "bool"),
            ("u8", "uint8"),
            ("u16", "uint16"),
            ("u32", "uint32"),
            ("u64", "uint64"),
            ("f64", "double"),
        ] {
            assert_eq!(
                file.read_range(tree.branch(name).unwrap(), 0, 3)
                    .unwrap()
                    .kind
                    .name(),
                kind,
                "{name}"
            );
        }
        let deep = file.tree_at("deep/many").unwrap();
        assert_eq!(deep.entries, 100_000);
        let x = file
            .read_range(deep.branch("x").unwrap(), 0, 100_000)
            .unwrap();
        assert_eq!(
            x.bytes,
            many.iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<u8>>()
        );
        let part = file
            .read_range(deep.branch("x").unwrap(), 99_998, 100_000)
            .unwrap();
        assert_eq!(
            part.bytes,
            [many[99_998], many[99_999]]
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<u8>>()
        );
    }
}

#[test]
fn an_empty_tree_has_no_baskets() {
    let mut top = Directory::new();
    top.add_tree(Tree::new(
        "empty",
        vec![
            ("x".into(), Column::F64(vec![])),
            ("n".into(), Column::I32(vec![])),
        ],
    ))
    .unwrap();
    let file = open(top.to_bytes("e.root", &fixed()).unwrap());
    let tree = file.tree("empty").unwrap();
    assert_eq!(
        (
            tree.entries,
            tree.branches[0].write_basket,
            tree.branches[0].basket_seek.iter().all(|&s| s == 0)
        ),
        (0, 0, true)
    );
    assert!(file
        .read_range(tree.branch("x").unwrap(), 0, 0)
        .unwrap()
        .bytes
        .is_empty());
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
    // the header's UUID and one per directory record (the top one and six subdirectories)
    let differing = a.iter().zip(&b).filter(|(x, y)| x != y).count();
    assert_eq!(differing, 16 * 8);
    assert_eq!(open(b).header().uuid, [0x11; 16]);
    // two files written without a fixed UUID get different ones
    let (x, y) = (
        content.to_bytes("d.root", &Options::default()).unwrap(),
        content.to_bytes("d.root", &Options::default()).unwrap(),
    );
    assert_ne!(open(x).header().uuid, open(y).header().uuid);
}

#[test]
fn compression_keeps_every_object_and_shrinks_the_file() {
    let mut content = reference_content();
    content
        .add_tree(Tree::new(
            "big",
            vec![(
                "x".into(),
                Column::F64((0..20_000).map(|i| (i % 7) as f64).collect()),
            )],
        ))
        .unwrap();
    let plain = open(content.to_bytes("c.root", &fixed()).unwrap());
    let mut options = fixed();
    options.compression = Compression::Zlib(9);
    let bytes = content.to_bytes("c.root", &options).unwrap();
    assert!(
        bytes.len() < plain.header().end as usize / 3,
        "{} compressed, {} not",
        bytes.len(),
        plain.header().end
    );
    let packed = open(bytes);
    assert_eq!(packed.header().compress, 109);
    let (mut a, mut b) = (BTreeMap::new(), BTreeMap::new());
    walk(&plain, "", &mut a);
    walk(&packed, "", &mut b);
    assert_eq!(a.keys().collect::<Vec<_>>(), b.keys().collect::<Vec<_>>());
    let (mut squeezed, mut kept) = (0, Vec::new());
    for (path, key) in &a {
        if key.class_name == "TDirectory" || key.class_name == "TTree" {
            continue;
        }
        assert_eq!(
            plain.read_object(key).unwrap().0,
            packed.read_object(&b[path]).unwrap().0,
            "{path}"
        );
        if b[path].compressed() {
            squeezed += 1;
        } else {
            kept.push(path.as_str());
        }
    }
    // every histogram and profile is above 256 bytes and compresses; of the graphs, only gae's record is that large
    assert_eq!(
        (squeezed, kept),
        (24 + 3 + 1, vec!["graphs/g", "graphs/ge", "graphs/none"])
    );
    let tree = packed.tree("big").unwrap();
    assert!(tree.branches[0].zip_bytes < tree.branches[0].tot_bytes / 10);
    let x = packed
        .read_range(tree.branch("x").unwrap(), 0, 20_000)
        .unwrap();
    assert_eq!(
        x.bytes,
        (0..20_000)
            .flat_map(|i| ((i % 7) as f64).to_le_bytes())
            .collect::<Vec<u8>>()
    );
}

fn invalid(e: WriteError) -> String {
    match e {
        WriteError::Invalid(m) => m,
        other => panic!("not Invalid: {other}"),
    }
}

#[test]
fn inconsistent_histograms_are_refused() {
    let axis = Axis::Fixed {
        bins: 2,
        min: 0.0,
        max: 2.0,
    };
    let h = |axis: Axis| Histogram::new(HistogramClass::TH1D, "h", "", axis);
    let add = |h: Histogram| {
        Directory::new()
            .add_histogram(h)
            .map_err(invalid)
            .unwrap_err()
    };
    assert!(add(h(Axis::Fixed {
        bins: 0,
        min: 0.0,
        max: 1.0
    }))
    .contains("at least one bin"));
    assert!(add(h(Axis::Fixed {
        bins: 1,
        min: 1.0,
        max: 1.0
    }))
    .contains("not finite and increasing"));
    assert!(add(h(Axis::Fixed {
        bins: 1,
        min: 0.0,
        max: f64::INFINITY
    }))
    .contains("not finite and increasing"));
    assert!(add(h(Axis::Variable(vec![1.0]))).contains("at least two edges"));
    assert!(add(h(Axis::Variable(vec![0.0, 2.0, 2.0]))).contains("edge 1 is 2 and edge 2 is 2"));
    assert!(add(h(Axis::Variable(vec![0.0, f64::NAN]))).contains("not finite"));
    assert!(add(h(axis.clone()).with_values(&[1.0])).contains("3 contents for 2 bins"));
    assert!(add(h(axis.clone()).with_variances(&[1.0, 2.0, 3.0]))
        .contains("5 sums of squared weights for 2 bins"));
    let mut f = h(axis.clone());
    f.class = HistogramClass::TH1F;
    assert!(add(f.clone().with_values(&[1e39, 0.0])).contains("does not fit a TH1F"));
    // non-finite contents are written as given
    Directory::new()
        .add_histogram(f.with_values(&[f64::NAN, f64::NEG_INFINITY]))
        .unwrap();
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
fn inconsistent_histograms_of_more_dimensions_labels_and_kinds_are_refused() {
    let two = || Axis::Fixed {
        bins: 2,
        min: 0.0,
        max: 2.0,
    };
    let add = |h: Histogram| {
        Directory::new()
            .add_histogram(h)
            .map_err(invalid)
            .unwrap_err()
    };
    assert!(add(Histogram::new(HistogramClass::TH2F, "h", "", two()))
        .contains("a TH2F takes 2 axes, not 1"));
    let h2 = || {
        Histogram::new_2d(
            HistogramClass::TH2D,
            "h",
            "",
            two(),
            Axis::Fixed {
                bins: 3,
                min: 0.0,
                max: 3.0,
            },
        )
    };
    assert!(add(h2().with_values(&[1.0; 5]))
        .contains("5 contents for 2 x 3 bins; contents hold 20 cells"));
    assert!(add(h2().with_variances(&[1.0; 7]))
        .contains("7 sums of squared weights for 2 x 3 bins; there are none or 20"));
    let mut h = h2();
    h.labels[1] = vec![(4, "four".into())];
    assert!(add(h).contains("a label for bin 4 of the y axis, whose bins are 1 to 3"));
    let mut h = h2();
    h.labels[0] = vec![(0, "underflow".into())];
    assert!(add(h).contains("a label for bin 0 of the x axis, whose bins are 1 to 2"));
    let mut h = h2();
    h.labels[0] = vec![(1, "a".into()), (2, "b".into()), (1, "c".into())];
    assert!(add(h).contains("two labels for bin 1 of the x axis"));
    let mut h = h2();
    h.labels[2] = vec![(1, "z".into())];
    assert!(add(h).contains("labels on the z axis, which a TH2D does not bin"));
    let mut h = h2();
    h.stats = Some(vec![1.0, 1.0, 0.5, 0.25]);
    assert!(add(h).contains("4 statistics given; a TH2D stores 7"));
    let big = || Axis::Fixed {
        bins: 2000,
        min: 0.0,
        max: 1.0,
    };
    assert!(add(Histogram::new_3d(
        HistogramClass::TH3C,
        "h",
        "",
        big(),
        big(),
        big()
    ))
    .contains("2000 x 2000 x 2000 bins make more cells than a TH1 holds"));
    let kind = |class: HistogramClass, v: f64| {
        add(Histogram::new(class, "h", "", two()).with_values(&[v, 0.0]))
    };
    assert!(kind(HistogramClass::TH1C, 128.0)
        .contains("content 128 of cell 1 is not an integer from -128 to 127, which a TH1C holds"));
    assert!(kind(HistogramClass::TH1S, 0.5).contains("is not an integer from -32768 to 32767"));
    assert!(
        kind(HistogramClass::TH1I, f64::NAN).contains("content NaN of cell 1 is not an integer")
    );
    assert!(kind(HistogramClass::TH1L, 9223372036854775808.0).contains("content 9223372036854776000 of cell 1 is not an integer from -9223372036854775808 to 9223372036854775807"));
    assert!(kind(HistogramClass::TH2F, 0.0).contains("a TH2F takes 2 axes"));
    let mut f = h2();
    f.class = HistogramClass::TH2F;
    assert!(add(f.with_values(&[0.0, 0.0, 0.0, 0.0, 1e39, 0.0]))
        .contains("of cell 13 does not fit a TH2F (32-bit floats)"));
    // the extremes are accepted (for a TH1L the largest double below 2^63)
    for (class, lo, hi) in [
        (HistogramClass::TH3C, -128.0, 127.0),
        (
            HistogramClass::TH1L,
            -9223372036854775808.0,
            9223372036854774784.0,
        ),
    ] {
        let mut h = Histogram::new(class, "h", "", two()).with_values(&[lo, hi]);
        let dimension = class.dimension();
        if dimension > 1 {
            h.axes = vec![two(); dimension];
            h.contents = vec![lo; 64];
        }
        Directory::new().add_histogram(h).unwrap();
    }
}

/// The statistics of a histogram whose cells are not there are zeros, without an allocation for them: a histogram
/// too large for a TH1 is made without contents, and one with contents of another length is not summed over what is
/// missing. A hundred thousand labels are checked in the time it takes to look at each once.
#[test]
fn statistics_of_histograms_not_yet_checked_and_many_labels() {
    let huge = Axis::Fixed {
        bins: 1 << 40,
        min: 0.0,
        max: 1.0,
    };
    let h = Histogram::new(HistogramClass::TH1D, "huge", "", huge.clone());
    assert!(h.contents.is_empty());
    assert_eq!(h.statistics(), (0.0, vec![0.0; 4]));
    assert!(
        invalid(Directory::new().add_histogram(h).unwrap_err()).contains("bins do not fit a TH1")
    );
    let h = Histogram::new_3d(
        HistogramClass::TH3F,
        "huge3",
        "",
        huge.clone(),
        huge.clone(),
        huge.clone(),
    );
    assert_eq!(h.statistics(), (0.0, vec![0.0; 11]));
    let p = Profile::new_2d("hugep", "", huge.clone(), huge);
    assert_eq!(p.statistics(), (0.0, vec![0.0; 9]));
    let mut short = Histogram::new(
        HistogramClass::TH1D,
        "short",
        "",
        Axis::Fixed {
            bins: 4,
            min: 0.0,
            max: 4.0,
        },
    );
    short.contents = vec![1.0, 2.0];
    assert_eq!(short.statistics(), (0.0, vec![0.0; 4]));
    let mut uneven = Histogram::new(
        HistogramClass::TH1D,
        "uneven",
        "",
        Axis::Fixed {
            bins: 2,
            min: 0.0,
            max: 2.0,
        },
    )
    .with_values(&[1.0, 2.0]);
    uneven.sumw2 = vec![1.0];
    assert_eq!(uneven.statistics(), (0.0, vec![0.0; 4]));

    let bins = 100_000;
    let mut h = Histogram::new(
        HistogramClass::TH1I,
        "labelled",
        "",
        Axis::Fixed {
            bins,
            min: 0.0,
            max: bins as f64,
        },
    );
    h.labels[0] = (1..=bins).map(|b| (b, format!("bin {b}"))).collect();
    let mut twice = h.clone();
    twice.labels[0][bins - 1].0 = 1;
    let mut d = Directory::new();
    d.add_histogram(h).unwrap();
    assert!(
        invalid(d.add_histogram(twice).unwrap_err()).contains("two labels for bin 1 of the x axis")
    );
    let file = open(d.to_bytes("labelled.root", &fixed()).unwrap());
    let back = file.histogram_at("labelled").unwrap();
    assert_eq!(back.x_axis.labels.len(), bins);
    assert_eq!(back.x_axis.labels[bins - 1], (bins, format!("bin {bins}")));
}

#[test]
fn inconsistent_graphs_and_profiles_are_refused() {
    let add = |g: Graph| Directory::new().add_graph(g).map_err(invalid).unwrap_err();
    assert!(
        add(Graph::new("g", "", vec![1.0, 2.0], vec![1.0])).contains("2 x values and 1 y values")
    );
    assert!(add(Graph::new("", "", vec![], vec![])).contains("graph with an empty name"));
    let mut g = Graph::new("g", "", vec![1.0], vec![1.0]);
    g.ey_low = vec![0.5];
    assert!(add(g).contains("1 values in ey_low; a TGraph with 1 points has 0"));
    assert!(add(Graph::with_errors(
        "g",
        "",
        vec![1.0, 2.0],
        vec![1.0, 2.0],
        vec![0.5],
        vec![0.5, 0.5]
    ))
    .contains("1 values in ex_low; a TGraphErrors with 2 points has 2"));
    let mut g = Graph::with_errors("g", "", vec![1.0], vec![1.0], vec![0.5], vec![0.5]);
    g.ex_high = vec![0.25];
    assert!(add(g).contains("ex_low and ex_high (or ey_low and ey_high) differ"));
    let g = Graph::with_asymmetric_errors(
        "g",
        "",
        vec![1.0],
        vec![1.0],
        vec![0.5],
        vec![0.25],
        vec![],
        vec![1.0],
    );
    assert!(add(g).contains("0 values in ey_low; a TGraphAsymmErrors with 1 points has 1"));
    let mut dir = Directory::new();
    dir.add_graph(Graph::new("x", "", vec![f64::NAN], vec![f64::INFINITY]))
        .unwrap();
    assert!(invalid(
        dir.add_graph(Graph::new("x", "", vec![], vec![]))
            .unwrap_err()
    )
    .contains("already holds"));

    let add = |p: Profile| {
        Directory::new()
            .add_profile(p)
            .map_err(invalid)
            .unwrap_err()
    };
    let p = || {
        Profile::new(
            "p",
            "",
            Axis::Fixed {
                bins: 2,
                min: 0.0,
                max: 2.0,
            },
        )
    };
    let mut wrong = p();
    wrong.histogram.class = HistogramClass::TH1F;
    assert!(add(wrong).contains("the base of a profile is a TH1D, TH2D, or TH3D, not a TH1F"));
    let mut wrong = p();
    wrong.histogram.sumw2.clear();
    assert!(add(wrong).contains("0 sums of weight times y squared (the base's sumw2) for 4 cells"));
    let mut wrong = p();
    wrong.bin_entries.pop();
    assert!(add(wrong).contains("3 bin entries for 4 cells"));
    let mut wrong = p();
    wrong.bin_sumw2 = vec![1.0];
    assert!(add(wrong).contains("1 sums of squared weights for 4 cells"));
    let mut wrong = p();
    wrong.histogram.stats = Some(vec![0.0; 4]);
    assert!(add(wrong).contains("4 statistics given; a TProfile stores 6"));
}

/// The sums ROOT would compute from the bins, by hand: TH2::GetStats takes the content itself for the squared error
/// without fSumw2 (so a negative cell lowers fTsumw2), TH3::GetStats the square of TH1::GetBinError, and a fully
/// labelled axis counts its centres as 0.
#[test]
fn statistics_of_two_and_three_dimensions_are_those_root_computes() {
    let two = || Axis::Fixed {
        bins: 2,
        min: 0.0,
        max: 2.0,
    };
    let mut h = Histogram::new_2d(HistogramClass::TH2D, "h", "", two(), two())
        .with_values(&[1.0, 2.0, 3.0, -4.0]);
    // centres 0.5 and 1.5: x weights 1 + 3, 2 - 4; y weights 1 + 2, 3 - 4
    let expected = vec![
        2.0,
        2.0,
        0.5 * 4.0 + 1.5 * -2.0,
        0.25 * 4.0 + 2.25 * -2.0,
        0.5 * 3.0 - 1.5,
        0.25 * 3.0 - 2.25,
        0.25 + 1.5 + 2.25 - 9.0,
    ];
    assert_eq!(h.statistics(), (2.0, expected.clone()));
    h.labels[1] = vec![(1, "low".into()), (2, "high".into())];
    assert_eq!(h.statistics().1, [&expected[..4], &[0.0; 3]].concat());
    let mut top = Directory::new();
    top.add_histogram(h).unwrap();
    let mut h3 = Histogram::new_3d(
        HistogramClass::TH3F,
        "h3",
        "",
        two(),
        two(),
        Axis::Variable(vec![0.0, 4.0]),
    );
    h3 = h3
        .with_values(&[1.0, 0.0, 0.0, 4.0])
        .with_variances(&[1.0, 0.0, 0.0, 4.0]);
    // (0.5, 0.5, 2) weight 1, (1.5, 1.5, 2) weight 4; effective entries 25 / 5
    let s = vec![5.0, 5.0, 6.5, 9.25, 6.5, 9.25, 9.25, 10.0, 20.0, 13.0, 13.0];
    assert_eq!(h3.statistics(), (5.0, s.clone()));
    // the error is the root of fSumw2, squared again: sqrt(2)^2 is not 2
    assert_eq!(
        h3.clone()
            .with_variances(&[2.0, 0.0, 0.0, 0.0])
            .statistics()
            .1[1],
        2.0f64.sqrt() * 2.0f64.sqrt()
    );
    top.add_histogram(h3).unwrap();
    let file = open(top.to_bytes("s.root", &fixed()).unwrap());
    let h = file.histogram2d_at("h").unwrap();
    assert_eq!(
        [h.tsumw, h.tsumw2, h.tsumwx, h.tsumwx2, h.tsumwy, h.tsumwy2, h.tsumwxy],
        [&expected[..4], &[0.0; 3]].concat()[..]
    );
    assert_eq!((h.y_axis.label(2), h.entries), (Some("high"), 2.0));
    let h = file.histogram3d_at("h3").unwrap();
    assert_eq!(
        [
            h.tsumw, h.tsumw2, h.tsumwx, h.tsumwx2, h.tsumwy, h.tsumwy2, h.tsumwxy, h.tsumwz,
            h.tsumwz2, h.tsumwxz, h.tsumwyz
        ],
        s[..]
    );
    assert_eq!(
        (
            h.cell(1, 1, 1),
            h.contents[h.cell(2, 2, 1).unwrap()],
            h.sumw2[h.cell(2, 2, 1).unwrap()]
        ),
        (Some(21), 4.0, 4.0)
    );

    // a profile: the sums of its bin entries, weighted by the centres, and of its contents and sums of y squared
    let mut p = Profile::new("p", "", two());
    (p.histogram.contents, p.histogram.sumw2, p.bin_entries) = (
        vec![9.0, 2.0, 6.0, 0.0],
        vec![81.0, 4.0, 18.0, 0.0],
        vec![1.0, 1.0, 2.0, 0.0],
    );
    assert_eq!(
        p.statistics(),
        (3.0, vec![3.0, 3.0, 0.5 + 3.0, 0.25 + 4.5, 8.0, 22.0])
    );
}

#[test]
fn inconsistent_trees_and_directories_are_refused() {
    let add = |t: Tree| Directory::new().add_tree(t).map_err(invalid).unwrap_err();
    assert!(add(Tree::new("t", vec![])).contains("no columns"));
    assert!(add(Tree::new(
        "t",
        vec![
            ("a".into(), Column::F64(vec![1.0, 2.0])),
            ("b".into(), Column::I32(vec![1]))
        ]
    ))
    .contains("column \"b\" has 1 values, column \"a\" has 2"));
    assert!(add(Tree::new(
        "t",
        vec![
            ("a".into(), Column::F64(vec![])),
            ("a".into(), Column::I32(vec![]))
        ]
    ))
    .contains("two columns are named \"a\""));
    assert!(
        add(Tree::new("t", vec![("a/b".into(), Column::F64(vec![]))]))
            .contains("cannot contain '/'")
    );
    assert!(add(Tree::new("t", vec![("".into(), Column::F64(vec![]))])).contains("empty name"));

    let mut dir = Directory::new();
    dir.add_tree(Tree::new("x", vec![("a".into(), Column::F64(vec![]))]))
        .unwrap();
    let h = Histogram::new(
        HistogramClass::TH1D,
        "x",
        "",
        Axis::Fixed {
            bins: 1,
            min: 0.0,
            max: 1.0,
        },
    );
    assert!(
        invalid(dir.add_histogram(h).unwrap_err()).contains("already holds an item of that name")
    );
    assert!(
        invalid(dir.add_directory("x", Directory::new()).unwrap_err()).contains("already holds")
    );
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
    let h = Histogram::new(
        HistogramClass::TH1D,
        "h",
        "",
        Axis::Fixed {
            bins: (1 << 27) - 2,
            min: 0.0,
            max: 1.0,
        },
    );
    assert!(invalid(Directory::new().add_histogram(h).unwrap_err())
        .contains("an object holds at most 1073741822"));
    let t = Tree::new("t", vec![("x".into(), Column::F64(vec![0.0; 1 << 27]))]);
    assert!(invalid(Directory::new().add_tree(t).unwrap_err())
        .contains("written as one basket, which holds at most 1073741822"));
    // the largest column is accepted
    Directory::new()
        .add_tree(Tree::new(
            "t",
            vec![("x".into(), Column::U8(vec![0; MAX_OBJECT_SIZE]))],
        ))
        .unwrap();
}

#[test]
fn a_file_on_disk_names_itself_after_its_path() {
    let path = std::env::temp_dir().join(format!("hep-root-write-{}.root", std::process::id()));
    reference_content().write_file(&path, &fixed()).unwrap();
    let file = RootFile::open(LocalFile::open(&path).unwrap()).unwrap();
    assert_eq!(file.keys().len(), 15);
    let name = path.file_name().unwrap().to_str().unwrap();
    assert_eq!(
        file.read(100 + 26 + 6 + 1, name.len()).unwrap(),
        name.as_bytes()
    );
    std::fs::remove_file(&path).unwrap();
}

#[test]
fn a_hundred_thousand_one_bin_histograms_in_one_directory() {
    let start = std::time::Instant::now();
    let mut dir = Directory::new();
    for i in 0..100_000 {
        let h = Histogram::new(
            HistogramClass::TH1F,
            format!("h{i}"),
            format!("h{i}"),
            Axis::Fixed {
                bins: 1,
                min: 0.0,
                max: 1.0,
            },
        );
        dir.add_histogram(h.with_values(&[i as f64]).with_variances(&[1.0]))
            .unwrap();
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
        assert_eq!(
            (h.name.as_str(), h.values()[0], h.sumw2[1]),
            (format!("h{i}").as_str(), i as f64, 1.0)
        );
    }
    assert_eq!(
        file.histogram_at("bins/h99999").unwrap().values(),
        [99_999.0]
    );
    eprintln!(
        "100000 histograms: built and written in {written:?}, read back by {:?} ({} MB)",
        start.elapsed(),
        file.header().end / 1_000_000
    );
}

#[test]
fn a_basket_above_16_mib_is_compressed_in_several_blocks() {
    // 2,500,000 doubles: 20 MB, two of ROOT's 24-bit compression blocks (explicit basket_size > 20 MB)
    let values: Vec<f64> = (0..2_500_000).map(|i| (i % 1000) as f64).collect();
    let mut top = Directory::new();
    top.add_tree(Tree::new(
        "t",
        vec![("x".into(), Column::F64(values.clone()))],
    ))
    .unwrap();
    let mut options = fixed();
    options.compression = Compression::Zlib(1);
    options.basket_size = 25_000_000;
    let file = open(top.to_bytes("b.root", &options).unwrap());
    let tree = file.tree("t").unwrap();
    let b = &tree.branches[0];
    assert_eq!(b.write_basket, 1);
    let raw = file
        .read(b.basket_seek[0] as u64, b.basket_bytes[0] as usize)
        .unwrap();
    let keylen = u16::from_be_bytes([raw[14], raw[15]]) as usize;
    let first = u32::from_le_bytes([raw[keylen + 3], raw[keylen + 4], raw[keylen + 5], 0]) as usize;
    assert_eq!(
        &raw[keylen + 9 + first..keylen + 11 + first],
        b"ZL",
        "a second block follows the first"
    );
    assert_eq!(b.tot_bytes as usize, keylen + 20_000_000);
    let x = file.read_range(b, 0, 2_500_000).unwrap();
    assert_eq!(
        x.bytes,
        values
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<u8>>()
    );
}

#[test]
fn directory_write_file_splits_large_scalar_tree_respecting_basket_size() {
    // 20,000 doubles = 160,000 bytes > DEFAULT_BASKET_SIZE (32,000) -> must split into 5 baskets!
    let values: Vec<f64> = (0..20_000).map(|i| i as f64 * 0.5).collect();
    let mut top = Directory::new();
    top.add_tree(Tree::new(
        "big",
        vec![("x".into(), Column::F64(values.clone()))],
    ))
    .unwrap();

    let dir = std::env::temp_dir().join(format!("hep-root-w6-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    for (tag, basket_size, expected_baskets) in [
        ("default_32k", hep_root::write::DEFAULT_BASKET_SIZE, 5),
        ("zero_means_32k", 0, 5),
        ("custom_8k", 8_000, 20),
    ] {
        let path = dir.join(format!("{tag}.root"));
        let mut opts = fixed();
        opts.basket_size = basket_size;
        top.write_file(&path, &opts).unwrap();
        let file = RootFile::open(LocalFile::open(&path).unwrap()).unwrap();
        let tree = file.tree("big").unwrap();
        let br = &tree.branches[0];
        assert_eq!(
            br.write_basket, expected_baskets,
            "{tag}: expected {expected_baskets} baskets"
        );
        let back = file.read_range(br, 0, 20_000).unwrap();
        assert_eq!(
            back.bytes,
            values
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<u8>>()
        );
    }

    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn directory_write_file_leaves_existing_target_untouched_on_failure() {
    let dir = std::env::temp_dir().join(format!("hep-root-c1-dir-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("existing.root");

    let mut original = Directory::new();
    original
        .add_histogram(
            Histogram::new(
                HistogramClass::TH1D,
                "h",
                "orig",
                Axis::Fixed {
                    bins: 2,
                    min: 0.0,
                    max: 2.0,
                },
            )
            .with_values(&[1.0, 2.0]),
        )
        .unwrap();
    original.write_file(&path, &fixed()).unwrap();
    let original_bytes = std::fs::read(&path).unwrap();

    // Failing write_file (bad compression, bad time, threshold > MAX_FILE_SIZE) must not touch `existing.root` or leave temp files.
    let mut bad_comp = fixed();
    bad_comp.compression = Compression::Zlib(10);
    let mut bad_time = fixed();
    bad_time.time = Some(0);
    let mut bad_thresh = fixed();
    bad_thresh.large_file_threshold = hep_root::write::MAX_FILE_SIZE + 1;
    for bad_opts in [bad_comp, bad_time, bad_thresh] {
        let err = original.write_file(&path, &bad_opts).unwrap_err();
        assert!(matches!(err, WriteError::Invalid(_)));
        assert_eq!(std::fs::read(&path).unwrap(), original_bytes);
        let names: Vec<_> = std::fs::read_dir(&dir)
            .unwrap()
            .map(|e| e.unwrap().file_name())
            .collect();
        assert_eq!(names.len(), 1, "stray temp file left: {names:?}");
    }

    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn directory_auto_flush_and_parallel_compression_are_aligned_and_deterministic() {
    let n = 3_500usize;
    let xs: Vec<f64> = (0..n).map(|i| i as f64 * 0.25).collect();
    let ys: Vec<i32> = (0..n).map(|i| (i as i32) * 3 - 500).collect();
    let zs: Vec<f32> = (0..n).map(|i| (i % 19) as f32 * 0.5).collect();
    let mut top = Directory::new();
    top.add_tree(Tree::new(
        "aligned",
        vec![
            ("x".into(), Column::F64(xs.clone())),
            ("y".into(), Column::I32(ys.clone())),
            ("z".into(), Column::F32(zs.clone())),
        ],
    ))
    .unwrap();

    // Negative auto_flush is refused.
    assert!(matches!(
        top.to_bytes("bad.root", &fixed().with_auto_flush(-10)),
        Err(WriteError::Invalid(_))
    ));

    // Positive auto_flush = 1000 produces aligned clusters and byte-identical output for threads = 1 vs 4.
    let mut opts1 = fixed().with_auto_flush(1000).with_compression_threads(1);
    opts1.compression = Compression::Zlib(1);
    let mut opts4 = fixed().with_auto_flush(1000).with_compression_threads(4);
    opts4.compression = Compression::Zlib(1);

    let b1 = top.to_bytes("aligned.root", &opts1).unwrap();
    let b4 = top.to_bytes("aligned.root", &opts4).unwrap();
    assert_eq!(
        b1, b4,
        "compression_threads = 1 vs 4 must be byte-identical"
    );

    let file = open(b4);
    let tree = file.tree("aligned").unwrap();
    assert_eq!(tree.entries, n as i64);
    assert_eq!(tree.auto_flush, 1000);
    let ranges: Vec<_> = tree.cluster_ranges(1).collect();
    assert_eq!(ranges, vec![0..1000, 1000..2000, 2000..3000, 3000..3500]);
    for br in &tree.branches {
        assert_eq!(br.write_basket, 4, "branch {}", br.name);
        assert_eq!(
            &br.basket_entry[..=4],
            &[0, 1000, 2000, 3000, 3500],
            "branch {}",
            br.name
        );
    }
    let got_x = file
        .read_range(tree.branch("x").unwrap(), 0, n as i64)
        .unwrap();
    assert_eq!(
        got_x.bytes,
        xs.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()
    );
}
