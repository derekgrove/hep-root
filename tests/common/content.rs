//! The content `make_write_reference.C` fills, built with `hep_root::write`: shared by `tests/write.rs`, which compares
//! it with ROOT's file, and `examples/write_vectors.rs`, which writes it for `tests/vectors/check_written.py`. Also
//! the histograms of `objects.root` copied through the reader and the writer, for the same two.

use std::collections::BTreeMap;

use hep_root::write::{Axis, Column, Directory, Histogram, HistogramClass, Tree};
use hep_root::{classify, Error, LocalFile, ObjectKind, RootFile};

/// What `make_write_reference.C` fills, with this crate's API.
pub fn reference_content() -> Directory {
    let mut top = Directory::new();
    let rows = [(1.5, 0.0, 0, 0.025f32), (2.5, 0.0, 0, 0.16), (3.5, 0.0, 0, -1.0)];
    let n = rows.len();
    top.add_tree(Tree::new(
        "limit",
        vec![
            ("limit".into(), Column::F64(rows.iter().map(|r| r.0).collect())),
            ("limitErr".into(), Column::F64(rows.iter().map(|r| r.1).collect())),
            ("mh".into(), Column::F64(vec![120.0; n])),
            ("syst".into(), Column::I32(vec![1; n])),
            ("iToy".into(), Column::I32(rows.iter().map(|r| r.2).collect())),
            ("iSeed".into(), Column::I32(vec![123456; n])),
            ("iChannel".into(), Column::I32(vec![0; n])),
            ("t_cpu".into(), Column::F32(vec![0.0; n])),
            ("t_real".into(), Column::F32(vec![0.0; n])),
            ("quantileExpected".into(), Column::F32(rows.iter().map(|r| r.3).collect())),
        ],
    ))
    .unwrap();
    let mut types = Tree::new("types", every_type());
    types.title = "every leaf type".into();
    top.add_tree(types).unwrap();
    top.add_tree(Tree::new("empty", vec![("x".into(), Column::F64(vec![]))])).unwrap();

    let two = Axis::Fixed { bins: 2, min: 0.0, max: 2.0 };
    top.add_histogram(Histogram::new(HistogramClass::TH1F, "th1f", "a TH1F", two.clone()).with_values(&[1.0, 2.5]).with_variances(&[0.25, 0.0625])).unwrap();
    let mut plain = Histogram::new(HistogramClass::TH1F, "th1f_plain", "no sumw2", Axis::Fixed { bins: 3, min: -1.0, max: 2.0 });
    plain.contents = vec![0.0, 4.0, 0.1, -2.0, 9.0];
    top.add_histogram(plain).unwrap();
    let mut var = Histogram::new(HistogramClass::TH1D, "th1d_var", "variable bins", Axis::Variable(vec![0.0, 1.0, 3.0, 6.0]));
    var.contents = vec![f64::NAN, 1.0, 2.0, 3.0, f64::INFINITY];
    var.x_title = "m [GeV]".into();
    var.y_title = "Events".into();
    var.entries = Some(42.0);
    top.add_histogram(var).unwrap();

    let a = top.add_directory("shapes_fit_b", Directory::new()).unwrap().add_directory("A", Directory::new()).unwrap();
    a.add_histogram(Histogram::new(HistogramClass::TH1F, "total", "total", two).with_values(&[1.0, 2.5]).with_variances(&[0.25, 0.0625])).unwrap();
    let mut d = Histogram::new(HistogramClass::TH1D, "th1d", "a TH1D", Axis::Fixed { bins: 2, min: 0.0, max: 1.0 });
    d.contents = vec![0.5, 3.0, -1.25, 2.0];
    d.sumw2 = vec![0.25, 2.25, 0.5625, 1.0];
    a.add_histogram(d).unwrap();
    top
}

pub fn every_type() -> Vec<(String, Column)> {
    vec![
        ("o".into(), Column::Bool(vec![true, false, true])),
        ("i8".into(), Column::I8(vec![-128, 0, 127])),
        ("u8".into(), Column::U8(vec![0, 200, 255])),
        ("i16".into(), Column::I16(vec![-32768, 1, 32767])),
        ("u16".into(), Column::U16(vec![0, 1, 65535])),
        ("i32".into(), Column::I32(vec![i32::MIN, 0, i32::MAX])),
        ("u32".into(), Column::U32(vec![0, 1, u32::MAX])),
        ("i64".into(), Column::I64(vec![i64::MIN, 0, i64::MAX])),
        ("u64".into(), Column::U64(vec![0, 1, u64::MAX])),
        ("f32".into(), Column::F32(vec![-1.5, 0.0, 3.25e38])),
        ("f64".into(), Column::F64(vec![-1e300, 0.5, 1e-300])),
    ]
}

/// Every one-dimensional histogram of `tests/vectors/objects.root` that hep-root reads (all six content kinds, with
/// bin labels, axis titles, weights, variable bins and the three bin error options), written back at its own path
/// from what was read, with `Histogram::from`. Returns the paths and the directory holding the copies. The
/// histogram written with fills still in its buffer is refused by the reader and left out.
pub fn copied_histograms() -> (Vec<String>, Directory) {
    let file = RootFile::open(LocalFile::open(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/vectors/objects.root")).unwrap()).unwrap();
    let mut found = Vec::new();
    collect(&file, "", &mut found);
    let paths = found.iter().map(|(path, _)| path.clone()).collect();
    let split = |path: &str| path.rsplit_once('/').map_or(Vec::new(), |(directories, _)| directories.split('/').map(str::to_string).collect());
    (paths, nest(found.into_iter().map(|(path, h)| (split(&path), h)).collect()))
}

fn collect(file: &RootFile<LocalFile>, directory: &str, found: &mut Vec<(String, Histogram)>) {
    let keys = file.directory_keys_at(directory).unwrap();
    for key in hep_root::file::latest_cycles(&keys) {
        let path = if directory.is_empty() { key.name.clone() } else { format!("{directory}/{}", key.name) };
        match classify(&key.class_name) {
            ObjectKind::Directory => collect(file, &path, found),
            ObjectKind::Histogram { dimension: 1 } => match file.histogram(key) {
                Ok(h) => found.push((path, Histogram::from(&h))),
                Err(Error::Unsupported(_)) => {}
                Err(e) => panic!("{path}: {e}"),
            },
            _ => {}
        }
    }
}

/// A directory tree holding each histogram under its directory names.
fn nest(histograms: Vec<(Vec<String>, Histogram)>) -> Directory {
    let mut here = Directory::new();
    let mut below: BTreeMap<String, Vec<(Vec<String>, Histogram)>> = BTreeMap::new();
    for (mut directories, h) in histograms {
        if directories.is_empty() {
            here.add_histogram(h).unwrap();
        } else {
            below.entry(directories.remove(0)).or_default().push((directories, h));
        }
    }
    for (name, histograms) in below {
        here.add_directory(&name, nest(histograms)).unwrap();
    }
    here
}
