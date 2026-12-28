//! The content `make_write_reference.C` fills, built with `hep_root::write`: shared by `tests/write.rs`, which compares
//! it with ROOT's file, and `examples/write_vectors.rs`, which writes it for `tests/vectors/check_written.py`. Also
//! the histograms, profiles and graphs of `objects.root` copied through the reader and the writer, for the same two.

use std::collections::BTreeMap;

use hep_root::write::{Axis, Column, Directory, Graph, Histogram, HistogramClass, Profile, Tree};
use hep_root::{classify, AnyHistogram, Error, LocalFile, ObjectKind, RootFile};

/// What `make_write_reference.C` fills, with this crate's API.
pub fn reference_content() -> Directory {
    let mut top = Directory::new();
    let rows = [
        (1.5, 0.0, 0, 0.025f32),
        (2.5, 0.0, 0, 0.16),
        (3.5, 0.0, 0, -1.0),
    ];
    let n = rows.len();
    top.add_tree(Tree::new(
        "limit",
        vec![
            (
                "limit".into(),
                Column::F64(rows.iter().map(|r| r.0).collect()),
            ),
            (
                "limitErr".into(),
                Column::F64(rows.iter().map(|r| r.1).collect()),
            ),
            ("mh".into(), Column::F64(vec![120.0; n])),
            ("syst".into(), Column::I32(vec![1; n])),
            (
                "iToy".into(),
                Column::I32(rows.iter().map(|r| r.2).collect()),
            ),
            ("iSeed".into(), Column::I32(vec![123456; n])),
            ("iChannel".into(), Column::I32(vec![0; n])),
            ("t_cpu".into(), Column::F32(vec![0.0; n])),
            ("t_real".into(), Column::F32(vec![0.0; n])),
            (
                "quantileExpected".into(),
                Column::F32(rows.iter().map(|r| r.3).collect()),
            ),
        ],
    ))
    .unwrap();
    let mut types = Tree::new("types", every_type());
    types.title = "every leaf type".into();
    top.add_tree(types).unwrap();
    top.add_tree(Tree::new("empty", vec![("x".into(), Column::F64(vec![]))]))
        .unwrap();

    let two = Axis::Fixed {
        bins: 2,
        min: 0.0,
        max: 2.0,
    };
    top.add_histogram(
        Histogram::new(HistogramClass::TH1F, "th1f", "a TH1F", two.clone())
            .with_values(&[1.0, 2.5])
            .with_variances(&[0.25, 0.0625]),
    )
    .unwrap();
    let mut plain = Histogram::new(
        HistogramClass::TH1F,
        "th1f_plain",
        "no sumw2",
        Axis::Fixed {
            bins: 3,
            min: -1.0,
            max: 2.0,
        },
    );
    plain.contents = vec![0.0, 4.0, 0.1, -2.0, 9.0];
    top.add_histogram(plain).unwrap();
    let mut var = Histogram::new(
        HistogramClass::TH1D,
        "th1d_var",
        "variable bins",
        Axis::Variable(vec![0.0, 1.0, 3.0, 6.0]),
    );
    var.contents = vec![f64::NAN, 1.0, 2.0, 3.0, f64::INFINITY];
    var.x_title = "m [GeV]".into();
    var.y_title = "Events".into();
    var.entries = Some(42.0);
    top.add_histogram(var).unwrap();

    let a = top
        .add_directory("shapes_fit_b", Directory::new())
        .unwrap()
        .add_directory("A", Directory::new())
        .unwrap();
    a.add_histogram(
        Histogram::new(HistogramClass::TH1F, "total", "total", two)
            .with_values(&[1.0, 2.5])
            .with_variances(&[0.25, 0.0625]),
    )
    .unwrap();
    let mut d = Histogram::new(
        HistogramClass::TH1D,
        "th1d",
        "a TH1D",
        Axis::Fixed {
            bins: 2,
            min: 0.0,
            max: 1.0,
        },
    );
    d.contents = vec![0.5, 3.0, -1.25, 2.0];
    d.sumw2 = vec![0.25, 2.25, 0.5625, 1.0];
    a.add_histogram(d).unwrap();

    let labels = top.add_directory("labels", Directory::new()).unwrap();
    let mut all = Histogram::new(
        HistogramClass::TH1D,
        "all",
        "every bin labelled",
        Axis::Fixed {
            bins: 3,
            min: 0.0,
            max: 3.0,
        },
    );
    all = all
        .with_values(&[2.0, 4.0, 6.0])
        .with_variances(&[0.25, 1.0, 2.25]);
    all.labels[0] = vec![(1, "ee".into()), (2, "emu".into()), (3, "mumu".into())];
    labels.add_histogram(all).unwrap();
    let mut some = Histogram::new(
        HistogramClass::TH1F,
        "some",
        "two bins labelled",
        Axis::Fixed {
            bins: 4,
            min: 0.0,
            max: 2.0,
        },
    );
    some = some.with_values(&[1.0, 0.0, 4.0, 0.0]);
    some.labels[0] = vec![(3, "third".into()), (1, "first".into())];
    labels.add_histogram(some).unwrap();
    let mut both = Histogram::new_2d(
        HistogramClass::TH2D,
        "both",
        "labels on x and y",
        Axis::Fixed {
            bins: 2,
            min: 0.0,
            max: 2.0,
        },
        Axis::Fixed {
            bins: 3,
            min: 0.0,
            max: 3.0,
        },
    );
    both = both.with_values(&[11.0, 12.0, 21.0, 22.0, 31.0, 32.0]);
    (both.x_title, both.y_title) = ("channel".into(), "region".into());
    both.labels = [
        vec![(1, "a".into()), (2, "b".into())],
        vec![(1, "SR".into()), (3, "CR".into())],
        vec![],
    ];
    labels.add_histogram(both).unwrap();

    let mut th2f = Histogram::new_2d(
        HistogramClass::TH2F,
        "th2f",
        "a TH2F",
        Axis::Fixed {
            bins: 3,
            min: 0.0,
            max: 3.0,
        },
        Axis::Fixed {
            bins: 2,
            min: -1.0,
            max: 1.0,
        },
    );
    (th2f.x_title, th2f.y_title, th2f.z_title) =
        ("x [cm]".into(), "y [cm]".into(), "entries".into());
    th2f.contents = (0..20)
        .map(|cell| 0.5 * (cell % 5) as f64 + (cell / 5) as f64)
        .collect();
    th2f.sumw2 = (0..20)
        .map(|cell| (0.25 * (cell % 5 + 1) as f64).powi(2))
        .collect();
    top.add_histogram(th2f).unwrap();
    let mut th2d_var = Histogram::new_2d(
        HistogramClass::TH2D,
        "th2d_var",
        "variable x",
        Axis::Variable(vec![0.0, 1.0, 3.0, 6.0]),
        Axis::Fixed {
            bins: 2,
            min: 0.0,
            max: 1.0,
        },
    );
    for (cell, v) in [(6, 3.0), (7, -1.5), (13, 7.0), (10, 2.0)] {
        th2d_var.contents[cell] = v;
    }
    th2d_var.entries = Some(17.0);
    top.add_histogram(th2d_var).unwrap();
    let mut th3f = Histogram::new_3d(
        HistogramClass::TH3F,
        "th3f",
        "a TH3F",
        Axis::Fixed {
            bins: 2,
            min: 0.0,
            max: 2.0,
        },
        Axis::Fixed {
            bins: 2,
            min: -2.0,
            max: 2.0,
        },
        Axis::Fixed {
            bins: 2,
            min: 10.0,
            max: 20.0,
        },
    );
    (th3f.x_title, th3f.y_title, th3f.z_title) = ("x".into(), "y".into(), "z".into());
    th3f.contents = (0..64)
        .map(|cell| (cell % 4 + 2 * (cell / 4 % 4)) as f64 - (cell / 16) as f64)
        .collect();
    th3f.sumw2 = (0..64)
        .map(|cell| (0.5 * (cell / 16 + 1) as f64).powi(2))
        .collect();
    top.add_histogram(th3f).unwrap();
    let edges = |e: &[f64]| Axis::Variable(e.to_vec());
    let mut th3d_var = Histogram::new_3d(
        HistogramClass::TH3D,
        "th3d_var",
        "variable edges",
        edges(&[0.0, 1.0, 3.0, 6.0]),
        edges(&[-1.0, 0.0, 2.0]),
        edges(&[0.0, 0.25, 1.0]),
    );
    th3d_var.labels[2] = vec![(1, "low".into())];
    // (ix, iy, iz) is the cell ix + 5 * (iy + 4 * iz)
    for (cell, v) in [(1 + 5 * (1 + 4)), (3 + 5 * (2 + 8)), (2 + 5 * (1 + 8))]
        .into_iter()
        .zip([5.0, -2.0, 0.75])
    {
        th3d_var.contents[cell] = v;
    }
    top.add_histogram(th3d_var).unwrap();

    // each integer kind at the bottom and the top of its type, and 3 in the last (overflow) cell
    let kinds = top.add_directory("kinds", Directory::new()).unwrap();
    use HistogramClass::*;
    let bounds = [
        (-128.0, 127.0),
        (-32768.0, 32767.0),
        (-2147483648.0, 2147483647.0),
        (-4611686018427387904.0, 4611686018427387904.0),
    ];
    for (k, class) in [
        TH1C, TH1S, TH1I, TH1L, TH2C, TH2S, TH2I, TH2L, TH3C, TH3S, TH3I, TH3L,
    ]
    .into_iter()
    .enumerate()
    {
        let (x, one) = (
            Axis::Fixed {
                bins: 2,
                min: 0.0,
                max: 2.0,
            },
            || Axis::Fixed {
                bins: 1,
                min: 0.0,
                max: 1.0,
            },
        );
        let name = class.name().to_lowercase();
        let mut h = match class.dimension() {
            1 => Histogram::new(class, &name, class.name(), x),
            2 => Histogram::new_2d(class, &name, class.name(), x, one()),
            _ => Histogram::new_3d(class, &name, class.name(), x, one(), one()),
        };
        let first = [1, 5, 17][class.dimension() - 1];
        let (lo, hi) = bounds[k % 4];
        h.contents[first] = lo;
        h.contents[first + 1] = hi;
        *h.contents.last_mut().unwrap() = 3.0;
        if k % 2 == 1 {
            h.sumw2 = h.contents.iter().map(|c| c.abs()).collect();
        }
        kinds.add_histogram(h).unwrap();
    }

    let graphs = top.add_directory("graphs", Directory::new()).unwrap();
    let (x, y) = (vec![1.0, 2.5, 4.0], vec![-1.0, 0.5, 8.0]);
    graphs
        .add_graph(Graph::new("g", "a TGraph", x.clone(), y.clone()))
        .unwrap();
    graphs
        .add_graph(Graph::new("none", "no points", vec![], vec![]))
        .unwrap();
    graphs
        .add_graph(Graph::with_errors(
            "ge",
            "a TGraphErrors",
            x.clone(),
            y.clone(),
            vec![0.5, 0.25, 0.0],
            vec![0.1, 0.2, 0.3],
        ))
        .unwrap();
    let mut gae = Graph::with_asymmetric_errors(
        "gae",
        "a TGraphAsymmErrors",
        x,
        y,
        vec![0.5, 0.25, 0.0],
        vec![0.75, 0.0, 1.0],
        vec![0.1, 0.2, 0.3],
        vec![1.0, 2.0, 3.0],
    );
    (gae.minimum, gae.maximum) = (-2.0, 10.0);
    graphs.add_graph(gae).unwrap();

    // the cells of TProfile::Fill and TProfile2D::Fill, each fill given as (cell, y, weight)
    let fill = |p: &mut Profile, fills: &[(usize, f64, f64)]| {
        for &(cell, y, w) in fills {
            p.histogram.contents[cell] += w * y;
            p.histogram.sumw2[cell] += w * y * y;
            if w != 1.0 && p.bin_sumw2.is_empty() {
                p.bin_sumw2 = p.bin_entries.clone();
            }
            if !p.bin_sumw2.is_empty() {
                p.bin_sumw2[cell] += w * w;
            }
            p.bin_entries[cell] += w;
        }
    };
    let profiles = top.add_directory("profiles", Directory::new()).unwrap();
    let mut p = Profile::new(
        "p",
        "a TProfile",
        Axis::Fixed {
            bins: 3,
            min: 0.0,
            max: 3.0,
        },
    );
    (p.histogram.x_title, p.histogram.y_title) = ("x".into(), "mean y".into());
    // x = -0.5, 0.5, 0.5, 1.5, 2.5, 3.5
    fill(
        &mut p,
        &[
            (0, 1.0, 1.0),
            (1, 2.0, 1.0),
            (1, 4.0, 1.0),
            (2, -3.0, 1.0),
            (3, 0.5, 1.0),
            (4, 6.0, 1.0),
        ],
    );
    profiles.add_profile(p).unwrap();
    let mut p_s = Profile::new("p_s", "spread", Axis::Variable(vec![0.0, 1.0, 1.5, 4.0]));
    p_s.error_mode = hep_root::ProfileErrorMode::Spread;
    // x = 0.75 k: bins 1, 1, 3, 3, 3, 3; y as for p, weight 0.5 + k
    fill(
        &mut p_s,
        &[
            (1, 1.0, 0.5),
            (1, 2.0, 1.5),
            (3, 4.0, 2.5),
            (3, -3.0, 3.5),
            (3, 0.5, 4.5),
            (3, 6.0, 5.5),
        ],
    );
    profiles.add_profile(p_s).unwrap();
    let mut p2 = Profile::new_2d(
        "p2",
        "a TProfile2D",
        Axis::Fixed {
            bins: 2,
            min: 0.0,
            max: 2.0,
        },
        Axis::Fixed {
            bins: 2,
            min: 0.0,
            max: 2.0,
        },
    );
    // (x, y) = (0.375 k, 0.25 k): x bins 1, 1, 1, 2, 2, 2, 3, 3 and y bins 1, 1, 1, 1, 2, 2, 2, 2; cell x + 4 y
    let cells = [5, 5, 5, 6, 10, 10, 11, 11];
    let fills: Vec<(usize, f64, f64)> = (0..8)
        .map(|k| (cells[k], k as f64 - 2.5, 1.0 + 0.5 * (k % 3) as f64))
        .collect();
    fill(&mut p2, &fills);
    profiles.add_profile(p2).unwrap();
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

/// What is copied from `objects.root`.
#[derive(Debug, Clone)]
pub enum Copied {
    Histogram(Histogram),
    Profile(Profile),
    Graph(Graph),
}

/// Every histogram (of all three dimensions and six content kinds), profile and graph of `tests/vectors/objects.root`
/// that hep-root reads (with bin labels, axis titles, weights, variable bins, the three bin error options and the
/// four profile error modes), written back at its own path from what was read, with `Histogram::from`,
/// `Profile::from` and `Graph::from`; the latest cycle of each name. Returns the paths and the directory holding the
/// copies. The histogram written with fills still in its buffer is refused by the reader and left out, as are the
/// efficiencies, which this crate does not write.
pub fn copied_objects() -> (Vec<String>, Directory) {
    let rel = std::path::Path::new("tests/vectors/objects.root");
    let path = if rel.exists() {
        rel
    } else {
        std::path::Path::new(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/vectors/objects.root"
        ))
    };
    let file = RootFile::open(LocalFile::open(path).unwrap()).unwrap();
    let mut found = Vec::new();
    collect(&file, "", &mut found);
    let paths = found.iter().map(|(path, _)| path.clone()).collect();
    let split = |path: &str| {
        path.rsplit_once('/')
            .map_or(Vec::new(), |(directories, _)| {
                directories.split('/').map(str::to_string).collect()
            })
    };
    (
        paths,
        nest(
            found
                .into_iter()
                .map(|(path, h)| (split(&path), h))
                .collect(),
        ),
    )
}

fn collect(file: &RootFile<LocalFile>, directory: &str, found: &mut Vec<(String, Copied)>) {
    let keys = file.directory_keys_at(directory).unwrap();
    for key in hep_root::file::latest_cycles(&keys) {
        let path = if directory.is_empty() {
            key.name.clone()
        } else {
            format!("{directory}/{}", key.name)
        };
        let copied = match classify(&key.class_name) {
            ObjectKind::Directory => {
                collect(file, &path, found);
                continue;
            }
            ObjectKind::Histogram { .. } => file
                .any_histogram(key)
                .map(|h| match &h {
                    AnyHistogram::One(h) => Histogram::from(h),
                    AnyHistogram::Two(h) => Histogram::from(h),
                    AnyHistogram::Three(h) => Histogram::from(h),
                })
                .map(Copied::Histogram),
            ObjectKind::Profile { dimension: 1 } => file
                .profile(key)
                .map(|p| Copied::Profile(Profile::from(&p))),
            ObjectKind::Profile { .. } => file
                .profile2d(key)
                .map(|p| Copied::Profile(Profile::from(&p))),
            ObjectKind::Graph => file.graph(key).map(|g| Copied::Graph(Graph::from(&g))),
            _ => continue,
        };
        match copied {
            Ok(c) => found.push((path, c)),
            Err(Error::Unsupported(_)) => {}
            Err(e) => panic!("{path}: {e}"),
        }
    }
}

/// A directory tree holding each object under its directory names.
fn nest(objects: Vec<(Vec<String>, Copied)>) -> Directory {
    let mut here = Directory::new();
    let mut below: BTreeMap<String, Vec<(Vec<String>, Copied)>> = BTreeMap::new();
    for (mut directories, c) in objects {
        if directories.is_empty() {
            match c {
                Copied::Histogram(h) => here.add_histogram(h).unwrap(),
                Copied::Profile(p) => here.add_profile(p).unwrap(),
                Copied::Graph(g) => here.add_graph(g).unwrap(),
            }
        } else {
            below
                .entry(directories.remove(0))
                .or_default()
                .push((directories, c));
        }
    }
    for (name, objects) in below {
        here.add_directory(&name, nest(objects)).unwrap();
    }
    here
}
