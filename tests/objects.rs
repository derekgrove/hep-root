//! Histograms of every kind and dimension, profiles, efficiencies and graphs read from `objects.root` (written by
//! ROOT 6.38.04 with `make_objects_fixture.C`), against what ROOT itself returned for each object when the macro
//! wrote it (`objects_root_values.txt`), and against the values the macro filled.

use std::collections::BTreeMap;

use hep_root::file::Key;
use hep_root::{
    classify, AnyHistogram, BinErrorOption, EfficiencyStatistic, Error, LocalFile, ObjectKind,
    ProfileErrorMode, RootFile,
};

fn open() -> RootFile<LocalFile> {
    RootFile::open(
        LocalFile::open(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/vectors/objects.root"
        ))
        .unwrap(),
    )
    .unwrap()
}

/// The lines of `objects_root_values.txt` of one kind, by path: each line's numbers after the path.
fn root_values(kind: &str) -> BTreeMap<String, Vec<Vec<f64>>> {
    let text = include_str!("vectors/objects_root_values.txt");
    let mut out: BTreeMap<String, Vec<Vec<f64>>> = BTreeMap::new();
    for line in text.lines() {
        let mut words = line.split(' ');
        if words.next() != Some(kind) {
            continue;
        }
        let path = words.next().unwrap().to_string();
        out.entry(path)
            .or_default()
            .push(words.map(|w| w.parse::<f64>().unwrap()).collect());
    }
    assert!(!out.is_empty(), "no {kind} lines");
    out
}

/// The key of `dir/name` (highest cycle) or `dir/name;cycle`.
fn key(file: &RootFile<LocalFile>, path: &str) -> Key {
    match path.split_once(';') {
        None => file.key_at(path).unwrap(),
        Some((path, cycle)) => {
            let (dir, name) = path.rsplit_once('/').unwrap();
            let cycle: u16 = cycle.parse().unwrap();
            file.directory_keys_at(dir)
                .unwrap()
                .into_iter()
                .find(|k| k.name == name && k.cycle == cycle)
                .unwrap()
        }
    }
}

fn close(ours: f64, root: f64, what: &str) {
    let tolerance = 1e-13 * ours.abs().max(root.abs());
    assert!(
        (ours - root).abs() <= tolerance || (ours.is_nan() && root.is_nan()),
        "{what}: hep-root {ours}, ROOT {root}"
    );
}

/// Every cell's content and fSumw2 (-1 when ROOT kept none) as ROOT returned them.
fn assert_cells(path: &str, h: &AnyHistogram, cells: &[Vec<f64>]) {
    assert_eq!(h.contents().len(), cells.len(), "{path}: cells");
    for (cell, root) in cells.iter().enumerate() {
        assert_eq!(root[0] as usize, cell);
        assert_eq!(h.contents()[cell], root[1], "{path} cell {cell} content");
        if root[2] == -1.0 {
            assert!(h.sumw2().is_empty(), "{path}: fSumw2 kept");
        } else {
            assert_eq!(h.sumw2()[cell], root[2], "{path} cell {cell} sumw2");
        }
    }
}

#[test]
fn every_histogram_cell_matches_root() {
    let file = open();
    let mut checked = 0;
    for (path, cells) in root_values("cell") {
        let h = match path.split_once('#') {
            None => file.any_histogram(&key(&file, &path)).unwrap(),
            Some((efficiency, which)) => {
                let e = file.efficiency(&key(&file, efficiency)).unwrap();
                if which == "passed" {
                    e.passed
                } else {
                    e.total
                }
            }
        };
        assert_cells(&path, &h, &cells);
        checked += 1;
    }
    // 6 kinds in 3 dimensions, 2 cycles of deep/a/b/h2, passed and total of 6 efficiencies, and `flushed`.
    assert_eq!(checked, 18 + 2 + 12 + 1);
}

#[test]
fn stored_statistics_match_root() {
    let file = open();
    for (path, lines) in root_values("stats") {
        let root = &lines[0];
        let ours = match file.any_histogram_at(&path).unwrap() {
            AnyHistogram::One(h) => vec![h.entries, h.tsumw, h.tsumw2, h.tsumwx, h.tsumwx2],
            AnyHistogram::Two(h) => vec![
                h.entries, h.tsumw, h.tsumw2, h.tsumwx, h.tsumwx2, h.tsumwy, h.tsumwy2, h.tsumwxy,
            ],
            AnyHistogram::Three(h) => vec![
                h.entries, h.tsumw, h.tsumw2, h.tsumwx, h.tsumwx2, h.tsumwy, h.tsumwy2, h.tsumwxy,
                h.tsumwz, h.tsumwz2, h.tsumwxz, h.tsumwyz,
            ],
        };
        assert_eq!(&ours, root, "{path}");
    }
}

#[test]
fn every_kind_of_one_dimensional_histogram() {
    let file = open();
    let c = file.histogram_at("h1/c").unwrap();
    assert_eq!(
        (
            c.class_name.as_str(),
            c.title.as_str(),
            c.x_axis.title.as_str(),
            c.y_axis.title.as_str()
        ),
        ("TH1C", "chars", "x title c", "entries")
    );
    // 130 fills of one bin saturate a TH1C at 127; underflow and overflow are kept.
    assert_eq!(c.contents, [1.0, 5.0, 1.0, 127.0, 4.0, 2.0]);
    assert_eq!(c.values(), [5.0, 1.0, 127.0, 4.0]);
    assert_eq!(
        c.x_axis.labels,
        [(1, "one".to_string()), (3, "three".to_string())]
    );
    assert_eq!(
        (c.x_axis.label(3), c.x_axis.label(2)),
        (Some("three"), None)
    );
    assert!(c.sumw2.is_empty());

    let s = file.histogram_at("h1/s").unwrap();
    assert_eq!(
        (
            s.class_name.as_str(),
            s.edges.as_slice(),
            s.x_axis.bin_edges()
        ),
        ("TH1S", &[0.0, 0.5, 2.0, 5.0][..], vec![0.0, 0.5, 2.0, 5.0])
    );
    assert_eq!(s.x_axis.edges, s.edges);

    let i = file.histogram_at("h1/i").unwrap();
    assert_eq!(
        (i.class_name.as_str(), i.bin_error_option),
        ("TH1I", BinErrorOption::Poisson)
    );
    assert_eq!(i.x_axis.bin_edges(), [0.0, 1.0, 2.0, 3.0, 4.0]);

    // A TH1L cell of 2^53 + 1 is rounded to 2^53 when widened.
    let l = file.histogram_at("h1/l").unwrap();
    assert_eq!(
        (l.class_name.as_str(), l.bin_error_option),
        ("TH1L", BinErrorOption::Poisson2)
    );
    assert_eq!(
        l.contents,
        [0.0, 9007199254740992.0, -4611686018427387904.0, 0.0, 7.0]
    );

    // A function in fFunctions is skipped; the y axis title is kept.
    let f = file.histogram_at("h1/f").unwrap();
    assert_eq!(
        (
            f.class_name.as_str(),
            f.y_axis.title.as_str(),
            f.bin_error_option
        ),
        ("TH1F", "events / bin", BinErrorOption::Normal)
    );
    assert_eq!(f.variances(), f.sumw2[1..=4]);

    let d = file.histogram_at("h1/d").unwrap();
    assert_eq!(
        (
            d.class_name.as_str(),
            d.x_axis.title.as_str(),
            d.y_axis.title.as_str()
        ),
        ("TH1D", "x", "y")
    );
    let labels: Vec<(usize, &str)> = d
        .x_axis
        .labels
        .iter()
        .map(|(b, l)| (*b, l.as_str()))
        .collect();
    assert_eq!(labels, [(2, "second"), (5, "fifth"), (4, "fourth")]);
    assert_eq!(
        (d.x_min, d.x_max, d.x_axis.min, d.x_axis.max),
        (-1.0, 1.5, -1.0, 1.5)
    );
    // ROOT's default axis attributes.
    assert_eq!(
        (
            d.x_axis.attributes.ndivisions,
            d.x_axis.attributes.label_size,
            d.x_axis.attributes.title_font
        ),
        (510, 0.035, 42)
    );
}

#[test]
fn two_and_three_dimensions_in_global_bin_order() {
    let file = open();
    let f = file.histogram2d_at("h2/f").unwrap();
    assert_eq!(
        (
            f.class_name.as_str(),
            f.x_axis.bins,
            f.y_axis.bins,
            f.contents.len()
        ),
        ("TH2F", 3, 3, 25)
    );
    assert_eq!(
        (f.y_axis.edges.as_slice(), f.y_axis.title.as_str()),
        (&[0.0, 1.0, 3.0, 4.5][..], "y of f")
    );
    assert_eq!(f.y_axis.labels, [(2, "middle".to_string())]);
    // The fill at (x, y) = (2.5, 2.3), bin (3, 2), is cell 3 + 5 * 2: (ix + 2 iy) % 4 = 3 fills of weights 4.5, 5.5, 6.5.
    assert_eq!(
        (f.cell(3, 2), f.cell(5, 0), f.cell(0, 5)),
        (Some(13), None, None)
    );
    assert_eq!(f.contents[13], 16.5);
    assert_eq!(f.variance(13), 4.5 * 4.5 + 5.5 * 5.5 + 6.5 * 6.5);
    let s = file.histogram2d_at("h2/s").unwrap();
    assert_eq!(
        (s.x_axis.edges.as_slice(), s.y_axis.edges.len()),
        (&[-0.25, 0.5, 2.0, 3.0][..], 0)
    );
    // Without fSumw2 the variance is the content.
    let i = file.histogram2d_at("h2/i").unwrap();
    assert_eq!((i.variance(13), i.contents[13]), (3.0, 3.0));

    let d = file.histogram3d_at("h3/d").unwrap();
    assert_eq!(
        (
            d.class_name.as_str(),
            d.contents.len(),
            d.z_axis.title.as_str()
        ),
        ("TH3D", 4 * 5 * 4, "z")
    );
    assert_eq!(
        (d.z_axis.edges.as_slice(), d.z_axis.label(1)),
        (&[0.0, 1.5, 4.0][..], Some("low"))
    );
    // Cell (1, 2, 1) = 1 + 4 * (2 + 5 * 1) = 29: (1 + 2 + 2) % 3 = 2 fills at z = 0.7, weights 1.25 and 2.25.
    assert_eq!(d.cell(1, 2, 1), Some(29));
    assert_eq!(
        (d.contents[29], d.sumw2[29]),
        (3.5, 1.25 * 1.25 + 2.25 * 2.25)
    );
    let s = file.histogram3d_at("h3/s").unwrap();
    assert_eq!(
        (s.x_axis.edges.as_slice(), s.z_axis.edges.len()),
        (&[0.0, 0.5, 2.0][..], 0)
    );
    for kind in ["c", "s", "i", "l", "f", "d"] {
        assert_eq!(
            file.histogram3d_at(&format!("h3/{kind}"))
                .unwrap()
                .class_name,
            format!("TH3{}", kind.to_uppercase())
        );
        assert_eq!(
            file.any_histogram_at(&format!("h2/{kind}"))
                .unwrap()
                .dimension(),
            2
        );
    }
}

#[test]
fn profile_contents_and_errors_match_root_in_every_mode() {
    let file = open();
    let mut checked = 0;
    for (path, cells) in root_values("profile") {
        let k = key(&file, &path);
        let bins = if k.class_name == "TProfile" {
            file.profile(&k).unwrap().bins
        } else {
            file.profile2d(&k).unwrap().bins
        };
        assert_eq!(bins.bin_entries.len(), cells.len(), "{path}");
        for root in &cells {
            let cell = root[0] as usize;
            close(
                bins.content(cell),
                root[1],
                &format!("{path} cell {cell} content"),
            );
            close(
                bins.error(cell),
                root[2],
                &format!("{path} cell {cell} error"),
            );
            close(
                bins.effective_entries(cell),
                root[3],
                &format!("{path} cell {cell} effective entries"),
            );
            checked += 1;
        }
    }
    assert_eq!(checked, 8 * 6 + 8 * 25 + 2 * 4 + 5);
    let modes = [
        ("mean", ProfileErrorMode::Mean),
        ("s", ProfileErrorMode::Spread),
        ("i", ProfileErrorMode::SpreadI),
        ("g", ProfileErrorMode::SpreadG),
    ];
    for (name, mode) in modes {
        let p = file.profile_at(&format!("profiles/{name}")).unwrap();
        assert_eq!(
            (
                p.bins.error_mode,
                p.bins.bin_sumw2.len(),
                p.histogram.class_name.as_str()
            ),
            (mode, 0, "TProfile")
        );
        let w = file.profile_at(&format!("profiles/{name}_w")).unwrap();
        assert_eq!((w.bins.error_mode, w.bins.bin_sumw2.len()), (mode, 6));
        assert_eq!(
            file.profile2d_at(&format!("profiles2d/{name}_w"))
                .unwrap()
                .bins
                .error_mode,
            mode
        );
    }
    // Bin 3 holds three fills of y = 4: no spread, so option "i" gives 1 / sqrt(12 * 3).
    let i = file.profile_at("profiles/i").unwrap();
    assert_eq!(i.values()[2], 4.0);
    assert_eq!(i.errors()[2], 1.0 / 36f64.sqrt());
    assert_eq!(i.histogram.x_axis.title, "x");
}

#[test]
fn efficiency_settings_and_histograms_match_root() {
    let file = open();
    let bins = root_values("effbin");
    let statistics = [
        EfficiencyStatistic::ClopperPearson,
        EfficiencyStatistic::Normal,
        EfficiencyStatistic::Wilson,
        EfficiencyStatistic::AgrestiCoull,
        EfficiencyStatistic::FeldmanCousins,
        EfficiencyStatistic::BayesianJeffrey,
        EfficiencyStatistic::BayesianUniform,
        EfficiencyStatistic::Bayesian,
        EfficiencyStatistic::MidP,
    ];
    for (path, lines) in root_values("eff") {
        let r = &lines[0];
        let e = file.efficiency_at(&path).unwrap();
        assert_eq!(e.statistic, statistics[r[0] as usize], "{path}");
        assert_eq!(
            [e.confidence_level, e.beta_alpha, e.beta_beta, e.weight],
            [r[1], r[2], r[3], r[4]],
            "{path}"
        );
        let flags = [
            e.uses_weights,
            e.is_bayesian,
            e.posterior_mode,
            e.shortest_interval,
            e.uses_bin_prior,
        ];
        assert_eq!(
            flags.map(f64::from),
            [r[5], r[6], r[7], r[8], r[9]],
            "{path}"
        );
        assert_eq!(e.dimension() as f64, r[10], "{path}");
        // TEfficiency::GetBetaAlpha(bin) / GetBetaBeta(bin): the per-bin prior when there is one, else the global one.
        for root in &bins[&path] {
            let cell = root[0] as usize;
            let (alpha, beta) = e
                .beta_bin_parameters
                .get(cell)
                .copied()
                .filter(|_| e.uses_bin_prior)
                .unwrap_or((e.beta_alpha, e.beta_beta));
            assert_eq!((alpha, beta), (root[1], root[2]), "{path} cell {cell}");
        }
    }
    let e1w = file.efficiency_at("eff/e1w").unwrap();
    assert_eq!(
        (
            e1w.beta_bin_parameters[1],
            e1w.beta_bin_parameters[3],
            e1w.beta_bin_parameters.len()
        ),
        ((1.25, 4.0), (0.5, 0.75), 6)
    );
    assert!(e1w.uses_weights && !e1w.passed.sumw2().is_empty());
    let e1 = file.efficiency_at("eff/e1").unwrap();
    assert_eq!(
        (e1.passed.name(), e1.total.class_name(), e1.title.as_str()),
        ("e1_passed", "TH1D", "1D")
    );
    assert!(e1.beta_bin_parameters.is_empty());
    let e2 = file.efficiency_at("eff/e2").unwrap();
    assert_eq!((e2.dimension(), e2.passed.axes()[1].bins), (2, 2));
}

#[test]
fn graphs_match_root() {
    let file = open();
    let points = root_values("point");
    for (path, lines) in root_values("graph") {
        let r = &lines[0];
        let g = file.graph(&key(&file, &path)).unwrap();
        assert_eq!(
            (g.x.len() as f64, g.minimum, g.maximum),
            (r[0], r[1], r[2]),
            "{path}"
        );
        assert_eq!(g.y.len(), g.x.len());
        let Some(points) = points.get(&path) else {
            continue;
        };
        for p in points {
            let i = p[0] as usize;
            // TGraph::GetErrorXlow and the like return -1 for a graph without errors.
            let errors = |v: &[f64]| v.get(i).copied().unwrap_or(-1.0);
            let ours = [
                g.x[i],
                g.y[i],
                errors(&g.ex_low),
                errors(&g.ex_high),
                errors(&g.ey_low),
                errors(&g.ey_high),
            ];
            assert_eq!(ours, p[1..], "{path} point {i}");
        }
    }
    let many = file.graph_at("graphs/many").unwrap();
    assert_eq!(
        (many.class_name.as_str(), many.x.len(), many.ex_low.len()),
        ("TGraph", 2000, 0)
    );
    for k in 0..2000 {
        assert_eq!(
            (many.x[k], many.y[k]),
            (0.25 * k as f64, ((k * 37) % 101) as f64 - 50.0)
        );
    }
    let empty = file.graph_at("graphs/errors_empty").unwrap();
    assert_eq!(
        (empty.class_name.as_str(), empty.x.len(), empty.ex_low.len()),
        ("TGraphErrors", 0, 0)
    );
    let asymm = file.graph_at("graphs/asymm").unwrap();
    assert_eq!(
        (asymm.title.as_str(), asymm.ey_high.as_slice()),
        ("asymmetric errors", &[1.5, 2.5, 3.5, 4.5][..])
    );
}

#[test]
fn two_cycles_in_nested_directories() {
    let file = open();
    let keys = file.directory_keys_at("deep/a/b").unwrap();
    let cycles = |name: &str| {
        keys.iter()
            .filter(|k| k.name == name)
            .map(|k| k.cycle)
            .collect::<Vec<_>>()
    };
    assert_eq!(
        (cycles("h2"), cycles("p"), cycles("g"), cycles("e")),
        (vec![2, 1], vec![2, 1], vec![2, 1], vec![1])
    );
    assert_eq!(file.histogram2d_at("deep/a/b/h2").unwrap().entries, 2.0);
    assert_eq!(
        file.histogram2d(&key(&file, "deep/a/b/h2;1"))
            .unwrap()
            .entries,
        1.0
    );
    assert_eq!(file.profile_at("/deep/a/b/p").unwrap().values(), [2.0, 0.0]);
    assert_eq!(file.graph_at("deep/a/b/g").unwrap().x, [1.0, 7.0]);
    assert_eq!(file.graph(&key(&file, "deep/a/b/g;1")).unwrap().x, [1.0]);
}

#[test]
fn every_key_is_classified() {
    let file = open();
    let mut kinds: BTreeMap<String, usize> = BTreeMap::new();
    let mut directories = vec![String::new()];
    while let Some(dir) = directories.pop() {
        for k in hep_root::file::latest_cycles(&file.directory_keys_at(&dir).unwrap()) {
            let kind = classify(&k.class_name);
            if kind == ObjectKind::Directory {
                directories.push(format!("{dir}/{}", k.name));
            }
            *kinds.entry(format!("{kind:?}")).or_default() += 1;
        }
    }
    let expected = [
        ("Directory", 10),
        ("Efficiency", 6),
        ("Graph", 7),
        ("Histogram { dimension: 1 }", 8),
        ("Histogram { dimension: 2 }", 7),
        ("Histogram { dimension: 3 }", 6),
        ("Profile { dimension: 1 }", 10),
        ("Profile { dimension: 2 }", 8),
    ];
    assert_eq!(
        kinds,
        expected.iter().map(|(k, n)| (k.to_string(), *n)).collect()
    );
}

#[test]
fn wrong_classes_and_unread_layouts_are_errors() {
    let file = open();
    assert!(file
        .histogram2d_at("h1/d")
        .unwrap_err()
        .to_string()
        .contains("TH1D is not a two-dimensional histogram"));
    assert!(file
        .histogram_at("h2/d")
        .unwrap_err()
        .to_string()
        .contains("TH2D is not a one-dimensional histogram"));
    assert!(file
        .profile_at("profiles2d/s")
        .unwrap_err()
        .to_string()
        .contains("TProfile2D is not a TProfile"));
    assert!(file
        .graph_at("eff/e1")
        .unwrap_err()
        .to_string()
        .contains("not a TGraph"));
    assert!(file
        .efficiency_at("graphs/many")
        .unwrap_err()
        .to_string()
        .contains("not a TEfficiency"));
    assert!(file
        .any_histogram_at("profiles/s")
        .unwrap_err()
        .to_string()
        .contains("TProfile is not a histogram"));
    // Fills TH1::BufferEmpty moved into the bins leave fBuffer[0] negative: read (their values are checked above).
    assert_eq!(file.histogram_at("flushed").unwrap().entries, 5.0);
    assert_eq!(
        file.profile_at("flushed_profile")
            .unwrap()
            .bins
            .bin_entries
            .iter()
            .sum::<f64>(),
        5.0
    );
    // Fills still in the buffer are not in the bins: refused rather than read as empty.
    match file.histogram_at("buffered") {
        Err(Error::Unsupported(message)) => {
            assert!(message.contains("2 fills still in its buffer"), "{message}")
        }
        other => panic!("{other:?}"),
    }
}

/// `uproot_objects.root`, written by uproot 5.7 with `make_uproot_objects_fixture.py`: a `TGraph` of class version 4
/// (ROOT 6.38 writes 5) and histograms from NumPy arrays.
#[test]
fn objects_written_by_uproot() {
    let file = RootFile::open(
        LocalFile::open(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/vectors/uproot_objects.root"
        ))
        .unwrap(),
    )
    .unwrap();
    let key = file.key("graph").unwrap();
    let (object, _) = file.read_object(key).unwrap();
    assert_eq!(
        u16::from_be_bytes([object[4], object[5]]),
        4,
        "TGraph class version"
    );
    let g = file.graph(key).unwrap();
    assert_eq!(
        (g.x.as_slice(), g.y.as_slice()),
        (&[1.0, 2.0, 4.0][..], &[0.5, -2.0, 8.25][..])
    );
    assert_eq!(
        (g.minimum, g.maximum, g.title.as_str()),
        (-1.0, 9.0, "three points;;")
    );
    let h1 = file.histogram_at("h1").unwrap();
    assert_eq!(
        (h1.contents.as_slice(), h1.bins),
        (&[0.0, 1.0, 2.0, 3.0, 0.0][..], 3)
    );
    // NumPy's [ix][iy] is cell (ix + 1, iy + 1).
    let h2 = file.histogram2d_at("h2").unwrap();
    for ix in 0..2 {
        for iy in 0..3 {
            assert_eq!(
                h2.contents[h2.cell(ix + 1, iy + 1).unwrap()],
                (3 * ix + iy) as f64
            );
        }
    }
}
