//! TH1F and TH1D read from `histograms.root` (written by ROOT 6.38 with `make_histogram_fixture.C`), against the
//! values that macro filled, which uproot 5.7 reads back the same, plus ROOT 6.38.04 oracle tests for
//! histogram and profile helpers (`find_bin`, `integral`, `mean`, `std_dev`, `rebin`, `errors_poisson`,
//! 2D/3D projections, and `Profile`/`Profile2D`/`Profile3D` accessors).

// Verbatim 17-digit ROOT 6.38.04 `std::setprecision(17)` oracle literals read back as the exact same `f64`.
#![allow(clippy::excessive_precision)]

use hep_root::{LocalFile, RootFile};

fn open() -> RootFile<LocalFile> {
    RootFile::open(
        LocalFile::open(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/vectors/histograms.root"
        ))
        .unwrap(),
    )
    .unwrap()
}

#[test]
fn a_top_level_th1d_with_flow_bins_and_weights() {
    let h = open().histogram_at("top").unwrap();
    assert_eq!(
        (h.class_name.as_str(), h.name.as_str(), h.title.as_str()),
        ("TH1D", "top", "a top-level TH1D")
    );
    assert_eq!((h.bins, h.x_min, h.x_max, h.edges.len()), (3, 0.0, 3.0, 0));
    assert_eq!(h.contents, [3.0, 1.0, 2.5, -1.0, 4.0]);
    assert_eq!(h.sumw2, [9.0, 1.0, 4.25, 1.0, 16.0]);
    assert_eq!(h.values(), [1.0, 2.5, -1.0]);
    assert_eq!(h.variances(), [1.0, 4.25, 1.0]);
    assert_eq!(h.entries, 6.0);
}

#[test]
fn one_bin_th1f_in_a_directory_with_its_sum_of_squared_weights() {
    let file = open();
    let h = file.histogram_at("binA/sig").unwrap();
    assert_eq!((h.class_name.as_str(), h.bins), ("TH1F", 1));
    assert_eq!(h.values(), [2.5]);
    assert_eq!(h.errors(), [3.25f64.sqrt()]);
    // A leading slash is ignored, as for trees.
    assert_eq!(file.histogram_at("/binA/sig").unwrap(), h);
}

#[test]
fn the_highest_cycle_is_read_and_older_cycles_stay_listed() {
    let file = open();
    assert_eq!(file.histogram_at("binA/bkg").unwrap().values(), [8.0]);
    let keys = file.directory_keys_at("binA").unwrap();
    let cycles: Vec<(&str, u16)> = keys.iter().map(|k| (k.name.as_str(), k.cycle)).collect();
    assert!(
        cycles.contains(&("bkg", 1))
            && cycles.contains(&("bkg", 2))
            && cycles.contains(&("sig", 1))
    );
    let older = keys
        .iter()
        .find(|k| k.name == "bkg" && k.cycle == 1)
        .unwrap();
    let h = file.histogram(older).unwrap();
    assert_eq!((h.values(), h.variances()), (&[7.0][..], vec![0.25]));
    assert_eq!(hep_root::file::latest_cycles(&keys).len(), 2);
}

#[test]
fn without_sumw2_the_error_is_poisson() {
    let h = open().histogram_at("binB/bkg").unwrap();
    assert_eq!((h.class_name.as_str(), h.sumw2.len()), ("TH1D", 0));
    assert_eq!((h.values(), h.errors()), (&[4.0][..], vec![2.0]));
}

#[test]
fn variable_bins_two_directories_down() {
    let h = open().histogram_at("outer/inner/var").unwrap();
    assert_eq!(
        (h.bins, h.edges.as_slice()),
        (4, &[0.0, 1.0, 3.0, 6.0, 10.0][..])
    );
    assert_eq!(h.values(), [1.0, 2.0, 3.0, 4.0]);
    assert_eq!(h.variances(), [1.0, 4.0, 9.0, 16.0]);
}

#[test]
fn missing_paths_and_other_classes_are_errors() {
    let file = open();
    assert!(file
        .histogram_at("binA/nothing")
        .unwrap_err()
        .to_string()
        .contains("binA/nothing"));
    assert!(file
        .histogram_at("nodir/sig")
        .unwrap_err()
        .to_string()
        .contains("no directory nodir"));
    assert!(file
        .histogram_at("binA")
        .unwrap_err()
        .to_string()
        .contains("TDirectory is not a one-dimensional histogram"));
    assert!(file
        .tree_at("top")
        .unwrap_err()
        .to_string()
        .contains("not a TTree"));
    assert_eq!(file.directory_keys_at("").unwrap().len(), file.keys().len());
}

#[test]
fn axis_bin_edges_guards_zero_bins_and_computes_uniform_edges() {
    use hep_root::Axis;
    // Axis::default() has bins == 0 and empty edges: must return empty vec (never divide by zero / NaN).
    assert!(Axis::default().bin_edges().is_empty());
    let uniform = Axis {
        bins: 4,
        min: 0.0,
        max: 2.0,
        ..Default::default()
    };
    assert_eq!(uniform.bin_edges(), vec![0.0, 0.5, 1.0, 1.5, 2.0]);
    let variable = Axis {
        bins: 2,
        edges: vec![0.0, 1.5, 4.0],
        ..Default::default()
    };
    assert_eq!(variable.bin_edges(), vec![0.0, 1.5, 4.0]);
}

fn open_objects() -> RootFile<LocalFile> {
    RootFile::open(
        LocalFile::open(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/vectors/objects.root"
        ))
        .unwrap(),
    )
    .unwrap()
}

fn open_analysis_objects() -> RootFile<LocalFile> {
    RootFile::open(
        LocalFile::open(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/vectors/analysis_objects.root"
        ))
        .unwrap(),
    )
    .unwrap()
}

fn assert_close(ours: f64, expected: f64, rel_tol: f64, what: &str) {
    let scale = ours.abs().max(expected.abs()).max(1.0);
    assert!(
        (ours - expected).abs() <= rel_tol * scale,
        "{what}: got {ours}, expected {expected} (diff {}, tol {})",
        (ours - expected).abs(),
        rel_tol * scale
    );
}

fn make_h1_uniform(
    name: &str,
    bins: usize,
    min: f64,
    max: f64,
    contents: Vec<f64>,
    sumw2: Vec<f64>,
) -> hep_root::Histogram1D {
    use hep_root::{Axis, BinErrorOption, Histogram1D};
    let x_axis = Axis {
        name: "xaxis".into(),
        bins,
        min,
        max,
        ..Default::default()
    };
    Histogram1D {
        class_name: "TH1D".into(),
        name: name.into(),
        title: name.into(),
        bins,
        x_min: min,
        x_max: max,
        edges: Vec::new(),
        entries: 0.0,
        contents,
        sumw2,
        x_axis,
        y_axis: Axis {
            name: "yaxis".into(),
            bins: 1,
            min: 0.0,
            max: 1.0,
            ..Default::default()
        },
        z_axis: Axis {
            name: "zaxis".into(),
            bins: 1,
            min: 0.0,
            max: 1.0,
            ..Default::default()
        },
        tsumw: 0.0,
        tsumw2: 0.0,
        tsumwx: 0.0,
        tsumwx2: 0.0,
        bin_error_option: BinErrorOption::Normal,
    }
}

#[test]
fn axis_and_histogram_find_bin_matches_root_find_fix_bin() {
    use hep_root::Axis;

    // Uniform [0, 3], 3 bins: matches ROOT 6.38.04 TAxis::FindFixBin exactly.
    let u = Axis {
        bins: 3,
        min: 0.0,
        max: 3.0,
        ..Default::default()
    };
    assert_eq!(u.find_bin(f64::NEG_INFINITY), 0);
    assert_eq!(u.find_bin(-1.0), 0);
    assert_eq!(u.find_bin(-1e-15), 0);
    assert_eq!(u.find_bin(0.0), 1);
    assert_eq!(u.find_bin(1e-15), 1);
    assert_eq!(u.find_bin(0.5), 1);
    assert_eq!(u.find_bin(1.0_f64.next_down()), 1);
    assert_eq!(u.find_bin(1.0), 2);
    assert_eq!(u.find_bin(2.0), 3);
    assert_eq!(u.find_bin(3.0_f64.next_down()), 3);
    assert_eq!(u.find_bin(3.0), 4);
    assert_eq!(u.find_bin(100.0), 4);
    assert_eq!(u.find_bin(f64::INFINITY), 4);
    // ROOT TAxis::FindFixBin routes NaN to the overflow bin (bins + 1).
    assert_eq!(u.find_bin(f64::NAN), 4);

    // Check bin edge/center/width helpers.
    assert_eq!(u.bin_center(0), None);
    assert_eq!(u.bin_center(1), Some(0.5));
    assert_eq!(u.bin_center(3), Some(2.5));
    assert_eq!(u.bin_center(4), None);
    assert_eq!(u.bin_low_edge(2), Some(1.0));
    assert_eq!(u.bin_up_edge(2), Some(2.0));
    assert_eq!(u.bin_width(2), Some(1.0));

    // Variable edges [0, 1, 3, 6, 10] from histograms.root:outer/inner/var.
    let var = open().histogram_at("outer/inner/var").unwrap();
    assert_eq!(var.find_bin(f64::NEG_INFINITY), 0);
    assert_eq!(var.find_bin(-0.1), 0);
    assert_eq!(var.find_bin(0.0), 1);
    assert_eq!(var.find_bin(1.0_f64.next_down()), 1);
    assert_eq!(var.find_bin(1.0), 2);
    assert_eq!(var.find_bin(2.5), 2);
    assert_eq!(var.find_bin(3.0_f64.next_down()), 2);
    assert_eq!(var.find_bin(3.0), 3);
    assert_eq!(var.find_bin(6.0), 4);
    assert_eq!(var.find_bin(10.0_f64.next_down()), 4);
    assert_eq!(var.find_bin(10.0), 5);
    assert_eq!(var.find_bin(10.1), 5);
    assert_eq!(var.find_bin(f64::INFINITY), 5);
    assert_eq!(var.find_bin(f64::NAN), 5);
    assert_eq!(var.x_axis.bin_center(2), Some(2.0));
    assert_eq!(var.x_axis.bin_width(4), Some(4.0));

    // Boundary precision check on non-power-of-two uniform axis (n=7 on [0, 1], [-10, 10]).
    let u7 = Axis {
        bins: 7,
        min: 0.0,
        max: 1.0,
        ..Default::default()
    };
    assert_eq!(u7.find_bin(1.0_f64.next_down()), 7);
    assert_eq!(u7.find_bin((1.0 / 7.0_f64).next_down()), 1);
    assert_eq!(u7.find_bin(1.0 / 7.0), 2);
    let sym = Axis {
        bins: 10,
        min: -10.0,
        max: 10.0,
        ..Default::default()
    };
    assert_eq!(sym.find_bin(10.0_f64.next_down()), 10);

    // Degenerate / hostile axes never panic or divide by zero.
    let empty = Axis::default();
    assert_eq!(empty.find_bin(-1.0), 0);
    assert_eq!(empty.find_bin(0.0), 1);
    assert_eq!(empty.find_bin(f64::NAN), 1);
    let huge = Axis {
        bins: 10,
        min: -1e308,
        max: 1e308,
        ..Default::default()
    };
    assert_eq!(huge.find_bin(0.0), 6);
    assert_eq!(huge.find_bin(9e307), 10);
    // Variable axis constructed without setting min/max fields explicitly.
    let var_no_minmax = Axis {
        bins: 2,
        edges: vec![-2.0, 0.5, 4.0],
        ..Default::default()
    };
    assert_eq!(var_no_minmax.find_bin(-3.0), 0);
    assert_eq!(var_no_minmax.find_bin(-2.0), 1);
    assert_eq!(var_no_minmax.find_bin(0.5), 2);
    assert_eq!(var_no_minmax.find_bin(4.0), 3);
}

#[test]
fn histogram1d_integral_and_error_matches_root() {
    // Weighted histogram `histograms.root:top`:
    // contents = [3.0, 1.0, 2.5, -1.0, 4.0], sumw2 = [9.0, 1.0, 4.25, 1.0, 16.0]
    let top = open().histogram_at("top").unwrap();
    assert_eq!(top.integral(1..=3), 2.5);
    assert_eq!(top.integral(0..=4), 9.5);
    assert_eq!(top.integral(0..=usize::MAX), 9.5);
    assert_eq!(top.integral(2..=3), 1.5);
    #[allow(clippy::reversed_empty_ranges)]
    {
        assert_eq!(top.integral(3..=2), 0.0);
        assert_eq!(top.integral_and_error(3..=2), (0.0, 0.0));
    }
    assert_eq!(top.integral(10..=20), 0.0);
    assert_eq!(top.integral_and_error(10..=20), (0.0, 0.0));

    let (val_in, err_in) = top.integral_and_error(1..=3);
    assert_eq!(val_in, 2.5);
    assert_close(err_in, 6.25f64.sqrt(), 1e-15, "top in-range err");
    let (val_all, err_all) = top.integral_and_error(0..=4);
    assert_eq!(val_all, 9.5);
    assert_close(err_all, 31.25f64.sqrt(), 1e-15, "top all-bins err");

    // Unweighted histogram `objects.root:h1/i` (no sumw2).
    let hi = open_objects().histogram_at("h1/i").unwrap();
    assert!(hi.sumw2.is_empty());
    let (v, e) = hi.integral_and_error(1..=hi.bins);
    assert_eq!(v, 12.0);
    assert_close(e, 12.0f64.sqrt(), 1e-15, "h1/i unweighted err");

    // Unweighted histogram with negative bin content uses |content| per bin (consistent with variances/errors).
    let neg = make_h1_uniform(
        "neg",
        3,
        0.0,
        3.0,
        vec![0.0, 5.0, -2.0, 4.0, 0.0],
        Vec::new(),
    );
    let (nv, ne) = neg.integral_and_error(1..=3);
    assert_eq!(nv, 7.0);
    assert_close(
        ne,
        (5.0 + 2.0 + 4.0_f64).sqrt(),
        1e-15,
        "unweighted neg bin |content|",
    );
    let (nv2, ne2) = neg.integral_and_error(2..=2);
    assert_eq!(nv2, -2.0);
    assert_close(
        ne2,
        2.0_f64.sqrt(),
        1e-15,
        "single negative bin matches errors()",
    );
}

#[test]
fn histogram1d_mean_and_std_dev_match_root_638() {
    // Verified directly against ROOT 6.38.04 TH1::GetMean / TH1::GetStdDev.
    let f_hist = open();
    let hist_oracles: [(&str, f64, f64); 5] = [
        ("top", 0.7, 0.0),
        ("binA/sig", 0.5, 0.0),
        ("binA/bkg", 0.5, 0.0), // SetBinContent (tsumw == 0, entries == 2) -> bin-center fallback
        ("binB/bkg", 0.5, 0.0),
        ("outer/inner/var", 5.25, 3.2345787979271736),
    ];
    for (path, mean, std_dev) in hist_oracles {
        let h = f_hist.histogram_at(path).unwrap();
        assert_close(
            h.mean(),
            mean,
            1e-13,
            &format!("histograms.root:{path} mean"),
        );
        assert_close(
            h.std_dev(),
            std_dev,
            1e-13,
            &format!("histograms.root:{path} std_dev"),
        );
    }

    let f_obj = open_objects();
    let obj_oracles: [(&str, f64, f64); 6] = [
        ("h1/c", 2.454225352112676, 0.41602973204906823),
        ("h1/s", 2.527173913043478, 1.2183250495151094),
        ("h1/i", 1.9583333333333333, 1.3339842161318434),
        ("h1/l", 1.5019569471624266, 0.0), // SetBinContent with huge int64 + negative variance
        ("h1/f", 2.527173913043478, 1.2183250495151094),
        ("h1/d", 0.29166666666666669, 0.61941953113827108),
    ];
    for (path, mean, std_dev) in obj_oracles {
        let h = f_obj.histogram_at(path).unwrap();
        assert_close(h.mean(), mean, 1e-13, &format!("objects.root:{path} mean"));
        assert_close(
            h.std_dev(),
            std_dev,
            1e-13,
            &format!("objects.root:{path} std_dev"),
        );
    }

    // Empty histogram -> (0.0, 0.0).
    let empty = make_h1_uniform("empty", 4, 0.0, 4.0, vec![0.0; 6], Vec::new());
    assert_eq!((empty.mean(), empty.std_dev()), (0.0, 0.0));

    // SetBinContent-style (tsumw == 0, entries > 0) with signed contents -> matches ROOT 6.38.04:
    // bins (2, -3, 0, 5) on [0, 4]: mean = 3.5, std_dev = sqrt(1.5) = 1.2247448713915889.
    let mut set_bin = make_h1_uniform(
        "set_bin",
        4,
        0.0,
        4.0,
        vec![0.0, 2.0, -3.0, 0.0, 5.0, 0.0],
        Vec::new(),
    );
    set_bin.entries = 3.0;
    assert_close(set_bin.mean(), 3.5, 1e-14, "set_bin mean");
    assert_close(
        set_bin.std_dev(),
        1.2247448713915889,
        1e-14,
        "set_bin std_dev",
    );

    // Negative total weight (-2 at 0.5, -2 at 2.5): mean = 1.5, std_dev = 1.0 (ROOT Case E).
    let mut neg_w = make_h1_uniform(
        "neg_w",
        4,
        0.0,
        4.0,
        vec![0.0, -2.0, 0.0, -2.0, 0.0, 0.0],
        vec![0.0, 4.0, 0.0, 4.0, 0.0, 0.0],
    );
    neg_w.entries = 2.0;
    neg_w.tsumw = -4.0;
    neg_w.tsumw2 = 8.0;
    neg_w.tsumwx = -6.0;
    neg_w.tsumwx2 = -13.0;
    assert_close(neg_w.mean(), 1.5, 1e-14, "neg_w mean");
    assert_close(neg_w.std_dev(), 1.0, 1e-14, "neg_w std_dev");
}

#[test]
fn histogram1d_rebin_matches_root_638() {
    // Variable-edge weighted histogram `histograms.root:outer/inner/var` (4 bins, edges [0,1,3,6,10]).
    let var = open().histogram_at("outer/inner/var").unwrap();
    // group = 1: identity.
    assert_eq!(var.rebin(1).unwrap(), var);
    // group = 2 (exact divider): edges [0, 3, 10], contents [0, 3, 7, 0], sumw2 [0, 5, 25, 0],
    // exact unbinned stats preserved!
    let var2 = var.rebin(2).unwrap();
    assert_eq!(var2.bins, 2);
    assert_eq!(var2.edges, vec![0.0, 3.0, 10.0]);
    assert_eq!(var2.x_axis.edges, vec![0.0, 3.0, 10.0]);
    assert_eq!((var2.x_min, var2.x_max), (0.0, 10.0));
    assert_eq!(var2.contents, vec![0.0, 3.0, 7.0, 0.0]);
    assert_eq!(var2.sumw2, vec![0.0, 5.0, 25.0, 0.0]);
    assert_eq!(var2.entries, 4.0);
    assert_close(var2.mean(), 5.25, 1e-14, "var rebin(2) mean");
    assert_close(
        var2.std_dev(),
        3.2345787979271736,
        1e-14,
        "var rebin(2) std_dev",
    );

    // group = 3 (non-exact divider): 1 bin [0, 6], bin 4 folded into overflow -> contents [0, 6, 4], sumw2 [0, 14, 16].
    let var3 = var.rebin(3).unwrap();
    assert_eq!(var3.bins, 1);
    assert_eq!(var3.edges, vec![0.0, 6.0]);
    assert_eq!((var3.x_min, var3.x_max), (0.0, 6.0));
    assert_eq!(var3.contents, vec![0.0, 6.0, 4.0]);
    assert_eq!(var3.sumw2, vec![0.0, 14.0, 16.0]);
    assert_eq!(var3.entries, 4.0);
    assert_eq!(
        [var3.tsumw, var3.tsumw2, var3.tsumwx, var3.tsumwx2],
        [6.0, 14.0, 18.0, 54.0]
    );
    assert_close(var3.mean(), 3.0, 1e-14, "var rebin(3) mean");
    assert_close(var3.std_dev(), 0.0, 1e-14, "var rebin(3) std_dev");

    // Uniform unweighted histogram `objects.root:h1/d` (5 bins on [-1.0, 1.5], has bin labels).
    let h1d = open_objects().histogram_at("h1/d").unwrap();
    assert!(!h1d.x_axis.labels.is_empty());
    assert_eq!(h1d.rebin(1).unwrap().x_axis.labels, h1d.x_axis.labels);
    let r2 = h1d.rebin(2).unwrap();
    assert_eq!(r2.bins, 2);
    assert!(r2.edges.is_empty());
    assert!(r2.x_axis.labels.is_empty());
    assert_close(r2.x_min, -1.0, 1e-15, "h1/d rebin(2) xmin");
    assert_close(r2.x_max, 1.0, 1e-15, "h1/d rebin(2) xmax");
    assert_eq!(r2.contents, vec![0.0, 1.0, 5.0, 9.0]);
    assert!(r2.sumw2.is_empty());
    assert_eq!(r2.entries, 15.0);
    assert_close(r2.tsumw, 6.0, 1e-14, "h1/d rebin(2) tsumw");
    assert_close(r2.tsumwx, 2.0, 1e-14, "h1/d rebin(2) tsumwx");
    assert_close(r2.tsumwx2, 1.5, 1e-14, "h1/d rebin(2) tsumwx2");
    assert_close(r2.mean(), 1.0 / 3.0, 1e-14, "h1/d rebin(2) mean");
    assert_close(
        r2.std_dev(),
        0.37267799624996495,
        1e-14,
        "h1/d rebin(2) std_dev",
    );

    let r3 = h1d.rebin(3).unwrap();
    assert_eq!(r3.bins, 1);
    assert_close(r3.x_min, -1.0, 1e-15, "h1/d rebin(3) xmin");
    assert_close(r3.x_max, 0.5, 1e-15, "h1/d rebin(3) xmax");
    assert_eq!(r3.contents, vec![0.0, 3.0, 12.0]);
    assert_close(r3.mean(), -0.25, 1e-14, "h1/d rebin(3) mean");
    assert_close(r3.std_dev(), 0.0, 1e-14, "h1/d rebin(3) std_dev");

    // Uniform 5-bin weighted histogram with non-zero underflow & overflow (exact ROOT probe case `uni5_w`).
    let mut uni5 = make_h1_uniform(
        "uni5",
        5,
        0.0,
        5.0,
        vec![1.5, 3.0, 3.0, 4.0, 5.0, 6.0, 2.5],
        vec![2.25, 5.0, 9.0, 16.0, 25.0, 36.0, 6.25],
    );
    uni5.entries = 8.0;
    uni5.tsumw = 21.0;
    uni5.tsumw2 = 91.0;
    uni5.tsumwx = 61.9;
    uni5.tsumwx2 = 232.17;

    let u2 = uni5.rebin(2).unwrap();
    assert_eq!(u2.contents, vec![1.5, 6.0, 9.0, 8.5]);
    assert_eq!(u2.sumw2, vec![2.25, 14.0, 41.0, 42.25]);
    assert_eq!(
        [u2.tsumw, u2.tsumw2, u2.tsumwx, u2.tsumwx2],
        [15.0, 55.0, 33.0, 87.0]
    );
    // Total integral across all bins (including flow) is conserved!
    assert_eq!(u2.integral(0..=3), uni5.integral(0..=6));

    let u5 = uni5.rebin(5).unwrap();
    assert_eq!(u5.contents, vec![1.5, 21.0, 2.5]);
    assert_eq!(u5.sumw2, vec![2.25, 91.0, 6.25]);
    assert_eq!(
        [u5.tsumw, u5.tsumw2, u5.tsumwx, u5.tsumwx2],
        [21.0, 91.0, 61.9, 232.17]
    );

    // Invalid group / malformed histogram must return Err (never panic).
    assert!(var.rebin(0).is_err());
    assert!(var.rebin(5).is_err());
    let mut bad = var.clone();
    bad.contents.pop();
    assert!(bad.rebin(2).is_err());
}

#[test]
fn histogram1d_errors_poisson_matches_root_kpoisson_and_kpoisson2() {
    // ROOT 6.38.04 TH1::kPoisson (level = 0.682689492) oracle table.
    let counts = vec![
        0.0,
        1.0,
        2.0,
        3.0,
        5.0,
        10.0,
        25.0,
        100.0,
        1000.0,
        10_000.0,
        100_000.0,
        1_000_000.0,
        0.4,
        0.6,
        2.4,
        2.6,
        -1.0,
    ];
    let mut full_contents = vec![0.0];
    full_contents.extend_from_slice(&counts);
    full_contents.push(0.0);
    let h = make_h1_uniform(
        "pois",
        counts.len(),
        0.0,
        counts.len() as f64,
        full_contents,
        Vec::new(),
    );

    let kpoisson_oracle: [(f64, f64); 17] = [
        (0.0, 1.8410216445772387),
        (0.82724622089508171, 2.2995265585528952),
        (1.2918145599845221, 2.6378596227967472),
        (1.6327046858217751, 2.9181858321458591),
        (2.1596911439740243, 3.3824726512784409),
        (3.1086944386636226, 4.2669497598913146),
        (4.9663346659884802, 6.0665891714935896),
        (9.9832548202457758, 11.033360938117497),
        (31.617498584672376, 32.633323465688591),
        (99.99833256025704, 101.00333399898955),
        (316.22723881974525, 317.22882009093883),
        (999.99983371817507, 1001.0003330106847),
        (0.0, 1.4410216445772388),
        (0.0, 1.2410216445772386),
        (1.691814559984522, 2.2378596227967473),
        (1.8918145599845222, 2.0378596227967471),
        (1.0, 1.0),
    ];
    let got_p1 = h.errors_poisson(0.682689492);
    assert_eq!(got_p1.len(), counts.len());
    for (i, (&(lo, up), &(elo, eup))) in got_p1.iter().zip(kpoisson_oracle.iter()).enumerate() {
        // ROOT's Cephes `igami` stops at ~5e-14 * n in the quantile, which scales by sqrt(n) in `n - q`.
        let tol = if counts[i] >= 1e5 {
            1e-9
        } else if counts[i] >= 1e4 {
            1e-11
        } else {
            1e-12
        };
        assert_close(
            lo,
            elo,
            tol,
            &format!("kPoisson bin {i} (c={}) low", counts[i]),
        );
        assert_close(
            up,
            eup,
            tol,
            &format!("kPoisson bin {i} (c={}) up", counts[i]),
        );
    }

    // ROOT 6.38.04 TH1::kPoisson2 (level = 0.95) oracle on first 9 integer counts.
    let kpoisson2_oracle: [(f64, f64); 9] = [
        (0.0, 3.6888794541139358),
        (0.97468219201571016, 4.5716433909388989),
        (1.7577907214560349, 5.2246876677239609),
        (2.3813278771043986, 5.7672730697423269),
        (3.3765136098815791, 6.6683320793226706),
        (5.2046113038675674, 8.3903560420177783),
        (8.8213181521706652, 11.904931697530373),
        (18.636008749076808, 21.626793792426582),
        (61.026981592310221, 63.952136016297572),
    ];
    let got_p2 = h.errors_poisson(0.95);
    for (i, (&(lo, up), &(elo, eup))) in got_p2.iter().zip(kpoisson2_oracle.iter()).enumerate() {
        assert_close(
            lo,
            elo,
            1e-11,
            &format!("kPoisson2 bin {i} (c={}) low", counts[i]),
        );
        assert_close(
            up,
            eup,
            1e-11,
            &format!("kPoisson2 bin {i} (c={}) up", counts[i]),
        );
    }

    // Also verify 90% and 99% confidence levels at n = 0 and n = 3 against ROOT 6.38.04.
    let p90 = h.errors_poisson(0.90);
    assert_close(p90[0].1, 2.9957322735539913, 1e-13, "90% n=0 up");
    assert_close(p90[3].0, 2.1823085528360462, 1e-12, "90% n=3 low");
    assert_close(p90[3].1, 4.753656527932729, 1e-12, "90% n=3 up");
    let p99 = h.errors_poisson(0.99);
    assert_close(p99[0].1, 5.2983173665480363, 1e-13, "99% n=0 up");
    assert_close(p99[3].0, 2.6621366112722664, 1e-12, "99% n=3 low");
    assert_close(p99[3].1, 7.9774774953297634, 1e-12, "99% n=3 up");

    // Huge TH1L count (2^53) from objects.root:h1/l completes in O(1) without cancellation.
    let h1l = open_objects().histogram_at("h1/l").unwrap();
    let e_l = h1l.errors_poisson(0.682689492);
    assert_eq!(e_l.len(), h1l.bins);
    let sqrt_2_53 = (9007199254740992.0_f64).sqrt();
    assert_close(e_l[0].0, sqrt_2_53, 1e-6, "TH1L 2^53 low err");
    assert_close(e_l[0].1, sqrt_2_53, 1e-6, "TH1L 2^53 up err");

    // Hostile / edge inputs (NaN, inf, invalid levels).
    let edge = make_h1_uniform(
        "edge",
        3,
        0.0,
        3.0,
        vec![0.0, f64::NAN, f64::INFINITY, 5.0, 0.0],
        Vec::new(),
    );
    let e_ok = edge.errors_poisson(0.682689492);
    assert!(e_ok[0].0.is_nan() && e_ok[0].1.is_nan());
    assert!(e_ok[1].0.is_nan() && e_ok[1].1.is_nan());
    assert!(e_ok[2].0.is_finite() && e_ok[2].1.is_finite());
    let e_full = edge.errors_poisson(1.0);
    assert_eq!(e_full[2], (5.0, f64::INFINITY));
    for bad_level in [-0.1, 1.1, f64::NAN, f64::INFINITY] {
        let out = edge.errors_poisson(bad_level);
        assert!(out.iter().all(|(lo, up)| lo.is_nan() && up.is_nan()));
    }
}

#[test]
fn histogram2d_find_bin_integral_and_projections_match_root_638() {
    let f = open_objects();
    // Weighted TH2F with variable y-axis [0, 1, 3, 4.5] and uniform x-axis [0, 3] (3 bins).
    let h2f = f.histogram2d_at("h2/f").unwrap();
    assert_eq!(h2f.find_bin(2.5, 2.3), (3, 2));
    assert_eq!(h2f.find_bin(-0.1, 4.5), (0, 4));
    assert_eq!(h2f.find_bin(f64::NAN, 0.0), (4, 1));

    // Integrals & errors vs ROOT 6.38.04 TH2::IntegralAndError.
    let (v_in, e_in) = h2f.integral_and_error(1..=3, 1..=3);
    assert_eq!(v_in, 57.0);
    assert_eq!(h2f.integral(1..=3, 1..=3), 57.0);
    assert_close(e_in, 15.795568998931314, 1e-13, "h2/f in-range err");
    let (v_all, e_all) = h2f.integral_and_error(0..=4, 0..=4);
    assert_eq!(v_all, 116.0);
    assert_close(e_all, 23.302360395462088, 1e-13, "h2/f all-bins err");
    let (v_sub, e_sub) = h2f.integral_and_error(2..=3, 1..=2);
    assert_eq!(v_sub, 29.0);
    assert_close(e_sub, 12.062338081814818, 1e-13, "h2/f sub-range err");
    #[allow(clippy::reversed_empty_ranges)]
    {
        assert_eq!(h2f.integral_and_error(3..=1, 1..=3), (0.0, 0.0));
    }
    assert_eq!(h2f.integral_and_error(10..=20, 1..=3), (0.0, 0.0));

    // ProjectionX(1..=3) — exact in-range y bins preserve unbinned x stats.
    let px1 = h2f.projection_x(1..=3);
    assert_eq!(px1.contents, vec![8.0, 23.5, 8.0, 25.5, 24.0]);
    assert_eq!(px1.sumw2, vec![17.0, 83.75, 32.5, 133.25, 145.0]);
    assert_close(
        px1.entries,
        13.022044088176353,
        1e-13,
        "h2/f px(1..3) entries",
    );
    assert_close(px1.tsumw, 57.0, 1e-13, "h2/f px(1..3) tsumw");
    assert_close(px1.tsumw2, 249.5, 1e-13, "h2/f px(1..3) tsumw2");
    assert_close(px1.tsumwx, 87.5, 1e-13, "h2/f px(1..3) tsumwx");
    assert_close(px1.tsumwx2, 183.25, 1e-13, "h2/f px(1..3) tsumwx2");
    assert_close(px1.mean(), 1.5350877192982457, 1e-13, "h2/f px(1..3) mean");
    assert_close(
        px1.std_dev(),
        0.92650848607093972,
        1e-13,
        "h2/f px(1..3) std_dev",
    );

    // ProjectionX(0..=4) — includes y flow bins -> bin-center stats.
    let px0 = h2f.projection_x(0..=4);
    assert_eq!(px0.contents, vec![8.0, 26.0, 16.0, 42.0, 24.0]);
    assert_eq!(px0.sumw2, vec![17.0, 90.0, 65.0, 226.0, 145.0]);
    assert_close(
        px0.entries,
        18.519685039370074,
        1e-13,
        "h2/f px(0..4) entries",
    );
    assert_close(px0.mean(), 1.6904761904761905, 1e-13, "h2/f px(0..4) mean");
    assert_close(
        px0.std_dev(),
        0.87934215774378044,
        1e-13,
        "h2/f px(0..4) std_dev",
    );

    // ProjectionX(2..=3) — sub-range.
    let px2 = h2f.projection_x(2..=3);
    assert_eq!(px2.contents, vec![4.0, 13.0, 8.0, 21.0, 12.0]);
    assert_eq!(px2.sumw2, vec![8.5, 45.0, 32.5, 113.0, 72.5]);
    assert_close(
        px2.entries,
        9.2598425196850389,
        1e-13,
        "h2/f px(2..3) entries",
    );

    // ProjectionY preserves variable y-axis edges, title, and labels.
    let py1 = h2f.projection_y(1..=3);
    assert_eq!(py1.edges, vec![0.0, 1.0, 3.0, 4.5]);
    assert_eq!(py1.x_axis.title, "y of f");
    assert_eq!(py1.x_axis.label(2), Some("middle"));
    assert_eq!(py1.contents, vec![27.0, 15.0, 27.0, 15.0, 0.0]);
    assert_eq!(py1.sumw2, vec![131.5, 59.0, 131.5, 59.0, 0.0]);
    assert_close(
        py1.entries,
        13.022044088176353,
        1e-13,
        "h2/f py(1..3) entries",
    );
    assert_close(py1.mean(), 2.3, 1e-13, "h2/f py(1..3) mean");
    assert_close(
        py1.std_dev(),
        1.0156667501540166,
        1e-13,
        "h2/f py(1..3) std_dev",
    );

    let py0 = h2f.projection_y(0..=4);
    assert_eq!(py0.contents, vec![27.0, 31.0, 27.0, 31.0, 0.0]);
    assert_eq!(py0.sumw2, vec![131.5, 140.0, 131.5, 140.0, 0.0]);
    assert_close(
        py0.entries,
        19.249088699878492,
        1e-13,
        "h2/f py(0..4) entries",
    );
    assert_close(py0.mean(), 2.0870786516853932, 1e-13, "h2/f py(0..4) mean");
    assert_close(
        py0.std_dev(),
        1.357511936129941,
        1e-13,
        "h2/f py(0..4) std_dev",
    );

    let py2 = h2f.projection_y(2..=2);
    assert_eq!(py2.contents, vec![8.0, 0.0, 8.0, 0.0, 0.0]);
    assert_close(
        py2.entries,
        1.9692307692307693,
        1e-13,
        "h2/f py(2..2) entries",
    );
    assert_close(py2.mean(), 2.0, 1e-13, "h2/f py(2..2) mean");
    assert_close(py2.std_dev(), 0.0, 1e-13, "h2/f py(2..2) std_dev");

    // Unweighted TH2I: sumw2 stays empty and entries is sum over all cells of the projection.
    let h2i = f.histogram2d_at("h2/i").unwrap();
    let ipx1 = h2i.projection_x(1..=3);
    assert!(ipx1.sumw2.is_empty());
    assert_eq!(ipx1.contents, vec![4.0, 7.0, 2.0, 5.0, 4.0]);
    assert_eq!(ipx1.entries, 22.0);
    assert_close(ipx1.mean(), 1.3571428571428572, 1e-13, "h2/i px(1..3) mean");
    assert_close(
        ipx1.std_dev(),
        0.91473203391897817,
        1e-13,
        "h2/i px(1..3) std_dev",
    );

    let ipy1 = h2i.projection_y(1..=3);
    assert!(ipy1.sumw2.is_empty());
    assert_eq!(ipy1.contents, vec![6.0, 4.0, 6.0, 4.0, 0.0]);
    assert_eq!(ipy1.entries, 20.0);
    assert_close(ipy1.mean(), 2.3, 1e-13, "h2/i py(1..3) mean");
    assert_close(
        ipy1.std_dev(),
        1.0583005244258361,
        1e-13,
        "h2/i py(1..3) std_dev",
    );

    let ipx0 = h2i.projection_x(0..=4);
    assert_eq!(ipx0.contents, vec![4.0, 8.0, 4.0, 8.0, 4.0]);
    assert_eq!(ipx0.entries, 28.0);
    assert_close(ipx0.mean(), 1.5, 1e-13, "h2/i px(0..4) mean");
    assert_close(
        ipx0.std_dev(),
        0.89442719099991574,
        1e-13,
        "h2/i px(0..4) std_dev",
    );

    // Empty projection range yields zeroed histogram with 0 entries.
    #[allow(clippy::reversed_empty_ranges)]
    let empty_px = h2f.projection_x(3..=1);
    assert_eq!(empty_px.contents, vec![0.0; 5]);
    assert_eq!(empty_px.entries, 0.0);
    assert_eq!((empty_px.mean(), empty_px.std_dev()), (0.0, 0.0));
}

#[test]
fn histogram3d_find_bin_integral_and_projections_match_root_638() {
    let h3d = open_objects().histogram3d_at("h3/d").unwrap();
    // x: 2 bins [0, 2], y: 3 bins [0, 3], z: 2 variable bins [0, 1.5, 4.0].
    assert_eq!(h3d.find_bin(0.5, 1.5, 0.7), (1, 2, 1));
    assert_eq!(h3d.find_bin(-1.0, 3.0, f64::NAN), (0, 4, 3));

    let (v_in, e_in) = h3d.integral_and_error(1..=2, 1..=3, 1..=2);
    assert_eq!(v_in, 46.5);
    assert_eq!(h3d.integral(1..=2, 1..=3, 1..=2), 46.5);
    assert_close(e_in, 11.667261889578034, 1e-13, "h3/d in-range err");
    let (v_all, e_all) = h3d.integral_and_error(0..=3, 0..=4, 0..=3);
    assert_eq!(v_all, 164.75);
    assert_close(e_all, 21.364397955477237, 1e-13, "h3/d all-bins err");

    // 1D projections vs ROOT 6.38.04 TH3::Project3D.
    let px_in = h3d.projection_x(1..=3, 1..=2);
    assert_eq!(px_in.contents, vec![23.25, 23.25, 23.25, 23.25]);
    assert_eq!(px_in.sumw2, vec![68.0625, 68.0625, 68.0625, 68.0625]);
    assert_close(
        px_in.entries,
        15.884297520661157,
        1e-13,
        "h3/d x inrange entries",
    );
    assert_close(px_in.mean(), 1.0, 1e-13, "h3/d x inrange mean");
    assert_close(px_in.std_dev(), 0.5, 1e-13, "h3/d x inrange std_dev");

    let px_all = h3d.projection_x(0..=4, 0..=3);
    assert_eq!(px_all.contents, vec![39.75, 44.25, 41.0, 39.75]);
    assert_eq!(px_all.sumw2, vec![107.6875, 127.8125, 113.25, 107.6875]);
    assert_close(
        px_all.entries,
        30.148042520093334,
        1e-13,
        "h3/d x all entries",
    );
    assert_close(px_all.mean(), 0.98093841642228741, 1e-13, "h3/d x all mean");
    assert_close(
        px_all.std_dev(),
        0.4996365239166467,
        1e-13,
        "h3/d x all std_dev",
    );

    let py_in = h3d.projection_y(1..=2, 1..=2);
    assert_eq!(py_in.contents, vec![17.5, 14.5, 14.5, 17.5, 14.5]);
    assert_eq!(py_in.sumw2, vec![56.375, 41.875, 37.875, 56.375, 41.875]);
    assert_close(
        py_in.mean(),
        1.564516129032258,
        1e-13,
        "h3/d y inrange mean",
    );
    assert_close(
        py_in.std_dev(),
        0.8270487966894372,
        1e-13,
        "h3/d y inrange std_dev",
    );

    let pz_in = h3d.projection_z(1..=2, 1..=3);
    assert_eq!(pz_in.edges, vec![0.0, 1.5, 4.0]);
    assert_eq!(pz_in.x_axis.label(1), Some("low"));
    assert_eq!(pz_in.contents, vec![3.5, 9.5, 37.0, 0.0]);
    assert_eq!(pz_in.sumw2, vec![3.375, 16.375, 119.75, 0.0]);
    // Full in-range x/y preserves exact stored unbinned z moments from h3/d.
    assert_close(
        pz_in.tsumwx,
        h3d.tsumwz,
        1e-13,
        "h3/d z inrange exact tsumwz",
    );
    assert_close(
        pz_in.tsumwx2,
        h3d.tsumwz2,
        1e-13,
        "h3/d z inrange exact tsumwz2",
    );

    // 2D projections: project_xy / project_xz / project_yz.
    let pxy = h3d.project_xy(1..=2);
    assert_eq!((pxy.x_axis.bins, pxy.y_axis.bins), (2, 3));
    assert_close(
        pxy.entries,
        15.884297520661157,
        1e-13,
        "h3/d project_xy entries",
    );
    assert_eq!(
        [
            pxy.tsumw,
            pxy.tsumw2,
            pxy.tsumwx,
            pxy.tsumwx2,
            pxy.tsumwy,
            pxy.tsumwy2,
            pxy.tsumwxy
        ],
        [46.5, 136.125, 46.5, 58.125, 72.75, 145.625, 74.25]
    );
    assert_eq!(pxy.contents[pxy.cell(1, 1).unwrap()], 8.75);
    assert_eq!(pxy.sumw2[pxy.cell(1, 1).unwrap()], 30.1875);
    assert_eq!(pxy.contents[pxy.cell(2, 1).unwrap()], 5.75);
    assert_eq!(pxy.sumw2[pxy.cell(2, 1).unwrap()], 11.6875);
    // Chaining 3D -> 2D -> 1D matches direct 3D -> 1D projection!
    assert_eq!(pxy.projection_x(1..=3).contents, px_in.contents);
    assert_eq!(pxy.projection_x(1..=3).sumw2, px_in.sumw2);
    assert_eq!(pxy.projection_y(1..=2).contents, py_in.contents);

    let pxz = h3d.project_xz(1..=3);
    assert_eq!((pxz.x_axis.bins, pxz.y_axis.bins), (2, 2));
    assert_eq!(pxz.y_axis.edges, vec![0.0, 1.5, 4.0]);
    assert_eq!(pxz.projection_x(1..=2).contents, px_in.contents);
    assert_eq!(pxz.projection_y(1..=2).contents, pz_in.contents);
    assert_close(pxz.tsumwxy, h3d.tsumwxz, 1e-13, "project_xz exact tsumwxz");

    let pyz = h3d.project_yz(1..=2);
    assert_eq!((pyz.x_axis.bins, pyz.y_axis.bins), (3, 2));
    assert_eq!(pyz.projection_x(1..=2).contents, py_in.contents);
    assert_eq!(pyz.projection_y(1..=3).contents, pz_in.contents);
    assert_close(pyz.tsumwxy, h3d.tsumwyz, 1e-13, "project_yz exact tsumwyz");
}

#[test]
fn profile_1d_2d_3d_helpers_match_root_638() {
    let f_obj = open_objects();
    // 1D Profile
    let p1 = f_obj.profile_at("profiles/i").unwrap();
    let ix = p1.find_bin(p1.histogram.x_axis.bin_center(3).unwrap());
    assert_eq!(ix, 3);
    assert_eq!(p1.bin_value(3), 4.0);
    assert_close(
        p1.bin_error(3),
        1.0 / 36.0_f64.sqrt(),
        1e-14,
        "profile1d bin 3 error",
    );
    assert_eq!(p1.bin_entries(3), 3.0);
    assert_eq!(p1.bin_effective_entries(3), 3.0);
    // Out-of-bounds returns 0.0 cleanly (never panics).
    assert_eq!(
        (
            p1.bin_value(999),
            p1.bin_error(999),
            p1.bin_entries(999),
            p1.bin_effective_entries(999)
        ),
        (0.0, 0.0, 0.0, 0.0)
    );

    // 2D Profile vs ROOT 6.38.04 oracle (`objects.root:profiles2d/mean_w`).
    let p2 = f_obj.profile2d_at("profiles2d/mean_w").unwrap();
    let p2_oracles: [(usize, usize, usize, f64, f64, f64, f64); 6] = [
        (1, 0, 1, 1.35, 0.17449928366615108, 2.5, 1.7241379310344827),
        (
            2,
            0,
            2,
            2.6666666666666665,
            0.23240556292613274,
            6.0,
            2.5714285714285716,
        ),
        (1, 2, 11, 5.0, 0.0, 5.25, 2.4636871508379889),
        (
            3,
            2,
            13,
            2.3214285714285716,
            0.17618670050848814,
            3.5,
            1.8490566037735849,
        ),
        (
            2,
            3,
            17,
            -0.1111111111111111,
            0.22187902167421517,
            9.0,
            4.2631578947368425,
        ),
        (
            3,
            3,
            18,
            1.390625,
            0.37508772777555921,
            8.0,
            3.4133333333333336,
        ),
    ];
    for (ix, iy, cell, val, err, ent, eff) in p2_oracles {
        assert_eq!(p2.cell(ix, iy), Some(cell));
        assert_close(
            p2.bin_value(ix, iy),
            val,
            1e-13,
            &format!("p2({ix},{iy}) val"),
        );
        assert_close(
            p2.bin_error(ix, iy),
            err,
            1e-13,
            &format!("p2({ix},{iy}) err"),
        );
        assert_close(
            p2.bin_entries(ix, iy),
            ent,
            1e-13,
            &format!("p2({ix},{iy}) ent"),
        );
        assert_close(
            p2.bin_effective_entries(ix, iy),
            eff,
            1e-13,
            &format!("p2({ix},{iy}) eff"),
        );
    }
    let cx = p2.histogram.x_axis.bin_center(2).unwrap();
    let cy = p2.histogram.y_axis.bin_center(3).unwrap();
    assert_eq!(p2.find_bin(cx, cy), (2, 3));
    assert_eq!(p2.cell(99, 0), None);
    assert_eq!(
        (
            p2.bin_value(99, 0),
            p2.bin_error(99, 0),
            p2.bin_entries(99, 0),
            p2.bin_effective_entries(99, 0)
        ),
        (0.0, 0.0, 0.0, 0.0)
    );

    // 3D Profile vs ROOT 6.38.04 oracle (`analysis_objects.root:profiles3d/*`, all 4 modes).
    let f_ao = open_analysis_objects();
    let p3_mean = f_ao.profile3d_at("profiles3d/mean").unwrap();
    assert_eq!(p3_mean.find_bin(1.5, 1.5, 0.5), (2, 2, 1));
    assert_eq!(p3_mean.cell(2, 2, 1), Some(26));
    assert_close(
        p3_mean.bin_value(2, 2, 1),
        3.0,
        1e-14,
        "p3 mean (2,2,1) val",
    );
    assert_close(
        p3_mean.bin_error(2, 2, 1),
        0.35355339059327373,
        1e-14,
        "p3 mean (2,2,1) err",
    );
    assert_eq!(p3_mean.bin_entries(2, 2, 1), 2.0);
    assert_eq!(p3_mean.bin_effective_entries(2, 2, 1), 2.0);

    let p3_sw = f_ao.profile3d_at("profiles3d/s_w").unwrap();
    assert_close(p3_sw.bin_value(2, 2, 1), 3.1, 1e-14, "p3 s_w (2,2,1) val");
    assert_close(
        p3_sw.bin_error(2, 2, 1),
        0.48989794855663471,
        1e-13,
        "p3 s_w (2,2,1) err",
    );
    assert_close(p3_sw.bin_entries(2, 2, 1), 2.5, 1e-14, "p3 s_w (2,2,1) ent");
    assert_close(
        p3_sw.bin_effective_entries(2, 2, 1),
        1.9230769230769231,
        1e-14,
        "p3 s_w (2,2,1) eff",
    );

    let p3_i = f_ao.profile3d_at("profiles3d/i").unwrap();
    assert_close(p3_i.bin_value(2, 1, 1), 2.75, 1e-14, "p3 i (2,1,1) val");
    assert_close(
        p3_i.bin_error(2, 1, 1),
        0.28867513459481292,
        1e-14,
        "p3 i (2,1,1) err",
    );

    let p3_gw = f_ao.profile3d_at("profiles3d/g_w").unwrap();
    assert_close(p3_gw.bin_value(1, 2, 2), 3.625, 1e-14, "p3 g_w (1,2,2) val");
    assert_close(
        p3_gw.bin_error(1, 2, 2),
        0.70710678118654746,
        1e-14,
        "p3 g_w (1,2,2) err",
    );
    assert_close(
        p3_gw.bin_effective_entries(1, 2, 2),
        1.8823529411764706,
        1e-14,
        "p3 g_w (1,2,2) eff",
    );

    assert_eq!(p3_mean.cell(99, 1, 1), None);
    assert_eq!(
        (
            p3_mean.bin_value(99, 1, 1),
            p3_mean.bin_error(99, 1, 1),
            p3_mean.bin_entries(99, 1, 1),
            p3_mean.bin_effective_entries(99, 1, 1),
        ),
        (0.0, 0.0, 0.0, 0.0)
    );
    // NaN coordinates route to overflow bin (n + 1) cleanly without panicking.
    assert_eq!(p1.find_bin(f64::NAN), p1.histogram.bins + 1);
    assert_eq!(
        p2.find_bin(f64::NAN, f64::NEG_INFINITY),
        (p2.histogram.x_axis.bins + 1, 0)
    );
    assert_eq!(
        p3_mean.find_bin(f64::NEG_INFINITY, f64::NAN, f64::INFINITY),
        (
            0,
            p3_mean.histogram.y_axis.bins + 1,
            p3_mean.histogram.z_axis.bins + 1
        )
    );
}

#[test]
fn hostile_and_degenerate_inputs_never_panic() {
    use hep_root::{Axis, BinErrorOption, Histogram2D, Histogram3D};

    // Degenerate / reversed / NaN axes.
    for axis in [
        Axis {
            bins: 0,
            min: 0.0,
            max: 0.0,
            ..Default::default()
        },
        Axis {
            bins: 5,
            min: 10.0,
            max: 2.0,
            ..Default::default()
        },
        Axis {
            bins: 5,
            min: f64::NAN,
            max: 1.0,
            ..Default::default()
        },
        Axis {
            bins: 5,
            min: 0.0,
            max: f64::NAN,
            ..Default::default()
        },
        Axis {
            bins: 5,
            min: f64::NEG_INFINITY,
            max: f64::INFINITY,
            ..Default::default()
        },
        Axis {
            bins: 3,
            edges: vec![1.0],
            ..Default::default()
        },
    ] {
        for x in [f64::NEG_INFINITY, -1.0, 0.0, 5.0, f64::INFINITY, f64::NAN] {
            let _ = axis.find_bin(x);
        }
        let _ = axis.bin_center(0);
        let _ = axis.bin_center(1);
        let _ = axis.bin_low_edge(1);
        let _ = axis.bin_up_edge(1);
        let _ = axis.bin_width(1);
    }

    // Malformed Histogram1D: rebin returns Err, errors_poisson/integral/mean/std_dev never panic.
    let mut bad_h1 = make_h1_uniform("bad", 0, 0.0, 1.0, Vec::new(), Vec::new());
    assert!(bad_h1.rebin(1).is_err());
    assert_eq!(bad_h1.integral(0..=usize::MAX), 0.0);
    assert_eq!(bad_h1.integral_and_error(0..=usize::MAX), (0.0, 0.0));
    assert_eq!((bad_h1.mean(), bad_h1.std_dev()), (0.0, 0.0));
    assert!(bad_h1.errors_poisson(0.682689492).is_empty());

    bad_h1.bins = usize::MAX;
    assert!(bad_h1.rebin(1).is_err());
    assert!(bad_h1.errors_poisson(0.682689492).is_empty());

    // Extreme Poisson confidence levels (very close to 0 and 1) and negative sumw2 never panic or hang.
    let mut odd_h1 = make_h1_uniform(
        "odd",
        2,
        0.0,
        2.0,
        vec![0.0, 1.0, 50_000.0, 0.0],
        vec![0.0, -1.0, -2.0, 0.0],
    );
    assert_eq!(odd_h1.integral_and_error(1..=2), (50_001.0, 0.0));
    let extreme = odd_h1.errors_poisson(1.0 - 1e-12);
    assert!(extreme
        .iter()
        .all(|(lo, up)| lo.is_finite() && up.is_finite() && *lo >= 0.0 && *up > 0.0));
    odd_h1.sumw2.clear();
    let zero_level = odd_h1.errors_poisson(0.0);
    assert!(zero_level
        .iter()
        .all(|(lo, up)| lo.is_finite() && up.is_finite() && *lo >= 0.0 && *up >= 0.0));

    // Empty / degenerate Histogram2D and Histogram3D projections and integrals never panic.
    let empty_h2 = Histogram2D {
        class_name: "TH2D".into(),
        name: "e2".into(),
        title: String::new(),
        x_axis: Axis::default(),
        y_axis: Axis::default(),
        z_axis: Axis::default(),
        entries: 0.0,
        contents: Vec::new(),
        sumw2: Vec::new(),
        tsumw: 0.0,
        tsumw2: 0.0,
        tsumwx: 0.0,
        tsumwx2: 0.0,
        tsumwy: 0.0,
        tsumwy2: 0.0,
        tsumwxy: 0.0,
        bin_error_option: BinErrorOption::Normal,
    };
    assert_eq!(
        empty_h2.integral_and_error(0..=usize::MAX, 0..=usize::MAX),
        (0.0, 0.0)
    );
    assert_eq!(empty_h2.projection_x(0..=usize::MAX).bins, 0);
    assert_eq!(empty_h2.projection_y(0..=usize::MAX).bins, 0);

    let empty_h3 = Histogram3D {
        class_name: "TH3D".into(),
        name: "e3".into(),
        title: String::new(),
        x_axis: Axis::default(),
        y_axis: Axis::default(),
        z_axis: Axis::default(),
        entries: 0.0,
        contents: Vec::new(),
        sumw2: Vec::new(),
        tsumw: 0.0,
        tsumw2: 0.0,
        tsumwx: 0.0,
        tsumwx2: 0.0,
        tsumwy: 0.0,
        tsumwy2: 0.0,
        tsumwxy: 0.0,
        tsumwz: 0.0,
        tsumwz2: 0.0,
        tsumwxz: 0.0,
        tsumwyz: 0.0,
        bin_error_option: BinErrorOption::Normal,
    };
    assert_eq!(
        empty_h3.integral_and_error(0..=usize::MAX, 0..=usize::MAX, 0..=usize::MAX),
        (0.0, 0.0)
    );
    assert_eq!(empty_h3.projection_x(0..=1, 0..=1).bins, 0);
    assert_eq!(empty_h3.projection_y(0..=1, 0..=1).bins, 0);
    assert_eq!(empty_h3.projection_z(0..=1, 0..=1).bins, 0);
    assert_eq!(empty_h3.project_xy(0..=1).x_axis.bins, 0);
    assert_eq!(empty_h3.project_xz(0..=1).x_axis.bins, 0);
    assert_eq!(empty_h3.project_yz(0..=1).x_axis.bins, 0);
}
