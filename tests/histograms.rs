//! TH1F and TH1D read from `histograms.root` (written by ROOT 6.38 with `make_histogram_fixture.C`), against the
//! values that macro filled, which uproot 5.7 reads back the same.

use hep_root::{LocalFile, RootFile};

fn open() -> RootFile<LocalFile> {
    RootFile::open(LocalFile::open(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/vectors/histograms.root")).unwrap()).unwrap()
}

#[test]
fn a_top_level_th1d_with_flow_bins_and_weights() {
    let h = open().histogram_at("top").unwrap();
    assert_eq!((h.class_name.as_str(), h.name.as_str(), h.title.as_str()), ("TH1D", "top", "a top-level TH1D"));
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
    assert!(cycles.contains(&("bkg", 1)) && cycles.contains(&("bkg", 2)) && cycles.contains(&("sig", 1)));
    let older = keys.iter().find(|k| k.name == "bkg" && k.cycle == 1).unwrap();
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
    assert_eq!((h.bins, h.edges.as_slice()), (4, &[0.0, 1.0, 3.0, 6.0, 10.0][..]));
    assert_eq!(h.values(), [1.0, 2.0, 3.0, 4.0]);
    assert_eq!(h.variances(), [1.0, 4.0, 9.0, 16.0]);
}

#[test]
fn missing_paths_and_other_classes_are_errors() {
    let file = open();
    assert!(file.histogram_at("binA/nothing").unwrap_err().to_string().contains("binA/nothing"));
    assert!(file.histogram_at("nodir/sig").unwrap_err().to_string().contains("no directory nodir"));
    assert!(file.histogram_at("binA").unwrap_err().to_string().contains("TDirectory is not a one-dimensional histogram"));
    assert!(file.tree_at("top").unwrap_err().to_string().contains("not a TTree"));
    assert_eq!(file.directory_keys_at("").unwrap().len(), file.keys().len());
}

#[test]
fn axis_bin_edges_guards_zero_bins_and_computes_uniform_edges() {
    use hep_root::Axis;
    // Axis::default() has bins == 0 and empty edges: must return empty vec (never divide by zero / NaN).
    assert!(Axis::default().bin_edges().is_empty());
    let uniform = Axis { bins: 4, min: 0.0, max: 2.0, ..Default::default() };
    assert_eq!(uniform.bin_edges(), vec![0.0, 0.5, 1.0, 1.5, 2.0]);
    let variable = Axis { bins: 2, edges: vec![0.0, 1.5, 4.0], ..Default::default() };
    assert_eq!(variable.bin_edges(), vec![0.0, 1.5, 4.0]);
}
