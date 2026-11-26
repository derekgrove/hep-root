//! Write the files `tests/vectors/check_written.py` reads with ROOT, uproot and `hadd`:
//!
//!   cargo run --release --example write_vectors -- <dir>
//!
//! `written.root` and `written_zlib.root` (uncompressed and zlib level 6) hold the content of
//! `tests/common/content.rs` (what `make_write_reference.C` fills) and a 100,000-entry tree `big`;
//! `part1.root` and `part2.root` are two files of the same layout to merge with `hadd` (a TH1F, a TH1D, a TH1D
//! with labelled bins, a TH2F, a TProfile, a TGraph and a tree); `many.root` holds 100,000
//! one-bin histograms in the directory `bins`; `blocks_zlib.root` a tree `t` of one 2,500,000-entry double column
//! `x = i % 1000`, zlib-compressed in two blocks. Every value is a simple function the script recomputes.
//! `copied.root` holds every histogram, profile and graph of `tests/vectors/objects.root`, read with hep-root and
//! written back from what was read; the script compares each with the original, as ROOT and uproot read the two.

#[path = "../tests/common/content.rs"]
mod content;

use hep_root::write::{Axis, Column, Compression, Directory, Graph, Histogram, HistogramClass, Options, Profile, Tree};

const BIG: usize = 100_000;

fn big() -> Tree {
    Tree::new(
        "big",
        vec![
            ("x".into(), Column::F64((0..BIG).map(|i| i as f64 * 0.5).collect())),
            ("n".into(), Column::I32((0..BIG).map(|i| i as i32 - 50_000).collect())),
            ("f".into(), Column::F32((0..BIG).map(|i| (i % 100) as f32 * 0.25).collect())),
            ("b".into(), Column::Bool((0..BIG).map(|i| i % 3 == 0).collect())),
            ("l".into(), Column::U64((0..BIG).map(|i| i as u64 * 1_000_000_000_000).collect())),
        ],
    )
}

/// One of the two files `hadd` merges: `k` is 1 or 2.
fn part(k: f64) -> Directory {
    let mut top = Directory::new();
    let bin1 = top.add_directory("bin1", Directory::new()).unwrap();
    let sig = Histogram::new(HistogramClass::TH1F, "sig", "signal", Axis::Fixed { bins: 2, min: 0.0, max: 2.0 });
    bin1.add_histogram(sig.with_values(&[k, 2.0 * k]).with_variances(&[k, k])).unwrap();
    let bkg = Histogram::new(HistogramClass::TH1D, "bkg", "background", Axis::Variable(vec![0.0, 0.5, 2.0]));
    bin1.add_histogram(bkg.with_values(&[10.0 * k, 0.25 * k])).unwrap();
    let mut yields = Histogram::new(HistogramClass::TH1D, "yields", "yields", Axis::Fixed { bins: 2, min: 0.0, max: 2.0 });
    yields = yields.with_values(&[k, 3.0 * k]);
    yields.labels[0] = vec![(1, "ee".into()), (2, "mumu".into())];
    bin1.add_histogram(yields).unwrap();
    let two = || Axis::Fixed { bins: 2, min: 0.0, max: 2.0 };
    bin1.add_histogram(Histogram::new_2d(HistogramClass::TH2F, "sig2d", "signal in 2D", two(), two()).with_values(&[k, 2.0 * k, 3.0 * k, 4.0 * k]).with_variances(&[k; 4])).unwrap();
    let mut p = Profile::new("prof", "a profile", two());
    // one fill of y = k in bin 1 and one of y = 2k in bin 2
    (p.histogram.contents, p.histogram.sumw2, p.bin_entries) = (vec![0.0, k, 2.0 * k, 0.0], vec![0.0, k * k, 4.0 * k * k, 0.0], vec![0.0, 1.0, 1.0, 0.0]);
    bin1.add_profile(p).unwrap();
    bin1.add_graph(Graph::new("g", "a graph", vec![k], vec![10.0 * k])).unwrap();
    let rows: Vec<f64> = (0..3).map(|i| k * 10.0 + i as f64).collect();
    top.add_tree(Tree::new("limit", vec![("limit".into(), Column::F64(rows)), ("iToy".into(), Column::I32(vec![k as i32; 3]))])).unwrap();
    top
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dir = std::path::PathBuf::from(std::env::args().nth(1).ok_or("usage: write_vectors <dir>")?);
    let mut options = Options::default();
    options.uuid = Some(*b"hep-root-written");
    options.time = Some(1_795_700_525);

    let mut written = content::reference_content();
    written.add_tree(big())?;
    written.write_file(dir.join("written.root"), &options)?;
    let mut zlib = options.clone();
    zlib.compression = Compression::Zlib(6);
    written.write_file(dir.join("written_zlib.root"), &zlib)?;

    // one 20 MB basket: two of ROOT's 24-bit compression blocks
    let mut blocks = Directory::new();
    blocks.add_tree(Tree::new("t", vec![("x".into(), Column::F64((0..2_500_000).map(|i| (i % 1000) as f64).collect()))]))?;
    blocks.write_file(dir.join("blocks_zlib.root"), &zlib)?;

    part(1.0).write_file(dir.join("part1.root"), &options)?;
    part(2.0).write_file(dir.join("part2.root"), &options)?;

    let mut bins = Directory::new();
    for i in 0..100_000 {
        let h = Histogram::new(HistogramClass::TH1F, format!("h{i}"), format!("h{i}"), Axis::Fixed { bins: 1, min: 0.0, max: 1.0 });
        bins.add_histogram(h.with_values(&[i as f64]).with_variances(&[1.0]))?;
    }
    let mut many = Directory::new();
    many.add_directory("bins", bins)?;
    many.write_file(dir.join("many.root"), &options)?;

    let (paths, copied) = content::copied_objects();
    copied.write_file(dir.join("copied.root"), &options)?;
    println!("wrote written.root, written_zlib.root, blocks_zlib.root, part1.root, part2.root, many.root and copied.root ({} objects) to {}", paths.len(), dir.display());
    Ok(())
}
