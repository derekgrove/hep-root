//! Generate deterministic v0.6.0 oracle test files verified by `tests/vectors/check_v06_oracles.py`
//! against official CERN ROOT 6.38 (`hadd`, `TFile::Map`, PyROOT, `RDataFrame`, `RNTupleReader`) and
//! `uproot 5.7`:
//!
//!   cargo run --release --example v06_vectors -- <output_dir>
//!
//! Files produced in `<output_dir>`:
//! - Merge inputs: `merge_part1.root`, `merge_part2.root`, `merge_part3.root`
//! - Merge outputs: `merged_fast.root` (fast raw compressed-basket copy),
//!   `merged_reencoded.root` (Zstd re-encode fallback), `merged_64bit.root` (64-bit `TFile` auto-upgrade)
//! - Multi-cluster Format 1.0 `ROOT::RNTuple` merge: `rnt_part1.root`, `rnt_part2.root`, `merged_rntuple.root`
//! - Streaming `TTree` / `TreeChain` -> Format 1.0 `ROOT::RNTuple` conversions:
//!   `conv_tree_v05.root`, `conv_tree_v05_rvec.root`, `conv_stl_vectors.root`,
//!   `conv_scalar_strings.root`, `conv_codecs_lz4.root`, `conv_chain.root`
#![forbid(unsafe_code)]

use std::path::{Path, PathBuf};

use hep_root::columns::Kind;
use hep_root::convert::{
    chain_to_rntuple_file, tree_to_rntuple_file, ConvertOptions, JaggedContainer,
};
use hep_root::rntuple::{
    ColumnEncoding, ColumnType, EntryValue, FieldSpec, RNTupleSchema, RNTupleWriteOptions,
};
use hep_root::write::{
    Axis, BranchKind, BranchSpec, Column, Compression, Efficiency, FileWriter, Graph, Histogram,
    HistogramClass, Named, ObjString, Options, Parameter, Profile,
};
use hep_root::{
    merge_files, EfficiencyStatistic, MergeOptions, MetadataConflictPolicy, ProfileErrorMode,
};

const FIXED_TIME: u64 = 1_795_700_600;

fn fixture_path(name: &str) -> PathBuf {
    let rel = Path::new("tests/vectors").join(name);
    if rel.exists() {
        rel
    } else {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/vectors")
            .join(name)
    }
}

fn base_write_options(compression: Compression, tag: u8) -> Options {
    let mut opts = Options::default();
    opts.compression = compression;
    opts.time = Some(FIXED_TIME);
    opts.uuid = Some([
        b'h', b'e', b'p', b'r', b'v', b'0', b'6', b'0', 0, 0, 0, 0, 0, 0, 0, tag,
    ]);
    opts
}

fn tree_specs() -> Vec<BranchSpec> {
    vec![
        BranchSpec::new("ev_ok", BranchKind::Scalar(Kind::Bool)),
        BranchSpec::new("ev_i8", BranchKind::Scalar(Kind::I8)),
        BranchSpec::new("ev_u8", BranchKind::Scalar(Kind::U8)),
        BranchSpec::new("ev_i16", BranchKind::Scalar(Kind::I16)),
        BranchSpec::new("ev_u16", BranchKind::Scalar(Kind::U16)),
        BranchSpec::new("ev_i32", BranchKind::Scalar(Kind::I32)),
        BranchSpec::new("ev_u32", BranchKind::Scalar(Kind::U32)),
        BranchSpec::new("ev_i64", BranchKind::Scalar(Kind::I64)),
        BranchSpec::new("ev_u64", BranchKind::Scalar(Kind::U64)),
        BranchSpec::new("ev_f32", BranchKind::Scalar(Kind::F32)),
        BranchSpec::new("ev_f64", BranchKind::Scalar(Kind::F64)),
        BranchSpec::new(
            "vtx",
            BranchKind::FixedArray {
                kind: Kind::F64,
                len: 3,
            },
        ),
        BranchSpec::new("nJet", BranchKind::Scalar(Kind::I32)),
        BranchSpec::new(
            "Jet_pt",
            BranchKind::CountedArray {
                kind: Kind::F32,
                counter: "nJet".into(),
            },
        ),
        BranchSpec::new("vec_f32", BranchKind::Vector(Kind::F32)),
        BranchSpec::new("s_std", BranchKind::StdString),
        BranchSpec::new("s_tstr", BranchKind::TString),
        BranchSpec::new("vs_std", BranchKind::VectorString),
    ]
}

fn tree_batch(start: usize, count: usize) -> Vec<Column> {
    let idx: Vec<usize> = (start..start + count).collect();
    let mut vtx = Vec::with_capacity(count * 3);
    for &i in &idx {
        vtx.push(i as f64 * 0.125);
        vtx.push(i as f64 * 0.25 - 1.0);
        vtx.push(i as f64 * 0.5 + 2.0);
    }
    vec![
        Column::Bool(idx.iter().map(|&i| i % 3 == 0).collect()),
        Column::I8(idx.iter().map(|&i| ((i % 100) as i8) - 50).collect()),
        Column::U8(idx.iter().map(|&i| (i % 251) as u8).collect()),
        Column::I16(
            idx.iter()
                .map(|&i| (i as i16).wrapping_mul(-11) + 7)
                .collect(),
        ),
        Column::U16(
            idx.iter()
                .map(|&i| (i as u16).wrapping_mul(17) + 3)
                .collect(),
        ),
        Column::I32(idx.iter().map(|&i| i as i32 * 10 - 500).collect()),
        Column::U32(idx.iter().map(|&i| i as u32 * 1_000 + 42).collect()),
        Column::I64(idx.iter().map(|&i| i as i64 * -100_000 + 9).collect()),
        Column::U64(idx.iter().map(|&i| i as u64 * 1_000_000_000 + 7).collect()),
        Column::F32(idx.iter().map(|&i| i as f32 * 0.5 + 1.25).collect()),
        Column::F64(idx.iter().map(|&i| i as f64 * 1.125 - 10.0).collect()),
        Column::fixed_f64(3, vtx),
        Column::I32(idx.iter().map(|&i| (i % 5) as i32).collect()),
        Column::counted_f32(
            "nJet",
            idx.iter()
                .map(|&i| {
                    (0..(i % 5))
                        .map(|j| 20.0 + i as f32 + 0.5 * j as f32)
                        .collect()
                })
                .collect(),
        ),
        Column::vec_f32(
            idx.iter()
                .map(|&i| {
                    (0..(i % 4))
                        .map(|j| 5.0 + i as f32 * 0.25 + j as f32)
                        .collect()
                })
                .collect(),
        ),
        Column::StdString(
            idx.iter()
                .map(|&i| {
                    if i % 7 == 0 {
                        String::new()
                    } else {
                        format!("evt_{i}")
                    }
                })
                .collect(),
        ),
        Column::TString(
            idx.iter()
                .map(|&i| {
                    if i == 11 {
                        "L".repeat(280)
                    } else {
                        format!("ts_{i}")
                    }
                })
                .collect(),
        ),
        Column::VectorString(
            idx.iter()
                .map(|&i| {
                    if i % 4 == 0 {
                        Vec::new()
                    } else {
                        (0..(i % 4)).map(|j| format!("s{i}_{j}")).collect()
                    }
                })
                .collect(),
        ),
    ]
}

fn write_merge_part(path: &Path, part_idx: usize) -> Result<(), Box<dyn std::error::Error>> {
    let k = (part_idx + 1) as f64;
    let mut opts = base_write_options(Compression::Zlib(1), (part_idx + 1) as u8);
    opts.basket_size = 512; // force multi-basket streams on every branch

    let mut fw = FileWriter::create(path, &opts)?;

    // --- Nested directories & Histograms (TH1F, TH1D, TH2F, TH2D, TH3D) ---
    fw.mkdir("histos")?;
    fw.mkdir("histos/nested")?;

    // TH1F fixed bins with fSumw2 present in all parts
    let mut h1f = Histogram::new(
        HistogramClass::TH1F,
        "h1f_fixed",
        "TH1F fixed with sumw2",
        Axis::Fixed {
            bins: 4,
            min: 0.0,
            max: 4.0,
        },
    )
    .with_values(&[1.0 * k, 2.5 * k, 4.0 * k, 1.5 * k])
    .with_variances(&[0.5 * k, 1.25 * k, 2.0 * k, 0.75 * k]);
    h1f.x_title = "p_{T} [GeV]".into();
    h1f.y_title = "Events".into();
    fw.add_histogram("histos", &h1f)?;

    // TH1D variable bins + labels, no fSumw2 in any part
    let mut h1d_var = Histogram::new(
        HistogramClass::TH1D,
        "h1d_var_labels",
        "TH1D variable bins with labels",
        Axis::Variable(vec![0.0, 0.5, 2.0, 5.0]),
    )
    .with_values(&[3.0 * k, 7.0 * k, 2.0 * k]);
    h1d_var.labels[0] = vec![(1, "ee".into()), (2, "mumu".into()), (3, "emu".into())];
    h1d_var.x_title = "Channel".into();
    fw.add_histogram("histos", &h1d_var)?;

    // TH1D with mixed fSumw2: absent in part 0 & 2, present in part 1
    let mut h1d_mix = Histogram::new(
        HistogramClass::TH1D,
        "h1d_mixed_sumw2",
        "TH1D mixed sumw2 presence",
        Axis::Fixed {
            bins: 3,
            min: 0.0,
            max: 3.0,
        },
    );
    h1d_mix.contents = vec![0.5 * k, 2.0 * k, 4.0 * k, 6.0 * k, 1.0 * k];
    if part_idx == 1 {
        h1d_mix.sumw2 = vec![0.25, 1.5, 9.0, 16.0, 0.5];
    }
    fw.add_histogram("histos", &h1d_mix)?;

    // TH2F fixed bins with fSumw2 in nested directory
    let ax2_x = Axis::Fixed {
        bins: 2,
        min: 0.0,
        max: 2.0,
    };
    let ax2_y = Axis::Fixed {
        bins: 3,
        min: -1.5,
        max: 1.5,
    };
    let mut h2f = Histogram::new_2d(
        HistogramClass::TH2F,
        "h2f_nested",
        "TH2F fixed nested",
        ax2_x.clone(),
        ax2_y.clone(),
    )
    .with_values(&[1.0 * k, 2.0 * k, 3.0 * k, 4.0 * k, 5.0 * k, 6.0 * k])
    .with_variances(&[0.5 * k, 1.0 * k, 1.5 * k, 2.0 * k, 2.5 * k, 3.0 * k]);
    h2f.x_title = "x".into();
    h2f.y_title = "y".into();
    fw.add_histogram("histos/nested", &h2f)?;

    // TH2D variable X + fixed Y + labels + mixed fSumw2 (present in parts 0 & 2, absent in part 1)
    let ax_var = Axis::Variable(vec![0.0, 1.0, 4.0]);
    let mut h2d = Histogram::new_2d(
        HistogramClass::TH2D,
        "h2d_var_mixed",
        "TH2D variable mixed sumw2",
        ax_var.clone(),
        ax2_x.clone(),
    )
    .with_values(&[2.0 * k, 3.0 * k, 4.0 * k, 5.0 * k]);
    h2d.labels[0] = vec![(1, "low".into()), (2, "high".into())];
    if part_idx != 1 {
        h2d = h2d.with_variances(&[1.0 * k, 1.5 * k, 2.0 * k, 2.5 * k]);
    }
    fw.add_histogram("histos/nested", &h2d)?;

    // TH3D with fixed + variable + fixed axes and fSumw2
    let mut h3d = Histogram::new_3d(
        HistogramClass::TH3D,
        "h3d_var",
        "TH3D variable Y with sumw2",
        ax2_x.clone(),
        ax_var.clone(),
        ax2_x.clone(),
    )
    .with_values(&[
        1.0 * k,
        2.0 * k,
        3.0 * k,
        4.0 * k,
        5.0 * k,
        6.0 * k,
        7.0 * k,
        8.0 * k,
    ])
    .with_variances(&[
        0.25 * k,
        0.5 * k,
        0.75 * k,
        1.0 * k,
        1.25 * k,
        1.5 * k,
        1.75 * k,
        2.0 * k,
    ]);
    h3d.x_title = "x".into();
    h3d.y_title = "y".into();
    h3d.z_title = "z".into();
    fw.add_histogram("histos/nested", &h3d)?;

    // --- Profiles: TProfile (unweighted + weighted), TProfile2D, TProfile3D ---
    fw.mkdir("profiles")?;

    // TProfile unweighted (labels, realistic non-zero bin variance)
    // Bin 1: fills y = 2k, 4k (w=1 each -> sum_wy=6k, sum_wy2=20k^2, n=2)
    // Bin 2: fills y = 5k, 9k, 10k (w=1 each -> sum_wy=24k, sum_wy2=206k^2, n=3)
    let mut p1 = Profile::new("prof1d", "1D profile unweighted", ax2_x.clone());
    p1.histogram.labels[0] = vec![(1, "A".into()), (2, "B".into())];
    p1.histogram.contents = vec![0.0, 6.0 * k, 24.0 * k, 0.0];
    p1.histogram.sumw2 = vec![0.0, 20.0 * k * k, 206.0 * k * k, 0.0];
    p1.bin_entries = vec![0.0, 2.0, 3.0, 0.0];
    p1.histogram.entries = Some(5.0);
    fw.add_profile("profiles", &p1)?;

    // TProfile weighted (bin_sumw2 present in all parts)
    // Bin 1: fills (y=3k, w=1.5), (y=7k, w=0.5) -> sum_wy=8k, sum_wy2=38k^2, sum_w=2.0, sum_w2=2.5
    // Bin 2: fills (y=4k, w=2.0), (y=8k, w=1.0) -> sum_wy=16k, sum_wy2=96k^2, sum_w=3.0, sum_w2=5.0
    let mut p1w = Profile::new("prof1d_weighted", "1D profile weighted", ax2_x.clone());
    p1w.histogram.contents = vec![0.0, 8.0 * k, 16.0 * k, 0.0];
    p1w.histogram.sumw2 = vec![0.0, 38.0 * k * k, 96.0 * k * k, 0.0];
    p1w.bin_entries = vec![0.0, 2.0, 3.0, 0.0];
    p1w.bin_sumw2 = vec![0.0, 2.5, 5.0, 0.0];
    p1w.histogram.entries = Some(4.0);
    fw.add_profile("profiles", &p1w)?;

    // TProfile2D: fixed + variable bins, unweighted
    let mut p2 = Profile::new_2d("prof2d", "2D profile", ax2_x.clone(), ax_var.clone());
    let c11 = 1 + 4;
    let c22 = 2 + 4 * 2;
    p2.histogram.contents[c11] = 6.0 * k;
    p2.histogram.sumw2[c11] = 22.0 * k * k;
    p2.bin_entries[c11] = 2.0;
    p2.histogram.contents[c22] = 15.0 * k;
    p2.histogram.sumw2[c22] = 85.0 * k * k;
    p2.bin_entries[c22] = 3.0;
    p2.histogram.entries = Some(5.0);
    fw.add_profile("profiles", &p2)?;

    // TProfile3D: fixed + variable + fixed, weighted bin_sumw2, Spread error mode
    let mut p3 = Profile::new_3d(
        "prof3d",
        "3D profile weighted",
        ax2_x.clone(),
        ax_var.clone(),
        ax2_x.clone(),
    );
    p3.error_mode = ProfileErrorMode::Spread;
    p3.bin_sumw2 = vec![0.0; 64];
    let c111 = 1 + 4 * (1 + 4);
    let c222 = 2 + 4 * (2 + 4 * 2);
    p3.histogram.contents[c111] = 15.0 * k;
    p3.histogram.sumw2[c111] = 95.0 * k * k;
    p3.bin_entries[c111] = 3.0;
    p3.bin_sumw2[c111] = 3.5;
    p3.histogram.contents[c222] = 28.0 * k;
    p3.histogram.sumw2[c222] = 220.0 * k * k;
    p3.bin_entries[c222] = 4.0;
    p3.bin_sumw2[c222] = 5.5;
    p3.histogram.entries = Some(7.0);
    fw.add_profile("profiles", &p3)?;

    // --- TEfficiency (1D and 2D) ---
    fw.mkdir("effs")?;
    let ax_eff = Axis::Fixed {
        bins: 3,
        min: 0.0,
        max: 3.0,
    };
    let e1_pass = Histogram::new(
        HistogramClass::TH1D,
        "eff1d_passed",
        "passed",
        ax_eff.clone(),
    )
    .with_values(&[2.0 * k, 5.0 * k, 8.0 * k]);
    let e1_tot = Histogram::new(HistogramClass::TH1D, "eff1d_total", "total", ax_eff)
        .with_values(&[4.0 * k, 8.0 * k, 10.0 * k]);
    let mut eff1 = Efficiency::new("eff1d", "1D trigger efficiency", e1_pass, e1_tot);
    eff1.statistic = EfficiencyStatistic::Wilson;
    eff1.confidence_level = 0.95;
    fw.add_efficiency("effs", &eff1)?;

    let e2_pass = Histogram::new_2d(
        HistogramClass::TH2D,
        "eff2d_passed",
        "passed 2D",
        ax2_x.clone(),
        ax2_x.clone(),
    )
    .with_values(&[1.0 * k, 3.0 * k, 4.0 * k, 7.0 * k]);
    let e2_tot = Histogram::new_2d(
        HistogramClass::TH2D,
        "eff2d_total",
        "total 2D",
        ax2_x.clone(),
        ax2_x,
    )
    .with_values(&[2.0 * k, 5.0 * k, 6.0 * k, 10.0 * k]);
    let eff2 = Efficiency::new("eff2d", "2D trigger efficiency", e2_pass, e2_tot);
    fw.add_efficiency("effs", &eff2)?;

    // --- Graphs: TGraph, TGraphErrors, TGraphAsymmErrors ---
    fw.mkdir("graphs")?;
    let g_plain = Graph::new(
        "g_plain",
        "plain graph",
        vec![k, k + 0.5],
        vec![10.0 * k, 10.0 * k + 2.5],
    );
    fw.add_graph("graphs", &g_plain)?;

    let g_err = Graph::with_errors(
        "g_err",
        "graph with errors",
        vec![k, k + 0.25],
        vec![2.0 * k, 3.0 * k],
        vec![0.1, 0.15],
        vec![0.2 * k, 0.3 * k],
    );
    fw.add_graph("graphs", &g_err)?;

    let g_asymm = Graph::with_asymmetric_errors(
        "g_asymm",
        "graph with asymmetric errors",
        vec![k],
        vec![5.0 * k],
        vec![0.1],
        vec![0.2],
        vec![0.3],
        vec![0.4],
    );
    fw.add_graph("graphs", &g_asymm)?;

    // --- Metadata: TParameter<double>, TParameter<int>, TObjString, TNamed ---
    fw.mkdir("meta")?;
    fw.add_parameter("meta", &Parameter::f64("lumi", 138.25))?;
    fw.add_parameter("meta", &Parameter::i32("era", 2024))?;
    fw.add_obj_string("meta", "release_tag", &ObjString::new("hep-root-v0.6.0"))?;
    fw.add_named("meta", &Named::new("sample_info", "mc_run3_v06"))?;

    // --- Multi-basket TTree at top level + nested TTree in trees/ ---
    let start = part_idx * 90;
    let mut tw = fw.create_tree("", "events", "v0.6.0 rich multi-basket tree", tree_specs())?;
    for offset in (0..90usize).step_by(30) {
        tw.fill_batch(&tree_batch(start + offset, 30))?;
    }
    tw.finish()?;

    fw.mkdir("trees")?;
    let sub_specs = vec![
        BranchSpec::new("run", BranchKind::Scalar(Kind::I32)),
        BranchSpec::new("weight", BranchKind::Scalar(Kind::F64)),
        BranchSpec::new("tag", BranchKind::StdString),
    ];
    let mut sub_tw = fw.create_tree("trees", "summary", "nested summary tree", sub_specs)?;
    let sub_start = part_idx * 60;
    let sub_idx: Vec<usize> = (sub_start..sub_start + 60).collect();
    sub_tw.fill_batch(&[
        Column::I32(sub_idx.iter().map(|&i| 300_000 + i as i32).collect()),
        Column::F64(sub_idx.iter().map(|&i| 1.0 + i as f64 * 0.05).collect()),
        Column::StdString(sub_idx.iter().map(|&i| format!("run_tag_{i}")).collect()),
    ])?;
    sub_tw.finish()?;

    fw.finish()?;
    Ok(())
}

fn rntuple_schema() -> RNTupleSchema {
    let rec = FieldSpec::untyped_record(vec![("x", FieldSpec::F64), ("tag", FieldSpec::String)]);
    RNTupleSchema::new()
        .with_description("v0.6.0 multi-cluster RNTuple merge oracle")
        .field(
            "id",
            FieldSpec::I32.with_encoding(ColumnEncoding::Explicit(ColumnType::SplitInt32)),
        )
        .field(
            "pt",
            FieldSpec::F32.with_encoding(ColumnEncoding::Explicit(ColumnType::SplitReal32)),
        )
        .field("energy", FieldSpec::F64)
        .field("flag", FieldSpec::Bool)
        .field("label", FieldSpec::String)
        .field("weights", FieldSpec::vector(FieldSpec::F64))
        .field(
            "nested",
            FieldSpec::vector(FieldSpec::vector(FieldSpec::I32)),
        )
        .field("arr", FieldSpec::array(3, FieldSpec::F32))
        .field("opt", FieldSpec::optional(FieldSpec::F64))
        .field("rec", rec)
}

fn rntuple_row(i: usize) -> Vec<EntryValue> {
    let weights: Vec<f64> = (0..(i % 4)).map(|j| i as f64 + 0.5 * j as f64).collect();
    let nested: Vec<Vec<i32>> = (0..(i % 3))
        .map(|j| (0..=j).map(|k| (i * 10 + j * 3 + k) as i32).collect())
        .collect();
    let arr = EntryValue::List(vec![
        EntryValue::F32(i as f32),
        EntryValue::F32(i as f32 + 0.25),
        EntryValue::F32(-(i as f32) * 0.5),
    ]);
    let opt = if i % 2 == 1 {
        Some(i as f64 * 1.25)
    } else {
        None
    };
    let rec = EntryValue::Record(vec![
        EntryValue::F64(i as f64 * 0.75 - 2.0),
        EntryValue::from(format!("rec_{i}")),
    ]);
    vec![
        EntryValue::I32(i as i32 - 25),
        EntryValue::F32(15.0 + i as f32 * 0.5),
        EntryValue::F64(100.0 + i as f64 * 1.125),
        EntryValue::Bool(i.is_multiple_of(3)),
        EntryValue::from(if i.is_multiple_of(5) {
            String::new()
        } else {
            format!("rnt_{i}")
        }),
        EntryValue::from(weights),
        EntryValue::from(nested),
        arr,
        EntryValue::from(opt),
        rec,
    ]
}

fn write_rnt_part(
    path: &Path,
    start: usize,
    count: usize,
    cluster_split: usize,
    compression: Compression,
    tag: u8,
) -> Result<(), Box<dyn std::error::Error>> {
    let opts = base_write_options(compression, tag);
    let mut fw = FileWriter::create(path, &opts)?;
    let nt_opts = RNTupleWriteOptions::default()
        .with_compression(compression)
        .with_page_size(128)
        .with_cluster_entries(0);
    let mut nt = fw.create_rntuple("", "nt", rntuple_schema(), nt_opts)?;
    for offset in 0..count {
        nt.fill(&rntuple_row(start + offset))?;
        if offset + 1 == cluster_split {
            nt.commit_cluster()?;
        }
    }
    nt.finish()?;
    fw.finish()?;
    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dir = PathBuf::from(
        std::env::args()
            .nth(1)
            .ok_or("usage: v06_vectors <output_dir>")?,
    );
    std::fs::create_dir_all(&dir)?;

    // 1. Merge inputs (3 parts)
    let part_paths = [
        dir.join("merge_part1.root"),
        dir.join("merge_part2.root"),
        dir.join("merge_part3.root"),
    ];
    for (idx, p) in part_paths.iter().enumerate() {
        write_merge_part(p, idx)?;
    }

    // 2. merged_fast.root: same codec (Zlib(1)) + fast_tree_copy: true
    let fast_opts = MergeOptions::default()
        .with_compression(Compression::Zlib(1))
        .with_fast_tree_copy(true)
        .with_metadata_conflict(MetadataConflictPolicy::ErrorOnMismatch)
        .with_time(FIXED_TIME)
        .with_uuid(*b"heprv06-fast0001");
    let fast_rep = merge_files(&part_paths, dir.join("merged_fast.root"), &fast_opts)?;
    assert!(
        fast_rep.trees_fast_copied >= 1 && fast_rep.trees_reencoded == 0,
        "expected fast tree copy on merged_fast.root, got {fast_rep:?}"
    );

    // 3. merged_reencoded.root: different codec (Zstd(3)), forcing decode/re-encode fallback
    let reenc_opts = MergeOptions::default()
        .with_compression(Compression::Zstd(3))
        .with_fast_tree_copy(true)
        .with_tree_batch_entries(45)
        .with_metadata_conflict(MetadataConflictPolicy::ErrorOnMismatch)
        .with_time(FIXED_TIME)
        .with_uuid(*b"heprv06-reenc002");
    let reenc_rep = merge_files(&part_paths, dir.join("merged_reencoded.root"), &reenc_opts)?;
    assert!(
        reenc_rep.trees_reencoded >= 1 && reenc_rep.trees_fast_copied == 0,
        "expected re-encoded fallback on merged_reencoded.root, got {reenc_rep:?}"
    );

    // 4. merged_64bit.root: large_file_threshold = 4096 forcing 64-bit TFile auto-upgrade
    let large64_opts = MergeOptions::default()
        .with_compression(Compression::Lz4(1))
        .with_large_file_threshold(4096)
        .with_metadata_conflict(MetadataConflictPolicy::ErrorOnMismatch)
        .with_time(FIXED_TIME)
        .with_uuid(*b"heprv06-64bit003");
    let large64_rep = merge_files(&part_paths, dir.join("merged_64bit.root"), &large64_opts)?;

    // 5. Multi-cluster Format 1.0 RNTuple inputs & merged_rntuple.root
    let rnt_parts = [dir.join("rnt_part1.root"), dir.join("rnt_part2.root")];
    write_rnt_part(&rnt_parts[0], 0, 40, 20, Compression::Lz4(1), 10)?;
    write_rnt_part(&rnt_parts[1], 40, 35, 20, Compression::Zlib(4), 11)?;
    let rnt_merge_opts = MergeOptions::default()
        .with_compression(Compression::Zstd(3))
        .with_time(FIXED_TIME)
        .with_uuid(*b"heprv06-rntm0004");
    let rnt_rep = merge_files(&rnt_parts, dir.join("merged_rntuple.root"), &rnt_merge_opts)?;
    assert_eq!(
        rnt_rep.rntuples_merged, 1,
        "expected 1 merged RNTuple, got {rnt_rep:?}"
    );

    // 6. TTree -> Format 1.0 RNTuple conversions
    let conv_v05_opts = ConvertOptions::default()
        .with_compression(Compression::Zstd(3))
        .with_jagged_container(JaggedContainer::StdVector)
        .with_write_options(base_write_options(Compression::Zstd(3), 20));
    let rep_v05 = tree_to_rntuple_file(
        fixture_path("tree_v05.root"),
        "Events",
        dir.join("conv_tree_v05.root"),
        None,
        &conv_v05_opts,
    )?;

    let conv_v05_rvec_opts = ConvertOptions::default()
        .with_compression(Compression::Lz4(1))
        .with_jagged_container(JaggedContainer::RVec)
        .with_write_options(base_write_options(Compression::Lz4(1), 21));
    let rep_v05_rvec = tree_to_rntuple_file(
        fixture_path("tree_v05.root"),
        "Events",
        dir.join("conv_tree_v05_rvec.root"),
        None,
        &conv_v05_rvec_opts,
    )?;

    let conv_stl_opts = ConvertOptions::default()
        .with_compression(Compression::Zlib(6))
        .with_jagged_container(JaggedContainer::StdVector)
        .with_write_options(base_write_options(Compression::Zlib(6), 22));
    let rep_stl = tree_to_rntuple_file(
        fixture_path("stl_vectors.root"),
        "ntuple/Events",
        dir.join("conv_stl_vectors.root"),
        None,
        &conv_stl_opts,
    )?;

    let conv_str_opts = ConvertOptions::default()
        .with_compression(Compression::None)
        .with_write_options(base_write_options(Compression::None, 23));
    let rep_str = tree_to_rntuple_file(
        fixture_path("scalar_strings.root"),
        "MetaData",
        dir.join("conv_scalar_strings.root"),
        None,
        &conv_str_opts,
    )?;

    let conv_lz4_opts = ConvertOptions::default()
        .with_compression(Compression::Zstd(1))
        .with_cluster_entries(3)
        .with_batch_entries(3)
        .with_write_options(base_write_options(Compression::Zstd(1), 24));
    let rep_lz4 = tree_to_rntuple_file(
        fixture_path("codecs-lz4.root"),
        "Events",
        dir.join("conv_codecs_lz4.root"),
        None,
        &conv_lz4_opts,
    )?;
    assert!(
        rep_lz4.clusters >= 2,
        "expected multi-cluster output for conv_codecs_lz4.root, got {rep_lz4:?}"
    );

    let chain_inputs = [
        fixture_path("codecs-none.root"),
        fixture_path("codecs-zlib.root"),
        fixture_path("codecs-lz4.root"),
        fixture_path("codecs-zstd.root"),
    ];
    let conv_chain_opts = ConvertOptions::default()
        .with_compression(Compression::Zstd(3))
        .with_cluster_entries(10)
        .with_batch_entries(9)
        .with_write_options(base_write_options(Compression::Zstd(3), 25));
    let rep_chain = chain_to_rntuple_file(
        &chain_inputs,
        "Events",
        dir.join("conv_chain.root"),
        Some("Events"),
        &conv_chain_opts,
    )?;

    println!("v06_vectors generated in {}:", dir.display());
    println!(
        "  merged_fast.root:      files={} dirs={} objects={} trees={} (fast={}, reencoded={})",
        fast_rep.files_merged,
        fast_rep.directories_created,
        fast_rep.objects_merged,
        fast_rep.trees_merged,
        fast_rep.trees_fast_copied,
        fast_rep.trees_reencoded,
    );
    println!(
        "  merged_reencoded.root: files={} dirs={} objects={} trees={} (fast={}, reencoded={})",
        reenc_rep.files_merged,
        reenc_rep.directories_created,
        reenc_rep.objects_merged,
        reenc_rep.trees_merged,
        reenc_rep.trees_fast_copied,
        reenc_rep.trees_reencoded,
    );
    println!(
        "  merged_64bit.root:     files={} dirs={} objects={} trees={} (fast={}, reencoded={})",
        large64_rep.files_merged,
        large64_rep.directories_created,
        large64_rep.objects_merged,
        large64_rep.trees_merged,
        large64_rep.trees_fast_copied,
        large64_rep.trees_reencoded,
    );
    println!(
        "  merged_rntuple.root:   files={} rntuples={}",
        rnt_rep.files_merged, rnt_rep.rntuples_merged
    );
    println!(
        "  conv_tree_v05.root:       entries={} fields={} clusters={}",
        rep_v05.entries,
        rep_v05.fields_converted.len(),
        rep_v05.clusters
    );
    println!(
        "  conv_tree_v05_rvec.root:  entries={} fields={} clusters={}",
        rep_v05_rvec.entries,
        rep_v05_rvec.fields_converted.len(),
        rep_v05_rvec.clusters
    );
    println!(
        "  conv_stl_vectors.root:    entries={} fields={} clusters={}",
        rep_stl.entries,
        rep_stl.fields_converted.len(),
        rep_stl.clusters
    );
    println!(
        "  conv_scalar_strings.root: entries={} fields={} clusters={}",
        rep_str.entries,
        rep_str.fields_converted.len(),
        rep_str.clusters
    );
    println!(
        "  conv_codecs_lz4.root:     entries={} fields={} clusters={}",
        rep_lz4.entries,
        rep_lz4.fields_converted.len(),
        rep_lz4.clusters
    );
    println!(
        "  conv_chain.root:          entries={} fields={} clusters={}",
        rep_chain.entries,
        rep_chain.fields_converted.len(),
        rep_chain.clusters
    );

    Ok(())
}
