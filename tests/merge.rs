//! Integration tests for pure-Rust `hadd`-style merging (`hep_root::merge`), `TProfile3D` writing,
//! `TNamed` writing, fast raw-basket copying vs bounded-batch fallback, multi-cluster `RNTuple` merging,
//! metadata conflict policies, mismatch errors, nested directories, and 64-bit auto-upgrade.

use std::io::Cursor;
use std::path::PathBuf;

use hep_root::columns::Kind;
use hep_root::rntuple::{EntryValue, FieldData, FieldSpec, RNTupleSchema, RNTupleWriteOptions};
use hep_root::source::MemorySource;
use hep_root::write::{
    Axis, BranchKind, BranchSpec, Column, Compression, Directory, Efficiency, FileUpdater,
    FileWriter, Graph, Histogram, HistogramClass, Named, ObjString, Options, Parameter, Profile,
    Tree,
};
use hep_root::{
    merge_files, merge_sources, EfficiencyStatistic, Error, LocalFile, MergeOptions, MergeReport,
    MetadataConflictPolicy, ProfileErrorMode, RootFile, TargetCompression, UnsupportedObjectPolicy,
};

fn fixed_write_opts(compression: Compression) -> Options {
    let mut o = Options::default();
    o.uuid = Some([0x5a; 16]);
    o.time = Some(1_795_700_525);
    o.compression = compression;
    o
}

fn fixed_merge_opts(compression: Compression) -> MergeOptions {
    MergeOptions::default()
        .with_compression(compression)
        .with_uuid([0x7b; 16])
        .with_time(1_795_700_600)
}

fn open_mem(bytes: Vec<u8>) -> RootFile<MemorySource> {
    RootFile::open(MemorySource(bytes)).unwrap()
}

fn fixture(name: &str) -> RootFile<LocalFile> {
    RootFile::open(
        LocalFile::open(format!(
            "{}/tests/vectors/{name}",
            env!("CARGO_MANIFEST_DIR")
        ))
        .unwrap(),
    )
    .unwrap()
}

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("hep-root-merge-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

// ---------------------------------------------------------------------------
// 1. TProfile3D and TNamed writer round-trip + UPDATE mode
// ---------------------------------------------------------------------------

#[test]
fn tprofile3d_and_tnamed_write_read_and_update() {
    let ax = Axis::Fixed {
        bins: 2,
        min: 0.0,
        max: 2.0,
    };
    let ay = Axis::Variable(vec![0.0, 1.0, 4.0]);
    let az = Axis::Fixed {
        bins: 2,
        min: 0.0,
        max: 6.0,
    };
    let mut p3 = Profile::new_3d("p3", "3D profile", ax, ay, az);
    p3.histogram.x_title = "x".into();
    p3.histogram.y_title = "y".into();
    p3.histogram.z_title = "z".into();
    p3.histogram.labels[0] = vec![(1, "lo".into()), (2, "hi".into())];
    p3.error_mode = ProfileErrorMode::Spread;
    p3.min = -5.0;
    p3.max = 50.0;
    // shape: 4 * 4 * 4 = 64 cells; cell(1,1,1) = 1 + 4*(1 + 4*1) = 21; cell(2,2,2) = 2 + 4*(2 + 4*2) = 42
    p3.histogram.contents[21] = 34.0;
    p3.histogram.sumw2[21] = 396.0;
    p3.bin_entries[21] = 3.0;
    p3.histogram.contents[42] = 60.0;
    p3.histogram.sumw2[42] = 1200.0;
    p3.bin_entries[42] = 3.0;
    p3.bin_sumw2 = vec![0.0; 64];
    p3.bin_sumw2[21] = 5.0;
    p3.bin_sumw2[42] = 9.0;

    let named = Named::new("meta_info", "v0.6.0 pure-rust");
    let named_lit = Named {
        name: "literal_named".into(),
        title: "constructed via literal".into(),
    };

    // Write via Directory::to_bytes
    let mut top = Directory::new();
    top.add_profile(p3.clone()).unwrap();
    top.add_named(named.clone()).unwrap();
    top.add_named(named_lit.clone()).unwrap();
    let bytes = top
        .to_bytes("p3_named.root", &fixed_write_opts(Compression::Zlib(1)))
        .unwrap();

    let rf = open_mem(bytes.clone());
    assert!(rf
        .streamer_infos()
        .unwrap()
        .iter()
        .any(|si| si.class == "TProfile3D" && si.version == 8));
    let got_p3 = rf.profile3d_at("p3").unwrap();
    assert_eq!(got_p3.histogram.class_name, "TProfile3D");
    assert_eq!(got_p3.bins.sum_wy[21], 34.0);
    assert_eq!(got_p3.bins.sum_wy2[42], 1200.0);
    assert_eq!(got_p3.bins.bin_entries[21], 3.0);
    assert_eq!(got_p3.bins.bin_sumw2[42], 9.0);
    assert_eq!(got_p3.bins.error_mode, ProfileErrorMode::Spread);
    assert_eq!((got_p3.t_min, got_p3.t_max), (-5.0, 50.0));
    assert_eq!(got_p3.tsumwt, 94.0);
    assert_eq!(got_p3.tsumwt2, 1596.0);
    assert_eq!(
        got_p3.histogram.x_axis.labels,
        vec![(1, "lo".into()), (2, "hi".into())]
    );
    assert_eq!(got_p3.histogram.x_axis.title, "x");
    assert_eq!(got_p3.histogram.y_axis.title, "y");
    assert_eq!(got_p3.histogram.z_axis.title, "z");

    let got_named = rf.named_at("meta_info").unwrap();
    assert_eq!(got_named.name, "meta_info");
    assert_eq!(got_named.title, "v0.6.0 pure-rust");
    assert_eq!(Named::from(&got_named), named);
    assert_eq!(
        rf.named_at("literal_named").unwrap().title,
        "constructed via literal"
    );

    // Round-trip From<&crate::Profile3D> and FileUpdater::add_profile / add_named
    let p3_rt = Profile::from(&got_p3);
    let mut updater =
        FileUpdater::new(Cursor::new(bytes), &fixed_write_opts(Compression::None)).unwrap();
    updater.add_profile("updated", &p3_rt).unwrap();
    updater
        .add_named("", &Named::new("meta_info", "updated cycle 2"))
        .unwrap();
    let updated_bytes = updater.finish().unwrap().into_inner();

    let rf2 = open_mem(updated_bytes);
    assert_eq!(rf2.profile3d_at("updated/p3").unwrap(), got_p3);
    assert_eq!(rf2.named_at("meta_info").unwrap().title, "updated cycle 2");
    assert_eq!(rf2.key("meta_info").unwrap().cycle, 2);

    // Also round-trip real ROOT TProfile3D (all 4 error modes) and TNamed from analysis_objects.root
    let ao = fixture("analysis_objects.root");
    let mut fw = FileWriter::new(
        Cursor::new(Vec::new()),
        "ao_rt.root",
        &fixed_write_opts(Compression::None),
    )
    .unwrap();
    let p3_names = ["mean", "s_w", "i", "g_w"];
    for name in p3_names {
        let orig = ao.profile3d_at(&format!("profiles3d/{name}")).unwrap();
        fw.add_profile("profiles3d", &Profile::from(&orig)).unwrap();
    }
    let orig_named = ao.named_at("meta/named").unwrap();
    fw.add_named("meta", &Named::from(&orig_named)).unwrap();
    let rt_file = open_mem(fw.finish().unwrap().into_inner());
    for name in p3_names {
        let orig = ao.profile3d_at(&format!("profiles3d/{name}")).unwrap();
        let got = rt_file.profile3d_at(&format!("profiles3d/{name}")).unwrap();
        assert_eq!(got.bins, orig.bins, "profiles3d/{name}");
        assert_eq!(
            (got.t_min, got.t_max, got.tsumwt, got.tsumwt2),
            (orig.t_min, orig.t_max, orig.tsumwt, orig.tsumwt2),
            "profiles3d/{name}"
        );
        assert_eq!(
            got.histogram.entries, orig.histogram.entries,
            "profiles3d/{name}"
        );
        assert_eq!(
            (
                got.histogram.tsumw,
                got.histogram.tsumw2,
                got.histogram.tsumwx,
                got.histogram.tsumwx2,
                got.histogram.tsumwy,
                got.histogram.tsumwy2,
                got.histogram.tsumwxy,
                got.histogram.tsumwz,
                got.histogram.tsumwz2,
                got.histogram.tsumwxz,
                got.histogram.tsumwyz,
            ),
            (
                orig.histogram.tsumw,
                orig.histogram.tsumw2,
                orig.histogram.tsumwx,
                orig.histogram.tsumwx2,
                orig.histogram.tsumwy,
                orig.histogram.tsumwy2,
                orig.histogram.tsumwxy,
                orig.histogram.tsumwz,
                orig.histogram.tsumwz2,
                orig.histogram.tsumwxz,
                orig.histogram.tsumwyz,
            ),
            "profiles3d/{name} 3D stats"
        );
    }
    assert_eq!(
        rt_file
            .named_at(&format!("meta/{}", orig_named.name))
            .unwrap(),
        orig_named
    );
}

// ---------------------------------------------------------------------------
// 2. Histograms: 1D/2D/3D, all C/S/I/L/F/D kinds, fSumw2 promotion, stats
// ---------------------------------------------------------------------------

#[test]
fn merge_histograms_all_dims_kinds_and_sumw2_promotion() {
    let ax1 = Axis::Fixed {
        bins: 2,
        min: 0.0,
        max: 2.0,
    };
    let ax_var = Axis::Variable(vec![0.0, 1.0, 3.0]);

    let make_file = |idx: usize| -> RootFile<MemorySource> {
        let mut fw = FileWriter::new(
            Cursor::new(Vec::new()),
            &format!("h{idx}.root"),
            &fixed_write_opts(Compression::None),
        )
        .unwrap();

        // 1D mixed sumw2: file 0 has NO sumw2 (with a negative bin!), file 1 HAS sumw2
        let mut h_mix = Histogram::new(HistogramClass::TH1D, "h_mix", "mixed sumw2", ax1.clone());
        h_mix.x_title = "pT".into();
        if idx == 0 {
            h_mix.contents = vec![1.0, -4.0, 3.0, 2.0];
            h_mix.entries = Some(5.0);
            h_mix.stats = Some(vec![-1.0, 7.0, 2.5, 5.75]);
        } else {
            h_mix.contents = vec![0.5, 5.0, 2.0, 1.5];
            h_mix.sumw2 = vec![0.25, 9.0, 1.0, 2.25];
            h_mix.entries = Some(7.0);
            h_mix.stats = Some(vec![7.0, 10.0, 5.5, 5.75]);
        }
        fw.add_histogram("", &h_mix).unwrap();

        // 1D plain without sumw2 in either file (must stay empty sumw2)
        let mut h_plain =
            Histogram::new(HistogramClass::TH1F, "h_plain", "no sumw2", ax_var.clone());
        h_plain.contents = vec![0.0, (idx + 1) as f64, (idx + 2) as f64, 0.0];
        h_plain.labels[0] = vec![(1, "SR".into()), (2, "CR".into())];
        fw.add_histogram("", &h_plain).unwrap();

        // All 6 content kinds in 1D/2D/3D
        for class in [
            HistogramClass::TH1C,
            HistogramClass::TH1S,
            HistogramClass::TH1I,
            HistogramClass::TH1L,
            HistogramClass::TH1F,
            HistogramClass::TH1D,
        ] {
            let mut h = Histogram::new(class, class.name(), class.name(), ax1.clone());
            h.contents = vec![0.0, 10.0 + idx as f64, 20.0 + idx as f64, 0.0];
            fw.add_histogram("kinds1d", &h).unwrap();
        }
        for class in [
            HistogramClass::TH2C,
            HistogramClass::TH2S,
            HistogramClass::TH2I,
            HistogramClass::TH2L,
            HistogramClass::TH2F,
            HistogramClass::TH2D,
        ] {
            let mut h = Histogram::new_2d(
                class,
                class.name(),
                class.name(),
                ax1.clone(),
                ax_var.clone(),
            )
            .with_values(&[1.0 + idx as f64, 2.0, 3.0, 4.0 + idx as f64]);
            if class == HistogramClass::TH2D && idx == 1 {
                h = h.with_variances(&[0.5, 1.0, 1.5, 2.0]);
            }
            fw.add_histogram("kinds2d", &h).unwrap();
        }
        for class in [
            HistogramClass::TH3C,
            HistogramClass::TH3S,
            HistogramClass::TH3I,
            HistogramClass::TH3L,
            HistogramClass::TH3F,
            HistogramClass::TH3D,
        ] {
            let mut h = Histogram::new_3d(
                class,
                class.name(),
                class.name(),
                ax1.clone(),
                ax1.clone(),
                ax1.clone(),
            )
            .with_values(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0 + idx as f64]);
            if class == HistogramClass::TH3D {
                h = h.with_variances(&[1.0; 8]);
            }
            fw.add_histogram("kinds3d", &h).unwrap();
        }
        open_mem(fw.finish().unwrap().into_inner())
    };

    let f0 = make_file(0);
    let f1 = make_file(1);
    let opts = fixed_merge_opts(Compression::Lz4(4));

    // Forward order (no sumw2 + has sumw2) and reverse order (has sumw2 + no sumw2) must give identical results
    for (inputs, label) in [(&[&f0, &f1][..], "fwd"), (&[&f1, &f0][..], "rev")] {
        let owned: Vec<RootFile<MemorySource>> = inputs
            .iter()
            .map(|rf| open_mem(rf.read(0, rf.header().end as usize).unwrap()))
            .collect();
        let (buf, report) =
            merge_sources(&owned, Cursor::new(Vec::new()), "merged.root", &opts).unwrap();
        assert_eq!(report.files_merged, 2, "{label}");
        assert_eq!(report.objects_merged, 20, "{label}");
        assert_eq!(report.directories_created, 3, "{label}");

        let out = open_mem(buf.into_inner());
        let h_mix = out.histogram_at("h_mix").unwrap();
        assert_eq!(h_mix.contents, vec![1.5, 1.0, 5.0, 3.5], "{label}");
        // Promoted sumw2 from f0 uses |contents[i]|: [1.0, 4.0, 3.0, 2.0] + [0.25, 9.0, 1.0, 2.25]
        assert_eq!(h_mix.sumw2, vec![1.25, 13.0, 4.0, 4.25], "{label}");
        assert_eq!(h_mix.entries, 12.0, "{label}");
        assert_eq!(
            (h_mix.tsumw, h_mix.tsumw2, h_mix.tsumwx, h_mix.tsumwx2),
            (6.0, 17.0, 8.0, 11.5),
            "{label}"
        );

        let h_plain = out.histogram_at("h_plain").unwrap();
        assert!(h_plain.sumw2.is_empty(), "{label}");
        assert_eq!(h_plain.contents, vec![0.0, 3.0, 5.0, 0.0], "{label}");
        assert_eq!(
            h_plain.x_axis.labels,
            vec![(1, "SR".into()), (2, "CR".into())]
        );

        assert_eq!(
            out.histogram_at("kinds1d/TH1C").unwrap().values(),
            &[21.0, 41.0]
        );
        assert_eq!(
            out.histogram_at("kinds1d/TH1L").unwrap().values(),
            &[21.0, 41.0]
        );
        let h2d = out.histogram2d_at("kinds2d/TH2D").unwrap();
        assert!(!h2d.sumw2.is_empty());
        assert_eq!(h2d.contents[h2d.cell(1, 1).unwrap()], 3.0);
        assert_eq!(h2d.sumw2[h2d.cell(1, 1).unwrap()], 1.5); // |1.0| + 0.5
        let h3d = out.histogram3d_at("kinds3d/TH3D").unwrap();
        assert_eq!(h3d.contents[h3d.cell(2, 2, 2).unwrap()], 17.0);
        assert_eq!(h3d.sumw2[h3d.cell(2, 2, 2).unwrap()], 2.0);
        assert_eq!(
            out.histogram3d_at("kinds3d/TH3I").unwrap().contents[h3d.cell(2, 2, 2).unwrap()],
            17.0
        );
    }
}

// ---------------------------------------------------------------------------
// 3. Profiles (1D/2D/3D) with bin_sumw2 promotion
// ---------------------------------------------------------------------------

#[test]
fn merge_profiles_1d_2d_3d_and_bin_sumw2_promotion() {
    let ax = Axis::Fixed {
        bins: 2,
        min: 0.0,
        max: 2.0,
    };
    let make = |idx: usize| -> RootFile<MemorySource> {
        let mut fw = FileWriter::new(
            Cursor::new(Vec::new()),
            &format!("p{idx}.root"),
            &fixed_write_opts(Compression::None),
        )
        .unwrap();

        // 1D: file 0 unweighted (empty bin_sumw2), file 1 weighted (non-empty bin_sumw2)
        let mut p1 = Profile::new("p1", "1D", ax.clone());
        p1.histogram.contents[1] = 10.0 * (idx as f64 + 1.0);
        p1.histogram.sumw2[1] = 100.0 * (idx as f64 + 1.0);
        p1.bin_entries[1] = 2.0 + idx as f64;
        if idx == 1 {
            p1.bin_sumw2 = vec![0.0, 9.0, 0.0, 0.0];
        }
        p1.histogram.entries = Some(2.0 + idx as f64);
        fw.add_profile("", &p1).unwrap();

        // 2D: both unweighted (bin_sumw2 stays empty)
        let mut p2 = Profile::new_2d("p2", "2D", ax.clone(), ax.clone());
        let c2 = 1 + 4; // (1, 1)
        p2.histogram.contents[c2] = 5.0 + idx as f64;
        p2.histogram.sumw2[c2] = 25.0 + idx as f64;
        p2.bin_entries[c2] = 1.0;
        p2.histogram.entries = Some(1.0);
        fw.add_profile("", &p2).unwrap();

        // 3D: both weighted
        let mut p3 = Profile::new_3d("p3", "3D", ax.clone(), ax.clone(), ax.clone());
        let c3 = 1 + 4 * (1 + 4); // (1, 1, 1) = 21
        p3.histogram.contents[c3] = 12.0 * (idx as f64 + 1.0);
        p3.histogram.sumw2[c3] = 144.0 * (idx as f64 + 1.0);
        p3.bin_entries[c3] = 2.0;
        p3.bin_sumw2 = vec![0.0; 64];
        p3.bin_sumw2[c3] = 4.0 + idx as f64;
        p3.histogram.entries = Some(1.0 + idx as f64);
        fw.add_profile("sub", &p3).unwrap();

        open_mem(fw.finish().unwrap().into_inner())
    };

    let (buf, report) = merge_sources(
        &[make(0), make(1)],
        Cursor::new(Vec::new()),
        "profiles.root",
        &fixed_merge_opts(Compression::Zstd(3)),
    )
    .unwrap();
    assert_eq!(report.objects_merged, 3);
    assert_eq!(report.directories_created, 1);

    let out = open_mem(buf.into_inner());
    let p1 = out.profile_at("p1").unwrap();
    assert_eq!(p1.bins.sum_wy[1], 30.0);
    assert_eq!(p1.bins.sum_wy2[1], 300.0);
    assert_eq!(p1.bins.bin_entries[1], 5.0);
    // f0 promoted bin_sumw2 from bin_entries (= 2.0) + f1's 9.0 = 11.0
    assert_eq!(p1.bins.bin_sumw2[1], 11.0);
    assert_eq!(p1.histogram.entries, 5.0);
    assert_eq!(p1.tsumwy, 30.0);
    assert_eq!(p1.tsumwy2, 300.0);

    let p2 = out.profile2d_at("p2").unwrap();
    assert!(p2.bins.bin_sumw2.is_empty());
    assert_eq!(p2.bins.sum_wy[5], 11.0);
    assert_eq!(p2.bins.bin_entries[5], 2.0);
    assert_eq!(p2.tsumwz, 11.0);

    let p3 = out.profile3d_at("sub/p3").unwrap();
    assert_eq!(p3.bins.sum_wy[21], 36.0);
    assert_eq!(p3.bins.sum_wy2[21], 432.0);
    assert_eq!(p3.bins.bin_entries[21], 4.0);
    assert_eq!(p3.bins.bin_sumw2[21], 9.0);
    assert_eq!(p3.histogram.entries, 3.0);
    assert_eq!(p3.tsumwt, 36.0);
    assert_eq!(p3.tsumwt2, 432.0);
}

// ---------------------------------------------------------------------------
// 4. TEfficiency (1D/2D/3D) and TGraph / TGraphErrors / TGraphAsymmErrors
// ---------------------------------------------------------------------------

#[test]
fn merge_efficiencies_and_graphs() {
    let ax = Axis::Fixed {
        bins: 2,
        min: 0.0,
        max: 2.0,
    };
    let make = |idx: usize| -> RootFile<MemorySource> {
        let mut fw = FileWriter::new(
            Cursor::new(Vec::new()),
            &format!("eg{idx}.root"),
            &fixed_write_opts(Compression::None),
        )
        .unwrap();

        // 1D TEfficiency with custom Wilson statistic & confidence level
        let p1 = Histogram::new(HistogramClass::TH1D, "eff1_passed", "p", ax.clone())
            .with_values(&[2.0 + idx as f64, 5.0]);
        let t1 = Histogram::new(HistogramClass::TH1D, "eff1_total", "t", ax.clone())
            .with_values(&[4.0 + idx as f64, 10.0]);
        let mut eff1 = Efficiency::new("eff1", "1D eff", p1, t1);
        eff1.statistic = EfficiencyStatistic::Wilson;
        eff1.confidence_level = 0.95;
        fw.add_efficiency("", &eff1).unwrap();

        // 2D TEfficiency
        let p2 = Histogram::new_2d(HistogramClass::TH2D, "p2", "p2", ax.clone(), ax.clone())
            .with_values(&[1.0, 2.0, 3.0, 4.0]);
        let t2 = Histogram::new_2d(HistogramClass::TH2D, "t2", "t2", ax.clone(), ax.clone())
            .with_values(&[2.0, 4.0, 6.0, 8.0]);
        fw.add_efficiency("", &Efficiency::new("eff2", "2D eff", p2, t2))
            .unwrap();

        // 3D TEfficiency
        let p3 = Histogram::new_3d(
            HistogramClass::TH3D,
            "p3",
            "p3",
            ax.clone(),
            ax.clone(),
            ax.clone(),
        )
        .with_values(&[1.0; 8]);
        let t3 = Histogram::new_3d(
            HistogramClass::TH3D,
            "t3",
            "t3",
            ax.clone(),
            ax.clone(),
            ax.clone(),
        )
        .with_values(&[2.0; 8]);
        fw.add_efficiency("", &Efficiency::new("eff3", "3D eff", p3, t3))
            .unwrap();

        // Graphs
        let g = Graph::new("g", "plain", vec![idx as f64], vec![10.0 * idx as f64]);
        let ge = Graph::with_errors(
            "ge",
            "errs",
            vec![idx as f64, idx as f64 + 0.5],
            vec![1.0, 2.0],
            vec![0.1, 0.1],
            vec![0.2, 0.3],
        );
        let gae = Graph::with_asymmetric_errors(
            "gae",
            "asymm",
            vec![idx as f64],
            vec![5.0 + idx as f64],
            vec![0.1],
            vec![0.2],
            vec![0.3],
            vec![0.4],
        );
        fw.add_graph("graphs", &g).unwrap();
        fw.add_graph("graphs", &ge).unwrap();
        fw.add_graph("graphs", &gae).unwrap();

        open_mem(fw.finish().unwrap().into_inner())
    };

    let (buf, report) = merge_sources(
        &[make(0), make(1), make(2)],
        Cursor::new(Vec::new()),
        "eg.root",
        &fixed_merge_opts(Compression::Zlib(1)),
    )
    .unwrap();
    assert_eq!(report.files_merged, 3);
    assert_eq!(report.objects_merged, 6);

    let out = open_mem(buf.into_inner());
    let eff1 = out.efficiency_at("eff1").unwrap();
    assert_eq!(eff1.statistic, EfficiencyStatistic::Wilson);
    assert_eq!(eff1.confidence_level, 0.95);
    assert_eq!(eff1.passed.contents(), &[0.0, 9.0, 15.0, 0.0]);
    assert_eq!(eff1.total.contents(), &[0.0, 15.0, 30.0, 0.0]);
    assert!((eff1.interval(1).unwrap().efficiency - 0.6).abs() < 1e-12);
    assert_eq!(out.efficiency_at("eff2").unwrap().dimension(), 2);
    assert_eq!(out.efficiency_at("eff3").unwrap().dimension(), 3);

    let g = out.graph_at("graphs/g").unwrap();
    assert_eq!(g.x, vec![0.0, 1.0, 2.0]);
    assert_eq!(g.y, vec![0.0, 10.0, 20.0]);

    let ge = out.graph_at("graphs/ge").unwrap();
    assert_eq!(ge.x, vec![0.0, 0.5, 1.0, 1.5, 2.0, 2.5]);
    assert_eq!(ge.ey_low, vec![0.2, 0.3, 0.2, 0.3, 0.2, 0.3]);

    let gae = out.graph_at("graphs/gae").unwrap();
    assert_eq!(gae.x, vec![0.0, 1.0, 2.0]);
    assert_eq!(gae.ex_low, vec![0.1, 0.1, 0.1]);
    assert_eq!(gae.ex_high, vec![0.2, 0.2, 0.2]);
    assert_eq!(gae.ey_low, vec![0.3, 0.3, 0.3]);
    assert_eq!(gae.ey_high, vec![0.4, 0.4, 0.4]);
}

// ---------------------------------------------------------------------------
// 5. TTrees: fast raw-basket copy vs re-encode fallback, codec mismatch,
//    embedded baskets, 32-bit v4 TBasket key-length rule, empty trees
// ---------------------------------------------------------------------------

fn rich_specs() -> Vec<BranchSpec> {
    vec![
        BranchSpec::new("s_bool", BranchKind::Scalar(Kind::Bool)),
        BranchSpec::new("s_i8", BranchKind::Scalar(Kind::I8)),
        BranchSpec::new("s_u8", BranchKind::Scalar(Kind::U8)),
        BranchSpec::new("s_i16", BranchKind::Scalar(Kind::I16)),
        BranchSpec::new("s_u16", BranchKind::Scalar(Kind::U16)),
        BranchSpec::new("s_i32", BranchKind::Scalar(Kind::I32)),
        BranchSpec::new("s_u32", BranchKind::Scalar(Kind::U32)),
        BranchSpec::new("s_i64", BranchKind::Scalar(Kind::I64)),
        BranchSpec::new("s_u64", BranchKind::Scalar(Kind::U64)),
        BranchSpec::new("s_f32", BranchKind::Scalar(Kind::F32)),
        BranchSpec::new("s_f64", BranchKind::Scalar(Kind::F64)),
        BranchSpec::new(
            "fix_d",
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
        BranchSpec::new("v_f64", BranchKind::Vector(Kind::F64)),
        BranchSpec::new("v_bool", BranchKind::Vector(Kind::Bool)),
        BranchSpec::new("s_std", BranchKind::StdString),
        BranchSpec::new("s_tstr", BranchKind::TString),
        BranchSpec::new("v_str", BranchKind::VectorString),
    ]
}

fn rich_batch(start: usize, count: usize) -> Vec<Column> {
    let idx: Vec<usize> = (start..start + count).collect();
    let mut fix_d = Vec::with_capacity(count * 3);
    for &i in &idx {
        fix_d.push(i as f64);
        fix_d.push(i as f64 + 0.25);
        fix_d.push(i as f64 * 2.0);
    }
    vec![
        Column::Bool(idx.iter().map(|&i| i % 2 == 0).collect()),
        Column::I8(idx.iter().map(|&i| ((i % 100) as i8) - 50).collect()),
        Column::U8(idx.iter().map(|&i| (i % 251) as u8).collect()),
        Column::I16(idx.iter().map(|&i| (i as i16).wrapping_mul(-7)).collect()),
        Column::U16(idx.iter().map(|&i| (i as u16).wrapping_mul(13)).collect()),
        Column::I32(idx.iter().map(|&i| i as i32 * 10 - 100).collect()),
        Column::U32(idx.iter().map(|&i| i as u32 * 100).collect()),
        Column::I64(idx.iter().map(|&i| i as i64 * -10_000).collect()),
        Column::U64(idx.iter().map(|&i| i as u64 * 100_000).collect()),
        Column::F32(idx.iter().map(|&i| i as f32 * 0.5).collect()),
        Column::F64(idx.iter().map(|&i| i as f64 * 1.25 + 0.5).collect()),
        Column::fixed_f64(3, fix_d),
        Column::I32(idx.iter().map(|&i| (i % 5) as i32).collect()),
        Column::counted_f32(
            "nJet",
            idx.iter()
                .map(|&i| (0..(i % 5)).map(|j| 20.0 + i as f32 + j as f32).collect())
                .collect(),
        ),
        Column::vec_f64(
            idx.iter()
                .map(|&i| (0..(i % 4)).map(|j| i as f64 + j as f64 * 0.1).collect())
                .collect(),
        ),
        Column::vec_bool(
            idx.iter()
                .map(|&i| (0..(i % 3)).map(|j| (i + j) % 2 == 1).collect())
                .collect(),
        ),
        Column::StdString(
            idx.iter()
                .map(|&i| {
                    if i % 4 == 0 {
                        String::new()
                    } else {
                        format!("std_{i}")
                    }
                })
                .collect(),
        ),
        Column::TString(
            idx.iter()
                .map(|&i| {
                    if i % 5 == 0 {
                        "T".repeat(265)
                    } else {
                        format!("ts_{i}")
                    }
                })
                .collect(),
        ),
        Column::VectorString(
            idx.iter()
                .map(|&i| {
                    if i % 3 == 0 {
                        vec![]
                    } else {
                        vec![format!("a_{i}"), format!("b_{i}")]
                    }
                })
                .collect(),
        ),
    ]
}

fn make_rich_tree_file(start: usize, count: usize, codec: Compression) -> RootFile<MemorySource> {
    let mut opts = fixed_write_opts(codec);
    opts.basket_size = 512; // force multi-basket streams on every branch
    let mut fw = FileWriter::new(Cursor::new(Vec::new()), "rtree.root", &opts).unwrap();
    let mut tw = fw
        .create_tree("ntuple", "Events", "rich events", rich_specs())
        .unwrap();
    if count > 0 {
        tw.fill_batch(&rich_batch(start, count)).unwrap();
    }
    tw.finish().unwrap();
    open_mem(fw.finish().unwrap().into_inner())
}

fn verify_rich_merged(rf: &RootFile<MemorySource>, total: usize) {
    let t = rf.tree_at("ntuple/Events").unwrap();
    assert_eq!(t.entries as usize, total);
    let expected = rich_batch(0, total);
    let specs = rich_specs();

    let s_f64 = rf
        .read_range(t.branch("s_f64").unwrap(), 0, total as i64)
        .unwrap()
        .to_f64_vec()
        .unwrap();
    if let Column::F64(want) = &expected[10] {
        assert_eq!(&s_f64, want);
    }
    let s_i64 = rf
        .read_range(t.branch("s_i64").unwrap(), 0, total as i64)
        .unwrap()
        .to_i64_vec()
        .unwrap();
    if let Column::I64(want) = &expected[7] {
        assert_eq!(&s_i64, want);
    }
    let fd = rf
        .read_range(t.branch("fix_d").unwrap(), 0, total as i64)
        .unwrap();
    assert_eq!(fd.counts, Some(vec![3; total]));
    if let Column::FixedArray { values, .. } = &expected[11] {
        assert_eq!(&fd.bytes, values);
    }
    let jp = rf
        .read_range(t.branch("Jet_pt").unwrap(), 0, total as i64)
        .unwrap();
    if let Column::Counted { counts, values, .. } = &expected[13] {
        assert_eq!(jp.counts.as_ref(), Some(counts));
        assert_eq!(&jp.bytes, values);
    }
    let vf64 = rf
        .read_range(t.branch("v_f64").unwrap(), 0, total as i64)
        .unwrap();
    if let Column::Vector { counts, values, .. } = &expected[14] {
        assert_eq!(vf64.counts.as_ref(), Some(counts));
        assert_eq!(&vf64.bytes, values);
    }
    let got_std = rf
        .read_strings(t.branch("s_std").unwrap(), 0, total as i64)
        .unwrap();
    if let Column::StdString(want) = &expected[16] {
        assert_eq!(&got_std, want);
    }
    let got_tstr = rf
        .read_strings(t.branch("s_tstr").unwrap(), 0, total as i64)
        .unwrap();
    if let Column::TString(want) = &expected[17] {
        assert_eq!(&got_tstr, want);
    }
    let got_vstr = rf
        .read_string_vectors(t.branch("v_str").unwrap(), 0, total as i64)
        .unwrap();
    if let Column::VectorString(want) = &expected[18] {
        assert_eq!(&got_vstr, want);
    }
    assert_eq!(t.branches.len(), specs.len());
}

#[test]
fn merge_trees_fast_copy_all_codecs_and_reencode_fallback() {
    for codec in [
        Compression::None,
        Compression::Zlib(4),
        Compression::Lz4(4),
        Compression::Zstd(3),
    ] {
        let f0 = make_rich_tree_file(0, 0, codec); // empty first file
        let f1 = make_rich_tree_file(0, 60, codec);
        let f2 = make_rich_tree_file(60, 75, codec);

        // Fast copy enabled + matching codec -> must fast copy!
        let (buf_fast, rep_fast) = merge_sources(
            &[f0, f1, f2],
            Cursor::new(Vec::new()),
            "fast.root",
            &fixed_merge_opts(codec).with_fast_tree_copy(true),
        )
        .unwrap();
        assert_eq!(rep_fast.trees_merged, 1, "{codec:?}");
        assert_eq!(rep_fast.trees_fast_copied, 1, "{codec:?}");
        assert_eq!(rep_fast.trees_reencoded, 0, "{codec:?}");
        verify_rich_merged(&open_mem(buf_fast.into_inner()), 135);

        // Fast copy disabled -> must re-encode in bounded batches (small batch size = 19)
        let f1b = make_rich_tree_file(0, 60, codec);
        let f2b = make_rich_tree_file(60, 75, codec);
        let (buf_re, rep_re) = merge_sources(
            &[f1b, f2b],
            Cursor::new(Vec::new()),
            "re.root",
            &fixed_merge_opts(codec)
                .with_fast_tree_copy(false)
                .with_tree_batch_entries(19),
        )
        .unwrap();
        assert_eq!(rep_re.trees_merged, 1, "{codec:?}");
        assert_eq!(rep_re.trees_fast_copied, 0, "{codec:?}");
        assert_eq!(rep_re.trees_reencoded, 1, "{codec:?}");
        verify_rich_merged(&open_mem(buf_re.into_inner()), 135);
    }

    // Codec mismatch fallback: Zlib input + Lz4 input merged into Zstd output (with fast_tree_copy=true)
    let f_zl = make_rich_tree_file(0, 50, Compression::Zlib(4));
    let f_l4 = make_rich_tree_file(50, 50, Compression::Lz4(4));
    let (buf_mix, rep_mix) = merge_sources(
        &[f_zl, f_l4],
        Cursor::new(Vec::new()),
        "mixed_codec.root",
        &fixed_merge_opts(Compression::Zstd(3)).with_fast_tree_copy(true),
    )
    .unwrap();
    assert_eq!(rep_mix.trees_merged, 1);
    assert_eq!(rep_mix.trees_fast_copied, 0);
    assert_eq!(rep_mix.trees_reencoded, 1);
    verify_rich_merged(&open_mem(buf_mix.into_inner()), 100);

    // None input merged into Zlib output must NOT fast-copy uncompressed baskets when compression requested
    let f_none1 = make_rich_tree_file(0, 40, Compression::None);
    let f_none2 = make_rich_tree_file(40, 40, Compression::None);
    let (buf_comp, rep_comp) = merge_sources(
        &[f_none1, f_none2],
        Cursor::new(Vec::new()),
        "none_to_zlib.root",
        &fixed_merge_opts(Compression::Zlib(4)).with_fast_tree_copy(true),
    )
    .unwrap();
    assert_eq!(rep_comp.trees_fast_copied, 0);
    assert_eq!(rep_comp.trees_reencoded, 1);
    verify_rich_merged(&open_mem(buf_comp.into_inner()), 80);

    // Embedded basket fixture: F2 schema-agnostic fast copy materializes embedded baskets onto disk
    // compressed with the target codec instead of needing full row-by-row re-encoding.
    let emb1 = fixture("embedded_basket.root");
    let emb2 = fixture("embedded_basket.root");
    let orig_t = emb1.tree("Events").unwrap();
    let orig_x = emb1
        .read_range(orig_t.branch("x").unwrap(), 0, orig_t.entries)
        .unwrap()
        .to_f32_vec()
        .unwrap();
    let (buf_emb, rep_emb) = merge_sources(
        &[emb1, emb2],
        Cursor::new(Vec::new()),
        "emb_merged.root",
        &fixed_merge_opts(Compression::Zlib(1)).with_fast_tree_copy(true),
    )
    .unwrap();
    assert_eq!(rep_emb.trees_merged, 1);
    assert_eq!(rep_emb.trees_fast_copied, 1);
    assert_eq!(rep_emb.trees_reencoded, 0);
    let out_emb = open_mem(buf_emb.into_inner());
    let merged_t = out_emb.tree("Events").unwrap();
    assert_eq!(merged_t.entries, orig_t.entries * 2);
    let got_x = out_emb
        .read_range(merged_t.branch("x").unwrap(), 0, merged_t.entries)
        .unwrap()
        .to_f32_vec()
        .unwrap();
    let mut want_x = orig_x.clone();
    want_x.extend_from_slice(&orig_x);
    assert_eq!(got_x, want_x);
}

/// Rewrite a single-basket `FileWriter` ROOT file's basket key from v1004 (64-bit, keylen = K) to v4
/// (32-bit, keylen = K - 8), shifting entry offsets by -8 for variable-size baskets, so we can test the
/// critical ROOT format rule:
/// - Fixed-size branches (entry_offset_len <= 0) STILL fast-copy cleanly across key_len changes!
/// - Variable-size branches (entry_offset_len > 0) MUST fall back to re-encode when src_key_len != dst_key_len!
fn convert_first_basket_to_v4_32bit(
    mut bytes: Vec<u8>,
    tree_name: &str,
    branch_name: &str,
    is_variable: bool,
) -> Vec<u8> {
    let rf = open_mem(bytes.clone());
    let t = rf.tree(tree_name).unwrap();
    let br = t.branch(branch_name).unwrap();
    let seek = br.basket_seek[0] as usize;
    let nbytes = br.basket_bytes[0] as usize;
    let bk = &bytes[seek..seek + nbytes];

    // Parse v1004 header fields
    let obj_len = u32::from_be_bytes(bk[6..10].try_into().unwrap()) as usize;
    let dt = u32::from_be_bytes(bk[10..14].try_into().unwrap());
    let old_kl = u16::from_be_bytes(bk[14..16].try_into().unwrap()) as usize;
    let cycle = u16::from_be_bytes(bk[16..18].try_into().unwrap());
    let seek_key = u64::from_be_bytes(bk[18..26].try_into().unwrap()) as u32;
    let seek_pdir = u64::from_be_bytes(bk[26..34].try_into().unwrap()) as u32;
    let strings_and_tb = &bk[34..old_kl];
    let tb_off = strings_and_tb.len() - 19;
    let old_last =
        i32::from_be_bytes(strings_and_tb[tb_off + 14..tb_off + 18].try_into().unwrap()) as usize;
    let data_len = old_last - old_kl;
    let new_kl = old_kl - 8;
    let new_last = new_kl + data_len;

    let mut payload = bk[old_kl..].to_vec();
    assert_eq!(payload.len(), obj_len, "helper expects uncompressed basket");
    if is_variable {
        // Shift every entry offset by -8 so the v4 basket itself is 100% valid ROOT format!
        let n_off =
            i32::from_be_bytes(payload[data_len..data_len + 4].try_into().unwrap()) as usize;
        for i in 0..(n_off - 1) {
            let pos = data_len + 4 + i * 4;
            let off = i32::from_be_bytes(payload[pos..pos + 4].try_into().unwrap());
            payload[pos..pos + 4].copy_from_slice(&(off - 8).to_be_bytes());
        }
    }

    // Build v4 32-bit TBasket key (8 bytes shorter) and pad 8 zero bytes after payload; keep fNbytes = new_kl + payload.len()
    let new_nbytes = new_kl + payload.len();
    let mut new_bk = Vec::with_capacity(new_nbytes);
    new_bk.extend_from_slice(&(new_nbytes as i32).to_be_bytes());
    new_bk.extend_from_slice(&4i16.to_be_bytes()); // v4 32-bit TKey!
    new_bk.extend_from_slice(&(obj_len as i32).to_be_bytes());
    new_bk.extend_from_slice(&dt.to_be_bytes());
    new_bk.extend_from_slice(&(new_kl as i16).to_be_bytes());
    new_bk.extend_from_slice(&cycle.to_be_bytes());
    new_bk.extend_from_slice(&seek_key.to_be_bytes());
    new_bk.extend_from_slice(&seek_pdir.to_be_bytes());
    let mut patched_tb = strings_and_tb.to_vec();
    patched_tb[tb_off + 14..tb_off + 18].copy_from_slice(&(new_last as i32).to_be_bytes());
    new_bk.extend_from_slice(&patched_tb);
    assert_eq!(new_bk.len(), new_kl);
    new_bk.extend_from_slice(&payload);
    assert_eq!(new_bk.len(), new_nbytes);

    bytes[seek..seek + new_nbytes].copy_from_slice(&new_bk);
    // Patch fBasketBytes[0] inside the uncompressed TTree object record (search for the exact 4-byte nbytes
    // preceded by the fBasketBytes presence byte 1 and followed by 9 zero i32s).
    let tree_key = rf.key(tree_name).unwrap();
    let tstart = tree_key.seek_key as usize + tree_key.key_len as usize;
    let tend = tree_key.seek_key as usize + tree_key.nbytes as usize;
    let mut pat = Vec::with_capacity(1 + 4 * 10);
    pat.push(1u8);
    pat.extend_from_slice(&(nbytes as i32).to_be_bytes());
    pat.resize(1 + 4 * 10, 0);
    let rel = bytes[tstart..tend]
        .windows(pat.len())
        .position(|w| w == pat.as_slice())
        .expect("locate fBasketBytes in uncompressed TTree");
    bytes[tstart + rel + 1..tstart + rel + 5].copy_from_slice(&(new_nbytes as i32).to_be_bytes());

    // Verify our synthetic v4 basket file reads back cleanly!
    let check_rf = open_mem(bytes.clone());
    let check_t = check_rf.tree(tree_name).unwrap();
    let check_b = check_t.branch(branch_name).unwrap();
    let read_bk = check_rf.read_basket(check_b, 0).unwrap();
    assert_eq!(read_bk.key.version, 4);
    assert_eq!(read_bk.key.key_len as usize, new_kl);
    bytes
}

#[test]
fn fast_copy_respects_32bit_vs_64bit_basket_keylen_rule() {
    // 1. Fixed-size branch with 32-bit v4 TBasket (src_key_len != dst_key_len): MUST fast-copy!
    let mut d_fixed = Directory::new();
    d_fixed
        .add_tree(Tree::new(
            "t",
            vec![("x".into(), Column::F64(vec![1.5, 2.5, 3.5, 4.5]))],
        ))
        .unwrap();
    let raw_fixed = d_fixed
        .to_bytes("f.root", &fixed_write_opts(Compression::None))
        .unwrap();
    let v4_fixed = convert_first_basket_to_v4_32bit(raw_fixed, "t", "x", false);
    let (buf_fixed, rep_fixed) = merge_sources(
        &[open_mem(v4_fixed.clone()), open_mem(v4_fixed)],
        Cursor::new(Vec::new()),
        "out_fixed.root",
        &fixed_merge_opts(Compression::None).with_fast_tree_copy(true),
    )
    .unwrap();
    assert_eq!(
        rep_fixed.trees_fast_copied, 1,
        "fixed-size v4 basket should fast-copy across key_len change"
    );
    assert_eq!(rep_fixed.trees_reencoded, 0);
    let out_f = open_mem(buf_fixed.into_inner());
    let tf = out_f.tree("t").unwrap();
    assert_eq!(
        out_f
            .read_range(tf.branch("x").unwrap(), 0, 8)
            .unwrap()
            .to_f64_vec()
            .unwrap(),
        vec![1.5, 2.5, 3.5, 4.5, 1.5, 2.5, 3.5, 4.5]
    );

    // 2. Variable-size branch with 32-bit v4 TBasket (src_key_len != dst_key_len): MUST fall back to re-encode!
    let mut d_var = Directory::new();
    d_var
        .add_tree(Tree::new(
            "t",
            vec![(
                "s".into(),
                Column::StdString(vec!["alpha".into(), "beta".into(), "gamma".into()]),
            )],
        ))
        .unwrap();
    let raw_var = d_var
        .to_bytes("v.root", &fixed_write_opts(Compression::None))
        .unwrap();
    let v4_var = convert_first_basket_to_v4_32bit(raw_var, "t", "s", true);
    let (buf_var, rep_var) = merge_sources(
        &[open_mem(v4_var.clone()), open_mem(v4_var)],
        Cursor::new(Vec::new()),
        "out_var.root",
        &fixed_merge_opts(Compression::None).with_fast_tree_copy(true),
    )
    .unwrap();
    assert_eq!(
        rep_var.trees_fast_copied, 0,
        "variable-size v4 basket with key_len change must fall back"
    );
    assert_eq!(rep_var.trees_reencoded, 1);
    let out_v = open_mem(buf_var.into_inner());
    let tv = out_v.tree("t").unwrap();
    assert_eq!(
        out_v.read_strings(tv.branch("s").unwrap(), 0, 6).unwrap(),
        vec!["alpha", "beta", "gamma", "alpha", "beta", "gamma"]
    );
}

// ---------------------------------------------------------------------------
// 6. Format 1.0 ROOT::RNTuple multi-cluster append
// ---------------------------------------------------------------------------

#[test]
fn merge_rntuples_multi_cluster_all_types() {
    let schema = RNTupleSchema::new()
        .with_description("physics events")
        .field("id", FieldSpec::I64)
        .field("pt", FieldSpec::F32)
        .field("flag", FieldSpec::Bool)
        .field("label", FieldSpec::String)
        .field("jets", FieldSpec::rvec(FieldSpec::F32))
        .field("pos", FieldSpec::array(3, FieldSpec::F64))
        .field("opt_w", FieldSpec::optional(FieldSpec::F64))
        .field(
            "rec",
            FieldSpec::untyped_record(vec![
                ("a", FieldSpec::I32),
                ("b", FieldSpec::vector(FieldSpec::String)),
            ]),
        );

    let make_rnt =
        |clusters: &[std::ops::Range<i64>], codec: Compression| -> RootFile<MemorySource> {
            let mut fw = FileWriter::new(
                Cursor::new(Vec::new()),
                "rnt.root",
                &fixed_write_opts(codec),
            )
            .unwrap();
            let ropts = RNTupleWriteOptions::default().with_compression(codec);
            let mut rns = fw
                .create_rntuple("data", "Events", schema.clone(), ropts)
                .unwrap();
            for range in clusters {
                for i in range.clone() {
                    rns.fill(&[
                        EntryValue::I64(i),
                        EntryValue::F32(i as f32 * 1.5),
                        EntryValue::Bool(i % 2 == 0),
                        EntryValue::String(format!("ev_{i}")),
                        EntryValue::List(vec![
                            EntryValue::F32(10.0 + i as f32),
                            EntryValue::F32(20.0 + i as f32),
                        ]),
                        EntryValue::List(vec![
                            EntryValue::F64(i as f64),
                            EntryValue::F64(i as f64 + 1.0),
                            EntryValue::F64(i as f64 + 2.0),
                        ]),
                        EntryValue::Option(if i % 3 == 0 {
                            None
                        } else {
                            Some(Box::new(EntryValue::F64(i as f64 * 0.5)))
                        }),
                        EntryValue::Record(vec![
                            EntryValue::I32(i as i32 * 10),
                            EntryValue::List(vec![EntryValue::String(format!("tag_{i}"))]),
                        ]),
                    ])
                    .unwrap();
                }
                rns.commit_cluster().unwrap();
            }
            rns.finish().unwrap();
            open_mem(fw.finish().unwrap().into_inner())
        };

    let f0 = make_rnt(&[0..4, 4..7], Compression::None); // 2 clusters
    let f1 = make_rnt(&[], Compression::Zlib(1)); // 0 clusters (empty)
    let f2 = make_rnt(&[7..12, 12..15], Compression::Lz4(4)); // 2 clusters

    let (buf, report) = merge_sources(
        &[f0, f1, f2],
        Cursor::new(Vec::new()),
        "merged_rnt.root",
        &fixed_merge_opts(Compression::Zstd(3)),
    )
    .unwrap();
    assert_eq!(report.files_merged, 3);
    assert_eq!(report.rntuples_merged, 1);
    assert_eq!(report.directories_created, 1);

    let out = open_mem(buf.into_inner());
    let nt = out.rntuple_at("data/Events").unwrap();
    assert_eq!(nt.entries, 15);
    assert_eq!(nt.clusters.len(), 4);
    assert_eq!(nt.description, "physics events");

    let ids = out
        .read_field(&nt, "id", 0, 15)
        .unwrap()
        .into_values()
        .unwrap()
        .to_i64_vec()
        .unwrap();
    assert_eq!(ids, (0..15i64).collect::<Vec<_>>());
    let flags = out
        .read_field(&nt, "flag", 0, 15)
        .unwrap()
        .into_values()
        .unwrap()
        .to_bool_vec()
        .unwrap();
    assert_eq!(flags, (0..15).map(|i| i % 2 == 0).collect::<Vec<_>>());
    let FieldData::Strings { offsets, bytes } = out.read_field(&nt, "label", 0, 15).unwrap() else {
        panic!("expected strings");
    };
    let labels: Vec<String> = offsets
        .windows(2)
        .map(|w| {
            std::str::from_utf8(&bytes[w[0] as usize..w[1] as usize])
                .unwrap()
                .to_string()
        })
        .collect();
    assert_eq!(
        labels,
        (0..15).map(|i| format!("ev_{i}")).collect::<Vec<_>>()
    );

    let FieldData::Optional { valid, items } = out.read_field(&nt, "opt_w", 0, 15).unwrap() else {
        panic!("expected optional");
    };
    assert_eq!(valid, (0..15).map(|i| i % 3 != 0).collect::<Vec<_>>());
    assert_eq!(items.into_values().unwrap().to_f64_vec().unwrap().len(), 10);

    let FieldData::Array { size, items } = out.read_field(&nt, "pos", 0, 15).unwrap() else {
        panic!("expected array");
    };
    assert_eq!(size, 3);
    assert_eq!(
        items.into_values().unwrap().to_f64_vec().unwrap()[0..6],
        [0.0, 1.0, 2.0, 1.0, 2.0, 3.0]
    );
}

// ---------------------------------------------------------------------------
// 7. Metadata keys & conflict policies
// ---------------------------------------------------------------------------

#[test]
fn merge_metadata_conflict_policies() {
    let make = |val_i32: i32, str_val: &str, named_title: &str| -> RootFile<MemorySource> {
        let mut fw = FileWriter::new(
            Cursor::new(Vec::new()),
            "m.root",
            &fixed_write_opts(Compression::None),
        )
        .unwrap();
        fw.add_parameter("", &Parameter::i32("run_type", val_i32))
            .unwrap();
        fw.add_parameter("", &Parameter::bool("is_mc", true))
            .unwrap();
        fw.add_obj_string("", "campaign", &ObjString::new(str_val))
            .unwrap();
        fw.add_named("", &Named::new("git_rev", named_title))
            .unwrap();
        open_mem(fw.finish().unwrap().into_inner())
    };

    // Identical metadata succeeds under ErrorOnMismatch; TParameter sums by default (hadd semantics)
    let (buf_ok, rep_ok) = merge_sources(
        &[make(1, "Run3", "abc123"), make(1, "Run3", "abc123")],
        Cursor::new(Vec::new()),
        "same.root",
        &fixed_merge_opts(Compression::None)
            .with_metadata_conflict(MetadataConflictPolicy::ErrorOnMismatch),
    )
    .unwrap();
    assert_eq!(rep_ok.objects_merged, 4);
    let out_ok = open_mem(buf_ok.into_inner());
    assert_eq!(
        out_ok.parameter_at("run_type").unwrap().value.as_i64(),
        Some(2)
    );
    assert_eq!(
        out_ok.parameter_at("is_mc").unwrap().value.as_bool(),
        Some(true)
    );
    assert_eq!(out_ok.obj_string_at("campaign").unwrap().value, "Run3");
    assert_eq!(out_ok.named_at("git_rev").unwrap().title, "abc123");

    // Differing TObjString / TNamed under KeepFirst keep the first file's value; TParameter sums (1 + 2 = 3)
    let (buf_first, _) = merge_sources(
        &[make(1, "Run3", "abc123"), make(2, "Run4", "def456")],
        Cursor::new(Vec::new()),
        "first.root",
        &fixed_merge_opts(Compression::None)
            .with_metadata_conflict(MetadataConflictPolicy::KeepFirst),
    )
    .unwrap();
    let out_first = open_mem(buf_first.into_inner());
    assert_eq!(
        out_first.parameter_at("run_type").unwrap().value.as_i64(),
        Some(3)
    );
    assert_eq!(out_first.obj_string_at("campaign").unwrap().value, "Run3");
    assert_eq!(out_first.named_at("git_rev").unwrap().title, "abc123");

    // Differing TParameter values do NOT error under ErrorOnMismatch (they merge per EStatusBits)
    let (buf_param_ok, _) = merge_sources(
        &[make(1, "Run3", "abc123"), make(2, "Run3", "abc123")],
        Cursor::new(Vec::new()),
        "param_ok.root",
        &fixed_merge_opts(Compression::None)
            .with_metadata_conflict(MetadataConflictPolicy::ErrorOnMismatch),
    )
    .unwrap();
    let out_param_ok = open_mem(buf_param_ok.into_inner());
    assert_eq!(
        out_param_ok
            .parameter_at("run_type")
            .unwrap()
            .value
            .as_i64(),
        Some(3)
    );

    // Differing TObjString / TNamed under ErrorOnMismatch fail with Error::Unsupported
    for (a, b) in [
        (make(1, "Run3", "abc123"), make(1, "Run4", "abc123")),
        (make(1, "Run3", "abc123"), make(1, "Run3", "def456")),
    ] {
        let err = merge_sources(
            &[a, b],
            Cursor::new(Vec::new()),
            "err.root",
            &fixed_merge_opts(Compression::None)
                .with_metadata_conflict(MetadataConflictPolicy::ErrorOnMismatch),
        )
        .unwrap_err();
        assert!(
            matches!(err, Error::Unsupported(_)),
            "expected Unsupported, got {err:?}"
        );
    }
}

// ---------------------------------------------------------------------------
// 8. Nested directories, disjoint keys, multi-cycle inputs, 64-bit upgrade, merge_files
// ---------------------------------------------------------------------------

#[test]
fn merge_nested_dirs_disjoint_keys_64bit_upgrade_and_disk_files() {
    let dir = temp_dir("nested64");
    let p1 = dir.join("in1.root");
    let p2 = dir.join("in2.root");
    let out_path = dir.join("merged.root");

    // in1: nested dirs, empty dir, disjoint key h_only1, shared key h_shared (with cycle 1 & cycle 2 via UPDATE!)
    {
        let mut fw = FileWriter::create(&p1, &fixed_write_opts(Compression::None)).unwrap();
        fw.mkdir("a/b/empty_dir").unwrap();
        let h1 = Histogram::new(
            HistogramClass::TH1D,
            "h_only1",
            "only1",
            Axis::Fixed {
                bins: 2,
                min: 0.0,
                max: 2.0,
            },
        )
        .with_values(&[1.0, 2.0]);
        let h_old = Histogram::new(
            HistogramClass::TH1D,
            "h_shared",
            "old cycle",
            Axis::Fixed {
                bins: 2,
                min: 0.0,
                max: 2.0,
            },
        )
        .with_values(&[999.0, 999.0]);
        fw.add_histogram("a/b", &h1).unwrap();
        fw.add_histogram("a/b", &h_old).unwrap();
        fw.add_tree(
            "trees",
            &Tree::new(
                "t",
                vec![(
                    "v".into(),
                    Column::F64((0..400).map(|i| i as f64).collect()),
                )],
            ),
        )
        .unwrap();
        fw.finish().unwrap();

        // Bump cycle of a/b/h_shared to cycle 2 (merge must read latest cycle only!)
        let mut fu = FileUpdater::open(&p1, &fixed_write_opts(Compression::None)).unwrap();
        let h_new = Histogram::new(
            HistogramClass::TH1D,
            "h_shared",
            "new cycle",
            Axis::Fixed {
                bins: 2,
                min: 0.0,
                max: 2.0,
            },
        )
        .with_values(&[10.0, 20.0]);
        fu.add_histogram("a/b", &h_new).unwrap();
        fu.finish().unwrap();
    }

    // in2: shared a/b/h_shared, new dir c/d with disjoint h_only2, shared trees/t
    {
        let mut fw = FileWriter::create(&p2, &fixed_write_opts(Compression::None)).unwrap();
        let h2 = Histogram::new(
            HistogramClass::TH1D,
            "h_shared",
            "from2",
            Axis::Fixed {
                bins: 2,
                min: 0.0,
                max: 2.0,
            },
        )
        .with_values(&[5.0, 7.0]);
        let h_only2 = Histogram::new(
            HistogramClass::TH1D,
            "h_only2",
            "only2",
            Axis::Fixed {
                bins: 2,
                min: 0.0,
                max: 2.0,
            },
        )
        .with_values(&[3.0, 4.0]);
        fw.add_histogram("a/b", &h2).unwrap();
        fw.add_histogram("c/d", &h_only2).unwrap();
        fw.add_tree(
            "trees",
            &Tree::new(
                "t",
                vec![(
                    "v".into(),
                    Column::F64((400..800).map(|i| i as f64).collect()),
                )],
            ),
        )
        .unwrap();
        fw.finish().unwrap();
    }

    // Force 64-bit auto-upgrade via large_file_threshold = 4096!
    let opts = fixed_merge_opts(Compression::None).with_large_file_threshold(4096);
    let report: MergeReport = merge_files(&[&p1, &p2], &out_path, &opts).unwrap();
    assert_eq!(report.files_merged, 2);
    assert_eq!(report.objects_merged, 3);
    assert_eq!(report.trees_merged, 1);
    assert_eq!(report.trees_fast_copied, 1);
    assert_eq!(report.directories_created, 6); // a, a/b, a/b/empty_dir, trees, c, c/d

    let out = RootFile::open(LocalFile::open(&out_path).unwrap()).unwrap();
    assert!(
        out.header().large(),
        "expected 64-bit TFile upgrade past 4096-byte threshold"
    );
    assert_eq!(out.directory_keys_at("a/b/empty_dir").unwrap().len(), 0);
    assert_eq!(
        out.histogram_at("a/b/h_only1").unwrap().values(),
        &[1.0, 2.0]
    );
    assert_eq!(
        out.histogram_at("a/b/h_shared").unwrap().values(),
        &[15.0, 27.0]
    ); // cycle 2 (10,20) + (5,7), NOT 999!
    assert_eq!(
        out.histogram_at("c/d/h_only2").unwrap().values(),
        &[3.0, 4.0]
    );
    let t = out.tree_at("trees/t").unwrap();
    assert_eq!(t.entries, 800);
    let vals = out
        .read_range(t.branch("v").unwrap(), 0, 800)
        .unwrap()
        .to_f64_vec()
        .unwrap();
    assert_eq!(vals, (0..800).map(|i| i as f64).collect::<Vec<_>>());

    let _ = std::fs::remove_dir_all(&dir);
}

// ---------------------------------------------------------------------------
// 9. Mismatch and unsupported error handling
// ---------------------------------------------------------------------------

#[test]
fn merge_refuses_incompatible_and_unsupported_inputs() {
    let opts = fixed_merge_opts(Compression::None);

    // Empty inputs
    let empty: &[RootFile<MemorySource>] = &[];
    assert!(matches!(
        merge_sources(empty, Cursor::new(Vec::new()), "e.root", &opts),
        Err(Error::Unsupported(_))
    ));

    let wrap_dir = |d: Directory| {
        open_mem(
            d.to_bytes("f.root", &fixed_write_opts(Compression::None))
                .unwrap(),
        )
    };

    // Incompatible histogram class mismatch (TH1I vs TH1D; note TH1F+TH1D is allowed!)
    let mut d1 = Directory::new();
    d1.add_histogram(Histogram::new(
        HistogramClass::TH1I,
        "h",
        "",
        Axis::Fixed {
            bins: 2,
            min: 0.0,
            max: 2.0,
        },
    ))
    .unwrap();
    let mut d2 = Directory::new();
    d2.add_histogram(Histogram::new(
        HistogramClass::TH1D,
        "h",
        "",
        Axis::Fixed {
            bins: 2,
            min: 0.0,
            max: 2.0,
        },
    ))
    .unwrap();
    assert!(matches!(
        merge_sources(
            &[wrap_dir(d1), wrap_dir(d2)],
            Cursor::new(Vec::new()),
            "o.root",
            &opts
        ),
        Err(Error::Unsupported(_))
    ));

    // Histogram axis range / binning mismatch
    let mut d1 = Directory::new();
    d1.add_histogram(Histogram::new(
        HistogramClass::TH1D,
        "h",
        "",
        Axis::Fixed {
            bins: 2,
            min: 0.0,
            max: 2.0,
        },
    ))
    .unwrap();
    let mut d2 = Directory::new();
    d2.add_histogram(Histogram::new(
        HistogramClass::TH1D,
        "h",
        "",
        Axis::Fixed {
            bins: 3,
            min: 0.0,
            max: 2.0,
        },
    ))
    .unwrap();
    assert!(matches!(
        merge_sources(
            &[wrap_dir(d1), wrap_dir(d2)],
            Cursor::new(Vec::new()),
            "o.root",
            &opts
        ),
        Err(Error::Unsupported(_))
    ));

    // Histogram label mismatch
    let mut d1 = Directory::new();
    let mut h1 = Histogram::new(
        HistogramClass::TH1D,
        "h",
        "",
        Axis::Fixed {
            bins: 2,
            min: 0.0,
            max: 2.0,
        },
    );
    h1.labels[0] = vec![(1, "ee".into())];
    d1.add_histogram(h1).unwrap();
    let mut d2 = Directory::new();
    let mut h2 = Histogram::new(
        HistogramClass::TH1D,
        "h",
        "",
        Axis::Fixed {
            bins: 2,
            min: 0.0,
            max: 2.0,
        },
    );
    h2.labels[0] = vec![(1, "mm".into())];
    d2.add_histogram(h2).unwrap();
    assert!(matches!(
        merge_sources(
            &[wrap_dir(d1), wrap_dir(d2)],
            Cursor::new(Vec::new()),
            "o.root",
            &opts
        ),
        Err(Error::Unsupported(_))
    ));

    // Profile error mode mismatch
    let mut d1 = Directory::new();
    let mut p1 = Profile::new(
        "p",
        "",
        Axis::Fixed {
            bins: 2,
            min: 0.0,
            max: 2.0,
        },
    );
    p1.error_mode = ProfileErrorMode::Mean;
    d1.add_profile(p1).unwrap();
    let mut d2 = Directory::new();
    let mut p2 = Profile::new(
        "p",
        "",
        Axis::Fixed {
            bins: 2,
            min: 0.0,
            max: 2.0,
        },
    );
    p2.error_mode = ProfileErrorMode::Spread;
    d2.add_profile(p2).unwrap();
    assert!(matches!(
        merge_sources(
            &[wrap_dir(d1), wrap_dir(d2)],
            Cursor::new(Vec::new()),
            "o.root",
            &opts
        ),
        Err(Error::Unsupported(_))
    ));

    // Graph class mismatch (TGraph vs TGraphErrors)
    let mut d1 = Directory::new();
    d1.add_graph(Graph::new("g", "", vec![1.0], vec![2.0]))
        .unwrap();
    let mut d2 = Directory::new();
    d2.add_graph(Graph::with_errors(
        "g",
        "",
        vec![1.0],
        vec![2.0],
        vec![0.1],
        vec![0.1],
    ))
    .unwrap();
    assert!(matches!(
        merge_sources(
            &[wrap_dir(d1), wrap_dir(d2)],
            Cursor::new(Vec::new()),
            "o.root",
            &opts
        ),
        Err(Error::Unsupported(_))
    ));

    // TEfficiency statistic mismatch
    let ax = Axis::Fixed {
        bins: 2,
        min: 0.0,
        max: 2.0,
    };
    let mut d1 = Directory::new();
    let e1 = Efficiency::new(
        "e",
        "",
        Histogram::new(HistogramClass::TH1D, "p", "", ax.clone()),
        Histogram::new(HistogramClass::TH1D, "t", "", ax.clone()),
    );
    d1.add_efficiency(e1).unwrap();
    let mut d2 = Directory::new();
    let mut e2 = Efficiency::new(
        "e",
        "",
        Histogram::new(HistogramClass::TH1D, "p", "", ax.clone()),
        Histogram::new(HistogramClass::TH1D, "t", "", ax),
    );
    e2.statistic = EfficiencyStatistic::Wilson;
    d2.add_efficiency(e2).unwrap();
    assert!(matches!(
        merge_sources(
            &[wrap_dir(d1), wrap_dir(d2)],
            Cursor::new(Vec::new()),
            "o.root",
            &opts
        ),
        Err(Error::Unsupported(_))
    ));

    // Tree schema mismatch
    let mut d1 = Directory::new();
    d1.add_tree(Tree::new("t", vec![("x".into(), Column::F64(vec![1.0]))]))
        .unwrap();
    let mut d2 = Directory::new();
    d2.add_tree(Tree::new("t", vec![("x".into(), Column::F32(vec![1.0]))]))
        .unwrap();
    assert!(matches!(
        merge_sources(
            &[wrap_dir(d1), wrap_dir(d2)],
            Cursor::new(Vec::new()),
            "o.root",
            &opts
        ),
        Err(Error::Unsupported(_))
    ));

    // Directory vs object conflict
    let mut d1 = Directory::new();
    d1.add_directory("clash", Directory::new()).unwrap();
    let mut d2 = Directory::new();
    d2.add_named(Named::new("clash", "not a dir")).unwrap();
    assert!(matches!(
        merge_sources(
            &[wrap_dir(d1), wrap_dir(d2)],
            Cursor::new(Vec::new()),
            "o.root",
            &opts
        ),
        Err(Error::Unsupported(_))
    ));

    // RNTuple schema mismatch
    let make_rnt = |spec: FieldSpec| -> RootFile<MemorySource> {
        let mut fw = FileWriter::new(
            Cursor::new(Vec::new()),
            "r.root",
            &fixed_write_opts(Compression::None),
        )
        .unwrap();
        let s = RNTupleSchema::new().field("x", spec);
        let rns = fw
            .create_rntuple("", "nt", s, RNTupleWriteOptions::default())
            .unwrap();
        rns.finish().unwrap();
        open_mem(fw.finish().unwrap().into_inner())
    };
    assert!(matches!(
        merge_sources(
            &[make_rnt(FieldSpec::I32), make_rnt(FieldSpec::I64)],
            Cursor::new(Vec::new()),
            "o.root",
            &opts
        ),
        Err(Error::Unsupported(_))
    ));

    // Unsupported object class in analysis_objects.root (TMatrix/TVector/THnSparse/etc.)
    let ao = fixture("analysis_objects.root");
    assert!(matches!(
        merge_sources(&[ao], Cursor::new(Vec::new()), "o.root", &opts),
        Err(Error::Unsupported(_))
    ));

    // Unsupported tree branch layout in tree_v05.root (TLeafF16/TLeafD32/TLeafC/nested vectors)
    let tv05 = fixture("tree_v05.root");
    assert!(matches!(
        merge_sources(&[tv05], Cursor::new(Vec::new()), "o.root", &opts),
        Err(Error::Unsupported(_))
    ));
}

// ---------------------------------------------------------------------------
// 10. Merging real committed ROOT / uproot fixtures (write_reference + 5 codecs)
// ---------------------------------------------------------------------------

#[test]
fn merge_committed_fixtures_write_reference_and_all_five_codecs() {
    // Merge all 5 codec fixtures (none, zlib, lz4, zstd, lzma) into one Zstd output!
    let codecs_in = [
        fixture("codecs-none.root"),
        fixture("codecs-zlib.root"),
        fixture("codecs-lz4.root"),
        fixture("codecs-zstd.root"),
        fixture("codecs-lzma.root"),
    ];
    let orig_ev = codecs_in[0].tree("Events").unwrap();
    let orig_f8 = codecs_in[0]
        .read_range(orig_ev.branch("f8").unwrap(), 0, orig_ev.entries)
        .unwrap()
        .to_f64_vec()
        .unwrap();
    let (buf, rep) = merge_sources(
        &codecs_in,
        Cursor::new(Vec::new()),
        "all_codecs.root",
        &fixed_merge_opts(Compression::Zstd(3)).with_fast_tree_copy(true),
    )
    .unwrap();
    assert_eq!(rep.files_merged, 5);
    assert_eq!(rep.trees_merged, 2); // Events (re-encoded to Zstd) + Empty (0 baskets, fast-copied)
    assert_eq!(rep.trees_fast_copied, 1);
    assert_eq!(rep.trees_reencoded, 1);

    let out = open_mem(buf.into_inner());
    let merged_ev = out.tree("Events").unwrap();
    assert_eq!(merged_ev.entries, orig_ev.entries * 5);
    let got_f8 = out
        .read_range(merged_ev.branch("f8").unwrap(), 0, merged_ev.entries)
        .unwrap()
        .to_f64_vec()
        .unwrap();
    let want_f8: Vec<f64> = std::iter::repeat_n(&orig_f8, 5)
        .flat_map(|v| v.iter().copied())
        .collect();
    assert_eq!(got_f8, want_f8);
    assert_eq!(out.tree("Empty").unwrap().entries, 0);

    // Merge uproot_flat.root with itself under default TargetCompression::Inherit (fast-copies all 5 trees
    // verbatim and inherits Zlib(1) from the input header!)
    let u1 = fixture("uproot_flat.root");
    let hidden_entries = u1.tree_at("deep/a/b/c/hidden").unwrap().entries;
    let u2 = fixture("uproot_flat.root");
    let inherit_opts = MergeOptions::default()
        .with_uuid([0x7b; 16])
        .with_time(1_795_700_600)
        .with_fast_tree_copy(true);
    let (ubuf, urep) = merge_sources(
        &[u1, u2],
        Cursor::new(Vec::new()),
        "uproot_merged.root",
        &inherit_opts,
    )
    .unwrap();
    assert_eq!(urep.files_merged, 2);
    assert_eq!(urep.trees_merged, 5);
    assert_eq!(urep.trees_fast_copied, 5);
    assert_eq!(urep.trees_reencoded, 0);
    let uout = open_mem(ubuf.into_inner());
    assert_eq!(
        uout.header().compress,
        101,
        "expected inherited Zlib(1) compression header"
    );
    let u_an = uout.tree("analysis").unwrap();
    assert_eq!(u_an.entries, 10);
    let u_jet = uout
        .read_range(u_an.branch("Jet_pt").unwrap(), 0, 10)
        .unwrap();
    assert_eq!(u_jet.counts.as_ref().unwrap().len(), 10);
    assert_eq!(
        uout.tree_at("deep/a/b/c/hidden").unwrap().entries,
        hidden_entries * 2
    );

    // Explicit Fixed(Zlib(1)) on uproot_flat.root re-encodes because uproot wrote branch.compress == 0 (explicitly uncompressed).
    let (ubuf_fixed, urep_fixed) = merge_sources(
        &[fixture("uproot_flat.root"), fixture("uproot_flat.root")],
        Cursor::new(Vec::new()),
        "uproot_fixed.root",
        &fixed_merge_opts(Compression::Zlib(1)).with_fast_tree_copy(true),
    )
    .unwrap();
    assert_eq!(urep_fixed.trees_merged, 5);
    assert_eq!(urep_fixed.trees_fast_copied, 0);
    assert_eq!(urep_fixed.trees_reencoded, 5);
    let uout_fixed = open_mem(ubuf_fixed.into_inner());
    assert_eq!(uout_fixed.tree("analysis").unwrap().entries, 10);
}

#[test]
fn merge_recomputes_zero_tsumw_stats_like_root_th1_add() {
    // Reproduces ROOT TH1::SetBinContent without Fill/ResetStats: fTsumw == 0 on disk while fEntries > 0.
    // ROOT's TH1::GetStats recomputes stats from bin contents before summing in TH1::Add / hadd.
    let ax = Axis::Fixed {
        bins: 3,
        min: 0.0,
        max: 3.0,
    };
    let mut h1 = Histogram::new(HistogramClass::TH1D, "h", "setbin", ax.clone());
    h1.contents = vec![1.0, -4.0, 3.0, 2.0, 0.5];
    h1.entries = Some(5.0);
    h1.stats = Some(vec![0.0, 0.0, 0.0, 0.0]); // simulates SetBinContent without ResetStats

    let mut h2 = Histogram::new(HistogramClass::TH1D, "h", "filled", ax);
    h2.contents = vec![0.0, 5.0, 1.5, 1.0, 0.0];
    h2.sumw2 = vec![0.0, 25.0, 2.25, 1.0, 0.0];
    h2.entries = Some(3.0);
    h2.stats = Some(vec![7.5, 28.25, 7.25, 10.875]);

    let wrap = |h: Histogram| {
        let mut d = Directory::new();
        d.add_histogram(h).unwrap();
        open_mem(
            d.to_bytes("f.root", &fixed_write_opts(Compression::None))
                .unwrap(),
        )
    };
    let (buf, _) = merge_sources(
        &[wrap(h1), wrap(h2)],
        Cursor::new(Vec::new()),
        "m.root",
        &fixed_merge_opts(Compression::None),
    )
    .unwrap();
    let out = open_mem(buf.into_inner());
    let got = out.histogram_at("h").unwrap();
    // h1 recomputed from bins: tsumw = -4+3+2 = 1.0, tsumw2 = 4+3+2 = 9.0, tsumwx = 7.5, tsumwx2 = 18.25
    assert_eq!(got.tsumw, 8.5);
    assert_eq!(got.tsumw2, 37.25);
    assert_eq!(got.tsumwx, 14.75);
    assert_eq!(got.tsumwx2, 29.125);
    assert_eq!(got.sumw2, vec![1.0, 29.0, 5.25, 3.0, 0.5]);
}

#[test]
fn merge_unsupported_object_policy_error_vs_skip() {
    // Take real ROOT-written roofit-6.38.root (which holds non-mergeable RooWorkspace, RooFitResult,
    // RooArgSet, RooArgList alongside RooTreeDataStore_* TTrees) and append a TH1D via FileUpdater.
    let make_mixed = |scale: f64| -> RootFile<MemorySource> {
        let bytes = std::fs::read("tests/vectors/roofit-6.38.root").unwrap();
        let mut upd =
            FileUpdater::new(Cursor::new(bytes), &fixed_write_opts(Compression::None)).unwrap();
        let h = Histogram::new(
            HistogramClass::TH1D,
            "h_yield",
            "yield",
            Axis::Fixed {
                bins: 2,
                min: 0.0,
                max: 2.0,
            },
        )
        .with_values(&[10.0 * scale, 20.0 * scale]);
        upd.add_histogram("", &h).unwrap();
        open_mem(upd.finish().unwrap().into_inner())
    };

    // Default Error policy refuses the non-mergeable RooFit keys.
    let err = merge_sources(
        &[make_mixed(1.0), make_mixed(2.0)],
        Cursor::new(Vec::new()),
        "err.root",
        &fixed_merge_opts(Compression::None),
    )
    .unwrap_err();
    assert!(matches!(err, Error::Unsupported(_)));

    // Skip policy merges supported objects (TH1D + TTrees) and records each skipped path once.
    let opts =
        fixed_merge_opts(Compression::None).with_unsupported_policy(UnsupportedObjectPolicy::Skip);
    let (buf, report) = merge_sources(
        &[make_mixed(1.0), make_mixed(2.0)],
        Cursor::new(Vec::new()),
        "skip.root",
        &opts,
    )
    .unwrap();
    assert_eq!(report.objects_merged, 1); // h_yield
    assert!(report.trees_merged >= 1); // RooTreeDataStore_* trees
    assert_eq!(report.objects_skipped.len(), 5); // w, fit, params, plist, ProcessID0
    let unique_paths: std::collections::HashSet<&str> = report
        .objects_skipped
        .iter()
        .map(|(p, _)| p.as_str())
        .collect();
    assert_eq!(unique_paths.len(), report.objects_skipped.len());
    assert!(report
        .objects_skipped
        .iter()
        .any(|(p, c)| p == "fit" && c == "RooFitResult"));
    assert!(report
        .objects_skipped
        .iter()
        .any(|(p, c)| p == "w" && c == "RooWorkspace"));
    assert!(report
        .objects_skipped
        .iter()
        .any(|(_, c)| c == "TProcessID"));

    let out = open_mem(buf.into_inner());
    assert_eq!(out.histogram_at("h_yield").unwrap().values(), &[30.0, 60.0]);
    assert!(matches!(out.key_at("fit"), Err(Error::KeyNotFound(_))));
    assert!(matches!(out.key_at("w"), Err(Error::KeyNotFound(_))));

    // Conflict between a skipped unsupported key in file 1 and a supported key at the same path in file 2 is refused.
    let mut conflict_dir = Directory::new();
    conflict_dir
        .add_histogram(
            Histogram::new(
                HistogramClass::TH1D,
                "fit",
                "conflict",
                Axis::Fixed {
                    bins: 2,
                    min: 0.0,
                    max: 2.0,
                },
            )
            .with_values(&[1.0, 2.0]),
        )
        .unwrap();
    let cfile = open_mem(
        conflict_dir
            .to_bytes("c.root", &fixed_write_opts(Compression::None))
            .unwrap(),
    );
    let conflict_err = merge_sources(
        &[make_mixed(1.0), cfile],
        Cursor::new(Vec::new()),
        "conflict.root",
        &opts,
    )
    .unwrap_err();
    assert!(matches!(conflict_err, Error::Unsupported(_)));
}

// ---------------------------------------------------------------------------
// 11. Wave 2 hardening regressions: C1, C5, C9, W1/W3, W2, W7, P8
// ---------------------------------------------------------------------------

#[test]
fn merge_atomic_replacement_same_input_refusal_and_threshold_validation() {
    let dir = temp_dir("c1_c9");
    let in1 = dir.join("in1.root");
    let in2 = dir.join("in2.root");
    let bad = dir.join("incompatible.root");
    let out = dir.join("merged_target.root");

    let write_h = |path: &std::path::Path, cls: HistogramClass, bins: usize, vals: &[f64]| {
        let mut d = Directory::new();
        d.add_histogram(
            Histogram::new(
                cls,
                "h",
                "h",
                Axis::Fixed {
                    bins,
                    min: 0.0,
                    max: bins as f64,
                },
            )
            .with_values(vals),
        )
        .unwrap();
        d.write_file(path, &fixed_write_opts(Compression::None))
            .unwrap();
    };
    write_h(&in1, HistogramClass::TH1D, 2, &[1.0, 2.0]);
    write_h(&in2, HistogramClass::TH1D, 2, &[3.0, 4.0]);
    write_h(&bad, HistogramClass::TH1D, 3, &[1.0, 2.0, 3.0]);

    let orig_in1 = std::fs::read(&in1).unwrap();
    let orig_in2 = std::fs::read(&in2).unwrap();

    let count_tmp = |d: &std::path::Path| -> usize {
        std::fs::read_dir(d)
            .unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| e.file_name().to_string_lossy().contains(".tmp"))
            .count()
    };

    // 1. output == input refused (direct path, file:// URL, Unix symlink); input untouched, zero .tmp
    let err = merge_files(&[&in1, &in2], &in1, &MergeOptions::default()).unwrap_err();
    assert!(matches!(err, Error::Unsupported(_)), "got {err:?}");
    assert_eq!(std::fs::read(&in1).unwrap(), orig_in1);
    assert_eq!(count_tmp(&dir), 0);

    let in2_url = format!("file://{}", in2.display());
    let err_url = merge_files(
        &[in1.to_string_lossy().as_ref(), in2_url.as_str()],
        &in2,
        &MergeOptions::default(),
    )
    .unwrap_err();
    assert!(matches!(err_url, Error::Unsupported(_)), "got {err_url:?}");
    assert_eq!(std::fs::read(&in2).unwrap(), orig_in2);

    #[cfg(unix)]
    {
        let link = dir.join("link_in1.root");
        std::os::unix::fs::symlink(&in1, &link).unwrap();
        let err_sym = merge_files(&[&in1, &in2], &link, &MergeOptions::default()).unwrap_err();
        assert!(matches!(err_sym, Error::Unsupported(_)), "got {err_sym:?}");
        assert_eq!(std::fs::read(&in1).unwrap(), orig_in1);
        let _ = std::fs::remove_file(&link);
    }

    // 2. Failing merge leaves existing output untouched and zero stray .tmp files
    let sentinel = b"existing-merged-file-must-survive".to_vec();
    std::fs::write(&out, &sentinel).unwrap();
    let err_fail = merge_files(&[&in1, &bad], &out, &MergeOptions::default()).unwrap_err();
    assert!(
        matches!(err_fail, Error::Unsupported(_)),
        "got {err_fail:?}"
    );
    assert_eq!(std::fs::read(&out).unwrap(), sentinel);
    assert_eq!(count_tmp(&dir), 0);

    // 3. C9: large_file_threshold > MAX_FILE_SIZE rejected in both merge_sources and merge_files
    let bad_thresh =
        MergeOptions::default().with_large_file_threshold(hep_root::write::MAX_FILE_SIZE + 1);
    let err_t1 = merge_files(&[&in1, &in2], &out, &bad_thresh).unwrap_err();
    assert!(matches!(err_t1, Error::Unsupported(_)), "got {err_t1:?}");
    assert_eq!(std::fs::read(&out).unwrap(), sentinel);
    assert_eq!(count_tmp(&dir), 0);

    let err_t2 = merge_sources(
        &[open_mem(orig_in1.clone())],
        Cursor::new(Vec::new()),
        "t.root",
        &bad_thresh,
    )
    .unwrap_err();
    assert!(matches!(err_t2, Error::Unsupported(_)), "got {err_t2:?}");

    // 4. Successful merge atomically replaces existing output and records target filename (not temp name)
    let rep = merge_files(&[&in1, &in2], &out, &MergeOptions::default()).unwrap();
    assert_eq!(rep.files_merged, 2);
    assert_eq!(rep.objects_merged, 1);
    assert_eq!(count_tmp(&dir), 0);

    let rf = RootFile::open(LocalFile::open(&out).unwrap()).unwrap();
    assert_eq!(rf.histogram_at("h").unwrap().values(), &[4.0, 6.0]);

    let raw = std::fs::read(&out).unwrap();
    let hdr = &raw[..raw.len().min(512)];
    assert!(hdr
        .windows(b"merged_target.root".len())
        .any(|w| w == b"merged_target.root"));
    assert!(!hdr.windows(b".tmp".len()).any(|w| w == b".tmp"));

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn merge_tparameter_hadd_modes_and_const_bit() {
    const K_MULTIPLY: u32 = 1 << 16;
    const K_MAX: u32 = 1 << 17;
    const K_MIN: u32 = 1 << 18;
    const K_FIRST: u32 = 1 << 19;
    const K_LAST: u32 = 1 << 20;
    const K_IS_CONST: u32 = 1 << 21;
    const BASE_BITS: u32 = 0x0300_0000;

    let make = |a_i32: i32,
                a_i64: i64,
                a_f32: f32,
                a_f64: f64,
                b_val: bool,
                same_const: i32|
     -> RootFile<MemorySource> {
        let mut d = Directory::new();
        // Default sum (+) with kIsConst initially set
        d.add_parameter(Parameter::i32("p_sum_i32", a_i32).with_bits(BASE_BITS | K_IS_CONST))
            .unwrap();
        d.add_parameter(Parameter::i64("p_sum_i64", a_i64).with_bits(BASE_BITS | K_IS_CONST))
            .unwrap();
        d.add_parameter(Parameter::f32("p_sum_f32", a_f32).with_bits(BASE_BITS | K_IS_CONST))
            .unwrap();
        d.add_parameter(Parameter::f64("p_sum_f64", a_f64).with_bits(BASE_BITS | K_IS_CONST))
            .unwrap();
        // Equal values keep kIsConst set!
        d.add_parameter(
            Parameter::i32("p_const_eq", same_const).with_bits(BASE_BITS | K_FIRST | K_IS_CONST),
        )
        .unwrap();
        // Explicit merge modes on numeric types
        d.add_parameter(
            Parameter::i32("p_mul", a_i32).with_bits(BASE_BITS | K_MULTIPLY | K_IS_CONST),
        )
        .unwrap();
        d.add_parameter(Parameter::i64("p_max", a_i64).with_bits(BASE_BITS | K_MAX | K_IS_CONST))
            .unwrap();
        d.add_parameter(Parameter::f64("p_min", a_f64).with_bits(BASE_BITS | K_MIN | K_IS_CONST))
            .unwrap();
        d.add_parameter(
            Parameter::i32("p_first", a_i32).with_bits(BASE_BITS | K_FIRST | K_IS_CONST),
        )
        .unwrap();
        d.add_parameter(Parameter::i32("p_last", a_i32).with_bits(BASE_BITS | K_LAST | K_IS_CONST))
            .unwrap();
        // Bool_t merge modes (matching ROOT TParameter<bool>::Merge)
        d.add_parameter(Parameter::bool("b_default_or", b_val).with_bits(BASE_BITS | K_IS_CONST))
            .unwrap();
        d.add_parameter(
            Parameter::bool("b_mul_and", b_val).with_bits(BASE_BITS | K_MULTIPLY | K_IS_CONST),
        )
        .unwrap();
        d.add_parameter(
            Parameter::bool("b_min_and", b_val).with_bits(BASE_BITS | K_MIN | K_IS_CONST),
        )
        .unwrap();
        d.add_parameter(
            Parameter::bool("b_max_or", b_val).with_bits(BASE_BITS | K_MAX | K_IS_CONST),
        )
        .unwrap();
        d.add_parameter(
            Parameter::bool("b_first", b_val).with_bits(BASE_BITS | K_FIRST | K_IS_CONST),
        )
        .unwrap();
        d.add_parameter(
            Parameter::bool("b_last", b_val).with_bits(BASE_BITS | K_LAST | K_IS_CONST),
        )
        .unwrap();
        open_mem(
            d.to_bytes("p.root", &fixed_write_opts(Compression::None))
                .unwrap(),
        )
    };

    let f1 = make(3, 10, 1.5, 2.5, true, 42);
    let f2 = make(5, -4, 2.25, -1.0, false, 42);
    let f3 = make(2, 20, 0.25, 4.5, false, 42);

    let (buf, rep) = merge_sources(
        &[f1, f2, f3],
        Cursor::new(Vec::new()),
        "params.root",
        &fixed_merge_opts(Compression::None)
            .with_metadata_conflict(MetadataConflictPolicy::ErrorOnMismatch),
    )
    .unwrap();
    assert_eq!(rep.objects_merged, 16);
    let out = open_mem(buf.into_inner());

    let p_sum_i32 = out.parameter_at("p_sum_i32").unwrap();
    assert_eq!(p_sum_i32.value.as_i64(), Some(10)); // 3 + 5 + 2
    assert_eq!(
        p_sum_i32.bits & K_IS_CONST,
        0,
        "kIsConst must be cleared when inputs differ"
    );

    assert_eq!(
        out.parameter_at("p_sum_i64").unwrap().value.as_i64(),
        Some(26)
    ); // 10 - 4 + 20
    assert_eq!(
        out.parameter_at("p_sum_f32").unwrap().value.as_f64(),
        Some(4.0)
    ); // 1.5 + 2.25 + 0.25
    assert_eq!(
        out.parameter_at("p_sum_f64").unwrap().value.as_f64(),
        Some(6.0)
    ); // 2.5 - 1.0 + 4.5

    let p_const_eq = out.parameter_at("p_const_eq").unwrap();
    assert_eq!(p_const_eq.value.as_i64(), Some(42));
    assert_ne!(
        p_const_eq.bits & K_IS_CONST,
        0,
        "kIsConst must stay set when all inputs are equal"
    );
    assert_ne!(
        p_const_eq.bits & K_FIRST,
        0,
        "mode bit kFirst must be preserved"
    );

    let p_mul = out.parameter_at("p_mul").unwrap();
    assert_eq!(p_mul.value.as_i64(), Some(30)); // 3 * 5 * 2
    assert_ne!(p_mul.bits & K_MULTIPLY, 0);
    assert_eq!(p_mul.bits & K_IS_CONST, 0);

    let p_max = out.parameter_at("p_max").unwrap();
    assert_eq!(p_max.value.as_i64(), Some(20));
    assert_ne!(p_max.bits & K_MAX, 0);

    let p_min = out.parameter_at("p_min").unwrap();
    assert_eq!(p_min.value.as_f64(), Some(-1.0));
    assert_ne!(p_min.bits & K_MIN, 0);

    assert_eq!(out.parameter_at("p_first").unwrap().value.as_i64(), Some(3));
    assert_eq!(out.parameter_at("p_last").unwrap().value.as_i64(), Some(2));

    // Bool_t modes: inputs (true, false, false)
    assert_eq!(
        out.parameter_at("b_default_or").unwrap().value.as_bool(),
        Some(true)
    );
    assert_eq!(
        out.parameter_at("b_mul_and").unwrap().value.as_bool(),
        Some(false)
    );
    assert_eq!(
        out.parameter_at("b_min_and").unwrap().value.as_bool(),
        Some(false)
    );
    assert_eq!(
        out.parameter_at("b_max_or").unwrap().value.as_bool(),
        Some(true)
    );
    assert_eq!(
        out.parameter_at("b_first").unwrap().value.as_bool(),
        Some(true)
    );
    assert_eq!(
        out.parameter_at("b_last").unwrap().value.as_bool(),
        Some(false)
    );

    // Checked integer overflow -> Error::Unsupported
    let wrap_p = |p: Parameter| {
        let mut d = Directory::new();
        d.add_parameter(p).unwrap();
        open_mem(
            d.to_bytes("ov.root", &fixed_write_opts(Compression::None))
                .unwrap(),
        )
    };
    let err_add_ov = merge_sources(
        &[
            wrap_p(Parameter::i32("ov", i32::MAX)),
            wrap_p(Parameter::i32("ov", 1)),
        ],
        Cursor::new(Vec::new()),
        "ov.root",
        &fixed_merge_opts(Compression::None),
    )
    .unwrap_err();
    assert!(
        matches!(err_add_ov, Error::Unsupported(_)),
        "expected overflow error, got {err_add_ov:?}"
    );

    let err_mul_ov = merge_sources(
        &[
            wrap_p(Parameter::i64("ov", i64::MAX).with_bits(BASE_BITS | K_MULTIPLY)),
            wrap_p(Parameter::i64("ov", 2).with_bits(BASE_BITS | K_MULTIPLY)),
        ],
        Cursor::new(Vec::new()),
        "ov.root",
        &fixed_merge_opts(Compression::None),
    )
    .unwrap_err();
    assert!(
        matches!(err_mul_ov, Error::Unsupported(_)),
        "expected mul overflow error, got {err_mul_ov:?}"
    );

    // Type mismatch -> Error::Unsupported
    let err_ty = merge_sources(
        &[
            wrap_p(Parameter::i32("x", 1)),
            wrap_p(Parameter::f64("x", 1.0)),
        ],
        Cursor::new(Vec::new()),
        "ty.root",
        &fixed_merge_opts(Compression::None),
    )
    .unwrap_err();
    assert!(
        matches!(err_ty, Error::Unsupported(_)),
        "expected type mismatch error, got {err_ty:?}"
    );
}

#[test]
fn merge_integer_counters_tleafg_unread_branches_skip_and_tree_filters() {
    // 1. UInt_t (U32) and UShort_t (U16) counted-array counters merge in BOTH fast-copy and re-encode paths
    let make_uint_tree = |n_vals: Vec<u32>,
                          pt_rows: Vec<Vec<f32>>,
                          m_vals: Vec<u16>,
                          id_rows: Vec<Vec<i16>>|
     -> RootFile<MemorySource> {
        let mut fw = FileWriter::new(
            Cursor::new(Vec::new()),
            "cnt.root",
            &fixed_write_opts(Compression::None),
        )
        .unwrap();
        let mut tw = fw
            .create_tree(
                "",
                "Events",
                "uint counters",
                vec![
                    BranchSpec::new("nJet", BranchKind::Scalar(Kind::U32)),
                    BranchSpec::new(
                        "Jet_pt",
                        BranchKind::CountedArray {
                            kind: Kind::F32,
                            counter: "nJet".into(),
                        },
                    ),
                    BranchSpec::new("nHit", BranchKind::Scalar(Kind::U16)),
                    BranchSpec::new(
                        "Hit_id",
                        BranchKind::CountedArray {
                            kind: Kind::I16,
                            counter: "nHit".into(),
                        },
                    ),
                ],
            )
            .unwrap();
        let pt_counts: Vec<usize> = pt_rows.iter().map(Vec::len).collect();
        let pt_bytes: Vec<u8> = pt_rows
            .iter()
            .flat_map(|r| r.iter().flat_map(|v| v.to_le_bytes()))
            .collect();
        let id_counts: Vec<usize> = id_rows.iter().map(Vec::len).collect();
        let id_bytes: Vec<u8> = id_rows
            .iter()
            .flat_map(|r| r.iter().flat_map(|v| v.to_le_bytes()))
            .collect();
        tw.fill_batch(&[
            Column::U32(n_vals),
            Column::Counted {
                kind: Kind::F32,
                counter: "nJet".into(),
                counts: pt_counts,
                values: pt_bytes,
            },
            Column::U16(m_vals),
            Column::Counted {
                kind: Kind::I16,
                counter: "nHit".into(),
                counts: id_counts,
                values: id_bytes,
            },
        ])
        .unwrap();
        tw.finish().unwrap();
        open_mem(fw.finish().unwrap().into_inner())
    };

    for fast in [true, false] {
        let f1 = make_uint_tree(
            vec![2, 0],
            vec![vec![10.0, 20.0], vec![]],
            vec![1, 2],
            vec![vec![7], vec![8, 9]],
        );
        let f2 = make_uint_tree(vec![1], vec![vec![30.5]], vec![0], vec![vec![]]);
        let (buf, rep) = merge_sources(
            &[f1, f2],
            Cursor::new(Vec::new()),
            "cnt_merged.root",
            &fixed_merge_opts(Compression::None).with_fast_tree_copy(fast),
        )
        .unwrap();
        assert_eq!(rep.trees_merged, 1);
        assert_eq!(rep.trees_fast_copied, usize::from(fast));
        assert_eq!(rep.trees_reencoded, usize::from(!fast));
        let out = open_mem(buf.into_inner());
        let t = out.tree("Events").unwrap();
        assert_eq!(t.entries, 3);
        assert_eq!(
            out.read_range(t.branch("nJet").unwrap(), 0, 3)
                .unwrap()
                .to_u32_vec()
                .unwrap(),
            vec![2, 0, 1]
        );
        let pts = out.read_range(t.branch("Jet_pt").unwrap(), 0, 3).unwrap();
        assert_eq!(pts.counts.as_deref(), Some(&[2usize, 0, 1][..]));
        assert_eq!(pts.to_f32_vec().unwrap(), vec![10.0, 20.0, 30.5]);
        assert_eq!(
            out.read_range(t.branch("nHit").unwrap(), 0, 3)
                .unwrap()
                .to_u16_vec()
                .unwrap(),
            vec![1, 2, 0]
        );
        let hits = out.read_range(t.branch("Hit_id").unwrap(), 0, 3).unwrap();
        assert_eq!(hits.counts.as_deref(), Some(&[1usize, 2, 0][..]));
        assert_eq!(hits.to_i16_vec().unwrap(), vec![7, 8, 9]);
    }

    // 2. W3: TLeafG (64-bit Long_t / ULong_t) tree merges cleanly
    let make_tleafg = |vals: Vec<i64>| -> RootFile<MemorySource> {
        let mut d = Directory::new();
        d.add_tree(Tree::new("T", vec![("lg".into(), Column::I64(vals))]))
            .unwrap();
        let mut bytes = d
            .to_bytes("g.root", &fixed_write_opts(Compression::None))
            .unwrap();
        let pos = bytes
            .windows(6)
            .position(|w| w == b"TLeafL")
            .expect("TLeafL tag present");
        bytes[pos..pos + 6].copy_from_slice(b"TLeafG");
        let rf = open_mem(bytes);
        assert_eq!(
            rf.tree("T").unwrap().branch("lg").unwrap().leaves[0].class,
            "TLeafG"
        );
        rf
    };
    let (gbuf, grep) = merge_sources(
        &[make_tleafg(vec![100, -200]), make_tleafg(vec![300])],
        Cursor::new(Vec::new()),
        "g_merged.root",
        &fixed_merge_opts(Compression::None).with_fast_tree_copy(false),
    )
    .unwrap();
    assert_eq!(grep.trees_merged, 1);
    let gout = open_mem(gbuf.into_inner());
    let gt = gout.tree("T").unwrap();
    assert_eq!(
        gout.read_range(gt.branch("lg").unwrap(), 0, 3)
            .unwrap()
            .to_i64_vec()
            .unwrap(),
        vec![100, -200, 300]
    );

    // 3. Unread branches (R9/W1): tree with non-empty unread_branches is refused under Error and skipped under Skip
    let make_with_unread = || -> RootFile<MemorySource> {
        let mut d = Directory::new();
        d.add_histogram(
            Histogram::new(
                HistogramClass::TH1D,
                "h_ok",
                "ok",
                Axis::Fixed {
                    bins: 2,
                    min: 0.0,
                    max: 2.0,
                },
            )
            .with_values(&[1.0, 2.0]),
        )
        .unwrap();
        d.add_tree(Tree::new(
            "HasUnread",
            vec![
                ("s".into(), Column::StdString(vec!["a".into(), "b".into()])),
                ("bad_br".into(), Column::I32(vec![1, 2])),
            ],
        ))
        .unwrap();
        let mut bytes = d
            .to_bytes("u.root", &fixed_write_opts(Compression::None))
            .unwrap();
        // Replace the 8-byte null-terminated class name "TBranch\0" (for bad_br, while `s` is TBranchElement)
        // with "TBrObjX\0" (same length!) so parse_branch_array records it in tree.unread_branches.
        let pos = bytes
            .windows(8)
            .position(|w| w == b"TBranch\0")
            .expect("TBranch tag present");
        bytes[pos..pos + 8].copy_from_slice(b"TBrObjX\0");
        let rf = open_mem(bytes);
        assert_eq!(rf.tree("HasUnread").unwrap().unread_branches.len(), 1);
        rf
    };
    let err_unread = merge_sources(
        &[make_with_unread(), make_with_unread()],
        Cursor::new(Vec::new()),
        "unread_err.root",
        &fixed_merge_opts(Compression::None),
    )
    .unwrap_err();
    assert!(
        matches!(err_unread, Error::Unsupported(ref m) if m.contains("unread")),
        "got {err_unread:?}"
    );

    let (ubuf, urep) = merge_sources(
        &[make_with_unread(), make_with_unread()],
        Cursor::new(Vec::new()),
        "unread_skip.root",
        &fixed_merge_opts(Compression::None).with_unsupported_policy(UnsupportedObjectPolicy::Skip),
    )
    .unwrap();
    assert_eq!(urep.objects_merged, 1);
    assert_eq!(urep.trees_merged, 0);
    assert_eq!(
        urep.objects_skipped,
        vec![("HasUnread".to_string(), "TTree".to_string())]
    );
    let uout = open_mem(ubuf.into_inner());
    assert_eq!(uout.histogram_at("h_ok").unwrap().values(), &[2.0, 4.0]);
    assert!(matches!(
        uout.key_at("HasUnread"),
        Err(Error::KeyNotFound(_))
    ));

    // 4. UnsupportedObjectPolicy::Skip reaches merge_trees (tree_v05.root) and merge_rntuples (rntuple_streamer.root)
    let make_v05_plus_h = || -> RootFile<MemorySource> {
        let bytes = std::fs::read("tests/vectors/tree_v05.root").unwrap();
        let mut upd =
            FileUpdater::new(Cursor::new(bytes), &fixed_write_opts(Compression::None)).unwrap();
        upd.add_histogram(
            "",
            &Histogram::new(
                HistogramClass::TH1D,
                "h",
                "h",
                Axis::Fixed {
                    bins: 2,
                    min: 0.0,
                    max: 2.0,
                },
            )
            .with_values(&[5.0, 6.0]),
        )
        .unwrap();
        open_mem(upd.finish().unwrap().into_inner())
    };
    let (vbuf, vrep) = merge_sources(
        &[make_v05_plus_h(), make_v05_plus_h()],
        Cursor::new(Vec::new()),
        "v05_skip.root",
        &fixed_merge_opts(Compression::None).with_unsupported_policy(UnsupportedObjectPolicy::Skip),
    )
    .unwrap();
    assert_eq!(vrep.objects_merged, 1);
    assert_eq!(vrep.trees_merged, 0);
    assert!(vrep
        .objects_skipped
        .iter()
        .any(|(p, c)| p == "Events" && c == "TTree"));
    assert_eq!(
        open_mem(vbuf.into_inner())
            .histogram_at("h")
            .unwrap()
            .values(),
        &[10.0, 12.0]
    );

    let make_streamer_rnt_plus_h = || -> RootFile<MemorySource> {
        let bytes = std::fs::read("tests/vectors/rntuple_streamer.root").unwrap();
        let mut upd =
            FileUpdater::new(Cursor::new(bytes), &fixed_write_opts(Compression::None)).unwrap();
        upd.add_histogram(
            "",
            &Histogram::new(
                HistogramClass::TH1D,
                "h",
                "h",
                Axis::Fixed {
                    bins: 1,
                    min: 0.0,
                    max: 1.0,
                },
            )
            .with_values(&[3.0]),
        )
        .unwrap();
        open_mem(upd.finish().unwrap().into_inner())
    };
    let err_rnt = merge_sources(
        &[make_streamer_rnt_plus_h()],
        Cursor::new(Vec::new()),
        "rnt_err.root",
        &fixed_merge_opts(Compression::None),
    )
    .unwrap_err();
    assert!(matches!(err_rnt, Error::Unsupported(_)));
    let (rbuf, rrep) = merge_sources(
        &[make_streamer_rnt_plus_h(), make_streamer_rnt_plus_h()],
        Cursor::new(Vec::new()),
        "rnt_skip.root",
        &fixed_merge_opts(Compression::None).with_unsupported_policy(UnsupportedObjectPolicy::Skip),
    )
    .unwrap();
    assert_eq!(rrep.rntuples_merged, 0);
    assert_eq!(rrep.objects_merged, 1);
    assert!(rrep
        .objects_skipped
        .iter()
        .any(|(_, c)| c == "ROOT::RNTuple"));
    assert_eq!(
        open_mem(rbuf.into_inner())
            .histogram_at("h")
            .unwrap()
            .values(),
        &[6.0]
    );

    // 5. Tree filtering: skip_trees, include_trees, exclude_trees
    let make_multi_trees = || -> RootFile<MemorySource> {
        let mut d = Directory::new();
        d.add_histogram(
            Histogram::new(
                HistogramClass::TH1D,
                "h",
                "h",
                Axis::Fixed {
                    bins: 1,
                    min: 0.0,
                    max: 1.0,
                },
            )
            .with_values(&[2.0]),
        )
        .unwrap();
        d.add_tree(Tree::new(
            "Events",
            vec![("x".into(), Column::I32(vec![1, 2]))],
        ))
        .unwrap();
        d.add_tree(Tree::new("Runs", vec![("r".into(), Column::I32(vec![10]))]))
            .unwrap();
        let sub = d.add_directory("sub", Directory::new()).unwrap();
        sub.add_tree(Tree::new("Aux", vec![("a".into(), Column::I32(vec![99]))]))
            .unwrap();
        open_mem(
            d.to_bytes("mt.root", &fixed_write_opts(Compression::None))
                .unwrap(),
        )
    };

    let (b_notree, r_notree) = merge_sources(
        &[make_multi_trees(), make_multi_trees()],
        Cursor::new(Vec::new()),
        "nt.root",
        &fixed_merge_opts(Compression::None).with_skip_trees(true),
    )
    .unwrap();
    assert_eq!(r_notree.trees_merged, 0);
    assert_eq!(r_notree.objects_merged, 1);
    let o_notree = open_mem(b_notree.into_inner());
    assert_eq!(o_notree.histogram_at("h").unwrap().values(), &[4.0]);
    assert!(matches!(
        o_notree.key_at("Events"),
        Err(Error::KeyNotFound(_))
    ));

    let (b_inc, r_inc) = merge_sources(
        &[make_multi_trees(), make_multi_trees()],
        Cursor::new(Vec::new()),
        "inc.root",
        &fixed_merge_opts(Compression::None).with_include_trees(["Events", "sub/Aux"]),
    )
    .unwrap();
    assert_eq!(r_inc.trees_merged, 2);
    let o_inc = open_mem(b_inc.into_inner());
    assert_eq!(o_inc.tree("Events").unwrap().entries, 4);
    assert_eq!(o_inc.tree_at("sub/Aux").unwrap().entries, 2);
    assert!(matches!(o_inc.key_at("Runs"), Err(Error::KeyNotFound(_))));

    let (b_exc, r_exc) = merge_sources(
        &[make_multi_trees(), make_multi_trees()],
        Cursor::new(Vec::new()),
        "exc.root",
        &fixed_merge_opts(Compression::None).with_exclude_trees(["Runs"]),
    )
    .unwrap();
    assert_eq!(r_exc.trees_merged, 2);
    let o_exc = open_mem(b_exc.into_inner());
    assert!(matches!(o_exc.key_at("Runs"), Err(Error::KeyNotFound(_))));
    assert_eq!(o_exc.tree("Events").unwrap().entries, 4);
}

#[test]
fn merge_target_compression_inherit_lzma_and_explicit_branch_zero() {
    // 1. Default TargetCompression::Inherit inherits Zstd(5) / Lz4(4) / None from input 0
    for (codec, expected_hdr) in [
        (Compression::Zstd(5), 501u32),
        (Compression::Lz4(4), 401u32),
        (Compression::Zlib(6), 106u32),
        (Compression::None, 0u32),
    ] {
        let mut d = Directory::new();
        d.add_tree(Tree::new(
            "T",
            vec![(
                "x".into(),
                Column::F64((0..200).map(|i| i as f64).collect()),
            )],
        ))
        .unwrap();
        let bytes = d.to_bytes("in.root", &fixed_write_opts(codec)).unwrap();
        let opts = MergeOptions::default()
            .with_uuid([0x7b; 16])
            .with_time(1_795_700_600);
        assert_eq!(opts.target_compression, TargetCompression::Inherit);
        let (out_buf, rep) = merge_sources(
            &[open_mem(bytes.clone()), open_mem(bytes)],
            Cursor::new(Vec::new()),
            "out.root",
            &opts,
        )
        .unwrap();
        assert_eq!(rep.trees_fast_copied, 1);
        let out = open_mem(out_buf.into_inner());
        assert_eq!(out.header().compress, expected_hdr);
        assert_eq!(out.tree("T").unwrap().entries, 400);
    }

    // 2. Default Inherit merges codecs-lzma.root (fCompress=203) fast-copying verbatim & falling back to Zstd(3) header
    let lz1 = fixture("codecs-lzma.root");
    let lz2 = fixture("codecs-lzma.root");
    let (lz_buf, lz_rep) = merge_sources(
        &[lz1, lz2],
        Cursor::new(Vec::new()),
        "lzma_out.root",
        &MergeOptions::default()
            .with_uuid([0x7b; 16])
            .with_time(1_795_700_600),
    )
    .unwrap();
    assert_eq!(lz_rep.trees_merged, 2);
    assert_eq!(lz_rep.trees_fast_copied, 2);
    assert_eq!(lz_rep.trees_reencoded, 0);
    let lz_out = open_mem(lz_buf.into_inner());
    assert_eq!(
        lz_out.header().compress,
        501,
        "LZMA input should fall back to Zstd (effective 501) for re-encoded objects"
    );
    assert_eq!(lz_out.tree("Events").unwrap().entries, 14);

    // 3. Default Inherit merges ALL 5 codec fixtures (none, zlib, lz4, zstd, lzma) via verbatim fast-copy (like hadd -fk!)
    let all_five = [
        fixture("codecs-zstd.root"),
        fixture("codecs-lz4.root"),
        fixture("codecs-zlib.root"),
        fixture("codecs-none.root"),
        fixture("codecs-lzma.root"),
    ];
    let want_one = all_five[0]
        .read_range(
            all_five[0].tree("Events").unwrap().branch("f8").unwrap(),
            0,
            7,
        )
        .unwrap()
        .to_f64_vec()
        .unwrap();
    let (mix_buf, mix_rep) = merge_sources(
        &all_five,
        Cursor::new(Vec::new()),
        "mixed_inherit.root",
        &MergeOptions::default()
            .with_uuid([0x7b; 16])
            .with_time(1_795_700_600),
    )
    .unwrap();
    assert_eq!(mix_rep.trees_merged, 2);
    assert_eq!(mix_rep.trees_fast_copied, 2);
    assert_eq!(mix_rep.trees_reencoded, 0);
    let mix_out = open_mem(mix_buf.into_inner());
    let got_f8 = mix_out
        .read_range(mix_out.tree("Events").unwrap().branch("f8").unwrap(), 0, 35)
        .unwrap()
        .to_f64_vec()
        .unwrap();
    let expected_f8: Vec<f64> = std::iter::repeat_n(&want_one, 5)
        .flat_map(|v| v.iter().copied())
        .collect();
    assert_eq!(got_f8, expected_f8);

    // 4. Real XZ-block-compressed TBasket fast-copies verbatim under Inherit and re-encodes under Fixed(None)
    let raw_bin = std::fs::read("tests/vectors/block.bin").unwrap();
    let raw_xz = std::fs::read("tests/vectors/block.xz").unwrap();
    assert_eq!(raw_bin.len() % 8, 0);
    let expected_vals: Vec<f64> = raw_bin
        .chunks_exact(8)
        .map(|c| f64::from_be_bytes(c.try_into().unwrap()))
        .collect();
    let mut wopts = fixed_write_opts(Compression::None);
    wopts.basket_size = 64_000;
    let mut d = Directory::new();
    d.add_tree(Tree::new(
        "XZTree",
        vec![("v".into(), Column::F64(expected_vals.clone()))],
    ))
    .unwrap();
    let mut xz_file_bytes = d.to_bytes("xz.root", &wopts).unwrap();
    // Locate the single TBasket and replace its uncompressed payload in-place with a valid 9-byte ROOT XZ block + raw_xz
    let pre = open_mem(xz_file_bytes.clone());
    let br = &pre.tree("XZTree").unwrap().branches[0];
    let seek = br.basket_seek[0] as usize;
    let old_nbytes = br.basket_bytes[0] as usize;
    let obj_len = raw_bin.len();
    let src_kl = old_nbytes - obj_len;
    let mut xz_block = Vec::with_capacity(9 + raw_xz.len());
    xz_block.extend_from_slice(b"XZ\0");
    let clen = raw_xz.len();
    xz_block.extend_from_slice(&[
        (clen & 0xff) as u8,
        ((clen >> 8) & 0xff) as u8,
        ((clen >> 16) & 0xff) as u8,
    ]);
    xz_block.extend_from_slice(&[
        (obj_len & 0xff) as u8,
        ((obj_len >> 8) & 0xff) as u8,
        ((obj_len >> 16) & 0xff) as u8,
    ]);
    xz_block.extend_from_slice(&raw_xz);
    let new_nbytes = (src_kl + xz_block.len()) as i32;
    xz_file_bytes[seek..seek + 4].copy_from_slice(&new_nbytes.to_be_bytes());
    xz_file_bytes[seek + src_kl..seek + src_kl + xz_block.len()].copy_from_slice(&xz_block);
    // Update fBasketBytes[0] inside the uncompressed TTree record (last occurrence in TBranch, after fTotBytes/fZipBytes)
    let old_be = (old_nbytes as i32).to_be_bytes();
    let search_start = seek + old_nbytes;
    let rel = xz_file_bytes[search_start..]
        .windows(4)
        .rposition(|w| w == old_be)
        .expect("fBasketBytes[0] in TTree record");
    xz_file_bytes[search_start + rel..search_start + rel + 4]
        .copy_from_slice(&new_nbytes.to_be_bytes());

    let xz_rf = open_mem(xz_file_bytes.clone());
    assert_eq!(
        xz_rf.tree("XZTree").unwrap().branches[0].basket_bytes[0],
        new_nbytes
    );
    assert_eq!(
        xz_rf
            .read_range(
                xz_rf.tree("XZTree").unwrap().branch("v").unwrap(),
                0,
                expected_vals.len() as i64
            )
            .unwrap()
            .to_f64_vec()
            .unwrap(),
        expected_vals
    );
    let (xz_merged_buf, xz_rep) = merge_sources(
        &[
            open_mem(xz_file_bytes.clone()),
            open_mem(xz_file_bytes.clone()),
        ],
        Cursor::new(Vec::new()),
        "xz_merged.root",
        &MergeOptions::default()
            .with_uuid([0x7b; 16])
            .with_time(1_795_700_600),
    )
    .unwrap();
    assert_eq!(
        xz_rep.trees_fast_copied, 1,
        "XZ basket must fast-copy verbatim under TargetCompression::Inherit"
    );
    let xz_out = open_mem(xz_merged_buf.into_inner());
    let mut doubled = expected_vals.clone();
    doubled.extend_from_slice(&expected_vals);
    assert_eq!(
        xz_out
            .read_range(
                xz_out.tree("XZTree").unwrap().branch("v").unwrap(),
                0,
                doubled.len() as i64
            )
            .unwrap()
            .to_f64_vec()
            .unwrap(),
        doubled
    );
    // Under explicit Fixed(None), XZ basket must fall back to re-encoding
    let (_, xz_reenc_rep) = merge_sources(
        &[open_mem(xz_file_bytes)],
        Cursor::new(Vec::new()),
        "xz_none.root",
        &fixed_merge_opts(Compression::None),
    )
    .unwrap();
    assert_eq!(xz_reenc_rep.trees_fast_copied, 0);
    assert_eq!(xz_reenc_rep.trees_reencoded, 1);

    // 5. branch.compress == -1 (inherit) vs branch.compress == 0 (explicitly uncompressed) in a Zlib(1) file:
    //    Write a Zlib(1) tree with uncompressed TTree header? Easier: patch fCompress in a Compression::None file
    //    whose TFile::fCompress header is patched to 101 (Zlib(1)) while keeping the TTree uncompressed!
    //    Wait: write a Zlib(1) tree using codecs-zlib.root (which has branch.compress == 101) vs uproot_flat.root
    //    (which has file.compress == 101 and branch.compress == 0). Also directly test branch.compress == -1 vs 0!
    let make_compress_case = |file_comp: i32, branch_comp: i32| -> RootFile<MemorySource> {
        let mut d = Directory::new();
        d.add_tree(Tree::new(
            "T",
            vec![("x".into(), Column::I32(vec![1, 2, 3]))],
        ))
        .unwrap();
        let mut bytes = d
            .to_bytes("c.root", &fixed_write_opts(Compression::None))
            .unwrap();
        // Patch TFile::fCompress at offset 41..45 (32-bit ROOT header: magic 4 + ver 4 + begin 4 + end 4 + seekfree 4 + nbytesfree 4 + nfree 4 + nbytesname 4 + units 1 + compress 4 -> offset 33!)
        // Verify offset by checking header before patching.
        assert_eq!(open_mem(bytes.clone()).header().compress, 0);
        // Locate TBranch::fCompress (right after TAttFill in the uncompressed TTree: find "TBranch\0" then replace branch_compress)
        // Actually our writer sets fCompress = options.compression.setting() = 0 in TBranch; verify exact position cleanly:
        let rf0 = open_mem(bytes.clone());
        assert_eq!(rf0.tree("T").unwrap().branches[0].compress, 0);
        // Patch TFile::fCompress (bytes 33..37 in 32-bit TFile header)
        bytes[33..37].copy_from_slice(&file_comp.to_be_bytes());
        assert_eq!(open_mem(bytes.clone()).header().compress, file_comp as u32);
        if branch_comp != 0 {
            // Find the TBranch body in bytes: after "TBranch\0" + version/TNamed + TAttFill (2+2+4=8 bytes after TNamed),
            // fCompress is the very first i32 (0) before fBasketSize (32000 = 0x00007d00).
            let marker = [0u8, 0, 0, 0, 0, 0, 0x7d, 0x00]; // fCompress(0) followed by fBasketSize(32000)
            let pos = bytes
                .windows(8)
                .position(|w| w == marker)
                .expect("fCompress+fBasketSize marker");
            bytes[pos..pos + 4].copy_from_slice(&branch_comp.to_be_bytes());
        }
        let rf = open_mem(bytes);
        assert_eq!(rf.tree("T").unwrap().branches[0].compress, branch_comp);
        rf
    };
    // file_compress = 101 (Zlib), branch.compress = 0 (explicitly uncompressed) -> Fixed(None) fast-copies, Fixed(Zlib) re-encodes!
    let (_, r_b0_none) = merge_sources(
        &[make_compress_case(101, 0)],
        Cursor::new(Vec::new()),
        "b0_none.root",
        &fixed_merge_opts(Compression::None),
    )
    .unwrap();
    assert_eq!(
        r_b0_none.trees_fast_copied, 1,
        "branch.compress == 0 must be treated as explicit None"
    );
    let (_, r_b0_zlib) = merge_sources(
        &[make_compress_case(101, 0)],
        Cursor::new(Vec::new()),
        "b0_zlib.root",
        &fixed_merge_opts(Compression::Zlib(1)),
    )
    .unwrap();
    assert_eq!(
        r_b0_zlib.trees_fast_copied, 0,
        "branch.compress == 0 must NOT inherit file Zlib(1)"
    );

    // file_compress = 101 (Zlib), branch.compress = -1 (inherit) -> Fixed(Zlib) accepts codec, Fixed(None) rejects!
    let (_, r_bm1_none) = merge_sources(
        &[make_compress_case(101, -1)],
        Cursor::new(Vec::new()),
        "bm1_none.root",
        &fixed_merge_opts(Compression::None),
    )
    .unwrap();
    assert_eq!(
        r_bm1_none.trees_fast_copied, 0,
        "branch.compress == -1 must inherit file Zlib(1), not None"
    );
    let (_, r_bm1_zlib) = merge_sources(
        &[make_compress_case(101, -1)],
        Cursor::new(Vec::new()),
        "bm1_zlib.root",
        &fixed_merge_opts(Compression::Zlib(1)),
    )
    .unwrap();
    assert_eq!(
        r_bm1_zlib.trees_fast_copied, 1,
        "branch.compress == -1 must inherit file Zlib(1)"
    );
}

#[test]
fn merge_branch_and_field_order_independence_mixed_th_signed_weights_and_basket_size() {
    // 1. Reordered tree branches merge cleanly in BOTH fast-copy and re-encode modes
    let make_tree_ab = |reverse: bool,
                        ids: Vec<i32>,
                        pts: Vec<f64>,
                        tags: Vec<String>|
     -> RootFile<MemorySource> {
        let mut wopts = fixed_write_opts(Compression::None);
        wopts.basket_size = 64_000;
        let mut cols = vec![
            ("id".to_string(), Column::I32(ids)),
            ("pt".to_string(), Column::F64(pts)),
            ("tag".to_string(), Column::StdString(tags)),
        ];
        if reverse {
            cols.reverse();
        }
        let mut d = Directory::new();
        d.add_tree(Tree::new("Events", cols)).unwrap();
        open_mem(d.to_bytes("t.root", &wopts).unwrap())
    };
    for fast in [true, false] {
        let f1 = make_tree_ab(
            false,
            vec![1, 2],
            vec![10.5, 20.5],
            vec!["a".into(), "b".into()],
        );
        let f2 = make_tree_ab(
            true,
            vec![3, 4],
            vec![30.5, 40.5],
            vec!["c".into(), "d".into()],
        );
        let (buf, rep) = merge_sources(
            &[f1, f2],
            Cursor::new(Vec::new()),
            "reord.root",
            &fixed_merge_opts(Compression::None).with_fast_tree_copy(fast),
        )
        .unwrap();
        assert_eq!(rep.trees_merged, 1);
        assert_eq!(rep.trees_fast_copied, usize::from(fast));
        let out = open_mem(buf.into_inner());
        let t = out.tree("Events").unwrap();
        let names: Vec<&str> = t.branches.iter().map(|b| b.name.as_str()).collect();
        assert_eq!(
            names,
            vec!["id", "pt", "tag"],
            "output branch order should follow file 0"
        );
        assert_eq!(
            out.read_range(t.branch("id").unwrap(), 0, 4)
                .unwrap()
                .to_i32_vec()
                .unwrap(),
            vec![1, 2, 3, 4]
        );
        assert_eq!(
            out.read_range(t.branch("pt").unwrap(), 0, 4)
                .unwrap()
                .to_f64_vec()
                .unwrap(),
            vec![10.5, 20.5, 30.5, 40.5]
        );
        assert_eq!(
            out.read_strings(t.branch("tag").unwrap(), 0, 4).unwrap(),
            vec!["a", "b", "c", "d"]
        );
        // W7: fBasketSize preserved (64_000, not reset to 32_000!)
        assert_eq!(
            t.branch("id").unwrap().basket_size,
            64_000,
            "fBasketSize should be preserved (fast={fast})"
        );
    }

    // 2. Reordered RNTuple top-level fields merge cleanly
    let make_rnt = |reverse: bool, ids: &[i32], xs: &[f64]| -> RootFile<MemorySource> {
        let mut fw = FileWriter::new(
            Cursor::new(Vec::new()),
            "r.root",
            &fixed_write_opts(Compression::None),
        )
        .unwrap();
        let schema = if reverse {
            RNTupleSchema::new()
                .field("x", FieldSpec::F64)
                .field("id", FieldSpec::I32)
        } else {
            RNTupleSchema::new()
                .field("id", FieldSpec::I32)
                .field("x", FieldSpec::F64)
        };
        let mut w = fw
            .create_rntuple("", "NT", schema, RNTupleWriteOptions::default())
            .unwrap();
        for (&id, &x) in ids.iter().zip(xs) {
            if reverse {
                w.fill(&[EntryValue::F64(x), EntryValue::I32(id)]).unwrap();
            } else {
                w.fill(&[EntryValue::I32(id), EntryValue::F64(x)]).unwrap();
            }
        }
        w.finish().unwrap();
        open_mem(fw.finish().unwrap().into_inner())
    };
    let (rbuf, rrep) = merge_sources(
        &[
            make_rnt(false, &[1, 2], &[1.5, 2.5]),
            make_rnt(true, &[3, 4], &[3.5, 4.5]),
        ],
        Cursor::new(Vec::new()),
        "rnt_reord.root",
        &fixed_merge_opts(Compression::None),
    )
    .unwrap();
    assert_eq!(rrep.rntuples_merged, 1);
    let rout = open_mem(rbuf.into_inner());
    let nt = rout.rntuple_at("NT").unwrap();
    assert_eq!(
        rout.read_field(&nt, "id", 0, 4)
            .unwrap()
            .into_values()
            .unwrap()
            .to_i32_vec()
            .unwrap(),
        vec![1, 2, 3, 4]
    );
    assert_eq!(
        rout.read_field(&nt, "x", 0, 4)
            .unwrap()
            .into_values()
            .unwrap()
            .to_f64_vec()
            .unwrap(),
        vec![1.5, 2.5, 3.5, 4.5]
    );

    // 3. Mixed TH1F/TH1D, TH2F/TH2D, TH3F/TH3D merge into the first input's class
    let ax = Axis::Fixed {
        bins: 2,
        min: 0.0,
        max: 2.0,
    };
    let mut d1 = Directory::new();
    d1.add_histogram(
        Histogram::new(HistogramClass::TH1F, "h1_fd", "fd", ax.clone()).with_values(&[1.5, 2.5]),
    )
    .unwrap();
    d1.add_histogram(
        Histogram::new(HistogramClass::TH1D, "h1_df", "df", ax.clone()).with_values(&[1.25, 2.75]),
    )
    .unwrap();
    d1.add_histogram(
        Histogram::new_2d(HistogramClass::TH2F, "h2", "2d", ax.clone(), ax.clone())
            .with_values(&[1.0, 2.0, 3.0, 4.0]),
    )
    .unwrap();
    d1.add_histogram(
        Histogram::new_3d(
            HistogramClass::TH3D,
            "h3",
            "3d",
            ax.clone(),
            ax.clone(),
            ax.clone(),
        )
        .with_values(&[1.0; 8]),
    )
    .unwrap();

    let mut d2 = Directory::new();
    d2.add_histogram(
        Histogram::new(HistogramClass::TH1D, "h1_fd", "fd", ax.clone()).with_values(&[3.5, 4.5]),
    )
    .unwrap();
    d2.add_histogram(
        Histogram::new(HistogramClass::TH1F, "h1_df", "df", ax.clone()).with_values(&[0.75, 1.25]),
    )
    .unwrap();
    d2.add_histogram(
        Histogram::new_2d(HistogramClass::TH2D, "h2", "2d", ax.clone(), ax.clone())
            .with_values(&[10.0, 20.0, 30.0, 40.0]),
    )
    .unwrap();
    d2.add_histogram(
        Histogram::new_3d(
            HistogramClass::TH3F,
            "h3",
            "3d",
            ax.clone(),
            ax.clone(),
            ax.clone(),
        )
        .with_values(&[2.0; 8]),
    )
    .unwrap();

    let (hbuf, hrep) = merge_sources(
        &[
            open_mem(
                d1.to_bytes("h1.root", &fixed_write_opts(Compression::None))
                    .unwrap(),
            ),
            open_mem(
                d2.to_bytes("h2.root", &fixed_write_opts(Compression::None))
                    .unwrap(),
            ),
        ],
        Cursor::new(Vec::new()),
        "h_mix.root",
        &fixed_merge_opts(Compression::None),
    )
    .unwrap();
    assert_eq!(hrep.objects_merged, 4);
    let hout = open_mem(hbuf.into_inner());
    assert_eq!(hout.key_at("h1_fd").unwrap().class_name, "TH1F");
    assert_eq!(hout.histogram_at("h1_fd").unwrap().values(), &[5.0, 7.0]);
    assert_eq!(hout.key_at("h1_df").unwrap().class_name, "TH1D");
    assert_eq!(hout.histogram_at("h1_df").unwrap().values(), &[2.0, 4.0]);
    assert_eq!(hout.key_at("h2").unwrap().class_name, "TH2F");
    let got_h2 = hout.histogram2d_at("h2").unwrap();
    assert_eq!(
        [
            got_h2.contents[got_h2.cell(1, 1).unwrap()],
            got_h2.contents[got_h2.cell(2, 1).unwrap()],
            got_h2.contents[got_h2.cell(1, 2).unwrap()],
            got_h2.contents[got_h2.cell(2, 2).unwrap()],
        ],
        [11.0, 22.0, 33.0, 44.0]
    );
    assert_eq!(hout.key_at("h3").unwrap().class_name, "TH3D");
    let got_h3 = hout.histogram3d_at("h3").unwrap();
    for ix in 1..=2 {
        for iy in 1..=2 {
            for iz in 1..=2 {
                assert_eq!(got_h3.contents[got_h3.cell(ix, iy, iz).unwrap()], 3.0);
            }
        }
    }

    // 4. Signed MC weights: tsumw == 0.0 while tsumw2 > 0.0 must NOT be recomputed from bin centers!
    //    Suppose event 1 filled x=0.25 with w=+1, event 2 filled x=0.75 with w=-1 (both in bin 1 [0, 1)):
    //    contents[1] = 0.0, sumw2[1] = 2.0, entries = 2.0,
    //    tsumw = 0.0, tsumw2 = 2.0, tsumwx = 0.25 - 0.75 = -0.5, tsumwx2 = 0.0625 - 0.5625 = -0.5.
    //    If merged naively using `tsumw == 0.0` trigger, recomputing from bin contents would wipe tsumw2 to 0 and tsumwx to 0!
    let mut h_mc1 = Histogram::new(HistogramClass::TH1D, "mc", "signed mc", ax.clone());
    h_mc1.contents = vec![0.0, 0.0, 0.0, 0.0];
    h_mc1.sumw2 = vec![0.0, 2.0, 0.0, 0.0];
    h_mc1.entries = Some(2.0);
    h_mc1.stats = Some(vec![0.0, 2.0, -0.5, -0.5]);

    let mut h_mc2 = Histogram::new(HistogramClass::TH1D, "mc", "signed mc", ax.clone());
    h_mc2.contents = vec![0.0, 0.0, 0.0, 0.0];
    h_mc2.sumw2 = vec![0.0, 2.0, 0.0, 0.0];
    h_mc2.entries = Some(2.0);
    h_mc2.stats = Some(vec![0.0, 2.0, -0.5, -0.5]);

    let mut p_mc = Profile::new("pm", "signed mc prof", ax);
    p_mc.histogram.contents = vec![0.0, 0.0, 0.0, 0.0];
    p_mc.histogram.sumw2 = vec![0.0, 4.0, 0.0, 0.0];
    p_mc.bin_entries = vec![0.0, 0.0, 0.0, 0.0];
    p_mc.bin_sumw2 = vec![0.0, 2.0, 0.0, 0.0];
    p_mc.histogram.entries = Some(2.0);
    p_mc.histogram.stats = Some(vec![0.0, 2.0, -0.5, -0.5, 1.25, 0.75]);

    let wrap_mc = |h: Histogram, p: Profile| {
        let mut d = Directory::new();
        d.add_histogram(h).unwrap();
        d.add_profile(p).unwrap();
        open_mem(
            d.to_bytes("mc.root", &fixed_write_opts(Compression::None))
                .unwrap(),
        )
    };
    let (mc_buf, _) = merge_sources(
        &[wrap_mc(h_mc1, p_mc.clone()), wrap_mc(h_mc2, p_mc)],
        Cursor::new(Vec::new()),
        "mc_out.root",
        &fixed_merge_opts(Compression::None),
    )
    .unwrap();
    let mc_out = open_mem(mc_buf.into_inner());
    let mc_h = mc_out.histogram_at("mc").unwrap();
    assert_eq!(mc_h.entries, 4.0);
    assert_eq!(mc_h.tsumw, 0.0);
    assert_eq!(
        mc_h.tsumw2, 4.0,
        "signed MC tsumw2 must be preserved when tsumw cancels to 0"
    );
    assert_eq!(
        mc_h.tsumwx, -1.0,
        "signed MC tsumwx must be preserved when tsumw cancels to 0"
    );
    assert_eq!(
        mc_h.tsumwx2, -1.0,
        "signed MC tsumwx2 must be preserved when tsumw cancels to 0"
    );
    let mc_p = mc_out.profile_at("pm").unwrap();
    assert_eq!(mc_p.histogram.tsumw, 0.0);
    assert_eq!(mc_p.histogram.tsumw2, 4.0);
    assert_eq!(mc_p.histogram.tsumwx, -1.0);
    assert_eq!(mc_p.tsumwy, 2.5);
    assert_eq!(mc_p.tsumwy2, 1.5);
}

#[test]
fn merge_300_local_files_bounded_fds_and_streaming_fold() {
    let dir = temp_dir("300files");
    let n_files = 300usize;
    let mut paths = Vec::with_capacity(n_files);
    let ax = Axis::Fixed {
        bins: 2,
        min: 0.0,
        max: 2.0,
    };

    for i in 0..n_files {
        let p = dir.join(format!("part_{i:03}.root"));
        let mut d = Directory::new();
        d.add_histogram(
            Histogram::new(HistogramClass::TH1D, "h", "h", ax.clone()).with_values(&[1.0, 2.0]),
        )
        .unwrap();
        let mut prof = Profile::new("p", "p", ax.clone());
        prof.histogram.contents[1] = 3.0;
        prof.histogram.sumw2[1] = 9.0;
        prof.bin_entries[1] = 1.0;
        prof.histogram.entries = Some(1.0);
        d.add_profile(prof).unwrap();
        d.add_graph(Graph::new("g", "g", vec![i as f64], vec![(i as f64) * 2.0]))
            .unwrap();
        d.add_tree(Tree::new(
            "Events",
            vec![("id".into(), Column::I32(vec![i as i32]))],
        ))
        .unwrap();
        d.write_file(&p, &fixed_write_opts(Compression::None))
            .unwrap();
        paths.push(p);
    }

    let out_path = dir.join("merged_300.root");
    let rep = merge_files(&paths, &out_path, &MergeOptions::default()).unwrap();
    assert_eq!(rep.files_merged, n_files);
    assert_eq!(rep.objects_merged, 3);
    assert_eq!(rep.trees_merged, 1);
    assert_eq!(rep.trees_fast_copied, 1);

    let rf = RootFile::open(LocalFile::open(&out_path).unwrap()).unwrap();
    assert_eq!(rf.histogram_at("h").unwrap().values(), &[300.0, 600.0]);
    let p = rf.profile_at("p").unwrap();
    assert_eq!(p.bins.content(1), 3.0);
    assert_eq!(p.bins.bin_entries[1], 300.0);
    let g = rf.graph_at("g").unwrap();
    assert_eq!(g.x.len(), 300);
    assert_eq!(g.y[299], 598.0);
    let t = rf.tree("Events").unwrap();
    assert_eq!(t.entries, 300);
    let ids = rf
        .read_range(t.branch("id").unwrap(), 0, 300)
        .unwrap()
        .to_i32_vec()
        .unwrap();
    assert_eq!(ids, (0..300i32).collect::<Vec<_>>());

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn merge_reencode_streams_via_branch_batches_fetching_each_basket_once() {
    // 8 branches > LRU basket cache capacity (6), 10,000 entries/file, 16 KiB baskets (~5 baskets/branch),
    // tiny unaligned tree_batch_entries (100) -> BranchBatches aligns to cluster/basket boundaries and
    // fetches every on-disk basket of BOTH input files at most once.
    const N_BRANCHES: usize = 8;
    const N_PER_FILE: usize = 10_000;

    let make_file = |seed: i64| -> Vec<u8> {
        let mut opts = fixed_write_opts(Compression::None);
        opts.basket_size = 16_384;
        let specs: Vec<BranchSpec> = (0..N_BRANCHES)
            .map(|b| BranchSpec::new(format!("b{b}"), BranchKind::Scalar(Kind::I64)))
            .collect();
        let mut fw = FileWriter::new(Cursor::new(Vec::new()), "batch.root", &opts).unwrap();
        let mut tw = fw.create_tree("", "Events", "batch", specs).unwrap();
        let cols: Vec<Column> = (0..N_BRANCHES)
            .map(|b| {
                Column::I64(
                    (0..N_PER_FILE)
                        .map(|i| seed * 1_000_000 + (b as i64) * 100_000 + i as i64)
                        .collect(),
                )
            })
            .collect();
        tw.fill_batch(&cols).unwrap();
        tw.finish().unwrap();
        fw.finish().unwrap().into_inner()
    };

    let raw1 = make_file(1);
    let raw2 = make_file(2);
    let inputs = [open_mem(raw1), open_mem(raw2)];
    inputs[0].set_basket_cache_capacity(6);
    inputs[1].set_basket_cache_capacity(6);

    let basket_spans = |rf: &RootFile<MemorySource>| -> Vec<(u64, u64)> {
        let t = rf.tree("Events").unwrap();
        let mut spans = Vec::new();
        for b in &t.branches {
            let wb = b.write_basket as usize;
            assert!(
                wb >= 3,
                "branch {} should have multiple baskets, got {wb}",
                b.name
            );
            for i in 0..wb {
                spans.push((b.basket_seek[i] as u64, b.basket_bytes[i] as u64));
            }
        }
        spans
    };
    let spans1 = basket_spans(&inputs[0]);
    let spans2 = basket_spans(&inputs[1]);

    inputs[0].source().trace_ranges(true);
    inputs[1].source().trace_ranges(true);

    let merge_opts = MergeOptions::default()
        .with_compression(Compression::None)
        .with_fast_tree_copy(false)
        .with_tree_batch_entries(100);
    let (out_cur, rep) =
        merge_sources(&inputs, Cursor::new(Vec::new()), "merged.root", &merge_opts).unwrap();
    assert_eq!(rep.trees_merged, 1);
    assert_eq!(rep.trees_reencoded, 1);
    assert_eq!(rep.trees_fast_copied, 0);

    for (idx, (rf, spans)) in inputs.iter().zip([&spans1, &spans2]).enumerate() {
        let trace = rf.source().stats().ranges;
        for &(seek, len) in spans {
            let end = seek + len;
            let hits = trace
                .iter()
                .filter(|r| r.offset < end && seek < r.offset + r.length)
                .count();
            assert_eq!(
                hits, 1,
                "input {idx} basket [{seek}..{end}) fetched {hits} times (expected 1)"
            );
        }
    }

    let out = open_mem(out_cur.into_inner());
    let ot = out.tree("Events").unwrap();
    assert_eq!(ot.entries, (N_PER_FILE * 2) as i64);
    for b in 0..N_BRANCHES {
        let got = out
            .read_range(ot.branch(&format!("b{b}")).unwrap(), 0, ot.entries)
            .unwrap()
            .to_i64_vec()
            .unwrap();
        assert_eq!(got.len(), N_PER_FILE * 2);
        assert_eq!(got[0], 1_000_000 + (b as i64) * 100_000);
        assert_eq!(
            got[N_PER_FILE - 1],
            1_000_000 + (b as i64) * 100_000 + (N_PER_FILE as i64 - 1)
        );
        assert_eq!(got[N_PER_FILE], 2_000_000 + (b as i64) * 100_000);
        assert_eq!(
            got[N_PER_FILE * 2 - 1],
            2_000_000 + (b as i64) * 100_000 + (N_PER_FILE as i64 - 1)
        );
    }
}

#[test]
fn merge_rntuples_sealed_zero_recompress_and_fallbacks() {
    fn build_schema(reordered: bool) -> RNTupleSchema {
        let rec = FieldSpec::record(
            "Hit",
            vec![("x", FieldSpec::F64), ("tag", FieldSpec::String)],
        );
        let mut s = RNTupleSchema::new().with_description("sealed test");
        if reordered {
            s.add_field("rec", rec);
            s.add_field("opt", FieldSpec::optional(FieldSpec::I32));
            s.add_field("arr", FieldSpec::array(3, FieldSpec::I16));
            s.add_field("vv", FieldSpec::vector(FieldSpec::vector(FieldSpec::F64)));
            s.add_field("rv", FieldSpec::rvec(FieldSpec::I32));
            s.add_field("pt", FieldSpec::vector(FieldSpec::F32));
            s.add_field("label", FieldSpec::String);
            s.add_field("flag", FieldSpec::Bool);
            s.add_field("id", FieldSpec::I64);
        } else {
            s.add_field("id", FieldSpec::I64);
            s.add_field("flag", FieldSpec::Bool);
            s.add_field("label", FieldSpec::String);
            s.add_field("pt", FieldSpec::vector(FieldSpec::F32));
            s.add_field("rv", FieldSpec::rvec(FieldSpec::I32));
            s.add_field("vv", FieldSpec::vector(FieldSpec::vector(FieldSpec::F64)));
            s.add_field("arr", FieldSpec::array(3, FieldSpec::I16));
            s.add_field("opt", FieldSpec::optional(FieldSpec::I32));
            s.add_field("rec", rec);
        }
        s
    }

    let make_rntuple = |base: i64,
                        n_clusters: usize,
                        per_cluster: usize,
                        comp: Compression,
                        reordered: bool|
     -> Vec<u8> {
        let mut fw =
            FileWriter::new(Cursor::new(Vec::new()), "nt.root", &fixed_write_opts(comp)).unwrap();
        let nt_opts = RNTupleWriteOptions::default()
            .with_compression(comp)
            .with_page_size(256)
            .with_cluster_entries(per_cluster as u64);
        let mut stream = fw
            .create_rntuple("", "Events", build_schema(reordered), nt_opts)
            .unwrap();
        for c in 0..n_clusters {
            for j in 0..per_cluster {
                let k = base + (c * per_cluster + j) as i64;
                let v_id = EntryValue::I64(k);
                let v_flag = EntryValue::Bool(k % 2 == 0);
                let v_label = EntryValue::String(format!("evt_{k:04}_payload_compressible_aaaa"));
                let v_pt = EntryValue::List(
                    (0..((k.unsigned_abs() % 4) as usize))
                        .map(|m| EntryValue::F32(k as f32 + m as f32 * 0.5))
                        .collect(),
                );
                let v_rv = EntryValue::List(vec![
                    EntryValue::I32(k as i32),
                    EntryValue::I32((k * 2) as i32),
                ]);
                let v_vv = EntryValue::List(vec![EntryValue::List(vec![
                    EntryValue::F64(k as f64),
                    EntryValue::F64(k as f64 + 0.25),
                ])]);
                let v_arr = EntryValue::List(vec![
                    EntryValue::I16(k as i16),
                    EntryValue::I16((k + 1) as i16),
                    EntryValue::I16((k + 2) as i16),
                ]);
                let v_opt = if k % 3 == 0 {
                    EntryValue::Option(None)
                } else {
                    EntryValue::Option(Some(Box::new(EntryValue::I32(k as i32 * 10))))
                };
                let v_rec = EntryValue::Record(vec![
                    EntryValue::F64(k as f64 * 1.5),
                    EntryValue::String(format!("hit_{k}")),
                ]);
                if reordered {
                    stream
                        .fill(&[v_rec, v_opt, v_arr, v_vv, v_rv, v_pt, v_label, v_flag, v_id])
                        .unwrap();
                } else {
                    stream
                        .fill(&[v_id, v_flag, v_label, v_pt, v_rv, v_vv, v_arr, v_opt, v_rec])
                        .unwrap();
                }
            }
        }
        stream.finish().unwrap();
        fw.finish().unwrap().into_inner()
    };

    // 1. TargetCompression::Inherit with DIFFERENT input codecs (Zlib(6) + Zstd(5)):
    //    sealed-page merge MUST copy raw compressed page payloads byte-for-byte without re-encoding!
    let raw_a = make_rntuple(0, 2, 40, Compression::Zlib(6), false);
    let raw_b = make_rntuple(1000, 2, 30, Compression::Zstd(5), false);
    let rf_a = open_mem(raw_a.clone());
    let rf_b = open_mem(raw_b.clone());
    let nt_a = rf_a.rntuple_at("Events").unwrap();
    let nt_b = rf_b.rntuple_at("Events").unwrap();
    assert_eq!(nt_a.clusters.len(), 2);
    assert_eq!(nt_b.clusters.len(), 2);

    let (merged_cur, rep) = merge_sources(
        &[rf_a, rf_b],
        Cursor::new(Vec::new()),
        "sealed_inherit.root",
        &MergeOptions::default(),
    )
    .unwrap();
    assert_eq!(rep.rntuples_merged, 1);
    let merged_bytes = merged_cur.into_inner();
    let rf_out = open_mem(merged_bytes.clone());
    let nt_out = rf_out.rntuple_at("Events").unwrap();
    assert_eq!(nt_out.entries, 140);
    assert_eq!(nt_out.clusters.len(), 4);

    // Assert every single page payload byte-for-byte matches its source input (proving zero decompression/re-encoding)!
    let rf_a_check = open_mem(raw_a.clone());
    let rf_b_check = open_mem(raw_b.clone());
    let nt_a_check = rf_a_check.rntuple_at("Events").unwrap();
    let nt_b_check = rf_b_check.rntuple_at("Events").unwrap();
    let mut compressed_pages_verified = 0usize;
    for (out_ci, (src_bytes, src_nt, src_ci, expected_comp)) in [
        (&raw_a, &nt_a_check, 0usize, 106u32),
        (&raw_a, &nt_a_check, 1usize, 106u32),
        (&raw_b, &nt_b_check, 0usize, 505u32),
        (&raw_b, &nt_b_check, 1usize, 505u32),
    ]
    .into_iter()
    .enumerate()
    {
        for col_id in 0..nt_out.columns.len() {
            let out_comp = nt_out.clusters[out_ci].compression(col_id);
            let src_comp = src_nt.clusters[src_ci].compression(col_id);
            assert_eq!(
                out_comp, src_comp,
                "cluster {out_ci} col {col_id} compression"
            );
            assert_eq!(
                out_comp, expected_comp,
                "cluster {out_ci} col {col_id} expected codec"
            );
            let out_pages = nt_out.clusters[out_ci].pages(col_id);
            let src_pages = src_nt.clusters[src_ci].pages(col_id);
            assert_eq!(out_pages.len(), src_pages.len());
            for (op, sp) in out_pages.iter().zip(src_pages) {
                assert_eq!(op.elements, sp.elements);
                assert_eq!(op.checksum, sp.checksum);
                assert_eq!(op.locator.size, sp.locator.size);
                let total_len = op.locator.size as usize + if op.checksum { 8 } else { 0 };
                let o_slice = &merged_bytes
                    [op.locator.offset as usize..op.locator.offset as usize + total_len];
                let s_slice =
                    &src_bytes[sp.locator.offset as usize..sp.locator.offset as usize + total_len];
                assert_eq!(
                    o_slice, s_slice,
                    "sealed page payload must be copied verbatim byte-for-byte"
                );
                compressed_pages_verified += 1;
            }
        }
    }
    assert!(compressed_pages_verified >= 20);

    // Verify all decoded values across all 140 entries match inputs A + B!
    for fname in ["id", "flag", "label", "pt", "rv", "vv", "arr", "opt", "rec"] {
        let mut expected = rf_a_check.read_field(&nt_a_check, fname, 0, 80).unwrap();
        let part_b = rf_b_check.read_field(&nt_b_check, fname, 0, 60).unwrap();
        // Verify first 80 and last 60 separately
        assert_eq!(
            rf_out.read_field(&nt_out, fname, 0, 80).unwrap(),
            expected,
            "field {fname} [0..80)"
        );
        assert_eq!(
            rf_out.read_field(&nt_out, fname, 80, 140).unwrap(),
            part_b,
            "field {fname} [80..140)"
        );
        let _ = &mut expected;
    }

    // 2. TargetCompression::Fixed matching codec family (Zlib(9) inputs under Fixed(Zlib(1))) -> sealed copy preserves 109!
    let raw_z1 = make_rntuple(0, 1, 50, Compression::Zlib(9), false);
    let raw_z2 = make_rntuple(100, 1, 50, Compression::Zlib(9), false);
    let (z_cur, _) = merge_sources(
        &[open_mem(raw_z1.clone()), open_mem(raw_z2.clone())],
        Cursor::new(Vec::new()),
        "sealed_fixed.root",
        &MergeOptions::default().with_compression(Compression::Zlib(1)),
    )
    .unwrap();
    let z_out = open_mem(z_cur.into_inner());
    let z_nt = z_out.rntuple_at("Events").unwrap();
    assert_eq!(
        z_nt.clusters[0].compression(0),
        109,
        "matching codec family must preserve raw Zlib(9) sealed pages"
    );
    assert_eq!(z_nt.clusters[1].compression(0), 109);

    // 3. TargetCompression::Fixed mismatched codec (Zlib+Zstd -> Fixed(Lz4(1))) -> falls back to decode+re-encode (401)!
    let (lz4_cur, _) = merge_sources(
        &[open_mem(raw_a.clone()), open_mem(raw_b.clone())],
        Cursor::new(Vec::new()),
        "fallback_lz4.root",
        &MergeOptions::default().with_compression(Compression::Lz4(1)),
    )
    .unwrap();
    let lz4_out = open_mem(lz4_cur.into_inner());
    let lz4_nt = lz4_out.rntuple_at("Events").unwrap();
    assert_eq!(lz4_nt.entries, 140);
    for c in &lz4_nt.clusters {
        assert_eq!(
            c.compression(0),
            401,
            "mismatched Fixed codec must re-encode to LZ4"
        );
    }
    assert_eq!(
        lz4_out.read_field(&lz4_nt, "id", 0, 80).unwrap(),
        rf_a_check.read_field(&nt_a_check, "id", 0, 80).unwrap()
    );
    assert_eq!(
        lz4_out.read_field(&lz4_nt, "id", 80, 140).unwrap(),
        rf_b_check.read_field(&nt_b_check, "id", 0, 60).unwrap()
    );

    // 4. Reordered top-level fields -> falls back to decode+re-encode cleanly!
    let raw_reord = make_rntuple(500, 1, 25, Compression::Zlib(6), true);
    let (reord_cur, _) = merge_sources(
        &[open_mem(raw_a.clone()), open_mem(raw_reord.clone())],
        Cursor::new(Vec::new()),
        "fallback_reord.root",
        &MergeOptions::default(),
    )
    .unwrap();
    let reord_out = open_mem(reord_cur.into_inner());
    let reord_nt = reord_out.rntuple_at("Events").unwrap();
    assert_eq!(reord_nt.entries, 105);
    assert_eq!(
        reord_out
            .read_field(&reord_nt, "id", 80, 105)
            .unwrap()
            .into_values()
            .unwrap()
            .to_i64_vec()
            .unwrap(),
        (500..525i64).collect::<Vec<_>>()
    );

    // 5. Corrupt page checksum in sealed-eligible input -> returns Err(Error::Format), never silently copies!
    let mut bad_a = raw_a.clone();
    let p0 = nt_a_check.clusters[0].pages(0)[0];
    assert!(p0.checksum);
    bad_a[p0.locator.offset as usize] ^= 0x01;
    let err = merge_sources(
        &[open_mem(bad_a), open_mem(raw_b)],
        Cursor::new(Vec::new()),
        "corrupt.root",
        &MergeOptions::default(),
    )
    .unwrap_err();
    assert!(
        matches!(err, Error::Format { .. }),
        "corrupt sealed page must return Error::Format, got {err:?}"
    );
}
