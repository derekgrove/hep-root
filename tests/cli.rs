//! End-to-end integration tests for the pure-Rust `hep-root` CLI binary.
#![cfg(feature = "cli")]
#![forbid(unsafe_code)]

use std::path::PathBuf;
use std::process::{Command, Output};
use std::sync::atomic::{AtomicU64, Ordering};

use hep_root::rntuple::{
    EntryValue, FieldSpec, RNTupleFileWriter, RNTupleSchema, RNTupleWriteOptions,
};
use hep_root::write::{
    Axis, Column, Compression, Directory, Efficiency, Histogram, HistogramClass, ObjString,
    Options, Parameter, Profile, Tree,
};
use hep_root::{EfficiencyStatistic, LocalFile, ProfileErrorMode, RootFile};

fn bin() -> &'static str {
    env!("CARGO_BIN_EXE_hep-root")
}

fn fixture(name: &str) -> String {
    format!("{}/tests/vectors/{name}", env!("CARGO_MANIFEST_DIR"))
}

fn run_cli(args: &[&str]) -> Output {
    Command::new(bin())
        .args(args)
        .output()
        .expect("failed to execute hep-root binary")
}

fn stdout_str(out: &Output) -> String {
    String::from_utf8(out.stdout.clone()).expect("stdout was not valid UTF-8")
}

fn stderr_str(out: &Output) -> String {
    String::from_utf8(out.stderr.clone()).expect("stderr was not valid UTF-8")
}

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        static NEXT_ID: AtomicU64 = AtomicU64::new(0);
        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "hep-root-cli-{tag}-{}-{id}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&path);
        std::fs::create_dir_all(&path).expect("failed to create temp dir");
        TempDir(path)
    }

    fn path(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }

    fn str_path(&self, name: &str) -> String {
        self.path(name).to_string_lossy().into_owned()
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn write_opts(compression: Compression) -> Options {
    let mut o = Options::default();
    o.compression = compression;
    o.time = Some(1_795_700_525);
    o.uuid = Some([0x42; 16]);
    o
}

// ---------------------------------------------------------------------------
// 1. --version and --help
// ---------------------------------------------------------------------------

#[test]
fn version_and_help_flags() {
    for flag in ["--version", "-V"] {
        let out = run_cli(&[flag]);
        assert!(out.status.success(), "{flag} failed: {}", stderr_str(&out));
        assert_eq!(stdout_str(&out).trim(), format!("hep-root {}", env!("CARGO_PKG_VERSION")));
        assert!(stderr_str(&out).is_empty());
    }

    for args in [vec!["--help"], vec!["-h"], vec!["help"]] {
        let out = run_cli(&args);
        assert!(out.status.success(), "{args:?} failed: {}", stderr_str(&out));
        let text = stdout_str(&out);
        for cmd in ["ls", "fit", "eff", "diff", "merge", "to-rntuple"] {
            assert!(text.contains(cmd), "main help missing '{cmd}':\n{text}");
        }
    }

    for cmd in ["ls", "fit", "eff", "diff", "merge", "to-rntuple"] {
        let out_flag = run_cli(&[cmd, "--help"]);
        assert!(out_flag.status.success(), "{cmd} --help failed");
        assert!(stdout_str(&out_flag).contains(cmd));

        let out_help = run_cli(&["help", cmd]);
        assert!(out_help.status.success(), "help {cmd} failed");
        assert_eq!(stdout_str(&out_flag), stdout_str(&out_help));
    }
}

// ---------------------------------------------------------------------------
// 2. ls subcommand
// ---------------------------------------------------------------------------

#[test]
fn ls_histograms_cycles_dir_and_recursive() {
    let hist = fixture("histograms.root");

    // Default: recursive, latest cycles only
    let out = run_cli(&["ls", &hist]);
    assert!(out.status.success(), "stderr: {}", stderr_str(&out));
    let s = stdout_str(&out);
    assert!(s.contains("top;1"), "missing top;1:\n{s}");
    assert!(s.contains("TH1D"), "missing TH1D:\n{s}");
    assert!(s.contains("binA/sig;1"), "missing binA/sig;1:\n{s}");
    assert!(s.contains("binA/bkg;2"), "missing binA/bkg;2:\n{s}");
    assert!(!s.contains("binA/bkg;1"), "old cycle binA/bkg;1 should be hidden:\n{s}");
    assert!(s.contains("outer/inner/var;1"), "missing deep key:\n{s}");

    // --all-cycles shows both cycle 2 and cycle 1
    let out_all = run_cli(&["ls", &hist, "--all-cycles"]);
    assert!(out_all.status.success());
    let s_all = stdout_str(&out_all);
    assert!(s_all.contains("binA/bkg;2"), "missing binA/bkg;2:\n{s_all}");
    assert!(s_all.contains("binA/bkg;1"), "missing binA/bkg;1:\n{s_all}");

    // --dir scopes listing to subdirectory
    let out_dir = run_cli(&["ls", &hist, "--dir", "binA"]);
    assert!(out_dir.status.success());
    let s_dir = stdout_str(&out_dir);
    assert!(s_dir.contains("binA/sig;1"), "missing binA/sig;1:\n{s_dir}");
    assert!(s_dir.contains("binA/bkg;2"), "missing binA/bkg;2:\n{s_dir}");
    assert!(!s_dir.contains("top;1"), "top;1 should not be in --dir binA:\n{s_dir}");
    assert!(!s_dir.contains("binB/bkg"), "binB should not be in --dir binA:\n{s_dir}");

    // --no-recursive lists only top directory keys
    let out_flat = run_cli(&["ls", &hist, "--no-recursive"]);
    assert!(out_flat.status.success());
    let s_flat = stdout_str(&out_flat);
    assert!(s_flat.contains("top;1"));
    assert!(s_flat.contains("binA;1"));
    assert!(!s_flat.contains("binA/sig;1"));

    // Explicit -r / --recursive
    let out_rec = run_cli(&["ls", "-r", &hist]);
    assert!(out_rec.status.success());
    assert!(stdout_str(&out_rec).contains("outer/inner/var;1"));
}

#[test]
fn ls_trees_rntuples_and_objects() {
    let out_tree = run_cli(&["ls", &fixture("tree_v05.root")]);
    assert!(out_tree.status.success(), "stderr: {}", stderr_str(&out_tree));
    let st = stdout_str(&out_tree);
    assert!(st.contains("Events;1"), "missing Events;1:\n{st}");
    assert!(st.contains("TTree"), "missing TTree:\n{st}");
    assert!(st.contains("entries=10"), "missing entries=10:\n{st}");

    let out_rnt = run_cli(&["ls", &fixture("rntuple_types.root")]);
    assert!(out_rnt.status.success(), "stderr: {}", stderr_str(&out_rnt));
    let sr = stdout_str(&out_rnt);
    assert!(sr.contains("types;1"), "missing types;1:\n{sr}");
    assert!(sr.contains("ROOT::RNTuple"), "missing ROOT::RNTuple:\n{sr}");
    assert!(sr.contains("entries=30"), "missing entries=30:\n{sr}");
    assert!(sr.contains("clusters=3"), "missing clusters=3:\n{sr}");

    let out_obj = run_cli(&["ls", &fixture("objects.root")]);
    assert!(out_obj.status.success(), "stderr: {}", stderr_str(&out_obj));
    let so = stdout_str(&out_obj);
    assert!(so.contains("eff/e1;1"), "missing eff/e1;1:\n{so}");
    assert!(so.contains("TEfficiency"), "missing TEfficiency:\n{so}");
}

// ---------------------------------------------------------------------------
// 3. fit subcommand
// ---------------------------------------------------------------------------

#[test]
fn fit_auto_discovery_explicit_key_and_top() {
    let roofit = fixture("roofit-6.38.root");

    // Auto-discover RooFitResult
    let out = run_cli(&["fit", &roofit]);
    assert!(out.status.success(), "stderr: {}", stderr_str(&out));
    let s = stdout_str(&out);
    assert!(s.contains("FitResult: fit"), "missing FitResult header:\n{s}");
    assert!(s.contains("status:") && s.contains("0 (converged)"), "missing status:\n{s}");
    assert!(s.contains("covQual:") && s.contains("3 (full accurate)"), "missing covQual:\n{s}");
    assert!(s.contains("minNll:") && s.contains("-279.979983"), "missing minNll:\n{s}");
    assert!(s.contains("edm:"), "missing edm:\n{s}");
    assert!(s.contains("invalidNll:") && s.contains('0'), "missing invalidNll:\n{s}");
    assert!(
        s.contains("statusHistory:") && s.contains("MINIMIZE=0") && s.contains("HESSE=0") && s.contains("MINOS=0"),
        "missing statusHistory:\n{s}"
    );
    // Asymmetric error on mean + pull table + correlations
    assert!(s.contains("mean") && s.contains("-0.514304/+0.464757"), "missing mean asym error:\n{s}");
    assert!(s.contains("Top pulls"), "missing top pulls:\n{s}");
    assert!(s.contains("Top off-diagonal correlations"), "missing correlations:\n{s}");
    assert!(s.contains("+0.8784"), "missing top correlation nbkg/tau:\n{s}");

    // Explicit key + --top 2
    let out_top = run_cli(&["fit", &roofit, "fit", "--top", "2"]);
    assert!(out_top.status.success(), "stderr: {}", stderr_str(&out_top));
    let st = stdout_str(&out_top);
    assert!(st.contains("top 2 of 6"), "expected top 2 pulls:\n{st}");
    assert!(st.contains("top 2 of 15"), "expected top 2 correlations:\n{st}");
}

// ---------------------------------------------------------------------------
// 4. eff subcommand
// ---------------------------------------------------------------------------

#[test]
fn eff_explicit_and_auto_discovered() {
    let objs = fixture("objects.root");

    // Explicit 1D efficiency key
    let out = run_cli(&["eff", &objs, "eff/e1"]);
    assert!(out.status.success(), "stderr: {}", stderr_str(&out));
    let s = stdout_str(&out);
    assert!(s.contains("Efficiency: e1 (key: eff/e1)"), "missing header:\n{s}");
    assert!(s.contains("dimension:        1D"), "missing dimension:\n{s}");
    assert!(s.contains("Wilson"), "missing Wilson statistic:\n{s}");
    assert!(s.contains("0.950000"), "missing confidence level:\n{s}");
    assert!(s.contains("weighted:         false"), "missing weighted flag:\n{s}");
    assert!(s.contains("[0, 1)"), "missing bin edge range:\n{s}");
    assert!(s.contains("0.600000") && s.contains("-0.369276") && s.contains("+0.282379"), "missing exact interval:\n{s}");

    // --all-bins includes underflow and overflow
    let out_all = run_cli(&["eff", &objs, "eff/e1", "--all-bins"]);
    assert!(out_all.status.success());
    let sa = stdout_str(&out_all);
    assert!(sa.contains("underflow") && sa.contains("overflow"), "missing UF/OF:\n{sa}");

    // Auto-discover all TEfficiency keys (1D, 2D, 3D, weighted, deep)
    let out_auto = run_cli(&["eff", &objs]);
    assert!(out_auto.status.success(), "stderr: {}", stderr_str(&out_auto));
    let sau = stdout_str(&out_auto);
    for key in ["eff/e1", "eff/e1w", "eff/e2", "eff/e2w", "eff/e3", "deep/a/b/e"] {
        assert!(sau.contains(key), "auto-discovery missed {key}:\n{sau}");
    }
    assert!(sau.contains("dimension:        2D"));
    assert!(sau.contains("dimension:        3D"));
    assert!(sau.contains("weighted:         true"));
}

// ---------------------------------------------------------------------------
// 5. diff subcommand
// ---------------------------------------------------------------------------

#[test]
fn diff_identical_and_workspace_files() {
    let hist = fixture("histograms.root");
    let out_same = run_cli(&["diff", &hist, &hist, "--exit-code"]);
    assert!(out_same.status.success(), "identical files should exit 0");
    assert!(stdout_str(&out_same).contains("No differences found."));

    // RooWorkspace diff between roofit-6.38.root and roofit_v06.root
    let rf1 = fixture("roofit-6.38.root");
    let rf2 = fixture("roofit_v06.root");
    let out_ws = run_cli(&["diff", &rf1, &rf2, "--exit-code"]);
    assert_eq!(out_ws.status.code(), Some(1), "different files with --exit-code should exit 1");
    let sw = stdout_str(&out_ws);
    assert!(sw.contains("~ w (RooWorkspace):"), "missing workspace diff section:\n{sw}");
    assert!(sw.contains("+ variable mass"), "missing added variable:\n{sw}");
    assert!(sw.contains("- variable x"), "missing removed variable:\n{sw}");
    assert!(sw.contains("+ category channel"), "missing added category:\n{sw}");
    assert!(sw.contains("~ node model: class RooAddPdf -> RooProdPdf"), "missing changed node:\n{sw}");
    assert!(sw.contains("+ dataset data_obs"), "missing added dataset:\n{sw}");
    assert!(sw.contains("+ snapshot prefit"), "missing added snapshot:\n{sw}");
}

#[test]
fn diff_histograms_profiles_efficiencies_and_metadata() {
    let tmp = TempDir::new("diff-objects");
    let path_a = tmp.str_path("a.root");
    let path_b = tmp.str_path("b.root");

    let mut dir_a = Directory::new();
    dir_a
        .add_histogram(
            Histogram::new(
                HistogramClass::TH1D,
                "h1",
                "h1",
                Axis::Fixed { bins: 3, min: 0.0, max: 3.0 },
            )
            .with_values(&[1.0, 2.0, 3.0]),
        )
        .unwrap();
    dir_a
        .add_histogram(
            Histogram::new_2d(
                HistogramClass::TH2F,
                "h2_axes",
                "h2",
                Axis::Fixed { bins: 2, min: 0.0, max: 2.0 },
                Axis::Fixed { bins: 2, min: 0.0, max: 2.0 },
            )
            .with_values(&[1.0, 2.0, 3.0, 4.0]),
        )
        .unwrap();
    let mut prof_a = Profile::new("p1", "profile", Axis::Fixed { bins: 2, min: 0.0, max: 2.0 });
    prof_a.error_mode = ProfileErrorMode::Mean;
    prof_a.histogram.contents[1] = 10.0;
    prof_a.histogram.sumw2[1] = 100.0;
    prof_a.bin_entries[1] = 2.0;
    prof_a.histogram.entries = Some(2.0);
    dir_a.add_profile(prof_a).unwrap();

    let passed_a = Histogram::new(
        HistogramClass::TH1D,
        "e_passed",
        "passed",
        Axis::Fixed { bins: 2, min: 0.0, max: 2.0 },
    )
    .with_values(&[3.0, 4.0]);
    let total_a = Histogram::new(
        HistogramClass::TH1D,
        "e_total",
        "total",
        Axis::Fixed { bins: 2, min: 0.0, max: 2.0 },
    )
    .with_values(&[5.0, 5.0]);
    let mut eff_a = Efficiency::new("eff1", "eff", passed_a, total_a);
    eff_a.statistic = EfficiencyStatistic::ClopperPearson;
    dir_a.add_efficiency(eff_a).unwrap();

    dir_a.add_parameter(Parameter::f64("scale", 1.25)).unwrap();
    dir_a.add_obj_string("tag", ObjString::new("v1")).unwrap();
    dir_a
        .add_histogram(
            Histogram::new(
                HistogramClass::TH1F,
                "only_a",
                "only a",
                Axis::Fixed { bins: 1, min: 0.0, max: 1.0 },
            )
            .with_values(&[1.0]),
        )
        .unwrap();
    dir_a.add_obj_string("switched", ObjString::new("hello")).unwrap();
    dir_a.write_file(&path_a, &write_opts(Compression::None)).unwrap();

    let mut dir_b = Directory::new();
    dir_b
        .add_histogram(
            Histogram::new(
                HistogramClass::TH1D,
                "h1",
                "h1",
                Axis::Fixed { bins: 3, min: 0.0, max: 3.0 },
            )
            .with_values(&[1.0, 5.5, 3.0]),
        )
        .unwrap();
    dir_b
        .add_histogram(
            Histogram::new_2d(
                HistogramClass::TH2F,
                "h2_axes",
                "h2",
                Axis::Fixed { bins: 3, min: 0.0, max: 3.0 },
                Axis::Fixed { bins: 2, min: 0.0, max: 2.0 },
            )
            .with_values(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
        )
        .unwrap();
    let mut prof_b = Profile::new("p1", "profile", Axis::Fixed { bins: 2, min: 0.0, max: 2.0 });
    prof_b.error_mode = ProfileErrorMode::Mean;
    prof_b.histogram.contents[1] = 16.0;
    prof_b.histogram.sumw2[1] = 256.0;
    prof_b.bin_entries[1] = 2.0;
    prof_b.histogram.entries = Some(2.0);
    dir_b.add_profile(prof_b).unwrap();

    let passed_b = Histogram::new(
        HistogramClass::TH1D,
        "e_passed",
        "passed",
        Axis::Fixed { bins: 2, min: 0.0, max: 2.0 },
    )
    .with_values(&[4.0, 4.0]);
    let total_b = Histogram::new(
        HistogramClass::TH1D,
        "e_total",
        "total",
        Axis::Fixed { bins: 2, min: 0.0, max: 2.0 },
    )
    .with_values(&[5.0, 5.0]);
    let mut eff_b = Efficiency::new("eff1", "eff", passed_b, total_b);
    eff_b.statistic = EfficiencyStatistic::ClopperPearson;
    dir_b.add_efficiency(eff_b).unwrap();

    dir_b.add_parameter(Parameter::f64("scale", 2.5)).unwrap();
    dir_b.add_obj_string("tag", ObjString::new("v2")).unwrap();
    dir_b
        .add_histogram(
            Histogram::new(
                HistogramClass::TH1F,
                "only_b",
                "only b",
                Axis::Fixed { bins: 1, min: 0.0, max: 1.0 },
            )
            .with_values(&[2.0]),
        )
        .unwrap();
    dir_b.add_parameter(Parameter::i32("switched", 7)).unwrap();
    dir_b.write_file(&path_b, &write_opts(Compression::None)).unwrap();

    // Without --exit-code, returns 0 even when differences exist
    let out_no_ec = run_cli(&["diff", &path_a, &path_b]);
    assert!(out_no_ec.status.success());

    // With --exit-code, returns 1
    let out = run_cli(&["diff", &path_a, &path_b, "--exit-code"]);
    assert_eq!(out.status.code(), Some(1));
    let s = stdout_str(&out);
    assert!(s.contains("- only_a (TH1F)"), "missing removed key:\n{s}");
    assert!(s.contains("+ only_b (TH1F)"), "missing added key:\n{s}");
    assert!(s.contains("~ switched: class changed TObjString -> TParameter<int>"), "missing class change:\n{s}");
    assert!(s.contains("~ h1 (TH1D):") && s.contains("max |diff| = 3.5") && s.contains("sum diff = +3.5"), "missing h1 diff:\n{s}");
    assert!(s.contains("~ h2_axes (TH2F):") && s.contains("x-axis bins: 2 -> 3"), "missing h2 axis diff:\n{s}");
    assert!(s.contains("~ p1 (TProfile):") && s.contains("bin means:"), "missing profile diff:\n{s}");
    assert!(s.contains("~ eff1 (TEfficiency):") && s.contains("passed.bins:"), "missing efficiency diff:\n{s}");
    assert!(s.contains("~ scale (TParameter<double>):") && s.contains("1.25 -> 2.5"), "missing param diff:\n{s}");
    assert!(s.contains("~ tag (TObjString):") && s.contains("\"v1\" -> \"v2\""), "missing objstring diff:\n{s}");
}

// ---------------------------------------------------------------------------
// 6. merge subcommand
// ---------------------------------------------------------------------------

#[test]
fn merge_fast_copy_reencode_conflict_and_rntuple() {
    let tmp = TempDir::new("merge");
    let p1 = tmp.str_path("part1.root");
    let p2 = tmp.str_path("part2.root");
    let p2_conflict = tmp.str_path("part2_conflict.root");

    let build_part = |path: &str, vals: &[f64], tree_x: Vec<f64>, tag: &str| {
        let mut root = Directory::new();
        let sub = root.add_directory("sub", Directory::new()).unwrap();
        sub.add_histogram(
            Histogram::new(
                HistogramClass::TH1D,
                "h",
                "h",
                Axis::Fixed { bins: 2, min: 0.0, max: 2.0 },
            )
            .with_values(vals),
        )
        .unwrap();
        root.add_obj_string("meta_tag", ObjString::new(tag)).unwrap();
        root.add_tree(Tree::new("Events", vec![("x".into(), Column::F64(tree_x))]))
            .unwrap();
        root.write_file(path, &write_opts(Compression::Lz4(1))).unwrap();
    };

    build_part(&p1, &[10.0, 20.0], vec![1.0, 2.0, 3.0], "runA");
    build_part(&p2, &[5.0, 7.5], vec![4.0, 5.0], "runA");
    build_part(&p2_conflict, &[5.0, 7.5], vec![4.0, 5.0], "runB");

    // Fast copy + 64-bit threshold
    let out_fast = tmp.str_path("merged_fast.root");
    let res_fast = run_cli(&[
        "merge",
        &out_fast,
        &p1,
        &p2,
        "--compression",
        "lz4",
        "--level",
        "1",
        "--large-file-threshold",
        "4096",
    ]);
    assert!(res_fast.status.success(), "stderr: {}", stderr_str(&res_fast));
    let sf = stdout_str(&res_fast);
    assert!(sf.contains("Merged 2 files"), "missing merge summary:\n{sf}");
    assert!(sf.contains("1 fast-copied, 0 re-encoded"), "expected fast copy:\n{sf}");

    let rf = RootFile::open(LocalFile::open(&out_fast).unwrap()).unwrap();
    assert!(rf.header().large(), "expected 64-bit file upgrade past 4096 bytes");
    let h = rf.histogram_at("sub/h").unwrap();
    assert_eq!(h.values(), &[15.0, 27.5]);
    assert_eq!(rf.tree_entries("Events").unwrap(), 5);

    // Re-encode with --no-fast-copy and zstd
    let out_reenc = tmp.str_path("merged_reenc.root");
    let res_reenc = run_cli(&[
        "merge",
        &out_reenc,
        &p1,
        &p2,
        "--compression",
        "zstd",
        "--level",
        "3",
        "--no-fast-copy",
    ]);
    assert!(res_reenc.status.success(), "stderr: {}", stderr_str(&res_reenc));
    let sr = stdout_str(&res_reenc);
    assert!(sr.contains("0 fast-copied, 1 re-encoded"), "expected re-encoded tree:\n{sr}");

    // Metadata conflict: error vs keep-first
    let out_err = tmp.str_path("merged_err.root");
    let res_err = run_cli(&["merge", &out_err, &p1, &p2_conflict, "--on-conflict", "error"]);
    assert!(!res_err.status.success(), "expected failure on metadata conflict");
    assert!(!stderr_str(&res_err).is_empty());

    let out_keep = tmp.str_path("merged_keep.root");
    let res_keep = run_cli(&["merge", &out_keep, &p1, &p2_conflict, "--on-conflict", "keep-first"]);
    assert!(res_keep.status.success(), "stderr: {}", stderr_str(&res_keep));
    let rf_keep = RootFile::open(LocalFile::open(&out_keep).unwrap()).unwrap();
    assert_eq!(rf_keep.obj_string_at("meta_tag").unwrap().value, "runA");

    // RNTuple merge (two Format 1.0 RNTuple files)
    let rnt1 = tmp.str_path("rnt1.root");
    let rnt2 = tmp.str_path("rnt2.root");
    let write_rnt = |path: &str, ids: &[i32]| {
        let schema = RNTupleSchema::new()
            .field("id", FieldSpec::I32)
            .field("label", FieldSpec::String);
        let mut rnt_opts = RNTupleWriteOptions::default();
        rnt_opts.compression = Compression::Zstd(3);
        rnt_opts.time = Some(1_795_700_525);
        rnt_opts.uuid = Some([0x55; 16]);
        let mut w = RNTupleFileWriter::create(path, "Events", schema, rnt_opts).unwrap();
        for &id in ids {
            w.fill(&[EntryValue::I32(id), EntryValue::String(format!("evt_{id}"))])
                .unwrap();
        }
        w.finish().unwrap();
    };
    write_rnt(&rnt1, &[1, 2, 3]);
    write_rnt(&rnt2, &[4, 5]);

    let out_rnt = tmp.str_path("merged_rnt.root");
    let res_rnt = run_cli(&["merge", &out_rnt, &rnt1, &rnt2, "--compression", "zstd"]);
    assert!(res_rnt.status.success(), "stderr: {}", stderr_str(&res_rnt));
    assert!(stdout_str(&res_rnt).contains("rntuples:    1"));
    let rf_rnt = RootFile::open(LocalFile::open(&out_rnt).unwrap()).unwrap();
    let merged_nt = rf_rnt.rntuple_at("Events").unwrap();
    assert_eq!(merged_nt.entries, 5);
    assert_eq!(merged_nt.clusters.len(), 2);
}

// ---------------------------------------------------------------------------
// 7. to-rntuple subcommand
// ---------------------------------------------------------------------------

#[test]
fn to_rntuple_single_branches_skip_rvec_and_chain() {
    let tmp = TempDir::new("to-rntuple");

    // Single file with nested tree path + --rvec + custom output name + --cluster-entries
    let stl_in = format!("{}:ntuple/Events", fixture("stl_vectors.root"));
    let stl_out_file = tmp.str_path("stl_rvec.root");
    let stl_out_spec = format!("{stl_out_file}:MyEvents");
    let res_rvec = run_cli(&[
        "to-rntuple",
        &stl_in,
        &stl_out_spec,
        "--compression",
        "lz4",
        "--level",
        "1",
        "--cluster-entries",
        "2",
        "--rvec",
    ]);
    assert!(res_rvec.status.success(), "stderr: {}", stderr_str(&res_rvec));
    let s = stdout_str(&res_rvec);
    assert!(s.contains("entries:  6"), "missing entries=6:\n{s}");
    assert!(s.contains("clusters: 3"), "missing clusters=3:\n{s}");

    let rf = RootFile::open(LocalFile::open(&stl_out_file).unwrap()).unwrap();
    let nt = rf.rntuple_at("MyEvents").unwrap();
    assert_eq!(nt.entries, 6);
    assert_eq!(nt.clusters.len(), 3);
    assert!(
        nt.top_fields()
            .iter()
            .any(|f| f.type_name.starts_with("ROOT::VecOps::RVec<")),
        "expected RVec field type in {:?}",
        nt.top_fields().iter().map(|f| &f.type_name).collect::<Vec<_>>()
    );

    // --branches + --skip-unsupported on tree_v05.root (ps is an unsupported branch)
    let v05_in = format!("{}:Events", fixture("tree_v05.root"));
    let v05_out_fail = tmp.str_path("v05_fail.root");
    let res_fail = run_cli(&[
        "to-rntuple",
        &v05_in,
        &v05_out_fail,
        "--branches",
        "idx,ps,vvf",
    ]);
    assert!(!res_fail.status.success(), "expected failure without --skip-unsupported");
    assert!(!stderr_str(&res_fail).is_empty());

    let v05_out_skip = tmp.str_path("v05_skip.root");
    let res_skip = run_cli(&[
        "to-rntuple",
        &v05_in,
        &v05_out_skip,
        "--branches",
        "idx,ps,vvf",
        "--skip-unsupported",
        "--compression",
        "zstd",
        "--level",
        "3",
    ]);
    assert!(res_skip.status.success(), "stderr: {}", stderr_str(&res_skip));
    let ss = stdout_str(&res_skip);
    assert!(ss.contains("entries:  10"), "missing entries=10:\n{ss}");
    assert!(ss.contains("fields:   2 (idx, vvf)"), "missing converted fields:\n{ss}");
    assert!(ss.contains("skipped:  1") && ss.contains("ps"), "missing skipped branch ps:\n{ss}");

    let rf_skip = RootFile::open(LocalFile::open(&v05_out_skip).unwrap()).unwrap();
    let nt_skip = rf_skip.rntuple_at("Events").unwrap();
    assert_eq!(nt_skip.entries, 10);
    let top_names: Vec<&str> = nt_skip.top_fields().iter().map(|f| f.name.as_str()).collect();
    assert_eq!(top_names, vec!["idx", "vvf"]);

    // Multi-file chain conversion
    let c1 = format!("{}:Events", fixture("codecs-none.root"));
    let c2 = format!("{}:Events", fixture("codecs-lz4.root"));
    let chain_out_file = tmp.str_path("chain.root");
    let chain_out_spec = format!("{chain_out_file}:Combined");
    let res_chain = run_cli(&[
        "to-rntuple",
        &c1,
        &c2,
        &chain_out_spec,
        "--compression",
        "none",
        "--cluster-entries",
        "5",
    ]);
    assert!(res_chain.status.success(), "stderr: {}", stderr_str(&res_chain));
    let sc = stdout_str(&res_chain);
    assert!(sc.contains("Converted 2 files"), "missing chain summary:\n{sc}");
    assert!(sc.contains("entries:  14"), "missing 14 entries:\n{sc}");
    assert!(sc.contains("clusters: 3"), "missing 3 clusters:\n{sc}");

    let rf_chain = RootFile::open(LocalFile::open(&chain_out_file).unwrap()).unwrap();
    let nt_chain = rf_chain.rntuple_at("Combined").unwrap();
    assert_eq!(nt_chain.entries, 14);
    assert_eq!(nt_chain.clusters.len(), 3);
}

// ---------------------------------------------------------------------------
// 8. Error handling
// ---------------------------------------------------------------------------

#[test]
fn error_handling_missing_files_and_bad_args() {
    let tmp = TempDir::new("errors");
    let missing = tmp.str_path("does_not_exist.root");
    let hist = fixture("histograms.root");

    let failing_cases: &[&[&str]] = &[
        &[],
        &["unknown-cmd"],
        &["ls"],
        &["ls", "--bogus-flag", &hist],
        &["ls", &missing],
        &["fit", &missing],
        &["fit", &hist], // no RooFitResult
        &["eff", &missing],
        &["eff", &hist], // no TEfficiency
        &["diff", &hist],
        &["diff", &missing, &hist, "--exit-code"],
        &["merge", &tmp.str_path("o.root")],
        &["merge", &tmp.str_path("o.root"), &hist, "--compression", "bzip2"],
        &["merge", &tmp.str_path("o.root"), &hist, "--level", "3"], // level without compression
        &["merge", &tmp.str_path("o.root"), &hist, "--on-conflict", "bogus"],
        &["to-rntuple", &hist, &tmp.str_path("o.root")], // missing :tree
        &[
            "to-rntuple",
            &format!("{}:Events", fixture("codecs-none.root")),
            &format!("{}:Empty", fixture("codecs-lz4.root")),
            &tmp.str_path("o.root"),
        ], // mismatched tree names across chain
    ];

    for args in failing_cases {
        let out = run_cli(args);
        assert!(
            !out.status.success(),
            "expected failure for args {args:?}, got success with stdout:\n{}",
            stdout_str(&out)
        );
        assert!(
            !stderr_str(&out).trim().is_empty(),
            "expected non-empty stderr for args {args:?}"
        );
    }

    // diff runtime error under --exit-code returns 2 (distinguishable from diff-found=1)
    let out_diff_err = run_cli(&["diff", &missing, &hist, "--exit-code"]);
    assert_eq!(out_diff_err.status.code(), Some(2));
}

#[test]
fn merge_skip_unsupported_flag() {
    let tmp = TempDir::new("merge_skip");
    let mixed = tmp.str_path("mixed.root");
    let out_err = tmp.str_path("out_err.root");
    let out_skip = tmp.str_path("out_skip.root");

    // Copy roofit-6.38.root (contains non-mergeable RooFit objects) and add a TH1D.
    std::fs::copy(fixture("roofit-6.38.root"), &mixed).unwrap();
    let mut upd = hep_root::write::FileUpdater::open(&mixed, &write_opts(Compression::None)).unwrap();
    let h = Histogram::new(HistogramClass::TH1D, "h_yield", "yield", Axis::Fixed { bins: 2, min: 0.0, max: 2.0 })
        .with_values(&[3.0, 5.0]);
    upd.add_histogram("", &h).unwrap();
    upd.finish().unwrap();

    // Without --skip-unsupported, merge fails.
    let res_fail = run_cli(&["merge", &out_err, &mixed, &mixed]);
    assert!(!res_fail.status.success());

    // With --skip-unsupported, merge succeeds and reports skipped count.
    let res_ok = run_cli(&["merge", &out_skip, &mixed, &mixed, "--skip-unsupported"]);
    assert!(res_ok.status.success(), "stderr: {}", stderr_str(&res_ok));
    let s = stdout_str(&res_ok);
    assert!(s.contains("skipped:     5"), "expected skipped count in output:\n{s}");
    let rf = RootFile::open(LocalFile::open(&out_skip).unwrap()).unwrap();
    assert_eq!(rf.histogram_at("h_yield").unwrap().values(), &[6.0, 10.0]);
}
