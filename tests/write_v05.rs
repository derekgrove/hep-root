//! Integration tests for v0.5.0 writing capabilities:
//! - Streaming `FileWriter<W: Write + Seek>` and `TreeWriter<'a, W>`
//! - 64-bit large files (both low-threshold compact tests and real sparse >2 GiB files)
//! - Rich multi-basket `TTree`s (scalars, fixed arrays, counted jagged arrays, all 11 unsplit `std::vector<T>`,
//!   `std::string`, `TString`, `std::vector<std::string>`)
//! - Modern write codecs (`Compression::Lz4`, `Compression::Zstd`, `Compression::Zlib`, `Compression::None`)
//! - New object writers (`Efficiency`, `Parameter`, `ObjString`)
//! - Safe `FileUpdater<W: Read + Write + Seek>` (`UPDATE` mode)

use std::io::{Cursor, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use hep_root::columns::Kind;
use hep_root::source::MemorySource;
use hep_root::write::{
    Axis, BranchKind, BranchSpec, Column, Compression, Directory, Efficiency, FileUpdater, FileWriter, Graph,
    Histogram, HistogramClass, ObjString, Options, Parameter, Profile, Tree, WriteError,
};
use hep_root::{EfficiencyStatistic, LocalFile, RootFile, Value};

fn fixed_opts() -> Options {
    let mut o = Options::default();
    o.uuid = Some([0x3c; 16]);
    o.time = Some(1_795_700_525);
    o
}

fn open_mem(bytes: Vec<u8>) -> RootFile<MemorySource> {
    RootFile::open(MemorySource(bytes)).unwrap()
}

fn temp_path(tag: &str) -> PathBuf {
    std::env::temp_dir().join(format!("hep-root-v05-{tag}-{}.root", std::process::id()))
}

fn maybe_dump(name: &str, bytes: &[u8]) {
    if let Ok(dir) = std::env::var("HEP_ROOT_V05_DUMP_DIR") {
        let p = Path::new(&dir).join(name);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(p, bytes).unwrap();
    }
}

fn build_rich_specs() -> Vec<BranchSpec> {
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
        BranchSpec::new("fix_d", BranchKind::FixedArray { kind: Kind::F64, len: 3 }),
        BranchSpec::new("fix_b", BranchKind::FixedArray { kind: Kind::Bool, len: 2 }),
        BranchSpec::new("nJet", BranchKind::Scalar(Kind::I32)),
        BranchSpec::new("Jet_pt", BranchKind::CountedArray { kind: Kind::F32, counter: "nJet".into() }),
        BranchSpec::new("Jet_id", BranchKind::CountedArray { kind: Kind::I32, counter: "nJet".into() }),
        BranchSpec::new("v_bool", BranchKind::Vector(Kind::Bool)),
        BranchSpec::new("v_i8", BranchKind::Vector(Kind::I8)),
        BranchSpec::new("v_u8", BranchKind::Vector(Kind::U8)),
        BranchSpec::new("v_i16", BranchKind::Vector(Kind::I16)),
        BranchSpec::new("v_u16", BranchKind::Vector(Kind::U16)),
        BranchSpec::new("v_i32", BranchKind::Vector(Kind::I32)),
        BranchSpec::new("v_u32", BranchKind::Vector(Kind::U32)),
        BranchSpec::new("v_i64", BranchKind::Vector(Kind::I64)),
        BranchSpec::new("v_u64", BranchKind::Vector(Kind::U64)),
        BranchSpec::new("v_f32", BranchKind::Vector(Kind::F32)),
        BranchSpec::new("v_f64", BranchKind::Vector(Kind::F64)),
        BranchSpec::new("s_std", BranchKind::StdString),
        BranchSpec::new("s_tstr", BranchKind::TString),
        BranchSpec::new("v_str", BranchKind::VectorString),
    ]
}

fn build_rich_batch(start: usize, count: usize) -> Vec<Column> {
    let idx: Vec<usize> = (start..start + count).collect();
    let s_bool: Vec<bool> = idx.iter().map(|&i| i % 2 == 0).collect();
    let s_i8: Vec<i8> = idx.iter().map(|&i| ((i % 200) as i32 - 100) as i8).collect();
    let s_u8: Vec<u8> = idx.iter().map(|&i| (i % 251) as u8).collect();
    let s_i16: Vec<i16> = idx.iter().map(|&i| (i as i16).wrapping_mul(-17)).collect();
    let s_u16: Vec<u16> = idx.iter().map(|&i| (i as u16).wrapping_mul(31)).collect();
    let s_i32: Vec<i32> = idx.iter().map(|&i| (i as i32) * 100 - 5000).collect();
    let s_u32: Vec<u32> = idx.iter().map(|&i| (i as u32) * 1000).collect();
    let s_i64: Vec<i64> = idx.iter().map(|&i| (i as i64) * -1_000_000_000).collect();
    let s_u64: Vec<u64> = idx.iter().map(|&i| (i as u64) * 1_000_000_000_000).collect();
    let s_f32: Vec<f32> = idx.iter().map(|&i| i as f32 * 0.25 - 10.0).collect();
    let s_f64: Vec<f64> = idx.iter().map(|&i| i as f64 * 1.125 + 0.5).collect();

    let mut fix_d = Vec::with_capacity(count * 3);
    let mut fix_b = Vec::with_capacity(count * 2);
    for &i in &idx {
        fix_d.push(i as f64);
        fix_d.push(i as f64 + 0.5);
        fix_d.push(i as f64 * 2.0);
        fix_b.push(i % 2 == 0);
        fix_b.push(i % 3 == 0);
    }

    let njet: Vec<i32> = idx.iter().map(|&i| (i % 5) as i32).collect();
    let jet_pt: Vec<Vec<f32>> = idx.iter().map(|&i| (0..(i % 5)).map(|j| 20.0 + i as f32 + j as f32 * 0.5).collect()).collect();
    let jet_id: Vec<Vec<i32>> = idx.iter().map(|&i| (0..(i % 5)).map(|j| (i * 10 + j) as i32).collect()).collect();

    let v_bool: Vec<Vec<bool>> = idx.iter().map(|&i| (0..(i % 4)).map(|j| (i + j) % 2 == 1).collect()).collect();
    let v_i8: Vec<Vec<i8>> = idx.iter().map(|&i| (0..(i % 4)).map(|j| (j as i8) - 2).collect()).collect();
    let v_u8: Vec<Vec<u8>> = idx.iter().map(|&i| (0..(i % 4)).map(|j| ((i + j) % 255) as u8).collect()).collect();
    let v_i16: Vec<Vec<i16>> = idx.iter().map(|&i| (0..(i % 4)).map(|j| -100 * (j as i16) + i as i16).collect()).collect();
    let v_u16: Vec<Vec<u16>> = idx.iter().map(|&i| (0..(i % 4)).map(|j| 500 + (i + j) as u16).collect()).collect();
    let v_i32: Vec<Vec<i32>> = idx.iter().map(|&i| (0..(i % 4)).map(|j| -1000 * (i as i32) + j as i32).collect()).collect();
    let v_u32: Vec<Vec<u32>> = idx.iter().map(|&i| (0..(i % 4)).map(|j| 10_000 * (i as u32) + j as u32).collect()).collect();
    let v_i64: Vec<Vec<i64>> = idx.iter().map(|&i| (0..(i % 4)).map(|j| -1_000_000_000 * (i as i64) + j as i64).collect()).collect();
    let v_u64: Vec<Vec<u64>> = idx.iter().map(|&i| (0..(i % 4)).map(|j| 1_000_000_000_000 * (i as u64) + j as u64).collect()).collect();
    let v_f32: Vec<Vec<f32>> = idx.iter().map(|&i| (0..(i % 4)).map(|j| 1.5 * i as f32 + 0.25 * j as f32).collect()).collect();
    let v_f64: Vec<Vec<f64>> = idx.iter().map(|&i| (0..(i % 4)).map(|j| 2.5 * i as f64 - 0.125 * j as f64).collect()).collect();

    let s_std: Vec<String> = idx
        .iter()
        .map(|&i| match i % 4 {
            0 => String::new(),
            1 => format!("ev_{i}"),
            2 => format!("utf8_μ_{i}"),
            _ => "x".repeat(260 + (i % 20)),
        })
        .collect();
    let s_tstr: Vec<String> = idx
        .iter()
        .map(|&i| if i % 5 == 0 { "T".repeat(300) } else { format!("tstr_{i}") })
        .collect();
    let v_str: Vec<Vec<String>> = idx
        .iter()
        .map(|&i| match i % 4 {
            0 => vec![],
            1 => vec![format!("solo_{i}")],
            2 => vec!["alpha".into(), format!("beta_{i}")],
            _ => vec!["L".repeat(270), String::new(), format!("z_{i}")],
        })
        .collect();

    vec![
        Column::Bool(s_bool),
        Column::I8(s_i8),
        Column::U8(s_u8),
        Column::I16(s_i16),
        Column::U16(s_u16),
        Column::I32(s_i32),
        Column::U32(s_u32),
        Column::I64(s_i64),
        Column::U64(s_u64),
        Column::F32(s_f32),
        Column::F64(s_f64),
        Column::fixed_f64(3, fix_d),
        Column::fixed_bool(2, fix_b),
        Column::I32(njet),
        Column::counted_f32("nJet", jet_pt),
        Column::counted_i32("nJet", jet_id),
        Column::vec_bool(v_bool),
        Column::vec_i8(v_i8),
        Column::vec_u8(v_u8),
        Column::vec_i16(v_i16),
        Column::vec_u16(v_u16),
        Column::vec_i32(v_i32),
        Column::vec_u32(v_u32),
        Column::vec_i64(v_i64),
        Column::vec_u64(v_u64),
        Column::vec_f32(v_f32),
        Column::vec_f64(v_f64),
        Column::StdString(s_std),
        Column::TString(s_tstr),
        Column::VectorString(v_str),
    ]
}

fn verify_rich_tree<S: hep_root::ByteSource>(file: &RootFile<S>, path: &str, total: usize, expect_scalar_multi_basket: bool) {
    let tree = file.tree_at(path).unwrap();
    assert_eq!(tree.entries as usize, total);
    assert_eq!(tree.branches.len(), 30);
    if expect_scalar_multi_basket {
        assert!(tree.branch("s_f64").unwrap().write_basket > 1, "expected multi-basket s_f64");
        assert!(tree.branch("v_f64").unwrap().write_basket > 1, "expected multi-basket v_f64");
        assert!(tree.branch("Jet_pt").unwrap().write_basket > 1, "expected multi-basket Jet_pt");
    }
    assert!(tree.branch("s_std").unwrap().write_basket > 1, "expected multi-basket s_std");
    assert!(tree.branch("v_str").unwrap().write_basket > 1, "expected multi-basket v_str");

    // Check scalar f64 across all rows
    let vals = file.read_range(tree.branch("s_f64").unwrap(), 0, total as i64).unwrap();
    assert_eq!(vals.counts, None);
    let got_f64: Vec<f64> = vals.bytes.chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().unwrap())).collect();
    let want_f64: Vec<f64> = (0..total).map(|i| i as f64 * 1.125 + 0.5).collect();
    assert_eq!(got_f64, want_f64);

    // Check fixed array fix_d[3]/D
    let fd = file.read_range(tree.branch("fix_d").unwrap(), 0, total as i64).unwrap();
    assert_eq!(fd.counts, Some(vec![3; total]));
    let got_fd: Vec<f64> = fd.bytes.chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().unwrap())).collect();
    assert_eq!(got_fd[0..6], [0.0, 0.5, 0.0, 1.0, 1.5, 2.0]);

    // Check counted jagged array Jet_pt[nJet]/F
    let jp = file.read_range(tree.branch("Jet_pt").unwrap(), 0, total as i64).unwrap();
    let want_counts: Vec<usize> = (0..total).map(|i| i % 5).collect();
    assert_eq!(jp.counts, Some(want_counts));
    let got_jp: Vec<f32> = jp.bytes.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
    let want_jp: Vec<f32> = (0..total).flat_map(|i| (0..(i % 5)).map(move |j| 20.0 + i as f32 + j as f32 * 0.5)).collect();
    assert_eq!(got_jp, want_jp);

    // Check all 11 std::vector<T> branches via read_range
    for bname in ["v_bool", "v_i8", "v_u8", "v_i16", "v_u16", "v_i32", "v_u32", "v_i64", "v_u64", "v_f32", "v_f64"] {
        let v = file.read_range(tree.branch(bname).unwrap(), 0, total as i64).unwrap();
        let expected_counts: Vec<usize> = (0..total).map(|i| i % 4).collect();
        assert_eq!(v.counts, Some(expected_counts), "{bname} counts");
    }
    let vf32 = file.read_range(tree.branch("v_f32").unwrap(), 0, total as i64).unwrap();
    let got_vf32: Vec<f32> = vf32.bytes.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
    let want_vf32: Vec<f32> = (0..total).flat_map(|i| (0..(i % 4)).map(move |j| 1.5 * i as f32 + 0.25 * j as f32)).collect();
    assert_eq!(got_vf32, want_vf32);

    // Check scalar std::string and TString via read_string
    let b_std = tree.branch("s_std").unwrap();
    let b_tstr = tree.branch("s_tstr").unwrap();
    for i in [0, 1, 2, 3, total / 2, total - 1] {
        let want_std = match i % 4 {
            0 => String::new(),
            1 => format!("ev_{i}"),
            2 => format!("utf8_μ_{i}"),
            _ => "x".repeat(260 + (i % 20)),
        };
        assert_eq!(file.read_string(b_std, i as i64).unwrap(), want_std, "s_std[{i}]");
        let want_tstr = if i % 5 == 0 { "T".repeat(300) } else { format!("tstr_{i}") };
        assert_eq!(file.read_string(b_tstr, i as i64).unwrap(), want_tstr, "s_tstr[{i}]");
    }
}

#[test]
fn multi_basket_streaming_rich_tree_and_new_objects() {
    let mut opts = fixed_opts();
    opts.basket_size = 512;
    let mut fw = FileWriter::new(Cursor::new(Vec::new()), "rich_v05.root", &opts).unwrap();
    fw.mkdir("deep/nested/empty").unwrap();
    fw.mkdir("objects/params").unwrap();

    // Streaming multi-basket rich tree (250 rows across 4 batches, including an empty batch)
    {
        let mut tw = fw.create_tree("trees", "rich", "all v0.5 branch types", build_rich_specs()).unwrap();
        tw.fill_batch(&build_rich_batch(0, 0)).unwrap();
        tw.fill_batch(&build_rich_batch(0, 70)).unwrap();
        tw.fill_batch(&build_rich_batch(70, 90)).unwrap();
        tw.fill_batch(&build_rich_batch(160, 90)).unwrap();
        tw.finish().unwrap();
    }

    // Empty rich tree (0 entries)
    {
        let tw = fw.create_tree("trees", "empty_rich", "empty rich", build_rich_specs()).unwrap();
        tw.finish().unwrap();
    }

    // Batch rich tree via add_tree
    let cols_batch: Vec<(String, Column)> = build_rich_specs()
        .into_iter()
        .zip(build_rich_batch(0, 60))
        .map(|(s, c)| (s.name, c))
        .collect();
    fw.add_tree("trees", &Tree::new("rich_batch", cols_batch)).unwrap();

    // Parameters (all 5 types)
    fw.add_parameter("objects/params", &Parameter::bool("p_bool", true)).unwrap();
    fw.add_parameter("objects/params", &Parameter::i32("p_int", -42)).unwrap();
    fw.add_parameter("objects/params", &Parameter::i64("p_i64", 1_234_567_890_123)).unwrap();
    fw.add_parameter("objects/params", &Parameter::f32("p_f32", 3.5)).unwrap();
    fw.add_parameter("objects/params", &Parameter::f64("p_f64", std::f64::consts::PI)).unwrap();

    // ObjStrings (short, empty, >255 bytes, custom unique_id)
    fw.add_obj_string("objects", "os_short", &ObjString::new("hello world")).unwrap();
    fw.add_obj_string("objects", "os_uid", &ObjString::with_unique_id("long ".repeat(80), 42)).unwrap();

    // TEfficiency (1D Bayesian with per-bin priors + 2D frequentist)
    let ax = Axis::Fixed { bins: 3, min: 0.0, max: 3.0 };
    let hp = Histogram::new(HistogramClass::TH1D, "hp", "passed", ax.clone()).with_values(&[2.0, 5.0, 8.0]);
    let ht = Histogram::new(HistogramClass::TH1D, "ht", "total", ax).with_values(&[10.0, 10.0, 10.0]);
    let mut eff = Efficiency::new("eff1d", "Bayesian 1D", hp, ht);
    eff.statistic = EfficiencyStatistic::BayesianUniform;
    eff.confidence_level = 0.95;
    eff.weight = 1.5;
    eff.is_bayesian = true;
    eff.posterior_mode = true;
    eff.shortest_interval = true;
    eff.uses_bin_prior = true;
    eff.beta_bin_parameters = vec![(1.0, 1.0), (2.0, 3.0), (0.5, 1.5), (1.0, 1.0), (1.0, 1.0)];
    fw.add_efficiency("objects", &eff).unwrap();

    // Histogram, Profile, Graph alongside
    fw.add_histogram("objects", &Histogram::new(HistogramClass::TH1F, "h1", "h1", Axis::Fixed { bins: 2, min: 0.0, max: 2.0 }).with_values(&[3.0, 7.0])).unwrap();
    fw.add_profile("objects", &Profile::new("prof", "prof", Axis::Fixed { bins: 2, min: 0.0, max: 2.0 })).unwrap();
    fw.add_graph("objects", &Graph::new("g", "g", vec![1.0, 2.0], vec![4.0, 9.0])).unwrap();

    let bytes = fw.finish().unwrap().into_inner();
    maybe_dump("rich_v05.root", &bytes);

    let rf = open_mem(bytes);
    verify_rich_tree(&rf, "trees/rich", 250, true);
    verify_rich_tree(&rf, "trees/rich_batch", 60, false);
    assert_eq!(rf.tree_at("trees/empty_rich").unwrap().entries, 0);
    assert!(rf.directory_keys_at("deep/nested/empty").unwrap().is_empty());

    let back_eff = rf.efficiency_at("objects/eff1d").unwrap();
    assert_eq!(back_eff.name, "eff1d");
    assert_eq!(back_eff.statistic, EfficiencyStatistic::BayesianUniform);
    assert_eq!(back_eff.confidence_level, 0.95);
    assert_eq!(back_eff.weight, 1.5);
    assert!(back_eff.is_bayesian && back_eff.posterior_mode && back_eff.shortest_interval && back_eff.uses_bin_prior);
    assert_eq!(back_eff.beta_bin_parameters, eff.beta_bin_parameters);
    assert_eq!(back_eff.passed.contents(), &[0.0, 2.0, 5.0, 8.0, 0.0]);
    assert_eq!(back_eff.total.contents(), &[0.0, 10.0, 10.0, 10.0, 0.0]);

    // Streamer-driven readback of TParameter<*> and TObjString via hep-root's generic engine
    for (p, cls) in [
        ("objects/params/p_bool", "TParameter<bool>"),
        ("objects/params/p_int", "TParameter<int>"),
        ("objects/params/p_i64", "TParameter<Long64_t>"),
        ("objects/params/p_f32", "TParameter<float>"),
        ("objects/params/p_f64", "TParameter<double>"),
        ("objects/os_short", "TObjString"),
        ("objects/os_uid", "TObjString"),
    ] {
        assert_eq!(rf.key_at(p).unwrap().class_name, cls);
        let streamed = rf.read_streamed_at(p).unwrap();
        assert_eq!(streamed.root().class.as_str(), cls);
    }
    let field = |path: &str, name: &str| {
        let s = rf.read_streamed_at(path).unwrap();
        s.root().members.iter().find(|(k, _)| k.as_str() == name).map(|(_, v)| v.clone())
    };
    assert_eq!(field("objects/params/p_bool", "fVal"), Some(Value::Bool(true)));
    assert_eq!(field("objects/params/p_int", "fVal"), Some(Value::Int(-42)));
    assert_eq!(field("objects/params/p_i64", "fVal"), Some(Value::Int(1_234_567_890_123)));
    assert_eq!(field("objects/params/p_f32", "fVal"), Some(Value::Float(3.5)));
    assert_eq!(field("objects/params/p_f64", "fVal"), Some(Value::Float(std::f64::consts::PI)));
    assert_eq!(field("objects/os_short", "fString"), Some(Value::Str("hello world".into())));
    assert_eq!(field("objects/os_uid", "fString"), Some(Value::Str("long ".repeat(80))));
}

#[test]
fn efficiency_roundtrips_all_six_from_objects_root() {
    let fixture = RootFile::open(LocalFile::open(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/vectors/objects.root")).unwrap()).unwrap();
    let paths = ["eff/e1", "eff/e1w", "eff/e2", "eff/e2w", "eff/e3", "deep/a/b/e"];
    let mut fw = FileWriter::new(Cursor::new(Vec::new()), "eff_copy.root", &fixed_opts()).unwrap();
    for path in paths {
        let orig = fixture.efficiency_at(path).unwrap();
        let w = Efficiency::from(&orig);
        let dir = path.rsplit_once('/').map_or("", |(d, _)| d);
        fw.add_efficiency(dir, &w).unwrap();
    }
    let bytes = fw.finish().unwrap().into_inner();
    maybe_dump("eff_copy.root", &bytes);
    let copy = open_mem(bytes);
    for path in paths {
        let orig = fixture.efficiency_at(path).unwrap();
        let back = copy.efficiency_at(path).unwrap();
        assert_eq!(format!("{back:?}"), format!("{orig:?}"), "{path}");
        let orig_iv = orig.intervals().unwrap();
        let back_iv = back.intervals().unwrap();
        assert_eq!(format!("{back_iv:?}"), format!("{orig_iv:?}"), "{path} intervals");
    }
}

#[test]
fn modern_codecs_lz4_zstd_zlib_roundtrip() {
    let codecs = [
        ("none", Compression::None, 0u32),
        ("zlib1", Compression::Zlib(1), 101),
        ("lz4_4", Compression::Lz4(4), 404),
        ("zstd_1", Compression::Zstd(1), 501),
        ("zstd_5", Compression::Zstd(5), 505),
    ];
    let mut uncompressed_size = 0usize;
    for (label, codec, setting) in codecs {
        let mut opts = fixed_opts();
        opts.compression = codec;
        opts.basket_size = 2048;
        let mut fw = FileWriter::new(Cursor::new(Vec::new()), &format!("codec_{label}.root"), &opts).unwrap();
        let h = Histogram::new(HistogramClass::TH1D, "h", "compressible", Axis::Fixed { bins: 500, min: 0.0, max: 500.0 })
            .with_values(&(0..500).map(|i| (i % 7) as f64).collect::<Vec<_>>());
        fw.add_histogram("", &h).unwrap();
        let hp = Histogram::new(HistogramClass::TH1D, "p", "p", Axis::Fixed { bins: 100, min: 0.0, max: 100.0 }).with_values(&vec![5.0; 100]);
        let ht = Histogram::new(HistogramClass::TH1D, "t", "t", Axis::Fixed { bins: 100, min: 0.0, max: 100.0 }).with_values(&vec![10.0; 100]);
        fw.add_efficiency("", &Efficiency::new("eff", "eff", hp, ht)).unwrap();
        fw.add_parameter("", &Parameter::f64("param", 42.5)).unwrap();
        fw.add_obj_string("", "note", &ObjString::new("abc ".repeat(200))).unwrap();
        {
            let mut tw = fw.create_tree("data", "rich", "codec test", build_rich_specs()).unwrap();
            tw.fill_batch(&build_rich_batch(0, 400)).unwrap();
            tw.finish().unwrap();
        }
        let bytes = fw.finish().unwrap().into_inner();
        maybe_dump(&format!("codec_{label}.root"), &bytes);

        if label == "none" {
            uncompressed_size = bytes.len();
        } else {
            assert!(bytes.len() < uncompressed_size / 2, "{label}: {} not shrunk vs {uncompressed_size}", bytes.len());
        }
        let rf = open_mem(bytes);
        assert_eq!(rf.header().compress, setting, "{label}");
        assert_eq!(rf.histogram_at("h").unwrap().values()[..10], [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 0.0, 1.0, 2.0]);
        assert_eq!(rf.efficiency_at("eff").unwrap().passed.contents()[1], 5.0);
        verify_rich_tree(&rf, "data/rich", 400, true);
    }
}

#[test]
fn large_64bit_file_low_threshold_and_directory_streaming() {
    // Crossing threshold mid-file: first object is v4 (< threshold), later objects/subdirs/StreamerInfo/TFree are 64-bit!
    let mut opts = fixed_opts();
    opts.large_file_threshold = 400;
    opts.basket_size = 256;
    let mut fw = FileWriter::new(Cursor::new(Vec::new()), "big64_low.root", &opts).unwrap();
    fw.add_histogram("", &Histogram::new(HistogramClass::TH1D, "before", "before threshold", Axis::Fixed { bins: 2, min: 0.0, max: 2.0 }).with_values(&[1.0, 2.0])).unwrap();
    fw.add_histogram("sub/nested", &Histogram::new(HistogramClass::TH1D, "after", "after threshold", Axis::Fixed { bins: 3, min: 0.0, max: 3.0 }).with_values(&[10.0, 20.0, 30.0])).unwrap();
    fw.add_parameter("sub", &Parameter::i64("big_p", 987_654_321)).unwrap();
    {
        let mut tw = fw.create_tree("sub", "t", "64-bit tree", build_rich_specs()).unwrap();
        tw.fill_batch(&build_rich_batch(0, 80)).unwrap();
        tw.finish().unwrap();
    }
    let bytes = fw.finish().unwrap().into_inner();
    maybe_dump("big64_low.root", &bytes);

    let rf = open_mem(bytes);
    assert!(rf.header().large(), "expected 64-bit header (version >= 1_000_000)");
    assert_eq!(rf.header().units, 8);
    assert_eq!(rf.header().version, 1_063_804);
    assert_eq!(rf.directory().version, 1005);
    assert!(rf.key_at("before").unwrap().version == 4, "first object before threshold should be v4");
    assert!(rf.key_at("sub/nested/after").unwrap().version == 1004, "later object should be v1004");
    assert_eq!(rf.histogram_at("before").unwrap().values(), [1.0, 2.0]);
    assert_eq!(rf.histogram_at("sub/nested/after").unwrap().values(), [10.0, 20.0, 30.0]);
    verify_rich_tree(&rf, "sub/t", 80, true);
    assert!(rf.streamer_infos().unwrap().iter().any(|si| si.class == "TBranchElement"));
}

#[test]
fn large_64bit_sparse_file_past_2gib() {
    // Build a genuine >2.2 GiB sparse ROOT file on disk (uses <200 KiB of disk blocks!) using default 2 GiB threshold:
    // 1. Write a valid small file with objects before 2 GiB.
    // 2. Extend the file sparsely past 2.2 GiB with valid contiguous negative-Nbytes GAPs and matching TFree segments.
    // 3. Open with FileUpdater::open(&path, &Options::default()), append objects & trees past 2.2 GiB, and finish!
    let path = temp_path("sparse2g");
    let _ = std::fs::remove_file(&path);
    {
        let mut fw = FileWriter::create(&path, &fixed_opts()).unwrap();
        fw.add_histogram("", &Histogram::new(HistogramClass::TH1D, "before_2g", "before 2 GiB", Axis::Fixed { bins: 2, min: 0.0, max: 2.0 }).with_values(&[11.0, 22.0])).unwrap();
        fw.finish().unwrap();
    }
    // Insert 3 valid 750_000_000-byte GAPs starting at old_seek_free so fEND reaches ~2.25 GiB (> i32::MAX!).
    {
        let rf = RootFile::open(LocalFile::open(&path).unwrap()).unwrap();
        let hdr = rf.header().clone();
        let dir = rf.directory().clone();
        drop(rf);

        let mut f = std::fs::OpenOptions::new().read(true).write(true).open(&path).unwrap();
        let gap_start = hdr.seek_free;
        let gap_size: u64 = 750_000_000;
        let mut cursor = gap_start;
        let mut gap_segs = Vec::new();
        for _ in 0..3 {
            f.seek(SeekFrom::Start(cursor)).unwrap();
            f.write_all(&(-(gap_size as i32)).to_be_bytes()).unwrap();
            gap_segs.push((cursor, cursor + gap_size - 1));
            cursor += gap_size;
        }
        // Write valid 64-bit TFree key at `cursor` (> 2.25 GiB)
        let fname = path.file_name().unwrap().to_str().unwrap();
        let free_kl = 34 + (1 + 5) + (1 + fname.len()) + 1;
        let mut free_body = Vec::new();
        let new_end = cursor + free_kl as u64 + ((gap_segs.len() + 1) * 18) as u64;
        for &(a, b) in &gap_segs {
            free_body.extend_from_slice(&1001i16.to_be_bytes());
            free_body.extend_from_slice(&(a as i64).to_be_bytes());
            free_body.extend_from_slice(&(b as i64).to_be_bytes());
        }
        free_body.extend_from_slice(&1001i16.to_be_bytes());
        free_body.extend_from_slice(&(new_end as i64).to_be_bytes());
        free_body.extend_from_slice(&((new_end + 2_000_000_000) as i64).to_be_bytes());
        let nbytes_free = free_kl + free_body.len();
        let mut fk = Vec::new();
        fk.extend_from_slice(&(nbytes_free as i32).to_be_bytes());
        fk.extend_from_slice(&1004i16.to_be_bytes());
        fk.extend_from_slice(&(free_body.len() as i32).to_be_bytes());
        fk.extend_from_slice(&0u32.to_be_bytes());
        fk.extend_from_slice(&(free_kl as i16).to_be_bytes());
        fk.extend_from_slice(&1i16.to_be_bytes());
        fk.extend_from_slice(&(cursor as i64).to_be_bytes());
        fk.extend_from_slice(&100i64.to_be_bytes());
        fk.push(5);
        fk.extend_from_slice(b"TFile");
        fk.push(fname.len() as u8);
        fk.extend_from_slice(fname.as_bytes());
        fk.push(0);
        f.seek(SeekFrom::Start(cursor)).unwrap();
        f.write_all(&fk).unwrap();
        f.write_all(&free_body).unwrap();

        // Update 100-byte header to 64-bit pointing to new_end and new seek_free
        let mut h = [0u8; 100];
        let mut p = 0;
        let put = |buf: &mut [u8], pos: &mut usize, b: &[u8]| {
            buf[*pos..*pos + b.len()].copy_from_slice(b);
            *pos += b.len();
        };
        put(&mut h, &mut p, b"root");
        put(&mut h, &mut p, &1_063_804i32.to_be_bytes());
        put(&mut h, &mut p, &(hdr.begin as i32).to_be_bytes());
        put(&mut h, &mut p, &(new_end as i64).to_be_bytes());
        put(&mut h, &mut p, &(cursor as i64).to_be_bytes());
        put(&mut h, &mut p, &(nbytes_free as i32).to_be_bytes());
        put(&mut h, &mut p, &((gap_segs.len() + 1) as i32).to_be_bytes());
        put(&mut h, &mut p, &(hdr.nbytes_name as i32).to_be_bytes());
        put(&mut h, &mut p, &[8u8]);
        put(&mut h, &mut p, &(hdr.compress as i32).to_be_bytes());
        put(&mut h, &mut p, &(hdr.seek_info as i64).to_be_bytes());
        put(&mut h, &mut p, &(hdr.nbytes_info as i32).to_be_bytes());
        put(&mut h, &mut p, &1u16.to_be_bytes());
        put(&mut h, &mut p, &hdr.uuid);
        f.seek(SeekFrom::Start(0)).unwrap();
        f.write_all(&h).unwrap();
        let _ = dir;
        f.flush().unwrap();
    }

    // Now open with FileUpdater using default 2 GiB threshold and write objects past 2.25 GiB!
    {
        let mut opts = fixed_opts();
        opts.basket_size = 256;
        let mut up = FileUpdater::open(&path, &opts).unwrap();
        up.add_histogram("", &Histogram::new(HistogramClass::TH1D, "after_2g", "after 2.25 GiB", Axis::Fixed { bins: 2, min: 0.0, max: 2.0 }).with_values(&[33.0, 44.0])).unwrap();
        up.add_histogram("sub64", &Histogram::new(HistogramClass::TH1F, "in_sub64", "sub64 hist", Axis::Fixed { bins: 2, min: 0.0, max: 2.0 }).with_values(&[5.0, 6.0])).unwrap();
        up.add_parameter("sub64", &Parameter::i64("p64", 42_000_000_000)).unwrap();
        {
            let mut tw = up.create_tree("sub64", "tree64", "past 2 GiB", build_rich_specs()).unwrap();
            tw.fill_batch(&build_rich_batch(0, 40)).unwrap();
            tw.finish().unwrap();
        }
        up.finish().unwrap();
    }

    let rf = RootFile::open(LocalFile::open(&path).unwrap()).unwrap();
    assert!(rf.header().large());
    assert!(rf.header().end > 2_250_000_000, "fEND = {}", rf.header().end);
    assert!(rf.key_at("before_2g").unwrap().seek_key < 100_000);
    assert!(rf.key_at("after_2g").unwrap().seek_key > 2_250_000_000);
    assert!(rf.key_at("sub64/in_sub64").unwrap().seek_key > 2_250_000_000);
    assert_eq!(rf.histogram_at("before_2g").unwrap().values(), [11.0, 22.0]);
    assert_eq!(rf.histogram_at("after_2g").unwrap().values(), [33.0, 44.0]);
    assert_eq!(rf.histogram_at("sub64/in_sub64").unwrap().values(), [5.0, 6.0]);
    verify_rich_tree(&rf, "sub64/tree64", 40, true);

    if let Ok(dir) = std::env::var("HEP_ROOT_V05_DUMP_DIR") {
        std::fs::create_dir_all(&dir).unwrap();
        let dst = Path::new(&dir).join("sparse_over_2gib.root");
        let _ = std::fs::remove_file(&dst);
        std::fs::rename(&path, &dst).unwrap();
    } else {
        std::fs::remove_file(&path).unwrap();
    }
}

#[test]
fn safe_update_mode_on_root_fixtures_and_hep_root_files() {
    // 1. Update copy of real ROOT 6.38 write_reference.root (uncompressed)
    let orig_ref = std::fs::read(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/vectors/write_reference.root")).unwrap();
    let orig_rf = open_mem(orig_ref.clone());
    let orig_th1f_key = orig_rf.key_at("th1f").unwrap();
    let orig_th1f_raw = orig_ref[orig_th1f_key.seek_key as usize..orig_th1f_key.seek_key as usize + orig_th1f_key.nbytes as usize].to_vec();
    let orig_total_key = orig_rf.key_at("shapes_fit_b/A/total").unwrap();
    let orig_total_raw = orig_ref[orig_total_key.seek_key as usize..orig_total_key.seek_key as usize + orig_total_key.nbytes as usize].to_vec();

    // No-op update leaves every single byte untouched!
    {
        let up = FileUpdater::new(Cursor::new(orig_ref.clone()), &fixed_opts()).unwrap();
        let after_noop = up.finish().unwrap().into_inner();
        assert_eq!(after_noop, orig_ref, "no-op FileUpdater must not mutate any byte");
    }

    // Real update: cycle bump on "th1f", new object in existing subdir "shapes_fit_b/A", new nested dir,
    // new Efficiency + Parameter + ObjString + rich Tree!
    let updated_ref = {
        let mut opts = fixed_opts();
        opts.basket_size = 256;
        let mut up = FileUpdater::new(Cursor::new(orig_ref.clone()), &opts).unwrap();
        // Same name as existing "th1f" -> cycle 2!
        up.add_histogram("", &Histogram::new(HistogramClass::TH1F, "th1f", "cycle 2", Axis::Fixed { bins: 2, min: 0.0, max: 2.0 }).with_values(&[99.0, 88.0])).unwrap();
        // Existing nested directory
        up.add_histogram("shapes_fit_b/A", &Histogram::new(HistogramClass::TH1D, "added_in_A", "added", Axis::Fixed { bins: 2, min: 0.0, max: 2.0 }).with_values(&[7.0, 8.0])).unwrap();
        // Brand-new nested directory + new classes (triggers StreamerInfo merge!)
        up.mkdir("v05/sub").unwrap();
        let hp = Histogram::new(HistogramClass::TH1D, "p", "p", Axis::Fixed { bins: 2, min: 0.0, max: 2.0 }).with_values(&[1.0, 3.0]);
        let ht = Histogram::new(HistogramClass::TH1D, "t", "t", Axis::Fixed { bins: 2, min: 0.0, max: 2.0 }).with_values(&[4.0, 5.0]);
        up.add_efficiency("v05/sub", &Efficiency::new("eff", "added eff", hp, ht)).unwrap();
        up.add_parameter("v05/sub", &Parameter::f64("scale", 2.5)).unwrap();
        up.add_obj_string("v05/sub", "tag", &ObjString::new("updated-v05")).unwrap();
        {
            let mut tw = up.create_tree("v05", "rich", "added tree", build_rich_specs()).unwrap();
            tw.fill_batch(&build_rich_batch(0, 50)).unwrap();
            tw.finish().unwrap();
        }
        up.finish().unwrap().into_inner()
    };

    // Verify existing untouched object bytes are 100% immutable!
    assert_eq!(
        &updated_ref[orig_th1f_key.seek_key as usize..orig_th1f_key.seek_key as usize + orig_th1f_key.nbytes as usize],
        orig_th1f_raw.as_slice(),
        "existing th1f cycle 1 record must not be modified"
    );
    assert_eq!(
        &updated_ref[orig_total_key.seek_key as usize..orig_total_key.seek_key as usize + orig_total_key.nbytes as usize],
        orig_total_raw.as_slice(),
        "existing shapes_fit_b/A/total record must not be modified"
    );

    // Second consecutive update session on the already-updated file -> th1f cycle 3!
    let updated_ref2 = {
        let mut up = FileUpdater::new(Cursor::new(updated_ref), &fixed_opts()).unwrap();
        up.add_histogram("", &Histogram::new(HistogramClass::TH1F, "th1f", "cycle 3", Axis::Fixed { bins: 2, min: 0.0, max: 2.0 }).with_values(&[123.0, 456.0])).unwrap();
        up.finish().unwrap().into_inner()
    };
    maybe_dump("updated_write_reference.root", &updated_ref2);

    let rf = open_mem(updated_ref2);
    let cycles: Vec<u16> = rf.keys().iter().filter(|k| k.name == "th1f").map(|k| k.cycle).collect();
    assert_eq!(cycles, [1, 2, 3]);
    assert_eq!(rf.histogram_at("th1f").unwrap().values(), [123.0, 456.0]);
    assert_eq!(rf.histogram_at("shapes_fit_b/A/total").unwrap().values(), [1.0, 2.5]);
    assert_eq!(rf.histogram_at("shapes_fit_b/A/added_in_A").unwrap().values(), [7.0, 8.0]);
    assert_eq!(rf.efficiency_at("v05/sub/eff").unwrap().passed.contents(), &[0.0, 1.0, 3.0, 0.0]);
    verify_rich_tree(&rf, "v05/rich", 50, true);
    let si = rf.streamer_infos().unwrap();
    assert!(si.iter().any(|s| s.class == "TEfficiency" && s.version == 2));
    assert!(si.iter().any(|s| s.class == "TParameter<double>" && s.version == 2));
    assert!(si.iter().any(|s| s.class == "TBranchElement" && s.version == 10));
    assert!(si.iter().any(|s| s.class == "TH3L"));

    // 2. Update copy of real ROOT 6.38 objects.root (zlib-compressed StreamerInfo & objects)
    let orig_obj = std::fs::read(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/vectors/objects.root")).unwrap();
    let updated_obj = {
        let mut opts = fixed_opts();
        opts.compression = Compression::Zstd(3);
        let mut up = FileUpdater::new(Cursor::new(orig_obj), &opts).unwrap();
        up.add_parameter("eff", &Parameter::i32("updated_flag", 7)).unwrap();
        up.add_histogram("h1", &Histogram::new(HistogramClass::TH1D, "extra", "extra", Axis::Fixed { bins: 2, min: 0.0, max: 2.0 }).with_values(&[5.0, 6.0])).unwrap();
        up.finish().unwrap().into_inner()
    };
    maybe_dump("updated_objects.root", &updated_obj);
    let rf_obj = open_mem(updated_obj);
    assert_eq!(rf_obj.histogram_at("h1/extra").unwrap().values(), [5.0, 6.0]);
    assert_eq!(rf_obj.efficiency_at("eff/e1").unwrap().name, "e1");
    assert_eq!(rf_obj.key_at("eff/updated_flag").unwrap().class_name, "TParameter<int>");

    // 3. Update copy of codecs-zstd.root (which already has existing GAPs and Zstd compression)
    let orig_zstd = std::fs::read(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/vectors/codecs-zstd.root")).unwrap();
    let updated_zstd = {
        let mut opts = fixed_opts();
        opts.compression = Compression::Lz4(4);
        let mut up = FileUpdater::new(Cursor::new(orig_zstd), &opts).unwrap();
        up.add_histogram("", &Histogram::new(HistogramClass::TH1D, "added_lz4", "added", Axis::Fixed { bins: 4, min: 0.0, max: 4.0 }).with_values(&[1.0, 2.0, 3.0, 4.0])).unwrap();
        up.finish().unwrap().into_inner()
    };
    maybe_dump("updated_codecs_zstd.root", &updated_zstd);
    let rf_zstd = open_mem(updated_zstd);
    assert_eq!(rf_zstd.histogram_at("added_lz4").unwrap().values(), [1.0, 2.0, 3.0, 4.0]);

    // 4. Update upgrading a small 32-bit file to 64-bit via low large_file_threshold!
    let mut small = Directory::new();
    small.add_histogram(Histogram::new(HistogramClass::TH1D, "h0", "h0", Axis::Fixed { bins: 2, min: 0.0, max: 2.0 }).with_values(&[1.0, 2.0])).unwrap();
    let small_bytes = small.to_bytes("upgrade.root", &fixed_opts()).unwrap();
    assert!(!open_mem(small_bytes.clone()).header().large());
    let upgraded = {
        let mut opts = fixed_opts();
        opts.large_file_threshold = 1000;
        let mut up = FileUpdater::new(Cursor::new(small_bytes), &opts).unwrap();
        up.add_histogram("dir64", &Histogram::new(HistogramClass::TH1D, "h1", "h1", Axis::Fixed { bins: 2, min: 0.0, max: 2.0 }).with_values(&[3.0, 4.0])).unwrap();
        up.finish().unwrap().into_inner()
    };
    maybe_dump("updated_upgraded64.root", &upgraded);
    let rf_up = open_mem(upgraded);
    assert!(rf_up.header().large());
    assert_eq!(rf_up.histogram_at("h0").unwrap().values(), [1.0, 2.0]);
    assert_eq!(rf_up.histogram_at("dir64/h1").unwrap().values(), [3.0, 4.0]);
}

#[test]
fn validation_and_corruption_refusal() {
    // Corrupted / truncated files are refused by FileUpdater before mutating anything.
    assert!(matches!(FileUpdater::new(Cursor::new(b"not a root file".to_vec()), &fixed_opts()), Err(WriteError::Invalid(_))));
    let valid = {
        let mut d = Directory::new();
        d.add_histogram(Histogram::new(HistogramClass::TH1D, "h", "h", Axis::Fixed { bins: 2, min: 0.0, max: 2.0 })).unwrap();
        d.to_bytes("v.root", &fixed_opts()).unwrap()
    };
    let mut truncated = valid.clone();
    truncated.truncate(valid.len() - 10);
    let snapshot = truncated.clone();
    let mut cur = Cursor::new(truncated);
    assert!(matches!(FileUpdater::new(&mut cur, &fixed_opts()), Err(WriteError::Invalid(_))));
    assert_eq!(cur.into_inner(), snapshot, "refused file must not be mutated");

    // Cannot overwrite an existing TDirectory with a histogram in FileUpdater
    {
        let mut d = Directory::new();
        d.add_directory("sub", Directory::new()).unwrap();
        let bytes = d.to_bytes("d.root", &fixed_opts()).unwrap();
        let mut up = FileUpdater::new(Cursor::new(bytes), &fixed_opts()).unwrap();
        let err = up.add_histogram("", &Histogram::new(HistogramClass::TH1D, "sub", "", Axis::Fixed { bins: 1, min: 0.0, max: 1.0 })).unwrap_err();
        assert!(matches!(err, WriteError::Invalid(_)));
    }

    // Invalid tree specs & batches
    let mut fw = FileWriter::new(Cursor::new(Vec::new()), "err.root", &fixed_opts()).unwrap();
    // Counter missing
    assert!(matches!(
        fw.create_tree("", "t1", "", vec![BranchSpec::new("pt", BranchKind::CountedArray { kind: Kind::F32, counter: "n".into() })]),
        Err(WriteError::Invalid(_))
    ));
    // Counter appears AFTER counted branch
    assert!(matches!(
        fw.create_tree(
            "",
            "t2",
            "",
            vec![
                BranchSpec::new("pt", BranchKind::CountedArray { kind: Kind::F32, counter: "n".into() }),
                BranchSpec::new("n", BranchKind::Scalar(Kind::I32)),
            ]
        ),
        Err(WriteError::Invalid(_))
    ));
    // Counter is F64 instead of I32
    assert!(matches!(
        fw.create_tree(
            "",
            "t3",
            "",
            vec![
                BranchSpec::new("n", BranchKind::Scalar(Kind::F64)),
                BranchSpec::new("pt", BranchKind::CountedArray { kind: Kind::F32, counter: "n".into() }),
            ]
        ),
        Err(WriteError::Invalid(_))
    ));
    // Mismatched counts between counter and Counted column
    {
        let mut tw = fw
            .create_tree(
                "",
                "t4",
                "",
                vec![
                    BranchSpec::new("n", BranchKind::Scalar(Kind::I32)),
                    BranchSpec::new("pt", BranchKind::CountedArray { kind: Kind::F32, counter: "n".into() }),
                ],
            )
            .unwrap();
        assert!(matches!(
            tw.fill_batch(&[Column::I32(vec![1, 2]), Column::counted_f32("n", vec![vec![1.0], vec![2.0]])]),
            Err(WriteError::Invalid(_))
        ));
        assert!(matches!(
            tw.fill_batch(&[Column::I32(vec![-1]), Column::counted_f32("n", vec![vec![]])]),
            Err(WriteError::Invalid(_))
        ));
    }
    // FixedArray len 0
    assert!(matches!(
        fw.create_tree("", "t5", "", vec![BranchSpec::new("a", BranchKind::FixedArray { kind: Kind::F64, len: 0 })]),
        Err(WriteError::Invalid(_))
    ));

    // Invalid Efficiency (different binning / bad confidence level)
    let h1 = Histogram::new(HistogramClass::TH1D, "p", "", Axis::Fixed { bins: 2, min: 0.0, max: 2.0 });
    let h2 = Histogram::new(HistogramClass::TH1D, "t", "", Axis::Fixed { bins: 3, min: 0.0, max: 3.0 });
    assert!(matches!(fw.add_efficiency("", &Efficiency::new("e_bad_bin", "", h1.clone(), h2)), Err(WriteError::Invalid(_))));
    let mut e_bad_cl = Efficiency::new("e_bad_cl", "", h1.clone(), h1);
    e_bad_cl.confidence_level = 1.0;
    assert!(matches!(fw.add_efficiency("", &e_bad_cl), Err(WriteError::Invalid(_))));

    // Invalid Parameter / ObjString names
    assert!(matches!(fw.add_parameter("", &Parameter::i32("a/b", 1)), Err(WriteError::Invalid(_))));
    assert!(matches!(fw.add_obj_string("", "", &ObjString::new("x")), Err(WriteError::Invalid(_))));
}

#[test]
fn directory_supports_new_objects_custom_basket_size_and_64bit_upgrade() {
    let mut top = Directory::new();
    let ax = Axis::Fixed { bins: 2, min: 0.0, max: 2.0 };
    let hp = Histogram::new(HistogramClass::TH1D, "p", "p", ax.clone()).with_values(&[1.0, 2.0]);
    let ht = Histogram::new(HistogramClass::TH1D, "t", "t", ax).with_values(&[4.0, 5.0]);
    top.add_efficiency(Efficiency::new("eff", "dir eff", hp, ht)).unwrap();
    top.add_parameter(Parameter::bool("flag", false)).unwrap();
    top.add_obj_string("label", ObjString::with_unique_id("via directory", 9)).unwrap();
    top.add_tree(Tree::new("multi", vec![("x".into(), Column::F64((0..300).map(|i| i as f64).collect()))])).unwrap();

    let mut opts = fixed_opts();
    opts.basket_size = 512;
    opts.large_file_threshold = 600;
    opts.compression = Compression::Zstd(2);
    let bytes = top.to_bytes("dir_v05.root", &opts).unwrap();
    let rf = open_mem(bytes);
    assert!(rf.header().large());
    assert_eq!(rf.header().compress, 502);
    assert_eq!(rf.efficiency_at("eff").unwrap().passed.contents(), &[0.0, 1.0, 2.0, 0.0]);
    assert_eq!(rf.key_at("flag").unwrap().class_name, "TParameter<bool>");
    assert_eq!(rf.key_at("label").unwrap().class_name, "TObjString");
    let tree = rf.tree("multi").unwrap();
    assert!(tree.branches[0].write_basket > 1, "explicit basket_size splits Directory tree");
    let x = rf.read_range(&tree.branches[0], 0, 300).unwrap();
    let got: Vec<f64> = x.bytes.chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().unwrap())).collect();
    assert_eq!(got, (0..300).map(|i| i as f64).collect::<Vec<_>>());
}

