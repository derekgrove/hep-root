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
        ("lz4_4", Compression::Lz4(4), 401),
        ("zstd_1", Compression::Zstd(1), 501),
        ("zstd_5", Compression::Zstd(5), 501),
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
    // Insert 3 valid 750_000_000-byte sparse RBlob records starting at old_seek_free so fEND reaches ~2.25 GiB
    // (> i32::MAX!) with NO pre-existing TFree gaps before 2.25 GiB.
    {
        let rf = RootFile::open(LocalFile::open(&path).unwrap()).unwrap();
        let hdr = rf.header().clone();
        let dir = rf.directory().clone();
        drop(rf);

        let mut f = std::fs::OpenOptions::new().read(true).write(true).open(&path).unwrap();
        let blob_payload: u64 = 750_000_000;
        let blob_kl: u64 = 42;
        let blob_nbytes: u64 = blob_kl + blob_payload;
        let mut cursor = hdr.seek_free;
        for _ in 0..3 {
            let mut bk = Vec::with_capacity(blob_kl as usize);
            bk.extend_from_slice(&(blob_nbytes as i32).to_be_bytes());
            bk.extend_from_slice(&1004i16.to_be_bytes());
            bk.extend_from_slice(&(blob_payload as i32).to_be_bytes());
            bk.extend_from_slice(&0u32.to_be_bytes());
            bk.extend_from_slice(&(blob_kl as i16).to_be_bytes());
            bk.extend_from_slice(&1i16.to_be_bytes());
            bk.extend_from_slice(&(cursor as i64).to_be_bytes());
            bk.extend_from_slice(&100i64.to_be_bytes());
            bk.push(5);
            bk.extend_from_slice(b"RBlob");
            bk.push(0);
            bk.push(0);
            debug_assert_eq!(bk.len(), blob_kl as usize);
            f.seek(SeekFrom::Start(cursor)).unwrap();
            f.write_all(&bk).unwrap();
            cursor += blob_nbytes;
        }
        // Write valid 64-bit TFree key at `cursor` (> 2.25 GiB) with only the trailing segment.
        let fname = path.file_name().unwrap().to_str().unwrap();
        let free_kl = 34 + (1 + 5) + (1 + fname.len()) + 1;
        let mut free_body = Vec::new();
        let new_end = cursor + free_kl as u64 + 18;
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
        put(&mut h, &mut p, &1i32.to_be_bytes());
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
    assert_eq!(cycles, [3, 2, 1]);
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
    assert_eq!(rf.header().compress, 501);
    assert_eq!(rf.efficiency_at("eff").unwrap().passed.contents(), &[0.0, 1.0, 2.0, 0.0]);
    assert_eq!(rf.key_at("flag").unwrap().class_name, "TParameter<bool>");
    assert_eq!(rf.key_at("label").unwrap().class_name, "TObjString");
    let tree = rf.tree("multi").unwrap();
    assert!(tree.branches[0].write_basket > 1, "explicit basket_size splits Directory tree");
    let x = rf.read_range(&tree.branches[0], 0, 300).unwrap();
    let got: Vec<f64> = x.bytes.chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().unwrap())).collect();
    assert_eq!(got, (0..300).map(|i| i as f64).collect::<Vec<_>>());
}

#[test]
fn c1_file_writer_create_validates_upfront_without_truncating_existing() {
    let dir = std::env::temp_dir().join(format!("hep-root-c1-fw-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("keep_me.root");
    std::fs::write(&path, b"do-not-truncate-me").unwrap();

    let mut bad_time = fixed_opts();
    bad_time.time = Some(0);
    let mut bad_zstd = fixed_opts();
    bad_zstd.compression = Compression::Zstd(23);
    let mut bad_lz4 = fixed_opts();
    bad_lz4.compression = Compression::Lz4(0);
    let mut bad_thresh = fixed_opts();
    bad_thresh.large_file_threshold = hep_root::write::MAX_FILE_SIZE + 1;

    for bad in [bad_time, bad_zstd, bad_lz4, bad_thresh] {
        let err = FileWriter::create(&path, &bad).err().expect("expected upfront validation error");
        assert!(matches!(err, WriteError::Invalid(_)));
        assert_eq!(std::fs::read(&path).unwrap(), b"do-not-truncate-me");
    }

    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn c5_parameter_preserves_custom_fbits_and_defaults_to_is_const() {
    let custom_bits: u32 = (1 << 20) | (1 << 14);
    let mut fw = FileWriter::new(Cursor::new(Vec::new()), "param_bits.root", &fixed_opts()).unwrap();
    fw.add_parameter("", &Parameter::i32("default_p", 11)).unwrap();
    fw.add_parameter("", &Parameter::f64("custom_p", 2.5).with_bits(custom_bits)).unwrap();
    let bytes = fw.finish().unwrap().into_inner();
    let rf = open_mem(bytes);

    let read_bits = |name: &str| -> u32 {
        let key = rf.key(name).unwrap();
        let (obj, _) = rf.read_object(key).unwrap();
        // TParameter<T> v2: bytecount(4) + ver(2) + TObject(ver:2, fUniqueID:4, fBits:4)
        u32::from_be_bytes(obj[12..16].try_into().unwrap())
    };
    assert_eq!(read_bits("default_p"), 1 << 21);
    assert_eq!(read_bits("custom_p"), custom_bits);
    assert_eq!(rf.parameter_at("default_p").unwrap().value.as_i64(), Some(11));
    assert_eq!(rf.parameter_at("custom_p").unwrap().value.as_f64(), Some(2.5));
}

#[test]
fn c8_file_updater_refuses_unclosed_and_corrupt_files_without_mutation() {
    let mut dir = Directory::new();
    dir.add_histogram(
        Histogram::new(HistogramClass::TH1D, "h", "h", Axis::Fixed { bins: 2, min: 0.0, max: 2.0 }).with_values(&[1.0, 2.0]),
    )
    .unwrap();
    let valid = dir.to_bytes("closed.root", &fixed_opts()).unwrap();
    let rf = open_mem(valid.clone());
    let top_dir_off = (rf.header().begin + rf.header().nbytes_name as u64) as usize;
    drop(rf);

    let check_refused = |label: &str, bytes: Vec<u8>| {
        let snapshot = bytes.clone();
        let mut cur = Cursor::new(bytes);
        let err = FileUpdater::new(&mut cur, &fixed_opts()).err().unwrap_or_else(|| panic!("{label}: expected Err"));
        assert!(matches!(err, WriteError::Invalid(_)), "{label}: unexpected error {err:?}");
        assert_eq!(cur.into_inner(), snapshot, "{label}: refused file must not be mutated");
    };

    // 1. Trailing bytes past fEND (file_len != fEND, e.g., unclosed/crashed append)
    let mut trailing = valid.clone();
    trailing.extend_from_slice(&[0u8; 32]);
    check_refused("trailing bytes", trailing);

    // 2. fSeekFree == 0 (ROOT's unclosed-file sentinel; small header offset 16..20)
    let mut zero_seek_free = valid.clone();
    zero_seek_free[16..20].copy_from_slice(&0i32.to_be_bytes());
    check_refused("zero fSeekFree", zero_seek_free);

    // 3. fNbytesFree == 0 (small header offset 20..24)
    let mut zero_nbytes_free = valid.clone();
    zero_nbytes_free[20..24].copy_from_slice(&0i32.to_be_bytes());
    check_refused("zero fNbytesFree", zero_nbytes_free);

    // 4. Mismatched fSeekInfo / fNbytesInfo (small header: fSeekInfo at 37..41, fNbytesInfo at 41..45)
    let mut mismatch_info_seek = valid.clone();
    mismatch_info_seek[37..41].copy_from_slice(&0i32.to_be_bytes());
    check_refused("zero fSeekInfo with nonzero fNbytesInfo", mismatch_info_seek);

    let mut mismatch_info_len = valid.clone();
    mismatch_info_len[41..45].copy_from_slice(&0i32.to_be_bytes());
    check_refused("nonzero fSeekInfo with zero fNbytesInfo", mismatch_info_len);

    // 5. Mismatched top TDirectory seek_keys / nbytes_keys (v5: nbytes_keys at +10..+14, seek_keys at +26..+30)
    let mut mismatch_dir_seek = valid.clone();
    mismatch_dir_seek[top_dir_off + 26..top_dir_off + 30].copy_from_slice(&0i32.to_be_bytes());
    check_refused("zero top seek_keys with nonzero nbytes_keys", mismatch_dir_seek);

    let mut mismatch_dir_len = valid.clone();
    mismatch_dir_len[top_dir_off + 10..top_dir_off + 14].copy_from_slice(&0i32.to_be_bytes());
    check_refused("nonzero top seek_keys with zero nbytes_keys", mismatch_dir_len);

    // 6. Negative / zero fVersion (offset 4..8)
    let mut neg_ver = valid.clone();
    neg_ver[4..8].copy_from_slice(&(-1i32).to_be_bytes());
    check_refused("negative fVersion", neg_ver);

    let mut zero_ver = valid;
    zero_ver[4..8].copy_from_slice(&0i32.to_be_bytes());
    check_refused("zero fVersion", zero_ver);
}

#[test]
fn c8_file_updater_crash_injection_every_write_and_phase_bytes_stays_readable() {
    use std::io::Read;

    let mut dir = Directory::new();
    dir.add_histogram(
        Histogram::new(HistogramClass::TH1D, "h0", "cycle 1", Axis::Fixed { bins: 2, min: 0.0, max: 2.0 }).with_values(&[1.0, 2.0]),
    )
    .unwrap();
    let sub = dir.add_directory("sub", Directory::new()).unwrap();
    sub.add_histogram(
        Histogram::new(HistogramClass::TH1F, "h_sub", "sub hist", Axis::Fixed { bins: 2, min: 0.0, max: 2.0 }).with_values(&[10.0, 20.0]),
    )
    .unwrap();
    let base_bytes = dir.to_bytes("crash_test.root", &fixed_opts()).unwrap();
    let orig_end = base_bytes.len() as u64;

    struct CrashIo {
        inner: Cursor<Vec<u8>>,
        writes_seen: usize,
        fail_on_write: Option<usize>,
        bytes_written: usize,
        fail_after_bytes: Option<usize>,
        write_log: Vec<(u64, usize)>,
    }
    impl CrashIo {
        fn new(bytes: Vec<u8>, fail_on_write: Option<usize>, fail_after_bytes: Option<usize>) -> Self {
            CrashIo { inner: Cursor::new(bytes), writes_seen: 0, fail_on_write, bytes_written: 0, fail_after_bytes, write_log: Vec::new() }
        }
    }
    impl Read for CrashIo {
        fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
            self.inner.read(buf)
        }
    }
    impl Seek for CrashIo {
        fn seek(&mut self, pos: SeekFrom) -> std::io::Result<u64> {
            self.inner.seek(pos)
        }
    }
    impl Write for CrashIo {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            if self.fail_on_write == Some(self.writes_seen) {
                return Err(std::io::Error::other("injected write crash"));
            }
            self.writes_seen += 1;
            let pos = self.inner.position();
            if let Some(limit) = self.fail_after_bytes {
                if self.bytes_written >= limit {
                    return Err(std::io::Error::other("injected byte crash"));
                }
                let allow = (limit - self.bytes_written).min(buf.len());
                let n = self.inner.write(&buf[..allow])?;
                self.bytes_written += n;
                if allow < buf.len() {
                    return Err(std::io::Error::other("injected partial-byte crash"));
                }
                return Ok(n);
            }
            self.write_log.push((pos, buf.len()));
            let n = self.inner.write(buf)?;
            self.bytes_written += n;
            Ok(n)
        }
        fn flush(&mut self) -> std::io::Result<()> {
            self.inner.flush()
        }
    }

    let run_update = |io: &mut CrashIo| -> Result<(), WriteError> {
        let mut up = FileUpdater::new(&mut *io, &fixed_opts())?;
        up.add_histogram(
            "",
            &Histogram::new(HistogramClass::TH1D, "h0", "cycle 2", Axis::Fixed { bins: 2, min: 0.0, max: 2.0 }).with_values(&[99.0, 88.0]),
        )?;
        up.add_histogram(
            "sub",
            &Histogram::new(HistogramClass::TH1D, "h_sub2", "added in sub", Axis::Fixed { bins: 2, min: 0.0, max: 2.0 }).with_values(&[30.0, 40.0]),
        )?;
        up.add_parameter("fresh", &Parameter::i32("flag", 42))?;
        let _ = up.finish()?;
        Ok(())
    };

    // Baseline full run to observe exact write sequence and byte counts.
    let mut probe = CrashIo::new(base_bytes.clone(), None, None);
    run_update(&mut probe).unwrap();
    let total_writes = probe.writes_seen;
    let total_bytes = probe.bytes_written;
    assert!(total_writes > 5);

    // Find the byte range of Phase 1 (before first in-place patch < orig_end) and Phase 3 (after header at offset 0).
    let mut first_patch_byte = 0usize;
    let mut after_header_byte = 0usize;
    let mut acc = 0usize;
    let mut seen_patch = false;
    for &(off, len) in &probe.write_log {
        if !seen_patch && off < orig_end {
            first_patch_byte = acc;
            seen_patch = true;
        }
        acc += len;
        if off == 0 {
            after_header_byte = acc;
        }
    }
    assert!(first_patch_byte > 0 && after_header_byte > first_patch_byte && after_header_byte < total_bytes);

    let assert_valid_snapshot = |label: &str, snapshot: Vec<u8>| {
        let rf = RootFile::open(MemorySource(snapshot)).unwrap_or_else(|e| panic!("{label}: RootFile::open failed: {e}"));
        let h0 = rf.histogram_at("h0").unwrap_or_else(|e| panic!("{label}: h0 unreadable: {e}"));
        assert!(
            h0.values() == [1.0, 2.0] || h0.values() == [99.0, 88.0],
            "{label}: unexpected h0 values {:?}",
            h0.values()
        );
        let h_sub = rf.histogram_at("sub/h_sub").unwrap_or_else(|e| panic!("{label}: sub/h_sub unreadable: {e}"));
        assert_eq!(h_sub.values(), [10.0, 20.0], "{label}");
        if h0.values() == [99.0, 88.0] {
            assert_eq!(rf.histogram_at("sub/h_sub2").unwrap().values(), [30.0, 40.0], "{label}");
            assert_eq!(rf.parameter_at("fresh/flag").unwrap().value.as_i64(), Some(42), "{label}");
        }
    };

    // 1. Crash on EVERY write call boundary 0..=total_writes.
    for k in 0..=total_writes {
        let mut io = CrashIo::new(base_bytes.clone(), Some(k), None);
        let res = run_update(&mut io);
        if k < total_writes {
            assert!(res.is_err(), "expected injected failure at write {k}");
        } else {
            res.unwrap();
        }
        assert_valid_snapshot(&format!("fail_on_write={k}"), io.inner.into_inner());
    }

    // 2. Crash after EVERY single byte in Phase 1 (before commit) AND Phase 3 (post-commit GAP stamping)
    //    using an update without a 15 KB StreamerInfo rewrite so every byte 0..total runs quickly in debug builds.
    let run_compact_update = |io: &mut CrashIo| -> Result<(), WriteError> {
        let mut up = FileUpdater::new(&mut *io, &fixed_opts())?;
        up.add_histogram(
            "",
            &Histogram::new(HistogramClass::TH1D, "h0", "cycle 2", Axis::Fixed { bins: 2, min: 0.0, max: 2.0 }).with_values(&[99.0, 88.0]),
        )?;
        up.add_histogram(
            "sub",
            &Histogram::new(HistogramClass::TH1D, "h_sub2", "added in sub", Axis::Fixed { bins: 2, min: 0.0, max: 2.0 }).with_values(&[30.0, 40.0]),
        )?;
        let _ = up.finish()?;
        Ok(())
    };
    let mut probe2 = CrashIo::new(base_bytes.clone(), None, None);
    run_compact_update(&mut probe2).unwrap();
    let total_bytes2 = probe2.bytes_written;
    let mut first_patch_byte2 = 0usize;
    let mut after_header_byte2 = 0usize;
    let mut acc2 = 0usize;
    let mut seen_patch2 = false;
    for &(off, len) in &probe2.write_log {
        if !seen_patch2 && off < orig_end {
            first_patch_byte2 = acc2;
            seen_patch2 = true;
        }
        acc2 += len;
        if off == 0 {
            after_header_byte2 = acc2;
        }
    }
    assert!(first_patch_byte2 > 0 && after_header_byte2 > first_patch_byte2 && after_header_byte2 < total_bytes2);

    for n in 0..=first_patch_byte2 {
        let mut io = CrashIo::new(base_bytes.clone(), None, Some(n));
        assert!(run_compact_update(&mut io).is_err());
        let rf = RootFile::open(MemorySource(io.inner.into_inner()))
            .unwrap_or_else(|e| panic!("Phase 1 fail_after_byte={n}: {e}"));
        assert_eq!(rf.histogram_at("h0").unwrap().values(), [1.0, 2.0]);
        assert_eq!(rf.histogram_at("sub/h_sub").unwrap().values(), [10.0, 20.0]);
    }
    for n in after_header_byte2..=total_bytes2 {
        let mut io = CrashIo::new(base_bytes.clone(), None, Some(n));
        let res = run_compact_update(&mut io);
        if n < total_bytes2 {
            assert!(res.is_err(), "Phase 3 fail_after_byte={n} expected Err");
        } else {
            res.unwrap();
        }
        let rf = RootFile::open(MemorySource(io.inner.into_inner()))
            .unwrap_or_else(|e| panic!("Phase 3 fail_after_byte={n}: {e}"));
        assert_eq!(rf.histogram_at("h0").unwrap().values(), [99.0, 88.0]);
        assert_eq!(rf.histogram_at("sub/h_sub").unwrap().values(), [10.0, 20.0]);
        assert_eq!(rf.histogram_at("sub/h_sub2").unwrap().values(), [30.0, 40.0]);
    }
}

#[test]
fn c9_large_file_threshold_above_max_file_size_is_refused_everywhere() {
    let mut bad_opts = fixed_opts();
    bad_opts.large_file_threshold = hep_root::write::MAX_FILE_SIZE + 1;

    let d = Directory::new();
    assert!(matches!(d.to_bytes("bad.root", &bad_opts), Err(WriteError::Invalid(_))));
    assert!(matches!(
        FileWriter::new(Cursor::new(Vec::new()), "bad.root", &bad_opts),
        Err(WriteError::Invalid(_))
    ));

    let valid = d.to_bytes("ok.root", &fixed_opts()).unwrap();
    assert!(matches!(FileUpdater::new(Cursor::new(valid), &bad_opts), Err(WriteError::Invalid(_))));
}

#[test]
fn r1b_file_updater_rejects_hostile_streamer_info_counts_without_oom() {
    // Build a valid minimal ROOT file, then replace its StreamerInfo record with a hostile uncompressed TList
    // claiming an = i32::MAX inside TObjArray (and a second variant claiming rn = i32::MAX in listOfRules).
    let valid = Directory::new().to_bytes("hostile_si.root", &fixed_opts()).unwrap();

    let patch_streamer_info = |base: &[u8], bad_si_obj: &[u8]| -> Vec<u8> {
        let rf = open_mem(base.to_vec());
        let hdr = rf.header().clone();
        drop(rf);

        let mut out = base.to_vec();
        let seek_info = out.len() as u64;
        // Build v4 TKey header for TList / "StreamerInfo" / "Doubly linked list" (keylen = 64).
        let kl: usize = 26 + (1 + 5) + (1 + 12) + (1 + 18);
        assert_eq!(kl, 64);
        let nbytes = kl + bad_si_obj.len();
        out.extend_from_slice(&(nbytes as i32).to_be_bytes());
        out.extend_from_slice(&4i16.to_be_bytes());
        out.extend_from_slice(&(bad_si_obj.len() as i32).to_be_bytes());
        out.extend_from_slice(&0u32.to_be_bytes());
        out.extend_from_slice(&(kl as i16).to_be_bytes());
        out.extend_from_slice(&1i16.to_be_bytes());
        out.extend_from_slice(&(seek_info as i32).to_be_bytes());
        out.extend_from_slice(&(hdr.begin as i32).to_be_bytes());
        out.push(5);
        out.extend_from_slice(b"TList");
        out.push(12);
        out.extend_from_slice(b"StreamerInfo");
        out.push(18);
        out.extend_from_slice(b"Doubly linked list");
        out.extend_from_slice(bad_si_obj);
        let new_end = out.len() as u64;
        // Patch small header: fEND at 12..16, fSeekInfo at 37..41, fNbytesInfo at 41..45.
        out[12..16].copy_from_slice(&(new_end as i32).to_be_bytes());
        out[37..41].copy_from_slice(&(seek_info as i32).to_be_bytes());
        out[41..45].copy_from_slice(&(nbytes as i32).to_be_bytes());
        out
    };

    let build_versioned = |ver: u16, body: &[u8]| -> Vec<u8> {
        let mut v = Vec::new();
        let bc = ((body.len() + 2) as u32) | 0x4000_0000;
        v.extend_from_slice(&bc.to_be_bytes());
        v.extend_from_slice(&ver.to_be_bytes());
        v.extend_from_slice(body);
        v
    };
    let build_object = |class: &str, body: &[u8]| -> Vec<u8> {
        let mut inner = Vec::new();
        inner.extend_from_slice(&0xFFFF_FFFFu32.to_be_bytes());
        inner.extend_from_slice(class.as_bytes());
        inner.push(0);
        inner.extend_from_slice(body);
        let mut out = Vec::new();
        let bc = (inner.len() as u32) | 0x4000_0000;
        out.extend_from_slice(&bc.to_be_bytes());
        out.extend_from_slice(&inner);
        out
    };
    let tobject = [0, 1, 0, 0, 0, 0, 0, 0, 0, 0];

    // Variant 1: TObjArray with an = i32::MAX
    let mut arr_body = Vec::new();
    arr_body.extend_from_slice(&tobject);
    arr_body.push(0); // fName ""
    arr_body.extend_from_slice(&i32::MAX.to_be_bytes()); // an
    arr_body.extend_from_slice(&0i32.to_be_bytes()); // lower_bound
    let arr_obj = build_object("TObjArray", &build_versioned(3, &arr_body));

    let mut tnamed_body = Vec::new();
    tnamed_body.extend_from_slice(&tobject);
    tnamed_body.push(4);
    tnamed_body.extend_from_slice(b"Evil");
    tnamed_body.push(0);
    let mut si_body = Vec::new();
    si_body.extend_from_slice(&build_versioned(1, &tnamed_body));
    si_body.extend_from_slice(&0u32.to_be_bytes()); // checksum
    si_body.extend_from_slice(&1i32.to_be_bytes()); // class_version
    si_body.extend_from_slice(&arr_obj);
    let si_obj = build_object("TStreamerInfo", &build_versioned(9, &si_body));

    let mut list_body = Vec::new();
    list_body.extend_from_slice(&tobject);
    list_body.push(0);
    list_body.extend_from_slice(&1i32.to_be_bytes());
    list_body.extend_from_slice(&si_obj);
    list_body.push(0); // option
    let evil_an = patch_streamer_info(&valid, &build_versioned(5, &list_body));
    assert!(matches!(FileUpdater::new(Cursor::new(evil_an), &fixed_opts()), Err(WriteError::Invalid(_))));

    // Variant 2: listOfRules TList with rn = i32::MAX
    let mut rl_body = Vec::new();
    rl_body.extend_from_slice(&tobject);
    rl_body.push(11);
    rl_body.extend_from_slice(b"listOfRules");
    rl_body.extend_from_slice(&i32::MAX.to_be_bytes()); // rn
    let rl_obj = build_object("TList", &build_versioned(5, &rl_body));

    let mut list_body2 = Vec::new();
    list_body2.extend_from_slice(&tobject);
    list_body2.push(0);
    list_body2.extend_from_slice(&1i32.to_be_bytes());
    list_body2.extend_from_slice(&rl_obj);
    list_body2.push(0);
    let evil_rn = patch_streamer_info(&valid, &build_versioned(5, &list_body2));
    assert!(matches!(FileUpdater::new(Cursor::new(evil_rn), &fixed_opts()), Err(WriteError::Invalid(_))));
}

#[test]
fn r13_tree_writer_poisoned_on_mid_batch_io_failure_and_validates_upfront() {
    struct FailAfterBytes {
        inner: Cursor<Vec<u8>>,
        written: usize,
        limit: usize,
    }
    impl Write for FailAfterBytes {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            if self.written + buf.len() > self.limit {
                return Err(std::io::Error::other("disk full"));
            }
            let n = self.inner.write(buf)?;
            self.written += n;
            Ok(n)
        }
        fn flush(&mut self) -> std::io::Result<()> {
            self.inner.flush()
        }
    }
    impl Seek for FailAfterBytes {
        fn seek(&mut self, pos: SeekFrom) -> std::io::Result<u64> {
            self.inner.seek(pos)
        }
    }

    // 1. Mid-batch I/O failure on branch 1 (after branch 0 flushed) poisons the TreeWriter.
    let mut opts = fixed_opts();
    opts.basket_size = 64;
    let sink = FailAfterBytes { inner: Cursor::new(Vec::new()), written: 0, limit: 350 };
    let mut fw = FileWriter::new(sink, "poison.root", &opts).unwrap();
    let specs = vec![
        BranchSpec::new("a", BranchKind::Scalar(Kind::F64)),
        BranchSpec::new("b", BranchKind::Scalar(Kind::F64)),
    ];
    let mut tw = fw.create_tree("", "t", "t", specs).unwrap();
    let batch = vec![Column::F64(vec![1.0; 16]), Column::F64(vec![2.0; 16])];
    // First branch flushes (~200 B total with header), second branch exceeds 350 B limit -> Io error!
    assert!(matches!(tw.fill_batch(&batch), Err(WriteError::Io(_))));
    // Subsequent fill_batch and finish MUST return Invalid("...poisoned..."), never writing a misaligned TTree.
    let err2 = tw.fill_batch(&[Column::F64(vec![3.0]), Column::F64(vec![4.0])]).unwrap_err();
    assert!(matches!(err2, WriteError::Invalid(ref m) if m.contains("poisoned")), "{err2:?}");
    let err3 = tw.finish().unwrap_err();
    assert!(matches!(err3, WriteError::Invalid(ref m) if m.contains("poisoned")), "{err3:?}");

    // 2. Upfront validation failure does NOT mutate branch state or poison the writer.
    let mut fw2 = FileWriter::new(Cursor::new(Vec::new()), "upfront.root", &opts).unwrap();
    let specs2 = vec![
        BranchSpec::new("n", BranchKind::Scalar(Kind::I32)),
        BranchSpec::new("x", BranchKind::CountedArray { kind: Kind::F32, counter: "n".into() }),
    ];
    let mut tw2 = fw2.create_tree("", "t", "t", specs2).unwrap();
    // Fails upfront validation (mismatched count on branch 1) before mutating branch 0.
    assert!(matches!(
        tw2.fill_batch(&[Column::I32(vec![1, 2]), Column::counted_f32("n", vec![vec![1.0], vec![2.0]])]),
        Err(WriteError::Invalid(_))
    ));
    // Writer is still clean and accepts a valid batch!
    tw2.fill_batch(&[Column::I32(vec![2, 1]), Column::counted_f32("n", vec![vec![1.5, 2.5], vec![3.5]])]).unwrap();
    tw2.finish().unwrap();
    let rf = open_mem(fw2.finish().unwrap().into_inner());
    let tr = rf.tree("t").unwrap();
    assert_eq!(tr.entries, 2);
    let x = rf.read_range(tr.branch("x").unwrap(), 0, 2).unwrap();
    assert_eq!(x.counts, Some(vec![2, 1]));
}

#[test]
fn w1_counted_array_supports_all_integer_counter_kinds_including_uint() {
    // Test all 8 integer scalar counter kinds (I8, U8, I16, U16, I32, U32/UInt_t, I64, U64) via both
    // Directory::to_bytes and streaming TreeWriter, plus verify Bool/F32/F64 counters are still refused.
    let mut fw = FileWriter::new(Cursor::new(Vec::new()), "counters.root", &fixed_opts()).unwrap();
    let specs = vec![
        BranchSpec::new("n_i8", BranchKind::Scalar(Kind::I8)),
        BranchSpec::new("a_i8", BranchKind::CountedArray { kind: Kind::F32, counter: "n_i8".into() }),
        BranchSpec::new("n_u8", BranchKind::Scalar(Kind::U8)),
        BranchSpec::new("a_u8", BranchKind::CountedArray { kind: Kind::I32, counter: "n_u8".into() }),
        BranchSpec::new("n_i16", BranchKind::Scalar(Kind::I16)),
        BranchSpec::new("a_i16", BranchKind::CountedArray { kind: Kind::F64, counter: "n_i16".into() }),
        BranchSpec::new("n_u16", BranchKind::Scalar(Kind::U16)),
        BranchSpec::new("a_u16", BranchKind::CountedArray { kind: Kind::F32, counter: "n_u16".into() }),
        BranchSpec::new("nJet", BranchKind::Scalar(Kind::U32)),
        BranchSpec::new("Jet_pt", BranchKind::CountedArray { kind: Kind::F32, counter: "nJet".into() }),
        BranchSpec::new("n_i64", BranchKind::Scalar(Kind::I64)),
        BranchSpec::new("a_i64", BranchKind::CountedArray { kind: Kind::F64, counter: "n_i64".into() }),
        BranchSpec::new("n_u64", BranchKind::Scalar(Kind::U64)),
        BranchSpec::new("a_u64", BranchKind::CountedArray { kind: Kind::I32, counter: "n_u64".into() }),
    ];
    let mut tw = fw.create_tree("", "events", "NanoAOD-style uint counters", specs).unwrap();
    tw.fill_batch(&[
        Column::I8(vec![0, 2, 1]),
        Column::counted_f32("n_i8", vec![vec![], vec![1.0, 2.0], vec![3.0]]),
        Column::U8(vec![1, 0, 2]),
        Column::counted_i32("n_u8", vec![vec![10], vec![], vec![20, 30]]),
        Column::I16(vec![2, 1, 0]),
        Column::counted_f64("n_i16", vec![vec![0.5, 1.5], vec![2.5], vec![]]),
        Column::U16(vec![1, 2, 1]),
        Column::counted_f32("n_u16", vec![vec![4.0], vec![5.0, 6.0], vec![7.0]]),
        Column::U32(vec![3, 0, 2]),
        Column::counted_f32("nJet", vec![vec![25.0, 40.0, 60.0], vec![], vec![15.0, 30.0]]),
        Column::I64(vec![1, 1, 2]),
        Column::counted_f64("n_i64", vec![vec![9.0], vec![8.0], vec![7.0, 6.0]]),
        Column::U64(vec![0, 3, 1]),
        Column::counted_i32("n_u64", vec![vec![], vec![-1, -2, -3], vec![42]]),
    ])
    .unwrap();
    tw.finish().unwrap();

    // Negative signed counters and non-integer (Bool, F32) counters are still rejected.
    assert!(matches!(
        fw.create_tree(
            "",
            "bad_bool",
            "",
            vec![
                BranchSpec::new("b", BranchKind::Scalar(Kind::Bool)),
                BranchSpec::new("v", BranchKind::CountedArray { kind: Kind::F32, counter: "b".into() }),
            ]
        ),
        Err(WriteError::Invalid(_))
    ));
    let mut bad_dir = Directory::new();
    assert!(matches!(
        bad_dir.add_tree(Tree::new(
            "bad_neg_i16",
            vec![
                ("n".into(), Column::I16(vec![-1])),
                ("v".into(), Column::counted_f32("n", vec![vec![]])),
            ]
        )),
        Err(WriteError::Invalid(_))
    ));

    // Also test Directory::add_tree with UInt_t counter!
    let mut dir = Directory::new();
    dir.add_tree(Tree::new(
        "nano",
        vec![
            ("nJet".into(), Column::U32(vec![2, 1])),
            ("Jet_pt".into(), Column::counted_f32("nJet", vec![vec![50.0, 30.0], vec![80.0]])),
        ],
    ))
    .unwrap();
    let rf_dir = open_mem(dir.to_bytes("nano.root", &fixed_opts()).unwrap());
    let t_dir = rf_dir.tree("nano").unwrap();
    let jp_dir = rf_dir.read_range(t_dir.branch("Jet_pt").unwrap(), 0, 2).unwrap();
    assert_eq!(jp_dir.counts, Some(vec![2, 1]));
    let got_dir: Vec<f32> = jp_dir.bytes.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
    assert_eq!(got_dir, [50.0, 30.0, 80.0]);

    let bytes = fw.finish().unwrap().into_inner();
    maybe_dump("uint_counters.root", &bytes);
    let rf = open_mem(bytes);
    let tree = rf.tree("events").unwrap();
    assert_eq!(tree.entries, 3);
    let jp = rf.read_range(tree.branch("Jet_pt").unwrap(), 0, 3).unwrap();
    assert_eq!(jp.counts, Some(vec![3, 0, 2]));
    let got_jp: Vec<f32> = jp.bytes.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
    assert_eq!(got_jp, [25.0, 40.0, 60.0, 15.0, 30.0]);
    let u64_arr = rf.read_range(tree.branch("a_u64").unwrap(), 0, 3).unwrap();
    assert_eq!(u64_arr.counts, Some(vec![0, 3, 1]));
    let got_u64: Vec<i32> = u64_arr.bytes.chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap())).collect();
    assert_eq!(got_u64, [-1, -2, -3, 42]);
}

#[test]
fn w8_repeated_updates_reuse_preexisting_free_space_and_scale_linearly() {
    // 1. Start from write_reference.root, trigger StreamerInfo rewrite in session 1 (freeing the old ~7 KB
    //    StreamerInfo record as a pre-existing free gap for session 2+).
    let orig = std::fs::read(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/vectors/write_reference.root")).unwrap();
    let after_s1 = {
        let mut up = FileUpdater::new(Cursor::new(orig), &fixed_opts()).unwrap();
        up.add_parameter("", &Parameter::i32("p0", 0)).unwrap();
        up.finish().unwrap().into_inner()
    };
    let size_after_s1 = after_s1.len();

    // Sessions 2..=15 each add a small Parameter; because session 1 freed the ~7 KB old StreamerInfo,
    // repeated updates reuse that pre-existing free space instead of growing the file at every session!
    let mut buf = after_s1;
    let mut reused_without_growth = 0usize;
    for i in 1..=15 {
        let prev_len = buf.len();
        let mut up = FileUpdater::new(Cursor::new(buf), &fixed_opts()).unwrap();
        up.add_parameter("", &Parameter::i32(format!("p{i}"), i)).unwrap();
        buf = up.finish().unwrap().into_inner();
        if buf.len() == prev_len {
            reused_without_growth += 1;
        }
    }
    assert!(
        reused_without_growth >= 5,
        "expected repeated updates to reuse pre-existing free space without growing fEND (only {reused_without_growth}/15 flat; start={size_after_s1}, end={})",
        buf.len()
    );

    // Every single written parameter and original object must read back cleanly!
    maybe_dump("w8_reused_updates.root", &buf);
    let rf = open_mem(buf);
    for i in 0..=15 {
        assert_eq!(rf.parameter_at(&format!("p{i}")).unwrap().value.as_i64(), Some(i as i64));
    }
    assert_eq!(rf.histogram_at("th1f").unwrap().values(), [1.0, 2.5]);

    // 2. O(1) next_cycle / bulk insert into FileUpdater: adding 2,000 unique parameters completes fast.
    let base = Directory::new().to_bytes("bulk_update.root", &fixed_opts()).unwrap();
    let mut up = FileUpdater::new(Cursor::new(base), &fixed_opts()).unwrap();
    for i in 0..2_000 {
        up.add_parameter("", &Parameter::i32(format!("k{i}"), i)).unwrap();
    }
    let bulk_bytes = up.finish().unwrap().into_inner();
    let rf_bulk = open_mem(bulk_bytes);
    assert_eq!(rf_bulk.keys().len(), 2_000);
    assert_eq!(rf_bulk.parameter_at("k1999").unwrap().value.as_i64(), Some(1999));
}

