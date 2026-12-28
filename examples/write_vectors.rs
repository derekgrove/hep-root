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

use hep_root::columns::Kind;
use hep_root::rntuple::{
    ColumnEncoding, ColumnType, EntryValue, FieldSpec, RNTupleSchema, RNTupleWriteOptions,
};
use hep_root::write::{
    Axis, BranchKind, BranchSpec, Column, Compression, Directory, Efficiency, FileUpdater,
    FileWriter, Graph, Histogram, HistogramClass, ObjString, Options, Parameter, Profile, Tree,
};
use hep_root::{LocalFile, RootFile};

const BIG: usize = 100_000;

fn big() -> Tree {
    Tree::new(
        "big",
        vec![
            (
                "x".into(),
                Column::F64((0..BIG).map(|i| i as f64 * 0.5).collect()),
            ),
            (
                "n".into(),
                Column::I32((0..BIG).map(|i| i as i32 - 50_000).collect()),
            ),
            (
                "f".into(),
                Column::F32((0..BIG).map(|i| (i % 100) as f32 * 0.25).collect()),
            ),
            (
                "b".into(),
                Column::Bool((0..BIG).map(|i| i % 3 == 0).collect()),
            ),
            (
                "l".into(),
                Column::U64((0..BIG).map(|i| i as u64 * 1_000_000_000_000).collect()),
            ),
        ],
    )
}

/// One of the two files `hadd` merges: `k` is 1 or 2.
fn part(k: f64) -> Directory {
    let mut top = Directory::new();
    let bin1 = top.add_directory("bin1", Directory::new()).unwrap();
    let sig = Histogram::new(
        HistogramClass::TH1F,
        "sig",
        "signal",
        Axis::Fixed {
            bins: 2,
            min: 0.0,
            max: 2.0,
        },
    );
    bin1.add_histogram(sig.with_values(&[k, 2.0 * k]).with_variances(&[k, k]))
        .unwrap();
    let bkg = Histogram::new(
        HistogramClass::TH1D,
        "bkg",
        "background",
        Axis::Variable(vec![0.0, 0.5, 2.0]),
    );
    bin1.add_histogram(bkg.with_values(&[10.0 * k, 0.25 * k]))
        .unwrap();
    let mut yields = Histogram::new(
        HistogramClass::TH1D,
        "yields",
        "yields",
        Axis::Fixed {
            bins: 2,
            min: 0.0,
            max: 2.0,
        },
    );
    yields = yields.with_values(&[k, 3.0 * k]);
    yields.labels[0] = vec![(1, "ee".into()), (2, "mumu".into())];
    bin1.add_histogram(yields).unwrap();
    let two = || Axis::Fixed {
        bins: 2,
        min: 0.0,
        max: 2.0,
    };
    bin1.add_histogram(
        Histogram::new_2d(HistogramClass::TH2F, "sig2d", "signal in 2D", two(), two())
            .with_values(&[k, 2.0 * k, 3.0 * k, 4.0 * k])
            .with_variances(&[k; 4]),
    )
    .unwrap();
    let mut p = Profile::new("prof", "a profile", two());
    // one fill of y = k in bin 1 and one of y = 2k in bin 2
    (p.histogram.contents, p.histogram.sumw2, p.bin_entries) = (
        vec![0.0, k, 2.0 * k, 0.0],
        vec![0.0, k * k, 4.0 * k * k, 0.0],
        vec![0.0, 1.0, 1.0, 0.0],
    );
    bin1.add_profile(p).unwrap();
    bin1.add_graph(Graph::new("g", "a graph", vec![k], vec![10.0 * k]))
        .unwrap();
    let rows: Vec<f64> = (0..3).map(|i| k * 10.0 + i as f64).collect();
    top.add_tree(Tree::new(
        "limit",
        vec![
            ("limit".into(), Column::F64(rows)),
            ("iToy".into(), Column::I32(vec![k as i32; 3])),
        ],
    ))
    .unwrap();
    top
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dir = std::path::PathBuf::from(
        std::env::args()
            .nth(1)
            .ok_or("usage: write_vectors <dir>")?,
    );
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
    blocks.add_tree(Tree::new(
        "t",
        vec![(
            "x".into(),
            Column::F64((0..2_500_000).map(|i| (i % 1000) as f64).collect()),
        )],
    ))?;
    blocks.write_file(dir.join("blocks_zlib.root"), &zlib)?;

    part(1.0).write_file(dir.join("part1.root"), &options)?;
    part(2.0).write_file(dir.join("part2.root"), &options)?;

    let mut bins = Directory::new();
    for i in 0..100_000 {
        let h = Histogram::new(
            HistogramClass::TH1F,
            format!("h{i}"),
            format!("h{i}"),
            Axis::Fixed {
                bins: 1,
                min: 0.0,
                max: 1.0,
            },
        );
        bins.add_histogram(h.with_values(&[i as f64]).with_variances(&[1.0]))?;
    }
    let mut many = Directory::new();
    many.add_directory("bins", bins)?;
    many.write_file(dir.join("many.root"), &options)?;

    let (paths, copied) = content::copied_objects();
    copied.write_file(dir.join("copied.root"), &options)?;

    // --- v0.5.0 files: LZ4, Zstd, streaming rich multi-basket TTree + objects + RNTuple, 64-bit, UPDATE ---
    let mut lz4 = options.clone();
    lz4.compression = Compression::Lz4(4);
    written.write_file(dir.join("written_lz4.root"), &lz4)?;

    let mut zstd = options.clone();
    zstd.compression = Compression::Zstd(1);
    written.write_file(dir.join("written_zstd.root"), &zstd)?;

    write_rich_v05(&dir, &options)?;
    write_large64(&dir, &options)?;
    write_updated_by_hep_root(&dir, &options)?;

    println!(
        "wrote written.root, written_zlib.root, written_lz4.root, written_zstd.root, blocks_zlib.root, part1.root, part2.root, many.root, copied.root ({} objects), rich_v05.root, large64.root, and updated_by_hep_root.root to {}",
        paths.len(),
        dir.display()
    );
    Ok(())
}

fn build_rntuple_schema() -> RNTupleSchema {
    let rec = FieldSpec::untyped_record(vec![("x", FieldSpec::F64), ("tag", FieldSpec::String)]);
    RNTupleSchema::new()
        .with_description("v0.5.0 RNTuple oracle")
        .field(
            "id",
            FieldSpec::I32.with_encoding(ColumnEncoding::Explicit(ColumnType::SplitInt32)),
        )
        .field(
            "pt",
            FieldSpec::F32.with_encoding(ColumnEncoding::Explicit(ColumnType::SplitReal32)),
        )
        .field("label", FieldSpec::String)
        .field("weights", FieldSpec::vector(FieldSpec::F64))
        .field(
            "nested",
            FieldSpec::vector(FieldSpec::vector(FieldSpec::I32)),
        )
        .field("opt", FieldSpec::optional(FieldSpec::F64))
        .field("arr", FieldSpec::array(3, FieldSpec::F32))
        .field("rec", rec)
}

fn fill_rntuple_row(i: usize) -> Vec<EntryValue> {
    let weights: Vec<f64> = (0..(i % 4)).map(|j| i as f64 + 0.5 * j as f64).collect();
    let nested: Vec<Vec<i32>> = (0..(i % 3))
        .map(|j| (0..=j).map(|k| (i * 10 + j * 3 + k) as i32).collect())
        .collect();
    let opt = (i % 2 == 1).then_some(i as f64 * 1.25);
    let arr = EntryValue::List(vec![
        EntryValue::F32(i as f32),
        EntryValue::F32(i as f32 + 0.25),
        EntryValue::F32(-(i as f32)),
    ]);
    let rec = EntryValue::Record(vec![
        EntryValue::F64(i as f64 * 0.5),
        EntryValue::from(format!("r_{i}")),
    ]);
    vec![
        EntryValue::I32(i as i32 - 15),
        EntryValue::F32(20.0 + i as f32 * 0.5),
        EntryValue::from(if i.is_multiple_of(5) {
            String::new()
        } else {
            format!("nt_{i}")
        }),
        EntryValue::from(weights),
        EntryValue::from(nested),
        EntryValue::from(opt),
        arr,
        rec,
    ]
}

fn write_rich_v05(dir: &std::path::Path, base: &Options) -> Result<(), Box<dyn std::error::Error>> {
    let mut opts = base.clone();
    opts.compression = Compression::Lz4(1);
    opts.basket_size = 256;

    let mut fw = FileWriter::create(dir.join("rich_v05.root"), &opts)?;
    let specs = vec![
        BranchSpec::new("run", BranchKind::Scalar(Kind::I32)),
        BranchSpec::new("nJet", BranchKind::Scalar(Kind::I32)),
        BranchSpec::new(
            "Jet_pt",
            BranchKind::CountedArray {
                kind: Kind::F32,
                counter: "nJet".into(),
            },
        ),
        BranchSpec::new(
            "vtx",
            BranchKind::FixedArray {
                kind: Kind::F64,
                len: 3,
            },
        ),
        BranchSpec::new("vec_f32", BranchKind::Vector(Kind::F32)),
        BranchSpec::new("vec_i32", BranchKind::Vector(Kind::I32)),
        BranchSpec::new("vec_bool", BranchKind::Vector(Kind::Bool)),
        BranchSpec::new("vec_u64", BranchKind::Vector(Kind::U64)),
        BranchSpec::new("s_std", BranchKind::StdString),
        BranchSpec::new("s_tstr", BranchKind::TString),
        BranchSpec::new("vs_std", BranchKind::VectorString),
    ];
    let mut tw = fw.create_tree("", "events", "rich v0.5.0 multi-basket tree", specs)?;
    for chunk_start in (0..120usize).step_by(30) {
        let idx: Vec<usize> = (chunk_start..chunk_start + 30).collect();
        let run: Vec<i32> = idx.iter().map(|&i| 1000 + (i / 20) as i32).collect();
        let njet: Vec<i32> = idx.iter().map(|&i| (i % 5) as i32).collect();
        let jet_pt: Vec<Vec<f32>> = idx
            .iter()
            .map(|&i| {
                (0..(i % 5))
                    .map(|j| 10.0 + i as f32 + 0.5 * j as f32)
                    .collect()
            })
            .collect();
        let mut vtx = Vec::with_capacity(idx.len() * 3);
        for &i in &idx {
            vtx.push(i as f64 * 0.1);
            vtx.push(i as f64 * 0.2);
            vtx.push(i as f64 * 0.3);
        }
        let vec_f32: Vec<Vec<f32>> = idx
            .iter()
            .map(|&i| (0..(i % 4)).map(|j| i as f32 + 0.25 * j as f32).collect())
            .collect();
        let vec_i32: Vec<Vec<i32>> = idx
            .iter()
            .map(|&i| (0..(i % 3)).map(|j| -(i as i32) + j as i32).collect())
            .collect();
        let vec_bool: Vec<Vec<bool>> = idx
            .iter()
            .map(|&i| (0..(i % 4)).map(|j| (i + j) % 2 == 0).collect())
            .collect();
        let vec_u64: Vec<Vec<u64>> = idx
            .iter()
            .map(|&i| {
                (0..(i % 3))
                    .map(|j| (i as u64) * 1_000_000_000 + j as u64)
                    .collect()
            })
            .collect();
        let s_std: Vec<String> = idx
            .iter()
            .map(|&i| {
                if i % 7 == 0 {
                    String::new()
                } else {
                    format!("evt_{i}")
                }
            })
            .collect();
        let s_tstr: Vec<String> = idx
            .iter()
            .map(|&i| {
                if i == 5 {
                    "T".repeat(300)
                } else {
                    format!("tag_{i}")
                }
            })
            .collect();
        let vs_std: Vec<Vec<String>> = idx
            .iter()
            .map(|&i| (0..(i % 4)).map(|j| format!("s{i}_{j}")).collect())
            .collect();
        tw.fill_batch(&[
            Column::I32(run),
            Column::I32(njet),
            Column::counted_f32("nJet", jet_pt),
            Column::fixed_f64(3, vtx),
            Column::vec_f32(vec_f32),
            Column::vec_i32(vec_i32),
            Column::vec_bool(vec_bool),
            Column::vec_u64(vec_u64),
            Column::StdString(s_std),
            Column::TString(s_tstr),
            Column::VectorString(vs_std),
        ])?;
    }
    tw.finish()?;

    // Round-trip a TEfficiency from tests/vectors/objects.root
    let rel = std::path::Path::new("tests/vectors/objects.root");
    let objects_path = if rel.exists() {
        rel
    } else {
        std::path::Path::new(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/vectors/objects.root"
        ))
    };
    let src_file = RootFile::open(LocalFile::open(objects_path)?)?;
    let eff_key = src_file.key_at("eff/e1")?;
    let eff_read = src_file.efficiency(&eff_key)?;
    let mut eff_copy = Efficiency::from(&eff_read);
    eff_copy.name = "eff_copy".into();
    fw.add_efficiency("", &eff_copy)?;

    // Constructed TEfficiency + TParameter<T> + TObjString
    let ax = Axis::Fixed {
        bins: 3,
        min: 0.0,
        max: 3.0,
    };
    let passed = Histogram::new(HistogramClass::TH1D, "eff_passed", "passed", ax.clone())
        .with_values(&[1.0, 4.0, 9.0]);
    let total = Histogram::new(HistogramClass::TH1D, "eff_total", "total", ax)
        .with_values(&[2.0, 5.0, 10.0]);
    fw.add_efficiency(
        "",
        &Efficiency::new("eff_made", "trigger efficiency", passed, total),
    )?;
    fw.add_parameter("", &Parameter::f64("lumi", 138.25))?;
    fw.add_parameter("", &Parameter::i32("era", 2024))?;
    fw.add_parameter("", &Parameter::bool("is_mc", true))?;
    fw.add_obj_string("", "meta_str", &ObjString::new("hep-root v0.5.0"))?;

    // Format 1.0 RNTuple inside the same streaming TFile
    let mut nt_opts = RNTupleWriteOptions::default();
    nt_opts.compression = Compression::Zstd(1);
    nt_opts.page_size = 64;
    let mut nt = fw.create_rntuple("", "nt", build_rntuple_schema(), nt_opts)?;
    for i in 0..30usize {
        nt.fill(&fill_rntuple_row(i))?;
        if i == 14 {
            nt.commit_cluster()?;
        }
    }
    nt.finish()?;

    fw.finish()?;
    Ok(())
}

fn write_large64(dir: &std::path::Path, base: &Options) -> Result<(), Box<dyn std::error::Error>> {
    let mut opts = base.clone();
    opts.compression = Compression::Zlib(1);
    opts.large_file_threshold = 1; // force 64-bit TFile header, keys, directories, and baskets
    opts.basket_size = 128;

    let mut fw = FileWriter::create(dir.join("large64.root"), &opts)?;
    let ax = Axis::Fixed {
        bins: 4,
        min: 0.0,
        max: 4.0,
    };
    fw.add_histogram(
        "",
        &Histogram::new(HistogramClass::TH1D, "h64", "64-bit hist", ax.clone())
            .with_values(&[1.0, 2.0, 3.0, 4.0]),
    )?;
    fw.mkdir("sub64")?;
    fw.add_histogram(
        "sub64",
        &Histogram::new(HistogramClass::TH1F, "hs", "subdir hist", ax)
            .with_values(&[10.0, 20.0, 30.0, 40.0]),
    )?;
    fw.add_tree(
        "",
        &Tree::new(
            "t64",
            vec![
                (
                    "i".into(),
                    Column::I64((0..100).map(|i| i as i64 * 1_000_000_000).collect()),
                ),
                (
                    "s".into(),
                    Column::StdString((0..100).map(|i| format!("row_{i}")).collect()),
                ),
            ],
        ),
    )?;
    let mut nt_opts = RNTupleWriteOptions::default();
    nt_opts.compression = Compression::Lz4(1);
    let mut nt = fw.create_rntuple(
        "",
        "nt64",
        RNTupleSchema::new().field("x", FieldSpec::F64),
        nt_opts,
    )?;
    for i in 0..20usize {
        nt.fill(&[EntryValue::F64(i as f64 * 1.5)])?;
    }
    nt.finish()?;
    fw.finish()?;
    Ok(())
}

fn write_updated_by_hep_root(
    dir: &std::path::Path,
    base: &Options,
) -> Result<(), Box<dyn std::error::Error>> {
    let dst = dir.join("updated_by_hep_root.root");
    std::fs::copy(dir.join("written.root"), &dst)?;
    let mut opts = base.clone();
    opts.compression = Compression::Lz4(1);
    let mut upd = FileUpdater::open(&dst, &opts)?;
    upd.mkdir("hep_added")?;
    let ax = Axis::Fixed {
        bins: 2,
        min: 0.0,
        max: 2.0,
    };
    upd.add_histogram(
        "hep_added",
        &Histogram::new(
            HistogramClass::TH1D,
            "h_new",
            "added by FileUpdater",
            ax.clone(),
        )
        .with_values(&[7.0, 9.0]),
    )?;
    upd.add_parameter("hep_added", &Parameter::f64("scale", 2.5))?;
    // Write cycle 2 of th2f (leaving cycle 1 untouched)
    let th2f_v2 = Histogram::new_2d(
        HistogramClass::TH2F,
        "th2f",
        "updated cycle 2",
        ax.clone(),
        ax.clone(),
    )
    .with_values(&[11.0, 12.0, 13.0, 14.0]);
    upd.add_histogram("", &th2f_v2)?;
    let passed =
        Histogram::new(HistogramClass::TH1D, "ep", "ep", ax.clone()).with_values(&[3.0, 4.0]);
    let total = Histogram::new(HistogramClass::TH1D, "et", "et", ax).with_values(&[5.0, 8.0]);
    upd.add_efficiency(
        "",
        &Efficiency::new("eff_added", "added eff", passed, total),
    )?;
    let mut nt = upd.create_rntuple(
        "",
        "nt_added",
        RNTupleSchema::new()
            .field("k", FieldSpec::I32)
            .field("s", FieldSpec::String),
        RNTupleWriteOptions::default(),
    )?;
    for i in 0..10i32 {
        nt.fill(&[EntryValue::I32(i * 10), EntryValue::from(format!("u_{i}"))])?;
    }
    nt.finish()?;
    upd.finish()?;
    Ok(())
}
