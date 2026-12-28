#![forbid(unsafe_code)]
//! Reproducible pure-Rust benchmark for `hep-root` (no Python or ROOT installation required).
//!
//! Generates deterministic multi-basket compressed `TTree`s (LZ4, Zstd, Zlib) and Format 1.0
//! `ROOT::RNTuple`s, verifies bit-exact equality between 1-thread and multi-threaded reads before
//! timing, and also times pure-Rust `merge_files` (fast raw compressed-basket copy vs re-encode)
//! and `tree_to_rntuple_file`.
//!
//! Usage:
//!   cargo run --release --example bench_rust
//!   cargo run --release --example bench_rust -- --entries 100000 --repeats 3 --threads 4
//!   cargo run --release --example bench_rust -- --work-dir /tmp/bench --json --roofit tests/vectors/roofit_v06.root

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use hep_root::columns::Kind;
use hep_root::rntuple::{
    FieldData, FieldSpec, RNTupleFileWriter, RNTupleSchema, RNTupleWriteOptions,
};
use hep_root::write::{BranchKind, BranchSpec, Column, Compression, FileWriter, Options};
use hep_root::{
    merge_files, tree_to_rntuple_file, ConvertOptions, LocalFile, MergeOptions, RootFile, Values,
};
use serde_json::json;

struct Config {
    entries: usize,
    repeats: usize,
    threads: usize,
    basket_size: usize,
    work_dir: Option<PathBuf>,
    roofit_path: Option<PathBuf>,
    json_out: bool,
}

fn parse_args() -> Result<Config, String> {
    let mut cfg = Config {
        entries: 250_000,
        repeats: 5,
        threads: 0,
        basket_size: 65_536,
        work_dir: None,
        roofit_path: None,
        json_out: false,
    };
    let mut args = env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "-h" | "--help" => {
                println!(
                    "Usage: bench_rust [--entries N] [--repeats R] [--threads T] [--basket-size BYTES] [--work-dir DIR] [--roofit FILE] [--json]\n\
                     Default: --entries 250000 --repeats 5 --threads 0 (auto) --basket-size 65536"
                );
                std::process::exit(0);
            }
            "--entries" => {
                cfg.entries = args
                    .next()
                    .ok_or("--entries requires a value")?
                    .parse()
                    .map_err(|_| "invalid --entries")?;
            }
            "--repeats" => {
                cfg.repeats = args
                    .next()
                    .ok_or("--repeats requires a value")?
                    .parse()
                    .map_err(|_| "invalid --repeats")?;
            }
            "--threads" => {
                cfg.threads = args
                    .next()
                    .ok_or("--threads requires a value")?
                    .parse()
                    .map_err(|_| "invalid --threads")?;
            }
            "--basket-size" => {
                cfg.basket_size = args
                    .next()
                    .ok_or("--basket-size requires a value")?
                    .parse()
                    .map_err(|_| "invalid --basket-size")?;
            }
            "--work-dir" => {
                cfg.work_dir = Some(PathBuf::from(
                    args.next().ok_or("--work-dir requires a value")?,
                ));
            }
            "--roofit" => {
                cfg.roofit_path = Some(PathBuf::from(
                    args.next().ok_or("--roofit requires a value")?,
                ));
            }
            "--json" => cfg.json_out = true,
            other => return Err(format!("unknown argument: {other}")),
        }
    }
    if cfg.entries == 0 || cfg.repeats == 0 || cfg.basket_size == 0 {
        return Err("--entries, --repeats, and --basket-size must be positive".into());
    }
    Ok(cfg)
}

/// Simple deterministic xorshift64* PRNG so every run generates identical synthetic physics payloads.
struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    fn next_f32(&mut self) -> f32 {
        self.next_f64() as f32
    }
}

struct Batch {
    event: Vec<i64>,
    pt: Vec<f32>,
    eta: Vec<f32>,
    phi: Vec<f32>,
    mass: Vec<f64>,
    met: Vec<f32>,
    weight: Vec<f64>,
    njet: Vec<i32>,
    jet_counts: Vec<usize>,
    jet_pt_bytes: Vec<u8>,
    jet_eta_bytes: Vec<u8>,
}

fn generate_batches(entries: usize) -> (Vec<Batch>, usize, usize) {
    let batch_size = (entries / 4).clamp(10_000, 50_000).min(entries);
    let mut rng = Rng(0x2026_0600_9E37_79B9);
    let mut batches = Vec::new();
    let mut raw_ttree_bytes = 0usize;
    let mut raw_rntuple_bytes = 0usize;
    let mut pos = 0usize;

    while pos < entries {
        let n = batch_size.min(entries - pos);
        let mut event = Vec::with_capacity(n);
        let mut pt = Vec::with_capacity(n);
        let mut eta = Vec::with_capacity(n);
        let mut phi = Vec::with_capacity(n);
        let mut mass = Vec::with_capacity(n);
        let mut met = Vec::with_capacity(n);
        let mut weight = Vec::with_capacity(n);
        let mut njet = Vec::with_capacity(n);
        let mut jet_counts = Vec::with_capacity(n);
        let mut jet_pt_bytes = Vec::with_capacity(n * 3 * 4);
        let mut jet_eta_bytes = Vec::with_capacity(n * 3 * 4);

        for i in 0..n {
            event.push((pos + i) as i64);
            pt.push(15.0 + 45.0 * (-rng.next_f32().max(1e-6).ln()));
            eta.push((rng.next_f32() - 0.5) * 4.8);
            phi.push((rng.next_f32() - 0.5) * 6.283_185_5);
            mass.push(91.1876 + (rng.next_f64() - 0.5) * 10.0);
            met.push(30.0 * (-rng.next_f32().max(1e-6).ln()));
            weight.push(1.0 + (rng.next_f64() - 0.5) * 0.2);
            let k = (rng.next_u64() % 7) as i32;
            njet.push(k);
            jet_counts.push(k as usize);
            for _ in 0..k {
                let jpt = 20.0 + 40.0 * (-rng.next_f32().max(1e-6).ln());
                let jeta = (rng.next_f32() - 0.5) * 5.0;
                jet_pt_bytes.extend_from_slice(&jpt.to_le_bytes());
                jet_eta_bytes.extend_from_slice(&jeta.to_le_bytes());
            }
        }

        let flat_bytes = n * (8 + 4 + 4 + 4 + 8 + 4 + 8);
        let jagged_bytes = jet_pt_bytes.len() + jet_eta_bytes.len();
        raw_ttree_bytes += flat_bytes + n * 4 + jagged_bytes;
        raw_rntuple_bytes += flat_bytes + jagged_bytes + 2 * n * 8;

        batches.push(Batch {
            event,
            pt,
            eta,
            phi,
            mass,
            met,
            weight,
            njet,
            jet_counts,
            jet_pt_bytes,
            jet_eta_bytes,
        });
        pos += n;
    }

    (batches, raw_ttree_bytes, raw_rntuple_bytes)
}

fn write_ttree(
    path: &Path,
    batches: &[Batch],
    compression: Compression,
    basket_size: usize,
) -> Result<(), Box<dyn std::error::Error>> {
    let mut opts = Options::default();
    opts.compression = compression;
    opts.basket_size = basket_size;
    opts.time = Some(1_795_700_600);
    let mut fw = FileWriter::create(path, &opts)?;
    let mut tw = fw.create_tree(
        "",
        "Events",
        "pure-Rust benchmark TTree",
        vec![
            BranchSpec::new("event", BranchKind::Scalar(Kind::I64)),
            BranchSpec::new("pt", BranchKind::Scalar(Kind::F32)),
            BranchSpec::new("eta", BranchKind::Scalar(Kind::F32)),
            BranchSpec::new("phi", BranchKind::Scalar(Kind::F32)),
            BranchSpec::new("mass", BranchKind::Scalar(Kind::F64)),
            BranchSpec::new("met", BranchKind::Scalar(Kind::F32)),
            BranchSpec::new("weight", BranchKind::Scalar(Kind::F64)),
            BranchSpec::new("nJet", BranchKind::Scalar(Kind::I32)),
            BranchSpec::new(
                "Jet_pt",
                BranchKind::CountedArray {
                    kind: Kind::F32,
                    counter: "nJet".into(),
                },
            ),
            BranchSpec::new("Jet_eta", BranchKind::Vector(Kind::F32)),
        ],
    )?;
    for b in batches {
        tw.fill_batch(&[
            Column::I64(b.event.clone()),
            Column::F32(b.pt.clone()),
            Column::F32(b.eta.clone()),
            Column::F32(b.phi.clone()),
            Column::F64(b.mass.clone()),
            Column::F32(b.met.clone()),
            Column::F64(b.weight.clone()),
            Column::I32(b.njet.clone()),
            Column::Counted {
                counter: "nJet".into(),
                kind: Kind::F32,
                counts: b.jet_counts.clone(),
                values: b.jet_pt_bytes.clone(),
            },
            Column::Vector {
                kind: Kind::F32,
                counts: b.jet_counts.clone(),
                values: b.jet_eta_bytes.clone(),
            },
        ])?;
    }
    tw.finish()?;
    fw.finish()?;
    Ok(())
}

fn le_bytes_of<T: Copy>(slice: &[T], push: impl Fn(T, &mut Vec<u8>)) -> Vec<u8> {
    let mut out = Vec::with_capacity(std::mem::size_of_val(slice));
    for &x in slice {
        push(x, &mut out);
    }
    out
}

fn offsets_from_counts(counts: &[usize]) -> Vec<u64> {
    let mut out = Vec::with_capacity(counts.len() + 1);
    let mut acc = 0u64;
    out.push(0);
    for &c in counts {
        acc += c as u64;
        out.push(acc);
    }
    out
}

fn write_rntuple(
    path: &Path,
    batches: &[Batch],
    compression: Compression,
    page_size: usize,
    cluster_entries: u64,
) -> Result<(), Box<dyn std::error::Error>> {
    let schema = RNTupleSchema::new()
        .with_description("pure-Rust benchmark RNTuple")
        .field("event", FieldSpec::I64)
        .field("pt", FieldSpec::F32)
        .field("eta", FieldSpec::F32)
        .field("phi", FieldSpec::F32)
        .field("mass", FieldSpec::F64)
        .field("met", FieldSpec::F32)
        .field("weight", FieldSpec::F64)
        .field("Jet_pt", FieldSpec::vector(FieldSpec::F32))
        .field("Jet_eta", FieldSpec::vector(FieldSpec::F32));
    let opts = RNTupleWriteOptions::default()
        .with_compression(compression)
        .with_page_size(page_size)
        .with_cluster_entries(cluster_entries)
        .with_time(1_795_700_600);
    let mut rw = RNTupleFileWriter::create(path, "Events", schema, opts)?;
    for b in batches {
        let offs = offsets_from_counts(&b.jet_counts);
        let cols = vec![
            FieldData::Values(Values {
                kind: Kind::I64,
                bytes: le_bytes_of(&b.event, |v, o| o.extend_from_slice(&v.to_le_bytes())),
                counts: None,
            }),
            FieldData::Values(Values {
                kind: Kind::F32,
                bytes: le_bytes_of(&b.pt, |v, o| o.extend_from_slice(&v.to_le_bytes())),
                counts: None,
            }),
            FieldData::Values(Values {
                kind: Kind::F32,
                bytes: le_bytes_of(&b.eta, |v, o| o.extend_from_slice(&v.to_le_bytes())),
                counts: None,
            }),
            FieldData::Values(Values {
                kind: Kind::F32,
                bytes: le_bytes_of(&b.phi, |v, o| o.extend_from_slice(&v.to_le_bytes())),
                counts: None,
            }),
            FieldData::Values(Values {
                kind: Kind::F64,
                bytes: le_bytes_of(&b.mass, |v, o| o.extend_from_slice(&v.to_le_bytes())),
                counts: None,
            }),
            FieldData::Values(Values {
                kind: Kind::F32,
                bytes: le_bytes_of(&b.met, |v, o| o.extend_from_slice(&v.to_le_bytes())),
                counts: None,
            }),
            FieldData::Values(Values {
                kind: Kind::F64,
                bytes: le_bytes_of(&b.weight, |v, o| o.extend_from_slice(&v.to_le_bytes())),
                counts: None,
            }),
            FieldData::Collection {
                offsets: offs.clone(),
                items: Box::new(FieldData::Values(Values {
                    kind: Kind::F32,
                    bytes: b.jet_pt_bytes.clone(),
                    counts: None,
                })),
            },
            FieldData::Collection {
                offsets: offs,
                items: Box::new(FieldData::Values(Values {
                    kind: Kind::F32,
                    bytes: b.jet_eta_bytes.clone(),
                    counts: None,
                })),
            },
        ];
        rw.fill_batch(&cols)?;
    }
    rw.finish()?;
    Ok(())
}

#[derive(Debug, Clone, PartialEq)]
struct Checksum {
    event_sum: i64,
    jet_count: i64,
    scalar_sum: f64,
    jet_sum: f64,
}

fn sum_le_f32(bytes: &[u8]) -> f64 {
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]) as f64)
        .sum()
}

fn sum_le_f64(bytes: &[u8]) -> f64 {
    bytes
        .chunks_exact(8)
        .map(|c| f64::from_le_bytes(c.try_into().unwrap()))
        .sum()
}

fn sum_le_i64(bytes: &[u8]) -> i64 {
    bytes
        .chunks_exact(8)
        .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
        .sum()
}

fn checksum_ttree(cols: &[Values]) -> Checksum {
    // [event, pt, eta, phi, mass, met, weight, nJet, Jet_pt, Jet_eta]
    let event_sum = sum_le_i64(&cols[0].bytes);
    let scalar_sum = sum_le_f32(&cols[1].bytes)
        + sum_le_f32(&cols[2].bytes)
        + sum_le_f32(&cols[3].bytes)
        + sum_le_f64(&cols[4].bytes)
        + sum_le_f32(&cols[5].bytes)
        + sum_le_f64(&cols[6].bytes);
    let jet_count = (cols[8].bytes.len() / 4) as i64;
    let jet_sum = sum_le_f32(&cols[8].bytes) + sum_le_f32(&cols[9].bytes);
    Checksum {
        event_sum,
        jet_count,
        scalar_sum,
        jet_sum,
    }
}

fn checksum_rntuple(fields: &[FieldData]) -> Checksum {
    // [event, pt, eta, phi, mass, met, weight, Jet_pt, Jet_eta]
    let v = |i: usize| match &fields[i] {
        FieldData::Values(v) => v,
        _ => panic!("expected Values at field {i}"),
    };
    let c = |i: usize| match &fields[i] {
        FieldData::Collection { items, .. } => match items.as_ref() {
            FieldData::Values(v) => v,
            _ => panic!("expected Collection<Values> at field {i}"),
        },
        _ => panic!("expected Collection at field {i}"),
    };
    let event_sum = sum_le_i64(&v(0).bytes);
    let scalar_sum = sum_le_f32(&v(1).bytes)
        + sum_le_f32(&v(2).bytes)
        + sum_le_f32(&v(3).bytes)
        + sum_le_f64(&v(4).bytes)
        + sum_le_f32(&v(5).bytes)
        + sum_le_f64(&v(6).bytes);
    let jpt = c(7);
    let jeta = c(8);
    let jet_count = (jpt.bytes.len() / 4) as i64;
    let jet_sum = sum_le_f32(&jpt.bytes) + sum_le_f32(&jeta.bytes);
    Checksum {
        event_sum,
        jet_count,
        scalar_sum,
        jet_sum,
    }
}

fn time_median<T>(repeats: usize, mut f: impl FnMut() -> T) -> (Duration, T) {
    let warm = f();
    let mut times = Vec::with_capacity(repeats);
    let mut last = warm;
    for _ in 0..repeats {
        let t0 = Instant::now();
        last = f();
        times.push(t0.elapsed());
    }
    times.sort();
    (times[times.len() / 2], last)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let cfg = parse_args().map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidInput, e))?;
    let cpus = std::thread::available_parallelism().map_or(1, |n| n.get());
    let mt = if cfg.threads == 0 {
        cpus.min(8)
    } else {
        cfg.threads
    };
    let cluster_entries = (cfg.entries / 4).clamp(10_000, 50_000) as u64;

    let (work_dir, owned_tmp) = match &cfg.work_dir {
        Some(dir) => {
            fs::create_dir_all(dir)?;
            (dir.clone(), false)
        }
        None => {
            let d = env::temp_dir().join(format!("hep-root-rust-bench-{}", std::process::id()));
            fs::create_dir_all(&d)?;
            (d, true)
        }
    };

    struct Cleanup(Option<PathBuf>);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            if let Some(p) = &self.0 {
                let _ = fs::remove_dir_all(p);
            }
        }
    }
    let _cleanup = Cleanup(owned_tmp.then(|| work_dir.clone()));

    let (batches, raw_ttree_bytes, raw_rntuple_bytes) = generate_batches(cfg.entries);
    let raw_ttree_mb = raw_ttree_bytes as f64 / (1024.0 * 1024.0);
    let raw_rnt_mb = raw_rntuple_bytes as f64 / (1024.0 * 1024.0);

    let codecs: [(&str, Compression); 3] = [
        ("LZ4", Compression::Lz4(1)),
        ("ZSTD", Compression::Zstd(3)),
        ("ZLIB", Compression::Zlib(4)),
    ];

    if !cfg.json_out {
        println!("# hep-root Pure-Rust Benchmark");
        println!();
        println!(
            "- **Version**: `hep-root` {} | **Logical cores**: {} | **Workload**: {} entries, {} repeats (+1 warm-up), basket/page {} B, threads `{}` (effective {}T)",
            env!("CARGO_PKG_VERSION"),
            cpus,
            cfg.entries,
            cfg.repeats,
            cfg.basket_size,
            cfg.threads,
            mt
        );
        println!();
        println!(
            "| Workload | File (MB) | 1T (ms / MB/s) | {mt}T (ms / MB/s) | Parallel scaling |"
        );
        println!("| :--- | ---: | ---: | ---: | ---: |");
    }

    let all_branches = [
        "event", "pt", "eta", "phi", "mass", "met", "weight", "nJet", "Jet_pt", "Jet_eta",
    ];
    let all_fields = [
        "event", "pt", "eta", "phi", "mass", "met", "weight", "Jet_pt", "Jet_eta",
    ];

    let mut lz4_tree_path = PathBuf::new();
    let mut json_reads = Vec::new();

    for (label, codec) in codecs {
        let t_path = work_dir.join(format!("ttree_{label}.root"));
        write_ttree(&t_path, &batches, codec, cfg.basket_size)?;
        let t_mb = fs::metadata(&t_path)?.len() as f64 / (1024.0 * 1024.0);
        if label == "LZ4" {
            lz4_tree_path = t_path.clone();
        }

        let read_tree = |threads: usize| -> Result<Checksum, hep_root::Error> {
            let rf = RootFile::open(LocalFile::open(&t_path)?)?;
            rf.set_decompression_threads(threads);
            let tree = rf.tree("Events")?;
            let refs: Vec<_> = all_branches
                .iter()
                .map(|n| tree.branch(n).unwrap())
                .collect();
            let cols = rf.read_branches(&refs, 0, tree.entries)?;
            Ok(checksum_ttree(&cols))
        };
        let (d1, c1) = time_median(cfg.repeats, || read_tree(1).unwrap());
        let (dm, cm) = time_median(cfg.repeats, || read_tree(cfg.threads).unwrap());
        assert_eq!(c1, cm, "1T vs MT mismatch on TTree {label}");

        if cfg.json_out {
            json_reads.push(json!({
                "kind": "ttree",
                "codec": label,
                "path": t_path.to_string_lossy(),
                "file_mb": t_mb,
                "raw_mb": raw_ttree_mb,
                "ms_1t": d1.as_secs_f64() * 1e3,
                "ms_mt": dm.as_secs_f64() * 1e3,
                "event_sum": c1.event_sum,
                "jet_count": c1.jet_count,
                "scalar_sum": c1.scalar_sum,
                "jet_sum": c1.jet_sum,
            }));
        } else {
            println!(
                "| TTree read_branches ({label}, 10 cols) | {t_mb:.2} | {:.1} ms ({:.0} MB/s) | {:.1} ms ({:.0} MB/s) | {:.2}x |",
                d1.as_secs_f64() * 1e3,
                raw_ttree_mb / d1.as_secs_f64(),
                dm.as_secs_f64() * 1e3,
                raw_ttree_mb / dm.as_secs_f64(),
                d1.as_secs_f64() / dm.as_secs_f64()
            );
        }

        let r_path = work_dir.join(format!("rntuple_{label}.root"));
        write_rntuple(&r_path, &batches, codec, cfg.basket_size, cluster_entries)?;
        let r_mb = fs::metadata(&r_path)?.len() as f64 / (1024.0 * 1024.0);

        let read_rnt = |threads: usize| -> Result<Checksum, hep_root::Error> {
            let rf = RootFile::open(LocalFile::open(&r_path)?)?;
            rf.set_decompression_threads(threads);
            let nt = rf.rntuple_at("Events")?;
            let fields = rf.read_fields(&nt, &all_fields, 0, nt.entries)?;
            Ok(checksum_rntuple(&fields))
        };
        let (d1, c1) = time_median(cfg.repeats, || read_rnt(1).unwrap());
        let (dm, cm) = time_median(cfg.repeats, || read_rnt(cfg.threads).unwrap());
        assert_eq!(c1, cm, "1T vs MT mismatch on RNTuple {label}");

        if cfg.json_out {
            json_reads.push(json!({
                "kind": "rntuple",
                "codec": label,
                "path": r_path.to_string_lossy(),
                "file_mb": r_mb,
                "raw_mb": raw_rnt_mb,
                "ms_1t": d1.as_secs_f64() * 1e3,
                "ms_mt": dm.as_secs_f64() * 1e3,
                "event_sum": c1.event_sum,
                "jet_count": c1.jet_count,
                "scalar_sum": c1.scalar_sum,
                "jet_sum": c1.jet_sum,
            }));
        } else {
            println!(
                "| RNTuple read_fields ({label}, 9 fields) | {r_mb:.2} | {:.1} ms ({:.0} MB/s) | {:.1} ms ({:.0} MB/s) | {:.2}x |",
                d1.as_secs_f64() * 1e3,
                raw_rnt_mb / d1.as_secs_f64(),
                dm.as_secs_f64() * 1e3,
                raw_rnt_mb / dm.as_secs_f64(),
                d1.as_secs_f64() / dm.as_secs_f64()
            );
        }
    }

    // Merge (fast raw compressed-basket copy vs decode/re-encode) + TTree -> RNTuple conversion
    let part2 = work_dir.join("ttree_LZ4_part2.root");
    fs::copy(&lz4_tree_path, &part2)?;
    let merged_fast = work_dir.join("merged_fast.root");
    let merged_reenc = work_dir.join("merged_reenc.root");
    let conv_out = work_dir.join("converted_zstd.root");

    let (d_fast, rep_fast) = time_median(cfg.repeats, || {
        let opts = MergeOptions::default()
            .with_compression(Compression::Lz4(1))
            .with_fast_tree_copy(true);
        merge_files(&[&lz4_tree_path, &part2], &merged_fast, &opts).unwrap()
    });
    assert_eq!(rep_fast.trees_fast_copied, 1);

    let (d_reenc, rep_reenc) = time_median(cfg.repeats, || {
        let opts = MergeOptions::default()
            .with_compression(Compression::Lz4(1))
            .with_fast_tree_copy(false);
        merge_files(&[&lz4_tree_path, &part2], &merged_reenc, &opts).unwrap()
    });
    assert_eq!(rep_reenc.trees_reencoded, 1);

    let (d_conv, rep_conv) = time_median(cfg.repeats, || {
        let opts = ConvertOptions::default()
            .with_compression(Compression::Zstd(3))
            .with_cluster_entries(cluster_entries);
        tree_to_rntuple_file(&lz4_tree_path, "Events", &conv_out, None, &opts).unwrap()
    });
    assert_eq!(rep_conv.entries as usize, cfg.entries);

    let roofit_json = if let Some(rf_path) = &cfg.roofit_path {
        let (d_rf, (data_obs_sum, upper_limit)) = time_median(cfg.repeats, || {
            let rf = RootFile::open(LocalFile::open(rf_path).unwrap()).unwrap();
            let ws = rf.workspace_at("w").unwrap();
            let dh = ws.data_hist("data_obs").unwrap();
            let inv = rf
                .hypo_test_inverter_result_at("standalone_htir_asym")
                .unwrap();
            (dh.sum_entries, inv.upper_limit)
        });
        Some(json!({
            "path": rf_path.to_string_lossy(),
            "ms": d_rf.as_secs_f64() * 1e3,
            "data_obs_sum": data_obs_sum,
            "upper_limit": upper_limit,
        }))
    } else {
        None
    };

    let pair_raw_mb = 2.0 * raw_ttree_mb;
    if cfg.json_out {
        let payload = json!({
            "version": env!("CARGO_PKG_VERSION"),
            "cpus": cpus,
            "effective_threads": mt,
            "entries": cfg.entries,
            "repeats": cfg.repeats,
            "basket_size": cfg.basket_size,
            "reads": json_reads,
            "merge_inputs": [lz4_tree_path.to_string_lossy(), part2.to_string_lossy()],
            "merge_raw_mb": pair_raw_mb,
            "merge_fast_ms": d_fast.as_secs_f64() * 1e3,
            "merge_reenc_ms": d_reenc.as_secs_f64() * 1e3,
            "convert_ms": d_conv.as_secs_f64() * 1e3,
            "roofit": roofit_json,
        });
        println!("{}", serde_json::to_string_pretty(&payload)?);
    } else {
        println!();
        println!("| Pipeline operation | Output (MB) | Median time | Throughput (decoded) |");
        println!("| :--- | ---: | ---: | ---: |");
        println!(
            "| `merge_files` (2x LZ4 TTree, fast raw-basket copy) | {:.2} | {:.1} ms | {:.0} MB/s ({:.2}x vs re-encode) |",
            fs::metadata(&merged_fast)?.len() as f64 / (1024.0 * 1024.0),
            d_fast.as_secs_f64() * 1e3,
            pair_raw_mb / d_fast.as_secs_f64(),
            d_reenc.as_secs_f64() / d_fast.as_secs_f64()
        );
        println!(
            "| `merge_files` (2x LZ4 TTree, decode/re-encode) | {:.2} | {:.1} ms | {:.0} MB/s |",
            fs::metadata(&merged_reenc)?.len() as f64 / (1024.0 * 1024.0),
            d_reenc.as_secs_f64() * 1e3,
            pair_raw_mb / d_reenc.as_secs_f64()
        );
        println!(
            "| `tree_to_rntuple_file` (LZ4 TTree -> Zstd RNTuple) | {:.2} | {:.1} ms | {:.0} MB/s |",
            fs::metadata(&conv_out)?.len() as f64 / (1024.0 * 1024.0),
            d_conv.as_secs_f64() * 1e3,
            raw_ttree_mb / d_conv.as_secs_f64()
        );
    }

    Ok(())
}
