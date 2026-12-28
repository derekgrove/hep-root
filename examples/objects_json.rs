//! Print every histogram, profile, efficiency and graph of a ROOT file, at any depth and every cycle, as JSON: one
//! line per object, with its path (`dir/name;cycle`), class and numbers. An object hep-root cannot read is printed
//! with `"error"` instead. `tests/vectors/compare_with_uproot.py` reads the same file with uproot and compares.
//!
//!   cargo run --release --example objects_json -- file.root > objects.jsonl

use std::collections::HashSet;

use hep_root::file::Key;
use hep_root::{classify, AnyHistogram, Axis, LocalFile, ObjectKind, ProfileBins, RootFile};
use serde_json::{json, Map, Value};

/// A number, with the non-finite ones as strings (JSON has no NaN or infinity).
fn num(v: f64) -> Value {
    if v.is_finite() {
        json!(v)
    } else if v.is_nan() {
        json!("nan")
    } else if v > 0.0 {
        json!("inf")
    } else {
        json!("-inf")
    }
}

fn nums(v: &[f64]) -> Value {
    Value::Array(v.iter().map(|&x| num(x)).collect())
}

fn axis(a: &Axis) -> Value {
    let t = &a.attributes;
    json!({
        "name": a.name, "title": a.title, "bins": a.bins, "min": num(a.min), "max": num(a.max), "edges": nums(&a.edges),
        "labels": a.labels.iter().map(|(bin, label)| json!([bin, label])).collect::<Vec<_>>(),
        "attributes": [
            t.ndivisions, t.axis_color, t.label_color, t.label_font, num(t.label_offset.into()), num(t.label_size.into()),
            num(t.tick_length.into()), num(t.title_offset.into()), num(t.title_size.into()), t.title_color, t.title_font,
        ],
    })
}

fn histogram(h: &AnyHistogram) -> Map<String, Value> {
    let mut m = Map::new();
    let (title, stats, option): (&str, Vec<f64>, _) = match h {
        AnyHistogram::One(h) => (
            &h.title,
            vec![h.tsumw, h.tsumw2, h.tsumwx, h.tsumwx2],
            h.bin_error_option,
        ),
        AnyHistogram::Two(h) => (
            &h.title,
            vec![
                h.tsumw, h.tsumw2, h.tsumwx, h.tsumwx2, h.tsumwy, h.tsumwy2, h.tsumwxy,
            ],
            h.bin_error_option,
        ),
        AnyHistogram::Three(h) => (
            &h.title,
            vec![
                h.tsumw, h.tsumw2, h.tsumwx, h.tsumwx2, h.tsumwy, h.tsumwy2, h.tsumwxy, h.tsumwz,
                h.tsumwz2, h.tsumwxz, h.tsumwyz,
            ],
            h.bin_error_option,
        ),
    };
    m.insert("name".into(), json!(h.name()));
    m.insert("title".into(), json!(title));
    m.insert("dimension".into(), json!(h.dimension()));
    m.insert("entries".into(), num(h.entries()));
    m.insert(
        "axes".into(),
        Value::Array(h.axes().iter().map(|a| axis(a)).collect()),
    );
    m.insert("contents".into(), nums(h.contents()));
    m.insert("sumw2".into(), nums(h.sumw2()));
    m.insert("stats".into(), nums(&stats));
    m.insert("bin_error_option".into(), json!(format!("{option:?}")));
    m
}

fn profile(m: &mut Map<String, Value>, bins: &ProfileBins, range: [f64; 2], tsum: [f64; 2]) {
    let cells = 0..bins.bin_entries.len();
    m.insert("bin_entries".into(), nums(&bins.bin_entries));
    m.insert("bin_sumw2".into(), nums(&bins.bin_sumw2));
    m.insert("error_mode".into(), json!(format!("{:?}", bins.error_mode)));
    m.insert(
        "values".into(),
        Value::Array(cells.clone().map(|c| num(bins.content(c))).collect()),
    );
    m.insert(
        "errors".into(),
        Value::Array(cells.clone().map(|c| num(bins.error(c))).collect()),
    );
    m.insert(
        "effective_entries".into(),
        Value::Array(cells.map(|c| num(bins.effective_entries(c))).collect()),
    );
    m.insert("range".into(), nums(&range));
    m.insert("profile_stats".into(), nums(&tsum));
}

fn object(file: &RootFile<LocalFile>, key: &Key) -> hep_root::Result<Option<Map<String, Value>>> {
    Ok(Some(match classify(&key.class_name) {
        ObjectKind::Histogram { .. } => histogram(&file.any_histogram(key)?),
        ObjectKind::Profile { dimension: 1 } => {
            let p = file.profile(key)?;
            let mut m = histogram(&AnyHistogram::One(p.histogram));
            profile(&mut m, &p.bins, [p.y_min, p.y_max], [p.tsumwy, p.tsumwy2]);
            m
        }
        ObjectKind::Profile { dimension: 2 } => {
            let p = file.profile2d(key)?;
            let mut m = histogram(&AnyHistogram::Two(p.histogram));
            profile(&mut m, &p.bins, [p.z_min, p.z_max], [p.tsumwz, p.tsumwz2]);
            m
        }
        ObjectKind::Profile { dimension: 3 } => {
            let p = file.profile3d(key)?;
            let mut m = histogram(&AnyHistogram::Three(p.histogram));
            profile(&mut m, &p.bins, [p.t_min, p.t_max], [p.tsumwt, p.tsumwt2]);
            m
        }
        ObjectKind::Profile { .. } => return Ok(None),
        ObjectKind::Efficiency => {
            let e = file.efficiency(key)?;
            let mut m = Map::new();
            m.insert("name".into(), json!(e.name));
            m.insert("title".into(), json!(e.title));
            m.insert("passed".into(), Value::Object(histogram(&e.passed)));
            m.insert("total".into(), Value::Object(histogram(&e.total)));
            m.insert("statistic".into(), json!(format!("{:?}", e.statistic)));
            m.insert("confidence_level".into(), num(e.confidence_level));
            m.insert("beta".into(), nums(&[e.beta_alpha, e.beta_beta]));
            m.insert(
                "beta_bin_parameters".into(),
                Value::Array(
                    e.beta_bin_parameters
                        .iter()
                        .map(|&(a, b)| nums(&[a, b]))
                        .collect(),
                ),
            );
            m.insert("weight".into(), num(e.weight));
            let bits = [
                e.is_bayesian,
                e.posterior_mode,
                e.shortest_interval,
                e.uses_bin_prior,
                e.uses_weights,
            ];
            m.insert("bits".into(), json!(bits));
            m
        }
        ObjectKind::Graph => {
            let g = file.graph(key)?;
            let mut m = Map::new();
            m.insert("name".into(), json!(g.name));
            m.insert("title".into(), json!(g.title));
            for (field, v) in [
                ("x", &g.x),
                ("y", &g.y),
                ("ex_low", &g.ex_low),
                ("ex_high", &g.ex_high),
                ("ey_low", &g.ey_low),
                ("ey_high", &g.ey_high),
            ] {
                m.insert(field.into(), nums(v));
            }
            m.insert("minimum".into(), num(g.minimum));
            m.insert("maximum".into(), num(g.maximum));
            m
        }
        ObjectKind::Graph2D => {
            let g = file.graph2d(key)?;
            let mut m = Map::new();
            m.insert("name".into(), json!(g.name));
            m.insert("title".into(), json!(g.title));
            for (field, v) in [
                ("x", &g.x),
                ("y", &g.y),
                ("z", &g.z),
                ("ex_low", &g.ex_low),
                ("ex_high", &g.ex_high),
                ("ey_low", &g.ey_low),
                ("ey_high", &g.ey_high),
                ("ez_low", &g.ez_low),
                ("ez_high", &g.ez_high),
            ] {
                m.insert(field.into(), nums(v));
            }
            m.insert("minimum".into(), num(g.minimum));
            m.insert("maximum".into(), num(g.maximum));
            m
        }
        ObjectKind::Parameter => {
            let p = file.parameter(key)?;
            let mut m = Map::new();
            m.insert("name".into(), json!(p.name));
            let val = match p.value {
                hep_root::ParameterValue::Bool(b) => json!(b),
                hep_root::ParameterValue::Int(i) => json!(i),
                hep_root::ParameterValue::UInt(u) => json!(u),
                hep_root::ParameterValue::Float(f) => num(f),
                _ => Value::Null,
            };
            m.insert("value".into(), val);
            m
        }
        ObjectKind::ObjString => {
            let s = file.obj_string(key)?;
            let mut m = Map::new();
            m.insert("value".into(), json!(s.value));
            m
        }
        ObjectKind::Named => {
            let n = file.named(key)?;
            let mut m = Map::new();
            m.insert("name".into(), json!(n.name));
            m.insert("title".into(), json!(n.title));
            m
        }
        _ => return Ok(None),
    }))
}

fn main() {
    let Some(path) = std::env::args().nth(1) else {
        eprintln!("usage: objects_json FILE.root");
        std::process::exit(2);
    };
    let file = match LocalFile::open(&path).and_then(RootFile::open) {
        Ok(file) => file,
        Err(e) => {
            eprintln!("{path}: {e}");
            std::process::exit(1);
        }
    };
    // Directories to visit: (path prefix, keys); a directory record seen twice is not visited again.
    let mut pending: Vec<(String, Vec<Key>)> = vec![(String::new(), file.keys().to_vec())];
    let mut seen: HashSet<u64> = HashSet::new();
    let mut out = std::io::BufWriter::new(std::io::stdout().lock());
    while let Some((prefix, keys)) = pending.pop() {
        let mut subdirectories = Vec::new();
        for key in &keys {
            let at = format!("{prefix}{};{}", key.name, key.cycle);
            let kind = classify(&key.class_name);
            if kind == ObjectKind::Directory {
                if seen.insert(key.seek_key) {
                    match file.directory_keys(key) {
                        Ok(inner) => subdirectories.push((format!("{prefix}{}/", key.name), inner)),
                        Err(e) => eprintln!("{at}: {e}"),
                    }
                }
                continue;
            }
            let line = match object(&file, key) {
                Ok(None) => continue,
                Ok(Some(mut m)) => {
                    m.insert("path".into(), json!(at));
                    m.insert("class".into(), json!(key.class_name));
                    Value::Object(m)
                }
                Err(e) => json!({"path": at, "class": key.class_name, "error": e.to_string()}),
            };
            use std::io::Write;
            if writeln!(out, "{line}").is_err() {
                return;
            }
        }
        // Visit the subdirectories in key order.
        pending.extend(subdirectories.into_iter().rev());
    }
}
