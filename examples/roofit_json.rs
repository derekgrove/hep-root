//! Print what hep-root reads of a file's RooFit objects as JSON, one line each: every `RooFitResult`, `RooArgSet`,
//! `RooArgList` and `RooWorkspace` at any depth (every cycle), with its path (`dir/name;cycle`) and class, or
//! `"error"` when hep-root does not read it; with `--infos`, the file's streamer infos instead.
//! `tests/vectors/compare_roofit_with_root.py` reads the same file with PyROOT and compares.
//!
//!   cargo run --release --example roofit_json -- [--infos] file.root > roofit.jsonl

use hep_root::file::Key;
use hep_root::{classify, FitResult, LocalFile, NamedSet, ObjectKind, RootFile, Variable, Workspace};
use serde_json::{json, Value};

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

fn variable(v: &Variable) -> Value {
    json!({
        "name": v.name, "title": v.title, "value": num(v.value), "error": num(v.error), "has_error": v.has_error,
        "error_low": num(v.error_low), "error_high": num(v.error_high), "has_asym_error": v.has_asym_error, "min": num(v.min),
        "max": num(v.max), "constant": v.constant,
    })
}

fn variables(v: &[Variable]) -> Value {
    Value::Array(v.iter().map(variable).collect())
}

fn fit_result(f: &FitResult) -> Value {
    json!({
        "name": f.name, "title": f.title, "status": f.status, "covariance_quality": f.covariance_quality, "min_nll": num(f.min_nll),
        "edm": num(f.edm), "invalid_nll": f.invalid_nll, "status_history": f.status_history,
        "constant_parameters": variables(&f.constant_parameters), "initial_parameters": variables(&f.initial_parameters),
        "final_parameters": variables(&f.final_parameters), "correlation": nums(&f.correlation), "covariance": nums(&f.covariance),
        "global_correlations": nums(&f.global_correlations),
    })
}

fn named_set(s: &NamedSet) -> Value {
    json!({"name": s.name, "members": s.members, "variables": variables(&s.variables)})
}

fn workspace(w: &Workspace) -> Value {
    let datasets = |d: &[hep_root::Dataset]| d.iter().map(|d| json!({"class": d.class_name, "name": d.name, "title": d.title, "entries": d.entries, "sum_entries": d.sum_entries.map(num), "weight_variable": d.weight_variable})).collect::<Vec<_>>();
    let nodes = |n: &[hep_root::Node]| n.iter().map(|n| json!({"class": n.class_name, "name": n.name, "title": n.title})).collect::<Vec<_>>();
    json!({
        "name": w.name, "title": w.title, "nodes": nodes(&w.nodes), "variables": variables(&w.variables),
        "categories": w.categories.iter().map(|c| json!({"name": c.name, "title": c.title, "states": c.states, "index": c.index})).collect::<Vec<_>>(),
        "datasets": datasets(&w.datasets), "embedded_datasets": datasets(&w.embedded_datasets),
        "snapshots": w.snapshots.iter().map(named_set).collect::<Vec<_>>(), "named_sets": w.named_sets.iter().map(named_set).collect::<Vec<_>>(),
        "generic_objects": nodes(&w.generic_objects),
    })
}

/// Every key of the directory `prefix` (with `keys`) and below, depth first.
fn walk(file: &RootFile<LocalFile>, prefix: &str, keys: &[Key], out: &mut Vec<(String, Key)>) {
    for key in keys {
        let path = format!("{prefix}{}", key.name);
        if key.class_name.starts_with("TDirectory") {
            if let Ok(sub) = file.directory_keys(key) {
                walk(file, &format!("{path}/"), &sub, out);
            }
        } else {
            out.push((format!("{path};{}", key.cycle), key.clone()));
        }
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let path = args.iter().find(|a| !a.starts_with("--")).ok_or("usage: roofit_json [--infos] file.root")?;
    let file = RootFile::open(LocalFile::open(path)?)?;
    if args.iter().any(|a| a == "--infos") {
        match file.streamer_infos() {
            Ok(infos) => {
                for info in infos {
                    let elements: Vec<_> = info
                        .elements
                        .iter()
                        .map(|e| {
                            let mut d = json!({
                                "kind": e.kind.class_name(), "name": e.name, "title": e.title, "type": e.type_code, "type_name": e.type_name,
                                "size": e.size, "array_length": e.array_length, "array_dim": e.array_dim, "max_index": e.max_index,
                            });
                            if let Some(v) = e.base_version {
                                d["base_version"] = json!(v);
                            }
                            if let Some(c) = &e.counter {
                                d["count_name"] = json!(c.name);
                                d["count_class"] = json!(c.class);
                                d["count_version"] = json!(c.version);
                            }
                            if let Some((stl, ctype)) = e.stl {
                                d["stl_type"] = json!(stl);
                                d["ctype"] = json!(ctype);
                            }
                            d
                        })
                        .collect();
                    println!("{}", json!({"class": info.class, "version": info.version, "checksum": info.checksum, "elements": elements}));
                }
            }
            Err(e) => println!("{}", json!({"error": e.to_string()})),
        }
        return Ok(());
    }
    let mut keys = Vec::new();
    walk(&file, "", file.keys(), &mut keys);
    for (path, key) in keys {
        let read = match classify(&key.class_name) {
            ObjectKind::FitResult => file.fit_result(&key).map(|f| fit_result(&f)),
            ObjectKind::Variables => file.variables(&key).map(|v| variables(&v)),
            ObjectKind::Workspace => file.workspace(&key).map(|w| workspace(&w)),
            _ => continue,
        };
        let line = match read {
            Ok(v) => json!({"path": path, "class": key.class_name, "object": v}),
            Err(e) => json!({"path": path, "class": key.class_name, "error": e.to_string()}),
        };
        println!("{line}");
    }
    Ok(())
}
