//! Print what hep-root reads of a file's RooFit and RooStats objects as JSON, one line each: every
//! `RooFitResult`, `RooArgSet`, `RooArgList`, `RooWorkspace`, `RooDataHist`, `RooDataSet`, `RooHistPdf`,
//! `RooFormulaVar`, `RooStats::ModelConfig`, `RooStats::HypoTestResult`, and `RooStats::HypoTestInverterResult`
//! at any depth (every cycle), with its path (`dir/name;cycle`) and class, or `"error"` when hep-root does not
//! read it; with `--infos`, the file's streamer infos instead.
//! `tests/vectors/compare_roofit_with_root.py` reads the same file with PyROOT and compares.
//!
//!   cargo run --release --example roofit_json -- [--infos] file.root > roofit.jsonl

use hep_root::file::Key;
use hep_root::{
    classify, DataColumn, DataHist, DataHistAxis, DataSetData, FitResult, FormulaVar, HistPdf,
    HypoTestInverterResult, HypoTestResult, LocalFile, ModelConfig, NamedSet, ObjectKind, RootFile,
    SamplingDistribution, Variable, Workspace,
};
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

fn data_hist(dh: &DataHist) -> Value {
    let axes: Vec<Value> = dh
        .axes
        .iter()
        .map(|a| match a {
            DataHistAxis::Real {
                name,
                title,
                bins,
                min,
                max,
                edges,
                uniform,
            } => json!({
                "kind": "real", "name": name, "title": title, "bins": bins,
                "min": num(*min), "max": num(*max), "edges": nums(edges), "uniform": uniform,
            }),
            DataHistAxis::Category {
                name,
                title,
                states,
            } => json!({
                "kind": "category", "name": name, "title": title, "states": states,
            }),
        })
        .collect();
    json!({
        "name": dh.name, "title": dh.title, "axes": axes,
        "weights": nums(&dh.weights), "sumw2": nums(&dh.sumw2),
        "bin_errors": nums(&dh.bin_errors()), "bin_volumes": nums(&dh.bin_volumes),
        "sum_entries": num(dh.sum_entries),
    })
}

fn data_set(ds: &DataSetData) -> Value {
    let columns: Vec<Value> = ds
        .columns
        .iter()
        .map(|c| match c {
            DataColumn::Real { name, title, values } => json!({
                "kind": "real", "name": name, "title": title, "values": nums(values),
            }),
            DataColumn::Category { name, title, states, indices } => json!({
                "kind": "category", "name": name, "title": title, "states": states, "indices": indices,
            }),
        })
        .collect();
    json!({
        "name": ds.name, "title": ds.title, "entries": ds.entries,
        "sum_entries": ds.sum_entries.map(num), "weight_variable": ds.weight_variable,
        "columns": columns,
        "weights": ds.weights.as_deref().map(nums),
        "weight_errors_low": ds.weight_errors_low.as_deref().map(nums),
        "weight_errors_high": ds.weight_errors_high.as_deref().map(nums),
    })
}

fn hist_pdf(hp: &HistPdf) -> Value {
    json!({
        "name": hp.name, "title": hp.title,
        "interpolation_order": hp.interpolation_order,
        "unit_norm": hp.unit_norm, "cdf_boundaries": hp.cdf_boundaries,
        "pdf_observables": hp.pdf_observables, "hist_observables": hp.hist_observables,
        "data_hist": data_hist(&hp.data_hist),
    })
}

fn formula_var(fv: &FormulaVar) -> Value {
    json!({
        "name": fv.name, "title": fv.title, "expression": fv.expression,
        "dependents": fv.dependents, "servers": fv.servers,
    })
}

fn model_config(mc: &ModelConfig) -> Value {
    json!({
        "name": mc.name, "title": mc.title,
        "pdf_name": mc.pdf_name, "prior_pdf_name": mc.prior_pdf_name,
        "data_name": mc.data_name, "proto_data_name": mc.proto_data_name,
        "snapshot_name": mc.snapshot_name,
        "poi_set": mc.poi_set, "nuisance_set": mc.nuisance_set,
        "observables_set": mc.observables_set, "global_observables_set": mc.global_observables_set,
        "conditional_observables_set": mc.conditional_observables_set,
        "constraint_parameters_set": mc.constraint_parameters_set,
        "external_constraints_set": mc.external_constraints_set,
        "poi": mc.poi, "nuisance_parameters": mc.nuisance_parameters,
        "observables": mc.observables, "global_observables": mc.global_observables,
    })
}

fn sampling_dist(sd: &SamplingDistribution) -> Value {
    json!({
        "name": sd.name, "title": sd.title, "var_name": sd.var_name,
        "values": nums(&sd.values), "weights": nums(&sd.weights),
    })
}

fn hypo_test_result(r: &HypoTestResult) -> Value {
    json!({
        "name": r.name, "title": r.title,
        "null_pvalue": num(r.null_pvalue), "alternate_pvalue": num(r.alternate_pvalue),
        "null_pvalue_error": num(r.null_pvalue_error), "alternate_pvalue_error": num(r.alternate_pvalue_error),
        "test_statistic_data": num(r.test_statistic_data),
        "pvalue_is_right_tail": r.pvalue_is_right_tail, "background_is_alt": r.background_is_alt,
        "cl_b": num(r.cl_b()), "cls_b": num(r.cls_b()), "cl_s": num(r.cl_s()),
        "null_distribution": r.null_distribution.as_ref().map(sampling_dist),
        "alt_distribution": r.alt_distribution.as_ref().map(sampling_dist),
    })
}

fn hypo_test_inverter_result(r: &HypoTestInverterResult) -> Value {
    let points: Vec<Value> = r
        .points
        .iter()
        .map(|p| {
            json!({
                "x": num(p.x),
                "result": hypo_test_result(&p.result),
                "expected_pvalues": p.expected_pvalues.as_ref().map(sampling_dist),
            })
        })
        .collect();
    json!({
        "name": r.name, "title": r.title,
        "confidence_level": num(r.confidence_level),
        "use_cls": r.use_cls, "is_two_sided": r.is_two_sided,
        "upper_limit": num(r.upper_limit), "upper_limit_error": num(r.upper_limit_error),
        "lower_limit": num(r.lower_limit), "lower_limit_error": num(r.lower_limit_error),
        "points": points,
        "expected_limit": num(r.expected_limit),
        "expected_limit_minus_2sigma": num(r.expected_limit_minus_2sigma),
        "expected_limit_minus_1sigma": num(r.expected_limit_minus_1sigma),
        "expected_limit_plus_1sigma": num(r.expected_limit_plus_1sigma),
        "expected_limit_plus_2sigma": num(r.expected_limit_plus_2sigma),
    })
}

fn workspace(w: &Workspace) -> Value {
    let datasets = |d: &[hep_root::Dataset]| {
        d.iter()
            .map(|d| {
                json!({
                    "class": d.class_name, "name": d.name, "title": d.title,
                    "entries": d.entries, "sum_entries": d.sum_entries.map(num),
                    "weight_variable": d.weight_variable,
                })
            })
            .collect::<Vec<_>>()
    };
    let nodes = |n: &[hep_root::Node]| {
        n.iter()
            .map(|n| json!({"class": n.class_name, "name": n.name, "title": n.title}))
            .collect::<Vec<_>>()
    };
    json!({
        "name": w.name, "title": w.title, "nodes": nodes(&w.nodes), "variables": variables(&w.variables),
        "categories": w.categories.iter().map(|c| json!({"name": c.name, "title": c.title, "states": c.states, "index": c.index})).collect::<Vec<_>>(),
        "datasets": datasets(&w.datasets), "embedded_datasets": datasets(&w.embedded_datasets),
        "snapshots": w.snapshots.iter().map(named_set).collect::<Vec<_>>(), "named_sets": w.named_sets.iter().map(named_set).collect::<Vec<_>>(),
        "generic_objects": nodes(&w.generic_objects),
        "data_hists": w.data_hists.iter().map(data_hist).collect::<Vec<_>>(),
        "data_sets": w.data_sets.iter().map(data_set).collect::<Vec<_>>(),
        "hist_pdfs": w.hist_pdfs.iter().map(hist_pdf).collect::<Vec<_>>(),
        "formulas": w.formulas.iter().map(formula_var).collect::<Vec<_>>(),
        "model_configs": w.model_configs.iter().map(model_config).collect::<Vec<_>>(),
        "hypo_test_results": w.hypo_test_results.iter().map(hypo_test_result).collect::<Vec<_>>(),
        "hypo_test_inverter_results": w.hypo_test_inverter_results.iter().map(hypo_test_inverter_result).collect::<Vec<_>>(),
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
    let path = args
        .iter()
        .find(|a| !a.starts_with("--"))
        .ok_or("usage: roofit_json [--infos] file.root")?;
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
                    println!(
                        "{}",
                        json!({"class": info.class, "version": info.version, "checksum": info.checksum, "elements": elements})
                    );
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
            ObjectKind::DataHist => file.data_hist(&key).map(|d| data_hist(&d)),
            ObjectKind::DataSet => file.data_set(&key).map(|d| data_set(&d)),
            ObjectKind::HistPdf => file.hist_pdf(&key).map(|h| hist_pdf(&h)),
            ObjectKind::FormulaVar => file.formula_var(&key).map(|f| formula_var(&f)),
            ObjectKind::ModelConfig => file.model_config(&key).map(|m| model_config(&m)),
            ObjectKind::HypoTestResult => file.hypo_test_result(&key).map(|r| hypo_test_result(&r)),
            ObjectKind::HypoTestInverterResult => file
                .hypo_test_inverter_result(&key)
                .map(|r| hypo_test_inverter_result(&r)),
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
