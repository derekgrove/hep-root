//! RooFit fit results, sets of variables and workspaces read from `roofit-6.38.root` and `roofit-6.34.root` (written
//! by ROOT 6.38.04 and 6.34.10 with `make_roofit_fixture.C`), against what ROOT itself returned for each object when
//! the macro wrote it (`roofit-<version>_values.txt`) and against what the macro built.

use hep_root::{classify, roofit, Error, LocalFile, ObjectKind, RootFile, Variable};

const FILES: [(&str, &str); 2] = [
    (
        "roofit-6.38.root",
        include_str!("vectors/roofit-6.38_values.txt"),
    ),
    (
        "roofit-6.34.root",
        include_str!("vectors/roofit-6.34_values.txt"),
    ),
];

/// A dataset's class, name, title, entries, sum of entries and weight variable.
type DatasetRow<'w> = (
    &'w str,
    &'w str,
    &'w str,
    Option<u64>,
    Option<f64>,
    Option<&'w str>,
);

fn open(name: &str) -> RootFile<LocalFile> {
    RootFile::open(
        LocalFile::open(format!(
            "{}/tests/vectors/{name}",
            env!("CARGO_MANIFEST_DIR")
        ))
        .unwrap(),
    )
    .unwrap()
}

/// The words after `what` on the line of the values file that starts with it.
fn root<'t>(values: &'t str, what: &str) -> Vec<&'t str> {
    let line = values
        .lines()
        .find(|l| {
            l.strip_prefix(what)
                .is_some_and(|rest| rest.starts_with(' '))
        })
        .unwrap_or_else(|| panic!("no {what}"));
    line[what.len() + 1..].split(' ').collect()
}

fn number(values: &str, what: &str) -> f64 {
    root(values, what)[0].parse().unwrap()
}

/// A variable against the values ROOT gave for it under `prefix` (`fit.final`, `w`, ...): every number exactly.
fn assert_variable(values: &str, prefix: &str, v: &Variable) {
    let at = |what: &str| format!("{prefix}.{}.{what}", v.name);
    assert_eq!(
        v.title,
        root(values, &at("title")).join(" "),
        "{}",
        at("title")
    );
    for (what, ours) in [
        ("value", v.value),
        ("error", v.error),
        ("error_low", v.error_low),
        ("error_high", v.error_high),
        ("min", v.min),
        ("max", v.max),
    ] {
        assert_eq!(
            ours.to_bits(),
            number(values, &at(what)).to_bits(),
            "{}: hep-root {ours}",
            at(what)
        );
    }
    let flags = root(values, &at("flags"));
    assert_eq!(
        [v.has_error, v.has_asym_error, v.constant],
        [flags[0] == "1", flags[1] == "1", flags[2] == "1"],
        "{}",
        at("flags")
    );
}

#[test]
fn fit_results_are_read_as_root_reads_them() {
    for (file, values) in FILES {
        let f = open(file);
        let fit = f.fit_result_at("fit").unwrap();
        assert_eq!(
            (
                fit.name.as_str(),
                fit.status,
                fit.covariance_quality,
                fit.invalid_nll
            ),
            ("fit", 0, 3, 0),
            "{file}"
        );
        assert_eq!(fit.status, number(values, "fit.status") as i32);
        assert_eq!(fit.min_nll, number(values, "fit.minNll"), "{file}");
        assert_eq!(fit.edm, number(values, "fit.edm"), "{file}");
        let history: Vec<(&str, i32)> = fit
            .status_history
            .iter()
            .map(|(s, c)| (s.as_str(), *c))
            .collect();
        assert_eq!(
            history,
            [("MINIMIZE", 0), ("HESSE", 0), ("MINOS", 0)],
            "{file}"
        );

        // ROOT sorts the floating parameters by name; the one constant parameter is the width without a range.
        let names = |vars: &[Variable]| vars.iter().map(|v| v.name.clone()).collect::<Vec<_>>();
        assert_eq!(
            names(&fit.final_parameters),
            ["mean", "nbkg", "nsig", "sigma", "tau", "ymean"],
            "{file}"
        );
        assert_eq!(names(&fit.initial_parameters), names(&fit.final_parameters));
        assert_eq!(names(&fit.constant_parameters), ["ywidth"]);
        for v in &fit.constant_parameters {
            assert_variable(values, "fit.const", v);
        }
        for v in &fit.initial_parameters {
            assert_variable(values, "fit.init", v);
        }
        for v in &fit.final_parameters {
            assert_variable(values, "fit.final", v);
        }
        let ywidth = &fit.constant_parameters[0];
        assert_eq!(
            (ywidth.value, ywidth.min, ywidth.max, ywidth.constant),
            (1.5, f64::NEG_INFINITY, f64::INFINITY, true)
        );
        // The initial values are the ones the macro set; MINOS gave `mean` its asymmetric errors.
        assert_eq!(
            fit.initial_parameters
                .iter()
                .map(|v| v.value)
                .collect::<Vec<_>>(),
            [5.0, 190.0, 60.0, 1.2, -0.3, 0.0]
        );
        let mean = fit.parameter("mean").unwrap();
        assert!(
            mean.has_asym_error
                && mean.error_low < 0.0
                && mean.error_high > 0.0
                && (mean.min, mean.max) == (0.0, 10.0)
        );
        assert!(!fit.parameter("sigma").unwrap().has_asym_error);

        let n = fit.final_parameters.len();
        assert_eq!(
            (
                fit.correlation.len(),
                fit.covariance.len(),
                fit.global_correlations.len()
            ),
            (n * n, n * n, n)
        );
        for (i, a) in fit.final_parameters.iter().enumerate() {
            for (j, b) in fit.final_parameters.iter().enumerate() {
                let correlation = number(values, &format!("fit.correlation {} {}", a.name, b.name));
                assert_eq!(
                    fit.correlation_between(&a.name, &b.name),
                    Some(correlation),
                    "{file} correlation {} {}",
                    a.name,
                    b.name
                );
                assert_eq!(
                    fit.covariance[i * n + j],
                    number(values, &format!("fit.covariance {i} {j}")),
                    "{file} covariance {i} {j}"
                );
            }
            assert_eq!(fit.correlation[i * n + i], 1.0);
            assert_eq!(
                fit.global_correlations[i],
                number(values, &format!("fit.global {}", a.name)),
                "{file} global {}",
                a.name
            );
        }
        assert_eq!(fit.correlation_between("mean", "ywidth"), None);
    }
}

#[test]
fn sets_and_lists_of_variables_are_read() {
    for (file, values) in FILES {
        let f = open(file);
        let fit = f.fit_result_at("fit").unwrap();
        // `params` and `plist` hold the fit's final parameters, as a RooArgSet and as a RooArgList.
        for path in ["params", "plist"] {
            let vars = f.variables_at(path).unwrap();
            assert_eq!(vars, fit.final_parameters, "{file}: {path}");
            for v in &vars {
                assert_variable(values, "fit.final", v);
            }
        }
        let key = f.key_at("params").unwrap();
        assert_eq!(classify(&key.class_name), ObjectKind::Variables);
        assert_eq!(f.variables(&key).unwrap().len(), 6);
    }
}

#[test]
fn workspaces_are_listed_whole() {
    for (file, values) in FILES {
        let f = open(file);
        let w = f.workspace_at("w").unwrap();
        assert_eq!(
            (w.name.as_str(), w.title.as_str()),
            ("w", "synthetic workspace")
        );
        let nodes: Vec<(&str, &str)> = w
            .nodes
            .iter()
            .map(|n| (n.class_name.as_str(), n.name.as_str()))
            .collect();
        assert_eq!(
            nodes,
            [
                ("RooProdPdf", "prod"),
                ("RooAddPdf", "model"),
                ("RooGaussian", "sig"),
                ("RooRealVar", "x"),
                ("RooRealVar", "mean"),
                ("RooRealVar", "sigma"),
                ("RooRealVar", "nsig"),
                ("RooExponential", "bkg"),
                ("RooRealVar", "tau"),
                ("RooRealVar", "nbkg"),
                ("RooGaussian", "gy"),
                ("RooRealVar", "y"),
                ("RooRealVar", "ymean"),
                ("RooRealVar", "ywidth"),
                ("RooCategory", "cat"),
                ("RooRealVar", "unbounded"),
            ],
            "{file}"
        );
        assert_eq!(w.nodes[1].title, "signal plus background");
        assert_eq!(w.variables.len(), 10);
        // The workspace's variables hold the fitted values (the fit ran on the workspace's own pdf).
        for v in &w.variables {
            assert_variable(values, "w", v);
        }
        let unbounded = w.variable("unbounded").unwrap();
        assert_eq!(
            (
                unbounded.value,
                unbounded.error,
                unbounded.error_low,
                unbounded.error_high
            ),
            (2.5, 0.25, -0.125, 0.5)
        );
        assert_eq!(
            (unbounded.min, unbounded.max, unbounded.constant),
            (f64::NEG_INFINITY, f64::INFINITY, false)
        );

        assert_eq!(w.categories.len(), 1);
        let cat = &w.categories[0];
        assert_eq!(
            (cat.name.as_str(), cat.title.as_str(), cat.index),
            ("cat", "channel", 3)
        );
        assert_eq!(
            cat.states,
            [
                ("C".to_string(), 7),
                ("A".to_string(), 3),
                ("B".to_string(), -1)
            ]
        );

        let datasets: Vec<DatasetRow> = w
            .datasets
            .iter()
            .map(|d| {
                (
                    d.class_name.as_str(),
                    d.name.as_str(),
                    d.title.as_str(),
                    d.entries,
                    d.sum_entries,
                    d.weight_variable.as_deref(),
                )
            })
            .collect();
        assert_eq!(
            datasets,
            [
                (
                    "RooDataSet",
                    "data",
                    "generated x and y",
                    Some(250),
                    Some(250.0),
                    None
                ),
                (
                    "RooDataHist",
                    "hist",
                    "x binned",
                    Some(20),
                    Some(250.0),
                    None
                ),
                (
                    "RooDataSet",
                    "tdata",
                    "x and cat in a tree",
                    Some(5),
                    Some(5.0),
                    None
                ),
                // 0.1 + 0.2 + ... + 0.7, summed as the store summed them when it was filled.
                (
                    "RooDataSet",
                    "wdata",
                    "weighted x",
                    Some(7),
                    Some(2.8000000000000003),
                    Some("weight")
                ),
                // A tree store with a weight variable: ROOT sums the weights in the tree, which are not read.
                (
                    "RooDataSet",
                    "twdata",
                    "weighted x in a tree",
                    Some(7),
                    None,
                    Some("weight")
                ),
                // 20 bins of x times the 3 states of the category.
                (
                    "RooDataHist",
                    "hist2",
                    "x and cat binned",
                    Some(60),
                    Some(5.0),
                    None
                ),
            ]
        );
        for d in &w.datasets {
            let line = values
                .lines()
                .find(|l| l.starts_with("w.data ") && l.split(' ').nth(2) == Some(&d.name))
                .unwrap();
            let words: Vec<&str> = line.split(' ').collect();
            assert_eq!(
                words[..4],
                [
                    "w.data",
                    &d.class_name,
                    &d.name,
                    &d.entries.unwrap().to_string()
                ]
            );
            if let Some(sum) = d.sum_entries {
                assert_eq!(
                    sum.to_bits(),
                    words[4].parse::<f64>().unwrap().to_bits(),
                    "{file}: {} sumEntries",
                    d.name
                );
            }
        }
        // The tree-stored dataset keeps its entries in a tree beside the workspace.
        assert_eq!(
            w.datasets[2].tree.as_deref(),
            Some("RooTreeDataStore_tdata_x_and_cat_in_a_tree")
        );
        assert_eq!(w.datasets[0].tree, None);
        assert_eq!(w.embedded_datasets.len(), 1);
        let embedded = &w.embedded_datasets[0];
        assert_eq!(
            (
                embedded.name.as_str(),
                embedded.entries,
                embedded.sum_entries
            ),
            ("embedded", Some(20), Some(250.0))
        );

        assert_eq!(w.snapshots.len(), 1);
        let snapshot = &w.snapshots[0];
        assert_eq!(
            (snapshot.name.as_str(), snapshot.members.as_slice()),
            (
                "fitted",
                ["mean", "sigma", "tau"].map(String::from).as_slice()
            )
        );
        for v in &snapshot.variables {
            assert_variable(values, "fitted", v);
        }
        let sets: Vec<(&str, Vec<&str>)> = w
            .named_sets
            .iter()
            .map(|s| {
                (
                    s.name.as_str(),
                    s.members.iter().map(String::as_str).collect(),
                )
            })
            .collect();
        assert_eq!(
            sets,
            [
                ("observables", vec!["x", "y"]),
                ("yields", vec!["nsig", "nbkg"])
            ]
        );
        assert_eq!(w.generic_objects.len(), 1);
        assert_eq!(
            (
                w.generic_objects[0].class_name.as_str(),
                w.generic_objects[0].title.as_str()
            ),
            ("TNamed", "a generic object")
        );

        assert_eq!(w.class_of("model"), Some("RooAddPdf"));
        assert_eq!(w.class_of("hist"), Some("RooDataHist"));
        assert_eq!(w.class_of("note"), Some("TNamed"));
        assert_eq!(w.class_of("nothing"), None);

        // From its key, at the top of the file, the same.
        assert_eq!(f.workspace(&f.key_at("w").unwrap()).unwrap(), w);
    }
}

#[test]
fn the_objects_are_classified() {
    let f = open(FILES[0].0);
    let kinds: Vec<(&str, ObjectKind)> = f
        .keys()
        .iter()
        .map(|k| (k.name.as_str(), classify(&k.class_name)))
        .collect();
    for (name, kind) in [
        ("w", ObjectKind::Workspace),
        ("fit", ObjectKind::FitResult),
        ("params", ObjectKind::Variables),
        ("plist", ObjectKind::Variables),
    ] {
        assert!(kinds.contains(&(name, kind)), "{name}");
    }
    assert_eq!(classify("RooDataSet"), ObjectKind::DataSet);
    assert_eq!(classify("RooRealVar"), ObjectKind::NotRead);
}

#[test]
fn a_key_of_another_class_is_refused() {
    let f = open(FILES[0].0);
    assert!(matches!(f.fit_result_at("w"), Err(Error::KeyNotFound(_))));
    assert!(matches!(f.workspace_at("fit"), Err(Error::KeyNotFound(_))));
    assert!(matches!(f.variables_at("fit"), Err(Error::KeyNotFound(_))));
    assert!(matches!(
        f.fit_result_at("absent"),
        Err(Error::KeyNotFound(_))
    ));
}

/// The object bytes of the key `name`, its origin and the file's streamer infos.
fn record(name: &str) -> (Vec<u8>, u64, Vec<hep_root::StreamerInfo>) {
    let f = open(FILES[0].0);
    let (object, origin) = f.read_object(&f.key_at(name).unwrap()).unwrap();
    (object, origin, f.streamer_infos().unwrap())
}

#[test]
fn versions_not_read_are_refused() {
    // The record starts with its byte count and class version. A RooFitResult of version 3 (ROOT 5.18 and older)
    // has a layout read by hand that is not read here; one of version 6 does not exist yet.
    let (object, origin, infos) = record("fit");
    assert_eq!(u16::from_be_bytes([object[4], object[5]]), 5);
    for version in [3u16, 6] {
        let mut old = object.clone();
        old[4..6].copy_from_slice(&version.to_be_bytes());
        match roofit::parse_fit_result(&infos, &old, origin) {
            Err(Error::Unsupported(message)) => {
                assert!(message.contains("RooFitResult"), "{message}")
            }
            other => panic!("version {version}: {other:?}"),
        }
    }
    assert!(roofit::parse_fit_result(&infos, &object, origin).is_ok());
}

#[test]
fn damaged_records_are_errors() {
    for name in ["fit", "params", "w"] {
        let (object, origin, infos) = record(name);
        let read_with = |infos: &[hep_root::StreamerInfo], bytes: &[u8]| match name {
            "fit" => roofit::parse_fit_result(infos, bytes, origin).map(|_| ()),
            "params" => roofit::parse_variables(infos, "RooArgSet", bytes, origin).map(|_| ()),
            _ => roofit::parse_workspace(infos, bytes, origin).map(|_| ()),
        };
        let read = |bytes: &[u8]| read_with(&infos, bytes);
        read(&object).unwrap();
        // Cut short anywhere, or with a byte count one too large: an error that names an offset, not a panic.
        for end in (0..object.len()).step_by(object.len() / 97 + 1) {
            assert!(read(&object[..end]).is_err(), "{name} cut at {end}");
        }
        let mut longer = object.clone();
        longer[3] = longer[3].wrapping_add(1);
        match read(&longer) {
            Err(Error::Format { .. }) => {}
            other => panic!("{name} with a longer byte count: {other:?}"),
        }
        // Without streamer infos, only the classes read by hand can be read: the rest is refused by name.
        match read_with(&[], &object) {
            Err(Error::Unsupported(message)) => {
                assert!(message.contains("no streamer info"), "{name}: {message}")
            }
            other => panic!("{name} without streamer infos: {other:?}"),
        }
    }
}
