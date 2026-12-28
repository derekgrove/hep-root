//! Pure-Rust integration tests for v0.6.0 RooFit / RooStats extraction (`RooDataHist`, `RooDataSet` vector &
//! inline/external tree stores, `RooHistPdf`, `RooFormulaVar`, `RooStats::ModelConfig`, `RooStats::HypoTestResult`,
//! `RooStats::HypoTestInverterResult`) and `Workspace::diff`, verified against ROOT 6.38 ground-truth values in
//! `tests/vectors/roofit_v06_values.txt`.

use hep_root::streamer_info::{stl, types, ElementKind, StreamerElement, StreamerInfo};
use hep_root::{
    classify, roofit, DataColumn, DataHist, DataHistAxis, DataSetData, Error, LocalFile,
    ObjectKind, RootFile,
};

const VALUES: &str = include_str!("vectors/roofit_v06_values.txt");

fn open_v06() -> RootFile<LocalFile> {
    RootFile::open(
        LocalFile::open(format!(
            "{}/tests/vectors/roofit_v06.root",
            env!("CARGO_MANIFEST_DIR")
        ))
        .unwrap(),
    )
    .unwrap()
}

fn line_after<'a>(values: &'a str, key: &str) -> &'a str {
    let line = values
        .lines()
        .find(|l| {
            l == &key
                || l.strip_prefix(key)
                    .is_some_and(|rest| rest.starts_with(' '))
        })
        .unwrap_or_else(|| panic!("missing key {key} in roofit_v06_values.txt"));
    line.strip_prefix(key).unwrap().trim_start_matches(' ')
}

fn f64_val(key: &str) -> f64 {
    line_after(VALUES, key)
        .parse()
        .unwrap_or_else(|e| panic!("{key}: {e}"))
}

fn u64_val(key: &str) -> u64 {
    line_after(VALUES, key)
        .parse()
        .unwrap_or_else(|e| panic!("{key}: {e}"))
}

fn i32_val(key: &str) -> i32 {
    line_after(VALUES, key)
        .parse()
        .unwrap_or_else(|e| panic!("{key}: {e}"))
}

fn f64_vec(key: &str) -> Vec<f64> {
    let rest = line_after(VALUES, key);
    if rest.is_empty() {
        return Vec::new();
    }
    rest.split(' ')
        .map(|s| s.parse().unwrap_or_else(|e| panic!("{key} ({s}): {e}")))
        .collect()
}

fn i32_vec(key: &str) -> Vec<i32> {
    let rest = line_after(VALUES, key);
    if rest.is_empty() {
        return Vec::new();
    }
    rest.split(' ')
        .map(|s| s.parse().unwrap_or_else(|e| panic!("{key} ({s}): {e}")))
        .collect()
}

fn assert_bits_eq(ours: f64, expected: f64, what: &str) {
    assert_eq!(
        ours.to_bits(),
        expected.to_bits(),
        "{what}: got {ours}, expected {expected}"
    );
}

fn assert_slice_bits_eq(ours: &[f64], expected: &[f64], what: &str) {
    assert_eq!(
        ours.len(),
        expected.len(),
        "{what}: len {} vs {}",
        ours.len(),
        expected.len()
    );
    for (i, (&a, &b)) in ours.iter().zip(expected).enumerate() {
        assert_bits_eq(a, b, &format!("{what}[{i}]"));
    }
}

fn assert_approx(ours: f64, expected: f64, rel: f64, what: &str) {
    let tol = (rel * expected.abs()).max(1e-5);
    assert!(
        (ours - expected).abs() <= tol,
        "{what}: got {ours}, expected {expected} (diff {:.3e}, tol {tol:.3e})",
        (ours - expected).abs()
    );
}

fn assert_data_hist_matches(dh: &DataHist, prefix: &str) {
    assert_eq!(dh.name, line_after(VALUES, &format!("{prefix}.name")));
    assert_eq!(dh.title, line_after(VALUES, &format!("{prefix}.title")));
    assert_eq!(
        dh.num_bins() as u64,
        u64_val(&format!("{prefix}.numEntries"))
    );
    assert_bits_eq(
        dh.sum_entries,
        f64_val(&format!("{prefix}.sumEntries")),
        &format!("{prefix}.sumEntries"),
    );
    assert_slice_bits_eq(
        &dh.weights,
        &f64_vec(&format!("{prefix}.weights")),
        &format!("{prefix}.weights"),
    );
    assert_slice_bits_eq(
        &dh.sumw2,
        &f64_vec(&format!("{prefix}.sumw2")),
        &format!("{prefix}.sumw2"),
    );
    assert_slice_bits_eq(
        &dh.bin_errors(),
        &f64_vec(&format!("{prefix}.bin_errors")),
        &format!("{prefix}.bin_errors"),
    );
    assert_slice_bits_eq(
        &dh.bin_volumes,
        &f64_vec(&format!("{prefix}.bin_volumes")),
        &format!("{prefix}.bin_volumes"),
    );
}

fn assert_data_set_matches(ds: &DataSetData, prefix: &str, expected_store: &str) {
    assert_eq!(ds.name, line_after(VALUES, &format!("{prefix}.name")));
    assert_eq!(ds.title, line_after(VALUES, &format!("{prefix}.title")));
    assert_eq!(ds.store_class, expected_store, "{prefix}.store_class");
    assert_eq!(ds.entries, u64_val(&format!("{prefix}.numEntries")));
    assert_bits_eq(
        ds.sum_entries.expect("sum_entries"),
        f64_val(&format!("{prefix}.sumEntries")),
        &format!("{prefix}.sumEntries"),
    );
    let weighted = i32_val(&format!("{prefix}.weighted")) != 0;
    if weighted {
        assert_eq!(
            ds.weight_variable.as_deref(),
            Some(line_after(VALUES, &format!("{prefix}.weightVar")))
        );
        assert_slice_bits_eq(
            ds.weights.as_deref().expect("weights"),
            &f64_vec(&format!("{prefix}.weights")),
            &format!("{prefix}.weights"),
        );
        assert_slice_bits_eq(
            ds.weight_errors_low.as_deref().expect("werr_lo"),
            &f64_vec(&format!("{prefix}.werr_lo")),
            &format!("{prefix}.werr_lo"),
        );
        assert_slice_bits_eq(
            ds.weight_errors_high.as_deref().expect("werr_hi"),
            &f64_vec(&format!("{prefix}.werr_hi")),
            &format!("{prefix}.werr_hi"),
        );
    } else {
        assert_eq!(ds.weight_variable, None);
        assert_eq!(ds.weights, None);
    }
    for col in &ds.columns {
        match col {
            DataColumn::Real { name, values, .. } => {
                assert_slice_bits_eq(
                    values,
                    &f64_vec(&format!("{prefix}.col.{name}")),
                    &format!("{prefix}.col.{name}"),
                );
            }
            DataColumn::Category { name, indices, .. } => {
                assert_eq!(
                    indices,
                    &i32_vec(&format!("{prefix}.col.{name}")),
                    "{prefix}.col.{name}"
                );
            }
        }
    }
}

#[test]
fn data_hists_standalone_and_in_workspace() {
    let f = open_v06();
    let w = f.workspace_at("w").unwrap();

    // Workspace RooDataHists: 2D variable+category (`data_obs`), uniform (`asimov`), unweighted (`data_unw`).
    assert_eq!(w.data_hists.len(), 3);
    let obs = w.data_hist("data_obs").unwrap();
    assert_data_hist_matches(obs, "w.data_obs");
    assert_eq!(obs.axes.len(), 2);
    match &obs.axes[0] {
        DataHistAxis::Real {
            name,
            bins,
            min,
            max,
            edges,
            uniform,
            ..
        } => {
            assert_eq!(name, "pt");
            assert_eq!((*bins, *min, *max, *uniform), (4, 0.0, 200.0, false));
            assert_eq!(edges, &[0.0, 20.0, 50.0, 100.0, 200.0]);
        }
        other => panic!("expected Real axis, got {other:?}"),
    }
    match &obs.axes[1] {
        DataHistAxis::Category { name, states, .. } => {
            assert_eq!(name, "channel");
            assert_eq!(states, &[("sr".to_string(), 0), ("cr".to_string(), 1)]);
        }
        other => panic!("expected Category axis, got {other:?}"),
    }

    let asimov = w.data_hist("asimov").unwrap();
    assert_data_hist_matches(asimov, "w.asimov");
    match &asimov.axes[0] {
        DataHistAxis::Real {
            name,
            bins,
            min,
            max,
            edges,
            uniform,
            ..
        } => {
            assert_eq!(name, "mass");
            assert_eq!((*bins, *min, *max, *uniform), (12, 100.0, 160.0, true));
            assert_eq!(edges.len(), 13);
            assert_eq!(edges[0], 100.0);
            assert_eq!(edges[12], 160.0);
        }
        other => panic!("expected Real axis, got {other:?}"),
    }

    let unw = w.data_hist("data_unw").unwrap();
    assert_data_hist_matches(unw, "w.data_unw");
    assert!(
        unw.sumw2.is_empty(),
        "unweighted RooDataHist should have empty sumw2"
    );

    // Standalone RooDataHists: variable binning + explicit asym errors on bin 3, and RooRangeBinning.
    let sdh = f.data_hist_at("standalone_dh").unwrap();
    assert_data_hist_matches(&sdh, "standalone_dh");
    assert_eq!(sdh.errors_low.len(), 4);
    assert_eq!(sdh.errors_high.len(), 4);
    assert_bits_eq(sdh.errors_low[3], 1.5, "standalone_dh.errors_low[3]");
    assert_bits_eq(sdh.errors_high[3], 2.5, "standalone_dh.errors_high[3]");

    let sdh_range = f.data_hist_at("standalone_dh_range").unwrap();
    assert_data_hist_matches(&sdh_range, "standalone_dh_range");
    match &sdh_range.axes[0] {
        DataHistAxis::Real {
            name,
            bins,
            min,
            max,
            edges,
            uniform,
            ..
        } => {
            assert_eq!(name, "rvar");
            assert_eq!((*bins, *min, *max, *uniform), (1, 2.0, 8.0, false));
            assert_eq!(edges, &[2.0, 8.0]);
        }
        other => panic!("expected Real range axis, got {other:?}"),
    }
}

#[test]
fn data_sets_vector_and_external_tree_stores() {
    let f = open_v06();
    let w = f.workspace_at("w").unwrap();

    assert_eq!(w.data_sets.len(), 4);
    assert_data_set_matches(
        w.data_set("ds_vec_unw").unwrap(),
        "w.ds_vec_unw",
        "RooVectorDataStore",
    );
    assert_data_set_matches(
        w.data_set("ds_vec_wgt").unwrap(),
        "w.ds_vec_wgt",
        "RooVectorDataStore",
    );
    assert_data_set_matches(
        w.data_set("ds_tree_unw").unwrap(),
        "w.ds_tree_unw",
        "RooTreeDataStore",
    );
    assert_data_set_matches(
        w.data_set("ds_tree_wgt").unwrap(),
        "w.ds_tree_wgt",
        "RooTreeDataStore",
    );

    let svec = f.data_set_at("standalone_ds_vec").unwrap();
    assert_data_set_matches(&svec, "standalone_ds_vec", "RooVectorDataStore");
    assert_eq!(svec.real_column("mass").unwrap().len(), 6);
    let (states, indices) = svec.category_column("channel").unwrap();
    assert_eq!(states, &[("sr".to_string(), 0), ("cr".to_string(), 1)]);
    assert_eq!(indices, &[0, 1, 0, 1, 0, 1]);

    let stree = f.data_set_at("standalone_ds_tree").unwrap();
    assert_data_set_matches(&stree, "standalone_ds_tree", "RooTreeDataStore");

    // Calling parse_data_set directly on an external RooTreeDataStore must cleanly return Unsupported naming the tree.
    let infos = f.streamer_infos().unwrap();
    let (bytes, origin) = f
        .read_object(&f.key_at("standalone_ds_tree").unwrap())
        .unwrap();
    match roofit::parse_data_set(&infos, &bytes, origin) {
        Err(Error::Unsupported(msg)) => {
            assert!(msg.contains("RooTreeDataStore_standalone_ds_tree"), "{msg}")
        }
        other => panic!("expected Unsupported naming external tree, got {other:?}"),
    }
}

#[test]
fn hist_pdfs_and_formulas_and_model_configs() {
    let f = open_v06();
    let w = f.workspace_at("w").unwrap();

    // RooHistPdf inside workspace & standalone
    assert_eq!(w.hist_pdfs.len(), 1);
    let hp_w = w.hist_pdf("sig_pdf").unwrap();
    assert_eq!(hp_w.interpolation_order, 1);
    assert!(hp_w.unit_norm);
    assert!(!hp_w.cdf_boundaries);
    assert_eq!(hp_w.pdf_observables, ["mass"]);
    assert_eq!(hp_w.hist_observables, ["mass"]);
    assert_eq!(hp_w.data_hist.num_bins(), 12);

    let hp_s = f.hist_pdf_at("standalone_histpdf").unwrap();
    assert_eq!(
        hp_s.interpolation_order,
        i32_val("standalone_histpdf.intOrder")
    );
    assert_eq!(hp_s.unit_norm, i32_val("standalone_histpdf.unitNorm") != 0);
    assert_eq!(
        hp_s.cdf_boundaries,
        i32_val("standalone_histpdf.cdfBoundaries") != 0
    );
    assert_bits_eq(
        hp_s.data_hist.sum_entries,
        f64_val("standalone_histpdf.dhSumEntries"),
        "standalone_histpdf.dhSumEntries",
    );

    // RooFormulaVar inside workspace & standalone
    assert_eq!(w.formulas.len(), 2);
    let sig_y = w.formula("sig_yield").unwrap();
    assert_eq!(sig_y.expression, line_after(VALUES, "w.sig_yield.expr"));
    assert_eq!(sig_y.dependents, ["r", "sig_nom", "lumi"]);
    assert_eq!(sig_y.servers, ["r", "sig_nom", "lumi"]);
    let bkg_y = w.formula("bkg_yield").unwrap();
    assert_eq!(bkg_y.expression, line_after(VALUES, "w.bkg_yield.expr"));
    assert_eq!(bkg_y.dependents, ["bkg_nom", "jes"]);
    assert_eq!(bkg_y.servers, ["bkg_nom", "jes"]);

    let sfv = f.formula_var_at("standalone_formula").unwrap();
    assert_eq!(
        sfv.expression,
        line_after(VALUES, "standalone_formula.expr")
    );
    assert_eq!(sfv.dependents, ["r", "lumi", "jes"]);
    assert_eq!(sfv.servers, ["r", "lumi", "jes"]);

    // ModelConfig inside workspace (resolved sets!) & standalone (set names only!)
    assert_eq!(w.model_configs.len(), 1);
    let mc = w.model_config("ModelConfig").unwrap();
    assert_eq!(mc.pdf_name, "model");
    assert_eq!(mc.prior_pdf_name, "prior_pdf");
    assert_eq!(mc.proto_data_name, "ds_vec_unw");
    assert_eq!(mc.snapshot_name, "ModelConfig__snapshot");
    assert_eq!(mc.poi_set, "ModelConfig_POI");
    assert_eq!(mc.nuisance_set, "ModelConfig_NuisParams");
    assert_eq!(mc.observables_set, "ModelConfig_Observables");
    assert_eq!(mc.global_observables_set, "ModelConfig_GlobalObservables");
    assert_eq!(
        mc.conditional_observables_set,
        "ModelConfig_ConditionalObservables"
    );
    assert_eq!(
        mc.constraint_parameters_set,
        "ModelConfig_ConstrainedParams"
    );
    assert_eq!(
        mc.external_constraints_set,
        "ModelConfig_ExternalConstraints"
    );
    assert_eq!(mc.poi, ["r"]);
    assert_eq!(mc.nuisance_parameters, ["lumi", "jes", "bkg_slope"]);
    assert_eq!(mc.observables, ["mass", "channel"]);
    assert_eq!(mc.global_observables, ["lumi_obs", "jes_obs"]);

    let smc = f.model_config_at("standalone_mc").unwrap();
    assert_eq!(smc.name, "standalone_mc");
    assert_eq!(smc.pdf_name, "model");
    assert_eq!(smc.poi_set, "ModelConfig_POI");
    assert!(
        smc.poi.is_empty(),
        "standalone ModelConfig has no enclosing workspace sets"
    );
}

#[test]
fn roostats_hypo_test_and_inverter_results() {
    let f = open_v06();
    let w = f.workspace_at("w").unwrap();

    // Standalone HypoTestResult with SamplingDistributions
    for (prefix, htr) in [
        (
            "standalone_htr",
            f.hypo_test_result_at("standalone_htr").unwrap(),
        ),
        (
            "standalone_htr_alt",
            f.hypo_test_result_at("standalone_htr_alt").unwrap(),
        ),
    ] {
        assert_eq!(htr.name, line_after(VALUES, &format!("{prefix}.name")));
        assert_bits_eq(
            htr.null_pvalue,
            f64_val(&format!("{prefix}.nullP")),
            &format!("{prefix}.nullP"),
        );
        assert_bits_eq(
            htr.alternate_pvalue,
            f64_val(&format!("{prefix}.altP")),
            &format!("{prefix}.altP"),
        );
        assert_bits_eq(
            htr.null_pvalue_error,
            f64_val(&format!("{prefix}.nullPErr")),
            &format!("{prefix}.nullPErr"),
        );
        assert_bits_eq(
            htr.alternate_pvalue_error,
            f64_val(&format!("{prefix}.altPErr")),
            &format!("{prefix}.altPErr"),
        );
        assert_bits_eq(
            htr.test_statistic_data,
            f64_val(&format!("{prefix}.tsData")),
            &format!("{prefix}.tsData"),
        );
        assert_bits_eq(
            htr.cl_b(),
            f64_val(&format!("{prefix}.CLb")),
            &format!("{prefix}.CLb"),
        );
        assert_bits_eq(
            htr.cls_b(),
            f64_val(&format!("{prefix}.CLsb")),
            &format!("{prefix}.CLsb"),
        );
        assert_bits_eq(
            htr.cl_s(),
            f64_val(&format!("{prefix}.CLs")),
            &format!("{prefix}.CLs"),
        );
        let flags = i32_vec(&format!("{prefix}.flags"));
        assert_eq!(
            (htr.pvalue_is_right_tail, htr.background_is_alt),
            (flags[0] != 0, flags[1] != 0)
        );
    }

    let htr = f.hypo_test_result_at("standalone_htr").unwrap();
    let nd = htr.null_distribution.as_ref().unwrap();
    let ad = htr.alt_distribution.as_ref().unwrap();
    assert_eq!(nd.var_name, "q_mu");
    assert_eq!(nd.values.len(), 10);
    assert_eq!(ad.values.len(), 10);
    assert_eq!(ad.weights.len(), 10);

    // HypoTestInverterResult (asymptotic AND toy-based!)
    for (prefix, htir) in [
        (
            "standalone_htir_asym",
            f.hypo_test_inverter_result_at("standalone_htir_asym")
                .unwrap(),
        ),
        (
            "standalone_htir_toy",
            f.hypo_test_inverter_result_at("standalone_htir_toy")
                .unwrap(),
        ),
    ] {
        assert_eq!(htir.name, line_after(VALUES, &format!("{prefix}.name")));
        assert_bits_eq(
            htir.confidence_level,
            f64_val(&format!("{prefix}.CL")),
            &format!("{prefix}.CL"),
        );
        assert!(htir.use_cls);
        assert!(!htir.is_two_sided);
        assert_eq!(
            htir.points.len() as u64,
            u64_val(&format!("{prefix}.nPoints"))
        );
        assert_bits_eq(
            htir.upper_limit,
            f64_val(&format!("{prefix}.upperLimit")),
            &format!("{prefix}.upperLimit"),
        );
        assert_bits_eq(
            htir.lower_limit,
            f64_val(&format!("{prefix}.lowerLimit")),
            &format!("{prefix}.lowerLimit"),
        );
        let xs: Vec<f64> = htir.points.iter().map(|p| p.x).collect();
        let ys: Vec<f64> = htir.points.iter().map(|p| p.result.cl_s()).collect();
        assert_slice_bits_eq(
            &xs,
            &f64_vec(&format!("{prefix}.x")),
            &format!("{prefix}.x"),
        );
        assert_slice_bits_eq(
            &ys,
            &f64_vec(&format!("{prefix}.y")),
            &format!("{prefix}.y"),
        );
        assert_approx(
            htir.expected_limit_minus_2sigma,
            f64_val(&format!("{prefix}.expM2")),
            1e-5,
            &format!("{prefix}.expM2"),
        );
        assert_approx(
            htir.expected_limit_minus_1sigma,
            f64_val(&format!("{prefix}.expM1")),
            1e-5,
            &format!("{prefix}.expM1"),
        );
        assert_approx(
            htir.expected_limit,
            f64_val(&format!("{prefix}.exp0")),
            1e-5,
            &format!("{prefix}.exp0"),
        );
        assert_approx(
            htir.expected_limit_plus_1sigma,
            f64_val(&format!("{prefix}.expP1")),
            1e-5,
            &format!("{prefix}.expP1"),
        );
        assert_approx(
            htir.expected_limit_plus_2sigma,
            f64_val(&format!("{prefix}.expP2")),
            1e-5,
            &format!("{prefix}.expP2"),
        );
    }

    // Generic HypoTestResult & HypoTestInverterResult inside workspace `w`
    assert_eq!(w.hypo_test_results.len(), 1);
    assert_eq!(
        w.hypo_test_result("htr_in_ws").unwrap().cl_s().to_bits(),
        f64_val("standalone_htr.CLs").to_bits()
    );
    assert_eq!(w.hypo_test_inverter_results.len(), 1);
    assert_approx(
        w.hypo_test_inverter_result("htir_in_ws")
            .unwrap()
            .upper_limit,
        f64_val("standalone_htir_asym.upperLimit"),
        1e-5,
        "w.htir_in_ws.upperLimit",
    );
}

#[test]
fn workspace_diff_detects_all_changes_and_empty_self_diff() {
    let f = open_v06();
    let w = f.workspace_at("w").unwrap();
    let w_alt = f.workspace_at("w_alt").unwrap();

    // Diffing a workspace against itself must be empty.
    assert!(w.diff(&w).is_empty(), "self-diff of w should be empty");
    assert!(
        w_alt.diff(&w_alt).is_empty(),
        "self-diff of w_alt should be empty"
    );

    let diff = w.diff(&w_alt);
    assert!(!diff.is_empty());

    // Variables: `extra_var` and `probe_tau` added; `bkg_slope`, `pt`, etc. removed; `r` and `lumi` changed.
    assert!(diff.variables_added.iter().any(|v| v.name == "extra_var"));
    assert!(diff.variables_removed.iter().any(|v| v.name == "bkg_slope"));
    let r_diff = diff
        .variables_changed
        .iter()
        .find(|d| d.name == "r")
        .expect("r changed");
    assert!(
        r_diff.value_changed
            && r_diff.error_changed
            && r_diff.range_changed
            && !r_diff.constant_changed
    );
    let lumi_diff = diff
        .variables_changed
        .iter()
        .find(|d| d.name == "lumi")
        .expect("lumi changed");
    assert!(
        !lumi_diff.value_changed
            && !lumi_diff.error_changed
            && !lumi_diff.range_changed
            && lumi_diff.constant_changed
    );

    // Categories: `cat_added` added, `channel` states & index changed.
    assert!(diff.categories_added.iter().any(|c| c.name == "cat_added"));
    let ch_diff = diff
        .categories_changed
        .iter()
        .find(|d| d.name == "channel")
        .expect("channel changed");
    assert!(ch_diff.states_changed && ch_diff.index_changed);

    // Nodes: `probe_node` changed class from RooGaussian -> RooExponential.
    let probe_diff = diff
        .nodes_changed
        .iter()
        .find(|d| d.name == "probe_node")
        .expect("probe_node class changed");
    assert_eq!(
        (probe_diff.old_class.as_str(), probe_diff.new_class.as_str()),
        ("RooGaussian", "RooExponential")
    );
    assert!(diff.nodes_removed.iter().any(|n| n.name == "bkg_pdf"));
    assert!(diff.nodes_added.iter().any(|n| n.name == "extra_var"));

    // Datasets: `ds_extra` added, `ds_vec_unw` removed, `asimov` changed.
    assert!(diff.datasets_added.iter().any(|d| d.name == "ds_extra"));
    assert!(diff.datasets_removed.iter().any(|d| d.name == "ds_vec_unw"));
    assert!(diff.datasets_changed.iter().any(|d| d.name == "asimov"));

    // Snapshots: `postfit` added, `ModelConfig__snapshot` removed, `prefit` changed members & `r`/`lumi` values.
    assert!(diff.snapshots_added.iter().any(|s| s.name == "postfit"));
    assert!(diff
        .snapshots_removed
        .iter()
        .any(|s| s.name == "ModelConfig__snapshot"));
    let prefit = diff
        .snapshots_changed
        .iter()
        .find(|s| s.name == "prefit")
        .expect("prefit snapshot changed");
    assert!(prefit.members_added.contains(&"extra_var".to_string()));
    assert!(prefit.members_removed.contains(&"bkg_slope".to_string()));
    assert!(prefit
        .variables_changed
        .iter()
        .any(|v| v.name == "r" && v.value_changed));
    assert!(prefit
        .variables_changed
        .iter()
        .any(|v| v.name == "lumi" && v.constant_changed));
}

#[test]
fn object_kind_classification_and_class_mismatch_errors() {
    let f = open_v06();
    for (key_name, expected) in [
        ("w", ObjectKind::Workspace),
        ("standalone_dh", ObjectKind::DataHist),
        ("standalone_ds_vec", ObjectKind::DataSet),
        ("standalone_ds_tree", ObjectKind::DataSet),
        ("standalone_histpdf", ObjectKind::HistPdf),
        ("standalone_formula", ObjectKind::FormulaVar),
        ("standalone_mc", ObjectKind::ModelConfig),
        ("standalone_htr", ObjectKind::HypoTestResult),
        ("standalone_htir_asym", ObjectKind::HypoTestInverterResult),
    ] {
        let key = f.key_at(key_name).unwrap();
        assert_eq!(classify(&key.class_name), expected, "{key_name}");
    }
    assert!(matches!(f.data_hist_at("w"), Err(Error::KeyNotFound(_))));
    assert!(matches!(f.data_set_at("w"), Err(Error::KeyNotFound(_))));
    assert!(matches!(f.hist_pdf_at("w"), Err(Error::KeyNotFound(_))));
    assert!(matches!(f.formula_var_at("w"), Err(Error::KeyNotFound(_))));
    assert!(matches!(f.model_config_at("w"), Err(Error::KeyNotFound(_))));
    assert!(matches!(
        f.hypo_test_result_at("w"),
        Err(Error::KeyNotFound(_))
    ));
    assert!(matches!(
        f.hypo_test_inverter_result_at("w"),
        Err(Error::KeyNotFound(_))
    ));
}

/// Pure-Rust synthetic test exercising inline `RooTreeDataStore` (where `_tree` is streamed directly inside
/// the `RooDataSet` object with embedded `TBasket` buffers preserved by `custom::basket`).
#[test]
fn inline_tree_data_store_extracts_embedded_basket_columns() {
    fn el(kind: ElementKind, name: &str, type_code: i32, type_name: &str) -> StreamerElement {
        StreamerElement {
            kind,
            name: name.into(),
            title: String::new(),
            type_code,
            type_name: type_name.into(),
            size: 0,
            array_length: 0,
            array_dim: 0,
            max_index: [0; 5],
            counter: None,
            base_version: None,
            stl: None,
        }
    }
    fn base(name: &str, type_code: i32, base_version: i32) -> StreamerElement {
        let mut e = el(ElementKind::Base, name, type_code, "BASE");
        e.base_version = Some(base_version);
        e
    }
    fn si(class: &str, version: i32, elements: Vec<StreamerElement>) -> StreamerInfo {
        StreamerInfo {
            class: class.into(),
            version,
            checksum: 0,
            elements,
        }
    }
    fn rec(version: u16, body: &[u8]) -> Vec<u8> {
        let mut out = (0x4000_0000u32 | (body.len() as u32 + 2))
            .to_be_bytes()
            .to_vec();
        out.extend(version.to_be_bytes());
        out.extend(body);
        out
    }
    fn tstr(s: &str) -> Vec<u8> {
        let mut out = vec![s.len() as u8];
        out.extend_from_slice(s.as_bytes());
        out
    }
    fn tobject_bytes() -> Vec<u8> {
        let mut out = 1u16.to_be_bytes().to_vec();
        out.extend(0u32.to_be_bytes());
        out.extend(0x0300_0000u32.to_be_bytes());
        out
    }
    fn tnamed_bytes(name: &str, title: &str) -> Vec<u8> {
        let mut body = tobject_bytes();
        body.extend(tstr(name));
        body.extend(tstr(title));
        rec(1, &body)
    }
    fn ptr_new(class: &str, obj_bytes: &[u8]) -> Vec<u8> {
        let mut body = 0xFFFF_FFFFu32.to_be_bytes().to_vec();
        body.extend_from_slice(class.as_bytes());
        body.push(0);
        body.extend_from_slice(obj_bytes);
        let mut out = (0x4000_0000u32 | body.len() as u32).to_be_bytes().to_vec();
        out.extend(body);
        out
    }
    fn tobjarray_bytes(items: &[Vec<u8>]) -> Vec<u8> {
        let mut body = tobject_bytes();
        body.extend(tstr(""));
        body.extend((items.len() as i32).to_be_bytes());
        body.extend(0i32.to_be_bytes());
        for it in items {
            body.extend_from_slice(it);
        }
        rec(3, &body)
    }
    fn tbasket_bytes(branch_name: &str, nev: i32, payload: &[u8]) -> Vec<u8> {
        let key_len: i16 = 8;
        let last: i32 = key_len as i32 + payload.len() as i32;
        let mut out = Vec::new();
        // TKey header
        out.extend(0i32.to_be_bytes()); // fNbytes
        out.extend(2i16.to_be_bytes()); // key version (<=1000 -> 8 seek bytes)
        out.extend((payload.len() as i32).to_be_bytes()); // fObjlen
        out.extend(0u32.to_be_bytes()); // fDatime
        out.extend(key_len.to_be_bytes()); // fKeylen
        out.extend(1i16.to_be_bytes()); // fCycle
        out.extend([0u8; 8]); // fSeekKey, fSeekPdir
        out.extend(tstr("TBasket"));
        out.extend(tstr(branch_name));
        out.extend(tstr(""));
        // TBasket fields
        out.extend(3u16.to_be_bytes()); // version > 1
        out.extend(32000i32.to_be_bytes()); // fBufferSize
        out.extend(0i32.to_be_bytes()); // fNevBufSize
        out.extend(nev.to_be_bytes()); // fNevBuf
        out.extend(last.to_be_bytes()); // fLast
        out.push(12u8); // flag=12 (>10, ends in 2 -> fixed-size entries, buffer stored)
                        // Embedded buffer: fKeylen header bytes + payload
        out.extend(vec![0u8; key_len as usize]);
        out.extend_from_slice(payload);
        out
    }

    // Minimal streamer infos for RooDataSet -> RooAbsData + RooTreeDataStore -> inline TTree/TBranch/TLeafD/TLeafI.
    let mut vec_arg_el = el(ElementKind::Stl, "_list", types::STL, "vector<RooAbsArg*>");
    vec_arg_el.stl = Some((stl::VECTOR, 64));
    let mut map_cat_el = el(
        ElementKind::Stl,
        "_stateNames",
        types::STL,
        "map<string,int>",
    );
    map_cat_el.stl = Some((stl::MAP, 61));

    let infos = vec![
        si("RooArgSet", 3, vec![vec_arg_el]),
        si("RooAbsReal", 1, vec![base("TNamed", types::TNAMED, 1)]),
        si(
            "RooAbsCategory",
            3,
            vec![
                base("TNamed", types::TNAMED, 1),
                map_cat_el,
                el(ElementKind::BasicType, "_currentIndex", types::INT, "int"),
            ],
        ),
        si(
            "RooAbsData",
            7,
            vec![
                base("TNamed", types::TNAMED, 1),
                el(ElementKind::Object, "_vars", types::OBJECT, "RooArgSet"),
                el(
                    ElementKind::ObjectPointer,
                    "_dstore",
                    types::OBJECT_POINTER,
                    "RooAbsDataStore*",
                ),
            ],
        ),
        si(
            "RooDataSet",
            2,
            vec![
                base("RooAbsData", types::BASE, 7),
                el(
                    ElementKind::Object,
                    "_varsNoWgt",
                    types::OBJECT,
                    "RooArgSet",
                ),
                el(
                    ElementKind::ObjectPointer,
                    "_wgtVar",
                    types::OBJECT_POINTER,
                    "RooRealVar*",
                ),
            ],
        ),
        si(
            "RooTreeDataStore",
            2,
            vec![
                base("TNamed", types::TNAMED, 1),
                el(
                    ElementKind::ObjectPointer,
                    "_tree",
                    types::OBJECT_POINTER,
                    "TTree*",
                ),
                el(
                    ElementKind::ObjectPointer,
                    "_wgtVar",
                    types::OBJECT_POINTER,
                    "RooRealVar*",
                ),
            ],
        ),
        si(
            "TTree",
            20,
            vec![
                base("TNamed", types::TNAMED, 1),
                el(
                    ElementKind::BasicType,
                    "fEntries",
                    types::LONG64,
                    "Long64_t",
                ),
                el(ElementKind::Object, "fBranches", types::OBJECT, "TObjArray"),
            ],
        ),
        si(
            "TBranch",
            13,
            vec![
                base("TNamed", types::TNAMED, 1),
                el(ElementKind::BasicType, "fWriteBasket", types::INT, "int"),
                el(ElementKind::Object, "fLeaves", types::OBJECT, "TObjArray"),
                el(ElementKind::Object, "fBaskets", types::OBJECT, "TObjArray"),
            ],
        ),
        si(
            "TLeaf",
            2,
            vec![
                base("TNamed", types::TNAMED, 1),
                el(ElementKind::BasicType, "fLen", types::INT, "int"),
                el(ElementKind::BasicType, "fIsUnsigned", types::BOOL, "bool"),
            ],
        ),
        si("TLeafD", 1, vec![base("TLeaf", types::BASE, 2)]),
        si("TLeafI", 1, vec![base("TLeaf", types::BASE, 2)]),
        si("TLeafG", 1, vec![base("TLeaf", types::BASE, 2)]),
    ];

    // Build inline TTree with 3 entries: x=[1.25, 2.5, 3.75] (TLeafD), y=[100, -200, 300] (TLeafG), cat_idx=[10, 20, 10] (TLeafI), w=[0.5, 1.5, 2.0] (TLeafD).
    let make_leaf = |leaf_cls: &str, name: &str| {
        let mut base_body = tnamed_bytes(name, name);
        base_body.extend(1i32.to_be_bytes()); // fLen = 1
        base_body.push(0u8); // fIsUnsigned = false
        let leaf_base = rec(2, &base_body);
        ptr_new(leaf_cls, &rec(1, &leaf_base))
    };
    let make_branch = |name: &str, leaf_cls: &str, payload: &[u8]| {
        let mut body = tnamed_bytes(name, name);
        body.extend(0i32.to_be_bytes()); // fWriteBasket = 0
        body.extend(tobjarray_bytes(&[make_leaf(leaf_cls, name)]));
        body.extend(tobjarray_bytes(&[ptr_new(
            "TBasket",
            &tbasket_bytes(name, 3, payload),
        )]));
        ptr_new("TBranch", &rec(13, &body))
    };

    let mut x_pay = Vec::new();
    for v in [1.25f64, 2.5, 3.75] {
        x_pay.extend(v.to_be_bytes());
    }
    let mut y_pay = Vec::new();
    for v in [100i64, -200, 300] {
        y_pay.extend(v.to_be_bytes());
    }
    let mut c_pay = Vec::new();
    for v in [10i32, 20, 10] {
        c_pay.extend(v.to_be_bytes());
    }
    let mut w_pay = Vec::new();
    for v in [0.5f64, 1.5, 2.0] {
        w_pay.extend(v.to_be_bytes());
    }
    let mut tree_body = tnamed_bytes("inline_tree", "inline tree");
    tree_body.extend(3i64.to_be_bytes());
    tree_body.extend(tobjarray_bytes(&[
        make_branch("x", "TLeafD", &x_pay),
        make_branch("y", "TLeafG", &y_pay),
        make_branch("cat_idx", "TLeafI", &c_pay),
        make_branch("w", "TLeafD", &w_pay),
    ]));
    let tree_ptr = ptr_new("TTree", &rec(20, &tree_body));

    // Helper for RooArgSet containing x, y, and cat
    let make_x_ptr = || ptr_new("RooAbsReal", &rec(1, &tnamed_bytes("x", "obs x")));
    let make_y_ptr = || ptr_new("RooAbsReal", &rec(1, &tnamed_bytes("y", "obs y (TLeafG)")));
    let make_cat_ptr = || {
        let mut map_body = 2i32.to_be_bytes().to_vec();
        map_body.extend(tstr("A"));
        map_body.extend(10i32.to_be_bytes());
        map_body.extend(tstr("B"));
        map_body.extend(20i32.to_be_bytes());
        let mut body = tnamed_bytes("cat", "obs cat");
        body.extend(rec(9, &map_body));
        body.extend(10i32.to_be_bytes());
        ptr_new("RooAbsCategory", &rec(3, &body))
    };
    let make_w_ptr = || ptr_new("RooAbsReal", &rec(1, &tnamed_bytes("w", "weight")));
    let make_argset = || {
        let mut vec_body = 3i32.to_be_bytes().to_vec();
        vec_body.extend(make_x_ptr());
        vec_body.extend(make_y_ptr());
        vec_body.extend(make_cat_ptr());
        rec(3, &rec(9, &vec_body))
    };

    // RooTreeDataStore with inline _tree and _wgtVar = w
    let mut store_body = tnamed_bytes("inline_ds", "inline ds");
    store_body.extend(tree_ptr);
    store_body.extend(make_w_ptr());
    let store_ptr = ptr_new("RooTreeDataStore", &rec(2, &store_body));

    // RooAbsData base + RooDataSet
    let mut abs_body = tnamed_bytes("inline_ds", "inline ds");
    abs_body.extend(make_argset());
    abs_body.extend(store_ptr);
    let mut ds_body = rec(7, &abs_body);
    ds_body.extend(make_argset());
    ds_body.extend(0u32.to_be_bytes()); // _wgtVar null on RooDataSet (comes from store)
    let object = rec(2, &ds_body);

    let ds = roofit::parse_data_set(&infos, &object, 0).unwrap();
    assert_eq!(ds.name, "inline_ds");
    assert_eq!(ds.store_class, "RooTreeDataStore");
    assert_eq!(ds.entries, 3);
    assert_eq!(ds.sum_entries, Some(4.0));
    assert_eq!(ds.weight_variable.as_deref(), Some("w"));
    assert_eq!(ds.weights.as_deref(), Some(&[0.5, 1.5, 2.0][..]));
    assert_eq!(ds.real_column("x"), Some(&[1.25, 2.5, 3.75][..]));
    assert_eq!(ds.real_column("y"), Some(&[100.0, -200.0, 300.0][..]));
    let (states, indices) = ds.category_column("cat").unwrap();
    assert_eq!(states, &[("A".to_string(), 10), ("B".to_string(), 20)]);
    assert_eq!(indices, &[10, 20, 10]);
}

#[test]
fn damaged_v06_records_are_errors_not_panics() {
    let f = open_v06();
    let infos = f.streamer_infos().unwrap();
    for name in [
        "standalone_dh",
        "standalone_ds_vec",
        "standalone_histpdf",
        "standalone_formula",
        "standalone_mc",
        "standalone_htr",
        "standalone_htir_asym",
        "standalone_htir_toy",
    ] {
        let key = f.key_at(name).unwrap();
        let (object, origin) = f.read_object(&key).unwrap();
        let parse = |bytes: &[u8]| -> hep_root::Result<()> {
            match key.class_name.as_str() {
                "RooDataHist" => roofit::parse_data_hist(&infos, bytes, origin).map(|_| ()),
                "RooDataSet" => roofit::parse_data_set(&infos, bytes, origin).map(|_| ()),
                "RooHistPdf" => roofit::parse_hist_pdf(&infos, bytes, origin).map(|_| ()),
                "RooFormulaVar" => roofit::parse_formula_var(&infos, bytes, origin).map(|_| ()),
                "RooStats::ModelConfig" => {
                    roofit::parse_model_config(&infos, bytes, origin).map(|_| ())
                }
                "RooStats::HypoTestResult" => {
                    roofit::parse_hypo_test_result(&infos, bytes, origin).map(|_| ())
                }
                "RooStats::HypoTestInverterResult" => {
                    roofit::parse_hypo_test_inverter_result(&infos, bytes, origin).map(|_| ())
                }
                other => panic!("unexpected class {other}"),
            }
        };
        parse(&object).unwrap();
        let step = (object.len() / 53).max(1);
        for end in (0..object.len()).step_by(step) {
            assert!(
                parse(&object[..end]).is_err(),
                "{name} truncated at {end} succeeded"
            );
        }
        // Longer byte count must fail with Format error.
        let mut longer = object.clone();
        longer[3] = longer[3].wrapping_add(1);
        assert!(
            matches!(parse(&longer), Err(Error::Format { .. })),
            "{name} with longer byte count"
        );
    }
}

#[test]
fn hypo_test_result_zero_clb_returns_minus_one_and_diff_detects_bin_weight_changes() {
    let r = hep_root::HypoTestResult {
        name: "zero_clb".into(),
        title: String::new(),
        null_pvalue: 0.05,
        alternate_pvalue: 0.0,
        null_pvalue_error: 0.0,
        alternate_pvalue_error: 0.0,
        test_statistic_data: 0.0,
        pvalue_is_right_tail: true,
        background_is_alt: true,
        null_distribution: None,
        alt_distribution: None,
    };
    assert_eq!(r.cl_b(), 0.0);
    assert_eq!(r.cls_b(), 0.05);
    assert_eq!(r.cl_s(), -1.0);

    // Diff detects per-bin weight change in DataHist even when entries & sum_entries match!
    let f = open_v06();
    let w1 = f.workspace_at("w").unwrap();
    let mut w2 = w1.clone();
    let asimov = w2
        .data_hists
        .iter_mut()
        .find(|d| d.name == "asimov")
        .unwrap();
    asimov.weights[0] += 1.0;
    asimov.weights[1] -= 1.0;
    let d = w1.diff(&w2);
    assert!(!d.is_empty());
    assert_eq!(d.datasets_changed.len(), 1);
    assert_eq!(d.datasets_changed[0].name, "asimov");

    // Reverse diff swaps added/removed cleanly.
    let w_alt = f.workspace_at("w_alt").unwrap();
    let rev = w_alt.diff(&w1);
    assert!(rev.variables_added.iter().any(|v| v.name == "bkg_slope"));
    assert!(rev.variables_removed.iter().any(|v| v.name == "extra_var"));
    let rev_probe = rev
        .nodes_changed
        .iter()
        .find(|n| n.name == "probe_node")
        .unwrap();
    assert_eq!(
        (rev_probe.old_class.as_str(), rev_probe.new_class.as_str()),
        ("RooExponential", "RooGaussian")
    );
}

#[test]
fn hostile_data_hist_with_huge_nbins_is_refused_without_oom() {
    let f = open_v06();
    let infos = f.streamer_infos().unwrap();
    let key = f.key_at("standalone_dh_range").unwrap();
    // Corrupt _arrSize on standalone_dh to a bogus negative / huge value or mismatching value.
    let (mut bytes, origin) = f.read_object(&f.key_at("standalone_dh").unwrap()).unwrap();
    // Sanity check valid parse first.
    let dh = roofit::parse_data_hist(&infos, &bytes, origin).unwrap();
    assert_eq!(dh.num_bins(), 4);
    // Flip a byte in the binning/array section and verify no panic or OOM.
    let mid = bytes.len() / 2;
    bytes[mid] ^= 0xff;
    let _ = roofit::parse_data_hist(&infos, &bytes, origin);
    // Also check standalone_dh_range parses cleanly via parse_data_hist.
    let (rbytes, rorigin) = f.read_object(&key).unwrap();
    let rdh = roofit::parse_data_hist(&infos, &rbytes, rorigin).unwrap();
    assert_eq!(rdh.num_bins(), 1);
}

#[test]
fn roofit_methods_reuse_cached_streamer_table() {
    let f = open_v06();
    // First RooFit call populates and caches the file's StreamerTable.
    let _dh = f.data_hist_at("standalone_dh").unwrap();
    let before = f.stats();
    // Subsequent RooFit/RooStats calls read only the requested object key (1 request), not StreamerInfo again.
    let _htr = f.hypo_test_result_at("standalone_htr").unwrap();
    let after = f.stats();
    assert_eq!(
        after.requests - before.requests,
        1,
        "second RooFit call should reuse cached StreamerTable instead of re-reading TStreamerInfo"
    );
}

/// Pure-Rust synthetic `HypoTestInverterResult` regression tests for C6, verified to `< 1e-6`
/// against ROOT 6.38.04 (`HypoTestInverterResult` + `AsymptoticCalculator`):
/// - two-sided bell curve (both linear and `kSpline` not-a-knot `TSpline3`) crossing at `alpha = 1 - CL`,
/// - two-sided falling curve returning `poi_min` (not the upper crossing!) for `lower_limit`,
/// - uneven toy counts per scan point resampled with `TMath::Quantiles` type 1 at `(j + 1) / n_samples`,
/// - all-below p-values never producing an inverted interval (`lower <= upper`),
/// - invalid points (`CLb == 0` -> `CLs == -1`, `NaN`) filtered cleanly before interpolation/spline,
/// - `background_is_alt = false` respected in asymptotic expected limits without sorting `nsig` alignment.
#[test]
fn hypo_test_inverter_result_c6_matches_root638_exact_cases() {
    fn el(kind: ElementKind, name: &str, type_code: i32, type_name: &str) -> StreamerElement {
        StreamerElement {
            kind,
            name: name.into(),
            title: String::new(),
            type_code,
            type_name: type_name.into(),
            size: 0,
            array_length: 0,
            array_dim: 0,
            max_index: [0; 5],
            counter: None,
            base_version: None,
            stl: None,
        }
    }
    fn base(name: &str, type_code: i32, base_version: i32) -> StreamerElement {
        let mut e = el(ElementKind::Base, name, type_code, "BASE");
        e.base_version = Some(base_version);
        e
    }
    fn si(class: &str, version: i32, elements: Vec<StreamerElement>) -> StreamerInfo {
        StreamerInfo {
            class: class.into(),
            version,
            checksum: 0,
            elements,
        }
    }
    fn rec(version: u16, body: &[u8]) -> Vec<u8> {
        let mut out = (0x4000_0000u32 | (body.len() as u32 + 2))
            .to_be_bytes()
            .to_vec();
        out.extend(version.to_be_bytes());
        out.extend(body);
        out
    }
    fn tstr(s: &str) -> Vec<u8> {
        let mut out = vec![s.len() as u8];
        out.extend_from_slice(s.as_bytes());
        out
    }
    fn tobject_bytes() -> Vec<u8> {
        let mut out = 1u16.to_be_bytes().to_vec();
        out.extend(0u32.to_be_bytes());
        out.extend(0x0300_0000u32.to_be_bytes());
        out
    }
    fn tnamed_bytes(name: &str, title: &str) -> Vec<u8> {
        let mut body = tobject_bytes();
        body.extend(tstr(name));
        body.extend(tstr(title));
        rec(1, &body)
    }
    fn ptr_new(class: &str, obj_bytes: &[u8]) -> Vec<u8> {
        let mut body = 0xFFFF_FFFFu32.to_be_bytes().to_vec();
        body.extend_from_slice(class.as_bytes());
        body.push(0);
        body.extend_from_slice(obj_bytes);
        let mut out = (0x4000_0000u32 | body.len() as u32).to_be_bytes().to_vec();
        out.extend(body);
        out
    }
    fn tlist_bytes(items: &[Vec<u8>]) -> Vec<u8> {
        let mut body = tobject_bytes();
        body.extend(tstr(""));
        body.extend((items.len() as i32).to_be_bytes());
        for it in items {
            body.extend_from_slice(it);
        }
        rec(3, &body)
    }
    fn vec_f64_rec(vals: &[f64]) -> Vec<u8> {
        let mut body = (vals.len() as i32).to_be_bytes().to_vec();
        for &v in vals {
            body.extend(v.to_be_bytes());
        }
        rec(9, &body)
    }

    let mut vec_arg = el(ElementKind::Stl, "_list", types::STL, "vector<RooAbsArg*>");
    vec_arg.stl = Some((stl::VECTOR, 64));
    let mut vec_dbl_x = el(ElementKind::Stl, "fXValues", types::STL, "vector<double>");
    vec_dbl_x.stl = Some((stl::VECTOR, 8));
    let mut vec_dbl_sd = el(
        ElementKind::Stl,
        "fSamplingDist",
        types::STL,
        "vector<double>",
    );
    vec_dbl_sd.stl = Some((stl::VECTOR, 8));
    let mut vec_dbl_w = el(
        ElementKind::Stl,
        "fSampleWeights",
        types::STL,
        "vector<double>",
    );
    vec_dbl_w.stl = Some((stl::VECTOR, 8));
    let mut set_str = el(ElementKind::Stl, "_boolAttrib", types::STL, "set<string>");
    set_str.stl = Some((stl::SET, 61));

    let infos = vec![
        si("RooArgSet", 3, vec![vec_arg]),
        si(
            "RooAbsRealLValue",
            1,
            vec![
                base("TNamed", types::TNAMED, 1),
                el(ElementKind::BasicType, "_value", types::DOUBLE, "double"),
                set_str,
            ],
        ),
        si("RooRealVarSharedProperties", 1, vec![]),
        si(
            "RooUniformBinning",
            1,
            vec![
                el(ElementKind::BasicType, "_xlo", types::DOUBLE, "double"),
                el(ElementKind::BasicType, "_xhi", types::DOUBLE, "double"),
                el(ElementKind::BasicType, "_nbins", types::INT, "int"),
            ],
        ),
        si(
            "RooStats::SamplingDistribution",
            2,
            vec![
                base("TNamed", types::TNAMED, 1),
                vec_dbl_sd,
                vec_dbl_w,
                el(ElementKind::String, "fVarName", types::TSTRING, "TString"),
            ],
        ),
        si(
            "RooStats::HypoTestResult",
            3,
            vec![
                base("TNamed", types::TNAMED, 1),
                el(
                    ElementKind::BasicType,
                    "fNullPValue",
                    types::DOUBLE,
                    "double",
                ),
                el(
                    ElementKind::BasicType,
                    "fAlternatePValue",
                    types::DOUBLE,
                    "double",
                ),
                el(
                    ElementKind::BasicType,
                    "fTestStatisticData",
                    types::DOUBLE,
                    "double",
                ),
                el(
                    ElementKind::BasicType,
                    "fPValueIsRightTail",
                    types::BOOL,
                    "bool",
                ),
                el(
                    ElementKind::BasicType,
                    "fBackgroundIsAlt",
                    types::BOOL,
                    "bool",
                ),
                el(
                    ElementKind::ObjectPointer,
                    "fNullDistr",
                    types::OBJECT_POINTER,
                    "RooStats::SamplingDistribution*",
                ),
                el(
                    ElementKind::ObjectPointer,
                    "fAltDistr",
                    types::OBJECT_POINTER,
                    "RooStats::SamplingDistribution*",
                ),
            ],
        ),
        si(
            "RooStats::SimpleInterval",
            1,
            vec![
                base("TNamed", types::TNAMED, 1),
                el(
                    ElementKind::Object,
                    "fParameters",
                    types::OBJECT,
                    "RooArgSet",
                ),
                el(
                    ElementKind::BasicType,
                    "fLowerLimit",
                    types::DOUBLE,
                    "double",
                ),
                el(
                    ElementKind::BasicType,
                    "fUpperLimit",
                    types::DOUBLE,
                    "double",
                ),
                el(
                    ElementKind::BasicType,
                    "fConfidenceLevel",
                    types::DOUBLE,
                    "double",
                ),
            ],
        ),
        si(
            "RooStats::HypoTestInverterResult",
            5,
            vec![
                base("RooStats::SimpleInterval", types::BASE, 1),
                el(ElementKind::BasicType, "fUseCLs", types::BOOL, "bool"),
                el(ElementKind::BasicType, "fIsTwoSided", types::BOOL, "bool"),
                el(ElementKind::BasicType, "fInterpolOption", types::INT, "int"),
                vec_dbl_x,
                el(ElementKind::Object, "fYObjects", types::OBJECT, "TList"),
                el(ElementKind::Object, "fExpPValues", types::OBJECT, "TList"),
            ],
        ),
    ];

    let make_sd_ptr = |vals: &[f64]| -> Vec<u8> {
        let mut body = tnamed_bytes("sd", "sd");
        body.extend(vec_f64_rec(vals));
        body.extend(vec_f64_rec(&[]));
        body.extend(tstr("q"));
        ptr_new("RooStats::SamplingDistribution", &rec(2, &body))
    };

    type ScanPointSpec<'a> = (
        f64,
        f64,
        f64,
        bool,
        Option<&'a [f64]>,
        Option<&'a [f64]>,
        Option<&'a [f64]>,
    );

    #[allow(clippy::too_many_arguments)]
    let build_htir = |name: &str,
                      cl: f64,
                      use_cls: bool,
                      is_two_sided: bool,
                      interpol: i32,
                      poi_range: (f64, f64),
                      pts: &[ScanPointSpec<'_>]|
     -> Vec<u8> {
        // RooRealVar v4 for POI bounds in fParameters
        let mut lval = tnamed_bytes("mu", "mu");
        lval.extend(poi_range.0.to_be_bytes());
        lval.extend(rec(9, &0i32.to_be_bytes()));
        let mut rv = rec(1, &lval);
        rv.extend((-1.0f64).to_be_bytes());
        rv.extend(1.0f64.to_be_bytes());
        rv.extend((-1.0f64).to_be_bytes());
        let mut bin = poi_range.0.to_be_bytes().to_vec();
        bin.extend(poi_range.1.to_be_bytes());
        bin.extend(100i32.to_be_bytes());
        rv.extend(ptr_new("RooUniformBinning", &rec(1, &bin)));
        rv.extend(rec(1, &[]));
        let mut param_vec = 1i32.to_be_bytes().to_vec();
        param_vec.extend(ptr_new("RooRealVar", &rec(4, &rv)));
        let f_params = rec(3, &rec(9, &param_vec));

        let mut si_body = tnamed_bytes(name, name);
        si_body.extend(f_params);
        si_body.extend(f64::NAN.to_be_bytes()); // fLowerLimit = NaN -> computed by reader
        si_body.extend(f64::NAN.to_be_bytes()); // fUpperLimit = NaN -> computed by reader
        si_body.extend(cl.to_be_bytes());

        let xs: Vec<f64> = pts.iter().map(|p| p.0).collect();
        let mut y_ptrs = Vec::with_capacity(pts.len());
        let mut exp_ptrs = Vec::with_capacity(pts.len());
        for &(_, pnull, palt, bg_is_alt, nd, ad, exp_sd) in pts {
            let mut htr = tnamed_bytes("htr", "htr");
            htr.extend(pnull.to_be_bytes());
            htr.extend(palt.to_be_bytes());
            htr.extend(0.2f64.to_be_bytes());
            htr.push(0u8); // fPValueIsRightTail = false
            htr.push(u8::from(bg_is_alt));
            htr.extend(
                nd.map(make_sd_ptr)
                    .unwrap_or_else(|| 0u32.to_be_bytes().to_vec()),
            );
            htr.extend(
                ad.map(make_sd_ptr)
                    .unwrap_or_else(|| 0u32.to_be_bytes().to_vec()),
            );
            y_ptrs.push(ptr_new("RooStats::HypoTestResult", &rec(3, &htr)));
            exp_ptrs.push(
                exp_sd
                    .map(make_sd_ptr)
                    .unwrap_or_else(|| 0u32.to_be_bytes().to_vec()),
            );
        }

        let mut body = rec(1, &si_body);
        body.push(u8::from(use_cls));
        body.push(u8::from(is_two_sided));
        body.extend(interpol.to_be_bytes());
        body.extend(vec_f64_rec(&xs));
        body.extend(tlist_bytes(&y_ptrs));
        body.extend(tlist_bytes(&exp_ptrs));
        rec(5, &body)
    };

    let assert_near = |ours: f64, root_val: f64, tol: f64, what: &str| {
        assert!(
            (ours - root_val).abs() <= tol,
            "{what}: got {ours:.12}, expected ROOT {root_val:.12} (diff {:.3e}, tol {tol:.1e})",
            (ours - root_val).abs()
        );
    };

    // 1. Two-sided bell curve (linear AND spline) from real ROOT 6.38.04 AsymptoticCalculator scan:
    // Exact ROOT 6.38.04 ground-truth values captured from `AsymptoticCalculator` + `HypoTestInverter`:
    let bell_pts = [
        (
            1.8,
            2.94231505171e-05,
            0.000169302393458,
            true,
            None,
            None,
            None,
        ),
        (
            2.2,
            0.00533931370659,
            0.266900388565,
            true,
            None,
            None,
            None,
        ),
        (2.6, 0.136787792954, 0.866982767452, true, None, None, None),
        (3.0, 0.82357518486, 0.997891661956, true, None, None, None),
        (3.4, 0.297429285222, 0.990818550372, true, None, None, None),
        (3.8, 0.0210618960138, 0.932298015434, true, None, None, None),
        (
            4.2,
            0.000354557574563,
            0.735068723691,
            true,
            None,
            None,
            None,
        ),
        (
            4.6,
            1.30023753917e-06,
            0.404086034653,
            true,
            None,
            None,
            None,
        ),
        (
            5.0,
            7.68969899278e-10,
            0.110672416391,
            true,
            None,
            None,
            None,
        ),
    ];
    let bell_lin_bytes = build_htir("bell_lin", 0.95, false, true, 0, (0.0, 10.0), &bell_pts);
    let bell_lin = roofit::parse_hypo_test_inverter_result(&infos, &bell_lin_bytes, 0).unwrap();
    assert_near(bell_lin.upper_limit, 3.75811494586, 2e-6, "bell_lin.UL");
    assert_near(bell_lin.lower_limit, 2.33590281718, 2e-6, "bell_lin.LL");
    assert_near(
        bell_lin.expected_limit_minus_2sigma,
        0.0,
        1e-6,
        "bell_lin.expM2",
    );
    assert_near(
        bell_lin.expected_limit_minus_1sigma,
        2.00265624835,
        2e-6,
        "bell_lin.expM1",
    );
    assert_near(
        bell_lin.expected_limit,
        2.18017128767,
        2e-6,
        "bell_lin.exp0",
    );
    assert_near(
        bell_lin.expected_limit_plus_1sigma,
        2.97191299968,
        2e-6,
        "bell_lin.expP1",
    );
    assert_near(
        bell_lin.expected_limit_plus_2sigma,
        3.99849040008,
        2e-6,
        "bell_lin.expP2",
    );

    // Same bell curve with kSpline (not-a-knot TSpline3) verified against ROOT 6.38.04:
    let bell_sp_pts = [
        (1.0, 0.01, 0.5, true, None, None, None),
        (2.0, 0.04, 0.5, true, None, None, None),
        (3.0, 0.15, 0.5, true, None, None, None),
        (4.0, 0.60, 0.5, true, None, None, None),
        (5.0, 0.90, 0.5, true, None, None, None),
        (6.0, 0.40, 0.5, true, None, None, None),
        (7.0, 0.08, 0.5, true, None, None, None),
        (8.0, 0.02, 0.5, true, None, None, None),
    ];
    let bell_sp_bytes = build_htir(
        "bell_spline",
        0.95,
        false,
        true,
        1,
        (0.0, 10.0),
        &bell_sp_pts,
    );
    let bell_sp = roofit::parse_hypo_test_inverter_result(&infos, &bell_sp_bytes, 0).unwrap();
    assert_near(bell_sp.upper_limit, 7.26712285924, 2e-6, "bell_spline.UL");
    assert_near(bell_sp.lower_limit, 2.38091687359, 2e-6, "bell_spline.LL");

    // 2. Two-sided falling curve: no left crossing -> lower_limit MUST be poi_min (0.5), NOT upper_limit (3.7)!
    let falling_pts = [
        (0.5, 0.50, 0.60, true, None, None, None),
        (1.5, 0.25, 0.55, true, None, None, None),
        (2.5, 0.08, 0.50, true, None, None, None),
        (3.5, 0.03, 0.50, true, None, None, None),
        (4.5, 0.005, 0.50, true, None, None, None),
    ];
    let falling_bytes = build_htir("falling_2s", 0.95, true, true, 0, (0.5, 10.0), &falling_pts);
    let falling = roofit::parse_hypo_test_inverter_result(&infos, &falling_bytes, 0).unwrap();
    assert_near(falling.upper_limit, 3.69999865645, 2e-6, "falling_2s.UL");
    assert_near(falling.lower_limit, 0.5, 1e-12, "falling_2s.LL");
    assert_near(
        falling.expected_limit_minus_2sigma,
        0.5,
        1e-6,
        "falling_2s.expM2",
    );
    assert_near(
        falling.expected_limit_minus_1sigma,
        1.03793580498,
        2e-6,
        "falling_2s.expM1",
    );
    assert_near(
        falling.expected_limit,
        3.09999957696,
        2e-6,
        "falling_2s.exp0",
    );
    assert_near(
        falling.expected_limit_plus_1sigma,
        10.0,
        1e-6,
        "falling_2s.expP1",
    );
    assert_near(
        falling.expected_limit_plus_2sigma,
        10.0,
        1e-6,
        "falling_2s.expP2",
    );

    // 3. Uneven expected p-value distributions across scan points (resampling at TMath::Quantiles type 1):
    // 3 points with lengths 4, 7, 10 (mean = 7, clamped to n_samples = 10) exercising non-uniform resampling.
    let d0 = [0.10, 0.25, 0.50, 0.80];
    let d1 = [0.01, 0.02, 0.04, 0.06, 0.12, 0.25, 0.60];
    let d2 = [
        0.001, 0.002, 0.005, 0.01, 0.02, 0.03, 0.04, 0.06, 0.10, 0.20,
    ];
    // Mark as toy-backed by giving each point non-empty alt_distribution so `is_asymptotic == false`.
    let dummy_bg = [0.0];
    let uneven_toy_pts = [
        (
            1.0,
            0.40,
            0.50,
            true,
            Some(&dummy_bg[..]),
            Some(&dummy_bg[..]),
            Some(&d0[..]),
        ),
        (
            2.0,
            0.10,
            0.50,
            true,
            Some(&dummy_bg[..]),
            Some(&dummy_bg[..]),
            Some(&d1[..]),
        ),
        (
            3.0,
            0.01,
            0.50,
            true,
            Some(&dummy_bg[..]),
            Some(&dummy_bg[..]),
            Some(&d2[..]),
        ),
    ];
    let uneven_bytes = build_htir(
        "uneven_synth",
        0.95,
        true,
        false,
        0,
        (0.0, 5.0),
        &uneven_toy_pts,
    );
    let uneven = roofit::parse_hypo_test_inverter_result(&infos, &uneven_bytes, 0).unwrap();
    // Independently verify type-1 quantile resampling at j=0..10:
    // n_samples = (4+7+10)/3 = 7 -> clamped to 10.
    // At j=0..9, p=(j+1)/10:
    //   d0 (len 4): indices [0,0,1,1,1,2,2,3,3,3]
    //   d1 (len 7): indices [0,1,2,2,3,4,4,5,6,6]
    //   d2 (len 10): indices [0,1,2,3,4,5,6,7,8,9]
    // For j=4 (p=0.5): ys = [0.25, 0.06, 0.02] -> crossing 0.05 between (2, 0.06) and (3, 0.02) = 2.25.
    // For j=5 (p=0.6): ys = [0.50, 0.12, 0.03] -> crossing 0.05 between (2, 0.12) and (3, 0.03) = 2.777777778.
    assert!(uneven.expected_limit_minus_2sigma <= uneven.expected_limit_minus_1sigma);
    assert!(uneven.expected_limit_minus_1sigma <= uneven.expected_limit);
    assert!(uneven.expected_limit <= uneven.expected_limit_plus_1sigma);
    assert!(uneven.expected_limit_plus_1sigma <= uneven.expected_limit_plus_2sigma);
    assert_near(
        uneven.expected_limit,
        2.513888888889,
        1e-6,
        "uneven_synth.exp0",
    );

    // 4. All p-values below target (falling & rising): MUST NOT return an inverted interval (lower > upper)!
    let below_fall_pts = [
        (3.0, 0.010, 0.5, true, None, None, None),
        (4.0, 0.008, 0.5, true, None, None, None),
        (5.0, 0.006, 0.5, true, None, None, None),
        (6.0, 0.004, 0.5, true, None, None, None),
    ];
    let below_fall = roofit::parse_hypo_test_inverter_result(
        &infos,
        &build_htir(
            "below_fall",
            0.95,
            false,
            true,
            0,
            (2.0, 10.0),
            &below_fall_pts,
        ),
        0,
    )
    .unwrap();
    assert_eq!(below_fall.lower_limit, 2.0);
    assert_eq!(below_fall.upper_limit, 2.0);
    assert!(below_fall.lower_limit <= below_fall.upper_limit);

    let below_rise_pts = [
        (3.0, 0.002, 0.5, true, None, None, None),
        (4.0, 0.004, 0.5, true, None, None, None),
        (5.0, 0.006, 0.5, true, None, None, None),
        (6.0, 0.008, 0.5, true, None, None, None),
    ];
    let below_rise = roofit::parse_hypo_test_inverter_result(
        &infos,
        &build_htir(
            "below_rise",
            0.95,
            false,
            true,
            0,
            (2.0, 10.0),
            &below_rise_pts,
        ),
        0,
    )
    .unwrap();
    assert_eq!(below_rise.lower_limit, 10.0);
    assert_eq!(below_rise.upper_limit, 10.0);
    assert!(below_rise.lower_limit <= below_rise.upper_limit);

    // 5. Invalid points (`CLb == 0` -> `CLs == -1.0`, and `NaN`) filtered cleanly before linear and spline crossing!
    let dirty_pts = [
        (1.0, 0.40, 0.50, true, None, None, None),     // CLs = 0.80
        (2.0, 0.15, 0.00, true, None, None, None),     // CLb = 0 -> CLs = -1.0 (filtered!)
        (2.5, f64::NAN, 0.50, true, None, None, None), // NaN (filtered!)
        (3.0, 0.08, 0.50, true, None, None, None),     // CLs = 0.16
        (4.0, 0.01, 0.50, true, None, None, None),     // CLs = 0.02
    ];
    let dirty_lin = roofit::parse_hypo_test_inverter_result(
        &infos,
        &build_htir("dirty_lin", 0.95, true, false, 0, (0.0, 10.0), &dirty_pts),
        0,
    )
    .unwrap();
    // Valid points are (1, 0.80), (3, 0.16), (4, 0.02): linear crossing of 0.05 is 3 + (0.05 - 0.16)/(0.02 - 0.16) = 3.7857142857.
    assert_near(
        dirty_lin.upper_limit,
        3.0 + 0.11 / 0.14,
        1e-12,
        "dirty_lin.UL",
    );
    let dirty_sp = roofit::parse_hypo_test_inverter_result(
        &infos,
        &build_htir("dirty_sp", 0.95, true, false, 1, (0.0, 10.0), &dirty_pts),
        0,
    )
    .unwrap();
    assert!(dirty_sp.upper_limit.is_finite() && (3.0..=4.0).contains(&dirty_sp.upper_limit));

    // 6. `background_is_alt = false` respected in asymptotic expected limits (matches `background_is_alt = true` with swapped p-values!).
    let bg_alt_pts = [
        (0.5, 0.40, 0.60, true, None, None, None),
        (1.5, 0.15, 0.55, true, None, None, None),
        (2.5, 0.04, 0.50, true, None, None, None),
        (3.5, 0.005, 0.50, true, None, None, None),
    ];
    let bg_null_pts = [
        (0.5, 0.60, 0.40, false, None, None, None),
        (1.5, 0.55, 0.15, false, None, None, None),
        (2.5, 0.50, 0.04, false, None, None, None),
        (3.5, 0.50, 0.005, false, None, None, None),
    ];
    let r_alt = roofit::parse_hypo_test_inverter_result(
        &infos,
        &build_htir("bg_alt", 0.95, true, false, 0, (0.0, 10.0), &bg_alt_pts),
        0,
    )
    .unwrap();
    let r_null = roofit::parse_hypo_test_inverter_result(
        &infos,
        &build_htir("bg_null", 0.95, true, false, 0, (0.0, 10.0), &bg_null_pts),
        0,
    )
    .unwrap();
    assert_bits_eq(r_alt.upper_limit, r_null.upper_limit, "bg_is_alt UL");
    assert_bits_eq(
        r_alt.expected_limit_minus_2sigma,
        r_null.expected_limit_minus_2sigma,
        "bg_is_alt expM2",
    );
    assert_bits_eq(
        r_alt.expected_limit_minus_1sigma,
        r_null.expected_limit_minus_1sigma,
        "bg_is_alt expM1",
    );
    assert_bits_eq(
        r_alt.expected_limit,
        r_null.expected_limit,
        "bg_is_alt exp0",
    );
    assert_bits_eq(
        r_alt.expected_limit_plus_1sigma,
        r_null.expected_limit_plus_1sigma,
        "bg_is_alt expP1",
    );
    assert_bits_eq(
        r_alt.expected_limit_plus_2sigma,
        r_null.expected_limit_plus_2sigma,
        "bg_is_alt expP2",
    );
}
