# RooFit, CMS Combine, and RooStats Extraction

`hep-root` extracts RooFit, CMS Combine (`FitDiagnostics`, `text2workspace.py`), and RooStats objects directly from ROOT files without installing ROOT, PyROOT, or CMSSW, and without evaluating any C++ code.

## Supported Objects

- **`RooFitResult`** (`fit_result`, `fit_result_at`): status, covariance quality (`covQual`), minimum NLL, EDM, invalid NLL evaluations, status history (`MIGRAD`, `HESSE`, ...), constant/initial/final `RooRealVar` parameters, correlation and covariance matrices, and global correlations.
- **`RooArgSet` & `RooArgList`** (`variables`, `variables_at`; e.g., `nuisances_prefit`, `norm_fit_s`): each `RooRealVar`'s name, title, value, symmetric/asymmetric errors, bounds, and constant flag.
- **`RooDataHist`** (`data_hist`, `data_hist_at`, or `workspace.data_hist("data_obs")`): continuous uniform/variable axes and `RooCategory` axes, per-bin weights/contents, `sumw2`, asymmetric errors, bin volumes, `bin_errors()`, and ROOT-compatible Kahan `sum_entries`.
- **`RooDataSet`** (`data_set`, `data_set_at`, or `workspace.data_set(name)`): typed column arrays (`DataColumn::Real` as `f64`, `DataColumn::Category` as `i32` with state labels) and event weights/errors extracted from both `RooVectorDataStore` and `RooTreeDataStore` (external `RooTreeDataStore_*` tree keys and inline embedded `TBasket`s).
- **`RooHistPdf` & `RooFormulaVar`** (`hist_pdf_at`, `formula_var_at`, or on `Workspace`): underlying `RooDataHist` template + interpolation order / normalization flags, and formula expression strings + dependent/server lists.
- **`RooStats`** (`model_config_at`, `hypo_test_result_at`, `hypo_test_inverter_result_at`, or on `Workspace`):
  - `ModelConfig`: PDF, prior PDF, data, proto-data, snapshot, and resolved POI / nuisance / observable / global observable lists.
  - `HypoTestResult`: null/alt p-values & errors, test statistic data, `cl_s()`, `cl_b()`, `cls_b()`, and optional `SamplingDistribution`s.
  - `HypoTestInverterResult`: scan points, confidence level, observed upper/lower limits & errors, and expected median + ±1σ/±2σ bands matching ROOT 6.38.
- **`RooWorkspace` & `Workspace::diff`** (`workspace_at`, `ws_a.diff(&ws_b)`): complete inventory of nodes, variables, categories, datasets, embedded datasets, snapshots, named sets, formulas, `RooHistPdf`s, and `RooStats` objects, plus structured diffs across workspaces.

## Example

```rust
use hep_root::{LocalFile, RootFile};

fn main() -> Result<(), hep_root::Error> {
    let file = RootFile::open(LocalFile::open("tests/vectors/roofit_v06.root")?)?;
    let ws = file.workspace_at("w")?;
    let ws_alt = file.workspace_at("w_alt")?;

    let data_obs = ws.data_hist("data_obs").expect("binned data_obs template");
    assert!(!data_obs.weights.is_empty());

    let diff = ws.diff(&ws_alt);
    assert!(!diff.is_empty());

    let inv = file.hypo_test_inverter_result_at("standalone_htir_asym")?;
    assert!(inv.upper_limit.is_finite());
    Ok(())
}
```

## Memory & Stack Safety

Every RooFit/RooStats object is parsed member by member from the file's cached `TStreamerInfo` records (`streamer_table`) with exact byte-count checks and strict memory budgets (~64 bytes per input byte plus 1 MiB, including back-reference DAG extraction budgets to prevent pointer-amplification bombs).

Because real CMS Combine workspaces can have deeply nested cyclic object graphs (3,247+ levels), `fit_result`, `variables`, `workspace`, and standalone RooFit/RooStats parsers execute on a dedicated worker thread with a 161 MiB reserved stack (only touched pages are committed).

All extracted values are verified against PyROOT 6.38 in [`tests/vectors/compare_roofit_with_root.py`](../tests/vectors/compare_roofit_with_root.py) (`roofit-6.34.root`, `roofit-6.38.root`, and `roofit_v06.root`: 21 objects, 6,079 values, 0 differences).
