# RooFit, CMS Combine, and RooStats Extraction

`hep-root` reads RooFit, CMS Combine (`FitDiagnostics`, `text2workspace.py`), and RooStats objects directly from ROOT files without ROOT, PyROOT, or CMSSW, and without compiling or evaluating C++ expressions.

## Supported objects

- **`RooFitResult`** (`fit_result`, `fit_result_at`): minimizer status, covariance quality (`covQual`), minimum NLL, EDM, invalid NLL evaluation count, status history (`MIGRAD`, `HESSE`, ...), constant/initial/final `RooRealVar` parameters, correlation and covariance matrices, and global correlations (class versions 4 and 5, ROOT 5.22–6.38).
- **`RooArgSet` and `RooArgList`** (`variables`, `variables_at`, e.g. `nuisances_prefit`, `norm_fit_s`): each `RooRealVar`'s name, title, value, symmetric and asymmetric errors, bounds, and constant flag.
- **`RooDataHist`** (`data_hist`, `data_hist_at`, or `workspace.data_hist(name)`): uniform, variable, and range continuous axes, `RooCategory` axes, per-bin weights, `sumw2`, asymmetric errors, bin volumes, `bin_errors()`, and Kahan-summed `sum_entries` matching ROOT.
- **`RooDataSet`** (`data_set`, `data_set_at`, or `workspace.data_set(name)`): typed observable columns (`DataColumn::Real` as `f64`, `DataColumn::Category` as `i32` with state labels) and event weights/errors extracted from `RooVectorDataStore` and `RooTreeDataStore` (both external `RooTreeDataStore_*` tree keys and inline embedded baskets). `RooCompositeDataStore` entry counts are reported in workspace dataset inventories, while full column extraction is currently limited to vector and tree stores.
- **`RooHistPdf` and `RooFormulaVar`** (`hist_pdf_at`, `formula_var_at`, or on `Workspace`): embedded `RooDataHist` template, interpolation order, normalization flags, and formula expression strings with dependent and server lists.
- **`RooStats`** (`model_config_at`, `hypo_test_result_at`, `hypo_test_inverter_result_at`, or on `Workspace`):
  - `ModelConfig`: PDF, prior PDF, data, proto-data, snapshot, and resolved POI, nuisance, observable, and global observable lists.
  - `HypoTestResult`: null and alternate p-values and errors, observed test statistic, `cl_s()`, `cl_b()`, `cls_b()`, and optional `SamplingDistribution`s.
  - `HypoTestInverterResult`: scan points, confidence level, observed upper/lower limits and errors, and asymptotic or toy expected median and ±1σ/±2σ bands matching ROOT 6.38.
- **`RooWorkspace` and `Workspace::diff`** (`workspace_at`, `ws_a.diff(&ws_b)`): inventory of owned nodes, variables, categories, datasets, embedded datasets, snapshots, named sets, formulas, `RooHistPdf`s, and `RooStats` objects, plus structured comparison between two workspaces.

## Example

```rust,no_run
use hep_root::{LocalFile, RootFile};

fn main() -> Result<(), hep_root::Error> {
    let file = RootFile::open(LocalFile::open("workspace.root")?)?;
    let ws = file.workspace_at("w")?;

    if let Some(data_obs) = ws.data_hist("data_obs") {
        println!("data_obs: {} bins, sumEntries = {:.3}", data_obs.num_bins(), data_obs.sum_entries);
    }
    if let Some(inv) = ws.hypo_test_inverter_result("limit") {
        println!("observed limit = {:.4}, expected median = {:.4}", inv.upper_limit, inv.expected_limit);
    }

    let other = RootFile::open(LocalFile::open("workspace_v2.root")?)?;
    let diff = ws.diff(&other.workspace_at("w")?);
    println!("changed variables: {}", diff.variables_changed.len());
    Ok(())
}
```

## Streamer caching, memory bounds, and stack depth

Objects are decoded member by member using the file's `TStreamerInfo` records (`RootFile::streamer_table`), which are parsed and indexed once per opened `RootFile` and reused across subsequent RooFit/RooStats calls. Classes whose `Streamer` ROOT writes by hand (`RooRealVar`, `RooLinkedList`, `RooCategory`, `RooRefArray`, `RooWorkspace::CodeRepo`, `RooAbsBinning`, `RooBinning`, `TBasket`) are handled explicitly; unknown class versions or element kinds return `Error::Unsupported`.

Allocations are bounded by a per-buffer memory budget (~64 bytes per input byte plus 1 MiB), including a back-reference extraction budget to prevent cyclic or shared-pointer graphs from expanding unboundedly.

Production CMS Combine workspaces can contain deeply nested pointer graphs (over 3,200 levels in public benchmark workspaces), which exceed typical 2–8 MiB thread stacks in unoptimized builds. `members` therefore runs shallow graphs (up to 16 nested levels) completely inline with zero thread overhead and hops on demand to scoped 16 MiB worker stacks every 512 levels (capped at 10,000 pointer-graph levels and 256 pure by-value nesting levels).

Extracted values are verified against PyROOT 6.38 via [`tests/vectors/compare_roofit_with_root.py`](../tests/vectors/compare_roofit_with_root.py) across `roofit-6.34.root`, `roofit-6.38.root`, and `roofit_v06.root` (21 objects, 6,079 values, 0 differences).
