//! RooFit and RooStats objects as CMS Combine and ROOT write them:
//!
//! - fit results (`RooFitResult`, the `fit_s` and `fit_b` keys of a `FitDiagnostics` file),
//! - sets and lists of variables (`RooArgSet`, `RooArgList` keys such as `nuisances_prefit` and `norm_fit_s`),
//! - binned datasets (`RooDataHist` with uniform, variable, or range binnings, weights, sumw2, errors, and bin volumes),
//! - unbinned datasets (`RooDataSet` from both `RooVectorDataStore` and inline/external `RooTreeDataStore`),
//! - histogram PDFs (`RooHistPdf`),
//! - formula functions (`RooFormulaVar`),
//! - RooStats results (`RooStats::ModelConfig`, `RooStats::HypoTestResult`, `RooStats::HypoTestInverterResult`), and
//! - full `RooWorkspace` extraction plus structural and numerical diffing (`Workspace::diff`).
//!
//! Every object is read whole, member by member as the file's streamer infos describe it (`RootFile::streamer_infos`),
//! and must end exactly at its byte count; the RooFit classes whose `Streamer` is written by hand (`RooRealVar`,
//! `RooLinkedList`, `RooCategory`, `RooRefArray`, ...) are read as that `Streamer` reads them. A class, version or
//! member kind this reader does not know is `Error::Unsupported` naming it, so a workspace is either listed whole or
//! refused. Fit results of class version 4 and 5 (ROOT 5.22 to 6.38) are read; older ones are refused. What one
//! buffer can make the reader allocate is bounded by its length, whatever the streamer infos say (the bound is in
//! the `members` module: about 64 bytes per byte plus 1 MiB).
//!
//! Objects that point to one another are read where they are first met, so the reader recurses as deep as a
//! workspace's graph of pdfs and variables (3,247 levels in the deepest public Combine workspace seen). The
//! streamer engine in `members` stays 100% inline for shallow objects and hops lazily onto dedicated 16 MiB
//! reader threads only when nesting exceeds the inline threshold, so calls are stack-safe even from a 512 KiB
//! thread without spawning threads for shallow objects. `RootFile` methods reuse the file's cached
//! [`crate::members::StreamerTable`] (`RootFile::streamer_table`) across calls, so the `TStreamerInfo` record
//! is read and indexed at most once per opened file.

use std::collections::{HashMap, HashSet};

use crate::cursor::Cursor;
use crate::error::{Error, Result};
use crate::file::{Key, RootFile};
use crate::members::{kind_of, Infos, Object, Reader, Value};
use crate::source::ByteSource;
use crate::special::normal_quantile_c;
use crate::streamer_info::StreamerInfo;
use crate::tree::Tree;

/// Upper bound on generated axis bin count for a single `RooDataHist` axis when `_arrSize` is not tighter.
const MAX_AXIS_BINS: usize = 10_000_000;

/// Upper bound on limit-distribution samples built when computing `HypoTestInverterResult` expected bands.
const MAX_LIMIT_DIST_SAMPLES: usize = 100_000;

/// Extraction memory budget mirroring `members.rs` (`BUDGET_PER_BYTE = 64`, `BUDGET_FLOOR = 1 MiB`),
/// preventing ROOT pointer back-reference DAG amplification from turning a tiny buffer into an OOM.
struct ExtractBudget {
    remaining: usize,
}

impl ExtractBudget {
    fn for_buffer(len: usize) -> Self {
        ExtractBudget {
            remaining: len.saturating_mul(64).saturating_add(1 << 20),
        }
    }

    fn charge(&mut self, bytes: usize, what: &str) -> Result<()> {
        match self.remaining.checked_sub(bytes) {
            Some(left) => {
                self.remaining = left;
                Ok(())
            }
            None => Err(Error::format(
                0,
                format!("{what}: extracted data exceeds memory budget (possible back-reference amplification)"),
            )),
        }
    }

    fn charge_n(&mut self, count: usize, elem_size: usize, what: &str) -> Result<()> {
        self.charge(count.saturating_mul(elem_size), what)
    }

    fn clone_str(&mut self, s: &str, what: &str) -> Result<String> {
        self.charge(s.len(), what)?;
        Ok(s.to_owned())
    }

    fn clone_f64_slice(&mut self, slice: &[f64], what: &str) -> Result<Vec<f64>> {
        self.charge_n(slice.len(), std::mem::size_of::<f64>(), what)?;
        Ok(slice.to_vec())
    }

    fn clone_strings(&mut self, slice: &[String], what: &str) -> Result<Vec<String>> {
        let mut total = slice.len().saturating_mul(std::mem::size_of::<String>());
        for s in slice {
            total = total.saturating_add(s.len());
        }
        self.charge(total, what)?;
        Ok(slice.to_vec())
    }
}

/// A `RooRealVar`: its value, errors, range and whether it is constant.
#[derive(Debug, Clone, PartialEq)]
pub struct Variable {
    pub name: String,
    pub title: String,
    /// `getVal()`: the value stored with it (`_value`).
    pub value: f64,
    /// `getError()`: the error (`_error`), 0 when none was set.
    pub error: f64,
    /// `hasError()`: whether an error was set (`_error` is not negative).
    pub has_error: bool,
    /// `getAsymErrorLo()`, `getAsymErrorHi()`: the asymmetric errors (`_asymErrLo`, `_asymErrHi`), 0 for a side that
    /// was not set (the low error is not positive, the high error not negative, when set).
    pub error_low: f64,
    pub error_high: f64,
    /// `hasAsymError()`: whether asymmetric errors were set (both sides).
    pub has_asym_error: bool,
    /// `getMin()`, `getMax()`: the bounds of its default binning (`-1e30`, `1e30` or infinite when unbounded, as
    /// the writing ROOT had it).
    pub min: f64,
    pub max: f64,
    /// `isConstant()`: its `Constant` attribute.
    pub constant: bool,
}

/// A `RooFitResult`.
#[derive(Debug, Clone, PartialEq)]
pub struct FitResult {
    pub name: String,
    pub title: String,
    /// `status()`: the minimiser's status (0 when the fit converged).
    pub status: i32,
    /// `covQual()`: the covariance matrix quality (3 for a full, accurate matrix; -1 when not known).
    pub covariance_quality: i32,
    /// `minNll()`, `edm()`.
    pub min_nll: f64,
    pub edm: f64,
    /// `numInvalidNLL()`: NLL evaluations that were not valid.
    pub invalid_nll: i32,
    /// `statusLabelHistory()`, `statusCodeHistory()`: each step of the fit (`MIGRAD`, `HESSE`, ...) and its status.
    pub status_history: Vec<(String, i32)>,
    /// `constPars()`, `floatParsInit()`, `floatParsFinal()`.
    pub constant_parameters: Vec<Variable>,
    pub initial_parameters: Vec<Variable>,
    pub final_parameters: Vec<Variable>,
    /// `correlationMatrix()` and `covarianceMatrix()`: one row per final parameter, in their order, row by row
    /// (`n * n` values); empty when the fit kept no matrix.
    pub correlation: Vec<f64>,
    pub covariance: Vec<f64>,
    /// `globalCorr()`: one value per final parameter; empty when none was kept.
    pub global_correlations: Vec<f64>,
}

impl FitResult {
    /// The final parameter `name`.
    pub fn parameter(&self, name: &str) -> Option<&Variable> {
        self.final_parameters.iter().find(|v| v.name == name)
    }

    /// The correlation of final parameters `a` and `b` (`correlation(a, b)`); `None` when either is not a floating
    /// parameter or no matrix was kept.
    pub fn correlation_between(&self, a: &str, b: &str) -> Option<f64> {
        let n = self.final_parameters.len();
        let i = self.final_parameters.iter().position(|v| v.name == a)?;
        let j = self.final_parameters.iter().position(|v| v.name == b)?;
        self.correlation.get(i * n + j).copied()
    }
}

/// An object owned by a workspace: its class, name and title.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Node {
    pub class_name: String,
    pub name: String,
    pub title: String,
}

/// A `RooCategory` of a workspace.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Category {
    pub name: String,
    pub title: String,
    /// Its states (label, index) in the order they were defined.
    pub states: Vec<(String, i32)>,
    /// The index of its current state.
    pub index: i32,
}

/// A dataset of a workspace (`RooDataSet`, `RooDataHist`, ...).
#[derive(Debug, Clone, PartialEq)]
pub struct Dataset {
    pub class_name: String,
    pub name: String,
    pub title: String,
    /// `numEntries()`, the entries of its data store (one per bin of a `RooDataHist`). `None` when the file keeps
    /// them elsewhere: a `RooTreeDataStore` whose tree ROOT 6 writes as a key of its own beside the workspace
    /// (`tree`), whose entries `RootFile::workspace` and `workspace_at` read when that key is in the workspace's
    /// directory, or a `RooCompositeDataStore` of such stores.
    pub entries: Option<u64>,
    /// The name of the key of the tree holding a `RooTreeDataStore`'s entries, when its record does not
    /// (`RooTreeDataStore_<name>_<title>`, spaces and dashes of the title made underscores).
    pub tree: Option<String>,
    /// `sumEntries()`, as ROOT 6.34 and 6.38 compute it on reading the dataset, with the same bits:
    ///
    /// - a `RooDataHist`: the sum of its bin weights (`_wgt`), with ROOT's compensated (Kahan) sum in bin order;
    ///   `None` unless the file holds one weight per bin and every variable's bins can be counted (a `RooRealVar`
    ///   with a uniform or variable binning, or a `RooCategory`), as ROOT recounts them on reading;
    /// - a `RooDataSet` in a vector store: the sum of weights the store saved (`_sumWeight`), which ROOT returns as
    ///   it reads it;
    /// - a `RooDataSet` in a tree store without a weight variable: its entries, when they are known (`entries`),
    ///   since ROOT converts the store to a vector store as it reads it (as long as vector storage is its default,
    ///   as it is unless a program changes it), adding a weight of 1 per entry.
    ///
    /// `None` for anything else: a tree store with a weight variable, a composite store, another class.
    pub sum_entries: Option<f64>,
    /// The name of the weight variable of a `RooDataSet`'s vector or tree store (`_wgtVar`); `None` when it has
    /// none, or for another class or store.
    pub weight_variable: Option<String>,
}

/// A named set of a workspace, or a snapshot: its name and the names of its members.
#[derive(Debug, Clone, PartialEq)]
pub struct NamedSet {
    pub name: String,
    pub members: Vec<String>,
    /// The variables of a snapshot (with the values it saved); empty for a named set.
    pub variables: Vec<Variable>,
}

/// One axis of a `RooDataHist`: either a real observable with its binning or a category.
#[derive(Debug, Clone, PartialEq)]
pub enum DataHistAxis {
    Real {
        name: String,
        title: String,
        bins: usize,
        min: f64,
        max: f64,
        edges: Vec<f64>,
        uniform: bool,
    },
    Category {
        name: String,
        title: String,
        states: Vec<(String, i32)>,
    },
}

impl DataHistAxis {
    /// The observable name of this axis.
    pub fn name(&self) -> &str {
        match self {
            DataHistAxis::Real { name, .. } | DataHistAxis::Category { name, .. } => name,
        }
    }

    /// Number of bins (or category states) along this axis.
    pub fn len(&self) -> usize {
        match self {
            DataHistAxis::Real { bins, .. } => *bins,
            DataHistAxis::Category { states, .. } => states.len(),
        }
    }

    /// Whether this axis has zero bins / states.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// A `RooDataHist`: binned RooFit dataset with axes, bin weights, sumw2, errors, and volumes.
#[derive(Debug, Clone, PartialEq)]
pub struct DataHist {
    pub name: String,
    pub title: String,
    pub axes: Vec<DataHistAxis>,
    /// Per-bin weights (`_wgt`) in RooFit's linear bin index order.
    pub weights: Vec<f64>,
    /// Per-bin sum of squared weights (`_sumw2`); empty when not stored (unweighted unit fills).
    pub sumw2: Vec<f64>,
    /// Per-bin explicit low errors (`_errLo`); empty when not stored.
    pub errors_low: Vec<f64>,
    /// Per-bin explicit high errors (`_errHi`); empty when not stored.
    pub errors_high: Vec<f64>,
    /// Per-bin volumes (`_binv`); empty when not stored.
    pub bin_volumes: Vec<f64>,
    /// `sumEntries()`: compensated Kahan sum of `weights`.
    pub sum_entries: f64,
}

impl DataHist {
    /// Total number of bins (`numEntries()`).
    pub fn num_bins(&self) -> usize {
        self.weights.len()
    }

    /// Per-bin symmetric weight errors matching `RooDataHist::weightError(RooAbsData::SumW2)`:
    /// `sqrt(sumw2[i])` when `sumw2` is stored, else `sqrt(weights[i])` (standard Poisson `sqrt(N)` error).
    pub fn bin_errors(&self) -> Vec<f64> {
        if self.sumw2.len() == self.weights.len() {
            self.sumw2
                .iter()
                .map(|&w2| if w2 > 0.0 { w2.sqrt() } else { 0.0 })
                .collect()
        } else {
            self.weights
                .iter()
                .map(|&w| if w > 0.0 { w.sqrt() } else { 0.0 })
                .collect()
        }
    }
}

/// One observable column of a `RooDataSet`.
#[derive(Debug, Clone, PartialEq)]
pub enum DataColumn {
    Real {
        name: String,
        title: String,
        values: Vec<f64>,
    },
    Category {
        name: String,
        title: String,
        states: Vec<(String, i32)>,
        indices: Vec<i32>,
    },
}

impl DataColumn {
    /// The observable name of this column.
    pub fn name(&self) -> &str {
        match self {
            DataColumn::Real { name, .. } | DataColumn::Category { name, .. } => name,
        }
    }
}

/// A `RooDataSet` with extracted observable column arrays and optional event weights/errors.
#[derive(Debug, Clone, PartialEq)]
pub struct DataSetData {
    pub name: String,
    pub title: String,
    /// Underlying data store class (`"RooVectorDataStore"`, `"RooTreeDataStore"`, `"RooCompositeDataStore"`, ...).
    pub store_class: String,
    /// Number of entries (`numEntries()`).
    pub entries: u64,
    /// Sum of weights (`sumEntries()`), when available.
    pub sum_entries: Option<f64>,
    /// Name of the weight variable (`_wgtVar`), if weighted.
    pub weight_variable: Option<String>,
    /// Observable columns in dataset order (excluding the weight variable).
    pub columns: Vec<DataColumn>,
    /// Per-entry weights when the dataset is weighted.
    pub weights: Option<Vec<f64>>,
    /// Per-entry low weight errors (`RooDataSet::weightError(lo, hi, SumW2)`), when error storage is enabled.
    pub weight_errors_low: Option<Vec<f64>>,
    /// Per-entry high weight errors (`RooDataSet::weightError(lo, hi, SumW2)`), when error storage is enabled.
    pub weight_errors_high: Option<Vec<f64>>,
}

impl DataSetData {
    /// Find an observable column by name.
    pub fn column(&self, name: &str) -> Option<&DataColumn> {
        self.columns.iter().find(|c| c.name() == name)
    }

    /// Borrow a real observable column's values by name.
    pub fn real_column(&self, name: &str) -> Option<&[f64]> {
        match self.column(name)? {
            DataColumn::Real { values, .. } => Some(values.as_slice()),
            _ => None,
        }
    }

    /// Borrow a category observable column's `(states, indices)` by name.
    #[allow(clippy::type_complexity)]
    pub fn category_column(&self, name: &str) -> Option<(&[(String, i32)], &[i32])> {
        match self.column(name)? {
            DataColumn::Category {
                states, indices, ..
            } => Some((states.as_slice(), indices.as_slice())),
            _ => None,
        }
    }
}

/// A `RooHistPdf`: histogram-based probability density function.
#[derive(Debug, Clone, PartialEq)]
pub struct HistPdf {
    pub name: String,
    pub title: String,
    pub data_hist: DataHist,
    pub interpolation_order: i32,
    pub unit_norm: bool,
    pub cdf_boundaries: bool,
    pub pdf_observables: Vec<String>,
    pub hist_observables: Vec<String>,
}

/// A `RooFormulaVar`: formula-defined real-valued function of RooFit objects.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FormulaVar {
    pub name: String,
    pub title: String,
    /// Formula expression (`_formExpr`, falling back to `fTitle` if `_formExpr` is empty).
    pub expression: String,
    /// Ordered list of formula arguments (`_actualVars`).
    pub dependents: Vec<String>,
    /// Upstream RooFit servers (`_serverList` from `RooAbsArg`).
    pub servers: Vec<String>,
}

/// A `RooStats::ModelConfig`: statistical model specification referencing workspace components.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelConfig {
    pub name: String,
    pub title: String,
    pub pdf_name: String,
    pub prior_pdf_name: String,
    pub data_name: String,
    pub proto_data_name: String,
    pub snapshot_name: String,
    pub poi_set: String,
    pub nuisance_set: String,
    pub observables_set: String,
    pub global_observables_set: String,
    pub conditional_observables_set: String,
    pub constraint_parameters_set: String,
    pub external_constraints_set: String,
    /// Resolved POI names from the enclosing `Workspace`'s `named_sets` (empty when read standalone).
    pub poi: Vec<String>,
    /// Resolved nuisance parameter names from the enclosing `Workspace`'s `named_sets`.
    pub nuisance_parameters: Vec<String>,
    /// Resolved observable names from the enclosing `Workspace`'s `named_sets`.
    pub observables: Vec<String>,
    /// Resolved global observable names from the enclosing `Workspace`'s `named_sets`.
    pub global_observables: Vec<String>,
}

/// A `RooStats::SamplingDistribution`: test-statistic or p-value sample distribution.
#[derive(Debug, Clone, PartialEq)]
pub struct SamplingDistribution {
    pub name: String,
    pub title: String,
    pub var_name: String,
    pub values: Vec<f64>,
    pub weights: Vec<f64>,
}

/// A `RooStats::HypoTestResult`: result of a single hypothesis test.
#[derive(Debug, Clone, PartialEq)]
pub struct HypoTestResult {
    pub name: String,
    pub title: String,
    pub null_pvalue: f64,
    pub alternate_pvalue: f64,
    pub null_pvalue_error: f64,
    pub alternate_pvalue_error: f64,
    pub test_statistic_data: f64,
    pub pvalue_is_right_tail: bool,
    pub background_is_alt: bool,
    pub null_distribution: Option<SamplingDistribution>,
    pub alt_distribution: Option<SamplingDistribution>,
}

impl HypoTestResult {
    /// `CLb()`: confidence level of the background-only hypothesis.
    pub fn cl_b(&self) -> f64 {
        if !self.background_is_alt {
            self.null_pvalue
        } else {
            self.alternate_pvalue
        }
    }

    /// `CLsplusb()`: confidence level of the signal+background hypothesis.
    pub fn cls_b(&self) -> f64 {
        if !self.background_is_alt {
            self.alternate_pvalue
        } else {
            self.null_pvalue
        }
    }

    /// `CLs()`: `CLsplusb() / CLb()`, or `-1.0` when `CLb() == 0.0` (matching ROOT).
    pub fn cl_s(&self) -> f64 {
        let clb = self.cl_b();
        if clb == 0.0 {
            -1.0
        } else {
            self.cls_b() / clb
        }
    }
}

/// One scanned parameter point in a `RooStats::HypoTestInverterResult`.
#[derive(Debug, Clone, PartialEq)]
pub struct HypoTestInverterPoint {
    pub x: f64,
    pub result: HypoTestResult,
    pub expected_pvalues: Option<SamplingDistribution>,
}

/// A `RooStats::HypoTestInverterResult`: hypothesis-test scan with observed and expected limits.
#[derive(Debug, Clone, PartialEq)]
pub struct HypoTestInverterResult {
    pub name: String,
    pub title: String,
    pub confidence_level: f64,
    pub use_cls: bool,
    pub is_two_sided: bool,
    pub upper_limit: f64,
    pub upper_limit_error: f64,
    pub lower_limit: f64,
    pub lower_limit_error: f64,
    pub points: Vec<HypoTestInverterPoint>,
    /// Median expected limit (`GetExpectedUpperLimit(0)`).
    pub expected_limit: f64,
    /// Expected limit at -2 sigma (`GetExpectedUpperLimit(-2)`).
    pub expected_limit_minus_2sigma: f64,
    /// Expected limit at -1 sigma (`GetExpectedUpperLimit(-1)`).
    pub expected_limit_minus_1sigma: f64,
    /// Expected limit at +1 sigma (`GetExpectedUpperLimit(+1)`).
    pub expected_limit_plus_1sigma: f64,
    /// Expected limit at +2 sigma (`GetExpectedUpperLimit(+2)`).
    pub expected_limit_plus_2sigma: f64,
}

/// Difference in a single `RooRealVar` between two workspaces.
#[derive(Debug, Clone, PartialEq)]
pub struct VariableDiff {
    pub name: String,
    pub old: Variable,
    pub new: Variable,
    pub value_changed: bool,
    pub error_changed: bool,
    pub range_changed: bool,
    pub constant_changed: bool,
}

/// Difference in a single `RooCategory` between two workspaces.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CategoryDiff {
    pub name: String,
    pub old: Category,
    pub new: Category,
    pub states_changed: bool,
    pub index_changed: bool,
}

/// Difference in a node's class name between two workspaces.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NodeDiff {
    pub name: String,
    pub old_class: String,
    pub new_class: String,
}

/// Difference in a dataset between two workspaces.
#[derive(Debug, Clone, PartialEq)]
pub struct DatasetDiff {
    pub name: String,
    pub old: Dataset,
    pub new: Dataset,
}

/// Difference in a snapshot between two workspaces.
#[derive(Debug, Clone, PartialEq)]
pub struct SnapshotDiff {
    pub name: String,
    pub members_added: Vec<String>,
    pub members_removed: Vec<String>,
    pub variables_changed: Vec<VariableDiff>,
}

/// Structural and numerical diff between two `RooWorkspace`s (`Workspace::diff`).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct WorkspaceDiff {
    pub variables_added: Vec<Variable>,
    pub variables_removed: Vec<Variable>,
    pub variables_changed: Vec<VariableDiff>,
    pub categories_added: Vec<Category>,
    pub categories_removed: Vec<Category>,
    pub categories_changed: Vec<CategoryDiff>,
    pub nodes_added: Vec<Node>,
    pub nodes_removed: Vec<Node>,
    pub nodes_changed: Vec<NodeDiff>,
    pub datasets_added: Vec<Dataset>,
    pub datasets_removed: Vec<Dataset>,
    pub datasets_changed: Vec<DatasetDiff>,
    pub snapshots_added: Vec<NamedSet>,
    pub snapshots_removed: Vec<NamedSet>,
    pub snapshots_changed: Vec<SnapshotDiff>,
}

impl WorkspaceDiff {
    /// Whether the two workspaces have no differences across variables, categories, nodes, datasets, or snapshots.
    pub fn is_empty(&self) -> bool {
        self.variables_added.is_empty()
            && self.variables_removed.is_empty()
            && self.variables_changed.is_empty()
            && self.categories_added.is_empty()
            && self.categories_removed.is_empty()
            && self.categories_changed.is_empty()
            && self.nodes_added.is_empty()
            && self.nodes_removed.is_empty()
            && self.nodes_changed.is_empty()
            && self.datasets_added.is_empty()
            && self.datasets_removed.is_empty()
            && self.datasets_changed.is_empty()
            && self.snapshots_added.is_empty()
            && self.snapshots_removed.is_empty()
            && self.snapshots_changed.is_empty()
    }
}

/// What a `RooWorkspace` holds.
#[derive(Debug, Clone, PartialEq)]
pub struct Workspace {
    pub name: String,
    pub title: String,
    /// Every pdf, function, variable and category it owns, in its order.
    pub nodes: Vec<Node>,
    /// Its `RooRealVar`s.
    pub variables: Vec<Variable>,
    /// Its `RooCategory`s.
    pub categories: Vec<Category>,
    /// Its datasets, and the datasets embedded in it (`embeddedData`).
    pub datasets: Vec<Dataset>,
    pub embedded_datasets: Vec<Dataset>,
    pub snapshots: Vec<NamedSet>,
    pub named_sets: Vec<NamedSet>,
    /// Other objects stored in it (`allGenericObjects`: a `ModelConfig`, ...).
    pub generic_objects: Vec<Node>,
    /// Extracted `RooDataHist` payloads from the workspace's data list.
    pub data_hists: Vec<DataHist>,
    /// Extracted `RooDataSet` payloads from the workspace's data list.
    pub data_sets: Vec<DataSetData>,
    /// Extracted `RooHistPdf` nodes owned by the workspace.
    pub hist_pdfs: Vec<HistPdf>,
    /// Extracted `RooFormulaVar` nodes owned by the workspace.
    pub formulas: Vec<FormulaVar>,
    /// Extracted `RooStats::ModelConfig` generic objects (with named sets resolved).
    pub model_configs: Vec<ModelConfig>,
    /// Extracted `RooStats::HypoTestResult` generic objects.
    pub hypo_test_results: Vec<HypoTestResult>,
    /// Extracted `RooStats::HypoTestInverterResult` generic objects.
    pub hypo_test_inverter_results: Vec<HypoTestInverterResult>,
}

impl Workspace {
    /// The class of the object `name` in the workspace (a node, a dataset or a generic object), as
    /// `RooWorkspace::obj` finds it; `None` when it has none.
    pub fn class_of(&self, name: &str) -> Option<&str> {
        let datasets = self
            .datasets
            .iter()
            .chain(&self.embedded_datasets)
            .map(|d| (&d.name, &d.class_name));
        let nodes = self
            .nodes
            .iter()
            .chain(&self.generic_objects)
            .map(|n| (&n.name, &n.class_name));
        nodes
            .chain(datasets)
            .find(|(n, _)| *n == name)
            .map(|(_, c)| c.as_str())
    }

    /// The variable `name`.
    pub fn variable(&self, name: &str) -> Option<&Variable> {
        self.variables.iter().find(|v| v.name == name)
    }

    /// The `RooDataHist` `name`.
    pub fn data_hist(&self, name: &str) -> Option<&DataHist> {
        self.data_hists.iter().find(|d| d.name == name)
    }

    /// The `RooDataSet` `name`.
    pub fn data_set(&self, name: &str) -> Option<&DataSetData> {
        self.data_sets.iter().find(|d| d.name == name)
    }

    /// The `RooHistPdf` `name`.
    pub fn hist_pdf(&self, name: &str) -> Option<&HistPdf> {
        self.hist_pdfs.iter().find(|p| p.name == name)
    }

    /// The `RooFormulaVar` `name`.
    pub fn formula(&self, name: &str) -> Option<&FormulaVar> {
        self.formulas.iter().find(|f| f.name == name)
    }

    /// The `RooStats::ModelConfig` `name`.
    pub fn model_config(&self, name: &str) -> Option<&ModelConfig> {
        self.model_configs.iter().find(|m| m.name == name)
    }

    /// The `RooStats::HypoTestResult` `name`.
    pub fn hypo_test_result(&self, name: &str) -> Option<&HypoTestResult> {
        self.hypo_test_results.iter().find(|r| r.name == name)
    }

    /// The `RooStats::HypoTestInverterResult` `name`.
    pub fn hypo_test_inverter_result(&self, name: &str) -> Option<&HypoTestInverterResult> {
        self.hypo_test_inverter_results
            .iter()
            .find(|r| r.name == name)
    }

    /// Compare `self` (old/baseline) against `other` (new/modified) across variables, categories,
    /// nodes, datasets, and snapshots.
    pub fn diff(&self, other: &Workspace) -> WorkspaceDiff {
        let mut out = WorkspaceDiff::default();

        // Variables
        let old_vars: HashMap<&str, &Variable> = self
            .variables
            .iter()
            .map(|v| (v.name.as_str(), v))
            .collect();
        let new_vars: HashMap<&str, &Variable> = other
            .variables
            .iter()
            .map(|v| (v.name.as_str(), v))
            .collect();
        for v in &other.variables {
            if !old_vars.contains_key(v.name.as_str()) {
                out.variables_added.push(v.clone());
            }
        }
        for v in &self.variables {
            match new_vars.get(v.name.as_str()) {
                None => out.variables_removed.push(v.clone()),
                Some(nv) => {
                    if let Some(d) = diff_variable(v, nv) {
                        out.variables_changed.push(d);
                    }
                }
            }
        }

        // Categories
        let old_cats: HashMap<&str, &Category> = self
            .categories
            .iter()
            .map(|c| (c.name.as_str(), c))
            .collect();
        let new_cats: HashMap<&str, &Category> = other
            .categories
            .iter()
            .map(|c| (c.name.as_str(), c))
            .collect();
        for c in &other.categories {
            if !old_cats.contains_key(c.name.as_str()) {
                out.categories_added.push(c.clone());
            }
        }
        for c in &self.categories {
            match new_cats.get(c.name.as_str()) {
                None => out.categories_removed.push(c.clone()),
                Some(nc) => {
                    let states_changed = c.states != nc.states;
                    let index_changed = c.index != nc.index;
                    if states_changed || index_changed {
                        out.categories_changed.push(CategoryDiff {
                            name: c.name.clone(),
                            old: c.clone(),
                            new: (*nc).clone(),
                            states_changed,
                            index_changed,
                        });
                    }
                }
            }
        }

        // Nodes
        let old_nodes: HashMap<&str, &Node> =
            self.nodes.iter().map(|n| (n.name.as_str(), n)).collect();
        let new_nodes: HashMap<&str, &Node> =
            other.nodes.iter().map(|n| (n.name.as_str(), n)).collect();
        for n in &other.nodes {
            if !old_nodes.contains_key(n.name.as_str()) {
                out.nodes_added.push(n.clone());
            }
        }
        for n in &self.nodes {
            match new_nodes.get(n.name.as_str()) {
                None => out.nodes_removed.push(n.clone()),
                Some(nn) if n.class_name != nn.class_name => {
                    out.nodes_changed.push(NodeDiff {
                        name: n.name.clone(),
                        old_class: n.class_name.clone(),
                        new_class: nn.class_name.clone(),
                    });
                }
                Some(_) => {}
            }
        }

        // Datasets (compare both metadata and extracted DataHist / DataSetData payloads)
        let old_ds: HashMap<&str, &Dataset> =
            self.datasets.iter().map(|d| (d.name.as_str(), d)).collect();
        let new_ds: HashMap<&str, &Dataset> = other
            .datasets
            .iter()
            .map(|d| (d.name.as_str(), d))
            .collect();
        for d in &other.datasets {
            if !old_ds.contains_key(d.name.as_str()) {
                out.datasets_added.push(d.clone());
            }
        }
        for d in &self.datasets {
            match new_ds.get(d.name.as_str()) {
                None => out.datasets_removed.push(d.clone()),
                Some(nd) => {
                    let meta_changed = d.class_name != nd.class_name
                        || d.entries != nd.entries
                        || !opt_float_eq(d.sum_entries, nd.sum_entries)
                        || d.weight_variable != nd.weight_variable;
                    let dh_changed = match (self.data_hist(&d.name), other.data_hist(&d.name)) {
                        (Some(a), Some(b)) => !data_hist_eq(a, b),
                        (None, None) => false,
                        _ => true,
                    };
                    let ds_changed = match (self.data_set(&d.name), other.data_set(&d.name)) {
                        (Some(a), Some(b)) => !data_set_eq(a, b),
                        (None, None) => false,
                        _ => true,
                    };
                    if meta_changed || dh_changed || ds_changed {
                        out.datasets_changed.push(DatasetDiff {
                            name: d.name.clone(),
                            old: d.clone(),
                            new: (*nd).clone(),
                        });
                    }
                }
            }
        }

        // Snapshots
        let old_snaps: HashMap<&str, &NamedSet> = self
            .snapshots
            .iter()
            .map(|s| (s.name.as_str(), s))
            .collect();
        let new_snaps: HashMap<&str, &NamedSet> = other
            .snapshots
            .iter()
            .map(|s| (s.name.as_str(), s))
            .collect();
        for s in &other.snapshots {
            if !old_snaps.contains_key(s.name.as_str()) {
                out.snapshots_added.push(s.clone());
            }
        }
        for s in &self.snapshots {
            match new_snaps.get(s.name.as_str()) {
                None => out.snapshots_removed.push(s.clone()),
                Some(ns) => {
                    let old_m: HashSet<&str> = s.members.iter().map(String::as_str).collect();
                    let new_m: HashSet<&str> = ns.members.iter().map(String::as_str).collect();
                    let members_added: Vec<String> = ns
                        .members
                        .iter()
                        .filter(|m| !old_m.contains(m.as_str()))
                        .cloned()
                        .collect();
                    let members_removed: Vec<String> = s
                        .members
                        .iter()
                        .filter(|m| !new_m.contains(m.as_str()))
                        .cloned()
                        .collect();
                    let new_sv: HashMap<&str, &Variable> =
                        ns.variables.iter().map(|v| (v.name.as_str(), v)).collect();
                    let mut variables_changed = Vec::new();
                    for v in &s.variables {
                        if let Some(nv) = new_sv.get(v.name.as_str()) {
                            if let Some(d) = diff_variable(v, nv) {
                                variables_changed.push(d);
                            }
                        }
                    }
                    if !members_added.is_empty()
                        || !members_removed.is_empty()
                        || !variables_changed.is_empty()
                    {
                        out.snapshots_changed.push(SnapshotDiff {
                            name: s.name.clone(),
                            members_added,
                            members_removed,
                            variables_changed,
                        });
                    }
                }
            }
        }

        out
    }
}

fn float_eq(a: f64, b: f64) -> bool {
    (a.is_nan() && b.is_nan()) || (a == 0.0 && b == 0.0) || a.to_bits() == b.to_bits()
}

fn opt_float_eq(a: Option<f64>, b: Option<f64>) -> bool {
    match (a, b) {
        (None, None) => true,
        (Some(x), Some(y)) => float_eq(x, y),
        _ => false,
    }
}

fn slice_float_eq(a: &[f64], b: &[f64]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(&x, &y)| float_eq(x, y))
}

fn opt_vec_float_eq(a: &Option<Vec<f64>>, b: &Option<Vec<f64>>) -> bool {
    match (a, b) {
        (None, None) => true,
        (Some(x), Some(y)) => slice_float_eq(x, y),
        _ => false,
    }
}

fn data_hist_eq(a: &DataHist, b: &DataHist) -> bool {
    a.name == b.name
        && a.axes.len() == b.axes.len()
        && a.axes.iter().zip(&b.axes).all(|(x, y)| match (x, y) {
            (
                DataHistAxis::Real {
                    name: n1,
                    bins: b1,
                    min: lo1,
                    max: hi1,
                    edges: e1,
                    uniform: u1,
                    ..
                },
                DataHistAxis::Real {
                    name: n2,
                    bins: b2,
                    min: lo2,
                    max: hi2,
                    edges: e2,
                    uniform: u2,
                    ..
                },
            ) => {
                n1 == n2
                    && b1 == b2
                    && float_eq(*lo1, *lo2)
                    && float_eq(*hi1, *hi2)
                    && slice_float_eq(e1, e2)
                    && u1 == u2
            }
            (
                DataHistAxis::Category {
                    name: n1,
                    states: s1,
                    ..
                },
                DataHistAxis::Category {
                    name: n2,
                    states: s2,
                    ..
                },
            ) => n1 == n2 && s1 == s2,
            _ => false,
        })
        && slice_float_eq(&a.weights, &b.weights)
        && slice_float_eq(&a.sumw2, &b.sumw2)
        && slice_float_eq(&a.errors_low, &b.errors_low)
        && slice_float_eq(&a.errors_high, &b.errors_high)
        && slice_float_eq(&a.bin_volumes, &b.bin_volumes)
        && float_eq(a.sum_entries, b.sum_entries)
}

fn data_set_eq(a: &DataSetData, b: &DataSetData) -> bool {
    a.name == b.name
        && a.store_class == b.store_class
        && a.entries == b.entries
        && opt_float_eq(a.sum_entries, b.sum_entries)
        && a.weight_variable == b.weight_variable
        && opt_vec_float_eq(&a.weights, &b.weights)
        && opt_vec_float_eq(&a.weight_errors_low, &b.weight_errors_low)
        && opt_vec_float_eq(&a.weight_errors_high, &b.weight_errors_high)
        && a.columns.len() == b.columns.len()
        && a.columns.iter().zip(&b.columns).all(|(x, y)| match (x, y) {
            (
                DataColumn::Real {
                    name: n1,
                    values: v1,
                    ..
                },
                DataColumn::Real {
                    name: n2,
                    values: v2,
                    ..
                },
            ) => n1 == n2 && slice_float_eq(v1, v2),
            (
                DataColumn::Category {
                    name: n1,
                    states: s1,
                    indices: i1,
                    ..
                },
                DataColumn::Category {
                    name: n2,
                    states: s2,
                    indices: i2,
                    ..
                },
            ) => n1 == n2 && s1 == s2 && i1 == i2,
            _ => false,
        })
}

fn diff_variable(old: &Variable, new: &Variable) -> Option<VariableDiff> {
    let value_changed = !float_eq(old.value, new.value);
    let error_changed = !float_eq(old.error, new.error)
        || old.has_error != new.has_error
        || !float_eq(old.error_low, new.error_low)
        || !float_eq(old.error_high, new.error_high)
        || old.has_asym_error != new.has_asym_error;
    let range_changed = !float_eq(old.min, new.min) || !float_eq(old.max, new.max);
    let constant_changed = old.constant != new.constant;
    if value_changed || error_changed || range_changed || constant_changed {
        Some(VariableDiff {
            name: old.name.clone(),
            old: old.clone(),
            new: new.clone(),
            value_changed,
            error_changed,
            range_changed,
            constant_changed,
        })
    } else {
        None
    }
}

// ===========================================================================
// Low-level member extraction helpers
// ===========================================================================

/// The object of class `class` in a key's object bytes, and its reader.
fn read_top<'i>(
    infos: &'i Infos,
    class: &str,
    object: &[u8],
    origin: u64,
) -> Result<(Reader<'i>, usize)> {
    let mut c = Cursor::new(object, origin);
    let mut reader = Reader::new(infos, object.len());
    let index = reader.top(&mut c, class)?;
    if !c.at_end() {
        return Err(c.error(format!("{} bytes after the {class}", c.remaining())));
    }
    Ok((reader, index))
}

fn str_ref<'a>(o: &'a Object, name: &str) -> Result<&'a str> {
    match o.get(name) {
        Some(Value::Str(s)) => Ok(s.as_str()),
        other => Err(missing(o, name, other)),
    }
}

fn opt_str_ref<'a>(o: &'a Object, name: &str) -> Result<&'a str> {
    match o.get(name) {
        None => Ok(""),
        Some(Value::Str(s)) => Ok(s.as_str()),
        other => Err(missing(o, name, other)),
    }
}

fn charged_string(
    o: &Object,
    name: &str,
    budget: &mut ExtractBudget,
    what: &str,
) -> Result<String> {
    budget.clone_str(str_ref(o, name)?, what)
}

fn charged_opt_string(
    o: &Object,
    name: &str,
    budget: &mut ExtractBudget,
    what: &str,
) -> Result<String> {
    budget.clone_str(opt_str_ref(o, name)?, what)
}

fn float(o: &Object, name: &str) -> Result<f64> {
    match o.get(name) {
        Some(Value::Float(v)) => Ok(*v),
        other => Err(missing(o, name, other)),
    }
}

fn int(o: &Object, name: &str) -> Result<i64> {
    match o.get(name) {
        Some(Value::Int(v)) => Ok(*v),
        other => Err(missing(o, name, other)),
    }
}

fn boolean(o: &Object, name: &str) -> Result<bool> {
    match o.get(name) {
        Some(Value::Bool(v)) => Ok(*v),
        other => Err(missing(o, name, other)),
    }
}

fn charged_opt_doubles(
    o: &Object,
    name: &str,
    budget: &mut ExtractBudget,
    what: &str,
) -> Result<Vec<f64>> {
    match o.get(name) {
        None | Some(Value::Null) => Ok(Vec::new()),
        Some(Value::Doubles(v)) => budget.clone_f64_slice(v, what),
        other => Err(missing(o, name, other)),
    }
}

fn missing(o: &Object, name: &str, found: Option<&Value>) -> Error {
    match found {
        None => Error::Unsupported(format!("{} version {} without {name}", o.class, o.version)),
        Some(v) => Error::Unsupported(format!(
            "{} version {}: {name} is {}",
            o.class,
            o.version,
            kind_of(v)
        )),
    }
}

/// The objects of a `RooAbsCollection` (`RooArgSet`, `RooArgList`, `RooSetProxy`, `RooListProxy`, ...):
/// its `_list`, a `vector<RooAbsArg*>` (class version 3) or a `RooLinkedList` (1 and 2).
fn collection<'r>(r: &'r Reader, set: &'r Object) -> Result<Vec<&'r Object>> {
    let list = match set.get("_list") {
        Some(Value::Array(items)) => items,
        Some(Value::Object(list)) if list.class == "RooLinkedList" => match list.get("objects") {
            Some(Value::Array(items)) => items,
            _ => return Err(Error::Unsupported("RooLinkedList without objects".into())),
        },
        other => return Err(missing(set, "_list", other)),
    };
    linked(r, list, &set.class)
}

/// The objects behind a list of object pointers; a null pointer is an error.
fn linked<'r>(r: &'r Reader, items: &'r [Value], what: &str) -> Result<Vec<&'r Object>> {
    items
        .iter()
        .map(|v| {
            r.pointee(v, what)?
                .ok_or_else(|| Error::Unsupported(format!("{what} holds a null pointer")))
        })
        .collect()
}

/// The objects of a `RooLinkedList` member.
fn linked_list<'r>(r: &'r Reader, o: &'r Object, name: &str) -> Result<Vec<&'r Object>> {
    match o.get(name) {
        Some(Value::Object(list)) if list.class == "RooLinkedList" => match list.get("objects") {
            Some(Value::Array(items)) => linked(r, items, name),
            _ => Err(Error::Unsupported(format!("{name} without objects"))),
        },
        other => Err(missing(o, name, other)),
    }
}

/// A `TList` or `TObjArray` member's object pointers (allowing nulls, returned as `Option<&Object>`).
fn ptr_list<'r>(r: &'r Reader, o: &'r Object, name: &str) -> Result<Vec<Option<&'r Object>>> {
    let items = match o.get(name) {
        Some(Value::Object(list)) => match list.get("objects") {
            Some(Value::Array(items)) => items,
            other => return Err(missing(list, "objects", other)),
        },
        other => return Err(missing(o, name, other)),
    };
    items.iter().map(|v| r.pointee(v, name)).collect()
}

/// ROOT's `KahanSum<double, 1>`: compensated sum matching `RooDataHist::sumEntries()`.
fn kahan_sum(values: &[f64]) -> f64 {
    let (mut sum, mut carry) = (0.0f64, 0.0f64);
    for &x in values {
        let y = x - carry;
        let t = sum + y;
        carry = (t - sum) - y;
        sum = t;
    }
    0.0 + sum
}

// ===========================================================================
// Variable, FitResult, Category
// ===========================================================================

/// Extract `(min, max)` bounds of a `RooRealVar` without cloning its name/title.
fn variable_bounds(r: &Reader, v: &Object) -> Result<(f64, f64)> {
    match v.get("_binning") {
        None => Ok((float(v, "fitMin")?, float(v, "fitMax")?)),
        Some(binning) => match r.pointee(binning, "RooRealVar::_binning")? {
            None => Err(Error::Unsupported(format!(
                "RooRealVar {} without a binning",
                str_ref(v, "fName")?
            ))),
            Some(b) => match b.class.as_str() {
                "RooUniformBinning" | "RooBinning" => Ok((float(b, "_xlo")?, float(b, "_xhi")?)),
                "RooRangeBinning" => match b.get("_range") {
                    Some(Value::Doubles(range)) if range.len() == 2 => Ok((range[0], range[1])),
                    other => Err(missing(b, "_range", other)),
                },
                other => Err(Error::Unsupported(format!(
                    "RooRealVar {} with a {other}",
                    str_ref(v, "fName")?
                ))),
            },
        },
    }
}

/// A `RooRealVar` read as an object.
fn variable(r: &Reader, v: &Object, budget: &mut ExtractBudget) -> Result<Variable> {
    if v.class != "RooRealVar" {
        return Err(Error::Unsupported(format!(
            "{} {} where a RooRealVar is expected",
            v.class,
            str_ref(v, "fName").unwrap_or_default()
        )));
    }
    let (min, max) = variable_bounds(r, v)?;
    let constant = match v.get("_boolAttrib") {
        Some(Value::Array(attributes)) => attributes
            .iter()
            .any(|a| matches!(a, Value::Str(s) if s == "Constant")),
        other => return Err(missing(v, "_boolAttrib", other)),
    };
    let error = float(v, "_error")?;
    let (low, high) = (float(v, "_asymErrLo")?, float(v, "_asymErrHi")?);
    let raw_name = str_ref(v, "fName")?;
    let raw_title = str_ref(v, "fTitle")?;
    budget.charge(
        std::mem::size_of::<Variable>()
            .saturating_add(raw_name.len())
            .saturating_add(raw_title.len()),
        "RooRealVar",
    )?;
    Ok(Variable {
        name: raw_name.to_owned(),
        title: raw_title.to_owned(),
        value: float(v, "_value")?,
        // RooRealVar::getError, hasError, getAsymErrorLo, getAsymErrorHi, hasAsymError.
        error: if error >= 0.0 { error } else { 0.0 },
        has_error: error >= 0.0,
        error_low: if low <= 0.0 { low } else { 0.0 },
        error_high: if high >= 0.0 { high } else { 0.0 },
        has_asym_error: high >= 0.0 && low <= 0.0,
        min,
        max,
        constant,
    })
}

/// The variables of a `RooArgSet` or `RooArgList` pointer member (none for a null pointer).
fn variables_of(
    r: &Reader,
    o: &Object,
    name: &str,
    budget: &mut ExtractBudget,
) -> Result<Vec<Variable>> {
    match o.get(name) {
        Some(v) => match r.pointee(v, name)? {
            None => Ok(Vec::new()),
            Some(set) => collection(r, set)?
                .into_iter()
                .map(|v| variable(r, v, budget))
                .collect(),
        },
        None => Err(missing(o, name, None)),
    }
}

/// A `TMatrixTSym<double>` or `TVectorT<double>` pointer member's elements (none for a null pointer).
fn elements(r: &Reader, o: &Object, name: &str, budget: &mut ExtractBudget) -> Result<Vec<f64>> {
    match o.get(name) {
        Some(v) => match r.pointee(v, name)? {
            None => Ok(Vec::new()),
            Some(m) => match m.get("fElements") {
                Some(Value::Doubles(values)) => budget.clone_f64_slice(values, name),
                Some(Value::Null) => Ok(Vec::new()),
                other => Err(missing(m, "fElements", other)),
            },
        },
        None => Err(missing(o, name, None)),
    }
}

/// The `RooFitResult` in a key's object bytes (`RootFile::read_object`), with the file's streamer infos.
pub fn parse_fit_result(infos: &[StreamerInfo], object: &[u8], origin: u64) -> Result<FitResult> {
    let table = Infos::new(infos);
    parse_fit_result_with_table(&table, object, origin)
}

fn parse_fit_result_with_table(infos: &Infos, object: &[u8], origin: u64) -> Result<FitResult> {
    read_fit_result(infos, object, origin)
}

fn read_fit_result(infos: &Infos, object: &[u8], origin: u64) -> Result<FitResult> {
    let (r, top) = read_top(infos, "RooFitResult", object, origin)?;
    let mut budget = ExtractBudget::for_buffer(object.len());
    let o = r.object(top)?;
    if !(4..=5).contains(&o.version) {
        return Err(Error::Unsupported(format!(
            "RooFitResult version {}",
            o.version
        )));
    }
    let history = match o.get("_statusHistory") {
        None => Vec::new(),
        Some(Value::Array(steps)) => {
            budget.charge_n(
                steps.len(),
                std::mem::size_of::<(String, i32)>(),
                "RooFitResult::_statusHistory",
            )?;
            steps
                .iter()
                .map(|s| match s {
                    Value::Object(p) => Ok((
                        charged_string(p, "first", &mut budget, "RooFitResult::_statusHistory")?,
                        int(p, "second")? as i32,
                    )),
                    other => Err(Error::Unsupported(format!(
                        "RooFitResult::_statusHistory holds {}",
                        kind_of(other)
                    ))),
                })
                .collect::<Result<_>>()?
        }
        Some(other) => return Err(missing(o, "_statusHistory", Some(other))),
    };
    budget.charge(std::mem::size_of::<FitResult>(), "RooFitResult")?;
    let fit = FitResult {
        name: charged_string(o, "fName", &mut budget, "RooFitResult")?,
        title: charged_string(o, "fTitle", &mut budget, "RooFitResult")?,
        status: int(o, "_status")? as i32,
        covariance_quality: int(o, "_covQual")? as i32,
        min_nll: float(o, "_minNLL")?,
        edm: float(o, "_edm")?,
        invalid_nll: int(o, "_numBadNLL")? as i32,
        status_history: history,
        constant_parameters: variables_of(&r, o, "_constPars", &mut budget)?,
        initial_parameters: variables_of(&r, o, "_initPars", &mut budget)?,
        final_parameters: variables_of(&r, o, "_finalPars", &mut budget)?,
        correlation: elements(&r, o, "_CM", &mut budget)?,
        covariance: elements(&r, o, "_VM", &mut budget)?,
        global_correlations: elements(&r, o, "_GC", &mut budget)?,
    };
    let n = fit.final_parameters.len();
    let nn = n.checked_mul(n).ok_or_else(|| {
        Error::Unsupported(format!(
            "RooFitResult {}: {n} parameters overflow matrix size",
            fit.name
        ))
    })?;
    for (what, values, len) in [
        ("correlation", &fit.correlation, nn),
        ("covariance", &fit.covariance, nn),
        ("global correlations", &fit.global_correlations, n),
    ] {
        if !values.is_empty() && values.len() != len {
            return Err(Error::Unsupported(format!(
                "RooFitResult {}: {} {what} values for {n} parameters",
                fit.name,
                values.len()
            )));
        }
    }
    Ok(fit)
}

/// The `RooRealVar`s of the `RooArgSet` or `RooArgList` (`class`) in a key's object bytes, in its order.
pub fn parse_variables(
    infos: &[StreamerInfo],
    class: &str,
    object: &[u8],
    origin: u64,
) -> Result<Vec<Variable>> {
    let table = Infos::new(infos);
    parse_variables_with_table(&table, class, object, origin)
}

fn parse_variables_with_table(
    infos: &Infos,
    class: &str,
    object: &[u8],
    origin: u64,
) -> Result<Vec<Variable>> {
    read_variables(infos, class, object, origin)
}

fn read_variables(infos: &Infos, class: &str, object: &[u8], origin: u64) -> Result<Vec<Variable>> {
    if class != "RooArgSet" && class != "RooArgList" {
        return Err(Error::Unsupported(format!(
            "{class} is not a RooArgSet or RooArgList"
        )));
    }
    let (r, top) = read_top(infos, class, object, origin)?;
    let mut budget = ExtractBudget::for_buffer(object.len());
    let set = r.object(top)?;
    collection(&r, set)?
        .into_iter()
        .map(|v| variable(&r, v, &mut budget))
        .collect()
}

/// Borrow an object's name (`fName` or `_name`) without allocating.
fn node_name_str(o: &Object) -> &str {
    o.get_str("fName")
        .or_else(|| o.get_str("_name"))
        .unwrap_or("")
}

/// An object's class, name and title: `fName` and `fTitle` of a `TNamed`, `_name` of a collection; an object of
/// neither kind has an empty name and title (ROOT's `GetName` and `GetTitle` give its class's name and description,
/// which are not in the file).
fn charged_node(o: &Object, budget: &mut ExtractBudget, what: &str) -> Result<Node> {
    let class_name = o.class.as_str();
    let name = node_name_str(o);
    let title = o.get_str("fTitle").unwrap_or("");
    budget.charge(
        std::mem::size_of::<Node>()
            .saturating_add(class_name.len())
            .saturating_add(name.len())
            .saturating_add(title.len()),
        what,
    )?;
    Ok(Node {
        class_name: class_name.to_owned(),
        name: name.to_owned(),
        title: title.to_owned(),
    })
}

/// Count states of a `RooCategory` without allocating/cloning state labels (for `hist_sum`).
fn category_state_count(r: &Reader, o: &Object) -> Result<usize> {
    if let Some(Value::Array(pairs)) = o.get("_stateNames") {
        return Ok(pairs.len());
    }
    let types = match o.get("_types") {
        Some(Value::Object(array)) => match array.get("objects") {
            Some(Value::Array(items)) => linked(r, items, "RooAbsCategory::_types")?,
            _ => {
                return Err(Error::Unsupported(
                    "RooAbsCategory::_types without objects".into(),
                ))
            }
        },
        Some(Value::Array(items)) => linked(r, items, "RooAbsCategory::_types")?,
        other => return Err(missing(o, "_types", other)),
    };
    Ok(types.len())
}

/// The states of a `RooCategory` (or other `RooAbsCategory`): from `_stateNames` and `_insertionOrder` (class
/// version 3 and later of `RooAbsCategory`), else from the `RooCatType`s of `_types` (a `TObjArray` in version 1,
/// a `vector<RooCatType*>` in version 2) and `_value`.
fn category(r: &Reader, o: &Object, budget: &mut ExtractBudget) -> Result<Category> {
    let raw_name = str_ref(o, "fName")?;
    let raw_title = str_ref(o, "fTitle")?;
    budget.charge(
        std::mem::size_of::<Category>()
            .saturating_add(raw_name.len())
            .saturating_add(raw_title.len()),
        "RooCategory",
    )?;
    let name = raw_name.to_owned();
    let title = raw_title.to_owned();
    if let Some(Value::Array(pairs)) = o.get("_stateNames") {
        budget.charge_n(
            pairs.len(),
            std::mem::size_of::<(String, i32)>(),
            "RooCategory",
        )?;
        let mut states = Vec::with_capacity(pairs.len());
        for p in pairs {
            let Value::Object(p) = p else {
                return Err(Error::Unsupported(format!(
                    "RooAbsCategory {name}: a state is {}",
                    kind_of(p)
                )));
            };
            states.push((
                charged_string(p, "first", budget, "RooCategory")?,
                int(p, "second")? as i32,
            ));
        }
        if let Some(Value::Array(order)) = o.get("_insertionOrder") {
            let order: Vec<&str> = order
                .iter()
                .filter_map(|v| {
                    if let Value::Str(s) = v {
                        Some(s.as_str())
                    } else {
                        None
                    }
                })
                .collect();
            let mut place: HashMap<&str, usize> = HashMap::with_capacity(order.len());
            for (i, l) in order.iter().enumerate() {
                place.entry(l).or_insert(i);
            }
            let labels: HashSet<&str> = states.iter().map(|(s, _)| s.as_str()).collect();
            if order.len() == states.len() && order.iter().all(|l| labels.contains(l)) {
                let mut sorted: Vec<(usize, (String, i32))> = states
                    .into_iter()
                    .map(|s| (place.get(s.0.as_str()).copied().unwrap_or(usize::MAX), s))
                    .collect();
                sorted.sort_by_key(|(i, _)| *i);
                states = sorted.into_iter().map(|(_, s)| s).collect();
            }
        }
        return Ok(Category {
            name,
            title,
            states,
            index: int(o, "_currentIndex")? as i32,
        });
    }
    let cat_type = |t: &Object, budget: &mut ExtractBudget| -> Result<(String, i32)> {
        let label = match t.get("_label") {
            Some(Value::Array(chars)) => {
                budget.charge(chars.len(), "RooCategory")?;
                chars
                    .iter()
                    .map_while(|c| match c {
                        Value::Int(b) if *b != 0 => Some(*b as u8),
                        _ => None,
                    })
                    .collect::<Vec<u8>>()
            }
            other => return Err(missing(t, "_label", other)),
        };
        Ok((
            String::from_utf8_lossy(&label).into_owned(),
            int(t, "_value")? as i32,
        ))
    };
    let types = match o.get("_types") {
        Some(Value::Object(array)) => match array.get("objects") {
            Some(Value::Array(items)) => linked(r, items, "RooAbsCategory::_types")?,
            _ => {
                return Err(Error::Unsupported(
                    "RooAbsCategory::_types without objects".into(),
                ))
            }
        },
        Some(Value::Array(items)) => linked(r, items, "RooAbsCategory::_types")?,
        other => return Err(missing(o, "_types", other)),
    };
    budget.charge_n(
        types.len(),
        std::mem::size_of::<(String, i32)>(),
        "RooCategory",
    )?;
    let mut states = Vec::with_capacity(types.len());
    for t in types {
        states.push(cat_type(t, budget)?);
    }
    let index = match o.get("_value") {
        Some(Value::Object(t)) => int(t, "_value")? as i32,
        other => return Err(missing(o, "_value", other)),
    };
    Ok(Category {
        name,
        title,
        states,
        index,
    })
}

// ===========================================================================
// RooDataHist extraction
// ===========================================================================

/// Extract one `DataHistAxis` from a `RooRealVar` or `RooAbsCategory` in `RooDataHist::_vars`.
/// `max_bins` bounds edge allocation against `_arrSize` so hostile files cannot OOM.
fn data_hist_axis(
    r: &Reader,
    v: &Object,
    max_bins: usize,
    budget: &mut ExtractBudget,
) -> Result<DataHistAxis> {
    if v.class == "RooRealVar" {
        let name = charged_string(v, "fName", budget, "RooDataHist")?;
        let title = charged_string(v, "fTitle", budget, "RooDataHist")?;
        budget.charge(std::mem::size_of::<DataHistAxis>(), "RooDataHist")?;
        let cap = max_bins.min(MAX_AXIS_BINS);
        let (bins, min, max, edges, uniform) = match v.get("_binning") {
            None => {
                // RooRealVar v1: fitMin, fitMax, fitBins.
                let min = float(v, "fitMin")?;
                let max = float(v, "fitMax")?;
                let n = usize::try_from(int(v, "fitBins")?).map_err(|_| {
                    Error::Unsupported(format!("RooRealVar {name} with negative fitBins"))
                })?;
                if n > cap {
                    return Err(Error::Unsupported(format!(
                        "RooRealVar {name} has {n} bins exceeding bound {cap}"
                    )));
                }
                budget.charge_n(n.saturating_add(1), 8, "RooDataHist")?;
                let edges = uniform_edges(min, max, n, None);
                (n, min, max, edges, true)
            }
            Some(binning) => match r.pointee(binning, "RooRealVar::_binning")? {
                None => {
                    return Err(Error::Unsupported(format!(
                        "RooRealVar {name} without a binning"
                    )))
                }
                Some(b) => match b.class.as_str() {
                    "RooUniformBinning" => {
                        let min = float(b, "_xlo")?;
                        let max = float(b, "_xhi")?;
                        let n = usize::try_from(int(b, "_nbins")?).map_err(|_| {
                            Error::Unsupported(format!(
                                "RooUniformBinning on {name} with negative _nbins"
                            ))
                        })?;
                        if n > cap {
                            return Err(Error::Unsupported(format!(
                                "RooUniformBinning on {name} has {n} bins exceeding bound {cap}"
                            )));
                        }
                        budget.charge_n(n.saturating_add(1), 8, "RooDataHist")?;
                        let binw = b.get("_binw").and_then(Value::as_f64);
                        let edges = uniform_edges(min, max, n, binw);
                        (n, min, max, edges, true)
                    }
                    "RooBinning" => {
                        let min = float(b, "_xlo")?;
                        let max = float(b, "_xhi")?;
                        let n = usize::try_from(int(b, "_nbins")?).map_err(|_| {
                            Error::Unsupported(format!("RooBinning on {name} with negative _nbins"))
                        })?;
                        if n > cap {
                            return Err(Error::Unsupported(format!(
                                "RooBinning on {name} has {n} bins exceeding bound {cap}"
                            )));
                        }
                        let edges = match b.get("_boundaries") {
                            Some(Value::Doubles(bounds)) => {
                                if bounds.len() > MAX_AXIS_BINS {
                                    return Err(Error::Unsupported(format!(
                                        "RooBinning on {name} has {} boundaries exceeding bound {MAX_AXIS_BINS}",
                                        bounds.len()
                                    )));
                                }
                                budget.charge_n(
                                    bounds.len().saturating_add(2),
                                    8,
                                    "RooDataHist",
                                )?;
                                variable_edges(min, max, bounds)
                            }
                            Some(Value::Object(list)) if list.class == "TList" => {
                                // RooBinning v1: TList of RooDouble objects.
                                let items = match list.get("objects") {
                                    Some(Value::Array(items)) => items,
                                    other => return Err(missing(list, "objects", other)),
                                };
                                if items.len() > MAX_AXIS_BINS {
                                    return Err(Error::Unsupported(format!(
                                        "RooBinning on {name} has {} TList boundaries exceeding bound {MAX_AXIS_BINS}",
                                        items.len()
                                    )));
                                }
                                budget.charge_n(items.len().saturating_add(2), 8, "RooDataHist")?;
                                let mut vals = Vec::with_capacity(items.len());
                                for item in items {
                                    if let Some(dobj) =
                                        r.pointee(item, "RooBinning::_boundaries")?
                                    {
                                        let v = dobj
                                            .get("_value")
                                            .or_else(|| dobj.get("fVal"))
                                            .and_then(Value::as_f64)
                                            .ok_or_else(|| {
                                                Error::Unsupported(format!(
                                                    "RooBinning v1 boundary {}",
                                                    dobj.class
                                                ))
                                            })?;
                                        vals.push(v);
                                    }
                                }
                                variable_edges(min, max, &vals)
                            }
                            other => return Err(missing(b, "_boundaries", other)),
                        };
                        let bins = if n > 0 {
                            n
                        } else {
                            edges.len().saturating_sub(1)
                        };
                        if bins > cap || edges.len().saturating_sub(1) > cap {
                            return Err(Error::Unsupported(format!(
                                "RooBinning on {name} has {bins} bins ({} edges) exceeding bound {cap}",
                                edges.len()
                            )));
                        }
                        (bins, min, max, edges, false)
                    }
                    "RooRangeBinning" => match b.get("_range") {
                        Some(Value::Doubles(range)) if range.len() == 2 => {
                            let (min, max) = (range[0], range[1]);
                            budget.charge_n(2, 8, "RooDataHist")?;
                            (1, min, max, vec![min, max], false)
                        }
                        other => return Err(missing(b, "_range", other)),
                    },
                    other => {
                        return Err(Error::Unsupported(format!(
                            "RooRealVar {name} with binning {other}"
                        )))
                    }
                },
            },
        };
        Ok(DataHistAxis::Real {
            name,
            title,
            bins,
            min,
            max,
            edges,
            uniform,
        })
    } else if v.is("RooAbsCategory") {
        let c = category(r, v, budget)?;
        budget.charge(std::mem::size_of::<DataHistAxis>(), "RooDataHist")?;
        Ok(DataHistAxis::Category {
            name: c.name,
            title: c.title,
            states: c.states,
        })
    } else {
        Err(Error::Unsupported(format!(
            "RooDataHist observable {} of class {}",
            node_name_str(v),
            v.class
        )))
    }
}

/// Uniform bin edges matching `RooUniformBinning::array()`.
fn uniform_edges(min: f64, max: f64, nbins: usize, stored_binw: Option<f64>) -> Vec<f64> {
    if nbins == 0 {
        return vec![min];
    }
    let binw = stored_binw
        .filter(|w| w.is_finite() && *w != 0.0)
        .unwrap_or_else(|| (max - min) / nbins as f64);
    let mut edges = Vec::with_capacity(nbins + 1);
    for i in 0..nbins {
        edges.push(min + (i as f64) * binw);
    }
    edges.push(max);
    edges
}

/// Variable bin edges matching `RooBinning::array()` restricted to `[min, max]`.
fn variable_edges(min: f64, max: f64, boundaries: &[f64]) -> Vec<f64> {
    let mut inner: Vec<f64> = boundaries
        .iter()
        .copied()
        .filter(|&b| b > min && b < max)
        .collect();
    inner.sort_by(f64::total_cmp);
    inner.dedup_by(|a, b| a.to_bits() == b.to_bits());
    let mut edges = Vec::with_capacity(inner.len() + 2);
    edges.push(min);
    edges.extend(inner);
    edges.push(max);
    edges
}

/// Extract a full `DataHist` from a streamed `RooDataHist` `Object`.
fn extract_data_hist(r: &Reader, d: &Object, budget: &mut ExtractBudget) -> Result<DataHist> {
    if !d.is("RooDataHist") {
        return Err(Error::Unsupported(format!(
            "{} where a RooDataHist is expected",
            d.class
        )));
    }
    budget.charge(std::mem::size_of::<DataHist>(), "RooDataHist")?;
    let name = charged_string(d, "fName", budget, "RooDataHist")?;
    let title = charged_string(d, "fTitle", budget, "RooDataHist")?;
    let arr_size = usize::try_from(int(d, "_arrSize")?)
        .map_err(|_| Error::Unsupported(format!("RooDataHist {name} with negative _arrSize")))?;
    let weights = charged_opt_doubles(d, "_wgt", budget, "RooDataHist")?;
    if arr_size > 0 && weights.len() != arr_size {
        return Err(Error::Unsupported(format!(
            "RooDataHist {name}: {} weights for _arrSize {arr_size}",
            weights.len()
        )));
    }
    let sumw2 = charged_opt_doubles(d, "_sumw2", budget, "RooDataHist")?;
    let errors_low = charged_opt_doubles(d, "_errLo", budget, "RooDataHist")?;
    let errors_high = charged_opt_doubles(d, "_errHi", budget, "RooDataHist")?;
    let bin_volumes = charged_opt_doubles(d, "_binv", budget, "RooDataHist")?;
    for (field, arr) in [
        ("_sumw2", &sumw2),
        ("_errLo", &errors_low),
        ("_errHi", &errors_high),
        ("_binv", &bin_volumes),
    ] {
        if !arr.is_empty() && arr.len() != weights.len() {
            return Err(Error::Unsupported(format!(
                "RooDataHist {name}: {field} has {} entries, expected {}",
                arr.len(),
                weights.len()
            )));
        }
    }
    let vars_obj = match d.get("_vars") {
        Some(Value::Object(v)) => v,
        other => return Err(missing(d, "_vars", other)),
    };
    let axis_cap = arr_size.max(1);
    let mut axes = Vec::new();
    let mut product: usize = 1;
    for v in collection(r, vars_obj)? {
        let ax = data_hist_axis(r, v, axis_cap, budget)?;
        product = product.checked_mul(ax.len()).ok_or_else(|| {
            Error::Unsupported(format!("RooDataHist {name}: axis bin product overflows"))
        })?;
        axes.push(ax);
    }
    if !axes.is_empty() && arr_size > 0 && product != arr_size {
        return Err(Error::Unsupported(format!(
            "RooDataHist {name}: axis bin product {product} does not match _arrSize {arr_size}"
        )));
    }
    let sum_entries = kahan_sum(&weights);
    Ok(DataHist {
        name,
        title,
        axes,
        weights,
        sumw2,
        errors_low,
        errors_high,
        bin_volumes,
        sum_entries,
    })
}

/// The `RooDataHist` in a key's object bytes (`RootFile::read_object`), with the file's streamer infos.
pub fn parse_data_hist(infos: &[StreamerInfo], object: &[u8], origin: u64) -> Result<DataHist> {
    let table = Infos::new(infos);
    parse_data_hist_with_table(&table, object, origin)
}

fn parse_data_hist_with_table(infos: &Infos, object: &[u8], origin: u64) -> Result<DataHist> {
    let (r, top) = read_top(infos, "RooDataHist", object, origin)?;
    let mut budget = ExtractBudget::for_buffer(object.len());
    extract_data_hist(&r, r.object(top)?, &mut budget)
}

// ===========================================================================
// RooDataSet extraction (RooVectorDataStore & RooTreeDataStore & RooCompositeDataStore)
// ===========================================================================

/// Pending external tree reference for a `RooTreeDataStore` whose `_tree` was saved as a separate key.
#[derive(Debug, Clone)]
struct ExternalTreeRef {
    tree_key: String,
    weight_variable: Option<String>,
}

type WeightErrorPair = (Option<Vec<f64>>, Option<Vec<f64>>);

/// Resolve per-entry `(lo, hi)` weight errors from optional `(_vecE, _vecEL, _vecEH)` arrays,
/// matching `RooDataSet::weightError(lo, hi, RooAbsData::SumW2)`.
fn resolve_weight_errors(
    n: usize,
    sym: &[f64],
    low: &[f64],
    high: &[f64],
    budget: Option<&mut ExtractBudget>,
) -> Result<WeightErrorPair> {
    let has_sym = sym.len() == n && !sym.is_empty();
    let has_asym = low.len() == n && high.len() == n && !low.is_empty();
    if !has_sym && !has_asym {
        return Ok((None, None));
    }
    if let Some(b) = budget {
        b.charge_n(n.saturating_mul(2), 8, "RooDataSet weight errors")?;
    }
    let mut out_lo = Vec::with_capacity(n);
    let mut out_hi = Vec::with_capacity(n);
    for i in 0..n {
        let asym_valid = has_asym && low[i] <= 0.0 && high[i] >= 0.0;
        let (lo, hi) = if asym_valid {
            (low[i], high[i])
        } else if has_sym && sym[i] >= 0.0 {
            (sym[i], sym[i])
        } else {
            (0.0, 0.0)
        };
        out_lo.push(lo);
        out_hi.push(hi);
    }
    Ok((Some(out_lo), Some(out_hi)))
}

/// Extract a scalar `f64` or `i32` column from an inline `TTree`'s `TBranch` via its embedded `TBasket`s.
fn inline_branch_values(
    r: &Reader,
    branch: &Object,
    expected_entries: usize,
    budget: &mut ExtractBudget,
) -> Result<Vec<f64>> {
    let branch_name = str_ref(branch, "fName")?;
    let write_basket = int(branch, "fWriteBasket").unwrap_or(0);
    if write_basket > 0 {
        if let Some(Value::Array(seeks)) = branch.get("fBasketSeek") {
            let has_on_disk = seeks
                .iter()
                .take(write_basket as usize)
                .any(|v| matches!(v, Value::Int(s) if *s > 0));
            if has_on_disk {
                return Err(Error::Unsupported(format!(
                    "inline TTree branch {branch_name} references on-disk baskets (fWriteBasket={write_basket})"
                )));
            }
        }
    }
    let leaves = ptr_list(r, branch, "fLeaves")?;
    let leaf = leaves.into_iter().flatten().next().ok_or_else(|| {
        Error::Unsupported(format!("inline TTree branch {branch_name} has no leaf"))
    })?;
    let leaf_len = int(leaf, "fLen").unwrap_or(1);
    if leaf_len != 1 {
        return Err(Error::Unsupported(format!(
            "inline TTree branch {branch_name} leaf {} has non-scalar fLen {leaf_len}",
            leaf.class
        )));
    }
    let unsigned = leaf
        .get("fIsUnsigned")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let width: usize = match leaf.class.as_str() {
        "TLeafD" | "TLeafL" | "TLeafG" => 8,
        "TLeafF" | "TLeafI" => 4,
        "TLeafS" => 2,
        "TLeafB" | "TLeafO" => 1,
        other => {
            return Err(Error::Unsupported(format!(
                "inline TTree branch {branch_name} leaf class {other}"
            )))
        }
    };

    let baskets = ptr_list(r, branch, "fBaskets")?;
    let mut out = Vec::with_capacity(expected_entries.min(65_536));
    for basket_opt in baskets {
        let Some(basket) = basket_opt else { continue };
        let nev = usize::try_from(int(basket, "fNevBuf")?).map_err(|_| {
            Error::Unsupported(format!(
                "inline TBasket of {branch_name} has negative fNevBuf"
            ))
        })?;
        if nev == 0 {
            continue;
        }
        budget.charge(nev.saturating_mul(8), "inline RooTreeDataStore")?;
        if out.len().saturating_add(nev) > expected_entries {
            return Err(Error::Unsupported(format!(
                "inline TTree branch {branch_name}: basket entries exceed expected {expected_entries}"
            )));
        }
        let key_len = usize::try_from(int(basket, "fKeylen")?).map_err(|_| {
            Error::Unsupported(format!(
                "inline TBasket of {branch_name} has negative fKeylen"
            ))
        })?;
        let last = usize::try_from(int(basket, "fLast")?).map_err(|_| {
            Error::Unsupported(format!(
                "inline TBasket of {branch_name} has negative fLast"
            ))
        })?;
        let buf = basket.get_bytes("fBuffer").ok_or_else(|| {
            Error::Unsupported(format!("inline TBasket of {branch_name} has no buffer"))
        })?;
        if key_len > last || last > buf.len() {
            return Err(Error::Unsupported(format!(
                "inline TBasket of {branch_name}: invalid fKeylen {key_len} / fLast {last} for {} buffer bytes",
                buf.len()
            )));
        }
        let data = &buf[key_len..last];
        let need = nev.checked_mul(width).ok_or_else(|| {
            Error::Unsupported(format!(
                "inline TBasket of {branch_name}: byte count overflows"
            ))
        })?;
        if let Some(off_bytes) = basket.get_bytes("fEntryOffset") {
            if off_bytes.len() < nev.saturating_mul(4) {
                return Err(Error::Unsupported(format!(
                    "inline TBasket of {branch_name}: truncated fEntryOffset"
                )));
            }
            for i in 0..nev {
                let raw_off = i32::from_be_bytes(off_bytes[i * 4..i * 4 + 4].try_into().unwrap());
                let start = usize::try_from(raw_off)
                    .ok()
                    .and_then(|o| o.checked_sub(key_len))
                    .ok_or_else(|| {
                        Error::Unsupported(format!(
                            "inline TBasket of {branch_name}: entry offset before key"
                        ))
                    })?;
                let slice = data.get(start..start + width).ok_or_else(|| {
                    Error::Unsupported(format!(
                        "inline TBasket of {branch_name}: entry {i} out of bounds"
                    ))
                })?;
                out.push(decode_be_scalar(&leaf.class, unsigned, slice)?);
            }
        } else {
            if data.len() < need {
                return Err(Error::Unsupported(format!(
                    "inline TBasket of {branch_name}: {} bytes for {nev} entries of {width} bytes",
                    data.len()
                )));
            }
            for chunk in data[..need].chunks_exact(width) {
                out.push(decode_be_scalar(&leaf.class, unsigned, chunk)?);
            }
        }
    }
    if out.len() != expected_entries {
        return Err(Error::Unsupported(format!(
            "inline TTree branch {branch_name}: decoded {} entries, expected {expected_entries}",
            out.len()
        )));
    }
    Ok(out)
}

fn decode_be_scalar(leaf_class: &str, unsigned: bool, bytes: &[u8]) -> Result<f64> {
    Ok(match leaf_class {
        "TLeafD" => f64::from_be_bytes(bytes.try_into().unwrap()),
        "TLeafF" => f32::from_be_bytes(bytes.try_into().unwrap()) as f64,
        "TLeafI" => {
            if unsigned {
                u32::from_be_bytes(bytes.try_into().unwrap()) as f64
            } else {
                i32::from_be_bytes(bytes.try_into().unwrap()) as f64
            }
        }
        "TLeafL" | "TLeafG" => {
            if unsigned {
                u64::from_be_bytes(bytes.try_into().unwrap()) as f64
            } else {
                i64::from_be_bytes(bytes.try_into().unwrap()) as f64
            }
        }
        "TLeafS" => {
            if unsigned {
                u16::from_be_bytes(bytes.try_into().unwrap()) as f64
            } else {
                i16::from_be_bytes(bytes.try_into().unwrap()) as f64
            }
        }
        "TLeafB" => {
            if unsigned {
                bytes[0] as f64
            } else {
                bytes[0] as i8 as f64
            }
        }
        "TLeafO" => {
            if bytes[0] != 0 {
                1.0
            } else {
                0.0
            }
        }
        other => {
            return Err(Error::Unsupported(format!(
                "unsupported inline TTree leaf class {other}"
            )))
        }
    })
}

/// Extract observable schema (excluding `weight_variable`) from a `RooDataSet`'s `_varsNoWgt` or `_vars`.
fn dataset_schema(
    r: &Reader,
    d: &Object,
    weight_var: Option<&str>,
    budget: &mut ExtractBudget,
) -> Result<Vec<DataColumn>> {
    let vars_obj = match d.get("_varsNoWgt").or_else(|| d.get("_vars")) {
        Some(Value::Object(set)) => set,
        other => return Err(missing(d, "_vars", other)),
    };
    let mut cols = Vec::new();
    for v in collection(r, vars_obj)? {
        let name = node_name_str(v);
        if weight_var.is_some_and(|w| w == name) {
            continue;
        }
        if v.is("RooAbsCategory") {
            let cat = category(r, v, budget)?;
            budget.charge(std::mem::size_of::<DataColumn>(), "RooDataSet schema")?;
            cols.push(DataColumn::Category {
                name: cat.name,
                title: cat.title,
                states: cat.states,
                indices: Vec::new(),
            });
        } else if v.is("RooAbsReal") {
            let n = charged_node(v, budget, "RooDataSet schema")?;
            budget.charge(std::mem::size_of::<DataColumn>(), "RooDataSet schema")?;
            cols.push(DataColumn::Real {
                name: n.name,
                title: n.title,
                values: Vec::new(),
            });
        } else {
            return Err(Error::Unsupported(format!(
                "RooDataSet observable {name} of unsupported class {}",
                v.class
            )));
        }
    }
    Ok(cols)
}

/// Extract a `DataSetData` plus an optional pending `ExternalTreeRef` from a streamed `RooDataSet`.
fn extract_data_set(
    r: &Reader,
    d: &Object,
    budget: &mut ExtractBudget,
) -> Result<(DataSetData, Option<ExternalTreeRef>)> {
    if !d.is("RooDataSet") {
        return Err(Error::Unsupported(format!(
            "{} where a RooDataSet is expected",
            d.class
        )));
    }
    budget.charge(std::mem::size_of::<DataSetData>(), "RooDataSet")?;
    let name = charged_string(d, "fName", budget, "RooDataSet")?;
    let title = charged_string(d, "fTitle", budget, "RooDataSet")?;
    let store = match d.get("_dstore") {
        Some(s) => r.pointee(s, "RooAbsData::_dstore")?,
        None => return Err(missing(d, "_dstore", None)),
    };
    let Some(store) = store else {
        let columns = dataset_schema(r, d, None, budget)?;
        return Ok((
            DataSetData {
                name,
                title,
                store_class: String::new(),
                entries: 0,
                sum_entries: Some(0.0),
                weight_variable: None,
                columns,
                weights: None,
                weight_errors_low: None,
                weight_errors_high: None,
            },
            None,
        ));
    };

    let store_class = budget.clone_str(store.class.as_str(), "RooDataSet")?;
    match store.class.as_str() {
        "RooVectorDataStore" => {
            let weight_variable = match store
                .get("_wgtVar")
                .or_else(|| d.get("_wgtVar"))
                .map(|v| r.pointee(v, "_wgtVar"))
                .transpose()?
                .flatten()
            {
                Some(v) => Some(budget.clone_str(node_name_str(v), "RooVectorDataStore")?),
                None => None,
            };
            let sum_entries = store.get("_sumWeight").and_then(Value::as_f64);

            // Real vectors: name -> (title, vec, vecE, vecEL, vecEH)
            type RealEntry = (String, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>);
            let mut reals: HashMap<String, RealEntry> = HashMap::new();
            let mut real_order: Vec<String> = Vec::new();
            for list_name in ["_realStoreList", "_realfStoreList"] {
                if let Some(Value::Array(items)) = store.get(list_name) {
                    for item in items {
                        let col = r.pointee(item, list_name)?.ok_or_else(|| {
                            Error::Unsupported(format!("{list_name} holds a null pointer"))
                        })?;
                        let native = col
                            .get("_nativeReal")
                            .map(|v| r.pointee(v, "_nativeReal"))
                            .transpose()?
                            .flatten()
                            .ok_or_else(|| {
                                Error::Unsupported(format!(
                                    "{list_name} element without _nativeReal"
                                ))
                            })?;
                        let n = charged_node(native, budget, "RooVectorDataStore")?;
                        let values =
                            charged_opt_doubles(col, "_vec", budget, "RooVectorDataStore")?;
                        let ve = charged_opt_doubles(col, "_vecE", budget, "RooVectorDataStore")?;
                        let vel = charged_opt_doubles(col, "_vecEL", budget, "RooVectorDataStore")?;
                        let veh = charged_opt_doubles(col, "_vecEH", budget, "RooVectorDataStore")?;
                        if !reals.contains_key(&n.name) {
                            budget.charge(
                                n.name.len().saturating_add(std::mem::size_of::<String>()),
                                "RooVectorDataStore",
                            )?;
                            real_order.push(n.name.clone());
                        }
                        reals.insert(n.name, (n.title, values, ve, vel, veh));
                    }
                }
            }

            // Category vectors: name -> (title, states, indices)
            type CatEntry = (String, Vec<(String, i32)>, Vec<i32>);
            let mut cats: HashMap<String, CatEntry> = HashMap::new();
            let mut cat_order: Vec<String> = Vec::new();
            if let Some(Value::Array(items)) = store.get("_catStoreList") {
                for item in items {
                    let col = r.pointee(item, "_catStoreList")?.ok_or_else(|| {
                        Error::Unsupported("_catStoreList holds a null pointer".into())
                    })?;
                    let cat_obj = col
                        .get("_cat")
                        .map(|v| r.pointee(v, "CatVector::_cat"))
                        .transpose()?
                        .flatten()
                        .ok_or_else(|| Error::Unsupported("CatVector without _cat".into()))?;
                    let cat_info = category(r, cat_obj, budget)?;
                    let indices = match col.get("_vec") {
                        Some(Value::Array(vals)) => {
                            budget.charge_n(vals.len(), 4, "RooVectorDataStore")?;
                            vals.iter()
                                .map(|v| match v {
                                    Value::Int(i) => Ok(*i as i32),
                                    Value::Object(ct) => Ok(int(ct, "_value")? as i32),
                                    other => Err(Error::Unsupported(format!(
                                        "CatVector::_vec element is {}",
                                        kind_of(other)
                                    ))),
                                })
                                .collect::<Result<Vec<i32>>>()?
                        }
                        other => return Err(missing(col, "_vec", other)),
                    };
                    if !cats.contains_key(&cat_info.name) {
                        budget.charge(
                            cat_info
                                .name
                                .len()
                                .saturating_add(std::mem::size_of::<String>()),
                            "RooVectorDataStore",
                        )?;
                        cat_order.push(cat_info.name.clone());
                    }
                    cats.insert(cat_info.name, (cat_info.title, cat_info.states, indices));
                }
            }

            let entries = store_entries(r, store, 0)?.unwrap_or(0);
            let (weights, weight_errors_low, weight_errors_high) =
                if let Some(ref wname) = weight_variable {
                    if let Some((_, wvec, we, wel, weh)) = reals.remove(wname) {
                        let n = wvec.len();
                        let (lo, hi) = resolve_weight_errors(n, &we, &wel, &weh, Some(budget))?;
                        (Some(wvec), lo, hi)
                    } else {
                        (None, None, None)
                    }
                } else {
                    (None, None, None)
                };

            // Build columns in canonical dataset observable order from `_varsNoWgt` / `_vars`.
            let schema = dataset_schema(r, d, weight_variable.as_deref(), budget)?;
            let mut columns = Vec::with_capacity(schema.len());
            let mut used: HashSet<String> = HashSet::new();
            for col in schema {
                match col {
                    DataColumn::Real {
                        name: cn,
                        title: ct,
                        ..
                    } => {
                        let values = reals
                            .remove(&cn)
                            .map(|(_, v, _, _, _)| v)
                            .unwrap_or_default();
                        used.insert(cn.clone());
                        columns.push(DataColumn::Real {
                            name: cn,
                            title: ct,
                            values,
                        });
                    }
                    DataColumn::Category {
                        name: cn,
                        title: ct,
                        states,
                        ..
                    } => {
                        let (st, indices) = cats
                            .remove(&cn)
                            .map(|(_, s, idx)| (s, idx))
                            .unwrap_or((states, Vec::new()));
                        used.insert(cn.clone());
                        columns.push(DataColumn::Category {
                            name: cn,
                            title: ct,
                            states: st,
                            indices,
                        });
                    }
                }
            }
            for cn in real_order {
                if !used.contains(&cn) && weight_variable.as_deref() != Some(cn.as_str()) {
                    if let Some((ct, values, _, _, _)) = reals.remove(&cn) {
                        columns.push(DataColumn::Real {
                            name: cn,
                            title: ct,
                            values,
                        });
                    }
                }
            }
            for cn in cat_order {
                if !used.contains(&cn) {
                    if let Some((ct, states, indices)) = cats.remove(&cn) {
                        columns.push(DataColumn::Category {
                            name: cn,
                            title: ct,
                            states,
                            indices,
                        });
                    }
                }
            }

            let sum_entries = sum_entries.or_else(|| {
                weights
                    .as_ref()
                    .map(|w| kahan_sum(w))
                    .or(Some(entries as f64))
            });
            Ok((
                DataSetData {
                    name,
                    title,
                    store_class,
                    entries,
                    sum_entries,
                    weight_variable,
                    columns,
                    weights,
                    weight_errors_low,
                    weight_errors_high,
                },
                None,
            ))
        }
        "RooTreeDataStore" => {
            let weight_variable = match store
                .get("_wgtVar")
                .or_else(|| d.get("_wgtVar"))
                .map(|v| r.pointee(v, "_wgtVar"))
                .transpose()?
                .flatten()
            {
                Some(v) => Some(budget.clone_str(node_name_str(v), "RooTreeDataStore")?),
                None => None,
            };
            let mut columns = dataset_schema(r, d, weight_variable.as_deref(), budget)?;
            let tree_ptr = match store.get("_tree") {
                Some(t) => r.pointee(t, "RooTreeDataStore::_tree")?,
                None => return Err(missing(store, "_tree", None)),
            };
            match tree_ptr {
                None => {
                    // External TTree stored beside the dataset / workspace.
                    let sname = str_ref(store, "fName")?;
                    let stitle = str_ref(store, "fTitle")?;
                    budget.charge(
                        "RooTreeDataStore__"
                            .len()
                            .saturating_add(sname.len())
                            .saturating_add(stitle.len()),
                        "RooTreeDataStore",
                    )?;
                    let tree_key = format!(
                        "RooTreeDataStore_{sname}_{}",
                        stitle.replace([' ', '-'], "_")
                    );
                    Ok((
                        DataSetData {
                            name,
                            title,
                            store_class,
                            entries: 0,
                            sum_entries: None,
                            weight_variable: weight_variable.clone(),
                            columns,
                            weights: None,
                            weight_errors_low: None,
                            weight_errors_high: None,
                        },
                        Some(ExternalTreeRef {
                            tree_key,
                            weight_variable,
                        }),
                    ))
                }
                Some(tree_obj) => {
                    // Inline TTree streamed inside the RooTreeDataStore object!
                    let entries = usize::try_from(int(tree_obj, "fEntries")?).map_err(|_| {
                        Error::Unsupported(format!(
                            "RooDataSet {name}: negative inline TTree fEntries"
                        ))
                    })?;
                    let branches: HashMap<&str, &Object> = ptr_list(r, tree_obj, "fBranches")?
                        .into_iter()
                        .flatten()
                        .filter_map(|b| str_ref(b, "fName").ok().map(|bn| (bn, b)))
                        .collect();
                    if entries > 0 {
                        for col in &mut columns {
                            match col {
                                DataColumn::Real {
                                    name: cn, values, ..
                                } => {
                                    let b = branches.get(cn.as_str()).ok_or_else(|| {
                                        Error::Unsupported(format!(
                                            "inline RooTreeDataStore {name} missing branch {cn}"
                                        ))
                                    })?;
                                    *values = inline_branch_values(r, b, entries, budget)?;
                                }
                                DataColumn::Category {
                                    name: cn, indices, ..
                                } => {
                                    let idx_name = format!("{cn}_idx");
                                    let b = branches.get(idx_name.as_str()).or_else(|| branches.get(cn.as_str())).ok_or_else(|| {
                                        Error::Unsupported(format!(
                                            "inline RooTreeDataStore {name} missing branch {idx_name}"
                                        ))
                                    })?;
                                    let raw = inline_branch_values(r, b, entries, budget)?;
                                    budget.charge_n(raw.len(), 4, "inline RooTreeDataStore")?;
                                    *indices = raw.into_iter().map(|v| v as i32).collect();
                                }
                            }
                        }
                    }
                    let (weights, weight_errors_low, weight_errors_high, sum_entries) =
                        if let Some(ref wname) = weight_variable {
                            let wvec = if entries > 0 {
                                let b = branches.get(wname.as_str()).ok_or_else(|| {
                                    Error::Unsupported(format!(
                                        "inline RooTreeDataStore {name} missing weight branch {wname}"
                                    ))
                                })?;
                                inline_branch_values(r, b, entries, budget)?
                            } else {
                                Vec::new()
                            };
                            let sum = kahan_sum(&wvec);
                            let mut read_opt = |suffix: &str| -> Result<Vec<f64>> {
                                let bname = format!("{wname}{suffix}");
                                match branches.get(bname.as_str()) {
                                    Some(b) if entries > 0 => {
                                        inline_branch_values(r, b, entries, budget)
                                    }
                                    _ => Ok(Vec::new()),
                                }
                            };
                            let sym = read_opt("_err")?;
                            let aerr_lo = read_opt("_aerr_lo")?;
                            let aerr_hi = read_opt("_aerr_hi")?;
                            let (lo, hi) = resolve_weight_errors(
                                entries,
                                &sym,
                                &aerr_lo,
                                &aerr_hi,
                                Some(budget),
                            )?;
                            (Some(wvec), lo, hi, Some(sum))
                        } else {
                            (None, None, None, Some(entries as f64))
                        };
                    Ok((
                        DataSetData {
                            name,
                            title,
                            store_class,
                            entries: entries as u64,
                            sum_entries,
                            weight_variable,
                            columns,
                            weights,
                            weight_errors_low,
                            weight_errors_high,
                        },
                        None,
                    ))
                }
            }
        }
        other => Err(Error::Unsupported(format!(
            "RooDataSet {name}: unsupported data store {other}"
        ))),
    }
}

/// Hydrate a `DataSetData` whose `RooTreeDataStore` kept its `TTree` in an external key of `file`.
fn hydrate_tree_dataset<S: ByteSource>(
    file: &RootFile<S>,
    tree: &Tree,
    ds: &mut DataSetData,
    ext: &ExternalTreeRef,
) -> Result<()> {
    let entries = u64::try_from(tree.entries).map_err(|_| {
        Error::Unsupported(format!("tree {} of {} entries", tree.name, tree.entries))
    })?;
    ds.entries = entries;
    let n = tree.entries;
    if n > 0 {
        for col in &mut ds.columns {
            match col {
                DataColumn::Real {
                    name: cn, values, ..
                } => {
                    let b = tree.branch(cn).ok_or_else(|| {
                        Error::Unsupported(format!(
                            "RooTreeDataStore tree {} missing branch {cn}",
                            tree.name
                        ))
                    })?;
                    *values = file.read_range(b, 0, n)?.to_f64_lossy();
                }
                DataColumn::Category {
                    name: cn, indices, ..
                } => {
                    let idx_name = format!("{cn}_idx");
                    let b = tree
                        .branch(&idx_name)
                        .or_else(|| tree.branch(cn))
                        .ok_or_else(|| {
                            Error::Unsupported(format!(
                                "RooTreeDataStore tree {} missing branch {idx_name}",
                                tree.name
                            ))
                        })?;
                    let vals = file.read_range(b, 0, n)?;
                    *indices = match vals.to_i32_vec() {
                        Ok(v) => v,
                        Err(_) => vals.to_f64_lossy().into_iter().map(|v| v as i32).collect(),
                    };
                }
            }
        }
    }
    if let Some(ref wname) = ext.weight_variable {
        let wvec = if n > 0 {
            let b = tree.branch(wname).ok_or_else(|| {
                Error::Unsupported(format!(
                    "RooTreeDataStore tree {} missing weight branch {wname}",
                    tree.name
                ))
            })?;
            file.read_range(b, 0, n)?.to_f64_lossy()
        } else {
            Vec::new()
        };
        let sum = kahan_sum(&wvec);
        let read_opt = |suffix: &str| -> Result<Vec<f64>> {
            let bname = format!("{wname}{suffix}");
            match tree.branch(&bname) {
                Some(b) if n > 0 => Ok(file.read_range(b, 0, n)?.to_f64_lossy()),
                _ => Ok(Vec::new()),
            }
        };
        let (lo, hi) = resolve_weight_errors(
            wvec.len(),
            &read_opt("_err")?,
            &read_opt("_aerr_lo")?,
            &read_opt("_aerr_hi")?,
            None,
        )?;
        ds.weights = Some(wvec);
        ds.weight_errors_low = lo;
        ds.weight_errors_high = hi;
        ds.sum_entries = Some(sum);
    } else {
        ds.sum_entries = Some(entries as f64);
    }
    Ok(())
}

/// Parse a `RooDataSet` from raw object bytes, returning the dataset and any pending external tree reference.
fn parse_data_set_with_ext_table(
    infos: &Infos,
    object: &[u8],
    origin: u64,
) -> Result<(DataSetData, Option<ExternalTreeRef>)> {
    let (r, top) = read_top(infos, "RooDataSet", object, origin)?;
    let mut budget = ExtractBudget::for_buffer(object.len());
    extract_data_set(&r, r.object(top)?, &mut budget)
}

/// The `RooDataSet` in a key's object bytes (`RootFile::read_object`), with the file's streamer infos.
///
/// Supports `RooVectorDataStore` and inline `RooTreeDataStore` directly; for a `RooTreeDataStore` whose tree
/// is stored externally as a separate key in the file, use `RootFile::data_set` or `RootFile::data_set_at`.
pub fn parse_data_set(infos: &[StreamerInfo], object: &[u8], origin: u64) -> Result<DataSetData> {
    let table = Infos::new(infos);
    let (ds, ext) = parse_data_set_with_ext_table(&table, object, origin)?;
    if let Some(ext) = ext {
        return Err(Error::Unsupported(format!(
            "RooDataSet {} stores its entries in external tree {}; use RootFile::data_set or data_set_at",
            ds.name, ext.tree_key
        )));
    }
    Ok(ds)
}

// ===========================================================================
// RooHistPdf & RooFormulaVar extraction
// ===========================================================================

fn extract_hist_pdf(r: &Reader, o: &Object, budget: &mut ExtractBudget) -> Result<HistPdf> {
    if !o.is("RooHistPdf") {
        return Err(Error::Unsupported(format!(
            "{} where a RooHistPdf is expected",
            o.class
        )));
    }
    budget.charge(std::mem::size_of::<HistPdf>(), "RooHistPdf")?;
    let name = charged_string(o, "fName", budget, "RooHistPdf")?;
    let title = charged_string(o, "fTitle", budget, "RooHistPdf")?;
    let dh_obj = match o.get("_dataHist") {
        Some(v) => r
            .pointee(v, "RooHistPdf::_dataHist")?
            .ok_or_else(|| Error::Unsupported(format!("RooHistPdf {name} has a null _dataHist")))?,
        None => return Err(missing(o, "_dataHist", None)),
    };
    let data_hist = extract_data_hist(r, dh_obj, budget)?;
    let interpolation_order = int(o, "_intOrder")? as i32;
    let unit_norm = match o.get("_unitNorm") {
        Some(Value::Bool(b)) => *b,
        None => false,
        other => return Err(missing(o, "_unitNorm", other)),
    };
    let cdf_boundaries = match o.get("_cdfBoundaries") {
        Some(Value::Bool(b)) => *b,
        None => false,
        other => return Err(missing(o, "_cdfBoundaries", other)),
    };
    let mut collect_names = |field: &str| -> Result<Vec<String>> {
        let items = match o.get(field) {
            Some(Value::Object(set)) => collection(r, set)?,
            other => return Err(missing(o, field, other)),
        };
        budget.charge_n(items.len(), std::mem::size_of::<String>(), "RooHistPdf")?;
        items
            .into_iter()
            .map(|a| budget.clone_str(node_name_str(a), "RooHistPdf"))
            .collect()
    };
    let pdf_observables = collect_names("_pdfObsList")?;
    let hist_observables = collect_names("_histObsList")?;
    Ok(HistPdf {
        name,
        title,
        data_hist,
        interpolation_order,
        unit_norm,
        cdf_boundaries,
        pdf_observables,
        hist_observables,
    })
}

/// The `RooHistPdf` in a key's object bytes (`RootFile::read_object`), with the file's streamer infos.
pub fn parse_hist_pdf(infos: &[StreamerInfo], object: &[u8], origin: u64) -> Result<HistPdf> {
    let table = Infos::new(infos);
    parse_hist_pdf_with_table(&table, object, origin)
}

fn parse_hist_pdf_with_table(infos: &Infos, object: &[u8], origin: u64) -> Result<HistPdf> {
    let (r, top) = read_top(infos, "RooHistPdf", object, origin)?;
    let mut budget = ExtractBudget::for_buffer(object.len());
    extract_hist_pdf(&r, r.object(top)?, &mut budget)
}

fn extract_servers(r: &Reader, o: &Object, budget: &mut ExtractBudget) -> Result<Vec<String>> {
    let items = match o.get("_serverList") {
        Some(Value::Object(list)) if list.class.starts_with("RooSTLRefCountList") => {
            match list.get("_storage") {
                Some(Value::Array(items)) => linked(r, items, "_serverList")?,
                other => return Err(missing(list, "_storage", other)),
            }
        }
        Some(Value::Object(list)) if list.class == "RooLinkedList" => match list.get("objects") {
            Some(Value::Array(items)) => linked(r, items, "_serverList")?,
            other => return Err(missing(list, "objects", other)),
        },
        other => return Err(missing(o, "_serverList", other)),
    };
    budget.charge_n(items.len(), std::mem::size_of::<String>(), "RooFormulaVar")?;
    items
        .into_iter()
        .map(|a| budget.clone_str(node_name_str(a), "RooFormulaVar"))
        .collect()
}

fn extract_formula_var(r: &Reader, o: &Object, budget: &mut ExtractBudget) -> Result<FormulaVar> {
    if !o.is("RooFormulaVar") {
        return Err(Error::Unsupported(format!(
            "{} where a RooFormulaVar is expected",
            o.class
        )));
    }
    budget.charge(std::mem::size_of::<FormulaVar>(), "RooFormulaVar")?;
    let name = charged_string(o, "fName", budget, "RooFormulaVar")?;
    let title = charged_string(o, "fTitle", budget, "RooFormulaVar")?;
    let raw_expr = opt_str_ref(o, "_formExpr")?;
    let expression = if raw_expr.is_empty() {
        budget.clone_str(&title, "RooFormulaVar")?
    } else {
        budget.clone_str(raw_expr, "RooFormulaVar")?
    };
    let dep_objs = match o.get("_actualVars") {
        Some(Value::Object(list)) => collection(r, list)?,
        other => return Err(missing(o, "_actualVars", other)),
    };
    budget.charge_n(
        dep_objs.len(),
        std::mem::size_of::<String>(),
        "RooFormulaVar",
    )?;
    let dependents = dep_objs
        .into_iter()
        .map(|a| budget.clone_str(node_name_str(a), "RooFormulaVar"))
        .collect::<Result<Vec<_>>>()?;
    let servers = extract_servers(r, o, budget)?;
    Ok(FormulaVar {
        name,
        title,
        expression,
        dependents,
        servers,
    })
}

/// The `RooFormulaVar` in a key's object bytes (`RootFile::read_object`), with the file's streamer infos.
pub fn parse_formula_var(infos: &[StreamerInfo], object: &[u8], origin: u64) -> Result<FormulaVar> {
    let table = Infos::new(infos);
    parse_formula_var_with_table(&table, object, origin)
}

fn parse_formula_var_with_table(infos: &Infos, object: &[u8], origin: u64) -> Result<FormulaVar> {
    let (r, top) = read_top(infos, "RooFormulaVar", object, origin)?;
    let mut budget = ExtractBudget::for_buffer(object.len());
    extract_formula_var(&r, r.object(top)?, &mut budget)
}

// ===========================================================================
// RooStats: ModelConfig, SamplingDistribution, HypoTestResult, HypoTestInverterResult
// ===========================================================================

fn extract_model_config(
    o: &Object,
    named_sets: &[NamedSet],
    budget: &mut ExtractBudget,
) -> Result<ModelConfig> {
    if !o.is("RooStats::ModelConfig") {
        return Err(Error::Unsupported(format!(
            "{} where a RooStats::ModelConfig is expected",
            o.class
        )));
    }
    budget.charge(std::mem::size_of::<ModelConfig>(), "RooStats::ModelConfig")?;
    let poi_set = charged_opt_string(o, "fPOIName", budget, "RooStats::ModelConfig")?;
    let nuisance_set = charged_opt_string(o, "fNuisParamsName", budget, "RooStats::ModelConfig")?;
    let observables_set =
        charged_opt_string(o, "fObservablesName", budget, "RooStats::ModelConfig")?;
    let global_observables_set =
        charged_opt_string(o, "fGlobalObsName", budget, "RooStats::ModelConfig")?;

    let mut resolve = |set_name: &str| -> Result<Vec<String>> {
        if set_name.is_empty() {
            return Ok(Vec::new());
        }
        match named_sets.iter().find(|s| s.name == set_name) {
            Some(s) => budget.clone_strings(&s.members, "RooStats::ModelConfig"),
            None => Ok(Vec::new()),
        }
    };

    let poi = resolve(&poi_set)?;
    let nuisance_parameters = resolve(&nuisance_set)?;
    let observables = resolve(&observables_set)?;
    let global_observables = resolve(&global_observables_set)?;

    Ok(ModelConfig {
        name: charged_string(o, "fName", budget, "RooStats::ModelConfig")?,
        title: charged_string(o, "fTitle", budget, "RooStats::ModelConfig")?,
        pdf_name: charged_opt_string(o, "fPdfName", budget, "RooStats::ModelConfig")?,
        prior_pdf_name: charged_opt_string(o, "fPriorPdfName", budget, "RooStats::ModelConfig")?,
        data_name: charged_opt_string(o, "fDataName", budget, "RooStats::ModelConfig")?,
        proto_data_name: charged_opt_string(o, "fProtoDataName", budget, "RooStats::ModelConfig")?,
        snapshot_name: charged_opt_string(o, "fSnapshotName", budget, "RooStats::ModelConfig")?,
        poi,
        nuisance_parameters,
        observables,
        global_observables,
        poi_set,
        nuisance_set,
        observables_set,
        global_observables_set,
        conditional_observables_set: charged_opt_string(
            o,
            "fConditionalObsName",
            budget,
            "RooStats::ModelConfig",
        )?,
        constraint_parameters_set: charged_opt_string(
            o,
            "fConstrParamsName",
            budget,
            "RooStats::ModelConfig",
        )?,
        external_constraints_set: charged_opt_string(
            o,
            "fExtConstraintsName",
            budget,
            "RooStats::ModelConfig",
        )?,
    })
}

/// The `RooStats::ModelConfig` in a key's object bytes (`RootFile::read_object`), with the file's streamer infos.
pub fn parse_model_config(
    infos: &[StreamerInfo],
    object: &[u8],
    origin: u64,
) -> Result<ModelConfig> {
    let table = Infos::new(infos);
    parse_model_config_with_table(&table, object, origin)
}

fn parse_model_config_with_table(infos: &Infos, object: &[u8], origin: u64) -> Result<ModelConfig> {
    let (r, top) = read_top(infos, "RooStats::ModelConfig", object, origin)?;
    let mut budget = ExtractBudget::for_buffer(object.len());
    extract_model_config(r.object(top)?, &[], &mut budget)
}

fn extract_sampling_distribution(
    o: &Object,
    budget: &mut ExtractBudget,
) -> Result<SamplingDistribution> {
    if !o.is("RooStats::SamplingDistribution") {
        return Err(Error::Unsupported(format!(
            "{} where a RooStats::SamplingDistribution is expected",
            o.class
        )));
    }
    budget.charge(
        std::mem::size_of::<SamplingDistribution>(),
        "SamplingDistribution",
    )?;
    let name = charged_string(o, "fName", budget, "SamplingDistribution")?;
    let title = charged_string(o, "fTitle", budget, "SamplingDistribution")?;
    let var_name = charged_opt_string(o, "fVarName", budget, "SamplingDistribution")?;
    let values = charged_opt_doubles(o, "fSamplingDist", budget, "SamplingDistribution")?;
    let weights = charged_opt_doubles(o, "fSampleWeights", budget, "SamplingDistribution")?;
    Ok(SamplingDistribution {
        name,
        title,
        var_name,
        values,
        weights,
    })
}

fn extract_hypo_test_result(
    r: &Reader,
    o: &Object,
    budget: &mut ExtractBudget,
) -> Result<HypoTestResult> {
    if !o.is("RooStats::HypoTestResult") {
        return Err(Error::Unsupported(format!(
            "{} where a RooStats::HypoTestResult is expected",
            o.class
        )));
    }
    budget.charge(std::mem::size_of::<HypoTestResult>(), "HypoTestResult")?;
    let name = charged_string(o, "fName", budget, "HypoTestResult")?;
    let title = charged_string(o, "fTitle", budget, "HypoTestResult")?;
    let null_distribution = match o.get("fNullDistr") {
        Some(v) => r
            .pointee(v, "HypoTestResult::fNullDistr")?
            .map(|sd| extract_sampling_distribution(sd, budget))
            .transpose()?,
        None => None,
    };
    let alt_distribution = match o.get("fAltDistr") {
        Some(v) => r
            .pointee(v, "HypoTestResult::fAltDistr")?
            .map(|sd| extract_sampling_distribution(sd, budget))
            .transpose()?,
        None => None,
    };
    Ok(HypoTestResult {
        name,
        title,
        null_pvalue: float(o, "fNullPValue")?,
        alternate_pvalue: float(o, "fAlternatePValue")?,
        null_pvalue_error: o
            .get("fNullPValueError")
            .and_then(Value::as_f64)
            .unwrap_or(0.0),
        alternate_pvalue_error: o
            .get("fAlternatePValueError")
            .and_then(Value::as_f64)
            .unwrap_or(0.0),
        test_statistic_data: float(o, "fTestStatisticData")?,
        pvalue_is_right_tail: boolean(o, "fPValueIsRightTail")?,
        background_is_alt: o
            .get("fBackgroundIsAlt")
            .and_then(Value::as_bool)
            .unwrap_or(false),
        null_distribution,
        alt_distribution,
    })
}

/// The `RooStats::HypoTestResult` in a key's object bytes (`RootFile::read_object`), with the file's streamer infos.
pub fn parse_hypo_test_result(
    infos: &[StreamerInfo],
    object: &[u8],
    origin: u64,
) -> Result<HypoTestResult> {
    let table = Infos::new(infos);
    parse_hypo_test_result_with_table(&table, object, origin)
}

fn parse_hypo_test_result_with_table(
    infos: &Infos,
    object: &[u8],
    origin: u64,
) -> Result<HypoTestResult> {
    let (r, top) = read_top(infos, "RooStats::HypoTestResult", object, origin)?;
    let mut budget = ExtractBudget::for_buffer(object.len());
    extract_hypo_test_result(&r, r.object(top)?, &mut budget)
}

// ---------------------------------------------------------------------------
// HypoTestInverterResult math: exact ROOT 6.38 asymptotic + toy expected limits
// ---------------------------------------------------------------------------

/// Complementary error function `erfc(x)` using W. J. Cody's rational Chebyshev approximations
/// (matching IEEE 754 `erfc` to ~1-2 ULPs across all `f64`).
#[allow(clippy::excessive_precision)]
fn erfc_approx(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x == f64::INFINITY {
        return 0.0;
    }
    if x == f64::NEG_INFINITY {
        return 2.0;
    }
    let ax = x.abs();
    if ax < 0.46875 {
        const A: [f64; 5] = [
            3.16112374387056560e00,
            1.13864154151050156e02,
            3.77485237685302021e02,
            3.20937758913846947e03,
            1.85777706184603153e-1,
        ];
        const B: [f64; 4] = [
            2.36012909523441209e01,
            2.44024637934444173e02,
            1.28261652607737228e03,
            2.84423683343917062e03,
        ];
        let ysq = x * x;
        let mut xnum = A[4] * ysq;
        let mut xden = ysq;
        for i in 0..3 {
            xnum = (xnum + A[i]) * ysq;
            xden = (xden + B[i]) * ysq;
        }
        let erf_x = x * (xnum + A[3]) / (xden + B[3]);
        return 1.0 - erf_x;
    }
    let res = if ax <= 4.0 {
        const C: [f64; 9] = [
            5.64188496988670089e-1,
            8.88314979438837594e00,
            6.61191906371416295e01,
            2.98635138197400131e02,
            8.81952221241769090e02,
            1.71204761263407058e03,
            2.05107837782607147e03,
            1.23033935479799725e03,
            2.15311535474403846e-8,
        ];
        const D: [f64; 8] = [
            1.57449261107098347e01,
            1.17693950891312499e02,
            5.37181101862009858e02,
            1.62138957456669019e03,
            3.29079923573345963e03,
            4.36261909014324716e03,
            3.43936767414372164e03,
            1.23033935480374942e03,
        ];
        let mut xnum = C[8] * ax;
        let mut xden = ax;
        for i in 0..7 {
            xnum = (xnum + C[i]) * ax;
            xden = (xden + D[i]) * ax;
        }
        let r = (xnum + C[7]) / (xden + D[7]);
        let ysq = (ax * 16.0).floor() / 16.0;
        let del = (ax - ysq) * (ax + ysq);
        (-ysq * ysq).exp() * (-del).exp() * r
    } else if ax < 26.543 {
        const P: [f64; 6] = [
            3.05326634961232344e-1,
            3.60344899949804439e-1,
            1.25781726111229246e-1,
            1.60837851487422766e-2,
            6.58749161529837803e-4,
            1.63153871373020978e-2,
        ];
        const Q: [f64; 5] = [
            2.56852019228982242e00,
            1.87295284992346047e00,
            5.27905102951428412e-1,
            6.05183413124413191e-2,
            2.33520497626869185e-3,
        ];
        let ysq = 1.0 / (ax * ax);
        let mut xnum = P[5] * ysq;
        let mut xden = ysq;
        for i in 0..4 {
            xnum = (xnum + P[i]) * ysq;
            xden = (xden + Q[i]) * ysq;
        }
        let r = ysq * (xnum + P[4]) / (xden + Q[4]);
        let r = (0.5 * std::f64::consts::FRAC_2_SQRT_PI - r) / ax;
        let ysq = (ax * 16.0).floor() / 16.0;
        let del = (ax - ysq) * (ax + ysq);
        (-ysq * ysq).exp() * (-del).exp() * r
    } else {
        0.0
    };
    if x < 0.0 {
        2.0 - res
    } else {
        res
    }
}

/// `ROOT::Math::normal_cdf(x, 1.0)`.
fn normal_cdf(x: f64) -> f64 {
    0.5 * erfc_approx(-x * std::f64::consts::FRAC_1_SQRT_2)
}

/// `ROOT::Math::normal_cdf_c(x, 1.0)`.
fn normal_cdf_c(x: f64) -> f64 {
    0.5 * erfc_approx(x * std::f64::consts::FRAC_1_SQRT_2)
}

/// `RooStats::AsymptoticCalculator::GetExpectedPValues(pnull, palt, nsigma, usecls, oneSided)`.
///
/// For one-sided scans, computes `Phi_c(Phi_c^{-1}(pnull) - Phi_c^{-1}(palt) - nsigma)` (divided by
/// `Phi(nsigma)` when `use_cls`). For two-sided scans, matches ROOT 6.38's non-central chi-square
/// `AsymptoticCalculator::GetExpectedPValues`: solves `Phi_c(sq - B) + Phi_c(sq + B) = palt` for
/// `B >= 0` (where `sq = Phi_c^{-1}(pnull / 2)`), then solves `Phi_c(x - B) + Phi_c(x + B) = Phi(nsigma)`
/// for `x >= 0`, returning `2 * Phi_c(x)` (or `-1.0` when no root exists, e.g. `palt < pnull`).
fn asymptotic_expected_pvalue(
    pnull: f64,
    palt: f64,
    nsigma: f64,
    use_cls: bool,
    one_sided: bool,
) -> f64 {
    if !pnull.is_finite()
        || !palt.is_finite()
        || pnull < 0.0
        || palt < 0.0
        || pnull > 1.0
        || palt > 1.0
    {
        return -1.0;
    }
    if one_sided {
        let d = normal_quantile_c(pnull, 1.0) - normal_quantile_c(palt, 1.0);
        if d.is_nan() {
            return -1.0;
        }
        let clsb = normal_cdf_c(d - nsigma);
        if use_cls {
            let clb = normal_cdf(nsig_clamped(nsigma));
            if clb == 0.0 {
                0.0
            } else {
                clsb / clb
            }
        } else {
            clsb
        }
    } else {
        // Two-sided: ROOT's AsymptoticCalculator returns p_sb from the non-central chi-square
        // distribution (and returns identical values for use_cls = true/false).
        if pnull == 0.0 || palt < pnull {
            return -1.0;
        }
        let sq = normal_quantile_c(0.5 * pnull, 1.0);
        if !sq.is_finite() {
            return -1.0;
        }
        // Step 1: solve f(B) = normal_cdf_c(sq - B) + normal_cdf_c(sq + B) - palt == 0 for B >= 0.
        // f(0) = pnull - palt <= 0, and f(B) increases monotonically toward 1 - palt >= 0.
        let b = if (palt - pnull).abs() == 0.0 {
            0.0
        } else if palt >= 1.0 {
            return -1.0;
        } else {
            let f = |bv: f64| normal_cdf_c(sq - bv) + normal_cdf_c(sq + bv) - palt;
            let (mut lo, mut hi) = (0.0f64, 20.0f64);
            while f(hi) < 0.0 && hi < 200.0 {
                hi *= 2.0;
            }
            if f(hi) < 0.0 {
                return -1.0;
            }
            for _ in 0..80 {
                let mid = 0.5 * (lo + hi);
                if f(mid) <= 0.0 {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            0.5 * (lo + hi)
        };
        // Step 2: solve g(x) = normal_cdf_c(x - B) + normal_cdf_c(x + B) - normal_cdf(nsigma) == 0 for x >= 0.
        // g(0) = 1 - Phi(nsigma) >= 0, and g(x) decreases monotonically toward -Phi(nsigma) <= 0.
        let target_alt = normal_cdf(nsigma);
        let g = |x: f64| normal_cdf_c(x - b) + normal_cdf_c(x + b) - target_alt;
        let (mut lo, mut hi) = (0.0f64, (b + nsigma.abs() + 10.0).max(20.0));
        while g(hi) > 0.0 && hi < 200.0 {
            hi *= 2.0;
        }
        for _ in 0..80 {
            let mid = 0.5 * (lo + hi);
            if g(mid) >= 0.0 {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let x = 0.5 * (lo + hi);
        (2.0 * normal_cdf_c(x)).clamp(0.0, 1.0)
    }
}

fn nsig_clamped(nsigma: f64) -> f64 {
    nsigma
}

/// `ROOT::TMath::Quantiles` (Hyndman & Fan Type 7, `alpha = 1, beta = 1`) on a sorted slice.
fn tmath_quantile(sorted: &[f64], prob: f64) -> f64 {
    if sorted.is_empty() {
        return f64::NAN;
    }
    if sorted.len() == 1 || prob <= 0.0 {
        return sorted[0];
    }
    if prob >= 1.0 {
        return sorted[sorted.len() - 1];
    }
    let x = (sorted.len() - 1) as f64 * prob;
    let lo = x.floor() as usize;
    let frac = x - lo as f64;
    if lo + 1 >= sorted.len() {
        sorted[sorted.len() - 1]
    } else {
        (1.0 - frac) * sorted[lo] + frac * sorted[lo + 1]
    }
}

/// `RooStats::SamplingDistribution::Integral(x, +inf)` (right tail, `lowClosed = true`)
/// or `Integral(-inf, x)` (left tail, `highClosed = true`).
fn sampling_dist_tail(sd: &SamplingDistribution, x: f64, right_tail: bool) -> f64 {
    let mut sum = 0.0;
    let mut total = 0.0;
    let has_w = sd.weights.len() == sd.values.len();
    for (i, &v) in sd.values.iter().enumerate() {
        let w = if has_w { sd.weights[i] } else { 1.0 };
        total += w;
        if (right_tail && v >= x) || (!right_tail && v <= x) {
            sum += w;
        }
    }
    if total == 0.0 {
        0.0
    } else {
        sum / total
    }
}

/// Pre-sorted prefix/suffix weight index for `O(log N)` tail queries on large `SamplingDistribution`s.
struct TailIndex {
    vals: Vec<f64>,
    prefix: Vec<f64>,
    suffix: Vec<f64>,
    total: f64,
}

impl TailIndex {
    fn new(sd: &SamplingDistribution) -> Self {
        let has_w = sd.weights.len() == sd.values.len();
        let mut pairs: Vec<(f64, f64)> = Vec::with_capacity(sd.values.len());
        let mut total = 0.0;
        for (i, &v) in sd.values.iter().enumerate() {
            let w = if has_w { sd.weights[i] } else { 1.0 };
            total += w;
            if !v.is_nan() {
                pairs.push((v, w));
            }
        }
        pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
        let n = pairs.len();
        let mut vals = Vec::with_capacity(n);
        let mut prefix = Vec::with_capacity(n + 1);
        prefix.push(0.0);
        let mut acc = 0.0;
        for &(v, w) in &pairs {
            vals.push(v);
            acc += w;
            prefix.push(acc);
        }
        let mut suffix = vec![0.0; n + 1];
        let mut racc = 0.0;
        for i in (0..n).rev() {
            racc += pairs[i].1;
            suffix[i] = racc;
        }
        TailIndex {
            vals,
            prefix,
            suffix,
            total,
        }
    }

    fn tail(&self, x: f64, right_tail: bool) -> f64 {
        if self.total == 0.0 || x.is_nan() {
            return 0.0;
        }
        let sum = if right_tail {
            let idx = self.vals.partition_point(|&v| v < x);
            self.suffix[idx]
        } else {
            let idx = self.vals.partition_point(|&v| v <= x);
            self.prefix[idx]
        };
        sum / self.total
    }
}

/// Not-a-knot cubic spline coefficients matching ROOT's default `TSpline3` (used for `kSpline`).
struct NaturalSpline<'a> {
    xs: &'a [f64],
    ys: &'a [f64],
    b: Vec<f64>,
    c: Vec<f64>,
    d: Vec<f64>,
}

impl<'a> NaturalSpline<'a> {
    fn build(xs: &'a [f64], ys: &'a [f64]) -> Option<Self> {
        let n = xs.len();
        if n < 3 || ys.len() != n {
            return None;
        }
        if !xs.iter().all(|x| x.is_finite()) || !ys.iter().all(|y| y.is_finite()) {
            return None;
        }
        let mut h = vec![0.0; n - 1];
        for i in 0..n - 1 {
            h[i] = xs[i + 1] - xs[i];
            if !h[i].is_finite() || h[i] <= 0.0 {
                return None;
            }
        }
        let mut rhs = vec![0.0; n];
        for i in 1..n - 1 {
            rhs[i] = 3.0 * ((ys[i + 1] - ys[i]) / h[i] - (ys[i] - ys[i - 1]) / h[i - 1]);
        }
        let mut c = vec![0.0; n];
        if n == 3 {
            let denom = 3.0 * (h[0] + h[1]);
            if denom == 0.0 {
                return None;
            }
            let c0 = rhs[1] / denom;
            c = vec![c0, c0, c0];
        } else {
            // Eliminate c[0] and c[n-1] via not-a-knot conditions (d[0] = d[1] and d[n-3] = d[n-2]),
            // leaving an (n-2)x(n-2) tridiagonal system for c[1..n-1].
            let m = n - 2;
            let mut sub = vec![0.0; m];
            let mut diag = vec![0.0; m];
            let mut sup = vec![0.0; m];
            let mut r = vec![0.0; m];
            for k in 0..m {
                sub[k] = h[k];
                diag[k] = 2.0 * (h[k] + h[k + 1]);
                sup[k] = h[k + 1];
                r[k] = rhs[k + 1];
            }
            diag[0] += sub[0] * (h[0] + h[1]) / h[1];
            sup[0] -= sub[0] * h[0] / h[1];
            sub[0] = 0.0;
            diag[m - 1] += sup[m - 1] * (h[n - 3] + h[n - 2]) / h[n - 3];
            sub[m - 1] -= sup[m - 1] * h[n - 2] / h[n - 3];
            sup[m - 1] = 0.0;

            for k in 1..m {
                if diag[k - 1] == 0.0 || !diag[k - 1].is_finite() {
                    return None;
                }
                let w = sub[k] / diag[k - 1];
                diag[k] -= w * sup[k - 1];
                r[k] -= w * r[k - 1];
            }
            if diag[m - 1] == 0.0 || !diag[m - 1].is_finite() {
                return None;
            }
            let mut cm = vec![0.0; m];
            cm[m - 1] = r[m - 1] / diag[m - 1];
            for k in (0..m - 1).rev() {
                if diag[k] == 0.0 || !diag[k].is_finite() {
                    return None;
                }
                cm[k] = (r[k] - sup[k] * cm[k + 1]) / diag[k];
            }
            c[1..n - 1].copy_from_slice(&cm);
            c[0] = ((h[0] + h[1]) * c[1] - h[0] * c[2]) / h[1];
            c[n - 1] = ((h[n - 3] + h[n - 2]) * c[n - 2] - h[n - 2] * c[n - 3]) / h[n - 3];
        }
        let mut b = vec![0.0; n - 1];
        let mut d = vec![0.0; n - 1];
        for j in 0..n - 1 {
            b[j] = (ys[j + 1] - ys[j]) / h[j] - h[j] * (c[j + 1] + 2.0 * c[j]) / 3.0;
            d[j] = (c[j + 1] - c[j]) / (3.0 * h[j]);
        }
        if !b.iter().all(|v| v.is_finite())
            || !c.iter().all(|v| v.is_finite())
            || !d.iter().all(|v| v.is_finite())
        {
            return None;
        }
        Some(NaturalSpline { xs, ys, b, c, d })
    }

    fn eval(&self, x: f64) -> f64 {
        let n = self.xs.len();
        let i = self
            .xs
            .partition_point(|&xi| xi <= x)
            .saturating_sub(1)
            .min(n - 2);
        let dx = x - self.xs[i];
        self.ys[i] + self.b[i] * dx + self.c[i] * dx * dx + self.d[i] * dx * dx * dx
    }
}

/// Find crossing `y(x) = target` on sorted `(xs, ys)`, matching `HypoTestInverterResult::GetGraphX`
/// and `FindInterpolatedLimit` in ROOT 6.38.
fn find_graph_crossing(
    raw_xs: &[f64],
    raw_ys: &[f64],
    target: f64,
    low_search: bool,
    use_spline: bool,
    poi_bounds: Option<(f64, f64)>,
) -> f64 {
    if !target.is_finite() {
        return f64::NAN;
    }
    // Filter out invalid scan points (negative p-values such as CLs == -1 when CLb == 0, or non-finite values).
    let mut xs = Vec::with_capacity(raw_xs.len());
    let mut ys = Vec::with_capacity(raw_ys.len());
    for (&x, &y) in raw_xs.iter().zip(raw_ys.iter()) {
        if x.is_finite() && y.is_finite() && y >= 0.0 {
            xs.push(x);
            ys.push(y);
        }
    }
    let n = xs.len();
    if n == 0 {
        return f64::NAN;
    }
    if n == 1 {
        return xs[0];
    }
    let (poi_min, poi_max) = poi_bounds.unwrap_or((xs[0], xs[n - 1]));

    // Locate the peak p-value (`imax`): lower-limit crossings lie to the left (`0..imax`),
    // upper-limit crossings to the right (`imax..n`).
    let mut imax = 0usize;
    for i in 1..n {
        if ys[i] > ys[imax] {
            imax = i;
        }
    }

    // Check out-of-range cases matching ROOT 6.38 `FindInterpolatedLimit`.
    if ys.iter().all(|&y| y > target) {
        return if low_search { poi_min } else { poi_max };
    }
    if ys[imax] < target {
        // All p-values are below target: return the same bound for both lower and upper
        // limits (matching ROOT and never producing an inverted interval `lower > upper`).
        return if imax < n / 2 { poi_min } else { poi_max };
    }

    // Search ONLY on the appropriate side of `imax`:
    // - `low_search = true`: rising crossing in `0..imax`; if none (e.g. falling curve), return `poi_min`.
    // - `low_search = false`: falling crossing in `imax..n - 1`; if none (e.g. rising curve), return `poi_max`.
    let seg = if low_search {
        (0..imax)
            .rev()
            .find(|&i| ys[i] <= target && ys[i + 1] >= target)
    } else {
        (imax..n - 1)
            .rev()
            .find(|&i| ys[i] >= target && ys[i + 1] <= target)
    };
    let Some(i) = seg else {
        return if low_search { poi_min } else { poi_max };
    };
    let (x0, x1) = (xs[i], xs[i + 1]);
    let (y0, y1) = (ys[i], ys[i + 1]);
    if (y0 - target).abs() == 0.0 {
        return x0;
    }
    if (y1 - target).abs() == 0.0 {
        return x1;
    }
    let linear = || {
        let dy = y1 - y0;
        if dy == 0.0 {
            0.5 * (x0 + x1)
        } else {
            x0 + (x1 - x0) * (target - y0) / dy
        }
    };
    if !use_spline || n < 3 {
        return linear();
    }
    let Some(spline) = NaturalSpline::build(&xs, &ys) else {
        return linear();
    };
    let (mut a, mut b) = (x0, x1);
    let mut fa = spline.eval(a) - target;
    let fb = spline.eval(b) - target;
    if !fa.is_finite() || !fb.is_finite() || (fa > 0.0) == (fb > 0.0) {
        return linear();
    }
    for _ in 0..80 {
        let mid = 0.5 * (a + b);
        let fm = spline.eval(mid) - target;
        if !fm.is_finite() {
            return linear();
        }
        if fm == 0.0 || (b - a).abs() <= 1e-12 * (1.0 + mid.abs()) {
            return mid;
        }
        if (fa > 0.0) == (fm > 0.0) {
            a = mid;
            fa = fm;
        } else {
            b = mid;
        }
    }
    0.5 * (a + b)
}

/// Compute `(exp_m2, exp_m1, exp_0, exp_p1, exp_p2)` matching `HypoTestInverterResult::GetExpectedUpperLimit`.
fn compute_expected_limits(
    points: &[HypoTestInverterPoint],
    confidence_level: f64,
    use_cls: bool,
    is_two_sided: bool,
    use_spline: bool,
    poi_bounds: Option<(f64, f64)>,
) -> [f64; 5] {
    if points.is_empty() {
        return [f64::NAN; 5];
    }
    // ROOT crosses at `alpha = 1 - CL` for both one-sided and two-sided scans (two-sided p-values are already two-sided).
    let target = 1.0 - confidence_level;

    // Sort scan points by x ascending.
    let mut order: Vec<usize> = (0..points.len()).collect();
    order.sort_by(|&a, &b| points[a].x.total_cmp(&points[b].x));

    let has_bg_dist = points.iter().any(|p| {
        if p.result.background_is_alt {
            p.result
                .alt_distribution
                .as_ref()
                .is_some_and(|d| !d.values.is_empty())
        } else {
            p.result
                .null_distribution
                .as_ref()
                .is_some_and(|d| !d.values.is_empty())
        }
    });
    let is_asymptotic = !has_bg_dist;

    // Gather expected p-value distributions per scan point (in sorted-x order).
    let mut xs: Vec<f64> = Vec::with_capacity(order.len());
    let mut exp_dists: Vec<Vec<f64>> = Vec::with_capacity(order.len());
    for &idx in &order {
        let p = &points[idx];
        let mut vals = if let Some(ref sd) = p.expected_pvalues {
            sd.values.clone()
        } else if let (Some(ref nd), Some(ref ad)) =
            (&p.result.null_distribution, &p.result.alt_distribution)
        {
            let bg = if p.result.background_is_alt { ad } else { nd };
            let mut v = Vec::with_capacity(bg.values.len());
            let use_index = nd.values.len() > 64 || ad.values.len() > 64;
            let nd_idx = use_index.then(|| TailIndex::new(nd));
            let ad_idx = use_index.then(|| TailIndex::new(ad));
            for &t in &bg.values {
                let p_null = match &nd_idx {
                    Some(idx) => idx.tail(t, p.result.pvalue_is_right_tail),
                    None => sampling_dist_tail(nd, t, p.result.pvalue_is_right_tail),
                };
                let p_alt = match &ad_idx {
                    Some(idx) => idx.tail(t, p.result.pvalue_is_right_tail),
                    None => sampling_dist_tail(ad, t, p.result.pvalue_is_right_tail),
                };
                let clsb = if p.result.background_is_alt {
                    p_null
                } else {
                    p_alt
                };
                let clb = if p.result.background_is_alt {
                    p_alt
                } else {
                    p_null
                };
                if use_cls {
                    if clb > 0.0 {
                        v.push(clsb / clb);
                    }
                } else {
                    v.push(clsb);
                }
            }
            v
        } else {
            // AsymptoticCalculator expected p-values for nsig = -5, -4, ..., +5 (11 points).
            // Respect `background_is_alt`: pass (p_s+b, p_b) = (cls_b, cl_b).
            let p_sb = p.result.cls_b();
            let p_b = p.result.cl_b();
            (0..11)
                .map(|k| {
                    let nsig = -5.0 + k as f64;
                    asymptotic_expected_pvalue(p_sb, p_b, nsig, use_cls, !is_two_sided)
                })
                .collect()
        };
        if !is_asymptotic {
            vals.retain(|v| v.is_finite() && *v >= 0.0);
            vals.sort_by(f64::total_cmp);
        }
        if !vals.is_empty() {
            xs.push(p.x);
            exp_dists.push(vals);
        }
    }

    if exp_dists.is_empty() {
        return [f64::NAN; 5];
    }

    let total_len: usize = exp_dists.iter().map(Vec::len).sum();
    let n_samples = (total_len / exp_dists.len()).clamp(10, MAX_LIMIT_DIST_SAMPLES);
    let uniform_len = exp_dists.iter().all(|v| v.len() == n_samples);

    let mut limit_dist = Vec::with_capacity(n_samples);
    let mut ys = vec![0.0; xs.len()];
    for j in 0..n_samples {
        for (i, dist) in exp_dists.iter().enumerate() {
            ys[i] = if uniform_len {
                dist[j]
            } else {
                // Match ROOT `GetLimitDistribution` / `TMath::Quantiles` type 1 at p = (j + 1) / n_samples.
                let nppm = dist.len() as f64 * ((j + 1) as f64 / n_samples as f64).min(1.0);
                let eps = 4.0 * f64::EPSILON;
                let jj = (nppm + eps).floor();
                let g = nppm - jj;
                let k = if g < eps {
                    (jj as usize).saturating_sub(1)
                } else {
                    jj as usize
                }
                .min(dist.len() - 1);
                dist[k]
            };
        }
        limit_dist.push(find_graph_crossing(
            &xs, &ys, target, false, use_spline, poi_bounds,
        ));
    }

    let sigmas = [-2.0f64, -1.0, 0.0, 1.0, 2.0];
    let mut out = [f64::NAN; 5];
    if is_asymptotic {
        // Asymptotic mode indexes the limit distribution over [-fgAsymptoticMaxSigma, +fgAsymptoticMaxSigma] ([-5, +5]).
        let m = limit_dist.len();
        for (k, &nsig) in sigmas.iter().enumerate() {
            let idx = if m == 11 {
                ((nsig + 5.0).round() as isize).clamp(0, 10) as usize
            } else {
                let p = (nsig + 5.0) / 10.0;
                ((p * m as f64).floor() as isize).clamp(0, (m - 1) as isize) as usize
            };
            out[k] = limit_dist[idx];
        }
    } else {
        limit_dist.retain(|v| v.is_finite());
        limit_dist.sort_by(f64::total_cmp);
        for (k, &nsig) in sigmas.iter().enumerate() {
            out[k] = tmath_quantile(&limit_dist, normal_cdf(nsig));
        }
    }
    out
}

fn extract_hypo_test_inverter_result(
    r: &Reader,
    o: &Object,
    budget: &mut ExtractBudget,
) -> Result<HypoTestInverterResult> {
    if !o.is("RooStats::HypoTestInverterResult") {
        return Err(Error::Unsupported(format!(
            "{} where a RooStats::HypoTestInverterResult is expected",
            o.class
        )));
    }
    budget.charge(
        std::mem::size_of::<HypoTestInverterResult>(),
        "HypoTestInverterResult",
    )?;
    let name = charged_string(o, "fName", budget, "HypoTestInverterResult")?;
    let title = charged_string(o, "fTitle", budget, "HypoTestInverterResult")?;
    let confidence_level = float(o, "fConfidenceLevel")?;
    let use_cls = boolean(o, "fUseCLs")?;
    let is_two_sided = boolean(o, "fIsTwoSided")?;
    let use_spline = o
        .get("fInterpolOption")
        .and_then(Value::as_i64)
        .unwrap_or(0)
        == 1;
    let raw_upper = float(o, "fUpperLimit")?;
    let raw_lower = float(o, "fLowerLimit")?;
    let upper_limit_error = o
        .get("fUpperLimitError")
        .and_then(Value::as_f64)
        .unwrap_or(0.0);
    let lower_limit_error = o
        .get("fLowerLimitError")
        .and_then(Value::as_f64)
        .unwrap_or(0.0);

    // Optional POI range from SimpleInterval::fParameters.
    let poi_bounds = match o.get("fParameters") {
        Some(Value::Object(set)) => collection(r, set)?
            .into_iter()
            .find(|v| v.class == "RooRealVar")
            .and_then(|v| variable_bounds(r, v).ok())
            .filter(|(lo, hi)| lo.is_finite() && hi.is_finite()),
        _ => None,
    };

    let xs = charged_opt_doubles(o, "fXValues", budget, "HypoTestInverterResult")?;
    let y_objs = ptr_list(r, o, "fYObjects")?;
    if y_objs.len() != xs.len() {
        return Err(Error::Unsupported(format!(
            "HypoTestInverterResult {name}: {} fYObjects for {} fXValues",
            y_objs.len(),
            xs.len()
        )));
    }
    let exp_objs = if o.get("fExpPValues").is_some() {
        ptr_list(r, o, "fExpPValues")?
    } else {
        Vec::new()
    };

    budget.charge_n(
        xs.len(),
        std::mem::size_of::<HypoTestInverterPoint>(),
        "HypoTestInverterResult",
    )?;
    let mut points = Vec::with_capacity(xs.len());
    for i in 0..xs.len() {
        let htr_obj = y_objs[i].ok_or_else(|| {
            Error::Unsupported(format!(
                "HypoTestInverterResult {name}: null HypoTestResult at index {i}"
            ))
        })?;
        let result = extract_hypo_test_result(r, htr_obj, budget)?;
        let expected_pvalues = match exp_objs.get(i).and_then(|opt| *opt) {
            Some(sd_obj) => Some(extract_sampling_distribution(sd_obj, budget)?),
            None => None,
        };
        points.push(HypoTestInverterPoint {
            x: xs[i],
            result,
            expected_pvalues,
        });
    }

    // Compute observed limits if SimpleInterval stored NaN (i.e. UpperLimit()/LowerLimit() not called before Write).
    let (upper_limit, lower_limit) =
        if (raw_upper.is_nan() || raw_lower.is_nan()) && !points.is_empty() {
            let mut order: Vec<usize> = (0..points.len()).collect();
            order.sort_by(|&a, &b| points[a].x.total_cmp(&points[b].x));
            let sxs: Vec<f64> = order.iter().map(|&i| points[i].x).collect();
            let sys: Vec<f64> = order
                .iter()
                .map(|&i| {
                    if use_cls {
                        points[i].result.cl_s()
                    } else {
                        points[i].result.cls_b()
                    }
                })
                .collect();
            let target = 1.0 - confidence_level;
            let ul = if raw_upper.is_nan() {
                find_graph_crossing(&sxs, &sys, target, false, use_spline, poi_bounds)
            } else {
                raw_upper
            };
            let ll = if raw_lower.is_nan() {
                if is_two_sided {
                    find_graph_crossing(&sxs, &sys, target, true, use_spline, poi_bounds)
                } else {
                    poi_bounds.map_or(0.0, |(lo, _)| lo)
                }
            } else {
                raw_lower
            };
            (ul, ll)
        } else {
            (raw_upper, raw_lower)
        };

    let [exp_m2, exp_m1, exp_0, exp_p1, exp_p2] = compute_expected_limits(
        &points,
        confidence_level,
        use_cls,
        is_two_sided,
        use_spline,
        poi_bounds,
    );

    Ok(HypoTestInverterResult {
        name,
        title,
        confidence_level,
        use_cls,
        is_two_sided,
        upper_limit,
        upper_limit_error,
        lower_limit,
        lower_limit_error,
        points,
        expected_limit: exp_0,
        expected_limit_minus_2sigma: exp_m2,
        expected_limit_minus_1sigma: exp_m1,
        expected_limit_plus_1sigma: exp_p1,
        expected_limit_plus_2sigma: exp_p2,
    })
}

/// The `RooStats::HypoTestInverterResult` in a key's object bytes (`RootFile::read_object`), with the file's
/// streamer infos.
pub fn parse_hypo_test_inverter_result(
    infos: &[StreamerInfo],
    object: &[u8],
    origin: u64,
) -> Result<HypoTestInverterResult> {
    let table = Infos::new(infos);
    parse_hypo_test_inverter_result_with_table(&table, object, origin)
}

fn parse_hypo_test_inverter_result_with_table(
    infos: &Infos,
    object: &[u8],
    origin: u64,
) -> Result<HypoTestInverterResult> {
    let (r, top) = read_top(infos, "RooStats::HypoTestInverterResult", object, origin)?;
    let mut budget = ExtractBudget::for_buffer(object.len());
    extract_hypo_test_inverter_result(&r, r.object(top)?, &mut budget)
}

// ===========================================================================
// Workspace extraction
// ===========================================================================

/// The entries of a data store: a `RooVectorDataStore`'s `_nEntries` (ROOT 5) or the length of its first column, a
/// `RooTreeDataStore`'s tree's `fEntries`, the sum over a `RooCompositeDataStore`'s components.
fn store_entries(r: &Reader, store: &Object, depth: usize) -> Result<Option<u64>> {
    let unsigned = |n: i64| {
        u64::try_from(n)
            .map_err(|_| Error::Unsupported(format!("{} with {n} entries", store.class)))
    };
    match store.class.as_str() {
        "RooVectorDataStore" => {
            if let Some(Value::Int(n)) = store.get("_nEntries") {
                return unsigned(*n).map(Some);
            }
            for list in ["_realStoreList", "_realfStoreList", "_catStoreList"] {
                if let Some(Value::Array(columns)) = store.get(list) {
                    if let Some(first) = columns.first() {
                        let column = r.pointee(first, list)?.ok_or_else(|| {
                            Error::Unsupported(format!("{list} holds a null pointer"))
                        })?;
                        return match column.get("_vec") {
                            Some(Value::Doubles(v)) => Ok(Some(v.len() as u64)),
                            Some(Value::Array(v)) => Ok(Some(v.len() as u64)),
                            other => Err(missing(column, "_vec", other)),
                        };
                    }
                }
            }
            Ok(Some(0))
        }
        "RooTreeDataStore" => match store.get("_tree") {
            Some(tree) => match r.pointee(tree, "RooTreeDataStore::_tree")? {
                None => Ok(None),
                Some(t) => unsigned(int(t, "fEntries")?).map(Some),
            },
            None => Err(missing(store, "_tree", None)),
        },
        "RooCompositeDataStore" if depth < 8 => {
            let Some(Value::Array(pairs)) = store.get("_dataMap") else {
                return Err(missing(store, "_dataMap", store.get("_dataMap")));
            };
            let mut total = 0u64;
            for p in pairs {
                let Value::Object(p) = p else {
                    return Err(Error::Unsupported("RooCompositeDataStore::_dataMap".into()));
                };
                let component = p
                    .get("second")
                    .map(|v| r.pointee(v, "RooCompositeDataStore::_dataMap"))
                    .transpose()?
                    .flatten();
                let Some(component) = component else {
                    return Err(Error::Unsupported(
                        "RooCompositeDataStore with a null component".into(),
                    ));
                };
                match store_entries(r, component, depth + 1)? {
                    Some(n) => {
                        total = total.checked_add(n).ok_or_else(|| {
                            Error::Unsupported("RooCompositeDataStore entry count overflows".into())
                        })?;
                    }
                    None => return Ok(None),
                }
            }
            Ok(Some(total))
        }
        other => Err(Error::Unsupported(format!("data store {other}"))),
    }
}

fn dataset(r: &Reader, d: &Object, budget: &mut ExtractBudget) -> Result<Dataset> {
    budget.charge(std::mem::size_of::<Dataset>(), "RooWorkspace dataset")?;
    let Node {
        class_name,
        name,
        title,
    } = charged_node(d, budget, "RooWorkspace dataset")?;
    if !d.is("RooAbsData") {
        return Err(Error::Unsupported(format!(
            "{class_name} {name} in a workspace's data list"
        )));
    }
    let store = match d.get("_dstore") {
        Some(store) => r.pointee(store, "RooAbsData::_dstore")?,
        None => return Err(missing(d, "_dstore", None)),
    };
    let entries = match store {
        Some(store) => store_entries(r, store, 0)?,
        None => Some(0),
    };
    // RooTreeDataStore::makeTreeName.
    let tree = match store {
        Some(store) if entries.is_none() && store.class == "RooTreeDataStore" => {
            let sname = str_ref(store, "fName")?;
            let stitle = str_ref(store, "fTitle")?;
            budget.charge(
                "RooTreeDataStore__"
                    .len()
                    .saturating_add(sname.len())
                    .saturating_add(stitle.len()),
                "RooWorkspace dataset",
            )?;
            Some(format!(
                "RooTreeDataStore_{sname}_{}",
                stitle.replace([' ', '-'], "_")
            ))
        }
        _ => None,
    };
    let weight_variable = match store {
        Some(store)
            if d.class == "RooDataSet"
                && (store.class == "RooVectorDataStore" || store.class == "RooTreeDataStore") =>
        {
            match store
                .get("_wgtVar")
                .map(|v| r.pointee(v, "_wgtVar"))
                .transpose()?
                .flatten()
            {
                Some(v) => Some(budget.clone_str(node_name_str(v), "RooWorkspace dataset")?),
                None => None,
            }
        }
        _ => None,
    };
    let sum_entries = match (d.class.as_str(), store) {
        ("RooDataHist", _) => hist_sum(r, d)?,
        ("RooDataSet", Some(store)) if store.class == "RooVectorDataStore" => {
            match store.get("_sumWeight") {
                Some(Value::Float(sum)) => Some(*sum),
                _ => None,
            }
        }
        ("RooDataSet", Some(store))
            if store.class == "RooTreeDataStore" && weight_variable.is_none() =>
        {
            entries.map(|n| n as f64)
        }
        _ => None,
    };
    Ok(Dataset {
        class_name,
        name,
        title,
        entries,
        tree,
        sum_entries,
        weight_variable,
    })
}

/// `RooDataHist::sumEntries()`: `ROOT::Math::KahanSum<double>::Accumulate(_wgt, _wgt + _arrSize).Sum()`, where
/// `_arrSize` is what `RooDataHist::initialize` recomputes on reading, the product of its variables' bin counts.
/// `None` when those cannot be counted here or do not match the weights in the file.
fn hist_sum(r: &Reader, d: &Object) -> Result<Option<f64>> {
    let (Some(Value::Doubles(weights)), Some(Value::Int(size))) =
        (d.get("_wgt"), d.get("_arrSize"))
    else {
        return Ok(None);
    };
    let Some(Value::Object(vars)) = d.get("_vars") else {
        return Ok(None);
    };
    let mut bins: u64 = 1;
    for v in collection(r, vars)? {
        let n = match v.class.as_str() {
            "RooRealVar" => match v
                .get("_binning")
                .map(|b| r.pointee(b, "RooRealVar::_binning"))
                .transpose()?
                .flatten()
            {
                Some(b) if b.class == "RooUniformBinning" || b.class == "RooBinning" => {
                    match b.get("_nbins") {
                        Some(Value::Int(n)) if *n >= 0 => *n as u64,
                        _ => return Ok(None),
                    }
                }
                Some(b) if b.class == "RooRangeBinning" => 1,
                _ => return Ok(None),
            },
            "RooCategory" => category_state_count(r, v)? as u64,
            _ => return Ok(None),
        };
        bins = bins.saturating_mul(n);
    }
    if u64::try_from(*size).ok() != Some(bins) || weights.len() as u64 != bins {
        return Ok(None);
    }
    Ok(Some(kahan_sum(weights)))
}

/// Unwrap a `RooTObjWrap` (returning its first wrapped object) or return the object itself.
fn unwrap_generic<'r>(r: &'r Reader, o: &'r Object) -> Result<&'r Object> {
    if o.class != "RooTObjWrap" {
        return Ok(o);
    }
    match linked_list(r, o, "_list")?.first() {
        Some(payload) => Ok(payload),
        None => Err(Error::Unsupported(format!(
            "RooTObjWrap {} wrapping nothing",
            node_name_str(o)
        ))),
    }
}

/// The `RooWorkspace` in a key's object bytes (`RootFile::read_object`), with the file's streamer infos.
pub fn parse_workspace(infos: &[StreamerInfo], object: &[u8], origin: u64) -> Result<Workspace> {
    let table = Infos::new(infos);
    read_workspace_with_ext(&table, object, origin).map(|(w, _)| w)
}

fn read_workspace_with_ext(
    infos: &Infos,
    object: &[u8],
    origin: u64,
) -> Result<(Workspace, Vec<(usize, ExternalTreeRef)>)> {
    let (r, top) = read_top(infos, "RooWorkspace", object, origin)?;
    let mut budget = ExtractBudget::for_buffer(object.len());
    let w = r.object(top)?;
    let owned = match w.get("_allOwnedNodes") {
        Some(Value::Object(set)) => collection(&r, set)?,
        other => return Err(missing(w, "_allOwnedNodes", other)),
    };
    let mut nodes = Vec::new();
    let mut variables = Vec::new();
    let mut categories = Vec::new();
    let mut hist_pdfs = Vec::new();
    let mut formulas = Vec::new();
    for o in owned {
        nodes.push(charged_node(
            o,
            &mut budget,
            "RooWorkspace::_allOwnedNodes",
        )?);
        match o.class.as_str() {
            "RooRealVar" => variables.push(variable(&r, o, &mut budget)?),
            "RooCategory" => categories.push(category(&r, o, &mut budget)?),
            "RooHistPdf" => hist_pdfs.push(extract_hist_pdf(&r, o, &mut budget)?),
            "RooFormulaVar" => formulas.push(extract_formula_var(&r, o, &mut budget)?),
            _ => {}
        }
    }
    // A list that the workspace's class version does not have (its streamer info has no such member: embedded data
    // and snapshots came with version 8 of ROOT 5.26 and later) is empty.
    let list = |name| {
        if w.get(name).is_none() {
            Ok(Vec::new())
        } else {
            linked_list(&r, w, name)
        }
    };

    let raw_data = list("_dataList")?;
    let mut datasets = Vec::with_capacity(raw_data.len());
    let mut data_hists = Vec::new();
    let mut data_sets = Vec::new();
    let mut pending_trees: Vec<(usize, ExternalTreeRef)> = Vec::new();
    for d in raw_data {
        datasets.push(dataset(&r, d, &mut budget)?);
        if d.class == "RooDataHist" {
            data_hists.push(extract_data_hist(&r, d, &mut budget)?);
        } else if d.class == "RooDataSet" {
            // Only extract Vector / Tree stores into `data_sets`; CompositeDataStore remains listed in `datasets`.
            let is_extractable = d
                .get("_dstore")
                .and_then(|s| r.pointee(s, "RooAbsData::_dstore").ok().flatten())
                .is_none_or(|s| {
                    matches!(s.class.as_str(), "RooVectorDataStore" | "RooTreeDataStore")
                });
            if is_extractable {
                let (ds, ext) = extract_data_set(&r, d, &mut budget)?;
                let idx = data_sets.len();
                data_sets.push(ds);
                if let Some(ext) = ext {
                    pending_trees.push((idx, ext));
                }
            }
        }
    }

    let embedded_datasets = list("_embeddedDataList")?
        .into_iter()
        .map(|d| dataset(&r, d, &mut budget))
        .collect::<Result<Vec<_>>>()?;

    let snapshots = list("_snapshots")?
        .into_iter()
        .map(|s| {
            let items = collection(&r, s)?;
            budget.charge(std::mem::size_of::<NamedSet>(), "RooWorkspace::_snapshots")?;
            let snap_name = charged_string(s, "_name", &mut budget, "RooWorkspace::_snapshots")?;
            let variables = items
                .iter()
                .filter(|v| v.class == "RooRealVar")
                .map(|v| variable(&r, v, &mut budget))
                .collect::<Result<Vec<_>>>()?;
            budget.charge_n(
                items.len(),
                std::mem::size_of::<String>(),
                "RooWorkspace::_snapshots",
            )?;
            let members = items
                .iter()
                .map(|o| budget.clone_str(node_name_str(o), "RooWorkspace::_snapshots"))
                .collect::<Result<Vec<_>>>()?;
            Ok(NamedSet {
                name: snap_name,
                members,
                variables,
            })
        })
        .collect::<Result<Vec<_>>>()?;
    let named_sets = match w.get("_namedSets") {
        Some(Value::Array(pairs)) => pairs
            .iter()
            .map(|p| match p {
                Value::Object(p) => match p.get("second") {
                    Some(Value::Object(set)) => {
                        let items = collection(&r, set)?;
                        budget
                            .charge(std::mem::size_of::<NamedSet>(), "RooWorkspace::_namedSets")?;
                        let set_name =
                            charged_string(p, "first", &mut budget, "RooWorkspace::_namedSets")?;
                        budget.charge_n(
                            items.len(),
                            std::mem::size_of::<String>(),
                            "RooWorkspace::_namedSets",
                        )?;
                        let members = items
                            .iter()
                            .map(|o| budget.clone_str(node_name_str(o), "RooWorkspace::_namedSets"))
                            .collect::<Result<Vec<_>>>()?;
                        Ok(NamedSet {
                            name: set_name,
                            members,
                            variables: Vec::new(),
                        })
                    }
                    other => Err(missing(p, "second", other)),
                },
                other => Err(Error::Unsupported(format!(
                    "RooWorkspace::_namedSets holds {}",
                    kind_of(other)
                ))),
            })
            .collect::<Result<Vec<_>>>()?,
        None => Vec::new(),
        other => return Err(missing(w, "_namedSets", other)),
    };

    let mut generic_objects = Vec::new();
    let mut model_configs = Vec::new();
    let mut hypo_test_results = Vec::new();
    let mut hypo_test_inverter_results = Vec::new();
    for raw in list("_genObjects")? {
        let payload = unwrap_generic(&r, raw)?;
        generic_objects.push(charged_node(
            payload,
            &mut budget,
            "RooWorkspace::_genObjects",
        )?);
        match payload.class.as_str() {
            "RooStats::ModelConfig" => {
                model_configs.push(extract_model_config(payload, &named_sets, &mut budget)?)
            }
            "RooStats::HypoTestResult" => {
                hypo_test_results.push(extract_hypo_test_result(&r, payload, &mut budget)?)
            }
            "RooStats::HypoTestInverterResult" => {
                hypo_test_inverter_results.push(extract_hypo_test_inverter_result(
                    &r,
                    payload,
                    &mut budget,
                )?);
            }
            _ => {}
        }
    }

    Ok((
        Workspace {
            name: charged_string(w, "fName", &mut budget, "RooWorkspace")?,
            title: charged_string(w, "fTitle", &mut budget, "RooWorkspace")?,
            nodes,
            variables,
            categories,
            datasets,
            embedded_datasets,
            snapshots,
            named_sets,
            generic_objects,
            data_hists,
            data_sets,
            hist_pdfs,
            formulas,
            model_configs,
            hypo_test_results,
            hypo_test_inverter_results,
        },
        pending_trees,
    ))
}

// ===========================================================================
// RootFile accessors
// ===========================================================================

impl<S: ByteSource> RootFile<S> {
    /// The object behind `key`, of one of `classes`, read by `parse`; an error names the key.
    fn roofit<T>(
        &self,
        key: &Key,
        classes: &[&str],
        parse: impl FnOnce(&Infos, &[u8], u64) -> Result<T>,
    ) -> Result<T> {
        if !classes.contains(&key.class_name.as_str()) {
            return Err(Error::KeyNotFound(format!(
                "{} is a {} not a {}",
                key.name,
                key.class_name,
                classes.join(" or ")
            )));
        }
        let table = self.streamer_table()?;
        let (object, origin) = self.read_object(key)?;
        parse(&table, &object, origin).map_err(|e| match e {
            Error::Format { offset, message } => Error::format(
                offset,
                format!("{} {}: {message}", key.class_name, key.name),
            ),
            Error::Unsupported(message) => {
                Error::Unsupported(format!("{} {}: {message}", key.class_name, key.name))
            }
            other => other,
        })
    }

    /// The `RooFitResult` behind `key`. Reuses the file's cached `StreamerTable` across calls.
    pub fn fit_result(&self, key: &Key) -> Result<FitResult> {
        self.roofit(key, &["RooFitResult"], parse_fit_result_with_table)
    }

    /// The `RooFitResult` at `path` (`fit_s`, `dir/fit_b`), found as `key_at` finds it.
    pub fn fit_result_at(&self, path: &str) -> Result<FitResult> {
        self.fit_result(&self.key_at(path)?)
    }

    /// The `RooRealVar`s of the `RooArgSet` or `RooArgList` behind `key`, in its order; a set holding anything else
    /// is refused.
    pub fn variables(&self, key: &Key) -> Result<Vec<Variable>> {
        let class = key.class_name.clone();
        self.roofit(
            key,
            &["RooArgSet", "RooArgList"],
            |table, object, origin| parse_variables_with_table(table, &class, object, origin),
        )
    }

    /// The variables of the `RooArgSet` or `RooArgList` at `path` (`nuisances_prefit`, `norm_fit_s`), found as
    /// `key_at` finds it.
    pub fn variables_at(&self, path: &str) -> Result<Vec<Variable>> {
        self.variables(&self.key_at(path)?)
    }

    /// The `RooDataHist` behind `key`.
    pub fn data_hist(&self, key: &Key) -> Result<DataHist> {
        self.roofit(key, &["RooDataHist"], parse_data_hist_with_table)
    }

    /// The `RooDataHist` at `path`, found as `key_at` finds it.
    pub fn data_hist_at(&self, path: &str) -> Result<DataHist> {
        self.data_hist(&self.key_at(path)?)
    }

    /// The `RooDataSet` behind `key`. If backed by an external `RooTreeDataStore_<name>_<title>` key in the
    /// top-level directory, its columns and weights are read from that tree; use `data_set_at` for subdirectories.
    pub fn data_set(&self, key: &Key) -> Result<DataSetData> {
        self.data_set_in(key, "")
    }

    /// The `RooDataSet` at `path`, found as `key_at` finds it.
    pub fn data_set_at(&self, path: &str) -> Result<DataSetData> {
        let path = path.trim_matches('/');
        self.data_set_in(
            &self.key_at(path)?,
            path.rsplit_once('/').map_or("", |(dir, _)| dir),
        )
    }

    fn data_set_in(&self, key: &Key, dir: &str) -> Result<DataSetData> {
        let (mut ds, ext) = self.roofit(key, &["RooDataSet"], parse_data_set_with_ext_table)?;
        if let Some(ext) = ext {
            let tree_path = if dir.is_empty() {
                ext.tree_key.clone()
            } else {
                format!("{dir}/{}", ext.tree_key)
            };
            let tree = self.tree_at(&tree_path)?;
            hydrate_tree_dataset(self, &tree, &mut ds, &ext)?;
        }
        Ok(ds)
    }

    /// The `RooHistPdf` behind `key`.
    pub fn hist_pdf(&self, key: &Key) -> Result<HistPdf> {
        self.roofit(key, &["RooHistPdf"], parse_hist_pdf_with_table)
    }

    /// The `RooHistPdf` at `path`, found as `key_at` finds it.
    pub fn hist_pdf_at(&self, path: &str) -> Result<HistPdf> {
        self.hist_pdf(&self.key_at(path)?)
    }

    /// The `RooFormulaVar` behind `key`.
    pub fn formula_var(&self, key: &Key) -> Result<FormulaVar> {
        self.roofit(key, &["RooFormulaVar"], parse_formula_var_with_table)
    }

    /// The `RooFormulaVar` at `path`, found as `key_at` finds it.
    pub fn formula_var_at(&self, path: &str) -> Result<FormulaVar> {
        self.formula_var(&self.key_at(path)?)
    }

    /// The `RooStats::ModelConfig` behind `key`.
    pub fn model_config(&self, key: &Key) -> Result<ModelConfig> {
        self.roofit(
            key,
            &["RooStats::ModelConfig"],
            parse_model_config_with_table,
        )
    }

    /// The `RooStats::ModelConfig` at `path`, found as `key_at` finds it.
    pub fn model_config_at(&self, path: &str) -> Result<ModelConfig> {
        self.model_config(&self.key_at(path)?)
    }

    /// The `RooStats::HypoTestResult` behind `key`.
    pub fn hypo_test_result(&self, key: &Key) -> Result<HypoTestResult> {
        self.roofit(
            key,
            &["RooStats::HypoTestResult"],
            parse_hypo_test_result_with_table,
        )
    }

    /// The `RooStats::HypoTestResult` at `path`, found as `key_at` finds it.
    pub fn hypo_test_result_at(&self, path: &str) -> Result<HypoTestResult> {
        self.hypo_test_result(&self.key_at(path)?)
    }

    /// The `RooStats::HypoTestInverterResult` behind `key`.
    pub fn hypo_test_inverter_result(&self, key: &Key) -> Result<HypoTestInverterResult> {
        self.roofit(
            key,
            &["RooStats::HypoTestInverterResult"],
            parse_hypo_test_inverter_result_with_table,
        )
    }

    /// The `RooStats::HypoTestInverterResult` at `path`, found as `key_at` finds it.
    pub fn hypo_test_inverter_result_at(&self, path: &str) -> Result<HypoTestInverterResult> {
        self.hypo_test_inverter_result(&self.key_at(path)?)
    }

    /// The `RooWorkspace` behind `key`. The entries and columns of datasets whose trees are keys of their own
    /// (`Dataset::tree`) are read from those trees when `key` is a top-level key; `workspace_at` finds them in
    /// any directory.
    pub fn workspace(&self, key: &Key) -> Result<Workspace> {
        if self.keys().iter().any(|k| k.seek_key == key.seek_key) {
            self.workspace_in(key, "")
        } else {
            self.roofit(key, &["RooWorkspace"], |table, object, origin| {
                read_workspace_with_ext(table, object, origin).map(|(w, _)| w)
            })
        }
    }

    /// The `RooWorkspace` at `path` (`w`, `dir/w`), found as `key_at` finds it.
    pub fn workspace_at(&self, path: &str) -> Result<Workspace> {
        let path = path.trim_matches('/');
        self.workspace_in(
            &self.key_at(path)?,
            path.rsplit_once('/').map_or("", |(dir, _)| dir),
        )
    }

    /// The workspace behind `key`, with the entries and columns of its datasets' trees in the directory at `dir`.
    fn workspace_in(&self, key: &Key, dir: &str) -> Result<Workspace> {
        let (mut w, pending_trees) =
            self.roofit(key, &["RooWorkspace"], read_workspace_with_ext)?;
        for d in w.datasets.iter_mut().chain(w.embedded_datasets.iter_mut()) {
            let Some(tree) = d.tree.as_ref().filter(|_| d.entries.is_none()) else {
                continue;
            };
            let path = if dir.is_empty() {
                tree.clone()
            } else {
                format!("{dir}/{tree}")
            };
            match self.tree_entries(&path) {
                Ok(n) => {
                    let n = u64::try_from(n)
                        .map_err(|_| Error::Unsupported(format!("tree {path} of {n} entries")))?;
                    d.entries = Some(n);
                    // A tree store without a weight variable (see `Dataset::sum_entries`).
                    if d.class_name == "RooDataSet" && d.weight_variable.is_none() {
                        d.sum_entries = Some(n as f64);
                    }
                }
                Err(Error::KeyNotFound(_)) => {}
                Err(e) => return Err(e),
            }
        }
        for (idx, ext) in pending_trees {
            let path = if dir.is_empty() {
                ext.tree_key.clone()
            } else {
                format!("{dir}/{}", ext.tree_key)
            };
            match self.tree_at(&path) {
                Ok(tree) => hydrate_tree_dataset(self, &tree, &mut w.data_sets[idx], &ext)?,
                Err(Error::KeyNotFound(_)) => {}
                Err(e) => return Err(e),
            }
        }
        Ok(w)
    }
}
