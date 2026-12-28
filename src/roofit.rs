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

use std::cell::Cell;
use std::collections::{HashMap, HashSet};

use crate::columns::Kind;
use crate::error::{Error, Result};
use crate::file::{Key, RootFile};
use crate::members::{
    kind_of, memory_budget, parse_with, Object, StreamedObject, StreamerTable, Value,
};
use crate::source::ByteSource;
use crate::streamer_info::StreamerInfo;
use crate::tree::Tree;

mod limits;

/// Upper bound on generated axis bin count for a single `RooDataHist` axis when `_arrSize` is not tighter.
const MAX_AXIS_BINS: usize = 10_000_000;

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
        let variances = if self.sumw2.len() == self.weights.len() {
            &self.sumw2
        } else {
            &self.weights
        };
        let error = |&v: &f64| if v > 0.0 { v.sqrt() } else { 0.0 };
        variances.iter().map(error).collect()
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
        if self.background_is_alt {
            self.alternate_pvalue
        } else {
            self.null_pvalue
        }
    }

    /// `CLsplusb()`: confidence level of the signal+background hypothesis.
    pub fn cls_b(&self) -> f64 {
        if self.background_is_alt {
            self.null_pvalue
        } else {
            self.alternate_pvalue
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
        *self == WorkspaceDiff::default()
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
        let (variables_added, variables_removed, variables_changed) = diff_by_name(
            &self.variables,
            &other.variables,
            |v| &v.name,
            diff_variable,
        );
        let (categories_added, categories_removed, categories_changed) = diff_by_name(
            &self.categories,
            &other.categories,
            |c| &c.name,
            diff_category,
        );
        let (nodes_added, nodes_removed, nodes_changed) = diff_by_name(
            &self.nodes,
            &other.nodes,
            |n| &n.name,
            |old, new| {
                (old.class_name != new.class_name).then(|| NodeDiff {
                    name: old.name.clone(),
                    old_class: old.class_name.clone(),
                    new_class: new.class_name.clone(),
                })
            },
        );
        // Both what the workspace lists of a dataset and what was read of it.
        let same_dataset = |old: &Dataset, new: &Dataset| {
            old.class_name == new.class_name
                && old.entries == new.entries
                && old.sum_entries.same(&new.sum_entries)
                && old.weight_variable == new.weight_variable
                && self.data_hist(&old.name).same(&other.data_hist(&old.name))
                && self.data_set(&old.name).same(&other.data_set(&old.name))
        };
        let (datasets_added, datasets_removed, datasets_changed) = diff_by_name(
            &self.datasets,
            &other.datasets,
            |d| &d.name,
            |old, new| {
                (!same_dataset(old, new)).then(|| DatasetDiff {
                    name: old.name.clone(),
                    old: old.clone(),
                    new: new.clone(),
                })
            },
        );
        let (snapshots_added, snapshots_removed, snapshots_changed) = diff_by_name(
            &self.snapshots,
            &other.snapshots,
            |s| &s.name,
            diff_snapshot,
        );
        WorkspaceDiff {
            variables_added,
            variables_removed,
            variables_changed,
            categories_added,
            categories_removed,
            categories_changed,
            nodes_added,
            nodes_removed,
            nodes_changed,
            datasets_added,
            datasets_removed,
            datasets_changed,
            snapshots_added,
            snapshots_removed,
            snapshots_changed,
        }
    }
}

/// The items of `new` with a name `old` does not have, those of `old` with a name `new` does not have, and what
/// `change` makes of each other item of `old` and the last one of `new` with its name.
fn diff_by_name<T: Clone, D>(
    old: &[T],
    new: &[T],
    name: impl Fn(&T) -> &str,
    change: impl Fn(&T, &T) -> Option<D>,
) -> (Vec<T>, Vec<T>, Vec<D>) {
    let old_names: HashSet<&str> = old.iter().map(&name).collect();
    let new_by_name: HashMap<&str, &T> = new.iter().map(|item| (name(item), item)).collect();
    let added = new.iter().filter(|item| !old_names.contains(name(item)));
    let (mut removed, mut changed) = (Vec::new(), Vec::new());
    for item in old {
        match new_by_name.get(name(item)) {
            None => removed.push(item.clone()),
            Some(new_item) => changed.extend(change(item, new_item)),
        }
    }
    (added.cloned().collect(), removed, changed)
}

fn diff_variable(old: &Variable, new: &Variable) -> Option<VariableDiff> {
    let value_changed = !old.value.same(&new.value);
    let error_changed = !old.error.same(&new.error)
        || old.has_error != new.has_error
        || !old.error_low.same(&new.error_low)
        || !old.error_high.same(&new.error_high)
        || old.has_asym_error != new.has_asym_error;
    let range_changed = !old.min.same(&new.min) || !old.max.same(&new.max);
    let constant_changed = old.constant != new.constant;
    let changed = value_changed || error_changed || range_changed || constant_changed;
    changed.then(|| VariableDiff {
        name: old.name.clone(),
        old: old.clone(),
        new: new.clone(),
        value_changed,
        error_changed,
        range_changed,
        constant_changed,
    })
}

fn diff_category(old: &Category, new: &Category) -> Option<CategoryDiff> {
    let states_changed = old.states != new.states;
    let index_changed = old.index != new.index;
    (states_changed || index_changed).then(|| CategoryDiff {
        name: old.name.clone(),
        old: old.clone(),
        new: new.clone(),
        states_changed,
        index_changed,
    })
}

fn diff_snapshot(old: &NamedSet, new: &NamedSet) -> Option<SnapshotDiff> {
    let (members_added, members_removed, _) =
        diff_by_name(&old.members, &new.members, |m| m, |_, _| None::<()>);
    let (_, _, variables_changed) =
        diff_by_name(&old.variables, &new.variables, |v| &v.name, diff_variable);
    let same =
        members_added.is_empty() && members_removed.is_empty() && variables_changed.is_empty();
    (!same).then(|| SnapshotDiff {
        name: old.name.clone(),
        members_added,
        members_removed,
        variables_changed,
    })
}

/// Equality for `Workspace::diff`: a `NaN` is the same as any other `NaN`, and the titles of a dataset and its
/// observables do not count.
trait Same {
    fn same(&self, other: &Self) -> bool;
}

impl Same for f64 {
    fn same(&self, other: &f64) -> bool {
        self == other || (self.is_nan() && other.is_nan())
    }
}

impl<T: Same> Same for &T {
    fn same(&self, other: &Self) -> bool {
        T::same(self, other)
    }
}

impl<T: Same> Same for Option<T> {
    fn same(&self, other: &Self) -> bool {
        match (self, other) {
            (Some(a), Some(b)) => a.same(b),
            (None, None) => true,
            _ => false,
        }
    }
}

impl<T: Same> Same for Vec<T> {
    fn same(&self, other: &Self) -> bool {
        self.len() == other.len() && self.iter().zip(other).all(|(a, b)| a.same(b))
    }
}

impl Same for DataHistAxis {
    fn same(&self, other: &Self) -> bool {
        use DataHistAxis::{Category, Real};
        self.name() == other.name()
            && self.len() == other.len()
            && match (self, other) {
                (
                    Real {
                        min,
                        max,
                        edges,
                        uniform,
                        ..
                    },
                    Real {
                        min: other_min,
                        max: other_max,
                        edges: other_edges,
                        uniform: other_uniform,
                        ..
                    },
                ) => {
                    min.same(other_min)
                        && max.same(other_max)
                        && edges.same(other_edges)
                        && uniform == other_uniform
                }
                (Category { states: a, .. }, Category { states: b, .. }) => a == b,
                _ => false,
            }
    }
}

impl Same for DataHist {
    fn same(&self, other: &Self) -> bool {
        self.name == other.name
            && self.axes.same(&other.axes)
            && self.weights.same(&other.weights)
            && self.sumw2.same(&other.sumw2)
            && self.errors_low.same(&other.errors_low)
            && self.errors_high.same(&other.errors_high)
            && self.bin_volumes.same(&other.bin_volumes)
            && self.sum_entries.same(&other.sum_entries)
    }
}

impl Same for DataColumn {
    fn same(&self, other: &Self) -> bool {
        use DataColumn::{Category, Real};
        self.name() == other.name()
            && match (self, other) {
                (Real { values: a, .. }, Real { values: b, .. }) => a.same(b),
                (
                    Category {
                        states, indices, ..
                    },
                    Category {
                        states: other_states,
                        indices: other_indices,
                        ..
                    },
                ) => states == other_states && indices == other_indices,
                _ => false,
            }
    }
}

impl Same for DataSetData {
    fn same(&self, other: &Self) -> bool {
        self.name == other.name
            && self.store_class == other.store_class
            && self.entries == other.entries
            && self.sum_entries.same(&other.sum_entries)
            && self.weight_variable == other.weight_variable
            && self.weights.same(&other.weights)
            && self.weight_errors_low.same(&other.weight_errors_low)
            && self.weight_errors_high.same(&other.weight_errors_high)
            && self.columns.same(&other.columns)
    }
}

// ===========================================================================
// Streamed objects and their members
// ===========================================================================

fn unsupported(message: String) -> Error {
    Error::Unsupported(message)
}

/// What may still be done with what a buffer holds: the bytes of memory to make from it, as many as the buffer may
/// take when it is read (`members::memory_budget`), and as many references to follow. Pointers let many objects share
/// one, so without it a tiny buffer whose objects refer to one large object again and again would take gigabytes, and
/// one whose objects lead to others in many ways would never be done.
struct Budget {
    memory: Cell<usize>,
    references: Cell<usize>,
}

impl Budget {
    fn new(limit: usize) -> Budget {
        Budget {
            memory: Cell::new(limit),
            references: Cell::new(limit),
        }
    }

    fn charge(&self, bytes: usize, what: &str) -> Result<()> {
        Budget::take(&self.memory, bytes, || {
            format!("{what}: extracted data exceeds memory budget")
        })
    }

    fn follow(&self, what: &str) -> Result<()> {
        Budget::take(&self.references, 1, || {
            format!("{what}: too many references to follow")
        })
    }

    fn take(left: &Cell<usize>, n: usize, excess: impl FnOnce() -> String) -> Result<()> {
        let rest = left.get().checked_sub(n).ok_or_else(|| {
            let excess = excess();
            Error::format(
                0,
                format!("{excess} (possible back-reference amplification)"),
            )
        })?;
        left.set(rest);
        Ok(())
    }
}

/// An object of a streamed record, with the record its pointers lead into, the budget for what is made from it,
/// and the name errors about that budget give.
#[derive(Clone, Copy)]
struct View<'r> {
    object: &'r Object,
    record: &'r StreamedObject,
    budget: &'r Budget,
    what: &'r str,
}

impl std::ops::Deref for View<'_> {
    type Target = Object;
    fn deref(&self) -> &Object {
        self.object
    }
}

/// Reads the object of class `class` in a key's object bytes and makes a `T` of it.
fn read<T>(
    infos: &StreamerTable,
    class: &str,
    bytes: &[u8],
    origin: u64,
    make: impl FnOnce(View) -> Result<T>,
) -> Result<T> {
    let record = parse_with(infos, class, bytes, origin, |r, c, class| {
        let object = r.object(c, class, false)?;
        if !c.at_end() {
            return Err(c.error(format!("{} bytes after the {class}", c.remaining())));
        }
        Ok(object)
    })?;
    make(View {
        object: record.root(),
        record: &record,
        budget: &Budget::new(memory_budget(bytes.len())),
        what: class,
    })
}

impl<'r> View<'r> {
    /// The same object, with `what` as the name in errors about the budget.
    fn labelled(self, what: &'r str) -> View<'r> {
        View { what, ..self }
    }

    /// The object as a `class`, charged for the `T` made of it.
    fn expect<T>(self, class: &str, what: &'r str) -> Result<View<'r>> {
        if !self.is(class) {
            return Err(unsupported(format!(
                "{} where a {class} is expected",
                self.class
            )));
        }
        let view = self.labelled(what);
        view.charge_n::<T>(1)?;
        Ok(view)
    }

    fn charge(&self, bytes: usize) -> Result<()> {
        self.budget.charge(bytes, self.what)
    }

    /// Charges for `n` values of type `T`.
    fn charge_n<T>(&self, n: usize) -> Result<()> {
        self.charge(n.saturating_mul(size_of::<T>()))
    }

    fn copy(&self, s: &str) -> Result<String> {
        self.charge(s.len())?;
        Ok(s.to_owned())
    }

    /// The error for a member `name` that is absent or not what this reader expects.
    fn missing(&self, name: &str) -> Error {
        missing(self.object, name, self.object.get(name))
    }

    /// The member `name` as `kind` gives it (`Value::as_f64`, ...).
    fn member<T>(&self, name: &str, kind: impl FnOnce(&'r Value) -> Option<T>) -> Result<T> {
        let value = self.object.get(name).and_then(kind);
        value.ok_or_else(|| self.missing(name))
    }

    /// `member`, or `None` when the object has none of this name.
    fn optional<T>(
        &self,
        name: &str,
        kind: impl FnOnce(&'r Value) -> Option<T>,
    ) -> Result<Option<T>> {
        match self.object.get(name) {
            None => Ok(None),
            Some(_) => self.member(name, kind).map(Some),
        }
    }

    fn str(&self, name: &str) -> Result<&'r str> {
        self.member(name, Value::as_str)
    }

    fn string(&self, name: &str) -> Result<String> {
        self.copy(self.str(name)?)
    }

    /// The string member `name`, empty in a class version without it.
    fn optional_string(&self, name: &str) -> Result<String> {
        self.copy(self.optional(name, Value::as_str)?.unwrap_or_default())
    }

    fn float(&self, name: &str) -> Result<f64> {
        self.member(name, Value::as_f64)
    }

    fn int(&self, name: &str) -> Result<i64> {
        self.member(name, Value::as_i64)
    }

    fn int32(&self, name: &str) -> Result<i32> {
        Ok(self.int(name)? as i32)
    }

    fn boolean(&self, name: &str) -> Result<bool> {
        self.member(name, Value::as_bool)
    }

    /// The array member `name`, empty when it is null or the class version has none.
    fn doubles(&self, name: &str) -> Result<Vec<f64>> {
        if self.object.get(name).is_none_or(Value::is_null) {
            return Ok(Vec::new());
        }
        let values = self.member(name, Value::as_doubles)?;
        self.charge_n::<f64>(values.len())?;
        Ok(values.to_vec())
    }

    /// The name and title, charged together with the `T` they are for.
    fn name_and_title<T>(&self) -> Result<(String, String)> {
        let (name, title) = (self.str("fName")?, self.str("fTitle")?);
        self.charge(size_of::<T>() + name.len() + title.len())?;
        Ok((name.to_owned(), title.to_owned()))
    }

    /// `fName` of a `TNamed` or `_name` of a collection, else empty.
    fn node_name(&self) -> &'r str {
        let name = |member| self.object.get_str(member);
        name("fName").or_else(|| name("_name")).unwrap_or_default()
    }

    /// Its class, name and title. An object that is neither a `TNamed` nor a collection has an empty name and title
    /// (ROOT's `GetName` and `GetTitle` give its class's name and description, which are not in the file).
    fn node(&self) -> Result<Node> {
        let class = self.class.as_str();
        let name = self.node_name();
        let title = self.get_str("fTitle").unwrap_or_default();
        self.charge(size_of::<Node>() + class.len() + name.len() + title.len())?;
        Ok(Node {
            class_name: class.to_owned(),
            name: name.to_owned(),
            title: title.to_owned(),
        })
    }

    fn with(&self, object: &'r Object) -> View<'r> {
        View { object, ..*self }
    }

    /// The object embedded as member `name`.
    fn embedded(&self, name: &str) -> Result<View<'r>> {
        Ok(self.with(self.member(name, Value::as_object)?))
    }

    /// The object `value` leads to, `None` for a null pointer; `what` names it in errors.
    fn follow(&self, value: &'r Value, what: &str) -> Result<Option<View<'r>>> {
        self.budget.follow(self.what)?;
        match self.record.resolve(value) {
            Ok(found) => Ok(found.map(|object| self.with(object))),
            Err(_) => Err(unsupported(format!(
                "{what} is not an object ({})",
                kind_of(value)
            ))),
        }
    }

    /// The object an object pointer member leads to, `None` for a null pointer. `what` is the member's name, after
    /// its class where errors give that (`RooAbsData::_dstore`).
    fn pointee(&self, what: &str) -> Result<Option<View<'r>>> {
        let name = what.rsplit_once("::").map_or(what, |(_, name)| name);
        self.follow(self.member(name, Some)?, what)
    }

    /// `pointee`, also `None` when the object has no such member.
    fn optional_pointee(&self, what: &str) -> Result<Option<View<'r>>> {
        let name = what.rsplit_once("::").map_or(what, |(_, name)| name);
        match self.object.get(name) {
            Some(value) => self.follow(value, what),
            None => Ok(None),
        }
    }

    /// The objects a list of object pointers leads to; a null pointer is an error.
    fn each<'a>(
        self,
        items: &'r [Value],
        what: &'a str,
    ) -> impl Iterator<Item = Result<View<'r>>> + 'a
    where
        'r: 'a,
    {
        items.iter().map(move |value| {
            self.follow(value, what)?
                .ok_or_else(|| unsupported(format!("{what} holds a null pointer")))
        })
    }

    /// The objects of a `RooAbsCollection` (`RooArgSet`, `RooArgList`, `RooSetProxy`, `RooListProxy`, ...): its
    /// `_list`, a `vector<RooAbsArg*>` (class version 3) or a `RooLinkedList` (1 and 2).
    fn collection(&self) -> Result<Vec<View<'r>>> {
        let items = match self.object.get("_list") {
            Some(Value::Array(items)) => items,
            Some(Value::Object(list)) if list.class == "RooLinkedList" => list
                .get_array("objects")
                .ok_or_else(|| unsupported("RooLinkedList without objects".into()))?,
            _ => return Err(self.missing("_list")),
        };
        self.each(items, &self.object.class).collect()
    }

    /// The objects of the `RooLinkedList` member `name`.
    fn linked_list(&self, name: &str) -> Result<Vec<View<'r>>> {
        match self.object.get(name) {
            Some(Value::Object(list)) if list.class == "RooLinkedList" => {
                let items = list.get_array("objects");
                let items = items.ok_or_else(|| unsupported(format!("{name} without objects")))?;
                self.each(items, name).collect()
            }
            _ => Err(self.missing(name)),
        }
    }

    /// The objects of the `TList` or `TObjArray` member `name`, `None` for its null pointers.
    fn pointers(&self, name: &str) -> Result<Vec<Option<View<'r>>>> {
        let items = self.embedded(name)?.member("objects", Value::as_array)?;
        items.iter().map(|value| self.follow(value, name)).collect()
    }

    fn strings<'s>(&self, strings: impl ExactSizeIterator<Item = &'s str>) -> Result<Vec<String>> {
        self.charge_n::<String>(strings.len())?;
        strings.map(|s| self.copy(s)).collect()
    }

    fn names(&self, objects: &[View]) -> Result<Vec<String>> {
        self.strings(objects.iter().map(|o| o.node_name()))
    }

    /// An element of a container of objects; the error for anything else is `wrong` and what it is.
    fn element(&self, value: &'r Value, wrong: &str) -> Result<View<'r>> {
        match value.as_object() {
            Some(object) => Ok(self.with(object)),
            None => Err(unsupported(format!("{wrong} {}", kind_of(value)))),
        }
    }

    /// The `pair<string,int>`s of a container.
    fn labels(&self, pairs: &'r [Value], wrong: &str) -> Result<Vec<(String, i32)>> {
        self.charge_n::<(String, i32)>(pairs.len())?;
        let mut labels = Vec::with_capacity(pairs.len());
        for pair in pairs {
            let pair = self.element(pair, wrong)?;
            labels.push((pair.string("first")?, pair.int32("second")?));
        }
        Ok(labels)
    }
}

fn missing(o: &Object, name: &str, found: Option<&Value>) -> Error {
    let (class, version) = (&o.class, o.version);
    unsupported(match found {
        None => format!("{class} version {version} without {name}"),
        Some(value) => format!("{class} version {version}: {name} is {}", kind_of(value)),
    })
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
// Variables, fit results and categories
// ===========================================================================

/// The binning of a `RooRealVar`; `None` for class version 1, which holds its range and bins itself.
fn binning<'r>(v: &View<'r>) -> Result<Option<View<'r>>> {
    if v.get("_binning").is_none() {
        return Ok(None);
    }
    match v.pointee("RooRealVar::_binning")? {
        Some(binning) => Ok(Some(binning)),
        None => Err(unsupported(format!(
            "RooRealVar {} without a binning",
            v.str("fName")?
        ))),
    }
}

/// The bounds of a `RooRealVar`.
fn variable_bounds(v: &View) -> Result<(f64, f64)> {
    let Some(binning) = binning(v)? else {
        return Ok((v.float("fitMin")?, v.float("fitMax")?));
    };
    match binning.class.as_str() {
        "RooUniformBinning" | "RooBinning" => Ok((binning.float("_xlo")?, binning.float("_xhi")?)),
        "RooRangeBinning" => match binning.get_doubles("_range") {
            Some(&[min, max]) => Ok((min, max)),
            _ => Err(binning.missing("_range")),
        },
        other => Err(unsupported(format!(
            "RooRealVar {} with a {other}",
            v.str("fName")?
        ))),
    }
}

fn variable(v: View) -> Result<Variable> {
    if v.class != "RooRealVar" {
        return Err(unsupported(format!(
            "{} {} where a RooRealVar is expected",
            v.class,
            v.str("fName").unwrap_or_default()
        )));
    }
    let v = v.labelled("RooRealVar");
    let (min, max) = variable_bounds(&v)?;
    let attributes = v.member("_boolAttrib", Value::as_array)?;
    let error = v.float("_error")?;
    let (low, high) = (v.float("_asymErrLo")?, v.float("_asymErrHi")?);
    let (name, title) = v.name_and_title::<Variable>()?;
    Ok(Variable {
        name,
        title,
        value: v.float("_value")?,
        // RooRealVar::getError, hasError, getAsymErrorLo, getAsymErrorHi, hasAsymError.
        error: if error >= 0.0 { error } else { 0.0 },
        has_error: error >= 0.0,
        error_low: if low <= 0.0 { low } else { 0.0 },
        error_high: if high >= 0.0 { high } else { 0.0 },
        has_asym_error: high >= 0.0 && low <= 0.0,
        min,
        max,
        constant: attributes.iter().any(|a| a.as_str() == Some("Constant")),
    })
}

/// The variables of a `RooArgSet` or `RooArgList`.
fn variables(set: View) -> Result<Vec<Variable>> {
    set.collection()?.into_iter().map(variable).collect()
}

fn fit_result(fit: View) -> Result<FitResult> {
    if !(4..=5).contains(&fit.version) {
        return Err(unsupported(format!("RooFitResult version {}", fit.version)));
    }
    let status_history = match fit.optional("_statusHistory", Value::as_array)? {
        Some(steps) => fit
            .labelled("RooFitResult::_statusHistory")
            .labels(steps, "RooFitResult::_statusHistory holds")?,
        None => Vec::new(),
    };
    fit.charge_n::<FitResult>(1)?;
    // What a member points to, nothing for a null pointer.
    let variables = |name| fit.pointee(name)?.map_or(Ok(Vec::new()), variables);
    let elements = |name| match fit.pointee(name)? {
        Some(matrix) if matrix.get("fElements").is_none() => Err(matrix.missing("fElements")),
        Some(matrix) => matrix.labelled(name).doubles("fElements"),
        None => Ok(Vec::new()),
    };
    let fit = FitResult {
        name: fit.string("fName")?,
        title: fit.string("fTitle")?,
        status: fit.int32("_status")?,
        covariance_quality: fit.int32("_covQual")?,
        min_nll: fit.float("_minNLL")?,
        edm: fit.float("_edm")?,
        invalid_nll: fit.int32("_numBadNLL")?,
        status_history,
        constant_parameters: variables("_constPars")?,
        initial_parameters: variables("_initPars")?,
        final_parameters: variables("_finalPars")?,
        correlation: elements("_CM")?,
        covariance: elements("_VM")?,
        global_correlations: elements("_GC")?,
    };
    let n = fit.final_parameters.len();
    let square = n.checked_mul(n).ok_or_else(|| {
        unsupported(format!(
            "RooFitResult {}: {n} parameters overflow matrix size",
            fit.name
        ))
    })?;
    for (what, values, expected) in [
        ("correlation", &fit.correlation, square),
        ("covariance", &fit.covariance, square),
        ("global correlations", &fit.global_correlations, n),
    ] {
        if !values.is_empty() && values.len() != expected {
            return Err(unsupported(format!(
                "RooFitResult {}: {} {what} values for {n} parameters",
                fit.name,
                values.len()
            )));
        }
    }
    Ok(fit)
}

/// The `RooFitResult` in a key's object bytes (`RootFile::read_object`), with the file's streamer infos.
pub fn parse_fit_result(infos: &[StreamerInfo], object: &[u8], origin: u64) -> Result<FitResult> {
    let table = StreamerTable::new(infos);
    read(&table, "RooFitResult", object, origin, fit_result)
}

/// The `RooRealVar`s of the `RooArgSet` or `RooArgList` (`class`) in a key's object bytes, in its order.
pub fn parse_variables(
    infos: &[StreamerInfo],
    class: &str,
    object: &[u8],
    origin: u64,
) -> Result<Vec<Variable>> {
    if class != "RooArgSet" && class != "RooArgList" {
        return Err(unsupported(format!(
            "{class} is not a RooArgSet or RooArgList"
        )));
    }
    read(&StreamerTable::new(infos), class, object, origin, variables)
}

/// The `RooCatType`s of a category: a `TObjArray` in class version 1 of `RooAbsCategory`, a `vector<RooCatType*>`
/// in version 2.
fn category_types<'r>(o: &View<'r>) -> Result<Vec<View<'r>>> {
    let what = "RooAbsCategory::_types";
    let items = match o.object.get("_types") {
        Some(Value::Object(array)) => array
            .get_array("objects")
            .ok_or_else(|| unsupported(format!("{what} without objects")))?,
        Some(Value::Array(items)) => items,
        _ => return Err(o.missing("_types")),
    };
    o.each(items, what).collect()
}

/// The states of a `RooCategory` (or other `RooAbsCategory`): from `_stateNames` and `_insertionOrder` (class
/// version 3 and later of `RooAbsCategory`), else from the `RooCatType`s of `_types` and `_value`.
fn category(o: View) -> Result<Category> {
    let o = o.labelled("RooCategory");
    let (name, title) = o.name_and_title::<Category>()?;
    let mut states = Vec::new();
    let index;
    if let Some(pairs) = o.object.get_array("_stateNames") {
        states = o.labels(pairs, &format!("RooAbsCategory {name}: a state is"))?;
        if let Some(order) = o.get_array("_insertionOrder") {
            sort_states(&mut states, order);
        }
        index = o.int32("_currentIndex")?;
    } else {
        let types = category_types(&o)?;
        o.charge_n::<(String, i32)>(types.len())?;
        for state in types {
            let label = state.member("_label", Value::as_array)?;
            state.charge(label.len())?;
            let label: Vec<u8> = label
                .iter()
                .map_while(|c| c.as_i64().filter(|&c| c != 0).map(|c| c as u8))
                .collect();
            let label = String::from_utf8_lossy(&label).into_owned();
            states.push((label, state.int32("_value")?));
        }
        index = o.embedded("_value")?.int32("_value")?;
    }
    Ok(Category {
        name,
        title,
        states,
        index,
    })
}

/// Sorts states into the order of the labels in `order`, if those are the states' labels.
fn sort_states(states: &mut [(String, i32)], order: &[Value]) {
    let order: Vec<&str> = order.iter().filter_map(Value::as_str).collect();
    let known: HashSet<&str> = states.iter().map(|(label, _)| label.as_str()).collect();
    if order.len() != states.len() || !order.iter().all(|label| known.contains(label)) {
        return;
    }
    let mut places = HashMap::with_capacity(order.len());
    for (i, label) in order.into_iter().enumerate() {
        places.entry(label).or_insert(i);
    }
    states.sort_by_key(|(label, _)| places.get(label.as_str()).copied().unwrap_or(usize::MAX));
}

// ===========================================================================
// RooDataHist
// ===========================================================================

/// One axis of a `RooDataHist`, from a variable of its `_vars`. `max_bins` bounds the edges made for it by the
/// weights there are.
fn data_hist_axis(v: View, max_bins: usize) -> Result<DataHistAxis> {
    if v.class != "RooRealVar" {
        if !v.is("RooAbsCategory") {
            return Err(unsupported(format!(
                "RooDataHist observable {} of class {}",
                v.node_name(),
                v.class
            )));
        }
        let category = category(v)?;
        v.charge_n::<DataHistAxis>(1)?;
        return Ok(DataHistAxis::Category {
            name: category.name,
            title: category.title,
            states: category.states,
        });
    }
    let (name, title) = (v.string("fName")?, v.string("fTitle")?);
    v.charge_n::<DataHistAxis>(1)?;
    let binning = binning(&v)?;
    let kind = binning.map(|b| b.object.class.as_str());
    if let Some(other) = kind {
        if !["RooUniformBinning", "RooBinning", "RooRangeBinning"].contains(&other) {
            return Err(unsupported(format!(
                "RooRealVar {name} with binning {other}"
            )));
        }
    }
    let (min, max) = variable_bounds(&v)?;
    let cap = max_bins.min(MAX_AXIS_BINS);
    // The number of bins kept in member `member` of `from`, `of` in errors.
    let count = |from: &View, member: &str, of: &str| {
        let n = usize::try_from(from.int(member)?)
            .map_err(|_| unsupported(format!("{of} with negative {member}")))?;
        if n > cap {
            return Err(unsupported(format!(
                "{of} has {n} bins exceeding bound {cap}"
            )));
        }
        Ok(n)
    };
    let (bins, edges, uniform) = match (binning, kind) {
        (Some(_), Some("RooRangeBinning")) => {
            v.charge_n::<f64>(2)?;
            (1, vec![min, max], false)
        }
        (Some(b), Some("RooBinning")) => {
            let of = format!("RooBinning on {name}");
            let n = count(&b, "_nbins", &of)?;
            let edges = variable_edges(min, max, boundaries(&v, &b, &of)?);
            let bins = if n > 0 { n } else { edges.len() - 1 };
            if bins > cap || edges.len() - 1 > cap {
                return Err(unsupported(format!(
                    "{of} has {bins} bins ({} edges) exceeding bound {cap}",
                    edges.len()
                )));
            }
            (bins, edges, false)
        }
        _ => {
            let (n, width) = match binning {
                Some(b) => (
                    count(&b, "_nbins", &format!("RooUniformBinning on {name}"))?,
                    b.get_f64("_binw"),
                ),
                None => (count(&v, "fitBins", &format!("RooRealVar {name}"))?, None),
            };
            v.charge_n::<f64>(n + 1)?;
            (n, uniform_edges(min, max, n, width), true)
        }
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
}

/// The boundaries of the `RooBinning` `b` of the variable `v`: an array, or in class version 1 a `TList` of
/// `RooDouble`s.
fn boundaries(v: &View, b: &View, of: &str) -> Result<Vec<f64>> {
    let check = |n: usize, what: &str| {
        if n > MAX_AXIS_BINS {
            return Err(unsupported(format!(
                "{of} has {n} {what} exceeding bound {MAX_AXIS_BINS}"
            )));
        }
        v.charge_n::<f64>(n + 2)
    };
    let list = match b.object.get("_boundaries") {
        Some(Value::Doubles(bounds)) => {
            check(bounds.len(), "boundaries")?;
            return Ok(bounds.clone());
        }
        Some(Value::Object(list)) if list.class == "TList" => b.with(list),
        _ => return Err(b.missing("_boundaries")),
    };
    let items = list.member("objects", Value::as_array)?;
    check(items.len(), "TList boundaries")?;
    let mut bounds = Vec::with_capacity(items.len());
    for item in items {
        if let Some(bound) = b.follow(item, "RooBinning::_boundaries")? {
            let value = bound.get("_value").or_else(|| bound.get("fVal"));
            bounds.push(
                value.and_then(Value::as_f64).ok_or_else(|| {
                    unsupported(format!("RooBinning v1 boundary {}", bound.class))
                })?,
            );
        }
    }
    Ok(bounds)
}

/// Uniform bin edges matching `RooUniformBinning::array()`.
fn uniform_edges(min: f64, max: f64, bins: usize, stored_width: Option<f64>) -> Vec<f64> {
    if bins == 0 {
        return vec![min];
    }
    let width = stored_width
        .filter(|w| w.is_finite() && *w != 0.0)
        .unwrap_or_else(|| (max - min) / bins as f64);
    let lower_edges = (0..bins).map(|i| min + i as f64 * width);
    lower_edges.chain([max]).collect()
}

/// Variable bin edges matching `RooBinning::array()` restricted to `[min, max]`.
fn variable_edges(min: f64, max: f64, mut boundaries: Vec<f64>) -> Vec<f64> {
    boundaries.retain(|&b| b > min && b < max);
    boundaries.sort_by(f64::total_cmp);
    boundaries.dedup_by(|a, b| a.to_bits() == b.to_bits());
    let mut edges = Vec::with_capacity(boundaries.len() + 2);
    edges.push(min);
    edges.extend(boundaries);
    edges.push(max);
    edges
}

fn data_hist(d: View) -> Result<DataHist> {
    let d = d.expect::<DataHist>("RooDataHist", "RooDataHist")?;
    let (name, title) = (d.string("fName")?, d.string("fTitle")?);
    let size = usize::try_from(d.int("_arrSize")?)
        .map_err(|_| unsupported(format!("RooDataHist {name} with negative _arrSize")))?;
    let weights = d.doubles("_wgt")?;
    if size > 0 && weights.len() != size {
        return Err(unsupported(format!(
            "RooDataHist {name}: {} weights for _arrSize {size}",
            weights.len()
        )));
    }
    let fields = ["_sumw2", "_errLo", "_errHi", "_binv"];
    let mut arrays = fields.map(|_| Vec::new());
    for (field, array) in fields.iter().zip(&mut arrays) {
        *array = d.doubles(field)?;
    }
    for (field, array) in fields.iter().zip(&arrays) {
        if !array.is_empty() && array.len() != weights.len() {
            return Err(unsupported(format!(
                "RooDataHist {name}: {field} has {} entries, expected {}",
                array.len(),
                weights.len()
            )));
        }
    }
    let [sumw2, errors_low, errors_high, bin_volumes] = arrays;
    let mut axes = Vec::new();
    let mut product: usize = 1;
    for v in d.embedded("_vars")?.collection()? {
        let axis = data_hist_axis(v, size.max(1))?;
        product = product.checked_mul(axis.len()).ok_or_else(|| {
            unsupported(format!("RooDataHist {name}: axis bin product overflows"))
        })?;
        axes.push(axis);
    }
    if !axes.is_empty() && size > 0 && product != size {
        return Err(unsupported(format!(
            "RooDataHist {name}: axis bin product {product} does not match _arrSize {size}"
        )));
    }
    Ok(DataHist {
        name,
        title,
        axes,
        sum_entries: kahan_sum(&weights),
        weights,
        sumw2,
        errors_low,
        errors_high,
        bin_volumes,
    })
}

/// The `RooDataHist` in a key's object bytes (`RootFile::read_object`), with the file's streamer infos.
pub fn parse_data_hist(infos: &[StreamerInfo], object: &[u8], origin: u64) -> Result<DataHist> {
    let table = StreamerTable::new(infos);
    read(&table, "RooDataHist", object, origin, data_hist)
}

// ===========================================================================
// RooDataSet (RooVectorDataStore, RooTreeDataStore)
// ===========================================================================

impl DataSetData {
    /// Sets the weights and, from the symmetric, low and high errors kept with them, their errors as
    /// `RooDataSet::weightError(lo, hi, RooAbsData::SumW2)` gives them.
    fn set_weights(
        &mut self,
        weights: Vec<f64>,
        [symmetric, low, high]: [Vec<f64>; 3],
        budget: &Budget,
    ) -> Result<()> {
        let n = weights.len();
        self.weights = Some(weights);
        let has_symmetric = n > 0 && symmetric.len() == n;
        let has_asymmetric = n > 0 && low.len() == n && high.len() == n;
        if !has_symmetric && !has_asymmetric {
            return Ok(());
        }
        budget.charge(n.saturating_mul(16), "RooDataSet weight errors")?;
        let errors = (0..n).map(|i| {
            if has_asymmetric && low[i] <= 0.0 && high[i] >= 0.0 {
                (low[i], high[i])
            } else if has_symmetric && symmetric[i] >= 0.0 {
                (symmetric[i], symmetric[i])
            } else {
                (0.0, 0.0)
            }
        });
        let (low, high) = errors.unzip();
        self.weight_errors_low = Some(low);
        self.weight_errors_high = Some(high);
        Ok(())
    }

    /// Fills the columns and weights from the tree with the dataset's `entries`. `read` gives the values of one of
    /// its branches, `None` when there is no such branch; `tree` names it in errors.
    fn fill(
        &mut self,
        entries: u64,
        tree: &str,
        budget: &Budget,
        read: impl Fn(&str) -> Result<Option<Vec<f64>>>,
    ) -> Result<()> {
        let branch = |name: &str| match entries {
            0 => Ok(Some(Vec::new())),
            _ => read(name),
        };
        let missing = |what: &str, name: &str| unsupported(format!("{tree} missing {what} {name}"));
        self.entries = entries;
        self.sum_entries = Some(entries as f64);
        for column in &mut self.columns {
            match column {
                DataColumn::Real { name, values, .. } => {
                    *values = branch(name)?.ok_or_else(|| missing("branch", name))?;
                }
                DataColumn::Category { name, indices, .. } => {
                    let index_name = format!("{name}_idx");
                    let found = match branch(&index_name)? {
                        Some(found) => found,
                        None => branch(name)?.ok_or_else(|| missing("branch", &index_name))?,
                    };
                    budget.charge(found.len().saturating_mul(4), "inline RooTreeDataStore")?;
                    *indices = found.into_iter().map(|v| v as i32).collect();
                }
            }
        }
        if let Some(name) = self.weight_variable.clone() {
            let weights = branch(&name)?.ok_or_else(|| missing("weight branch", &name))?;
            self.sum_entries = Some(kahan_sum(&weights));
            let errors = |suffix| branch(&format!("{name}{suffix}")).map(Option::unwrap_or_default);
            let errors = [errors("_err")?, errors("_aerr_lo")?, errors("_aerr_hi")?];
            self.set_weights(weights, errors, budget)?;
        }
        Ok(())
    }
}

/// The values of a branch of a tree inside a `RooTreeDataStore`'s record, from the baskets kept in it.
fn inline_branch(branch: View, entries: usize) -> Result<Vec<f64>> {
    let name = branch.str("fName")?;
    let branch_error = |what: String| unsupported(format!("inline TTree branch {name}{what}"));
    let basket_error = |what: String| unsupported(format!("inline TBasket of {name}{what}"));
    let written = branch.get_i64("fWriteBasket").unwrap_or(0);
    let seeks = branch.get_array("fBasketSeek").unwrap_or_default();
    let mut seeks = seeks.iter().take(usize::try_from(written).unwrap_or(0));
    if seeks.any(|seek| seek.as_i64().is_some_and(|at| at > 0)) {
        return Err(branch_error(format!(
            " references on-disk baskets (fWriteBasket={written})"
        )));
    }
    let leaves = branch.pointers("fLeaves")?;
    let leaf = leaves.into_iter().flatten().next();
    let leaf = leaf.ok_or_else(|| branch_error(" has no leaf".into()))?;
    let class = leaf.class.as_str();
    let len = leaf.get_i64("fLen").unwrap_or(1);
    if len != 1 {
        return Err(branch_error(format!(
            " leaf {class} has non-scalar fLen {len}"
        )));
    }
    let kind = match (class, leaf.get_bool("fIsUnsigned").unwrap_or(false)) {
        ("TLeafO", _) => Kind::Bool,
        ("TLeafB", false) => Kind::I8,
        ("TLeafB", true) => Kind::U8,
        ("TLeafS", false) => Kind::I16,
        ("TLeafS", true) => Kind::U16,
        ("TLeafI", false) => Kind::I32,
        ("TLeafI", true) => Kind::U32,
        ("TLeafL" | "TLeafG", false) => Kind::I64,
        ("TLeafL" | "TLeafG", true) => Kind::U64,
        ("TLeafF", _) => Kind::F32,
        ("TLeafD", _) => Kind::F64,
        _ => return Err(branch_error(format!(" leaf class {class}"))),
    };
    let width = kind.size();

    let mut bytes = Vec::new();
    for basket in branch.pointers("fBaskets")?.into_iter().flatten() {
        let size = |member: &str| {
            usize::try_from(basket.int(member)?)
                .map_err(|_| basket_error(format!(" has negative {member}")))
        };
        let n = size("fNevBuf")?;
        if n == 0 {
            continue;
        }
        branch
            .labelled("inline RooTreeDataStore")
            .charge_n::<f64>(n)?;
        if n > entries - bytes.len() / width {
            return Err(branch_error(format!(
                ": basket entries exceed expected {entries}"
            )));
        }
        let (key_len, last) = (size("fKeylen")?, size("fLast")?);
        let buffer = basket
            .get_bytes("fBuffer")
            .ok_or_else(|| basket_error(" has no buffer".into()))?;
        let data = buffer.get(key_len..last).ok_or_else(|| {
            basket_error(format!(
                ": invalid fKeylen {key_len} / fLast {last} for {} buffer bytes",
                buffer.len()
            ))
        })?;
        if let Some(offsets) = basket.get_bytes("fEntryOffset") {
            let offsets = offsets
                .get(..n * 4)
                .ok_or_else(|| basket_error(": truncated fEntryOffset".into()))?;
            for (i, offset) in offsets.chunks_exact(4).enumerate() {
                let offset = i32::from_be_bytes([offset[0], offset[1], offset[2], offset[3]]);
                let start = usize::try_from(offset)
                    .ok()
                    .and_then(|offset| offset.checked_sub(key_len))
                    .ok_or_else(|| basket_error(": entry offset before key".into()))?;
                let value = data
                    .get(start..start + width)
                    .ok_or_else(|| basket_error(format!(": entry {i} out of bounds")))?;
                bytes.extend_from_slice(value);
            }
        } else {
            let values = data.get(..n * width).ok_or_else(|| {
                basket_error(format!(
                    ": {} bytes for {n} entries of {width} bytes",
                    data.len()
                ))
            })?;
            bytes.extend_from_slice(values);
        }
    }
    let mut out = crate::columns::values(kind, &bytes)?;
    if kind == Kind::Bool {
        // Any byte but 0 is true.
        out.iter_mut().for_each(|v| *v = v.min(1.0));
    }
    if out.len() != entries {
        return Err(branch_error(format!(
            ": decoded {} entries, expected {entries}",
            out.len()
        )));
    }
    Ok(out)
}

/// The observables of a `RooDataSet` without its weight variable (`_varsNoWgt`, or `_vars` in class versions without
/// it), as columns still to be filled.
fn data_set_columns(d: &View, weight_variable: Option<&str>) -> Result<Vec<DataColumn>> {
    let set = match d.object.get("_varsNoWgt").or_else(|| d.object.get("_vars")) {
        Some(Value::Object(set)) => d.with(set).labelled("RooDataSet schema"),
        other => return Err(missing(d.object, "_vars", other)),
    };
    let mut columns = Vec::new();
    for v in set.collection()? {
        let name = v.node_name();
        if weight_variable == Some(name) {
            continue;
        }
        columns.push(if v.is("RooAbsCategory") {
            let category = category(v)?;
            DataColumn::Category {
                name: category.name,
                title: category.title,
                states: category.states,
                indices: Vec::new(),
            }
        } else if v.is("RooAbsReal") {
            let node = v.node()?;
            DataColumn::Real {
                name: node.name,
                title: node.title,
                values: Vec::new(),
            }
        } else {
            return Err(unsupported(format!(
                "RooDataSet observable {name} of unsupported class {}",
                v.class
            )));
        });
        v.charge_n::<DataColumn>(1)?;
    }
    Ok(columns)
}

/// The columns kept in a `RooVectorDataStore`, in its order: the reals, each with the symmetric, low and high errors
/// of its values, then the categories. Of two of a kind with one name, the later takes the place of the earlier.
#[derive(Default)]
struct StoredColumns {
    columns: Vec<Option<(DataColumn, [Vec<f64>; 3])>>,
    places: HashMap<(bool, String), usize>,
}

impl StoredColumns {
    fn read(store: &View) -> Result<StoredColumns> {
        let mut stored = StoredColumns::default();
        for list in ["_realStoreList", "_realfStoreList"] {
            for column in columns_of(store, list) {
                let column = column?;
                let native = column
                    .optional_pointee("_nativeReal")?
                    .ok_or_else(|| unsupported(format!("{list} element without _nativeReal")))?;
                let node = native.node()?;
                let real = DataColumn::Real {
                    name: node.name,
                    title: node.title,
                    values: column.doubles("_vec")?,
                };
                let errors = [
                    column.doubles("_vecE")?,
                    column.doubles("_vecEL")?,
                    column.doubles("_vecEH")?,
                ];
                stored.insert(store, false, real, errors)?;
            }
        }
        for column in columns_of(store, "_catStoreList") {
            let column = column?;
            let native = column
                .optional_pointee("CatVector::_cat")?
                .ok_or_else(|| unsupported("CatVector without _cat".into()))?;
            let category = category(native)?;
            let indices = column.member("_vec", Value::as_array)?;
            store.charge_n::<i32>(indices.len())?;
            let index = |value: &Value| match value {
                Value::Int(index) => Ok(*index as i32),
                _ => column
                    .element(value, "CatVector::_vec element is")?
                    .int32("_value"),
            };
            let category = DataColumn::Category {
                name: category.name,
                title: category.title,
                states: category.states,
                indices: indices.iter().map(index).collect::<Result<_>>()?,
            };
            stored.insert(store, true, category, Default::default())?;
        }
        Ok(stored)
    }

    fn insert(
        &mut self,
        store: &View,
        is_category: bool,
        column: DataColumn,
        errors: [Vec<f64>; 3],
    ) -> Result<()> {
        let key = (is_category, column.name().to_owned());
        let place = match self.places.get(&key) {
            Some(&place) => place,
            None => {
                store.charge(size_of::<String>() + key.1.len())?;
                self.places.insert(key, self.columns.len());
                self.columns.push(None);
                self.columns.len() - 1
            }
        };
        self.columns[place] = Some((column, errors));
        Ok(())
    }

    fn take(&mut self, is_category: bool, name: &str) -> Option<(DataColumn, [Vec<f64>; 3])> {
        let place = *self.places.get(&(is_category, name.to_owned()))?;
        self.columns[place].take()
    }
}

/// The columns in a list of a `RooVectorDataStore`, none when its class version has no such list.
fn columns_of<'a>(store: &View<'a>, list: &'a str) -> impl Iterator<Item = Result<View<'a>>> {
    let items = store.object.get_array(list).unwrap_or_default();
    store.each(items, list)
}

fn weight_variable(owner: &View) -> Result<Option<String>> {
    let variable = owner.optional_pointee("_wgtVar")?;
    variable.map(|v| owner.copy(v.node_name())).transpose()
}

/// The name of the key of the tree ROOT 6 writes beside a `RooTreeDataStore` (`RooTreeDataStore::makeTreeName`).
fn tree_key(store: &View) -> Result<String> {
    let (name, title) = (store.str("fName")?, store.str("fTitle")?);
    store.charge("RooTreeDataStore__".len() + name.len() + title.len())?;
    let title = title.replace([' ', '-'], "_");
    Ok(format!("RooTreeDataStore_{name}_{title}"))
}

/// A `RooDataSet` and, when its entries are in a tree with a key of its own, the name of that key.
fn data_set(d: View) -> Result<(DataSetData, Option<String>)> {
    let d = d.expect::<DataSetData>("RooDataSet", "RooDataSet")?;
    let mut data = DataSetData {
        name: d.string("fName")?,
        title: d.string("fTitle")?,
        store_class: String::new(),
        entries: 0,
        sum_entries: Some(0.0),
        weight_variable: None,
        columns: Vec::new(),
        weights: None,
        weight_errors_low: None,
        weight_errors_high: None,
    };
    let Some(store) = d.pointee("RooAbsData::_dstore")? else {
        data.columns = data_set_columns(&d, None)?;
        return Ok((data, None));
    };
    data.store_class = d.copy(&store.class)?;
    let class = store.object.class.as_str();
    if class != "RooVectorDataStore" && class != "RooTreeDataStore" {
        return Err(unsupported(format!(
            "RooDataSet {}: unsupported data store {class}",
            data.name
        )));
    }
    let store = store.labelled(class);
    let weights_in = if store.get("_wgtVar").is_some() {
        store
    } else {
        d.labelled(class)
    };
    data.weight_variable = weight_variable(&weights_in)?;
    if class == "RooVectorDataStore" {
        let mut stored = StoredColumns::read(&store)?;
        data.entries = store_entries(&store, 0)?.unwrap_or(0);
        data.sum_entries = Some(data.entries as f64);
        let weights = data.weight_variable.as_ref();
        if let Some((DataColumn::Real { values, .. }, errors)) =
            weights.and_then(|name| stored.take(false, name))
        {
            data.sum_entries = Some(kahan_sum(&values));
            data.set_weights(values, errors, d.budget)?;
        }
        if let Some(sum) = store.get_f64("_sumWeight") {
            data.sum_entries = Some(sum);
        }
        // The observables in the dataset's order, then what else the store has.
        data.columns = data_set_columns(&d, data.weight_variable.as_deref())?;
        for column in &mut data.columns {
            let is_category = matches!(column, DataColumn::Category { .. });
            match (stored.take(is_category, column.name()), column) {
                (
                    Some((DataColumn::Real { values: found, .. }, _)),
                    DataColumn::Real { values, .. },
                ) => {
                    *values = found;
                }
                (
                    Some((
                        DataColumn::Category {
                            states: found_states,
                            indices: found,
                            ..
                        },
                        _,
                    )),
                    DataColumn::Category {
                        states, indices, ..
                    },
                ) => {
                    *states = found_states;
                    *indices = found;
                }
                _ => {}
            }
        }
        let known: HashSet<&str> = data.columns.iter().map(DataColumn::name).collect();
        let others = stored
            .columns
            .into_iter()
            .flatten()
            .map(|(column, _)| column);
        let others: Vec<DataColumn> = others.filter(|c| !known.contains(c.name())).collect();
        data.columns.extend(others);
        return Ok((data, None));
    }
    data.columns = data_set_columns(&d, data.weight_variable.as_deref())?;
    let Some(tree) = store.pointee("RooTreeDataStore::_tree")? else {
        data.sum_entries = None;
        return Ok((data, Some(tree_key(&store)?)));
    };
    let entries = usize::try_from(tree.int("fEntries")?).map_err(|_| {
        unsupported(format!(
            "RooDataSet {}: negative inline TTree fEntries",
            data.name
        ))
    })?;
    let branches = tree.pointers("fBranches")?;
    let branches = branches.iter().flatten();
    let branches: HashMap<&str, &View> = branches
        .filter_map(|branch| Some((branch.object.get_str("fName")?, branch)))
        .collect();
    let what = format!("inline RooTreeDataStore {}", data.name);
    data.fill(entries as u64, &what, d.budget, |name| {
        let branch = branches.get(name);
        branch.map(|b| inline_branch(**b, entries)).transpose()
    })?;
    Ok((data, None))
}

/// The `RooDataSet` in a key's object bytes (`RootFile::read_object`), with the file's streamer infos.
///
/// Supports `RooVectorDataStore` and inline `RooTreeDataStore` directly; for a `RooTreeDataStore` whose tree
/// is stored externally as a separate key in the file, use `RootFile::data_set` or `RootFile::data_set_at`.
pub fn parse_data_set(infos: &[StreamerInfo], object: &[u8], origin: u64) -> Result<DataSetData> {
    let table = StreamerTable::new(infos);
    match read(&table, "RooDataSet", object, origin, data_set)? {
        (data, None) => Ok(data),
        (data, Some(tree)) => Err(unsupported(format!(
            "RooDataSet {} stores its entries in external tree {tree}; use RootFile::data_set or data_set_at",
            data.name
        ))),
    }
}

// ===========================================================================
// RooHistPdf and RooFormulaVar
// ===========================================================================

fn hist_pdf(o: View) -> Result<HistPdf> {
    let o = o.expect::<HistPdf>("RooHistPdf", "RooHistPdf")?;
    let (name, title) = (o.string("fName")?, o.string("fTitle")?);
    let hist = o
        .pointee("RooHistPdf::_dataHist")?
        .ok_or_else(|| unsupported(format!("RooHistPdf {name} has a null _dataHist")))?;
    let flag = |member| {
        o.optional(member, Value::as_bool)
            .map(Option::unwrap_or_default)
    };
    let names = |member| o.names(&o.embedded(member)?.collection()?);
    Ok(HistPdf {
        name,
        title,
        data_hist: data_hist(hist)?,
        interpolation_order: o.int32("_intOrder")?,
        unit_norm: flag("_unitNorm")?,
        cdf_boundaries: flag("_cdfBoundaries")?,
        pdf_observables: names("_pdfObsList")?,
        hist_observables: names("_histObsList")?,
    })
}

/// The `RooHistPdf` in a key's object bytes (`RootFile::read_object`), with the file's streamer infos.
pub fn parse_hist_pdf(infos: &[StreamerInfo], object: &[u8], origin: u64) -> Result<HistPdf> {
    let table = StreamerTable::new(infos);
    read(&table, "RooHistPdf", object, origin, hist_pdf)
}

fn formula_var(o: View) -> Result<FormulaVar> {
    let o = o.expect::<FormulaVar>("RooFormulaVar", "RooFormulaVar")?;
    let (name, title) = (o.string("fName")?, o.string("fTitle")?);
    let expression = o.optional("_formExpr", Value::as_str)?.unwrap_or_default();
    let expression = o.copy(if expression.is_empty() {
        &title
    } else {
        expression
    })?;
    let dependents = o.names(&o.embedded("_actualVars")?.collection()?)?;
    let servers = match o.object.get("_serverList") {
        Some(Value::Object(list)) if list.class.starts_with("RooSTLRefCountList") => {
            o.with(list).member("_storage", Value::as_array)?
        }
        Some(Value::Object(list)) if list.class == "RooLinkedList" => {
            o.with(list).member("objects", Value::as_array)?
        }
        _ => return Err(o.missing("_serverList")),
    };
    let servers = o.each(servers, "_serverList").collect::<Result<Vec<_>>>()?;
    Ok(FormulaVar {
        name,
        title,
        expression,
        dependents,
        servers: o.names(&servers)?,
    })
}

/// The `RooFormulaVar` in a key's object bytes (`RootFile::read_object`), with the file's streamer infos.
pub fn parse_formula_var(infos: &[StreamerInfo], object: &[u8], origin: u64) -> Result<FormulaVar> {
    let table = StreamerTable::new(infos);
    read(&table, "RooFormulaVar", object, origin, formula_var)
}

// ===========================================================================
// RooStats: ModelConfig, SamplingDistribution, HypoTestResult, HypoTestInverterResult
// ===========================================================================

/// A `ModelConfig`, with the members of the sets it names found in `named_sets`.
fn model_config(o: View, named_sets: &[NamedSet]) -> Result<ModelConfig> {
    let o = o.expect::<ModelConfig>("RooStats::ModelConfig", "RooStats::ModelConfig")?;
    let poi_set = o.optional_string("fPOIName")?;
    let nuisance_set = o.optional_string("fNuisParamsName")?;
    let observables_set = o.optional_string("fObservablesName")?;
    let global_observables_set = o.optional_string("fGlobalObsName")?;
    let members = |name: &str| {
        let mut sets = named_sets.iter().filter(|_| !name.is_empty());
        let set = sets.find(|set| set.name == name);
        let members = set.map_or(&[][..], |set| &set.members[..]);
        o.strings(members.iter().map(String::as_str))
    };
    Ok(ModelConfig {
        poi: members(&poi_set)?,
        nuisance_parameters: members(&nuisance_set)?,
        observables: members(&observables_set)?,
        global_observables: members(&global_observables_set)?,
        name: o.string("fName")?,
        title: o.string("fTitle")?,
        pdf_name: o.optional_string("fPdfName")?,
        prior_pdf_name: o.optional_string("fPriorPdfName")?,
        data_name: o.optional_string("fDataName")?,
        proto_data_name: o.optional_string("fProtoDataName")?,
        snapshot_name: o.optional_string("fSnapshotName")?,
        poi_set,
        nuisance_set,
        observables_set,
        global_observables_set,
        conditional_observables_set: o.optional_string("fConditionalObsName")?,
        constraint_parameters_set: o.optional_string("fConstrParamsName")?,
        external_constraints_set: o.optional_string("fExtConstraintsName")?,
    })
}

/// The `RooStats::ModelConfig` in a key's object bytes (`RootFile::read_object`), with the file's streamer infos.
pub fn parse_model_config(
    infos: &[StreamerInfo],
    object: &[u8],
    origin: u64,
) -> Result<ModelConfig> {
    let table = StreamerTable::new(infos);
    read(&table, "RooStats::ModelConfig", object, origin, |o| {
        model_config(o, &[])
    })
}

fn sampling_distribution(o: View) -> Result<SamplingDistribution> {
    let class = "RooStats::SamplingDistribution";
    let o = o.expect::<SamplingDistribution>(class, "SamplingDistribution")?;
    Ok(SamplingDistribution {
        name: o.string("fName")?,
        title: o.string("fTitle")?,
        var_name: o.optional_string("fVarName")?,
        values: o.doubles("fSamplingDist")?,
        weights: o.doubles("fSampleWeights")?,
    })
}

fn hypo_test_result(o: View) -> Result<HypoTestResult> {
    let o = o.expect::<HypoTestResult>("RooStats::HypoTestResult", "HypoTestResult")?;
    let distribution = |what| {
        let found = o.optional_pointee(what)?;
        found.map(sampling_distribution).transpose()
    };
    let optional_float = |name| o.get_f64(name).unwrap_or(0.0);
    Ok(HypoTestResult {
        name: o.string("fName")?,
        title: o.string("fTitle")?,
        null_distribution: distribution("HypoTestResult::fNullDistr")?,
        alt_distribution: distribution("HypoTestResult::fAltDistr")?,
        null_pvalue: o.float("fNullPValue")?,
        alternate_pvalue: o.float("fAlternatePValue")?,
        null_pvalue_error: optional_float("fNullPValueError"),
        alternate_pvalue_error: optional_float("fAlternatePValueError"),
        test_statistic_data: o.float("fTestStatisticData")?,
        pvalue_is_right_tail: o.boolean("fPValueIsRightTail")?,
        background_is_alt: o.get_bool("fBackgroundIsAlt").unwrap_or(false),
    })
}

/// The `RooStats::HypoTestResult` in a key's object bytes (`RootFile::read_object`), with the file's streamer infos.
pub fn parse_hypo_test_result(
    infos: &[StreamerInfo],
    object: &[u8],
    origin: u64,
) -> Result<HypoTestResult> {
    let table = StreamerTable::new(infos);
    let class = "RooStats::HypoTestResult";
    read(&table, class, object, origin, hypo_test_result)
}

fn hypo_test_inverter_result(o: View) -> Result<HypoTestInverterResult> {
    let class = "RooStats::HypoTestInverterResult";
    let o = o.expect::<HypoTestInverterResult>(class, "HypoTestInverterResult")?;
    let (name, title) = (o.string("fName")?, o.string("fTitle")?);
    let confidence_level = o.float("fConfidenceLevel")?;
    let use_cls = o.boolean("fUseCLs")?;
    let is_two_sided = o.boolean("fIsTwoSided")?;
    let mut upper_limit = o.float("fUpperLimit")?;
    let mut lower_limit = o.float("fLowerLimit")?;

    // The range of the parameter of interest, when `SimpleInterval::fParameters` has it.
    let parameters = match o.object.get("fParameters") {
        Some(Value::Object(set)) => o.with(set).collection()?,
        _ => Vec::new(),
    };
    let poi = parameters.iter().find(|v| v.class == "RooRealVar");
    let poi_bounds = poi
        .and_then(|v| variable_bounds(v).ok())
        .filter(|(min, max)| min.is_finite() && max.is_finite());

    let xs = o.doubles("fXValues")?;
    let results = o.pointers("fYObjects")?;
    if results.len() != xs.len() {
        return Err(unsupported(format!(
            "HypoTestInverterResult {name}: {} fYObjects for {} fXValues",
            results.len(),
            xs.len()
        )));
    }
    let expected = match o.get("fExpPValues") {
        Some(_) => o.pointers("fExpPValues")?,
        None => Vec::new(),
    };
    let expected = expected.into_iter().chain(std::iter::repeat(None));
    o.charge_n::<HypoTestInverterPoint>(xs.len())?;
    let mut points = Vec::with_capacity(xs.len());
    for (i, ((x, result), expected)) in xs.into_iter().zip(results).zip(expected).enumerate() {
        let result = result.ok_or_else(|| {
            unsupported(format!(
                "HypoTestInverterResult {name}: null HypoTestResult at index {i}"
            ))
        })?;
        points.push(HypoTestInverterPoint {
            x,
            result: hypo_test_result(result)?,
            expected_pvalues: expected.map(sampling_distribution).transpose()?,
        });
    }

    let scan = limits::Scan::new(
        &points,
        confidence_level,
        use_cls,
        is_two_sided,
        o.get_i64("fInterpolOption") == Some(1),
        poi_bounds,
    );
    // The limits are NaN in a result written before `UpperLimit()` or `LowerLimit()` was called.
    if !points.is_empty() {
        if upper_limit.is_nan() {
            upper_limit = scan.observed_upper_limit();
        }
        if lower_limit.is_nan() {
            lower_limit = scan.observed_lower_limit();
        }
    }
    let [minus_2sigma, minus_1sigma, median, plus_1sigma, plus_2sigma] =
        scan.expected_upper_limits();
    Ok(HypoTestInverterResult {
        name,
        title,
        confidence_level,
        use_cls,
        is_two_sided,
        upper_limit,
        upper_limit_error: o.get_f64("fUpperLimitError").unwrap_or(0.0),
        lower_limit,
        lower_limit_error: o.get_f64("fLowerLimitError").unwrap_or(0.0),
        points,
        expected_limit: median,
        expected_limit_minus_2sigma: minus_2sigma,
        expected_limit_minus_1sigma: minus_1sigma,
        expected_limit_plus_1sigma: plus_1sigma,
        expected_limit_plus_2sigma: plus_2sigma,
    })
}

/// The `RooStats::HypoTestInverterResult` in a key's object bytes (`RootFile::read_object`), with the file's
/// streamer infos.
pub fn parse_hypo_test_inverter_result(
    infos: &[StreamerInfo],
    object: &[u8],
    origin: u64,
) -> Result<HypoTestInverterResult> {
    let table = StreamerTable::new(infos);
    let class = "RooStats::HypoTestInverterResult";
    read(&table, class, object, origin, hypo_test_inverter_result)
}

// ===========================================================================
// RooWorkspace
// ===========================================================================

/// The entries of a data store: a `RooVectorDataStore`'s `_nEntries` (ROOT 5) or the length of its first column, a
/// `RooTreeDataStore`'s tree's `fEntries`, the sum over a `RooCompositeDataStore`'s components.
fn store_entries(store: &View, depth: usize) -> Result<Option<u64>> {
    let unsigned = |n: i64| {
        u64::try_from(n).map_err(|_| unsupported(format!("{} with {n} entries", store.class)))
    };
    match store.class.as_str() {
        "RooVectorDataStore" => {
            if let Some(n) = store.get_i64("_nEntries") {
                return unsigned(n).map(Some);
            }
            let mut columns = ["_realStoreList", "_realfStoreList", "_catStoreList"]
                .into_iter()
                .flat_map(|list| columns_of(store, list));
            let Some(column) = columns.next().transpose()? else {
                return Ok(Some(0));
            };
            let len = column.member("_vec", |values| match values {
                Value::Doubles(values) => Some(values.len()),
                _ => values.as_array().map(<[Value]>::len),
            })?;
            Ok(Some(len as u64))
        }
        "RooTreeDataStore" => match store.pointee("RooTreeDataStore::_tree")? {
            Some(tree) => unsigned(tree.int("fEntries")?).map(Some),
            None => Ok(None),
        },
        "RooCompositeDataStore" if depth < 8 => {
            let what = "RooCompositeDataStore::_dataMap";
            let mut total = 0u64;
            for pair in store.member("_dataMap", Value::as_array)? {
                let pair = pair.as_object().ok_or_else(|| unsupported(what.into()))?;
                let component = match pair.get("second") {
                    Some(component) => store.follow(component, what)?,
                    None => None,
                };
                let component = component.ok_or_else(|| {
                    unsupported("RooCompositeDataStore with a null component".into())
                })?;
                let Some(n) = store_entries(&component, depth + 1)? else {
                    return Ok(None);
                };
                total = total.checked_add(n).ok_or_else(|| {
                    unsupported("RooCompositeDataStore entry count overflows".into())
                })?;
            }
            Ok(Some(total))
        }
        other => Err(unsupported(format!("data store {other}"))),
    }
}

/// What a workspace lists of a dataset.
fn dataset(d: View) -> Result<Dataset> {
    let d = d.labelled("RooWorkspace dataset");
    d.charge_n::<Dataset>(1)?;
    let node = d.node()?;
    if !d.is("RooAbsData") {
        return Err(unsupported(format!(
            "{} {} in a workspace's data list",
            node.class_name, node.name
        )));
    }
    let store = d.pointee("RooAbsData::_dstore")?;
    let store_class = store.map_or("", |store| store.object.class.as_str());
    let is_data_set = d.class == "RooDataSet";
    let entries = match &store {
        Some(store) => store_entries(store, 0)?,
        None => Some(0),
    };
    let tree = match &store {
        Some(store) if entries.is_none() && store_class == "RooTreeDataStore" => {
            Some(tree_key(store)?)
        }
        _ => None,
    };
    let weight_variable = match (&store, store_class) {
        (Some(store), "RooVectorDataStore" | "RooTreeDataStore") if is_data_set => {
            weight_variable(store)?
        }
        _ => None,
    };
    let sum_entries = match (&store, store_class) {
        _ if d.class == "RooDataHist" => hist_sum(&d)?,
        (Some(store), "RooVectorDataStore") if is_data_set => store.get_f64("_sumWeight"),
        (_, "RooTreeDataStore") if is_data_set && weight_variable.is_none() => {
            entries.map(|n| n as f64)
        }
        _ => None,
    };
    Ok(Dataset {
        class_name: node.class_name,
        name: node.name,
        title: node.title,
        entries,
        tree,
        sum_entries,
        weight_variable,
    })
}

/// `RooDataHist::sumEntries()`: `ROOT::Math::KahanSum<double>::Accumulate(_wgt, _wgt + _arrSize).Sum()`, where
/// `_arrSize` is what `RooDataHist::initialize` recomputes on reading, the product of its variables' bin counts.
/// `None` when those cannot be counted here or do not match the weights in the file.
fn hist_sum(d: &View) -> Result<Option<f64>> {
    let (Some(weights), Some(size)) = (d.get_doubles("_wgt"), d.get_i64("_arrSize")) else {
        return Ok(None);
    };
    let Some(Value::Object(vars)) = d.object.get("_vars") else {
        return Ok(None);
    };
    let mut bins: u64 = 1;
    for v in d.with(vars).collection()? {
        let n = match v.class.as_str() {
            "RooRealVar" => {
                let binning = v.optional_pointee("RooRealVar::_binning")?;
                binning.and_then(|b| match b.class.as_str() {
                    "RooUniformBinning" | "RooBinning" => {
                        b.get_i64("_nbins").and_then(|n| u64::try_from(n).ok())
                    }
                    "RooRangeBinning" => Some(1),
                    _ => None,
                })
            }
            "RooCategory" => Some(match v.get_array("_stateNames") {
                Some(states) => states.len() as u64,
                None => category_types(&v)?.len() as u64,
            }),
            _ => None,
        };
        let Some(n) = n else {
            return Ok(None);
        };
        bins = bins.saturating_mul(n);
    }
    let counted = u64::try_from(size) == Ok(bins) && weights.len() as u64 == bins;
    Ok(counted.then(|| kahan_sum(weights)))
}

/// The set or snapshot `set`, whose name is the member `name` of `named`.
fn named_set(named: View, name: &str, set: View, is_snapshot: bool) -> Result<NamedSet> {
    let members = set.collection()?;
    named.charge_n::<NamedSet>(1)?;
    let name = named.string(name)?;
    let mut variables = Vec::new();
    for v in members
        .iter()
        .filter(|v| is_snapshot && v.class == "RooRealVar")
    {
        variables.push(variable(*v)?);
    }
    Ok(NamedSet {
        name,
        members: named.names(&members)?,
        variables,
    })
}

/// A `RooWorkspace`, and for each of its `data_sets` with its entries in a tree of its own the dataset's place and
/// the name of the tree's key.
fn workspace(w: View) -> Result<(Workspace, Vec<(usize, String)>)> {
    let mut nodes = Vec::new();
    let mut variables = Vec::new();
    let mut categories = Vec::new();
    let mut hist_pdfs = Vec::new();
    let mut formulas = Vec::new();
    for o in w.embedded("_allOwnedNodes")?.collection()? {
        nodes.push(o.labelled("RooWorkspace::_allOwnedNodes").node()?);
        match o.class.as_str() {
            "RooRealVar" => variables.push(variable(o)?),
            "RooCategory" => categories.push(category(o)?),
            "RooHistPdf" => hist_pdfs.push(hist_pdf(o)?),
            "RooFormulaVar" => formulas.push(formula_var(o)?),
            _ => {}
        }
    }
    // A list that the workspace's class version does not have (its streamer info has no such member: embedded data
    // and snapshots came with version 8 of ROOT 5.26 and later) is empty.
    let list = |name| match w.get(name) {
        Some(_) => w.linked_list(name),
        None => Ok(Vec::new()),
    };

    let mut datasets = Vec::new();
    let mut data_hists = Vec::new();
    let mut data_sets = Vec::new();
    let mut trees = Vec::new();
    for d in list("_dataList")? {
        datasets.push(dataset(d)?);
        if d.class == "RooDataHist" {
            data_hists.push(data_hist(d)?);
        } else if d.class == "RooDataSet" {
            // The entries of a composite store are not read; the dataset is only listed.
            let store = d.pointee("RooAbsData::_dstore")?;
            let classes = ["RooVectorDataStore", "RooTreeDataStore"];
            if store.is_none_or(|store| classes.contains(&store.class.as_str())) {
                let (data, tree) = data_set(d)?;
                trees.extend(tree.map(|tree| (data_sets.len(), tree)));
                data_sets.push(data);
            }
        }
    }
    let embedded_datasets = list("_embeddedDataList")?.into_iter().map(dataset);
    let embedded_datasets = embedded_datasets.collect::<Result<_>>()?;

    let snapshots = list("_snapshots")?.into_iter().map(|set| {
        let set = set.labelled("RooWorkspace::_snapshots");
        named_set(set, "_name", set, true)
    });
    let snapshots = snapshots.collect::<Result<_>>()?;
    let sets = w.optional("_namedSets", Value::as_array)?;
    let named_sets = sets.unwrap_or_default().iter().map(|pair| {
        let what = "RooWorkspace::_namedSets";
        let pair = w.element(pair, &format!("{what} holds"))?.labelled(what);
        named_set(pair, "first", pair.embedded("second")?, false)
    });
    let named_sets: Vec<NamedSet> = named_sets.collect::<Result<_>>()?;

    let mut generic_objects = Vec::new();
    let mut model_configs = Vec::new();
    let mut hypo_test_results = Vec::new();
    let mut hypo_test_inverter_results = Vec::new();
    for mut o in list("_genObjects")? {
        if o.class == "RooTObjWrap" {
            let wrapped = o.linked_list("_list")?.into_iter().next();
            o = wrapped.ok_or_else(|| {
                unsupported(format!("RooTObjWrap {} wrapping nothing", o.node_name()))
            })?;
        }
        generic_objects.push(o.labelled("RooWorkspace::_genObjects").node()?);
        match o.class.as_str() {
            "RooStats::ModelConfig" => model_configs.push(model_config(o, &named_sets)?),
            "RooStats::HypoTestResult" => hypo_test_results.push(hypo_test_result(o)?),
            "RooStats::HypoTestInverterResult" => {
                hypo_test_inverter_results.push(hypo_test_inverter_result(o)?)
            }
            _ => {}
        }
    }
    let workspace = Workspace {
        name: w.string("fName")?,
        title: w.string("fTitle")?,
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
    };
    Ok((workspace, trees))
}

/// The `RooWorkspace` in a key's object bytes (`RootFile::read_object`), with the file's streamer infos.
pub fn parse_workspace(infos: &[StreamerInfo], object: &[u8], origin: u64) -> Result<Workspace> {
    let table = StreamerTable::new(infos);
    let (workspace, _) = read(&table, "RooWorkspace", object, origin, workspace)?;
    Ok(workspace)
}

// ===========================================================================
// RootFile accessors
// ===========================================================================

/// The path of `name` in the directory at `dir`, the file's own when empty.
fn beside(dir: &str, name: &str) -> String {
    if dir.is_empty() {
        name.to_owned()
    } else {
        format!("{dir}/{name}")
    }
}

/// `path` without outer slashes, and the directory it is in.
fn directory_of(path: &str) -> (&str, &str) {
    let path = path.trim_matches('/');
    (path, path.rsplit_once('/').map_or("", |(dir, _)| dir))
}

impl<S: ByteSource> RootFile<S> {
    /// What `make` makes of the object behind `key`, of one of `classes`; an error names the key.
    fn roofit<T>(
        &self,
        key: &Key,
        classes: &[&str],
        make: impl FnOnce(View) -> Result<T>,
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
        let named = |message| format!("{} {}: {message}", key.class_name, key.name);
        read(&table, &key.class_name, &object, origin, make).map_err(|e| match e {
            Error::Format { offset, message } => Error::format(offset, named(message)),
            Error::Unsupported(message) => unsupported(named(message)),
            other => other,
        })
    }

    /// The `RooFitResult` behind `key`. Reuses the file's cached `StreamerTable` across calls.
    pub fn fit_result(&self, key: &Key) -> Result<FitResult> {
        self.roofit(key, &["RooFitResult"], fit_result)
    }

    /// The `RooFitResult` at `path` (`fit_s`, `dir/fit_b`), found as `key_at` finds it.
    pub fn fit_result_at(&self, path: &str) -> Result<FitResult> {
        self.fit_result(&self.key_at(path)?)
    }

    /// The `RooRealVar`s of the `RooArgSet` or `RooArgList` behind `key`, in its order; a set holding anything else
    /// is refused.
    pub fn variables(&self, key: &Key) -> Result<Vec<Variable>> {
        self.roofit(key, &["RooArgSet", "RooArgList"], variables)
    }

    /// The variables of the `RooArgSet` or `RooArgList` at `path` (`nuisances_prefit`, `norm_fit_s`), found as
    /// `key_at` finds it.
    pub fn variables_at(&self, path: &str) -> Result<Vec<Variable>> {
        self.variables(&self.key_at(path)?)
    }

    /// The `RooDataHist` behind `key`.
    pub fn data_hist(&self, key: &Key) -> Result<DataHist> {
        self.roofit(key, &["RooDataHist"], data_hist)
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
        let (path, dir) = directory_of(path);
        self.data_set_in(&self.key_at(path)?, dir)
    }

    fn data_set_in(&self, key: &Key, dir: &str) -> Result<DataSetData> {
        let (mut data, tree) = self.roofit(key, &["RooDataSet"], data_set)?;
        if let Some(tree) = tree {
            self.fill_from_tree(&mut data, &self.tree_at(&beside(dir, &tree))?)?;
        }
        Ok(data)
    }

    /// Fills a dataset from the tree with a key of its own that holds its entries.
    fn fill_from_tree(&self, data: &mut DataSetData, tree: &Tree) -> Result<()> {
        let entries = u64::try_from(tree.entries)
            .map_err(|_| unsupported(format!("tree {} of {} entries", tree.name, tree.entries)))?;
        let what = format!("RooTreeDataStore tree {}", tree.name);
        // Reading a branch has its own bounds.
        let unlimited = Budget::new(usize::MAX);
        data.fill(entries, &what, &unlimited, |name| {
            let branch = tree.branch(name);
            branch
                .map(|b| Ok(self.read_range(b, 0, tree.entries)?.to_f64_lossy()))
                .transpose()
        })
    }

    /// The `RooHistPdf` behind `key`.
    pub fn hist_pdf(&self, key: &Key) -> Result<HistPdf> {
        self.roofit(key, &["RooHistPdf"], hist_pdf)
    }

    /// The `RooHistPdf` at `path`, found as `key_at` finds it.
    pub fn hist_pdf_at(&self, path: &str) -> Result<HistPdf> {
        self.hist_pdf(&self.key_at(path)?)
    }

    /// The `RooFormulaVar` behind `key`.
    pub fn formula_var(&self, key: &Key) -> Result<FormulaVar> {
        self.roofit(key, &["RooFormulaVar"], formula_var)
    }

    /// The `RooFormulaVar` at `path`, found as `key_at` finds it.
    pub fn formula_var_at(&self, path: &str) -> Result<FormulaVar> {
        self.formula_var(&self.key_at(path)?)
    }

    /// The `RooStats::ModelConfig` behind `key`.
    pub fn model_config(&self, key: &Key) -> Result<ModelConfig> {
        self.roofit(key, &["RooStats::ModelConfig"], |o| model_config(o, &[]))
    }

    /// The `RooStats::ModelConfig` at `path`, found as `key_at` finds it.
    pub fn model_config_at(&self, path: &str) -> Result<ModelConfig> {
        self.model_config(&self.key_at(path)?)
    }

    /// The `RooStats::HypoTestResult` behind `key`.
    pub fn hypo_test_result(&self, key: &Key) -> Result<HypoTestResult> {
        self.roofit(key, &["RooStats::HypoTestResult"], hypo_test_result)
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
            hypo_test_inverter_result,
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
            Ok(self.roofit(key, &["RooWorkspace"], workspace)?.0)
        }
    }

    /// The `RooWorkspace` at `path` (`w`, `dir/w`), found as `key_at` finds it.
    pub fn workspace_at(&self, path: &str) -> Result<Workspace> {
        let (path, dir) = directory_of(path);
        self.workspace_in(&self.key_at(path)?, dir)
    }

    /// The workspace behind `key`, with the entries and columns of its datasets' trees in the directory at `dir`,
    /// as far as they are there.
    fn workspace_in(&self, key: &Key, dir: &str) -> Result<Workspace> {
        let (mut w, trees) = self.roofit(key, &["RooWorkspace"], workspace)?;
        for d in w.datasets.iter_mut().chain(&mut w.embedded_datasets) {
            let Some(tree) = d.tree.as_ref().filter(|_| d.entries.is_none()) else {
                continue;
            };
            let path = beside(dir, tree);
            if let Some(n) = if_there(self.tree_entries(&path))? {
                let n = u64::try_from(n)
                    .map_err(|_| unsupported(format!("tree {path} of {n} entries")))?;
                d.entries = Some(n);
                // A tree store without a weight variable (see `Dataset::sum_entries`).
                if d.class_name == "RooDataSet" && d.weight_variable.is_none() {
                    d.sum_entries = Some(n as f64);
                }
            }
        }
        for (i, tree) in trees {
            if let Some(tree) = if_there(self.tree_at(&beside(dir, &tree)))? {
                self.fill_from_tree(&mut w.data_sets[i], &tree)?;
            }
        }
        Ok(w)
    }
}

/// `None` when there is no such key.
fn if_there<T>(found: Result<T>) -> Result<Option<T>> {
    match found {
        Ok(found) => Ok(Some(found)),
        Err(Error::KeyNotFound(_)) => Ok(None),
        Err(e) => Err(e),
    }
}
