//! RooFit objects as CMS Combine writes them: fit results (`RooFitResult`, the `fit_s` and `fit_b` keys of a
//! `FitDiagnostics` file), sets and lists of variables (`RooArgSet`, `RooArgList` keys such as `nuisances_prefit`
//! and `norm_fit_s`), and the contents of a `RooWorkspace` (what `text2workspace.py` writes): its pdfs, functions,
//! variables, categories, datasets, snapshots and named sets. Nothing is evaluated.
//!
//! Every object is read whole, member by member as the file's streamer infos describe it (`RootFile::streamer_infos`),
//! and must end exactly at its byte count; the RooFit classes whose `Streamer` is written by hand (`RooRealVar`,
//! `RooLinkedList`, `RooCategory`, `RooRefArray`, ...) are read as that `Streamer` reads them. A class, version or
//! member kind this reader does not know is `Error::Unsupported` naming it, so a workspace is either listed whole or
//! refused. Fit results of class version 4 and 5 (ROOT 5.22 to 6.38) are read; older ones are refused. What one
//! buffer can make the reader allocate is bounded by its length, whatever the streamer infos say (the bound is in
//! the `members` module: about 64 bytes per byte plus 1 MiB).
//!
//! `parse_fit_result`, `parse_variables` and `parse_workspace` each run the reader on a thread of their own with a
//! stack of 161 MiB reserved (10,000 levels of nesting at 16 KiB each, plus 1 MiB; only the pages used are
//! committed). Objects that point to one another are read where they are first met, so the reader recurses as deep
//! as a workspace's graph of pdfs and variables: 3,247 levels in the deepest public Combine workspace seen, at about
//! 12 KiB a level unoptimised and 1.3 KiB optimised, which a 2 MiB test thread or an 8 MiB main thread cannot hold.
//! The call waits for the thread; if it cannot be started (no memory for its stack, a platform without threads), the
//! result is `Error::Unsupported` saying so. The `RootFile` methods (`fit_result`, `variables`, `workspace` and their
//! `_at` forms) read and parse the file's streamer-info record on every call; to read many objects of one file, call
//! `RootFile::streamer_infos` once and these functions on each key's `RootFile::read_object`.

use std::collections::{HashMap, HashSet};

use crate::cursor::Cursor;
use crate::error::{Error, Result};
use crate::file::{Key, RootFile};
use crate::members::{on_deep_stack, kind_of, Infos, Object, Reader, Value};
use crate::source::ByteSource;
use crate::streamer_info::StreamerInfo;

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
}

impl Workspace {
    /// The class of the object `name` in the workspace (a node, a dataset or a generic object), as
    /// `RooWorkspace::obj` finds it; `None` when it has none.
    pub fn class_of(&self, name: &str) -> Option<&str> {
        let datasets = self.datasets.iter().chain(&self.embedded_datasets).map(|d| (&d.name, &d.class_name));
        let nodes = self.nodes.iter().chain(&self.generic_objects).map(|n| (&n.name, &n.class_name));
        nodes.chain(datasets).find(|(n, _)| *n == name).map(|(_, c)| c.as_str())
    }

    /// The variable `name`.
    pub fn variable(&self, name: &str) -> Option<&Variable> {
        self.variables.iter().find(|v| v.name == name)
    }
}

/// The object of class `class` in a key's object bytes, and its reader.
fn read_top<'i>(infos: &'i Infos, class: &str, object: &[u8], origin: u64) -> Result<(Reader<'i>, usize)> {
    let mut c = Cursor::new(object, origin);
    let mut reader = Reader::new(infos, object.len());
    let index = reader.top(&mut c, class)?;
    if !c.at_end() {
        return Err(c.error(format!("{} bytes after the {class}", c.remaining())));
    }
    Ok((reader, index))
}

fn string(o: &Object, name: &str) -> Result<String> {
    match o.get(name) {
        Some(Value::Str(s)) => Ok(s.clone()),
        other => Err(missing(o, name, other)),
    }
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

fn missing(o: &Object, name: &str, found: Option<&Value>) -> Error {
    match found {
        None => Error::Unsupported(format!("{} version {} without {name}", o.class, o.version)),
        Some(v) => Error::Unsupported(format!("{} version {}: {name} is {}", o.class, o.version, kind_of(v))),
    }
}

/// The objects of a `RooAbsCollection` (`RooArgSet`, `RooArgList`): its `_list`, a `vector<RooAbsArg*>` (class
/// version 3) or a `RooLinkedList` (1 and 2).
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
    items.iter().map(|v| r.pointee(v, what)?.ok_or_else(|| Error::Unsupported(format!("{what} holds a null pointer")))).collect()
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

/// A `RooRealVar` read as an object.
fn variable(r: &Reader, v: &Object) -> Result<Variable> {
    if v.class != "RooRealVar" {
        return Err(Error::Unsupported(format!("{} {} where a RooRealVar is expected", v.class, string(v, "fName").unwrap_or_default())));
    }
    let (min, max) = match v.get("_binning") {
        None => (float(v, "fitMin")?, float(v, "fitMax")?),
        Some(binning) => match r.pointee(binning, "RooRealVar::_binning")? {
            None => return Err(Error::Unsupported(format!("RooRealVar {} without a binning", string(v, "fName")?))),
            Some(b) => match b.class.as_str() {
                "RooUniformBinning" | "RooBinning" => (float(b, "_xlo")?, float(b, "_xhi")?),
                "RooRangeBinning" => match b.get("_range") {
                    Some(Value::Doubles(range)) if range.len() == 2 => (range[0], range[1]),
                    other => return Err(missing(b, "_range", other)),
                },
                other => return Err(Error::Unsupported(format!("RooRealVar {} with a {other}", string(v, "fName")?))),
            },
        },
    };
    let constant = match v.get("_boolAttrib") {
        Some(Value::Array(attributes)) => attributes.iter().any(|a| matches!(a, Value::Str(s) if s == "Constant")),
        other => return Err(missing(v, "_boolAttrib", other)),
    };
    let error = float(v, "_error")?;
    let (low, high) = (float(v, "_asymErrLo")?, float(v, "_asymErrHi")?);
    Ok(Variable {
        name: string(v, "fName")?,
        title: string(v, "fTitle")?,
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
fn variables_of(r: &Reader, o: &Object, name: &str) -> Result<Vec<Variable>> {
    match o.get(name) {
        Some(v) => match r.pointee(v, name)? {
            None => Ok(Vec::new()),
            Some(set) => collection(r, set)?.into_iter().map(|v| variable(r, v)).collect(),
        },
        None => Err(missing(o, name, None)),
    }
}

/// A `TMatrixTSym<double>` or `TVectorT<double>` pointer member's elements (none for a null pointer).
fn elements(r: &Reader, o: &Object, name: &str) -> Result<Vec<f64>> {
    match o.get(name) {
        Some(v) => match r.pointee(v, name)? {
            None => Ok(Vec::new()),
            Some(m) => match m.get("fElements") {
                Some(Value::Doubles(values)) => Ok(values.clone()),
                Some(Value::Null) => Ok(Vec::new()),
                other => Err(missing(m, "fElements", other)),
            },
        },
        None => Err(missing(o, name, None)),
    }
}

/// The `RooFitResult` in a key's object bytes (`RootFile::read_object`), with the file's streamer infos.
/// Runs on a thread of its own with a 161 MiB stack reserved (see the module documentation).
pub fn parse_fit_result(infos: &[StreamerInfo], object: &[u8], origin: u64) -> Result<FitResult> {
    on_deep_stack(|| read_fit_result(infos, object, origin))
}

fn read_fit_result(infos: &[StreamerInfo], object: &[u8], origin: u64) -> Result<FitResult> {
    let infos = Infos::new(infos);
    let (r, top) = read_top(&infos, "RooFitResult", object, origin)?;
    let o = r.object(top)?;
    if !(4..=5).contains(&o.version) {
        return Err(Error::Unsupported(format!("RooFitResult version {}", o.version)));
    }
    let history = match o.get("_statusHistory") {
        None => Vec::new(),
        Some(Value::Array(steps)) => steps
            .iter()
            .map(|s| match s {
                Value::Object(p) => Ok((string(p, "first")?, int(p, "second")? as i32)),
                other => Err(Error::Unsupported(format!("RooFitResult::_statusHistory holds {}", kind_of(other)))),
            })
            .collect::<Result<_>>()?,
        Some(other) => return Err(missing(o, "_statusHistory", Some(other))),
    };
    let fit = FitResult {
        name: string(o, "fName")?,
        title: string(o, "fTitle")?,
        status: int(o, "_status")? as i32,
        covariance_quality: int(o, "_covQual")? as i32,
        min_nll: float(o, "_minNLL")?,
        edm: float(o, "_edm")?,
        invalid_nll: int(o, "_numBadNLL")? as i32,
        status_history: history,
        constant_parameters: variables_of(&r, o, "_constPars")?,
        initial_parameters: variables_of(&r, o, "_initPars")?,
        final_parameters: variables_of(&r, o, "_finalPars")?,
        correlation: elements(&r, o, "_CM")?,
        covariance: elements(&r, o, "_VM")?,
        global_correlations: elements(&r, o, "_GC")?,
    };
    let n = fit.final_parameters.len();
    let nn = n.checked_mul(n).ok_or_else(|| Error::Unsupported(format!("RooFitResult {}: {n} parameters overflow matrix size", fit.name)))?;
    for (what, values, len) in [("correlation", &fit.correlation, nn), ("covariance", &fit.covariance, nn), ("global correlations", &fit.global_correlations, n)] {
        if !values.is_empty() && values.len() != len {
            return Err(Error::Unsupported(format!("RooFitResult {}: {} {what} values for {n} parameters", fit.name, values.len())));
        }
    }
    Ok(fit)
}

/// The `RooRealVar`s of the `RooArgSet` or `RooArgList` (`class`) in a key's object bytes, in its order.
/// Runs on a thread of its own with a 161 MiB stack reserved (see the module documentation).
pub fn parse_variables(infos: &[StreamerInfo], class: &str, object: &[u8], origin: u64) -> Result<Vec<Variable>> {
    on_deep_stack(|| read_variables(infos, class, object, origin))
}

fn read_variables(infos: &[StreamerInfo], class: &str, object: &[u8], origin: u64) -> Result<Vec<Variable>> {
    if class != "RooArgSet" && class != "RooArgList" {
        return Err(Error::Unsupported(format!("{class} is not a RooArgSet or RooArgList")));
    }
    let infos = Infos::new(infos);
    let (r, top) = read_top(&infos, class, object, origin)?;
    let set = r.object(top)?;
    collection(&r, set)?.into_iter().map(|v| variable(&r, v)).collect()
}

/// An object's class, name and title: `fName` and `fTitle` of a `TNamed`, `_name` of a collection; an object of
/// neither kind has an empty name and title (ROOT's `GetName` and `GetTitle` give its class's name and description,
/// which are not in the file).
fn node(o: &Object) -> Node {
    let text = |name| match o.get(name) {
        Some(Value::Str(s)) => Some(s.clone()),
        _ => None,
    };
    let name = text("fName").or_else(|| text("_name")).unwrap_or_default();
    Node { class_name: o.class.to_string(), name, title: text("fTitle").unwrap_or_default() }
}

/// The states of a `RooCategory` (or other `RooAbsCategory`): from `_stateNames` and `_insertionOrder` (class
/// version 3 and later of `RooAbsCategory`), else from the `RooCatType`s of `_types` (a `TObjArray` in version 1,
/// a `vector<RooCatType*>` in version 2) and `_value`.
fn category(r: &Reader, o: &Object) -> Result<Category> {
    let name = string(o, "fName")?;
    let title = string(o, "fTitle")?;
    if let Some(Value::Array(pairs)) = o.get("_stateNames") {
        let mut states = Vec::new();
        for p in pairs {
            let Value::Object(p) = p else { return Err(Error::Unsupported(format!("RooAbsCategory {name}: a state is {}", kind_of(p)))) };
            states.push((string(p, "first")?, int(p, "second")? as i32));
        }
        if let Some(Value::Array(order)) = o.get("_insertionOrder") {
            let order: Vec<&str> = order.iter().filter_map(|v| if let Value::Str(s) = v { Some(s.as_str()) } else { None }).collect();
            // Each label's first place in the insertion order (a map: the file sets how many states there are).
            let mut place: HashMap<&str, usize> = HashMap::with_capacity(order.len());
            for (i, l) in order.iter().enumerate() {
                place.entry(l).or_insert(i);
            }
            let labels: HashSet<&str> = states.iter().map(|(s, _)| s.as_str()).collect();
            if order.len() == states.len() && order.iter().all(|l| labels.contains(l)) {
                let mut sorted: Vec<(usize, (String, i32))> = states.into_iter().map(|s| (place.get(s.0.as_str()).copied().unwrap_or(usize::MAX), s)).collect();
                sorted.sort_by_key(|(i, _)| *i);
                states = sorted.into_iter().map(|(_, s)| s).collect();
            }
        }
        return Ok(Category { name, title, states, index: int(o, "_currentIndex")? as i32 });
    }
    let cat_type = |t: &Object| -> Result<(String, i32)> {
        let label = match t.get("_label") {
            Some(Value::Array(chars)) => chars.iter().map_while(|c| match c { Value::Int(b) if *b != 0 => Some(*b as u8), _ => None }).collect::<Vec<u8>>(),
            other => return Err(missing(t, "_label", other)),
        };
        Ok((String::from_utf8_lossy(&label).into_owned(), int(t, "_value")? as i32))
    };
    let types = match o.get("_types") {
        Some(Value::Object(array)) => match array.get("objects") {
            Some(Value::Array(items)) => linked(r, items, "RooAbsCategory::_types")?,
            _ => return Err(Error::Unsupported("RooAbsCategory::_types without objects".into())),
        },
        Some(Value::Array(items)) => linked(r, items, "RooAbsCategory::_types")?,
        other => return Err(missing(o, "_types", other)),
    };
    let states = types.into_iter().map(cat_type).collect::<Result<Vec<_>>>()?;
    let index = match o.get("_value") {
        Some(Value::Object(t)) => cat_type(t)?.1,
        other => return Err(missing(o, "_value", other)),
    };
    Ok(Category { name, title, states, index })
}

/// The entries of a data store: a `RooVectorDataStore`'s `_nEntries` (ROOT 5) or the length of its first column, a
/// `RooTreeDataStore`'s tree's `fEntries`, the sum over a `RooCompositeDataStore`'s components.
fn store_entries(r: &Reader, store: &Object, depth: usize) -> Result<Option<u64>> {
    let unsigned = |n: i64| u64::try_from(n).map_err(|_| Error::Unsupported(format!("{} with {n} entries", store.class)));
    match store.class.as_str() {
        "RooVectorDataStore" => {
            if let Some(Value::Int(n)) = store.get("_nEntries") {
                return unsigned(*n).map(Some);
            }
            for list in ["_realStoreList", "_realfStoreList", "_catStoreList"] {
                if let Some(Value::Array(columns)) = store.get(list) {
                    if let Some(first) = columns.first() {
                        let column = r.pointee(first, list)?.ok_or_else(|| Error::Unsupported(format!("{list} holds a null pointer")))?;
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
            let Some(Value::Array(pairs)) = store.get("_dataMap") else { return Err(missing(store, "_dataMap", store.get("_dataMap"))) };
            let mut total = 0u64;
            for p in pairs {
                let Value::Object(p) = p else { return Err(Error::Unsupported("RooCompositeDataStore::_dataMap".into())) };
                let component = p.get("second").map(|v| r.pointee(v, "RooCompositeDataStore::_dataMap")).transpose()?.flatten();
                let Some(component) = component else { return Err(Error::Unsupported("RooCompositeDataStore with a null component".into())) };
                match store_entries(r, component, depth + 1)? {
                    Some(n) => total = total.checked_add(n).ok_or_else(|| Error::Unsupported("RooCompositeDataStore entry count overflows".into()))?,
                    None => return Ok(None),
                }
            }
            Ok(Some(total))
        }
        other => Err(Error::Unsupported(format!("data store {other}"))),
    }
}

fn dataset(r: &Reader, d: &Object) -> Result<Dataset> {
    let Node { class_name, name, title } = node(d);
    if !d.is("RooAbsData") {
        return Err(Error::Unsupported(format!("{class_name} {name} in a workspace's data list")));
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
            Some(format!("RooTreeDataStore_{}_{}", string(store, "fName")?, string(store, "fTitle")?.replace([' ', '-'], "_")))
        }
        _ => None,
    };
    let weight_variable = match store {
        Some(store) if d.class == "RooDataSet" && (store.class == "RooVectorDataStore" || store.class == "RooTreeDataStore") => {
            store.get("_wgtVar").map(|v| r.pointee(v, "_wgtVar")).transpose()?.flatten().map(|v| node(v).name)
        }
        _ => None,
    };
    let sum_entries = match (d.class.as_str(), store) {
        ("RooDataHist", _) => hist_sum(r, d)?,
        ("RooDataSet", Some(store)) if store.class == "RooVectorDataStore" => match store.get("_sumWeight") {
            Some(Value::Float(sum)) => Some(*sum),
            _ => None,
        },
        ("RooDataSet", Some(store)) if store.class == "RooTreeDataStore" && weight_variable.is_none() => entries.map(|n| n as f64),
        _ => None,
    };
    Ok(Dataset { class_name, name, title, entries, tree, sum_entries, weight_variable })
}

/// `RooDataHist::sumEntries()`: `ROOT::Math::KahanSum<double>::Accumulate(_wgt, _wgt + _arrSize).Sum()`, where
/// `_arrSize` is what `RooDataHist::initialize` recomputes on reading, the product of its variables' bin counts.
/// `None` when those cannot be counted here or do not match the weights in the file.
fn hist_sum(r: &Reader, d: &Object) -> Result<Option<f64>> {
    let (Some(Value::Doubles(weights)), Some(Value::Int(size))) = (d.get("_wgt"), d.get("_arrSize")) else { return Ok(None) };
    let Some(Value::Object(vars)) = d.get("_vars") else { return Ok(None) };
    let mut bins: u64 = 1;
    for v in collection(r, vars)? {
        let n = match v.class.as_str() {
            "RooRealVar" => match v.get("_binning").map(|b| r.pointee(b, "RooRealVar::_binning")).transpose()?.flatten() {
                Some(b) if b.class == "RooUniformBinning" || b.class == "RooBinning" => match b.get("_nbins") {
                    Some(Value::Int(n)) if *n >= 0 => *n as u64,
                    _ => return Ok(None),
                },
                _ => return Ok(None),
            },
            "RooCategory" => category(r, v)?.states.len() as u64,
            _ => return Ok(None),
        };
        bins = bins.saturating_mul(n);
    }
    if u64::try_from(*size).ok() != Some(bins) || weights.len() as u64 != bins {
        return Ok(None);
    }
    // KahanSum<double, 1>: Add, then Sum() = 0. + the sum.
    let (mut sum, mut carry) = (0.0f64, 0.0f64);
    for &x in weights {
        let y = x - carry;
        let t = sum + y;
        carry = (t - sum) - y;
        sum = t;
    }
    Ok(Some(0.0 + sum))
}

/// A generic object of a workspace as `allGenericObjects` gives it: the object a `RooTObjWrap` wraps (the first
/// of its `_list`), any other object itself.
fn generic(r: &Reader, o: &Object) -> Result<Node> {
    if o.class != "RooTObjWrap" {
        return Ok(node(o));
    }
    match linked_list(r, o, "_list")?.first() {
        Some(payload) => Ok(node(payload)),
        None => Err(Error::Unsupported(format!("RooTObjWrap {} wrapping nothing", node(o).name))),
    }
}

/// The `RooWorkspace` in a key's object bytes (`RootFile::read_object`), with the file's streamer infos.
/// Runs on a thread of its own with a 161 MiB stack reserved (see the module documentation).
pub fn parse_workspace(infos: &[StreamerInfo], object: &[u8], origin: u64) -> Result<Workspace> {
    on_deep_stack(|| read_workspace(infos, object, origin))
}

fn read_workspace(infos: &[StreamerInfo], object: &[u8], origin: u64) -> Result<Workspace> {
    let infos = Infos::new(infos);
    let (r, top) = read_top(&infos, "RooWorkspace", object, origin)?;
    let w = r.object(top)?;
    let owned = match w.get("_allOwnedNodes") {
        Some(Value::Object(set)) => collection(&r, set)?,
        other => return Err(missing(w, "_allOwnedNodes", other)),
    };
    let mut nodes = Vec::new();
    let mut variables = Vec::new();
    let mut categories = Vec::new();
    for o in owned {
        nodes.push(node(o));
        if o.class == "RooRealVar" {
            variables.push(variable(&r, o)?);
        } else if o.class == "RooCategory" {
            categories.push(category(&r, o)?);
        }
    }
    // A list that the workspace's class version does not have (its streamer info has no such member: embedded data
    // and snapshots came with version 8 of ROOT 5.26 and later) is empty.
    let list = |name| if w.get(name).is_none() { Ok(Vec::new()) } else { linked_list(&r, w, name) };
    let datasets = |name| list(name)?.into_iter().map(|d| dataset(&r, d)).collect::<Result<Vec<_>>>();
    let snapshots = list("_snapshots")?
        .into_iter()
        .map(|s| {
            let items = collection(&r, s)?;
            let variables = items.iter().filter(|v| v.class == "RooRealVar").map(|v| variable(&r, v)).collect::<Result<Vec<_>>>()?;
            Ok(NamedSet { name: string(s, "_name")?, members: items.iter().map(|o| node(o).name).collect(), variables })
        })
        .collect::<Result<Vec<_>>>()?;
    let named_sets = match w.get("_namedSets") {
        Some(Value::Array(pairs)) => pairs
            .iter()
            .map(|p| match p {
                Value::Object(p) => match p.get("second") {
                    Some(Value::Object(set)) => Ok(NamedSet { name: string(p, "first")?, members: collection(&r, set)?.iter().map(|o| node(o).name).collect(), variables: Vec::new() }),
                    other => Err(missing(p, "second", other)),
                },
                other => Err(Error::Unsupported(format!("RooWorkspace::_namedSets holds {}", kind_of(other)))),
            })
            .collect::<Result<Vec<_>>>()?,
        None => Vec::new(),
        other => return Err(missing(w, "_namedSets", other)),
    };
    Ok(Workspace {
        name: string(w, "fName")?,
        title: string(w, "fTitle")?,
        nodes,
        variables,
        categories,
        datasets: datasets("_dataList")?,
        embedded_datasets: datasets("_embeddedDataList")?,
        snapshots,
        named_sets,
        generic_objects: list("_genObjects")?.into_iter().map(|o| generic(&r, o)).collect::<Result<Vec<_>>>()?,
    })
}

impl<S: ByteSource> RootFile<S> {
    /// The object behind `key`, of one of `classes`, read by `parse`; an error names the key.
    fn roofit<T>(&self, key: &Key, classes: &[&str], parse: impl FnOnce(&[StreamerInfo], &[u8], u64) -> Result<T>) -> Result<T> {
        if !classes.contains(&key.class_name.as_str()) {
            return Err(Error::KeyNotFound(format!("{} is a {} not a {}", key.name, key.class_name, classes.join(" or "))));
        }
        let infos = self.streamer_infos()?;
        let (object, origin) = self.read_object(key)?;
        parse(&infos, &object, origin).map_err(|e| match e {
            Error::Format { offset, message } => Error::format(offset, format!("{} {}: {message}", key.class_name, key.name)),
            Error::Unsupported(message) => Error::Unsupported(format!("{} {}: {message}", key.class_name, key.name)),
            other => other,
        })
    }

    /// The `RooFitResult` behind `key`. Reads the file's streamer-info record on each call (as `variables` and
    /// `workspace` do); see the module documentation.
    pub fn fit_result(&self, key: &Key) -> Result<FitResult> {
        self.roofit(key, &["RooFitResult"], parse_fit_result)
    }

    /// The `RooFitResult` at `path` (`fit_s`, `dir/fit_b`), found as `key_at` finds it.
    pub fn fit_result_at(&self, path: &str) -> Result<FitResult> {
        self.fit_result(&self.key_at(path)?)
    }

    /// The `RooRealVar`s of the `RooArgSet` or `RooArgList` behind `key`, in its order; a set holding anything else
    /// is refused.
    pub fn variables(&self, key: &Key) -> Result<Vec<Variable>> {
        let class = key.class_name.clone();
        self.roofit(key, &["RooArgSet", "RooArgList"], |infos, object, origin| parse_variables(infos, &class, object, origin))
    }

    /// The variables of the `RooArgSet` or `RooArgList` at `path` (`nuisances_prefit`, `norm_fit_s`), found as
    /// `key_at` finds it.
    pub fn variables_at(&self, path: &str) -> Result<Vec<Variable>> {
        self.variables(&self.key_at(path)?)
    }

    /// The `RooWorkspace` behind `key`. The entries of a dataset whose tree is a key of its own (`Dataset::tree`)
    /// are read from that tree when `key` is a top-level key; `workspace_at` finds them in any directory.
    pub fn workspace(&self, key: &Key) -> Result<Workspace> {
        if self.keys().iter().any(|k| k.seek_key == key.seek_key) {
            self.workspace_in(key, "")
        } else {
            self.roofit(key, &["RooWorkspace"], parse_workspace)
        }
    }

    /// The `RooWorkspace` at `path` (`w`, `dir/w`), found as `key_at` finds it.
    pub fn workspace_at(&self, path: &str) -> Result<Workspace> {
        let path = path.trim_matches('/');
        self.workspace_in(&self.key_at(path)?, path.rsplit_once('/').map_or("", |(dir, _)| dir))
    }

    /// The workspace behind `key`, with the entries of its datasets' trees in the directory at `dir`.
    fn workspace_in(&self, key: &Key, dir: &str) -> Result<Workspace> {
        let mut w = self.roofit(key, &["RooWorkspace"], parse_workspace)?;
        for d in w.datasets.iter_mut().chain(w.embedded_datasets.iter_mut()) {
            let Some(tree) = d.tree.as_ref().filter(|_| d.entries.is_none()) else { continue };
            let path = if dir.is_empty() { tree.clone() } else { format!("{dir}/{tree}") };
            match self.tree_entries(&path) {
                Ok(n) => {
                    let n = u64::try_from(n).map_err(|_| Error::Unsupported(format!("tree {path} of {n} entries")))?;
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
        Ok(w)
    }
}
