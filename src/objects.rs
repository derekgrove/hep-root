//! What a key holds, by its class name, for an explorer listing a file; and the `RootFile` accessors of every
//! object kind besides trees and one-dimensional histograms (`histogram2d`, `profile`, `efficiency`, `graph`, ...).

use crate::efficiency::{parse_efficiency, Efficiency};
use crate::error::{Error, Result};
use crate::file::{is_rntuple, is_tree, Key, RootFile};
use crate::graph::{is_graph, parse_graph, Graph};
use crate::histogram::{histogram_dimension, parse_histogram, parse_histogram2d, parse_histogram3d, AnyHistogram, Histogram2D, Histogram3D};
use crate::profile::{parse_profile, parse_profile2d, Profile, Profile2D};
use crate::source::ByteSource;

/// The kind of object behind a key's class name.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum ObjectKind {
    /// A `TTree`, `TNtuple` or `TNtupleD` (`RootFile::tree_at`).
    Tree,
    /// An RNTuple: `ROOT::RNTuple`, format 1 (`RootFile::rntuple_at`, `read_field`), or the pre-release
    /// `ROOT::Experimental::RNTuple`, which `rntuple_at` refuses.
    RNTuple,
    /// A `TH1`, `TH2` or `TH3` of kind C, S, I, L, F or D (`RootFile::histogram_at`, `histogram2d_at`,
    /// `histogram3d_at`, `any_histogram_at`).
    Histogram { dimension: usize },
    /// A `TProfile` (dimension 1, `RootFile::profile_at`) or `TProfile2D` (2, `RootFile::profile2d_at`).
    Profile { dimension: usize },
    /// A `TEfficiency` (`RootFile::efficiency_at`).
    Efficiency,
    /// A `TGraph`, `TGraphErrors` or `TGraphAsymmErrors` (`RootFile::graph_at`).
    Graph,
    /// A `TDirectory` or `TDirectoryFile` (`RootFile::directory_keys_at`).
    Directory,
    /// A `RooFitResult` (`RootFile::fit_result_at`).
    FitResult,
    /// A `RooArgSet` or `RooArgList`, read as variables when it holds `RooRealVar`s (`RootFile::variables_at`).
    Variables,
    /// A `RooWorkspace` (`RootFile::workspace_at`).
    Workspace,
    /// A class ROOT users commonly store that this crate recognises but does not read (a canvas, a function, a
    /// sparse or polygon histogram, a RooFit object, ...).
    NotRead,
    /// Any other class.
    Unknown,
}

/// Classes recognised but not read; every other class whose name starts with `Roo` (RooFit) is too.
const NOT_READ: &[&str] = &[
    "TCanvas", "TPad", "TF1", "TF2", "TF3", "TF12", "TFormula", "TH2Poly", "TProfile2Poly", "TH1K", "TProfile3D",
    "THnSparseD", "THnSparseF", "THnSparseL", "THnSparseI", "THnSparseS", "THnSparseC", "THnD", "THnF", "THnL",
    "THnI", "THnS", "THnC", "THStack", "TMultiGraph", "TGraph2D", "TGraph2DErrors", "TGraph2DAsymmErrors",
    "TGraphBentErrors", "TGraphMultiErrors", "TGraphPolar", "TGraphPolargram", "TGraphTime", "TCutG", "TLegend",
    "TPaveText", "TLatex", "TText", "TLine", "TArrow", "TBox", "TEllipse", "TSpline3", "TSpline5", "TObjString",
    "TNamed", "TList", "THashList", "TObjArray", "TMap", "TClonesArray", "TVectorT<double>", "TVectorT<float>",
    "TMatrixT<double>", "TMatrixT<float>", "TMatrixTSym<double>", "TMatrixTSym<float>", "TParameter<double>",
    "TParameter<float>", "TParameter<int>", "TParameter<long>", "TParameter<Long64_t>", "TParameter<bool>",
    "TProcessID", "TEntryList", "TEventList", "TChain", "TStyle", "TColor", "TGeoManager", "TKey",
];

/// The kind of object behind a key's class name.
pub fn classify(class: &str) -> ObjectKind {
    if is_tree(class) {
        ObjectKind::Tree
    } else if is_rntuple(class) {
        ObjectKind::RNTuple
    } else if let Some(dimension) = histogram_dimension(class) {
        ObjectKind::Histogram { dimension }
    } else if class == "TProfile" {
        ObjectKind::Profile { dimension: 1 }
    } else if class == "TProfile2D" {
        ObjectKind::Profile { dimension: 2 }
    } else if class == "TEfficiency" {
        ObjectKind::Efficiency
    } else if is_graph(class) {
        ObjectKind::Graph
    } else if class.starts_with("TDirectory") {
        ObjectKind::Directory
    } else if class == "RooFitResult" {
        ObjectKind::FitResult
    } else if class == "RooArgSet" || class == "RooArgList" {
        ObjectKind::Variables
    } else if class == "RooWorkspace" {
        ObjectKind::Workspace
    } else if class.starts_with("Roo") || NOT_READ.contains(&class) {
        ObjectKind::NotRead
    } else {
        ObjectKind::Unknown
    }
}

impl<S: ByteSource> RootFile<S> {
    /// The object behind `key` read by `parse`; a malformed object's error names the key.
    fn parsed<T>(&self, key: &Key, parse: fn(&str, &[u8], u64) -> Result<T>) -> Result<T> {
        let (object, origin) = self.read_object(key)?;
        parse(&key.class_name, &object, origin).map_err(|e| match e {
            Error::Format { offset, message } => Error::format(offset, format!("{} {}: {message}", key.class_name, key.name)),
            Error::Unsupported(message) => Error::Unsupported(format!("{} {}: {message}", key.class_name, key.name)),
            other => other,
        })
    }

    /// The histogram of any dimension (`TH1C` ... `TH3D`) behind `key`.
    pub fn any_histogram(&self, key: &Key) -> Result<AnyHistogram> {
        self.parsed(key, parse_histogram)
    }

    /// The histogram of any dimension at `path`, found as `key_at` finds it.
    pub fn any_histogram_at(&self, path: &str) -> Result<AnyHistogram> {
        self.any_histogram(&self.key_at(path)?)
    }

    /// The two-dimensional histogram (`TH2C` ... `TH2D`) behind `key`.
    pub fn histogram2d(&self, key: &Key) -> Result<Histogram2D> {
        self.parsed(key, parse_histogram2d)
    }

    /// The two-dimensional histogram at `path`, found as `key_at` finds it.
    pub fn histogram2d_at(&self, path: &str) -> Result<Histogram2D> {
        self.histogram2d(&self.key_at(path)?)
    }

    /// The three-dimensional histogram (`TH3C` ... `TH3D`) behind `key`.
    pub fn histogram3d(&self, key: &Key) -> Result<Histogram3D> {
        self.parsed(key, parse_histogram3d)
    }

    /// The three-dimensional histogram at `path`, found as `key_at` finds it.
    pub fn histogram3d_at(&self, path: &str) -> Result<Histogram3D> {
        self.histogram3d(&self.key_at(path)?)
    }

    /// The `TProfile` behind `key`.
    pub fn profile(&self, key: &Key) -> Result<Profile> {
        self.parsed(key, parse_profile)
    }

    /// The `TProfile` at `path`, found as `key_at` finds it.
    pub fn profile_at(&self, path: &str) -> Result<Profile> {
        self.profile(&self.key_at(path)?)
    }

    /// The `TProfile2D` behind `key`.
    pub fn profile2d(&self, key: &Key) -> Result<Profile2D> {
        self.parsed(key, parse_profile2d)
    }

    /// The `TProfile2D` at `path`, found as `key_at` finds it.
    pub fn profile2d_at(&self, path: &str) -> Result<Profile2D> {
        self.profile2d(&self.key_at(path)?)
    }

    /// The `TEfficiency` behind `key`.
    pub fn efficiency(&self, key: &Key) -> Result<Efficiency> {
        self.parsed(key, parse_efficiency)
    }

    /// The `TEfficiency` at `path`, found as `key_at` finds it.
    pub fn efficiency_at(&self, path: &str) -> Result<Efficiency> {
        self.efficiency(&self.key_at(path)?)
    }

    /// The graph (`TGraph`, `TGraphErrors`, `TGraphAsymmErrors`) behind `key`.
    pub fn graph(&self, key: &Key) -> Result<Graph> {
        self.parsed(key, parse_graph)
    }

    /// The graph at `path`, found as `key_at` finds it.
    pub fn graph_at(&self, path: &str) -> Result<Graph> {
        self.graph(&self.key_at(path)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classes_are_classified() {
        assert_eq!(classify("TTree"), ObjectKind::Tree);
        assert_eq!(classify("TNtupleD"), ObjectKind::Tree);
        assert_eq!(classify("ROOT::RNTuple"), ObjectKind::RNTuple);
        assert_eq!(classify("TH1L"), ObjectKind::Histogram { dimension: 1 });
        assert_eq!(classify("TH2C"), ObjectKind::Histogram { dimension: 2 });
        assert_eq!(classify("TH3D"), ObjectKind::Histogram { dimension: 3 });
        assert_eq!(classify("TProfile"), ObjectKind::Profile { dimension: 1 });
        assert_eq!(classify("TProfile2D"), ObjectKind::Profile { dimension: 2 });
        assert_eq!(classify("TEfficiency"), ObjectKind::Efficiency);
        assert_eq!(classify("TGraphAsymmErrors"), ObjectKind::Graph);
        assert_eq!(classify("TDirectoryFile"), ObjectKind::Directory);
        assert_eq!(classify("RooFitResult"), ObjectKind::FitResult);
        assert_eq!(classify("RooArgSet"), ObjectKind::Variables);
        assert_eq!(classify("RooArgList"), ObjectKind::Variables);
        assert_eq!(classify("RooWorkspace"), ObjectKind::Workspace);
        for class in ["RooRealVar", "RooDataSet", "TCanvas", "THnSparseD", "TF1", "TH2Poly", "TProfile3D", "TH1K"] {
            assert_eq!(classify(class), ObjectKind::NotRead, "{class}");
        }
        for class in ["TH1", "TH4D", "TH1X", "TH12D", "", "MyClass", "TGraph2", "TProfile1D"] {
            assert_eq!(classify(class), ObjectKind::Unknown, "{class}");
        }
    }
}
