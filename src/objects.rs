//! What a key holds, by its class name, for an explorer listing a file; and the `RootFile` accessors of every
//! object kind besides trees and one-dimensional histograms (`histogram2d`, `profile`, `efficiency`, `graph`, ...).

use crate::analysis::{
    is_collection, is_matrix, is_nd_histogram, is_parameter, is_sparse_histogram, is_vector,
};
use crate::efficiency::{parse_efficiency, Efficiency};
use crate::error::{Error, Result};
use crate::file::{is_rntuple, is_tree, Key, RootFile};
use crate::graph::{is_graph, is_graph2d, parse_graph, parse_graph2d, Graph, Graph2D};
use crate::histogram::{
    histogram_dimension, parse_histogram, parse_histogram2d, parse_histogram3d, AnyHistogram,
    Histogram2D, Histogram3D,
};
use crate::profile::{
    parse_profile, parse_profile2d, parse_profile3d, Profile, Profile2D, Profile3D,
};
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
    /// A `TProfile` (dimension 1, `RootFile::profile_at`), `TProfile2D` (2, `RootFile::profile2d_at`),
    /// or `TProfile3D` (3, `RootFile::profile3d_at`).
    Profile { dimension: usize },
    /// A `TEfficiency` (`RootFile::efficiency_at`).
    Efficiency,
    /// A `TGraph`, `TGraphErrors` or `TGraphAsymmErrors` (`RootFile::graph_at`).
    Graph,
    /// A `TGraph2D`, `TGraph2DErrors` or `TGraph2DAsymmErrors` (`RootFile::graph2d_at`).
    Graph2D,
    /// A `TDirectory` or `TDirectoryFile` (`RootFile::directory_keys_at`).
    Directory,
    /// A `RooFitResult` (`RootFile::fit_result_at`).
    FitResult,
    /// A `RooArgSet` or `RooArgList`, read as variables when it holds `RooRealVar`s (`RootFile::variables_at`).
    Variables,
    /// A `RooWorkspace` (`RootFile::workspace_at`).
    Workspace,
    /// A `RooDataHist` (`RootFile::data_hist_at`).
    DataHist,
    /// A `RooDataSet` (`RootFile::data_set_at`).
    DataSet,
    /// A `RooHistPdf` (`RootFile::hist_pdf_at`).
    HistPdf,
    /// A `RooFormulaVar` (`RootFile::formula_var_at`).
    FormulaVar,
    /// A `RooStats::ModelConfig` (`RootFile::model_config_at`).
    ModelConfig,
    /// A `RooStats::HypoTestResult` (`RootFile::hypo_test_result_at`).
    HypoTestResult,
    /// A `RooStats::HypoTestInverterResult` (`RootFile::hypo_test_inverter_result_at`).
    HypoTestInverterResult,
    /// A `TParameter<T>` (`RootFile::parameter_at`).
    Parameter,
    /// A `TObjString` (`RootFile::obj_string_at`).
    ObjString,
    /// A `TNamed` (`RootFile::named_at`).
    Named,
    /// A `TVectorT<float>` or `TVectorT<double>` (`RootFile::vector_at`).
    Vector,
    /// A `TMatrixT<float/double>` or `TMatrixTSym<float/double>` (`RootFile::matrix_at`).
    Matrix,
    /// A `TList`, `THashList` or `TObjArray` (`RootFile::collection_at`).
    Collection,
    /// A `TMap` (`RootFile::map_at`).
    Map,
    /// A `THnSparse*` sparse N-dimensional histogram (`RootFile::sparse_histogram_at`).
    SparseHistogram,
    /// A `THn*` dense N-dimensional histogram (`RootFile::nd_histogram_at`).
    NdHistogram,
    /// A class ROOT users commonly store that this crate recognises but does not read (a canvas, a function, a
    /// polygon histogram, a RooFit object, ...).
    NotRead,
    /// Any other class.
    Unknown,
}

/// Classes recognised but not read; every other class whose name starts with `Roo` (RooFit) is too.
const NOT_READ: &[&str] = &[
    "TCanvas",
    "TPad",
    "TF1",
    "TF2",
    "TF3",
    "TF12",
    "TFormula",
    "TH2Poly",
    "TProfile2Poly",
    "TH1K",
    "THStack",
    "TMultiGraph",
    "TGraphBentErrors",
    "TGraphMultiErrors",
    "TGraphPolar",
    "TGraphPolargram",
    "TGraphTime",
    "TCutG",
    "TLegend",
    "TPaveText",
    "TLatex",
    "TText",
    "TLine",
    "TArrow",
    "TBox",
    "TEllipse",
    "TSpline3",
    "TSpline5",
    "TClonesArray",
    "TProcessID",
    "TEntryList",
    "TEventList",
    "TChain",
    "TStyle",
    "TColor",
    "TGeoManager",
    "TKey",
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
    } else if class == "TProfile3D" {
        ObjectKind::Profile { dimension: 3 }
    } else if class == "TEfficiency" {
        ObjectKind::Efficiency
    } else if is_graph(class) {
        ObjectKind::Graph
    } else if is_graph2d(class) {
        ObjectKind::Graph2D
    } else if class.starts_with("TDirectory") {
        ObjectKind::Directory
    } else if class == "RooFitResult" {
        ObjectKind::FitResult
    } else if class == "RooArgSet" || class == "RooArgList" {
        ObjectKind::Variables
    } else if class == "RooWorkspace" {
        ObjectKind::Workspace
    } else if class == "RooDataHist" {
        ObjectKind::DataHist
    } else if class == "RooDataSet" {
        ObjectKind::DataSet
    } else if class == "RooHistPdf" {
        ObjectKind::HistPdf
    } else if class == "RooFormulaVar" {
        ObjectKind::FormulaVar
    } else if class == "RooStats::ModelConfig" {
        ObjectKind::ModelConfig
    } else if class == "RooStats::HypoTestResult" {
        ObjectKind::HypoTestResult
    } else if class == "RooStats::HypoTestInverterResult" {
        ObjectKind::HypoTestInverterResult
    } else if is_parameter(class) {
        ObjectKind::Parameter
    } else if class == "TObjString" {
        ObjectKind::ObjString
    } else if class == "TNamed" {
        ObjectKind::Named
    } else if is_vector(class) {
        ObjectKind::Vector
    } else if is_matrix(class) {
        ObjectKind::Matrix
    } else if is_collection(class) {
        ObjectKind::Collection
    } else if class == "TMap" {
        ObjectKind::Map
    } else if is_sparse_histogram(class) {
        ObjectKind::SparseHistogram
    } else if is_nd_histogram(class) {
        ObjectKind::NdHistogram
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

    /// The `TProfile3D` behind `key`.
    pub fn profile3d(&self, key: &Key) -> Result<Profile3D> {
        self.parsed(key, parse_profile3d)
    }

    /// The `TProfile3D` at `path`, found as `key_at` finds it.
    pub fn profile3d_at(&self, path: &str) -> Result<Profile3D> {
        self.profile3d(&self.key_at(path)?)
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

    /// The 2D graph (`TGraph2D`, `TGraph2DErrors`, `TGraph2DAsymmErrors`) behind `key`.
    pub fn graph2d(&self, key: &Key) -> Result<Graph2D> {
        self.parsed(key, parse_graph2d)
    }

    /// The 2D graph at `path`, found as `key_at` finds it.
    pub fn graph2d_at(&self, path: &str) -> Result<Graph2D> {
        self.graph2d(&self.key_at(path)?)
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
        assert_eq!(classify("TProfile3D"), ObjectKind::Profile { dimension: 3 });
        assert_eq!(classify("TEfficiency"), ObjectKind::Efficiency);
        assert_eq!(classify("TGraphAsymmErrors"), ObjectKind::Graph);
        assert_eq!(classify("TGraph2D"), ObjectKind::Graph2D);
        assert_eq!(classify("TGraph2DErrors"), ObjectKind::Graph2D);
        assert_eq!(classify("TGraph2DAsymmErrors"), ObjectKind::Graph2D);
        assert_eq!(classify("TDirectoryFile"), ObjectKind::Directory);
        assert_eq!(classify("RooFitResult"), ObjectKind::FitResult);
        assert_eq!(classify("RooArgSet"), ObjectKind::Variables);
        assert_eq!(classify("RooArgList"), ObjectKind::Variables);
        assert_eq!(classify("RooWorkspace"), ObjectKind::Workspace);
        assert_eq!(classify("RooDataHist"), ObjectKind::DataHist);
        assert_eq!(classify("RooDataSet"), ObjectKind::DataSet);
        assert_eq!(classify("RooHistPdf"), ObjectKind::HistPdf);
        assert_eq!(classify("RooFormulaVar"), ObjectKind::FormulaVar);
        assert_eq!(classify("RooStats::ModelConfig"), ObjectKind::ModelConfig);
        assert_eq!(
            classify("RooStats::HypoTestResult"),
            ObjectKind::HypoTestResult
        );
        assert_eq!(
            classify("RooStats::HypoTestInverterResult"),
            ObjectKind::HypoTestInverterResult
        );
        assert_eq!(classify("TParameter<double>"), ObjectKind::Parameter);
        assert_eq!(classify("TParameter<Long64_t>"), ObjectKind::Parameter);
        assert_eq!(classify("TParameter<bool>"), ObjectKind::Parameter);
        assert_eq!(classify("TObjString"), ObjectKind::ObjString);
        assert_eq!(classify("TNamed"), ObjectKind::Named);
        assert_eq!(classify("TVectorT<double>"), ObjectKind::Vector);
        assert_eq!(classify("TVectorT<float>"), ObjectKind::Vector);
        assert_eq!(classify("TMatrixT<double>"), ObjectKind::Matrix);
        assert_eq!(classify("TMatrixTSym<float>"), ObjectKind::Matrix);
        assert_eq!(classify("TList"), ObjectKind::Collection);
        assert_eq!(classify("THashList"), ObjectKind::Collection);
        assert_eq!(classify("TObjArray"), ObjectKind::Collection);
        assert_eq!(classify("TMap"), ObjectKind::Map);
        assert_eq!(classify("THnSparseT<TArrayD>"), ObjectKind::SparseHistogram);
        assert_eq!(classify("THnSparseD"), ObjectKind::SparseHistogram);
        assert_eq!(classify("THnT<double>"), ObjectKind::NdHistogram);
        assert_eq!(classify("THnD"), ObjectKind::NdHistogram);
        for class in [
            "RooRealVar",
            "RooGaussian",
            "TCanvas",
            "TF1",
            "TH2Poly",
            "TH1K",
        ] {
            assert_eq!(classify(class), ObjectKind::NotRead, "{class}");
        }
        for class in [
            "TH1",
            "TH4D",
            "TH1X",
            "TH12D",
            "",
            "MyClass",
            "TGraph2",
            "TProfile1D",
        ] {
            assert_eq!(classify(class), ObjectKind::Unknown, "{class}");
        }
    }
}
