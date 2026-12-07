//! Detector-independent pure-Rust ROOT reader, writer, merger, and converter (`#![forbid(unsafe_code)]`, zero C/C++ dependencies).
//!
//! ## Capabilities without ROOT (complementing `uproot`)
//!
//! Alongside general-purpose `TTree` and histogram I/O, `hep-root` covers workflows that `uproot` 5.7 does not
//! currently handle and that otherwise require a full ROOT / PyROOT installation:
//!
//! | Capability (zero ROOT / C++ install) | `hep-root` 0.6 | `uproot` 5.7 |
//! | :--- | :---: | :---: |
//! | **Pure-Rust `hadd`-style file merging** (`TH1`–`TH3`, `TProfile`–`3D`, `TEfficiency`, fast raw-basket `TTree` copy, Format 1.0 `RNTuple`, auto 64-bit) | Yes | No |
//! | **Deeper RooFit / CMS Combine & RooStats reading** (`RooFitResult`, `RooWorkspace`, `RooDataHist`, `RooDataSet`, `RooHistPdf`, `RooFormulaVar`, `ModelConfig`, `HypoTestResult`, `HypoTestInverterResult`, `Workspace::diff`) | Yes | No |
//! | **`TTree` → Format 1.0 `ROOT::RNTuple` streaming conversion** (+ RNTuple ↔ Parquet in Python) | Yes | No |
//! | **Format 1.0 `ROOT::RNTuple` writing & full-spec reading** (chunked blobs, `Structure::Streamer`, quantized reals, representation switches, multi-cluster, `UPDATE` mode) | Yes | Partial read / No write |
//! | **`TEfficiency` (1D–3D)** read & write, with exact ROOT intervals for all 9 statistic options | Yes | No |
//! | **Zero-ROOT CLI (`hep-root`)** + multi-threaded `#![forbid(unsafe_code)]` Rust core & GIL-free Python wheels | Rust + Python + CLI | Python only |
//!
//! ## Feature summary
//!
//! Read: `TFile` headers and keys (32-bit and 64-bit), directory trees, `TTree`/`TBranch`/`TBranchElement`
//! metadata (ROOT 5.22–6.38), compressed `TBasket`s (zlib, LZ4, zstd, LZMA) with pure-Rust parallel multi-threaded
//! decompression, flat, fixed-array, counted-jagged, `Float16_t`/`Double32_t`, split-member, unsplit
//! `std::vector<T>`, nested numeric vectors, full strings (`std::string`, `TString`, `TLeafC`,
//! `std::vector<std::string>`, `std::vector<TString>`), and unsplit object / `std::vector<Object>` branches;
//! histograms (`TH1`/`TH2`/`TH3` of every kind), profiles (`TProfile`/`2D`/`3D`), efficiencies (`TEfficiency`),
//! graphs (`TGraph*`, `TGraph2D*`), analysis objects (`TParameter<T>`, `TObjString`, `TNamed`, `TVectorT`,
//! `TMatrixT`, `TMatrixTSym`, `TList`/`THashList`/`TObjArray`/`TMap`, `THnSparse*`, `THn*`), arbitrary
//! `TStreamerInfo`-described objects ([`mod@members`]), Format 1.0 RNTuples including chunked blobs and streamer
//! fields ([`mod@rntuple`]), RooFit & RooStats fit results, variable sets, workspaces (`Workspace::diff`),
//! `RooDataHist`, `RooDataSet`, `RooHistPdf`, `RooFormulaVar`, `ModelConfig`, `HypoTestResult`, and
//! `HypoTestInverterResult` ([`mod@roofit`]), and multi-file datasets ([`TreeChain`], [`RNTupleChain`]).
//! Positioned local or remote reads are counted.
//!
//! Write, merge, and convert ([`mod@write`], [`mod@rntuple`], [`mod@merge`], [`mod@convert`]): streaming
//! `Write + Seek` and in-memory 32-/64-bit `TFile`s (>2 GiB), safe in-place `UPDATE` mode ([`write::FileUpdater`]),
//! pure-Rust `hadd`-style file merging ([`merge_files`], [`merge_sources`]) with fast raw compressed-basket copying,
//! streaming `TTree`/`TreeChain` → Format 1.0 `ROOT::RNTuple` conversion ([`tree_to_rntuple`], [`chain_to_rntuple`]),
//! directories, histograms (`TH1`–`TH3` with axis titles and bin labels), profiles (`TProfile`–`TProfile3D`),
//! graphs, `TEfficiency`, `TParameter<T>`, `TObjString`, `TNamed`, multi-basket `TTree`s, and Format 1.0
//! `ROOT::RNTuple`s, with pure-Rust `None`, `Zlib`, `Lz4`, and `Zstd` compression. No experiment formats or EDM
//! classes are assumed.
#![forbid(unsafe_code)]

pub mod analysis;
pub mod bulk;
pub mod chain;
pub mod columns;
pub mod convert;
pub mod cursor;
mod custom;
pub mod decompress;
pub mod efficiency;
pub mod error;
pub mod file;
pub mod float_pack;
pub mod graph;
pub mod histogram;
pub mod members;
pub mod merge;
pub mod objects;
pub(crate) mod parallel;
pub mod profile;
pub mod rntuple;
pub mod roofit;
pub mod source;
pub mod special;
mod streamed;
pub mod streamer_info;
pub mod strings;
pub mod tree;
pub mod tree_objects;
pub mod write;

pub use analysis::{
    Matrix, Named, NdHistogram, ObjString, ObjectList, ObjectMap, Parameter, ParameterValue, SparseBin, SparseHistogram,
    Vector,
};
pub use bulk::{NestedValues, Values};
pub use chain::{RNTupleChain, TreeChain};
pub use convert::{
    chain_to_rntuple, chain_to_rntuple_file, infer_rntuple_schema, tree_to_rntuple, tree_to_rntuple_file,
    ConvertOptions, ConvertReport, JaggedContainer, UnsupportedBranchPolicy,
};
pub use efficiency::{Efficiency, EfficiencyInterval, EfficiencyStatistic};
pub use error::{Error, Result};
pub use file::RootFile;
pub use graph::{Graph, Graph2D};
pub use histogram::{AnyHistogram, Axis, AxisAttributes, BinErrorOption, Histogram1D, Histogram2D, Histogram3D};
pub use members::{Name, Object, StreamedObject, StreamerTable, Value};
pub use merge::{merge_files, merge_sources, MergeOptions, MergeReport, MetadataConflictPolicy};
pub use objects::{classify, ObjectKind};
pub use profile::{Profile, Profile2D, Profile3D, ProfileBins, ProfileErrorMode};
pub use rntuple::{FieldData, RNTuple};
pub use roofit::{
    Category, CategoryDiff, DataColumn, DataHist, DataHistAxis, DataSetData, Dataset, DatasetDiff, FitResult,
    FormulaVar, HistPdf, HypoTestInverterPoint, HypoTestInverterResult, HypoTestResult, ModelConfig, NamedSet, Node,
    NodeDiff, SamplingDistribution, SnapshotDiff, Variable, VariableDiff, Workspace, WorkspaceDiff,
};
pub use source::{ByteSource, LocalFile, ReadRange, ReadStats};
pub use streamer_info::{StreamerElement, StreamerInfo};
pub use tree::{Branch, Tree};

/// The README's examples, compiled and run as tests.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
pub struct ReadmeDoctests;
