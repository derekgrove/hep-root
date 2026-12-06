//! Detector-independent pure-Rust ROOT reader and writer (`#![forbid(unsafe_code)]`).
//!
//! Read: `TFile` headers and keys (32-bit and 64-bit), directory trees, `TTree`/`TBranch`/`TBranchElement`
//! metadata (ROOT 5.22–6.38), compressed `TBasket`s (zlib, LZ4, zstd, LZMA), flat, fixed-array, counted-jagged,
//! `Float16_t`/`Double32_t`, split-member, unsplit `std::vector<T>`, nested numeric vectors, full strings
//! (`std::string`, `TString`, `TLeafC`, `std::vector<std::string>`, `std::vector<TString>`), and unsplit object /
//! `std::vector<Object>` branches; histograms (`TH1`/`TH2`/`TH3` of every kind), profiles (`TProfile`/`2D`/`3D`),
//! efficiencies (`TEfficiency`), graphs (`TGraph*`, `TGraph2D*`), analysis objects (`TParameter<T>`, `TObjString`,
//! `TNamed`, `TVectorT`, `TMatrixT`, `TMatrixTSym`, `TList`/`THashList`/`TObjArray`/`TMap`, `THnSparse*`, `THn*`),
//! arbitrary `TStreamerInfo`-described objects ([`mod@members`]), Format 1.0 RNTuples including chunked blobs and
//! streamer fields ([`mod@rntuple`]), RooFit fit results, variable sets, and workspaces ([`mod@roofit`]), and
//! multi-file datasets ([`TreeChain`], [`RNTupleChain`]). Positioned local or remote reads are counted.
//!
//! Write ([`mod@write`], [`mod@rntuple`]): streaming `Write + Seek` and in-memory 32-/64-bit `TFile`s (>2 GiB),
//! safe in-place `UPDATE` mode ([`write::FileUpdater`]), directories, histograms (`TH1`–`TH3` with axis titles and
//! bin labels), profiles, graphs, `TEfficiency`, `TParameter<T>`, `TObjString`, multi-basket `TTree`s (scalars,
//! fixed arrays, counted jagged arrays, unsplit `std::vector<T>`, `std::string`, `TString`,
//! `std::vector<std::string>`), and Format 1.0 `ROOT::RNTuple`s, with pure-Rust `None`, `Zlib`, `Lz4`, and `Zstd`
//! compression. No experiment formats or EDM classes are assumed.
#![forbid(unsafe_code)]

pub mod analysis;
pub mod bulk;
pub mod chain;
pub mod columns;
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
pub mod objects;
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
pub use efficiency::{Efficiency, EfficiencyInterval, EfficiencyStatistic};
pub use error::{Error, Result};
pub use file::RootFile;
pub use graph::{Graph, Graph2D};
pub use histogram::{AnyHistogram, Axis, AxisAttributes, BinErrorOption, Histogram1D, Histogram2D, Histogram3D};
pub use members::{Name, Object, StreamedObject, StreamerTable, Value};
pub use objects::{classify, ObjectKind};
pub use profile::{Profile, Profile2D, Profile3D, ProfileBins, ProfileErrorMode};
pub use rntuple::{FieldData, RNTuple};
pub use roofit::{Category, Dataset, FitResult, NamedSet, Node, Variable, Workspace};
pub use source::{ByteSource, LocalFile, ReadRange, ReadStats};
pub use streamer_info::{StreamerElement, StreamerInfo};
pub use tree::{Branch, Tree};

/// The README's examples, compiled and run as tests.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
pub struct ReadmeDoctests;
