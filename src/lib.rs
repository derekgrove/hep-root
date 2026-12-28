//! Detector-independent pure-Rust library (`#![forbid(unsafe_code)]`, zero C/C++ build dependencies) for
//! reading, writing, updating, merging, and converting CERN ROOT files without a ROOT installation.
//!
//! ## Reading
//!
//! - **Files and trees** ([`mod@file`], [`mod@tree`], [`mod@bulk`], [`mod@columns`], [`mod@strings`],
//!   [`mod@tree_objects`]): 32-bit and 64-bit `TFile` headers, directories, and keys over local files or any
//!   byte-range [`ByteSource`] (with counted I/O via [`ReadStats`]); `TTree`/`TNtuple`/`TNtupleD` metadata
//!   from ROOT 5.22 to 6.38; `None`, `zlib`, `LZ4`, `zstd`, and `LZMA` decompression with optional parallel
//!   multi-threaded basket/page decompression; flat scalars, fixed and counted jagged arrays, `Float16_t` and
//!   `Double32_t`, split collection members, unsplit `std::vector<T>` and nested numeric vectors, scalar and
//!   vector strings (`std::string`, `TString`, `TLeafC`), and unsplit object branches. Multi-file datasets
//!   are read through [`TreeChain`] and [`RNTupleChain`] ([`mod@chain`]).
//! - **Format 1.0 `ROOT::RNTuple`** ([`mod@rntuple`]): full-spec Format 1.0 reading with XXH3-64 checksum
//!   verification, multi-key chunked blobs, schema extensions, projected fields, multiple column
//!   representations, truncated/quantized real encodings, and `Structure::Streamer` fields.
//! - **Histograms, efficiencies, graphs, and analysis objects** ([`mod@histogram`], [`mod@profile`],
//!   [`mod@efficiency`], [`mod@graph`], [`mod@analysis`], [`mod@members`]): `TH1`–`TH3` (including Geant4
//!   `tools::wroot`), `TProfile`–`TProfile3D`, 1D–3D `TEfficiency` with ROOT-compatible intervals across all
//!   9 statistic options, `TGraph*`, `TGraph2D*`, `TParameter<T>`, `TObjString`, `TNamed`, `TVectorT`,
//!   `TMatrixT`/`TMatrixTSym`, `TList`/`THashList`/`TObjArray`/`TMap`, `THn*`/`THnSparse*`, and arbitrary
//!   `TStreamerInfo`-described objects via [`StreamerTable`].
//! - **RooFit, CMS Combine, and RooStats** ([`mod@roofit`]): `RooFitResult`, `RooArgSet`/`RooArgList`,
//!   `RooDataHist`, `RooDataSet` (`RooVectorDataStore` and inline/external `RooTreeDataStore`), `RooHistPdf`,
//!   `RooFormulaVar`, `ModelConfig`, `HypoTestResult`, `HypoTestInverterResult`, `RooWorkspace`, and
//!   [`Workspace::diff`], reusing the file's cached [`StreamerTable`].
//!
//! ## Writing, updating, merging, and converting
//!
//! - **File writing and `UPDATE` mode** ([`mod@write`], [`mod@rntuple`]): in-memory [`write::Directory`]
//!   builder, streaming `Write + Seek` [`write::FileWriter`] with automatic 64-bit upgrade past 2 GiB,
//!   append-only in-place [`write::FileUpdater`], and Format 1.0 [`rntuple::RNTupleFileWriter`], with
//!   `None`, `Zlib`, `Lz4`, and `Zstd` compression.
//! - **Merging and conversion** ([`mod@merge`], [`mod@convert`]): `hadd`-style [`merge_files`] /
//!   [`merge_sources`] with raw compressed-basket copying for matching `TTree`s and configurable policies for
//!   metadata conflicts ([`MetadataConflictPolicy`]) and non-mergeable classes ([`UnsupportedObjectPolicy`]),
//!   plus streaming `TTree`/`TreeChain` to Format 1.0 `ROOT::RNTuple` conversion ([`tree_to_rntuple`],
//!   [`chain_to_rntuple`]).
//!
//! No experiment-specific formats or kinematics are included; the default build has zero network
//! or TLS dependencies (optional WLCG/EOS `root://`, `davs://`, and `https://` remote I/O with
//! automatic local VOMS proxy discovery is available behind `features = ["remote"]`).
#![forbid(unsafe_code)]

pub mod analysis;
pub mod bulk;
pub mod chain;
#[cfg(feature = "cli")]
pub mod cli;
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
mod lru;
pub mod members;
pub mod merge;
pub mod objects;
pub(crate) mod parallel;
pub mod profile;
#[cfg(feature = "remote")]
pub mod remote;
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
    Matrix, Named, NdHistogram, ObjString, ObjectList, ObjectMap, Parameter, ParameterValue,
    SparseBin, SparseHistogram, Vector,
};
pub use bulk::{BranchBatches, NestedValues, Values};
pub use chain::{LazyTreeChain, RNTupleChain, TreeChain};
pub use convert::{
    chain_to_rntuple, chain_to_rntuple_file, infer_rntuple_schema, tree_to_rntuple,
    tree_to_rntuple_file, ConvertOptions, ConvertReport, JaggedContainer, UnsupportedBranchPolicy,
};
#[cfg(feature = "remote")]
pub use convert::{chain_to_rntuple_file_with_remote, tree_to_rntuple_file_with_remote};
pub use efficiency::{Efficiency, EfficiencyInterval, EfficiencyStatistic};
pub use error::{Error, Result};
pub use file::{DirHandle, RootFile};
pub use graph::{Graph, Graph2D};
pub use histogram::{
    AnyHistogram, Axis, AxisAttributes, BinErrorOption, Histogram1D, Histogram2D, Histogram3D,
};
pub use members::{Name, Object, StreamedObject, StreamerTable, Value};
#[cfg(feature = "remote")]
pub use merge::merge_files_with_remote;
pub use merge::{
    merge_files, merge_sources, MergeOptions, MergeReport, MetadataConflictPolicy,
    TargetCompression, UnsupportedObjectPolicy,
};
pub use objects::{classify, ObjectKind};
pub use profile::{Profile, Profile2D, Profile3D, ProfileBins, ProfileErrorMode};
#[cfg(feature = "remote")]
pub use remote::{
    AnySource, Credential, HeadInfo, RemoteClient, RemoteEvent, RemoteFailure, RemoteFile,
    RemoteObserver, RemoteOptions, RemoteScheme, ResolvedUrl, SecretString,
};
pub use rntuple::{FieldData, RNTuple, RNTupleBatches, RNTupleStorageReport};
pub use roofit::{
    Category, CategoryDiff, DataColumn, DataHist, DataHistAxis, DataSetData, Dataset, DatasetDiff,
    FitResult, FormulaVar, HistPdf, HypoTestInverterPoint, HypoTestInverterResult, HypoTestResult,
    ModelConfig, NamedSet, Node, NodeDiff, SamplingDistribution, SnapshotDiff, Variable,
    VariableDiff, Workspace, WorkspaceDiff,
};
pub use source::{ByteSource, LocalFile, ReadRange, ReadStats};
pub use streamer_info::{StreamerElement, StreamerInfo};
pub use tree::{Branch, Tree, UnreadBranch};

/// The README and guide examples, compiled and checked as doctests.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
pub struct ReadmeDoctests;

#[cfg(doctest)]
#[doc = include_str!("../docs/reading.md")]
pub struct ReadingDocTests;

#[cfg(doctest)]
#[doc = include_str!("../docs/rntuple.md")]
pub struct RNTupleDocTests;

#[cfg(doctest)]
#[doc = include_str!("../docs/roofit.md")]
pub struct RooFitDocTests;

#[cfg(doctest)]
#[doc = include_str!("../docs/writing-and-merging.md")]
pub struct WritingAndMergingDocTests;
