//! Detector-independent pure-Rust ROOT reader and writer.
//!
//! Read: TFile headers and keys, directory trees, TTree/TBranch metadata, compressed TBaskets,
//! flat and jagged numeric columns, split members, unsplit numeric `std::vector` values and scalar strings;
//! histograms (TH1, TH2, TH3 of every kind), profiles, efficiencies and graphs anywhere in the directory tree;
//! RNTuples of format 1 ([`mod@rntuple`]: the schema, and any field over a range of entries);
//! RooFit fit results, sets of variables and workspace contents ([`mod@roofit`]), read from the file's streamer infos.
//! Positioned local or remote reads are counted. Written ([`mod@write`]): directories, histograms (TH1, TH2, TH3 of
//! every kind, with axis titles and bin labels), profiles, graphs and flat trees of numbers, as ROOT 6 writes them.
//! No experiment formats or EDM classes are assumed.
#![forbid(unsafe_code)]

pub mod bulk;
pub mod columns;
pub mod cursor;
mod custom;
pub mod decompress;
pub mod efficiency;
pub mod error;
pub mod file;
pub mod graph;
pub mod histogram;
mod members;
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
pub mod write;

pub use bulk::Values;
pub use efficiency::{Efficiency, EfficiencyInterval, EfficiencyStatistic};
pub use error::{Error, Result};
pub use file::RootFile;
pub use graph::Graph;
pub use histogram::{AnyHistogram, Axis, AxisAttributes, BinErrorOption, Histogram1D, Histogram2D, Histogram3D};
pub use objects::{classify, ObjectKind};
pub use roofit::{Category, Dataset, FitResult, NamedSet, Node, Variable, Workspace};
pub use profile::{Profile, Profile2D, ProfileBins, ProfileErrorMode};
pub use rntuple::{FieldData, RNTuple};
pub use source::{ByteSource, LocalFile, ReadRange, ReadStats};
pub use streamer_info::{StreamerElement, StreamerInfo};
pub use tree::{Branch, Tree};

/// The README's examples, compiled and run as tests.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
pub struct ReadmeDoctests;
