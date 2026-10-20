//! Detector-independent pure-Rust ROOT reader.
//!
//! TFile headers and keys, directory trees, TTree/TBranch metadata, compressed TBaskets,
//! flat and jagged numeric columns, split members, unsplit numeric `std::vector` values and scalar strings;
//! one-dimensional histograms (TH1F, TH1D) anywhere in the directory tree.
//! Positioned local or remote reads are counted. No experiment formats or EDM classes are assumed.
#![forbid(unsafe_code)]

pub mod bulk;
pub mod columns;
pub mod cursor;
pub mod decompress;
pub mod error;
pub mod file;
pub mod histogram;
pub mod source;
pub mod strings;
pub mod tree;

pub use error::{Error, Result};
pub use file::RootFile;
pub use histogram::Histogram1D;
pub use source::{ByteSource, LocalFile, ReadRange, ReadStats};
pub use bulk::Values;
pub use tree::{Branch, Tree};

/// The README's examples, compiled and run as tests.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
pub struct ReadmeDoctests;
