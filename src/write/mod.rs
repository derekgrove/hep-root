//! Writing and updating ROOT files without ROOT: nested directories, histograms of one, two and three dimensions
//! and every content kind (`TH1C` ... `TH3D`, with axis titles and bin labels), profiles (`TProfile`, `TProfile2D`,
//! `TProfile3D`), graphs (`TGraph`, `TGraphErrors`, `TGraphAsymmErrors`), efficiencies (`TEfficiency`), metadata
//! parameters (`TParameter<T>`), `TObjString`s, `TNamed`s, and rich multi-basket `TTree`s (scalars, fixed arrays,
//! counted jagged arrays, unsplit numeric `std::vector<T>`, `std::string`, `TString`, `std::vector<std::string>`),
//! with `None`, `Zlib`, `Lz4`, and `Zstd` compression, automatic 64-bit large-file layout (>2 GiB), streaming
//! `Write + Seek` writing ([`FileWriter`], [`TreeWriter`]), and safe `UPDATE` mode ([`FileUpdater`]).
//!
//! Files can be built in memory as a top [`Directory`] and written via [`Directory::write_file`] or
//! [`Directory::to_bytes`], streamed directly to disk or any `Write + Seek` sink with [`FileWriter`] and
//! [`TreeWriter`], or safely updated in place with [`FileUpdater`]. Everything added is validated before being
//! written, so an inconsistent object returns [`WriteError::Invalid`].
//!
//! ```no_run
//! use hep_root::write::{Axis, Column, Directory, Graph, Histogram, HistogramClass, Options, Tree};
//!
//! let mut file = Directory::new();
//! let bin1 = file.add_directory("bin1", Directory::new())?;
//! bin1.add_histogram(
//!     Histogram::new(HistogramClass::TH1F, "ttbar", "ttbar", Axis::Fixed { bins: 2, min: 0.0, max: 2.0 })
//!         .with_values(&[10.0, 4.5])
//!         .with_variances(&[1.0, 0.5]),
//! )?;
//! let mut yields = Histogram::new_2d(
//!     HistogramClass::TH2D,
//!     "yields",
//!     "yields",
//!     Axis::Fixed { bins: 2, min: 0.0, max: 2.0 },
//!     Axis::Variable(vec![0.0, 1.0, 3.0]),
//! )
//! .with_values(&[1.0, 2.0, 3.0, 4.0]);
//! (yields.x_title, yields.y_title) = ("channel".into(), "region".into());
//! yields.labels[0] = vec![(1, "ee".into()), (2, "mumu".into())];
//! file.add_histogram(yields)?;
//! file.add_graph(Graph::with_errors("scan", "scan", vec![1.0, 2.0], vec![0.5, 0.25], vec![0.0; 2], vec![0.1, 0.1]))?;
//! file.add_tree(Tree::new("limit", vec![("limit".into(), Column::F64(vec![1.5, 2.5]))]))?;
//! file.write_file("shapes.root", &Options::default())?;
//! # Ok::<(), hep_root::write::WriteError>(())
//! ```

mod buf;
pub(crate) mod compress;
mod graph;
mod histogram;
mod objects;
mod profile;
mod streaming;
mod tree;
mod update;

use std::collections::HashSet;
use std::io::{BufWriter, Cursor, Seek, Write};
use std::path::Path;

use buf::string_len;
pub use compress::Compression;
pub use graph::{Graph, GraphClass};
pub use histogram::{Axis, Histogram, HistogramClass};
pub use objects::{Efficiency, Named, ObjString, Parameter, ParameterValue};
pub use profile::Profile;
pub use streaming::{FileWriter, RNTupleStream, TreeWriter};
pub use tree::{BranchKind, BranchSpec, Column, Tree};
pub use update::FileUpdater;

/// Where the 32-bit file layout ends: ROOT's `kStartBigFile` (`2_000_000_000`), where ROOT and [`FileWriter`]
/// switch to 64-bit positions.
pub const MAX_FILE_SIZE: u64 = 2_000_000_000;

/// Default target uncompressed basket size in bytes for automatic multi-basket flushing (`32_000`).
pub const DEFAULT_BASKET_SIZE: usize = 32_000;

/// The largest single object or basket record: ROOT's byte counts are 30 bits wide (`kMaxMapCount`).
pub const MAX_OBJECT_SIZE: usize = 0x3FFF_FFFE;

/// The ROOT version written in the header: 6.38/04, whose records these are byte for byte (see
/// `tests/vectors/write_reference.root`). Readers use it to tell small files from large ones (from 1000000 on).
pub(crate) const FILE_VERSION: i32 = 63804;
pub(crate) const BEGIN: usize = 100;
/// `TDirectory` record size (always 60 bytes in both v5 and v1005).
pub(crate) const DIR_RECORD: usize = 2 + 4 * 7 + 2 + 16 + 12;
/// The uncompressed `StreamerInfo` object (a `TList` of `TStreamerInfo`) of `tests/vectors/write_reference.root`.
pub(crate) const STREAMER_INFO: &[u8] = include_bytes!("streamer_info.bin");

/// Why a file could not be written or updated.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum WriteError {
    /// Something added does not describe a valid object (the message says what), or the options/existing file are invalid.
    #[error("cannot write: {0}")]
    Invalid(String),
    /// The file would be larger than an explicit 32-bit size limit.
    #[error("the file would reach at least {bytes} bytes; this writer uses 32-bit positions and stops at {limit}")]
    TooLarge { bytes: u64, limit: u64 },
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}

/// File-level writer options: UUID, timestamp, compression codec, basket size, and 64-bit file threshold.
///
/// With both `uuid` and `time` given the output is a function of the content alone, byte for byte.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct Options {
    /// The file's UUID (header and directory records); `None` for a random one.
    pub uuid: Option<[u8; 16]>,
    /// The time written in every key and directory (`TDatime`), in seconds since 1970 UTC and written as UTC
    /// (ROOT writes local time); `None` for now. `TDatime` holds 1995 to 2058.
    pub time: Option<u64>,
    /// Compression codec (`None`, `Zlib(1..=9)`, `Lz4(1..=9)`, `Zstd(1..=22)`).
    pub compression: Compression,
    /// Target uncompressed basket byte size for automatic multi-basket flushing (default `32_000`; `0` means `32_000`).
    pub basket_size: usize,
    /// Byte offset at which the writer upgrades the file layout to 64-bit `TFile`/`TKey`/`TDirectory`/`TFree`
    /// records (default `2_000_000_000`, ROOT's `kStartBigFile`).
    pub large_file_threshold: u64,
}

impl Default for Options {
    fn default() -> Self {
        Options {
            uuid: None,
            time: None,
            compression: Compression::None,
            basket_size: DEFAULT_BASKET_SIZE,
            large_file_threshold: MAX_FILE_SIZE,
        }
    }
}

#[derive(Debug, Clone)]
enum Item {
    Directory(String, Directory),
    Histogram(Histogram),
    Graph(Graph),
    Profile(Profile),
    Efficiency(Box<Efficiency>),
    Parameter(Parameter),
    ObjString(String, ObjString),
    Named(Named),
    Tree(Tree),
}

/// A directory of a file to write (`TDirectoryFile`), or the file's top directory: histograms, profiles, graphs,
/// efficiencies, parameters, `TObjString`s, trees and subdirectories, written in the order added, under names
/// unique in the directory.
#[derive(Debug, Clone, Default)]
pub struct Directory {
    items: Vec<Item>,
    names: HashSet<String>,
}

impl Directory {
    pub fn new() -> Self {
        Self::default()
    }

    /// The number of items directly in this directory.
    pub fn len(&self) -> usize {
        self.items.len()
    }

    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }

    fn claim(&mut self, name: &str, what: &str) -> Result<(), WriteError> {
        if !self.names.insert(name.to_string()) {
            return Err(WriteError::Invalid(format!("{what} {name:?}: the directory already holds an item of that name")));
        }
        Ok(())
    }

    /// Add a histogram, after checking it: a name not empty, without `/` and new to this directory; an axis of at
    /// least one bin, finite and with increasing edges; `bins + 2` contents and none or `bins + 2` sums of squared
    /// weights; for a `TH1F`, no finite content beyond the `f32` range; a record of at most [`MAX_OBJECT_SIZE`].
    pub fn add_histogram(&mut self, histogram: Histogram) -> Result<(), WriteError> {
        histogram.check()?;
        self.claim(&histogram.name, "histogram")?;
        self.items.push(Item::Histogram(histogram));
        Ok(())
    }

    /// Add a graph, after checking it: a name not empty, without `/` and new to this directory; as many y values as
    /// x values, and as many of each error as the class has (none for a `TGraph`), equal low and high errors for a
    /// `TGraphErrors`; a record of at most [`MAX_OBJECT_SIZE`].
    pub fn add_graph(&mut self, graph: Graph) -> Result<(), WriteError> {
        graph.check()?;
        self.claim(&graph.name, "graph")?;
        self.items.push(Item::Graph(graph));
        Ok(())
    }

    /// Add a profile, after checking it as a histogram (see `add_histogram`), with a base of class `TH1D`, `TH2D`,
    /// or `TH3D`, one sum of weight times y/z/t squared (the base's `sumw2`) and one bin entry per cell, and none or
    /// one sum of squared weights per cell.
    pub fn add_profile(&mut self, profile: Profile) -> Result<(), WriteError> {
        profile.check()?;
        self.claim(&profile.histogram.name, "profile")?;
        self.items.push(Item::Profile(profile));
        Ok(())
    }

    /// Add a `TEfficiency` after validating its passed/total histograms, binning, confidence level, and priors.
    pub fn add_efficiency(&mut self, efficiency: Efficiency) -> Result<(), WriteError> {
        efficiency.check()?;
        self.claim(&efficiency.name, "efficiency")?;
        self.items.push(Item::Efficiency(Box::new(efficiency)));
        Ok(())
    }

    /// Add a `TParameter<T>` after validating its name.
    pub fn add_parameter(&mut self, parameter: Parameter) -> Result<(), WriteError> {
        parameter.check()?;
        self.claim(&parameter.name, "parameter")?;
        self.items.push(Item::Parameter(parameter));
        Ok(())
    }

    /// Add a `TObjString` under key `name`.
    pub fn add_obj_string(&mut self, name: &str, obj: ObjString) -> Result<(), WriteError> {
        obj.check(name)?;
        self.claim(name, "ObjString")?;
        self.items.push(Item::ObjString(name.to_string(), obj));
        Ok(())
    }

    /// Add a `TNamed` after validating its name and title.
    pub fn add_named(&mut self, named: Named) -> Result<(), WriteError> {
        named.check()?;
        self.claim(&named.name, "Named")?;
        self.items.push(Item::Named(named));
        Ok(())
    }

    /// Add a tree, after checking it: a name not empty, without `/` and new to this directory; at least one column;
    /// unique column names; all columns of the same length.
    pub fn add_tree(&mut self, tree: Tree) -> Result<(), WriteError> {
        tree.check()?;
        self.claim(&tree.name, "tree")?;
        self.items.push(Item::Tree(tree));
        Ok(())
    }

    /// Add `directory` as the subdirectory `name` (not empty, without `/`, new to this directory; its title is its
    /// name, as ROOT's `mkdir` gives it) and return it, to add to it further.
    pub fn add_directory(&mut self, name: &str, directory: Directory) -> Result<&mut Directory, WriteError> {
        check_name(name, "directory")?;
        check_key("TDirectory", name, name)?;
        self.claim(name, "directory")?;
        self.items.push(Item::Directory(name.to_string(), directory));
        match self.items.last_mut() {
            Some(Item::Directory(_, d)) => Ok(d),
            _ => unreachable!("just pushed"),
        }
    }

    /// The file whose top directory this is, as bytes; `file_name` is the name ROOT records for it (the `TFile`
    /// key's name). Automatically upgrades to 64-bit positions past [`Options::large_file_threshold`].
    pub fn to_bytes(&self, file_name: &str, options: &Options) -> Result<Vec<u8>, WriteError> {
        self.write_into(Cursor::new(Vec::new()), file_name, options, None).map(Cursor::into_inner)
    }

    /// `to_bytes`, refusing a file of more than `limit` bytes.
    #[cfg(test)]
    fn bytes_within(&self, file_name: &str, options: &Options, limit: u64) -> Result<Vec<u8>, WriteError> {
        self.write_into(Cursor::new(Vec::new()), file_name, options, Some(limit)).map(Cursor::into_inner)
    }

    fn write_into<W: Write + Seek>(
        &self,
        writer: W,
        file_name: &str,
        options: &Options,
        hard_limit: Option<u64>,
    ) -> Result<W, WriteError> {
        let single_basket_flat = options.basket_size == 0 || options.basket_size == DEFAULT_BASKET_SIZE;
        let mut fw = FileWriter::new_with_config(writer, file_name, options, hard_limit, single_basket_flat)?;
        write_directory_items(&mut fw, "", self)?;
        fw.finish()
    }

    /// Write the file whose top directory this is to `path` (created or replaced), streaming directly via
    /// [`FileWriter`]; its recorded name is the last component of `path`.
    pub fn write_file(&self, path: impl AsRef<Path>, options: &Options) -> Result<(), WriteError> {
        let path = path.as_ref();
        let name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        let f = std::fs::File::create(path).map_err(|e| std::io::Error::new(e.kind(), format!("{}: {e}", path.display())))?;
        let mut writer = self
            .write_into(BufWriter::new(f), &name, options, None)
            .map_err(|e| match e {
                WriteError::Io(io) => WriteError::Io(std::io::Error::new(io.kind(), format!("{}: {io}", path.display()))),
                other => other,
            })?;
        writer.flush().map_err(|e| std::io::Error::new(e.kind(), format!("{}: {e}", path.display())))?;
        Ok(())
    }
}

fn write_directory_items<W: Write + Seek>(fw: &mut FileWriter<W>, path: &str, dir: &Directory) -> Result<(), WriteError> {
    for item in &dir.items {
        match item {
            Item::Directory(name, sub) => {
                let sub_path = if path.is_empty() { name.clone() } else { format!("{path}/{name}") };
                fw.mkdir(&sub_path)?;
                write_directory_items(fw, &sub_path, sub)?;
            }
            Item::Histogram(h) => fw.add_histogram(path, h)?,
            Item::Graph(g) => fw.add_graph(path, g)?,
            Item::Profile(p) => fw.add_profile(path, p)?,
            Item::Efficiency(e) => fw.add_efficiency(path, e)?,
            Item::Parameter(p) => fw.add_parameter(path, p)?,
            Item::ObjString(name, o) => fw.add_obj_string(path, name, o)?,
            Item::Named(n) => fw.add_named(path, n)?,
            Item::Tree(t) => fw.add_tree(path, t)?,
        }
    }
    Ok(())
}

/// A name that can be found again by path: not empty, without `/`.
pub(crate) fn check_name(name: &str, what: &str) -> Result<(), WriteError> {
    if name.is_empty() {
        return Err(WriteError::Invalid(format!("{what} with an empty name")));
    }
    if name.contains('/') {
        return Err(WriteError::Invalid(format!("{what} {name:?}: a name cannot contain '/', which separates directories in a path")));
    }
    Ok(())
}

/// A key's header (`fKeylen` is 16-bit) holds its class, name and title.
pub(crate) fn check_key(class: &str, name: &str, title: &str) -> Result<(), WriteError> {
    if key_len(class, name, title) > i16::MAX as usize {
        return Err(WriteError::Invalid(format!(
            "{class} {:?}: its name and title take {} bytes; a key holds at most {} for its class, name and title",
            if name.len() > 40 { format!("{}...", name.chars().take(40).collect::<String>()) } else { name.to_string() },
            name.len() + title.len(),
            i16::MAX as usize - 26
        )));
    }
    Ok(())
}

/// The length of a small (32-bit) key header: 26 bytes of fields and the three strings.
fn key_len(class: &str, name: &str, title: &str) -> usize {
    26 + string_len(class) + string_len(name) + string_len(title)
}

/// `TDatime` of a time in seconds since 1970 (UTC): year - 1995, month, day, hour, minute, second in 6, 4, 5, 5, 6
/// and 6 bits.
pub(crate) fn datime(secs: u64) -> Result<u32, WriteError> {
    let secs = secs as i64;
    let (days, rem) = (secs.div_euclid(86400), secs.rem_euclid(86400));
    // days to a civil date (Howard Hinnant's algorithm)
    let z = days + 719468;
    let era = z.div_euclid(146097);
    let doe = z - era * 146097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + if month <= 2 { 1 } else { 0 };
    if !(1995..=2058).contains(&year) {
        return Err(WriteError::Invalid(format!("time {secs} falls in {year}; a TDatime holds the years 1995 to 2058")));
    }
    Ok((((year - 1995) << 26) | (month << 22) | (day << 17) | ((rem / 3600) << 12) | ((rem % 3600 / 60) << 6) | (rem % 60)) as u32)
}

/// A random version-4 UUID, from the standard library's randomly keyed hasher.
pub(crate) fn random_uuid() -> [u8; 16] {
    use std::hash::{BuildHasher, Hasher};
    let mut uuid = [0u8; 16];
    let nanos = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_nanos());
    for (i, half) in uuid.chunks_mut(8).enumerate() {
        let mut h = std::collections::hash_map::RandomState::new().build_hasher();
        h.write_u128(nanos);
        h.write_usize(i);
        half.copy_from_slice(&h.finish().to_be_bytes());
    }
    uuid[6] = (uuid[6] & 0x0f) | 0x40;
    uuid[8] = (uuid[8] & 0x3f) | 0x80;
    uuid
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn datime_packs_utc_fields() {
        // 2026-11-26 13:42:05 UTC
        let dt = datime(1_795_700_525).unwrap();
        assert_eq!((dt >> 26) + 1995, 2026);
        assert_eq!(((dt >> 22) & 0xf, (dt >> 17) & 0x1f, (dt >> 12) & 0x1f, (dt >> 6) & 0x3f, dt & 0x3f), (11, 26, 13, 42, 5));
        assert!(datime(0).unwrap_err().to_string().contains("1970"));
    }

    #[test]
    fn a_file_past_the_limit_is_refused() {
        let mut top = Directory::new();
        top.add_tree(Tree::new("t", vec![("x".into(), Column::F64(vec![0.0; 2000]))])).unwrap();
        let options = Options { time: Some(1_795_700_525), ..Options::default() };
        let size = top.to_bytes("f.root", &options).unwrap().len() as u64;
        assert_eq!(top.bytes_within("f.root", &options, size).unwrap().len() as u64, size);
        match top.bytes_within("f.root", &options, size - 1) {
            Err(WriteError::TooLarge { bytes, limit }) => assert_eq!((bytes, limit), (size, size - 1)),
            other => panic!("{other:?}"),
        }
        // the basket alone is refused before its values are copied
        match top.bytes_within("f.root", &options, 10_000) {
            Err(WriteError::TooLarge { bytes, .. }) => assert!(bytes < 17_000, "{bytes}"),
            other => panic!("{other:?}"),
        }
        let mut h = Directory::new();
        h.add_histogram(Histogram::new(HistogramClass::TH1D, "h", "", Axis::Fixed { bins: 10_000, min: 0.0, max: 1.0 })).unwrap();
        assert!(matches!(h.bytes_within("f.root", &options, 50_000), Err(WriteError::TooLarge { .. })));
        assert!(WriteError::TooLarge { bytes: 3, limit: 2 }.to_string().contains("32-bit positions"));
    }

    #[test]
    fn random_uuids_differ() {
        assert_ne!(random_uuid(), random_uuid());
    }
}
