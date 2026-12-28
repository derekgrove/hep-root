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

pub(crate) mod buf;
pub(crate) mod compress;
mod graph;
mod histogram;
pub(crate) mod objects;
mod profile;
pub(crate) mod record;
pub(crate) mod streamers;
pub(crate) mod streaming;
pub(crate) mod tree;
mod update;

use std::collections::HashSet;
use std::io::{BufWriter, Cursor, Seek, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

pub use compress::Compression;
pub use graph::{Graph, GraphClass};
pub use histogram::{Axis, Histogram, HistogramClass};
use objects::Keyed;
pub use objects::{Efficiency, Named, ObjString, Parameter, ParameterValue};
pub use profile::Profile;
use record::StoredObject;
pub use streaming::{FileWriter, RNTupleStream, TreeWriter};
pub use tree::{BranchKind, BranchSpec, Column, Tree};
pub use update::{CycleSpec, FileUpdater};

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

/// File-level writer options: UUID, timestamp, compression codec, basket size, 64-bit file threshold,
/// compression parallelism, and `TTree` cluster flushing.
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
    /// Worker threads used for parallel `TTree` basket compression (`0` = automatic via
    /// `available_parallelism()`, capped at 8; `1` = single-threaded inline compression).
    pub compression_threads: usize,
    /// `TTree` cluster flush interval in entries (`0` = legacy per-branch basket flush with ROOT's default
    /// `fAutoFlush = -30_000_000`; positive `N` = flush all branches synchronously every `N` entries and record
    /// `fAutoFlush = N` in the written `TTree` header). Negative values are rejected with [`WriteError::Invalid`].
    pub auto_flush: i64,
}

impl Default for Options {
    fn default() -> Self {
        Options {
            uuid: None,
            time: None,
            compression: Compression::None,
            basket_size: DEFAULT_BASKET_SIZE,
            large_file_threshold: MAX_FILE_SIZE,
            compression_threads: 0,
            auto_flush: 0,
        }
    }
}

impl Options {
    /// Set the worker thread count for parallel `TTree` basket compression (`0` = auto, `1` = single-threaded).
    pub fn with_compression_threads(mut self, threads: usize) -> Self {
        self.compression_threads = threads;
        self
    }

    /// Set the `TTree` cluster flush interval in entries (`0` = legacy per-branch flush, positive `N` = aligned
    /// clusters of `N` entries with `fAutoFlush = N`).
    pub fn with_auto_flush(mut self, auto_flush: i64) -> Self {
        self.auto_flush = auto_flush;
        self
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

    /// Validate `object` and reserve its key name in this directory.
    fn admit(&mut self, object: &dyn StoredObject) -> Result<(), WriteError> {
        object.check()?;
        self.claim(object.label().name, object.what())
    }

    fn claim(&mut self, name: &str, what: &str) -> Result<(), WriteError> {
        require(self.names.insert(name.to_string()), || {
            already_held(what, name)
        })
    }

    /// Add a histogram, after checking it: a name not empty, without `/` and new to this directory; an axis of at
    /// least one bin, finite and with increasing edges; `bins + 2` contents and none or `bins + 2` sums of squared
    /// weights; for a `TH1F`, no finite content beyond the `f32` range; a record of at most [`MAX_OBJECT_SIZE`].
    pub fn add_histogram(&mut self, histogram: Histogram) -> Result<(), WriteError> {
        self.admit(&histogram)?;
        self.items.push(Item::Histogram(histogram));
        Ok(())
    }

    /// Add a graph, after checking it: a name not empty, without `/` and new to this directory; as many y values as
    /// x values, and as many of each error as the class has (none for a `TGraph`), equal low and high errors for a
    /// `TGraphErrors`; a record of at most [`MAX_OBJECT_SIZE`].
    pub fn add_graph(&mut self, graph: Graph) -> Result<(), WriteError> {
        self.admit(&graph)?;
        self.items.push(Item::Graph(graph));
        Ok(())
    }

    /// Add a profile, after checking it as a histogram (see `add_histogram`), with a base of class `TH1D`, `TH2D`,
    /// or `TH3D`, one sum of weight times y/z/t squared (the base's `sumw2`) and one bin entry per cell, and none or
    /// one sum of squared weights per cell.
    pub fn add_profile(&mut self, profile: Profile) -> Result<(), WriteError> {
        self.admit(&profile)?;
        self.items.push(Item::Profile(profile));
        Ok(())
    }

    /// Add a `TEfficiency` after validating its passed/total histograms, binning, confidence level, and priors.
    pub fn add_efficiency(&mut self, efficiency: Efficiency) -> Result<(), WriteError> {
        self.admit(&efficiency)?;
        self.items.push(Item::Efficiency(Box::new(efficiency)));
        Ok(())
    }

    /// Add a `TParameter<T>` after validating its name.
    pub fn add_parameter(&mut self, parameter: Parameter) -> Result<(), WriteError> {
        self.admit(&parameter)?;
        self.items.push(Item::Parameter(parameter));
        Ok(())
    }

    /// Add a `TObjString` under key `name`.
    pub fn add_obj_string(&mut self, name: &str, obj: ObjString) -> Result<(), WriteError> {
        self.admit(&Keyed { name, object: &obj })?;
        self.items.push(Item::ObjString(name.to_string(), obj));
        Ok(())
    }

    /// Add a `TNamed` after validating its name and title.
    pub fn add_named(&mut self, named: Named) -> Result<(), WriteError> {
        self.admit(&named.keyed())?;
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
    pub fn add_directory(
        &mut self,
        name: &str,
        directory: Directory,
    ) -> Result<&mut Directory, WriteError> {
        check_name(name, "directory")?;
        check_key("TDirectory", name, name)?;
        self.claim(name, "directory")?;
        self.items
            .push(Item::Directory(name.to_string(), directory));
        match self.items.last_mut() {
            Some(Item::Directory(_, d)) => Ok(d),
            _ => unreachable!("just pushed"),
        }
    }

    /// The file whose top directory this is, as bytes; `file_name` is the name ROOT records for it (the `TFile`
    /// key's name). Automatically upgrades to 64-bit positions past [`Options::large_file_threshold`].
    pub fn to_bytes(&self, file_name: &str, options: &Options) -> Result<Vec<u8>, WriteError> {
        self.write_into(Cursor::new(Vec::new()), file_name, options, None)
            .map(Cursor::into_inner)
    }

    /// `to_bytes`, refusing a file of more than `limit` bytes.
    #[cfg(test)]
    fn bytes_within(
        &self,
        file_name: &str,
        options: &Options,
        limit: u64,
    ) -> Result<Vec<u8>, WriteError> {
        self.write_into(Cursor::new(Vec::new()), file_name, options, Some(limit))
            .map(Cursor::into_inner)
    }

    fn write_into<W: Write + Seek>(
        &self,
        writer: W,
        file_name: &str,
        options: &Options,
        hard_limit: Option<u64>,
    ) -> Result<W, WriteError> {
        let mut fw = FileWriter::new_with_config(writer, file_name, options, hard_limit, true)?;
        write_directory_items(&mut fw, "", self)?;
        fw.finish()
    }

    /// Write the file whose top directory this is to `path` (created or atomically replaced via a sibling temporary
    /// file, synced and renamed into place), streaming directly via [`FileWriter`]; its recorded name is the last
    /// component of `path`.
    pub fn write_file(&self, path: impl AsRef<Path>, options: &Options) -> Result<(), WriteError> {
        let path = path.as_ref();
        let name = path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        validate_file_options(&name, options)?;
        write_replacing(
            path,
            &[],
            |p| WriteError::Invalid(format!("output path {} matches an input file", p.display())),
            |f| {
                let mut writer = self
                    .write_into(BufWriter::new(f), &name, options, None)
                    .map_err(|e| match e {
                        WriteError::Io(io) => WriteError::Io(std::io::Error::new(
                            io.kind(),
                            format!("{}: {io}", path.display()),
                        )),
                        other => other,
                    })?;
                writer.flush().map_err(|e| {
                    std::io::Error::new(e.kind(), format!("{}: {e}", path.display()))
                })?;
                Ok(())
            },
        )
    }
}

fn write_directory_items<W: Write + Seek>(
    fw: &mut FileWriter<W>,
    path: &str,
    dir: &Directory,
) -> Result<(), WriteError> {
    for item in &dir.items {
        match item {
            Item::Directory(name, sub) => {
                let sub_path = if path.is_empty() {
                    name.clone()
                } else {
                    format!("{path}/{name}")
                };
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

/// Validate that `options.large_file_threshold <= MAX_FILE_SIZE` (required so 32-bit `TFree` trailing
/// segments `MAX_FILE_SIZE` and 32-bit `TKey`/`TDirectory`/`TFile` offsets never overflow).
pub(crate) fn checked_threshold(options: &Options) -> Result<u64, WriteError> {
    let threshold = options.large_file_threshold;
    require(threshold <= MAX_FILE_SIZE, || {
        format!("large_file_threshold {threshold} exceeds MAX_FILE_SIZE ({MAX_FILE_SIZE})")
    })?;
    Ok(threshold)
}

/// Validate that `options.auto_flush >= 0` (`0` = legacy per-branch flush, positive = entries per cluster).
fn checked_auto_flush(options: &Options) -> Result<i64, WriteError> {
    require(options.auto_flush >= 0, || {
        format!(
            "auto_flush {} must be >= 0 (0 = legacy per-branch flushing, positive = entries per cluster)",
            options.auto_flush
        )
    })?;
    Ok(options.auto_flush)
}

/// Upfront validation of file-level options (`TFile` key name, `TDatime`, compression setting,
/// `large_file_threshold`, and `auto_flush`) before creating or truncating any output file. Returns the `TDatime`.
pub(crate) fn validate_file_options(file_name: &str, options: &Options) -> Result<u32, WriteError> {
    check_key("TFile", file_name, "")?;
    check_options(options)
}

/// Validate options that do not depend on the file name and return the `TDatime` timestamp to write.
fn check_options(options: &Options) -> Result<u32, WriteError> {
    let dt = datime(options.time.unwrap_or_else(|| {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_secs())
    }))?;
    options.compression.effective_setting()?;
    checked_threshold(options)?;
    checked_auto_flush(options)?;
    Ok(dt)
}

fn truncate_utf8(s: &str, max_bytes: usize) -> &str {
    if s.len() <= max_bytes {
        return s;
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    &s[..end]
}

fn resolve_path_for_comparison(path: &Path) -> Option<PathBuf> {
    if let Ok(canon) = std::fs::canonicalize(path) {
        return Some(canon);
    }
    let name = path.file_name()?;
    let parent = match path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    };
    let canon_parent = std::fs::canonicalize(parent).ok()?;
    Some(canon_parent.join(name))
}

#[cfg(unix)]
fn file_identity(path: &Path) -> Option<(u64, u64)> {
    use std::os::unix::fs::MetadataExt;
    std::fs::metadata(path).ok().map(|m| (m.dev(), m.ino()))
}

struct TempFileGuard {
    path: Option<PathBuf>,
}

impl TempFileGuard {
    fn disarm(&mut self) {
        self.path = None;
    }
}

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        if let Some(p) = self.path.take() {
            let _ = std::fs::remove_file(p);
        }
    }
}

/// Atomically write a replacement file at `out` by writing to a unique sibling temporary file,
/// syncing it with `sync_all()`, and renaming it into place.
///
/// Refuses to clobber any path listed in `local_inputs` (comparing canonical paths and Unix device/inode
/// identity before creating the temporary file), and guarantees the temporary file is removed on any error
/// or panic via an RAII drop guard.
pub(crate) fn write_replacing<T, E: From<std::io::Error>>(
    out: &Path,
    local_inputs: &[&Path],
    same_input_err: impl FnOnce(&Path) -> E,
    write: impl FnOnce(std::fs::File) -> std::result::Result<T, E>,
) -> std::result::Result<T, E> {
    let Some(file_name) = out.file_name() else {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            format!("{}: invalid output file path", out.display()),
        )
        .into());
    };
    if !local_inputs.is_empty() {
        let out_resolved = resolve_path_for_comparison(out);
        #[cfg(unix)]
        let out_id = file_identity(out);
        for &inp in local_inputs {
            if out_resolved.is_some() && resolve_path_for_comparison(inp) == out_resolved {
                return Err(same_input_err(out));
            }
            #[cfg(unix)]
            if out_id.is_some() && file_identity(inp) == out_id {
                return Err(same_input_err(out));
            }
        }
    }

    let parent = match out.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    };
    let base_lossy = file_name.to_string_lossy();
    let prefix = truncate_utf8(&base_lossy, 180);
    let pid = std::process::id();
    static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

    let mut created = None;
    for _ in 0..1024 {
        let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let tmp_path = parent.join(format!(".hep-root-{prefix}.{pid}.{seq}.tmp"));
        match std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp_path)
        {
            Ok(f) => {
                created = Some((tmp_path, f));
                break;
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => {
                return Err(
                    std::io::Error::new(e.kind(), format!("{}: {e}", out.display())).into(),
                );
            }
        }
    }
    let Some((tmp_path, file)) = created else {
        return Err(std::io::Error::new(
            std::io::ErrorKind::AlreadyExists,
            format!("{}: could not create unique temporary file", out.display()),
        )
        .into());
    };

    // Declare guard BEFORE sync_file so on unwind/error sync_file closes before remove_file runs.
    let mut guard = TempFileGuard {
        path: Some(tmp_path.clone()),
    };
    let sync_file = file
        .try_clone()
        .map_err(|e| std::io::Error::new(e.kind(), format!("{}: {e}", out.display())))?;

    let value = write(file)?;

    sync_file
        .sync_all()
        .map_err(|e| std::io::Error::new(e.kind(), format!("{}: {e}", out.display())))?;
    drop(sync_file);

    std::fs::rename(&tmp_path, out)
        .map_err(|e| std::io::Error::new(e.kind(), format!("{}: {e}", out.display())))?;
    guard.disarm();
    Ok(value)
}

pub(crate) fn invalid(message: impl Into<String>) -> WriteError {
    WriteError::Invalid(message.into())
}

fn already_held(what: &str, name: &str) -> String {
    format!("{what} {name:?}: the directory already holds an item of that name")
}

/// Return `Err(WriteError::Invalid(why()))` if `ok` is false.
pub(crate) fn require(ok: bool, why: impl FnOnce() -> String) -> Result<(), WriteError> {
    if ok {
        Ok(())
    } else {
        Err(invalid(why()))
    }
}

/// Reject an object whose serialized record size `size` exceeds ROOT's per-object byte limit.
fn check_size(what: &str, size: u64) -> Result<(), WriteError> {
    require(size <= MAX_OBJECT_SIZE as u64, || {
        format!("{what}: its record would take about {size} bytes; an object holds at most {MAX_OBJECT_SIZE}")
    })
}

/// A name that can be found again by path: not empty, without `/`.
pub(crate) fn check_name(name: &str, what: &str) -> Result<(), WriteError> {
    require(!name.is_empty(), || format!("{what} with an empty name"))?;
    require(!name.contains('/'), || {
        format!("{what} {name:?}: a name cannot contain '/', which separates directories in a path")
    })
}

/// A key's header (`fKeylen` is 16-bit) holds its class, name and title.
pub(crate) fn check_key(class: &str, name: &str, title: &str) -> Result<(), WriteError> {
    let fits = record::key_len_for(false, class, name, title) <= i16::MAX as usize;
    require(fits, || {
        let shown: String = name.chars().take(40).collect();
        let more = if name.len() > 40 { "..." } else { "" };
        format!(
            "{class} {:?}: its name and title take {} bytes; a key holds at most {} for its class, name and title",
            shown + more,
            name.len() + title.len(),
            i16::MAX as usize - 26
        )
    })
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
    require((1995..=2058).contains(&year), || {
        format!("time {secs} falls in {year}; a TDatime holds the years 1995 to 2058")
    })?;
    Ok((((year - 1995) << 26)
        | (month << 22)
        | (day << 17)
        | ((rem / 3600) << 12)
        | ((rem % 3600 / 60) << 6)
        | (rem % 60)) as u32)
}

/// A random version-4 UUID, from the standard library's randomly keyed hasher.
pub(crate) fn random_uuid() -> [u8; 16] {
    use std::hash::{BuildHasher, Hasher};
    let mut uuid = [0u8; 16];
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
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
        assert_eq!(
            (
                (dt >> 22) & 0xf,
                (dt >> 17) & 0x1f,
                (dt >> 12) & 0x1f,
                (dt >> 6) & 0x3f,
                dt & 0x3f
            ),
            (11, 26, 13, 42, 5)
        );
        assert!(datime(0).unwrap_err().to_string().contains("1970"));
    }

    #[test]
    fn a_file_past_the_limit_is_refused() {
        let mut top = Directory::new();
        top.add_tree(Tree::new(
            "t",
            vec![("x".into(), Column::F64(vec![0.0; 2000]))],
        ))
        .unwrap();
        let options = Options {
            time: Some(1_795_700_525),
            ..Options::default()
        };
        let size = top.to_bytes("f.root", &options).unwrap().len() as u64;
        assert_eq!(
            top.bytes_within("f.root", &options, size).unwrap().len() as u64,
            size
        );
        match top.bytes_within("f.root", &options, size - 1) {
            Err(WriteError::TooLarge { bytes, limit }) => {
                assert_eq!((bytes, limit), (size, size - 1))
            }
            other => panic!("{other:?}"),
        }
        // the basket alone is refused before its values are copied
        match top.bytes_within("f.root", &options, 10_000) {
            Err(WriteError::TooLarge { bytes, .. }) => assert!(bytes < 17_000, "{bytes}"),
            other => panic!("{other:?}"),
        }
        let mut h = Directory::new();
        h.add_histogram(Histogram::new(
            HistogramClass::TH1D,
            "h",
            "",
            Axis::Fixed {
                bins: 10_000,
                min: 0.0,
                max: 1.0,
            },
        ))
        .unwrap();
        assert!(matches!(
            h.bytes_within("f.root", &options, 50_000),
            Err(WriteError::TooLarge { .. })
        ));
        assert!(WriteError::TooLarge { bytes: 3, limit: 2 }
            .to_string()
            .contains("32-bit positions"));
    }

    #[test]
    fn random_uuids_differ() {
        assert_ne!(random_uuid(), random_uuid());
    }

    #[test]
    fn checked_threshold_rejects_above_max_file_size() {
        assert_eq!(
            checked_threshold(&Options {
                large_file_threshold: 0,
                ..Options::default()
            })
            .unwrap(),
            0
        );
        assert_eq!(
            checked_threshold(&Options {
                large_file_threshold: MAX_FILE_SIZE,
                ..Options::default()
            })
            .unwrap(),
            MAX_FILE_SIZE
        );
        assert!(matches!(
            checked_threshold(&Options {
                large_file_threshold: MAX_FILE_SIZE + 1,
                ..Options::default()
            }),
            Err(WriteError::Invalid(_))
        ));
    }

    #[test]
    fn options_builders_and_auto_flush_validation() {
        let o = Options::default()
            .with_compression_threads(4)
            .with_auto_flush(1000);
        assert_eq!(o.compression_threads, 4);
        assert_eq!(o.auto_flush, 1000);
        assert_eq!(checked_auto_flush(&o).unwrap(), 1000);
        assert_eq!(checked_auto_flush(&Options::default()).unwrap(), 0);
        assert!(matches!(
            checked_auto_flush(&Options::default().with_auto_flush(-1)),
            Err(WriteError::Invalid(_))
        ));
    }

    #[test]
    fn write_replacing_atomic_error_panic_same_input_and_long_name() {
        let dir = std::env::temp_dir().join(format!("hep-root-atomic-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let target = dir.join("target.root");
        std::fs::write(&target, b"original-bytes").unwrap();

        // 1. Error inside closure preserves existing target and removes temp file.
        let err: Result<(), WriteError> = write_replacing(
            &target,
            &[],
            |_| WriteError::Invalid("same".into()),
            |mut f| {
                f.write_all(b"partial-new-bytes")?;
                Err(WriteError::Invalid("simulated failure".into()))
            },
        );
        assert!(matches!(err, Err(WriteError::Invalid(_))));
        assert_eq!(std::fs::read(&target).unwrap(), b"original-bytes");
        let entries: Vec<_> = std::fs::read_dir(&dir)
            .unwrap()
            .map(|e| e.unwrap().file_name())
            .collect();
        assert_eq!(
            entries.len(),
            1,
            "stray temp files left after error: {entries:?}"
        );

        // 2. Panic inside closure preserves existing target and removes temp file via RAII drop guard.
        let panic_res = std::panic::catch_unwind(|| {
            let _: Result<(), WriteError> = write_replacing(
                &target,
                &[],
                |_| WriteError::Invalid("same".into()),
                |mut f| {
                    f.write_all(b"panicking-bytes")?;
                    panic!("simulated panic during write");
                },
            );
        });
        assert!(panic_res.is_err());
        assert_eq!(std::fs::read(&target).unwrap(), b"original-bytes");
        let entries: Vec<_> = std::fs::read_dir(&dir)
            .unwrap()
            .map(|e| e.unwrap().file_name())
            .collect();
        assert_eq!(
            entries.len(),
            1,
            "stray temp files left after panic: {entries:?}"
        );

        // 3. Refuses output == local input (direct path, relative `./` path, and Unix symlink/hardlink).
        let input = dir.join("input.root");
        std::fs::write(&input, b"input-data").unwrap();
        let dot_input = dir.join(".").join("input.root");
        let res: Result<(), WriteError> = write_replacing(
            &dot_input,
            &[input.as_path()],
            |p| WriteError::Invalid(format!("same input: {}", p.display())),
            |_| Ok(()),
        );
        assert!(matches!(res, Err(WriteError::Invalid(ref m)) if m.contains("same input")));
        assert_eq!(std::fs::read(&input).unwrap(), b"input-data");

        #[cfg(unix)]
        {
            let link = dir.join("symlink_to_input.root");
            std::os::unix::fs::symlink(&input, &link).unwrap();
            let res: Result<(), WriteError> = write_replacing(
                &link,
                &[input.as_path()],
                |p| WriteError::Invalid(format!("same via symlink: {}", p.display())),
                |_| Ok(()),
            );
            assert!(
                matches!(res, Err(WriteError::Invalid(ref m)) if m.contains("same via symlink"))
            );
            let _ = std::fs::remove_file(&link);

            let hard = dir.join("hardlink_to_input.root");
            std::fs::hard_link(&input, &hard).unwrap();
            let res: Result<(), WriteError> = write_replacing(
                &hard,
                &[input.as_path()],
                |p| WriteError::Invalid(format!("same via hardlink: {}", p.display())),
                |_| Ok(()),
            );
            assert!(
                matches!(res, Err(WriteError::Invalid(ref m)) if m.contains("same via hardlink"))
            );
            let _ = std::fs::remove_file(&hard);
        }

        // 4. Long filename (240 bytes) succeeds because temp prefix is truncated below NAME_MAX.
        let long_name = format!("{}.root", "a".repeat(235));
        let long_path = dir.join(&long_name);
        write_replacing(
            &long_path,
            &[input.as_path()],
            |_| WriteError::Invalid("same".into()),
            |mut f| -> Result<(), WriteError> {
                f.write_all(b"long-name-ok")?;
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(std::fs::read(&long_path).unwrap(), b"long-name-ok");

        // 5. Successful atomic replacement swaps content cleanly.
        write_replacing(
            &target,
            &[input.as_path()],
            |_| WriteError::Invalid("same".into()),
            |mut f| -> Result<(), WriteError> {
                f.write_all(b"replaced-ok")?;
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(std::fs::read(&target).unwrap(), b"replaced-ok");

        std::fs::remove_dir_all(&dir).unwrap();
    }
}
