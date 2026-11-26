//! Writing ROOT files without ROOT: nested directories, histograms of one, two and three dimensions and every
//! content kind (`TH1C` ... `TH3D`, with axis titles and bin labels), profiles (`TProfile`, `TProfile2D`), graphs
//! (`TGraph`, `TGraphErrors`, `TGraphAsymmErrors`) and flat trees of numbers, as ROOT 6 writes them, so ROOT,
//! uproot, `hadd` and CMS Combine read them.
//!
//! A file is built in memory as a top [`Directory`] holding histograms ([`Histogram`]), profiles ([`Profile`]),
//! graphs ([`Graph`]), trees ([`Tree`]) and further directories, each under a name unique in its directory, and then
//! written in one go by [`Directory::write_file`] or [`Directory::to_bytes`]. Everything added is checked when it is
//! added, so an inconsistent object is an error ([`WriteError::Invalid`]) and never a file a reader would misread.
//! What the readers return converts to what is written (`Histogram::from` a [`crate::Histogram1D`],
//! [`crate::Histogram2D`] or [`crate::Histogram3D`], `Profile::from` a [`crate::Profile`] or [`crate::Profile2D`],
//! `Graph::from` a [`crate::Graph`]); each conversion's documentation says what it carries.
//!
//! The layout is a small ROOT file (format version 63804, 32-bit positions): the 100-byte header; the top
//! directory's `TFile` key and record; then for each item in order its key and object (a subdirectory's key and
//! `TDirectory` record, its contents, and its list of keys; a tree's baskets, one per branch, before the tree's
//! key); the top directory's list of keys; the `StreamerInfo` key; and the free-segments record.
//! Every key is cycle 1 (a basket's cycle 0, as ROOT's). Objects are uncompressed by default; with
//! [`Compression::Zlib`] the histograms, profiles, graphs, trees, baskets and streamer list are compressed in ROOT's
//! block framing (directories and key lists never are); an object of 256 bytes or less, or one that compressing does
//! not make smaller, is kept uncompressed, as ROOT does.
//!
//! The `StreamerInfo` list is the one ROOT 6.38.04 wrote for `tests/vectors/write_reference.root`, copied verbatim
//! (`tests/vectors/extract_streamer_info.py` cuts it out): the classes `TH1C`, `TH1S`, `TH1I`, `TH1F`, `TH1D` 3 and
//! `TH1L` 0, their `TH2` (4, `TH2L` 0) and `TH3` (4, `TH3L` 0) counterparts, `TH1` 8, `TH2` 5, `TH3` 6, `TAxis` 10,
//! `THashList`, `TObjString`, `TGraph` 5, `TGraphErrors` and `TGraphAsymmErrors` 3, `TProfile` 7, `TProfile2D` 8,
//! `TTree` 20, `TBranch` 13, `TLeaf` 2 and every `TLeaf*` written here, and their bases and members. Every file lists
//! them all, whatever it holds. Its object references count from the start of its key, whose length is the same in
//! every file. It lets a later ROOT whose classes have moved on still read these versions.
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
mod graph;
mod histogram;
mod profile;
mod tree;

use std::collections::HashSet;
use std::io::Write as _;
use std::path::Path;

use buf::{string_len, Buf};
pub use graph::{Graph, GraphClass};
pub use histogram::{Axis, Histogram, HistogramClass};
pub use profile::Profile;
pub use tree::{Column, Tree};

/// Where the 32-bit file layout ends: ROOT's `kStartBigFile`, where ROOT itself switches to 64-bit positions, and
/// the end of the free segment this writer records. A file that would reach past it is refused.
pub const MAX_FILE_SIZE: u64 = 2_000_000_000;

/// The largest object record, and the most bytes of values in one column of a tree (this writer puts a column in
/// one basket): ROOT's byte counts are 30 bits wide (`kMaxMapCount`). Anything larger is refused.
pub const MAX_OBJECT_SIZE: usize = 0x3FFF_FFFE;

/// The ROOT version written in the header: 6.38/04, whose records these are byte for byte (see
/// `tests/vectors/write_reference.root`). Readers use it to tell small files from large ones (from 1000000 on).
const FILE_VERSION: i32 = 63804;
const BEGIN: usize = 100;
/// The uncompressed `StreamerInfo` object (a `TList` of `TStreamerInfo`) of `tests/vectors/write_reference.root`.
const STREAMER_INFO: &[u8] = include_bytes!("streamer_info.bin");
/// Objects of this size or smaller are never compressed (ROOT's rule in `TKey`).
const COMPRESS_ABOVE: usize = 256;
/// The largest block of ROOT's compression framing (24-bit sizes).
const BLOCK: usize = 0xff_ffff;

/// Why a file could not be written.
#[derive(Debug, thiserror::Error)]
pub enum WriteError {
    /// Something added does not describe a valid object (the message says what), or the options are out of range.
    #[error("cannot write: {0}")]
    Invalid(String),
    /// The file would be larger than [`MAX_FILE_SIZE`].
    #[error("the file would reach at least {bytes} bytes; this writer uses 32-bit positions and stops at {limit}")]
    TooLarge { bytes: u64, limit: u64 },
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}

/// How objects are compressed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Compression {
    /// Uncompressed (ROOT's compression setting 0).
    #[default]
    None,
    /// zlib at this level, 1 to 9 (ROOT's setting `100 + level`).
    Zlib(u32),
}

/// What is not content: the file's UUID, the time stamped on its keys and directories, and compression.
///
/// With both `uuid` and `time` given the output is a function of the content alone, byte for byte.
#[derive(Debug, Clone, Default)]
#[non_exhaustive]
pub struct Options {
    /// The file's UUID (header and directory records); `None` for a random one.
    pub uuid: Option<[u8; 16]>,
    /// The time written in every key and directory (`TDatime`), in seconds since 1970 UTC and written as UTC
    /// (ROOT writes local time); `None` for now. `TDatime` holds 1995 to 2058.
    pub time: Option<u64>,
    pub compression: Compression,
}

#[derive(Debug, Clone)]
enum Item {
    Directory(String, Directory),
    Histogram(Histogram),
    Graph(Graph),
    Profile(Profile),
    Tree(Tree),
}

/// A directory of a file to write (`TDirectoryFile`), or the file's top directory: histograms, trees and
/// directories, written in the order added, under names unique in the directory.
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

    /// Add a profile, after checking it as a histogram (see `add_histogram`), with a base of class `TH1D` or `TH2D`,
    /// one sum of weight times y squared (the base's `sumw2`) and one bin entry per cell, and none or one sum of
    /// squared weights per cell.
    pub fn add_profile(&mut self, profile: Profile) -> Result<(), WriteError> {
        profile.check()?;
        self.claim(&profile.histogram.name, "profile")?;
        self.items.push(Item::Profile(profile));
        Ok(())
    }

    /// Add a tree, after checking it: a name not empty, without `/` and new to this directory; at least one column;
    /// unique column names; all columns of the same length, each of at most [`MAX_OBJECT_SIZE`] bytes of values.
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
    /// key's name).
    pub fn to_bytes(&self, file_name: &str, options: &Options) -> Result<Vec<u8>, WriteError> {
        self.bytes_within(file_name, options, MAX_FILE_SIZE)
    }

    /// `to_bytes`, refusing a file of more than `limit` bytes.
    fn bytes_within(&self, file_name: &str, options: &Options, limit: u64) -> Result<Vec<u8>, WriteError> {
        check_key("TFile", file_name, "")?;
        let dt = datime(options.time.unwrap_or_else(|| {
            std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs())
        }))?;
        let uuid = options.uuid.unwrap_or_else(random_uuid);
        let level = match options.compression {
            Compression::None => 0,
            Compression::Zlib(level @ 1..=9) => level,
            Compression::Zlib(level) => return Err(WriteError::Invalid(format!("zlib level {level}; it is 1 to 9"))),
        };
        let mut w = Writer { out: vec![0u8; BEGIN], dt, uuid, level, limit };
        w.file(file_name, self)?;
        Ok(w.out)
    }

    /// Write the file whose top directory this is to `path` (created or replaced). The file is built in memory
    /// first, then written; its recorded name is the last component of `path`.
    pub fn write_file(&self, path: impl AsRef<Path>, options: &Options) -> Result<(), WriteError> {
        let path = path.as_ref();
        let name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        let bytes = self.to_bytes(&name, options)?;
        let mut f = std::fs::File::create(path).map_err(|e| std::io::Error::new(e.kind(), format!("{}: {e}", path.display())))?;
        f.write_all(&bytes).map_err(|e| std::io::Error::new(e.kind(), format!("{}: {e}", path.display())))?;
        Ok(())
    }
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

/// A small key header (version 4, cycle 1).
#[allow(clippy::too_many_arguments)]
fn key_header(nbytes: usize, objlen: usize, seek: usize, pdir: usize, class: &str, name: &str, title: &str, dt: u32) -> Vec<u8> {
    let mut b = Buf::default();
    b.i32(nbytes as i32).i16(4).i32(objlen as i32).u32(dt);
    b.i16(key_len(class, name, title) as i16).i16(1).i32(seek as i32).i32(pdir as i32);
    b.string(class).string(name).string(title);
    b.0
}

/// `TDirectory` record, version 5 (32-bit positions): times, the key list's size, the name's size, the positions of
/// the directory, its parent and its key list, the UUID, and the 12 bytes ROOT reserves for 64-bit positions.
fn dir_record(dt: u32, nbytes_keys: usize, nbytes_name: usize, seek_dir: usize, seek_parent: usize, seek_keys: usize, uuid: &[u8; 16]) -> Vec<u8> {
    let mut b = Buf::default();
    b.i16(5).u32(dt).u32(dt).i32(nbytes_keys as i32).i32(nbytes_name as i32);
    b.i32(seek_dir as i32).i32(seek_parent as i32).i32(seek_keys as i32);
    b.u16(1).bytes(uuid);
    b.i32(0).i32(0).i32(0);
    b.0
}

const DIR_RECORD: usize = 2 + 4 * 7 + 2 + 16 + 12;

struct Writer {
    out: Vec<u8>,
    dt: u32,
    uuid: [u8; 16],
    level: u32,
    /// The largest file allowed (`MAX_FILE_SIZE`, smaller in tests).
    limit: u64,
}

impl Writer {
    fn room(&self, more: usize) -> Result<(), WriteError> {
        let bytes = self.out.len() as u64 + more as u64;
        if bytes > self.limit {
            return Err(WriteError::TooLarge { bytes, limit: self.limit });
        }
        Ok(())
    }

    /// The object's bytes on file: compressed in ROOT's blocks when compression is on, the object is larger than
    /// 256 bytes and compressing makes it smaller; otherwise as is.
    fn pack<'a>(&self, data: &'a [u8]) -> std::borrow::Cow<'a, [u8]> {
        if self.level == 0 || data.len() <= COMPRESS_ABOVE {
            return data.into();
        }
        let mut packed = Vec::new();
        for block in data.chunks(BLOCK) {
            let mut z = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::new(self.level));
            z.write_all(block).expect("writing to memory");
            let z = z.finish().expect("writing to memory");
            if z.len() > BLOCK {
                return data.into();
            }
            packed.extend(b"ZL\x08");
            packed.extend(&(z.len() as u32).to_le_bytes()[..3]);
            packed.extend(&(block.len() as u32).to_le_bytes()[..3]);
            packed.extend(z);
            if packed.len() >= data.len() {
                return data.into();
            }
        }
        packed.into()
    }

    /// An object under a new key at the end of the file; returns the key header (for the directory's key list).
    fn object(&mut self, class: &str, name: &str, title: &str, pdir: usize, data: &[u8]) -> Result<Vec<u8>, WriteError> {
        if data.len() > MAX_OBJECT_SIZE {
            return Err(WriteError::Invalid(format!("{class} {name:?}: its record takes {} bytes; an object holds at most {MAX_OBJECT_SIZE}", data.len())));
        }
        let packed = self.pack(data);
        let kl = key_len(class, name, title);
        self.room(kl + packed.len())?;
        let at = self.out.len();
        let h = key_header(kl + packed.len(), data.len(), at, pdir, class, name, title, self.dt);
        self.out.extend(&h);
        self.out.extend(&packed[..]);
        Ok(h)
    }

    /// A directory's key list at the end of the file: (position, size).
    fn keys_list(&mut self, keys: &[Vec<u8>], class: &str, name: &str, title: &str, pdir: usize) -> Result<(usize, usize), WriteError> {
        let mut data = Buf::default();
        data.i32(keys.len() as i32);
        for k in keys {
            data.bytes(k);
        }
        let kl = key_len(class, name, title);
        self.room(kl + data.len())?;
        let at = self.out.len();
        self.out.extend(key_header(kl + data.len(), data.len(), at, pdir, class, name, title, self.dt));
        self.out.extend(&data.0);
        Ok((at, self.out.len() - at))
    }

    /// A branch's one basket at the end of the file, in ROOT's 64-bit key form (version 1004, cycle 0).
    fn basket(&mut self, branch: &str, tree: &str, col: &Column, pdir: usize, compress: bool) -> Result<tree::Placed, WriteError> {
        if col.is_empty() {
            return Ok(None);
        }
        // refused before the values are copied: at least the uncompressed values, or a hundredth of them compressed
        let size = col.len() * col.leaf().2;
        self.room(if compress { size / 100 } else { size })?;
        let data = col.bytes();
        let packed = if compress { self.pack(&data) } else { data.as_slice().into() };
        let keylen = tree::basket_key_len(branch, tree);
        let nbytes = keylen + packed.len();
        self.room(nbytes)?;
        let at = self.out.len();
        let mut key = Buf::default();
        key.i32(nbytes as i32).i16(1004).i32(data.len() as i32).u32(self.dt).i16(keylen as i16).i16(0).i64(at as i64).i64(pdir as i64);
        key.string("TBasket").string(branch).string(tree);
        // version, fBufferSize, fNevBufSize, fNevBuf, fLast, no entry offsets
        key.i16(3).i32(32000).i32(col.leaf().2 as i32).i32(col.len() as i32).i32((keylen + data.len()) as i32).u8(0);
        self.out.extend(&key.0);
        self.out.extend(&packed[..]);
        Ok(Some((at, nbytes, keylen + data.len())))
    }

    fn items(&mut self, items: &[Item], pdir: usize) -> Result<Vec<Vec<u8>>, WriteError> {
        let mut keys = Vec::with_capacity(items.len());
        for item in items {
            match item {
                Item::Histogram(h) => {
                    // refused before the record is built: at least the contents and sums of squared weights
                    self.room(h.contents.len() * h.class.width() + h.sumw2.len() * 8)?;
                    let record = h.record(key_len(h.class.name(), &h.name, &h.title));
                    keys.push(self.object(h.class.name(), &h.name, &h.title, pdir, &record)?);
                }
                Item::Graph(g) => {
                    self.room(g.x.len() * 8 * 2)?;
                    let record = g.record(key_len(g.class.name(), &g.name, &g.title));
                    keys.push(self.object(g.class.name(), &g.name, &g.title, pdir, &record)?);
                }
                Item::Profile(p) => {
                    let h = &p.histogram;
                    self.room(h.contents.len() * 8 * 3)?;
                    let record = p.record(key_len(p.class_name(), &h.name, &h.title));
                    keys.push(self.object(p.class_name(), &h.name, &h.title, pdir, &record)?);
                }
                Item::Tree(t) => {
                    let mut baskets = Vec::with_capacity(t.columns.len());
                    for (name, col) in &t.columns {
                        baskets.push(self.basket(name, &t.name, col, pdir, self.level > 0)?);
                    }
                    let kl = key_len("TTree", &t.name, &t.title);
                    let record = t.record(&baskets, kl, self.compress_setting());
                    keys.push(self.object("TTree", &t.name, &t.title, pdir, &record)?);
                }
                Item::Directory(name, dir) => {
                    let kl = key_len("TDirectory", name, name);
                    self.room(kl + DIR_RECORD)?;
                    let at = self.out.len();
                    self.out.resize(at + kl + DIR_RECORD, 0);
                    let inner = self.items(&dir.items, at)?;
                    let (seek_keys, nbytes_keys) = self.keys_list(&inner, "TDirectory", name, name, at)?;
                    let h = key_header(kl + DIR_RECORD, DIR_RECORD, at, pdir, "TDirectory", name, name, self.dt);
                    self.out[at..at + kl].copy_from_slice(&h);
                    let record = dir_record(self.dt, nbytes_keys, kl, at, pdir, seek_keys, &self.uuid);
                    self.out[at + kl..at + kl + DIR_RECORD].copy_from_slice(&record);
                    keys.push(h);
                }
            }
        }
        Ok(keys)
    }

    /// ROOT's compression setting: 0, or 100 (zlib) + level.
    fn compress_setting(&self) -> i32 {
        if self.level == 0 {
            0
        } else {
            100 + self.level as i32
        }
    }

    fn file(&mut self, fname: &str, top: &Directory) -> Result<(), WriteError> {
        let top_kl = key_len("TFile", fname, "");
        let mut names = Buf::default();
        names.string(fname).string("");
        let nbytes_name = top_kl + names.len();
        let top_rec = names.len() + DIR_RECORD;
        self.room(top_kl + top_rec)?;
        self.out.resize(BEGIN + top_kl + top_rec, 0);
        let keys = self.items(&top.items, BEGIN)?;
        let (seek_keys, nbytes_keys) = self.keys_list(&keys, "TFile", fname, "", BEGIN)?;

        let seek_info = self.out.len();
        self.object("TList", "StreamerInfo", "Doubly linked list", BEGIN, STREAMER_INFO)?;
        let nbytes_info = self.out.len() - seek_info;

        // the free segments: one, from the end of the file to the end of the 32-bit layout
        let seek_free = self.out.len();
        let free_kl = key_len("TFile", fname, "");
        let end = seek_free + free_kl + 10;
        self.room(free_kl + 10)?;
        self.out.extend(key_header(free_kl + 10, 10, seek_free, BEGIN, "TFile", fname, "", self.dt));
        let mut free = Buf::default();
        free.i16(1).i32(end as i32).i32(MAX_FILE_SIZE as i32);
        self.out.extend(&free.0);
        let nbytes_free = self.out.len() - seek_free;

        let top_key = key_header(top_kl + top_rec, top_rec, BEGIN, 0, "TFile", fname, "", self.dt);
        self.out[BEGIN..BEGIN + top_kl].copy_from_slice(&top_key);
        let mut rec = names.0;
        rec.extend(dir_record(self.dt, nbytes_keys, nbytes_name, BEGIN, 0, seek_keys, &self.uuid));
        self.out[BEGIN + top_kl..BEGIN + top_kl + top_rec].copy_from_slice(&rec);

        let mut h = Buf::default();
        h.bytes(b"root").i32(FILE_VERSION).i32(BEGIN as i32).i32(end as i32).i32(seek_free as i32).i32(nbytes_free as i32);
        h.i32(1).i32(nbytes_name as i32).u8(4).i32(self.compress_setting()).i32(seek_info as i32).i32(nbytes_info as i32);
        h.u16(1).bytes(&self.uuid);
        self.out[..h.len()].copy_from_slice(&h.0);
        Ok(())
    }
}

/// `TDatime` of a time in seconds since 1970 (UTC): year - 1995, month, day, hour, minute, second in 6, 4, 5, 5, 6
/// and 6 bits.
fn datime(secs: u64) -> Result<u32, WriteError> {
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
fn random_uuid() -> [u8; 16] {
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
