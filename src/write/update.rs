//! Safe `UPDATE` mode (`FileUpdater<W: Read + Write + Seek>`): validates an existing 32-bit or 64-bit ROOT file
//! before mutating any byte, preserves every untouched object record verbatim, appends new objects/trees/directories
//! at `fEND`, assigns `cycle = max_existing_cycle + 1` on same-name keys, merges any missing `TStreamerInfo`
//! records, marks replaced key-list / `StreamerInfo` / `TFree` regions as negative-`Nbytes` GAPs in both the file
//! and the new `TFree` list, and auto-upgrades to 64-bit layout if the file crosses `large_file_threshold`.

use std::collections::hash_map::Entry;
use std::collections::HashMap;
use std::io::{Read, Seek, SeekFrom, Write};
use std::ops::Range;
use std::path::Path;

use super::graph::Graph;
use super::histogram::Histogram;
use super::objects::{Efficiency, Keyed, Named, ObjString, Parameter};
use super::profile::Profile;
use super::record::{
    file_header_bytes, free_list, free_list_len, key_header_for, key_len_for, key_list, DirEntry,
    Label, Layout, Placed, RecordWriter, Span, StoredObject, STREAMER_INFO_LABEL,
};
use super::streamers::RawStreamerList;
use super::streaming::{split_dir_path, RNTupleAnchor, RNTupleStream, Target, TreeWriter};
use super::tree::{BranchSpec, Tree};
use super::{
    check_name, check_options, invalid, Options, WriteError, BEGIN, DIR_RECORD, FILE_VERSION,
};
use crate::cursor::Cursor;
use crate::file::{object_from_raw, parse_header, parse_key, FileHeader, Key};
use crate::rntuple::{RNTupleSchema, RNTupleWriteOptions};

/// Threshold below which key header + payload are coalesced into a single `write_all` syscall.
const COALESCE_WRITE_LIMIT: usize = 256 * 1024;

/// Return the inclusive byte span `[seek, seek + nbytes - 1]` of a non-empty record, or `None` if empty or overflowing.
fn record_span(seek: u64, nbytes: u32) -> Option<Span> {
    let last = seek.checked_add(u64::from(nbytes).checked_sub(1)?)?;
    Some((seek, last))
}

fn spans_overlap(a: Span, b: Span) -> bool {
    a.0 <= b.1 && b.0 <= a.1
}

/// Validate and return the inclusive byte span of a record pointer `(seek, nbytes)` within `file`.
/// Returns `Ok(None)` when both `seek` and `nbytes` are zero (absent record).
fn pointed_span(
    what: &str,
    seek: u64,
    nbytes: u32,
    file: &Range<u64>,
) -> Result<Option<Span>, WriteError> {
    if (seek == 0) != (nbytes == 0) {
        return Err(invalid(format!(
            "{what}: offset {seek} with length {nbytes}"
        )));
    }
    match record_span(seek, nbytes) {
        None => Ok(None),
        Some(span) if span.0 >= file.start && span.1 < file.end => Ok(Some(span)),
        Some(_) => Err(invalid(format!("{what} runs outside the file"))),
    }
}

fn read_exact_at<W: Read + Seek>(
    io: &mut W,
    offset: u64,
    len: usize,
) -> Result<Vec<u8>, WriteError> {
    io.seek(SeekFrom::Start(offset))?;
    let mut buf = vec![0u8; len];
    io.read_exact(&mut buf)?;
    Ok(buf)
}

fn read_span<W: Read + Seek>(io: &mut W, (first, last): Span) -> Result<Vec<u8>, WriteError> {
    read_exact_at(io, first, (last - first + 1) as usize)
}

/// An entry in a directory's on-disk key list.
struct ListedKey {
    key: Key,
    /// Exact serialized `TKey` header bytes as stored in the key list.
    raw: Vec<u8>,
}

impl ListedKey {
    fn is_dir(&self) -> bool {
        self.key.class_name.starts_with("TDirectory")
    }
}

/// Parse a directory's on-disk key-list record located at byte offset `seek`.
fn parse_key_list(bytes: &[u8], seek: u64) -> Result<Vec<ListedKey>, WriteError> {
    const MIN_KEY_BYTES: usize = 29;
    let bad = |e: crate::Error| invalid(format!("malformed key list at byte {seek}: {e}"));
    let mut c = Cursor::new(bytes, seek);
    let list_key = parse_key(&mut c).map_err(bad)?;
    if list_key.seek_key != seek || list_key.nbytes as usize != bytes.len() {
        return Err(invalid(format!(
            "key list header at byte {seek} does not match directory metadata"
        )));
    }
    c.seek(list_key.key_len as usize).map_err(bad)?;
    let n = c.u32().map_err(bad)? as usize;
    if n > c.remaining() / MIN_KEY_BYTES {
        return Err(invalid(format!(
            "key list at byte {seek} claims {n} keys in {} remaining bytes",
            c.remaining()
        )));
    }
    let mut keys = Vec::with_capacity(n);
    for _ in 0..n {
        let start = c.pos();
        let key = parse_key(&mut c).map_err(bad)?;
        let raw = bytes[start..c.pos()].to_vec();
        keys.push(ListedKey { key, raw });
    }
    Ok(keys)
}

/// Parse all interior free-space spans (`[first, last]` below `fEND`) from the `TFree` record.
fn parse_free_gaps(raw: &[u8], header: &FileHeader) -> Result<Vec<Span>, WriteError> {
    fn segment(c: &mut Cursor) -> crate::Result<(i64, i64)> {
        if c.i16()? > 1000 {
            Ok((c.i64()?, c.i64()?))
        } else {
            Ok((c.i32()?.into(), c.i32()?.into()))
        }
    }
    let mut c = Cursor::new(raw, header.seek_free);
    let key = parse_key(&mut c).map_err(|e| invalid(format!("invalid TFree key: {e}")))?;
    if key.seek_key != header.seek_free
        || key.nbytes as usize != raw.len()
        || key.key_len as usize > raw.len()
    {
        return Err(invalid("TFree key header does not match file header"));
    }
    let list_end = key.key_len as usize + key.obj_len as usize;
    if list_end > raw.len() {
        return Err(invalid("TFree payload runs past key"));
    }
    c.seek(key.key_len as usize)
        .map_err(|e| invalid(format!("invalid TFree payload: {e}")))?;
    let mut gaps = Vec::new();
    while c.pos() < list_end {
        let (first, last) =
            segment(&mut c).map_err(|e| invalid(format!("truncated TFree segment: {e}")))?;
        if first < 0 || last < first {
            return Err(invalid(format!("invalid TFree segment [{first}, {last}]")));
        }
        let (first, last) = (first as u64, last as u64);
        if last < header.end {
            if first < header.begin {
                return Err(invalid(format!(
                    "TFree gap [{first}, {last}] precedes fBEGIN"
                )));
            }
            gaps.push((first, last));
        } else if first < header.end {
            return Err(invalid(format!(
                "TFree segment [{first}, {last}] straddles fEND ({})",
                header.end
            )));
        }
    }
    Ok(gaps)
}

/// Validate the file header against `file_len` and return the `StreamerInfo` record span, if present.
fn check_header(header: &FileHeader, file_len: u64) -> Result<Option<Span>, WriteError> {
    let version = header.version as i32;
    if version <= 0 || header.version >= 2_000_000 || header.root_version() == 0 {
        return Err(invalid(format!(
            "invalid or corrupt ROOT file version {version}"
        )));
    }
    if header.begin < BEGIN as u64 || header.begin >= header.end {
        return Err(invalid(format!(
            "invalid header bounds: begin={} end={}",
            header.begin, header.end
        )));
    }
    if header.end != file_len {
        return Err(invalid(format!(
            "ROOT file is truncated or not cleanly closed: header fEND is {}, but file has {file_len} bytes",
            header.end
        )));
    }
    if header.seek_free == 0 || header.nbytes_free == 0 {
        return Err(invalid(
            "ROOT file appears unclosed (header fSeekFree or fNbytesFree is zero)",
        ));
    }
    let file = header.begin..header.end;
    pointed_span(
        "header TFree span",
        header.seek_free,
        header.nbytes_free,
        &file,
    )?;
    pointed_span(
        "header StreamerInfo span",
        header.seek_info,
        header.nbytes_info,
        &file,
    )
}

/// Reject any reusable free gap that overlaps a live record belonging to `owner`.
fn check_gaps(gaps: &[Span], live: &[Span], owner: &str) -> Result<(), WriteError> {
    let in_use = |gap: &&Span| live.iter().any(|&span| spans_overlap(**gap, span));
    match gaps.iter().find(in_use) {
        None => Ok(()),
        Some((first, last)) => Err(invalid(format!(
            "TFree gap [{first}, {last}] overlaps a live record of {owner}"
        ))),
    }
}

struct DirNode {
    entry: DirEntry,
    /// Existing on-disk key-list span, freed when a replacement key list is written.
    old_keys: Option<Span>,
    keys: Vec<ListedKey>,
    /// Highest cycle per key name and whether that cycle is a `TDirectory`.
    latest: HashMap<String, (u16, bool)>,
    children: HashMap<String, usize>,
    /// Whether this directory's key list has pending changes to write.
    dirty: bool,
}

impl DirNode {
    fn new(entry: DirEntry, old_keys: Option<Span>, keys: Vec<ListedKey>) -> Self {
        let mut node = DirNode {
            entry,
            old_keys,
            latest: HashMap::with_capacity(keys.len()),
            keys: Vec::new(),
            children: HashMap::new(),
            dirty: false,
        };
        for listed in &keys {
            node.note_cycle(listed);
        }
        node.keys = keys;
        node
    }

    /// Load a directory node and parse its existing key list within `file`.
    fn read<W: Read + Seek>(
        io: &mut W,
        entry: DirEntry,
        file: &Range<u64>,
        what: &str,
    ) -> Result<Self, WriteError> {
        let old_keys = pointed_span(what, entry.seek_keys, entry.nbytes_keys, file)?;
        let keys = match old_keys {
            Some(span) => parse_key_list(&read_span(io, span)?, span.0)?,
            None => Vec::new(),
        };
        Ok(Self::new(entry, old_keys, keys))
    }

    /// Return all live on-disk spans belonging to this directory (its key list and every listed key record).
    fn live_spans(&self) -> Vec<Span> {
        let listed = self.keys.iter();
        let records = listed.filter_map(|l| record_span(l.key.seek_key, l.key.nbytes));
        self.old_keys.into_iter().chain(records).collect()
    }

    fn note_cycle(&mut self, listed: &ListedKey) {
        let this = (listed.key.cycle, listed.is_dir());
        match self.latest.entry(listed.key.name.clone()) {
            Entry::Occupied(mut latest) if this.0 >= latest.get().0 => {
                latest.insert(this);
            }
            Entry::Occupied(_) => {}
            Entry::Vacant(first) => {
                first.insert(this);
            }
        }
    }

    /// Indices of keys named `name` in key-list order (newest first, matching ROOT).
    fn positions(&self, name: &str) -> Vec<usize> {
        let keys = self.keys.iter().enumerate();
        keys.filter(|(_, listed)| listed.key.name == name)
            .map(|(at, _)| at)
            .collect()
    }

    /// Insert a serialized key header at index `at` and mark this directory dirty.
    fn insert_key(&mut self, at: usize, header: Vec<u8>) {
        let key = parse_key(&mut Cursor::new(&header, 0)).expect("a header this crate built");
        let listed = ListedKey { key, raw: header };
        self.note_cycle(&listed);
        self.keys.insert(at, listed);
        self.dirty = true;
    }
}

/// Which key cycle(s) to target in [`FileUpdater::delete`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CycleSpec {
    /// Delete every cycle of the named key in the directory.
    All,
    /// Delete only the highest-numbered cycle of the named key.
    Latest,
    /// Delete only the exact cycle number `c`.
    Exact(u16),
}

/// File-header pointers and `fEND` for a header commit.
struct Commit {
    end: u64,
    seek_free: u64,
    nbytes_free: usize,
    /// Number of `TFree` segments (interior gaps plus trailing open segment).
    segments: usize,
    seek_info: u64,
    nbytes_info: u32,
}

/// Newly written key-list or `StreamerInfo` metadata record eligible for tail compaction in [`FileUpdater::finish`].
struct Movable {
    /// Directory index for a key list, or `None` for `StreamerInfo`.
    dir_id: Option<usize>,
    placed: Placed,
    obj_len: usize,
}

/// Safe `UPDATE` writer for an existing ROOT file (`Read + Write + Seek`).
///
/// Validates the existing file header, top directory, key list, `TFree` list, and `StreamerInfo` on open before
/// mutating any byte (refusing truncated or unclosed files). New objects, trees, and subdirectories reuse
/// pre-existing `TFree` space first-fit or append at `fEND`, existing untouched records are never modified,
/// same-name keys receive `cycle = max_existing_cycle + 1` placed newest-first (matching ROOT's
/// `TDirectoryFile::AppendKey`) — or can be replaced cleanly with `replace_*` (`kOverwrite`) and deleted with
/// [`FileUpdater::delete`] — and replaced/deleted spans are stamped as negative-`Nbytes` GAPs (and trailing
/// free space truncated when supported by the backend) only after the updated directory records and file header
/// have been committed and synced.
#[must_use = "call finish() to commit updates to the ROOT file"]
pub struct FileUpdater<W> {
    io: W,
    sync_fn: Option<fn(&mut W) -> std::io::Result<()>>,
    truncate_fn: Option<fn(&mut W, u64) -> std::io::Result<()>>,
    /// Cached stream offset of `io`, or `None` when invalidated.
    stream_pos: Option<u64>,
    write_buf: Vec<u8>,
    /// Original file header parsed at open.
    header: FileHeader,
    layout: Layout,
    /// Pre-existing free gaps (already free when the file was opened); safe to reuse before header commit.
    available_gaps: Vec<Span>,
    /// Spans freed by `delete` / `replace_*` in this session; NEVER reused or stamped as GAPs before header commit.
    freed: Vec<Span>,
    existing_streamer: Option<RawStreamerList>,
    /// On-disk span of `existing_streamer`.
    old_info: Option<Span>,
    rewrite_streamer_info: bool,
    any_mutated: bool,
    dirs: Vec<DirNode>,
}

impl FileUpdater<std::fs::File> {
    /// Open an existing ROOT file on disk for safe `UPDATE` modifications (calling `File::sync_data()` at each
    /// crash-safety barrier and `File::set_len()` to trim trailing free space in [`FileUpdater::finish`]).
    pub fn open(path: impl AsRef<Path>, options: &Options) -> Result<Self, WriteError> {
        let path = path.as_ref();
        let file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(path)
            .map_err(|e| std::io::Error::new(e.kind(), format!("{}: {e}", path.display())))?;
        let mut updater = Self::new(file, options)?;
        updater.sync_fn = Some(|f| f.sync_data());
        updater.truncate_fn = Some(|f, len| f.set_len(len));
        Ok(updater)
    }
}

impl FileUpdater<std::io::Cursor<Vec<u8>>> {
    /// Open an in-memory ROOT file buffer for safe `UPDATE` modifications with trailing free-space
    /// truncation enabled (`Vec::truncate`).
    pub fn from_vec(buf: Vec<u8>, options: &Options) -> Result<Self, WriteError> {
        Self::from_cursor(std::io::Cursor::new(buf), options)
    }

    /// Open an in-memory [`std::io::Cursor<Vec<u8>>`] for safe `UPDATE` modifications with trailing free-space
    /// truncation enabled (`Vec::truncate`).
    pub fn from_cursor(
        cursor: std::io::Cursor<Vec<u8>>,
        options: &Options,
    ) -> Result<Self, WriteError> {
        let mut updater = Self::new(cursor, options)?;
        updater.truncate_fn = Some(|cursor, len| {
            // `len` is strictly less than the current buffer length.
            cursor.get_mut().truncate(len as usize);
            cursor.set_position(cursor.position().min(len));
            Ok(())
        });
        Ok(updater)
    }
}

impl<W: Read + Write + Seek> FileUpdater<W> {
    /// Enable trailing free-space truncation on [`FileUpdater::finish`] using a custom truncate callback.
    ///
    /// Already enabled automatically by [`FileUpdater::open`], [`FileUpdater::from_vec`], and
    /// [`FileUpdater::from_cursor`].
    pub fn with_truncate_fn(mut self, truncate_fn: fn(&mut W, u64) -> std::io::Result<()>) -> Self {
        self.truncate_fn = Some(truncate_fn);
        self
    }

    /// Open and validate an existing ROOT file from `io` before mutating any byte.
    pub fn new(mut io: W, options: &Options) -> Result<Self, WriteError> {
        let dt = check_options(options)?;
        let file_len = io.seek(SeekFrom::End(0))?;
        if file_len < BEGIN as u64 {
            return Err(invalid(format!(
                "file is {file_len} bytes; too short to be a valid ROOT file"
            )));
        }
        let head = read_exact_at(&mut io, 0, file_len.min(2048) as usize)?;
        let header =
            parse_header(&head).map_err(|e| invalid(format!("invalid ROOT header: {e}")))?;
        let info = check_header(&header, file_len)?;
        let file = header.begin..header.end;

        // Read the top directory key, name/title, and 60-byte TDirectory record.
        let nbytes_name = header.nbytes_name as usize;
        let record_at = header.begin + nbytes_name as u64;
        let records_from = record_at + DIR_RECORD as u64;
        if records_from > header.end {
            return Err(invalid("top directory record runs past fEND"));
        }
        let top = read_exact_at(&mut io, header.begin, nbytes_name + DIR_RECORD)?;
        let top_key = parse_key(&mut Cursor::new(&top, header.begin))
            .map_err(|e| invalid(format!("invalid top TFile key: {e}")))?;
        if top_key.seek_key != header.begin {
            return Err(invalid("top TFile key seek does not match fBEGIN"));
        }
        let (name, title) = (top_key.name, top_key.title);
        let mut entry = DirEntry::parse(&top[nbytes_name..], record_at, "TFile", name, title)?;
        if entry.seek_dir != header.begin {
            return Err(invalid("top TDirectory fSeekDir does not match fBEGIN"));
        }
        entry.seek_parent = 0;
        let top = DirNode::read(&mut io, entry, &file, "top directory key list")?;

        let free = read_exact_at(&mut io, header.seek_free, header.nbytes_free as usize)?;
        let available_gaps = merge_intervals(parse_free_gaps(&free, &header)?);
        if !available_gaps.is_empty() {
            let mut live = top.live_spans();
            live.push((header.begin, records_from - 1));
            live.extend(record_span(header.seek_free, header.nbytes_free));
            live.extend(info);
            check_gaps(&available_gaps, &live, "the file or its top directory")?;
        }

        let (mut existing_streamer, mut old_info) = (None, None);
        if let Some(span) = info {
            let raw = read_span(&mut io, span)?;
            let key = parse_key(&mut Cursor::new(&raw, span.0))
                .map_err(|e| invalid(format!("invalid StreamerInfo key: {e}")))?;
            if key.seek_key != span.0 {
                return Err(invalid("StreamerInfo key seek does not match header"));
            }
            let (list, origin) = object_from_raw(&key, &raw)
                .map_err(|e| invalid(format!("corrupted StreamerInfo record: {e}")))?;
            existing_streamer = Some(RawStreamerList::parse(&list, origin as usize)?);
            // Free only the byte span agreed upon by both the key header and the file header.
            old_info = record_span(span.0, key.nbytes.min(header.nbytes_info));
        }

        let mut layout = Layout::new(options, dt, header.uuid, header.begin, header.end)?;
        layout.is_large |= header.large();
        io.seek(SeekFrom::Start(header.end))?;
        Ok(FileUpdater {
            io,
            sync_fn: None,
            truncate_fn: None,
            stream_pos: Some(header.end),
            write_buf: Vec::new(),
            header,
            layout,
            available_gaps,
            freed: Vec::new(),
            existing_streamer,
            old_info,
            rewrite_streamer_info: false,
            any_mutated: false,
            dirs: vec![top],
        })
    }

    /// Ensure directory `path` exists (reusing existing subdirectories and creating any missing ones).
    pub fn mkdir(&mut self, path: &str) -> Result<(), WriteError> {
        self.ensure_dir(path)?;
        Ok(())
    }

    fn read_at(&mut self, offset: u64, len: usize) -> Result<Vec<u8>, WriteError> {
        self.stream_pos = None;
        read_exact_at(&mut self.io, offset, len)
    }

    /// Load and validate subdirectory `name` referenced by `key`.
    fn load_dir(&mut self, name: &str, key: &Key) -> Result<usize, WriteError> {
        let what = format!("directory {name:?}");
        if !key.class_name.starts_with("TDirectory") {
            return Err(invalid(format!(
                "{what}: existing key of that name is a {}, not a TDirectory",
                key.class_name
            )));
        }
        let file = self.header.begin..self.header.end;
        pointed_span(
            &format!("{what}: its record"),
            key.seek_key,
            key.nbytes,
            &file,
        )?;
        let raw = self.read_at(key.seek_key, key.nbytes as usize)?;
        let (record, origin) = object_from_raw(key, &raw)
            .map_err(|e| invalid(format!("{what}: corrupted TDirectory record: {e}")))?;
        // TDirectory records are patched in place at commit time, so compressed or short records cannot be updated.
        if key.compressed() || record.len() < DIR_RECORD {
            return Err(invalid(format!(
                "{what}: its record is not {DIR_RECORD} plain bytes, so it cannot be updated"
            )));
        }
        let (title, record_at) = (key.title.clone(), key.seek_key + origin);
        let entry = DirEntry::parse(&record, record_at, "TDirectory", key.name.clone(), title)?;
        let node = DirNode::read(&mut self.io, entry, &file, &format!("{what}: key list"))?;
        check_gaps(&self.available_gaps, &node.live_spans(), &what)?;
        self.dirs.push(node);
        Ok(self.dirs.len() - 1)
    }

    /// Resolve subdirectory `name` inside `parent`, loading it on first access, or return `Ok(None)` if absent.
    fn child_dir(&mut self, parent: usize, name: &str) -> Result<Option<usize>, WriteError> {
        let node = &self.dirs[parent];
        if let Some(&child) = node.children.get(name) {
            return Ok(Some(child));
        }
        if !node.latest.contains_key(name) {
            return Ok(None);
        }
        let positions = node.positions(name).into_iter();
        let Some(latest) = positions.max_by_key(|&at| node.keys[at].key.cycle) else {
            return Ok(None);
        };
        let key = node.keys[latest].key.clone();
        let child = self.load_dir(name, &key)?;
        self.dirs[parent].children.insert(name.to_string(), child);
        Ok(Some(child))
    }

    fn ensure_dir(&mut self, path: &str) -> Result<usize, WriteError> {
        let mut dir_id = 0;
        for name in split_dir_path(path)? {
            dir_id = match self.child_dir(dir_id, name)? {
                Some(child) => child,
                None => {
                    let mut node = DirNode::new(self.create_dir(dir_id, name)?, None, Vec::new());
                    node.dirty = true;
                    let child = self.dirs.len();
                    self.dirs.push(node);
                    self.dirs[dir_id].children.insert(name.to_string(), child);
                    child
                }
            };
        }
        Ok(dir_id)
    }

    fn add(&mut self, dir: &str, object: &dyn StoredObject) -> Result<(), WriteError> {
        object.check()?;
        let dir_id = self.ensure_dir(dir)?;
        self.add_object(dir_id, object)
    }

    /// Add a histogram to `dir`; if a non-directory key of the same name already exists in `dir`, it receives
    /// `cycle = max_existing_cycle + 1`.
    pub fn add_histogram(&mut self, dir: &str, histogram: &Histogram) -> Result<(), WriteError> {
        self.add(dir, histogram)
    }

    /// Add a profile (`TProfile`, `TProfile2D`, or `TProfile3D`) to `dir` (bumping cycle if name already exists).
    pub fn add_profile(&mut self, dir: &str, profile: &Profile) -> Result<(), WriteError> {
        self.add(dir, profile)
    }

    /// Add a graph to `dir` (bumping cycle if name already exists).
    pub fn add_graph(&mut self, dir: &str, graph: &Graph) -> Result<(), WriteError> {
        self.add(dir, graph)
    }

    /// Add a `TEfficiency` to `dir` (bumping cycle if name already exists).
    pub fn add_efficiency(&mut self, dir: &str, efficiency: &Efficiency) -> Result<(), WriteError> {
        self.add(dir, efficiency)
    }

    /// Add a `TParameter<T>` to `dir` (bumping cycle if name already exists).
    pub fn add_parameter(&mut self, dir: &str, parameter: &Parameter) -> Result<(), WriteError> {
        self.add(dir, parameter)
    }

    /// Add a `TObjString` under key `name` in `dir` (bumping cycle if name already exists).
    pub fn add_obj_string(
        &mut self,
        dir: &str,
        name: &str,
        obj: &ObjString,
    ) -> Result<(), WriteError> {
        self.add(dir, &Keyed { name, object: obj })
    }

    /// Add a `TNamed` to `dir` (bumping cycle if name already exists).
    pub fn add_named(&mut self, dir: &str, named: &Named) -> Result<(), WriteError> {
        self.add(dir, &named.keyed())
    }

    /// Delete matching key(s) named `name` in directory `dir` according to `cycle`, returning the number of
    /// removed keys (`0` if `dir` or a matching key does not exist).
    ///
    /// Performs key-level deletion matching ROOT's `TDirectory::Delete`:
    /// - Removes matching key entries from the directory's key list and marks their on-disk `TKey` spans
    ///   `[seek_key, seek_key + nbytes - 1]` as session-freed gaps (never reused or overwritten with GAP
    ///   markers until after the header commit in [`Self::finish`], preserving C8 crash safety). If a key's
    ///   on-disk header does not match its directory entry, its span is left untouched rather than freed.
    /// - Refuses deleting non-empty subdirectories with [`WriteError::Invalid`]. Deleting an empty
    ///   subdirectory frees both its `TDirectory` record and its key-list record.
    /// - For `TTree` / `ROOT::RNTuple` keys, deletes the top-level key record itself (out-of-band `TBasket`
    ///   and `RBlob` payload spans are not parsed or reclaimed).
    pub fn delete(&mut self, dir: &str, name: &str, cycle: CycleSpec) -> Result<usize, WriteError> {
        check_name(name, "key")?;
        let mut dir_id = 0;
        for component in split_dir_path(dir)? {
            match self.child_dir(dir_id, component)? {
                Some(child) => dir_id = child,
                None => return Ok(0),
            }
        }

        let node = &self.dirs[dir_id];
        let cycle_at = |at: usize| node.keys[at].key.cycle;
        let mut doomed = node.positions(name);
        match cycle {
            CycleSpec::All => {}
            CycleSpec::Exact(cycle) => doomed.retain(|&at| cycle_at(at) == cycle),
            // Break ties by selecting the first matching entry when duplicate highest cycles exist.
            CycleSpec::Latest => {
                let latest = doomed.iter().rev().copied().max_by_key(|&at| cycle_at(at));
                doomed = latest.into_iter().collect();
            }
        }
        if doomed.is_empty() {
            return Ok(0);
        }

        // Verify that every matched subdirectory is empty before mutating any state.
        let mut subdirs = Vec::new();
        for &at in &doomed {
            let node = &self.dirs[dir_id];
            if !node.keys[at].is_dir() {
                continue;
            }
            let key = node.keys[at].key.clone();
            let loaded = node.children.get(name).copied();
            let subdir = match loaded.filter(|&id| self.dirs[id].entry.seek_dir == key.seek_key) {
                Some(id) => id,
                None => self.load_dir(name, &key)?,
            };
            let left = self.dirs[subdir].keys.len();
            if left > 0 {
                return Err(invalid(format!(
                    "cannot delete non-empty directory {name:?} ({left} keys remaining)"
                )));
            }
            subdirs.push(subdir);
        }
        self.remove_keys(dir_id, &doomed)?;
        for &subdir in &subdirs {
            self.freed.extend(self.dirs[subdir].old_keys.take());
            self.dirs[subdir].dirty = false;
        }
        let children = &mut self.dirs[dir_id].children;
        if children.get(name).is_some_and(|id| subdirs.contains(id)) {
            children.remove(name);
        }
        self.any_mutated = true;
        Ok(doomed.len())
    }

    /// Remove the keys at `positions` (all sharing one key name) from directory `dir_id`,
    /// queue their verified on-disk spans to be freed after commit, and refresh the directory's latest-cycle index.
    fn remove_keys(&mut self, dir_id: usize, positions: &[usize]) -> Result<(), WriteError> {
        let mut spans = Vec::with_capacity(positions.len());
        for &at in positions {
            let key = self.dirs[dir_id].keys[at].key.clone();
            spans.extend(self.record_to_free(&key)?);
        }
        self.freed.extend(spans);

        let node = &mut self.dirs[dir_id];
        let Some(&first) = positions.first() else {
            return Ok(());
        };
        let name = node.keys[first].key.name.clone();
        node.latest.remove(&name);
        let keys = std::mem::take(&mut node.keys).into_iter().enumerate();
        node.keys = keys
            .filter(|(at, _)| positions.binary_search(at).is_err())
            .map(|(_, listed)| listed)
            .collect();
        // Rebuild the latest-cycle entry for `name` if older or newer cycles remain.
        if let Some(latest) = node
            .keys
            .iter()
            .filter(|listed| listed.key.name == name)
            .fold(None, |best: Option<(u16, bool)>, listed| {
                let cand = (listed.key.cycle, listed.is_dir());
                match best {
                    Some(cur) if cur.0 > cand.0 => Some(cur),
                    _ => Some(cand),
                }
            })
        {
            node.latest.insert(name, latest);
        }
        node.dirty = true;
        Ok(())
    }

    /// Verify that `key`'s record lies within the object region and matches its on-disk `TKey` header
    /// before queuing its span to be freed, preventing a corrupted key list from overwriting the file header
    /// or unrelated live records.
    fn record_to_free(&mut self, key: &Key) -> Result<Option<Span>, WriteError> {
        let records_from = self.dirs[0].entry.record_at + DIR_RECORD as u64;
        let span = record_span(key.seek_key, key.nbytes)
            .filter(|&(first, last)| first >= records_from && last < self.layout.pos);
        let Some(span) = span else {
            return Ok(None);
        };
        let head = self.read_at(span.0, key.nbytes.min(key.key_len.into()) as usize)?;
        let there = parse_key(&mut Cursor::new(&head, span.0)).is_ok_and(|there| {
            (there.seek_key, there.nbytes, there.cycle) == (key.seek_key, key.nbytes, key.cycle)
                && there.name == key.name
        });
        Ok(there.then_some(span))
    }

    /// Write `object` into `dir`, replacing all existing cycles of the same name (`kOverwrite` semantics).
    fn replace(&mut self, dir: &str, object: &dyn StoredObject) -> Result<(), WriteError> {
        object.check()?;
        let dir_id = self.ensure_dir(dir)?;
        let name = object.label().name;
        let cycle = self.latest_cycle(dir_id, name)?.max(1);
        // Write the new record first (into pre-existing free space or past fEND) so a pre-commit crash
        // leaves all prior cycles intact on disk.
        let header = self.write_stored(dir_id, cycle, object)?;
        let old = self.dirs[dir_id].positions(name);
        self.remove_keys(dir_id, &old)?;
        let node = &mut self.dirs[dir_id];
        node.insert_key(old.first().copied().unwrap_or(node.keys.len()), header);
        Ok(())
    }

    /// Write `histogram` to `dir`, replacing any existing cycle(s) of the same name (`kOverwrite` semantics).
    ///
    /// Writes the new record first (into pre-existing free space or past `fEND`) before removing old cycles
    /// and marking their spans as session-freed, so a pre-commit crash leaves the prior object untouched.
    pub fn replace_histogram(
        &mut self,
        dir: &str,
        histogram: &Histogram,
    ) -> Result<(), WriteError> {
        self.replace(dir, histogram)
    }

    /// Write `profile` to `dir`, replacing any existing cycle(s) of the same name (`kOverwrite` semantics).
    pub fn replace_profile(&mut self, dir: &str, profile: &Profile) -> Result<(), WriteError> {
        self.replace(dir, profile)
    }

    /// Write `graph` to `dir`, replacing any existing cycle(s) of the same name (`kOverwrite` semantics).
    pub fn replace_graph(&mut self, dir: &str, graph: &Graph) -> Result<(), WriteError> {
        self.replace(dir, graph)
    }

    /// Write `efficiency` to `dir`, replacing any existing cycle(s) of the same name (`kOverwrite` semantics).
    pub fn replace_efficiency(
        &mut self,
        dir: &str,
        efficiency: &Efficiency,
    ) -> Result<(), WriteError> {
        self.replace(dir, efficiency)
    }

    /// Write `parameter` to `dir`, replacing any existing cycle(s) of the same name (`kOverwrite` semantics).
    pub fn replace_parameter(
        &mut self,
        dir: &str,
        parameter: &Parameter,
    ) -> Result<(), WriteError> {
        self.replace(dir, parameter)
    }

    /// Write `obj` under key `name` in `dir`, replacing any existing cycle(s) of `name` (`kOverwrite` semantics).
    pub fn replace_obj_string(
        &mut self,
        dir: &str,
        name: &str,
        obj: &ObjString,
    ) -> Result<(), WriteError> {
        self.replace(dir, &Keyed { name, object: obj })
    }

    /// Write `named` to `dir`, replacing any existing cycle(s) of the same name (`kOverwrite` semantics).
    pub fn replace_named(&mut self, dir: &str, named: &Named) -> Result<(), WriteError> {
        self.replace(dir, &named.keyed())
    }

    /// Add an in-memory [`Tree`] to `dir` (bumping cycle if name already exists).
    pub fn add_tree(&mut self, dir: &str, tree: &Tree) -> Result<(), WriteError> {
        tree.check_streaming()?;
        let mut tw = self.create_tree(dir, &tree.name, &tree.title, tree.branch_specs())?;
        tw.fill_batch_refs(&tree.column_refs())?;
        tw.finish()
    }

    /// Create a streaming [`TreeWriter`] appending a new `TTree` (or new cycle) into directory `dir`.
    pub fn create_tree<'a>(
        &'a mut self,
        dir: &str,
        name: &str,
        title: &str,
        branches: Vec<BranchSpec>,
    ) -> Result<TreeWriter<'a, W>, WriteError> {
        let dir_id = self.ensure_dir(dir)?;
        TreeWriter::new(Target::Updater(self), dir_id, name, title, branches)
    }

    /// Create a streaming [`RNTupleStream`] to append a Format 1.0 `ROOT::RNTuple` into directory `dir`
    /// (incrementing the key cycle if an RNTuple of the same name already exists).
    pub fn create_rntuple<'a>(
        &'a mut self,
        dir: &str,
        name: &str,
        schema: RNTupleSchema,
        options: RNTupleWriteOptions,
    ) -> Result<RNTupleStream<'a, W>, WriteError> {
        RNTupleAnchor::new(name, &schema.description).check()?;
        let dir_id = self.ensure_dir(dir)?;
        RNTupleStream::new(Target::Updater(self), dir_id, name, schema, options)
    }

    /// Finalize all updates in crash-safe commit order:
    /// 1. Write updated key lists for modified directories, merged `StreamerInfo` (if needed), and the new `TFree`
    ///    record (using pre-existing free space or appending past `fEND`, never overwriting live old metadata),
    ///    then flush and sync.
    /// 2. Patch modified `TDirectory` records (children before parents, top directory last) and the 100-byte
    ///    `TFile` header at offset 0 (commit point), then flush and sync.
    /// 3. Stamp negative-`Nbytes` GAP markers onto freed segments only after the header commit has synced, then
    ///    flush and sync again.
    /// 4. If a truncation callback is configured (as in [`Self::open`], [`Self::from_vec`], or
    ///    [`Self::with_truncate_fn`]) and dead free space sits in the trailing region of the file, crash-safely
    ///    compact trailing metadata into the dead gap, commit the lowered `fEND`, and truncate the file.
    pub fn finish(mut self) -> Result<W, WriteError> {
        if !self.any_mutated && !self.rewrite_streamer_info {
            self.io.flush()?;
            return Ok(self.io);
        }
        let begin = self.layout.begin;
        let mut dirs = std::mem::take(&mut self.dirs);
        let mut freed = std::mem::take(&mut self.freed);
        let mut written = Vec::new();

        for (id, node) in dirs.iter_mut().enumerate().rev() {
            if !node.dirty {
                continue;
            }
            let entry = &mut node.entry;
            let list = key_list(entry.label(), node.keys.iter().map(|k| k.raw.as_slice()))?;
            let placed = self.write_record(entry.label(), entry.seek_dir, 1, list.len(), &list)?;
            entry.seek_keys = placed.seek;
            entry.nbytes_keys = placed.nbytes as u32;
            freed.extend(node.old_keys);
            written.push(Movable {
                dir_id: Some(id),
                placed,
                obj_len: list.len(),
            });
        }

        let (mut seek_info, mut nbytes_info) = (self.header.seek_info, self.header.nbytes_info);
        if self.rewrite_streamer_info {
            let built_in = RawStreamerList::built_in(true);
            let infos = match self.existing_streamer.take() {
                Some(mut existing) => {
                    existing.merge_from(&built_in);
                    existing
                }
                None => built_in,
            };
            let list = infos.encode(self.layout.key_len(STREAMER_INFO_LABEL, begin)?);
            let placed = self.write_object(STREAMER_INFO_LABEL, begin, 1, &list)?;
            (seek_info, nbytes_info) = (placed.seek, placed.nbytes as u32);
            freed.extend(self.old_info);
            written.push(Movable {
                dir_id: None,
                placed,
                obj_len: list.len(),
            });
        }
        freed.extend(record_span(self.header.seek_free, self.header.nbytes_free));

        let file = dirs[0].entry.label();
        let (seek_free, end, gaps) = self.place_free_list(file, &freed);
        let mut commit = Commit {
            end,
            seek_free,
            nbytes_free: self.write_free_list(file, seek_free, end, &gaps)?,
            segments: gaps.len() + 1,
            seek_info,
            nbytes_info,
        };
        self.layout.pos = end;
        let changed = dirs.iter().rev().filter(|node| node.dirty);
        self.commit(changed.map(|node| &node.entry), &commit)?;

        // Now that the committed header no longer references freed spans, stamp them as negative-Nbytes GAPs.
        self.stamp_gaps(&gaps)?;
        self.flush_and_sync()?;

        if let Some(truncate) = self.truncate_fn {
            self.compact_tail(truncate, &mut dirs, &mut commit, &gaps, &written)?;
        }
        self.seek_to(commit.end)?;
        Ok(self.io)
    }

    /// Crash-safely compact trailing free space and truncate the underlying stream after the main header
    /// commit has synced.
    ///
    /// Walks backwards from `fEND` across free gaps and metadata just written by `finish` (`TFree`, key lists,
    /// `StreamerInfo`) to find the earliest trailing gap followed solely by free/metadata spans. If the relocated
    /// metadata fits strictly before the first live metadata record (zero overlap with the committed state), writes
    /// the relocated copies, commits the updated directory records and lowered `fEND`, and truncates the file.
    fn compact_tail(
        &mut self,
        truncate: fn(&mut W, u64) -> std::io::Result<()>,
        dirs: &mut [DirNode],
        commit: &mut Commit,
        gaps: &[Span],
        written: &[Movable],
    ) -> Result<(), WriteError> {
        let free_end = commit.seek_free + commit.nbytes_free as u64;
        // Walk state: current offset, remaining earlier gaps, and trailing metadata passed so far.
        let (mut at, mut before) = (commit.end, gaps);
        let (mut passed, mut passed_free, mut first_live) = (Vec::new(), false, commit.end);
        // Snapshot of the walk state at the earliest trailing gap encountered.
        let mut tail = None;
        loop {
            let ends_here =
                |movable: &&Movable| movable.placed.seek + movable.placed.nbytes as u64 == at;
            if let Some((gap, rest)) = before.split_last().filter(|(gap, _)| gap.1 + 1 == at) {
                (at, before) = (gap.0, rest);
                tail = Some((at, before, passed.len(), passed_free, first_live));
            } else if free_end == at {
                (at, first_live, passed_free) = (commit.seek_free, commit.seek_free, true);
            } else if let Some(movable) = written.iter().find(ends_here) {
                (at, first_live) = (movable.placed.seek, movable.placed.seek);
                passed.push(movable);
            } else {
                break;
            }
        }
        let Some((start, before, moving, free_moves, first_live)) = tail else {
            return Ok(());
        };

        // Pack key lists in their existing offset order, followed by StreamerInfo, then TFree.
        let mut moving = passed[..moving].to_vec();
        moving.sort_unstable_by_key(|m| (m.dir_id.is_none(), m.placed.seek));
        let file = dirs[0].entry.label();
        let owner = |movable: &Movable| match movable.dir_id {
            Some(id) => (dirs[id].entry.label(), dirs[id].entry.seek_dir),
            None => (STREAMER_INFO_LABEL, self.layout.begin),
        };
        let mut seek_free = start;
        let mut moves = Vec::with_capacity(moving.len());
        for movable in moving {
            let (label, pdir) = owner(movable);
            let Label { class, name, title } = label;
            let key_len = key_len_for(self.layout.large_key(seek_free, pdir), class, name, title);
            moves.push((movable, label, pdir, seek_free));
            let payload_len = movable.placed.nbytes - movable.placed.header.len();
            seek_free += (key_len + payload_len) as u64;
        }
        let mut gaps = before.to_vec();
        if !free_moves {
            gaps.push((commit.seek_free, free_end - 1));
        }
        let gaps = coalesce_gaps(gaps);
        let end = seek_free + self.free_record_len(file, seek_free, &gaps) as u64;
        if end >= commit.end || end > first_live {
            return Ok(());
        }

        let mut moved_dirs = Vec::with_capacity(moves.len());
        for (movable, label, pdir, seek) in moves {
            let Placed {
                seek: old,
                nbytes,
                header,
            } = &movable.placed;
            let payload = self.read_at(old + header.len() as u64, nbytes - header.len())?;
            let nbytes = self.write_record_to(seek, label, pdir, movable.obj_len, &payload)? as u32;
            match movable.dir_id {
                Some(id) => moved_dirs.push((id, seek, nbytes)),
                None => (commit.seek_info, commit.nbytes_info) = (seek, nbytes),
            }
        }
        commit.nbytes_free = self.write_free_list(file, seek_free, end, &gaps)?;
        (commit.end, commit.seek_free, commit.segments) = (end, seek_free, gaps.len() + 1);
        for &(id, seek, nbytes) in &moved_dirs {
            (dirs[id].entry.seek_keys, dirs[id].entry.nbytes_keys) = (seek, nbytes);
        }
        self.commit(moved_dirs.iter().map(|&(id, ..)| &dirs[id].entry), commit)?;

        // If the previous TFree record sat between live records, stamp it as a GAP now that the new header is synced.
        if !free_moves {
            self.stamp_gaps(&gaps)?;
        }
        truncate(&mut self.io, end)?;
        self.stream_pos = None;
        self.layout.pos = end;
        self.flush_and_sync()
    }

    /// Choose where to place the new `TFree` record: first-fit inside a pre-existing gap (exact fit or >= 4-byte
    /// remainder, verified to fixed point against the coalesced segment list), or appended at `fEND` (upgrading
    /// to 64-bit layout if appending crosses `large_file_threshold`).
    ///
    /// Returns `(seek_free, new_end, coalesced_gaps)`.
    fn place_free_list(&mut self, file: Label<'_>, freed: &[Span]) -> (u64, u64, Vec<Span>) {
        for (i, &(first, last)) in self.available_gaps.iter().enumerate() {
            let room = last - first + 1;
            // Compute the coalesced gap list and required TFree record length if `used` bytes are taken from gap `i`.
            let listing = |used: u64| {
                let mut gaps = self.available_gaps.clone();
                if used == room {
                    gaps.remove(i);
                } else {
                    gaps[i].0 += used;
                }
                gaps.extend_from_slice(freed);
                let gaps = coalesce_gaps(gaps);
                let need = self.free_record_len(file, first, &gaps) as u64;
                (gaps, need)
            };
            let (gaps, need) = listing(room);
            if need == room {
                return (first, self.layout.pos, gaps);
            }
            // The gap count (and therefore the TFree record length) converges within two iterations.
            let mut used = 0;
            for _ in 0..3 {
                let (gaps, need) = listing(used);
                if room < need + 4 {
                    break;
                }
                if need == used {
                    return (first, self.layout.pos, gaps);
                }
                used = need;
            }
        }

        let gaps = coalesce_gaps([&self.available_gaps, freed].concat());
        let nbytes = self.layout.appended_free_len(file, &gaps);
        (self.layout.pos, self.layout.pos + nbytes as u64, gaps)
    }

    /// Serialized byte length of a `TFree` record at `seek` listing `gaps`.
    fn free_record_len(&self, file: Label<'_>, seek: u64, gaps: &[Span]) -> usize {
        let is_large = self.layout.large_key(seek, self.layout.begin);
        key_len_for(is_large, file.class, file.name, file.title)
            + free_list_len(gaps, self.layout.is_large)
    }

    fn write_free_list(
        &mut self,
        file: Label<'_>,
        seek: u64,
        end: u64,
        gaps: &[Span],
    ) -> Result<usize, WriteError> {
        let list = free_list(gaps, end, self.layout.is_large)?;
        self.write_record_to(seek, file, self.layout.begin, list.len(), &list)
    }

    /// Write a key header and payload at offset `seek`, returning total bytes written (`nbytes`).
    fn write_record_to(
        &mut self,
        seek: u64,
        label: Label<'_>,
        pdir: u64,
        obj_len: usize,
        payload: &[u8],
    ) -> Result<usize, WriteError> {
        let Label { class, name, title } = label;
        let (is_large, dt) = (self.layout.large_key(seek, pdir), self.layout.dt);
        let nbytes = key_len_for(is_large, class, name, title) + payload.len();
        let header = key_header_for(
            is_large, nbytes, obj_len, seek, pdir, class, name, title, dt, 1,
        )?;
        self.write_record_at(seek, &header, payload)?;
        Ok(nbytes)
    }

    /// Commit written records crash-safely: sync pending data, patch modified `TDirectory` records,
    /// then overwrite the `TFile` header at offset 0 and sync again.
    fn commit<'a>(
        &mut self,
        changed: impl Iterator<Item = &'a DirEntry>,
        commit: &Commit,
    ) -> Result<(), WriteError> {
        self.flush_and_sync()?;
        for entry in changed {
            let record = entry.record(&self.layout)?;
            self.write_at(entry.record_at, &record)?;
        }
        let header = file_header_bytes(
            self.layout.is_large,
            (self.header.root_version() as i32).max(FILE_VERSION),
            self.header.begin as u32,
            commit.end,
            commit.seek_free,
            commit.nbytes_free as u32,
            commit.segments as u32,
            self.header.nbytes_name,
            match self.layout.setting {
                0 => self.header.compress as i32,
                setting => setting,
            },
            commit.seek_info,
            commit.nbytes_info,
            &self.header.uuid,
        )?;
        self.write_at(0, &header)?;
        self.flush_and_sync()
    }

    /// Stamp each free span (`>= 4` bytes) with its negated byte length as a ROOT GAP record header.
    fn stamp_gaps(&mut self, gaps: &[Span]) -> Result<(), WriteError> {
        for &(first, last) in gaps {
            // `coalesce_gaps` splits spans to fit within signed 32 bits (`i32::MAX`).
            let size = last - first + 1;
            if size >= 4 {
                self.write_at(first, &(-(size as i32)).to_be_bytes())?;
            }
        }
        Ok(())
    }
}

impl<W: Write + Seek> FileUpdater<W> {
    fn seek_to(&mut self, offset: u64) -> Result<(), WriteError> {
        if self.stream_pos != Some(offset) {
            self.io.seek(SeekFrom::Start(offset))?;
            self.stream_pos = Some(offset);
        }
        Ok(())
    }

    fn write_at(&mut self, offset: u64, bytes: &[u8]) -> Result<(), WriteError> {
        self.write_record_at(offset, bytes, &[])
    }

    fn write_record_at(
        &mut self,
        offset: u64,
        header: &[u8],
        payload: &[u8],
    ) -> Result<(), WriteError> {
        self.seek_to(offset)?;
        self.stream_pos = None;
        let total = header.len() + payload.len();
        if payload.is_empty() || total > COALESCE_WRITE_LIMIT {
            self.io.write_all(header)?;
            self.io.write_all(payload)?;
        } else {
            self.write_buf.clear();
            self.write_buf.extend_from_slice(header);
            self.write_buf.extend_from_slice(payload);
            self.io.write_all(&self.write_buf)?;
        }
        self.stream_pos = Some(offset + total as u64);
        Ok(())
    }

    fn flush_and_sync(&mut self) -> Result<(), WriteError> {
        self.io.flush()?;
        if let Some(sync) = self.sync_fn {
            sync(&mut self.io)?;
        }
        Ok(())
    }

    /// Return the highest existing cycle for `name` in `dir_id` (`0` if absent), or an error if `name` is a directory.
    fn latest_cycle(&self, dir_id: usize, name: &str) -> Result<u16, WriteError> {
        match self.dirs[dir_id].latest.get(name) {
            None => Ok(0),
            Some(&(cycle, false)) => Ok(cycle),
            Some((_, true)) => Err(invalid(format!(
                "object {name:?}: cannot overwrite existing TDirectory of the same name"
            ))),
        }
    }
}

impl<W: Write + Seek> RecordWriter for FileUpdater<W> {
    fn layout(&self) -> &Layout {
        &self.layout
    }

    /// Allocate space first-fit in a pre-existing gap (exact fit or >= 4-byte remainder for a GAP marker),
    /// otherwise append at `fEND`.
    fn place(
        &mut self,
        header_len: usize,
        header: &dyn Fn(u64) -> Result<Vec<u8>, WriteError>,
        payload: &[u8],
    ) -> Result<Placed, WriteError> {
        let nbytes = header_len + payload.len();
        let left_over = |&(first, last): &Span| (last - first + 1).checked_sub(nbytes as u64);
        let fits = |gap: &Span| left_over(gap).is_some_and(|left| left == 0 || left >= 4);
        let gap = self.available_gaps.iter().position(fits);
        let seek = gap.map_or(self.layout.pos, |i| self.available_gaps[i].0);
        let header = header(seek)?;
        self.write_record_at(seek, &header, payload)?;
        match gap {
            Some(i) if left_over(&self.available_gaps[i]) == Some(0) => {
                self.available_gaps.remove(i);
            }
            Some(i) => self.available_gaps[i].0 += nbytes as u64,
            None => self.layout.advance(nbytes),
        }
        self.any_mutated = true;
        Ok(Placed {
            seek,
            nbytes,
            header,
        })
    }

    fn dir_offset(&self, dir_id: usize) -> u64 {
        self.dirs[dir_id].entry.seek_dir
    }

    fn new_cycle(&self, dir_id: usize, _what: &str, name: &str) -> Result<u16, WriteError> {
        let cycle = self.latest_cycle(dir_id, name)?.saturating_add(1);
        if cycle > i16::MAX as u16 {
            return Err(invalid(format!(
                "object {name:?}: cycle number exceeds {}",
                i16::MAX
            )));
        }
        Ok(cycle)
    }

    /// Insert a key into `dir_id` matching ROOT's `TDirectoryFile::AppendKey` ordering
    /// (newest-first ahead of older cycles of the same name, otherwise appended at the end).
    fn list_key(&mut self, dir_id: usize, name: &str, header: Vec<u8>) {
        let node = &mut self.dirs[dir_id];
        let mut at = None;
        if node.latest.contains_key(name) {
            at = node.keys.iter().position(|listed| listed.key.name == name);
        }
        node.insert_key(at.unwrap_or(node.keys.len()), header);
    }

    fn describe(&mut self, object: &dyn StoredObject) {
        if self.rewrite_streamer_info {
            return;
        }
        let known = |(class, version)| {
            let infos = self.existing_streamer.as_ref();
            infos.is_some_and(|infos| infos.has_class(class, version))
        };
        self.rewrite_streamer_info = !object.classes().into_iter().all(known);
    }
}

/// Merge overlapping or directly adjacent inclusive `[first, last]` intervals into sorted disjoint spans.
fn merge_intervals(mut gaps: Vec<Span>) -> Vec<Span> {
    gaps.sort_unstable();
    let mut merged: Vec<Span> = Vec::with_capacity(gaps.len());
    for (first, last) in gaps {
        match merged.last_mut() {
            Some(prev) if first <= prev.1.saturating_add(1) => prev.1 = prev.1.max(last),
            _ => merged.push((first, last)),
        }
    }
    merged
}

/// Coalesce overlapping or adjacent inclusive `[first, last]` intervals into sorted disjoint chunks, splitting any
/// span larger than `i32::MAX` into chunks `<= i32::MAX` (never leaving a 1..3-byte trailing sliver that cannot
/// hold a 4-byte negative GAP marker).
fn coalesce_gaps(gaps: Vec<Span>) -> Vec<Span> {
    const MAX_GAP: u64 = i32::MAX as u64;
    let mut out = Vec::with_capacity(gaps.len());
    for (mut first, last) in merge_intervals(gaps) {
        while last - first >= MAX_GAP {
            let left_over = last - first + 1 - MAX_GAP;
            let chunk = if left_over < 4 { MAX_GAP - 4 } else { MAX_GAP };
            out.push((first, first + chunk - 1));
            first += chunk;
        }
        out.push((first, last));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor as IoCursor;
    use std::sync::{Arc, Mutex};

    #[test]
    fn coalesce_gaps_splits_over_i32_max_and_deduplicates_overlaps() {
        let max = i32::MAX as u64;

        // Exact i32::MAX stays one segment.
        assert_eq!(
            coalesce_gaps(vec![(100, 100 + max - 1)]),
            vec![(100, 100 + max - 1)]
        );

        // i32::MAX + 1..=4 splits into 2 chunks, both >= 4 and <= i32::MAX, disjoint and exact.
        for extra in 1..=6u64 {
            let start = 1_000u64;
            let end = start + max + extra - 1;
            let chunks = coalesce_gaps(vec![(start, end)]);
            assert_eq!(chunks.len(), 2, "extra={extra}");
            assert_eq!(chunks[0].0, start);
            assert_eq!(chunks[0].1 + 1, chunks[1].0);
            assert_eq!(chunks[1].1, end);
            for &(a, b) in &chunks {
                let sz = b - a + 1;
                assert!(
                    sz >= 4 && sz <= max,
                    "chunk size {sz} out of [4, {max}] for extra={extra}"
                );
            }
        }

        // Overlapping huge spans (each > 1.5 GiB, total > 3 GiB) merge and split cleanly with zero overlaps.
        let huge = coalesce_gaps(vec![
            (100, 100 + 2_000_000_000),
            (500, 500 + 2_500_000_000),
            (500 + 2_500_000_001, 500 + 3_000_000_000),
        ]);
        assert_eq!(huge.first().unwrap().0, 100);
        assert_eq!(huge.last().unwrap().1, 500 + 3_000_000_000);
        for w in huge.windows(2) {
            assert_eq!(
                w[0].1 + 1,
                w[1].0,
                "chunks must be contiguous and non-overlapping: {w:?}"
            );
        }
        for &(a, b) in &huge {
            let sz = b - a + 1;
            assert!(sz >= 4 && sz <= max);
        }
    }

    #[test]
    fn finish_invokes_sync_barriers_before_header_and_before_gap_stamping() {
        struct RecordingIo {
            inner: IoCursor<Vec<u8>>,
            events: Arc<Mutex<Vec<String>>>,
            orig_end: u64,
        }
        impl Read for RecordingIo {
            fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
                self.inner.read(buf)
            }
        }
        impl Write for RecordingIo {
            fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
                let pos = self.inner.position();
                let kind = if pos == 0 {
                    "header"
                } else if pos >= self.orig_end {
                    "append"
                } else if buf.len() == DIR_RECORD {
                    "dir"
                } else if buf.len() == 4 && i32::from_be_bytes(buf.try_into().unwrap()) < 0 {
                    "gap"
                } else {
                    "other"
                };
                self.events.lock().unwrap().push(kind.to_string());
                self.inner.write(buf)
            }
            fn flush(&mut self) -> std::io::Result<()> {
                self.inner.flush()
            }
        }
        impl Seek for RecordingIo {
            fn seek(&mut self, pos: SeekFrom) -> std::io::Result<u64> {
                self.inner.seek(pos)
            }
        }

        let opts = Options {
            uuid: Some([0x11; 16]),
            time: Some(1_795_700_525),
            ..Options::default()
        };
        let mut dir = super::super::Directory::new();
        dir.add_histogram(
            Histogram::new(
                super::super::HistogramClass::TH1D,
                "h1",
                "h1",
                super::super::Axis::Fixed {
                    bins: 2,
                    min: 0.0,
                    max: 2.0,
                },
            )
            .with_values(&[1.0, 2.0]),
        )
        .unwrap();
        let initial = dir.to_bytes("sync_order.root", &opts).unwrap();
        let orig_end = initial.len() as u64;

        let events = Arc::new(Mutex::new(Vec::new()));
        let rec = RecordingIo {
            inner: IoCursor::new(initial),
            events: Arc::clone(&events),
            orig_end,
        };
        let mut up = FileUpdater::new(rec, &opts).unwrap();
        up.sync_fn = Some(|io: &mut RecordingIo| {
            io.events.lock().unwrap().push("sync".to_string());
            Ok(())
        });
        up.add_parameter("", &Parameter::i32("p", 7)).unwrap();
        let _ = up.finish().unwrap();

        let log = events.lock().unwrap().clone();
        let syncs: Vec<usize> = log
            .iter()
            .enumerate()
            .filter_map(|(i, e)| (e == "sync").then_some(i))
            .collect();
        assert_eq!(syncs.len(), 3, "expected 3 sync barriers, got log: {log:?}");
        let header_idx = log
            .iter()
            .position(|e| e == "header")
            .expect("header write");
        let dir_idx = log.iter().position(|e| e == "dir").expect("dir write");
        let first_gap = log.iter().position(|e| e == "gap").expect("gap write");
        let last_append = log
            .iter()
            .rposition(|e| e == "append")
            .expect("append write");
        assert!(
            last_append < syncs[0],
            "all appends before barrier 1: {log:?}"
        );
        assert!(
            syncs[0] < dir_idx && dir_idx < header_idx,
            "dir then header after barrier 1: {log:?}"
        );
        assert!(header_idx < syncs[1], "header before barrier 2: {log:?}");
        assert!(
            syncs[1] < first_gap,
            "GAP stamping strictly after barrier 2: {log:?}"
        );
        assert!(
            first_gap < syncs[2],
            "final sync after GAP stamping: {log:?}"
        );
    }
}
