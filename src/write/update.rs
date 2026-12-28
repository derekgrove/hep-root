//! Safe `UPDATE` mode (`FileUpdater<W: Read + Write + Seek>`): validates an existing 32-bit or 64-bit ROOT file
//! before mutating any byte, preserves every untouched object record verbatim, appends new objects/trees/directories
//! at `fEND`, assigns `cycle = max_existing_cycle + 1` on same-name keys, merges any missing `TStreamerInfo`
//! records, marks replaced key-list / `StreamerInfo` / `TFree` regions as negative-`Nbytes` GAPs in both the file
//! and the new `TFree` list, and auto-upgrades to 64-bit layout if the file crosses `large_file_threshold`.

use std::collections::HashMap;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::Path;

use super::buf::Buf;
use super::compress::{self, Compression, RBlobSink};
use super::graph::{Graph, GraphClass};
use super::histogram::Histogram;
use super::objects::{Efficiency, Named, ObjString, Parameter, OBJ_STRING_TITLE};
use super::profile::Profile;
use super::streaming::{
    dir_record_for, file_header_bytes, key_header_for, key_len_for, split_dir_path, tfree_payload,
    BranchStreamState, RNTupleStream, RNTupleTarget, RawStreamerList, TreeTarget, TreeWriter,
    STREAMER_INFO_EXT,
};
use super::tree::{
    basket_header_with_cycle, basket_key_len, encode_tree_record, kind_leaf, validate_branch_specs,
    BranchKind, BranchRecordMeta, BranchSpec, Column, PlacedBasket, Tree,
};
use super::{
    check_key, check_name, checked_auto_flush, checked_threshold, datime, Options, WriteError,
    BEGIN, DEFAULT_BASKET_SIZE, DIR_RECORD, FILE_VERSION, MAX_FILE_SIZE, MAX_OBJECT_SIZE,
};
use crate::cursor::Cursor;
use crate::file::{object_from_raw, parse_header, parse_key, FileHeader, Key};

#[derive(Debug, Clone)]
struct ParsedDirRecord {
    version: u16,
    ctime: u32,
    nbytes_keys: u32,
    nbytes_name: u32,
    seek_dir: u64,
    seek_parent: u64,
    seek_keys: u64,
    uuid: [u8; 16],
}

fn parse_full_dir_record(bytes: &[u8], origin: u64) -> Result<ParsedDirRecord, WriteError> {
    let bad = |e: crate::Error| WriteError::Invalid(format!("malformed TDirectory record: {e}"));
    let mut c = Cursor::new(bytes, origin);
    let version = c.u16().map_err(bad)?;
    if version != 5 && version != 1005 {
        return Err(WriteError::Invalid(format!(
            "unsupported TDirectory version {version} for UPDATE mode (expected version 5 or 1005)"
        )));
    }
    let ctime = c.u32().map_err(bad)?;
    let _mtime = c.u32().map_err(bad)?;
    let nbytes_keys = c.u32().map_err(bad)?;
    let nbytes_name = c.u32().map_err(bad)?;
    let (seek_dir, seek_parent, seek_keys) = if version > 1000 {
        (
            c.u64().map_err(bad)?,
            c.u64().map_err(bad)?,
            c.u64().map_err(bad)?,
        )
    } else {
        (
            c.u32().map_err(bad)? as u64,
            c.u32().map_err(bad)? as u64,
            c.u32().map_err(bad)? as u64,
        )
    };
    let _uuid_ver = c.u16().map_err(bad)?;
    let uuid: [u8; 16] = c.bytes(16).map_err(bad)?.try_into().unwrap();
    Ok(ParsedDirRecord {
        version,
        ctime,
        nbytes_keys,
        nbytes_name,
        seek_dir,
        seek_parent,
        seek_keys,
        uuid,
    })
}

/// Parse a directory's on-disk key list, returning both parsed [`Key`]s and each entry's exact raw serialized bytes.
fn parse_raw_key_list(
    bytes: &[u8],
    origin: u64,
    expected_seek: u64,
) -> Result<(Vec<Key>, Vec<Vec<u8>>), WriteError> {
    const MIN_KEY_BYTES: usize = 29;
    let bad =
        |e: crate::Error| WriteError::Invalid(format!("malformed key list at byte {origin}: {e}"));
    let mut c = Cursor::new(bytes, origin);
    let list_key = parse_key(&mut c).map_err(bad)?;
    if list_key.seek_key != expected_seek || list_key.nbytes as usize != bytes.len() {
        return Err(WriteError::Invalid(format!(
            "key list header at byte {expected_seek} does not match directory metadata"
        )));
    }
    c.seek(list_key.key_len as usize).map_err(bad)?;
    let n = c.u32().map_err(bad)? as usize;
    if n > c.remaining() / MIN_KEY_BYTES {
        return Err(WriteError::Invalid(format!(
            "key list at byte {origin} claims {n} keys in {} remaining bytes",
            c.remaining()
        )));
    }
    let mut parsed = Vec::with_capacity(n);
    let mut raw = Vec::with_capacity(n);
    for _ in 0..n {
        let start = c.pos();
        let k = parse_key(&mut c).map_err(bad)?;
        let end = c.pos();
        parsed.push(k);
        raw.push(bytes[start..end].to_vec());
    }
    Ok((parsed, raw))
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

/// Threshold below which key header + payload are coalesced into a single `write_all` syscall.
const COALESCE_WRITE_LIMIT: usize = 256 * 1024;

fn spans_overlap(a: (u64, u64), b: (u64, u64)) -> bool {
    a.0 <= b.1 && b.0 <= a.1
}

fn build_key_index(keys: &[Key]) -> HashMap<String, (u16, bool)> {
    let mut idx: HashMap<String, (u16, bool)> = HashMap::with_capacity(keys.len());
    for k in keys {
        let is_dir = k.class_name.starts_with("TDirectory");
        match idx.get_mut(&k.name) {
            Some(entry) if k.cycle >= entry.0 => *entry = (k.cycle, is_dir),
            Some(_) => {}
            None => {
                idx.insert(k.name.clone(), (k.cycle, is_dir));
            }
        }
    }
    idx
}

struct UpdateDirNode {
    key_list_class: String,
    key_list_name: String,
    key_list_title: String,
    seek_dir: u64,
    seek_parent: u64,
    dir_record_offset: u64,
    nbytes_name: u32,
    ctime: u32,
    uuid: [u8; 16],
    old_seek_keys: u64,
    old_nbytes_keys: u32,
    new_seek_keys: u64,
    new_nbytes_keys: usize,
    parsed_keys: Vec<Key>,
    keys_raw: Vec<Vec<u8>>,
    /// Per-directory index mapping key name -> `(max_cycle, latest_is_dir)` for O(1) `next_cycle` lookup.
    key_index: HashMap<String, (u16, bool)>,
    children_loaded: HashMap<String, usize>,
    dirty: bool,
}

impl UpdateDirNode {
    /// Insert `(raw, key)` matching ROOT's `TDirectoryFile::AppendKey` (newest cycle placed before the first
    /// existing key of the same name; brand-new names appended in O(1)) and keep `key_index` synchronized.
    fn insert_key(&mut self, raw: Vec<u8>, key: Key) {
        let is_dir = key.class_name.starts_with("TDirectory");
        let existed = match self.key_index.get_mut(&key.name) {
            Some(entry) => {
                if key.cycle >= entry.0 {
                    *entry = (key.cycle, is_dir);
                }
                true
            }
            None => {
                self.key_index.insert(key.name.clone(), (key.cycle, is_dir));
                false
            }
        };
        if existed {
            if let Some(pos) = self.parsed_keys.iter().position(|k| k.name == key.name) {
                self.parsed_keys.insert(pos, key);
                self.keys_raw.insert(pos, raw);
                return;
            }
        }
        self.parsed_keys.push(key);
        self.keys_raw.push(raw);
    }

    /// Recompute `key_index` entry for `name` after deleting one or more cycles of `name`.
    fn refresh_index_for(&mut self, name: &str) {
        let mut best: Option<(u16, bool)> = None;
        for k in &self.parsed_keys {
            if k.name == name {
                let is_dir = k.class_name.starts_with("TDirectory");
                if best.is_none_or(|(c, _)| k.cycle >= c) {
                    best = Some((k.cycle, is_dir));
                }
            }
        }
        match best {
            Some(entry) => {
                self.key_index.insert(name.to_string(), entry);
            }
            None => {
                self.key_index.remove(name);
            }
        }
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
    stream_pos: Option<u64>,
    write_buf: Vec<u8>,
    file_name: String,
    file_title: String,
    orig_header: FileHeader,
    dt: u32,
    compression: Compression,
    setting: i32,
    basket_size: usize,
    large_file_threshold: u64,
    compression_threads: usize,
    auto_flush: i64,
    pos: u64,
    is_large: bool,
    /// Pre-existing free gaps (already free when the file was opened); safe to reuse before header commit.
    available_gaps: Vec<(u64, u64)>,
    /// Spans freed by `delete` / `replace_*` in this session; NEVER reused or stamped as GAPs before header commit.
    session_freed_gaps: Vec<(u64, u64)>,
    existing_streamer: Option<RawStreamerList>,
    rewrite_streamer_info: bool,
    any_mutated: bool,
    dirs: Vec<UpdateDirNode>,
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
        updater.sync_fn = Some(|f: &mut std::fs::File| f.sync_data());
        updater.truncate_fn = Some(|f: &mut std::fs::File, len: u64| f.set_len(len));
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
        updater.truncate_fn = Some(|c: &mut std::io::Cursor<Vec<u8>>, len: u64| {
            let target = usize::try_from(len).map_err(|_| {
                std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    "truncate length exceeds usize",
                )
            })?;
            c.get_mut().truncate(target);
            if c.position() > len {
                c.set_position(len);
            }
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
        let dt = datime(options.time.unwrap_or_else(|| {
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_secs())
        }))?;
        let setting = options.compression.effective_setting()?;
        let large_file_threshold = checked_threshold(options)?;
        let auto_flush = checked_auto_flush(options)?;
        let basket_size = if options.basket_size == 0 {
            DEFAULT_BASKET_SIZE
        } else {
            options.basket_size
        };

        let file_len = io.seek(SeekFrom::End(0))?;
        if file_len < BEGIN as u64 {
            return Err(WriteError::Invalid(format!(
                "file is {file_len} bytes; too short to be a valid ROOT file"
            )));
        }
        let head = read_exact_at(&mut io, 0, file_len.min(2048) as usize)?;
        let orig_header = parse_header(&head)
            .map_err(|e| WriteError::Invalid(format!("invalid ROOT header: {e}")))?;

        let signed_ver = orig_header.version as i32;
        if signed_ver <= 0 || orig_header.version >= 2_000_000 || orig_header.root_version() == 0 {
            return Err(WriteError::Invalid(format!(
                "invalid or corrupt ROOT file version {signed_ver}"
            )));
        }
        if orig_header.begin < BEGIN as u64 || orig_header.begin >= orig_header.end {
            return Err(WriteError::Invalid(format!(
                "invalid header bounds: begin={} end={}",
                orig_header.begin, orig_header.end
            )));
        }
        if orig_header.end != file_len {
            return Err(WriteError::Invalid(format!(
                "ROOT file is truncated or not cleanly closed: header fEND is {}, but file has {file_len} bytes",
                orig_header.end
            )));
        }
        if orig_header.seek_free == 0 || orig_header.nbytes_free == 0 {
            return Err(WriteError::Invalid(
                "ROOT file appears unclosed (header fSeekFree or fNbytesFree is zero)".into(),
            ));
        }
        if (orig_header.seek_info == 0) != (orig_header.nbytes_info == 0) {
            return Err(WriteError::Invalid(
                "mismatched header StreamerInfo offset/length (one is zero and the other is non-zero)".into(),
            ));
        }
        if orig_header
            .seek_free
            .checked_add(orig_header.nbytes_free as u64)
            .is_none_or(|e| e > orig_header.end || orig_header.seek_free < orig_header.begin)
        {
            return Err(WriteError::Invalid(
                "header TFree span runs outside the file".into(),
            ));
        }
        if orig_header.seek_info != 0
            && orig_header
                .seek_info
                .checked_add(orig_header.nbytes_info as u64)
                .is_none_or(|e| e > orig_header.end || orig_header.seek_info < orig_header.begin)
        {
            return Err(WriteError::Invalid(
                "header StreamerInfo span runs outside the file".into(),
            ));
        }

        // Read and validate top TFile key + TDirectory record.
        let top_dir_offset = orig_header
            .begin
            .checked_add(orig_header.nbytes_name as u64)
            .ok_or_else(|| WriteError::Invalid("top directory offset overflow".into()))?;
        if top_dir_offset
            .checked_add(DIR_RECORD as u64)
            .is_none_or(|e| e > orig_header.end)
        {
            return Err(WriteError::Invalid(
                "top directory record runs past fEND".into(),
            ));
        }
        let top_span_len = orig_header.nbytes_name as usize + DIR_RECORD;
        let top_bytes = read_exact_at(&mut io, orig_header.begin, top_span_len)?;
        let top_key = parse_key(&mut Cursor::new(&top_bytes, orig_header.begin))
            .map_err(|e| WriteError::Invalid(format!("invalid top TFile key: {e}")))?;
        if top_key.seek_key != orig_header.begin {
            return Err(WriteError::Invalid(
                "top TFile key seek does not match fBEGIN".into(),
            ));
        }
        let top_dir = parse_full_dir_record(
            &top_bytes[orig_header.nbytes_name as usize..],
            top_dir_offset,
        )?;
        if top_dir.seek_dir != orig_header.begin {
            return Err(WriteError::Invalid(
                "top TDirectory fSeekDir does not match fBEGIN".into(),
            ));
        }
        if (top_dir.seek_keys == 0) != (top_dir.nbytes_keys == 0) {
            return Err(WriteError::Invalid(
                "mismatched top TDirectory key list offset/length (one is zero and the other is non-zero)".into(),
            ));
        }
        if top_dir.nbytes_keys > 0
            && top_dir
                .seek_keys
                .checked_add(top_dir.nbytes_keys as u64)
                .is_none_or(|e| e > orig_header.end || top_dir.seek_keys < orig_header.begin)
        {
            return Err(WriteError::Invalid(
                "top directory key list runs outside the file".into(),
            ));
        }

        // Read top directory key list.
        let (top_parsed, top_raw) = if top_dir.nbytes_keys > 0 && top_dir.seek_keys > 0 {
            let list_bytes =
                read_exact_at(&mut io, top_dir.seek_keys, top_dir.nbytes_keys as usize)?;
            parse_raw_key_list(&list_bytes, top_dir.seek_keys, top_dir.seek_keys)?
        } else {
            (Vec::new(), Vec::new())
        };

        // Read and validate existing TFree segments.
        let mut existing_gaps = Vec::new();
        {
            let free_raw = read_exact_at(
                &mut io,
                orig_header.seek_free,
                orig_header.nbytes_free as usize,
            )?;
            let mut fc = Cursor::new(&free_raw, orig_header.seek_free);
            let fkey = parse_key(&mut fc)
                .map_err(|e| WriteError::Invalid(format!("invalid TFree key: {e}")))?;
            if fkey.seek_key != orig_header.seek_free
                || fkey.nbytes as usize != free_raw.len()
                || fkey.key_len as usize > free_raw.len()
            {
                return Err(WriteError::Invalid(
                    "TFree key header does not match file header".into(),
                ));
            }
            let obj_end = (fkey.key_len as usize)
                .checked_add(fkey.obj_len as usize)
                .filter(|&e| e <= free_raw.len())
                .ok_or_else(|| WriteError::Invalid("TFree payload runs past key".into()))?;
            fc.seek(fkey.key_len as usize)
                .map_err(|e| WriteError::Invalid(format!("invalid TFree payload: {e}")))?;
            while fc.pos() < obj_end {
                let fver = fc
                    .i16()
                    .map_err(|e| WriteError::Invalid(format!("truncated TFree segment: {e}")))?;
                let (first, last) = if fver > 1000 {
                    (
                        fc.i64().map_err(|e| {
                            WriteError::Invalid(format!("truncated 64-bit TFree segment: {e}"))
                        })?,
                        fc.i64().map_err(|e| {
                            WriteError::Invalid(format!("truncated 64-bit TFree segment: {e}"))
                        })?,
                    )
                } else {
                    (
                        fc.i32().map_err(|e| {
                            WriteError::Invalid(format!("truncated 32-bit TFree segment: {e}"))
                        })? as i64,
                        fc.i32().map_err(|e| {
                            WriteError::Invalid(format!("truncated 32-bit TFree segment: {e}"))
                        })? as i64,
                    )
                };
                if first < 0 || last < first {
                    return Err(WriteError::Invalid(format!(
                        "invalid TFree segment [{first}, {last}]"
                    )));
                }
                let (first_u, last_u) = (first as u64, last as u64);
                if last_u < orig_header.end {
                    if first_u < orig_header.begin {
                        return Err(WriteError::Invalid(format!(
                            "TFree gap [{first_u}, {last_u}] precedes fBEGIN"
                        )));
                    }
                    existing_gaps.push((first_u, last_u));
                } else if first_u < orig_header.end {
                    return Err(WriteError::Invalid(format!(
                        "TFree segment [{first_u}, {last_u}] straddles fEND ({})",
                        orig_header.end
                    )));
                }
            }
        }

        // Normalize pre-existing gaps and ensure none overlap live metadata or top-level keys before we ever reuse them.
        let available_gaps = merge_intervals(existing_gaps);
        if !available_gaps.is_empty() {
            let mut live_spans = vec![
                (orig_header.begin, top_dir_offset + DIR_RECORD as u64 - 1),
                (
                    orig_header.seek_free,
                    orig_header.seek_free + orig_header.nbytes_free as u64 - 1,
                ),
            ];
            if orig_header.seek_info > 0 && orig_header.nbytes_info > 0 {
                live_spans.push((
                    orig_header.seek_info,
                    orig_header.seek_info + orig_header.nbytes_info as u64 - 1,
                ));
            }
            if top_dir.seek_keys > 0 && top_dir.nbytes_keys > 0 {
                live_spans.push((
                    top_dir.seek_keys,
                    top_dir.seek_keys + top_dir.nbytes_keys as u64 - 1,
                ));
            }
            for k in &top_parsed {
                if k.nbytes > 0 {
                    if let Some(end_incl) = k.seek_key.checked_add(k.nbytes as u64 - 1) {
                        live_spans.push((k.seek_key, end_incl));
                    }
                }
            }
            for &gap in &available_gaps {
                if live_spans.iter().any(|&live| spans_overlap(gap, live)) {
                    return Err(WriteError::Invalid(format!(
                        "TFree gap [{}, {}] overlaps live file metadata or object",
                        gap.0, gap.1
                    )));
                }
            }
        }

        // Read and validate existing StreamerInfo.
        let existing_streamer = if orig_header.seek_info != 0 && orig_header.nbytes_info != 0 {
            let si_raw = read_exact_at(
                &mut io,
                orig_header.seek_info,
                orig_header.nbytes_info as usize,
            )?;
            let si_key = parse_key(&mut Cursor::new(&si_raw, orig_header.seek_info))
                .map_err(|e| WriteError::Invalid(format!("invalid StreamerInfo key: {e}")))?;
            if si_key.seek_key != orig_header.seek_info {
                return Err(WriteError::Invalid(
                    "StreamerInfo key seek does not match header".into(),
                ));
            }
            let (obj, origin) = object_from_raw(&si_key, &si_raw)
                .map_err(|e| WriteError::Invalid(format!("corrupted StreamerInfo record: {e}")))?;
            Some(RawStreamerList::parse(&obj, origin as usize)?)
        } else {
            None
        };

        let pos = orig_header.end;
        let is_large = orig_header.large() || pos >= large_file_threshold;
        io.seek(SeekFrom::Start(pos))?;

        let top_index = build_key_index(&top_parsed);
        let root_node = UpdateDirNode {
            key_list_class: "TFile".to_string(),
            key_list_name: top_key.name.clone(),
            key_list_title: top_key.title.clone(),
            seek_dir: orig_header.begin,
            seek_parent: 0,
            dir_record_offset: top_dir_offset,
            nbytes_name: top_dir.nbytes_name,
            ctime: top_dir.ctime,
            uuid: top_dir.uuid,
            old_seek_keys: top_dir.seek_keys,
            old_nbytes_keys: top_dir.nbytes_keys,
            new_seek_keys: top_dir.seek_keys,
            new_nbytes_keys: top_dir.nbytes_keys as usize,
            parsed_keys: top_parsed,
            keys_raw: top_raw,
            key_index: top_index,
            children_loaded: HashMap::new(),
            dirty: false,
        };
        let _ = top_dir.version;

        Ok(FileUpdater {
            io,
            sync_fn: None,
            truncate_fn: None,
            stream_pos: Some(pos),
            write_buf: Vec::new(),
            file_name: top_key.name,
            file_title: top_key.title,
            orig_header,
            dt,
            compression: options.compression,
            setting,
            basket_size,
            large_file_threshold,
            compression_threads: options.compression_threads,
            auto_flush,
            pos,
            is_large,
            available_gaps,
            session_freed_gaps: Vec::new(),
            existing_streamer,
            rewrite_streamer_info: false,
            any_mutated: false,
            dirs: vec![root_node],
        })
    }

    /// Ensure directory `path` exists (reusing existing subdirectories and creating any missing ones).
    pub fn mkdir(&mut self, path: &str) -> Result<(), WriteError> {
        self.ensure_dir(path)?;
        Ok(())
    }

    fn load_existing_subdir(
        &mut self,
        parent_id: usize,
        comp: &str,
        key: &Key,
    ) -> Result<usize, WriteError> {
        if !key.class_name.starts_with("TDirectory") {
            return Err(WriteError::Invalid(format!(
                "directory {comp:?}: existing key of that name is a {}, not a TDirectory",
                key.class_name
            )));
        }
        if key
            .seek_key
            .checked_add(key.nbytes as u64)
            .is_none_or(|e| e > self.orig_header.end)
        {
            return Err(WriteError::Invalid(format!(
                "directory {comp:?}: TDirectory record runs past end of file"
            )));
        }
        self.stream_pos = None;
        let dir_raw = read_exact_at(&mut self.io, key.seek_key, key.nbytes as usize)?;
        let (obj, origin) = object_from_raw(key, &dir_raw).map_err(|e| {
            WriteError::Invalid(format!(
                "directory {comp:?}: corrupted TDirectory record: {e}"
            ))
        })?;
        let dir_rec_offset = key.seek_key + origin;
        let parsed_dir = parse_full_dir_record(&obj, dir_rec_offset)?;
        if (parsed_dir.seek_keys == 0) != (parsed_dir.nbytes_keys == 0) {
            return Err(WriteError::Invalid(format!(
                "directory {comp:?}: mismatched key list offset/length"
            )));
        }
        if parsed_dir.nbytes_keys > 0
            && parsed_dir
                .seek_keys
                .checked_add(parsed_dir.nbytes_keys as u64)
                .is_none_or(|e| e > self.orig_header.end)
        {
            return Err(WriteError::Invalid(format!(
                "directory {comp:?}: key list runs past end of file"
            )));
        }
        let (parsed_keys, keys_raw) = if parsed_dir.nbytes_keys > 0 && parsed_dir.seek_keys > 0 {
            let kl_bytes = read_exact_at(
                &mut self.io,
                parsed_dir.seek_keys,
                parsed_dir.nbytes_keys as usize,
            )?;
            parse_raw_key_list(&kl_bytes, parsed_dir.seek_keys, parsed_dir.seek_keys)?
        } else {
            (Vec::new(), Vec::new())
        };
        // Also verify none of our pre-existing reusable gaps overlap this subdirectory's live metadata or keys.
        if !self.available_gaps.is_empty() {
            let mut live_spans = Vec::new();
            if parsed_dir.seek_keys > 0 && parsed_dir.nbytes_keys > 0 {
                live_spans.push((
                    parsed_dir.seek_keys,
                    parsed_dir.seek_keys + parsed_dir.nbytes_keys as u64 - 1,
                ));
            }
            for k in &parsed_keys {
                if k.nbytes > 0 {
                    if let Some(end_incl) = k.seek_key.checked_add(k.nbytes as u64 - 1) {
                        live_spans.push((k.seek_key, end_incl));
                    }
                }
            }
            for &gap in &self.available_gaps {
                if live_spans.iter().any(|&live| spans_overlap(gap, live)) {
                    return Err(WriteError::Invalid(format!(
                        "directory {comp:?}: TFree gap [{}, {}] overlaps live subdirectory record",
                        gap.0, gap.1
                    )));
                }
            }
        }
        let key_index = build_key_index(&parsed_keys);
        let new_id = self.dirs.len();
        self.dirs.push(UpdateDirNode {
            key_list_class: "TDirectory".to_string(),
            key_list_name: key.name.clone(),
            key_list_title: key.title.clone(),
            seek_dir: parsed_dir.seek_dir,
            seek_parent: parsed_dir.seek_parent,
            dir_record_offset: dir_rec_offset,
            nbytes_name: parsed_dir.nbytes_name,
            ctime: parsed_dir.ctime,
            uuid: parsed_dir.uuid,
            old_seek_keys: parsed_dir.seek_keys,
            old_nbytes_keys: parsed_dir.nbytes_keys,
            new_seek_keys: parsed_dir.seek_keys,
            new_nbytes_keys: parsed_dir.nbytes_keys as usize,
            parsed_keys,
            keys_raw,
            key_index,
            children_loaded: HashMap::new(),
            dirty: false,
        });
        self.dirs[parent_id]
            .children_loaded
            .insert(comp.to_string(), new_id);
        Ok(new_id)
    }

    /// Resolve an existing directory path without creating any missing subdirectories.
    fn resolve_existing_dir(&mut self, path: &str) -> Result<Option<usize>, WriteError> {
        let parts = split_dir_path(path)?;
        let mut cur = 0usize;
        for comp in parts {
            if let Some(&child) = self.dirs[cur].children_loaded.get(comp) {
                cur = child;
                continue;
            }
            let existing = match self.dirs[cur].key_index.get(comp) {
                None => return Ok(None),
                Some(&(_, false)) => {
                    let cls = self.dirs[cur]
                        .parsed_keys
                        .iter()
                        .filter(|k| k.name == comp)
                        .max_by_key(|k| k.cycle)
                        .map_or("unknown", |k| k.class_name.as_str());
                    return Err(WriteError::Invalid(format!(
                        "directory {comp:?}: existing key of that name is a {cls}, not a TDirectory"
                    )));
                }
                Some(&(_, true)) => self.dirs[cur]
                    .parsed_keys
                    .iter()
                    .filter(|k| k.name == comp)
                    .max_by_key(|k| k.cycle)
                    .cloned(),
            };
            let Some(key) = existing else {
                return Ok(None);
            };
            cur = self.load_existing_subdir(cur, comp, &key)?;
        }
        Ok(Some(cur))
    }

    fn ensure_dir(&mut self, path: &str) -> Result<usize, WriteError> {
        let parts = split_dir_path(path)?;
        let mut cur = 0usize;
        for comp in parts {
            if let Some(&child) = self.dirs[cur].children_loaded.get(comp) {
                cur = child;
                continue;
            }
            // Check O(1) key_index first to avoid scanning parsed_keys for brand-new subdirectories.
            let existing = match self.dirs[cur].key_index.get(comp) {
                None => None,
                Some(&(_, false)) => {
                    let cls = self.dirs[cur]
                        .parsed_keys
                        .iter()
                        .filter(|k| k.name == comp)
                        .max_by_key(|k| k.cycle)
                        .map_or("unknown", |k| k.class_name.as_str());
                    return Err(WriteError::Invalid(format!(
                        "directory {comp:?}: existing key of that name is a {cls}, not a TDirectory"
                    )));
                }
                Some(&(_, true)) => self.dirs[cur]
                    .parsed_keys
                    .iter()
                    .filter(|k| k.name == comp)
                    .max_by_key(|k| k.cycle)
                    .cloned(),
            };
            if let Some(key) = existing {
                cur = self.load_existing_subdir(cur, comp, &key)?;
            } else {
                // Create brand-new subdirectory (reusing pre-existing free gap or appending at self.pos).
                check_key("TDirectory", comp, comp)?;
                let parent_seek = self.dirs[cur].seek_dir;
                let key_is_large = self.use_large_key(self.pos, parent_seek);
                let kl = key_len_for(key_is_large, "TDirectory", comp, comp);
                if kl > i16::MAX as usize {
                    return Err(WriteError::Invalid(format!(
                        "directory {comp:?}: key header exceeds {}",
                        i16::MAX
                    )));
                }
                let total = kl + DIR_RECORD;
                let (at, gap_idx) = self.plan_alloc(total);
                debug_assert_eq!(key_is_large, self.use_large_key(at, parent_seek));
                let h = key_header_for(
                    key_is_large,
                    total,
                    DIR_RECORD,
                    at,
                    parent_seek,
                    "TDirectory",
                    comp,
                    comp,
                    self.dt,
                    1,
                )?;
                let zero_dir = [0u8; DIR_RECORD];
                self.write_record_at(at, &h, &zero_dir)?;
                self.commit_alloc(total, gap_idx);

                let key_struct = Key {
                    nbytes: total as u32,
                    version: if key_is_large { 1004 } else { 4 },
                    obj_len: DIR_RECORD as u32,
                    datime: self.dt,
                    key_len: kl as u16,
                    cycle: 1,
                    seek_key: at,
                    seek_pdir: parent_seek,
                    class_name: "TDirectory".to_string(),
                    name: comp.to_string(),
                    title: comp.to_string(),
                };
                let new_id = self.dirs.len();
                self.dirs.push(UpdateDirNode {
                    key_list_class: "TDirectory".to_string(),
                    key_list_name: comp.to_string(),
                    key_list_title: comp.to_string(),
                    seek_dir: at,
                    seek_parent: parent_seek,
                    dir_record_offset: at + kl as u64,
                    nbytes_name: kl as u32,
                    ctime: self.dt,
                    uuid: self.orig_header.uuid,
                    old_seek_keys: 0,
                    old_nbytes_keys: 0,
                    new_seek_keys: 0,
                    new_nbytes_keys: 0,
                    parsed_keys: Vec::new(),
                    keys_raw: Vec::new(),
                    key_index: HashMap::new(),
                    children_loaded: HashMap::new(),
                    dirty: true,
                });
                self.dirs[cur].insert_key(h, key_struct);
                self.dirs[cur]
                    .children_loaded
                    .insert(comp.to_string(), new_id);
                self.dirs[cur].dirty = true;
                self.any_mutated = true;
                cur = new_id;
            }
        }
        Ok(cur)
    }

    fn ensure_streamer_classes(&mut self, required: &[(&str, i32)]) {
        if self.rewrite_streamer_info {
            return;
        }
        let missing = match &self.existing_streamer {
            None => true,
            Some(si) => required.iter().any(|&(cls, ver)| !si.has_class(cls, ver)),
        };
        if missing {
            self.rewrite_streamer_info = true;
        }
    }

    fn ensure_histogram_streamers(&mut self, h: &Histogram) {
        let mut req: Vec<(&str, i32)> = vec![
            (h.class.name(), h.class.version() as i32),
            ("TH1", 8),
            ("TAxis", 10),
            ("TAttAxis", 4),
            ("TAttLine", 2),
            ("TAttFill", 2),
            ("TAttMarker", 3),
            ("TNamed", 1),
            ("TObject", 1),
            ("TList", 5),
        ];
        match h.class.dimension() {
            2 => req.push(("TH2", 5)),
            3 => {
                req.push(("TH3", 6));
                req.push(("TAtt3D", 1));
            }
            _ => {}
        }
        if h.labels.iter().any(|l| !l.is_empty()) {
            req.push(("THashList", 0));
            req.push(("TObjString", 1));
        }
        self.ensure_streamer_classes(&req);
    }

    /// Add a histogram to `dir`; if a non-directory key of the same name already exists in `dir`, it receives
    /// `cycle = max_existing_cycle + 1`.
    pub fn add_histogram(&mut self, dir: &str, histogram: &Histogram) -> Result<(), WriteError> {
        histogram.check()?;
        let dir_id = self.ensure_dir(dir)?;
        let cycle = self.next_cycle(dir_id, &histogram.name)?;
        let (is_large, kl, pdir) = self.next_object_key_info(
            dir_id,
            histogram.class.name(),
            &histogram.name,
            &histogram.title,
        )?;
        let record = histogram.record(kl);
        self.write_object_in_dir(
            dir_id,
            is_large,
            histogram.class.name(),
            &histogram.name,
            &histogram.title,
            pdir,
            cycle,
            &record,
        )?;
        self.ensure_histogram_streamers(histogram);
        Ok(())
    }

    /// Add a profile (`TProfile`, `TProfile2D`, or `TProfile3D`) to `dir` (bumping cycle if name already exists).
    pub fn add_profile(&mut self, dir: &str, profile: &Profile) -> Result<(), WriteError> {
        profile.check()?;
        let dir_id = self.ensure_dir(dir)?;
        let h = &profile.histogram;
        let cycle = self.next_cycle(dir_id, &h.name)?;
        let (is_large, kl, pdir) =
            self.next_object_key_info(dir_id, profile.class_name(), &h.name, &h.title)?;
        let record = profile.record(kl);
        self.write_object_in_dir(
            dir_id,
            is_large,
            profile.class_name(),
            &h.name,
            &h.title,
            pdir,
            cycle,
            &record,
        )?;
        self.ensure_histogram_streamers(h);
        let ver = match h.class.dimension() {
            3 | 2 => 8,
            _ => 7,
        };
        self.ensure_streamer_classes(&[(profile.class_name(), ver)]);
        Ok(())
    }

    /// Add a graph to `dir` (bumping cycle if name already exists).
    pub fn add_graph(&mut self, dir: &str, graph: &Graph) -> Result<(), WriteError> {
        graph.check()?;
        let dir_id = self.ensure_dir(dir)?;
        let cycle = self.next_cycle(dir_id, &graph.name)?;
        let (is_large, kl, pdir) =
            self.next_object_key_info(dir_id, graph.class.name(), &graph.name, &graph.title)?;
        let record = graph.record(kl);
        self.write_object_in_dir(
            dir_id,
            is_large,
            graph.class.name(),
            &graph.name,
            &graph.title,
            pdir,
            cycle,
            &record,
        )?;
        let mut req = vec![("TGraph", 5), ("TNamed", 1), ("TObject", 1), ("TList", 5)];
        match graph.class {
            GraphClass::TGraph => {}
            GraphClass::TGraphErrors => req.push(("TGraphErrors", 3)),
            GraphClass::TGraphAsymmErrors => req.push(("TGraphAsymmErrors", 3)),
        }
        self.ensure_streamer_classes(&req);
        Ok(())
    }

    /// Add a `TEfficiency` to `dir` (bumping cycle if name already exists).
    pub fn add_efficiency(&mut self, dir: &str, efficiency: &Efficiency) -> Result<(), WriteError> {
        efficiency.check()?;
        let dir_id = self.ensure_dir(dir)?;
        let cycle = self.next_cycle(dir_id, &efficiency.name)?;
        let (is_large, kl, pdir) =
            self.next_object_key_info(dir_id, "TEfficiency", &efficiency.name, &efficiency.title)?;
        let record = efficiency.record(kl);
        self.write_object_in_dir(
            dir_id,
            is_large,
            "TEfficiency",
            &efficiency.name,
            &efficiency.title,
            pdir,
            cycle,
            &record,
        )?;
        self.ensure_histogram_streamers(&efficiency.passed);
        self.ensure_histogram_streamers(&efficiency.total);
        self.ensure_streamer_classes(&[("TEfficiency", 2)]);
        Ok(())
    }

    /// Add a `TParameter<T>` to `dir` (bumping cycle if name already exists).
    pub fn add_parameter(&mut self, dir: &str, parameter: &Parameter) -> Result<(), WriteError> {
        parameter.check()?;
        let dir_id = self.ensure_dir(dir)?;
        let cycle = self.next_cycle(dir_id, &parameter.name)?;
        let class = parameter.class_name();
        let (is_large, _kl, pdir) =
            self.next_object_key_info(dir_id, class, &parameter.name, "")?;
        let record = parameter.record();
        self.write_object_in_dir(
            dir_id,
            is_large,
            class,
            &parameter.name,
            "",
            pdir,
            cycle,
            &record,
        )?;
        self.ensure_streamer_classes(&[(class, 2), ("TObject", 1)]);
        Ok(())
    }

    /// Add a `TObjString` under key `name` in `dir` (bumping cycle if name already exists).
    pub fn add_obj_string(
        &mut self,
        dir: &str,
        name: &str,
        obj: &ObjString,
    ) -> Result<(), WriteError> {
        obj.check(name)?;
        let dir_id = self.ensure_dir(dir)?;
        let cycle = self.next_cycle(dir_id, name)?;
        let (is_large, _kl, pdir) =
            self.next_object_key_info(dir_id, "TObjString", name, OBJ_STRING_TITLE)?;
        let record = obj.record();
        self.write_object_in_dir(
            dir_id,
            is_large,
            "TObjString",
            name,
            OBJ_STRING_TITLE,
            pdir,
            cycle,
            &record,
        )?;
        self.ensure_streamer_classes(&[("TObjString", 1), ("TObject", 1)]);
        Ok(())
    }

    /// Add a `TNamed` to `dir` (bumping cycle if name already exists).
    pub fn add_named(&mut self, dir: &str, named: &Named) -> Result<(), WriteError> {
        named.check()?;
        let dir_id = self.ensure_dir(dir)?;
        let cycle = self.next_cycle(dir_id, &named.name)?;
        let (is_large, _kl, pdir) =
            self.next_object_key_info(dir_id, "TNamed", &named.name, &named.title)?;
        let record = named.record();
        self.write_object_in_dir(
            dir_id,
            is_large,
            "TNamed",
            &named.name,
            &named.title,
            pdir,
            cycle,
            &record,
        )?;
        self.ensure_streamer_classes(&[("TNamed", 1), ("TObject", 1)]);
        Ok(())
    }

    /// Delete matching key(s) named `name` in directory `dir` according to `cycle`, returning the number of
    /// removed keys (`0` if `dir` or a matching key does not exist).
    ///
    /// Performs key-level deletion matching ROOT's `TDirectory::Delete`:
    /// - Removes matching key entries from the directory's key list and marks their on-disk `TKey` spans
    ///   `[seek_key, seek_key + nbytes - 1]` as session-freed gaps (never reused or overwritten with GAP
    ///   markers until after the header commit in [`Self::finish`], preserving C8 crash safety).
    /// - Refuses deleting non-empty subdirectories with [`WriteError::Invalid`]. Deleting an empty
    ///   subdirectory frees both its `TDirectory` record and its key-list record.
    /// - For `TTree` / `ROOT::RNTuple` keys, deletes the top-level key record itself (out-of-band `TBasket`
    ///   and `RBlob` payload spans are not parsed or reclaimed).
    pub fn delete(&mut self, dir: &str, name: &str, cycle: CycleSpec) -> Result<usize, WriteError> {
        check_name(name, "key")?;
        let Some(dir_id) = self.resolve_existing_dir(dir)? else {
            return Ok(0);
        };

        let matched_indices: Vec<usize> = match cycle {
            CycleSpec::All => self.dirs[dir_id]
                .parsed_keys
                .iter()
                .enumerate()
                .filter_map(|(i, k)| (k.name == name).then_some(i))
                .collect(),
            CycleSpec::Latest => {
                let max_cycle = self.dirs[dir_id]
                    .parsed_keys
                    .iter()
                    .filter(|k| k.name == name)
                    .map(|k| k.cycle)
                    .max();
                match max_cycle {
                    Some(mc) => self.dirs[dir_id]
                        .parsed_keys
                        .iter()
                        .position(|k| k.name == name && k.cycle == mc)
                        .into_iter()
                        .collect(),
                    None => Vec::new(),
                }
            }
            CycleSpec::Exact(c) => self.dirs[dir_id]
                .parsed_keys
                .iter()
                .enumerate()
                .filter_map(|(i, k)| (k.name == name && k.cycle == c).then_some(i))
                .collect(),
        };

        if matched_indices.is_empty() {
            return Ok(0);
        }

        // Validate every matched TDirectory key is empty BEFORE mutating any state.
        let mut deleted_child_ids: Vec<usize> = Vec::new();
        for &idx in &matched_indices {
            let k = self.dirs[dir_id].parsed_keys[idx].clone();
            if k.class_name.starts_with("TDirectory") {
                let loaded_id = self.dirs[dir_id]
                    .children_loaded
                    .get(name)
                    .copied()
                    .filter(|&cid| self.dirs[cid].seek_dir == k.seek_key);
                let cid = match loaded_id {
                    Some(cid) => cid,
                    None => self.load_existing_subdir(dir_id, name, &k)?,
                };
                if !self.dirs[cid].parsed_keys.is_empty() {
                    return Err(WriteError::Invalid(format!(
                        "cannot delete non-empty directory {name:?} ({} keys remaining)",
                        self.dirs[cid].parsed_keys.len()
                    )));
                }
                if !deleted_child_ids.contains(&cid) {
                    deleted_child_ids.push(cid);
                }
            }
        }

        // Detach any deleted empty subdirectory nodes and free their old key-list spans.
        for &cid in &deleted_child_ids {
            if self.dirs[cid].old_seek_keys > 0 && self.dirs[cid].old_nbytes_keys > 0 {
                let first = self.dirs[cid].old_seek_keys;
                let last = first + self.dirs[cid].old_nbytes_keys as u64 - 1;
                self.session_freed_gaps.push((first, last));
                self.dirs[cid].old_seek_keys = 0;
                self.dirs[cid].old_nbytes_keys = 0;
            }
            self.dirs[cid].dirty = false;
        }
        if self.dirs[dir_id]
            .children_loaded
            .get(name)
            .is_some_and(|cid| deleted_child_ids.contains(cid))
        {
            self.dirs[dir_id].children_loaded.remove(name);
        }

        // Remove matched keys from parsed_keys and keys_raw and mark their spans as session-freed.
        let mut remove_mask = vec![false; self.dirs[dir_id].parsed_keys.len()];
        for &idx in &matched_indices {
            remove_mask[idx] = true;
        }
        let d = &mut self.dirs[dir_id];
        let mut kept_parsed = Vec::with_capacity(d.parsed_keys.len() - matched_indices.len());
        let mut kept_raw = Vec::with_capacity(d.keys_raw.len() - matched_indices.len());
        for ((i, k), raw) in d
            .parsed_keys
            .drain(..)
            .enumerate()
            .zip(d.keys_raw.drain(..))
        {
            if remove_mask[i] {
                if k.nbytes > 0 {
                    if let Some(last) = k.seek_key.checked_add(k.nbytes as u64 - 1) {
                        self.session_freed_gaps.push((k.seek_key, last));
                    }
                }
            } else {
                kept_parsed.push(k);
                kept_raw.push(raw);
            }
        }
        d.parsed_keys = kept_parsed;
        d.keys_raw = kept_raw;
        d.refresh_index_for(name);
        d.dirty = true;
        self.any_mutated = true;
        Ok(matched_indices.len())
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
        histogram.check()?;
        let dir_id = self.ensure_dir(dir)?;
        let cycle = self.replace_cycle(dir_id, &histogram.name)?;
        let (is_large, kl, pdir) = self.next_object_key_info(
            dir_id,
            histogram.class.name(),
            &histogram.name,
            &histogram.title,
        )?;
        let record = histogram.record(kl);
        self.replace_object_in_dir(
            dir_id,
            is_large,
            histogram.class.name(),
            &histogram.name,
            &histogram.title,
            pdir,
            cycle,
            &record,
        )?;
        self.ensure_histogram_streamers(histogram);
        Ok(())
    }

    /// Write `profile` to `dir`, replacing any existing cycle(s) of the same name (`kOverwrite` semantics).
    pub fn replace_profile(&mut self, dir: &str, profile: &Profile) -> Result<(), WriteError> {
        profile.check()?;
        let dir_id = self.ensure_dir(dir)?;
        let h = &profile.histogram;
        let cycle = self.replace_cycle(dir_id, &h.name)?;
        let (is_large, kl, pdir) =
            self.next_object_key_info(dir_id, profile.class_name(), &h.name, &h.title)?;
        let record = profile.record(kl);
        self.replace_object_in_dir(
            dir_id,
            is_large,
            profile.class_name(),
            &h.name,
            &h.title,
            pdir,
            cycle,
            &record,
        )?;
        self.ensure_histogram_streamers(h);
        let ver = match h.class.dimension() {
            3 | 2 => 8,
            _ => 7,
        };
        self.ensure_streamer_classes(&[(profile.class_name(), ver)]);
        Ok(())
    }

    /// Write `graph` to `dir`, replacing any existing cycle(s) of the same name (`kOverwrite` semantics).
    pub fn replace_graph(&mut self, dir: &str, graph: &Graph) -> Result<(), WriteError> {
        graph.check()?;
        let dir_id = self.ensure_dir(dir)?;
        let cycle = self.replace_cycle(dir_id, &graph.name)?;
        let (is_large, kl, pdir) =
            self.next_object_key_info(dir_id, graph.class.name(), &graph.name, &graph.title)?;
        let record = graph.record(kl);
        self.replace_object_in_dir(
            dir_id,
            is_large,
            graph.class.name(),
            &graph.name,
            &graph.title,
            pdir,
            cycle,
            &record,
        )?;
        let mut req = vec![("TGraph", 5), ("TNamed", 1), ("TObject", 1), ("TList", 5)];
        match graph.class {
            GraphClass::TGraph => {}
            GraphClass::TGraphErrors => req.push(("TGraphErrors", 3)),
            GraphClass::TGraphAsymmErrors => req.push(("TGraphAsymmErrors", 3)),
        }
        self.ensure_streamer_classes(&req);
        Ok(())
    }

    /// Write `efficiency` to `dir`, replacing any existing cycle(s) of the same name (`kOverwrite` semantics).
    pub fn replace_efficiency(
        &mut self,
        dir: &str,
        efficiency: &Efficiency,
    ) -> Result<(), WriteError> {
        efficiency.check()?;
        let dir_id = self.ensure_dir(dir)?;
        let cycle = self.replace_cycle(dir_id, &efficiency.name)?;
        let (is_large, kl, pdir) =
            self.next_object_key_info(dir_id, "TEfficiency", &efficiency.name, &efficiency.title)?;
        let record = efficiency.record(kl);
        self.replace_object_in_dir(
            dir_id,
            is_large,
            "TEfficiency",
            &efficiency.name,
            &efficiency.title,
            pdir,
            cycle,
            &record,
        )?;
        self.ensure_histogram_streamers(&efficiency.passed);
        self.ensure_histogram_streamers(&efficiency.total);
        self.ensure_streamer_classes(&[("TEfficiency", 2)]);
        Ok(())
    }

    /// Write `parameter` to `dir`, replacing any existing cycle(s) of the same name (`kOverwrite` semantics).
    pub fn replace_parameter(
        &mut self,
        dir: &str,
        parameter: &Parameter,
    ) -> Result<(), WriteError> {
        parameter.check()?;
        let dir_id = self.ensure_dir(dir)?;
        let cycle = self.replace_cycle(dir_id, &parameter.name)?;
        let class = parameter.class_name();
        let (is_large, _kl, pdir) =
            self.next_object_key_info(dir_id, class, &parameter.name, "")?;
        let record = parameter.record();
        self.replace_object_in_dir(
            dir_id,
            is_large,
            class,
            &parameter.name,
            "",
            pdir,
            cycle,
            &record,
        )?;
        self.ensure_streamer_classes(&[(class, 2), ("TObject", 1)]);
        Ok(())
    }

    /// Write `obj` under key `name` in `dir`, replacing any existing cycle(s) of `name` (`kOverwrite` semantics).
    pub fn replace_obj_string(
        &mut self,
        dir: &str,
        name: &str,
        obj: &ObjString,
    ) -> Result<(), WriteError> {
        obj.check(name)?;
        let dir_id = self.ensure_dir(dir)?;
        let cycle = self.replace_cycle(dir_id, name)?;
        let (is_large, _kl, pdir) =
            self.next_object_key_info(dir_id, "TObjString", name, OBJ_STRING_TITLE)?;
        let record = obj.record();
        self.replace_object_in_dir(
            dir_id,
            is_large,
            "TObjString",
            name,
            OBJ_STRING_TITLE,
            pdir,
            cycle,
            &record,
        )?;
        self.ensure_streamer_classes(&[("TObjString", 1), ("TObject", 1)]);
        Ok(())
    }

    /// Write `named` to `dir`, replacing any existing cycle(s) of the same name (`kOverwrite` semantics).
    pub fn replace_named(&mut self, dir: &str, named: &Named) -> Result<(), WriteError> {
        named.check()?;
        let dir_id = self.ensure_dir(dir)?;
        let cycle = self.replace_cycle(dir_id, &named.name)?;
        let (is_large, _kl, pdir) =
            self.next_object_key_info(dir_id, "TNamed", &named.name, &named.title)?;
        let record = named.record();
        self.replace_object_in_dir(
            dir_id,
            is_large,
            "TNamed",
            &named.name,
            &named.title,
            pdir,
            cycle,
            &record,
        )?;
        self.ensure_streamer_classes(&[("TNamed", 1), ("TObject", 1)]);
        Ok(())
    }

    /// Add an in-memory [`Tree`] to `dir` (bumping cycle if name already exists).
    pub fn add_tree(&mut self, dir: &str, tree: &Tree) -> Result<(), WriteError> {
        let (specs, _, _) = tree.check_streaming()?;
        let dir_id = self.ensure_dir(dir)?;
        let _ = self.next_cycle(dir_id, &tree.name)?;
        let col_refs: Vec<&Column> = tree.columns.iter().map(|(_, c)| c).collect();
        let mut tw = self.create_tree_in_dir(dir_id, &tree.name, &tree.title, specs)?;
        tw.fill_batch_refs(&col_refs)?;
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
        let _ = self.next_cycle(dir_id, name)?;
        self.create_tree_in_dir(dir_id, name, title, branches)
    }

    fn create_tree_in_dir<'a>(
        &'a mut self,
        dir_id: usize,
        name: &str,
        title: &str,
        branches: Vec<BranchSpec>,
    ) -> Result<TreeWriter<'a, W>, WriteError> {
        let validated = validate_branch_specs(name, title, &branches)?;
        let pdir = self.dirs[dir_id].seek_dir;
        let basket_size = self.basket_size;
        let compression_threads = self.compression_threads;
        let auto_flush = self.auto_flush;
        let states = branches
            .iter()
            .enumerate()
            .map(|(i, _)| BranchStreamState {
                is_counter: validated.is_counter[i],
                max_count: 0,
                counter_idx: validated.counter_idx[i],
                basket_size: None,
                buf: Vec::new(),
                entry_offsets: Vec::new(),
                nev_buf: 0,
                first_entry: 0,
                baskets: Vec::new(),
            })
            .collect();
        Ok(TreeWriter {
            target: TreeTarget::Updater(self),
            dir_id,
            pdir,
            name: name.to_string(),
            title: title.to_string(),
            specs: branches,
            validated,
            states,
            entries: 0,
            entries_in_cluster: 0,
            basket_size,
            compression_threads,
            auto_flush,
            poisoned: false,
        })
    }

    /// Create a streaming [`RNTupleStream`] to append a Format 1.0 `ROOT::RNTuple` into directory `dir`
    /// (incrementing the key cycle if an RNTuple of the same name already exists).
    pub fn create_rntuple<'a>(
        &'a mut self,
        dir: &str,
        name: &str,
        schema: crate::rntuple::RNTupleSchema,
        options: crate::rntuple::RNTupleWriteOptions,
    ) -> Result<RNTupleStream<'a, W>, WriteError> {
        check_name(name, "RNTuple")?;
        let title = schema.description.clone();
        check_key("ROOT::RNTuple", name, &title)?;
        let dir_id = self.ensure_dir(dir)?;
        let _ = self.next_cycle(dir_id, name)?;
        let writer = crate::rntuple::write::RNTupleWriter::new(
            RNTupleTarget::Updater(self),
            name,
            schema,
            options,
        )?;
        Ok(RNTupleStream {
            dir_id,
            name: name.to_string(),
            title,
            writer,
        })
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

        // Spans freed by THIS update session; never reused or overwritten with GAPs until after header commit.
        let mut newly_freed_gaps: Vec<(u64, u64)> = std::mem::take(&mut self.session_freed_gaps);
        let mut dir_keylist_payloads: Vec<Option<Vec<u8>>> = vec![None; self.dirs.len()];

        // Phase 1a: Write updated key lists for every modified directory.
        for id in (0..self.dirs.len()).rev() {
            if !self.dirs[id].dirty {
                continue;
            }
            let cls = self.dirs[id].key_list_class.clone();
            let name = self.dirs[id].key_list_name.clone();
            let title = self.dirs[id].key_list_title.clone();
            let seek_dir = self.dirs[id].seek_dir;
            let payload = build_keys_list_payload(&self.dirs[id].keys_raw, &cls, &name)?;
            let (new_seek, new_nbytes) =
                self.write_keys_list_payload(&payload, &cls, &name, &title, seek_dir)?;
            if self.dirs[id].old_seek_keys > 0 && self.dirs[id].old_nbytes_keys > 0 {
                let first = self.dirs[id].old_seek_keys;
                let last = first + self.dirs[id].old_nbytes_keys as u64 - 1;
                newly_freed_gaps.push((first, last));
            }
            self.dirs[id].new_seek_keys = new_seek;
            self.dirs[id].new_nbytes_keys = new_nbytes;
            dir_keylist_payloads[id] = Some(payload);
        }

        // Phase 1b: Merge and rewrite StreamerInfo if new classes were added.
        let mut rewritten_si_packed: Option<(Vec<u8>, usize)> = None;
        let (new_seek_info, new_nbytes_info) = if self.rewrite_streamer_info {
            let ext = RawStreamerList::parse(STREAMER_INFO_EXT, 64)?;
            let merged = match self.existing_streamer.take() {
                Some(mut existing) => {
                    existing.merge_from(&ext);
                    existing
                }
                None => ext,
            };
            let si_is_large = self.use_large_key(self.pos, self.orig_header.begin);
            let si_kl = key_len_for(si_is_large, "TList", "StreamerInfo", "Doubly linked list");
            let encoded = merged.encode(si_kl);
            if encoded.len() > MAX_OBJECT_SIZE {
                return Err(WriteError::Invalid(format!(
                    "TList \"StreamerInfo\": its record takes {} bytes; an object holds at most {MAX_OBJECT_SIZE}",
                    encoded.len()
                )));
            }
            let packed = self.pack(&encoded).into_owned();
            let (_, si_key) = self.write_prepacked_object_raw(
                si_is_large,
                "TList",
                "StreamerInfo",
                "Doubly linked list",
                self.orig_header.begin,
                1,
                encoded.len(),
                &packed,
            )?;
            rewritten_si_packed = Some((packed, encoded.len()));
            if self.orig_header.seek_info > 0 && self.orig_header.nbytes_info > 0 {
                let first = self.orig_header.seek_info;
                let last = first + self.orig_header.nbytes_info as u64 - 1;
                newly_freed_gaps.push((first, last));
            }
            (si_key.seek_key, si_key.nbytes)
        } else {
            (self.orig_header.seek_info, self.orig_header.nbytes_info)
        };

        // Record old TFree record as freed (to be stamped only after header commit).
        if self.orig_header.seek_free > 0 && self.orig_header.nbytes_free > 0 {
            let first = self.orig_header.seek_free;
            let last = first + self.orig_header.nbytes_free as u64 - 1;
            newly_freed_gaps.push((first, last));
        }

        // Phase 1c: Place and write the new TFree record (first-fit in a remaining pre-existing gap if one fits
        // cleanly with exact fit or >= 4 byte remainder, otherwise appended at self.pos).
        let (seek_free, new_end, free_is_large, merged_gaps) = self.place_tfree(&newly_freed_gaps);
        let trailing_last = if self.is_large {
            new_end + MAX_FILE_SIZE
        } else {
            MAX_FILE_SIZE
        };
        let mut all_segments = Vec::with_capacity(merged_gaps.len() + 1);
        all_segments.extend_from_slice(&merged_gaps);
        all_segments.push((new_end, trailing_last));
        let free_data = tfree_payload(&all_segments, self.is_large)?;
        let free_kl = key_len_for(free_is_large, "TFile", &self.file_name, &self.file_title);
        let new_nbytes_free = free_kl
            .checked_add(free_data.len())
            .filter(|&n| n <= i32::MAX as usize)
            .ok_or_else(|| WriteError::Invalid("TFree record size overflows i32".into()))?;
        let nfree = u32::try_from(all_segments.len())
            .map_err(|_| WriteError::Invalid("TFree segment count overflows u32".into()))?;
        let free_key = key_header_for(
            free_is_large,
            new_nbytes_free,
            free_data.len(),
            seek_free,
            self.orig_header.begin,
            "TFile",
            &self.file_name,
            &self.file_title,
            self.dt,
            1,
        )?;
        self.write_record_at(seek_free, &free_key, &free_data)?;
        self.pos = new_end;

        // Barrier 1: Ensure every new object, key list, StreamerInfo, and TFree is durable before patching pointers.
        self.flush_and_sync()?;

        // Phase 2: Patch modified TDirectory records (children first, top directory last), then the 100-byte header.
        for id in (0..self.dirs.len()).rev() {
            let d = &self.dirs[id];
            if !d.dirty {
                continue;
            }
            let d_large = self.is_large
                || d.seek_dir >= self.large_file_threshold
                || d.seek_parent >= self.large_file_threshold
                || d.new_seek_keys >= self.large_file_threshold;
            let rec = dir_record_for(
                d_large,
                d.ctime,
                self.dt,
                d.new_nbytes_keys,
                d.nbytes_name as usize,
                d.seek_dir,
                d.seek_parent,
                d.new_seek_keys,
                &d.uuid,
            )?;
            let offset = d.dir_record_offset;
            self.write_at(offset, &rec)?;
        }

        let root_version = (self.orig_header.root_version() as i32).max(FILE_VERSION);
        let compress = if self.setting != 0 {
            self.setting
        } else {
            self.orig_header.compress as i32
        };
        let hdr = file_header_bytes(
            self.is_large,
            root_version,
            self.orig_header.begin as u32,
            new_end,
            seek_free,
            new_nbytes_free as u32,
            nfree,
            self.orig_header.nbytes_name,
            compress,
            new_seek_info,
            new_nbytes_info,
            &self.orig_header.uuid,
        )?;
        self.write_at(0, &hdr)?;

        // Barrier 2: Commit point is now durable before any old metadata span is overwritten with GAP markers.
        self.flush_and_sync()?;

        // Phase 3a: Stamp negative-Nbytes GAP headers on freed segments (all strictly unreferenced post-commit).
        self.stamp_gaps(&merged_gaps)?;

        // Barrier 3: Final flush + sync for the committed layout.
        self.flush_and_sync()?;

        // Phase 3b: Optional post-commit trailing free-space compaction & file truncation.
        let final_end = if let Some(truncate) = self.truncate_fn {
            self.try_compact_and_truncate(
                truncate,
                new_end,
                seek_free,
                new_nbytes_free,
                new_seek_info,
                new_nbytes_info,
                root_version,
                compress,
                &merged_gaps,
                &dir_keylist_payloads,
                rewritten_si_packed.as_ref(),
            )?
        } else {
            new_end
        };

        self.seek_to(final_end)?;
        Ok(self.io)
    }

    fn stamp_gaps(&mut self, gaps: &[(u64, u64)]) -> Result<(), WriteError> {
        for &(first, last) in gaps {
            let size = last - first + 1;
            if size >= 4 {
                let size_i32 = i32::try_from(size).map_err(|_| {
                    WriteError::Invalid(format!(
                        "GAP segment [{first}, {last}] exceeds {}",
                        i32::MAX
                    ))
                })?;
                let neg = size_i32.checked_neg().ok_or_else(|| {
                    WriteError::Invalid(format!("GAP segment [{first}, {last}] negative overflow"))
                })?;
                self.write_at(first, &neg.to_be_bytes())?;
            }
        }
        Ok(())
    }

    /// Crash-safely compact trailing free space and truncate the underlying stream after the main header
    /// commit has synced.
    ///
    /// Walks backwards from `new_end` across contiguous dead gaps and newly written tail metadata (`TFree`,
    /// dirty directory key lists, and rewritten `StreamerInfo`), relocating only metadata that sits *after*
    /// a dead gap into `[trim_base, compact_end)` strictly before the earliest live tail record (zero overlap
    /// with committed metadata!), syncing, updating directory records + header with lowered `fEND`, syncing,
    /// stamping any newly freed interior `TFree` gap, and invoking `truncate(compact_end)`.
    #[allow(clippy::too_many_arguments)]
    fn try_compact_and_truncate(
        &mut self,
        truncate: fn(&mut W, u64) -> std::io::Result<()>,
        new_end: u64,
        seek_free: u64,
        new_nbytes_free: usize,
        new_seek_info: u64,
        new_nbytes_info: u32,
        root_version: i32,
        compress: i32,
        merged_gaps: &[(u64, u64)],
        dir_keylist_payloads: &[Option<Vec<u8>>],
        rewritten_si_packed: Option<&(Vec<u8>, usize)>,
    ) -> Result<u64, WriteError> {
        #[derive(Clone, Copy)]
        enum TailItem {
            Gap,
            TFree,
            DirKeys(usize),
            StreamerInfo,
        }

        let mut cursor = new_end;
        let mut gap_end_idx = merged_gaps.len();
        let mut seen_tfree = false;
        let mut seen_si = false;
        let mut seen_dirs: Vec<usize> = Vec::new();
        let mut tentative: Vec<(TailItem, u64)> = Vec::new();
        let mut committed_len = 0usize;
        let mut committed_gap_end_idx = gap_end_idx;
        let mut committed_trim_base = new_end;

        loop {
            if gap_end_idx > 0 && merged_gaps[gap_end_idx - 1].1 + 1 == cursor {
                let g_idx = gap_end_idx - 1;
                cursor = merged_gaps[g_idx].0;
                gap_end_idx -= 1;
                tentative.push((TailItem::Gap, cursor));
                committed_len = tentative.len();
                committed_gap_end_idx = gap_end_idx;
                committed_trim_base = cursor;
                continue;
            }
            if !seen_tfree && seek_free + (new_nbytes_free as u64) == cursor {
                cursor = seek_free;
                seen_tfree = true;
                tentative.push((TailItem::TFree, cursor));
                continue;
            }
            if let Some(id) = (0..self.dirs.len()).find(|&id| {
                self.dirs[id].dirty
                    && !seen_dirs.contains(&id)
                    && self.dirs[id].new_nbytes_keys > 0
                    && self.dirs[id].new_seek_keys + (self.dirs[id].new_nbytes_keys as u64)
                        == cursor
            }) {
                cursor = self.dirs[id].new_seek_keys;
                seen_dirs.push(id);
                tentative.push((TailItem::DirKeys(id), cursor));
                continue;
            }
            if !seen_si
                && rewritten_si_packed.is_some()
                && new_nbytes_info > 0
                && new_seek_info + (new_nbytes_info as u64) == cursor
            {
                cursor = new_seek_info;
                seen_si = true;
                tentative.push((TailItem::StreamerInfo, cursor));
                continue;
            }
            break;
        }

        if committed_len == 0 {
            return Ok(new_end);
        }

        let tail = &tentative[..committed_len];
        let tail_has_tfree = tail.iter().any(|(it, _)| matches!(it, TailItem::TFree));
        let tail_has_si = tail
            .iter()
            .any(|(it, _)| matches!(it, TailItem::StreamerInfo));
        let tail_dirs: Vec<usize> = tail
            .iter()
            .rev()
            .filter_map(|&(it, _)| match it {
                TailItem::DirKeys(id) => Some(id),
                _ => None,
            })
            .collect();
        let first_live_tail_offset = tail
            .iter()
            .filter_map(|&(it, off)| (!matches!(it, TailItem::Gap)).then_some(off))
            .min()
            .unwrap_or(new_end);

        // Plan exact relocated offsets starting at committed_trim_base.
        let mut write_pos = committed_trim_base;
        let mut planned_dirs: Vec<(usize, u64, usize, bool)> = Vec::with_capacity(tail_dirs.len());
        for &id in &tail_dirs {
            let payload = dir_keylist_payloads[id]
                .as_ref()
                .expect("dirty dir payload");
            let d = &self.dirs[id];
            let is_large = self.use_large_key(write_pos, d.seek_dir);
            let kl = key_len_for(
                is_large,
                &d.key_list_class,
                &d.key_list_name,
                &d.key_list_title,
            );
            let nbytes = kl
                .checked_add(payload.len())
                .filter(|&n| n <= i32::MAX as usize)
                .ok_or_else(|| {
                    WriteError::Invalid("compacted key list record overflows i32".into())
                })?;
            planned_dirs.push((id, write_pos, nbytes, is_large));
            write_pos += nbytes as u64;
        }

        let planned_si = if tail_has_si {
            let (packed, _) = rewritten_si_packed.expect("rewritten SI payload");
            let si_is_large = self.use_large_key(write_pos, self.orig_header.begin);
            let si_kl = key_len_for(si_is_large, "TList", "StreamerInfo", "Doubly linked list");
            let si_nbytes = si_kl
                .checked_add(packed.len())
                .filter(|&n| n <= i32::MAX as usize)
                .ok_or_else(|| {
                    WriteError::Invalid("compacted StreamerInfo record overflows i32".into())
                })?;
            let out = (write_pos, si_nbytes as u32, si_is_large);
            write_pos += si_nbytes as u64;
            Some(out)
        } else {
            None
        };

        let mut cand_gaps: Vec<(u64, u64)> = merged_gaps[..committed_gap_end_idx].to_vec();
        if !tail_has_tfree && new_nbytes_free > 0 {
            cand_gaps.push((seek_free, seek_free + new_nbytes_free as u64 - 1));
        }
        let compact_gaps = coalesce_gaps(cand_gaps);

        let compact_seek_free = write_pos;
        let compact_free_is_large = self.use_large_key(compact_seek_free, self.orig_header.begin);
        let compact_free_kl = key_len_for(
            compact_free_is_large,
            "TFile",
            &self.file_name,
            &self.file_title,
        );
        let compact_segs_len = tfree_segments_len(&compact_gaps, self.is_large);
        let compact_nbytes_free = compact_free_kl
            .checked_add(compact_segs_len)
            .filter(|&n| n <= i32::MAX as usize)
            .ok_or_else(|| {
                WriteError::Invalid("compacted TFree record size overflows i32".into())
            })?;
        let compact_end = compact_seek_free + compact_nbytes_free as u64;

        // Require BOTH a strict size reduction AND zero overlap with committed live tail metadata.
        if compact_end >= new_end || compact_end > first_live_tail_offset {
            return Ok(new_end);
        }

        // 1. Write relocated metadata + compact TFree strictly inside the dead trailing gap.
        for &(id, seek, nbytes, is_large) in &planned_dirs {
            let payload = dir_keylist_payloads[id]
                .as_ref()
                .expect("dirty dir payload");
            let cls = self.dirs[id].key_list_class.clone();
            let name = self.dirs[id].key_list_name.clone();
            let title = self.dirs[id].key_list_title.clone();
            let seek_dir = self.dirs[id].seek_dir;
            let h = key_header_for(
                is_large,
                nbytes,
                payload.len(),
                seek,
                seek_dir,
                &cls,
                &name,
                &title,
                self.dt,
                1,
            )?;
            self.write_record_at(seek, &h, payload)?;
        }
        if let Some((si_seek, si_nbytes, si_is_large)) = planned_si {
            let (packed, uncomp_len) = rewritten_si_packed.expect("rewritten SI payload");
            let h = key_header_for(
                si_is_large,
                si_nbytes as usize,
                *uncomp_len,
                si_seek,
                self.orig_header.begin,
                "TList",
                "StreamerInfo",
                "Doubly linked list",
                self.dt,
                1,
            )?;
            self.write_record_at(si_seek, &h, packed)?;
        }

        let compact_trailing_last = if self.is_large {
            compact_end + MAX_FILE_SIZE
        } else {
            MAX_FILE_SIZE
        };
        let mut compact_segs = Vec::with_capacity(compact_gaps.len() + 1);
        compact_segs.extend_from_slice(&compact_gaps);
        compact_segs.push((compact_end, compact_trailing_last));
        let compact_free_data = tfree_payload(&compact_segs, self.is_large)?;
        debug_assert_eq!(compact_free_data.len(), compact_segs_len);
        let compact_nfree = u32::try_from(compact_segs.len()).map_err(|_| {
            WriteError::Invalid("compacted TFree segment count overflows u32".into())
        })?;
        let compact_free_key = key_header_for(
            compact_free_is_large,
            compact_nbytes_free,
            compact_free_data.len(),
            compact_seek_free,
            self.orig_header.begin,
            "TFile",
            &self.file_name,
            &self.file_title,
            self.dt,
            1,
        )?;
        self.write_record_at(compact_seek_free, &compact_free_key, &compact_free_data)?;

        // Compaction Barrier 1: Ensure relocated metadata + compact TFree are durable before patching pointers.
        self.flush_and_sync()?;

        // 2. Patch relocated TDirectory records (children before parents), then header with lowered fEND.
        let mut patch_dirs = planned_dirs;
        patch_dirs.sort_unstable_by(|a, b| b.0.cmp(&a.0));
        for &(id, seek, nbytes, _) in &patch_dirs {
            self.dirs[id].new_seek_keys = seek;
            self.dirs[id].new_nbytes_keys = nbytes;
            let d = &self.dirs[id];
            let d_large = self.is_large
                || d.seek_dir >= self.large_file_threshold
                || d.seek_parent >= self.large_file_threshold
                || d.new_seek_keys >= self.large_file_threshold;
            let rec = dir_record_for(
                d_large,
                d.ctime,
                self.dt,
                d.new_nbytes_keys,
                d.nbytes_name as usize,
                d.seek_dir,
                d.seek_parent,
                d.new_seek_keys,
                &d.uuid,
            )?;
            let offset = d.dir_record_offset;
            self.write_at(offset, &rec)?;
        }

        let (final_seek_info, final_nbytes_info) = match planned_si {
            Some((s, n, _)) => (s, n),
            None => (new_seek_info, new_nbytes_info),
        };
        let hdr2 = file_header_bytes(
            self.is_large,
            root_version,
            self.orig_header.begin as u32,
            compact_end,
            compact_seek_free,
            compact_nbytes_free as u32,
            compact_nfree,
            self.orig_header.nbytes_name,
            compress,
            final_seek_info,
            final_nbytes_info,
            &self.orig_header.uuid,
        )?;
        self.write_at(0, &hdr2)?;

        // Compaction Barrier 2: Lowered fEND commit point is durable before stamping freed interior TFree / truncating.
        self.flush_and_sync()?;

        // 3. If old TFree was interior, re-stamp coalesced interior GAPs so TFile::Map walks every byte cleanly.
        if !tail_has_tfree {
            self.stamp_gaps(&compact_gaps)?;
        }

        // 4. Truncate the underlying file/buffer to compact_end and sync.
        truncate(&mut self.io, compact_end)?;
        self.stream_pos = None;
        self.pos = compact_end;
        self.flush_and_sync()?;
        Ok(compact_end)
    }

    /// Decide where the new `TFree` record goes: first-fit in a pre-existing gap (exact fit or >= 4 byte remainder,
    /// verified to fixed point against the resulting coalesced segment list), else appended at `self.pos`
    /// (upgrading to 64-bit if appending `TFree` crosses `large_file_threshold`).
    fn place_tfree(
        &mut self,
        newly_freed_gaps: &[(u64, u64)],
    ) -> (u64, u64, bool, Vec<(u64, u64)>) {
        // Try each remaining pre-existing gap first-fit.
        for idx in 0..self.available_gaps.len() {
            let (g_first, g_last) = self.available_gaps[idx];
            let g_span_minus_1 = g_last - g_first;
            let free_is_large = self.use_large_key(g_first, self.orig_header.begin);
            let free_kl = key_len_for(free_is_large, "TFile", &self.file_name, &self.file_title);

            // Check exact fit consuming gap `idx` completely.
            {
                let mut cand =
                    Vec::with_capacity(self.available_gaps.len() - 1 + newly_freed_gaps.len());
                cand.extend_from_slice(&self.available_gaps[..idx]);
                cand.extend_from_slice(&self.available_gaps[idx + 1..]);
                cand.extend_from_slice(newly_freed_gaps);
                let cand_merged = coalesce_gaps(cand);
                let need = free_kl + tfree_segments_len(&cand_merged, self.is_large);
                if need > 0 && g_span_minus_1 == (need as u64) - 1 {
                    self.available_gaps.remove(idx);
                    return (g_first, self.pos, free_is_large, cand_merged);
                }
            }

            // Check partial fit leaving a remainder >= 4 bytes (converges in <= 2 iterations).
            let mut trial_need = 0usize;
            for _ in 0..3 {
                let mut cand =
                    Vec::with_capacity(self.available_gaps.len() + newly_freed_gaps.len());
                cand.extend_from_slice(&self.available_gaps);
                if trial_need > 0 {
                    cand[idx].0 = g_first + trial_need as u64;
                }
                cand.extend_from_slice(newly_freed_gaps);
                let cand_merged = coalesce_gaps(cand);
                let exact_need = free_kl + tfree_segments_len(&cand_merged, self.is_large);
                if (exact_need as u64)
                    .checked_add(3)
                    .is_none_or(|m| g_span_minus_1 < m)
                {
                    break;
                }
                if exact_need == trial_need {
                    self.available_gaps[idx].0 = g_first + exact_need as u64;
                    return (g_first, self.pos, free_is_large, cand_merged);
                }
                trial_need = exact_need;
            }
        }

        // Fallback: append new TFree at self.pos.
        let mut combined = Vec::with_capacity(self.available_gaps.len() + newly_freed_gaps.len());
        combined.extend_from_slice(&self.available_gaps);
        combined.extend_from_slice(newly_freed_gaps);
        let merged_gaps = coalesce_gaps(combined);

        let seek_free = self.pos;
        let mut free_is_large = self.use_large_key(seek_free, self.orig_header.begin);
        let mut free_kl = key_len_for(free_is_large, "TFile", &self.file_name, &self.file_title);
        let mut segs_size = tfree_segments_len(&merged_gaps, self.is_large);
        if !free_is_large && seek_free + (free_kl + segs_size) as u64 >= self.large_file_threshold {
            self.is_large = true;
            free_is_large = true;
            free_kl = key_len_for(true, "TFile", &self.file_name, &self.file_title);
            segs_size = tfree_segments_len(&merged_gaps, true);
        }
        let new_end = seek_free + (free_kl + segs_size) as u64;
        (seek_free, new_end, free_is_large, merged_gaps)
    }
}

// Write+Seek helpers shared by FileUpdater and TreeWriter (no Read bound required).
impl<W> FileUpdater<W> {
    pub(crate) fn compression(&self) -> Compression {
        self.compression
    }
}

impl<W: Write + Seek> FileUpdater<W> {
    fn use_large_key(&self, seek: u64, pdir: u64) -> bool {
        self.is_large || seek >= self.large_file_threshold || pdir >= self.large_file_threshold
    }

    fn update_large(&mut self) {
        if self.pos >= self.large_file_threshold {
            self.is_large = true;
        }
    }

    fn pack<'a>(&self, data: &'a [u8]) -> std::borrow::Cow<'a, [u8]> {
        compress::pack(data, self.compression, compress::COMPRESS_ABOVE)
    }

    fn seek_to(&mut self, offset: u64) -> Result<(), WriteError> {
        if self.stream_pos != Some(offset) {
            self.io.seek(SeekFrom::Start(offset))?;
            self.stream_pos = Some(offset);
        }
        Ok(())
    }

    fn write_at(&mut self, offset: u64, bytes: &[u8]) -> Result<(), WriteError> {
        self.seek_to(offset)?;
        self.stream_pos = None;
        self.io.write_all(bytes)?;
        self.stream_pos = Some(offset + bytes.len() as u64);
        Ok(())
    }

    fn write_record_at(
        &mut self,
        offset: u64,
        header: &[u8],
        payload: &[u8],
    ) -> Result<(), WriteError> {
        let total = header.len() + payload.len();
        if total <= COALESCE_WRITE_LIMIT {
            self.write_buf.clear();
            self.write_buf.reserve(total);
            self.write_buf.extend_from_slice(header);
            self.write_buf.extend_from_slice(payload);
            self.seek_to(offset)?;
            self.stream_pos = None;
            self.io.write_all(&self.write_buf)?;
            self.stream_pos = Some(offset + total as u64);
        } else {
            self.write_at(offset, header)?;
            self.write_at(offset + header.len() as u64, payload)?;
        }
        Ok(())
    }

    fn flush_and_sync(&mut self) -> Result<(), WriteError> {
        self.io.flush()?;
        if let Some(sync) = self.sync_fn {
            sync(&mut self.io)?;
        }
        Ok(())
    }

    /// Find first-fit offset in pre-existing `TFree` gaps (exact fit or >= 4 byte remainder), else `self.pos`.
    fn plan_alloc(&self, nbytes: usize) -> (u64, Option<usize>) {
        let need = nbytes as u64;
        if need > 0 {
            for (idx, &(first, last)) in self.available_gaps.iter().enumerate() {
                let span_minus_1 = last - first;
                if span_minus_1 == need - 1
                    || need.checked_add(3).is_some_and(|m| span_minus_1 >= m)
                {
                    return (first, Some(idx));
                }
            }
        }
        (self.pos, None)
    }

    /// Commit an allocation previously returned by [`Self::plan_alloc`].
    fn commit_alloc(&mut self, nbytes: usize, gap_idx: Option<usize>) {
        let need = nbytes as u64;
        if let Some(idx) = gap_idx {
            let (first, last) = self.available_gaps[idx];
            if last - first == need - 1 {
                self.available_gaps.remove(idx);
            } else {
                self.available_gaps[idx].0 = first + need;
            }
        } else {
            self.pos += need;
            self.update_large();
        }
    }

    fn next_cycle(&self, dir_id: usize, name: &str) -> Result<u16, WriteError> {
        let max_cycle = match self.dirs[dir_id].key_index.get(name) {
            Some(&(_, true)) => {
                return Err(WriteError::Invalid(format!(
                    "object {name:?}: cannot overwrite existing TDirectory of the same name"
                )));
            }
            Some(&(cycle, false)) => cycle,
            None => 0,
        };
        max_cycle
            .checked_add(1)
            .filter(|&c| c <= i16::MAX as u16)
            .ok_or_else(|| {
                WriteError::Invalid(format!(
                    "object {name:?}: cycle number exceeds {}",
                    i16::MAX
                ))
            })
    }

    fn replace_cycle(&self, dir_id: usize, name: &str) -> Result<u16, WriteError> {
        match self.dirs[dir_id].key_index.get(name) {
            Some(&(_, true)) => Err(WriteError::Invalid(format!(
                "object {name:?}: cannot overwrite existing TDirectory of the same name"
            ))),
            Some(&(cycle, false)) => Ok(cycle.max(1)),
            None => Ok(1),
        }
    }

    fn next_object_key_info(
        &self,
        dir_id: usize,
        class: &str,
        name: &str,
        title: &str,
    ) -> Result<(bool, usize, u64), WriteError> {
        let pdir = self.dirs[dir_id].seek_dir;
        let is_large = self.use_large_key(self.pos, pdir);
        let kl = key_len_for(is_large, class, name, title);
        if kl > i16::MAX as usize {
            return Err(WriteError::Invalid(format!(
                "{class} {name:?}: key header exceeds {}",
                i16::MAX
            )));
        }
        Ok((is_large, kl, pdir))
    }

    #[allow(clippy::too_many_arguments)]
    fn write_prepacked_object_raw(
        &mut self,
        is_large: bool,
        class: &str,
        name: &str,
        title: &str,
        pdir: u64,
        cycle: u16,
        obj_len: usize,
        packed: &[u8],
    ) -> Result<(Vec<u8>, Key), WriteError> {
        let kl = key_len_for(is_large, class, name, title);
        let nbytes = kl
            .checked_add(packed.len())
            .filter(|&n| n <= i32::MAX as usize)
            .ok_or_else(|| {
                WriteError::Invalid(format!("{class} {name:?}: record size overflows i32"))
            })?;
        let (at, gap_idx) = self.plan_alloc(nbytes);
        debug_assert_eq!(is_large, self.use_large_key(at, pdir));
        let h = key_header_for(
            is_large, nbytes, obj_len, at, pdir, class, name, title, self.dt, cycle,
        )?;
        self.write_record_at(at, &h, packed)?;
        self.commit_alloc(nbytes, gap_idx);
        let key = Key {
            nbytes: nbytes as u32,
            version: if is_large { 1004 } else { 4 },
            obj_len: obj_len as u32,
            datime: self.dt,
            key_len: kl as u16,
            cycle,
            seek_key: at,
            seek_pdir: pdir,
            class_name: class.to_string(),
            name: name.to_string(),
            title: title.to_string(),
        };
        Ok((h, key))
    }

    #[allow(clippy::too_many_arguments)]
    fn write_object_raw(
        &mut self,
        is_large: bool,
        class: &str,
        name: &str,
        title: &str,
        pdir: u64,
        cycle: u16,
        data: &[u8],
    ) -> Result<(Vec<u8>, Key), WriteError> {
        if data.len() > MAX_OBJECT_SIZE {
            return Err(WriteError::Invalid(format!(
                "{class} {name:?}: its record takes {} bytes; an object holds at most {MAX_OBJECT_SIZE}",
                data.len()
            )));
        }
        let packed = self.pack(data);
        self.write_prepacked_object_raw(
            is_large,
            class,
            name,
            title,
            pdir,
            cycle,
            data.len(),
            &packed,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn write_object_in_dir(
        &mut self,
        dir_id: usize,
        is_large: bool,
        class: &str,
        name: &str,
        title: &str,
        pdir: u64,
        cycle: u16,
        data: &[u8],
    ) -> Result<(), WriteError> {
        let (h, key) = self.write_object_raw(is_large, class, name, title, pdir, cycle, data)?;
        self.dirs[dir_id].insert_key(h, key);
        self.dirs[dir_id].dirty = true;
        self.any_mutated = true;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn replace_object_in_dir(
        &mut self,
        dir_id: usize,
        is_large: bool,
        class: &str,
        name: &str,
        title: &str,
        pdir: u64,
        cycle: u16,
        data: &[u8],
    ) -> Result<(), WriteError> {
        // Write the replacement FIRST (into pre-existing free space or past fEND) so any pre-commit
        // crash leaves all prior cycles intact on disk.
        let (h, key) = self.write_object_raw(is_large, class, name, title, pdir, cycle, data)?;

        let d = &mut self.dirs[dir_id];
        let mut new_parsed = Vec::with_capacity(d.parsed_keys.len() + 1);
        let mut new_raw = Vec::with_capacity(d.keys_raw.len() + 1);
        let mut insert_at: Option<usize> = None;
        for (k, raw) in d.parsed_keys.drain(..).zip(d.keys_raw.drain(..)) {
            if k.name == name {
                if insert_at.is_none() {
                    insert_at = Some(new_parsed.len());
                }
                if k.nbytes > 0 {
                    if let Some(last) = k.seek_key.checked_add(k.nbytes as u64 - 1) {
                        self.session_freed_gaps.push((k.seek_key, last));
                    }
                }
            } else {
                new_parsed.push(k);
                new_raw.push(raw);
            }
        }
        let pos = insert_at.unwrap_or(new_parsed.len());
        new_parsed.insert(pos, key);
        new_raw.insert(pos, h);
        d.parsed_keys = new_parsed;
        d.keys_raw = new_raw;
        d.key_index.insert(name.to_string(), (cycle, false));
        d.dirty = true;
        self.any_mutated = true;
        Ok(())
    }

    fn write_keys_list_payload(
        &mut self,
        payload: &[u8],
        class: &str,
        name: &str,
        title: &str,
        pdir: u64,
    ) -> Result<(u64, usize), WriteError> {
        let is_large = self.use_large_key(self.pos, pdir);
        let kl = key_len_for(is_large, class, name, title);
        let nbytes = kl
            .checked_add(payload.len())
            .filter(|&n| n <= i32::MAX as usize)
            .ok_or_else(|| {
                WriteError::Invalid(format!("{class} {name:?}: key list record overflows i32"))
            })?;
        let (at, gap_idx) = self.plan_alloc(nbytes);
        debug_assert_eq!(is_large, self.use_large_key(at, pdir));
        let h = key_header_for(
            is_large,
            nbytes,
            payload.len(),
            at,
            pdir,
            class,
            name,
            title,
            self.dt,
            1,
        )?;
        self.write_record_at(at, &h, payload)?;
        self.commit_alloc(nbytes, gap_idx);
        Ok((at, nbytes))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn write_raw_basket_payload(
        &mut self,
        branch: &str,
        tree: &str,
        pdir: u64,
        cycle: i16,
        buffer_size: usize,
        nev_buf_size: i32,
        nev_buf: usize,
        first_entry: u64,
        obj_len: usize,
        last: usize,
        raw_payload: &[u8],
    ) -> Result<PlacedBasket, WriteError> {
        if obj_len > MAX_OBJECT_SIZE
            || raw_payload.len() > MAX_OBJECT_SIZE
            || raw_payload.len() > obj_len
        {
            return Err(WriteError::Invalid(format!(
                "tree {tree:?}: branch {branch:?} raw basket lengths invalid (payload {}, obj_len {obj_len})",
                raw_payload.len()
            )));
        }
        let keylen = basket_key_len(branch, tree);
        if keylen > i16::MAX as usize {
            return Err(WriteError::Invalid(format!(
                "tree {tree:?}: branch {branch:?} basket key header exceeds {}",
                i16::MAX
            )));
        }
        if last < keylen || last - keylen > obj_len {
            return Err(WriteError::Invalid(format!(
                "tree {tree:?}: branch {branch:?} raw basket fLast {last} out of range for keylen {keylen} and obj_len {obj_len}"
            )));
        }
        let nbytes = keylen
            .checked_add(raw_payload.len())
            .filter(|&n| n <= i32::MAX as usize)
            .ok_or_else(|| {
                WriteError::Invalid(format!(
                    "tree {tree:?}: branch {branch:?} raw basket nbytes overflow"
                ))
            })?;
        let tot_bytes = keylen.checked_add(obj_len).ok_or_else(|| {
            WriteError::Invalid(format!(
                "tree {tree:?}: branch {branch:?} raw basket tot_bytes overflow"
            ))
        })?;
        let (at, gap_idx) = self.plan_alloc(nbytes);
        let hdr = basket_header_with_cycle(
            nbytes,
            obj_len,
            self.dt,
            keylen,
            cycle,
            at,
            pdir,
            branch,
            tree,
            buffer_size,
            nev_buf_size,
            nev_buf,
            last,
        );
        self.write_record_at(at, &hdr, raw_payload)?;
        self.commit_alloc(nbytes, gap_idx);
        self.any_mutated = true;
        Ok(PlacedBasket {
            seek: at,
            nbytes,
            tot_bytes,
            first_entry,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn finish_tree_record(
        &mut self,
        dir_id: usize,
        name: &str,
        title: &str,
        entries: u64,
        metas: &[BranchRecordMeta<'_>],
        uses_branch_element: bool,
        auto_flush: i64,
    ) -> Result<(), WriteError> {
        let cycle = self.next_cycle(dir_id, name)?;
        let (is_large, kl, pdir) = self.next_object_key_info(dir_id, "TTree", name, title)?;
        let record = encode_tree_record(name, title, entries, metas, kl, self.setting, auto_flush);
        self.write_object_in_dir(dir_id, is_large, "TTree", name, title, pdir, cycle, &record)?;
        let mut req: Vec<(&str, i32)> = vec![
            ("TTree", 20),
            ("TBranch", 13),
            ("ROOT::TIOFeatures", 1),
            ("TLeaf", 2),
            ("TObjArray", 3),
            ("TNamed", 1),
            ("TObject", 1),
        ];
        if uses_branch_element {
            req.push(("TBranchElement", 10));
            req.push(("TLeafElement", 1));
        }
        for m in metas {
            match m.kind {
                BranchKind::Scalar(k)
                | BranchKind::FixedArray { kind: k, .. }
                | BranchKind::CountedArray { kind: k, .. } => {
                    req.push((kind_leaf(*k).0, 1));
                }
                _ => {}
            }
        }
        if !self.rewrite_streamer_info {
            let missing = match &self.existing_streamer {
                None => true,
                Some(si) => req.iter().any(|&(cls, ver)| !si.has_class(cls, ver)),
            };
            if missing {
                self.rewrite_streamer_info = true;
            }
        }
        Ok(())
    }

    pub(crate) fn finish_rntuple_anchor(
        &mut self,
        dir_id: usize,
        name: &str,
        title: &str,
        anchor: &[u8],
    ) -> Result<(), WriteError> {
        let cycle = self.next_cycle(dir_id, name)?;
        let (is_large, _kl, pdir) =
            self.next_object_key_info(dir_id, "ROOT::RNTuple", name, title)?;
        self.write_object_in_dir(
            dir_id,
            is_large,
            "ROOT::RNTuple",
            name,
            title,
            pdir,
            cycle,
            anchor,
        )?;
        if !self.rewrite_streamer_info {
            let missing = match &self.existing_streamer {
                None => true,
                Some(si) => !si.has_class("ROOT::RNTuple", 2),
            };
            if missing {
                self.rewrite_streamer_info = true;
            }
        }
        Ok(())
    }
}

impl<W: Write + Seek> RBlobSink for FileUpdater<W> {
    fn write_rblob(&mut self, payload: &[u8], uncompressed_len: usize) -> Result<u64, WriteError> {
        const RBLOB_KEY_LEN: usize = 42;
        if payload.len() > MAX_OBJECT_SIZE || uncompressed_len > MAX_OBJECT_SIZE {
            return Err(WriteError::Invalid(format!(
                "RBlob payload ({} bytes, uncompressed {uncompressed_len}) exceeds {MAX_OBJECT_SIZE}",
                payload.len()
            )));
        }
        let nbytes = RBLOB_KEY_LEN
            .checked_add(payload.len())
            .filter(|&n| n <= i32::MAX as usize)
            .ok_or_else(|| WriteError::Invalid("RBlob record size overflows i32".into()))?;
        let (at, gap_idx) = self.plan_alloc(nbytes);
        let h = key_header_for(
            true,
            nbytes,
            uncompressed_len,
            at,
            self.orig_header.begin,
            "RBlob",
            "",
            "",
            self.dt,
            1,
        )?;
        debug_assert_eq!(h.len(), RBLOB_KEY_LEN);
        self.write_record_at(at, &h, payload)?;
        self.commit_alloc(nbytes, gap_idx);
        self.any_mutated = true;
        Ok(at + RBLOB_KEY_LEN as u64)
    }
}

/// Serialize a directory's key-list payload (`i32(n)` followed by each raw `TKey` header).
fn build_keys_list_payload(
    keys: &[Vec<u8>],
    class: &str,
    name: &str,
) -> Result<Vec<u8>, WriteError> {
    let keys_len_i32 = i32::try_from(keys.len()).map_err(|_| {
        WriteError::Invalid(format!("{class} {name:?}: key list count overflows i32"))
    })?;
    let payload_len = keys
        .iter()
        .try_fold(4usize, |acc, k| acc.checked_add(k.len()))
        .filter(|&len| len <= MAX_OBJECT_SIZE)
        .ok_or_else(|| {
            WriteError::Invalid(format!(
                "{class} {name:?}: key list exceeds maximum ROOT object size ({MAX_OBJECT_SIZE} bytes)"
            ))
        })?;
    let mut data = Buf(Vec::with_capacity(payload_len));
    data.i32(keys_len_i32);
    for k in keys {
        data.bytes(k);
    }
    Ok(data.0)
}

/// Merge overlapping or directly adjacent inclusive `[first, last]` intervals into sorted disjoint spans.
fn merge_intervals(mut gaps: Vec<(u64, u64)>) -> Vec<(u64, u64)> {
    gaps.retain(|&(first, last)| first <= last);
    if gaps.is_empty() {
        return gaps;
    }
    gaps.sort_unstable_by_key(|&(first, last)| (first, last));
    let mut merged: Vec<(u64, u64)> = Vec::with_capacity(gaps.len());
    for (first, last) in gaps {
        if let Some(prev) = merged.last_mut() {
            if first <= prev.1.saturating_add(1) {
                if last > prev.1 {
                    prev.1 = last;
                }
                continue;
            }
        }
        merged.push((first, last));
    }
    merged
}

/// Coalesce overlapping or adjacent inclusive `[first, last]` intervals into sorted disjoint chunks, splitting any
/// span larger than `i32::MAX` into chunks `<= i32::MAX` (never leaving a 1..3-byte trailing sliver that cannot
/// hold a 4-byte negative GAP marker).
fn coalesce_gaps(gaps: Vec<(u64, u64)>) -> Vec<(u64, u64)> {
    const MAX_GAP: u64 = i32::MAX as u64;
    let merged = merge_intervals(gaps);
    let mut out: Vec<(u64, u64)> = Vec::with_capacity(merged.len());
    for (mut first, last) in merged {
        loop {
            let span_minus_1 = last - first;
            if span_minus_1 < MAX_GAP {
                out.push((first, last));
                break;
            }
            // Remaining inclusive length is (span_minus_1 + 1) >= MAX_GAP + 1.
            let rem_after_max = span_minus_1 - MAX_GAP + 1;
            let chunk = if rem_after_max < 4 {
                MAX_GAP - 4
            } else {
                MAX_GAP
            };
            let chunk_end = first + chunk - 1;
            out.push((first, chunk_end));
            first = chunk_end + 1;
        }
    }
    out
}

fn tfree_segments_len(gaps: &[(u64, u64)], force_large: bool) -> usize {
    let gaps_len: usize = gaps
        .iter()
        .map(|&(_, last)| {
            if force_large || last > MAX_FILE_SIZE {
                18
            } else {
                10
            }
        })
        .sum();
    gaps_len + if force_large { 18 } else { 10 }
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
