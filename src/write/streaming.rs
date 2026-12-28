//! Streaming ROOT file writer (`FileWriter<W: Write + Seek>`) with automatic 64-bit large-file upgrade,
//! plus streaming `TTree` and `ROOT::RNTuple` writers shared by [`FileWriter`] and [`FileUpdater`].

use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::io::{BufWriter, Seek, SeekFrom, Write};
use std::ops::Range;
use std::path::Path;

use super::buf::Buf;
use super::compress::{self, RBlobSink};
use super::graph::Graph;
use super::histogram::Histogram;
use super::objects::{Efficiency, Keyed, Named, ObjString, Parameter};
use super::profile::Profile;
use super::record::{
    file_header_bytes, free_list, key_header_for, key_len_for, key_list, BasketMeta, DirEntry,
    Label, Layout, Placed, RecordWriter, StoredObject, STREAMER_INFO_LABEL,
};
use super::streamers::{built_in_list, rntuple_streamer_info, RawStreamerList};
use super::tree::{
    append_entry_offsets, basket_key_len, validate_branch_specs, validate_columns, BranchRecord,
    BranchSpec, Column, PlacedBasket, Tree, TreeRecord, ValidatedSpecs,
};
use super::update::FileUpdater;
use super::{
    already_held, check_key, check_name, invalid, require, validate_file_options, Options,
    WriteError, BEGIN, DEFAULT_BASKET_SIZE, DIR_RECORD, FILE_VERSION, MAX_OBJECT_SIZE,
};
use crate::rntuple::write::RNTupleWriter;
use crate::rntuple::{EntryValue, FieldData, RNTupleSchema, RNTupleWriteOptions};

/// Validate a directory path, splitting into non-empty components; `""` and `"/"` map to the top directory.
pub(crate) fn split_dir_path(path: &str) -> Result<Vec<&str>, WriteError> {
    let trimmed = path.strip_prefix('/').unwrap_or(path);
    let trimmed = trimmed.strip_suffix('/').unwrap_or(trimmed);
    if trimmed.is_empty() {
        return Ok(Vec::new());
    }
    let parts: Vec<&str> = trimmed.split('/').collect();
    for &p in &parts {
        check_name(p, "directory")?;
    }
    Ok(parts)
}

struct DirNode {
    entry: DirEntry,
    /// Serialized key headers of keys placed in this directory.
    keys: Vec<Vec<u8>>,
    names: HashSet<String>,
    children: HashMap<String, usize>,
}

impl DirNode {
    fn new(entry: DirEntry) -> Self {
        DirNode {
            entry,
            keys: Vec::new(),
            names: HashSet::new(),
            children: HashMap::new(),
        }
    }
}

/// Streaming ROOT file writer (`Write + Seek`), supporting nested directories, histograms, profiles, graphs,
/// efficiencies, parameters, `TObjString`s, rich multi-basket trees, modern compression (`Zlib`, `Lz4`, `Zstd`),
/// `RBlob` / `RNTuple` anchors, and automatic 64-bit large-file layout (>2 GiB).
#[must_use = "call finish() to finalize the ROOT file header and directory key lists"]
pub struct FileWriter<W> {
    writer: W,
    layout: Layout,
    hard_limit: Option<u64>,
    /// Emit baskets in branch order for single-basket flat trees (matching baseline ROOT layout).
    single_basket_flat_trees: bool,
    needs_ext_streamer: bool,
    extra_streamers: Option<RawStreamerList>,
    dirs: Vec<DirNode>,
}

impl FileWriter<BufWriter<std::fs::File>> {
    /// Create or truncate a ROOT file on disk at `path`, streaming objects through a [`BufWriter`].
    ///
    /// Validates the recorded key name, `TDatime`, compression setting, and `large_file_threshold` before
    /// creating or truncating `path`.
    pub fn create(path: impl AsRef<Path>, options: &Options) -> Result<Self, WriteError> {
        let path = path.as_ref();
        let file_name = path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        validate_file_options(&file_name, options)?;
        let file = std::fs::File::create(path)
            .map_err(|e| std::io::Error::new(e.kind(), format!("{}: {e}", path.display())))?;
        Self::new(BufWriter::new(file), &file_name, options)
    }
}

impl<W: Write + Seek> FileWriter<W> {
    /// Start writing a new ROOT file to `writer`; `file_name` is recorded in the top `TFile` key.
    pub fn new(writer: W, file_name: &str, options: &Options) -> Result<Self, WriteError> {
        Self::new_with_config(writer, file_name, options, None, false)
    }

    pub(crate) fn new_with_config(
        writer: W,
        file_name: &str,
        options: &Options,
        hard_limit: Option<u64>,
        single_basket_flat_trees: bool,
    ) -> Result<Self, WriteError> {
        let layout = Layout::of_new_file(file_name, options)?;
        let mut file = Self::with_layout(writer, file_name, layout, hard_limit)?;
        file.single_basket_flat_trees = single_basket_flat_trees;
        Ok(file)
    }

    /// Create a minimal file writer dedicated to a single standalone RNTuple.
    pub(crate) fn for_rntuple(
        writer: W,
        file_name: &str,
        options: &Options,
    ) -> Result<Self, WriteError> {
        let mut layout = Layout::of_new_file(file_name, options)?;
        layout.rntuple_only = true;
        layout.setting = options.compression.setting()?;
        Self::with_layout(writer, file_name, layout, None)
    }

    fn with_layout(
        mut writer: W,
        file_name: &str,
        layout: Layout,
        hard_limit: Option<u64>,
    ) -> Result<Self, WriteError> {
        let Layout {
            begin, dt, uuid, ..
        } = layout;
        let is_large = layout.rntuple_only;

        // Reserve space for the top directory key, name/title, and 60-byte TDirectory record (patched in `finish`).
        let mut names = Buf::default();
        names.string(file_name).string("");
        let obj_len = names.len() + DIR_RECORD;
        let key_len = key_len_for(is_large, "TFile", file_name, "");
        let key = key_header_for(
            is_large,
            key_len + obj_len,
            obj_len,
            begin,
            0,
            "TFile",
            file_name,
            "",
            dt,
            1,
        )?;
        let nbytes_name = key_len + names.len();
        let top = DirEntry {
            class: "TFile",
            name: file_name.to_string(),
            title: String::new(),
            record_at: begin + nbytes_name as u64,
            ctime: dt,
            nbytes_keys: 0,
            nbytes_name: nbytes_name as u32,
            seek_dir: begin,
            seek_parent: 0,
            seek_keys: 0,
            uuid,
        };

        writer.seek(SeekFrom::Start(0))?;
        let mut fw = FileWriter {
            writer,
            layout,
            hard_limit,
            single_basket_flat_trees: false,
            needs_ext_streamer: false,
            extra_streamers: None,
            dirs: vec![DirNode::new(top)],
        };
        fw.append(&[&[0; BEGIN], &key, &names.0, &[0; DIR_RECORD]])?;
        Ok(fw)
    }

    /// Append `parts` contiguously as one record.
    fn append(&mut self, parts: &[&[u8]]) -> Result<(), WriteError> {
        let nbytes = parts.iter().map(|part| part.len()).sum();
        let bytes = self.layout.pos.saturating_add(nbytes as u64);
        if let Some(limit) = self.hard_limit.filter(|&limit| bytes > limit) {
            return Err(WriteError::TooLarge { bytes, limit });
        }
        for part in parts {
            self.writer.write_all(part)?;
        }
        self.layout.advance(nbytes);
        Ok(())
    }

    /// Ensure directory `path` (e.g. `""`, `"a"`, `"a/b/c"`) exists, creating any missing subdirectories along the way.
    pub fn mkdir(&mut self, path: &str) -> Result<(), WriteError> {
        self.ensure_dir(path)?;
        Ok(())
    }

    fn ensure_dir(&mut self, path: &str) -> Result<usize, WriteError> {
        let mut dir_id = 0;
        for name in split_dir_path(path)? {
            dir_id = match self.dirs[dir_id].children.get(name) {
                Some(&child) => child,
                None => {
                    let entry = self.create_dir(dir_id, name)?;
                    let child = self.dirs.len();
                    self.dirs.push(DirNode::new(entry));
                    self.dirs[dir_id].children.insert(name.to_string(), child);
                    child
                }
            };
        }
        Ok(dir_id)
    }

    /// Parse incoming `TStreamerInfo` `TList` bytes (with `TBuffer` displacement `origin`) and merge any
    /// additional `(class, version)` entries and schema rules into the `StreamerInfo` written by [`Self::finish`].
    pub(crate) fn merge_streamer_infos(
        &mut self,
        data: &[u8],
        origin: usize,
    ) -> Result<(), WriteError> {
        let incoming = RawStreamerList::parse(data, origin)?;
        match &mut self.extra_streamers {
            Some(existing) => existing.merge_from(&incoming),
            None => self.extra_streamers = Some(incoming),
        }
        Ok(())
    }

    /// Ensure directory `dir` exists and return its on-disk `fSeekDir` (`pdir`) offset.
    pub(crate) fn dir_seek(&mut self, dir: &str) -> Result<u64, WriteError> {
        let dir_id = self.ensure_dir(dir)?;
        Ok(self.dir_offset(dir_id))
    }

    /// Write an arbitrary pre-serialized object record into directory `dir` under key `(class, name, title)`.
    ///
    /// Computes the exact output `TKey` header length (`key_len`) and passes it to `build_record(key_len)` so
    /// the caller can compute `TBuffer` class/object back-reference displacements relative to the output key.
    pub(crate) fn add_raw_object(
        &mut self,
        dir: &str,
        class: &str,
        name: &str,
        title: &str,
        build_record: impl FnOnce(usize) -> Result<Vec<u8>, WriteError>,
    ) -> Result<(), WriteError> {
        check_name(name, class)?;
        check_key(class, name, title)?;
        let dir_id = self.ensure_dir(dir)?;
        let cycle = self.new_cycle(dir_id, class, name)?;
        let (label, pdir) = (Label { class, name, title }, self.dir_offset(dir_id));
        let record = build_record(self.layout.key_len(label, pdir)?)?;
        let placed = self.write_object(label, pdir, cycle, &record)?;
        self.list_key(dir_id, name, placed.header);
        Ok(())
    }

    fn add(&mut self, dir: &str, object: &dyn StoredObject) -> Result<(), WriteError> {
        object.check()?;
        let dir_id = self.ensure_dir(dir)?;
        self.add_object(dir_id, object)
    }

    /// Add a histogram to directory `dir` (`""` for the top directory).
    pub fn add_histogram(&mut self, dir: &str, histogram: &Histogram) -> Result<(), WriteError> {
        self.add(dir, histogram)
    }

    /// Add a profile (`TProfile`, `TProfile2D`, or `TProfile3D`) to directory `dir`.
    pub fn add_profile(&mut self, dir: &str, profile: &Profile) -> Result<(), WriteError> {
        self.add(dir, profile)
    }

    /// Add a graph (`TGraph`, `TGraphErrors`, or `TGraphAsymmErrors`) to directory `dir`.
    pub fn add_graph(&mut self, dir: &str, graph: &Graph) -> Result<(), WriteError> {
        self.add(dir, graph)
    }

    /// Add a `TEfficiency` to directory `dir`.
    pub fn add_efficiency(&mut self, dir: &str, efficiency: &Efficiency) -> Result<(), WriteError> {
        self.add(dir, efficiency)
    }

    /// Add a `TParameter<T>` to directory `dir`.
    pub fn add_parameter(&mut self, dir: &str, parameter: &Parameter) -> Result<(), WriteError> {
        self.add(dir, parameter)
    }

    /// Add a `TObjString` under key `name` in directory `dir`.
    pub fn add_obj_string(
        &mut self,
        dir: &str,
        name: &str,
        obj: &ObjString,
    ) -> Result<(), WriteError> {
        self.add(dir, &Keyed { name, object: obj })
    }

    /// Add a `TNamed` to directory `dir`.
    pub fn add_named(&mut self, dir: &str, named: &Named) -> Result<(), WriteError> {
        self.add(dir, &named.keyed())
    }

    /// Add a `TNamed` under key `key_name` in directory `dir` (preserving `named.name` inside the object record).
    pub(crate) fn add_named_as(
        &mut self,
        dir: &str,
        key_name: &str,
        named: &Named,
    ) -> Result<(), WriteError> {
        let keyed = Keyed {
            name: key_name,
            object: named,
        };
        self.add(dir, &keyed)
    }

    /// Add an in-memory [`Tree`] to directory `dir`, splitting columns into multi-basket streams according to
    /// [`Options::basket_size`].
    pub fn add_tree(&mut self, dir: &str, tree: &Tree) -> Result<(), WriteError> {
        let dir_id = self.ensure_dir(dir)?;
        let basket_size = self.layout.basket_size as u64;
        let in_column_order = self.single_basket_flat_trees
            && self.layout.auto_flush == 0
            && tree.columns.iter().all(|(_, column)| {
                let bytes = column.scalar_byte_len();
                bytes.is_some_and(|bytes| bytes <= basket_size)
            });
        let target = Target::Writer(self);
        let mut tw = TreeWriter::new(target, dir_id, &tree.name, &tree.title, tree.branch_specs())?;
        tw.in_column_order = in_column_order;
        tw.fill_batch_refs(&tree.column_refs())?;
        tw.finish()
    }

    /// Create a streaming [`TreeWriter`] for a new `TTree` in directory `dir`.
    pub fn create_tree<'a>(
        &'a mut self,
        dir: &str,
        name: &str,
        title: &str,
        branches: Vec<BranchSpec>,
    ) -> Result<TreeWriter<'a, W>, WriteError> {
        let dir_id = self.ensure_dir(dir)?;
        TreeWriter::new(Target::Writer(self), dir_id, name, title, branches)
    }

    /// Create a streaming [`RNTupleStream`] for a new Format 1.0 `ROOT::RNTuple` in directory `dir`.
    pub fn create_rntuple<'a>(
        &'a mut self,
        dir: &str,
        name: &str,
        schema: RNTupleSchema,
        options: RNTupleWriteOptions,
    ) -> Result<RNTupleStream<'a, W>, WriteError> {
        RNTupleAnchor::new(name, &schema.description).check()?;
        let dir_id = self.ensure_dir(dir)?;
        RNTupleStream::new(Target::Writer(self), dir_id, name, schema, options)
    }

    /// Finalize the file: write all directory key lists, `StreamerInfo`, `TFree`, patch directory records and the
    /// 100-byte `TFile` header, flush `W`, and return it.
    pub fn finish(mut self) -> Result<W, WriteError> {
        let begin = self.layout.begin;
        let mut dirs = std::mem::take(&mut self.dirs);
        // Children first, then the top directory.
        for DirNode { entry, keys, .. } in dirs.iter_mut().rev() {
            let list = key_list(entry.label(), keys.iter().map(Vec::as_slice))?;
            *keys = Vec::new();
            let placed = self.write_record(entry.label(), entry.seek_dir, 1, list.len(), &list)?;
            entry.seek_keys = placed.seek;
            entry.nbytes_keys = placed.nbytes as u32;
        }

        let key_len = self.layout.key_len(STREAMER_INFO_LABEL, begin)?;
        let infos = match self.extra_streamers.take() {
            Some(extra) => {
                let mut infos = RawStreamerList::built_in(self.needs_ext_streamer);
                infos.merge_from(&extra);
                Cow::Owned(infos.encode(key_len))
            }
            None if self.layout.rntuple_only => Cow::Owned(rntuple_streamer_info(key_len)),
            None => built_in_list(self.needs_ext_streamer, key_len),
        };
        let info = self.write_object(STREAMER_INFO_LABEL, begin, 1, &infos)?;

        let top = &dirs[0].entry;
        let nbytes_free = self.layout.appended_free_len(top.label(), &[]);
        let end = self.layout.pos + nbytes_free as u64;
        let list = free_list(&[], end, self.layout.is_large)?;
        let free = self.write_record(top.label(), begin, 1, list.len(), &list)?;
        debug_assert_eq!(self.layout.pos, end);

        for DirNode { entry, .. } in &dirs {
            self.writer.seek(SeekFrom::Start(entry.record_at))?;
            self.writer.write_all(&entry.record(&self.layout)?)?;
        }
        let header = file_header_bytes(
            self.layout.is_large,
            FILE_VERSION,
            begin as u32,
            end,
            free.seek,
            free.nbytes as u32,
            1,
            top.nbytes_name,
            self.layout.setting,
            info.seek,
            info.nbytes as u32,
            &self.layout.uuid,
        )?;
        self.writer.seek(SeekFrom::Start(0))?;
        self.writer.write_all(&header)?;
        self.writer.seek(SeekFrom::Start(end))?;
        self.writer.flush()?;
        Ok(self.writer)
    }
}

impl<W: Write + Seek> RecordWriter for FileWriter<W> {
    fn layout(&self) -> &Layout {
        &self.layout
    }

    fn place(
        &mut self,
        header_len: usize,
        header: &dyn Fn(u64) -> Result<Vec<u8>, WriteError>,
        payload: &[u8],
    ) -> Result<Placed, WriteError> {
        let seek = self.layout.pos;
        let header = header(seek)?;
        self.append(&[&header, payload])?;
        Ok(Placed {
            seek,
            nbytes: header_len + payload.len(),
            header,
        })
    }

    fn dir_offset(&self, dir_id: usize) -> u64 {
        self.dirs[dir_id].entry.seek_dir
    }

    fn new_cycle(&self, dir_id: usize, what: &str, name: &str) -> Result<u16, WriteError> {
        let new = !self.dirs[dir_id].names.contains(name);
        require(new, || already_held(what, name))?;
        Ok(1)
    }

    fn list_key(&mut self, dir_id: usize, name: &str, header: Vec<u8>) {
        self.dirs[dir_id].names.insert(name.to_string());
        self.dirs[dir_id].keys.push(header);
    }

    fn describe(&mut self, object: &dyn StoredObject) {
        self.needs_ext_streamer |= object.needs_extended_streamer_info();
    }
}

/// Target file writer (`FileWriter` or `FileUpdater`) backing a [`TreeWriter`] or [`RNTupleStream`].
pub(crate) enum Target<'a, W> {
    Writer(&'a mut FileWriter<W>),
    Updater(&'a mut FileUpdater<W>),
}

impl<W: Write + Seek> Target<'_, W> {
    fn records(&mut self) -> &mut (dyn RecordWriter + '_) {
        match self {
            Target::Writer(writer) => *writer,
            Target::Updater(updater) => *updater,
        }
    }
}

impl<W: Write + Seek> RBlobSink for FileWriter<W> {
    fn write_rblob(&mut self, payload: &[u8], uncompressed_len: usize) -> Result<u64, WriteError> {
        // Page lengths are determined by element counts; clamp `obj_len` in the key header to u32::MAX if larger.
        self.write_blob(payload, uncompressed_len.min(MAX_OBJECT_SIZE))
    }
}

impl<W: Write + Seek> RBlobSink for Target<'_, W> {
    fn write_rblob(&mut self, payload: &[u8], uncompressed_len: usize) -> Result<u64, WriteError> {
        self.records().write_blob(payload, uncompressed_len)
    }
}

/// Directory-level `ROOT::RNTuple` anchor record pointing to the RNTuple header and footer envelopes.
pub(crate) struct RNTupleAnchor<'a> {
    name: &'a str,
    title: &'a str,
    pub record: Vec<u8>,
}

impl<'a> RNTupleAnchor<'a> {
    pub fn new(name: &'a str, title: &'a str) -> Self {
        let record = Vec::new();
        RNTupleAnchor {
            name,
            title,
            record,
        }
    }
}

impl StoredObject for RNTupleAnchor<'_> {
    fn what(&self) -> &'static str {
        "RNTuple"
    }

    fn label(&self) -> Label<'_> {
        Label {
            class: "ROOT::RNTuple",
            name: self.name,
            title: self.title,
        }
    }

    fn check(&self) -> Result<(), WriteError> {
        check_name(self.name, "RNTuple")?;
        check_key("ROOT::RNTuple", self.name, self.title)
    }

    fn record(&self, _key_len: usize) -> Vec<u8> {
        self.record.clone()
    }

    fn classes(&self) -> Vec<(&'static str, i32)> {
        vec![("ROOT::RNTuple", 2)]
    }

    fn needs_extended_streamer_info(&self) -> bool {
        true
    }
}

/// Streaming Format 1.0 `ROOT::RNTuple` writer inside a [`FileWriter`] or [`FileUpdater`].
///
/// Streams pages and envelopes as opaque `RBlob` keys directly into the enclosing `TFile`, writing the
/// `ROOT::RNTuple` anchor key into its directory when [`RNTupleStream::finish`] is called.
#[must_use = "call finish() to write the RNTuple footer and anchor key"]
pub struct RNTupleStream<'a, W: Write + Seek> {
    dir_id: usize,
    name: String,
    title: String,
    pub(crate) writer: RNTupleWriter<Target<'a, W>>,
}

impl<'a, W: Write + Seek> RNTupleStream<'a, W> {
    pub(super) fn new(
        mut target: Target<'a, W>,
        dir_id: usize,
        name: &str,
        schema: RNTupleSchema,
        options: RNTupleWriteOptions,
    ) -> Result<Self, WriteError> {
        target.records().new_cycle(dir_id, "RNTuple", name)?;
        Ok(RNTupleStream {
            dir_id,
            name: name.to_string(),
            title: schema.description.clone(),
            writer: RNTupleWriter::new(target, name, schema, options)?,
        })
    }

    /// Total number of entries filled so far.
    pub fn entries(&self) -> u64 {
        self.writer.entries()
    }

    /// Append one entry (one [`crate::rntuple::EntryValue`] per top-level field, in schema order).
    pub fn fill(&mut self, values: &[EntryValue]) -> Result<(), WriteError> {
        self.writer.fill(values)
    }

    /// Append a columnar batch (one [`crate::rntuple::FieldData`] per top-level field, all of equal length).
    pub fn fill_batch(&mut self, columns: &[FieldData]) -> Result<(), WriteError> {
        self.writer.fill_batch(columns)
    }

    /// Advance entry/cluster counters for a 0-field RNTuple in `O(clusters)` time with bounded cluster count.
    pub(crate) fn fill_empty(&mut self, count: u64) -> Result<(), WriteError> {
        self.writer.fill_empty(count)
    }

    /// Flush buffered pages and close the current cluster.
    pub fn commit_cluster(&mut self) -> Result<(), WriteError> {
        self.writer.commit_cluster()
    }

    /// Commit any open cluster and write a page-list envelope for all pending clusters as one cluster group.
    pub fn commit_cluster_group(&mut self) -> Result<(), WriteError> {
        self.writer.commit_cluster_group()
    }

    /// Finalize the RNTuple (write footer envelope and record its `ROOT::RNTuple` anchor key in its directory).
    pub fn finish(self) -> Result<(), WriteError> {
        let (record, mut target) = self.writer.finish_anchor()?;
        let anchor = RNTupleAnchor {
            name: &self.name,
            title: &self.title,
            record,
        };
        target.records().add_object(self.dir_id, &anchor)
    }
}

/// Maximum number of ready baskets buffered in one parallel compression wave.
const MAX_PARALLEL_BASKETS_PER_WAVE: usize = 64;
/// Maximum total uncompressed payload bytes buffered in one parallel compression wave.
const MAX_PARALLEL_BASKET_WAVE_BYTES: usize = 16 * 1024 * 1024;

/// Per-branch streaming state: written basket metadata plus the currently open basket buffer.
#[derive(Default)]
struct BranchState {
    max_count: i32,
    /// Per-branch target basket size override (falls back to the tree default when `None`).
    basket_size: Option<usize>,
    buf: Buf,
    /// Entry start offsets within `buf` for variable-size branches.
    entry_offsets: Vec<usize>,
    /// Number of entries currently buffered in `buf`.
    buffered: usize,
    first_entry: u64,
    baskets: Vec<PlacedBasket>,
}

/// Closed uncompressed basket queued for parallel compression and sequential writing.
struct PendingBasket {
    branch_idx: usize,
    meta: BasketMeta,
    payload: Vec<u8>,
}

/// Streaming multi-basket `TTree` writer created by [`FileWriter::create_tree`] or [`FileUpdater::create_tree`].
///
/// Call [`TreeWriter::fill_batch`] one or more times to append rows; each branch's basket is flushed automatically
/// whenever its uncompressed size reaches its target basket size (defaulting to [`Options::basket_size`],
/// overridable per branch via [`TreeWriter::set_branch_basket_size`]). When [`Options::auto_flush`] is positive,
/// all branches are additionally flushed synchronously every `auto_flush` entries so clusters align on disk and
/// `TTree::fAutoFlush` is recorded. When compression is enabled and multiple baskets flush together, baskets are
/// compressed in parallel across [`Options::compression_threads`] in deterministic order before being written
/// sequentially. Call [`TreeWriter::finish`] to flush remaining baskets and write the `TTree` metadata record.
#[must_use = "call finish() to flush remaining baskets and write the TTree metadata"]
pub struct TreeWriter<'a, W> {
    target: Target<'a, W>,
    dir_id: usize,
    pdir: u64,
    name: String,
    title: String,
    specs: Vec<BranchSpec>,
    validated: ValidatedSpecs,
    states: Vec<BranchState>,
    pending: Vec<PendingBasket>,
    pending_bytes: usize,
    entries: u64,
    entries_in_cluster: u64,
    pub(crate) basket_size: usize,
    /// Flush each branch's basket immediately after filling a batch (preserving column-major basket order).
    in_column_order: bool,
    poisoned: bool,
}

impl<'a, W: Write + Seek> TreeWriter<'a, W> {
    pub(super) fn new(
        mut target: Target<'a, W>,
        dir_id: usize,
        name: &str,
        title: &str,
        branches: Vec<BranchSpec>,
    ) -> Result<Self, WriteError> {
        let records = target.records();
        records.new_cycle(dir_id, "tree", name)?;
        let validated = validate_branch_specs(name, title, &branches)?;
        let pdir = records.dir_offset(dir_id);
        let basket_size = records.layout().basket_size;
        Ok(TreeWriter {
            target,
            dir_id,
            pdir,
            name: name.to_string(),
            title: title.to_string(),
            validated,
            states: branches.iter().map(|_| BranchState::default()).collect(),
            specs: branches,
            pending: Vec::new(),
            pending_bytes: 0,
            entries: 0,
            entries_in_cluster: 0,
            basket_size,
            in_column_order: false,
            poisoned: false,
        })
    }

    fn branch_basket_size(&self, idx: usize) -> usize {
        self.states[idx].basket_size.unwrap_or(self.basket_size)
    }

    fn check_not_poisoned(&self) -> Result<(), WriteError> {
        require(!self.poisoned, || {
            let name = &self.name;
            format!("tree {name:?}: writer is poisoned after an earlier write failure")
        })
    }

    /// Override the target uncompressed basket size (`TBranch::fBasketSize`) for branch `branch_name`.
    ///
    /// A `basket_size` of `0` resets the branch to [`DEFAULT_BASKET_SIZE`].
    pub fn set_branch_basket_size(
        &mut self,
        branch_name: &str,
        basket_size: usize,
    ) -> Result<&mut Self, WriteError> {
        self.check_not_poisoned()?;
        let mut specs = self.specs.iter();
        let idx = specs.position(|s| s.name == branch_name).ok_or_else(|| {
            let name = &self.name;
            invalid(format!("tree {name:?}: unknown branch {branch_name:?}"))
        })?;
        self.states[idx].basket_size = Some(if basket_size == 0 {
            DEFAULT_BASKET_SIZE
        } else {
            basket_size
        });
        Ok(self)
    }

    /// Append a batch of rows (one [`Column`] per declared [`BranchSpec`], in order), flushing baskets
    /// automatically when they reach their target basket size (and at cluster boundaries when `auto_flush > 0`).
    pub fn fill_batch(&mut self, columns: &[Column]) -> Result<(), WriteError> {
        let refs: Vec<&Column> = columns.iter().collect();
        self.fill_batch_refs(&refs)
    }

    pub(crate) fn fill_batch_refs(&mut self, columns: &[&Column]) -> Result<(), WriteError> {
        self.check_not_poisoned()?;
        // Validate every column, counter relationship, and per-row size limit BEFORE mutating any branch state.
        let (n, max_counts) = validate_columns(&self.name, &self.specs, &self.validated, columns)?;
        if n == 0 {
            return Ok(());
        }
        let entries = self.entries.saturating_add(n as u64);
        require(entries <= i64::MAX as u64, || {
            format!("tree {:?}: entry count overflows i64", self.name)
        })?;
        for (state, max_count) in self.states.iter_mut().zip(max_counts) {
            state.max_count = state.max_count.max(max_count);
        }
        let filled = self.append_rows(columns, n);
        self.poisoned = filled.is_err();
        filled
    }

    fn append_rows(&mut self, columns: &[&Column], n: usize) -> Result<(), WriteError> {
        // Without cluster auto-flush, flush each branch independently as its basket fills.
        let cluster_len = match self.target.records().layout().auto_flush {
            0 => u64::MAX,
            entries => entries as u64,
        };
        // Running value offset into each variable-size column for the next row.
        let mut values_at = vec![0; columns.len()];
        let mut row = 0;
        while row < n {
            let left_in_cluster = cluster_len - self.entries_in_cluster;
            let take = (n - row).min(usize::try_from(left_in_cluster).unwrap_or(usize::MAX));
            for (i, column) in columns.iter().enumerate() {
                let rows = row..row + take;
                match self.specs[i].kind.fixed_entry_width() {
                    Some(width) => self.append_fixed(i, column, rows, width)?,
                    None => self.append_variable(i, column, rows, &mut values_at[i])?,
                }
                if self.in_column_order {
                    self.close_basket(i)?;
                }
            }
            row += take;
            self.entries += take as u64;
            self.entries_in_cluster += take as u64;
            if self.entries_in_cluster == cluster_len {
                self.close_all_baskets()?;
                self.entries_in_cluster = 0;
            }
        }
        self.write_pending()
    }

    fn append_fixed(
        &mut self,
        idx: usize,
        column: &Column,
        rows: Range<usize>,
        width: usize,
    ) -> Result<(), WriteError> {
        let capacity = (self.branch_basket_size(idx) / width).clamp(1, MAX_OBJECT_SIZE / width);
        let mut row = rows.start;
        while row < rows.end {
            let state = &mut self.states[idx];
            if state.buffered == 0 {
                state.first_entry = self.entries + (row - rows.start) as u64;
            }
            // Flush first if the basket already exceeds a target size lowered since the previous entry.
            let take = (rows.end - row).min(capacity.saturating_sub(state.buffered));
            column.append_fixed_range(row, row + take, &mut state.buf.0);
            state.buffered += take;
            row += take;
            if state.buffered >= capacity {
                self.close_basket(idx)?;
            }
        }
        Ok(())
    }

    fn append_variable(
        &mut self,
        idx: usize,
        column: &Column,
        rows: Range<usize>,
        values_at: &mut usize,
    ) -> Result<(), WriteError> {
        let basket_size = self.branch_basket_size(idx);
        // Variable-size basket offset table adds `entries + 2` 4-byte slots (count + entries + sentinel).
        let table_len = |entries: usize| 4 * (entries + 2);
        for row in rows.clone() {
            let state = &self.states[idx];
            let grown = state.buf.len() + column.variable_entry_len(row);
            if state.buffered > 0 && grown + table_len(state.buffered + 1) > MAX_OBJECT_SIZE {
                self.close_basket(idx)?;
            }
            let state = &mut self.states[idx];
            if state.buffered == 0 {
                state.first_entry = self.entries + (row - rows.start) as u64;
            }
            state.entry_offsets.push(state.buf.len());
            column.append_variable_entry(row, values_at, &mut state.buf);
            state.buffered += 1;
            if state.buf.len() + table_len(state.buffered) >= basket_size {
                self.close_basket(idx)?;
            }
        }
        Ok(())
    }

    /// Close the open basket of branch `idx` and queue it for compression, if non-empty.
    fn close_basket(&mut self, idx: usize) -> Result<(), WriteError> {
        let buffer_size = self.branch_basket_size(idx);
        let BranchSpec { name, kind } = &self.specs[idx];
        let state = &mut self.states[idx];
        if state.buffered == 0 {
            return Ok(());
        }
        let key_len = basket_key_len(name, &self.name);
        let mut payload = std::mem::take(&mut state.buf).0;
        let last = key_len + payload.len();
        if kind.is_variable() {
            append_entry_offsets(&mut payload, &state.entry_offsets, key_len);
            state.entry_offsets.clear();
        }
        self.pending_bytes += payload.len();
        self.pending.push(PendingBasket {
            branch_idx: idx,
            meta: BasketMeta {
                buffer_size,
                nev_buf_size: kind.basket_nev_buf_size(),
                entries: std::mem::take(&mut state.buffered),
                first_entry: state.first_entry,
                obj_len: payload.len(),
                last,
            },
            payload,
        });
        if self.pending.len() >= MAX_PARALLEL_BASKETS_PER_WAVE
            || self.pending_bytes >= MAX_PARALLEL_BASKET_WAVE_BYTES
        {
            self.write_pending()?;
        }
        Ok(())
    }

    /// Close and flush open baskets across all branches.
    fn close_all_baskets(&mut self) -> Result<(), WriteError> {
        for idx in 0..self.specs.len() {
            self.close_basket(idx)?;
        }
        self.write_pending()
    }

    /// Compress queued baskets in parallel and write them in deterministic close order.
    fn write_pending(&mut self) -> Result<(), WriteError> {
        let mut baskets = std::mem::take(&mut self.pending);
        let total_bytes = std::mem::take(&mut self.pending_bytes);
        let layout = self.target.records().layout();
        let (compression, threads) = (layout.compression, layout.compression_threads);
        if compression.is_compressed() {
            let pack = move |_, basket: PendingBasket| -> Result<PendingBasket, WriteError> {
                let raw = &basket.payload;
                let payload = match compress::pack(raw, compression, compress::COMPRESS_ABOVE) {
                    Cow::Owned(packed) => packed,
                    Cow::Borrowed(_) => basket.payload,
                };
                Ok(PendingBasket { payload, ..basket })
            };
            baskets = crate::parallel::try_map_indexed_owned(threads, total_bytes, baskets, pack)?;
        }
        for basket in baskets {
            self.write_basket(basket.branch_idx, 0, &basket.meta, &basket.payload)?;
        }
        Ok(())
    }

    fn write_basket(
        &mut self,
        branch_idx: usize,
        cycle: u16,
        meta: &BasketMeta,
        payload: &[u8],
    ) -> Result<(), WriteError> {
        let branch = &self.specs[branch_idx].name;
        let (records, pdir) = (self.target.records(), self.pdir);
        let placed = records.write_basket(true, branch, &self.name, pdir, cycle, meta, payload)?;
        self.states[branch_idx].baskets.push(placed);
        Ok(())
    }

    /// Append a pre-encoded (already compressed or raw) basket directly to branch `branch_idx` without decompressing
    /// or recompressing `payload`. Requires the branch to have no buffered rows waiting in memory.
    pub(crate) fn append_raw_basket(
        &mut self,
        branch_idx: usize,
        meta: &BasketMeta,
        payload: &[u8],
    ) -> Result<(), WriteError> {
        self.check_not_poisoned()?;
        debug_assert_eq!(self.states[branch_idx].buffered, 0);
        let cycle = self.states[branch_idx].baskets.len().min(i16::MAX as usize);
        let written = self.write_basket(branch_idx, cycle as u16, meta, payload);
        self.poisoned = written.is_err();
        written
    }

    /// Record the total entry count after raw-basket copying.
    pub(crate) fn set_total_entries(&mut self, entries: u64) {
        self.entries = entries;
    }

    /// Raise a counter branch's recorded `TLeaf::fMaximum` (used during fast raw-basket copying).
    pub(crate) fn raise_counter_max(&mut self, branch_idx: usize, max_count: i32) {
        let state = &mut self.states[branch_idx];
        state.max_count = state.max_count.max(max_count);
    }

    /// Flush any remaining buffered baskets and write the `TTree` metadata record and key to the file.
    pub fn finish(mut self) -> Result<(), WriteError> {
        self.check_not_poisoned()?;
        self.close_all_baskets()?;
        let branch = |(i, spec): (usize, _)| BranchRecord {
            spec,
            baskets: &self.states[i].baskets,
            basket_size: self.states[i].basket_size.unwrap_or(self.basket_size),
            is_counter: self.validated.is_counter[i],
            max_count: self.states[i].max_count,
            counter_idx: self.validated.counter_idx[i],
        };
        let branches = self.specs.iter().enumerate().map(branch).collect();
        let records = self.target.records();
        let record = TreeRecord {
            name: &self.name,
            title: &self.title,
            entries: self.entries,
            branches,
            compress: records.layout().setting,
            auto_flush: records.layout().auto_flush,
        };
        records.add_object(self.dir_id, &record)
    }
}

#[cfg(test)]
mod tests {
    use super::super::record::{dir_record_for, tfree_payload};
    use super::super::streamers::STREAMER_INFO_EXT;
    use super::super::tree::basket_key_len_for;
    use super::super::STREAMER_INFO;
    use super::*;
    use crate::cursor::Cursor;
    use crate::write::buf::Classes;
    use std::io::Cursor as IoCursor;

    #[test]
    fn raw_streamer_list_roundtrips_byte_for_byte() {
        for (label, blob) in [("baseline", STREAMER_INFO), ("ext", STREAMER_INFO_EXT)] {
            let parsed = RawStreamerList::parse(blob, 64).unwrap();
            let reencoded = parsed.encode(64);
            assert_eq!(
                reencoded, blob,
                "{label} streamer info round-trip at origin 64"
            );
            // Re-basing to 72 produces valid parseable StreamerInfo at origin 72!
            let rebased = parsed.encode(72);
            assert_eq!(rebased.len(), blob.len(), "{label} rebased length matches");
            let infos = crate::streamer_info::parse_streamer_infos(&rebased, 72).unwrap();
            assert!(!infos.is_empty(), "{label} rebased parses cleanly");
        }
    }

    #[test]
    fn rblob_sink_and_rntuple_anchor_write_expected_keys() {
        let opts = Options {
            time: Some(1_795_700_525),
            uuid: Some([0x22; 16]),
            ..Options::default()
        };
        let mut fw = FileWriter::new(IoCursor::new(Vec::new()), "rnt.root", &opts).unwrap();
        let payload = b"hello rblob payload";
        let payload_off = fw.write_rblob(payload, payload.len()).unwrap();
        let mut anchor = RNTupleAnchor::new("ntpl", "my rntuple");
        anchor.record = b"dummy-anchor-bytes".to_vec();
        fw.add("", &anchor).unwrap();
        let bytes = fw.finish().unwrap().into_inner();
        assert_eq!(
            &bytes[payload_off as usize..payload_off as usize + payload.len()],
            payload
        );
        let key_off = payload_off - 42;
        let k =
            crate::file::parse_key(&mut Cursor::new(&bytes[key_off as usize..], key_off)).unwrap();
        assert_eq!(
            (
                k.version,
                k.key_len,
                k.cycle,
                k.class_name.as_str(),
                k.name.as_str(),
                k.seek_key,
                k.seek_pdir
            ),
            (1004, 42, 1, "RBlob", "", key_off, 100)
        );
        let rf = crate::RootFile::open(crate::source::MemorySource(bytes)).unwrap();
        assert_eq!(rf.key("ntpl").unwrap().class_name, "ROOT::RNTuple");
        assert!(rf
            .streamer_infos()
            .unwrap()
            .iter()
            .any(|si| si.class == "ROOT::RNTuple" && si.version == 2));
    }

    #[test]
    fn raw_streamer_list_rejects_hostile_huge_counts_without_oom() {
        // 1. Huge top-level TList count (n = i32::MAX)
        let mut b = Buf::default();
        b.versioned(5, |b| {
            b.tobject(0).string("").i32(i32::MAX);
        });
        assert!(matches!(
            RawStreamerList::parse(&b.0, 64),
            Err(WriteError::Invalid(_))
        ));

        // 2. Huge TObjArray element count (an = i32::MAX) inside a TStreamerInfo
        let mut b = Buf::default();
        let mut classes = Classes::new(64);
        b.versioned(5, |b| {
            b.tobject(0).string("").i32(1);
            classes.object(b, "TStreamerInfo", |b, classes| {
                b.versioned(9, |b| {
                    b.tnamed("Evil", "", 0).u32(0).i32(1);
                    classes.object(b, "TObjArray", |b, _| {
                        b.versioned(3, |b| {
                            b.tobject(0).string("").i32(i32::MAX).i32(0);
                        });
                    });
                });
            });
            b.u8(0);
        });
        assert!(matches!(
            RawStreamerList::parse(&b.0, 64),
            Err(WriteError::Invalid(_))
        ));

        // 3. Huge listOfRules TList count (rn = i32::MAX)
        let mut b = Buf::default();
        let mut classes = Classes::new(64);
        b.versioned(5, |b| {
            b.tobject(0).string("").i32(1);
            classes.object(b, "TList", |b, _| {
                b.versioned(5, |b| {
                    b.tobject(0).string("listOfRules").i32(i32::MAX);
                });
            });
            b.u8(0);
        });
        assert!(matches!(
            RawStreamerList::parse(&b.0, 64),
            Err(WriteError::Invalid(_))
        ));
    }

    #[test]
    fn checked_32bit_offsets_reject_overflow() {
        let over = (i32::MAX as u64) + 1;
        assert!(matches!(
            key_header_for(false, 64, 32, over, 100, "TH1D", "h", "", 0, 1),
            Err(WriteError::TooLarge { bytes, .. }) if bytes == over
        ));
        assert!(matches!(
            key_header_for(false, 64, 32, 100, over, "TH1D", "h", "", 0, 1),
            Err(WriteError::TooLarge { bytes, .. }) if bytes == over
        ));
        assert!(matches!(
            dir_record_for(false, 0, 0, 64, 64, 100, 0, over, &[0; 16]),
            Err(WriteError::TooLarge { bytes, .. }) if bytes == over
        ));
        assert!(matches!(
            file_header_bytes(false, FILE_VERSION, 100, over, 100, 64, 1, 64, 0, 100, 64, &[0; 16]),
            Err(WriteError::TooLarge { bytes, .. }) if bytes == over
        ));
        assert!(matches!(
            file_header_bytes(false, FILE_VERSION, 100, 200, 100, 64, 1, 64, 0, over, 64, &[0; 16]),
            Err(WriteError::TooLarge { bytes, .. }) if bytes == over
        ));
        assert!(matches!(
            tfree_payload(&[(over, 100)], false),
            Err(WriteError::TooLarge { bytes, .. }) if bytes == over
        ));
    }

    #[test]
    fn raw_object_dir_seek_merge_streamers_and_v4_raw_basket_helpers() {
        let opts = Options {
            time: Some(1_795_700_525),
            uuid: Some([0x44; 16]),
            ..Options::default()
        };
        let mut fw = FileWriter::new(IoCursor::new(Vec::new()), "raw_helpers.root", &opts).unwrap();

        // 1. dir_seek returns BEGIN (100) for top dir and creates + resolves nested subdirs consistently.
        assert_eq!(fw.dir_seek("").unwrap(), BEGIN as u64);
        assert_eq!(fw.dir_seek("/").unwrap(), BEGIN as u64);
        let sub_seek = fw.dir_seek("nested/sub").unwrap();
        assert!(sub_seek > BEGIN as u64);
        assert_eq!(fw.dir_seek("nested/sub").unwrap(), sub_seek);

        // 2. merge_streamer_infos parses incoming StreamerInfo (STREAMER_INFO_EXT has ROOT::RNTuple + TEfficiency)
        //    even when needs_ext_streamer is false, and merges cleanly into finish().
        fw.merge_streamer_infos(STREAMER_INFO_EXT, 64).unwrap();

        // 3. add_raw_object passes exact key_len to build_record, writes the object, and enforces unique names.
        let named = Named::new("raw_item", "raw title");
        let mut observed_kl = 0usize;
        fw.add_raw_object("nested/sub", "TNamed", "raw_item", "raw title", |kl| {
            observed_kl = kl;
            Ok(named.keyed().record(kl))
        })
        .unwrap();
        assert_eq!(
            observed_kl,
            key_len_for(false, "TNamed", "raw_item", "raw title")
        );
        assert!(matches!(
            fw.add_raw_object("nested/sub", "TNamed", "raw_item", "dup", |kl| Ok(named
                .keyed()
                .record(kl))),
            Err(WriteError::Invalid(_))
        ));

        // 4. write_basket supports both v4 (32-bit) and v1004 (64-bit) basket headers.
        let raw_payload = [0x11u8, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88];
        let kl_v4 = basket_key_len_for(false, "x", "t");
        let placed_v4 = fw
            .write_basket(
                false,
                "x",
                "t",
                sub_seek,
                1,
                &BasketMeta {
                    buffer_size: 32_000,
                    nev_buf_size: 8,
                    entries: 1,
                    first_entry: 0,
                    obj_len: raw_payload.len(),
                    last: kl_v4 + raw_payload.len(),
                },
                &raw_payload,
            )
            .unwrap();
        let kl_v1004 = basket_key_len_for(true, "x", "t");
        let placed_v1004 = fw
            .write_basket(
                true,
                "x",
                "t",
                sub_seek,
                2,
                &BasketMeta {
                    buffer_size: 32_000,
                    nev_buf_size: 8,
                    entries: 1,
                    first_entry: 1,
                    obj_len: raw_payload.len(),
                    last: kl_v1004 + raw_payload.len(),
                },
                &raw_payload,
            )
            .unwrap();
        assert_eq!(placed_v1004.nbytes - placed_v4.nbytes, 8);

        let bytes = fw.finish().unwrap().into_inner();
        let k_v4 = crate::file::parse_key(&mut Cursor::new(
            &bytes[placed_v4.seek as usize..],
            placed_v4.seek,
        ))
        .unwrap();
        let k_v1004 = crate::file::parse_key(&mut Cursor::new(
            &bytes[placed_v1004.seek as usize..],
            placed_v1004.seek,
        ))
        .unwrap();
        assert_eq!(
            (k_v4.version, k_v4.key_len as usize, k_v4.seek_pdir),
            (4, kl_v4, sub_seek)
        );
        assert_eq!(
            (k_v1004.version, k_v1004.key_len as usize, k_v1004.seek_pdir),
            (1004, kl_v1004, sub_seek)
        );

        let rf = crate::RootFile::open(crate::source::MemorySource(bytes)).unwrap();
        assert_eq!(
            rf.named_at("nested/sub/raw_item").unwrap().title,
            "raw title"
        );
        assert!(rf
            .streamer_infos()
            .unwrap()
            .iter()
            .any(|si| si.class == "ROOT::RNTuple" && si.version == 2));
        assert!(rf
            .streamer_infos()
            .unwrap()
            .iter()
            .any(|si| si.class == "TEfficiency" && si.version == 2));
    }
}
