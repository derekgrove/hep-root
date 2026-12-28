//! Shared ROOT on-disk record layer used by [`super::FileWriter`] (append-only) and
//! [`super::FileUpdater`] (gap-reusing): `TKey`, `TDirectory`, `TFile` header, `TFree`,
//! key lists, `TBasket`, and `RBlob` serialization.

use super::buf::{string_len, Buf};
use super::compress::{self, Compression};
use super::tree::{basket_key_len_for, PlacedBasket};
use super::{
    check_key, invalid, random_uuid, require, validate_file_options, Options, WriteError, BEGIN,
    DEFAULT_BASKET_SIZE, DIR_RECORD, MAX_FILE_SIZE, MAX_OBJECT_SIZE,
};
use crate::cursor::Cursor;

/// Serialized key header length of an `RBlob` (64-bit key with empty name and title).
const RBLOB_KEY_LEN: usize = 42;

/// Identifying `(class, name, title)` triple stored in a `TKey` header.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Label<'a> {
    pub class: &'a str,
    pub name: &'a str,
    pub title: &'a str,
}

/// `TKey` label for the file's `StreamerInfo` list record.
pub(crate) const STREAMER_INFO_LABEL: Label<'static> = Label {
    class: "TList",
    name: "StreamerInfo",
    title: "Doubly linked list",
};

/// `TKey` header length for small (32-bit, v4) or large (64-bit, v1004) keys.
pub(crate) fn key_len_for(is_large: bool, class: &str, name: &str, title: &str) -> usize {
    (if is_large { 34 } else { 26 }) + string_len(class) + string_len(name) + string_len(title)
}

fn checked_i32(value: usize, what: &str) -> Result<i32, WriteError> {
    i32::try_from(value).map_err(|_| invalid(format!("{what} ({value}) exceeds {}", i32::MAX)))
}

fn checked_i16(value: usize, what: &str) -> Result<i16, WriteError> {
    i16::try_from(value).map_err(|_| invalid(format!("{what} ({value}) exceeds {}", i16::MAX)))
}

/// Append file offsets as big-endian 64-bit (`is_large`) or 32-bit values.
fn put_offsets(b: &mut Buf, is_large: bool, offsets: &[u64]) -> Result<(), WriteError> {
    let limit = if is_large {
        i64::MAX as u64
    } else {
        i32::MAX as u64
    };
    for &offset in offsets {
        if offset > limit {
            let bytes = offset;
            return Err(WriteError::TooLarge { bytes, limit });
        }
        if is_large {
            b.i64(offset as i64);
        } else {
            b.i32(offset as i32);
        }
    }
    Ok(())
}

/// Build a `TKey` header (v4 for 32-bit seeks, v1004 for 64-bit seeks).
#[allow(clippy::too_many_arguments)]
pub(crate) fn key_header_for(
    is_large: bool,
    nbytes: usize,
    objlen: usize,
    seek: u64,
    pdir: u64,
    class: &str,
    name: &str,
    title: &str,
    dt: u32,
    cycle: u16,
) -> Result<Vec<u8>, WriteError> {
    let key_len = key_len_for(is_large, class, name, title);
    let mut b = Buf(Vec::with_capacity(key_len));
    b.i32(checked_i32(nbytes, "TKey nbytes")?)
        .i16(if is_large { 1004 } else { 4 })
        .i32(checked_i32(objlen, "TKey objlen")?)
        .u32(dt)
        .i16(checked_i16(key_len, "TKey keylen")?)
        .i16(checked_i16(cycle as usize, "TKey cycle")?);
    put_offsets(&mut b, is_large, &[seek, pdir])?;
    b.string(class).string(name).string(title);
    Ok(b.0)
}

/// Build a 60-byte `TDirectory` record: v5 (32-bit seeks + 12 zero pad bytes) or v1005 (64-bit seeks).
#[allow(clippy::too_many_arguments)]
pub(crate) fn dir_record_for(
    is_large: bool,
    ctime: u32,
    mtime: u32,
    nbytes_keys: usize,
    nbytes_name: usize,
    seek_dir: u64,
    seek_parent: u64,
    seek_keys: u64,
    uuid: &[u8; 16],
) -> Result<Vec<u8>, WriteError> {
    let mut b = Buf(Vec::with_capacity(DIR_RECORD));
    b.i16(if is_large { 1005 } else { 5 })
        .u32(ctime)
        .u32(mtime)
        .i32(checked_i32(nbytes_keys, "TDirectory nbytes_keys")?)
        .i32(checked_i32(nbytes_name, "TDirectory nbytes_name")?);
    put_offsets(&mut b, is_large, &[seek_dir, seek_parent, seek_keys])?;
    b.u16(1).bytes(uuid);
    b.0.resize(DIR_RECORD, 0);
    Ok(b.0)
}

/// Build the 100-byte `TFile` header (32-bit small file or 64-bit large file).
#[allow(clippy::too_many_arguments)]
pub(crate) fn file_header_bytes(
    is_large: bool,
    root_version: i32,
    begin: u32,
    end: u64,
    seek_free: u64,
    nbytes_free: u32,
    nfree: u32,
    nbytes_name: u32,
    compress: i32,
    seek_info: u64,
    nbytes_info: u32,
    uuid: &[u8; 16],
) -> Result<[u8; BEGIN], WriteError> {
    let version = root_version
        .checked_add(if is_large { 1_000_000 } else { 0 })
        .ok_or_else(|| invalid(format!("TFile version overflow ({root_version})")))?;
    let mut h = Buf(Vec::with_capacity(BEGIN));
    h.bytes(b"root")
        .i32(version)
        .i32(checked_i32(begin as usize, "TFile fBEGIN")?);
    put_offsets(&mut h, is_large, &[end, seek_free])?;
    h.i32(checked_i32(nbytes_free as usize, "TFile fNbytesFree")?)
        .i32(checked_i32(nfree as usize, "TFile fNfree")?)
        .i32(checked_i32(nbytes_name as usize, "TFile fNbytesName")?)
        .u8(if is_large { 8 } else { 4 })
        .i32(compress);
    put_offsets(&mut h, is_large, &[seek_info])?;
    h.i32(checked_i32(nbytes_info as usize, "TFile fNbytesInfo")?)
        .u16(1)
        .bytes(uuid);
    let mut out = [0u8; BEGIN];
    out[..h.len()].copy_from_slice(&h.0);
    Ok(out)
}

/// Inclusive byte span `(first, last)` within a ROOT file.
pub(crate) type Span = (u64, u64);

/// Serialize a list of inclusive `(first, last)` `TFree` segments.
pub(crate) fn tfree_payload(segments: &[Span], force_large: bool) -> Result<Vec<u8>, WriteError> {
    let mut b = Buf::default();
    for &(first, last) in segments {
        let is_large = force_large || last > MAX_FILE_SIZE;
        b.i16(if is_large { 1001 } else { 1 });
        put_offsets(&mut b, is_large, &[first, last])?;
    }
    Ok(b.0)
}

/// Serialized byte length of the `TFree` list covering `gaps` plus the trailing open-ended segment.
pub(crate) fn free_list_len(gaps: &[Span], is_large: bool) -> usize {
    let segment = |last: u64| {
        if is_large || last > MAX_FILE_SIZE {
            18
        } else {
            10
        }
    };
    gaps.iter().map(|gap| segment(gap.1)).sum::<usize>() + segment(0)
}

/// Serialize the `TFree` list covering `gaps` plus the trailing open-ended segment starting at `end`.
pub(crate) fn free_list(gaps: &[Span], end: u64, is_large: bool) -> Result<Vec<u8>, WriteError> {
    let last = MAX_FILE_SIZE + if is_large { end } else { 0 };
    tfree_payload(&[gaps, &[(end, last)]].concat(), is_large)
}

/// Serialize a directory's key list (key count followed by each serialized `TKey` header).
pub(crate) fn key_list<'a>(
    label: Label<'_>,
    keys: impl ExactSizeIterator<Item = &'a [u8]> + Clone,
) -> Result<Vec<u8>, WriteError> {
    let len = keys
        .clone()
        .try_fold(4usize, |sum, key| sum.checked_add(key.len()));
    let len = len.filter(|&len| len <= MAX_OBJECT_SIZE).ok_or_else(|| {
        let Label { class, name, .. } = label;
        invalid(format!(
            "{class} {name:?}: key list exceeds maximum ROOT object size ({MAX_OBJECT_SIZE} bytes)"
        ))
    })?;
    let mut b = Buf(Vec::with_capacity(len));
    b.i32(keys.len() as i32);
    for key in keys {
        b.bytes(key);
    }
    Ok(b.0)
}

/// On-disk metadata for a directory in an output file (`TFile` for root, `TDirectory` for subdirectories).
pub(crate) struct DirEntry {
    /// Class name: `"TFile"` for the top directory, `"TDirectory"` for subdirectories.
    pub class: &'static str,
    pub name: String,
    pub title: String,
    /// File offset of the 60-byte `TDirectory` record.
    pub record_at: u64,
    pub ctime: u32,
    pub nbytes_keys: u32,
    pub nbytes_name: u32,
    pub seek_dir: u64,
    pub seek_parent: u64,
    pub seek_keys: u64,
    pub uuid: [u8; 16],
}

impl DirEntry {
    pub fn label(&self) -> Label<'_> {
        Label {
            class: self.class,
            name: &self.name,
            title: &self.title,
        }
    }

    /// Serialize this 60-byte `TDirectory` record (upgrading to v1005 64-bit offsets when required).
    pub fn record(&self, layout: &Layout) -> Result<Vec<u8>, WriteError> {
        let seeks = [self.seek_dir, self.seek_parent, self.seek_keys];
        dir_record_for(
            layout.is_large || seeks.iter().any(|&s| s >= layout.large_file_threshold),
            self.ctime,
            layout.dt,
            self.nbytes_keys as usize,
            self.nbytes_name as usize,
            self.seek_dir,
            self.seek_parent,
            self.seek_keys,
            &self.uuid,
        )
    }

    /// Parse a version 5 or 1005 `TDirectory` record stored at file offset `record_at`.
    pub fn parse(
        bytes: &[u8],
        record_at: u64,
        class: &'static str,
        name: String,
        title: String,
    ) -> Result<Self, WriteError> {
        let bad = |e: crate::Error| invalid(format!("malformed TDirectory record: {e}"));
        let mut c = Cursor::new(bytes, record_at);
        let version = c.u16().map_err(bad)?;
        require(matches!(version, 5 | 1005), || {
            format!("unsupported TDirectory version {version} for UPDATE mode (expected version 5 or 1005)")
        })?;
        let read = move || -> crate::Result<Self> {
            let ctime = c.u32()?;
            let _mtime = c.u32()?;
            let (nbytes_keys, nbytes_name) = (c.u32()?, c.u32()?);
            let mut seeks = [0u64; 3];
            for seek in &mut seeks {
                *seek = if version > 1000 {
                    c.u64()?
                } else {
                    c.u32()? as u64
                };
            }
            let _uuid_version = c.u16()?;
            Ok(DirEntry {
                class,
                name,
                title,
                record_at,
                ctime,
                nbytes_keys,
                nbytes_name,
                seek_dir: seeks[0],
                seek_parent: seeks[1],
                seek_keys: seeks[2],
                uuid: c.bytes(16)?.try_into().expect("16 bytes"),
            })
        };
        read().map_err(bad)
    }
}

/// File-level layout and serialization state tracking offsets, 64-bit upgrade threshold, timestamps, and compression.
pub(crate) struct Layout {
    /// Byte offset of the top directory key (`fBEGIN`).
    pub begin: u64,
    /// Current append cursor (`fEND`).
    pub pos: u64,
    /// True once the file uses 64-bit large-file layout.
    pub is_large: bool,
    pub large_file_threshold: u64,
    /// `TDatime` timestamp written into newly created keys and directories.
    pub dt: u32,
    /// File UUID shared with newly created directories.
    pub uuid: [u8; 16],
    pub compression: Compression,
    /// ROOT `fCompress` integer code.
    pub setting: i32,
    pub basket_size: usize,
    pub compression_threads: usize,
    pub auto_flush: i64,
    /// When true, emit a minimal RNTuple-only file layout (64-bit keys and `ROOT::RNTuple`-only `StreamerInfo`).
    pub rntuple_only: bool,
}

impl Layout {
    /// Initialize layout state for a brand-new ROOT file after validating `options`.
    pub fn of_new_file(file_name: &str, options: &Options) -> Result<Self, WriteError> {
        let dt = validate_file_options(file_name, options)?;
        let uuid = options.uuid.unwrap_or_else(random_uuid);
        Self::new(options, dt, uuid, BEGIN as u64, 0)
    }

    /// Initialize layout state for a file starting at `begin` with current append offset `pos`.
    pub fn new(
        options: &Options,
        dt: u32,
        uuid: [u8; 16],
        begin: u64,
        pos: u64,
    ) -> Result<Self, WriteError> {
        Ok(Layout {
            begin,
            pos,
            is_large: pos >= options.large_file_threshold,
            large_file_threshold: options.large_file_threshold,
            dt,
            uuid,
            compression: options.compression,
            setting: options.compression.effective_setting()?,
            basket_size: match options.basket_size {
                0 => DEFAULT_BASKET_SIZE,
                size => size,
            },
            compression_threads: options.compression_threads,
            auto_flush: options.auto_flush,
            rntuple_only: false,
        })
    }

    /// Return whether a key at `seek` in parent directory `pdir` requires a 64-bit (v1004) header.
    pub fn large_key(&self, seek: u64, pdir: u64) -> bool {
        self.is_large
            || self.rntuple_only
            || seek >= self.large_file_threshold
            || pdir >= self.large_file_threshold
    }

    /// Advance the append cursor by `nbytes`, upgrading to 64-bit layout if `large_file_threshold` is crossed.
    pub fn advance(&mut self, nbytes: usize) {
        self.pos += nbytes as u64;
        self.is_large |= self.pos >= self.large_file_threshold;
    }

    /// Serialized header length for the next key with `label` in parent directory `pdir`.
    pub fn key_len(&self, label: Label<'_>, pdir: u64) -> Result<usize, WriteError> {
        let Label { class, name, title } = label;
        let len = key_len_for(self.large_key(self.pos, pdir), class, name, title);
        require(len <= i16::MAX as usize, || {
            format!("{class} {name:?}: key header exceeds {}", i16::MAX)
        })?;
        Ok(len)
    }

    /// Compute the byte length of a `TFree` record appended at `self.pos`, upgrading to 64-bit layout if needed.
    pub fn appended_free_len(&mut self, file: Label<'_>, gaps: &[Span]) -> usize {
        let len = |layout: &Layout| {
            let is_large = layout.large_key(layout.pos, layout.begin);
            key_len_for(is_large, file.class, file.name, file.title)
                + free_list_len(gaps, layout.is_large)
        };
        let nbytes = len(self);
        if self.is_large || self.pos + (nbytes as u64) < self.large_file_threshold {
            return nbytes;
        }
        self.is_large = true;
        len(self)
    }
}

/// Trait for high-level ROOT objects serialized as a single keyed record.
pub(crate) trait StoredObject {
    /// Human-readable kind name used in validation errors.
    fn what(&self) -> &'static str;
    fn label(&self) -> Label<'_>;
    fn check(&self) -> Result<(), WriteError>;
    /// Serialize the object record, computing class back-reference tags relative to `key_len`.
    fn record(&self, key_len: usize) -> Vec<u8>;
    /// `(class, version)` pairs required in the file's `StreamerInfo` list.
    fn classes(&self) -> Vec<(&'static str, i32)>;
    /// Whether any required class requires the extended `StreamerInfo` list beyond [`super::STREAMER_INFO`].
    fn needs_extended_streamer_info(&self) -> bool {
        false
    }
}

/// Metadata written into a `TBasket` header.
#[derive(Debug, Clone, Copy)]
pub(crate) struct BasketMeta {
    pub buffer_size: usize,
    pub nev_buf_size: i32,
    /// Number of entries in this basket (`fNevBuf`).
    pub entries: usize,
    pub first_entry: u64,
    /// Uncompressed payload length in bytes.
    pub obj_len: usize,
    /// Byte offset where entry data ends, measured from the start of the `TKey` (`fLast`).
    pub last: usize,
}

/// Result of placing a record in the output file: file offset, total byte length, and serialized key header.
pub(crate) struct Placed {
    pub seek: u64,
    pub nbytes: usize,
    pub header: Vec<u8>,
}

/// Backend trait abstracting record placement across [`super::FileWriter`] and [`super::FileUpdater`].
pub(crate) trait RecordWriter {
    fn layout(&self) -> &Layout;

    /// Allocate space for `header_len + payload.len()`, build the header for the chosen offset, and write the record.
    fn place(
        &mut self,
        header_len: usize,
        header: &dyn Fn(u64) -> Result<Vec<u8>, WriteError>,
        payload: &[u8],
    ) -> Result<Placed, WriteError>;

    /// File offset of directory `dir_id` (`fSeekPdir` for keys placed inside it).
    fn dir_offset(&self, dir_id: usize) -> u64;

    /// Allocate the next cycle number for `name` in `dir_id`, or return an error on name collision.
    fn new_cycle(&self, dir_id: usize, what: &str, name: &str) -> Result<u16, WriteError>;

    /// Register a newly written key header in directory `dir_id`.
    fn list_key(&mut self, dir_id: usize, name: &str, header: Vec<u8>);

    /// Ensure the file's `StreamerInfo` list covers all classes referenced by `object`.
    fn describe(&mut self, object: &dyn StoredObject);

    /// Write a pre-compressed `payload` (`obj_len` uncompressed bytes) under a `TKey` in parent directory `pdir`.
    fn write_record(
        &mut self,
        label: Label<'_>,
        pdir: u64,
        cycle: u16,
        obj_len: usize,
        payload: &[u8],
    ) -> Result<Placed, WriteError> {
        let Label { class, name, title } = label;
        let layout = self.layout();
        let (is_large, dt) = (layout.large_key(layout.pos, pdir), layout.dt);
        let header_len = key_len_for(is_large, class, name, title);
        let nbytes = header_len + payload.len();
        let header = |at| {
            key_header_for(
                is_large, nbytes, obj_len, at, pdir, class, name, title, dt, cycle,
            )
        };
        self.place(header_len, &header, payload)
    }

    /// Compress `data` using the file's compression setting and write it under a `TKey` in `pdir`.
    fn write_object(
        &mut self,
        label: Label<'_>,
        pdir: u64,
        cycle: u16,
        data: &[u8],
    ) -> Result<Placed, WriteError> {
        let size = data.len();
        require(size <= MAX_OBJECT_SIZE, || {
            let Label { class, name, .. } = label;
            format!("{class} {name:?}: its record takes {size} bytes; an object holds at most {MAX_OBJECT_SIZE}")
        })?;
        let compression = self.layout().compression;
        let packed = compress::pack(data, compression, compress::COMPRESS_ABOVE);
        self.write_record(label, pdir, cycle, data.len(), &packed)
    }

    /// Write a new empty `TDirectory` record for subdirectory `name` inside `parent` and register its key.
    fn create_dir(&mut self, parent: usize, name: &str) -> Result<DirEntry, WriteError> {
        let class = "TDirectory";
        let label = Label {
            class,
            name,
            title: name,
        };
        let cycle = self.new_cycle(parent, "directory", name)?;
        check_key(class, name, name)?;
        let seek_parent = self.dir_offset(parent);
        let nbytes_name = self.layout().key_len(label, seek_parent)?;
        let empty = [0; DIR_RECORD];
        let placed = self.write_record(label, seek_parent, cycle, DIR_RECORD, &empty)?;
        self.list_key(parent, name, placed.header);
        Ok(DirEntry {
            class,
            name: name.to_string(),
            title: name.to_string(),
            record_at: placed.seek + nbytes_name as u64,
            ctime: self.layout().dt,
            nbytes_keys: 0,
            nbytes_name: nbytes_name as u32,
            seek_dir: placed.seek,
            seek_parent,
            seek_keys: 0,
            uuid: self.layout().uuid,
        })
    }

    /// Write `object`'s record for `dir_id` and return its serialized key header (without listing it yet).
    fn write_stored(
        &mut self,
        dir_id: usize,
        cycle: u16,
        object: &dyn StoredObject,
    ) -> Result<Vec<u8>, WriteError> {
        let (label, pdir) = (object.label(), self.dir_offset(dir_id));
        let record = object.record(self.layout().key_len(label, pdir)?);
        let placed = self.write_object(label, pdir, cycle, &record)?;
        self.describe(object);
        Ok(placed.header)
    }

    /// Write a pre-validated `object` and register its key in directory `dir_id`.
    fn add_object(&mut self, dir_id: usize, object: &dyn StoredObject) -> Result<(), WriteError> {
        let name = object.label().name;
        let cycle = self.new_cycle(dir_id, object.what(), name)?;
        let header = self.write_stored(dir_id, cycle, object)?;
        self.list_key(dir_id, name, header);
        Ok(())
    }

    /// Write an `RBlob` record (`uncompressed_len` logical bytes, `payload` on-disk bytes) and return the payload offset.
    fn write_blob(&mut self, payload: &[u8], uncompressed_len: usize) -> Result<u64, WriteError> {
        let size = payload.len();
        require(size.max(uncompressed_len) <= MAX_OBJECT_SIZE, || {
            format!("RBlob payload ({size} bytes, uncompressed {uncompressed_len}) exceeds {MAX_OBJECT_SIZE}")
        })?;
        let (dt, pdir) = (self.layout().dt, self.layout().begin);
        let nbytes = RBLOB_KEY_LEN + payload.len();
        let header = |at| {
            key_header_for(
                true,
                nbytes,
                uncompressed_len,
                at,
                pdir,
                "RBlob",
                "",
                "",
                dt,
                1,
            )
        };
        let placed = self.place(RBLOB_KEY_LEN, &header, payload)?;
        Ok(placed.seek + RBLOB_KEY_LEN as u64)
    }

    /// Write an encoded `TBasket` payload behind a 64-bit (v1004) or 32-bit (v4) key and basket header.
    ///
    /// Offsets inside a payload (entry-offset tables, references between streamed objects) count from the start of the
    /// key, so a payload copied from another file is only valid behind a key of the same length.
    #[allow(clippy::too_many_arguments)]
    fn write_basket(
        &mut self,
        is_large: bool,
        branch: &str,
        tree: &str,
        pdir: u64,
        cycle: u16,
        meta: &BasketMeta,
        payload: &[u8],
    ) -> Result<PlacedBasket, WriteError> {
        let BasketMeta { obj_len, last, .. } = *meta;
        let what = || format!("tree {tree:?}: branch {branch:?}");
        let size = payload.len();
        require(obj_len <= MAX_OBJECT_SIZE && size <= obj_len, || {
            let what = what();
            format!("{what} raw basket lengths invalid (payload {size}, obj_len {obj_len})")
        })?;
        let key_len = basket_key_len_for(is_large, branch, tree);
        require(key_len <= i16::MAX as usize, || {
            format!("{} basket key header exceeds {}", what(), i16::MAX)
        })?;
        let filled = last.checked_sub(key_len);
        require(filled.is_some_and(|len| len <= obj_len), || {
            let what = what();
            format!("{what} raw basket fLast {last} out of range for keylen {key_len} and obj_len {obj_len}")
        })?;
        let entries = checked_i32(meta.entries, "TBasket nev_buf")?;
        let buffer_size = match meta.buffer_size {
            0 => DEFAULT_BASKET_SIZE,
            size => size.min(i32::MAX as usize),
        };
        let (dt, nbytes) = (self.layout().dt, key_len + payload.len());
        let header = |at| {
            let mut b = Buf(key_header_for(
                is_large, nbytes, obj_len, at, pdir, "TBasket", branch, tree, dt, cycle,
            )?);
            // fKeylen covers the basket's own fields too.
            b.0[14..16].copy_from_slice(&(key_len as i16).to_be_bytes());
            b.i16(3)
                .i32(buffer_size as i32)
                .i32(meta.nev_buf_size)
                .i32(entries)
                .i32(last as i32)
                .u8(0);
            Ok(b.0)
        };
        let placed = self.place(key_len, &header, payload)?;
        Ok(PlacedBasket {
            seek: placed.seek,
            nbytes,
            tot_bytes: key_len + obj_len,
            first_entry: meta.first_entry,
        })
    }
}
