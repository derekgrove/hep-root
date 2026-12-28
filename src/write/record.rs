//! What the two file writers share: the key in front of every record, the directory, header and free-list records, and
//! objects, baskets and blobs written behind such keys. [`super::FileWriter`] appends its records;
//! [`super::FileUpdater`] fills the free gaps of the file first.

use super::buf::{string_len, Buf};
use super::compress::{self, Compression};
use super::tree::{basket_key_len_for, PlacedBasket};
use super::{
    check_key, random_uuid, validate_file_options, Options, WriteError, BEGIN, DEFAULT_BASKET_SIZE,
    DIR_RECORD, MAX_FILE_SIZE, MAX_OBJECT_SIZE,
};
use crate::cursor::Cursor;

/// The key header length of an `RBlob`: 64-bit, with an empty name and title.
const RBLOB_KEY_LEN: usize = 42;

/// The class, name and title of a key.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Label<'a> {
    pub class: &'a str,
    pub name: &'a str,
    pub title: &'a str,
}

/// The key of the file's `StreamerInfo` list.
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
    i32::try_from(value)
        .map_err(|_| WriteError::Invalid(format!("{what} ({value}) exceeds {}", i32::MAX)))
}

/// Append file offsets, in 64 or 32 bits.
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
    let checked_i16 = |value: usize, what: &str| {
        i16::try_from(value)
            .map_err(|_| WriteError::Invalid(format!("{what} ({value}) exceeds {}", i16::MAX)))
    };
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
        .ok_or_else(|| WriteError::Invalid(format!("TFile version overflow ({root_version})")))?;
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

/// An inclusive range `(first, last)` of bytes of the file.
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

/// The length of the `TFree` list of `gaps` and the space after the end of the file.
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

/// The `TFree` list of `gaps` and the space after `end`, where the file ends.
pub(crate) fn free_list(gaps: &[Span], end: u64, is_large: bool) -> Result<Vec<u8>, WriteError> {
    let last = MAX_FILE_SIZE + if is_large { end } else { 0 };
    tfree_payload(&[gaps, &[(end, last)]].concat(), is_large)
}

/// The key list of a directory: the number of keys, then each key's header.
pub(crate) fn key_list<'a>(
    label: Label<'_>,
    keys: impl ExactSizeIterator<Item = &'a [u8]> + Clone,
) -> Result<Vec<u8>, WriteError> {
    let len = keys
        .clone()
        .try_fold(4usize, |sum, key| sum.checked_add(key.len()));
    let Some(len) = len.filter(|&len| len <= MAX_OBJECT_SIZE) else {
        return Err(WriteError::Invalid(format!(
            "{} {:?}: key list exceeds maximum ROOT object size ({MAX_OBJECT_SIZE} bytes)",
            label.class, label.name
        )));
    };
    let mut b = Buf(Vec::with_capacity(len));
    b.i32(keys.len() as i32);
    for key in keys {
        b.bytes(key);
    }
    Ok(b.0)
}

/// A directory of an output file: the label of its key list, and what its record on disk holds.
pub(crate) struct DirEntry {
    /// `TFile` for the top directory, `TDirectory` for the others.
    pub class: &'static str,
    pub name: String,
    pub title: String,
    /// Where its `TDirectory` record is.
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

    /// The `TDirectory` record, in 64 bits when the file or one of its offsets needs them.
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

    /// The directory whose record of version 5 or 1005 is `bytes`, at `record_at` in the file.
    pub fn parse(
        bytes: &[u8],
        record_at: u64,
        class: &'static str,
        name: String,
        title: String,
    ) -> Result<Self, WriteError> {
        let bad =
            |e: crate::Error| WriteError::Invalid(format!("malformed TDirectory record: {e}"));
        let mut c = Cursor::new(bytes, record_at);
        let version = c.u16().map_err(bad)?;
        if version != 5 && version != 1005 {
            return Err(WriteError::Invalid(format!(
                "unsupported TDirectory version {version} for UPDATE mode (expected version 5 or 1005)"
            )));
        }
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

/// How an output file lays out its next record.
pub(crate) struct Layout {
    /// The offset of the top directory's key (`fBEGIN`).
    pub begin: u64,
    /// Where the next record appended goes.
    pub pos: u64,
    /// Whether the file has switched to 64-bit positions.
    pub is_large: bool,
    pub large_file_threshold: u64,
    /// The `TDatime` of every key and directory written.
    pub dt: u32,
    /// The UUID of the file, which new directories record too.
    pub uuid: [u8; 16],
    pub compression: Compression,
    /// `fCompress`.
    pub setting: i32,
    pub basket_size: usize,
    pub compression_threads: usize,
    pub auto_flush: i64,
    /// Whether the file is laid out as ROOT does it for one that holds just an RNTuple: every key has 64-bit
    /// positions, and the `StreamerInfo` describes `ROOT::RNTuple` alone.
    pub rntuple_only: bool,
}

impl Layout {
    /// The layout of an empty file, with the options validated.
    pub fn of_new_file(file_name: &str, options: &Options) -> Result<Self, WriteError> {
        let dt = validate_file_options(file_name, options)?;
        let uuid = options.uuid.unwrap_or_else(random_uuid);
        Self::new(options, dt, uuid, BEGIN as u64, 0)
    }

    /// The layout of a file whose first record is at `begin` and that ends at `pos`.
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

    /// Whether a key at `seek` in the directory at `pdir` holds 64-bit positions.
    pub fn large_key(&self, seek: u64, pdir: u64) -> bool {
        self.is_large
            || self.rntuple_only
            || seek >= self.large_file_threshold
            || pdir >= self.large_file_threshold
    }

    /// Account for `nbytes` appended to the file.
    pub fn advance(&mut self, nbytes: usize) {
        self.pos += nbytes as u64;
        self.is_large |= self.pos >= self.large_file_threshold;
    }

    /// The length of the header of the next key labelled `label` in the directory at `pdir`.
    pub fn key_len(&self, label: Label<'_>, pdir: u64) -> Result<usize, WriteError> {
        let Label { class, name, title } = label;
        let len = key_len_for(self.large_key(self.pos, pdir), class, name, title);
        if len > i16::MAX as usize {
            return Err(WriteError::Invalid(format!(
                "{class} {name:?}: key header exceeds {}",
                i16::MAX
            )));
        }
        Ok(len)
    }

    /// The length of a `TFree` record listing `gaps` when it is appended next, under the file's own label. The file
    /// switches to 64-bit positions when that record takes it past the threshold.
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

/// An object that is written as one record under a key.
pub(crate) trait StoredObject {
    /// What errors call it.
    fn what(&self) -> &'static str;
    fn label(&self) -> Label<'_>;
    fn check(&self) -> Result<(), WriteError>;
    /// Its record; `key_len` is the length of its key, from whose start class tags count.
    fn record(&self, key_len: usize) -> Vec<u8>;
    /// The classes, with their versions, that readers look up in the file's `StreamerInfo`.
    fn classes(&self) -> Vec<(&'static str, i32)>;
    /// Whether one of them is missing from [`super::STREAMER_INFO`].
    fn needs_extended_streamer_info(&self) -> bool {
        false
    }
}

/// What a basket's header says of its entries.
#[derive(Debug, Clone, Copy)]
pub(crate) struct BasketMeta {
    pub buffer_size: usize,
    pub nev_buf_size: i32,
    /// The number of entries (`fNevBuf`).
    pub entries: usize,
    pub first_entry: u64,
    /// The uncompressed length of the payload.
    pub obj_len: usize,
    /// Where the entries end, counted from the start of the key (`fLast`).
    pub last: usize,
}

/// A record just written: where, its length, and its key header.
pub(crate) struct Placed {
    pub seek: u64,
    pub nbytes: usize,
    pub header: Vec<u8>,
}

/// A file being written, as the objects, trees and RNTuples added to it see it.
pub(crate) trait RecordWriter {
    fn layout(&self) -> &Layout;

    /// Write a record made of a header of `header_len` bytes, which `header` builds for the offset the record goes
    /// to, and `payload`.
    fn place(
        &mut self,
        header_len: usize,
        header: &dyn Fn(u64) -> Result<Vec<u8>, WriteError>,
        payload: &[u8],
    ) -> Result<Placed, WriteError>;

    /// The offset of directory `dir_id`, which the keys in it record.
    fn dir_offset(&self, dir_id: usize) -> u64;

    /// The cycle of a new `what` named `name` in directory `dir_id`, or an error when the name is taken.
    fn new_cycle(&self, dir_id: usize, what: &str, name: &str) -> Result<u16, WriteError>;

    /// List a key just written, given its header, in directory `dir_id`.
    fn list_key(&mut self, dir_id: usize, name: &str, header: Vec<u8>);

    /// Have the file's `StreamerInfo` describe the classes of `object`.
    fn describe(&mut self, object: &dyn StoredObject);

    /// Write `payload`, `obj_len` bytes when uncompressed, under a key in the directory at `pdir`.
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

    /// Write `data`, compressed as the file is, under a key in the directory at `pdir`.
    fn write_object(
        &mut self,
        label: Label<'_>,
        pdir: u64,
        cycle: u16,
        data: &[u8],
    ) -> Result<Placed, WriteError> {
        if data.len() > MAX_OBJECT_SIZE {
            return Err(WriteError::Invalid(format!(
                "{} {:?}: its record takes {} bytes; an object holds at most {MAX_OBJECT_SIZE}",
                label.class,
                label.name,
                data.len()
            )));
        }
        let compression = self.layout().compression;
        let packed = compress::pack(data, compression, compress::COMPRESS_ABOVE);
        self.write_record(label, pdir, cycle, data.len(), &packed)
    }

    /// Write the record, still empty, of a new subdirectory `name` of directory `parent`, and list its key.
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

    /// Write the record of `object` for directory `dir_id` and return its key header, which is not listed yet.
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

    /// Add `object`, already checked, to directory `dir_id`.
    fn add_object(&mut self, dir_id: usize, object: &dyn StoredObject) -> Result<(), WriteError> {
        let name = object.label().name;
        let cycle = self.new_cycle(dir_id, object.what(), name)?;
        let header = self.write_stored(dir_id, cycle, object)?;
        self.list_key(dir_id, name, header);
        Ok(())
    }

    /// Write an `RBlob` of `uncompressed_len` bytes, packed as `payload`, and return the offset of its payload.
    fn write_blob(&mut self, payload: &[u8], uncompressed_len: usize) -> Result<u64, WriteError> {
        if payload.len() > MAX_OBJECT_SIZE || uncompressed_len > MAX_OBJECT_SIZE {
            return Err(WriteError::Invalid(format!(
                "RBlob payload ({} bytes, uncompressed {uncompressed_len}) exceeds {MAX_OBJECT_SIZE}",
                payload.len()
            )));
        }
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
        if obj_len > MAX_OBJECT_SIZE || payload.len() > obj_len {
            return Err(WriteError::Invalid(format!(
                "{} raw basket lengths invalid (payload {}, obj_len {obj_len})",
                what(),
                payload.len()
            )));
        }
        let key_len = basket_key_len_for(is_large, branch, tree);
        if key_len > i16::MAX as usize {
            return Err(WriteError::Invalid(format!(
                "{} basket key header exceeds {}",
                what(),
                i16::MAX
            )));
        }
        if last < key_len || last - key_len > obj_len {
            return Err(WriteError::Invalid(format!(
                "{} raw basket fLast {last} out of range for keylen {key_len} and obj_len {obj_len}",
                what()
            )));
        }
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
