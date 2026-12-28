//! Streaming ROOT file writer (`FileWriter<W: Write + Seek>`) with automatic 64-bit large-file upgrade,
//! streaming multi-basket `TreeWriter<'a, W>`, `RBlobSink` support, and lossless `StreamerInfo` re-basing/merging.

use std::collections::{HashMap, HashSet};
use std::io::{BufWriter, Seek, SeekFrom, Write};
use std::path::Path;

use super::buf::{string_len, Buf, DynClasses, BYTE_COUNT, CLASS_MASK, NEW_CLASS};
use super::compress::{self, Compression, RBlobSink};
use super::graph::Graph;
use super::histogram::Histogram;
use super::objects::{Efficiency, Named, ObjString, Parameter, OBJ_STRING_TITLE};
use super::profile::Profile;
use super::tree::{
    append_entry_offsets, basket_header, basket_header_with_ver, basket_key_len,
    basket_key_len_for, encode_tree_record, push_le_as_be, push_tstring, validate_branch_specs,
    validate_column_refs, BranchRecordMeta, BranchSpec, Column, PlacedBasket, Tree, ValidatedSpecs,
};
use super::update::FileUpdater;
use super::{
    check_key, check_name, random_uuid, validate_file_options, Options, WriteError, BEGIN,
    DEFAULT_BASKET_SIZE, DIR_RECORD, FILE_VERSION, MAX_FILE_SIZE, MAX_OBJECT_SIZE, STREAMER_INFO,
};
use crate::cursor::Cursor;

/// ROOT 6.38.04 `StreamerInfo` covering all baseline v0.4.1 classes plus `TProfile3D`, `TEfficiency`,
/// `TParameter<*>`, `TObjString`, `TBranchElement`, `TLeafElement`, and `ROOT::RNTuple`.
pub(crate) const STREAMER_INFO_EXT: &[u8] = include_bytes!("streamer_info_ext.bin");

/// `TKey` header length for small (32-bit, v4) or large (64-bit, v1004) keys.
pub(crate) fn key_len_for(is_large: bool, class: &str, name: &str, title: &str) -> usize {
    (if is_large { 34 } else { 26 }) + string_len(class) + string_len(name) + string_len(title)
}

fn checked_i32_offset(val: u64) -> Result<i32, WriteError> {
    i32::try_from(val).map_err(|_| WriteError::TooLarge {
        bytes: val,
        limit: i32::MAX as u64,
    })
}

fn checked_i64_offset(val: u64) -> Result<i64, WriteError> {
    i64::try_from(val).map_err(|_| WriteError::TooLarge {
        bytes: val,
        limit: i64::MAX as u64,
    })
}

fn checked_i32_usize(val: usize, what: &str) -> Result<i32, WriteError> {
    i32::try_from(val)
        .map_err(|_| WriteError::Invalid(format!("{what} ({val}) exceeds {}", i32::MAX)))
}

fn checked_i32_u32(val: u32, what: &str) -> Result<i32, WriteError> {
    i32::try_from(val)
        .map_err(|_| WriteError::Invalid(format!("{what} ({val}) exceeds {}", i32::MAX)))
}

fn checked_i16_usize(val: usize, what: &str) -> Result<i16, WriteError> {
    i16::try_from(val)
        .map_err(|_| WriteError::Invalid(format!("{what} ({val}) exceeds {}", i16::MAX)))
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
    let kl = key_len_for(is_large, class, name, title);
    let nbytes_i32 = checked_i32_usize(nbytes, "TKey nbytes")?;
    let objlen_i32 = checked_i32_usize(objlen, "TKey objlen")?;
    let kl_i16 = checked_i16_usize(kl, "TKey keylen")?;
    let cycle_i16 = i16::try_from(cycle)
        .map_err(|_| WriteError::Invalid(format!("TKey cycle ({cycle}) exceeds {}", i16::MAX)))?;
    let mut b = Buf::default();
    b.i32(nbytes_i32)
        .i16(if is_large { 1004 } else { 4 })
        .i32(objlen_i32)
        .u32(dt)
        .i16(kl_i16)
        .i16(cycle_i16);
    if is_large {
        b.i64(checked_i64_offset(seek)?)
            .i64(checked_i64_offset(pdir)?);
    } else {
        b.i32(checked_i32_offset(seek)?)
            .i32(checked_i32_offset(pdir)?);
    }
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
    let nbytes_keys_i32 = checked_i32_usize(nbytes_keys, "TDirectory nbytes_keys")?;
    let nbytes_name_i32 = checked_i32_usize(nbytes_name, "TDirectory nbytes_name")?;
    let mut b = Buf::default();
    if is_large {
        b.i16(1005)
            .u32(ctime)
            .u32(mtime)
            .i32(nbytes_keys_i32)
            .i32(nbytes_name_i32)
            .i64(checked_i64_offset(seek_dir)?)
            .i64(checked_i64_offset(seek_parent)?)
            .i64(checked_i64_offset(seek_keys)?)
            .u16(1)
            .bytes(uuid);
    } else {
        b.i16(5)
            .u32(ctime)
            .u32(mtime)
            .i32(nbytes_keys_i32)
            .i32(nbytes_name_i32)
            .i32(checked_i32_offset(seek_dir)?)
            .i32(checked_i32_offset(seek_parent)?)
            .i32(checked_i32_offset(seek_keys)?)
            .u16(1)
            .bytes(uuid)
            .i32(0)
            .i32(0)
            .i32(0);
    }
    debug_assert_eq!(b.len(), DIR_RECORD);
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
    let mut h = Buf::default();
    let version = if is_large {
        root_version.checked_add(1_000_000).ok_or_else(|| {
            WriteError::Invalid(format!("TFile version overflow ({root_version})"))
        })?
    } else {
        root_version
    };
    h.bytes(b"root")
        .i32(version)
        .i32(checked_i32_u32(begin, "TFile fBEGIN")?);
    if is_large {
        h.i64(checked_i64_offset(end)?)
            .i64(checked_i64_offset(seek_free)?);
    } else {
        h.i32(checked_i32_offset(end)?)
            .i32(checked_i32_offset(seek_free)?);
    }
    h.i32(checked_i32_u32(nbytes_free, "TFile fNbytesFree")?)
        .i32(checked_i32_u32(nfree, "TFile fNfree")?)
        .i32(checked_i32_u32(nbytes_name, "TFile fNbytesName")?)
        .u8(if is_large { 8 } else { 4 })
        .i32(compress);
    if is_large {
        h.i64(checked_i64_offset(seek_info)?);
    } else {
        h.i32(checked_i32_offset(seek_info)?);
    }
    h.i32(checked_i32_u32(nbytes_info, "TFile fNbytesInfo")?)
        .u16(1)
        .bytes(uuid);
    let mut out = [0u8; BEGIN];
    out[..h.len()].copy_from_slice(&h.0);
    Ok(out)
}

/// Serialize a list of inclusive `(first, last)` `TFree` segments.
pub(crate) fn tfree_payload(
    segments: &[(u64, u64)],
    force_large: bool,
) -> Result<Vec<u8>, WriteError> {
    let mut b = Buf::default();
    for &(first, last) in segments {
        if force_large || last > MAX_FILE_SIZE {
            b.i16(1001)
                .i64(checked_i64_offset(first)?)
                .i64(checked_i64_offset(last)?);
        } else {
            b.i16(1)
                .i32(checked_i32_offset(first)?)
                .i32(checked_i32_offset(last)?);
        }
    }
    Ok(b.0)
}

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

// ---------------------------------------------------------------------------
// Lossless StreamerInfo TList parser, re-baser, and merger
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct RawObjArray {
    version: u16,
    tobject_and_name: Vec<u8>,
    lower_bound: i32,
    items: Vec<Option<(String, Vec<u8>)>>,
}

#[derive(Debug, Clone)]
struct RawStreamerInfo {
    class_name: String,
    class_version: i32,
    si_version: u16,
    header_bytes: Vec<u8>,
    elements: Option<RawObjArray>,
    option: Vec<u8>,
}

#[derive(Debug, Clone)]
struct RawRulesList {
    tlist_version: u16,
    tobject_and_name: Vec<u8>,
    rules: Vec<(Vec<u8>, Vec<u8>)>,
    option: Vec<u8>,
}

/// A parsed `StreamerInfo` `TList` preserving exact entry bodies while allowing lossless re-basing to any
/// `key_len` (64 bytes for v4 keys, 72 bytes for v1004 keys) and deduplicated merging in `UPDATE` mode.
#[derive(Debug, Clone)]
pub(crate) struct RawStreamerList {
    tlist_version: u16,
    tobject_and_name: Vec<u8>,
    infos: Vec<RawStreamerInfo>,
    rules: Option<RawRulesList>,
}

fn normalize_long64(name: &str) -> String {
    name.replace("unsigned long long", "ULong64_t")
        .replace("long long", "Long64_t")
}

fn read_tbuffer_ptr(
    c: &mut Cursor,
    classes: &mut HashMap<u32, String>,
) -> Result<Option<(String, usize)>, WriteError> {
    let bad = |e: crate::Error| WriteError::Invalid(format!("malformed StreamerInfo: {e}"));
    let first = c.u32().map_err(bad)?;
    let (count_end, tag_pos, tag) = if first & BYTE_COUNT != 0 && first != NEW_CLASS {
        let count = (first & !BYTE_COUNT) as usize;
        let end = c
            .pos()
            .checked_add(count)
            .filter(|&e| e <= c.pos() + c.remaining())
            .ok_or_else(|| {
                WriteError::Invalid("malformed StreamerInfo: byte count runs past buffer".into())
            })?;
        let tag_pos = c.displacement() as u32;
        (Some(end), tag_pos, c.u32().map_err(bad)?)
    } else {
        (None, (c.displacement() - 4) as u32, first)
    };
    if tag == 0 {
        return Ok(None);
    }
    if tag & CLASS_MASK == 0 {
        return Err(WriteError::Invalid(
            "unsupported object back-reference inside StreamerInfo".into(),
        ));
    }
    let end = count_end.ok_or_else(|| {
        WriteError::Invalid("malformed StreamerInfo: object without byte count".into())
    })?;
    let class = if tag == NEW_CLASS {
        let name = c.cstring().map_err(bad)?;
        classes.insert(tag_pos.wrapping_add(2), name.clone());
        name
    } else {
        let key = tag & !CLASS_MASK;
        classes.get(&key).cloned().ok_or_else(|| {
            WriteError::Invalid(format!("malformed StreamerInfo: unknown class ref {key}"))
        })?
    };
    if c.pos() > end {
        return Err(WriteError::Invalid(
            "malformed StreamerInfo: class name runs past byte count".into(),
        ));
    }
    Ok(Some((class, end)))
}

fn read_tlist_option(c: &mut Cursor, tlist_version: u16) -> Result<Vec<u8>, WriteError> {
    let bad = |e: crate::Error| WriteError::Invalid(format!("malformed StreamerInfo: {e}"));
    let short = c.u8().map_err(bad)?;
    let len = if short == 255 && tlist_version == 5 {
        c.u32().map_err(bad)? as usize
    } else {
        short as usize
    };
    Ok(c.bytes(len).map_err(bad)?.to_vec())
}

fn write_tlist_option(b: &mut Buf, opt: &[u8]) {
    if opt.len() < 255 {
        b.u8(opt.len() as u8);
    } else {
        b.u8(255).i32(opt.len() as i32);
    }
    b.bytes(opt);
}

impl RawStreamerList {
    pub(crate) fn parse(data: &[u8], origin: usize) -> Result<Self, WriteError> {
        let bad = |e: crate::Error| WriteError::Invalid(format!("malformed StreamerInfo: {e}"));
        let mut c = Cursor::new(data, origin as u64);
        let mut classes: HashMap<u32, String> = HashMap::new();
        let hdr = c.version().map_err(bad)?;
        let tlist_version = hdr.version;
        if !(4..=5).contains(&tlist_version) {
            return Err(WriteError::Invalid(format!(
                "unsupported StreamerInfo TList version {tlist_version}"
            )));
        }
        let meta_start = c.pos();
        c.tobject().map_err(bad)?;
        let _ = c.string().map_err(bad)?;
        let tobject_and_name = data[meta_start..c.pos()].to_vec();
        let n = c.i32().map_err(bad)?;
        if n < 0 {
            return Err(WriteError::Invalid(format!(
                "negative StreamerInfo TList count {n}"
            )));
        }
        let list_end = hdr.end.unwrap_or(data.len()).min(data.len());
        if c.pos() > list_end || (n as usize) > list_end.saturating_sub(c.pos()) / 5 {
            return Err(WriteError::Invalid(format!(
                "malformed StreamerInfo: TList claims {n} entries in {} remaining bytes",
                list_end.saturating_sub(c.pos())
            )));
        }
        let mut infos = Vec::new();
        let mut rules: Option<RawRulesList> = None;

        for _ in 0..n as usize {
            let Some((class, item_end)) = read_tbuffer_ptr(&mut c, &mut classes)? else {
                let _ = read_tlist_option(&mut c, tlist_version)?;
                continue;
            };
            if class == "TStreamerInfo" {
                let si_hdr = c.version().map_err(bad)?;
                let si_meta_start = c.pos();
                let (name, _title) = c.tnamed().map_err(bad)?;
                let _checksum = c.u32().map_err(bad)?;
                let class_version = c.i32().map_err(bad)?;
                let header_bytes = data[si_meta_start..c.pos()].to_vec();
                let elements = match read_tbuffer_ptr(&mut c, &mut classes)? {
                    None => None,
                    Some((arr_cls, arr_end)) => {
                        if arr_cls != "TObjArray" {
                            return Err(WriteError::Invalid(format!(
                                "unexpected StreamerInfo elements class {arr_cls}"
                            )));
                        }
                        let arr_hdr = c.version().map_err(bad)?;
                        let am_start = c.pos();
                        c.tobject().map_err(bad)?;
                        let _ = c.string().map_err(bad)?;
                        let arr_tobj_name = data[am_start..c.pos()].to_vec();
                        let an = c.i32().map_err(bad)?;
                        if an < 0 {
                            return Err(WriteError::Invalid(
                                "negative TObjArray size in StreamerInfo".into(),
                            ));
                        }
                        let lower_bound = c.i32().map_err(bad)?;
                        let arr_limit = arr_hdr
                            .end
                            .map_or(arr_end, |e| e.min(arr_end))
                            .min(data.len());
                        if c.pos() > arr_limit {
                            return Err(WriteError::Invalid(
                                "malformed StreamerInfo: TObjArray header overruns byte count"
                                    .into(),
                            ));
                        }
                        let avail = arr_limit - c.pos();
                        if (an as usize) > avail / 4 {
                            return Err(WriteError::Invalid(format!(
                                "malformed StreamerInfo: TObjArray claims {an} elements in {avail} remaining bytes"
                            )));
                        }
                        let mut items = Vec::with_capacity(an as usize);
                        for _ in 0..an as usize {
                            match read_tbuffer_ptr(&mut c, &mut classes)? {
                                None => items.push(None),
                                Some((ecls, eend)) => {
                                    let body = data[c.pos()..eend].to_vec();
                                    c.seek(eend).map_err(bad)?;
                                    items.push(Some((ecls, body)));
                                }
                            }
                        }
                        if let Some(end) = arr_hdr.end {
                            if c.pos() > end {
                                return Err(WriteError::Invalid(
                                    "malformed StreamerInfo: TObjArray overruns version byte count"
                                        .into(),
                                ));
                            }
                            c.seek(end).map_err(bad)?;
                        }
                        if c.pos() > arr_end {
                            return Err(WriteError::Invalid(
                                "malformed StreamerInfo: TObjArray overruns object byte count"
                                    .into(),
                            ));
                        }
                        c.seek(arr_end).map_err(bad)?;
                        Some(RawObjArray {
                            version: arr_hdr.version,
                            tobject_and_name: arr_tobj_name,
                            lower_bound,
                            items,
                        })
                    }
                };
                if let Some(end) = si_hdr.end {
                    if c.pos() > end {
                        return Err(WriteError::Invalid(
                            "malformed StreamerInfo: TStreamerInfo overruns version byte count"
                                .into(),
                        ));
                    }
                    c.seek(end).map_err(bad)?;
                }
                if c.pos() > item_end {
                    return Err(WriteError::Invalid(
                        "malformed StreamerInfo: TStreamerInfo overruns object byte count".into(),
                    ));
                }
                c.seek(item_end).map_err(bad)?;
                let option = read_tlist_option(&mut c, tlist_version)?;
                infos.push(RawStreamerInfo {
                    class_name: normalize_long64(&name),
                    class_version,
                    si_version: si_hdr.version,
                    header_bytes,
                    elements,
                    option,
                });
            } else if class == "TList" {
                let rl_hdr = c.version().map_err(bad)?;
                let rm_start = c.pos();
                c.tobject().map_err(bad)?;
                let _ = c.string().map_err(bad)?;
                let rl_tobj_name = data[rm_start..c.pos()].to_vec();
                let rn = c.i32().map_err(bad)?;
                if rn < 0 {
                    return Err(WriteError::Invalid(
                        "negative listOfRules TList size".into(),
                    ));
                }
                let rl_limit = rl_hdr
                    .end
                    .map_or(item_end, |e| e.min(item_end))
                    .min(data.len());
                if c.pos() > rl_limit {
                    return Err(WriteError::Invalid(
                        "malformed StreamerInfo: listOfRules header overruns byte count".into(),
                    ));
                }
                let avail = rl_limit - c.pos();
                if (rn as usize) > avail / 5 {
                    return Err(WriteError::Invalid(format!(
                        "malformed StreamerInfo: listOfRules claims {rn} entries in {avail} remaining bytes"
                    )));
                }
                let mut rule_items = Vec::with_capacity(rn as usize);
                for _ in 0..rn as usize {
                    let Some((rcls, rend)) = read_tbuffer_ptr(&mut c, &mut classes)? else {
                        let _ = read_tlist_option(&mut c, rl_hdr.version)?;
                        continue;
                    };
                    if rcls != "TObjString" {
                        return Err(WriteError::Invalid(format!(
                            "unexpected class {rcls} in StreamerInfo listOfRules"
                        )));
                    }
                    let body = data[c.pos()..rend].to_vec();
                    c.seek(rend).map_err(bad)?;
                    let ropt = read_tlist_option(&mut c, rl_hdr.version)?;
                    rule_items.push((body, ropt));
                }
                if let Some(end) = rl_hdr.end {
                    if c.pos() > end {
                        return Err(WriteError::Invalid(
                            "malformed StreamerInfo: listOfRules overruns version byte count"
                                .into(),
                        ));
                    }
                    c.seek(end).map_err(bad)?;
                }
                if c.pos() > item_end {
                    return Err(WriteError::Invalid(
                        "malformed StreamerInfo: listOfRules overruns object byte count".into(),
                    ));
                }
                c.seek(item_end).map_err(bad)?;
                let option = read_tlist_option(&mut c, tlist_version)?;
                rules = Some(RawRulesList {
                    tlist_version: rl_hdr.version,
                    tobject_and_name: rl_tobj_name,
                    rules: rule_items,
                    option,
                });
            } else {
                if c.pos() > item_end {
                    return Err(WriteError::Invalid(
                        "malformed StreamerInfo: item overruns object byte count".into(),
                    ));
                }
                c.seek(item_end).map_err(bad)?;
                let _ = read_tlist_option(&mut c, tlist_version)?;
            }
        }
        if let Some(end) = hdr.end {
            if c.pos() > end {
                return Err(WriteError::Invalid(
                    "malformed StreamerInfo: TList overruns version byte count".into(),
                ));
            }
            c.seek(end).map_err(bad)?;
        }
        Ok(RawStreamerList {
            tlist_version,
            tobject_and_name,
            infos,
            rules,
        })
    }

    pub(crate) fn has_class(&self, class: &str, version: i32) -> bool {
        let norm = normalize_long64(class);
        self.infos
            .iter()
            .any(|si| si.class_name == norm && si.class_version == version)
    }

    /// Append any `(class, version)` entries and schema rules from `other` not already present in `self`.
    pub(crate) fn merge_from(&mut self, other: &RawStreamerList) {
        let mut have: HashSet<(String, i32)> = self
            .infos
            .iter()
            .map(|si| (si.class_name.clone(), si.class_version))
            .collect();
        for si in &other.infos {
            if have.insert((si.class_name.clone(), si.class_version)) {
                self.infos.push(si.clone());
            }
        }
        if let Some(other_rules) = &other.rules {
            match &mut self.rules {
                Some(my_rules) => {
                    let mut have_rules: HashSet<Vec<u8>> =
                        my_rules.rules.iter().map(|(b, _)| b.clone()).collect();
                    for (body, opt) in &other_rules.rules {
                        if have_rules.insert(body.clone()) {
                            my_rules.rules.push((body.clone(), opt.clone()));
                        }
                    }
                }
                None => {
                    self.rules = Some(other_rules.clone());
                }
            }
        }
    }

    /// Encode this `StreamerInfo` `TList` with class tags computed relative to `origin` (`key_len`).
    pub(crate) fn encode(&self, origin: usize) -> Vec<u8> {
        let mut classes = DynClasses::new(origin);
        let mut b = Buf::default();
        let total = self.infos.len() + usize::from(self.rules.is_some());
        b.versioned(self.tlist_version, |b| {
            b.bytes(&self.tobject_and_name).i32(total as i32);
            for si in &self.infos {
                classes.object(b, "TStreamerInfo", |b, classes| {
                    b.versioned(si.si_version, |b| {
                        b.bytes(&si.header_bytes);
                        match &si.elements {
                            None => {
                                b.u32(0);
                            }
                            Some(arr) => {
                                classes.object(b, "TObjArray", |b, classes| {
                                    b.versioned(arr.version, |b| {
                                        b.bytes(&arr.tobject_and_name)
                                            .i32(arr.items.len() as i32)
                                            .i32(arr.lower_bound);
                                        for item in &arr.items {
                                            match item {
                                                None => {
                                                    b.u32(0);
                                                }
                                                Some((ecls, body)) => {
                                                    classes.object(b, ecls, |b, _| {
                                                        b.bytes(body);
                                                    });
                                                }
                                            }
                                        }
                                    });
                                });
                            }
                        }
                    });
                });
                write_tlist_option(b, &si.option);
            }
            if let Some(rl) = &self.rules {
                classes.object(b, "TList", |b, classes| {
                    b.versioned(rl.tlist_version, |b| {
                        b.bytes(&rl.tobject_and_name).i32(rl.rules.len() as i32);
                        for (body, opt) in &rl.rules {
                            classes.object(b, "TObjString", |b, _| {
                                b.bytes(body);
                            });
                            write_tlist_option(b, opt);
                        }
                    });
                });
                write_tlist_option(b, &rl.option);
            }
        });
        b.0
    }
}

/// Return the uncompressed `StreamerInfo` `TList` bytes for `keylen` (zero-copy when `keylen == 64`, re-based when
/// `keylen == 72` for 64-bit keys).
pub(crate) fn streamer_info_bytes(
    ext: bool,
    keylen: usize,
) -> Result<std::borrow::Cow<'static, [u8]>, WriteError> {
    let raw = if ext {
        STREAMER_INFO_EXT
    } else {
        STREAMER_INFO
    };
    if keylen == 64 {
        Ok(std::borrow::Cow::Borrowed(raw))
    } else {
        let parsed = RawStreamerList::parse(raw, 64)?;
        Ok(std::borrow::Cow::Owned(parsed.encode(keylen)))
    }
}

// ---------------------------------------------------------------------------
// FileWriter<W>
// ---------------------------------------------------------------------------

struct DirNode {
    name: String,
    parent: Option<usize>,
    seek_dir: u64,
    key_len: usize,
    nbytes_name: usize,
    keys: Vec<Vec<u8>>,
    names: HashSet<String>,
    children: HashMap<String, usize>,
    seek_keys: u64,
    nbytes_keys: usize,
}

/// Streaming ROOT file writer (`Write + Seek`), supporting nested directories, histograms, profiles, graphs,
/// efficiencies, parameters, `TObjString`s, rich multi-basket trees, modern compression (`Zlib`, `Lz4`, `Zstd`),
/// `RBlob` / `RNTuple` anchors, and automatic 64-bit large-file layout (>2 GiB).
#[must_use = "call finish() to finalize the ROOT file header and directory key lists"]
pub struct FileWriter<W> {
    writer: W,
    file_name: String,
    dt: u32,
    uuid: [u8; 16],
    compression: Compression,
    setting: i32,
    basket_size: usize,
    large_file_threshold: u64,
    compression_threads: usize,
    auto_flush: i64,
    hard_limit: Option<u64>,
    single_basket_flat_trees: bool,
    pos: u64,
    is_large: bool,
    needs_ext_streamer: bool,
    extra_streamers: Option<RawStreamerList>,
    top_kl: usize,
    top_names: Vec<u8>,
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
        let (dt, setting, threshold) = validate_file_options(&file_name, options)?;
        let file = std::fs::File::create(path)
            .map_err(|e| std::io::Error::new(e.kind(), format!("{}: {e}", path.display())))?;
        Self::new_with_validated(
            BufWriter::new(file),
            &file_name,
            options,
            dt,
            setting,
            threshold,
            None,
            false,
        )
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
        let (dt, setting, threshold) = validate_file_options(file_name, options)?;
        Self::new_with_validated(
            writer,
            file_name,
            options,
            dt,
            setting,
            threshold,
            hard_limit,
            single_basket_flat_trees,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn new_with_validated(
        mut writer: W,
        file_name: &str,
        options: &Options,
        dt: u32,
        setting: i32,
        large_file_threshold: u64,
        hard_limit: Option<u64>,
        single_basket_flat_trees: bool,
    ) -> Result<Self, WriteError> {
        let uuid = options.uuid.unwrap_or_else(random_uuid);
        let basket_size = if options.basket_size == 0 {
            DEFAULT_BASKET_SIZE
        } else {
            options.basket_size
        };

        let top_kl = key_len_for(false, "TFile", file_name, "");
        let mut names_buf = Buf::default();
        names_buf.string(file_name).string("");
        let nbytes_name = top_kl + names_buf.len();
        let top_rec = names_buf.len() + DIR_RECORD;
        let initial_len = BEGIN + top_kl + top_rec;
        if let Some(limit) = hard_limit {
            if initial_len as u64 > limit {
                return Err(WriteError::TooLarge {
                    bytes: initial_len as u64,
                    limit,
                });
            }
        }

        writer.seek(SeekFrom::Start(0))?;
        let zeros = vec![0u8; initial_len];
        writer.write_all(&zeros)?;

        let pos = initial_len as u64;
        let is_large = pos >= large_file_threshold;

        let root_dir = DirNode {
            name: String::new(),
            parent: None,
            seek_dir: BEGIN as u64,
            key_len: top_kl,
            nbytes_name,
            keys: Vec::new(),
            names: HashSet::new(),
            children: HashMap::new(),
            seek_keys: 0,
            nbytes_keys: 0,
        };

        Ok(FileWriter {
            writer,
            file_name: file_name.to_string(),
            dt,
            uuid,
            compression: options.compression,
            setting,
            basket_size,
            large_file_threshold,
            compression_threads: options.compression_threads,
            auto_flush: options.auto_flush,
            hard_limit,
            single_basket_flat_trees,
            pos,
            is_large,
            needs_ext_streamer: false,
            extra_streamers: None,
            top_kl,
            top_names: names_buf.0,
            dirs: vec![root_dir],
        })
    }

    fn room(&self, more: usize) -> Result<(), WriteError> {
        if let Some(limit) = self.hard_limit {
            let bytes = self.pos.saturating_add(more as u64);
            if bytes > limit {
                return Err(WriteError::TooLarge { bytes, limit });
            }
        }
        Ok(())
    }

    fn use_large_key(&self, seek: u64, pdir: u64) -> bool {
        self.is_large || seek >= self.large_file_threshold || pdir >= self.large_file_threshold
    }

    fn update_large(&mut self) {
        if self.pos >= self.large_file_threshold {
            self.is_large = true;
        }
    }

    fn write_at_end(&mut self, bytes: &[u8]) -> Result<u64, WriteError> {
        self.room(bytes.len())?;
        let at = self.pos;
        self.writer.write_all(bytes)?;
        self.pos += bytes.len() as u64;
        self.update_large();
        Ok(at)
    }

    fn pack<'a>(&self, data: &'a [u8]) -> std::borrow::Cow<'a, [u8]> {
        compress::pack(data, self.compression, compress::COMPRESS_ABOVE)
    }

    /// Ensure directory `path` (e.g. `""`, `"a"`, `"a/b/c"`) exists, creating any missing subdirectories along the way.
    pub fn mkdir(&mut self, path: &str) -> Result<(), WriteError> {
        self.ensure_dir(path)?;
        Ok(())
    }

    fn ensure_dir(&mut self, path: &str) -> Result<usize, WriteError> {
        let parts = split_dir_path(path)?;
        let mut cur = 0usize;
        for comp in parts {
            if let Some(&child) = self.dirs[cur].children.get(comp) {
                cur = child;
                continue;
            }
            if self.dirs[cur].names.contains(comp) {
                return Err(WriteError::Invalid(format!(
                    "directory {comp:?}: the directory already holds an item of that name"
                )));
            }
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
            self.room(kl + DIR_RECORD)?;
            let at = self.pos;
            let h = key_header_for(
                key_is_large,
                kl + DIR_RECORD,
                DIR_RECORD,
                at,
                parent_seek,
                "TDirectory",
                comp,
                comp,
                self.dt,
                1,
            )?;
            let mut placeholder = Vec::with_capacity(kl + DIR_RECORD);
            placeholder.extend_from_slice(&h);
            placeholder.resize(kl + DIR_RECORD, 0);
            self.write_at_end(&placeholder)?;

            let new_id = self.dirs.len();
            self.dirs.push(DirNode {
                name: comp.to_string(),
                parent: Some(cur),
                seek_dir: at,
                key_len: kl,
                nbytes_name: kl,
                keys: Vec::new(),
                names: HashSet::new(),
                children: HashMap::new(),
                seek_keys: 0,
                nbytes_keys: 0,
            });
            self.dirs[cur].names.insert(comp.to_string());
            self.dirs[cur].children.insert(comp.to_string(), new_id);
            self.dirs[cur].keys.push(h);
            cur = new_id;
        }
        Ok(cur)
    }

    fn claim_in_dir(&mut self, dir_id: usize, name: &str, what: &str) -> Result<(), WriteError> {
        if !self.dirs[dir_id].names.insert(name.to_string()) {
            return Err(WriteError::Invalid(format!(
                "{what} {name:?}: the directory already holds an item of that name"
            )));
        }
        Ok(())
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

    fn write_object_raw(
        &mut self,
        is_large: bool,
        class: &str,
        name: &str,
        title: &str,
        pdir: u64,
        data: &[u8],
    ) -> Result<Vec<u8>, WriteError> {
        if data.len() > MAX_OBJECT_SIZE {
            return Err(WriteError::Invalid(format!(
                "{class} {name:?}: its record takes {} bytes; an object holds at most {MAX_OBJECT_SIZE}",
                data.len()
            )));
        }
        let packed = self.pack(data);
        let kl = key_len_for(is_large, class, name, title);
        let nbytes = kl
            .checked_add(packed.len())
            .filter(|&n| n <= i32::MAX as usize)
            .ok_or_else(|| {
                WriteError::Invalid(format!("{class} {name:?}: key+payload size overflows i32"))
            })?;
        self.room(nbytes)?;
        let at = self.pos;
        let h = key_header_for(
            is_large,
            nbytes,
            data.len(),
            at,
            pdir,
            class,
            name,
            title,
            self.dt,
            1,
        )?;
        self.writer.write_all(&h)?;
        self.writer.write_all(&packed)?;
        self.pos += nbytes as u64;
        self.update_large();
        Ok(h)
    }

    fn write_keys_list(
        &mut self,
        keys: &[Vec<u8>],
        class: &str,
        name: &str,
        title: &str,
        pdir: u64,
    ) -> Result<(u64, usize), WriteError> {
        let keys_len_i32 = checked_i32_usize(keys.len(), "key list count")?;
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
        let is_large = self.use_large_key(self.pos, pdir);
        let kl = key_len_for(is_large, class, name, title);
        let nbytes = kl
            .checked_add(data.len())
            .filter(|&n| n <= i32::MAX as usize)
            .ok_or_else(|| {
                WriteError::Invalid(format!(
                    "{class} {name:?}: key list record exceeds {}",
                    i32::MAX
                ))
            })?;
        self.room(nbytes)?;
        let at = self.pos;
        let h = key_header_for(
            is_large,
            nbytes,
            data.len(),
            at,
            pdir,
            class,
            name,
            title,
            self.dt,
            1,
        )?;
        self.writer.write_all(&h)?;
        self.writer.write_all(&data.0)?;
        self.pos += nbytes as u64;
        self.update_large();
        Ok((at, nbytes))
    }

    /// Write one `TBasket` (fixed or variable) directly to the stream and return its [`PlacedBasket`].
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn write_basket_bytes(
        &mut self,
        branch: &str,
        tree: &str,
        pdir: u64,
        buffer_size: usize,
        nev_buf_size: i32,
        nev_buf: usize,
        first_entry: u64,
        entry_data: &[u8],
        entry_offsets: Option<&[usize]>,
    ) -> Result<PlacedBasket, WriteError> {
        let keylen = basket_key_len(branch, tree);
        let last = keylen + entry_data.len();
        let payload: std::borrow::Cow<'_, [u8]> = if let Some(offsets) = entry_offsets {
            let mut full = Vec::with_capacity(entry_data.len() + 4 * (offsets.len() + 2));
            full.extend_from_slice(entry_data);
            append_entry_offsets(&mut full, offsets, keylen);
            std::borrow::Cow::Owned(full)
        } else {
            std::borrow::Cow::Borrowed(entry_data)
        };
        if payload.len() > MAX_OBJECT_SIZE {
            return Err(WriteError::Invalid(format!(
                "tree {tree:?}: branch {branch:?} basket takes {} bytes; a basket holds at most {MAX_OBJECT_SIZE}",
                payload.len()
            )));
        }
        let packed = if self.compression.is_compressed() {
            self.pack(&payload)
        } else {
            std::borrow::Cow::Borrowed(&payload[..])
        };
        let nbytes = keylen + packed.len();
        self.room(nbytes)?;
        let at = self.pos;
        let hdr = basket_header(
            nbytes,
            payload.len(),
            self.dt,
            keylen,
            at,
            pdir,
            branch,
            tree,
            buffer_size,
            nev_buf_size,
            nev_buf,
            last,
        );
        self.writer.write_all(&hdr)?;
        self.writer.write_all(&packed)?;
        self.pos += nbytes as u64;
        self.update_large();
        Ok(PlacedBasket {
            seek: at,
            nbytes,
            tot_bytes: keylen + payload.len(),
            first_entry,
        })
    }

    /// Write an already-encoded (compressed or raw) `TBasket` payload directly to the stream with a freshly written
    /// 64-bit (v1004) `TKey` + `TBasket` header pointing at the new file position, without decompressing or
    /// recompressing the payload.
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
        self.write_raw_basket_payload_with_ver(
            true,
            branch,
            tree,
            pdir,
            cycle,
            buffer_size,
            nev_buf_size,
            nev_buf,
            first_entry,
            obj_len,
            last,
            raw_payload,
        )
    }

    /// Write an already-encoded (compressed or raw) `TBasket` payload directly to the stream with either a
    /// 32-bit (v4, `is_large == false`) or 64-bit (v1004, `is_large == true`) `TKey` + `TBasket` header.
    ///
    /// Preserving v4 vs v1004 preserves `fKeylen` so raw payloads with internal `fKeylen`-relative offsets
    /// (e.g. entry-offset tables or streamed object references) remain valid without re-encoding.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn write_raw_basket_payload_with_ver(
        &mut self,
        is_large: bool,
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
        let keylen = basket_key_len_for(is_large, branch, tree);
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
        self.room(nbytes)?;
        let at = self.pos;
        let hdr = basket_header_with_ver(
            is_large,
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
        )?;
        self.writer.write_all(&hdr)?;
        self.writer.write_all(raw_payload)?;
        self.pos += nbytes as u64;
        self.update_large();
        Ok(PlacedBasket {
            seek: at,
            nbytes,
            tot_bytes,
            first_entry,
        })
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
        Ok(self.dirs[dir_id].seek_dir)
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
        if self.dirs[dir_id].names.contains(name) {
            return Err(WriteError::Invalid(format!(
                "{class} {name:?}: the directory already holds an item of that name"
            )));
        }
        let (is_large, kl, pdir) = self.next_object_key_info(dir_id, class, name, title)?;
        let record = build_record(kl)?;
        let key = self.write_object_raw(is_large, class, name, title, pdir, &record)?;
        self.claim_in_dir(dir_id, name, class)?;
        self.dirs[dir_id].keys.push(key);
        Ok(())
    }

    /// Add a histogram to directory `dir` (`""` for the top directory).
    pub fn add_histogram(&mut self, dir: &str, histogram: &Histogram) -> Result<(), WriteError> {
        histogram.check()?;
        let dir_id = self.ensure_dir(dir)?;
        if self.dirs[dir_id].names.contains(&histogram.name) {
            return Err(WriteError::Invalid(format!(
                "histogram {:?}: the directory already holds an item of that name",
                histogram.name
            )));
        }
        self.room(histogram.contents.len() * histogram.class.width() + histogram.sumw2.len() * 8)?;
        let (is_large, kl, pdir) = self.next_object_key_info(
            dir_id,
            histogram.class.name(),
            &histogram.name,
            &histogram.title,
        )?;
        let record = histogram.record(kl);
        let h = self.write_object_raw(
            is_large,
            histogram.class.name(),
            &histogram.name,
            &histogram.title,
            pdir,
            &record,
        )?;
        self.claim_in_dir(dir_id, &histogram.name, "histogram")?;
        self.dirs[dir_id].keys.push(h);
        Ok(())
    }

    /// Add a profile (`TProfile`, `TProfile2D`, or `TProfile3D`) to directory `dir`.
    pub fn add_profile(&mut self, dir: &str, profile: &Profile) -> Result<(), WriteError> {
        profile.check()?;
        let dir_id = self.ensure_dir(dir)?;
        let h = &profile.histogram;
        if self.dirs[dir_id].names.contains(&h.name) {
            return Err(WriteError::Invalid(format!(
                "profile {:?}: the directory already holds an item of that name",
                h.name
            )));
        }
        self.room(h.contents.len().saturating_mul(24))?;
        let (is_large, kl, pdir) =
            self.next_object_key_info(dir_id, profile.class_name(), &h.name, &h.title)?;
        let record = profile.record(kl);
        let key = self.write_object_raw(
            is_large,
            profile.class_name(),
            &h.name,
            &h.title,
            pdir,
            &record,
        )?;
        if h.class.dimension() == 3 {
            self.needs_ext_streamer = true;
        }
        self.claim_in_dir(dir_id, &h.name, "profile")?;
        self.dirs[dir_id].keys.push(key);
        Ok(())
    }

    /// Add a graph (`TGraph`, `TGraphErrors`, or `TGraphAsymmErrors`) to directory `dir`.
    pub fn add_graph(&mut self, dir: &str, graph: &Graph) -> Result<(), WriteError> {
        graph.check()?;
        let dir_id = self.ensure_dir(dir)?;
        if self.dirs[dir_id].names.contains(&graph.name) {
            return Err(WriteError::Invalid(format!(
                "graph {:?}: the directory already holds an item of that name",
                graph.name
            )));
        }
        self.room(graph.x.len() * 8 * 2)?;
        let (is_large, kl, pdir) =
            self.next_object_key_info(dir_id, graph.class.name(), &graph.name, &graph.title)?;
        let record = graph.record(kl);
        let key = self.write_object_raw(
            is_large,
            graph.class.name(),
            &graph.name,
            &graph.title,
            pdir,
            &record,
        )?;
        self.claim_in_dir(dir_id, &graph.name, "graph")?;
        self.dirs[dir_id].keys.push(key);
        Ok(())
    }

    /// Add a `TEfficiency` to directory `dir`.
    pub fn add_efficiency(&mut self, dir: &str, efficiency: &Efficiency) -> Result<(), WriteError> {
        efficiency.check()?;
        let dir_id = self.ensure_dir(dir)?;
        if self.dirs[dir_id].names.contains(&efficiency.name) {
            return Err(WriteError::Invalid(format!(
                "efficiency {:?}: the directory already holds an item of that name",
                efficiency.name
            )));
        }
        self.room(efficiency.estimated_size() as usize)?;
        let (is_large, kl, pdir) =
            self.next_object_key_info(dir_id, "TEfficiency", &efficiency.name, &efficiency.title)?;
        let record = efficiency.record(kl);
        let key = self.write_object_raw(
            is_large,
            "TEfficiency",
            &efficiency.name,
            &efficiency.title,
            pdir,
            &record,
        )?;
        self.needs_ext_streamer = true;
        self.claim_in_dir(dir_id, &efficiency.name, "efficiency")?;
        self.dirs[dir_id].keys.push(key);
        Ok(())
    }

    /// Add a `TParameter<T>` to directory `dir`.
    pub fn add_parameter(&mut self, dir: &str, parameter: &Parameter) -> Result<(), WriteError> {
        parameter.check()?;
        let dir_id = self.ensure_dir(dir)?;
        if self.dirs[dir_id].names.contains(&parameter.name) {
            return Err(WriteError::Invalid(format!(
                "parameter {:?}: the directory already holds an item of that name",
                parameter.name
            )));
        }
        let class = parameter.class_name();
        let (is_large, _kl, pdir) =
            self.next_object_key_info(dir_id, class, &parameter.name, "")?;
        let record = parameter.record();
        let key = self.write_object_raw(is_large, class, &parameter.name, "", pdir, &record)?;
        self.needs_ext_streamer = true;
        self.claim_in_dir(dir_id, &parameter.name, "parameter")?;
        self.dirs[dir_id].keys.push(key);
        Ok(())
    }

    /// Add a `TObjString` under key `name` in directory `dir`.
    pub fn add_obj_string(
        &mut self,
        dir: &str,
        name: &str,
        obj: &ObjString,
    ) -> Result<(), WriteError> {
        obj.check(name)?;
        let dir_id = self.ensure_dir(dir)?;
        if self.dirs[dir_id].names.contains(name) {
            return Err(WriteError::Invalid(format!(
                "ObjString {name:?}: the directory already holds an item of that name"
            )));
        }
        let (is_large, _kl, pdir) =
            self.next_object_key_info(dir_id, "TObjString", name, OBJ_STRING_TITLE)?;
        let record = obj.record();
        let key = self.write_object_raw(
            is_large,
            "TObjString",
            name,
            OBJ_STRING_TITLE,
            pdir,
            &record,
        )?;
        self.needs_ext_streamer = true;
        self.claim_in_dir(dir_id, name, "ObjString")?;
        self.dirs[dir_id].keys.push(key);
        Ok(())
    }

    /// Add a `TNamed` to directory `dir`.
    pub fn add_named(&mut self, dir: &str, named: &Named) -> Result<(), WriteError> {
        self.add_named_as(dir, &named.name, named)
    }

    /// Add a `TNamed` under key `key_name` in directory `dir` (preserving `named.name` inside the object record).
    pub(crate) fn add_named_as(
        &mut self,
        dir: &str,
        key_name: &str,
        named: &Named,
    ) -> Result<(), WriteError> {
        named.check_with_key_name(key_name)?;
        let dir_id = self.ensure_dir(dir)?;
        if self.dirs[dir_id].names.contains(key_name) {
            return Err(WriteError::Invalid(format!(
                "Named {key_name:?}: the directory already holds an item of that name"
            )));
        }
        let (is_large, _kl, pdir) =
            self.next_object_key_info(dir_id, "TNamed", key_name, &named.title)?;
        let record = named.record();
        let key =
            self.write_object_raw(is_large, "TNamed", key_name, &named.title, pdir, &record)?;
        self.claim_in_dir(dir_id, key_name, "Named")?;
        self.dirs[dir_id].keys.push(key);
        Ok(())
    }

    /// Add an in-memory [`Tree`] to directory `dir`, splitting columns into multi-basket streams according to
    /// [`Options::basket_size`].
    pub fn add_tree(&mut self, dir: &str, tree: &Tree) -> Result<(), WriteError> {
        let dir_id = self.ensure_dir(dir)?;
        if self.dirs[dir_id].names.contains(&tree.name) {
            return Err(WriteError::Invalid(format!(
                "tree {:?}: the directory already holds an item of that name",
                tree.name
            )));
        }
        let fits_single_basket = self.single_basket_flat_trees
            && self.auto_flush == 0
            && tree.is_all_scalar()
            && tree.columns.iter().all(|(_, c)| {
                c.scalar_byte_len()
                    .is_some_and(|b| b <= self.basket_size as u64)
            });
        if fits_single_basket {
            tree.check()?;
            let pdir = self.dirs[dir_id].seek_dir;
            let n = tree.entries();
            let mut all_baskets: Vec<Vec<PlacedBasket>> = Vec::with_capacity(tree.columns.len());
            for (bname, col) in &tree.columns {
                if n == 0 {
                    all_baskets.push(Vec::new());
                } else {
                    let width = col.branch_kind().fixed_entry_width().unwrap();
                    let size = n * width;
                    self.room(if self.compression.is_compressed() {
                        size / 100
                    } else {
                        size
                    })?;
                    let mut data = Vec::with_capacity(size);
                    col.append_fixed_range(0, n, &mut data);
                    let placed = self.write_basket_bytes(
                        bname,
                        &tree.name,
                        pdir,
                        self.basket_size,
                        width as i32,
                        n,
                        0,
                        &data,
                        None,
                    )?;
                    all_baskets.push(vec![placed]);
                }
            }
            let specs = tree.branch_specs();
            let metas: Vec<BranchRecordMeta<'_>> = specs
                .iter()
                .zip(&all_baskets)
                .map(|(spec, bks)| BranchRecordMeta {
                    name: &spec.name,
                    kind: &spec.kind,
                    baskets: bks,
                    basket_size: self.basket_size,
                    is_counter: false,
                    max_count: 0,
                    counter_idx: None,
                })
                .collect();
            let (is_large, kl, pdir) =
                self.next_object_key_info(dir_id, "TTree", &tree.name, &tree.title)?;
            let record = encode_tree_record(
                &tree.name,
                &tree.title,
                n as u64,
                &metas,
                kl,
                self.setting,
                0,
            );
            let key =
                self.write_object_raw(is_large, "TTree", &tree.name, &tree.title, pdir, &record)?;
            self.claim_in_dir(dir_id, &tree.name, "tree")?;
            self.dirs[dir_id].keys.push(key);
            return Ok(());
        }

        let (specs, _, _) = tree.check_streaming()?;
        let col_refs: Vec<&Column> = tree.columns.iter().map(|(_, c)| c).collect();
        let mut tw = self.create_tree_in_dir(dir_id, &tree.name, &tree.title, specs)?;
        tw.fill_batch_refs(&col_refs)?;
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
        if self.dirs[dir_id].names.contains(name) {
            return Err(WriteError::Invalid(format!(
                "tree {name:?}: the directory already holds an item of that name"
            )));
        }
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
            target: TreeTarget::Writer(self),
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

    /// Create a streaming [`RNTupleStream`] for a new Format 1.0 `ROOT::RNTuple` in directory `dir`.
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
        if self.dirs[dir_id].names.contains(name) {
            return Err(WriteError::Invalid(format!(
                "RNTuple {name:?}: the directory already holds an item of that name"
            )));
        }
        let writer = crate::rntuple::write::RNTupleWriter::new(
            RNTupleTarget::Writer(self),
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

    pub(crate) fn finish_rntuple_anchor(
        &mut self,
        dir_id: usize,
        name: &str,
        title: &str,
        anchor: &[u8],
    ) -> Result<(), WriteError> {
        let (is_large, _kl, pdir) =
            self.next_object_key_info(dir_id, "ROOT::RNTuple", name, title)?;
        let key = self.write_object_raw(is_large, "ROOT::RNTuple", name, title, pdir, anchor)?;
        self.needs_ext_streamer = true;
        self.claim_in_dir(dir_id, name, "RNTuple")?;
        self.dirs[dir_id].keys.push(key);
        Ok(())
    }

    /// Write a `ROOT::RNTuple` anchor key into directory `dir` and switch `StreamerInfo` to include `ROOT::RNTuple`.
    #[cfg(test)]
    pub(crate) fn write_rntuple_anchor(
        &mut self,
        dir: &str,
        name: &str,
        title: &str,
        anchor: &[u8],
    ) -> Result<(), WriteError> {
        check_name(name, "RNTuple")?;
        check_key("ROOT::RNTuple", name, title)?;
        let dir_id = self.ensure_dir(dir)?;
        if self.dirs[dir_id].names.contains(name) {
            return Err(WriteError::Invalid(format!(
                "RNTuple {name:?}: the directory already holds an item of that name"
            )));
        }
        self.finish_rntuple_anchor(dir_id, name, title, anchor)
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
        let (is_large, kl, pdir) = self.next_object_key_info(dir_id, "TTree", name, title)?;
        let record = encode_tree_record(name, title, entries, metas, kl, self.setting, auto_flush);
        let key = self.write_object_raw(is_large, "TTree", name, title, pdir, &record)?;
        if uses_branch_element {
            self.needs_ext_streamer = true;
        }
        self.claim_in_dir(dir_id, name, "tree")?;
        self.dirs[dir_id].keys.push(key);
        Ok(())
    }

    /// Finalize the file: write all directory key lists, `StreamerInfo`, `TFree`, patch directory records and the
    /// 100-byte `TFile` header, flush `W`, and return it.
    pub fn finish(mut self) -> Result<W, WriteError> {
        // 1. Write subdirectory key lists (children first, then top directory).
        for id in (1..self.dirs.len()).rev() {
            let keys = std::mem::take(&mut self.dirs[id].keys);
            let name = self.dirs[id].name.clone();
            let seek_dir = self.dirs[id].seek_dir;
            let (seek_keys, nbytes_keys) =
                self.write_keys_list(&keys, "TDirectory", &name, &name, seek_dir)?;
            self.dirs[id].seek_keys = seek_keys;
            self.dirs[id].nbytes_keys = nbytes_keys;
        }
        let top_keys = std::mem::take(&mut self.dirs[0].keys);
        let fname = self.file_name.clone();
        let (top_seek_keys, top_nbytes_keys) =
            self.write_keys_list(&top_keys, "TFile", &fname, "", BEGIN as u64)?;
        self.dirs[0].seek_keys = top_seek_keys;
        self.dirs[0].nbytes_keys = top_nbytes_keys;

        // 2. Write StreamerInfo (re-based if its key is 64-bit, merging any extra incoming StreamerInfos).
        let seek_info = self.pos;
        let si_is_large = self.use_large_key(seek_info, BEGIN as u64);
        let si_kl = key_len_for(si_is_large, "TList", "StreamerInfo", "Doubly linked list");
        let si_bytes = if let Some(extra) = self.extra_streamers.take() {
            let base = if self.needs_ext_streamer {
                STREAMER_INFO_EXT
            } else {
                STREAMER_INFO
            };
            let mut merged = RawStreamerList::parse(base, 64)?;
            merged.merge_from(&extra);
            std::borrow::Cow::Owned(merged.encode(si_kl))
        } else {
            streamer_info_bytes(self.needs_ext_streamer, si_kl)?
        };
        self.write_object_raw(
            si_is_large,
            "TList",
            "StreamerInfo",
            "Doubly linked list",
            BEGIN as u64,
            &si_bytes,
        )?;
        let nbytes_info = (self.pos - seek_info) as u32;

        // 3. Write TFree (checking if TFree itself crosses large_file_threshold).
        let seek_free = self.pos;
        let mut free_is_large = self.use_large_key(seek_free, BEGIN as u64);
        let mut free_kl = key_len_for(free_is_large, "TFile", &self.file_name, "");
        let mut seg_len = if free_is_large { 18usize } else { 10usize };
        if !free_is_large && seek_free + (free_kl + seg_len) as u64 >= self.large_file_threshold {
            self.is_large = true;
            free_is_large = true;
            free_kl = key_len_for(true, "TFile", &self.file_name, "");
            seg_len = 18;
        }
        let end = seek_free + (free_kl + seg_len) as u64;
        let free_last = if self.is_large {
            end + MAX_FILE_SIZE
        } else {
            MAX_FILE_SIZE
        };
        let free_data = tfree_payload(&[(end, free_last)], self.is_large)?;
        debug_assert_eq!(free_data.len(), seg_len);
        let nbytes_free = free_kl + free_data.len();
        self.room(nbytes_free)?;
        let free_key = key_header_for(
            free_is_large,
            nbytes_free,
            free_data.len(),
            seek_free,
            BEGIN as u64,
            "TFile",
            &self.file_name,
            "",
            self.dt,
            1,
        )?;
        self.writer.write_all(&free_key)?;
        self.writer.write_all(&free_data)?;
        self.pos += nbytes_free as u64;
        debug_assert_eq!(self.pos, end);

        // 4. Patch top TFile key + TDirectory record and all subdirectory TDirectory records.
        let top_rec_len = self.top_names.len() + DIR_RECORD;
        let top_key = key_header_for(
            false,
            self.top_kl + top_rec_len,
            top_rec_len,
            BEGIN as u64,
            0,
            "TFile",
            &self.file_name,
            "",
            self.dt,
            1,
        )?;
        let top_dir_large = self.is_large || self.dirs[0].seek_keys >= self.large_file_threshold;
        let top_dir_rec = dir_record_for(
            top_dir_large,
            self.dt,
            self.dt,
            self.dirs[0].nbytes_keys,
            self.dirs[0].nbytes_name,
            BEGIN as u64,
            0,
            self.dirs[0].seek_keys,
            &self.uuid,
        )?;
        self.writer.seek(SeekFrom::Start(BEGIN as u64))?;
        self.writer.write_all(&top_key)?;
        self.writer.write_all(&self.top_names)?;
        self.writer.write_all(&top_dir_rec)?;

        for id in 1..self.dirs.len() {
            let d = &self.dirs[id];
            let pdir = self.dirs[d.parent.unwrap()].seek_dir;
            let d_large = self.is_large
                || d.seek_dir >= self.large_file_threshold
                || pdir >= self.large_file_threshold
                || d.seek_keys >= self.large_file_threshold;
            let rec = dir_record_for(
                d_large,
                self.dt,
                self.dt,
                d.nbytes_keys,
                d.nbytes_name,
                d.seek_dir,
                pdir,
                d.seek_keys,
                &self.uuid,
            )?;
            self.writer
                .seek(SeekFrom::Start(d.seek_dir + d.key_len as u64))?;
            self.writer.write_all(&rec)?;
        }

        // 5. Patch the 100-byte TFile header at offset 0.
        let hdr = file_header_bytes(
            self.is_large,
            FILE_VERSION,
            BEGIN as u32,
            end,
            seek_free,
            nbytes_free as u32,
            1,
            self.dirs[0].nbytes_name as u32,
            self.setting,
            seek_info,
            nbytes_info,
            &self.uuid,
        )?;
        self.writer.seek(SeekFrom::Start(0))?;
        self.writer.write_all(&hdr)?;
        self.writer.seek(SeekFrom::Start(end))?;
        self.writer.flush()?;
        Ok(self.writer)
    }
}

impl<W: Write + Seek> RBlobSink for FileWriter<W> {
    fn write_rblob(&mut self, payload: &[u8], uncompressed_len: usize) -> Result<u64, WriteError> {
        const RBLOB_KEY_LEN: usize = 42;
        if payload.len() > MAX_OBJECT_SIZE || uncompressed_len > MAX_OBJECT_SIZE {
            return Err(WriteError::Invalid(format!(
                "RBlob payload ({} bytes, uncompressed {uncompressed_len}) exceeds {MAX_OBJECT_SIZE}",
                payload.len()
            )));
        }
        let nbytes = RBLOB_KEY_LEN + payload.len();
        self.room(nbytes)?;
        let at = self.pos;
        let h = key_header_for(
            true,
            nbytes,
            uncompressed_len,
            at,
            BEGIN as u64,
            "RBlob",
            "",
            "",
            self.dt,
            1,
        )?;
        debug_assert_eq!(h.len(), RBLOB_KEY_LEN);
        self.writer.write_all(&h)?;
        self.writer.write_all(payload)?;
        self.pos += nbytes as u64;
        self.update_large();
        Ok(at + RBLOB_KEY_LEN as u64)
    }
}

pub(crate) enum RNTupleTarget<'a, W> {
    Writer(&'a mut FileWriter<W>),
    Updater(&'a mut FileUpdater<W>),
}

impl<W: Write + Seek> RBlobSink for RNTupleTarget<'_, W> {
    fn write_rblob(&mut self, payload: &[u8], uncompressed_len: usize) -> Result<u64, WriteError> {
        match self {
            RNTupleTarget::Writer(w) => w.write_rblob(payload, uncompressed_len),
            RNTupleTarget::Updater(u) => u.write_rblob(payload, uncompressed_len),
        }
    }
}

/// Streaming Format 1.0 `ROOT::RNTuple` writer inside a [`FileWriter`] or [`FileUpdater`].
///
/// Streams pages and envelopes as opaque `RBlob` keys directly into the enclosing `TFile`, writing the
/// `ROOT::RNTuple` anchor key into its directory when [`RNTupleStream::finish`] is called.
#[must_use = "call finish() to write the RNTuple footer and anchor key"]
pub struct RNTupleStream<'a, W: Write + Seek> {
    pub(crate) dir_id: usize,
    pub(crate) name: String,
    pub(crate) title: String,
    pub(crate) writer: crate::rntuple::write::RNTupleWriter<RNTupleTarget<'a, W>>,
}

impl<W: Write + Seek> RNTupleStream<'_, W> {
    /// Total number of entries filled so far.
    pub fn entries(&self) -> u64 {
        self.writer.entries()
    }

    /// Append one entry (one [`crate::rntuple::EntryValue`] per top-level field, in schema order).
    pub fn fill(&mut self, values: &[crate::rntuple::EntryValue]) -> Result<(), WriteError> {
        self.writer.fill(values)
    }

    /// Append a columnar batch (one [`crate::rntuple::FieldData`] per top-level field, all of equal length).
    pub fn fill_batch(&mut self, columns: &[crate::rntuple::FieldData]) -> Result<(), WriteError> {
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
        let (anchor, target) = self.writer.finish_anchor()?;
        match target {
            RNTupleTarget::Writer(w) => {
                w.finish_rntuple_anchor(self.dir_id, &self.name, &self.title, &anchor)
            }
            RNTupleTarget::Updater(u) => {
                u.finish_rntuple_anchor(self.dir_id, &self.name, &self.title, &anchor)
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Streaming TreeWriter<'a, W>
// ---------------------------------------------------------------------------

/// Maximum number of ready baskets buffered in one parallel compression wave.
const MAX_PARALLEL_BASKETS_PER_WAVE: usize = 64;
/// Maximum total uncompressed payload bytes buffered in one parallel compression wave.
const MAX_PARALLEL_BASKET_WAVE_BYTES: usize = 16 * 1024 * 1024;

pub(crate) enum TreeTarget<'a, W> {
    Writer(&'a mut FileWriter<W>),
    Updater(&'a mut FileUpdater<W>),
}

impl<W> TreeTarget<'_, W> {
    fn compression(&self) -> Compression {
        match self {
            TreeTarget::Writer(fw) => fw.compression,
            TreeTarget::Updater(fu) => fu.compression(),
        }
    }
}

pub(crate) struct BranchStreamState {
    pub(crate) is_counter: bool,
    pub(crate) max_count: i32,
    pub(crate) counter_idx: Option<usize>,
    pub(crate) basket_size: Option<usize>,
    pub(crate) buf: Vec<u8>,
    pub(crate) entry_offsets: Vec<usize>,
    pub(crate) nev_buf: usize,
    pub(crate) first_entry: u64,
    pub(crate) baskets: Vec<PlacedBasket>,
}

struct PendingBasket {
    branch_idx: usize,
    last: usize,
    nev_buf: usize,
    first_entry: u64,
    buffer_size: usize,
    nev_buf_size: i32,
    payload: Vec<u8>,
}

struct CompressedBasket {
    branch_idx: usize,
    last: usize,
    nev_buf: usize,
    first_entry: u64,
    buffer_size: usize,
    nev_buf_size: i32,
    obj_len: usize,
    packed: Vec<u8>,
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
    pub(crate) target: TreeTarget<'a, W>,
    pub(crate) dir_id: usize,
    pub(crate) pdir: u64,
    pub(crate) name: String,
    pub(crate) title: String,
    pub(crate) specs: Vec<BranchSpec>,
    pub(crate) validated: ValidatedSpecs,
    pub(crate) states: Vec<BranchStreamState>,
    pub(crate) entries: u64,
    pub(crate) entries_in_cluster: u64,
    pub(crate) basket_size: usize,
    pub(crate) compression_threads: usize,
    pub(crate) auto_flush: i64,
    pub(crate) poisoned: bool,
}

impl<W: Write + Seek> TreeWriter<'_, W> {
    fn effective_branch_basket_size(&self, idx: usize) -> usize {
        self.states[idx].basket_size.unwrap_or(self.basket_size)
    }

    fn check_not_poisoned(&self) -> Result<(), WriteError> {
        if self.poisoned {
            return Err(WriteError::Invalid(format!(
                "tree {:?}: writer is poisoned after an earlier write failure",
                self.name
            )));
        }
        Ok(())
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
        let Some(idx) = self.specs.iter().position(|s| s.name == branch_name) else {
            return Err(WriteError::Invalid(format!(
                "tree {:?}: unknown branch {branch_name:?}",
                self.name
            )));
        };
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
        let (n, batch_max_counts) =
            validate_column_slice(&self.name, &self.specs, &self.validated, columns)?;
        if n == 0 {
            return Ok(());
        }
        if self
            .entries
            .checked_add(n as u64)
            .is_none_or(|e| e > i64::MAX as u64)
        {
            return Err(WriteError::Invalid(format!(
                "tree {:?}: entry count overflows i64",
                self.name
            )));
        }

        let auto_flush = self.auto_flush;
        let res = (|| -> Result<(), WriteError> {
            for (i, &max_c) in batch_max_counts.iter().enumerate() {
                if self.states[i].is_counter && max_c > self.states[i].max_count {
                    self.states[i].max_count = max_c;
                }
            }

            let mut pending: Vec<PendingBasket> = Vec::new();
            let mut pending_bytes: usize = 0;

            if auto_flush > 0 {
                let cluster_cap = auto_flush as u64;
                let mut var_byte_offsets = vec![0usize; columns.len()];
                let mut row_cursor = 0usize;
                while row_cursor < n {
                    let rem_in_cluster = cluster_cap.saturating_sub(self.entries_in_cluster);
                    let take =
                        (n - row_cursor).min(usize::try_from(rem_in_cluster).unwrap_or(usize::MAX));
                    let row_end = row_cursor + take;
                    let base_entry = self.entries;
                    for (i, col) in columns.iter().enumerate() {
                        let bsize = self.effective_branch_basket_size(i);
                        if let Some(width) = self.specs[i].kind.fixed_entry_width() {
                            self.append_fixed_column_range(
                                i,
                                col,
                                row_cursor,
                                row_end,
                                base_entry,
                                width,
                                bsize,
                                &mut pending,
                                &mut pending_bytes,
                            )?;
                        } else {
                            self.append_variable_column_range(
                                i,
                                col,
                                row_cursor,
                                row_end,
                                base_entry,
                                &mut var_byte_offsets[i],
                                bsize,
                                &mut pending,
                                &mut pending_bytes,
                            )?;
                        }
                    }
                    self.entries += take as u64;
                    self.entries_in_cluster += take as u64;
                    row_cursor = row_end;
                    if self.entries_in_cluster >= cluster_cap {
                        for i in 0..self.specs.len() {
                            self.stage_branch_basket(i, &mut pending, &mut pending_bytes)?;
                        }
                        self.flush_pending_baskets(&mut pending, &mut pending_bytes)?;
                        self.entries_in_cluster = 0;
                    }
                }
                self.flush_pending_baskets(&mut pending, &mut pending_bytes)?;
            } else {
                let base_entry = self.entries;
                for (i, col) in columns.iter().enumerate() {
                    let bsize = self.effective_branch_basket_size(i);
                    if let Some(width) = self.specs[i].kind.fixed_entry_width() {
                        self.append_fixed_column_range(
                            i,
                            col,
                            0,
                            n,
                            base_entry,
                            width,
                            bsize,
                            &mut pending,
                            &mut pending_bytes,
                        )?;
                    } else {
                        let mut val_offset = 0usize;
                        self.append_variable_column_range(
                            i,
                            col,
                            0,
                            n,
                            base_entry,
                            &mut val_offset,
                            bsize,
                            &mut pending,
                            &mut pending_bytes,
                        )?;
                    }
                }
                self.flush_pending_baskets(&mut pending, &mut pending_bytes)?;
                self.entries += n as u64;
            }
            Ok(())
        })();
        if res.is_err() {
            self.poisoned = true;
        }
        res
    }

    #[allow(clippy::too_many_arguments)]
    fn append_fixed_column_range(
        &mut self,
        idx: usize,
        col: &Column,
        row_start: usize,
        row_end: usize,
        base_entry: u64,
        width: usize,
        bsize: usize,
        pending: &mut Vec<PendingBasket>,
        pending_bytes: &mut usize,
    ) -> Result<(), WriteError> {
        let max_entries_by_obj = (MAX_OBJECT_SIZE / width).min(i32::MAX as usize).max(1);
        let target_entries = (bsize / width).max(1).min(max_entries_by_obj);
        let mut cursor = row_start;
        while cursor < row_end {
            if self.states[idx].nev_buf == 0 {
                self.states[idx].first_entry = base_entry + (cursor - row_start) as u64;
            }
            let room_in_basket = target_entries.saturating_sub(self.states[idx].nev_buf);
            if room_in_basket == 0 {
                self.stage_branch_basket(idx, pending, pending_bytes)?;
                continue;
            }
            let take = (row_end - cursor).min(room_in_basket);
            col.append_fixed_range(cursor, cursor + take, &mut self.states[idx].buf);
            self.states[idx].nev_buf += take;
            cursor += take;
            if self.states[idx].nev_buf >= target_entries {
                self.stage_branch_basket(idx, pending, pending_bytes)?;
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn append_variable_column_range(
        &mut self,
        idx: usize,
        col: &Column,
        row_start: usize,
        row_end: usize,
        base_entry: u64,
        val_offset: &mut usize,
        bsize: usize,
        pending: &mut Vec<PendingBasket>,
        pending_bytes: &mut usize,
    ) -> Result<(), WriteError> {
        let mut tmp_entry = Vec::new();
        for row in row_start..row_end {
            tmp_entry.clear();
            match col {
                Column::Counted {
                    kind,
                    counts,
                    values,
                    ..
                } => {
                    let width = kind.size();
                    let bytes = counts[row] * width;
                    push_le_as_be(
                        &mut tmp_entry,
                        &values[*val_offset..*val_offset + bytes],
                        width,
                    );
                    *val_offset += bytes;
                }
                Column::Vector {
                    kind,
                    counts,
                    values,
                } => {
                    let width = kind.size();
                    let count = counts[row];
                    let bytes = count * width;
                    let byte_count = 6usize
                        .checked_add(bytes)
                        .filter(|&bc| bc <= MAX_OBJECT_SIZE)
                        .ok_or_else(|| {
                            WriteError::Invalid(format!(
                                "tree {:?}: vector entry at row {row} exceeds {MAX_OBJECT_SIZE}",
                                self.name
                            ))
                        })?;
                    tmp_entry.reserve(10 + bytes);
                    tmp_entry.extend_from_slice(&((byte_count as u32) | BYTE_COUNT).to_be_bytes());
                    tmp_entry.extend_from_slice(&10u16.to_be_bytes());
                    tmp_entry.extend_from_slice(&(count as i32).to_be_bytes());
                    push_le_as_be(
                        &mut tmp_entry,
                        &values[*val_offset..*val_offset + bytes],
                        width,
                    );
                    *val_offset += bytes;
                }
                Column::StdString(rows) | Column::TString(rows) => {
                    push_tstring(&mut tmp_entry, &rows[row]);
                }
                Column::VectorString(rows) => {
                    let strs = &rows[row];
                    let body_len = strs
                        .iter()
                        .try_fold(0usize, |acc, s| acc.checked_add(string_len(s)))
                        .ok_or_else(|| {
                            WriteError::Invalid(format!(
                                "tree {:?}: vector<string> entry at row {row} overflows",
                                self.name
                            ))
                        })?;
                    let byte_count = 6usize
                        .checked_add(body_len)
                        .filter(|&bc| bc <= MAX_OBJECT_SIZE)
                        .ok_or_else(|| WriteError::Invalid(format!("tree {:?}: vector<string> entry at row {row} exceeds {MAX_OBJECT_SIZE}", self.name)))?;
                    tmp_entry.reserve(10 + body_len);
                    tmp_entry.extend_from_slice(&((byte_count as u32) | BYTE_COUNT).to_be_bytes());
                    tmp_entry.extend_from_slice(&10u16.to_be_bytes());
                    tmp_entry.extend_from_slice(&(strs.len() as i32).to_be_bytes());
                    for s in strs {
                        push_tstring(&mut tmp_entry, s);
                    }
                }
                _ => unreachable!("append_variable_column_range called on fixed column"),
            }

            if tmp_entry.len().saturating_add(12) > MAX_OBJECT_SIZE {
                return Err(WriteError::Invalid(format!(
                    "tree {:?}: branch {:?} entry at row {row} takes {} bytes, exceeding single-basket limit {MAX_OBJECT_SIZE}",
                    self.name, self.specs[idx].name, tmp_entry.len()
                )));
            }

            let next_nev = self.states[idx].nev_buf + 1;
            let projected = self.states[idx].buf.len() + tmp_entry.len() + 4 * (next_nev + 2);
            if self.states[idx].nev_buf > 0 && projected > MAX_OBJECT_SIZE {
                self.stage_branch_basket(idx, pending, pending_bytes)?;
            }
            if self.states[idx].nev_buf == 0 {
                self.states[idx].first_entry = base_entry + (row - row_start) as u64;
            }
            let off = self.states[idx].buf.len();
            self.states[idx].entry_offsets.push(off);
            self.states[idx].buf.extend_from_slice(&tmp_entry);
            self.states[idx].nev_buf += 1;

            let current_size = self.states[idx].buf.len() + 4 * (self.states[idx].nev_buf + 2);
            if current_size >= bsize {
                self.stage_branch_basket(idx, pending, pending_bytes)?;
            }
        }
        Ok(())
    }

    fn stage_branch_basket(
        &mut self,
        idx: usize,
        pending: &mut Vec<PendingBasket>,
        pending_bytes: &mut usize,
    ) -> Result<(), WriteError> {
        if self.states[idx].nev_buf == 0 {
            return Ok(());
        }
        let branch = &self.specs[idx].name;
        let keylen = basket_key_len(branch, &self.name);
        let nev_buf_size = self.specs[idx].kind.basket_nev_buf_size();
        let is_var = self.specs[idx].kind.is_variable();
        let st = &mut self.states[idx];
        let mut payload = std::mem::take(&mut st.buf);
        let last = keylen + payload.len();
        if is_var {
            append_entry_offsets(&mut payload, &st.entry_offsets, keylen);
            st.entry_offsets.clear();
        }
        if payload.len() > MAX_OBJECT_SIZE {
            return Err(WriteError::Invalid(format!(
                "tree {:?}: branch {branch:?} basket takes {} bytes; a basket holds at most {MAX_OBJECT_SIZE}",
                self.name,
                payload.len()
            )));
        }
        let nev_buf = st.nev_buf;
        let first_entry = st.first_entry;
        let buffer_size = st.basket_size.unwrap_or(self.basket_size);
        st.nev_buf = 0;
        *pending_bytes = pending_bytes.saturating_add(payload.len());
        pending.push(PendingBasket {
            branch_idx: idx,
            last,
            nev_buf,
            first_entry,
            buffer_size,
            nev_buf_size,
            payload,
        });
        if pending.len() >= MAX_PARALLEL_BASKETS_PER_WAVE
            || *pending_bytes >= MAX_PARALLEL_BASKET_WAVE_BYTES
        {
            self.flush_pending_baskets(pending, pending_bytes)?;
        }
        Ok(())
    }

    fn flush_pending_baskets(
        &mut self,
        pending: &mut Vec<PendingBasket>,
        pending_bytes: &mut usize,
    ) -> Result<(), WriteError> {
        if pending.is_empty() {
            return Ok(());
        }
        let batch = std::mem::take(pending);
        let total_bytes = std::mem::take(pending_bytes);
        let compression = self.target.compression();
        if !compression.is_compressed() {
            for pb in batch {
                let obj_len = pb.payload.len();
                self.write_encoded_basket(
                    pb.branch_idx,
                    pb.buffer_size,
                    pb.nev_buf_size,
                    pb.nev_buf,
                    pb.first_entry,
                    obj_len,
                    pb.last,
                    &pb.payload,
                )?;
            }
            return Ok(());
        }

        let threads = self.compression_threads;
        let compressed: Vec<CompressedBasket> = crate::parallel::try_map_indexed_owned(
            threads,
            total_bytes,
            batch,
            move |_, pb| -> Result<CompressedBasket, WriteError> {
                let obj_len = pb.payload.len();
                let packed =
                    match compress::pack(&pb.payload, compression, compress::COMPRESS_ABOVE) {
                        std::borrow::Cow::Owned(v) => v,
                        std::borrow::Cow::Borrowed(_) => pb.payload,
                    };
                Ok(CompressedBasket {
                    branch_idx: pb.branch_idx,
                    last: pb.last,
                    nev_buf: pb.nev_buf,
                    first_entry: pb.first_entry,
                    buffer_size: pb.buffer_size,
                    nev_buf_size: pb.nev_buf_size,
                    obj_len,
                    packed,
                })
            },
        )?;

        for cb in compressed {
            self.write_encoded_basket(
                cb.branch_idx,
                cb.buffer_size,
                cb.nev_buf_size,
                cb.nev_buf,
                cb.first_entry,
                cb.obj_len,
                cb.last,
                &cb.packed,
            )?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn write_encoded_basket(
        &mut self,
        branch_idx: usize,
        buffer_size: usize,
        nev_buf_size: i32,
        nev_buf: usize,
        first_entry: u64,
        obj_len: usize,
        last: usize,
        encoded_payload: &[u8],
    ) -> Result<(), WriteError> {
        let branch = &self.specs[branch_idx].name;
        let placed = match &mut self.target {
            TreeTarget::Writer(fw) => fw.write_raw_basket_payload(
                branch,
                &self.name,
                self.pdir,
                0,
                buffer_size,
                nev_buf_size,
                nev_buf,
                first_entry,
                obj_len,
                last,
                encoded_payload,
            )?,
            TreeTarget::Updater(fu) => fu.write_raw_basket_payload(
                branch,
                &self.name,
                self.pdir,
                0,
                buffer_size,
                nev_buf_size,
                nev_buf,
                first_entry,
                obj_len,
                last,
                encoded_payload,
            )?,
        };
        self.states[branch_idx].baskets.push(placed);
        Ok(())
    }

    /// Append a pre-encoded (already compressed or raw) basket directly to branch `branch_idx` without decompressing
    /// or recompressing `raw_payload`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn append_raw_basket(
        &mut self,
        branch_idx: usize,
        buffer_size: usize,
        nev_buf_size: i32,
        nev_buf: usize,
        first_entry: u64,
        obj_len: usize,
        last: usize,
        raw_payload: &[u8],
    ) -> Result<(), WriteError> {
        self.check_not_poisoned()?;
        if branch_idx >= self.specs.len() {
            return Err(WriteError::Invalid(format!(
                "tree {:?}: raw basket branch index {branch_idx} out of range ({})",
                self.name,
                self.specs.len()
            )));
        }
        if self.states[branch_idx].nev_buf != 0 {
            return Err(WriteError::Invalid(format!(
                "tree {:?}: cannot append raw basket to branch {:?} while buffered entries are unflushed",
                self.name, self.specs[branch_idx].name
            )));
        }
        let branch = &self.specs[branch_idx].name;
        let cycle = self.states[branch_idx].baskets.len().min(i16::MAX as usize) as i16;
        let placed = match &mut self.target {
            TreeTarget::Writer(fw) => fw.write_raw_basket_payload(
                branch,
                &self.name,
                self.pdir,
                cycle,
                buffer_size,
                nev_buf_size,
                nev_buf,
                first_entry,
                obj_len,
                last,
                raw_payload,
            ),
            TreeTarget::Updater(fu) => fu.write_raw_basket_payload(
                branch,
                &self.name,
                self.pdir,
                cycle,
                buffer_size,
                nev_buf_size,
                nev_buf,
                first_entry,
                obj_len,
                last,
                raw_payload,
            ),
        };
        let placed = match placed {
            Ok(p) => p,
            Err(e) => {
                self.poisoned = true;
                return Err(e);
            }
        };
        self.states[branch_idx].baskets.push(placed);
        Ok(())
    }

    /// Record the total entry count after raw-basket copying.
    pub(crate) fn set_total_entries(&mut self, entries: u64) -> Result<(), WriteError> {
        self.check_not_poisoned()?;
        if entries > i64::MAX as u64 {
            return Err(WriteError::Invalid(format!(
                "tree {:?}: entry count {entries} overflows i64",
                self.name
            )));
        }
        self.entries = entries;
        Ok(())
    }

    /// Raise a counter branch's recorded `TLeaf::fMaximum` (used during fast raw-basket copying).
    pub(crate) fn raise_counter_max(&mut self, branch_idx: usize, max_count: i32) {
        if let Some(st) = self.states.get_mut(branch_idx) {
            if st.is_counter && max_count > st.max_count {
                st.max_count = max_count;
            }
        }
    }

    /// Flush any remaining buffered baskets and write the `TTree` metadata record and key to the file.
    pub fn finish(mut self) -> Result<(), WriteError> {
        self.check_not_poisoned()?;
        let mut pending: Vec<PendingBasket> = Vec::new();
        let mut pending_bytes: usize = 0;
        for i in 0..self.specs.len() {
            self.stage_branch_basket(i, &mut pending, &mut pending_bytes)?;
        }
        self.flush_pending_baskets(&mut pending, &mut pending_bytes)?;
        let uses_elem = self.specs.iter().any(|s| s.kind.uses_branch_element());
        let metas: Vec<BranchRecordMeta<'_>> = self
            .specs
            .iter()
            .zip(&self.states)
            .map(|(spec, st)| BranchRecordMeta {
                name: &spec.name,
                kind: &spec.kind,
                baskets: &st.baskets,
                basket_size: st.basket_size.unwrap_or(self.basket_size),
                is_counter: st.is_counter,
                max_count: st.max_count,
                counter_idx: st.counter_idx,
            })
            .collect();
        match self.target {
            TreeTarget::Writer(fw) => fw.finish_tree_record(
                self.dir_id,
                &self.name,
                &self.title,
                self.entries,
                &metas,
                uses_elem,
                self.auto_flush,
            ),
            TreeTarget::Updater(fu) => fu.finish_tree_record(
                self.dir_id,
                &self.name,
                &self.title,
                self.entries,
                &metas,
                uses_elem,
                self.auto_flush,
            ),
        }
    }
}

fn validate_column_slice(
    tree_name: &str,
    specs: &[BranchSpec],
    validated: &ValidatedSpecs,
    columns: &[&Column],
) -> Result<(usize, Vec<i32>), WriteError> {
    let what = format!("tree {tree_name:?}");
    if columns.len() != specs.len() {
        return Err(WriteError::Invalid(format!(
            "{what}: expected {} columns, got {}",
            specs.len(),
            columns.len()
        )));
    }
    let n = columns.first().map_or(0, |c| c.len());
    for (spec, col) in specs.iter().zip(columns) {
        col.check(&what, &spec.name)?;
        if col.branch_kind() != spec.kind {
            return Err(WriteError::Invalid(format!(
                "{what}: column {:?} has kind {:?}, expected {:?}",
                spec.name,
                col.branch_kind(),
                spec.kind
            )));
        }
        if col.len() != n {
            return Err(WriteError::Invalid(format!(
                "{what}: column {:?} has {} values, column {:?} has {n}",
                spec.name,
                col.len(),
                specs[0].name
            )));
        }
        // Upfront per-row MAX_OBJECT_SIZE validation before mutating any branch state.
        match col {
            Column::Counted { kind, counts, .. } => {
                let width = kind.size();
                for (row, &cnt) in counts.iter().enumerate() {
                    let entry_len = cnt.checked_mul(width).ok_or_else(|| {
                        WriteError::Invalid(format!(
                            "{what}: branch {:?} entry at row {row} overflows single-basket limit {MAX_OBJECT_SIZE}",
                            spec.name
                        ))
                    })?;
                    if entry_len.saturating_add(12) > MAX_OBJECT_SIZE {
                        return Err(WriteError::Invalid(format!(
                            "{what}: branch {:?} entry at row {row} takes {entry_len} bytes, exceeding single-basket limit {MAX_OBJECT_SIZE}",
                            spec.name
                        )));
                    }
                }
            }
            Column::Vector { kind, counts, .. } => {
                let width = kind.size();
                for (row, &cnt) in counts.iter().enumerate() {
                    let bytes = cnt.checked_mul(width).ok_or_else(|| {
                        WriteError::Invalid(format!(
                            "{what}: vector entry at row {row} exceeds {MAX_OBJECT_SIZE}"
                        ))
                    })?;
                    let entry_len = bytes.checked_add(10).ok_or_else(|| {
                        WriteError::Invalid(format!(
                            "{what}: vector entry at row {row} exceeds {MAX_OBJECT_SIZE}"
                        ))
                    })?;
                    if entry_len.saturating_add(12) > MAX_OBJECT_SIZE {
                        return Err(WriteError::Invalid(format!(
                            "{what}: branch {:?} vector entry at row {row} takes {entry_len} bytes, exceeding single-basket limit {MAX_OBJECT_SIZE}",
                            spec.name
                        )));
                    }
                }
            }
            Column::StdString(rows) | Column::TString(rows) => {
                for (row, s) in rows.iter().enumerate() {
                    let entry_len = string_len(s);
                    if entry_len.saturating_add(12) > MAX_OBJECT_SIZE {
                        return Err(WriteError::Invalid(format!(
                            "{what}: branch {:?} entry at row {row} takes {entry_len} bytes, exceeding single-basket limit {MAX_OBJECT_SIZE}",
                            spec.name
                        )));
                    }
                }
            }
            Column::VectorString(rows) => {
                for (row, strs) in rows.iter().enumerate() {
                    if strs.len() > i32::MAX as usize {
                        return Err(WriteError::Invalid(format!(
                            "{what}: vector<string> entry at row {row} overflows"
                        )));
                    }
                    let body_len = strs
                        .iter()
                        .try_fold(0usize, |acc, s| acc.checked_add(string_len(s)))
                        .ok_or_else(|| {
                            WriteError::Invalid(format!(
                                "{what}: vector<string> entry at row {row} overflows"
                            ))
                        })?;
                    let entry_len = body_len.checked_add(10).ok_or_else(|| {
                        WriteError::Invalid(format!(
                            "{what}: vector<string> entry at row {row} exceeds {MAX_OBJECT_SIZE}"
                        ))
                    })?;
                    if entry_len.saturating_add(12) > MAX_OBJECT_SIZE {
                        return Err(WriteError::Invalid(format!(
                            "{what}: branch {:?} vector<string> entry at row {row} takes {entry_len} bytes, exceeding single-basket limit {MAX_OBJECT_SIZE}",
                            spec.name
                        )));
                    }
                }
            }
            _ => {}
        }
    }
    let max_counts = validate_column_refs(tree_name, specs, validated, columns)?;
    Ok((n, max_counts))
}

#[cfg(test)]
mod tests {
    use super::*;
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
        fw.write_rntuple_anchor("", "ntpl", "my rntuple", b"dummy-anchor-bytes")
            .unwrap();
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
        let mut classes = DynClasses::new(64);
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
        let mut classes = DynClasses::new(64);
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
            Ok(named.record())
        })
        .unwrap();
        assert_eq!(
            observed_kl,
            key_len_for(false, "TNamed", "raw_item", "raw title")
        );
        assert!(matches!(
            fw.add_raw_object("nested/sub", "TNamed", "raw_item", "dup", |_| Ok(
                named.record()
            )),
            Err(WriteError::Invalid(_))
        ));

        // 4. write_raw_basket_payload_with_ver supports both v4 (32-bit) and v1004 (64-bit) basket headers.
        let raw_payload = [0x11u8, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88];
        let kl_v4 = basket_key_len_for(false, "x", "t");
        let placed_v4 = fw
            .write_raw_basket_payload_with_ver(
                false,
                "x",
                "t",
                sub_seek,
                1,
                32_000,
                8,
                1,
                0,
                raw_payload.len(),
                kl_v4 + raw_payload.len(),
                &raw_payload,
            )
            .unwrap();
        let kl_v1004 = basket_key_len_for(true, "x", "t");
        let placed_v1004 = fw
            .write_raw_basket_payload_with_ver(
                true,
                "x",
                "t",
                sub_seek,
                2,
                32_000,
                8,
                1,
                1,
                raw_payload.len(),
                kl_v1004 + raw_payload.len(),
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
