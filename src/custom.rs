//! The classes whose `Streamer` ROOT's RooFit writes by hand, read as that `Streamer` reads them (ROOT 5.22 to
//! 6.38, `roofit/roofitcore/src`), for the class versions accepted here; every other class is read from its
//! streamer info (`Reader::class_buffer`).
//!
//! - `RooRealVar` (versions 1 to 10): a byte count and version, its `RooAbsRealLValue` (by its streamer info),
//!   `_error`, `_asymErrLo`, `_asymErrHi` (doubles; version 1 has the fit range and bins before them), the binning
//!   (an object pointer, from version 2), and its shared properties: an object pointer in version 3, a
//!   `RooRealVarSharedProperties` record from version 4.
//! - `RooLinkedList` (versions 1 to 3): a version (no byte count is required), its `TObject`, the size, each object
//!   pointer, then `_name` from version 2.
//! - `RooRefArray` (version 1): a byte count and version around a `TRefArray` record.
//! - `RooCategory`: version 1 is its `RooAbsCategoryLValue` and an object pointer to its shared properties, version
//!   2 the same with a `RooCategorySharedProperties` record in place of the pointer, version 3 its streamer info.
//! - `RooWorkspace::CodeRepo` (versions 1 and 2): the class names of the code stored with the workspace and their
//!   files (`TString`s counted by an `Int_t` each), and in version 2 the extra headers.
//! - `RooAbsBinning` (versions 1 and 2): its `TObject` (version 1) or `TNamed`, then its `RooPrintable`.
//! - `RooBinning` version 1: its `RooAbsBinning`, `_xlo`, `_xhi`, `_ownBoundLo`, `_ownBoundHi`, `_nbins` and a
//!   `TList` of `RooDouble` boundaries; later versions by their streamer info.
//! - `RooMappedCategory::Entry` without a streamer info in the file (ROOT 5 wrote it by hand): a byte count and
//!   version, `_expr` and a `RooCatType` record.
//! - `TBasket` (a basket kept in a `TBranch` record, as in the tree of a `RooTreeDataStore`): its key header, version,
//!   sizes, flag, entry offsets and buffer, as `TBasket::Streamer` writes them.

use crate::cursor::Cursor;
use crate::error::{Error, Result};
use crate::members::{Object, Reader, Value};
use crate::streamed::{count, counted_version, exact};

pub(crate) fn is_custom(class: &str) -> bool {
    matches!(
        class,
        "RooRealVar"
            | "RooLinkedList"
            | "RooRefArray"
            | "RooWorkspace::CodeRepo"
            | "RooAbsBinning"
            | "TBasket"
    )
}

pub(crate) fn read(r: &mut Reader, c: &mut Cursor, class: &str) -> Result<Object> {
    match class {
        "RooRealVar" => real_var(r, c),
        "RooLinkedList" => linked_list(r, c),
        "RooRefArray" => {
            let (version, end) = counted_version(c, class)?;
            if version != 1 {
                return Err(Error::Unsupported(format!("RooRefArray version {version}")));
            }
            let mut object = Object::new(class, 1);
            object.bases.push(r.trefarray(c)?);
            exact(c, end, class, version)?;
            Ok(object)
        }
        "RooCategory" => category(r, c),
        "RooWorkspace::CodeRepo" => code_repo(c),
        "RooAbsBinning" => abs_binning(r, c),
        "RooBinning" => {
            let (version, checksum, end) = r.version(c, class)?;
            if version != 1 {
                return r.members(c, class, version, checksum, end);
            }
            let mut object = Object::new(class, 1);
            object.bases.push(r.class(c, "RooAbsBinning")?);
            object.members.push(("_xlo".into(), Value::Float(c.f64()?)));
            object.members.push(("_xhi".into(), Value::Float(c.f64()?)));
            object
                .members
                .push(("_ownBoundLo".into(), Value::Bool(c.u8()? != 0)));
            object
                .members
                .push(("_ownBoundHi".into(), Value::Bool(c.u8()? != 0)));
            object
                .members
                .push(("_nbins".into(), Value::Int(c.i32()? as i64)));
            object.members.push((
                "_boundaries".into(),
                Value::Object(Box::new(r.class(c, "TList")?)),
            ));
            exact(c, end, class, 1)?;
            Ok(object)
        }
        "RooMappedCategory::Entry" if !r.has_info(class) => {
            let (version, end) = counted_version(c, class)?;
            if version != 1 {
                return Err(Error::Unsupported(format!(
                    "{class} version {version} without a streamer info"
                )));
            }
            let mut object = Object::new(class, 1);
            object
                .members
                .push(("_expr".into(), Value::Str(c.string()?)));
            object.members.push((
                "_cat".into(),
                Value::Object(Box::new(r.class(c, "RooCatType")?)),
            ));
            exact(c, end, class, version)?;
            Ok(object)
        }
        "TBasket" => basket(r, c),
        _ => r.class_buffer(c, class),
    }
}

fn real_var(r: &mut Reader, c: &mut Cursor) -> Result<Object> {
    let (version, end) = counted_version(c, "RooRealVar")?;
    if !(1..=10).contains(&version) {
        return Err(Error::Unsupported(format!("RooRealVar version {version}")));
    }
    let mut object = Object::new("RooRealVar", version as i32);
    object.bases.push(r.class(c, "RooAbsRealLValue")?);
    if version == 1 {
        object
            .members
            .push(("fitMin".into(), Value::Float(c.f64()?)));
        object
            .members
            .push(("fitMax".into(), Value::Float(c.f64()?)));
        object
            .members
            .push(("fitBins".into(), Value::Int(c.i32()? as i64)));
    }
    for name in ["_error", "_asymErrLo", "_asymErrHi"] {
        object.members.push((name.into(), Value::Float(c.f64()?)));
    }
    if version >= 2 {
        let binning = r.pointer(c)?;
        object.members.push(("_binning".into(), binning));
    }
    if version == 3 {
        let shared = r.pointer(c)?;
        object.members.push(("_sharedProp".into(), shared));
    } else if version >= 4 {
        let shared = r.class(c, "RooRealVarSharedProperties")?;
        object
            .members
            .push(("_sharedProp".into(), Value::Object(Box::new(shared))));
    }
    exact(c, end, "RooRealVar", version)?;
    Ok(object)
}

fn linked_list(r: &mut Reader, c: &mut Cursor) -> Result<Object> {
    let header = c.version()?;
    let version = header.version;
    if !(1..=3).contains(&version) {
        return Err(Error::Unsupported(format!(
            "RooLinkedList version {version}"
        )));
    }
    let mut object = Object::new("RooLinkedList", version as i32);
    object.bases.push(r.tobject(c)?);
    let n = count(c, "RooLinkedList")?;
    if n > c.remaining() / 4 {
        return Err(c.error(format!(
            "RooLinkedList of {n} objects, {} bytes remain",
            c.remaining()
        )));
    }
    let objects = (0..n).map(|_| r.pointer(c)).collect::<Result<Vec<_>>>()?;
    object
        .members
        .push(("objects".into(), Value::Array(objects)));
    if version > 1 {
        object
            .members
            .push(("_name".into(), Value::Str(c.string()?)));
    }
    if let Some(end) = header.end {
        exact(c, end, "RooLinkedList", version)?;
    }
    Ok(object)
}

fn category(r: &mut Reader, c: &mut Cursor) -> Result<Object> {
    let (version, checksum, end) = r.version(c, "RooCategory")?;
    let mut object = Object::new("RooCategory", version);
    match version {
        1 | 2 => {
            object.bases.push(r.class(c, "RooAbsCategoryLValue")?);
            let shared = if version == 1 {
                r.pointer(c)?
            } else {
                Value::Object(Box::new(r.class(c, "RooCategorySharedProperties")?))
            };
            object.members.push(("_sharedProp".into(), shared));
            exact(c, end, "RooCategory", version as u16)?;
            Ok(object)
        }
        3 => r.members(c, "RooCategory", version, checksum, end),
        _ => Err(Error::Unsupported(format!("RooCategory version {version}"))),
    }
}

/// `RooWorkspace::CodeRepo`: members `classes` (the names of `_fmap`), `relations` (`_c2fmap`) and `headers`
/// (`_ehmap`, version 2), each a list of names.
fn code_repo(c: &mut Cursor) -> Result<Object> {
    let class = "RooWorkspace::CodeRepo";
    let (version, end) = counted_version(c, class)?;
    if !(1..=2).contains(&version) {
        return Err(Error::Unsupported(format!("{class} version {version}")));
    }
    let mut object = Object::new(class, version as i32);
    let maps: &[(&str, usize)] = if version == 2 {
        &[("classes", 3), ("relations", 2), ("headers", 2)]
    } else {
        &[("classes", 3), ("relations", 2)]
    };
    for &(name, strings) in maps {
        let n = count(c, class)?;
        if n > c.remaining() {
            return Err(c.error(format!(
                "{class}: {n} entries, {} bytes remain",
                c.remaining()
            )));
        }
        let mut names = Vec::with_capacity(n);
        for _ in 0..n {
            names.push(Value::Str(c.string()?));
            for _ in 0..strings {
                c.string()?;
            }
        }
        object.members.push((name.into(), Value::Array(names)));
    }
    exact(c, end, class, version)?;
    Ok(object)
}

fn abs_binning(r: &mut Reader, c: &mut Cursor) -> Result<Object> {
    let (version, end) = counted_version(c, "RooAbsBinning")?;
    if !(1..=2).contains(&version) {
        return Err(Error::Unsupported(format!(
            "RooAbsBinning version {version}"
        )));
    }
    let mut object = Object::new("RooAbsBinning", version as i32);
    object.bases.push(if version == 1 {
        r.tobject(c)?
    } else {
        r.tnamed(c)?
    });
    object.bases.push(r.class(c, "RooPrintable")?);
    exact(c, end, "RooAbsBinning", version)?;
    Ok(object)
}

/// `TBasket::Streamer`: `TKey::Streamer` (`fNbytes`, version, `fObjlen`, `fDatime`, `fKeylen`, `fCycle`, the
/// two seeks, 64-bit when the key version is above 1000, and three `TString`s), then the basket's version,
/// `fBufferSize`, `fNevBufSize` (negative when the IO bits byte follows), `fNevBuf`, `fLast` and a flag; then,
/// unless the flag is 0, ends in 2 or is 80 or more, the entry offsets (a count and the offsets) and, for a flag
/// above 40, the displacements; then, for a flag of 1 or above 10, the buffer's first `fLast` bytes (a count and the
/// bytes in version 1). Members `fKeylen`, `fNevBuf`, `fLast`, `fFlag`, and optionally `fEntryOffset` / `fBuffer`.
fn basket(r: &mut Reader, c: &mut Cursor) -> Result<Object> {
    let _nbytes = c.i32()?;
    let key_version = c.i16()?;
    let _objlen = c.i32()?;
    let _datime = c.u32()?;
    let key_len = c.i16()?;
    let _cycle = c.i16()?;
    c.skip(if key_version > 1000 { 16 } else { 8 })?;
    for _ in 0..3 {
        c.string()?;
    }
    let version = c.u16()?;
    let _buffer_size = c.i32()?;
    if c.i32()? < 0 {
        c.u8()?;
    }
    let nev_buf = c.i32()?;
    let last = c.i32()?;
    let raw_flag = c.u8()?;
    let mut flag = raw_flag as i8 as i32;
    let generate_offsets = flag >= 80;
    if generate_offsets {
        flag -= 80;
    }
    let mut entry_offsets = None;
    if !generate_offsets && flag != 0 && flag % 10 != 2 {
        if nev_buf != 0 {
            let n = count(c, "TBasket offsets")?;
            let byte_len = n.checked_mul(4).ok_or_else(|| c.error("TBasket offsets"))?;
            if byte_len > c.remaining() {
                return Err(c.error(format!(
                    "TBasket offsets of {byte_len} bytes, {} remain",
                    c.remaining()
                )));
            }
            r.charge(c, byte_len)?;
            entry_offsets = Some(c.bytes(byte_len)?.to_vec());
        }
        if flag > 40 {
            let n = count(c, "TBasket displacements")?;
            c.skip(
                n.checked_mul(4)
                    .ok_or_else(|| c.error("TBasket displacements"))?,
            )?;
        }
    }
    let mut buffer = None;
    if flag == 1 || flag > 10 {
        let n = if version > 1 {
            usize::try_from(last).map_err(|_| c.error(format!("TBasket fLast {last}")))?
        } else {
            count(c, "TBasket buffer")?
        };
        if n > c.remaining() {
            return Err(c.error(format!(
                "TBasket buffer of {n} bytes, {} remain",
                c.remaining()
            )));
        }
        r.charge(c, n)?;
        buffer = Some(c.bytes(n)?.to_vec());
    }
    let mut object = Object::new("TBasket", version as i32);
    object
        .members
        .push(("fKeylen".into(), Value::Int(key_len as i64)));
    object
        .members
        .push(("fNevBuf".into(), Value::Int(nev_buf as i64)));
    object
        .members
        .push(("fLast".into(), Value::Int(last as i64)));
    object
        .members
        .push(("fFlag".into(), Value::Int(raw_flag as i64)));
    if let Some(offsets) = entry_offsets {
        object
            .members
            .push(("fEntryOffset".into(), Value::Bytes(offsets)));
    }
    if let Some(buf) = buffer {
        object.members.push(("fBuffer".into(), Value::Bytes(buf)));
    }
    Ok(object)
}
