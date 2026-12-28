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
use crate::members::{fits, Object, Reader, Streamer, Value};
use crate::streamed::{count, counted_version, exact};

/// Look up the custom reader for a RooFit class that always uses a hand-written `Streamer`.
pub(crate) fn handwritten(class: &str) -> Option<Streamer> {
    Some(match class {
        "RooRealVar" => real_var,
        "RooLinkedList" => linked_list,
        "RooRefArray" => |r, c, class| {
            r.record(c, class, 1..=1, |r, c, object| {
                Ok(object.with_base(r.trefarray(c)?))
            })
        },
        "RooWorkspace::CodeRepo" => code_repo,
        "RooAbsBinning" => |r, c, class| {
            r.record(c, class, 1..=2, |r, c, object| {
                let base = if object.version == 1 {
                    r.tobject(c)?
                } else {
                    r.tnamed(c)?
                };
                Ok(object
                    .with_base(base)
                    .with_base(r.class(c, "RooPrintable")?))
            })
        },
        "TBasket" => |r, c, _| basket(r, c),
        _ => return None,
    })
}

/// Dispatch RooFit classes with version-dependent hand-written streamers, falling back to streamer-info reading.
pub(crate) fn read(r: &mut Reader, c: &mut Cursor, class: &str) -> Result<Object> {
    match class {
        "RooCategory" => {
            let (version, checksum, end) = r.version(c, class)?;
            if version == 3 {
                return r.members(c, class, version, checksum, end);
            }
            if version != 1 && version != 2 {
                return Err(Error::Unsupported(format!("RooCategory version {version}")));
            }
            let object = Object::new(class, version).with_base(r.class(c, "RooAbsCategoryLValue")?);
            let shared = if version == 1 {
                r.pointer(c)?
            } else {
                r.class_value(c, "RooCategorySharedProperties")?
            };
            exact(c, end, class, version as u16)?;
            Ok(object.with("_sharedProp", shared))
        }
        "RooBinning" => {
            let (version, checksum, end) = r.version(c, class)?;
            if version != 1 {
                return r.members(c, class, version, checksum, end);
            }
            let object = Object::new(class, 1)
                .with_base(r.class(c, "RooAbsBinning")?)
                .with("_xlo", Value::Float(c.f64()?))
                .with("_xhi", Value::Float(c.f64()?))
                .with("_ownBoundLo", Value::Bool(c.u8()? != 0))
                .with("_ownBoundHi", Value::Bool(c.u8()? != 0))
                .with("_nbins", Value::Int(c.i32()? as i64))
                .with("_boundaries", r.class_value(c, "TList")?);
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
            let object = Object::new(class, 1)
                .with("_expr", Value::Str(c.string()?))
                .with("_cat", r.class_value(c, "RooCatType")?);
            exact(c, end, class, version)?;
            Ok(object)
        }
        _ => r.class_buffer(c, class),
    }
}

fn real_var(r: &mut Reader, c: &mut Cursor, class: &str) -> Result<Object> {
    r.record(c, class, 1..=10, |r, c, object| {
        let version = object.version;
        let mut object = object.with_base(r.class(c, "RooAbsRealLValue")?);
        if version == 1 {
            object = object
                .with("fitMin", Value::Float(c.f64()?))
                .with("fitMax", Value::Float(c.f64()?))
                .with("fitBins", Value::Int(c.i32()? as i64));
        }
        for name in ["_error", "_asymErrLo", "_asymErrHi"] {
            object = object.with(name, Value::Float(c.f64()?));
        }
        if version >= 2 {
            object = object.with("_binning", r.pointer(c)?);
        }
        Ok(match version {
            1 | 2 => object,
            3 => object.with("_sharedProp", r.pointer(c)?),
            _ => object.with(
                "_sharedProp",
                r.class_value(c, "RooRealVarSharedProperties")?,
            ),
        })
    })
}

fn linked_list(r: &mut Reader, c: &mut Cursor, class: &str) -> Result<Object> {
    let header = c.version()?;
    let version = header.version;
    if !(1..=3).contains(&version) {
        return Err(Error::Unsupported(format!("{class} version {version}")));
    }
    let object = Object::new(class, version as i32).with_base(r.tobject(c)?);
    let n = count(c, class)?;
    fits(c, n, 4, format_args!("{class} of {n} objects"))?;
    let objects = (0..n).map(|_| r.pointer(c)).collect::<Result<_>>()?;
    let mut object = object.with("objects", Value::Array(objects));
    if version > 1 {
        object = object.with("_name", Value::Str(c.string()?));
    }
    if let Some(end) = header.end {
        exact(c, end, class, version)?;
    }
    Ok(object)
}

/// `RooWorkspace::CodeRepo`: members `classes` (the names of `_fmap`), `relations` (`_c2fmap`) and `headers`
/// (`_ehmap`, version 2), each a list of names.
fn code_repo(r: &mut Reader, c: &mut Cursor, class: &str) -> Result<Object> {
    r.record(c, class, 1..=2, |_, c, mut object| {
        let maps = [("classes", 3), ("relations", 2), ("headers", 2)];
        for (name, strings) in maps.into_iter().take(object.version as usize + 1) {
            let n = count(c, class)?;
            fits(c, n, 1, format_args!("{class}: {n} entries"))?;
            let mut names = Vec::with_capacity(n);
            for _ in 0..n {
                names.push(Value::Str(c.string()?));
                for _ in 0..strings {
                    c.string()?;
                }
            }
            object = object.with(name, Value::Array(names));
        }
        Ok(object)
    })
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
    let mut object = Object::new("TBasket", version as i32)
        .with("fKeylen", Value::Int(key_len as i64))
        .with("fNevBuf", Value::Int(nev_buf as i64))
        .with("fLast", Value::Int(last as i64))
        .with("fFlag", Value::Int(raw_flag as i64));
    let signed_flag = raw_flag as i8;
    let generate_offsets = signed_flag >= 80;
    let flag = if generate_offsets {
        signed_flag - 80
    } else {
        signed_flag
    };
    if !generate_offsets && flag != 0 && flag % 10 != 2 {
        if nev_buf != 0 {
            let len = offsets_len(c, "TBasket offsets")?;
            if len > c.remaining() {
                return Err(c.error(format!(
                    "TBasket offsets of {len} bytes, {} remain",
                    c.remaining()
                )));
            }
            r.charge(c, len)?;
            object = object.with("fEntryOffset", Value::Bytes(c.bytes(len)?.to_vec()));
        }
        if flag > 40 {
            let len = offsets_len(c, "TBasket displacements")?;
            c.skip(len)?;
        }
    }
    if flag == 1 || flag > 10 {
        let len = if version > 1 {
            usize::try_from(last).map_err(|_| c.error(format!("TBasket fLast {last}")))?
        } else {
            count(c, "TBasket buffer")?
        };
        if len > c.remaining() {
            return Err(c.error(format!(
                "TBasket buffer of {len} bytes, {} remain",
                c.remaining()
            )));
        }
        r.charge(c, len)?;
        object = object.with("fBuffer", Value::Bytes(c.bytes(len)?.to_vec()));
    }
    Ok(object)
}

/// Compute the byte size of a counted array of 4-byte offsets.
fn offsets_len(c: &mut Cursor, what: &str) -> Result<usize> {
    count(c, what)?.checked_mul(4).ok_or_else(|| c.error(what))
}
