//! Pieces of ROOT's streamed layouts shared by the object readers: counted arrays, `TObject` with its unique ID
//! and bits, object pointers (`TBufferFile::WriteObjectAny`), and lists of `TObjString`.
//!
//! Every count read from the file is checked against the bytes left before anything is allocated for it.

use std::ops::RangeInclusive;

use crate::columns::{self, Kind};
use crate::cursor::{Cursor, BYTE_COUNT_MASK, CLASS_MASK, MAP_OFFSET, NEW_CLASS_TAG};
use crate::error::{Error, Result};

/// The bytes of `n` values of `width` bytes each.
fn value_bytes<'a>(c: &mut Cursor<'a>, n: usize, width: usize, what: &str) -> Result<&'a [u8]> {
    match n.checked_mul(width) {
        Some(bytes) if bytes <= c.remaining() => c.bytes(bytes),
        _ => Err(c.error(format!(
            "{what}: {n} values of {width} bytes, {} bytes remain",
            c.remaining()
        ))),
    }
}

/// `n` values of `width` bytes each, read by `read`, after checking that the bytes are there.
pub(crate) fn values<T>(
    c: &mut Cursor,
    n: usize,
    width: usize,
    what: &str,
    read: impl Fn(&mut Cursor) -> Result<T>,
) -> Result<Vec<T>> {
    let mut values = Cursor::new(value_bytes(c, n, width, what)?, 0);
    (0..n).map(|_| read(&mut values)).collect()
}

/// `n` numbers of `kind`, widened to `f64` (a 64-bit integer above 2^53 is rounded to the nearest).
pub(crate) fn numbers(c: &mut Cursor, kind: Kind, n: usize, what: &str) -> Result<Vec<f64>> {
    columns::values(kind, value_bytes(c, n, kind.size(), what)?)
}

/// A non-negative count (`Int_t`) as `usize`.
pub(crate) fn count(c: &mut Cursor, what: &str) -> Result<usize> {
    let n = c.i32()?;
    usize::try_from(n).map_err(|_| c.error(format!("{what}: count {n}")))
}

/// `TArrayD` as a member or base (its own streamer): `fN`, then `fN` doubles, no version header.
pub(crate) fn array_f64(c: &mut Cursor, what: &str) -> Result<Vec<f64>> {
    let n = count(c, what)?;
    numbers(c, Kind::F64, n, what)
}

/// `TObject::Streamer`: version, `fUniqueID`, `fBits`, and the process ID when the object is referenced.
/// Returns (unique ID, bits).
pub(crate) fn tobject(c: &mut Cursor) -> Result<(u32, u32)> {
    let _version = c.u16()?;
    let unique_id = c.u32()?;
    let bits = c.u32()?;
    const IS_REFERENCED: u32 = 1 << 4;
    if bits & IS_REFERENCED != 0 {
        let _pid = c.u16()?;
    }
    Ok((unique_id, bits))
}

/// `TNamed` with a byte count: returns (name, title, bits of its `TObject`).
pub(crate) fn tnamed(c: &mut Cursor) -> Result<(String, String, u32)> {
    let header = c.version()?;
    let end = header
        .end
        .ok_or_else(|| c.error("TNamed without a byte count"))?;
    let (_, bits) = tobject(c)?;
    let name = c.string()?;
    let title = c.string()?;
    if c.pos() > end {
        return Err(c.error("TNamed runs past its byte count"));
    }
    c.seek(end)?;
    Ok((name, title, bits))
}

/// A version header that must carry a byte count; returns (version, end).
pub(crate) fn counted_version(c: &mut Cursor, what: &str) -> Result<(u16, usize)> {
    let header = c.version()?;
    let end = header
        .end
        .ok_or_else(|| c.error(format!("{what} without a byte count")))?;
    Ok((header.version, end))
}

/// Seek to `end` of a record, refusing a record whose members ran past it.
pub(crate) fn finish(c: &mut Cursor, end: usize, what: &str) -> Result<()> {
    if c.pos() > end {
        return Err(c.error(format!(
            "{what} runs {} bytes past its byte count",
            c.pos() - end
        )));
    }
    c.seek(end)
}

/// The end of a record read member by member: the cursor must be exactly at its byte count, or the layout read is
/// not the one written.
pub(crate) fn exact(c: &mut Cursor, end: usize, class: &str, version: u16) -> Result<()> {
    if c.pos() < end {
        return Err(c.error(format!(
            "{class} version {version}: {} bytes left after its last member",
            end - c.pos()
        )));
    }
    finish(c, end, class)
}

/// The record of a `class` in one of the `accepted` class versions, whose members `read` (given the version) reads
/// up to exactly its byte count.
pub(crate) fn record<'a, T>(
    c: &mut Cursor<'a>,
    class: &str,
    accepted: RangeInclusive<u16>,
    read: impl FnOnce(&mut Cursor<'a>, u16) -> Result<T>,
) -> Result<T> {
    let (version, end) = counted_version(c, class)?;
    if !accepted.contains(&version) {
        return Err(Error::Unsupported(format!(
            "{class} class version {version}"
        )));
    }
    let value = read(c, version)?;
    exact(c, end, class, version)?;
    Ok(value)
}

/// A `TObjArray` in one of the `accepted` versions (1 to 3): `elements` is given its size (the member `what`) and
/// reads its elements up to exactly its byte count.
pub(crate) fn object_array<T>(
    c: &mut Cursor,
    accepted: RangeInclusive<u16>,
    what: &str,
    elements: impl FnOnce(&mut Cursor, usize) -> Result<T>,
) -> Result<T> {
    let (version, end) = counted_version(c, "TObjArray")?;
    if !accepted.contains(&version) {
        return Err(Error::Unsupported(format!("TObjArray version {version}")));
    }
    if version > 2 {
        tobject(c)?;
    }
    if version > 1 {
        let _name = c.string()?;
    }
    let n = count(c, what)?;
    let _lower_bound = c.i32()?;
    let read = elements(c, n)?;
    exact(c, end, "TObjArray", version)?;
    Ok(read)
}

/// Skip the `TAttLine`, `TAttFill` and `TAttMarker` bases of an object that is drawn.
pub(crate) fn skip_drawing_attributes(c: &mut Cursor) -> Result<()> {
    for base in ["TAttLine", "TAttFill", "TAttMarker"] {
        c.skip_versioned(base)?;
    }
    Ok(())
}

/// What an object pointer (`TBufferFile::WriteObjectAny`) holds.
pub(crate) enum Pointer {
    Null,
    /// A reference to an object written earlier in the same buffer.
    Reference,
    /// A new object of `class`; the cursor is at its body, which ends at `end`.
    Object {
        class: String,
        end: usize,
    },
}

/// An object pointer: a null tag, a reference to an object earlier in the buffer, or a byte count, a class tag
/// (a new class name, or a reference to where that name was written earlier) and the object.
///
/// A class reference is resolved by reading the class name at the position it names, so a reference into an
/// object this reader skipped by its byte count still resolves.
pub(crate) fn pointer(c: &mut Cursor) -> Result<Pointer> {
    let first = c.u32()?;
    if first & BYTE_COUNT_MASK == 0 || first == NEW_CLASS_TAG {
        return Ok(if first == 0 {
            Pointer::Null
        } else if first & CLASS_MASK == 0 {
            Pointer::Reference
        } else {
            return Err(c.error(format!("class tag {first:#x} without a byte count")));
        });
    }
    let count = (first & !BYTE_COUNT_MASK) as usize;
    let end = c
        .pos()
        .checked_add(count)
        .filter(|&end| end <= c.pos() + c.remaining())
        .ok_or_else(|| c.error(format!("object byte count {count} runs past the buffer")))?;
    let tag = c.u32()?;
    let class = if tag == NEW_CLASS_TAG {
        c.cstring()?
    } else if tag & CLASS_MASK != 0 {
        class_at(c, (tag & !CLASS_MASK) as u64)?
    } else {
        return Err(c.error(format!("object tag {tag:#x} after a byte count")));
    };
    if c.pos() > end {
        return Err(c.error(format!(
            "class name of {class} runs past its object's byte count"
        )));
    }
    Ok(Pointer::Object { class, end })
}

/// The longest class name a class reference is resolved to. Resolving one reads from an earlier position again, so
/// without a bound a buffer of many references to one long unterminated name would take quadratic time.
const LONGEST_CLASS_NAME: usize = 4096;

/// The class name a class reference `tag` points to: the new-class tag written at buffer position `tag - 2`
/// and the name after it.
fn class_at(c: &Cursor, tag: u64) -> Result<String> {
    let origin = c.displacement() - c.pos() as u64;
    let at = tag
        .checked_sub(MAP_OFFSET + origin)
        .and_then(|at| usize::try_from(at).ok())
        .filter(|&at| at < c.pos());
    let Some(at) = at else {
        return Err(c.error(format!("class reference {tag} outside the bytes before it")));
    };
    let mut d = c.clone();
    d.seek(at)?;
    if d.u32()? != NEW_CLASS_TAG {
        return Err(c.error(format!(
            "class reference {tag} does not point to a class name"
        )));
    }
    let window = d.bytes(d.remaining().min(LONGEST_CLASS_NAME + 1))?;
    match window.iter().position(|&b| b == 0) {
        Some(n) => Ok(String::from_utf8_lossy(&window[..n]).into_owned()),
        None => Err(c.error(format!(
            "class reference {tag}: no class name of at most {LONGEST_CLASS_NAME} bytes"
        ))),
    }
}

/// A `TList` or `THashList` of `TObjString`s, streamed by `TList::Streamer` (version 4 or 5): its `TObject`, name
/// and size, then each object pointer followed by its option string (a length byte and the characters; in version 5
/// a length above 254 is the byte 255 and a 4-byte length). Returns each string with the `fUniqueID` of its
/// `TObjString`; other objects in the list are skipped.
pub(crate) fn object_strings(c: &mut Cursor) -> Result<Vec<(u32, String)>> {
    let (version, end) = counted_version(c, "TList")?;
    if !(4..=5).contains(&version) {
        return Err(Error::Unsupported(format!("TList version {version}")));
    }
    tobject(c)?;
    let _name = c.string()?;
    let n = c.i32()?;
    let mut out = Vec::new();
    for _ in 0..n.max(0) {
        if let Pointer::Object { class, end } = pointer(c)? {
            if class == "TObjString" {
                let (version, string_end) = counted_version(c, "TObjString")?;
                if version != 1 {
                    return Err(Error::Unsupported(format!("TObjString version {version}")));
                }
                let (unique_id, _) = tobject(c)?;
                let string = c.string()?;
                finish(c, string_end, "TObjString")?;
                out.push((unique_id, string));
            }
            finish(c, end, &class)?;
        }
        let mut option = c.u8()? as usize;
        if option == 255 && version == 5 {
            option = c.u32()? as usize;
        }
        c.skip(option)?;
    }
    finish(c, end, "TList")?;
    Ok(out)
}

/// Skip an object pointer by its byte count.
pub(crate) fn skip_pointer(c: &mut Cursor) -> Result<()> {
    if let Pointer::Object { end, .. } = pointer(c)? {
        c.seek(end)?;
    }
    Ok(())
}

/// A `Double_t*` counted by an earlier member (`[fN]`), as `TStreamerInfo` writes it: a byte that is 1 when the
/// array is there, then `n` doubles. Returns `None` when the byte is 0.
pub(crate) fn counted_f64(c: &mut Cursor, n: usize, what: &str) -> Result<Option<Vec<f64>>> {
    if c.u8()? == 0 {
        return Ok(None);
    }
    numbers(c, Kind::F64, n, what).map(Some)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn record(version: u16, body: &[u8]) -> Vec<u8> {
        let mut out = ((body.len() as u32 + 2) | BYTE_COUNT_MASK)
            .to_be_bytes()
            .to_vec();
        out.extend(version.to_be_bytes());
        out.extend(body);
        out
    }

    /// A `TList` of one `TObjString` (`fUniqueID` 3, "lbl") whose option is `option`, as `TList::Streamer` of
    /// `version` writes it.
    fn list(version: u16, option: &[u8]) -> Vec<u8> {
        let tobject = |unique_id: u32| {
            [
                &1u16.to_be_bytes()[..],
                &unique_id.to_be_bytes(),
                &0u32.to_be_bytes(),
            ]
            .concat()
        };
        let string = record(1, &[tobject(3), vec![3], b"lbl".to_vec()].concat());
        let mut object = NEW_CLASS_TAG.to_be_bytes().to_vec();
        object.extend(b"TObjString\0");
        object.extend(string);
        let mut body = tobject(0);
        body.push(0); // fName
        body.extend(1i32.to_be_bytes());
        body.extend(((object.len() as u32) | BYTE_COUNT_MASK).to_be_bytes());
        body.extend(object);
        if option.len() > 254 && version == 5 {
            body.push(255);
            body.extend((option.len() as u32).to_be_bytes());
        } else {
            body.push(option.len() as u8);
        }
        body.extend(option);
        record(version, &body)
    }

    #[test]
    fn list_options_short_and_long() {
        for (version, option) in [
            (5, vec![b'x'; 300]),
            (5, b"opt".to_vec()),
            (5, vec![]),
            (4, b"opt".to_vec()),
            (5, vec![b'y'; 254]),
        ] {
            let bytes = list(version, &option);
            let mut c = Cursor::new(&bytes, 0);
            assert_eq!(
                object_strings(&mut c).unwrap(),
                [(3, "lbl".to_string())],
                "version {version}, option of {}",
                option.len()
            );
            assert!(c.at_end());
        }
        let bytes = list(3, b"");
        assert!(matches!(
            object_strings(&mut Cursor::new(&bytes, 0)),
            Err(Error::Unsupported(_))
        ));
    }
}
