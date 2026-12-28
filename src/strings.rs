//! ROOT string branches: scalar `std::string`, `TString`, `TLeafC`, and unsplit
//! `std::vector<std::string>` / `std::vector<TString>`.
//!
//! `TBufferFile::ReadStdString`, `ReadTString`, and variable-length `TLeafC` use the same
//! length prefix: one byte below 255 bytes, otherwise 255 and a big-endian 32-bit byte count.
//! For `TLeafC`, ROOT writes 0 bytes for an empty string.
//! See <https://root.cern.ch/doc/master/TBufferFile_8cxx_source.html>.

use crate::cursor::{Cursor, BYTE_COUNT_MASK, STREAMED_MEMBER_WISE};
use crate::streamer_info::StreamerInfo;
use crate::{Branch, ByteSource, Error, Result, RootFile};

/// Whether `branch` is a `TLeafC` C-string branch (not counted by another leaf).
pub(crate) fn is_tleafc(branch: &Branch) -> bool {
    if !branch.branches.is_empty() {
        return false;
    }
    let [leaf] = branch.leaves.as_slice() else {
        return false;
    };
    leaf.class == "TLeafC" && leaf.count.is_none()
}

/// Whether `branch` is a single `std::string` or `TString` `TBranchElement` (top-level or scalar split member).
pub(crate) fn is_scalar_string_object(branch: &Branch) -> bool {
    if branch.kind != "TBranchElement"
        || !matches!(branch.element_type, -1 | 0)
        || !branch.branches.is_empty()
    {
        return false;
    }
    let [leaf] = branch.leaves.as_slice() else {
        return false;
    };
    if leaf.class != "TLeafElement" || leaf.len != 1 || leaf.count.is_some() {
        return false;
    }
    let class = branch
        .class_name
        .trim()
        .strip_prefix("std::")
        .unwrap_or(branch.class_name.trim());
    (branch.streamer_type == -1 && matches!(class, "string" | "TString"))
        || (matches!(leaf.element_type, 65 | 365) && branch.streamer_type == leaf.element_type)
}

/// Whether this branch is a scalar string branch (`std::string`, `TString`, scalar split string member, or `TLeafC`).
///
/// Note: split `std::string` struct members carry `fStreamerType == 300` (shared with every split STL
/// container) and require `StreamerInfo` to distinguish from `std::vector`/`std::map`/`std::set`;
/// use [`is_string_with_infos`] when `StreamerInfo` is available.
pub fn is_string(branch: &Branch) -> bool {
    is_scalar_string_object(branch) || is_tleafc(branch)
}

/// Whether this branch is a scalar string branch, additionally consulting `infos`
/// (`RootFile::streamer_infos`) to identify split `std::string` struct members (`fStreamerType == 300`
/// with `ElementKind::StlString` / `stl_type == 365`).
pub fn is_string_with_infos(branch: &Branch, infos: &[StreamerInfo]) -> bool {
    is_string(branch) || crate::columns::split_stl_is_string(branch, infos)
}

/// Whether this branch is an unsplit `std::vector<std::string>` or `std::vector<TString>`.
pub fn is_string_vector(branch: &Branch) -> bool {
    if branch.kind != "TBranchElement"
        || !matches!(branch.element_type, -1 | 0)
        || branch.streamer_type != -1
        || !branch.branches.is_empty()
    {
        return false;
    }
    let [leaf] = branch.leaves.as_slice() else {
        return false;
    };
    if leaf.class != "TLeafElement" || leaf.len != 1 || leaf.count.is_some() {
        return false;
    }
    let Some(element) = crate::columns::vector_element(&branch.class_name) else {
        return false;
    };
    let bare = element.strip_prefix("std::").unwrap_or(element);
    matches!(bare, "string" | "TString")
}

/// Whether this branch is an unsplit or split-struct-member `std::vector<std::string>` or `std::vector<TString>`.
pub fn is_string_vector_with_infos(branch: &Branch, infos: &[StreamerInfo]) -> bool {
    is_string_vector(branch) || crate::columns::split_stl_string_vector(branch, infos).is_some()
}

/// Decode one ROOT length-prefixed UTF-8 string (1 byte `< 255`, or `255` + big-endian `u32`).
fn read_length_prefixed_utf8(cursor: &mut Cursor, branch_name: &str) -> Result<String> {
    let short = cursor.u8()?;
    let length = if short == 255 {
        usize::try_from(cursor.u32()?).map_err(|_| {
            cursor.error(format!(
                "branch {branch_name}: string length overflows usize"
            ))
        })?
    } else {
        short as usize
    };
    let raw = cursor.bytes(length)?;
    let text = std::str::from_utf8(raw).map_err(|e| {
        Error::format(
            cursor.pos() as u64 - length as u64,
            format!("branch {branch_name}: string is not UTF-8: {e}"),
        )
    })?;
    Ok(text.to_owned())
}

/// Decode exactly one UTF-8 scalar string from an entry's bytes (`std::string`, `TString`, or `TLeafC`).
/// Invalid UTF-8, truncated lengths, and extra bytes are errors: strings are never silently changed or partially accepted.
pub fn value(branch: &Branch, bytes: &[u8]) -> Result<String> {
    require_string(branch)?;
    if is_tleafc(branch) {
        if branch.entry_offset_len <= 0 {
            // Fixed-length NUL-terminated TLeafC buffer.
            let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
            let text = std::str::from_utf8(&bytes[..end]).map_err(|e| {
                Error::format(
                    0,
                    format!("branch {}: string is not UTF-8: {e}", branch.name),
                )
            })?;
            return Ok(text.to_owned());
        }
        // ROOT's TLeafC::FillBasket writes 0 bytes for an empty string.
        if bytes.is_empty() {
            return Ok(String::new());
        }
    }
    let mut cursor = Cursor::new(bytes, 0);
    let text = read_length_prefixed_utf8(&mut cursor, &branch.name)?;
    if !cursor.at_end() {
        return Err(cursor.error(format!(
            "branch {}: {} bytes after scalar string",
            branch.name,
            cursor.remaining()
        )));
    }
    Ok(text)
}

/// Decode one split `std::string` member entry (`TStreamerSTLstring`, `fStreamerType == 300`):
/// 6-byte STL header (`u32` byte count with `BYTE_COUNT_MASK`, `u16` version), followed by one
/// length-prefixed UTF-8 string filling the entry exactly.
pub fn split_stl_string_value(branch: &Branch, bytes: &[u8]) -> Result<String> {
    let mut cursor = Cursor::new(bytes, 0);
    let count = cursor.u32()?;
    if count & BYTE_COUNT_MASK == 0 {
        return Err(cursor.error(format!(
            "branch {}: split std::string entry without a byte count",
            branch.name
        )));
    }
    let byte_count = (count & !BYTE_COUNT_MASK) as usize;
    if 4usize.checked_add(byte_count) != Some(bytes.len()) {
        return Err(cursor.error(format!(
            "branch {}: split std::string entry of {} bytes disagrees with byte count {byte_count}",
            branch.name,
            bytes.len()
        )));
    }
    let version = cursor.u16()?;
    if version & STREAMED_MEMBER_WISE != 0 {
        return Err(Error::Unsupported(format!(
            "branch {}: member-wise split std::string (version {version:#x}) is not supported",
            branch.name
        )));
    }
    let text = read_length_prefixed_utf8(&mut cursor, &branch.name)?;
    if !cursor.at_end() {
        return Err(cursor.error(format!(
            "branch {}: {} trailing bytes after split std::string",
            branch.name,
            cursor.remaining()
        )));
    }
    Ok(text)
}

/// Decode one entry of an unsplit `std::vector<std::string>` or `std::vector<TString>` branch:
/// 10-byte STL header (`u32` byte count with `BYTE_COUNT_MASK`, `u16` version, `i32` count),
/// followed by `count` length-prefixed UTF-8 strings filling the entry exactly.
pub fn vector_values(branch: &Branch, bytes: &[u8]) -> Result<Vec<String>> {
    require_string_vector(branch)?;
    decode_string_vector(branch, bytes)
}

fn decode_string_vector(branch: &Branch, bytes: &[u8]) -> Result<Vec<String>> {
    let mut cursor = Cursor::new(bytes, 0);
    let count = cursor.u32()?;
    if count & BYTE_COUNT_MASK == 0 {
        return Err(cursor.error(format!(
            "branch {}: string vector entry without a byte count",
            branch.name
        )));
    }
    let byte_count = (count & !BYTE_COUNT_MASK) as usize;
    if 4usize.checked_add(byte_count) != Some(bytes.len()) {
        return Err(cursor.error(format!(
            "branch {}: string vector entry of {} bytes disagrees with byte count {byte_count}",
            branch.name,
            bytes.len()
        )));
    }
    let version = cursor.u16()?;
    if version & STREAMED_MEMBER_WISE != 0 {
        return Err(Error::Unsupported(format!(
            "branch {}: member-wise string vector (version {version:#x}) is not supported",
            branch.name
        )));
    }
    let n = cursor.i32()?;
    let n = usize::try_from(n).map_err(|_| {
        cursor.error(format!(
            "branch {}: negative string vector count {n}",
            branch.name
        ))
    })?;
    // Each string takes at least 1 length byte; check before allocating.
    if n > cursor.remaining() {
        return Err(cursor.error(format!(
            "branch {}: string vector claims {n} strings in {} remaining bytes",
            branch.name,
            cursor.remaining()
        )));
    }
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        out.push(read_length_prefixed_utf8(&mut cursor, &branch.name)?);
    }
    if !cursor.at_end() {
        return Err(cursor.error(format!(
            "branch {}: {} trailing bytes after string vector",
            branch.name,
            cursor.remaining()
        )));
    }
    Ok(out)
}

fn require_string(branch: &Branch) -> Result<()> {
    if is_string(branch) {
        Ok(())
    } else {
        Err(Error::Unsupported(format!(
            "branch {}: expected a scalar std::string, TString, or TLeafC, found {} {}",
            branch.name, branch.kind, branch.class_name
        )))
    }
}

fn require_string_vector(branch: &Branch) -> Result<()> {
    if is_string_vector(branch) {
        Ok(())
    } else {
        Err(Error::Unsupported(format!(
            "branch {}: expected std::vector<std::string> or std::vector<TString>, found {} {}",
            branch.name, branch.kind, branch.class_name
        )))
    }
}

impl<S: ByteSource> RootFile<S> {
    /// Resolve whether `branch` is a plain scalar string (`Ok(false)`) or a split `TStreamerSTLstring`
    /// member (`Ok(true)`, carrying a 6-byte version header before the string).
    fn resolve_scalar_string_kind(&self, branch: &Branch) -> Result<bool> {
        if is_string(branch) {
            return Ok(false);
        }
        if crate::columns::is_split_stl_candidate(branch) {
            let infos = self.streamer_infos()?;
            if crate::columns::split_stl_is_string(branch, &infos) {
                return Ok(true);
            }
        }
        require_string(branch)?;
        Ok(false)
    }

    fn require_string_vector_in_file(&self, branch: &Branch) -> Result<()> {
        if is_string_vector(branch) {
            return Ok(());
        }
        if crate::columns::is_split_stl_candidate(branch) {
            let infos = self.streamer_infos()?;
            if crate::columns::split_stl_string_vector(branch, &infos).is_some() {
                return Ok(());
            }
        }
        require_string_vector(branch)
    }

    /// One scalar `std::string` (top-level or split struct member), `TString`, or `TLeafC` entry,
    /// preserving UTF-8 and (for `std::string`/`TString`) embedded NUL bytes.
    /// Numeric leaves, string vectors, array members, and non-string STL containers are refused.
    pub fn read_string(&self, branch: &Branch, entry: i64) -> Result<String> {
        let split_stl = self.resolve_scalar_string_kind(branch)?;
        let bytes = self.read_entry(branch, entry)?;
        if split_stl {
            split_stl_string_value(branch, &bytes)
        } else {
            value(branch, &bytes)
        }
    }

    /// Entries `first..last` of a scalar string branch (`std::string`, split `std::string` member,
    /// `TString`, or `TLeafC`), reading baskets in one coalesced pass.
    pub fn read_strings(&self, branch: &Branch, first: i64, last: i64) -> Result<Vec<String>> {
        let split_stl = self.resolve_scalar_string_kind(branch)?;
        let mut out = Vec::new();
        crate::bulk::for_each_entry_in_range(self, branch, first, last, |bytes| {
            out.push(if split_stl {
                split_stl_string_value(branch, bytes)?
            } else {
                value(branch, bytes)?
            });
            Ok(())
        })?;
        Ok(out)
    }

    /// One entry of an unsplit or split-struct-member `std::vector<std::string>` or `std::vector<TString>` branch.
    pub fn read_string_vector(&self, branch: &Branch, entry: i64) -> Result<Vec<String>> {
        self.require_string_vector_in_file(branch)?;
        decode_string_vector(branch, &self.read_entry(branch, entry)?)
    }

    /// Entries `first..last` of an unsplit or split-struct-member `std::vector<std::string>` or
    /// `std::vector<TString>` branch, reading baskets in one coalesced pass.
    pub fn read_string_vectors(
        &self,
        branch: &Branch,
        first: i64,
        last: i64,
    ) -> Result<Vec<Vec<String>>> {
        self.require_string_vector_in_file(branch)?;
        let mut out = Vec::new();
        crate::bulk::for_each_entry_in_range(self, branch, first, last, |bytes| {
            out.push(decode_string_vector(branch, bytes)?);
            Ok(())
        })?;
        Ok(out)
    }
}
