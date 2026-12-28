//! ROOT string branches: scalar `std::string`, `TString`, `TLeafC`, and unsplit
//! `std::vector<std::string>` / `std::vector<TString>`.
//!
//! `TBufferFile::ReadStdString`, `ReadTString`, and variable-length `TLeafC` use the same
//! length prefix: one byte below 255 bytes, otherwise 255 and a big-endian 32-bit byte count.
//! For `TLeafC`, ROOT writes 0 bytes for an empty string.
//! See <https://root.cern.ch/doc/master/TBufferFile_8cxx_source.html>.

use crate::columns::{
    end_of_entry, is_split_stl_candidate, is_string_type_name, sole_element, split_stl_is_string,
    split_stl_string_vector, stl_entry, vector_element,
};
use crate::cursor::Cursor;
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
    let Some(leaf) = sole_element(branch) else {
        return false;
    };
    matches!(branch.element_type, -1 | 0)
        && ((branch.streamer_type == -1 && is_string_type_name(&branch.class_name))
            || (matches!(leaf.element_type, 65 | 365) && branch.streamer_type == leaf.element_type))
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
    is_string(branch) || split_stl_is_string(branch, infos)
}

/// Whether this branch is an unsplit `std::vector<std::string>` or `std::vector<TString>`.
pub fn is_string_vector(branch: &Branch) -> bool {
    matches!(branch.element_type, -1 | 0)
        && branch.streamer_type == -1
        && sole_element(branch).is_some()
        && vector_element(&branch.class_name).is_some_and(is_string_type_name)
}

/// Whether this branch is an unsplit or split-struct-member `std::vector<std::string>` or `std::vector<TString>`.
pub fn is_string_vector_with_infos(branch: &Branch, infos: &[StreamerInfo]) -> bool {
    is_string_vector(branch) || split_stl_string_vector(branch, infos).is_some()
}

/// Decode `bytes` (located at file offset `at`) as UTF-8 text.
fn utf8(bytes: &[u8], at: u64) -> Result<String> {
    std::str::from_utf8(bytes)
        .map(str::to_owned)
        .map_err(|e| Error::format(at, format!("string is not UTF-8: {e}")))
}

/// Decode one ROOT length-prefixed UTF-8 string (1 byte `< 255`, or `255` + big-endian `u32`).
fn read_length_prefixed_utf8(cursor: &mut Cursor) -> Result<String> {
    let length = match cursor.u8()? {
        255 => cursor.u32()? as usize,
        short => short as usize,
    };
    let at = cursor.pos() as u64;
    utf8(cursor.bytes(length)?, at)
}

/// Decode one entry of `branch`, tagging any error with the branch name.
fn decoded<T>(branch: &Branch, decode: impl FnOnce() -> Result<T>) -> Result<T> {
    decode().map_err(|e| e.within(format_args!("branch {}", branch.name)))
}

/// Decode exactly one UTF-8 scalar string from an entry's bytes (`std::string`, `TString`, or `TLeafC`).
/// Invalid UTF-8, truncated lengths, and extra bytes are errors: strings are never silently changed or partially accepted.
pub fn value(branch: &Branch, bytes: &[u8]) -> Result<String> {
    require_string(branch)?;
    decoded(branch, || {
        if is_tleafc(branch) {
            if branch.entry_offset_len <= 0 {
                // Fixed-length NUL-terminated TLeafC buffer.
                let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
                return utf8(&bytes[..end], 0);
            }
            // ROOT's TLeafC::FillBasket writes 0 bytes for an empty string.
            if bytes.is_empty() {
                return Ok(String::new());
            }
        }
        let mut cursor = Cursor::new(bytes, 0);
        let text = read_length_prefixed_utf8(&mut cursor)?;
        end_of_entry(&cursor, "scalar string")?;
        Ok(text)
    })
}

/// Decode one split `std::string` member entry (`TStreamerSTLstring`, `fStreamerType == 300`):
/// 6-byte STL header (`u32` byte count with `BYTE_COUNT_MASK`, `u16` version), followed by one
/// length-prefixed UTF-8 string filling the entry exactly.
pub fn split_stl_string_value(branch: &Branch, bytes: &[u8]) -> Result<String> {
    decoded(branch, || {
        let mut cursor = stl_entry(bytes, "split std::string")?;
        let text = read_length_prefixed_utf8(&mut cursor)?;
        end_of_entry(&cursor, "split std::string")?;
        Ok(text)
    })
}

/// Decode one entry of an unsplit `std::vector<std::string>` or `std::vector<TString>` branch:
/// 10-byte STL header (`u32` byte count with `BYTE_COUNT_MASK`, `u16` version, `i32` count),
/// followed by `count` length-prefixed UTF-8 strings filling the entry exactly.
pub fn vector_values(branch: &Branch, bytes: &[u8]) -> Result<Vec<String>> {
    require_string_vector(branch)?;
    decode_string_vector(branch, bytes)
}

fn decode_string_vector(branch: &Branch, bytes: &[u8]) -> Result<Vec<String>> {
    decoded(branch, || {
        let mut cursor = stl_entry(bytes, "string vector")?;
        let n = cursor.i32()?;
        // Each string takes at least 1 length byte; check before allocating.
        let n = usize::try_from(n)
            .ok()
            .filter(|&n| n <= cursor.remaining())
            .ok_or_else(|| {
                cursor.error(format!(
                    "string vector claims {n} strings in {} remaining bytes",
                    cursor.remaining()
                ))
            })?;
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            out.push(read_length_prefixed_utf8(&mut cursor)?);
        }
        end_of_entry(&cursor, "string vector")?;
        Ok(out)
    })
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
        if is_split_stl_candidate(branch) {
            let infos = self.streamer_infos()?;
            if split_stl_is_string(branch, &infos) {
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
        if is_split_stl_candidate(branch) {
            let infos = self.streamer_infos()?;
            if split_stl_string_vector(branch, &infos).is_some() {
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
        crate::bulk::for_each_entry_in_range(self, branch, first, last, |bytes, _| {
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
        crate::bulk::for_each_entry_in_range(self, branch, first, last, |bytes, _| {
            out.push(decode_string_vector(branch, bytes)?);
            Ok(())
        })?;
        Ok(out)
    }
}
