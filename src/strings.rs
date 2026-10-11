//! Scalar ROOT string leaves for metadata, independent of experiment classes.
//!
//! `TBufferFile::ReadStdString` and `ReadTString` use the same length prefix:
//! one byte below 255 bytes, otherwise 255 and a big-endian 32-bit byte count.
//! See <https://root.cern.ch/doc/master/TBufferFile_8cxx_source.html>.
//! Object containers and vectors of strings are deliberately not interpreted here.

use crate::{Branch, ByteSource, Error, Result, RootFile};
use crate::cursor::Cursor;

/// Whether this branch is a single `std::string` or `TString`, including a scalar split member.
/// Numeric column inventory remains numeric-only; callers opt into this metadata API explicitly.
pub fn is_string(branch: &Branch) -> bool {
    if branch.kind != "TBranchElement" || !matches!(branch.element_type, -1 | 0) || !branch.branches.is_empty() {
        return false;
    }
    let [leaf] = branch.leaves.as_slice() else { return false };
    if leaf.class != "TLeafElement" || leaf.len != 1 || leaf.count.is_some() {
        return false;
    }
    let class = branch.class_name.trim().strip_prefix("std::").unwrap_or(branch.class_name.trim());
    (branch.streamer_type == -1 && matches!(class, "string" | "TString"))
        || (matches!(leaf.element_type, 65 | 365) && branch.streamer_type == leaf.element_type)
}

/// Decode exactly one UTF-8 scalar string from an entry's bytes. Invalid UTF-8, truncated lengths,
/// and extra bytes are errors: metadata is never silently changed or partially accepted.
pub fn value(branch: &Branch, bytes: &[u8]) -> Result<String> {
    require_string(branch)?;
    let mut cursor = Cursor::new(bytes, 0);
    let short = cursor.u8()?;
    let length = if short == 255 { cursor.u32()? as usize } else { short as usize };
    let text = std::str::from_utf8(cursor.bytes(length)?)
        .map_err(|e| Error::format(cursor.pos() as u64 - length as u64, format!("branch {}: string is not UTF-8: {e}", branch.name)))?;
    if !cursor.at_end() {
        return Err(cursor.error(format!("branch {}: {} bytes after scalar string", branch.name, cursor.remaining())));
    }
    Ok(text.to_owned())
}

fn require_string(branch: &Branch) -> Result<()> {
    if is_string(branch) { Ok(()) }
    else { Err(Error::Unsupported(format!("branch {}: expected a scalar std::string or TString, found {} {}", branch.name, branch.kind, branch.class_name))) }
}

impl<S: ByteSource> RootFile<S> {
    /// One scalar `std::string` or `TString` entry, preserving UTF-8 and embedded NUL bytes.
    /// Numeric leaves, string vectors, array members and object containers remain unsupported.
    pub fn read_string(&self, branch: &Branch, entry: i64) -> Result<String> {
        require_string(branch)?;
        value(branch, &self.read_entry(branch, entry)?)
    }
}
