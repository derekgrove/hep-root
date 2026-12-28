//! Reading unsplit `TTree` object branches and `std::vector<Object>` branches via the
//! `TStreamerInfo`-driven object engine (`crate::members`), as pure data records.
//!
//! ROOT writes an unsplit `TBranchElement` (`fBranches` empty, `fStreamerType == -1`) in three ways:
//! - `fType == -1` (custom `Streamer` / non-splittable class such as `TLorentzVector`, `TVector3`):
//!   each entry holds the class's full `Streamer` record, including its outer byte count and version header.
//! - `fType == 0` with an STL container class (`vector<TLorentzVector>`, `vector<MyStruct>`, ...):
//!   each entry holds the STL container's byte count, version header (with optional `STREAMED_MEMBER_WISE`
//!   bit), count, and elements; decoded into a [`StreamedObject`] whose root [`crate::Object`] has
//!   `class = normalise(&branch.class_name)` and member `"items"` holding the decoded elements.
//! - `fType == 0` with a non-STL class (`ROOT::Math::LorentzVector<...>`, custom structs):
//!   each entry holds the class's base classes and members directly without an outer version header,
//!   described by `(branch.class_version, branch.checksum)`.

use crate::bulk::for_each_entry_in_range;
use crate::error::{Error, Result};
use crate::file::RootFile;
use crate::members::{
    is_object_vector_class, is_stl_container_class, normalise, parse_object_exact,
    parse_stl_container, parse_unsplit_members, StreamedObject, StreamerTable,
};
use crate::source::ByteSource;
use crate::tree::Branch;

fn is_unsplit_branch_element(branch: &Branch) -> bool {
    branch.kind == "TBranchElement"
        && branch.branches.is_empty()
        && matches!(branch.element_type, 0 | -1)
        && branch.streamer_type == -1
}

fn is_scalar_string_class(class: &str) -> bool {
    matches!(normalise(class).as_str(), "string" | "TString")
}

/// Whether `branch` is an unsplit single-object `TBranchElement` (such as `TLorentzVector`,
/// `TVector3`, `ROOT::Math::LorentzVector<...>`, or a custom struct — excluding scalar strings
/// and STL containers).
pub fn is_object_branch(branch: &Branch) -> bool {
    if !is_unsplit_branch_element(branch) {
        return false;
    }
    let class = branch.class_name.trim();
    !class.is_empty() && !is_scalar_string_class(class) && !is_stl_container_class(class)
}

/// Whether `branch` is an unsplit `std::vector<Object>` `TBranchElement` whose element type is a
/// class, object pointer, or nested container (rather than a basic numeric type or string).
pub fn is_object_vector_branch(branch: &Branch) -> bool {
    is_unsplit_branch_element(branch) && is_object_vector_class(&branch.class_name)
}

#[derive(Clone, Copy)]
enum BranchMode {
    /// `fType == -1`: full class record with outer version header.
    Streamed,
    /// `fType == 0`, non-STL class: class members directly without outer version header.
    UnsplitMembers,
    /// `fType == 0`, STL container (`std::vector<Object>`, ...).
    StlContainer,
}

fn branch_mode(branch: &Branch) -> Result<BranchMode> {
    if !is_unsplit_branch_element(branch) {
        return Err(Error::Unsupported(format!(
            "branch {}: not an unsplit TBranchElement (kind={}, type={}, streamer_type={}, sub-branches={})",
            branch.name,
            branch.kind,
            branch.element_type,
            branch.streamer_type,
            branch.branches.len()
        )));
    }
    let class = branch.class_name.trim();
    if class.is_empty() {
        return Err(Error::Unsupported(format!(
            "branch {}: empty class name",
            branch.name
        )));
    }
    if is_scalar_string_class(class) {
        return Err(Error::Unsupported(format!(
            "branch {}: {class} is a scalar string (use RootFile::read_string)",
            branch.name
        )));
    }
    if is_stl_container_class(class) {
        return Ok(BranchMode::StlContainer);
    }
    if branch.element_type == -1 {
        Ok(BranchMode::Streamed)
    } else {
        Ok(BranchMode::UnsplitMembers)
    }
}

fn decode_entry(
    table: &StreamerTable,
    branch: &Branch,
    mode: BranchMode,
    bytes: &[u8],
    origin: u64,
) -> Result<StreamedObject> {
    let res = match mode {
        BranchMode::Streamed => parse_object_exact(table, &branch.class_name, bytes, origin),
        BranchMode::UnsplitMembers => parse_unsplit_members(
            table,
            &branch.class_name,
            branch.class_version,
            branch.checksum,
            bytes,
            origin,
        ),
        BranchMode::StlContainer => parse_stl_container(table, &branch.class_name, bytes, origin),
    };
    res.map_err(|e| {
        e.within(format_args!(
            "branch {} ({})",
            branch.name, branch.class_name
        ))
    })
}

impl<S: ByteSource> RootFile<S> {
    /// Read one entry of an unsplit object branch or `std::vector<Object>` branch using the file's
    /// cached [`StreamerTable`].
    ///
    /// For a `std::vector<Object>` branch, the returned [`StreamedObject`]'s root [`crate::Object`]
    /// has `class` equal to the normalised container name (e.g. `"vector<TLorentzVector>"`) and
    /// member `"items"` containing [`crate::Value::Array`] of the decoded elements.
    pub fn read_object_entry(&self, branch: &Branch, entry: i64) -> Result<StreamedObject> {
        let mode = branch_mode(branch)?;
        let table = self.streamer_table()?;
        let index = branch.basket_for(entry)?;
        let basket = self.read_basket_cached(branch, index)?;
        let (start, end) = basket.entry_bounds(branch, entry)?;
        let origin = (basket.key.key_len as u64).saturating_add(start as u64);
        decode_entry(&table, branch, mode, &basket.data[start..end], origin)
    }

    /// Read entries `first..last` of an unsplit object branch or `std::vector<Object>` branch in
    /// one coalesced pass over its baskets, using the file's cached [`StreamerTable`].
    pub fn read_object_range(
        &self,
        branch: &Branch,
        first: i64,
        last: i64,
    ) -> Result<Vec<StreamedObject>> {
        let table = self.streamer_table()?;
        self.read_object_range_with_table(&table, branch, first, last)
    }

    /// Read entries `first..last` of an unsplit object branch or `std::vector<Object>` branch in
    /// one coalesced pass over its baskets, reusing a pre-built [`StreamerTable`].
    pub fn read_object_range_with_table(
        &self,
        table: &StreamerTable,
        branch: &Branch,
        first: i64,
        last: i64,
    ) -> Result<Vec<StreamedObject>> {
        let mode = branch_mode(branch)?;
        let mut out = Vec::new();
        for_each_entry_in_range(self, branch, first, last, |bytes, origin| {
            out.push(decode_entry(table, branch, mode, bytes, origin)?);
            Ok(())
        })?;
        Ok(out)
    }
}
