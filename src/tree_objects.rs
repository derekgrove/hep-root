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

use crate::error::{Error, Result};
use crate::file::RootFile;
use crate::members::{
    is_object_vector_class, is_stl_container_class, normalise, parse_object_exact,
    parse_stl_container, parse_unsplit_members, StreamedObject, StreamerTable,
};
use crate::source::ByteSource;
use crate::tree::{Basket, Branch};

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
    res.map_err(|e| match e {
        Error::Format { offset, message } => Error::format(
            offset,
            format!("branch {} ({}): {message}", branch.name, branch.class_name),
        ),
        Error::Unsupported(message) => Error::Unsupported(format!(
            "branch {} ({}): {message}",
            branch.name, branch.class_name
        )),
        other => other,
    })
}

/// Entry byte ranges `(start, end)` within `basket.data`, validated against `fLast` and `basket.data.len()`.
fn basket_entry_bounds(branch: &Branch, basket: &Basket) -> Result<Vec<(usize, usize)>> {
    let at = basket.key.seek_key;
    let entries = usize::try_from(basket.nev_buf)
        .map_err(|_| Error::format(at, format!("negative basket fNevBuf {}", basket.nev_buf)))?;
    let key_len = basket.key.key_len as usize;
    let border = usize::try_from(basket.last)
        .ok()
        .and_then(|last| last.checked_sub(key_len))
        .ok_or_else(|| Error::format(at, "basket fLast precedes its key"))?;
    if border > basket.data.len() {
        return Err(Error::format(
            at,
            format!(
                "basket fLast {} beyond {} data bytes",
                basket.last,
                basket.data.len()
            ),
        ));
    }
    if branch.entry_offset_len <= 0 {
        let size = border / entries.max(1);
        if size * entries.max(1) != border {
            return Err(Error::format(
                at,
                format!(
                    "fixed-size basket of {border} bytes is not divisible by {entries} entries"
                ),
            ));
        }
        return Ok((0..entries).map(|i| (i * size, (i + 1) * size)).collect());
    }
    let table_end = entries
        .checked_mul(4)
        .and_then(|n| n.checked_add(4))
        .and_then(|n| border.checked_add(n))
        .ok_or_else(|| Error::format(at, "basket entry offset table size overflows"))?;
    let table = basket
        .data
        .get(border..table_end)
        .ok_or_else(|| Error::format(at, "basket entry offset table is cut short"))?;
    let n = i32::from_be_bytes(table[..4].try_into().unwrap());
    if n < 0 || (n as usize) < entries {
        return Err(Error::format(
            at,
            format!("entry offset table has {n} entries, basket holds {entries}"),
        ));
    }
    let offset = |i: usize| {
        i32::from_be_bytes(table[4 + i * 4..8 + i * 4].try_into().unwrap()) as i64 - key_len as i64
    };
    (0..entries)
        .map(|i| {
            let (start, end) = (
                offset(i),
                if i + 1 < entries {
                    offset(i + 1)
                } else {
                    border as i64
                },
            );
            if start < 0 || start > end || end > border as i64 {
                return Err(Error::format(
                    at,
                    format!("entry offsets {start}..{end} outside basket data {border}"),
                ));
            }
            Ok((start as usize, end as usize))
        })
        .collect()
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
        let slice = basket.data.get(start..end).ok_or_else(|| {
            Error::format(
                basket.key.seek_key,
                format!(
                    "branch {}: entry slice {start}..{end} outside {} bytes",
                    branch.name,
                    basket.data.len()
                ),
            )
        })?;
        decode_entry(&table, branch, mode, slice, origin)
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
        if first < 0 || first > last || last > branch.entries {
            let entry = if first < 0 || first > last {
                first
            } else {
                last
            };
            return Err(Error::EntryOutOfRange {
                entry,
                entries: branch.entries,
            });
        }
        if first == last {
            return Ok(Vec::new());
        }
        let baskets = branch.write_basket.max(0) as usize;
        if branch.basket_entry.len() < baskets + 1 {
            return Err(Error::format(
                0,
                format!(
                    "branch {}: its basket table is shorter than its baskets",
                    branch.name
                ),
            ));
        }
        let kept = branch
            .embedded_baskets
            .iter()
            .filter(|b| b.nev_buf > 0)
            .map(|b| {
                (
                    b.index,
                    b.first_entry,
                    b.first_entry.saturating_add(i64::from(b.nev_buf)),
                )
            });
        let wanted: Vec<(&Branch, usize)> = (0..baskets)
            .map(|i| (i, branch.basket_entry[i], branch.basket_entry[i + 1]))
            .chain(kept)
            .filter(|&(_, start, end)| start < last && end > first)
            .map(|(i, _, _)| (branch, i))
            .collect();

        let expected = usize::try_from(last - first).map_err(|_| {
            Error::Unsupported(format!(
                "branch {}: invalid range {first}..{last}",
                branch.name
            ))
        })?;
        let mut out = Vec::with_capacity(expected.min(1024));
        for basket in self.read_baskets(&wanted)? {
            let at = basket.key.seek_key;
            let start = basket.first_entry;
            let entries = i64::from(basket.nev_buf);
            if entries < 0 {
                return Err(Error::format(
                    at,
                    format!(
                        "branch {}: basket has negative fNevBuf {entries}",
                        branch.name
                    ),
                ));
            }
            let basket_end = start.checked_add(entries).ok_or_else(|| {
                Error::format(
                    at,
                    format!(
                        "branch {}: basket entry range starting at {start} overflows",
                        branch.name
                    ),
                )
            })?;
            let lo = first.max(start);
            let hi = last.min(basket_end);
            if lo > hi {
                return Err(Error::format(
                    at,
                    format!("branch {}: basket entry range {start}..{basket_end} does not overlap requested {first}..{last}", branch.name),
                ));
            }
            let from = usize::try_from(lo - start)
                .map_err(|_| Error::format(at, "basket local start index overflow"))?;
            let to = usize::try_from(hi - start)
                .map_err(|_| Error::format(at, "basket local end index overflow"))?;
            let bounds = basket_entry_bounds(branch, &basket)?;
            let selected = bounds.get(from..to).ok_or_else(|| {
                Error::format(
                    at,
                    format!(
                        "branch {}: basket entry range {from}..{to} outside {} entries",
                        branch.name,
                        bounds.len()
                    ),
                )
            })?;
            let key_len = basket.key.key_len as u64;
            for &(s, e) in selected {
                let slice = basket.data.get(s..e).ok_or_else(|| {
                    Error::format(
                        at,
                        format!(
                            "branch {}: entry slice {s}..{e} outside {} bytes",
                            branch.name,
                            basket.data.len()
                        ),
                    )
                })?;
                let origin = key_len.saturating_add(s as u64);
                out.push(decode_entry(table, branch, mode, slice, origin)?);
            }
        }
        if out.len() as i64 != last - first {
            if let Some(why) = &branch.kept_unread {
                return Err(Error::Unsupported(format!(
                    "branch {}: entries {first} to {last}: {why}",
                    branch.name
                )));
            }
            return Err(Error::format(
                0,
                format!(
                    "branch {}: its baskets do not hold entries {first} to {last}",
                    branch.name
                ),
            ));
        }
        Ok(out)
    }
}
