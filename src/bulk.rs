//! A branch's values over a run of entries in one pass: the baskets read with coalesced requests,
//! the values turned little-endian, and for a branch whose entries hold several values each entry's
//! count.
//!
//! The bulk form of `columns::values`, `columns::vector_values`, and `columns::nested_vector_values`:
//! uproot's `branch.array(entry_start=, entry_stop=)` for `AsDtype`, `AsJagged(AsDtype)` (with
//! `header_bytes=10` for an unsplit `std::vector`), nested numeric `std::vector<...<T>...>`, and
//! compressed floating-point leaves (`Float16_t` and `Double32_t`).

use std::collections::HashMap;
use std::iter::FusedIterator;
use std::ops::Range;
use std::sync::Arc;

use crate::columns::{
    append_nested_vector_entry, decode, fixed_leaf_layout, layout, nested_vector_info,
    nested_vector_too_deep, resolve_float_pack, split_member, vector_items, Kind, Layout,
    LeafLayout, MAX_VECTOR_DEPTH, VECTOR_HEADER,
};
use crate::error::{Error, Result};
use crate::file::RootFile;
use crate::float_pack::FloatPack;
use crate::source::ByteSource;
use crate::tree::{Basket, Branch, ClusterState, Leaf, Tree};

/// A branch's values over a run of entries.
#[derive(Debug, Clone, PartialEq)]
pub struct Values {
    pub kind: Kind,
    /// The values as little-endian bytes, entry after entry (a `bool` is one byte, 0 or 1).
    pub bytes: Vec<u8>,
    /// For a branch whose entries hold any number of values (a counted or fixed-size array, a
    /// member of a split collection, a `std::vector`): how many each entry holds. `None` when every
    /// entry is one value.
    pub counts: Option<Vec<usize>>,
}

/// A nested numeric `std::vector<...<T>...>` branch's values over one or more entries.
#[derive(Debug, Clone, PartialEq)]
pub struct NestedValues {
    pub kind: Kind,
    /// Flat leaf values as little-endian bytes, entry after entry (a `bool` is one byte, 0 or 1).
    pub bytes: Vec<u8>,
    /// One offset array per nesting level (`offsets.len() == depth`, `depth >= 2`):
    /// `offsets[0]` has `entries + 1` offsets into level 1; each level `k` has
    /// `*offsets[k - 1].last().unwrap() + 1` offsets into level `k + 1` (or into leaf values for
    /// the innermost level `depth - 1`).
    pub offsets: Vec<Vec<usize>>,
}

/// Iterator over per-entry leaf index ranges (`Range<usize>`) for both flat and jagged [`Values`].
#[derive(Debug, Clone)]
pub struct EntryRanges<'a> {
    /// Remaining per-entry element counts, or `None` when every entry holds a single scalar value.
    counts: Option<std::slice::Iter<'a, usize>>,
    next: usize,
    flat_len: usize,
}

impl Iterator for EntryRanges<'_> {
    type Item = Range<usize>;

    fn next(&mut self) -> Option<Self::Item> {
        let count = match &mut self.counts {
            Some(counts) => *counts.next()?,
            None if self.next < self.flat_len => 1,
            None => return None,
        };
        let start = self.next;
        self.next = start.saturating_add(count);
        Some(start..self.next)
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let left = match &self.counts {
            Some(counts) => counts.len(),
            None => self.flat_len - self.next,
        };
        (left, Some(left))
    }
}

impl ExactSizeIterator for EntryRanges<'_> {}

impl FusedIterator for EntryRanges<'_> {}

/// Iterator over per-entry raw little-endian byte slices (`&[u8]`) for both flat and jagged [`Values`].
#[derive(Debug, Clone)]
pub struct JaggedBytes<'a> {
    bytes: &'a [u8],
    width: usize,
    ranges: EntryRanges<'a>,
}

impl<'a> Iterator for JaggedBytes<'a> {
    type Item = &'a [u8];

    fn next(&mut self) -> Option<Self::Item> {
        let range = self.ranges.next()?;
        let start = range.start.saturating_mul(self.width).min(self.bytes.len());
        let end = range.end.saturating_mul(self.width).min(self.bytes.len());
        Some(&self.bytes[start..end])
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        self.ranges.size_hint()
    }
}

impl ExactSizeIterator for JaggedBytes<'_> {}

impl FusedIterator for JaggedBytes<'_> {}

/// Zero-copy per-entry `&[T]` slice iterator over a flat typed slice extracted from [`Values`].
#[derive(Debug, Clone)]
pub struct EntrySlices<'a, T> {
    flat: &'a [T],
    ranges: EntryRanges<'a>,
}

impl<'a, T> Iterator for EntrySlices<'a, T> {
    type Item = &'a [T];

    fn next(&mut self) -> Option<Self::Item> {
        let range = self.ranges.next()?;
        let start = range.start.min(self.flat.len());
        let end = range.end.min(self.flat.len());
        Some(&self.flat[start..end])
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        self.ranges.size_hint()
    }
}

impl<T> ExactSizeIterator for EntrySlices<'_, T> {}

impl<T> FusedIterator for EntrySlices<'_, T> {}

// ---------------------------------------------------------------------------
// Typed extraction helpers shared by Values and NestedValues

fn expect_kind(actual: Kind, expected: Kind, bytes: &[u8]) -> Result<()> {
    if actual != expected {
        return Err(Error::Unsupported(format!(
            "expected {} values, found {}",
            expected.name(),
            actual.name()
        )));
    }
    let width = expected.size();
    if !bytes.len().is_multiple_of(width) {
        return Err(Error::format(
            0,
            format!(
                "{} bytes are not a whole number of {width}-byte {} values",
                bytes.len(),
                expected.name()
            ),
        ));
    }
    Ok(())
}

/// Generate flat typed extraction methods (`to_*_vec`) shared by [`Values`] and [`NestedValues`].
macro_rules! flat_values_as {
    ($($name:ident: $kind:ident, $rust:ty, $read:expr;)*) => {
        impl Values {
            $(pub fn $name(&self) -> Result<Vec<$rust>> {
                expect_kind(self.kind, Kind::$kind, &self.bytes)?;
                Ok(decode(&self.bytes, $read))
            })*
        }

        impl NestedValues {
            $(pub fn $name(&self) -> Result<Vec<$rust>> {
                expect_kind(self.kind, Kind::$kind, &self.bytes)?;
                Ok(decode(&self.bytes, $read))
            })*
        }
    };
}

flat_values_as! {
    to_bool_vec: Bool, bool, |[byte]| byte != 0;
    to_i8_vec: I8, i8, i8::from_le_bytes;
    to_u8_vec: U8, u8, u8::from_le_bytes;
    to_i16_vec: I16, i16, i16::from_le_bytes;
    to_u16_vec: U16, u16, u16::from_le_bytes;
    to_i32_vec: I32, i32, i32::from_le_bytes;
    to_u32_vec: U32, u32, u32::from_le_bytes;
    to_i64_vec: I64, i64, i64::from_le_bytes;
    to_u64_vec: U64, u64, u64::from_le_bytes;
    to_f32_vec: F32, f32, f32::from_le_bytes;
    to_f64_vec: F64, f64, f64::from_le_bytes;
}

/// Widen little-endian numeric values of any [`Kind`] to `f64`.
pub(crate) fn widened(kind: Kind, bytes: &[u8]) -> Vec<f64> {
    match kind {
        Kind::Bool => decode(bytes, |[byte]| f64::from(byte != 0)),
        Kind::I8 => decode(bytes, |b| f64::from(i8::from_le_bytes(b))),
        Kind::U8 => decode(bytes, |b| f64::from(u8::from_le_bytes(b))),
        Kind::I16 => decode(bytes, |b| f64::from(i16::from_le_bytes(b))),
        Kind::U16 => decode(bytes, |b| f64::from(u16::from_le_bytes(b))),
        Kind::I32 => decode(bytes, |b| f64::from(i32::from_le_bytes(b))),
        Kind::U32 => decode(bytes, |b| f64::from(u32::from_le_bytes(b))),
        Kind::I64 => decode(bytes, |b| i64::from_le_bytes(b) as f64),
        Kind::U64 => decode(bytes, |b| u64::from_le_bytes(b) as f64),
        Kind::F32 => decode(bytes, |b| f64::from(f32::from_le_bytes(b))),
        Kind::F64 => decode(bytes, f64::from_le_bytes),
    }
}

impl Values {
    /// Total number of leaf values across all entries.
    pub fn len(&self) -> usize {
        self.bytes.len() / self.kind.size()
    }

    /// Whether there are zero leaf values.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Number of tree entries represented by these values.
    pub fn entries(&self) -> usize {
        self.counts.as_ref().map_or(self.len(), Vec::len)
    }

    /// Widen every leaf value of any numeric [`Kind`] to `f64` (lossy only for 64-bit integers above 2^53).
    pub fn to_f64_lossy(&self) -> Vec<f64> {
        widened(self.kind, &self.bytes)
    }

    /// Prefix-sum offsets `[0, c0, c0 + c1, ...]` when `counts` is `Some`; `None` for flat scalar values.
    pub fn offsets(&self) -> Option<Vec<usize>> {
        let counts = self.counts.as_ref()?;
        let mut offsets = Vec::with_capacity(counts.len() + 1);
        let mut end = 0usize;
        offsets.push(end);
        offsets.extend(counts.iter().map(|&count| {
            end = end.saturating_add(count);
            end
        }));
        Some(offsets)
    }

    /// Element-index [`Range<usize>`] per entry, for both flat and jagged values.
    pub fn entry_ranges(&self) -> EntryRanges<'_> {
        EntryRanges {
            counts: self.counts.as_deref().map(<[usize]>::iter),
            next: 0,
            flat_len: self.len(),
        }
    }

    /// Raw little-endian `&[u8]` slice per entry, for both flat and jagged values.
    pub fn jagged_bytes(&self) -> JaggedBytes<'_> {
        JaggedBytes {
            bytes: &self.bytes,
            width: self.kind.size(),
            ranges: self.entry_ranges(),
        }
    }

    /// Zero-copy `&[T]` slice per entry over an extracted flat slice `flat`.
    pub fn iter_entries<'a, T>(&'a self, flat: &'a [T]) -> EntrySlices<'a, T> {
        EntrySlices {
            flat,
            ranges: self.entry_ranges(),
        }
    }

    /// Decode per-entry vectors of `expected` kind.
    fn jagged<const N: usize, T>(
        &self,
        expected: Kind,
        read: impl Fn([u8; N]) -> T,
    ) -> Result<Vec<Vec<T>>> {
        expect_kind(self.kind, expected, &self.bytes)?;
        if let Some(counts) = &self.counts {
            let total = counts
                .iter()
                .try_fold(0usize, |total, &count| total.checked_add(count))
                .ok_or_else(|| Error::format(0, "jagged Values counts overflow"))?;
            if total != self.len() {
                return Err(Error::format(
                    0,
                    format!(
                        "jagged Values counts sum to {total}, but buffer holds {} values",
                        self.len()
                    ),
                ));
            }
        }
        Ok(self
            .jagged_bytes()
            .map(|entry| decode(entry, &read))
            .collect())
    }

    pub fn jagged_f64(&self) -> Result<Vec<Vec<f64>>> {
        self.jagged(Kind::F64, f64::from_le_bytes)
    }

    pub fn jagged_f32(&self) -> Result<Vec<Vec<f32>>> {
        self.jagged(Kind::F32, f32::from_le_bytes)
    }

    pub fn jagged_i32(&self) -> Result<Vec<Vec<i32>>> {
        self.jagged(Kind::I32, i32::from_le_bytes)
    }

    pub fn jagged_u32(&self) -> Result<Vec<Vec<u32>>> {
        self.jagged(Kind::U32, u32::from_le_bytes)
    }

    pub fn jagged_i64(&self) -> Result<Vec<Vec<i64>>> {
        self.jagged(Kind::I64, i64::from_le_bytes)
    }

    pub fn jagged_u64(&self) -> Result<Vec<Vec<u64>>> {
        self.jagged(Kind::U64, u64::from_le_bytes)
    }

    pub fn jagged_bool(&self) -> Result<Vec<Vec<bool>>> {
        self.jagged(Kind::Bool, |[byte]| byte != 0)
    }
}

impl NestedValues {
    pub(crate) fn empty(kind: Kind, depth: usize) -> Self {
        NestedValues {
            kind,
            bytes: Vec::new(),
            offsets: vec![vec![0]; depth],
        }
    }

    /// Vector nesting depth (`offsets.len()`, always `>= 2`).
    pub fn depth(&self) -> usize {
        self.offsets.len()
    }

    /// Number of tree entries represented by these nested values.
    pub fn entries(&self) -> usize {
        self.offsets
            .first()
            .map_or(0, |o| o.len().saturating_sub(1))
    }

    /// Flat leaf values (`counts: None`).
    pub fn values(&self) -> Values {
        Values {
            kind: self.kind,
            bytes: self.bytes.clone(),
            counts: None,
        }
    }

    /// Widen every flat leaf value of any numeric [`Kind`] to `f64`.
    pub fn to_f64_lossy(&self) -> Vec<f64> {
        widened(self.kind, &self.bytes)
    }

    /// Element counts at nesting `level` (`0..self.depth()`), or `None` if `level >= self.depth()`.
    pub fn level_counts(&self, level: usize) -> Option<Vec<usize>> {
        self.offsets
            .get(level)
            .map(|o| o.windows(2).map(|w| w[1].saturating_sub(w[0])).collect())
    }

    /// Child index ranges at nesting `level` (`0..self.depth()`), or `None` if `level >= self.depth()`.
    pub fn level_ranges(&self, level: usize) -> Option<Vec<Range<usize>>> {
        self.offsets
            .get(level)
            .map(|o| o.windows(2).map(|w| w[0]..w[1]).collect())
    }
}

// ---------------------------------------------------------------------------
// Basket slicing and bulk reading

/// Whether every entry of the branch is a single scalar value, matching `columns::Shape::Scalar`.
fn scalar(branch: &Branch) -> bool {
    !split_member(branch)
        && layout(branch) != Layout::Vector
        && branch
            .leaves
            .iter()
            .all(|leaf| leaf.len <= 1 && leaf.count.is_none())
}

/// Byte-swap big-endian values in place to little-endian, specialized for 2/4/8-byte widths so
/// LLVM auto-vectorizes the swap.
#[inline]
pub(crate) fn swap_endian_in_place(bytes: &mut [u8], width: usize) {
    match width {
        0 | 1 => {}
        2 => {
            for c in bytes.chunks_exact_mut(2) {
                let v = u16::from_be_bytes([c[0], c[1]]);
                c.copy_from_slice(&v.to_le_bytes());
            }
        }
        4 => {
            for c in bytes.chunks_exact_mut(4) {
                let v = u32::from_be_bytes([c[0], c[1], c[2], c[3]]);
                c.copy_from_slice(&v.to_le_bytes());
            }
        }
        8 => {
            for c in bytes.chunks_exact_mut(8) {
                let v = u64::from_be_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]);
                c.copy_from_slice(&v.to_le_bytes());
            }
        }
        _ => {
            for c in bytes.chunks_exact_mut(width) {
                c.reverse();
            }
        }
    }
}

/// Validate that `first..last` is a valid entry range within `0..entries`.
pub(crate) fn check_range(first: i64, last: i64, entries: i64) -> Result<()> {
    let entry = if first < 0 || first > last {
        first
    } else if last > entries {
        last
    } else {
        return Ok(());
    };
    Err(Error::EntryOutOfRange { entry, entries })
}

/// Build a formatted [`Error::Format`] naming `branch` and `basket.key.seek_key`.
fn basket_error(branch: &Branch, basket: &Basket, why: impl std::fmt::Display) -> Error {
    Error::format(
        basket.key.seek_key,
        format!("branch {}: {why}", branch.name),
    )
}

/// Return byte offsets `[start_0, start_1, ..., end]` for every entry in `basket`.
/// Bulk equivalent of [`Basket::entry_bounds`] that parses and validates the offset table once.
fn entry_offsets(branch: &Branch, basket: &Basket) -> Result<Vec<usize>> {
    let at = basket.key.seek_key;
    let entries = usize::try_from(basket.nev_buf)
        .map_err(|_| Error::format(at, format!("negative basket fNevBuf {}", basket.nev_buf)))?;
    let border = basket.border()?;
    if branch.entry_offset_len <= 0 {
        if entries == 0 && border > 0 {
            return Err(Error::format(
                at,
                format!("fixed-size basket of {border} bytes holds 0 entries"),
            ));
        }
        let size = border / entries.max(1);
        // Reject zero-byte fixed-size entries so a corrupt basket cannot claim arbitrarily many entries.
        if size * entries != border || (size == 0 && entries > 0) {
            return Err(Error::format(
                at,
                format!(
                    "fixed-size basket of {border} bytes is not divisible by {entries} entries"
                ),
            ));
        }
        return Ok((0..=entries).map(|i| i * size).collect());
    }
    // ROOT writes fNevBuf + 1 slots and leaves the last unfilled; the final entry ends at fLast.
    let table_end = entries
        .checked_mul(4)
        .and_then(|n| n.checked_add(4))
        .and_then(|n| border.checked_add(n))
        .ok_or_else(|| Error::format(at, "basket entry offset table size overflows"))?;
    let table = basket
        .data
        .get(border..table_end)
        .ok_or_else(|| Error::format(at, "basket entry offset table is cut short"))?;
    let (n, table) = table.split_at(4);
    let n = i32::from_be_bytes(n.try_into().unwrap());
    if n < 0 || (n as usize) < entries {
        return Err(Error::format(
            at,
            format!("entry offset table has {n} entries, basket holds {entries}"),
        ));
    }
    if entries == 0 {
        return Ok(vec![0]);
    }
    // Offsets are relative to the start of the TKey; values before key_len underflow into an out-of-bounds usize.
    let key_len = i64::from(basket.key.key_len);
    let mut offsets = Vec::with_capacity(entries + 1);
    offsets.extend(
        table
            .chunks_exact(4)
            .map(|slot| i32::from_be_bytes(slot.try_into().unwrap()))
            .map(|offset| (i64::from(offset) - key_len) as usize),
    );
    offsets.push(border);
    if let Some(bad) = offsets
        .windows(2)
        .find(|entry| entry[0] > entry[1] || entry[1] > border)
    {
        let (start, end) = (bad[0] as i64, bad[1] as i64);
        return Err(Error::format(
            at,
            format!("entry offsets {start}..{end} outside basket data {border}"),
        ));
    }
    Ok(offsets)
}

/// Whether `branch.basket_entry[..=write_basket]` is monotonically non-decreasing.
fn is_monotonic_baskets(branch: &Branch) -> bool {
    let baskets = branch.write_basket.max(0) as usize;
    baskets == 0
        || branch
            .basket_entry
            .get(..=baskets)
            .is_some_and(<[i64]>::is_sorted)
}

/// Select the baskets (on-disk and embedded) overlapping `first..last`, using O(log N) binary
/// search (`partition_point`) when `monotonic` is `true` and falling back to linear scan otherwise.
fn select_baskets_with_monotonic(
    branch: &Branch,
    monotonic: bool,
    first: i64,
    last: i64,
) -> Result<Vec<(&Branch, usize)>> {
    if first >= last {
        return Ok(Vec::new());
    }
    let baskets = branch.write_basket.max(0) as usize;
    if baskets > 0 && branch.basket_entry.len() <= baskets {
        return Err(Error::format(
            0,
            format!(
                "branch {}: its basket table is shorter than its baskets",
                branch.name
            ),
        ));
    }
    let entries = &branch.basket_entry;
    let mut wanted = Vec::new();
    if monotonic && baskets > 0 {
        let from = entries[1..=baskets].partition_point(|&end| end <= first);
        let to = entries[..baskets].partition_point(|&start| start < last);
        wanted.extend((from..to).map(|i| (branch, i)));
    } else {
        wanted.extend(
            (0..baskets)
                .filter(|&i| entries[i] < last && entries[i + 1] > first)
                .map(|i| (branch, i)),
        );
    }
    wanted.extend(
        branch
            .embedded_baskets
            .iter()
            .filter(|b| b.nev_buf > 0 && b.first_entry < last && b.end_entry() > first)
            .map(|b| (branch, b.index)),
    );
    Ok(wanted)
}

/// Select the baskets (on-disk and embedded) overlapping `first..last`.
fn select_baskets(branch: &Branch, first: i64, last: i64) -> Result<Vec<(&Branch, usize)>> {
    let monotonic = branch.write_basket > 32 && is_monotonic_baskets(branch);
    select_baskets_with_monotonic(branch, monotonic, first, last)
}

/// Compute the local entry index range inside `basket` overlapping `first..last`.
fn basket_slice(branch: &Branch, basket: &Basket, first: i64, last: i64) -> Result<Range<usize>> {
    let start = basket.first_entry;
    if basket.nev_buf < 0 {
        let why = format!("basket has negative fNevBuf {}", basket.nev_buf);
        return Err(basket_error(branch, basket, why));
    }
    let end = start
        .checked_add(i64::from(basket.nev_buf))
        .ok_or_else(|| {
            let why = format!("basket entry range starting at {start} overflows");
            basket_error(branch, basket, why)
        })?;
    let (from, to) = (first.max(start), last.min(end));
    if from > to {
        return Err(basket_error(
            branch,
            basket,
            format!("basket entry range {start}..{end} does not overlap requested {first}..{last}"),
        ));
    }
    Ok((from - start) as usize..(to - start) as usize)
}

/// Verify that the decoded baskets supplied all `last - first` entries for `branch`.
fn require_entries(branch: &Branch, what: &str, read: usize, first: i64, last: i64) -> Result<()> {
    if read as i64 == last - first {
        return Ok(());
    }
    Err(match &branch.kept_unread {
        Some(why) => Error::Unsupported(format!("branch {what}: entries {first} to {last}: {why}")),
        None => Error::format(
            0,
            format!("branch {what}: its baskets do not hold entries {first} to {last}"),
        ),
    })
}

/// Resolve `wanted` baskets in order: reuse any basket returned by `held`, and fetch all remaining
/// distinct on-disk baskets in a single coalesced pass. Also returns the indices in `wanted` that were fetched.
fn fetch_baskets<S: ByteSource>(
    file: &RootFile<S>,
    wanted: &[(&Branch, usize)],
    held: impl Fn(usize) -> Option<Arc<Basket>>,
) -> Result<(Vec<Arc<Basket>>, Vec<usize>)> {
    enum Slot {
        Held(Arc<Basket>),
        Read(usize),
    }

    let mut asked: HashMap<(*const Branch, usize), usize> = HashMap::new();
    let mut read = Vec::new();
    let mut slots = Vec::with_capacity(wanted.len());
    for (i, &(branch, index)) in wanted.iter().enumerate() {
        slots.push(match held(i) {
            Some(basket) => Slot::Held(basket),
            None => Slot::Read(*asked.entry((branch, index)).or_insert_with(|| {
                read.push(i);
                read.len() - 1
            })),
        });
    }
    let stored: Vec<Arc<Basket>> = if read.is_empty() {
        Vec::new()
    } else {
        let missing: Vec<(&Branch, usize)> = read.iter().map(|&i| wanted[i]).collect();
        file.read_stored_baskets(&missing)?
            .into_iter()
            .map(Arc::new)
            .collect()
    };
    let baskets = slots
        .into_iter()
        .map(|slot| match slot {
            Slot::Held(basket) => basket,
            Slot::Read(i) => Arc::clone(&stored[i]),
        })
        .collect();
    Ok((baskets, read))
}

/// Load `wanted` baskets for entries `first..last`, reusing cached boundary baskets and zero-copy
/// coalesced `SpanBytes` slices. Newly read baskets that are only partially covered by `first..last`
/// are inserted into `file.baskets` (when within `MAX_BASKET_CACHE_BYTES`); fully covered baskets
/// stream straight through without churning the LRU cache.
fn fetch_baskets_for_range<S: ByteSource>(
    file: &RootFile<S>,
    wanted: &[(&Branch, usize)],
    first: i64,
    last: i64,
) -> Result<Vec<Arc<Basket>>> {
    let cached = |branch: &Branch, index: usize| {
        let (position, nbytes) = branch.basket_span(index).ok()?;
        let start = *branch.basket_entry.get(index).unwrap_or(&0);
        let end = *branch.basket_entry.get(index + 1).unwrap_or(&start);
        let partial = start < first || end > last;
        if !partial && !file.baskets.contains(position) {
            return None;
        }
        file.baskets.get(position).filter(|hit| {
            hit.key.name == branch.name
                && u64::from(hit.key.nbytes) == nbytes
                && hit.index == index
                && hit.first_entry == start
        })
    };
    let (baskets, read) = fetch_baskets(file, wanted, |i| {
        let (branch, index) = wanted[i];
        branch
            .embedded(index)
            .cloned()
            .or_else(|| cached(branch, index))
    })?;
    for i in read {
        let ((branch, index), basket) = (wanted[i], &baskets[i]);
        let partial = basket_slice(branch, basket, first, last)
            .is_ok_and(|entries| entries.len() < basket.nev_buf as usize);
        if partial && basket.data.len() <= crate::tree::MAX_BASKET_CACHE_BYTES {
            file.baskets
                .insert(branch.basket_position(index), Arc::clone(basket));
        }
    }
    Ok(baskets)
}

/// Visit the serialized bytes of every entry in `first..last` in one coalesced basket pass, each
/// with its position counted from the start of its basket's key.
pub(crate) fn for_each_entry_in_range<S: ByteSource>(
    file: &RootFile<S>,
    branch: &Branch,
    first: i64,
    last: i64,
    mut visit: impl FnMut(&[u8], u64) -> Result<()>,
) -> Result<()> {
    check_range(first, last, branch.entries)?;
    let wanted = select_baskets(branch, first, last)?;
    let mut read = 0;
    for basket in fetch_baskets_for_range(file, &wanted, first, last)? {
        let entries = basket_slice(branch, &basket, first, last)?;
        let offsets = entry_offsets(branch, &basket)?;
        read += entries.len();
        for entry in entries {
            let (start, end) = (offsets[entry], offsets[entry + 1]);
            let position = u64::from(basket.key.key_len) + start as u64;
            visit(&basket.data[start..end], position)?;
        }
    }
    require_entries(branch, &branch.name, read, first, last)
}

/// Return the raw byte slice for `entries` in a fixed-stride basket (`stride` bytes per entry),
/// or `None` if the basket size does not match `nev_buf * stride`.
fn fixed_entries(basket: &Basket, entries: Range<usize>, stride: usize) -> Option<&[u8]> {
    let held = usize::try_from(basket.nev_buf).ok()?.checked_mul(stride)?;
    (basket.border().ok()? == held)
        .then(|| &basket.data[entries.start * stride..entries.end * stride])
}

/// Decoding configuration for a numeric branch.
#[derive(Clone, Copy)]
struct Decoder {
    kind: Kind,
    /// Optional compressed-float encoding for `Float16_t` and `Double32_t` leaves.
    pack: Option<FloatPack>,
    /// True when each entry holds exactly one scalar value (`Values::counts` is `None`).
    scalar: bool,
    /// True when each entry is an unsplit `std::vector` with a 10-byte collection header.
    vector: bool,
}

impl Decoder {
    /// Construct a decoder for `branch`, returning `Error::Unsupported` if [`Kind::of`] rejects it.
    fn of<S: ByteSource>(file: &RootFile<S>, branch: &Branch) -> Result<Self> {
        let scalar = scalar(branch);
        Ok(Decoder {
            kind: Kind::of(branch)?,
            pack: resolve_float_pack(file, branch)?,
            scalar,
            vector: !scalar && layout(branch) == Layout::Vector,
        })
    }

    /// Decode entries `first..last` of `branch` from `baskets`.
    fn values(
        &self,
        branch: &Branch,
        baskets: &[Arc<Basket>],
        first: i64,
        last: i64,
    ) -> Result<Values> {
        let mut values = Values {
            kind: self.kind,
            bytes: Vec::new(),
            counts: (!self.scalar).then(Vec::new),
        };
        for basket in baskets {
            let entries = basket_slice(branch, basket, first, last)?;
            self.take(branch, basket, entries, &mut values)?;
        }
        require_entries(branch, &branch.name, values.entries(), first, last)?;
        Ok(values)
    }

    /// Append local `entries` from `basket` into `values`, copying and byte-swapping contiguous runs in bulk.
    fn take(
        &self,
        branch: &Branch,
        basket: &Basket,
        entries: Range<usize>,
        values: &mut Values,
    ) -> Result<()> {
        let width = self.pack.map_or(self.kind.size(), FloatPack::wire_size);
        if self.scalar && branch.entry_offset_len <= 0 {
            let run = fixed_entries(basket, entries, width).ok_or_else(|| {
                basket_error(branch, basket, "a basket does not hold one value per entry")
            })?;
            return self.append(run, &mut values.bytes);
        }
        let offsets = entry_offsets(branch, basket)?;
        let offsets = &offsets[entries.start..=entries.end];
        let run = &basket.data[offsets[0]..offsets[entries.len()]];
        if let Some(counts) = &mut values.counts {
            counts.reserve(entries.len());
        }
        if self.vector {
            values
                .bytes
                .reserve(run.len().saturating_sub(VECTOR_HEADER * entries.len()));
            let base = values.bytes.len();
            for entry in offsets.windows(2) {
                let items = vector_items(self.kind, &basket.data[entry[0]..entry[1]])
                    .map_err(|e| e.within(format_args!("branch {}", branch.name)))?;
                if let Some(counts) = &mut values.counts {
                    counts.push(items.len() / width);
                }
                values.bytes.extend_from_slice(items);
            }
            swap_endian_in_place(&mut values.bytes[base..], width);
            return Ok(());
        }
        for entry in offsets.windows(2) {
            let bytes = entry[1] - entry[0];
            if !bytes.is_multiple_of(width) {
                return Err(basket_error(
                    branch,
                    basket,
                    "an entry is not a whole number of values",
                ));
            }
            let count = bytes / width;
            match &mut values.counts {
                Some(counts) => counts.push(count),
                None if count != 1 => {
                    return Err(basket_error(
                        branch,
                        basket,
                        format!("scalar entry holds {count} values, expected 1"),
                    ))
                }
                None => {}
            }
        }
        self.append(run, &mut values.bytes)
    }

    /// Append big-endian or packed values as little-endian bytes.
    fn append(&self, raw: &[u8], out: &mut Vec<u8>) -> Result<()> {
        if let Some(pack) = self.pack {
            pack.decode_to_le(raw, self.kind == Kind::F64, out)?;
            return Ok(());
        }
        let base = out.len();
        out.extend_from_slice(raw);
        swap_endian_in_place(&mut out[base..], self.kind.size());
        Ok(())
    }
}

/// Decode `first..last` of each branch from its own run of `baskets`, in parallel across branches.
fn decode_branches<S: ByteSource>(
    file: &RootFile<S>,
    branches: &[&Branch],
    decoders: &[Decoder],
    baskets: &[Arc<Basket>],
    runs: Vec<Range<usize>>,
    first: i64,
    last: i64,
) -> Result<Vec<Values>> {
    let inflated = baskets.iter().fold(0usize, |total, basket| {
        total.saturating_add(basket.data.len())
    });
    crate::parallel::try_map_indexed(file.decompression_threads(), inflated, runs, |i, run| {
        decoders[i].values(branches[i], &baskets[run], first, last)
    })
}

/// Append one leaf of each of `entries` (numbered within the basket) of a leaf-list branch.
fn take_leaf(
    branch: &Branch,
    basket: &Basket,
    entries: Range<usize>,
    leaf: LeafLayout,
    values: &mut Values,
) -> Result<()> {
    if entries.is_empty() {
        return Ok(());
    }
    let stride = leaf.entry_stride;
    let rows = if branch.entry_offset_len <= 0 {
        fixed_entries(basket, entries.clone(), stride).ok_or_else(|| {
            let held = basket.nev_buf;
            basket_error(branch, basket, format!("fixed-stride leaf-list basket does not match stride {stride} for {held} entries"))
        })?
    } else {
        let offsets = entry_offsets(branch, basket)?;
        let offsets = &offsets[entries.start..=entries.end];
        let mut lengths = offsets.windows(2).map(|entry| entry[1] - entry[0]);
        if let Some(length) = lengths.find(|&length| length != stride) {
            return Err(basket_error(
                branch,
                basket,
                format!("leaf-list entry holds {length} bytes, expected stride {stride}"),
            ));
        }
        &basket.data[offsets[0]..offsets[entries.len()]]
    };
    let base = values.bytes.len();
    values.bytes.reserve(entries.len() * leaf.byte_len);
    for row in rows.chunks_exact(stride) {
        values
            .bytes
            .extend_from_slice(&row[leaf.byte_offset..][..leaf.byte_len]);
    }
    swap_endian_in_place(&mut values.bytes[base..], leaf.kind.size());
    if let Some(counts) = &mut values.counts {
        counts.extend(std::iter::repeat_n(leaf.len, entries.len()));
    }
    Ok(())
}

fn require_nested_vector(branch: &Branch) -> Result<(Kind, usize)> {
    if let Some(info) = nested_vector_info(branch) {
        return Ok(info);
    }
    if nested_vector_too_deep(branch) {
        return Err(Error::Unsupported(format!(
            "branch {}: {} exceeds maximum nested vector depth {MAX_VECTOR_DEPTH}",
            branch.name, branch.class_name
        )));
    }
    Err(Error::Unsupported(format!(
        "branch {}: expected nested numeric std::vector (depth >= 2), found {} {}",
        branch.name, branch.kind, branch.class_name
    )))
}

impl<S: ByteSource> RootFile<S> {
    /// Entries `first..last` of one `leaf` inside a branch, supporting both standard single-leaf
    /// branches and multi-leaf fixed-stride leaf-list branches (such as
    /// `tree->Branch("p", &p, "x/F:y/D:n/I:ok/O")`).
    ///
    /// For multi-leaf fixed-stride branches, extracts each entry's bytes at
    /// `[leaf_byte_offset .. leaf_byte_offset + leaf_bytes]` and converts big-endian values to
    /// little-endian. For a scalar leaf (`leaf.len == 1`), `Values::counts` is `None`; for a
    /// fixed-size array leaf (`leaf.len > 1`), `Values::counts` holds `leaf.len` per entry.
    pub fn read_leaf_range(
        &self,
        branch: &Branch,
        leaf: &Leaf,
        first: i64,
        last: i64,
    ) -> Result<Values> {
        if branch.leaves.len() == 1 {
            let only = &branch.leaves[0];
            if std::ptr::eq(only, leaf) || only.name == leaf.name {
                return self.read_range(branch, first, last);
            }
            return Err(Error::BranchNotFound(format!(
                "{}/{}",
                branch.name, leaf.name
            )));
        }
        let layout = fixed_leaf_layout(branch, leaf)?;
        check_range(first, last, branch.entries)?;
        let mut values = Values {
            kind: layout.kind,
            bytes: Vec::new(),
            counts: (layout.len > 1).then(Vec::new),
        };
        let wanted = select_baskets(branch, first, last)?;
        for basket in fetch_baskets_for_range(self, &wanted, first, last)? {
            let entries = basket_slice(branch, &basket, first, last)?;
            take_leaf(branch, &basket, entries, layout, &mut values)?;
        }
        let name = format!("{} leaf {}", branch.name, leaf.name);
        require_entries(branch, &name, values.entries(), first, last)?;
        Ok(values)
    }

    /// Entries `first..last` of leaf `leaf_name` inside branch `branch_name` of `tree` (see
    /// [`RootFile::read_leaf_range`]).
    pub fn read_leaf_by_name(
        &self,
        tree: &Tree,
        branch_name: &str,
        leaf_name: &str,
        first: i64,
        last: i64,
    ) -> Result<Values> {
        let branch = tree
            .branch(branch_name)
            .ok_or_else(|| Error::BranchNotFound(branch_name.to_string()))?;
        let leaf = branch
            .leaf(leaf_name)
            .ok_or_else(|| Error::BranchNotFound(format!("{branch_name}/{leaf_name}")))?;
        self.read_leaf_range(branch, leaf, first, last)
    }

    /// Entries `first..last` of a branch of numbers (including `Float16_t` and `Double32_t`),
    /// every basket they lie in read at once with coalesced requests (one kept in the branch record
    /// is in memory already). Refused as `columns::Kind::of` refuses a branch.
    pub fn read_range(&self, branch: &Branch, first: i64, last: i64) -> Result<Values> {
        let decoder = Decoder::of(self, branch)?;
        check_range(first, last, branch.entries)?;
        let wanted = select_baskets(branch, first, last)?;
        let baskets = fetch_baskets_for_range(self, &wanted, first, last)?;
        decoder.values(branch, &baskets, first, last)
    }

    /// Entries `first..last` of multiple numeric branches (including `Float16_t` and `Double32_t`)
    /// in one coalesced pass.
    ///
    /// Validates every branch and range (`0 <= first <= last <= branch.entries`), selects all needed
    /// baskets across all requested branches, reuses cached boundary baskets, deduplicates missing
    /// on-disk basket spans into a single coalesced I/O pass and one parallel decompression wave
    /// across all branches, and unpacks each branch's [`Values`] in exact input order.
    pub fn read_branches(
        &self,
        branches: &[&Branch],
        first: i64,
        last: i64,
    ) -> Result<Vec<Values>> {
        if branches.is_empty() && (first < 0 || first > last) {
            return Err(Error::EntryOutOfRange {
                entry: first,
                entries: 0,
            });
        }
        let mut decoders = Vec::with_capacity(branches.len());
        for branch in branches {
            decoders.push(Decoder::of(self, branch)?);
            check_range(first, last, branch.entries)?;
        }
        let mut wanted = Vec::new();
        let mut runs = Vec::with_capacity(branches.len());
        for branch in branches {
            let start = wanted.len();
            wanted.extend(select_baskets(branch, first, last)?);
            runs.push(start..wanted.len());
        }
        let baskets = fetch_baskets_for_range(self, &wanted, first, last)?;
        decode_branches(self, branches, &decoders, &baskets, runs, first, last)
    }

    /// One entry of an unsplit nested numeric `std::vector<...<T>...>` branch (`depth >= 2`).
    pub fn read_nested_values(&self, branch: &Branch, entry: i64) -> Result<NestedValues> {
        let (kind, depth) = require_nested_vector(branch)?;
        let bytes = self.read_entry(branch, entry)?;
        crate::columns::nested_vector_values(kind, depth, &bytes)
    }

    /// Entries `first..last` of an unsplit nested numeric `std::vector<...<T>...>` branch
    /// (`depth >= 2`), reading every needed basket in one coalesced pass.
    pub fn read_nested_range(
        &self,
        branch: &Branch,
        first: i64,
        last: i64,
    ) -> Result<NestedValues> {
        let (kind, depth) = require_nested_vector(branch)?;
        let mut out = NestedValues::empty(kind, depth);
        for_each_entry_in_range(self, branch, first, last, |bytes, _| {
            append_nested_vector_entry(kind, depth, bytes, &mut out)
        })?;
        Ok(out)
    }

    /// Iterate multiple numeric branches of `tree` across `0..tree.entries` in cluster-aligned
    /// batches of at least `min_entries` entries (see [`Tree::cluster_ranges`]).
    ///
    /// Holds one decoded tail basket per branch across batch boundaries so every basket is fetched
    /// and inflated **at most once**, coalescing all non-tail baskets across all requested branches
    /// into one I/O and parallel decompression wave per batch.
    pub fn iter_branches<'a>(
        &'a self,
        tree: &'a Tree,
        branches: &[&'a Branch],
        min_entries: i64,
    ) -> Result<BranchBatches<'a, S>> {
        let size = BatchSize::Clusters(min_entries);
        self.batches(tree, branches, 0..tree.entries, size)
    }

    /// Like [`RootFile::iter_branches`], restricted to entry `range` (`range.start..range.end`).
    pub fn iter_branches_in_range<'a>(
        &'a self,
        tree: &'a Tree,
        branches: &[&'a Branch],
        range: Range<i64>,
        min_entries: i64,
    ) -> Result<BranchBatches<'a, S>> {
        self.batches(tree, branches, range, BatchSize::Clusters(min_entries))
    }

    /// Iterate multiple numeric branches of `tree` across `0..tree.entries` in fixed-size chunks
    /// of `batch_size.max(1)` entries while still retaining one decoded tail basket per branch so
    /// every basket is fetched and inflated **at most once**.
    pub fn iter_branches_fixed<'a>(
        &'a self,
        tree: &'a Tree,
        branches: &[&'a Branch],
        batch_size: i64,
    ) -> Result<BranchBatches<'a, S>> {
        let size = BatchSize::Fixed(batch_size);
        self.batches(tree, branches, 0..tree.entries, size)
    }

    fn batches<'a>(
        &'a self,
        tree: &'a Tree,
        branches: &[&'a Branch],
        range: Range<i64>,
        size: BatchSize,
    ) -> Result<BranchBatches<'a, S>> {
        Ok(BranchBatches {
            file: self,
            tree,
            branches: branches.to_vec(),
            state: BatchState::new(self, tree, branches, range, size)?,
        })
    }
}

// ---------------------------------------------------------------------------
// Cluster-aligned / fixed-size multi-branch batch iteration (tail-basket reuse)

/// Batch sizing policy for [`BatchState`].
pub(crate) enum BatchSize {
    /// Cluster-aligned batches containing at least this many entries.
    Clusters(i64),
    /// Fixed-size batches of this many entries (`>= 1`), with a shorter final batch if needed.
    Fixed(i64),
}

enum Schedule {
    Clusters(ClusterState),
    Fixed { next: i64, size: i64 },
}

/// Per-branch tracking state within [`BatchState`].
struct BatchColumn {
    monotonic: bool,
    /// Retained tail basket when it straddles the current batch boundary into the next batch.
    tail: Option<Arc<Basket>>,
}

/// Borrow-free multi-branch streaming batch state shared by [`BranchBatches`] and
/// [`crate::chain::LazyTreeChain`].
pub(crate) struct BatchState {
    schedule: Schedule,
    end: i64,
    decoders: Vec<Decoder>,
    columns: Vec<BatchColumn>,
    last_range: Option<Range<i64>>,
    baskets_fetched: u64,
    baskets_reused: u64,
    done: bool,
}

impl BatchState {
    pub(crate) fn new<S: ByteSource>(
        file: &RootFile<S>,
        tree: &Tree,
        branches: &[&Branch],
        range: Range<i64>,
        size: BatchSize,
    ) -> Result<Self> {
        let (first, last) = (range.start, range.end);
        if tree.entries < 0 {
            return Err(Error::format(
                0,
                format!(
                    "tree {} reports negative entries {}",
                    tree.name, tree.entries
                ),
            ));
        }
        check_range(first, last, tree.entries)?;
        let mut decoders = Vec::with_capacity(branches.len());
        let mut columns = Vec::with_capacity(branches.len());
        for branch in branches {
            decoders.push(Decoder::of(file, branch)?);
            check_range(first, last, branch.entries)?;
            columns.push(BatchColumn {
                monotonic: is_monotonic_baskets(branch),
                tail: None,
            });
        }
        Ok(BatchState {
            schedule: match size {
                BatchSize::Clusters(least) => {
                    Schedule::Clusters(ClusterState::new(first, last, least))
                }
                BatchSize::Fixed(size) => Schedule::Fixed {
                    next: first,
                    size: size.max(1),
                },
            },
            end: last,
            decoders,
            columns,
            last_range: None,
            baskets_fetched: 0,
            baskets_reused: 0,
            done: false,
        })
    }

    fn next_range(&mut self, tree: &Tree) -> Option<Range<i64>> {
        match &mut self.schedule {
            Schedule::Clusters(state) => state.next_range(tree),
            Schedule::Fixed { next, size } => {
                let first = *next;
                *next = first.saturating_add(*size).min(self.end);
                (first < self.end).then_some(first..*next)
            }
        }
    }

    /// Read and return the next `(entry_range, columns)` batch, or `None` once exhausted or after an error.
    pub(crate) fn next_batch<S: ByteSource>(
        &mut self,
        file: &RootFile<S>,
        tree: &Tree,
        branches: &[&Branch],
    ) -> Option<Result<(Range<i64>, Vec<Values>)>> {
        if self.done {
            return None;
        }
        let batch = self.next_range(tree).map(|range| {
            self.last_range = Some(range.clone());
            let columns = self.read(file, branches, range.start, range.end)?;
            Ok((range, columns))
        });
        if !matches!(batch, Some(Ok(_))) {
            self.done = true;
            self.columns.clear();
        }
        batch
    }

    fn read<S: ByteSource>(
        &mut self,
        file: &RootFile<S>,
        branches: &[&Branch],
        first: i64,
        last: i64,
    ) -> Result<Vec<Values>> {
        let mut wanted = Vec::new();
        let mut held = Vec::new();
        let mut runs = Vec::with_capacity(branches.len());
        for (branch, column) in branches.iter().zip(&self.columns) {
            let start = wanted.len();
            wanted.extend(select_baskets_with_monotonic(
                branch,
                column.monotonic,
                first,
                last,
            )?);
            runs.push(start..wanted.len());
            for &(_, index) in &wanted[start..] {
                let tail = column.tail.as_ref().filter(|tail| tail.index == index);
                self.baskets_reused += u64::from(tail.is_some());
                held.push(tail.or_else(|| branch.embedded(index)).cloned());
            }
        }
        let (baskets, read) = fetch_baskets(file, &wanted, |i| held[i].clone())?;
        self.baskets_fetched += read.len() as u64;
        for (column, run) in self.columns.iter_mut().zip(&runs) {
            column.tail = baskets[run.clone()]
                .last()
                .filter(|basket| last < self.end && basket.end_entry() > last)
                .cloned();
        }
        decode_branches(file, branches, &self.decoders, &baskets, runs, first, last)
    }
}

/// Multi-branch streaming batch iterator created by [`RootFile::iter_branches`],
/// [`RootFile::iter_branches_in_range`], or [`RootFile::iter_branches_fixed`].
///
/// Retains one decoded tail basket per branch across batch boundaries so every basket is fetched
/// and decompressed at most once even for arbitrary unaligned batch sizes.
pub struct BranchBatches<'a, S: ByteSource> {
    file: &'a RootFile<S>,
    tree: &'a Tree,
    branches: Vec<&'a Branch>,
    state: BatchState,
}

impl<S: ByteSource> BranchBatches<'_, S> {
    /// Entry range of the most recently yielded batch, or `None` before the first batch.
    pub fn last_range(&self) -> Option<Range<i64>> {
        self.state.last_range.clone()
    }

    /// Number of on-disk baskets fetched and decompressed so far across all branches.
    pub fn baskets_fetched(&self) -> u64 {
        self.state.baskets_fetched
    }

    /// Number of basket lookups served from per-branch tail baskets without re-fetching or
    /// re-decompressing.
    pub fn baskets_reused(&self) -> u64 {
        self.state.baskets_reused
    }

    /// Advance and return the next batch paired with its entry range `first..last`.
    pub fn next_with_range(&mut self) -> Option<Result<(Range<i64>, Vec<Values>)>> {
        self.state.next_batch(self.file, self.tree, &self.branches)
    }
}

impl<S: ByteSource> Iterator for BranchBatches<'_, S> {
    type Item = Result<Vec<Values>>;

    fn next(&mut self) -> Option<Self::Item> {
        self.next_with_range().map(|res| res.map(|(_, cols)| cols))
    }
}

impl<S: ByteSource> FusedIterator for BranchBatches<'_, S> {}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::columns::{inventory, Shape};
    use crate::file::Key;
    use crate::source::MemorySource;
    use crate::tree::{Basket, Branch, Leaf, Tree};

    fn dummy_root_file() -> RootFile<MemorySource> {
        let dir = crate::write::Directory::new();
        let bytes = dir
            .to_bytes("test.root", &crate::write::Options::default())
            .unwrap();
        RootFile::open(MemorySource(bytes)).unwrap()
    }

    fn build_offset_basket(entries_be: &[&[u8]], key_len: u16) -> Basket {
        let mut data = Vec::new();
        let mut offsets = Vec::with_capacity(entries_be.len());
        for entry in entries_be {
            offsets.push((data.len() as i32) + i32::from(key_len));
            data.extend_from_slice(entry);
        }
        let border = data.len() as i32;
        data.extend_from_slice(&(entries_be.len() as i32).to_be_bytes());
        for off in offsets {
            data.extend_from_slice(&off.to_be_bytes());
        }
        Basket {
            index: 0,
            key: Key {
                nbytes: 0,
                version: 2,
                obj_len: data.len() as u32,
                datime: 0,
                key_len,
                cycle: 1,
                seek_key: 100,
                seek_pdir: 0,
                class_name: "TBasket".into(),
                name: "x".into(),
                title: "Events".into(),
            },
            nev_buf: entries_be.len() as i32,
            last: border + i32::from(key_len),
            first_entry: 0,
            data,
        }
    }

    fn scalar_branch_with_offset_table(entries_be: &[&[u8]]) -> Branch {
        let basket = build_offset_basket(entries_be, 64);
        Branch {
            name: "x".into(),
            title: "x/F".into(),
            kind: "TBranchElement".into(),
            version: 10,
            class_name: "MyStruct".into(),
            compress: 0,
            basket_size: 32000,
            entry_offset_len: 1000,
            write_basket: 0,
            entry_number: entries_be.len() as i64,
            split_level: 0,
            entries: entries_be.len() as i64,
            first_entry: 0,
            tot_bytes: 0,
            zip_bytes: 0,
            basket_bytes: Vec::new(),
            basket_entry: vec![0, entries_be.len() as i64],
            basket_seek: Vec::new(),
            embedded_baskets: vec![Arc::new(basket)],
            kept_unread: None,
            branches: Vec::new(),
            leaves: vec![Leaf {
                name: "x".into(),
                title: "x".into(),
                class: "TLeafF".into(),
                len: 1,
                offset: 0,
                unsigned: false,
                element_type: -1,
                count: None,
                at: 0,
                leaf_count_at: None,
            }],
            element_type: 0,
            streamer_type: 5,
            checksum: 0,
            class_version: 1,
            element_id: 0,
        }
    }

    #[test]
    fn scalar_branch_with_entry_offset_len_matches_inventory_and_validates_entry_count() {
        let e0 = 1.5f32.to_be_bytes();
        let e1 = (-2.25f32).to_be_bytes();
        let e2 = 4.0f32.to_be_bytes();
        let branch = scalar_branch_with_offset_table(&[&e0[..], &e1[..], &e2[..]]);

        // Reconciled with columns::inventory: Shape::Scalar and scalar(&branch) == true.
        let tree = Tree {
            name: "Events".into(),
            title: String::new(),
            version: 20,
            entries: 3,
            branches: vec![branch.clone()],
            unread_branches: Vec::new(),
            auto_flush: 0,
            cluster_range_end: Vec::new(),
            cluster_size: Vec::new(),
            aliases: None,
        };
        let inv = inventory(&tree);
        assert_eq!(inv.len(), 1);
        assert_eq!(inv[0].shape, Shape::Scalar);
        assert!(scalar(&branch));

        // read_range and read_branches both return counts: None with exact decoded values.
        let rf = dummy_root_file();
        let vals = rf.read_range(&branch, 0, 3).unwrap();
        assert_eq!(vals.counts, None);
        assert_eq!(vals.to_f32_vec().unwrap(), vec![1.5, -2.25, 4.0]);

        let multi = rf.read_branches(&[&branch], 1, 3).unwrap();
        assert_eq!(multi[0].counts, None);
        assert_eq!(multi[0].to_f32_vec().unwrap(), vec![-2.25, 4.0]);

        // Scalar branch with entry_offset_len > 0 holding 2 values in an entry must return Error::Format.
        let mut two_vals = Vec::new();
        two_vals.extend_from_slice(&1.0f32.to_be_bytes());
        two_vals.extend_from_slice(&2.0f32.to_be_bytes());
        let bad_two = scalar_branch_with_offset_table(&[&e0[..], &two_vals[..], &e2[..]]);
        let err_two = rf.read_range(&bad_two, 0, 3).unwrap_err();
        assert!(
            matches!(&err_two, Error::Format { message, .. } if message.contains("expected 1")),
            "expected Error::Format for 2-value scalar entry, got {err_two:?}"
        );

        // Scalar branch with entry_offset_len > 0 holding 0 values in an entry must return Error::Format.
        let bad_zero = scalar_branch_with_offset_table(&[&e0[..], &[], &e2[..]]);
        let err_zero = rf.read_range(&bad_zero, 0, 3).unwrap_err();
        assert!(
            matches!(&err_zero, Error::Format { message, .. } if message.contains("expected 1")),
            "expected Error::Format for 0-value scalar entry, got {err_zero:?}"
        );

        // Non-scalar layouts remain non-scalar regardless of entry_offset_len.
        let mut split_member = branch.clone();
        split_member.element_type = 41;
        assert!(!scalar(&split_member));

        let mut fixed = branch.clone();
        fixed.leaves[0].len = 3;
        assert!(!scalar(&fixed));

        let mut counted = branch.clone();
        counted.leaves[0].count = Some("n".into());
        assert!(!scalar(&counted));

        let mut vec_branch = branch;
        vec_branch.class_name = "std::vector<float>".into();
        vec_branch.element_type = 0;
        vec_branch.streamer_type = -1;
        assert!(!scalar(&vec_branch));
    }

    #[test]
    fn select_baskets_binary_search_matches_linear_and_handles_unsorted_hostile_tables() {
        let mut branch = scalar_branch_with_offset_table(&[]);
        branch.embedded_baskets.clear();
        // 64 monotonic baskets including two empty baskets (duplicate entry boundaries).
        let mut entries = Vec::with_capacity(65);
        let mut cur = 0i64;
        entries.push(cur);
        for i in 0..64 {
            if i != 10 && i != 35 {
                cur += 10;
            }
            entries.push(cur);
        }
        branch.write_basket = 64;
        branch.basket_entry = entries;
        branch.entries = cur;
        assert!(is_monotonic_baskets(&branch));

        for &(first, last) in &[
            (0, 1),
            (0, 10),
            (9, 11),
            (95, 115),  // spans empty basket 10
            (335, 355), // spans empty basket 35
            (0, cur),
            (cur - 5, cur),
            (50, 50),
            (cur, cur + 10),
        ] {
            let fast: Vec<usize> = select_baskets_with_monotonic(&branch, true, first, last)
                .unwrap()
                .into_iter()
                .map(|(_, i)| i)
                .collect();
            let slow: Vec<usize> = select_baskets_with_monotonic(&branch, false, first, last)
                .unwrap()
                .into_iter()
                .map(|(_, i)| i)
                .collect();
            assert_eq!(fast, slow, "binary vs linear mismatch for {first}..{last}");
            let auto: Vec<usize> = select_baskets(&branch, first, last)
                .unwrap()
                .into_iter()
                .map(|(_, i)| i)
                .collect();
            assert_eq!(auto, slow, "select_baskets mismatch for {first}..{last}");
        }

        // Hostile unsorted basket_entry table must fall back to linear scan without panicking or missing overlaps.
        let mut hostile = branch.clone();
        hostile.basket_entry = (0..40).map(|i| i * 10).collect();
        hostile.write_basket = 39;
        // Corrupt monotonicity in the middle so basket 20 claims [50..210) while basket 19 is [190..50).
        hostile.basket_entry[20] = 50;
        assert!(!is_monotonic_baskets(&hostile));
        let got: Vec<usize> = select_baskets(&hostile, 60, 70)
            .unwrap()
            .into_iter()
            .map(|(_, i)| i)
            .collect();
        // Both basket 6 ([60..70)) and corrupt basket 20 ([50..210)) overlap [60..70).
        assert_eq!(got, vec![6, 20]);
    }
}
