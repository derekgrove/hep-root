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

use crate::columns::{
    append_nested_vector_entry, layout, nested_vector_info, nested_vector_too_deep, resolve_float_pack, Kind, Layout, MAX_VECTOR_DEPTH,
};
use crate::cursor::BYTE_COUNT_MASK;
use crate::error::{Error, Result};
use crate::file::RootFile;
use crate::float_pack::FloatPack;
use crate::source::ByteSource;
use crate::tree::{Basket, Branch};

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
    counts: Option<std::slice::Iter<'a, usize>>,
    index: usize,
    flat_len: usize,
    offset: usize,
}

impl Iterator for EntryRanges<'_> {
    type Item = Range<usize>;

    fn next(&mut self) -> Option<Self::Item> {
        if let Some(counts) = self.counts.as_mut() {
            let count = *counts.next()?;
            let start = self.offset;
            let end = start.saturating_add(count);
            self.offset = end;
            Some(start..end)
        } else if self.index < self.flat_len {
            let start = self.index;
            self.index += 1;
            Some(start..start + 1)
        } else {
            None
        }
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let rem = self.len();
        (rem, Some(rem))
    }
}

impl ExactSizeIterator for EntryRanges<'_> {
    fn len(&self) -> usize {
        match &self.counts {
            Some(counts) => counts.len(),
            None => self.flat_len.saturating_sub(self.index),
        }
    }
}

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

impl ExactSizeIterator for JaggedBytes<'_> {
    fn len(&self) -> usize {
        self.ranges.len()
    }
}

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

impl<T> ExactSizeIterator for EntrySlices<'_, T> {
    fn len(&self) -> usize {
        self.ranges.len()
    }
}

impl<T> FusedIterator for EntrySlices<'_, T> {}

// ---------------------------------------------------------------------------
// Typed extraction helpers shared by Values and NestedValues

fn expect_kind(actual: Kind, expected: Kind, bytes: &[u8]) -> Result<()> {
    if actual != expected {
        return Err(Error::Unsupported(format!("expected {} values, found {}", expected.name(), actual.name())));
    }
    let width = expected.size();
    if !bytes.len().is_multiple_of(width) {
        return Err(Error::format(0, format!("{} bytes are not a whole number of {width}-byte {} values", bytes.len(), expected.name())));
    }
    Ok(())
}

fn le_bool(kind: Kind, bytes: &[u8]) -> Result<Vec<bool>> {
    expect_kind(kind, Kind::Bool, bytes)?;
    Ok(bytes.iter().map(|&b| b != 0).collect())
}

fn le_i8(kind: Kind, bytes: &[u8]) -> Result<Vec<i8>> {
    expect_kind(kind, Kind::I8, bytes)?;
    Ok(bytes.iter().map(|&b| b as i8).collect())
}

fn le_u8(kind: Kind, bytes: &[u8]) -> Result<Vec<u8>> {
    expect_kind(kind, Kind::U8, bytes)?;
    Ok(bytes.to_vec())
}

fn le_i16(kind: Kind, bytes: &[u8]) -> Result<Vec<i16>> {
    expect_kind(kind, Kind::I16, bytes)?;
    Ok(bytes.chunks_exact(2).map(|c| i16::from_le_bytes([c[0], c[1]])).collect())
}

fn le_u16(kind: Kind, bytes: &[u8]) -> Result<Vec<u16>> {
    expect_kind(kind, Kind::U16, bytes)?;
    Ok(bytes.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect())
}

fn le_i32(kind: Kind, bytes: &[u8]) -> Result<Vec<i32>> {
    expect_kind(kind, Kind::I32, bytes)?;
    Ok(bytes.chunks_exact(4).map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
}

fn le_u32(kind: Kind, bytes: &[u8]) -> Result<Vec<u32>> {
    expect_kind(kind, Kind::U32, bytes)?;
    Ok(bytes.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
}

fn le_i64(kind: Kind, bytes: &[u8]) -> Result<Vec<i64>> {
    expect_kind(kind, Kind::I64, bytes)?;
    Ok(bytes.chunks_exact(8).map(|c| i64::from_le_bytes(c.try_into().unwrap())).collect())
}

fn le_u64(kind: Kind, bytes: &[u8]) -> Result<Vec<u64>> {
    expect_kind(kind, Kind::U64, bytes)?;
    Ok(bytes.chunks_exact(8).map(|c| u64::from_le_bytes(c.try_into().unwrap())).collect())
}

fn le_f32(kind: Kind, bytes: &[u8]) -> Result<Vec<f32>> {
    expect_kind(kind, Kind::F32, bytes)?;
    Ok(bytes.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
}

fn le_f64(kind: Kind, bytes: &[u8]) -> Result<Vec<f64>> {
    expect_kind(kind, Kind::F64, bytes)?;
    Ok(bytes.chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().unwrap())).collect())
}

fn le_f64_lossy(kind: Kind, bytes: &[u8]) -> Vec<f64> {
    match kind {
        Kind::Bool => bytes.iter().map(|&b| if b != 0 { 1.0 } else { 0.0 }).collect(),
        Kind::U8 => bytes.iter().map(|&b| b as f64).collect(),
        Kind::I8 => bytes.iter().map(|&b| b as i8 as f64).collect(),
        Kind::I16 => bytes.chunks_exact(2).map(|c| i16::from_le_bytes([c[0], c[1]]) as f64).collect(),
        Kind::U16 => bytes.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]]) as f64).collect(),
        Kind::I32 => bytes.chunks_exact(4).map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]) as f64).collect(),
        Kind::U32 => bytes.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]) as f64).collect(),
        Kind::I64 => bytes.chunks_exact(8).map(|c| i64::from_le_bytes(c.try_into().unwrap()) as f64).collect(),
        Kind::U64 => bytes.chunks_exact(8).map(|c| u64::from_le_bytes(c.try_into().unwrap()) as f64).collect(),
        Kind::F32 => bytes.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]) as f64).collect(),
        Kind::F64 => bytes.chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().unwrap())).collect(),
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

    pub fn to_bool_vec(&self) -> Result<Vec<bool>> {
        le_bool(self.kind, &self.bytes)
    }

    pub fn to_i8_vec(&self) -> Result<Vec<i8>> {
        le_i8(self.kind, &self.bytes)
    }

    pub fn to_u8_vec(&self) -> Result<Vec<u8>> {
        le_u8(self.kind, &self.bytes)
    }

    pub fn to_i16_vec(&self) -> Result<Vec<i16>> {
        le_i16(self.kind, &self.bytes)
    }

    pub fn to_u16_vec(&self) -> Result<Vec<u16>> {
        le_u16(self.kind, &self.bytes)
    }

    pub fn to_i32_vec(&self) -> Result<Vec<i32>> {
        le_i32(self.kind, &self.bytes)
    }

    pub fn to_u32_vec(&self) -> Result<Vec<u32>> {
        le_u32(self.kind, &self.bytes)
    }

    pub fn to_i64_vec(&self) -> Result<Vec<i64>> {
        le_i64(self.kind, &self.bytes)
    }

    pub fn to_u64_vec(&self) -> Result<Vec<u64>> {
        le_u64(self.kind, &self.bytes)
    }

    pub fn to_f32_vec(&self) -> Result<Vec<f32>> {
        le_f32(self.kind, &self.bytes)
    }

    pub fn to_f64_vec(&self) -> Result<Vec<f64>> {
        le_f64(self.kind, &self.bytes)
    }

    /// Widen every leaf value of any numeric [`Kind`] to `f64` (lossy only for 64-bit integers above 2^53).
    pub fn to_f64_lossy(&self) -> Vec<f64> {
        le_f64_lossy(self.kind, &self.bytes)
    }

    /// Prefix-sum offsets `[0, c0, c0 + c1, ...]` when `counts` is `Some`; `None` for flat scalar values.
    pub fn offsets(&self) -> Option<Vec<usize>> {
        let counts = self.counts.as_ref()?;
        let mut out = Vec::with_capacity(counts.len() + 1);
        let mut acc = 0usize;
        out.push(0);
        for &c in counts {
            acc = acc.saturating_add(c);
            out.push(acc);
        }
        Some(out)
    }

    /// Element-index [`Range<usize>`] per entry, for both flat and jagged values.
    pub fn entry_ranges(&self) -> EntryRanges<'_> {
        EntryRanges {
            counts: self.counts.as_deref().map(<[usize]>::iter),
            index: 0,
            flat_len: self.len(),
            offset: 0,
        }
    }

    /// Raw little-endian `&[u8]` slice per entry, for both flat and jagged values.
    pub fn jagged_bytes(&self) -> JaggedBytes<'_> {
        JaggedBytes { bytes: &self.bytes, width: self.kind.size(), ranges: self.entry_ranges() }
    }

    /// Zero-copy `&[T]` slice per entry over an extracted flat slice `flat`.
    pub fn iter_entries<'a, T>(&'a self, flat: &'a [T]) -> EntrySlices<'a, T> {
        EntrySlices { flat, ranges: self.entry_ranges() }
    }

    fn split_jagged<T: Copy>(&self, flat: Vec<T>) -> Result<Vec<Vec<T>>> {
        if let Some(counts) = &self.counts {
            let total = counts
                .iter()
                .try_fold(0usize, |acc, &c| acc.checked_add(c))
                .ok_or_else(|| Error::format(0, "jagged Values counts overflow"))?;
            if total != flat.len() {
                return Err(Error::format(0, format!("jagged Values counts sum to {total}, but buffer holds {} values", flat.len())));
            }
            Ok(self.iter_entries(&flat).map(<[T]>::to_vec).collect())
        } else {
            Ok(flat.into_iter().map(|v| vec![v]).collect())
        }
    }

    pub fn jagged_f64(&self) -> Result<Vec<Vec<f64>>> {
        self.split_jagged(self.to_f64_vec()?)
    }

    pub fn jagged_f32(&self) -> Result<Vec<Vec<f32>>> {
        self.split_jagged(self.to_f32_vec()?)
    }

    pub fn jagged_i32(&self) -> Result<Vec<Vec<i32>>> {
        self.split_jagged(self.to_i32_vec()?)
    }

    pub fn jagged_u32(&self) -> Result<Vec<Vec<u32>>> {
        self.split_jagged(self.to_u32_vec()?)
    }

    pub fn jagged_i64(&self) -> Result<Vec<Vec<i64>>> {
        self.split_jagged(self.to_i64_vec()?)
    }

    pub fn jagged_u64(&self) -> Result<Vec<Vec<u64>>> {
        self.split_jagged(self.to_u64_vec()?)
    }

    pub fn jagged_bool(&self) -> Result<Vec<Vec<bool>>> {
        self.split_jagged(self.to_bool_vec()?)
    }
}

impl NestedValues {
    pub(crate) fn empty(kind: Kind, depth: usize) -> Self {
        NestedValues { kind, bytes: Vec::new(), offsets: vec![vec![0]; depth] }
    }

    /// Vector nesting depth (`offsets.len()`, always `>= 2`).
    pub fn depth(&self) -> usize {
        self.offsets.len()
    }

    /// Number of tree entries represented by these nested values.
    pub fn entries(&self) -> usize {
        self.offsets.first().map_or(0, |o| o.len().saturating_sub(1))
    }

    /// Flat leaf values (`counts: None`).
    pub fn values(&self) -> Values {
        Values { kind: self.kind, bytes: self.bytes.clone(), counts: None }
    }

    pub fn to_bool_vec(&self) -> Result<Vec<bool>> {
        le_bool(self.kind, &self.bytes)
    }

    pub fn to_i8_vec(&self) -> Result<Vec<i8>> {
        le_i8(self.kind, &self.bytes)
    }

    pub fn to_u8_vec(&self) -> Result<Vec<u8>> {
        le_u8(self.kind, &self.bytes)
    }

    pub fn to_i16_vec(&self) -> Result<Vec<i16>> {
        le_i16(self.kind, &self.bytes)
    }

    pub fn to_u16_vec(&self) -> Result<Vec<u16>> {
        le_u16(self.kind, &self.bytes)
    }

    pub fn to_i32_vec(&self) -> Result<Vec<i32>> {
        le_i32(self.kind, &self.bytes)
    }

    pub fn to_u32_vec(&self) -> Result<Vec<u32>> {
        le_u32(self.kind, &self.bytes)
    }

    pub fn to_i64_vec(&self) -> Result<Vec<i64>> {
        le_i64(self.kind, &self.bytes)
    }

    pub fn to_u64_vec(&self) -> Result<Vec<u64>> {
        le_u64(self.kind, &self.bytes)
    }

    pub fn to_f32_vec(&self) -> Result<Vec<f32>> {
        le_f32(self.kind, &self.bytes)
    }

    pub fn to_f64_vec(&self) -> Result<Vec<f64>> {
        le_f64(self.kind, &self.bytes)
    }

    /// Widen every flat leaf value of any numeric [`Kind`] to `f64`.
    pub fn to_f64_lossy(&self) -> Vec<f64> {
        le_f64_lossy(self.kind, &self.bytes)
    }

    /// Element counts at nesting `level` (`0..self.depth()`), or `None` if `level >= self.depth()`.
    pub fn level_counts(&self, level: usize) -> Option<Vec<usize>> {
        self.offsets.get(level).map(|o| o.windows(2).map(|w| w[1].saturating_sub(w[0])).collect())
    }

    /// Child index ranges at nesting `level` (`0..self.depth()`), or `None` if `level >= self.depth()`.
    pub fn level_ranges(&self, level: usize) -> Option<Vec<Range<usize>>> {
        self.offsets.get(level).map(|o| o.windows(2).map(|w| w[0]..w[1]).collect())
    }
}

// ---------------------------------------------------------------------------
// Basket slicing and bulk reading

/// Whether every entry of the branch is exactly one value, stored back to back.
fn scalar(branch: &Branch) -> bool {
    branch.entry_offset_len <= 0 && branch.leaves.iter().all(|leaf| leaf.len <= 1 && leaf.count.is_none())
}

/// The bytes of one `std::vector` entry's items, after checking its 10-byte header.
fn vector_items<'a>(branch: &Branch, kind: Kind, entry: &'a [u8]) -> Result<&'a [u8]> {
    let wrong = || Error::format(0, format!("branch {}: a std::vector entry does not hold what its header says", branch.name));
    let head = entry.get(..10).ok_or_else(wrong)?;
    let count = u32::from_be_bytes(head[..4].try_into().unwrap());
    let n = i32::from_be_bytes(head[6..10].try_into().unwrap());
    let items = usize::try_from(n).ok().and_then(|n| n.checked_mul(kind.size())).ok_or_else(wrong)?;
    if count & BYTE_COUNT_MASK == 0 || ((count & !BYTE_COUNT_MASK) as usize) != items + 6 || entry.len() != 10 + items {
        return Err(wrong());
    }
    Ok(&entry[10..])
}

/// Append big-endian values as little-endian bytes.
fn little(out: &mut Vec<u8>, big: &[u8], width: usize) {
    let at = out.len();
    out.extend_from_slice(big);
    if width > 1 {
        out[at..].chunks_exact_mut(width).for_each(<[u8]>::reverse);
    }
}

/// Where each entry of a basket lies in its data, the whole offset table read once: the bulk form of
/// `Basket::entry_bounds`, with its checks.
fn bounds(branch: &Branch, basket: &Basket) -> Result<Vec<(usize, usize)>> {
    let at = basket.key.seek_key;
    let entries = usize::try_from(basket.nev_buf).map_err(|_| Error::format(at, format!("negative basket fNevBuf {}", basket.nev_buf)))?;
    let key_len = basket.key.key_len as usize;
    let border = usize::try_from(basket.last)
        .ok()
        .and_then(|last| last.checked_sub(key_len))
        .ok_or_else(|| Error::format(at, "basket fLast precedes its key"))?;
    if border > basket.data.len() {
        return Err(Error::format(at, format!("basket fLast {} beyond {} data bytes", basket.last, basket.data.len())));
    }
    if branch.entry_offset_len <= 0 {
        let size = border / entries.max(1);
        if size * entries.max(1) != border {
            return Err(Error::format(at, format!("fixed-size basket of {border} bytes is not divisible by {entries} entries")));
        }
        return Ok((0..entries).map(|i| (i * size, (i + 1) * size)).collect());
    }
    // ROOT writes fNevBuf + 1 slots and leaves the last unfilled; the final entry ends at fLast.
    let table_end = entries
        .checked_mul(4)
        .and_then(|n| n.checked_add(4))
        .and_then(|n| border.checked_add(n))
        .ok_or_else(|| Error::format(at, "basket entry offset table size overflows"))?;
    let table = basket.data.get(border..table_end).ok_or_else(|| Error::format(at, "basket entry offset table is cut short"))?;
    let n = i32::from_be_bytes(table[..4].try_into().unwrap());
    if n < 0 || (n as usize) < entries {
        return Err(Error::format(at, format!("entry offset table has {n} entries, basket holds {entries}")));
    }
    let offset = |i: usize| i32::from_be_bytes(table[4 + i * 4..8 + i * 4].try_into().unwrap()) as i64 - key_len as i64;
    (0..entries)
        .map(|i| {
            let (start, end) = (offset(i), if i + 1 < entries { offset(i + 1) } else { border as i64 });
            if start < 0 || start > end || end > border as i64 {
                return Err(Error::format(at, format!("entry offsets {start}..{end} outside basket data {border}")));
            }
            Ok((start as usize, end as usize))
        })
        .collect()
}

/// Select the baskets (on-disk and embedded) overlapping `first..last`.
fn select_baskets(branch: &Branch, first: i64, last: i64) -> Result<Vec<(&Branch, usize)>> {
    let baskets = branch.write_basket.max(0) as usize;
    if baskets > 0 && branch.basket_entry.len() < baskets + 1 {
        return Err(Error::format(0, format!("branch {}: its basket table is shorter than its baskets", branch.name)));
    }
    let kept = branch
        .embedded_baskets
        .iter()
        .filter(|b| b.nev_buf > 0)
        .map(|b| (b.index, b.first_entry, b.first_entry.saturating_add(i64::from(b.nev_buf))));
    Ok((0..baskets)
        .map(|i| (i, branch.basket_entry[i], branch.basket_entry[i + 1]))
        .chain(kept)
        .filter(|&(_, start, end)| start < last && end > first)
        .map(|(i, _, _)| (branch, i))
        .collect())
}

/// Local entry slice `from..to` of `basket` overlapping `first..last`.
fn basket_slice(branch: &Branch, basket: &Basket, first: i64, last: i64) -> Result<(usize, usize)> {
    let at = basket.key.seek_key;
    let start = basket.first_entry;
    let entries = i64::from(basket.nev_buf);
    if entries < 0 {
        return Err(Error::format(at, format!("branch {}: basket has negative fNevBuf {entries}", branch.name)));
    }
    let basket_end = start
        .checked_add(entries)
        .ok_or_else(|| Error::format(at, format!("branch {}: basket entry range starting at {start} overflows", branch.name)))?;
    let lo = first.max(start);
    let hi = last.min(basket_end);
    if lo > hi {
        return Err(Error::format(
            at,
            format!("branch {}: basket entry range {start}..{basket_end} does not overlap requested {first}..{last}", branch.name),
        ));
    }
    let from = usize::try_from(lo - start).map_err(|_| Error::format(at, "basket local start index overflow"))?;
    let to = usize::try_from(hi - start).map_err(|_| Error::format(at, "basket local end index overflow"))?;
    Ok((from, to))
}

/// Visit the raw serialized bytes of every entry in `first..last` in one coalesced basket pass.
pub(crate) fn for_each_entry_in_range<S: ByteSource>(
    file: &RootFile<S>,
    branch: &Branch,
    first: i64,
    last: i64,
    mut visit: impl FnMut(&[u8]) -> Result<()>,
) -> Result<()> {
    if first < 0 || first > last || last > branch.entries {
        return Err(Error::Unsupported(format!("branch {}: entries {first} to {last} are not in the branch", branch.name)));
    }
    if first == last {
        return Ok(());
    }
    let wanted = select_baskets(branch, first, last)?;
    let mut read = 0usize;
    for basket in file.read_baskets(&wanted)? {
        let at = basket.key.seek_key;
        let (from, to) = basket_slice(branch, &basket, first, last)?;
        let entry_bounds = bounds(branch, &basket)?;
        let selected = entry_bounds
            .get(from..to)
            .ok_or_else(|| Error::format(at, format!("branch {}: basket entry range {from}..{to} outside {} entries", branch.name, entry_bounds.len())))?;
        for &(start, end) in selected {
            let entry = basket
                .data
                .get(start..end)
                .ok_or_else(|| Error::format(at, format!("branch {}: entry slice {start}..{end} outside {} bytes", branch.name, basket.data.len())))?;
            visit(entry)?;
            read += 1;
        }
    }
    if read as i64 != last - first {
        if let Some(why) = &branch.kept_unread {
            return Err(Error::Unsupported(format!("branch {}: entries {first} to {last}: {why}", branch.name)));
        }
        return Err(Error::format(0, format!("branch {}: its baskets do not hold entries {first} to {last}", branch.name)));
    }
    Ok(())
}

/// Entries `from..to` (local to the basket) of one basket, appended to `values`.
fn take(branch: &Branch, basket: &Basket, from: usize, to: usize, pack: Option<FloatPack>, values: &mut Values) -> Result<()> {
    let at = basket.key.seek_key;
    let wire_width = pack.map_or_else(|| values.kind.size(), FloatPack::wire_size);
    let to_f64 = values.kind == Kind::F64;
    let nev_buf = usize::try_from(basket.nev_buf).map_err(|_| Error::format(at, format!("branch {}: negative basket fNevBuf {}", branch.name, basket.nev_buf)))?;
    if from > to || to > nev_buf {
        return Err(Error::format(at, format!("branch {}: basket slice {from}..{to} outside its {nev_buf} entries", branch.name)));
    }
    let Some(counts) = values.counts.as_mut() else {
        let border = usize::try_from(basket.last).ok().and_then(|last| last.checked_sub(basket.key.key_len as usize));
        let expected = nev_buf.checked_mul(wire_width);
        if expected.is_none() || border != expected || expected.is_some_and(|need| basket.data.len() < need) {
            return Err(Error::format(at, format!("branch {}: a basket does not hold one value per entry", branch.name)));
        }
        let byte_start = from.checked_mul(wire_width).ok_or_else(|| Error::format(at, "basket byte start overflow"))?;
        let byte_end = to.checked_mul(wire_width).ok_or_else(|| Error::format(at, "basket byte end overflow"))?;
        let slice = basket
            .data
            .get(byte_start..byte_end)
            .ok_or_else(|| Error::format(at, format!("branch {}: basket slice {byte_start}..{byte_end} outside {} bytes", branch.name, basket.data.len())))?;
        if let Some(p) = pack {
            p.decode_to_le(slice, to_f64, &mut values.bytes)?;
        } else {
            little(&mut values.bytes, slice, wire_width);
        }
        return Ok(());
    };
    let vector = layout(branch) == Layout::Vector;
    let entry_bounds = bounds(branch, basket)?;
    let selected = entry_bounds
        .get(from..to)
        .ok_or_else(|| Error::format(at, format!("branch {}: basket entry range {from}..{to} outside {} entries", branch.name, entry_bounds.len())))?;
    for &(start, end) in selected {
        let entry = basket
            .data
            .get(start..end)
            .ok_or_else(|| Error::format(at, format!("branch {}: entry slice {start}..{end} outside {} bytes", branch.name, basket.data.len())))?;
        let items = if vector { vector_items(branch, values.kind, entry)? } else { entry };
        if let Some(p) = pack {
            let n = p.decode_to_le(items, to_f64, &mut values.bytes)?;
            counts.push(n);
        } else {
            if !items.len().is_multiple_of(wire_width) {
                return Err(Error::format(at, format!("branch {}: an entry is not a whole number of values", branch.name)));
            }
            counts.push(items.len() / wire_width);
            little(&mut values.bytes, items, wire_width);
        }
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
    /// Entries `first..last` of a branch of numbers (including `Float16_t` and `Double32_t`),
    /// every basket they lie in read at once with coalesced requests (one kept in the branch record
    /// is in memory already). Refused as `columns::Kind::of` refuses a branch.
    pub fn read_range(&self, branch: &Branch, first: i64, last: i64) -> Result<Values> {
        let kind = Kind::of(branch)?;
        let pack = resolve_float_pack(self, branch)?;
        if first < 0 || first > last || last > branch.entries {
            return Err(Error::Unsupported(format!("branch {}: entries {first} to {last} are not in the branch", branch.name)));
        }
        let mut values = Values { kind, bytes: Vec::new(), counts: (!scalar(branch)).then(Vec::new) };
        if first == last {
            return Ok(values);
        }
        let wanted = select_baskets(branch, first, last)?;
        for basket in self.read_baskets(&wanted)? {
            let (from, to) = basket_slice(branch, &basket, first, last)?;
            take(branch, &basket, from, to, pack, &mut values)?;
        }
        let read = values.counts.as_ref().map_or(values.bytes.len() / kind.size(), Vec::len);
        if read as i64 != last - first {
            if let Some(why) = &branch.kept_unread {
                return Err(Error::Unsupported(format!("branch {}: entries {first} to {last}: {why}", branch.name)));
            }
            return Err(Error::format(0, format!("branch {}: its baskets do not hold entries {first} to {last}", branch.name)));
        }
        Ok(values)
    }

    /// Entries `first..last` of multiple numeric branches (including `Float16_t` and `Double32_t`)
    /// in one coalesced pass.
    ///
    /// Validates every branch and range (`0 <= first <= last <= branch.entries`), selects all needed
    /// baskets across all requested branches, deduplicates identical on-disk basket spans into a
    /// single [`RootFile::read_baskets`] call (one coalesced I/O pass and one parallel decompression
    /// wave across all branches), and unpacks each branch's [`Values`] in exact input order.
    pub fn read_branches(&self, branches: &[&Branch], first: i64, last: i64) -> Result<Vec<Values>> {
        if branches.is_empty() {
            if first < 0 || first > last {
                return Err(Error::Unsupported(format!("entries {first} to {last} are not a valid range")));
            }
            return Ok(Vec::new());
        }

        struct BranchPlan<'a> {
            branch: &'a Branch,
            kind: Kind,
            pack: Option<FloatPack>,
            is_scalar: bool,
        }

        let mut plans = Vec::with_capacity(branches.len());
        for &branch in branches {
            let kind = Kind::of(branch)?;
            let pack = resolve_float_pack(self, branch)?;
            if first < 0 || first > last || last > branch.entries {
                return Err(Error::Unsupported(format!(
                    "branch {}: entries {first} to {last} are not in the branch",
                    branch.name
                )));
            }
            plans.push(BranchPlan { branch, kind, pack, is_scalar: scalar(branch) });
        }

        if first == last {
            return Ok(plans
                .into_iter()
                .map(|p| Values { kind: p.kind, bytes: Vec::new(), counts: (!p.is_scalar).then(Vec::new) })
                .collect());
        }

        enum BasketRef<'a> {
            Embedded(&'a Basket),
            Disk(usize),
        }

        let mut seen_disk: HashMap<(&str, usize, i64, i32, i64), usize> = HashMap::new();
        let mut unique_disk: Vec<(&Branch, usize)> = Vec::new();
        let mut per_branch_refs: Vec<Vec<BasketRef<'_>>> = Vec::with_capacity(plans.len());

        for plan in &plans {
            let wanted = select_baskets(plan.branch, first, last)?;
            let mut refs = Vec::with_capacity(wanted.len());
            for (branch, basket_idx) in wanted {
                if let Some(emb) = branch.embedded(basket_idx) {
                    refs.push(BasketRef::Embedded(emb.as_ref()));
                } else {
                    let seek = *branch.basket_seek.get(basket_idx).unwrap_or(&0);
                    let nbytes = *branch.basket_bytes.get(basket_idx).unwrap_or(&0);
                    let first_entry = *branch.basket_entry.get(basket_idx).unwrap_or(&0);
                    let slot = if seek > 0 && nbytes > 0 {
                        let key = (branch.name.as_str(), basket_idx, seek, nbytes, first_entry);
                        if let Some(&existing) = seen_disk.get(&key) {
                            existing
                        } else {
                            let slot = unique_disk.len();
                            seen_disk.insert(key, slot);
                            unique_disk.push((branch, basket_idx));
                            slot
                        }
                    } else {
                        let slot = unique_disk.len();
                        unique_disk.push((branch, basket_idx));
                        slot
                    };
                    refs.push(BasketRef::Disk(slot));
                }
            }
            per_branch_refs.push(refs);
        }

        let disk_baskets = if unique_disk.is_empty() { Vec::new() } else { self.read_baskets(&unique_disk)? };

        let total_inflated: usize = per_branch_refs
            .iter()
            .flat_map(|refs| refs.iter())
            .map(|r| match r {
                BasketRef::Embedded(b) => b.data.len(),
                BasketRef::Disk(slot) => disk_baskets[*slot].data.len(),
            })
            .fold(0usize, usize::saturating_add);

        let work: Vec<(BranchPlan<'_>, Vec<BasketRef<'_>>)> = plans.into_iter().zip(per_branch_refs).collect();
        crate::parallel::try_map_indexed(self.decompression_threads(), total_inflated, work, |_, (plan, refs)| {
            let mut values = Values {
                kind: plan.kind,
                bytes: Vec::new(),
                counts: (!plan.is_scalar).then(Vec::new),
            };
            for r in refs {
                let basket = match r {
                    BasketRef::Embedded(b) => b,
                    BasketRef::Disk(slot) => &disk_baskets[slot],
                };
                let (from, to) = basket_slice(plan.branch, basket, first, last)?;
                take(plan.branch, basket, from, to, plan.pack, &mut values)?;
            }
            let read = values.counts.as_ref().map_or(values.bytes.len() / plan.kind.size(), Vec::len);
            if read as i64 != last - first {
                if let Some(why) = &plan.branch.kept_unread {
                    return Err(Error::Unsupported(format!(
                        "branch {}: entries {first} to {last}: {why}",
                        plan.branch.name
                    )));
                }
                return Err(Error::format(
                    0,
                    format!("branch {}: its baskets do not hold entries {first} to {last}", plan.branch.name),
                ));
            }
            Ok(values)
        })
    }

    /// One entry of an unsplit nested numeric `std::vector<...<T>...>` branch (`depth >= 2`).
    pub fn read_nested_values(&self, branch: &Branch, entry: i64) -> Result<NestedValues> {
        let (kind, depth) = require_nested_vector(branch)?;
        let bytes = self.read_entry(branch, entry)?;
        crate::columns::nested_vector_values(kind, depth, &bytes)
    }

    /// Entries `first..last` of an unsplit nested numeric `std::vector<...<T>...>` branch
    /// (`depth >= 2`), reading every needed basket in one coalesced pass.
    pub fn read_nested_range(&self, branch: &Branch, first: i64, last: i64) -> Result<NestedValues> {
        let (kind, depth) = require_nested_vector(branch)?;
        let mut out = NestedValues::empty(kind, depth);
        for_each_entry_in_range(self, branch, first, last, |bytes| append_nested_vector_entry(kind, depth, bytes, &mut out))?;
        Ok(out)
    }
}
