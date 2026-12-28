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
    append_nested_vector_entry, fixed_leaf_layout, layout, nested_vector_info,
    nested_vector_too_deep, resolve_float_pack, Kind, Layout, LeafLayout, MAX_VECTOR_DEPTH,
};
use crate::cursor::BYTE_COUNT_MASK;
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
    Ok(bytes
        .chunks_exact(2)
        .map(|c| i16::from_le_bytes([c[0], c[1]]))
        .collect())
}

fn le_u16(kind: Kind, bytes: &[u8]) -> Result<Vec<u16>> {
    expect_kind(kind, Kind::U16, bytes)?;
    Ok(bytes
        .chunks_exact(2)
        .map(|c| u16::from_le_bytes([c[0], c[1]]))
        .collect())
}

fn le_i32(kind: Kind, bytes: &[u8]) -> Result<Vec<i32>> {
    expect_kind(kind, Kind::I32, bytes)?;
    Ok(bytes
        .chunks_exact(4)
        .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect())
}

fn le_u32(kind: Kind, bytes: &[u8]) -> Result<Vec<u32>> {
    expect_kind(kind, Kind::U32, bytes)?;
    Ok(bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect())
}

fn le_i64(kind: Kind, bytes: &[u8]) -> Result<Vec<i64>> {
    expect_kind(kind, Kind::I64, bytes)?;
    Ok(bytes
        .chunks_exact(8)
        .map(|c| i64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]))
        .collect())
}

fn le_u64(kind: Kind, bytes: &[u8]) -> Result<Vec<u64>> {
    expect_kind(kind, Kind::U64, bytes)?;
    Ok(bytes
        .chunks_exact(8)
        .map(|c| u64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]))
        .collect())
}

fn le_f32(kind: Kind, bytes: &[u8]) -> Result<Vec<f32>> {
    expect_kind(kind, Kind::F32, bytes)?;
    Ok(bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect())
}

fn le_f64(kind: Kind, bytes: &[u8]) -> Result<Vec<f64>> {
    expect_kind(kind, Kind::F64, bytes)?;
    Ok(bytes
        .chunks_exact(8)
        .map(|c| f64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]))
        .collect())
}

fn le_f64_lossy(kind: Kind, bytes: &[u8]) -> Vec<f64> {
    match kind {
        Kind::Bool => bytes
            .iter()
            .map(|&b| if b != 0 { 1.0 } else { 0.0 })
            .collect(),
        Kind::U8 => bytes.iter().map(|&b| b as f64).collect(),
        Kind::I8 => bytes.iter().map(|&b| b as i8 as f64).collect(),
        Kind::I16 => bytes
            .chunks_exact(2)
            .map(|c| i16::from_le_bytes([c[0], c[1]]) as f64)
            .collect(),
        Kind::U16 => bytes
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]) as f64)
            .collect(),
        Kind::I32 => bytes
            .chunks_exact(4)
            .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]) as f64)
            .collect(),
        Kind::U32 => bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]) as f64)
            .collect(),
        Kind::I64 => bytes
            .chunks_exact(8)
            .map(|c| i64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]) as f64)
            .collect(),
        Kind::U64 => bytes
            .chunks_exact(8)
            .map(|c| u64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]) as f64)
            .collect(),
        Kind::F32 => bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]) as f64)
            .collect(),
        Kind::F64 => bytes
            .chunks_exact(8)
            .map(|c| f64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]))
            .collect(),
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

    fn decode_jagged<T>(&self, expected: Kind, decode: impl Fn(&[u8]) -> T) -> Result<Vec<Vec<T>>> {
        expect_kind(self.kind, expected, &self.bytes)?;
        let width = expected.size();
        let flat_len = self.bytes.len() / width;
        if let Some(counts) = &self.counts {
            let total = counts
                .iter()
                .try_fold(0usize, |acc, &c| acc.checked_add(c))
                .ok_or_else(|| Error::format(0, "jagged Values counts overflow"))?;
            if total != flat_len {
                return Err(Error::format(
                    0,
                    format!(
                        "jagged Values counts sum to {total}, but buffer holds {flat_len} values"
                    ),
                ));
            }
            let mut out = Vec::with_capacity(counts.len());
            let mut byte_pos = 0usize;
            for &count in counts {
                let end = byte_pos + count * width;
                let entry_bytes = &self.bytes[byte_pos..end];
                out.push(entry_bytes.chunks_exact(width).map(&decode).collect());
                byte_pos = end;
            }
            Ok(out)
        } else {
            Ok(self
                .bytes
                .chunks_exact(width)
                .map(|c| vec![decode(c)])
                .collect())
        }
    }

    pub fn jagged_f64(&self) -> Result<Vec<Vec<f64>>> {
        self.decode_jagged(Kind::F64, |c| {
            f64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]])
        })
    }

    pub fn jagged_f32(&self) -> Result<Vec<Vec<f32>>> {
        self.decode_jagged(Kind::F32, |c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
    }

    pub fn jagged_i32(&self) -> Result<Vec<Vec<i32>>> {
        self.decode_jagged(Kind::I32, |c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
    }

    pub fn jagged_u32(&self) -> Result<Vec<Vec<u32>>> {
        self.decode_jagged(Kind::U32, |c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
    }

    pub fn jagged_i64(&self) -> Result<Vec<Vec<i64>>> {
        self.decode_jagged(Kind::I64, |c| {
            i64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]])
        })
    }

    pub fn jagged_u64(&self) -> Result<Vec<Vec<u64>>> {
        self.decode_jagged(Kind::U64, |c| {
            u64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]])
        })
    }

    pub fn jagged_bool(&self) -> Result<Vec<Vec<bool>>> {
        self.decode_jagged(Kind::Bool, |c| c[0] != 0)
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
    let split_member = branch.kind == "TBranchElement" && matches!(branch.element_type, 31 | 41);
    !split_member
        && layout(branch) != Layout::Vector
        && branch
            .leaves
            .iter()
            .all(|leaf| leaf.len <= 1 && leaf.count.is_none())
}

/// The bytes of one `std::vector` entry's items, after checking its 10-byte header.
fn vector_items<'a>(branch: &Branch, kind: Kind, entry: &'a [u8]) -> Result<&'a [u8]> {
    let wrong = || {
        Error::format(
            0,
            format!(
                "branch {}: a std::vector entry does not hold what its header says",
                branch.name
            ),
        )
    };
    let head = entry.get(..10).ok_or_else(wrong)?;
    let count = u32::from_be_bytes(head[..4].try_into().unwrap());
    let n = i32::from_be_bytes(head[6..10].try_into().unwrap());
    let items = usize::try_from(n)
        .ok()
        .and_then(|n| n.checked_mul(kind.size()))
        .ok_or_else(wrong)?;
    let expected_bc = items.checked_add(6).ok_or_else(wrong)?;
    let expected_len = items.checked_add(10).ok_or_else(wrong)?;
    if count & BYTE_COUNT_MASK == 0
        || ((count & !BYTE_COUNT_MASK) as usize) != expected_bc
        || entry.len() != expected_len
    {
        return Err(wrong());
    }
    Ok(&entry[10..])
}

/// Byte-swap big-endian values in place to little-endian, specialized for 2/4/8-byte widths so
/// LLVM auto-vectorizes the swap.
#[inline]
fn swap_endian_in_place(bytes: &mut [u8], width: usize) {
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

/// Append big-endian values as little-endian bytes.
fn little(out: &mut Vec<u8>, big: &[u8], width: usize) {
    let at = out.len();
    out.extend_from_slice(big);
    swap_endian_in_place(&mut out[at..], width);
}

/// Where each entry of a basket lies in its data, the whole offset table read once: the bulk form of
/// `Basket::entry_bounds`, with its checks.
fn bounds(branch: &Branch, basket: &Basket) -> Result<Vec<(usize, usize)>> {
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
        if entries == 0 {
            return if border == 0 {
                Ok(Vec::new())
            } else {
                Err(Error::format(
                    at,
                    format!("fixed-size basket of {border} bytes holds 0 entries"),
                ))
            };
        }
        let size = border / entries;
        if size == 0 || size * entries != border {
            return Err(Error::format(
                at,
                format!(
                    "fixed-size basket of {border} bytes is not divisible by {entries} entries"
                ),
            ));
        }
        let mut out = Vec::with_capacity(entries);
        let mut start = 0usize;
        for _ in 0..entries {
            let end = start + size;
            out.push((start, end));
            start = end;
        }
        return Ok(out);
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
    let n = i32::from_be_bytes(table[..4].try_into().unwrap());
    if n < 0 || (n as usize) < entries {
        return Err(Error::format(
            at,
            format!("entry offset table has {n} entries, basket holds {entries}"),
        ));
    }
    if entries == 0 {
        return Ok(Vec::new());
    }
    let key_len_i64 = key_len as i64;
    let border_i64 = border as i64;
    let offsets = &table[4..];
    let mut out = Vec::with_capacity(entries);
    let mut start = i32::from_be_bytes(offsets[0..4].try_into().unwrap()) as i64 - key_len_i64;
    for i in 0..entries {
        let end = if i + 1 < entries {
            let at_off = (i + 1) * 4;
            i32::from_be_bytes(offsets[at_off..at_off + 4].try_into().unwrap()) as i64 - key_len_i64
        } else {
            border_i64
        };
        if start < 0 || start > end || end > border_i64 {
            return Err(Error::format(
                at,
                format!("entry offsets {start}..{end} outside basket data {border}"),
            ));
        }
        out.push((start as usize, end as usize));
        start = end;
    }
    Ok(out)
}

/// Whether `branch.basket_entry[..=write_basket]` is monotonically non-decreasing.
fn is_monotonic_baskets(branch: &Branch) -> bool {
    let baskets = branch.write_basket.max(0) as usize;
    if baskets == 0 {
        return true;
    }
    branch.basket_entry.len() > baskets && branch.basket_entry[..=baskets].is_sorted()
}

/// Select the baskets (on-disk and embedded) overlapping `first..last`, using O(log N) binary
/// search (`partition_point`) when `monotonic` is `true` and falling back to linear scan otherwise.
fn select_baskets_with_monotonic(
    branch: &Branch,
    monotonic: bool,
    first: i64,
    last: i64,
) -> Result<Vec<(&Branch, usize)>> {
    let baskets = branch.write_basket.max(0) as usize;
    if baskets > 0 && branch.basket_entry.len() < baskets + 1 {
        return Err(Error::format(
            0,
            format!(
                "branch {}: its basket table is shorter than its baskets",
                branch.name
            ),
        ));
    }
    let mut out = Vec::new();
    if baskets > 0 && first < last {
        let entries = &branch.basket_entry[..=baskets];
        if monotonic {
            let lo = entries[1..=baskets].partition_point(|&end| end <= first);
            let hi = entries[..baskets].partition_point(|&start| start < last);
            if lo < hi {
                out.reserve(hi - lo + branch.embedded_baskets.len());
                for i in lo..hi {
                    out.push((branch, i));
                }
            }
        } else {
            for i in 0..baskets {
                if entries[i] < last && entries[i + 1] > first {
                    out.push((branch, i));
                }
            }
        }
    }
    for b in &branch.embedded_baskets {
        if b.nev_buf > 0 {
            let start = b.first_entry;
            let end = start.saturating_add(i64::from(b.nev_buf));
            if start < last && end > first {
                out.push((branch, b.index));
            }
        }
    }
    Ok(out)
}

/// Select the baskets (on-disk and embedded) overlapping `first..last`.
fn select_baskets(branch: &Branch, first: i64, last: i64) -> Result<Vec<(&Branch, usize)>> {
    let baskets = branch.write_basket.max(0) as usize;
    if baskets > 0 && branch.basket_entry.len() < baskets + 1 {
        return Err(Error::format(
            0,
            format!(
                "branch {}: its basket table is shorter than its baskets",
                branch.name
            ),
        ));
    }
    let monotonic = baskets > 32 && branch.basket_entry[..=baskets].is_sorted();
    select_baskets_with_monotonic(branch, monotonic, first, last)
}

/// Local entry slice `from..to` of `basket` overlapping `first..last`.
fn basket_slice(branch: &Branch, basket: &Basket, first: i64, last: i64) -> Result<(usize, usize)> {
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
    Ok((from, to))
}

/// Load `wanted` baskets for entries `first..last`, reusing cached boundary baskets and zero-copy
/// coalesced `SpanBytes` slices. Newly read baskets that are only partially covered by `first..last`
/// (`from > 0 || to < nev_buf`) are inserted into `file.baskets` (when within `MAX_BASKET_CACHE_BYTES`);
/// fully covered baskets stream straight through without churning the LRU cache.
fn fetch_baskets_for_range<S: ByteSource>(
    file: &RootFile<S>,
    wanted: &[(&Branch, usize)],
    first: i64,
    last: i64,
) -> Result<Vec<Arc<Basket>>> {
    enum Slot {
        Ready(Arc<Basket>),
        Disk(usize),
    }

    let mut seen_disk: HashMap<(&str, usize, i64, i32, i64), usize> = HashMap::new();
    let mut unique_disk: Vec<(&Branch, usize, u64)> = Vec::new();
    let mut spans: Vec<(u64, u64)> = Vec::new();
    let mut slots: Vec<Slot> = Vec::with_capacity(wanted.len());

    for &(branch, index) in wanted {
        if let Some(emb) = branch.embedded(index) {
            slots.push(Slot::Ready(Arc::clone(emb)));
            continue;
        }
        let seek = *branch.basket_seek.get(index).unwrap_or(&0);
        let nbytes = *branch.basket_bytes.get(index).unwrap_or(&0);
        if seek <= 0 || nbytes <= 0 {
            return Err(Error::Unsupported(format!(
                "basket {index} of {} has no on-disk location",
                branch.name
            )));
        }
        let first_entry = *branch.basket_entry.get(index).unwrap_or(&0);
        let end_entry = *branch.basket_entry.get(index + 1).unwrap_or(&first_entry);
        let is_partial = first_entry < first || end_entry > last;
        let position = seek as u64;
        if is_partial || file.baskets.contains(position) {
            if let Some(hit) = file.baskets.get(position) {
                if hit.key.name == branch.name
                    && hit.key.nbytes == nbytes as u32
                    && hit.index == index
                    && hit.first_entry == first_entry
                {
                    slots.push(Slot::Ready(hit));
                    continue;
                }
            }
        }
        let key = (branch.name.as_str(), index, seek, nbytes, first_entry);
        let disk_slot = match seen_disk.get(&key) {
            Some(&existing) => existing,
            None => {
                let s = unique_disk.len();
                seen_disk.insert(key, s);
                unique_disk.push((branch, index, position));
                spans.push((position, nbytes as u64));
                s
            }
        };
        slots.push(Slot::Disk(disk_slot));
    }

    let disk_baskets: Vec<Arc<Basket>> = if unique_disk.is_empty() {
        Vec::new()
    } else {
        let raws = file.read_span_slices(&spans)?;
        let total_bytes: usize = raws
            .iter()
            .map(|r| r.len())
            .fold(0usize, usize::saturating_add);
        let items: Vec<(&Branch, usize, u64, crate::file::SpanBytes)> = unique_disk
            .into_iter()
            .zip(raws)
            .map(|((branch, index, position), raw)| (branch, index, position, raw))
            .collect();
        let decoded = crate::parallel::try_map_indexed(
            file.decompression_threads(),
            total_bytes,
            items,
            |_, (branch, index, position, raw)| -> Result<_> {
                let basket = Arc::new(crate::tree::parse_basket_raw(branch, index, &raw)?);
                Ok((branch, position, basket))
            },
        )?;
        let mut out = Vec::with_capacity(decoded.len());
        for (branch, position, basket) in decoded {
            if let Ok((from, to)) = basket_slice(branch, &basket, first, last) {
                let nev_buf = basket.nev_buf.max(0) as usize;
                if (from > 0 || to < nev_buf)
                    && basket.data.len() <= crate::tree::MAX_BASKET_CACHE_BYTES
                {
                    file.baskets.insert(position, Arc::clone(&basket));
                }
            }
            out.push(basket);
        }
        out
    };

    Ok(slots
        .into_iter()
        .map(|slot| match slot {
            Slot::Ready(b) => b,
            Slot::Disk(i) => Arc::clone(&disk_baskets[i]),
        })
        .collect())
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
        return Ok(());
    }
    let wanted = select_baskets(branch, first, last)?;
    let mut read = 0usize;
    for basket in fetch_baskets_for_range(file, &wanted, first, last)? {
        let at = basket.key.seek_key;
        let (from, to) = basket_slice(branch, &basket, first, last)?;
        let entry_bounds = bounds(branch, &basket)?;
        let selected = entry_bounds.get(from..to).ok_or_else(|| {
            Error::format(
                at,
                format!(
                    "branch {}: basket entry range {from}..{to} outside {} entries",
                    branch.name,
                    entry_bounds.len()
                ),
            )
        })?;
        for &(start, end) in selected {
            let entry = basket.data.get(start..end).ok_or_else(|| {
                Error::format(
                    at,
                    format!(
                        "branch {}: entry slice {start}..{end} outside {} bytes",
                        branch.name,
                        basket.data.len()
                    ),
                )
            })?;
            visit(entry)?;
            read += 1;
        }
    }
    if read as i64 != last - first {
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
    Ok(())
}

/// Entries `from..to` (local to the basket) of one basket, appended to `values`.
fn take(
    branch: &Branch,
    basket: &Basket,
    from: usize,
    to: usize,
    pack: Option<FloatPack>,
    values: &mut Values,
) -> Result<()> {
    let at = basket.key.seek_key;
    let wire_width = pack.map_or_else(|| values.kind.size(), FloatPack::wire_size);
    let to_f64 = values.kind == Kind::F64;
    let nev_buf = usize::try_from(basket.nev_buf).map_err(|_| {
        Error::format(
            at,
            format!(
                "branch {}: negative basket fNevBuf {}",
                branch.name, basket.nev_buf
            ),
        )
    })?;
    if from > to || to > nev_buf {
        return Err(Error::format(
            at,
            format!(
                "branch {}: basket slice {from}..{to} outside its {nev_buf} entries",
                branch.name
            ),
        ));
    }
    if values.counts.is_none() && branch.entry_offset_len <= 0 {
        let border = usize::try_from(basket.last)
            .ok()
            .and_then(|last| last.checked_sub(basket.key.key_len as usize));
        let expected = nev_buf.checked_mul(wire_width);
        if expected.is_none()
            || border != expected
            || expected.is_some_and(|need| basket.data.len() < need)
        {
            return Err(Error::format(
                at,
                format!(
                    "branch {}: a basket does not hold one value per entry",
                    branch.name
                ),
            ));
        }
        let byte_start = from
            .checked_mul(wire_width)
            .ok_or_else(|| Error::format(at, "basket byte start overflow"))?;
        let byte_end = to
            .checked_mul(wire_width)
            .ok_or_else(|| Error::format(at, "basket byte end overflow"))?;
        let slice = basket.data.get(byte_start..byte_end).ok_or_else(|| {
            Error::format(
                at,
                format!(
                    "branch {}: basket slice {byte_start}..{byte_end} outside {} bytes",
                    branch.name,
                    basket.data.len()
                ),
            )
        })?;
        if let Some(p) = pack {
            p.decode_to_le(slice, to_f64, &mut values.bytes)?;
        } else {
            little(&mut values.bytes, slice, wire_width);
        }
        return Ok(());
    }
    let vector = layout(branch) == Layout::Vector;
    let entry_bounds = bounds(branch, basket)?;
    let selected = entry_bounds.get(from..to).ok_or_else(|| {
        Error::format(
            at,
            format!(
                "branch {}: basket entry range {from}..{to} outside {} entries",
                branch.name,
                entry_bounds.len()
            ),
        )
    })?;
    if selected.is_empty() {
        return Ok(());
    }
    // Contiguous fast path for plain jagged / fixed-array / offset-table scalar entries without FloatPack:
    // validate per-entry lengths and record counts, then copy & byte-swap the whole contiguous slice once.
    if !vector && pack.is_none() {
        let run_start = selected[0].0;
        let run_end = selected[selected.len() - 1].1;
        let _run_len = run_end.checked_sub(run_start).ok_or_else(|| {
            Error::format(
                at,
                format!(
                    "branch {}: non-monotonic entry offsets {run_start}..{run_end}",
                    branch.name
                ),
            )
        })?;
        let slice = basket.data.get(run_start..run_end).ok_or_else(|| {
            Error::format(
                at,
                format!(
                    "branch {}: entry slice {run_start}..{run_end} outside {} bytes",
                    branch.name,
                    basket.data.len()
                ),
            )
        })?;
        if let Some(counts) = values.counts.as_mut() {
            counts.reserve(selected.len());
        }
        let mut prev = run_start;
        for &(start, end) in selected {
            let entry_len = end
                .checked_sub(start)
                .filter(|_| start == prev)
                .ok_or_else(|| {
                    Error::format(
                        at,
                        format!(
                            "branch {}: non-contiguous entry offsets {start}..{end}",
                            branch.name
                        ),
                    )
                })?;
            if !entry_len.is_multiple_of(wire_width) {
                return Err(Error::format(
                    at,
                    format!(
                        "branch {}: an entry is not a whole number of values",
                        branch.name
                    ),
                ));
            }
            let n = entry_len / wire_width;
            if let Some(counts) = values.counts.as_mut() {
                counts.push(n);
            } else if n != 1 {
                return Err(Error::format(
                    at,
                    format!(
                        "branch {}: scalar entry holds {n} values, expected 1",
                        branch.name
                    ),
                ));
            }
            prev = end;
        }
        little(&mut values.bytes, slice, wire_width);
        return Ok(());
    }
    // Fast path for unsplit std::vector<T> without FloatPack: reserve exact item bytes without zero-filling,
    // copy each entry's items via extend_from_slice, then perform one bulk SIMD-friendly byte-swap.
    if vector && pack.is_none() {
        let run_start = selected[0].0;
        let run_end = selected[selected.len() - 1].1;
        if let Some(exact) = run_end
            .checked_sub(run_start)
            .and_then(|span| span.checked_sub(selected.len().saturating_mul(10)))
        {
            values.bytes.reserve(exact);
        }
        if let Some(counts) = values.counts.as_mut() {
            counts.reserve(selected.len());
        }
        let base = values.bytes.len();
        for &(start, end) in selected {
            let entry = basket.data.get(start..end).ok_or_else(|| {
                Error::format(
                    at,
                    format!(
                        "branch {}: entry slice {start}..{end} outside {} bytes",
                        branch.name,
                        basket.data.len()
                    ),
                )
            })?;
            let items = vector_items(branch, values.kind, entry)?;
            if !items.len().is_multiple_of(wire_width) {
                return Err(Error::format(
                    at,
                    format!(
                        "branch {}: an entry is not a whole number of values",
                        branch.name
                    ),
                ));
            }
            let n = items.len() / wire_width;
            if let Some(counts) = values.counts.as_mut() {
                counts.push(n);
            } else if n != 1 {
                return Err(Error::format(
                    at,
                    format!(
                        "branch {}: scalar entry holds {n} values, expected 1",
                        branch.name
                    ),
                ));
            }
            values.bytes.extend_from_slice(items);
        }
        swap_endian_in_place(&mut values.bytes[base..], wire_width);
        return Ok(());
    }
    for &(start, end) in selected {
        let entry = basket.data.get(start..end).ok_or_else(|| {
            Error::format(
                at,
                format!(
                    "branch {}: entry slice {start}..{end} outside {} bytes",
                    branch.name,
                    basket.data.len()
                ),
            )
        })?;
        let items = if vector {
            vector_items(branch, values.kind, entry)?
        } else {
            entry
        };
        let p = pack.expect("non-pack paths handled above");
        let n = p.decode_to_le(items, to_f64, &mut values.bytes)?;
        if let Some(counts) = values.counts.as_mut() {
            counts.push(n);
        } else if n != 1 {
            return Err(Error::format(
                at,
                format!(
                    "branch {}: scalar entry holds {n} values, expected 1",
                    branch.name
                ),
            ));
        }
    }
    Ok(())
}

/// Extract leaf slice `[ll.byte_offset .. ll.byte_offset + ll.byte_len]` for local entries
/// `from..to` of a multi-leaf fixed-stride basket into `values`.
fn take_leaf_slice(
    branch: &Branch,
    basket: &Basket,
    from: usize,
    to: usize,
    ll: LeafLayout,
    values: &mut Values,
) -> Result<()> {
    let at = basket.key.seek_key;
    let nev_buf = usize::try_from(basket.nev_buf).map_err(|_| {
        Error::format(
            at,
            format!(
                "branch {}: negative basket fNevBuf {}",
                branch.name, basket.nev_buf
            ),
        )
    })?;
    if from > to || to > nev_buf {
        return Err(Error::format(
            at,
            format!(
                "branch {}: basket slice {from}..{to} outside its {nev_buf} entries",
                branch.name
            ),
        ));
    }
    let count = to - from;
    if count == 0 {
        return Ok(());
    }
    let out_bytes = count.checked_mul(ll.byte_len).ok_or_else(|| {
        Error::format(
            at,
            format!("branch {}: leaf byte count overflows", branch.name),
        )
    })?;
    let elem_width = ll.kind.size();

    if branch.entry_offset_len <= 0 {
        let border = usize::try_from(basket.last)
            .ok()
            .and_then(|last| last.checked_sub(basket.key.key_len as usize));
        let expected = nev_buf.checked_mul(ll.entry_stride);
        if expected.is_none()
            || border != expected
            || expected.is_some_and(|need| basket.data.len() < need)
        {
            return Err(Error::format(
                at,
                format!(
                    "branch {}: fixed-stride leaf-list basket does not match stride {} for {nev_buf} entries",
                    branch.name, ll.entry_stride
                ),
            ));
        }
        let base = values.bytes.len();
        values.bytes.reserve(out_bytes);
        for e in from..to {
            let entry_start = e
                .checked_mul(ll.entry_stride)
                .ok_or_else(|| Error::format(at, "leaf-list entry offset overflow"))?;
            let slice_start = entry_start + ll.byte_offset;
            let slice_end = slice_start + ll.byte_len;
            values
                .bytes
                .extend_from_slice(&basket.data[slice_start..slice_end]);
        }
        swap_endian_in_place(&mut values.bytes[base..], elem_width);
        if let Some(counts) = values.counts.as_mut() {
            counts.extend(std::iter::repeat_n(ll.len, count));
        }
        return Ok(());
    }

    let entry_bounds = bounds(branch, basket)?;
    let selected = entry_bounds.get(from..to).ok_or_else(|| {
        Error::format(
            at,
            format!(
                "branch {}: basket entry range {from}..{to} outside {} entries",
                branch.name,
                entry_bounds.len()
            ),
        )
    })?;
    let base = values.bytes.len();
    values.bytes.reserve(out_bytes);
    for &(start, end) in selected {
        let entry_len = end.saturating_sub(start);
        if entry_len != ll.entry_stride {
            return Err(Error::format(
                at,
                format!(
                    "branch {}: leaf-list entry holds {entry_len} bytes, expected stride {}",
                    branch.name, ll.entry_stride
                ),
            ));
        }
        let slice_start = start + ll.byte_offset;
        let slice_end = slice_start + ll.byte_len;
        let slice = basket.data.get(slice_start..slice_end).ok_or_else(|| {
            Error::format(
                at,
                format!(
                    "branch {}: leaf slice {slice_start}..{slice_end} outside {} bytes",
                    branch.name,
                    basket.data.len()
                ),
            )
        })?;
        values.bytes.extend_from_slice(slice);
    }
    swap_endian_in_place(&mut values.bytes[base..], elem_width);
    if let Some(counts) = values.counts.as_mut() {
        counts.extend(std::iter::repeat_n(ll.len, count));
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
        let ll = fixed_leaf_layout(branch, leaf)?;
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
        let mut values = Values {
            kind: ll.kind,
            bytes: Vec::new(),
            counts: (ll.len > 1).then(Vec::new),
        };
        if first == last {
            return Ok(values);
        }
        let wanted = select_baskets(branch, first, last)?;
        for basket in fetch_baskets_for_range(self, &wanted, first, last)? {
            let (from, to) = basket_slice(branch, &basket, first, last)?;
            take_leaf_slice(branch, &basket, from, to, ll, &mut values)?;
        }
        let read = values
            .counts
            .as_ref()
            .map_or(values.bytes.len() / ll.kind.size(), Vec::len);
        if read as i64 != last - first {
            if let Some(why) = &branch.kept_unread {
                return Err(Error::Unsupported(format!(
                    "branch {} leaf {}: entries {first} to {last}: {why}",
                    branch.name, leaf.name
                )));
            }
            return Err(Error::format(
                0,
                format!(
                    "branch {} leaf {}: its baskets do not hold entries {first} to {last}",
                    branch.name, leaf.name
                ),
            ));
        }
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
        let kind = Kind::of(branch)?;
        let pack = resolve_float_pack(self, branch)?;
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
        let mut values = Values {
            kind,
            bytes: Vec::new(),
            counts: (!scalar(branch)).then(Vec::new),
        };
        if first == last {
            return Ok(values);
        }
        let wanted = select_baskets(branch, first, last)?;
        for basket in fetch_baskets_for_range(self, &wanted, first, last)? {
            let (from, to) = basket_slice(branch, &basket, first, last)?;
            take(branch, &basket, from, to, pack, &mut values)?;
        }
        let read = values
            .counts
            .as_ref()
            .map_or(values.bytes.len() / kind.size(), Vec::len);
        if read as i64 != last - first {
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
        Ok(values)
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
        if branches.is_empty() {
            if first < 0 || first > last {
                return Err(Error::EntryOutOfRange {
                    entry: first,
                    entries: 0,
                });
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
            plans.push(BranchPlan {
                branch,
                kind,
                pack,
                is_scalar: scalar(branch),
            });
        }

        if first == last {
            return Ok(plans
                .into_iter()
                .map(|p| Values {
                    kind: p.kind,
                    bytes: Vec::new(),
                    counts: (!p.is_scalar).then(Vec::new),
                })
                .collect());
        }

        let mut all_wanted: Vec<(&Branch, usize)> = Vec::new();
        let mut branch_ranges: Vec<Range<usize>> = Vec::with_capacity(plans.len());
        for plan in &plans {
            let start = all_wanted.len();
            all_wanted.extend(select_baskets(plan.branch, first, last)?);
            branch_ranges.push(start..all_wanted.len());
        }

        let resolved = fetch_baskets_for_range(self, &all_wanted, first, last)?;
        let total_inflated: usize = resolved
            .iter()
            .map(|b| b.data.len())
            .fold(0usize, usize::saturating_add);

        let work: Vec<(BranchPlan<'_>, &[Arc<Basket>])> = plans
            .into_iter()
            .zip(branch_ranges)
            .map(|(plan, r)| (plan, &resolved[r]))
            .collect();
        crate::parallel::try_map_indexed(
            self.decompression_threads(),
            total_inflated,
            work,
            |_, (plan, baskets)| {
                let mut values = Values {
                    kind: plan.kind,
                    bytes: Vec::new(),
                    counts: (!plan.is_scalar).then(Vec::new),
                };
                for basket in baskets {
                    let (from, to) = basket_slice(plan.branch, basket, first, last)?;
                    take(plan.branch, basket, from, to, plan.pack, &mut values)?;
                }
                let read = values
                    .counts
                    .as_ref()
                    .map_or(values.bytes.len() / plan.kind.size(), Vec::len);
                if read as i64 != last - first {
                    if let Some(why) = &plan.branch.kept_unread {
                        return Err(Error::Unsupported(format!(
                            "branch {}: entries {first} to {last}: {why}",
                            plan.branch.name
                        )));
                    }
                    return Err(Error::format(
                        0,
                        format!(
                            "branch {}: its baskets do not hold entries {first} to {last}",
                            plan.branch.name
                        ),
                    ));
                }
                Ok(values)
            },
        )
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
        for_each_entry_in_range(self, branch, first, last, |bytes| {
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
        let state = BatchState::new_cluster(self, tree, branches, 0, tree.entries, min_entries)?;
        Ok(BranchBatches {
            file: self,
            tree,
            branches: branches.to_vec(),
            state,
        })
    }

    /// Like [`RootFile::iter_branches`], restricted to entry `range` (`range.start..range.end`).
    pub fn iter_branches_in_range<'a>(
        &'a self,
        tree: &'a Tree,
        branches: &[&'a Branch],
        range: Range<i64>,
        min_entries: i64,
    ) -> Result<BranchBatches<'a, S>> {
        let state =
            BatchState::new_cluster(self, tree, branches, range.start, range.end, min_entries)?;
        Ok(BranchBatches {
            file: self,
            tree,
            branches: branches.to_vec(),
            state,
        })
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
        let state = BatchState::new_fixed(self, tree, branches, 0, tree.entries, batch_size)?;
        Ok(BranchBatches {
            file: self,
            tree,
            branches: branches.to_vec(),
            state,
        })
    }
}

// ---------------------------------------------------------------------------
// Cluster-aligned / fixed-size multi-branch batch iteration (tail-basket reuse)

enum OwnedBatchSchedule {
    Cluster(ClusterState),
    Fixed {
        cursor: i64,
        end: i64,
        batch_size: i64,
    },
}

impl OwnedBatchSchedule {
    fn next_range(&mut self, tree: &Tree) -> Option<Range<i64>> {
        match self {
            OwnedBatchSchedule::Cluster(state) => state.next_range(tree),
            OwnedBatchSchedule::Fixed {
                cursor,
                end,
                batch_size,
            } => {
                if *cursor >= *end {
                    return None;
                }
                let start = *cursor;
                let next = start.saturating_add(*batch_size).min(*end);
                *cursor = next;
                Some(start..next)
            }
        }
    }
}

struct BranchTailState {
    kind: Kind,
    pack: Option<FloatPack>,
    is_scalar: bool,
    monotonic: bool,
    tail: Option<(usize, Arc<Basket>)>,
}

/// Borrow-free multi-branch streaming batch state shared by [`BranchBatches`] and
/// [`crate::chain::LazyTreeChain`].
pub(crate) struct BatchState {
    schedule: OwnedBatchSchedule,
    end: i64,
    tails: Vec<BranchTailState>,
    last_range: Option<Range<i64>>,
    baskets_fetched: u64,
    baskets_reused: u64,
    done: bool,
}

impl BatchState {
    pub(crate) fn new_cluster<S: ByteSource>(
        file: &RootFile<S>,
        tree: &Tree,
        branches: &[&Branch],
        first: i64,
        last: i64,
        min_entries: i64,
    ) -> Result<Self> {
        let tails = Self::validate_and_plan(file, tree, branches, first, last)?;
        Ok(BatchState {
            schedule: OwnedBatchSchedule::Cluster(ClusterState::new(first, last, min_entries)),
            end: last,
            tails,
            last_range: None,
            baskets_fetched: 0,
            baskets_reused: 0,
            done: first == last,
        })
    }

    pub(crate) fn new_fixed<S: ByteSource>(
        file: &RootFile<S>,
        tree: &Tree,
        branches: &[&Branch],
        first: i64,
        last: i64,
        batch_size: i64,
    ) -> Result<Self> {
        let tails = Self::validate_and_plan(file, tree, branches, first, last)?;
        Ok(BatchState {
            schedule: OwnedBatchSchedule::Fixed {
                cursor: first,
                end: last,
                batch_size: batch_size.max(1),
            },
            end: last,
            tails,
            last_range: None,
            baskets_fetched: 0,
            baskets_reused: 0,
            done: first == last,
        })
    }

    fn validate_and_plan<S: ByteSource>(
        file: &RootFile<S>,
        tree: &Tree,
        branches: &[&Branch],
        first: i64,
        last: i64,
    ) -> Result<Vec<BranchTailState>> {
        if tree.entries < 0 {
            return Err(Error::format(
                0,
                format!(
                    "tree {} reports negative entries {}",
                    tree.name, tree.entries
                ),
            ));
        }
        if first < 0 || first > last || last > tree.entries {
            let entry = if first < 0 || first > last {
                first
            } else {
                last
            };
            return Err(Error::EntryOutOfRange {
                entry,
                entries: tree.entries,
            });
        }
        let mut tails = Vec::with_capacity(branches.len());
        for &branch in branches {
            let kind = Kind::of(branch)?;
            let pack = resolve_float_pack(file, branch)?;
            if last > branch.entries {
                return Err(Error::EntryOutOfRange {
                    entry: last,
                    entries: branch.entries,
                });
            }
            tails.push(BranchTailState {
                kind,
                pack,
                is_scalar: scalar(branch),
                monotonic: is_monotonic_baskets(branch),
                tail: None,
            });
        }
        Ok(tails)
    }

    fn finish_with_error(&mut self, err: Error) -> Option<Result<(Range<i64>, Vec<Values>)>> {
        self.done = true;
        for t in &mut self.tails {
            t.tail = None;
        }
        Some(Err(err))
    }

    pub(crate) fn last_range(&self) -> Option<Range<i64>> {
        self.last_range.clone()
    }

    pub(crate) fn next_batch<S: ByteSource>(
        &mut self,
        file: &RootFile<S>,
        tree: &Tree,
        branches: &[&Branch],
    ) -> Option<Result<(Range<i64>, Vec<Values>)>> {
        if self.done {
            return None;
        }
        let range = match self.schedule.next_range(tree) {
            Some(r) => r,
            None => {
                self.done = true;
                for t in &mut self.tails {
                    t.tail = None;
                }
                return None;
            }
        };
        let (first, last) = (range.start, range.end);
        self.last_range = Some(range.clone());
        if branches.is_empty() {
            return Some(Ok((range, Vec::new())));
        }

        enum Slot {
            Ready(Arc<Basket>),
            Disk(usize),
        }

        let mut slots: Vec<Slot> = Vec::new();
        let mut branch_slot_ranges: Vec<Range<usize>> = Vec::with_capacity(branches.len());
        let mut seen_disk: HashMap<(&str, usize, i64, i32, i64), usize> = HashMap::new();
        let mut unique_disk: Vec<(&Branch, usize)> = Vec::new();
        let mut spans: Vec<(u64, u64)> = Vec::new();

        for (b_idx, &branch) in branches.iter().enumerate() {
            let slot_start = slots.len();
            let selected = match select_baskets_with_monotonic(
                branch,
                self.tails[b_idx].monotonic,
                first,
                last,
            ) {
                Ok(s) => s,
                Err(e) => return self.finish_with_error(e),
            };
            for (_, index) in selected {
                if let Some((tail_idx, ref basket)) = self.tails[b_idx].tail {
                    if tail_idx == index {
                        self.baskets_reused += 1;
                        slots.push(Slot::Ready(Arc::clone(basket)));
                        continue;
                    }
                }
                if let Some(emb) = branch.embedded(index) {
                    slots.push(Slot::Ready(Arc::clone(emb)));
                    continue;
                }
                let seek = *branch.basket_seek.get(index).unwrap_or(&0);
                let nbytes = *branch.basket_bytes.get(index).unwrap_or(&0);
                if seek <= 0 || nbytes <= 0 {
                    return self.finish_with_error(Error::Unsupported(format!(
                        "basket {index} of {} has no on-disk location",
                        branch.name
                    )));
                }
                let first_entry = *branch.basket_entry.get(index).unwrap_or(&0);
                let key = (branch.name.as_str(), index, seek, nbytes, first_entry);
                let disk_slot = match seen_disk.get(&key) {
                    Some(&existing) => existing,
                    None => {
                        let s = unique_disk.len();
                        seen_disk.insert(key, s);
                        unique_disk.push((branch, index));
                        spans.push((seek as u64, nbytes as u64));
                        s
                    }
                };
                slots.push(Slot::Disk(disk_slot));
            }
            branch_slot_ranges.push(slot_start..slots.len());
        }

        // Coalesce all needed non-tail baskets across all branches in one I/O + parallel decode wave.
        let disk_baskets: Vec<Arc<Basket>> = if unique_disk.is_empty() {
            Vec::new()
        } else {
            self.baskets_fetched += unique_disk.len() as u64;
            let raws = match file.read_span_slices(&spans) {
                Ok(r) => r,
                Err(e) => return self.finish_with_error(e),
            };
            let total_bytes: usize = raws
                .iter()
                .map(|r| r.len())
                .fold(0usize, usize::saturating_add);
            let items: Vec<(&Branch, usize, crate::file::SpanBytes)> = unique_disk
                .into_iter()
                .zip(raws)
                .map(|((branch, index), raw)| (branch, index, raw))
                .collect();
            match crate::parallel::try_map_indexed(
                file.decompression_threads(),
                total_bytes,
                items,
                |_, (branch, index, raw)| -> Result<Arc<Basket>> {
                    Ok(Arc::new(crate::tree::parse_basket_raw(
                        branch, index, &raw,
                    )?))
                },
            ) {
                Ok(b) => b,
                Err(e) => return self.finish_with_error(e),
            }
        };

        let resolved: Vec<Arc<Basket>> = slots
            .into_iter()
            .map(|slot| match slot {
                Slot::Ready(b) => b,
                Slot::Disk(i) => Arc::clone(&disk_baskets[i]),
            })
            .collect();

        // Update each branch's tail basket: retain the last basket only if unread entries remain
        // past `last` and before `self.end`, dropping finished baskets immediately.
        for (b_idx, slot_range) in branch_slot_ranges.iter().enumerate() {
            self.tails[b_idx].tail = if last < self.end {
                resolved[slot_range.clone()].last().and_then(|basket| {
                    let basket_end = basket.first_entry.saturating_add(i64::from(basket.nev_buf));
                    (basket_end > last).then(|| (basket.index, Arc::clone(basket)))
                })
            } else {
                None
            };
        }

        struct DecodeJob<'a> {
            branch: &'a Branch,
            kind: Kind,
            pack: Option<FloatPack>,
            is_scalar: bool,
            baskets: &'a [Arc<Basket>],
        }

        let total_inflated: usize = resolved
            .iter()
            .map(|b| b.data.len())
            .fold(0usize, usize::saturating_add);
        let work: Vec<DecodeJob<'_>> = branches
            .iter()
            .zip(&self.tails)
            .zip(branch_slot_ranges)
            .map(|((&branch, tail), r)| DecodeJob {
                branch,
                kind: tail.kind,
                pack: tail.pack,
                is_scalar: tail.is_scalar,
                baskets: &resolved[r],
            })
            .collect();

        let cols = match crate::parallel::try_map_indexed(
            file.decompression_threads(),
            total_inflated,
            work,
            |_, job| {
                let mut values = Values {
                    kind: job.kind,
                    bytes: Vec::new(),
                    counts: (!job.is_scalar).then(Vec::new),
                };
                for basket in job.baskets {
                    let (from, to) = basket_slice(job.branch, basket, first, last)?;
                    take(job.branch, basket, from, to, job.pack, &mut values)?;
                }
                let read = values
                    .counts
                    .as_ref()
                    .map_or(values.bytes.len() / job.kind.size(), Vec::len);
                if read as i64 != last - first {
                    if let Some(why) = &job.branch.kept_unread {
                        return Err(Error::Unsupported(format!(
                            "branch {}: entries {first} to {last}: {why}",
                            job.branch.name
                        )));
                    }
                    return Err(Error::format(
                        0,
                        format!(
                            "branch {}: its baskets do not hold entries {first} to {last}",
                            job.branch.name
                        ),
                    ));
                }
                Ok(values)
            },
        ) {
            Ok(c) => c,
            Err(e) => return self.finish_with_error(e),
        };

        Some(Ok((range, cols)))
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
        self.state.last_range()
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
