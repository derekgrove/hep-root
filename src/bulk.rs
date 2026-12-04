//! A branch's values over a run of entries in one pass: the baskets read with coalesced requests,
//! the values turned little-endian, and for a branch whose entries hold several values each entry's
//! count.
//!
//! The bulk form of `columns::values` and `columns::vector_values`: uproot's
//! `branch.array(entry_start=, entry_stop=)` for `AsDtype` and `AsJagged(AsDtype)`, the latter with
//! `header_bytes=10` for an unsplit `std::vector`.

use crate::columns::{layout, Kind, Layout};
use crate::cursor::BYTE_COUNT_MASK;
use crate::error::{Error, Result};
use crate::file::RootFile;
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

/// Entries `from..to` (local to the basket) of one basket, appended to `values`.
fn take(branch: &Branch, basket: &Basket, from: usize, to: usize, values: &mut Values) -> Result<()> {
    let at = basket.key.seek_key;
    let width = values.kind.size();
    let nev_buf = usize::try_from(basket.nev_buf).map_err(|_| Error::format(at, format!("branch {}: negative basket fNevBuf {}", branch.name, basket.nev_buf)))?;
    if from > to || to > nev_buf {
        return Err(Error::format(at, format!("branch {}: basket slice {from}..{to} outside its {nev_buf} entries", branch.name)));
    }
    let Some(counts) = values.counts.as_mut() else {
        let border = usize::try_from(basket.last).ok().and_then(|last| last.checked_sub(basket.key.key_len as usize));
        let expected = nev_buf.checked_mul(width);
        if expected.is_none() || border != expected || expected.is_some_and(|need| basket.data.len() < need) {
            return Err(Error::format(at, format!("branch {}: a basket does not hold one value per entry", branch.name)));
        }
        let byte_start = from.checked_mul(width).ok_or_else(|| Error::format(at, "basket byte start overflow"))?;
        let byte_end = to.checked_mul(width).ok_or_else(|| Error::format(at, "basket byte end overflow"))?;
        let slice = basket
            .data
            .get(byte_start..byte_end)
            .ok_or_else(|| Error::format(at, format!("branch {}: basket slice {byte_start}..{byte_end} outside {} bytes", branch.name, basket.data.len())))?;
        little(&mut values.bytes, slice, width);
        return Ok(());
    };
    let vector = layout(branch) == Layout::Vector;
    let bounds = bounds(branch, basket)?;
    let selected = bounds
        .get(from..to)
        .ok_or_else(|| Error::format(at, format!("branch {}: basket entry range {from}..{to} outside {} entries", branch.name, bounds.len())))?;
    for &(start, end) in selected {
        let entry = basket
            .data
            .get(start..end)
            .ok_or_else(|| Error::format(at, format!("branch {}: entry slice {start}..{end} outside {} bytes", branch.name, basket.data.len())))?;
        let items = if vector { vector_items(branch, values.kind, entry)? } else { entry };
        if items.len() % width != 0 {
            return Err(Error::format(at, format!("branch {}: an entry is not a whole number of values", branch.name)));
        }
        counts.push(items.len() / width);
        little(&mut values.bytes, items, width);
    }
    Ok(())
}

impl<S: ByteSource> RootFile<S> {
    /// Entries `first..last` of a branch of numbers, every basket they lie in read at once with
    /// coalesced requests (one kept in the branch record is in memory already). Refused as
    /// `columns::Kind::of` refuses a branch.
    pub fn read_range(&self, branch: &Branch, first: i64, last: i64) -> Result<Values> {
        let kind = Kind::of(branch)?;
        if first < 0 || first > last || last > branch.entries {
            return Err(Error::Unsupported(format!("branch {}: entries {first} to {last} are not in the branch", branch.name)));
        }
        let mut values = Values { kind, bytes: Vec::new(), counts: (!scalar(branch)).then(Vec::new) };
        let baskets = branch.write_basket.max(0) as usize;
        if branch.basket_entry.len() < baskets + 1 {
            return Err(Error::format(0, format!("branch {}: its basket table is shorter than its baskets", branch.name)));
        }
        let kept = branch
            .embedded_baskets
            .iter()
            .filter(|b| b.nev_buf > 0)
            .map(|b| (b.index, b.first_entry, b.first_entry.saturating_add(i64::from(b.nev_buf))));
        let wanted: Vec<(&Branch, usize)> = (0..baskets)
            .map(|i| (i, branch.basket_entry[i], branch.basket_entry[i + 1]))
            .chain(kept)
            .filter(|&(_, start, end)| start < last && end > first)
            .map(|(i, _, _)| (branch, i))
            .collect();
        for basket in self.read_baskets(&wanted)? {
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
            take(branch, &basket, from, to, &mut values)?;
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
}
