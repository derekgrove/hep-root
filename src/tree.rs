//! TTree and TBranch metadata, basket lookup, and entry slicing.
//!
//! Only the members needed to locate entries are interpreted; everything
//! else is skipped through ROOT's byte counts so unrelated members cannot
//! break the parse. Supported class versions are checked explicitly: TTree
//! 16..=20, TBranch 11..=13, TBranchElement 8..=10 (ROOT 5.20 through 6.3x).

use std::collections::{BTreeMap, HashMap};
use std::iter::FusedIterator;
use std::ops::Range;
use std::sync::{Arc, Mutex};

use crate::cursor::{Cursor, BYTE_COUNT_MASK, CLASS_MASK, MAP_OFFSET, NEW_CLASS_TAG};
use crate::decompress::decompress;
use crate::error::{Error, Result};
use crate::file::{parse_key, Key, RootFile};
use crate::source::ByteSource;

/// A branch stored in a `TTree` whose class is not `TBranch` or `TBranchElement`
/// (e.g. `TBranchObject`, `TBranchSTL`, `TBranchClones`, `TBranchRef`), surfaced
/// on [`Tree::unread_branches`] rather than silently discarded.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UnreadBranch {
    pub name: String,
    pub class_name: String,
    pub reason: String,
}

#[derive(Debug, Clone)]
pub struct Tree {
    pub name: String,
    pub title: String,
    pub version: u16,
    pub entries: i64,
    pub branches: Vec<Branch>,
    /// Branches in `fBranches` (at any nesting depth) whose class is not `TBranch` or
    /// `TBranchElement` and were therefore skipped while parsing the tree.
    pub unread_branches: Vec<UnreadBranch>,
    /// `TTree::fAutoFlush` (0 for `TTree` versions before 18).
    pub auto_flush: i64,
    /// `TTree::fClusterRangeEnd` (empty for `TTree` versions before 19 or when unwritten).
    pub cluster_range_end: Vec<i64>,
    /// `TTree::fClusterSize` (empty for `TTree` versions before 19 or when unwritten).
    pub cluster_size: Vec<i64>,
    /// A custom ntuple opened through a branch mapping: canonical NanoAOD-style name → stored branch path. When set,
    /// `branch` looks names up here only (strictly), so readers written for NanoAOD see exactly what the mapping
    /// provides; `stored_branch` still finds the stored branches by their own names.
    pub aliases: Option<BTreeMap<String, String>>,
}

#[derive(Debug, Clone)]
pub struct Branch {
    pub name: String,
    pub title: String,
    /// "TBranch" or "TBranchElement".
    pub kind: String,
    pub version: u16,
    /// Streamed class name for TBranchElement, empty otherwise.
    pub class_name: String,
    pub compress: i32,
    pub basket_size: i32,
    pub entry_offset_len: i32,
    pub write_basket: i32,
    pub entry_number: i64,
    pub split_level: i32,
    pub entries: i64,
    pub first_entry: i64,
    pub tot_bytes: i64,
    pub zip_bytes: i64,
    pub basket_bytes: Vec<i32>,
    pub basket_entry: Vec<i64>,
    pub basket_seek: Vec<i64>,
    /// The baskets ROOT kept in the branch record (`fBaskets`) instead of the file: the last one, still in memory
    /// when the file was closed.
    pub embedded_baskets: Vec<Arc<Basket>>,
    /// Why a basket ROOT kept in the branch record could not be read, when one could not.
    pub kept_unread: Option<String>,
    pub branches: Vec<Branch>,
    /// The branch's leaves (`fLeaves`): the on-disk type of its values.
    pub leaves: Vec<Leaf>,
    /// TBranchElement `fType` (0 plain member, 3/4 collection, 31/41 member
    /// of a split collection), 0 for a TBranch.
    pub element_type: i32,
    /// TBranchElement `fStreamerType` (TStreamerInfo type code), -1 otherwise.
    pub streamer_type: i32,
    /// TBranchElement `fCheckSum`, 0 for a TBranch.
    pub checksum: u32,
    /// TBranchElement `fClassVersion`, 0 for a TBranch.
    pub class_version: i32,
    /// TBranchElement `fID` (element serial number in its class's `StreamerInfo`), -1 otherwise.
    pub element_id: i32,
}

/// One `TLeaf*` of a branch: enough to interpret its values.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Leaf {
    pub name: String,
    /// The leaf's title (`fTitle`), which carries range/bit comments on `TLeafF16`/`TLeafD32`.
    pub title: String,
    /// `TLeafF`, `TLeafI`, `TLeafO`, `TLeafElement`, ...
    pub class: String,
    /// Fixed array length per value (`fLen`), 1 for a scalar.
    pub len: i32,
    /// Byte offset of this leaf inside a multi-leaf branch buffer (`TLeaf::fOffset`).
    pub offset: i32,
    pub unsigned: bool,
    /// `TLeafElement::fType` (TStreamerInfo type code), -1 for other leaves.
    pub element_type: i32,
    /// The name of the leaf counting this one's values (`fLeafCount`): `nJet` for `Jet_pt[nJet]/F`, `mus_` for the
    /// members of a split TClonesArray `mus`; `None` for a scalar or fixed-size leaf.
    pub count: Option<String>,
    /// Buffer displacement tag (`at`) of this leaf inside the `TTree` record, or `0` when constructed synthetically.
    pub at: u64,
    /// Buffer displacement tag of the counter leaf referenced by `fLeafCount`, when resolved.
    pub leaf_count_at: Option<u64>,
}

impl Tree {
    /// A tree with these top-level branches and no baskets, for tests of what
    /// is decided from branch names and basic numeric leaf types.
    #[cfg(test)]
    pub(crate) fn with_branches(name: &str, names: &[&str]) -> Tree {
        let branch = |name: &str| Branch {
            name: name.into(),
            title: String::new(),
            kind: "TBranch".into(),
            version: 13,
            class_name: String::new(),
            compress: 0,
            basket_size: 0,
            entry_offset_len: 0,
            write_basket: 0,
            entry_number: 0,
            split_level: 0,
            entries: 0,
            first_entry: 0,
            tot_bytes: 0,
            zip_bytes: 0,
            basket_bytes: Vec::new(),
            basket_entry: Vec::new(),
            basket_seek: Vec::new(),
            embedded_baskets: Vec::new(),
            kept_unread: None,
            branches: Vec::new(),
            leaves: Vec::new(),
            element_type: 0,
            streamer_type: -1,
            checksum: 0,
            class_version: 0,
            element_id: -1,
        };
        Tree {
            name: name.into(),
            title: String::new(),
            version: 20,
            entries: 1,
            branches: names.iter().map(|n| branch(n)).collect(),
            unread_branches: Vec::new(),
            auto_flush: 0,
            cluster_range_end: Vec::new(),
            cluster_size: Vec::new(),
            aliases: None,
        }
    }

    /// A branch by name (`stored_branch`), or, when the tree has `aliases` (a custom ntuple opened through a branch
    /// mapping), the stored branch its canonical name is mapped to: strictly, so a name the mapping does not list
    /// finds nothing even where the tree has a branch of that name.
    pub fn branch(&self, path: &str) -> Option<&Branch> {
        match &self.aliases {
            Some(aliases) => self.stored_branch(aliases.get(path)?),
            None => self.stored_branch(path),
        }
    }

    /// Find a branch by exact name: a top-level branch of that name first,
    /// else the first of that name depth first (`walk` order); or by
    /// `parent/child` path, whose first part is looked up the same way.
    /// `columns::inventory` gives every branch a path that finds it.
    pub fn stored_branch(&self, path: &str) -> Option<&Branch> {
        fn find<'a>(branches: &'a [Branch], name: &str) -> Option<&'a Branch> {
            for b in branches {
                if b.name == name {
                    return Some(b);
                }
                if let Some(found) = find(&b.branches, name) {
                    return Some(found);
                }
            }
            None
        }
        let named = |name: &str| {
            self.branches
                .iter()
                .find(|b| b.name == name)
                .or_else(|| find(&self.branches, name))
        };
        if let Some(found) = named(path) {
            return Some(found);
        }
        let mut parts = path.split('/');
        let mut current = named(parts.next()?)?;
        for part in parts {
            current = current.branches.iter().find(|b| b.name == part)?;
        }
        Some(current)
    }

    /// Every branch, depth first, with its nesting depth.
    pub fn walk(&self) -> Vec<(usize, &Branch)> {
        fn visit<'a>(branches: &'a [Branch], depth: usize, out: &mut Vec<(usize, &'a Branch)>) {
            for b in branches {
                out.push((depth, b));
                visit(&b.branches, depth + 1, out);
            }
        }
        let mut out = Vec::new();
        visit(&self.branches, 0, &mut out);
        out
    }

    /// Lazily yield contiguous, cluster-aligned entry ranges `Range<i64>` covering `0..self.entries`.
    ///
    /// Consecutive clusters are coalesced until each range holds at least `min_entries` entries (or
    /// reaches `self.entries`); passing `min_entries <= 1` yields individual clusters. Respects
    /// `fClusterRangeEnd`/`fClusterSize` stretches, then positive `fAutoFlush`, falling back to
    /// representative `Branch::basket_entry` boundaries (or `min_entries`) when cluster metadata is
    /// absent or non-positive.
    ///
    /// Performs zero upfront allocation regardless of `self.entries` or `cluster_size`, and guards
    /// against negative, zero, non-monotonic, or overflowing cluster metadata.
    pub fn cluster_ranges(&self, min_entries: i64) -> impl Iterator<Item = Range<i64>> + '_ {
        ClusterCursor {
            tree: self,
            state: ClusterState::new(0, self.entries.max(0), min_entries),
        }
    }
}

/// Borrow-free lazy cursor state over a [`Tree`]'s cluster-aligned entry ranges.
#[derive(Debug, Clone)]
pub(crate) struct ClusterState {
    cursor: i64,
    total: i64,
    min_entries: i64,
    range_idx: usize,
    stretch_start: i64,
    fallback_resolved: bool,
    fallback_walk_index: Option<usize>,
    basket_idx: usize,
}

impl ClusterState {
    pub(crate) fn new(first: i64, last: i64, min_entries: i64) -> Self {
        let start = first.max(0);
        let total = last.max(start);
        ClusterState {
            cursor: start,
            total,
            min_entries,
            range_idx: 0,
            stretch_start: 0,
            fallback_resolved: false,
            fallback_walk_index: None,
            basket_idx: 0,
        }
    }

    /// Advance to the next cluster-aligned range for `tree`, allocating nothing.
    pub(crate) fn next_range(&mut self, tree: &Tree) -> Option<Range<i64>> {
        if self.cursor >= self.total {
            return None;
        }
        let start = self.cursor;
        let target = if self.min_entries > 0 {
            start.saturating_add(self.min_entries).min(self.total)
        } else {
            start.saturating_add(1).min(self.total)
        };
        let n_ranges = tree.cluster_range_end.len().min(tree.cluster_size.len());

        while self.cursor < target {
            // Skip finished, negative, or non-monotonic cluster ranges while tracking the real
            // start of the active stretch so uniform steps stay aligned to ROOT cluster boundaries.
            while self.range_idx < n_ranges {
                let raw_end = tree.cluster_range_end[self.range_idx];
                if raw_end < 0 {
                    self.range_idx += 1;
                    continue;
                }
                let end = raw_end.saturating_add(1).min(self.total);
                if end <= self.cursor {
                    self.stretch_start = self.stretch_start.max(end).min(self.cursor);
                    self.range_idx += 1;
                    continue;
                }
                break;
            }

            if self.range_idx < n_ranges {
                let end = tree.cluster_range_end[self.range_idx]
                    .saturating_add(1)
                    .min(self.total);
                let size = tree.cluster_size[self.range_idx];
                let next = if size > 0 {
                    advance_uniform(self.stretch_start, self.cursor, end, size, target)
                } else {
                    self.advance_fallback(tree, end, target)
                };
                debug_assert!(next > self.cursor && next <= end);
                self.cursor = next;
                if self.cursor >= end {
                    self.stretch_start = self.stretch_start.max(end).min(self.cursor);
                    self.range_idx += 1;
                }
                continue;
            }

            if tree.auto_flush > 0 {
                let next = advance_uniform(
                    self.stretch_start,
                    self.cursor,
                    self.total,
                    tree.auto_flush,
                    target,
                );
                debug_assert!(next > self.cursor && next <= self.total);
                self.cursor = next;
                continue;
            }

            let next = self.advance_fallback(tree, self.total, target);
            debug_assert!(next > self.cursor && next <= self.total);
            self.cursor = next;
        }

        Some(start..self.cursor)
    }

    fn advance_fallback(&mut self, tree: &Tree, limit: i64, target: i64) -> i64 {
        let goal = target.min(limit);
        if !self.fallback_resolved {
            self.fallback_walk_index = pick_fallback_branch_index(tree);
            self.fallback_resolved = true;
        }
        if let Some(branch) = self
            .fallback_walk_index
            .and_then(|idx| branch_at_walk_index(tree, idx))
        {
            let wb = branch.write_basket.max(0) as usize;
            let n_entries = wb.saturating_add(1).min(branch.basket_entry.len());
            let mut last_valid: Option<i64> = None;
            while self.basket_idx < n_entries {
                let b = branch.basket_entry[self.basket_idx];
                if b <= self.cursor || b > self.total {
                    self.basket_idx += 1;
                    continue;
                }
                if b > limit {
                    break;
                }
                self.basket_idx += 1;
                last_valid = Some(b);
                if b >= goal {
                    return b;
                }
            }
            let mut best_embedded: Option<i64> = None;
            for emb in &branch.embedded_baskets {
                if emb.nev_buf <= 0 {
                    continue;
                }
                let emb_end = emb
                    .first_entry
                    .saturating_add(i64::from(emb.nev_buf))
                    .min(self.total);
                if emb_end > self.cursor && emb_end <= limit {
                    if emb_end >= goal {
                        best_embedded =
                            Some(best_embedded.map_or(emb_end, |prev| prev.min(emb_end)));
                    } else {
                        last_valid = Some(last_valid.map_or(emb_end, |prev| prev.max(emb_end)));
                    }
                }
            }
            if let Some(end) = best_embedded {
                return end;
            }
            if let Some(end) = last_valid {
                return end;
            }
        }
        if self.min_entries > 0 {
            goal
        } else {
            limit
        }
    }
}

/// Smallest boundary `stretch_start + k * step` (`k >= 1`) that reaches `>= target.min(limit)`,
/// clamped to `limit`. Computed in O(1) using `i128` to avoid overflow or spinning.
fn advance_uniform(stretch_start: i64, cursor: i64, limit: i64, step: i64, target: i64) -> i64 {
    debug_assert!(stretch_start <= cursor && cursor < limit && step > 0 && cursor < target);
    let goal = target.min(limit);
    let rel = (goal as i128) - (stretch_start as i128);
    debug_assert!(rel >= 1);
    let step128 = step as i128;
    let k = (rel - 1) / step128 + 1;
    let next = (stretch_start as i128).saturating_add(k.saturating_mul(step128));
    next.min(limit as i128) as i64
}

/// Find the DFS walk index of the branch with the richest basket-boundary table, allocating nothing.
fn pick_fallback_branch_index(tree: &Tree) -> Option<usize> {
    fn visit(
        branches: &[Branch],
        depth: usize,
        counter: &mut usize,
        best: &mut Option<(usize, usize)>,
    ) {
        if depth > MAX_TREE_DEPTH {
            return;
        }
        for b in branches {
            let idx = *counter;
            *counter += 1;
            let wb = b.write_basket.max(0) as usize;
            let n_bounds = wb.min(b.basket_entry.len().saturating_sub(1));
            let score = n_bounds + usize::from(b.embedded_baskets.iter().any(|e| e.nev_buf > 0));
            if score > 0 && best.is_none_or(|(_, best_score)| score > best_score) {
                *best = Some((idx, score));
            }
            visit(&b.branches, depth + 1, counter, best);
        }
    }
    let mut counter = 0usize;
    let mut best = None;
    visit(&tree.branches, 0, &mut counter, &mut best);
    best.map(|(idx, _)| idx)
}

/// Retrieve the branch at DFS walk index `target`, allocating nothing.
fn branch_at_walk_index(tree: &Tree, target: usize) -> Option<&Branch> {
    fn visit<'a>(
        branches: &'a [Branch],
        depth: usize,
        counter: &mut usize,
        target: usize,
    ) -> Option<&'a Branch> {
        if depth > MAX_TREE_DEPTH {
            return None;
        }
        for b in branches {
            let idx = *counter;
            *counter += 1;
            if idx == target {
                return Some(b);
            }
            if let Some(found) = visit(&b.branches, depth + 1, counter, target) {
                return Some(found);
            }
        }
        None
    }
    let mut counter = 0usize;
    visit(&tree.branches, 0, &mut counter, target)
}

/// Lazy iterator yielded by [`Tree::cluster_ranges`].
struct ClusterCursor<'a> {
    tree: &'a Tree,
    state: ClusterState,
}

impl Iterator for ClusterCursor<'_> {
    type Item = Range<i64>;

    fn next(&mut self) -> Option<Range<i64>> {
        self.state.next_range(self.tree)
    }
}

impl FusedIterator for ClusterCursor<'_> {}

impl Branch {
    /// Find a leaf on this branch by exact name.
    pub fn leaf(&self, name: &str) -> Option<&Leaf> {
        self.leaves.iter().find(|l| l.name == name)
    }

    /// Where basket `index` starts in the file (0 when it has no on-disk location): the basket cache's key.
    pub fn basket_position(&self, index: usize) -> u64 {
        self.basket_seek
            .get(index)
            .map_or(0, |s| (*s).max(0) as u64)
    }

    /// Number of baskets actually written to the file.
    pub fn basket_count(&self) -> usize {
        self.basket_seek
            .iter()
            .take(self.write_basket.max(0) as usize)
            .filter(|s| **s != 0)
            .count()
    }

    /// Index of the basket holding `entry`.
    pub fn basket_for(&self, entry: i64) -> Result<usize> {
        let n = self.write_basket.max(0) as usize;
        let entries = &self.basket_entry;
        // basket_entry[i] is the first entry of basket i, and basket_entry[n] the first after the baskets in the file.
        if n > 0 && entries.len() > n && entries[0] <= entry && entry < entries[n] {
            let i = entries[..n]
                .partition_point(|first| *first <= entry)
                .checked_sub(1)
                .ok_or_else(|| {
                    Error::format(0, format!("branch {} has unsorted fBasketEntry", self.name))
                })?;
            if self.basket_seek.get(i).is_none_or(|seek| *seek <= 0) {
                return Err(Error::Unsupported(format!(
                    "basket {i} of branch {} has no place in the file",
                    self.name
                )));
            }
            return Ok(i);
        }
        let embedded = self.embedded_baskets.iter().find(|b| {
            b.nev_buf > 0
                && b.first_entry <= entry
                && entry < b.first_entry.saturating_add(i64::from(b.nev_buf))
        });
        match (embedded, &self.kept_unread) {
            (Some(basket), _) => Ok(basket.index),
            (None, Some(why)) => Err(Error::Unsupported(format!(
                "entry {entry} of branch {}: {why}",
                self.name
            ))),
            (None, None) => Err(Error::NoBasket {
                branch: self.name.clone(),
                entry,
            }),
        }
    }

    /// Basket `index` when ROOT kept it in the branch record.
    pub(crate) fn embedded(&self, index: usize) -> Option<&Arc<Basket>> {
        self.embedded_baskets.iter().find(|b| b.index == index)
    }
}

/// A basket held for some entries, and those of them it holds.
pub type Held = (Arc<Basket>, Vec<i64>);

/// One decompressed basket.
#[derive(Clone)]
pub struct Basket {
    pub index: usize,
    pub key: Key,
    pub nev_buf: i32,
    pub last: i32,
    pub first_entry: i64,
    pub data: Vec<u8>,
}

impl std::fmt::Debug for Basket {
    /// The basket's place and size, not its bytes.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Basket")
            .field("index", &self.index)
            .field("nev_buf", &self.nev_buf)
            .field("first_entry", &self.first_entry)
            .field("bytes", &self.data.len())
            .finish()
    }
}

impl Basket {
    /// Byte range of a local entry index inside `data`.
    pub fn entry_bounds(&self, branch: &Branch, entry: i64) -> Result<(usize, usize)> {
        let local = entry
            .checked_sub(self.first_entry)
            .filter(|&local| local >= 0 && local < self.nev_buf as i64)
            .ok_or_else(|| Error::NoBasket {
                branch: branch.name.clone(),
                entry,
            })?;
        let local = usize::try_from(local).map_err(|_| Error::NoBasket {
            branch: branch.name.clone(),
            entry,
        })?;
        let key_len = self.key.key_len as usize;
        let border = usize::try_from(self.last)
            .ok()
            .and_then(|last| last.checked_sub(key_len))
            .ok_or_else(|| Error::format(self.key.seek_key, "basket fLast precedes its key"))?;
        if border > self.data.len() {
            return Err(Error::format(
                self.key.seek_key,
                format!(
                    "basket fLast {} beyond {} data bytes",
                    self.last,
                    self.data.len()
                ),
            ));
        }
        if branch.entry_offset_len > 0 {
            let mut c = Cursor::new(&self.data, key_len as u64);
            c.seek(border)?;
            // ROOT writes fNevBuf+1 slots but never fills the last one; the
            // final entry ends at fLast.
            let n = c.i32()?;
            if n < 0 || (n as usize) < self.nev_buf as usize {
                return Err(c.error(format!(
                    "entry offset table has {n} entries, basket holds {}",
                    self.nev_buf
                )));
            }
            let skip = local
                .checked_mul(4)
                .ok_or_else(|| c.error("entry offset index overflow"))?;
            c.skip(skip)?;
            let start = c.i32()? as i64 - key_len as i64;
            let end = if local + 1 < self.nev_buf as usize {
                c.i32()? as i64 - key_len as i64
            } else {
                border as i64
            };
            if start < 0 || start > end || end > border as i64 {
                return Err(c.error(format!(
                    "entry offsets {start}..{end} outside basket data {border}"
                )));
            }
            let (start, end) = (start as usize, end as usize);
            if start > end || end > border {
                return Err(c.error(format!(
                    "entry offsets {start}..{end} outside basket data {border}"
                )));
            }
            Ok((start, end))
        } else {
            let n = self.nev_buf.max(1) as usize;
            let size = border / n;
            if size * n != border {
                return Err(Error::format(
                    self.key.seek_key,
                    format!("fixed-size basket of {border} bytes is not divisible by {n} entries"),
                ));
            }
            Ok((local * size, (local + 1) * size))
        }
    }
}

/// Parse and decompress a basket from its on-disk bytes (`basket_bytes[index]` from `basket_seek[index]`).
pub(crate) fn parse_basket_raw(branch: &Branch, index: usize, raw: &[u8]) -> Result<Basket> {
    let seek = *branch
        .basket_seek
        .get(index)
        .ok_or_else(|| Error::NoBasket {
            branch: branch.name.clone(),
            entry: -1,
        })?;
    let nbytes = *branch
        .basket_bytes
        .get(index)
        .ok_or_else(|| Error::NoBasket {
            branch: branch.name.clone(),
            entry: -1,
        })?;
    let first_entry = *branch
        .basket_entry
        .get(index)
        .ok_or_else(|| Error::NoBasket {
            branch: branch.name.clone(),
            entry: -1,
        })?;
    let mut c = Cursor::new(raw, seek.max(0) as u64);
    let key = parse_key(&mut c)?;
    if key.seek_key != seek as u64 || key.nbytes != nbytes as u32 {
        return Err(Error::SourceChanged(format!(
            "basket {index} of {} at {seek}: key header does not match the branch bookkeeping",
            branch.name
        )));
    }
    if key.name != branch.name {
        return Err(Error::SourceChanged(format!(
            "basket at {seek} belongs to branch {} not {}",
            key.name, branch.name
        )));
    }
    let _version = c.u16()?;
    let _buffer_size = c.i32()?;
    let _nev_buf_size = c.i32()?;
    let nev_buf = c.i32()?;
    if nev_buf < 0 {
        return Err(c.error(format!(
            "basket {index} of {} has negative fNevBuf {nev_buf}",
            branch.name
        )));
    }
    let last = c.i32()?;
    let _flag = c.u8()?;
    let key_len = key.key_len as usize;
    if c.pos() > key_len {
        return Err(c.error("basket header longer than its key length"));
    }
    let body = raw.get(key_len..).ok_or_else(|| {
        c.error(format!(
            "basket shorter than its key length ({key_len} > {})",
            raw.len()
        ))
    })?;
    let data = if key.compressed() {
        decompress(body, key.obj_len as usize).map_err(|e| match e {
            Error::Compression { algorithm, message } => {
                let entries = branch.basket_entry.get(index + 1).map_or(String::new(), |end| format!("entries {first_entry} to {}, ", end.saturating_sub(1)));
                Error::Compression { algorithm, message: format!("{message}, in basket {index} of branch {} ({entries}{nbytes} bytes at byte {seek})", branch.name) }
            }
            e => e,
        })?
    } else {
        let obj_len = key.obj_len as usize;
        body.get(..obj_len)
            .ok_or_else(|| {
                Error::format(
                    seek.max(0) as u64,
                    "uncompressed basket shorter than its object length",
                )
            })?
            .to_vec()
    };
    Ok(Basket {
        index,
        key,
        nev_buf,
        last,
        first_entry,
        data,
    })
}

impl<S: ByteSource> RootFile<S> {
    pub fn read_basket(&self, branch: &Branch, index: usize) -> Result<Basket> {
        if let Some(basket) = branch.embedded(index) {
            return Ok((**basket).clone());
        }
        let seek = *branch
            .basket_seek
            .get(index)
            .ok_or_else(|| Error::NoBasket {
                branch: branch.name.clone(),
                entry: -1,
            })?;
        let nbytes = *branch
            .basket_bytes
            .get(index)
            .ok_or_else(|| Error::NoBasket {
                branch: branch.name.clone(),
                entry: -1,
            })?;
        if seek <= 0 || nbytes <= 0 {
            return Err(Error::Unsupported(format!(
                "basket {index} of {} has no on-disk location",
                branch.name
            )));
        }
        let raw = self.read(seek as u64, nbytes as usize)?;
        parse_basket_raw(branch, index, &raw)
    }

    /// `read_basket` through the per-file cache: a basket already inflated
    /// for a neighbouring entry is reused without touching the source.
    pub fn read_basket_cached(&self, branch: &Branch, index: usize) -> Result<Arc<Basket>> {
        if let Some(basket) = branch.embedded(index) {
            return Ok(basket.clone());
        }
        let position = branch.basket_position(index);
        if let Some(hit) = self.baskets.get(position) {
            return Ok(hit);
        }
        let basket = Arc::new(self.read_basket(branch, index)?);
        self.baskets.insert(position, basket.clone());
        Ok(basket)
    }

    /// Load the baskets holding `entry` of every branch into the basket
    /// cache, coalescing baskets that lie close together in the file into a
    /// few large reads (a remote source pays per request; the baskets of one
    /// cluster are written next to each other).
    pub fn prefetch(&self, branches: &[&Branch], entry: i64) -> Result<()> {
        let mut wanted: Vec<(&Branch, usize)> = Vec::new();
        for branch in branches {
            let Ok(index) = branch.basket_for(entry) else {
                continue;
            };
            let position = branch.basket_position(index);
            if position > 0
                && branch.basket_bytes.get(index).copied().unwrap_or(0) > 0
                && !self.baskets.contains(position)
                && !wanted
                    .iter()
                    .any(|(b, i)| b.basket_position(*i) == position)
            {
                wanted.push((branch, index));
            }
        }
        for ((branch, index), basket) in wanted.iter().zip(self.read_baskets(&wanted)?) {
            self.baskets
                .insert(branch.basket_position(*index), Arc::new(basket));
        }
        Ok(())
    }

    /// Baskets `(branch, index)` of any trees, read with coalesced zero-copy span slices
    /// (`RootFile::read_span_slices`) and not cached (whole columns, read once).
    ///
    /// On-disk baskets are decompressed and parsed in parallel according to
    /// [`RootFile::decompression_threads`] when at least two on-disk baskets totaling at least
    /// `64 KiB` of raw input are fetched, preserving exact `wanted` order and deterministic error reporting.
    pub fn read_baskets(&self, wanted: &[(&Branch, usize)]) -> Result<Vec<Basket>> {
        let mut disk_targets: Vec<(&Branch, usize)> = Vec::new();
        let mut spans: Vec<(u64, u64)> = Vec::new();
        for &(branch, index) in wanted {
            if branch.embedded(index).is_none() {
                let (seek, nbytes) = (
                    *branch.basket_seek.get(index).unwrap_or(&0),
                    *branch.basket_bytes.get(index).unwrap_or(&0),
                );
                if seek <= 0 || nbytes <= 0 {
                    return Err(Error::Unsupported(format!(
                        "basket {index} of {} has no on-disk location",
                        branch.name
                    )));
                }
                disk_targets.push((branch, index));
                spans.push((seek as u64, nbytes as u64));
            }
        }
        let raws = if spans.is_empty() {
            Vec::new()
        } else {
            self.read_span_slices(&spans)?
        };
        let total_bytes: usize = raws
            .iter()
            .map(|r| r.len())
            .fold(0usize, usize::saturating_add);
        let items: Vec<(&Branch, usize, crate::file::SpanBytes)> = disk_targets
            .into_iter()
            .zip(raws)
            .map(|((branch, index), raw)| (branch, index, raw))
            .collect();
        let mut decoded = crate::parallel::try_map_indexed(
            self.decompression_threads(),
            total_bytes,
            items,
            |_, (branch, index, raw)| parse_basket_raw(branch, index, &raw),
        )?
        .into_iter();
        let mut out = Vec::with_capacity(wanted.len());
        for &(branch, index) in wanted {
            match branch.embedded(index) {
                Some(basket) => out.push((**basket).clone()),
                None => out.push(decoded.next().expect("one span per basket in the file")),
            }
        }
        Ok(out)
    }

    /// The serialized bytes of one entry of a leaf-level branch.
    pub fn read_entry(&self, branch: &Branch, entry: i64) -> Result<Vec<u8>> {
        let index = branch.basket_for(entry)?;
        let basket = self.read_basket_cached(branch, index)?;
        let (start, end) = basket.entry_bounds(branch, entry)?;
        Ok(basket.data[start..end].to_vec())
    }

    /// Bound the per-file basket cache (default `DEFAULT_BASKET_CACHE`).
    pub fn set_basket_cache_capacity(&self, baskets: usize) {
        self.baskets.set_capacity(baskets);
    }

    /// Let the per-file basket cache hold at least `baskets`: a bound that is higher already stays.
    pub fn raise_basket_cache_capacity(&self, baskets: usize) {
        self.baskets.raise_capacity(baskets);
    }

    /// Keep an already-read basket in the file cache under its on-disk position (one kept in the branch record
    /// needs no cache).
    pub fn retain_basket(&self, branch: &Branch, basket: Arc<Basket>) {
        if branch.embedded(basket.index).is_none() {
            self.baskets
                .insert(branch.basket_position(basket.index), basket);
        }
    }

    /// The baskets of each branch holding `entries` (sorted), each with the entries it holds;
    /// those not in the basket cache are read at once.
    pub fn baskets_for_entries(
        &self,
        branches: &[&Branch],
        entries: &[i64],
    ) -> Result<Vec<Vec<Held>>> {
        let mut out: Vec<Vec<(Arc<Basket>, Vec<i64>)>> = vec![Vec::new(); branches.len()];
        // (branch number, basket index, entries) of the baskets not in the cache.
        let mut missing = Vec::new();
        for (b, branch) in branches.iter().enumerate() {
            let mut groups: Vec<(usize, Vec<i64>)> = Vec::new();
            for &entry in entries {
                let index = branch.basket_for(entry)?;
                match groups.last_mut() {
                    Some((i, group)) if *i == index => group.push(entry),
                    _ => groups.push((index, vec![entry])),
                }
            }
            for (index, group) in groups {
                match branch
                    .embedded(index)
                    .cloned()
                    .or_else(|| self.baskets.get(branch.basket_position(index)))
                {
                    Some(basket) => out[b].push((basket, group)),
                    None => missing.push((b, index, group)),
                }
            }
        }
        let wanted: Vec<(&Branch, usize)> =
            missing.iter().map(|(b, i, _)| (branches[*b], *i)).collect();
        for ((b, _, group), basket) in missing.into_iter().zip(self.read_baskets(&wanted)?) {
            out[b].push((Arc::new(basket), group));
        }
        Ok(out)
    }

    /// Cache statistics: (hits, misses, resident baskets).
    pub fn basket_cache_stats(&self) -> (u64, u64, usize) {
        self.baskets.stats()
    }

    /// Inflated bytes held by the basket cache.
    pub fn basket_cache_bytes(&self) -> usize {
        self.baskets.bytes()
    }
}

/// Least-recently-used cache of decompressed baskets, keyed by the basket's
/// position in the file (`Branch::basket_position`), which names the tree,
/// the branch and the basket at once: two trees that both have a branch `x`
/// never share a basket (a key of branch name and index did, and one tree read
/// the other's values). Bounded both by basket count and by inflated bytes
/// (`MAX_BASKET_CACHE_BYTES`), so a file with unusually large baskets cannot
/// grow it past the byte limit.
pub struct BasketCache {
    capacity: std::sync::atomic::AtomicUsize,
    inner: Mutex<BasketCacheInner>,
}

/// Inflated bytes the basket cache of one file may hold.
pub const MAX_BASKET_CACHE_BYTES: usize = 64 << 20;

/// The baskets by position with the tick of their last use, and the positions by that tick (oldest first): a hit and
/// an eviction are O(log n), not a scan of the up to 2000 resident baskets.
#[derive(Default)]
struct BasketCacheInner {
    order: BTreeMap<u64, u64>,
    map: HashMap<u64, (Arc<Basket>, u64)>,
    tick: u64,
    bytes: usize,
    hits: u64,
    misses: u64,
}

impl BasketCacheInner {
    /// Mark `position` (resident) as used now.
    fn touch(&mut self, position: u64) {
        self.tick += 1;
        let tick = self.tick;
        if let Some((_, last)) = self.map.get_mut(&position) {
            self.order.remove(last);
            *last = tick;
            self.order.insert(tick, position);
        }
    }
}

impl BasketCache {
    pub fn new(capacity: usize) -> Self {
        BasketCache {
            capacity: capacity.max(1).into(),
            inner: Mutex::new(BasketCacheInner::default()),
        }
    }

    /// The basket starting at `position` in the file.
    pub fn get(&self, position: u64) -> Option<Arc<Basket>> {
        let mut inner = self.inner.lock().expect("basket cache lock");
        match inner.map.get(&position).map(|(b, _)| b.clone()) {
            Some(found) => {
                inner.hits += 1;
                inner.touch(position);
                Some(found)
            }
            None => {
                inner.misses += 1;
                None
            }
        }
    }

    /// Whether a basket is resident (without counting a hit or miss).
    pub fn contains(&self, position: u64) -> bool {
        self.inner
            .lock()
            .expect("basket cache lock")
            .map
            .contains_key(&position)
    }

    pub fn insert(&self, position: u64, basket: Arc<Basket>) {
        if basket.data.len() > MAX_BASKET_CACHE_BYTES {
            return;
        }
        let mut inner = self.inner.lock().expect("basket cache lock");
        inner.bytes += basket.data.len();
        if let Some((old, last)) = inner.map.insert(position, (basket, 0)) {
            inner.bytes -= old.data.len();
            inner.order.remove(&last);
        }
        inner.touch(position);
        let capacity = self.capacity.load(std::sync::atomic::Ordering::Relaxed);
        while inner.order.len() > capacity
            || (inner.bytes > MAX_BASKET_CACHE_BYTES && !inner.order.is_empty())
        {
            if let Some((_, old)) = inner.order.pop_first() {
                if let Some((b, _)) = inner.map.remove(&old) {
                    inner.bytes -= b.data.len();
                }
            }
        }
    }

    pub fn set_capacity(&self, capacity: usize) {
        self.capacity
            .store(capacity.max(1), std::sync::atomic::Ordering::Relaxed);
    }

    /// The bound becomes `capacity` unless it is higher already.
    pub fn raise_capacity(&self, capacity: usize) {
        self.capacity
            .fetch_max(capacity, std::sync::atomic::Ordering::Relaxed);
    }

    pub fn stats(&self) -> (u64, u64, usize) {
        let inner = self.inner.lock().expect("basket cache lock");
        (inner.hits, inner.misses, inner.map.len())
    }

    /// Inflated bytes of the resident baskets.
    pub fn bytes(&self) -> usize {
        self.inner.lock().expect("basket cache lock").bytes
    }
}

// ---------------------------------------------------------------------------
// Parsing

/// What earlier parts of the tree object registered by buffer position, for
/// back-references: class names, and the leaves already read (a jagged leaf's
/// `fLeafCount`, and the counter leaf of a split collection listed again in
/// its top branch's `fLeaves`, are written as references to them).
#[derive(Default)]
struct Refs {
    classes: HashMap<u64, String>,
    leaves: HashMap<u64, Leaf>,
    /// Filled when asked for.
    extras: Option<TreeExtras>,
}

/// What a tree's record says beyond a [`Tree`]: what merging trees by their raw baskets needs.
#[derive(Default)]
pub(crate) struct TreeExtras {
    pub saved_bytes: i64,
    pub flushed_bytes: i64,
    /// Whether a branch keeps its baskets in another file (`TBranch::fFileName`).
    pub has_external_file: bool,
    /// One for each branch of the tree, at any depth, a parent before its sub-branches.
    pub branches: Vec<BranchExtras>,
    /// The stored ranges of the integer leaves by name, those of counters written inside other leaves included.
    pub leaf_ranges_by_name: HashMap<String, LeafRange>,
}

#[derive(Default)]
pub(crate) struct BranchExtras {
    /// `TBranchElement::fMaximum`.
    pub element_max: Option<i32>,
    /// The stored ranges of the branch's integer leaves, by their place in `fLeaves`.
    pub leaf_ranges: HashMap<usize, LeafRange>,
}

/// `fMinimum` and `fMaximum` of an integer leaf.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct LeafRange {
    pub unsigned: bool,
    pub min: i128,
    pub max: i128,
}

impl LeafRange {
    /// The bytes of one value of an integer leaf class, `None` for the classes without a range of integers.
    pub fn width(class: &str) -> Option<usize> {
        match class {
            "TLeafB" => Some(1),
            "TLeafS" => Some(2),
            "TLeafI" => Some(4),
            "TLeafL" | "TLeafG" => Some(8),
            _ => None,
        }
    }

    /// Read the range that follows the `TLeaf` base of a leaf of this class; `None` (and nothing read) if it has none.
    pub fn read(c: &mut Cursor, class: &str, unsigned: bool) -> Result<Option<Self>> {
        let Some(width) = Self::width(class) else {
            return Ok(None);
        };
        let mut value = || -> Result<i128> {
            let mut bytes = [0u8; 8];
            bytes[..width].copy_from_slice(c.bytes(width)?);
            let shift = 64 - 8 * width as u32;
            Ok(if unsigned {
                i128::from(u64::from_be_bytes(bytes) >> shift)
            } else {
                i128::from(i64::from_be_bytes(bytes) >> shift)
            })
        };
        Ok(Some(LeafRange {
            unsigned,
            min: value()?,
            max: value()?,
        }))
    }

    /// The range holding both; `None` for a signed and an unsigned one.
    pub fn union(self, other: Self) -> Option<Self> {
        (self.unsigned == other.unsigned).then_some(LeafRange {
            unsigned: self.unsigned,
            min: self.min.min(other.min),
            max: self.max.max(other.max),
        })
    }
}

/// Widen the ranges in `into` by those in `from`.
pub(crate) fn merge_leaf_ranges<K: Eq + std::hash::Hash>(
    into: &mut HashMap<K, LeafRange>,
    from: impl IntoIterator<Item = (K, LeafRange)>,
) {
    for (leaf, range) in from {
        into.entry(leaf)
            .and_modify(|merged| *merged = merged.union(range).unwrap_or(*merged))
            .or_insert(range);
    }
}

enum Element {
    Null,
    /// A reference to an object already in the buffer, by its position tag.
    Reference(u64),
    /// A new object; `at` is its position tag (what later references to it hold).
    Object {
        class: String,
        end: usize,
        at: u64,
    },
}

/// Maximum nesting depth of sub-branches or counter-leaf chains in a `TTree` record.
const MAX_TREE_DEPTH: usize = 128;

/// `TBufferFile::ReadObjectAny` header: byte count, class tag or reference.
/// For `Object` the cursor is left at the start of the object body and
/// `end` is the byte-count limit the caller must seek to afterwards.
fn read_object_any(c: &mut Cursor, refs: &mut Refs) -> Result<Element> {
    let beginning = c.displacement();
    let first = c.u32()?;
    let (count_end, tag) = if first & BYTE_COUNT_MASK != 0 && first != NEW_CLASS_TAG {
        let count = (first & !BYTE_COUNT_MASK) as usize;
        let end = c
            .pos()
            .checked_add(count)
            .filter(|&end| end <= c.pos() + c.remaining())
            .ok_or_else(|| c.error("object byte count runs past buffer"))?;
        let tag_position = c.displacement();
        (Some((end, tag_position)), c.u32()?)
    } else {
        (None, first)
    };
    if tag == 0 {
        return Ok(Element::Null);
    }
    if tag & CLASS_MASK == 0 {
        return Ok(Element::Reference(tag as u64));
    }
    let Some((end, tag_position)) = count_end else {
        return Err(c.error("object without byte count"));
    };
    let class = if tag == NEW_CLASS_TAG {
        let name = c.cstring()?;
        refs.classes
            .insert(tag_position.saturating_add(MAP_OFFSET), name.clone());
        name
    } else {
        let key = (tag & !CLASS_MASK) as u64;
        refs.classes
            .get(&key)
            .cloned()
            .unwrap_or_else(|| format!("<unregistered class ref {key}>"))
    };
    let at = beginning.saturating_add(MAP_OFFSET);
    refs.classes.insert(at, class.clone());
    if c.pos() > end {
        return Err(c.error("object class name runs past its byte count"));
    }
    Ok(Element::Object { class, end, at })
}

/// Best-effort read of the `TNamed` name of an unsupported branch subclass (e.g. `TBranchObject`,
/// `TBranchClones`, `TBranchSTL`, `TBranchRef`) without disturbing the caller's cursor.
fn peek_unread_branch_name(c: &Cursor, end: usize) -> String {
    let mut probe = c.clone();
    if probe.version().is_err() || probe.pos() > end {
        return String::new();
    }
    // Most branch subclasses (TBranchObject, TBranchClones, TBranchSTL, TBranchRef) embed a `TBranch`
    // base record whose first member is `TNamed`.
    let mut base_probe = probe.clone();
    if base_probe.version().is_ok() && base_probe.pos() <= end {
        if let Ok((name, _)) = base_probe.tnamed() {
            if base_probe.pos() <= end && !name.is_empty() {
                return name;
            }
        }
    }
    // Fallback for objects deriving directly from `TNamed`.
    if let Ok((name, _)) = probe.tnamed() {
        if probe.pos() <= end && !name.is_empty() {
            return name;
        }
    }
    String::new()
}

/// Parse a `TObjArray` of branches; unsupported branch classes are recorded in `unread` and skipped by byte count.
fn parse_branch_array(
    c: &mut Cursor,
    refs: &mut Refs,
    depth: usize,
    unread: &mut Vec<UnreadBranch>,
) -> Result<Vec<Branch>> {
    if depth > MAX_TREE_DEPTH {
        return Err(c.error(format!(
            "branches nested deeper than {MAX_TREE_DEPTH} levels"
        )));
    }
    let header = c.version()?;
    if header.version != 3 {
        return Err(Error::Unsupported(format!(
            "TObjArray version {}",
            header.version
        )));
    }
    c.tobject()?;
    let _name = c.string()?;
    let n = c.i32()?;
    let _lower_bound = c.i32()?;
    let mut out = Vec::new();
    for _ in 0..n.max(0) {
        match read_object_any(c, refs)? {
            Element::Null | Element::Reference(_) => {}
            Element::Object { class, end, .. } => {
                if class == "TBranch" || class == "TBranchElement" {
                    out.push(parse_branch(c, refs, &class, end, depth + 1, unread)?);
                } else {
                    let name = peek_unread_branch_name(c, end);
                    let reason = format!("branch class {class} is not supported (only TBranch and TBranchElement are read)");
                    unread.push(UnreadBranch {
                        name,
                        class_name: class,
                        reason,
                    });
                }
                c.seek(end)?;
            }
        }
    }
    if let Some(end) = header.end {
        c.seek(end)?;
    }
    Ok(out)
}

fn parse_branch(
    c: &mut Cursor,
    refs: &mut Refs,
    class: &str,
    end: usize,
    depth: usize,
    unread: &mut Vec<UnreadBranch>,
) -> Result<Branch> {
    let element = class == "TBranchElement";
    let outer = c.version()?;
    let (kind_version, branch_version) = if element {
        if !(8..=10).contains(&outer.version) {
            return Err(Error::Unsupported(format!(
                "TBranchElement version {}",
                outer.version
            )));
        }
        (outer.version, c.version()?)
    } else {
        (outer.version, outer)
    };
    if !(11..=13).contains(&branch_version.version) {
        return Err(Error::Unsupported(format!(
            "TBranch version {}",
            branch_version.version
        )));
    }
    // Sub-branches come after it: this is the branch's place in depth-first order.
    let extras_at = refs.extras.as_mut().map_or(0, |extras| {
        extras.branches.push(BranchExtras::default());
        extras.branches.len() - 1
    });
    let (name, title) = c.tnamed()?;
    c.skip_versioned("TAttFill")?;
    let compress = c.i32()?;
    let basket_size = c.i32()?;
    let entry_offset_len = c.i32()?;
    let write_basket = c.i32()?;
    let entry_number = c.i64()?;
    if branch_version.version >= 13 {
        c.skip_versioned("TIOFeatures")?;
    }
    let _offset = c.i32()?;
    let max_baskets = c.i32()?;
    let split_level = c.i32()?;
    let entries = c.i64()?;
    let first_entry = c.i64()?;
    let tot_bytes = c.i64()?;
    let zip_bytes = c.i64()?;
    let branches = parse_branch_array(c, refs, depth, unread)?;
    let leaves = parse_leaf_array(c, refs, extras_at)?;
    let (mut embedded, kept_unread) =
        parse_basket_array(c, refs, write_basket.max(0) as usize, &name)?;
    if max_baskets < 0 {
        return Err(c.error(format!("negative fMaxBaskets {max_baskets}")));
    }
    let max_baskets = max_baskets as usize;
    let basket_bytes = if c.u8()? == 0 {
        Vec::new()
    } else {
        c.i32_array(max_baskets)?
    };
    let basket_entry = if c.u8()? == 0 {
        Vec::new()
    } else {
        c.i64_array(max_baskets)?
    };
    let basket_seek = match c.u8()? {
        0 => Vec::new(),
        1 | 2 => c.i64_array(max_baskets)?,
        flag => {
            return Err(c.error(format!(
                "branch {name}: unexpected fBasketSeek array flag {flag}"
            )))
        }
    };
    // The kept baskets follow the last one in the file, and end the branch.
    let kept: i64 = embedded
        .iter()
        .fold(0i64, |acc, b| acc.saturating_add(i64::from(b.nev_buf)));
    let mut next = basket_entry
        .get(write_basket.max(0) as usize)
        .copied()
        .unwrap_or_else(|| entries.saturating_sub(kept));
    for basket in &mut embedded {
        basket.first_entry = next;
        next = next.saturating_add(i64::from(basket.nev_buf));
    }
    let embedded_baskets = embedded.into_iter().map(Arc::new).collect();
    let file_name = c.string()?;
    if let Some(extras) = &mut refs.extras {
        extras.has_external_file |= !file_name.is_empty();
    }
    if let Some(branch_end) = branch_version.end {
        c.seek(branch_end)?;
    }
    let (class_name, checksum, class_version, element_id, element_type, streamer_type) = if element
    {
        let class_name = c.string()?;
        let _parent = c.string()?;
        let _clones = c.string()?;
        let checksum = c.u32()?;
        // TBranchElement v8 and v9 store fClassVersion as Int_t (i32); v10 narrowed it to Version_t (i16).
        let class_version = if kind_version >= 10 {
            c.i16()? as i32
        } else {
            c.i32()?
        };
        let (element_id, element_type, streamer_type) = (c.i32()?, c.i32()?, c.i32()?);
        if let Some(extras) = &mut refs.extras {
            if c.pos() + 4 <= end {
                extras.branches[extras_at].element_max = Some(c.i32()?);
            }
        }
        (
            class_name,
            checksum,
            class_version,
            element_id,
            element_type,
            streamer_type,
        )
    } else {
        (String::new(), 0, 0, -1, 0, -1)
    };
    c.seek(end)?;
    if write_basket < 0 || (write_basket as usize) > max_baskets {
        return Err(c.error(format!(
            "branch {name}: fWriteBasket {write_basket} exceeds fMaxBaskets {max_baskets}"
        )));
    }
    Ok(Branch {
        name,
        title,
        kind: class.to_string(),
        version: kind_version,
        class_name,
        compress,
        basket_size,
        entry_offset_len,
        write_basket,
        entry_number,
        split_level,
        entries,
        first_entry,
        tot_bytes,
        zip_bytes,
        basket_bytes,
        basket_entry,
        basket_seek,
        embedded_baskets,
        kept_unread,
        branches,
        leaves,
        element_type,
        streamer_type,
        checksum,
        class_version,
        element_id,
    })
}

/// Parse the `TObjArray` of leaves: the class decides the value type; a
/// `TLeafElement` carries its streamer type code after the `TLeaf` base. A
/// leaf written earlier in the tree object comes as a reference to it.
fn parse_leaf_array(c: &mut Cursor, refs: &mut Refs, branch: usize) -> Result<Vec<Leaf>> {
    let header = c.version()?;
    c.tobject()?;
    let _name = c.string()?;
    let n = c.i32()?;
    let _lower_bound = c.i32()?;
    let mut out = Vec::new();
    for slot in 0..n.max(0) as usize {
        if let Some(leaf) = read_leaf(c, refs, Some((branch, slot)), 0)? {
            out.push(leaf);
        }
    }
    if let Some(end) = header.end {
        c.seek(end)?;
    }
    Ok(out)
}

/// One leaf object (or a reference to one already read) at the cursor; `None`
/// for a null, an unknown reference or an object that is not a `TLeaf*`. `place` is the branch and the slot of its
/// `fLeaves` being read, `None` for the counter written inside another leaf.
fn read_leaf(
    c: &mut Cursor,
    refs: &mut Refs,
    place: Option<(usize, usize)>,
    depth: usize,
) -> Result<Option<Leaf>> {
    if depth > MAX_TREE_DEPTH {
        return Err(c.error(format!(
            "leaf counter chain nested deeper than {MAX_TREE_DEPTH} levels"
        )));
    }
    let (class, end, at) = match read_object_any(c, refs)? {
        Element::Null => return Ok(None),
        Element::Reference(at) => return Ok(refs.leaves.get(&at).cloned()),
        Element::Object { class, end, at } => (class, end, at),
    };
    if !class.starts_with("TLeaf") {
        c.seek(end)?;
        return Ok(None);
    }
    let leaf_version = c.version()?;
    let base = c.version()?;
    let (name, title) = c.tnamed()?;
    let len = c.i32()?;
    let _len_type = c.i32()?;
    let offset = c.i32()?;
    let has_range = c.u8()? != 0;
    let unsigned = c.u8()? != 0;
    // fLeafCount: the counter leaf, written in full the first time and as a reference after that.
    let counter_leaf = read_leaf(c, refs, None, depth + 1)?;
    let (count, leaf_count_at) = match counter_leaf {
        Some(counter) => (Some(counter.name), (counter.at != 0).then_some(counter.at)),
        None => (None, None),
    };
    if let Some(base_end) = base.end {
        c.seek(base_end)?;
    }
    if let Some(extras) = &mut refs.extras {
        if has_range && leaf_version.version == 1 {
            if let Some(range) = LeafRange::read(c, &class, unsigned)? {
                if let Some((branch, slot)) = place {
                    extras.branches[branch].leaf_ranges.insert(slot, range);
                }
                merge_leaf_ranges(&mut extras.leaf_ranges_by_name, [(name.clone(), range)]);
            }
        }
    }
    let mut element_type = -1;
    if class == "TLeafElement" {
        let _id = c.i32()?;
        element_type = c.i32()?;
    }
    c.seek(end)?;
    let leaf = Leaf {
        name,
        title,
        class,
        len,
        offset,
        unsigned,
        element_type,
        count,
        at,
        leaf_count_at,
    };
    refs.leaves.insert(at, leaf.clone());
    Ok(Some(leaf))
}

/// The `TObjArray` `fBaskets`: null where a basket went to the file, a `TBasket` from slot `fWriteBasket` on where
/// ROOT kept one in the record (the last basket, still in memory at close). A kept basket this reader cannot
/// interpret is left out, with why, said when its entries are asked for.
fn parse_basket_array(
    c: &mut Cursor,
    refs: &mut Refs,
    write_basket: usize,
    branch: &str,
) -> Result<(Vec<Basket>, Option<String>)> {
    let header = c.version()?;
    c.tobject()?;
    let _name = c.string()?;
    let n = c.i32()?;
    let _lower_bound = c.i32()?;
    let (mut out, mut unread) = (Vec::new(), None);
    for slot in 0..n.max(0) as usize {
        if let Element::Object { class, end, .. } = read_object_any(c, refs)? {
            if class == "TBasket" && slot >= write_basket {
                match embedded_basket(c, slot, branch) {
                    Ok(basket) if c.pos() <= end => out.push(basket),
                    Ok(_) => {
                        unread = Some(format!(
                            "basket {slot} kept in the branch record runs past its end"
                        ))
                    }
                    Err(e) => unread = Some(e.to_string()),
                }
            }
            c.seek(end)?;
        }
    }
    if let Some(end) = header.end {
        c.seek(end)?;
    }
    Ok((out, unread))
}

/// A basket as `TBasket::Streamer` writes it into the branch record: its key and header, its entry offsets (when
/// entries differ in size), then its first `fLast` buffer bytes uncompressed, the first `fKeylen` of them a copy of
/// the header. Its `data` is laid out as that of a basket read from the file: the entries, then the offset table.
fn embedded_basket(c: &mut Cursor, index: usize, branch: &str) -> Result<Basket> {
    let key = parse_key(c)?;
    if key.name != branch {
        return Err(c.error(format!(
            "basket {index} kept in the record of branch {branch} belongs to branch {}",
            key.name
        )));
    }
    let version = c.u16()?;
    let _buffer_size = c.i32()?;
    // A negative fNevBufSize is followed by the basket's IO bits.
    if c.i32()? < 0 {
        c.skip(1)?;
    }
    let nev_buf = c.i32()?;
    let last = c.i32()?;
    let flag = c.u8()?;
    let key_len = key.key_len as usize;
    // The flag: 80 and up, offsets left for the reader to rebuild; under 11, no buffer kept (1: offsets alone); else
    // ending in 1, offsets stored, and in 2, entries of one size.
    if version < 2 || !(11..80).contains(&flag) || nev_buf < 0 || last < key_len as i32 {
        return Err(c.error(format!(
            "basket {index} kept in the branch record is not one this reader reads (flag {flag})"
        )));
    }
    let mut table = Vec::new();
    if flag % 10 != 2 && nev_buf > 0 {
        let n = c.i32()?;
        if n < nev_buf || n as usize > c.remaining() / 4 {
            return Err(c.error(format!(
                "basket {index}: {n} entry offsets for {nev_buf} entries"
            )));
        }
        table.extend_from_slice(&n.to_be_bytes());
        // Offsets once carried a displacement in their top byte (flags 21 to 39).
        let mask = if (21..40).contains(&flag) {
            0x00ff_ffff
        } else {
            -1
        };
        for _ in 0..n {
            table.extend_from_slice(&(c.i32()? & mask).to_be_bytes());
        }
        // Then the displacements (flags above 40), which this reader does not use.
        if flag > 40 {
            let n = c.i32()?.max(0) as usize;
            c.skip(n.saturating_mul(4))?;
        }
    }
    let buffer = c.bytes(last as usize)?;
    let mut data = buffer[key_len..].to_vec();
    data.extend(table);
    Ok(Basket {
        index,
        key,
        nev_buf,
        last,
        first_entry: 0,
        data,
    })
}

/// A TTree's fEntries from the start of its record alone (a few hundred bytes are enough): the
/// record's own version, its TNamed, TAttLine, TAttFill and TAttMarker, then fEntries, as
/// `parse_tree` reads them. The record's byte count is not checked against what is given, since it
/// runs to the end of every branch record; `None` when the start does not read as a TTree.
pub fn entries_from_start(start: &[u8]) -> Option<i64> {
    let mut c = Cursor::new(start, 0);
    let first = c.u32().ok()?;
    if first & crate::cursor::BYTE_COUNT_MASK == 0 || !(16..=20).contains(&c.u16().ok()?) {
        return None;
    }
    c.tnamed().ok()?;
    c.skip_versioned("TAttLine").ok()?;
    c.skip_versioned("TAttFill").ok()?;
    c.skip_versioned("TAttMarker").ok()?;
    c.i64().ok()
}

pub fn parse_tree(object: &[u8], origin: u64) -> Result<Tree> {
    parse_tree_record(object, origin, &mut Refs::default())
}

/// A tree, with what else its record says of it.
pub(crate) fn parse_tree_with_extras(object: &[u8], origin: u64) -> Result<(Tree, TreeExtras)> {
    let mut refs = Refs {
        extras: Some(TreeExtras::default()),
        ..Refs::default()
    };
    let tree = parse_tree_record(object, origin, &mut refs)?;
    Ok((tree, refs.extras.unwrap_or_default()))
}

fn parse_tree_record(object: &[u8], origin: u64, refs: &mut Refs) -> Result<Tree> {
    let mut c = Cursor::new(object, origin);
    let header = c.version()?;
    let version = header.version;
    if !(16..=20).contains(&version) {
        return Err(Error::Unsupported(format!("TTree version {version}")));
    }
    let (name, title) = c.tnamed()?;
    c.skip_versioned("TAttLine")?;
    c.skip_versioned("TAttFill")?;
    c.skip_versioned("TAttMarker")?;
    let entries = c.i64()?;
    let _tot_bytes = c.i64()?;
    let _zip_bytes = c.i64()?;
    let saved_bytes = c.i64()?;
    let flushed_bytes = if version >= 18 { c.i64()? } else { 0 };
    if let Some(extras) = &mut refs.extras {
        extras.saved_bytes = saved_bytes;
        extras.flushed_bytes = flushed_bytes;
    }
    let _weight = c.f64()?;
    let _timer_interval = c.i32()?;
    let _scan_field = c.i32()?;
    let _update = c.i32()?;
    if version >= 17 {
        let _default_entry_offset_len = c.i32()?;
    }
    let n_cluster_range = if version >= 19 { c.i32()? } else { 0 };
    let _max_entries = c.i64()?;
    let _max_entry_loop = c.i64()?;
    let _max_virtual_size = c.i64()?;
    let _auto_save = c.i64()?;
    let auto_flush = if version >= 18 { c.i64()? } else { 0 };
    let _estimate = c.i64()?;
    let (cluster_range_end, cluster_size) = if version >= 19 {
        if n_cluster_range < 0 {
            return Err(c.error(format!("negative fNClusterRange {n_cluster_range}")));
        }
        let has_end = c.u8()?;
        let ends = if has_end != 0 {
            c.i64_array(n_cluster_range as usize)?
        } else {
            Vec::new()
        };
        let has_size = c.u8()?;
        let sizes = if has_size != 0 {
            c.i64_array(n_cluster_range as usize)?
        } else {
            Vec::new()
        };
        (ends, sizes)
    } else {
        (Vec::new(), Vec::new())
    };
    if version >= 20 {
        c.skip_versioned("TIOFeatures")?;
    }
    let mut unread_branches = Vec::new();
    let branches = parse_branch_array(&mut c, refs, 0, &mut unread_branches)?;
    Ok(Tree {
        name,
        title,
        version,
        entries,
        branches,
        unread_branches,
        auto_flush,
        cluster_range_end,
        cluster_size,
        aliases: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    fn basket(bytes: usize) -> Arc<Basket> {
        let key = Key {
            nbytes: 0,
            version: 0,
            obj_len: 0,
            datime: 0,
            key_len: 0,
            cycle: 0,
            seek_key: 0,
            seek_pdir: 0,
            class_name: String::new(),
            name: String::new(),
            title: String::new(),
        };
        Arc::new(Basket {
            index: 0,
            key,
            nev_buf: 0,
            last: 0,
            first_entry: 0,
            data: vec![0; bytes],
        })
    }
    #[test]
    fn basket_cache_is_bounded_by_count_and_bytes() {
        let cache = BasketCache::new(3);
        for i in 0..5 {
            cache.insert(1000 + i, basket(10));
        }
        assert_eq!((cache.stats().2, cache.bytes()), (3, 30));
        assert!(cache.contains(1004) && !cache.contains(1001));
        // A hit makes a basket the most recent: the next insert evicts the least recently used one instead.
        assert!(cache.get(1002).is_some());
        cache.insert(1005, basket(10));
        assert!(
            cache.contains(1002)
                && !cache.contains(1003)
                && cache.contains(1004)
                && cache.contains(1005)
        );
        // Replacing a resident basket keeps one copy and its bytes right.
        cache.insert(1005, basket(20));
        assert_eq!((cache.stats().2, cache.bytes()), (3, 40));
        let big = MAX_BASKET_CACHE_BYTES / 2 + 1;
        cache.insert(5000, basket(big));
        cache.insert(6000, basket(big));
        assert!(cache.bytes() <= MAX_BASKET_CACHE_BYTES, "{}", cache.bytes());
        assert!(cache.contains(6000), "the newest basket stays");
    }

    #[test]
    fn raising_the_basket_cache_never_lowers_it() {
        let cache = BasketCache::new(3);
        let fill = || (0..5).for_each(|i| cache.insert(1000 + i, basket(10)));
        cache.raise_capacity(2);
        fill();
        assert_eq!(cache.stats().2, 3, "a bound above what is asked stays");
        cache.raise_capacity(5);
        fill();
        assert_eq!(cache.stats().2, 5);
    }

    #[test]
    fn aliases_are_strict() {
        let mut tree = Tree::with_branches("analysis", &["jet_pt", "Jet_pt", "run", "evt"]);
        assert_eq!(
            tree.branch("Jet_pt").map(|b| b.name.as_str()),
            Some("Jet_pt")
        );
        tree.aliases = Some(
            [
                ("Jet_pt".to_string(), "jet_pt".to_string()),
                ("event".to_string(), "evt".to_string()),
                ("Muon_pt".to_string(), "absent".to_string()),
            ]
            .into_iter()
            .collect(),
        );
        // A canonical name finds its stored branch; an unmapped name finds nothing, even where the tree has a branch
        // of that name (run), and a stored name is not a canonical one.
        assert_eq!(
            tree.branch("Jet_pt").map(|b| b.name.as_str()),
            Some("jet_pt")
        );
        assert_eq!(tree.branch("event").map(|b| b.name.as_str()), Some("evt"));
        assert!(
            tree.branch("run").is_none()
                && tree.branch("evt").is_none()
                && tree.branch("Muon_pt").is_none()
        );
        // The stored branches stay reachable by their own names.
        assert_eq!(
            tree.stored_branch("run").map(|b| b.name.as_str()),
            Some("run")
        );
        assert_eq!(
            tree.stored_branch("Jet_pt").map(|b| b.name.as_str()),
            Some("Jet_pt")
        );
    }
}
