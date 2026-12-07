//! Multi-file dataset readers (`TreeChain`, `RNTupleChain`) over any ordered list of [`ByteSource`]s.
//!
//! Each chain exposes a single contiguous entry space `0..entries()` across its files, performs
//! coalesced reads per file, checks type/layout compatibility across file boundaries, and aggregates
//! [`ReadStats`] across all underlying files.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::OnceLock;

use crate::bulk::{NestedValues, Values};
use crate::error::{Error, Result};
use crate::file::RootFile;
use crate::members::StreamedObject;
use crate::rntuple::{FieldData, RNTuple};
use crate::source::{ByteSource, ReadStats};
use crate::tree::Tree;

/// Merge two [`Values`] chunks read from consecutive files of a chain, checking matching kind and shape.
fn extend_values(dst: &mut Values, src: Values, branch: &str) -> Result<()> {
    if dst.kind != src.kind {
        return Err(Error::Unsupported(format!(
            "branch {branch}: type mismatch across files ({:?} vs {:?})",
            dst.kind, src.kind
        )));
    }
    match (&mut dst.counts, src.counts) {
        (Some(a), Some(b)) => a.extend(b),
        (None, None) => {}
        (Some(a), None) => {
            let n = src.bytes.len() / src.kind.size();
            a.extend(std::iter::repeat_n(1usize, n));
        }
        (None, Some(b)) => {
            let n = dst.bytes.len() / dst.kind.size();
            let mut counts = vec![1usize; n];
            counts.extend(b);
            dst.counts = Some(counts);
        }
    }
    dst.bytes.extend(src.bytes);
    Ok(())
}

/// Merge two [`NestedValues`] chunks read from consecutive files of a chain.
fn extend_nested(dst: &mut NestedValues, src: NestedValues, branch: &str) -> Result<()> {
    if dst.kind != src.kind || dst.offsets.len() != src.offsets.len() {
        return Err(Error::Unsupported(format!(
            "branch {branch}: nested vector layout mismatch across files ({:?} depth {} vs {:?} depth {})",
            dst.kind,
            dst.offsets.len(),
            src.kind,
            src.offsets.len()
        )));
    }
    for (a, b) in dst.offsets.iter_mut().zip(src.offsets) {
        let base = *a.last().unwrap_or(&0);
        a.extend(b.into_iter().skip(1).map(|o| o.saturating_add(base)));
    }
    dst.bytes.extend(src.bytes);
    Ok(())
}

/// Aggregate [`ReadStats`] across all files in a slice.
fn aggregate_stats<S: ByteSource>(files: &[RootFile<S>]) -> ReadStats {
    let mut total = ReadStats::default();
    for f in files {
        let s = f.stats();
        total.requests = total.requests.saturating_add(s.requests);
        total.bytes = total.bytes.saturating_add(s.bytes);
        total.ranges.extend(s.ranges);
    }
    total
}

/// Per-file [`ReadStats`] paired with each source's description.
fn per_file_stats<S: ByteSource>(files: &[RootFile<S>]) -> Vec<(String, ReadStats)> {
    files.iter().map(|f| (f.source().describe(), f.stats())).collect()
}

// ---------------------------------------------------------------------------
// TreeChain

/// A `TChain`-like ordered multi-file reader for a `TTree` (or `TNtuple`/`TNtupleD`) at a common path.
///
/// Opening a chain indexes each file's entry count cheaply via [`RootFile::tree_entries`]; individual
/// file [`Tree`] metadata is parsed lazily on first read of that file and cached.
pub struct TreeChain<S: ByteSource> {
    tree_path: String,
    files: Vec<RootFile<S>>,
    trees: Vec<OnceLock<Tree>>,
    /// Per-file entry counts.
    file_entries: Vec<i64>,
    /// Cumulative entry boundaries, length `files.len() + 1`, starting at `0`.
    starts: Vec<i64>,
    /// Thread count for parallel basket decompression propagated to underlying files.
    decompression_threads: AtomicUsize,
}

#[cfg(feature = "remote")]
impl TreeChain<crate::remote::AnySource> {
    /// Open a chain over local paths and/or remote URLs (`root://`, `davs://`, `https://`,
    /// `http://`), sharing one [`crate::remote::RemoteClient`] across all remote files.
    pub fn open_any<L: AsRef<str>>(
        locations: &[L],
        tree_path: impl Into<String>,
        options: &crate::remote::RemoteOptions,
    ) -> Result<Self> {
        let sources = crate::remote::AnySource::open_many(locations, options)?;
        Self::open(sources, tree_path)
    }
}

impl<S: ByteSource> TreeChain<S> {
    /// Open `sources` in order as a chain of trees at `tree_path` (top-level name or `dir/sub/name`).
    pub fn open(sources: Vec<S>, tree_path: impl Into<String>) -> Result<Self> {
        let files = sources.into_iter().map(RootFile::open).collect::<Result<Vec<_>>>()?;
        Self::from_files(files, tree_path)
    }

    /// Build a chain from already-opened [`RootFile`]s.
    pub fn from_files(files: Vec<RootFile<S>>, tree_path: impl Into<String>) -> Result<Self> {
        let tree_path = tree_path.into();
        let mut file_entries = Vec::with_capacity(files.len());
        let mut starts = Vec::with_capacity(files.len() + 1);
        let mut total = 0i64;
        starts.push(0);
        for file in &files {
            let n = file.tree_entries(&tree_path)?;
            if n < 0 {
                return Err(Error::format(0, format!("tree {tree_path} in {} reports negative entries {n}", file.source().describe())));
            }
            total = total
                .checked_add(n)
                .ok_or_else(|| Error::format(0, format!("chain total entries overflow for tree {tree_path}")))?;
            file_entries.push(n);
            starts.push(total);
        }
        let trees = (0..files.len()).map(|_| OnceLock::new()).collect();
        let decompression_threads = AtomicUsize::new(files.first().map_or(0, RootFile::decompression_threads));
        Ok(TreeChain { tree_path, files, trees, file_entries, starts, decompression_threads })
    }

    /// The tree path read from every file in the chain.
    pub fn tree_path(&self) -> &str {
        &self.tree_path
    }

    /// Underlying opened files in chain order.
    pub fn files(&self) -> &[RootFile<S>] {
        &self.files
    }

    /// Entry count of each file in chain order.
    pub fn file_entries(&self) -> &[i64] {
        &self.file_entries
    }

    /// Total entries across all files in the chain.
    pub fn entries(&self) -> i64 {
        *self.starts.last().unwrap_or(&0)
    }

    /// Locate global `entry` as `(file_index, local_entry)`; `None` when out of range.
    pub fn file_for(&self, entry: i64) -> Option<(usize, i64)> {
        if entry < 0 || entry >= self.entries() {
            return None;
        }
        // Largest i such that starts[i] <= entry and starts[i] < starts[i + 1] (skips 0-entry files).
        let idx = self.starts.partition_point(|&s| s <= entry).checked_sub(1)?;
        Some((idx, entry - self.starts[idx]))
    }

    /// Lazily parse and return the [`Tree`] metadata of file `index`.
    pub fn tree(&self, index: usize) -> Result<&Tree> {
        let file = self.files.get(index).ok_or_else(|| Error::KeyNotFound(format!("chain has no file index {index}")))?;
        if let Some(tree) = self.trees[index].get() {
            return Ok(tree);
        }
        let tree = file.tree_at(&self.tree_path)?;
        let _ = self.trees[index].set(tree);
        Ok(self.trees[index].get().expect("just initialized"))
    }

    /// Aggregated [`ReadStats`] summed across all files in the chain.
    pub fn stats(&self) -> ReadStats {
        aggregate_stats(&self.files)
    }

    /// Per-file `(source_description, ReadStats)` breakdown.
    pub fn file_stats(&self) -> Vec<(String, ReadStats)> {
        per_file_stats(&self.files)
    }

    /// Set the thread count used for parallel basket decompression on every file in the chain.
    ///
    /// - `0` (default): automatic (`available_parallelism().min(8)`).
    /// - `1`: single-threaded.
    /// - `N > 1`: up to `N` worker threads (capped at 32).
    pub fn set_decompression_threads(&self, threads: usize) {
        self.decompression_threads.store(threads, Ordering::Relaxed);
        for file in &self.files {
            file.set_decompression_threads(threads);
        }
    }

    /// Configured decompression thread setting (`0` = auto, `1` = single-threaded, `N > 1` = up to `N`).
    pub fn decompression_threads(&self) -> usize {
        self.decompression_threads.load(Ordering::Relaxed)
    }

    /// Slices `(file_index, local_first, local_last)` covering global `first..last`.
    fn slices(&self, first: i64, last: i64) -> Result<Vec<(usize, i64, i64)>> {
        let total = self.entries();
        if first < 0 || first > last || last > total {
            let entry = if first < 0 || first > last { first } else { last };
            return Err(Error::EntryOutOfRange { entry, entries: total });
        }
        if first == last {
            return Ok(Vec::new());
        }
        let start_idx = self.starts.partition_point(|&s| s <= first).saturating_sub(1);
        let mut out = Vec::new();
        for i in start_idx..self.files.len() {
            let f_start = self.starts[i];
            let f_end = self.starts[i + 1];
            if f_start >= last {
                break;
            }
            if f_end <= first || f_start == f_end {
                continue;
            }
            out.push((i, first.max(f_start) - f_start, last.min(f_end) - f_start));
        }
        Ok(out)
    }

    /// Read numeric branch `branch_path` across global entries `first..last` (coalesced per file).
    pub fn read_range(&self, branch_path: &str, first: i64, last: i64) -> Result<Values> {
        let slices = self.slices(first, last)?;
        if slices.is_empty() {
            // Return an empty Values of the branch's Kind from the first file if available.
            if !self.files.is_empty() {
                let tree = self.tree(0)?;
                let branch = tree.branch(branch_path).ok_or_else(|| Error::BranchNotFound(branch_path.to_string()))?;
                return self.files[0].read_range(branch, 0, 0);
            }
            return Err(Error::BranchNotFound(branch_path.to_string()));
        }
        let mut acc: Option<Values> = None;
        for (idx, lo, hi) in slices {
            let tree = self.tree(idx)?;
            let branch = tree.branch(branch_path).ok_or_else(|| Error::BranchNotFound(branch_path.to_string()))?;
            let chunk = self.files[idx].read_range(branch, lo, hi)?;
            match &mut acc {
                Some(dst) => extend_values(dst, chunk, branch_path)?,
                None => acc = Some(chunk),
            }
        }
        Ok(acc.expect("non-empty slices"))
    }

    /// Read multiple numeric branches across global entries `first..last`, coalescing I/O and
    /// decompressing baskets in parallel across all requested branches within each file.
    pub fn read_branches(&self, branch_paths: &[&str], first: i64, last: i64) -> Result<Vec<Values>> {
        let slices = self.slices(first, last)?;
        if branch_paths.is_empty() {
            return Ok(Vec::new());
        }
        if slices.is_empty() {
            if !self.files.is_empty() {
                let tree = self.tree(0)?;
                let branches = branch_paths
                    .iter()
                    .map(|&p| tree.branch(p).ok_or_else(|| Error::BranchNotFound(p.to_string())))
                    .collect::<Result<Vec<_>>>()?;
                return self.files[0].read_branches(&branches, 0, 0);
            }
            return Err(Error::BranchNotFound(branch_paths[0].to_string()));
        }
        let mut acc: Option<Vec<Values>> = None;
        for (idx, lo, hi) in slices {
            let tree = self.tree(idx)?;
            let branches = branch_paths
                .iter()
                .map(|&p| tree.branch(p).ok_or_else(|| Error::BranchNotFound(p.to_string())))
                .collect::<Result<Vec<_>>>()?;
            let chunks = self.files[idx].read_branches(&branches, lo, hi)?;
            match &mut acc {
                Some(dsts) => {
                    for ((dst, chunk), &path) in dsts.iter_mut().zip(chunks).zip(branch_paths) {
                        extend_values(dst, chunk, path)?;
                    }
                }
                None => acc = Some(chunks),
            }
        }
        Ok(acc.expect("non-empty slices"))
    }

    /// Read nested numeric vector branch `branch_path` across global entries `first..last`.
    pub fn read_nested_range(&self, branch_path: &str, first: i64, last: i64) -> Result<NestedValues> {
        let slices = self.slices(first, last)?;
        if slices.is_empty() {
            if !self.files.is_empty() {
                let tree = self.tree(0)?;
                let branch = tree.branch(branch_path).ok_or_else(|| Error::BranchNotFound(branch_path.to_string()))?;
                return self.files[0].read_nested_range(branch, 0, 0);
            }
            return Err(Error::BranchNotFound(branch_path.to_string()));
        }
        let mut acc: Option<NestedValues> = None;
        for (idx, lo, hi) in slices {
            let tree = self.tree(idx)?;
            let branch = tree.branch(branch_path).ok_or_else(|| Error::BranchNotFound(branch_path.to_string()))?;
            let chunk = self.files[idx].read_nested_range(branch, lo, hi)?;
            match &mut acc {
                Some(dst) => extend_nested(dst, chunk, branch_path)?,
                None => acc = Some(chunk),
            }
        }
        Ok(acc.expect("non-empty slices"))
    }

    /// Read scalar string branch (`std::string`, `TString`, `TLeafC`) across global entries `first..last`.
    pub fn read_strings(&self, branch_path: &str, first: i64, last: i64) -> Result<Vec<String>> {
        let slices = self.slices(first, last)?;
        let mut out = Vec::with_capacity((last - first).max(0) as usize);
        for (idx, lo, hi) in slices {
            let tree = self.tree(idx)?;
            let branch = tree.branch(branch_path).ok_or_else(|| Error::BranchNotFound(branch_path.to_string()))?;
            out.extend(self.files[idx].read_strings(branch, lo, hi)?);
        }
        Ok(out)
    }

    /// Read string-vector branch (`std::vector<std::string>` or `std::vector<TString>`) across `first..last`.
    pub fn read_string_vectors(&self, branch_path: &str, first: i64, last: i64) -> Result<Vec<Vec<String>>> {
        let slices = self.slices(first, last)?;
        let mut out = Vec::with_capacity((last - first).max(0) as usize);
        for (idx, lo, hi) in slices {
            let tree = self.tree(idx)?;
            let branch = tree.branch(branch_path).ok_or_else(|| Error::BranchNotFound(branch_path.to_string()))?;
            out.extend(self.files[idx].read_string_vectors(branch, lo, hi)?);
        }
        Ok(out)
    }

    /// Read unsplit object or `std::vector<Object>` branch across global entries `first..last`.
    pub fn read_object_range(&self, branch_path: &str, first: i64, last: i64) -> Result<Vec<StreamedObject>> {
        let slices = self.slices(first, last)?;
        let mut out = Vec::with_capacity((last - first).max(0) as usize);
        for (idx, lo, hi) in slices {
            let tree = self.tree(idx)?;
            let branch = tree.branch(branch_path).ok_or_else(|| Error::BranchNotFound(branch_path.to_string()))?;
            out.extend(self.files[idx].read_object_range(branch, lo, hi)?);
        }
        Ok(out)
    }

    /// Iterate numeric branch `branch_path` across the entire chain in chunks of `batch_size` entries.
    pub fn iter_range<'a>(&'a self, branch_path: &'a str, batch_size: i64) -> TreeBatchIter<'a, S> {
        TreeBatchIter {
            chain: self,
            branch: branch_path,
            cursor: 0,
            total: self.entries(),
            batch_size: batch_size.max(1),
        }
    }
}

/// Chunked iterator over a numeric branch in a [`TreeChain`].
pub struct TreeBatchIter<'a, S: ByteSource> {
    chain: &'a TreeChain<S>,
    branch: &'a str,
    cursor: i64,
    total: i64,
    batch_size: i64,
}

impl<S: ByteSource> Iterator for TreeBatchIter<'_, S> {
    type Item = Result<Values>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.cursor >= self.total {
            return None;
        }
        let first = self.cursor;
        let last = first.saturating_add(self.batch_size).min(self.total);
        self.cursor = last;
        Some(self.chain.read_range(self.branch, first, last))
    }
}

// ---------------------------------------------------------------------------
// RNTupleChain

/// An ordered multi-file reader for a Format 1.0 `ROOT::RNTuple` at a common path.
pub struct RNTupleChain<S: ByteSource> {
    ntuple_path: String,
    files: Vec<RootFile<S>>,
    ntuples: Vec<RNTuple>,
    file_entries: Vec<u64>,
    starts: Vec<u64>,
    decompression_threads: AtomicUsize,
}

#[cfg(feature = "remote")]
impl RNTupleChain<crate::remote::AnySource> {
    /// Open a Format 1.0 `ROOT::RNTuple` chain over local paths and/or remote URLs (`root://`,
    /// `davs://`, `https://`, `http://`), sharing one [`crate::remote::RemoteClient`].
    pub fn open_any<L: AsRef<str>>(
        locations: &[L],
        ntuple_path: impl Into<String>,
        options: &crate::remote::RemoteOptions,
    ) -> Result<Self> {
        let sources = crate::remote::AnySource::open_many(locations, options)?;
        Self::open(sources, ntuple_path)
    }
}

impl<S: ByteSource> RNTupleChain<S> {
    /// Open `sources` in order as a chain of RNTuples at `ntuple_path`.
    pub fn open(sources: Vec<S>, ntuple_path: impl Into<String>) -> Result<Self> {
        let files = sources.into_iter().map(RootFile::open).collect::<Result<Vec<_>>>()?;
        Self::from_files(files, ntuple_path)
    }

    /// Build a chain from already-opened [`RootFile`]s.
    pub fn from_files(files: Vec<RootFile<S>>, ntuple_path: impl Into<String>) -> Result<Self> {
        let ntuple_path = ntuple_path.into();
        let mut ntuples = Vec::with_capacity(files.len());
        let mut file_entries = Vec::with_capacity(files.len());
        let mut starts = Vec::with_capacity(files.len() + 1);
        let mut total = 0u64;
        starts.push(0);
        for file in &files {
            let nt = file.rntuple_at(&ntuple_path)?;
            total = total
                .checked_add(nt.entries)
                .ok_or_else(|| Error::format(0, format!("chain total entries overflow for RNTuple {ntuple_path}")))?;
            file_entries.push(nt.entries);
            starts.push(total);
            ntuples.push(nt);
        }
        let decompression_threads = AtomicUsize::new(files.first().map_or(0, RootFile::decompression_threads));
        Ok(RNTupleChain { ntuple_path, files, ntuples, file_entries, starts, decompression_threads })
    }

    /// The RNTuple path read from every file in the chain.
    pub fn ntuple_path(&self) -> &str {
        &self.ntuple_path
    }

    /// Underlying opened files in chain order.
    pub fn files(&self) -> &[RootFile<S>] {
        &self.files
    }

    /// Parsed [`RNTuple`] descriptors in chain order.
    pub fn ntuples(&self) -> &[RNTuple] {
        &self.ntuples
    }

    /// Entry count of each file in chain order.
    pub fn file_entries(&self) -> &[u64] {
        &self.file_entries
    }

    /// Total entries across all files in the chain.
    pub fn entries(&self) -> u64 {
        *self.starts.last().unwrap_or(&0)
    }

    /// Locate global `entry` as `(file_index, local_entry)`; `None` when out of range.
    pub fn file_for(&self, entry: u64) -> Option<(usize, u64)> {
        if entry >= self.entries() {
            return None;
        }
        let idx = self.starts.partition_point(|&s| s <= entry).checked_sub(1)?;
        Some((idx, entry - self.starts[idx]))
    }

    /// Aggregated [`ReadStats`] summed across all files in the chain.
    pub fn stats(&self) -> ReadStats {
        aggregate_stats(&self.files)
    }

    /// Per-file `(source_description, ReadStats)` breakdown.
    pub fn file_stats(&self) -> Vec<(String, ReadStats)> {
        per_file_stats(&self.files)
    }

    /// Set the thread count used for parallel page decompression on every file in the chain.
    ///
    /// - `0` (default): automatic (`available_parallelism().min(8)`).
    /// - `1`: single-threaded.
    /// - `N > 1`: up to `N` worker threads (capped at 32).
    pub fn set_decompression_threads(&self, threads: usize) {
        self.decompression_threads.store(threads, Ordering::Relaxed);
        for file in &self.files {
            file.set_decompression_threads(threads);
        }
    }

    /// Configured decompression thread setting (`0` = auto, `1` = single-threaded, `N > 1` = up to `N`).
    pub fn decompression_threads(&self) -> usize {
        self.decompression_threads.load(Ordering::Relaxed)
    }

    fn slices(&self, first: u64, last: u64) -> Result<Vec<(usize, u64, u64)>> {
        let total = self.entries();
        if first > last || last > total {
            let entry = if first > last { first } else { last };
            return Err(Error::EntryOutOfRange {
                entry: entry.min(i64::MAX as u64) as i64,
                entries: total.min(i64::MAX as u64) as i64,
            });
        }
        if first == last {
            return Ok(Vec::new());
        }
        let start_idx = self.starts.partition_point(|&s| s <= first).saturating_sub(1);
        let mut out = Vec::new();
        for i in start_idx..self.files.len() {
            let f_start = self.starts[i];
            let f_end = self.starts[i + 1];
            if f_start >= last {
                break;
            }
            if f_end <= first || f_start == f_end {
                continue;
            }
            out.push((i, first.max(f_start) - f_start, last.min(f_end) - f_start));
        }
        Ok(out)
    }

    /// Read field `field_path` (top-level or dotted subfield path) across global entries `first..last`.
    pub fn read_field(&self, field_path: &str, first: u64, last: u64) -> Result<FieldData> {
        let slices = self.slices(first, last)?;
        if slices.is_empty() {
            if !self.files.is_empty() {
                return self.files[0].read_field(&self.ntuples[0], field_path, 0, 0);
            }
            return Err(Error::KeyNotFound(format!("empty RNTupleChain has no field {field_path}")));
        }
        let mut acc: Option<FieldData> = None;
        for (idx, lo, hi) in slices {
            let chunk = self.files[idx].read_field(&self.ntuples[idx], field_path, lo, hi)?;
            match &mut acc {
                Some(dst) => dst.extend_checked(chunk)?,
                None => acc = Some(chunk),
            }
        }
        Ok(acc.expect("non-empty slices"))
    }

    /// Read multiple fields across global entries `first..last`, coalescing page I/O and
    /// decompressing pages in parallel across all requested fields within each file.
    pub fn read_fields(&self, field_paths: &[&str], first: u64, last: u64) -> Result<Vec<FieldData>> {
        let slices = self.slices(first, last)?;
        if field_paths.is_empty() {
            return Ok(Vec::new());
        }
        if slices.is_empty() {
            if !self.files.is_empty() {
                return self.files[0].read_fields(&self.ntuples[0], field_paths, 0, 0);
            }
            return Err(Error::KeyNotFound(format!("empty RNTupleChain has no field {}", field_paths[0])));
        }
        let mut acc: Option<Vec<FieldData>> = None;
        for (idx, lo, hi) in slices {
            let chunks = self.files[idx].read_fields(&self.ntuples[idx], field_paths, lo, hi)?;
            match &mut acc {
                Some(dsts) => {
                    for (dst, chunk) in dsts.iter_mut().zip(chunks) {
                        dst.extend_checked(chunk)?;
                    }
                }
                None => acc = Some(chunks),
            }
        }
        Ok(acc.expect("non-empty slices"))
    }

    /// Iterate field `field_path` across the entire chain in chunks of `batch_size` entries.
    pub fn iter_field<'a>(&'a self, field_path: &'a str, batch_size: u64) -> RNTupleBatchIter<'a, S> {
        RNTupleBatchIter {
            chain: self,
            field: field_path,
            cursor: 0,
            total: self.entries(),
            batch_size: batch_size.max(1),
        }
    }
}

/// Chunked iterator over a field in an [`RNTupleChain`].
pub struct RNTupleBatchIter<'a, S: ByteSource> {
    chain: &'a RNTupleChain<S>,
    field: &'a str,
    cursor: u64,
    total: u64,
    batch_size: u64,
}

impl<S: ByteSource> Iterator for RNTupleBatchIter<'_, S> {
    type Item = Result<FieldData>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.cursor >= self.total {
            return None;
        }
        let first = self.cursor;
        let last = first.saturating_add(self.batch_size).min(self.total);
        self.cursor = last;
        Some(self.chain.read_field(self.field, first, last))
    }
}
