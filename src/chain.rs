//! Multi-file dataset readers (`TreeChain`, `LazyTreeChain`, `RNTupleChain`) over any ordered list
//! of [`ByteSource`]s.
//!
//! Each chain exposes a single contiguous entry space `0..entries()` across its files, performs
//! coalesced reads per file, checks type/layout compatibility across file boundaries, and aggregates
//! [`ReadStats`] across all underlying files. [`LazyTreeChain`] additionally bounds the number of
//! simultaneously open file handles via an LRU cache so chains of hundreds or thousands of files
//! never exhaust OS file-descriptor limits.

use std::collections::{BTreeMap, HashMap};
use std::iter::FusedIterator;
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use crate::bulk::{BatchState, BranchBatches, NestedValues, Values};
use crate::columns::{inventory, Kind, Shape};
use crate::error::{Error, Result};
use crate::file::RootFile;
use crate::members::StreamedObject;
use crate::rntuple::{FieldData, RNTuple};
use crate::source::{ByteSource, LocalFile, ReadStats};
use crate::tree::{Branch, Tree};

/// Default maximum number of simultaneously open files kept by [`LazyTreeChain`].
pub const DEFAULT_MAX_OPEN_FILES: usize = 16;

// ---------------------------------------------------------------------------
// Pure-Rust path glob expansion (`*` and `?` in path segments)

/// Iterative O(|pattern| * |text|) wildcard matcher supporting `*` (zero or more chars) and `?`
/// (any single char), with no recursion or exponential backtracking.
fn glob_match(pattern: &str, text: &str) -> bool {
    let p: Vec<char> = pattern.chars().collect();
    let t: Vec<char> = text.chars().collect();
    let (mut pi, mut ti) = (0usize, 0usize);
    let (mut star_pi, mut star_ti) = (None, 0usize);
    while ti < t.len() {
        if pi < p.len() && (p[pi] == '?' || p[pi] == t[ti]) {
            pi += 1;
            ti += 1;
        } else if pi < p.len() && p[pi] == '*' {
            star_pi = Some(pi);
            star_ti = ti;
            pi += 1;
        } else if let Some(sp) = star_pi {
            pi = sp + 1;
            star_ti += 1;
            ti = star_ti;
        } else {
            return false;
        }
    }
    while pi < p.len() && p[pi] == '*' {
        pi += 1;
    }
    pi == p.len()
}

/// Expand a filesystem path pattern with `*` and `?` wildcards in any path segment into a
/// deterministically sorted list of matching files.
fn expand_glob(pattern: &str) -> Result<Vec<PathBuf>> {
    if pattern.is_empty() {
        return Err(Error::Io(std::io::Error::new(
            std::io::ErrorKind::NotFound,
            "glob pattern is empty",
        )));
    }
    let mut candidates = vec![PathBuf::new()];
    for comp in Path::new(pattern).components() {
        match comp {
            Component::Prefix(p) => {
                for c in &mut candidates {
                    c.push(p.as_os_str());
                }
            }
            Component::RootDir => {
                for c in &mut candidates {
                    c.push(Component::RootDir.as_os_str());
                }
            }
            Component::CurDir => {
                for c in &mut candidates {
                    c.push(".");
                }
            }
            Component::ParentDir => {
                for c in &mut candidates {
                    c.push("..");
                }
            }
            Component::Normal(seg) => {
                let seg_str = seg.to_str();
                let is_wild = seg_str.is_some_and(|s| s.contains('*') || s.contains('?'));
                if !is_wild {
                    for c in &mut candidates {
                        c.push(seg);
                    }
                    continue;
                }
                let pat = seg_str.expect("checked above");
                let match_hidden = pat.starts_with('.');
                let mut next = Vec::new();
                for dir in candidates {
                    let read_path = if dir.as_os_str().is_empty() {
                        Path::new(".")
                    } else {
                        dir.as_path()
                    };
                    let Ok(entries) = std::fs::read_dir(read_path) else {
                        continue;
                    };
                    for entry in entries.flatten() {
                        let name = entry.file_name();
                        let Some(name_str) = name.to_str() else {
                            continue;
                        };
                        if !match_hidden && name_str.starts_with('.') {
                            continue;
                        }
                        if glob_match(pat, name_str) {
                            let joined = if dir.as_os_str().is_empty() {
                                PathBuf::from(name)
                            } else {
                                dir.join(name)
                            };
                            next.push(joined);
                        }
                    }
                }
                candidates = next;
                if candidates.is_empty() {
                    break;
                }
            }
        }
    }
    let mut files: Vec<PathBuf> = candidates.into_iter().filter(|p| p.is_file()).collect();
    files.sort();
    files.dedup();
    if files.is_empty() {
        return Err(Error::Io(std::io::Error::new(
            std::io::ErrorKind::NotFound,
            format!("glob pattern matched no files: {pattern}"),
        )));
    }
    Ok(files)
}

/// Add `src` stats into `dst`.
fn add_stats(dst: &mut ReadStats, src: ReadStats) {
    dst.requests = dst.requests.saturating_add(src.requests);
    dst.bytes = dst.bytes.saturating_add(src.bytes);
    dst.range_count = dst.range_count.saturating_add(src.range_count);
    dst.ranges.extend(src.ranges);
}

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
        total.range_count = total.range_count.saturating_add(s.range_count);
        total.ranges.extend(s.ranges);
    }
    total
}

/// Per-file [`ReadStats`] paired with each source's description.
fn per_file_stats<S: ByteSource>(files: &[RootFile<S>]) -> Vec<(String, ReadStats)> {
    files
        .iter()
        .map(|f| (f.source().describe(), f.stats()))
        .collect()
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

impl TreeChain<LocalFile> {
    /// Expand a filesystem glob `pattern` (supporting `*` and `?` in any path segment) in sorted
    /// order and open the matched local ROOT files as a [`TreeChain`] for `tree_path`.
    pub fn glob(pattern: &str, tree_path: impl Into<String>) -> Result<Self> {
        let paths = expand_glob(pattern)?;
        let sources = paths
            .into_iter()
            .map(LocalFile::open)
            .collect::<Result<Vec<_>>>()?;
        Self::open(sources, tree_path)
    }
}

impl<S: ByteSource> TreeChain<S> {
    /// Open `sources` in order as a chain of trees at `tree_path` (top-level name or `dir/sub/name`).
    pub fn open(sources: Vec<S>, tree_path: impl Into<String>) -> Result<Self> {
        let files = sources
            .into_iter()
            .map(RootFile::open)
            .collect::<Result<Vec<_>>>()?;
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
                return Err(Error::format(
                    0,
                    format!(
                        "tree {tree_path} in {} reports negative entries {n}",
                        file.source().describe()
                    ),
                ));
            }
            total = total.checked_add(n).ok_or_else(|| {
                Error::format(
                    0,
                    format!("chain total entries overflow for tree {tree_path}"),
                )
            })?;
            file_entries.push(n);
            starts.push(total);
        }
        let trees = (0..files.len()).map(|_| OnceLock::new()).collect();
        let decompression_threads =
            AtomicUsize::new(files.first().map_or(0, RootFile::decompression_threads));
        Ok(TreeChain {
            tree_path,
            files,
            trees,
            file_entries,
            starts,
            decompression_threads,
        })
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
        let idx = self
            .starts
            .partition_point(|&s| s <= entry)
            .checked_sub(1)?;
        Some((idx, entry - self.starts[idx]))
    }

    /// Lazily parse and return the [`Tree`] metadata of file `index`.
    pub fn tree(&self, index: usize) -> Result<&Tree> {
        let file = self
            .files
            .get(index)
            .ok_or_else(|| Error::KeyNotFound(format!("chain has no file index {index}")))?;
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
            let entry = if first < 0 || first > last {
                first
            } else {
                last
            };
            return Err(Error::EntryOutOfRange {
                entry,
                entries: total,
            });
        }
        if first == last {
            return Ok(Vec::new());
        }
        let start_idx = self
            .starts
            .partition_point(|&s| s <= first)
            .saturating_sub(1);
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
                let branch = tree
                    .branch(branch_path)
                    .ok_or_else(|| Error::BranchNotFound(branch_path.to_string()))?;
                return self.files[0].read_range(branch, 0, 0);
            }
            return Err(Error::BranchNotFound(branch_path.to_string()));
        }
        let mut acc: Option<Values> = None;
        for (idx, lo, hi) in slices {
            let tree = self.tree(idx)?;
            let branch = tree
                .branch(branch_path)
                .ok_or_else(|| Error::BranchNotFound(branch_path.to_string()))?;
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
    pub fn read_branches(
        &self,
        branch_paths: &[&str],
        first: i64,
        last: i64,
    ) -> Result<Vec<Values>> {
        let slices = self.slices(first, last)?;
        if branch_paths.is_empty() {
            return Ok(Vec::new());
        }
        if slices.is_empty() {
            if !self.files.is_empty() {
                let tree = self.tree(0)?;
                let branches = branch_paths
                    .iter()
                    .map(|&p| {
                        tree.branch(p)
                            .ok_or_else(|| Error::BranchNotFound(p.to_string()))
                    })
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
                .map(|&p| {
                    tree.branch(p)
                        .ok_or_else(|| Error::BranchNotFound(p.to_string()))
                })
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
    pub fn read_nested_range(
        &self,
        branch_path: &str,
        first: i64,
        last: i64,
    ) -> Result<NestedValues> {
        let slices = self.slices(first, last)?;
        if slices.is_empty() {
            if !self.files.is_empty() {
                let tree = self.tree(0)?;
                let branch = tree
                    .branch(branch_path)
                    .ok_or_else(|| Error::BranchNotFound(branch_path.to_string()))?;
                return self.files[0].read_nested_range(branch, 0, 0);
            }
            return Err(Error::BranchNotFound(branch_path.to_string()));
        }
        let mut acc: Option<NestedValues> = None;
        for (idx, lo, hi) in slices {
            let tree = self.tree(idx)?;
            let branch = tree
                .branch(branch_path)
                .ok_or_else(|| Error::BranchNotFound(branch_path.to_string()))?;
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
        let mut out = Vec::new();
        for (idx, lo, hi) in slices {
            let tree = self.tree(idx)?;
            let branch = tree
                .branch(branch_path)
                .ok_or_else(|| Error::BranchNotFound(branch_path.to_string()))?;
            out.extend(self.files[idx].read_strings(branch, lo, hi)?);
        }
        Ok(out)
    }

    /// Read string-vector branch (`std::vector<std::string>` or `std::vector<TString>`) across `first..last`.
    pub fn read_string_vectors(
        &self,
        branch_path: &str,
        first: i64,
        last: i64,
    ) -> Result<Vec<Vec<String>>> {
        let slices = self.slices(first, last)?;
        let mut out = Vec::new();
        for (idx, lo, hi) in slices {
            let tree = self.tree(idx)?;
            let branch = tree
                .branch(branch_path)
                .ok_or_else(|| Error::BranchNotFound(branch_path.to_string()))?;
            out.extend(self.files[idx].read_string_vectors(branch, lo, hi)?);
        }
        Ok(out)
    }

    /// Read unsplit object or `std::vector<Object>` branch across global entries `first..last`.
    pub fn read_object_range(
        &self,
        branch_path: &str,
        first: i64,
        last: i64,
    ) -> Result<Vec<StreamedObject>> {
        let slices = self.slices(first, last)?;
        let mut out = Vec::new();
        for (idx, lo, hi) in slices {
            let tree = self.tree(idx)?;
            let branch = tree
                .branch(branch_path)
                .ok_or_else(|| Error::BranchNotFound(branch_path.to_string()))?;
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

    /// Iterate multiple numeric branches across the chain, stepping file-by-file with cluster-aligned
    /// [`BranchBatches`] (at least `min_entries` entries per batch within each file, reading and
    /// decompressing every basket at most once).
    pub fn iter_branches<'a>(
        &'a self,
        branch_paths: &[&str],
        min_entries: i64,
    ) -> TreeChainBatches<'a, S> {
        TreeChainBatches {
            chain: self,
            branch_paths: branch_paths.iter().map(|&s| s.to_string()).collect(),
            min_entries,
            next_file: 0,
            active: None,
            expected_kinds: None,
            done: false,
        }
    }
}

/// File-by-file cluster-aligned multi-branch batch iterator over a [`TreeChain`].
pub struct TreeChainBatches<'a, S: ByteSource> {
    chain: &'a TreeChain<S>,
    branch_paths: Vec<String>,
    min_entries: i64,
    next_file: usize,
    active: Option<BranchBatches<'a, S>>,
    expected_kinds: Option<Vec<Kind>>,
    done: bool,
}

impl<S: ByteSource> Iterator for TreeChainBatches<'_, S> {
    type Item = Result<Vec<Values>>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.done {
            return None;
        }
        loop {
            if let Some(active) = self.active.as_mut() {
                if let Some(batch) = active.next() {
                    if batch.is_err() {
                        self.active = None;
                        self.done = true;
                    }
                    return Some(batch);
                }
                self.active = None;
            }
            if self.next_file >= self.chain.files.len() {
                self.done = true;
                return None;
            }
            let idx = self.next_file;
            self.next_file += 1;
            if self.chain.file_entries[idx] == 0 {
                continue;
            }
            let tree = match self.chain.tree(idx) {
                Ok(t) => t,
                Err(e) => {
                    self.done = true;
                    return Some(Err(e));
                }
            };
            let mut branches = Vec::with_capacity(self.branch_paths.len());
            let mut kinds = Vec::with_capacity(self.branch_paths.len());
            for path in &self.branch_paths {
                let Some(b) = tree.branch(path) else {
                    self.done = true;
                    return Some(Err(Error::BranchNotFound(path.clone())));
                };
                let kind = match Kind::of(b) {
                    Ok(k) => k,
                    Err(e) => {
                        self.done = true;
                        return Some(Err(e));
                    }
                };
                branches.push(b);
                kinds.push(kind);
            }
            match &self.expected_kinds {
                Some(expected) => {
                    for ((&exp, &got), path) in expected.iter().zip(&kinds).zip(&self.branch_paths)
                    {
                        if exp != got {
                            self.done = true;
                            return Some(Err(Error::Unsupported(format!(
                                "branch {path}: type mismatch across files ({exp:?} vs {got:?})"
                            ))));
                        }
                    }
                }
                None => self.expected_kinds = Some(kinds),
            }
            match self.chain.files[idx].iter_branches(tree, &branches, self.min_entries) {
                Ok(iter) => self.active = Some(iter),
                Err(e) => {
                    self.done = true;
                    return Some(Err(e));
                }
            }
        }
    }
}

impl<S: ByteSource> FusedIterator for TreeChainBatches<'_, S> {}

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
// LazyTreeChain: FD-bounded, lazily opened multi-file tree chain

/// Opener closure creating one [`ByteSource`] on demand.
type SourceOpener<S> = Box<dyn Fn() -> Result<S> + Send + Sync>;

/// Normalized branch shape for cross-file schema validation (ignoring `Unreadable` reason strings).
#[derive(Debug, Clone, PartialEq, Eq)]
enum BranchSigShape {
    Scalar,
    Jagged { counter: String },
    JaggedFixed { counter: String, len: usize },
    Fixed(usize),
    Vector(Kind),
    NestedVector { kind: Kind, depth: usize },
    String,
    VectorString,
    Object { class: String },
    VectorObject { class: String },
    Unreadable,
}

impl From<Shape> for BranchSigShape {
    fn from(shape: Shape) -> Self {
        match shape {
            Shape::Scalar => BranchSigShape::Scalar,
            Shape::Jagged { counter } => BranchSigShape::Jagged { counter },
            Shape::JaggedFixed { counter, len } => BranchSigShape::JaggedFixed { counter, len },
            Shape::Fixed(n) => BranchSigShape::Fixed(n),
            Shape::Vector(k) => BranchSigShape::Vector(k),
            Shape::NestedVector { kind, depth } => BranchSigShape::NestedVector { kind, depth },
            Shape::String => BranchSigShape::String,
            Shape::VectorString => BranchSigShape::VectorString,
            Shape::Object { class } => BranchSigShape::Object { class },
            Shape::VectorObject { class } => BranchSigShape::VectorObject { class },
            Shape::Unreadable { .. } => BranchSigShape::Unreadable,
        }
    }
}

/// Canonical branch schema summary extracted from file 0 for lazy validation of subsequent files.
#[derive(Debug, Clone, PartialEq, Eq)]
struct TreeSchema {
    branches: BTreeMap<String, (String, BranchSigShape)>,
}

impl TreeSchema {
    fn from_tree(tree: &Tree) -> Self {
        let mut branches = BTreeMap::new();
        for info in inventory(tree) {
            branches.insert(
                info.path,
                (info.type_name, BranchSigShape::from(info.shape)),
            );
        }
        TreeSchema { branches }
    }

    fn validate(&self, tree_path: &str, file_idx: usize, other: &Tree) -> Result<()> {
        let actual = TreeSchema::from_tree(other);
        for (path, expected_sig) in &self.branches {
            match actual.branches.get(path) {
                None => {
                    return Err(Error::Unsupported(format!(
                        "tree {tree_path:?}: schema mismatch in file {file_idx}: missing branch {path}"
                    )));
                }
                Some(got_sig) if got_sig != expected_sig => {
                    return Err(Error::Unsupported(format!(
                        "tree {tree_path:?}: schema mismatch in file {file_idx} for branch {path} ({expected_sig:?} vs {got_sig:?})"
                    )));
                }
                Some(_) => {}
            }
        }
        for path in actual.branches.keys() {
            if !self.branches.contains_key(path) {
                return Err(Error::Unsupported(format!(
                    "tree {tree_path:?}: schema mismatch in file {file_idx}: unexpected branch {path}"
                )));
            }
        }
        Ok(())
    }
}

/// Shared handle to an open file and its parsed tree.
type OpenHandle<S> = Arc<(RootFile<S>, Tree)>;

/// Bounded LRU cache of open `(RootFile<S>, Tree)` handles.
struct OpenCache<S: ByteSource> {
    max_open: usize,
    map: HashMap<usize, (OpenHandle<S>, u64)>,
    order: BTreeMap<u64, usize>,
    tick: u64,
    retired_stats: ReadStats,
}

impl<S: ByteSource> OpenCache<S> {
    fn new(max_open: usize) -> Self {
        OpenCache {
            max_open: if max_open == 0 {
                DEFAULT_MAX_OPEN_FILES
            } else {
                max_open
            },
            map: HashMap::new(),
            order: BTreeMap::new(),
            tick: 0,
            retired_stats: ReadStats::default(),
        }
    }

    fn get(&mut self, idx: usize) -> Option<OpenHandle<S>> {
        let handle = self.map.get(&idx).map(|(h, _)| Arc::clone(h))?;
        self.tick += 1;
        let tick = self.tick;
        if let Some((_, last)) = self.map.get_mut(&idx) {
            self.order.remove(last);
            *last = tick;
            self.order.insert(tick, idx);
        }
        Some(handle)
    }

    /// Evict oldest handles until at most `target_len` handles remain cached, returning the
    /// evicted `Arc`s so callers drop them outside the mutex BEFORE opening a new OS file handle.
    fn evict_to(&mut self, target_len: usize) -> Vec<OpenHandle<S>> {
        let mut evicted = Vec::new();
        while self.map.len() > target_len {
            let Some((_, oldest)) = self.order.pop_first() else {
                break;
            };
            if let Some((handle, _)) = self.map.remove(&oldest) {
                add_stats(&mut self.retired_stats, handle.0.stats());
                evicted.push(handle);
            }
        }
        evicted
    }

    fn insert(&mut self, idx: usize, handle: OpenHandle<S>) -> Vec<OpenHandle<S>> {
        let mut evicted = Vec::new();
        if let Some((old, last)) = self.map.insert(idx, (handle, 0)) {
            add_stats(&mut self.retired_stats, old.0.stats());
            self.order.remove(&last);
            evicted.push(old);
        }
        self.tick += 1;
        let tick = self.tick;
        if let Some((_, last)) = self.map.get_mut(&idx) {
            *last = tick;
        }
        self.order.insert(tick, idx);
        evicted.extend(self.evict_to(self.max_open));
        evicted
    }

    fn remove(&mut self, idx: usize) -> Option<OpenHandle<S>> {
        let (handle, last) = self.map.remove(&idx)?;
        self.order.remove(&last);
        add_stats(&mut self.retired_stats, handle.0.stats());
        Some(handle)
    }
}

/// FD-bounded, lazily opened multi-file reader for a `TTree` (or `TNtuple`/`TNtupleD`) at a common
/// path.
///
/// Files are opened on demand and kept in an LRU cache capped at `max_open` handles (default
/// [`DEFAULT_MAX_OPEN_FILES`] = 16), evicting old handles **before** opening new ones so chains of
/// thousands of files never exhaust process file-descriptor limits. Schema compatibility against
/// file 0 is validated lazily when each file is first opened.
pub struct LazyTreeChain<S: ByteSource> {
    tree_path: String,
    openers: Vec<SourceOpener<S>>,
    file_entries: Vec<OnceLock<i64>>,
    starts: OnceLock<Vec<i64>>,
    ref_schema: OnceLock<TreeSchema>,
    validated: Vec<OnceLock<()>>,
    /// Serializes cache-miss opens and probes so live handles never exceed `max_open`.
    open_lock: Mutex<()>,
    cache: Mutex<OpenCache<S>>,
    max_open: usize,
    decompression_threads: AtomicUsize,
}

impl LazyTreeChain<LocalFile> {
    /// Build a lazy chain over local file paths with at most `max_open` simultaneously open files
    /// (`0` uses [`DEFAULT_MAX_OPEN_FILES`]). No files are opened until data or entry counts are
    /// requested.
    pub fn open_local<I, P>(paths: I, tree_path: impl Into<String>, max_open: usize) -> Result<Self>
    where
        I: IntoIterator<Item = P>,
        P: AsRef<Path>,
    {
        let openers: Vec<SourceOpener<LocalFile>> = paths
            .into_iter()
            .map(|p| {
                let path = p.as_ref().to_path_buf();
                Box::new(move || LocalFile::open(&path)) as SourceOpener<LocalFile>
            })
            .collect();
        Ok(Self::from_openers(openers, tree_path, max_open))
    }

    /// Expand a filesystem glob `pattern` (`*` and `?` in any path segment) in sorted order and
    /// build a [`LazyTreeChain`] keeping at most `max_open` files open at once (`0` uses
    /// [`DEFAULT_MAX_OPEN_FILES`]).
    pub fn glob(pattern: &str, tree_path: impl Into<String>, max_open: usize) -> Result<Self> {
        let paths = expand_glob(pattern)?;
        Self::open_local(paths, tree_path, max_open)
    }
}

impl<S: ByteSource> LazyTreeChain<S> {
    /// Build a lazy chain from arbitrary source opener closures, bounding simultaneously open
    /// handles to `max_open` (`0` uses [`DEFAULT_MAX_OPEN_FILES`]).
    pub fn from_openers(
        openers: Vec<SourceOpener<S>>,
        tree_path: impl Into<String>,
        max_open: usize,
    ) -> Self {
        let n = openers.len();
        let max_open = if max_open == 0 {
            DEFAULT_MAX_OPEN_FILES
        } else {
            max_open
        };
        LazyTreeChain {
            tree_path: tree_path.into(),
            openers,
            file_entries: (0..n).map(|_| OnceLock::new()).collect(),
            starts: OnceLock::new(),
            ref_schema: OnceLock::new(),
            validated: (0..n).map(|_| OnceLock::new()).collect(),
            open_lock: Mutex::new(()),
            cache: Mutex::new(OpenCache::new(max_open)),
            max_open,
            decompression_threads: AtomicUsize::new(0),
        }
    }

    /// Pre-populate per-file entry counts (e.g. from an external dataset catalog) so [`Self::entries`]
    /// and [`Self::read_range`]/[`Self::read_branches`] can locate files without probing every file
    /// first. Actual entry counts are still verified when each file is opened.
    pub fn with_entries_hint(self, counts: Vec<i64>) -> Result<Self> {
        if counts.len() != self.openers.len() {
            return Err(Error::format(
                0,
                format!(
                    "entries hint length {} does not match chain length {}",
                    counts.len(),
                    self.openers.len()
                ),
            ));
        }
        let mut starts = Vec::with_capacity(counts.len() + 1);
        let mut total = 0i64;
        starts.push(0);
        for (i, n) in counts.into_iter().enumerate() {
            if n < 0 {
                return Err(Error::format(
                    0,
                    format!("entries hint for file {i} is negative ({n})"),
                ));
            }
            total = total.checked_add(n).ok_or_else(|| {
                Error::format(
                    0,
                    format!("chain total entries overflow for tree {}", self.tree_path),
                )
            })?;
            let _ = self.file_entries[i].set(n);
            starts.push(total);
        }
        let _ = self.starts.set(starts);
        Ok(self)
    }

    /// The tree path read from every file in the chain.
    pub fn tree_path(&self) -> &str {
        &self.tree_path
    }

    /// Number of files in the chain.
    pub fn len(&self) -> usize {
        self.openers.len()
    }

    /// Whether the chain contains zero files.
    pub fn is_empty(&self) -> bool {
        self.openers.is_empty()
    }

    /// Maximum number of open file handles kept simultaneously in the LRU cache.
    pub fn max_open(&self) -> usize {
        self.max_open
    }

    /// Current number of open file handles resident in the LRU cache.
    pub fn open_count(&self) -> usize {
        self.cache.lock().expect("lazy chain cache lock").map.len()
    }

    /// Set the thread count used for parallel basket decompression across all files in this chain.
    pub fn set_decompression_threads(&self, threads: usize) {
        self.decompression_threads.store(threads, Ordering::Relaxed);
        let cache = self.cache.lock().expect("lazy chain cache lock");
        for (handle, _) in cache.map.values() {
            handle.0.set_decompression_threads(threads);
        }
    }

    /// Configured decompression thread setting (`0` = auto, `1` = single-threaded, `N > 1` = up to `N`).
    pub fn decompression_threads(&self) -> usize {
        self.decompression_threads.load(Ordering::Relaxed)
    }

    /// Aggregated [`ReadStats`] across all retired (evicted) and currently open files.
    pub fn stats(&self) -> ReadStats {
        let cache = self.cache.lock().expect("lazy chain cache lock");
        let mut total = cache.retired_stats.clone();
        for (handle, _) in cache.map.values() {
            add_stats(&mut total, handle.0.stats());
        }
        total
    }

    /// Entry count of file `index`, probing lazily via [`RootFile::tree_entries`] if not yet cached
    /// while respecting `max_open`.
    pub fn file_entries(&self, index: usize) -> Result<i64> {
        if index >= self.openers.len() {
            return Err(Error::KeyNotFound(format!(
                "chain has no file index {index}"
            )));
        }
        if let Some(&n) = self.file_entries[index].get() {
            return Ok(n);
        }
        let _gate = self.open_lock.lock().expect("lazy chain open lock");
        if let Some(&n) = self.file_entries[index].get() {
            return Ok(n);
        }
        // Check if already resident in LRU cache first.
        if let Some(handle) = self.cache.lock().expect("lazy chain cache lock").get(index) {
            let n = handle.1.entries;
            if n < 0 {
                return Err(Error::format(
                    0,
                    format!(
                        "tree {} in file {index} reports negative entries {n}",
                        self.tree_path
                    ),
                ));
            }
            let _ = self.file_entries[index].set(n);
            return Ok(n);
        }
        // Evict one slot BEFORE opening a temporary handle so live FDs never exceed max_open.
        let evicted = self
            .cache
            .lock()
            .expect("lazy chain cache lock")
            .evict_to(self.max_open.saturating_sub(1));
        drop(evicted);

        let file = RootFile::open((self.openers[index])()?)?;
        let res = file.tree_entries(&self.tree_path);
        let stats = file.stats();
        drop(file);
        add_stats(
            &mut self
                .cache
                .lock()
                .expect("lazy chain cache lock")
                .retired_stats,
            stats,
        );

        let n = res?;
        if n < 0 {
            return Err(Error::format(
                0,
                format!(
                    "tree {} in file {index} reports negative entries {n}",
                    self.tree_path
                ),
            ));
        }
        let _ = self.file_entries[index].set(n);
        Ok(n)
    }

    fn ensure_starts(&self) -> Result<&[i64]> {
        if let Some(starts) = self.starts.get() {
            return Ok(starts);
        }
        let mut starts = Vec::with_capacity(self.openers.len() + 1);
        let mut total = 0i64;
        starts.push(0);
        for i in 0..self.openers.len() {
            let n = self.file_entries(i)?;
            total = total.checked_add(n).ok_or_else(|| {
                Error::format(
                    0,
                    format!("chain total entries overflow for tree {}", self.tree_path),
                )
            })?;
            starts.push(total);
        }
        let _ = self.starts.set(starts);
        Ok(self.starts.get().expect("starts initialized"))
    }

    /// Total entries across all files in the chain (computed lazily and cached).
    pub fn entries(&self) -> Result<i64> {
        let starts = self.ensure_starts()?;
        Ok(*starts.last().unwrap_or(&0))
    }

    /// Open (or retrieve from LRU) file `index` without running cross-file schema validation.
    fn open_file_raw(&self, index: usize) -> Result<Arc<(RootFile<S>, Tree)>> {
        if index >= self.openers.len() {
            return Err(Error::KeyNotFound(format!(
                "chain has no file index {index}"
            )));
        }
        if let Some(hit) = self.cache.lock().expect("lazy chain cache lock").get(index) {
            return Ok(hit);
        }
        let _gate = self.open_lock.lock().expect("lazy chain open lock");
        if let Some(hit) = self.cache.lock().expect("lazy chain cache lock").get(index) {
            return Ok(hit);
        }
        // Evict down to `max_open - 1` and DROP evicted handles BEFORE calling the opener so live
        // open handles strictly never exceed `max_open`.
        let evicted = self
            .cache
            .lock()
            .expect("lazy chain cache lock")
            .evict_to(self.max_open.saturating_sub(1));
        drop(evicted);

        let file = RootFile::open((self.openers[index])()?)?;
        file.set_decompression_threads(self.decompression_threads());
        let tree = match file.tree_at(&self.tree_path) {
            Ok(t) => t,
            Err(e) => {
                let stats = file.stats();
                drop(file);
                add_stats(
                    &mut self
                        .cache
                        .lock()
                        .expect("lazy chain cache lock")
                        .retired_stats,
                    stats,
                );
                return Err(e);
            }
        };
        if tree.entries < 0 {
            let entries = tree.entries;
            let stats = file.stats();
            drop(file);
            add_stats(
                &mut self
                    .cache
                    .lock()
                    .expect("lazy chain cache lock")
                    .retired_stats,
                stats,
            );
            return Err(Error::format(
                0,
                format!(
                    "tree {} in file {index} reports negative entries {entries}",
                    self.tree_path
                ),
            ));
        }
        if let Some(&cached) = self.file_entries[index].get() {
            if cached != tree.entries {
                let actual = tree.entries;
                let stats = file.stats();
                drop(file);
                add_stats(
                    &mut self
                        .cache
                        .lock()
                        .expect("lazy chain cache lock")
                        .retired_stats,
                    stats,
                );
                return Err(Error::SourceChanged(format!(
                    "tree {} in file {index}: expected {cached} entries, found {actual}",
                    self.tree_path
                )));
            }
        } else {
            let _ = self.file_entries[index].set(tree.entries);
        }

        let handle = Arc::new((file, tree));
        let evicted = self
            .cache
            .lock()
            .expect("lazy chain cache lock")
            .insert(index, Arc::clone(&handle));
        drop(evicted);
        Ok(handle)
    }

    /// Ensure file 0's reference schema is cached without leaving extra strong refs alive.
    fn ensure_ref_schema(&self) -> Result<&TreeSchema> {
        if let Some(schema) = self.ref_schema.get() {
            return Ok(schema);
        }
        let h0 = self.open_file_raw(0)?;
        let schema = TreeSchema::from_tree(&h0.1);
        drop(h0);
        let _ = self.ref_schema.set(schema);
        let _ = self.validated[0].set(());
        Ok(self.ref_schema.get().expect("ref_schema initialized"))
    }

    /// Open (or retrieve from LRU) file `index`, lazily validating its schema against file 0 on
    /// first open.
    fn open_file(&self, index: usize) -> Result<Arc<(RootFile<S>, Tree)>> {
        if index >= self.openers.len() {
            return Err(Error::KeyNotFound(format!(
                "chain has no file index {index}"
            )));
        }
        if index == 0 {
            let h0 = self.open_file_raw(0)?;
            if self.validated[0].get().is_none() {
                let _ = self.ref_schema.set(TreeSchema::from_tree(&h0.1));
                let _ = self.validated[0].set(());
            }
            return Ok(h0);
        }
        // Ensure reference schema from file 0 BEFORE opening `index` (so even `max_open == 1`
        // never holds file 0 and file `index` simultaneously).
        let ref_schema = self.ensure_ref_schema()?;
        let handle = self.open_file_raw(index)?;
        if self.validated[index].get().is_none() {
            if let Err(e) = ref_schema.validate(&self.tree_path, index, &handle.1) {
                let removed = self
                    .cache
                    .lock()
                    .expect("lazy chain cache lock")
                    .remove(index);
                drop(removed);
                drop(handle);
                return Err(e);
            }
            let _ = self.validated[index].set(());
        }
        Ok(handle)
    }

    fn slices(&self, first: i64, last: i64) -> Result<Vec<(usize, i64, i64)>> {
        let starts = self.ensure_starts()?;
        let total = *starts.last().unwrap_or(&0);
        if first < 0 || first > last || last > total {
            let entry = if first < 0 || first > last {
                first
            } else {
                last
            };
            return Err(Error::EntryOutOfRange {
                entry,
                entries: total,
            });
        }
        if first == last {
            return Ok(Vec::new());
        }
        let start_idx = starts.partition_point(|&s| s <= first).saturating_sub(1);
        let mut out = Vec::new();
        for i in start_idx..self.openers.len() {
            let f_start = starts[i];
            let f_end = starts[i + 1];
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

    /// Read numeric branch `branch_path` across global entries `first..last`, opening at most
    /// `max_open` files at once and validating schema compatibility lazily.
    pub fn read_range(&self, branch_path: &str, first: i64, last: i64) -> Result<Values> {
        let slices = self.slices(first, last)?;
        if slices.is_empty() {
            if !self.openers.is_empty() {
                let handle = self.open_file(0)?;
                let branch = handle
                    .1
                    .branch(branch_path)
                    .ok_or_else(|| Error::BranchNotFound(branch_path.to_string()))?;
                return handle.0.read_range(branch, 0, 0);
            }
            return Err(Error::BranchNotFound(branch_path.to_string()));
        }
        let mut acc: Option<Values> = None;
        for (idx, lo, hi) in slices {
            let chunk = {
                let handle = self.open_file(idx)?;
                let branch = handle
                    .1
                    .branch(branch_path)
                    .ok_or_else(|| Error::BranchNotFound(branch_path.to_string()))?;
                handle.0.read_range(branch, lo, hi)?
            };
            match &mut acc {
                Some(dst) => extend_values(dst, chunk, branch_path)?,
                None => acc = Some(chunk),
            }
        }
        Ok(acc.expect("non-empty slices"))
    }

    /// Read multiple numeric branches across global entries `first..last`, coalescing I/O and
    /// decompressing baskets in parallel per file while keeping at most `max_open` files open.
    pub fn read_branches(
        &self,
        branch_paths: &[&str],
        first: i64,
        last: i64,
    ) -> Result<Vec<Values>> {
        let slices = self.slices(first, last)?;
        if branch_paths.is_empty() {
            return Ok(Vec::new());
        }
        if slices.is_empty() {
            if !self.openers.is_empty() {
                let handle = self.open_file(0)?;
                let branches = branch_paths
                    .iter()
                    .map(|&p| {
                        handle
                            .1
                            .branch(p)
                            .ok_or_else(|| Error::BranchNotFound(p.to_string()))
                    })
                    .collect::<Result<Vec<_>>>()?;
                return handle.0.read_branches(&branches, 0, 0);
            }
            return Err(Error::BranchNotFound(branch_paths[0].to_string()));
        }
        let mut acc: Option<Vec<Values>> = None;
        for (idx, lo, hi) in slices {
            let chunks = {
                let handle = self.open_file(idx)?;
                let branches = branch_paths
                    .iter()
                    .map(|&p| {
                        handle
                            .1
                            .branch(p)
                            .ok_or_else(|| Error::BranchNotFound(p.to_string()))
                    })
                    .collect::<Result<Vec<_>>>()?;
                handle.0.read_branches(&branches, lo, hi)?
            };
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

    /// Lazily stream multiple numeric branches file-by-file using the [`BranchBatches`] engine
    /// (cluster-aligned batches of at least `min_entries` entries per file, tail-basket reuse, and
    /// bounded `max_open` handles without scanning all files upfront).
    pub fn iter_branches<'a>(
        &'a self,
        branch_paths: &[&str],
        min_entries: i64,
    ) -> LazyTreeChainBatches<'a, S> {
        LazyTreeChainBatches {
            chain: self,
            branch_paths: branch_paths.iter().map(|&s| s.to_string()).collect(),
            min_entries,
            next_file: 0,
            active: None,
            done: false,
        }
    }
}

struct ActiveLazyFile<S: ByteSource> {
    handle: Arc<(RootFile<S>, Tree)>,
    state: BatchState,
}

/// File-by-file, FD-bounded, cluster-aligned multi-branch batch iterator over a [`LazyTreeChain`].
pub struct LazyTreeChainBatches<'a, S: ByteSource> {
    chain: &'a LazyTreeChain<S>,
    branch_paths: Vec<String>,
    min_entries: i64,
    next_file: usize,
    active: Option<ActiveLazyFile<S>>,
    done: bool,
}

impl<S: ByteSource> Iterator for LazyTreeChainBatches<'_, S> {
    type Item = Result<Vec<Values>>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.done {
            return None;
        }
        loop {
            if let Some(active) = self.active.as_mut() {
                let (file, tree) = &*active.handle;
                let branches: Vec<&Branch> = match self
                    .branch_paths
                    .iter()
                    .map(|p| {
                        tree.branch(p)
                            .ok_or_else(|| Error::BranchNotFound(p.clone()))
                    })
                    .collect()
                {
                    Ok(b) => b,
                    Err(e) => {
                        self.active = None;
                        self.done = true;
                        return Some(Err(e));
                    }
                };
                if let Some(res) = active.state.next_batch(file, tree, &branches) {
                    return match res {
                        Ok((_, cols)) => Some(Ok(cols)),
                        Err(e) => {
                            self.active = None;
                            self.done = true;
                            Some(Err(e))
                        }
                    };
                }
                // Release finished file handle BEFORE opening the next file.
                self.active = None;
            }
            if self.next_file >= self.chain.openers.len() {
                self.done = true;
                return None;
            }
            let idx = self.next_file;
            self.next_file += 1;
            let handle = match self.chain.open_file(idx) {
                Ok(h) => h,
                Err(e) => {
                    self.done = true;
                    return Some(Err(e));
                }
            };
            if handle.1.entries == 0 {
                drop(handle);
                continue;
            }
            let state = {
                let (file, tree) = &*handle;
                let branches: Vec<&Branch> = match self
                    .branch_paths
                    .iter()
                    .map(|p| {
                        tree.branch(p)
                            .ok_or_else(|| Error::BranchNotFound(p.clone()))
                    })
                    .collect()
                {
                    Ok(b) => b,
                    Err(e) => {
                        drop(handle);
                        self.done = true;
                        return Some(Err(e));
                    }
                };
                match BatchState::new_cluster(
                    file,
                    tree,
                    &branches,
                    0,
                    tree.entries,
                    self.min_entries,
                ) {
                    Ok(s) => s,
                    Err(e) => {
                        drop(handle);
                        self.done = true;
                        return Some(Err(e));
                    }
                }
            };
            self.active = Some(ActiveLazyFile { handle, state });
        }
    }
}

impl<S: ByteSource> FusedIterator for LazyTreeChainBatches<'_, S> {}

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
        let files = sources
            .into_iter()
            .map(RootFile::open)
            .collect::<Result<Vec<_>>>()?;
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
            total = total.checked_add(nt.entries).ok_or_else(|| {
                Error::format(
                    0,
                    format!("chain total entries overflow for RNTuple {ntuple_path}"),
                )
            })?;
            file_entries.push(nt.entries);
            starts.push(total);
            ntuples.push(nt);
        }
        let decompression_threads =
            AtomicUsize::new(files.first().map_or(0, RootFile::decompression_threads));
        Ok(RNTupleChain {
            ntuple_path,
            files,
            ntuples,
            file_entries,
            starts,
            decompression_threads,
        })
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
        let idx = self
            .starts
            .partition_point(|&s| s <= entry)
            .checked_sub(1)?;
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
        let start_idx = self
            .starts
            .partition_point(|&s| s <= first)
            .saturating_sub(1);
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
            return Err(Error::KeyNotFound(format!(
                "empty RNTupleChain has no field {field_path}"
            )));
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
    pub fn read_fields(
        &self,
        field_paths: &[&str],
        first: u64,
        last: u64,
    ) -> Result<Vec<FieldData>> {
        let slices = self.slices(first, last)?;
        if field_paths.is_empty() {
            return Ok(Vec::new());
        }
        if slices.is_empty() {
            if !self.files.is_empty() {
                return self.files[0].read_fields(&self.ntuples[0], field_paths, 0, 0);
            }
            return Err(Error::KeyNotFound(format!(
                "empty RNTupleChain has no field {}",
                field_paths[0]
            )));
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
    pub fn iter_field<'a>(
        &'a self,
        field_path: &'a str,
        batch_size: u64,
    ) -> RNTupleBatchIter<'a, S> {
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn glob_match_handles_wildcards_unicode_and_adversarial_backtracking() {
        assert!(glob_match("*.root", "data.root"));
        assert!(glob_match("part_??.root", "part_01.root"));
        assert!(!glob_match("part_??.root", "part_1.root"));
        assert!(glob_match("μ_*_?.root", "μ_test_π.root"));
        assert!(glob_match("", ""));
        assert!(glob_match("***", ""));
        assert!(!glob_match("?", ""));
        // Adversarial pattern that blows up naive recursive glob matchers: must return in microseconds.
        let pat = "a*".repeat(40) + "b";
        let text = "a".repeat(200);
        assert!(!glob_match(&pat, &text));
        assert!(glob_match(&pat, &(text + "b")));
    }
}
