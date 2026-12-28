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
use std::ops::Sub;
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};

use crate::bulk::{check_range, BatchSize, BatchState, BranchBatches, NestedValues, Values};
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
    for component in Path::new(pattern).components() {
        let wild = match component {
            Component::Normal(segment) => segment.to_str().filter(|s| s.contains(['*', '?'])),
            _ => None,
        };
        let Some(wild) = wild else {
            for candidate in &mut candidates {
                candidate.push(component);
            }
            continue;
        };
        let mut matched = Vec::new();
        for dir in &candidates {
            let listed = if dir.as_os_str().is_empty() {
                Path::new(".")
            } else {
                dir
            };
            for entry in std::fs::read_dir(listed).into_iter().flatten().flatten() {
                let name = entry.file_name();
                let matches = |name: &str| {
                    (wild.starts_with('.') || !name.starts_with('.')) && glob_match(wild, name)
                };
                if name.to_str().is_some_and(matches) {
                    matched.push(dir.join(name));
                }
            }
        }
        candidates = matched;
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

fn require_kind(expected: Kind, kind: Kind, branch: &str) -> Result<()> {
    if expected != kind {
        return Err(Error::Unsupported(format!(
            "branch {branch}: type mismatch across files ({expected:?} vs {kind:?})"
        )));
    }
    Ok(())
}

/// Merge two [`Values`] chunks read from consecutive files of a chain, checking matching kind and shape.
fn extend_values(dst: &mut Values, src: Values, branch: &str) -> Result<()> {
    require_kind(dst.kind, src.kind, branch)?;
    match (&mut dst.counts, src.counts) {
        (Some(a), Some(b)) => a.extend(b),
        (None, None) => {}
        // Synthesize unit counts (`1` per entry) when combining a scalar chunk with a jagged chunk.
        (Some(a), None) => a.extend(std::iter::repeat_n(1, src.bytes.len() / src.kind.size())),
        (None, Some(b)) => {
            let mut counts = vec![1; dst.bytes.len() / dst.kind.size()];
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
    for file in files {
        add_stats(&mut total, file.stats());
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

fn open_files<S: ByteSource>(sources: Vec<S>) -> Result<Vec<RootFile<S>>> {
    sources.into_iter().map(RootFile::open).collect()
}

/// Validate that tree `what`'s entry count `n` is non-negative.
fn not_negative(n: i64, what: impl FnOnce() -> String) -> Result<i64> {
    if n < 0 {
        let what = what();
        return Err(Error::format(
            0,
            format!("{what} reports negative entries {n}"),
        ));
    }
    Ok(n)
}

/// Cumulative entry offsets for a chain: file `i` covers `starts[i]..starts[i + 1]`.
struct Starts<N>(Vec<N>);

impl<N: Copy + Ord + Default + Sub<Output = N>> Starts<N> {
    /// Build cumulative offsets from `counts`, returning `Error::Format` naming `what` if `add` overflows.
    fn new(counts: &[N], add: impl Fn(N, N) -> Option<N>, what: &str) -> Result<Self> {
        let mut total = N::default();
        let mut starts = Vec::with_capacity(counts.len() + 1);
        starts.push(total);
        for &count in counts {
            total = add(total, count).ok_or_else(|| {
                Error::format(0, format!("chain total entries overflow for {what}"))
            })?;
            starts.push(total);
        }
        Ok(Starts(starts))
    }

    fn entries(&self) -> N {
        self.0[self.0.len() - 1]
    }

    /// Map global `entry` to `(file_index, local_entry)`.
    fn file_for(&self, entry: N) -> Option<(usize, N)> {
        let file = self.0.partition_point(|&start| start <= entry);
        let file = file.checked_sub(1).filter(|_| entry < self.entries())?;
        Some((file, entry - self.0[file]))
    }

    /// Return `(file_index, local_first, local_last)` for every file overlapping `first..last`.
    fn slices(&self, first: N, last: N) -> Vec<(usize, N, N)> {
        let from = self.0.partition_point(|&start| start <= first);
        let to = self.0.partition_point(|&start| start < last);
        (from.saturating_sub(1)..to)
            .map(|file| (file, self.0[file], self.0[file + 1]))
            .filter(|&(_, start, end)| first.max(start) < last.min(end))
            .map(|(file, start, end)| (file, first.max(start) - start, last.min(end) - start))
            .collect()
    }
}

/// Read each slice in `slices` via `read` and combine them with `join`. For an empty slice list,
/// reads an empty range `0..0` from file 0 to preserve type metadata (or calls `missing` if the chain has no files).
fn read_joined<N: Default, T>(
    files: usize,
    slices: Vec<(usize, N, N)>,
    missing: impl FnOnce() -> Error,
    read: impl Fn(usize, N, N) -> Result<T>,
    join: impl Fn(&mut T, T) -> Result<()>,
) -> Result<T> {
    let mut slices = slices.into_iter();
    let (file, first, last) = match slices.next() {
        Some(slice) => slice,
        None if files > 0 => (0, N::default(), N::default()),
        None => return Err(missing()),
    };
    let mut joined = read(file, first, last)?;
    for (file, first, last) in slices {
        join(&mut joined, read(file, first, last)?)?;
    }
    Ok(joined)
}

fn find_branch<'t>(tree: &'t Tree, path: &str) -> Result<&'t Branch> {
    tree.branch(path)
        .ok_or_else(|| Error::BranchNotFound(path.to_string()))
}

fn find_branches<'t>(tree: &'t Tree, paths: &[impl AsRef<str>]) -> Result<Vec<&'t Branch>> {
    paths
        .iter()
        .map(|path| find_branch(tree, path.as_ref()))
        .collect()
}

/// Shared numeric branch-reading operations implemented by both [`TreeChain`] and [`LazyTreeChain`].
trait ChainReads<S: ByteSource> {
    fn file_count(&self) -> usize;

    /// Return `(file_index, local_first, local_last)` for each file overlapping `first..last`.
    fn slices(&self, first: i64, last: i64) -> Result<Vec<(usize, i64, i64)>>;

    /// Invoke `read` with file `index` and its opened `Tree`.
    fn with_tree<T>(
        &self,
        index: usize,
        read: impl FnOnce(&RootFile<S>, &Tree) -> Result<T>,
    ) -> Result<T>;

    /// Read a branch across `first..last` by calling `read` on each overlapping file and joining with `join`.
    fn join_branch<T>(
        &self,
        path: &str,
        first: i64,
        last: i64,
        read: impl Fn(&RootFile<S>, &Branch, i64, i64) -> Result<T>,
        join: impl Fn(&mut T, T, &str) -> Result<()>,
    ) -> Result<T> {
        read_joined(
            self.file_count(),
            self.slices(first, last)?,
            || Error::BranchNotFound(path.to_string()),
            |index, first, last| {
                self.with_tree(index, |file, tree| {
                    read(file, find_branch(tree, path)?, first, last)
                })
            },
            |joined, next| join(joined, next, path),
        )
    }

    fn join_branches(&self, paths: &[&str], first: i64, last: i64) -> Result<Vec<Values>> {
        let slices = self.slices(first, last)?;
        if paths.is_empty() {
            return Ok(Vec::new());
        }
        read_joined(
            self.file_count(),
            slices,
            || Error::BranchNotFound(paths[0].to_string()),
            |index, first, last| {
                self.with_tree(index, |file, tree| {
                    file.read_branches(&find_branches(tree, paths)?, first, last)
                })
            },
            |joined, next| {
                for ((joined, next), path) in joined.iter_mut().zip(next).zip(paths) {
                    extend_values(joined, next, path)?;
                }
                Ok(())
            },
        )
    }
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
    starts: Starts<i64>,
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
        Self::from_files(open_files(sources)?, tree_path)
    }

    /// Build a chain from already-opened [`RootFile`]s.
    pub fn from_files(files: Vec<RootFile<S>>, tree_path: impl Into<String>) -> Result<Self> {
        let tree_path = tree_path.into();
        let mut file_entries = Vec::with_capacity(files.len());
        for file in &files {
            let n = file.tree_entries(&tree_path)?;
            file_entries.push(not_negative(n, || {
                format!("tree {tree_path} in {}", file.source().describe())
            })?);
        }
        let starts = Starts::new(
            &file_entries,
            i64::checked_add,
            &format!("tree {tree_path}"),
        )?;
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
        self.starts.entries()
    }

    /// Locate global `entry` as `(file_index, local_entry)`; `None` when out of range.
    pub fn file_for(&self, entry: i64) -> Option<(usize, i64)> {
        self.starts.file_for(entry)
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

    /// Read numeric branch `branch_path` across global entries `first..last` (coalesced per file).
    pub fn read_range(&self, branch_path: &str, first: i64, last: i64) -> Result<Values> {
        self.join_branch(
            branch_path,
            first,
            last,
            RootFile::read_range,
            extend_values,
        )
    }

    /// Read multiple numeric branches across global entries `first..last`, coalescing I/O and
    /// decompressing baskets in parallel across all requested branches within each file.
    pub fn read_branches(
        &self,
        branch_paths: &[&str],
        first: i64,
        last: i64,
    ) -> Result<Vec<Values>> {
        self.join_branches(branch_paths, first, last)
    }

    /// Read nested numeric vector branch `branch_path` across global entries `first..last`.
    pub fn read_nested_range(
        &self,
        branch_path: &str,
        first: i64,
        last: i64,
    ) -> Result<NestedValues> {
        let read = RootFile::read_nested_range;
        self.join_branch(branch_path, first, last, read, extend_nested)
    }

    /// Read entries `first..last` of a branch across files and concatenate the resulting per-entry items.
    fn read_items<T>(
        &self,
        branch_path: &str,
        first: i64,
        last: i64,
        read: impl Fn(&RootFile<S>, &Branch, i64, i64) -> Result<Vec<T>>,
    ) -> Result<Vec<T>> {
        let mut items = Vec::new();
        for (index, first, last) in self.slices(first, last)? {
            let branch = find_branch(self.tree(index)?, branch_path)?;
            items.extend(read(&self.files[index], branch, first, last)?);
        }
        Ok(items)
    }

    /// Read scalar string branch (`std::string`, `TString`, `TLeafC`) across global entries `first..last`.
    pub fn read_strings(&self, branch_path: &str, first: i64, last: i64) -> Result<Vec<String>> {
        self.read_items(branch_path, first, last, RootFile::read_strings)
    }

    /// Read string-vector branch (`std::vector<std::string>` or `std::vector<TString>`) across `first..last`.
    pub fn read_string_vectors(
        &self,
        branch_path: &str,
        first: i64,
        last: i64,
    ) -> Result<Vec<Vec<String>>> {
        self.read_items(branch_path, first, last, RootFile::read_string_vectors)
    }

    /// Read unsplit object or `std::vector<Object>` branch across global entries `first..last`.
    pub fn read_object_range(
        &self,
        branch_path: &str,
        first: i64,
        last: i64,
    ) -> Result<Vec<StreamedObject>> {
        self.read_items(branch_path, first, last, RootFile::read_object_range)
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

impl<S: ByteSource> ChainReads<S> for TreeChain<S> {
    fn file_count(&self) -> usize {
        self.files.len()
    }

    fn slices(&self, first: i64, last: i64) -> Result<Vec<(usize, i64, i64)>> {
        check_range(first, last, self.entries())?;
        Ok(self.starts.slices(first, last))
    }

    fn with_tree<T>(
        &self,
        index: usize,
        read: impl FnOnce(&RootFile<S>, &Tree) -> Result<T>,
    ) -> Result<T> {
        read(&self.files[index], self.tree(index)?)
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

impl<S: ByteSource> TreeChainBatches<'_, S> {
    fn next_batch(&mut self) -> Result<Option<Vec<Values>>> {
        loop {
            if let Some(batch) = self.active.as_mut().and_then(Iterator::next) {
                return batch.map(Some);
            }
            self.active = None;
            let index = self.next_file;
            if index >= self.chain.files.len() {
                return Ok(None);
            }
            self.next_file += 1;
            if self.chain.file_entries[index] == 0 {
                continue;
            }
            let tree = self.chain.tree(index)?;
            let mut branches = Vec::with_capacity(self.branch_paths.len());
            let mut kinds = Vec::with_capacity(self.branch_paths.len());
            for path in &self.branch_paths {
                let branch = find_branch(tree, path)?;
                branches.push(branch);
                kinds.push(Kind::of(branch)?);
            }
            let expected = self.expected_kinds.get_or_insert_with(|| kinds.clone());
            for ((expected, kind), path) in expected.iter().zip(&kinds).zip(&self.branch_paths) {
                require_kind(*expected, *kind, path)?;
            }
            let file = &self.chain.files[index];
            self.active = Some(file.iter_branches(tree, &branches, self.min_entries)?);
        }
    }
}

impl<S: ByteSource> Iterator for TreeChainBatches<'_, S> {
    type Item = Result<Vec<Values>>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.done {
            return None;
        }
        let batch = self.next_batch().transpose();
        if !matches!(batch, Some(Ok(_))) {
            self.done = true;
            self.active = None;
        }
        batch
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

/// Map branch path to `(type_name, shape)` from file 0 for cross-file schema validation
/// (ignoring unreadability reasons).
#[derive(Debug, Clone, PartialEq, Eq)]
struct TreeSchema {
    branches: BTreeMap<String, (String, Shape)>,
}

impl TreeSchema {
    fn from_tree(tree: &Tree) -> Self {
        let mut branches = BTreeMap::new();
        for mut info in inventory(tree) {
            if let Shape::Unreadable { reason } = &mut info.shape {
                reason.clear();
            }
            branches.insert(info.path, (info.type_name, info.shape));
        }
        TreeSchema { branches }
    }

    fn validate(&self, tree_path: &str, file_idx: usize, other: &Tree) -> Result<()> {
        let actual = TreeSchema::from_tree(other);
        let mismatch = |what: String| {
            Err(Error::Unsupported(format!(
                "tree {tree_path:?}: schema mismatch in file {file_idx}{what}"
            )))
        };
        for (path, expected) in &self.branches {
            match actual.branches.get(path) {
                None => return mismatch(format!(": missing branch {path}")),
                Some(got) if got != expected => {
                    return mismatch(format!(" for branch {path} ({expected:?} vs {got:?})"))
                }
                Some(_) => {}
            }
        }
        let mut paths = actual.branches.keys();
        match paths.find(|path| !self.branches.contains_key(*path)) {
            Some(path) => mismatch(format!(": unexpected branch {path}")),
            None => Ok(()),
        }
    }
}

/// Shared handle to an open file and its parsed tree.
type OpenHandle<S> = Arc<(RootFile<S>, Tree)>;

/// Bounded LRU cache of open `(RootFile<S>, Tree)` handles.
struct OpenCache<S: ByteSource> {
    /// Open file handles keyed by file index along with their last-access tick.
    map: HashMap<usize, (OpenHandle<S>, u64)>,
    /// Chronological access index `(tick -> file_index)` for LRU eviction.
    order: BTreeMap<u64, usize>,
    tick: u64,
    retired_stats: ReadStats,
}

impl<S: ByteSource> OpenCache<S> {
    fn get(&mut self, idx: usize) -> Option<OpenHandle<S>> {
        let (handle, last) = self.map.get_mut(&idx)?;
        self.tick += 1;
        self.order.remove(last);
        self.order.insert(self.tick, idx);
        *last = self.tick;
        Some(Arc::clone(handle))
    }

    /// Evict oldest handles until at most `target_len` handles remain cached, returning the
    /// evicted `Arc`s so callers drop them outside the mutex BEFORE opening a new OS file handle.
    fn evict_to(&mut self, target_len: usize) -> Vec<OpenHandle<S>> {
        let mut evicted = Vec::new();
        while self.map.len() > target_len {
            let Some((_, &oldest)) = self.order.first_key_value() else {
                break;
            };
            evicted.extend(self.remove(oldest));
        }
        evicted
    }

    /// Insert a newly opened handle for `index`, assuming it is not already cached.
    fn insert(&mut self, idx: usize, handle: OpenHandle<S>) {
        self.tick += 1;
        self.order.insert(self.tick, idx);
        self.map.insert(idx, (handle, self.tick));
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
    starts: OnceLock<Starts<i64>>,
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
            cache: Mutex::new(OpenCache {
                map: HashMap::new(),
                order: BTreeMap::new(),
                tick: 0,
                retired_stats: ReadStats::default(),
            }),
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
        if let Some((i, n)) = counts.iter().enumerate().find(|(_, &n)| n < 0) {
            return Err(Error::format(
                0,
                format!("entries hint for file {i} is negative ({n})"),
            ));
        }
        let starts = self.starts_of(&counts)?;
        for (known, n) in self.file_entries.iter().zip(counts) {
            let _ = known.set(n);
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

    fn cache(&self) -> MutexGuard<'_, OpenCache<S>> {
        self.cache.lock().expect("lazy chain cache lock")
    }

    /// Current number of open file handles resident in the LRU cache.
    pub fn open_count(&self) -> usize {
        self.cache().map.len()
    }

    /// Set the thread count used for parallel basket decompression across all files in this chain.
    pub fn set_decompression_threads(&self, threads: usize) {
        self.decompression_threads.store(threads, Ordering::Relaxed);
        for (handle, _) in self.cache().map.values() {
            handle.0.set_decompression_threads(threads);
        }
    }

    /// Configured decompression thread setting (`0` = auto, `1` = single-threaded, `N > 1` = up to `N`).
    pub fn decompression_threads(&self) -> usize {
        self.decompression_threads.load(Ordering::Relaxed)
    }

    /// Aggregated [`ReadStats`] across all retired (evicted) and currently open files.
    pub fn stats(&self) -> ReadStats {
        let cache = self.cache();
        let mut total = cache.retired_stats.clone();
        for (handle, _) in cache.map.values() {
            add_stats(&mut total, handle.0.stats());
        }
        total
    }

    fn check_index(&self, index: usize) -> Result<()> {
        if index >= self.openers.len() {
            return Err(Error::KeyNotFound(format!(
                "chain has no file index {index}"
            )));
        }
        Ok(())
    }

    /// Open file `index` and run `use_file`, accounting for its read stats even on error.
    /// Evicts and drops an LRU handle BEFORE opening the new file so open handles never exceed `max_open`.
    fn open_source<T>(
        &self,
        index: usize,
        use_file: impl FnOnce(&RootFile<S>) -> Result<T>,
    ) -> Result<(RootFile<S>, T)> {
        let evicted = self.cache().evict_to(self.max_open.saturating_sub(1));
        drop(evicted);
        let file = RootFile::open((self.openers[index])()?)?;
        match use_file(&file) {
            Ok(used) => Ok((file, used)),
            Err(e) => {
                self.retire(file);
                Err(e)
            }
        }
    }

    /// Record read statistics from an evicted or temporary handle before dropping it.
    fn retire(&self, file: RootFile<S>) {
        let stats = file.stats();
        drop(file);
        add_stats(&mut self.cache().retired_stats, stats);
    }

    /// Read and validate the entry count of file `index` directly from its tree metadata.
    fn checked_entries(&self, index: usize, entries: i64) -> Result<i64> {
        not_negative(entries, || {
            format!("tree {} in file {index}", self.tree_path)
        })
    }

    /// Entry count of file `index`, probing lazily via [`RootFile::tree_entries`] if not yet cached
    /// while respecting `max_open`.
    pub fn file_entries(&self, index: usize) -> Result<i64> {
        self.check_index(index)?;
        let known = &self.file_entries[index];
        if let Some(&n) = known.get() {
            return Ok(n);
        }
        let _gate = self.open_lock.lock().expect("lazy chain open lock");
        if let Some(&n) = known.get() {
            return Ok(n);
        }
        let open = self.cache().get(index);
        let n = match open {
            Some(handle) => self.checked_entries(index, handle.1.entries)?,
            None => {
                let (file, n) = self.open_source(index, |file| {
                    self.checked_entries(index, file.tree_entries(&self.tree_path)?)
                })?;
                self.retire(file);
                n
            }
        };
        let _ = known.set(n);
        Ok(n)
    }

    fn starts_of(&self, counts: &[i64]) -> Result<Starts<i64>> {
        Starts::new(
            counts,
            i64::checked_add,
            &format!("tree {}", self.tree_path),
        )
    }

    fn ensure_starts(&self) -> Result<&Starts<i64>> {
        if let Some(starts) = self.starts.get() {
            return Ok(starts);
        }
        let counts = (0..self.len())
            .map(|index| self.file_entries(index))
            .collect::<Result<Vec<_>>>()?;
        let starts = self.starts_of(&counts)?;
        Ok(self.starts.get_or_init(|| starts))
    }

    /// Total entries across all files in the chain (computed lazily and cached).
    pub fn entries(&self) -> Result<i64> {
        Ok(self.ensure_starts()?.entries())
    }

    /// Open (or retrieve from LRU) file `index` without running cross-file schema validation.
    fn open_file_raw(&self, index: usize) -> Result<OpenHandle<S>> {
        self.check_index(index)?;
        if let Some(hit) = self.cache().get(index) {
            return Ok(hit);
        }
        let _gate = self.open_lock.lock().expect("lazy chain open lock");
        if let Some(hit) = self.cache().get(index) {
            return Ok(hit);
        }
        let handle = Arc::new(self.open_source(index, |file| {
            file.set_decompression_threads(self.decompression_threads());
            let tree = file.tree_at(&self.tree_path)?;
            let entries = self.checked_entries(index, tree.entries)?;
            let known = *self.file_entries[index].get_or_init(|| entries);
            if known != entries {
                return Err(Error::SourceChanged(format!(
                    "tree {} in file {index}: expected {known} entries, found {entries}",
                    self.tree_path
                )));
            }
            Ok(tree)
        })?);
        self.cache().insert(index, Arc::clone(&handle));
        Ok(handle)
    }

    /// Open (or retrieve from LRU) file `index`, lazily validating its schema against file 0 on
    /// first open.
    fn open_file(&self, index: usize) -> Result<OpenHandle<S>> {
        self.check_index(index)?;
        // Validate against file 0's schema BEFORE opening `index`, releasing file 0 so `max_open == 1` never holds both.
        let schema = match self.ref_schema.get() {
            Some(schema) => schema,
            None => {
                let first = self.open_file_raw(0)?;
                self.ref_schema
                    .get_or_init(|| TreeSchema::from_tree(&first.1))
            }
        };
        let handle = self.open_file_raw(index)?;
        if index > 0 && self.validated[index].get().is_none() {
            if let Err(e) = schema.validate(&self.tree_path, index, &handle.1) {
                let removed = self.cache().remove(index);
                drop(removed);
                return Err(e);
            }
            let _ = self.validated[index].set(());
        }
        Ok(handle)
    }

    /// Read numeric branch `branch_path` across global entries `first..last`, opening at most
    /// `max_open` files at once and validating schema compatibility lazily.
    pub fn read_range(&self, branch_path: &str, first: i64, last: i64) -> Result<Values> {
        self.join_branch(
            branch_path,
            first,
            last,
            RootFile::read_range,
            extend_values,
        )
    }

    /// Read multiple numeric branches across global entries `first..last`, coalescing I/O and
    /// decompressing baskets in parallel per file while keeping at most `max_open` files open.
    pub fn read_branches(
        &self,
        branch_paths: &[&str],
        first: i64,
        last: i64,
    ) -> Result<Vec<Values>> {
        self.join_branches(branch_paths, first, last)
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

impl<S: ByteSource> ChainReads<S> for LazyTreeChain<S> {
    fn file_count(&self) -> usize {
        self.openers.len()
    }

    fn slices(&self, first: i64, last: i64) -> Result<Vec<(usize, i64, i64)>> {
        let starts = self.ensure_starts()?;
        check_range(first, last, starts.entries())?;
        Ok(starts.slices(first, last))
    }

    fn with_tree<T>(
        &self,
        index: usize,
        read: impl FnOnce(&RootFile<S>, &Tree) -> Result<T>,
    ) -> Result<T> {
        let handle = self.open_file(index)?;
        read(&handle.0, &handle.1)
    }
}

/// File-by-file, FD-bounded, cluster-aligned multi-branch batch iterator over a [`LazyTreeChain`].
pub struct LazyTreeChainBatches<'a, S: ByteSource> {
    chain: &'a LazyTreeChain<S>,
    branch_paths: Vec<String>,
    min_entries: i64,
    next_file: usize,
    active: Option<(OpenHandle<S>, BatchState)>,
    done: bool,
}

impl<S: ByteSource> LazyTreeChainBatches<'_, S> {
    fn next_batch(&mut self) -> Result<Option<Vec<Values>>> {
        loop {
            if let Some((handle, state)) = &mut self.active {
                let (file, tree) = &**handle;
                let branches = find_branches(tree, &self.branch_paths)?;
                if let Some(batch) = state.next_batch(file, tree, &branches) {
                    return batch.map(|(_, columns)| Some(columns));
                }
            }
            // Release finished file handle BEFORE opening the next file.
            self.active = None;
            if self.next_file >= self.chain.openers.len() {
                return Ok(None);
            }
            let handle = self.chain.open_file(self.next_file)?;
            self.next_file += 1;
            let (file, tree) = &*handle;
            if tree.entries == 0 {
                continue;
            }
            let branches = find_branches(tree, &self.branch_paths)?;
            let size = BatchSize::Clusters(self.min_entries);
            let state = BatchState::new(file, tree, &branches, 0..tree.entries, size)?;
            self.active = Some((handle, state));
        }
    }
}

impl<S: ByteSource> Iterator for LazyTreeChainBatches<'_, S> {
    type Item = Result<Vec<Values>>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.done {
            return None;
        }
        let batch = self.next_batch().transpose();
        if !matches!(batch, Some(Ok(_))) {
            self.done = true;
            self.active = None;
        }
        batch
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
    starts: Starts<u64>,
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
        Self::from_files(open_files(sources)?, ntuple_path)
    }

    /// Build a chain from already-opened [`RootFile`]s.
    pub fn from_files(files: Vec<RootFile<S>>, ntuple_path: impl Into<String>) -> Result<Self> {
        let ntuple_path = ntuple_path.into();
        let ntuples = files
            .iter()
            .map(|file| file.rntuple_at(&ntuple_path))
            .collect::<Result<Vec<_>>>()?;
        let file_entries: Vec<u64> = ntuples.iter().map(|ntuple| ntuple.entries).collect();
        let what = format!("RNTuple {ntuple_path}");
        let starts = Starts::new(&file_entries, u64::checked_add, &what)?;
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
        self.starts.entries()
    }

    /// Locate global `entry` as `(file_index, local_entry)`; `None` when out of range.
    pub fn file_for(&self, entry: u64) -> Option<(usize, u64)> {
        self.starts.file_for(entry)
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
        let entry = if first > last {
            first
        } else if last > self.entries() {
            last
        } else {
            return Ok(self.starts.slices(first, last));
        };
        Err(Error::EntryOutOfRange {
            entry: i64::try_from(entry).unwrap_or(i64::MAX),
            entries: i64::try_from(self.entries()).unwrap_or(i64::MAX),
        })
    }

    /// Error returned when requesting `field` from a chain with zero files.
    fn no_field(field_path: &str) -> Error {
        Error::KeyNotFound(format!("empty RNTupleChain has no field {field_path}"))
    }

    /// Read field `field_path` (top-level or dotted subfield path) across global entries `first..last`.
    pub fn read_field(&self, field_path: &str, first: u64, last: u64) -> Result<FieldData> {
        read_joined(
            self.files.len(),
            self.slices(first, last)?,
            || Self::no_field(field_path),
            |i, first, last| self.files[i].read_field(&self.ntuples[i], field_path, first, last),
            FieldData::extend_checked,
        )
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
        read_joined(
            self.files.len(),
            slices,
            || Self::no_field(field_paths[0]),
            |i, first, last| self.files[i].read_fields(&self.ntuples[i], field_paths, first, last),
            |joined, next| {
                let mut fields = joined.iter_mut().zip(next);
                fields.try_for_each(|(joined, next)| joined.extend_checked(next))
            },
        )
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
