//! Pure-Rust scoped worker-pool utility for parallel basket and RNTuple page decompression.
//!
//! Built solely on [`std::thread::scope`] (`#![forbid(unsafe_code)]`, zero extra dependencies).
//! Guarantees:
//! - **Deterministic ordering**: outputs are assembled in exact input index order.
//! - **Deterministic errors**: when one or more items fail, the error with the lowest input index
//!   is returned (identical to sequential execution), while an early-stop flag avoids starting
//!   work past the first failure.
//! - **Zero overhead for small reads**: runs inline on the calling thread whenever
//!   `effective_threads(setting) <= 1`, `items.len() < 2`, or `total_bytes < PARALLEL_MIN_BYTES`.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;

/// Minimum total input bytes required before spawning scoped worker threads.
///
/// Keeps small reads and counting-allocator hostile tests inline on the calling thread with zero
/// thread-spawn overhead or extra stack allocations.
pub(crate) const PARALLEL_MIN_BYTES: usize = 64 * 1024;

/// Hard upper bound on worker threads for any explicit user setting.
pub(crate) const MAX_DECOMP_THREADS: usize = 32;

/// Upper bound on worker threads chosen automatically when `setting == 0`.
const AUTO_MAX_THREADS: usize = 8;

/// Resolve a thread-count setting into the effective number of worker threads.
///
/// - `0`: automatic (`std::thread::available_parallelism()`, capped at 8, falling back to 1).
/// - `n > 0`: `n.min(MAX_DECOMP_THREADS)`.
pub(crate) fn effective_threads(setting: usize) -> usize {
    if setting == 0 {
        std::thread::available_parallelism()
            .map_or(1, std::num::NonZeroUsize::get)
            .min(AUTO_MAX_THREADS)
    } else {
        setting.min(MAX_DECOMP_THREADS)
    }
}

/// Apply `f(index, item)` across `items`, dynamically load-balancing across scoped worker threads
/// when `effective_threads(setting) > 1 && items.len() >= 2 && total_bytes >= PARALLEL_MIN_BYTES`.
///
/// Outputs preserve exact input order. On failure, returns the error for the lowest input index
/// that failed — matching sequential execution deterministically.
pub(crate) fn try_map_indexed<T, U, E, F>(
    setting: usize,
    total_bytes: usize,
    items: Vec<T>,
    f: F,
) -> std::result::Result<Vec<U>, E>
where
    T: Send,
    U: Send,
    E: Send,
    F: Fn(usize, T) -> std::result::Result<U, E> + Sync,
{
    let n = items.len();
    let threads = effective_threads(setting);
    if threads <= 1 || n < 2 || total_bytes < PARALLEL_MIN_BYTES {
        let mut out = Vec::with_capacity(n);
        for (idx, item) in items.into_iter().enumerate() {
            out.push(f(idx, item)?);
        }
        return Ok(out);
    }

    let n_workers = threads.min(n).min(MAX_DECOMP_THREADS);
    let failed = AtomicBool::new(false);
    let queue = Mutex::new(items.into_iter().enumerate());

    struct WorkerOutput<U, E> {
        done: Vec<(usize, U)>,
        err: Option<(usize, E)>,
    }

    // Pulls `(idx, item)` in strictly increasing index order. Whenever a worker fails at `k` and
    // sets `failed = true`, every index `< k` has already been pulled by some worker and will be
    // evaluated to completion before join, guaranteeing the minimum-index error is deterministic
    // while preventing unpulled indices `> k` from being started.
    let run_worker = || -> WorkerOutput<U, E> {
        let mut done = Vec::new();
        let mut err = None;
        loop {
            if failed.load(Ordering::Acquire) {
                break;
            }
            let next = {
                let mut guard = queue.lock().unwrap_or_else(|e| e.into_inner());
                if failed.load(Ordering::Acquire) {
                    None
                } else {
                    guard.next()
                }
            };
            let Some((idx, item)) = next else {
                break;
            };
            match f(idx, item) {
                Ok(value) => done.push((idx, value)),
                Err(e) => {
                    failed.store(true, Ordering::Release);
                    err = Some((idx, e));
                    break;
                }
            }
        }
        WorkerOutput { done, err }
    };

    let mut worker_results: Vec<WorkerOutput<U, E>> = std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(n_workers - 1);
        for _ in 1..n_workers {
            handles.push(scope.spawn(run_worker));
        }
        let main_result = run_worker();
        let mut collected = Vec::with_capacity(n_workers);
        collected.push(main_result);
        for handle in handles {
            match handle.join() {
                Ok(res) => collected.push(res),
                Err(payload) => std::panic::resume_unwind(payload),
            }
        }
        collected
    });

    let mut earliest_err: Option<(usize, E)> = None;
    for out in &mut worker_results {
        if let Some((idx, e)) = out.err.take() {
            if earliest_err.as_ref().is_none_or(|(best, _)| idx < *best) {
                earliest_err = Some((idx, e));
            }
        }
    }
    if let Some((_, err)) = earliest_err {
        return Err(err);
    }

    let mut ordered: Vec<Option<U>> = (0..n).map(|_| None).collect();
    for out in worker_results {
        for (idx, value) in out.done {
            ordered[idx] = Some(value);
        }
    }
    Ok(ordered.into_iter().map(|slot| slot.expect("every input item processed")).collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;

    #[test]
    fn effective_threads_caps_correctly() {
        let auto = effective_threads(0);
        assert!((1..=AUTO_MAX_THREADS).contains(&auto), "auto={auto}");
        assert_eq!(effective_threads(1), 1);
        assert_eq!(effective_threads(4), 4);
        assert_eq!(effective_threads(MAX_DECOMP_THREADS), MAX_DECOMP_THREADS);
        assert_eq!(effective_threads(MAX_DECOMP_THREADS + 50), MAX_DECOMP_THREADS);
    }

    #[test]
    fn small_inputs_stay_on_calling_thread() {
        let caller = std::thread::current().id();
        // Below byte threshold: runs inline even with setting = 4.
        let ids = try_map_indexed::<_, _, (), _>(4, PARALLEL_MIN_BYTES - 1, vec![1, 2, 3, 4], |i, x| {
            assert_eq!(std::thread::current().id(), caller);
            Ok((i, x * 2))
        })
        .unwrap();
        assert_eq!(ids, vec![(0, 2), (1, 4), (2, 6), (3, 8)]);

        // Single item: runs inline even above byte threshold.
        let one = try_map_indexed::<_, _, (), _>(4, PARALLEL_MIN_BYTES * 4, vec![42], |_, x| {
            assert_eq!(std::thread::current().id(), caller);
            Ok(x + 1)
        })
        .unwrap();
        assert_eq!(one, vec![43]);

        // Empty input.
        let empty = try_map_indexed::<usize, usize, (), _>(4, PARALLEL_MIN_BYTES * 4, vec![], |_, x| Ok(x)).unwrap();
        assert!(empty.is_empty());

        // Single-threaded setting = 1: runs inline even above byte threshold.
        let seq = try_map_indexed::<_, _, (), _>(1, PARALLEL_MIN_BYTES * 4, vec![10, 20, 30], |_, x| {
            assert_eq!(std::thread::current().id(), caller);
            Ok(x)
        })
        .unwrap();
        assert_eq!(seq, vec![10, 20, 30]);
    }

    #[test]
    fn parallel_preserves_order_and_uses_workers() {
        let items: Vec<usize> = (0..64).collect();
        let out = try_map_indexed::<_, _, (), _>(4, PARALLEL_MIN_BYTES, items, |idx, val| {
            assert_eq!(idx, val);
            Ok(val * val + 3)
        })
        .unwrap();
        let expected: Vec<usize> = (0..64).map(|v| v * v + 3).collect();
        assert_eq!(out, expected);
    }

    #[test]
    fn parallel_returns_lowest_index_error_deterministically_and_stops_early() {
        let started = AtomicUsize::new(0);
        let items: Vec<usize> = (0..200).collect();
        // Index 2 fails slowly; index 3 fails immediately. Index 2 MUST win every time.
        let err = try_map_indexed(4, PARALLEL_MIN_BYTES, items, |idx, _| -> std::result::Result<usize, usize> {
            started.fetch_add(1, Ordering::Relaxed);
            match idx {
                2 => {
                    // Spin briefly so another worker grabs and fails index 3 first.
                    std::thread::sleep(std::time::Duration::from_millis(20));
                    Err(2)
                }
                3 | 5 | 7 => Err(idx),
                _ => Ok(idx),
            }
        })
        .unwrap_err();
        assert_eq!(err, 2);
        // Early stop should prevent processing the entire tail of 200 items.
        assert!(started.load(Ordering::Relaxed) < 100, "started={}", started.load(Ordering::Relaxed));
    }
}
