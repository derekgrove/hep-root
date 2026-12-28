//! Pure-Rust worker-pool utilities for parallel basket/page decompression and compression.
//!
//! Built solely on the Rust standard library (`#![forbid(unsafe_code)]`, zero extra dependencies):
//! - [`try_map_indexed`] uses [`std::thread::scope`] so callers can pass borrowed, non-`'static`
//!   closures and payloads (such as slices referencing a `RootFile` buffer or reader state) without
//!   any unsafe lifetime erasure. The [`PARALLEL_MIN_BYTES`] (64 KiB) work threshold amortizes
//!   scoped thread-spawn cost on small reads.
//! - [`try_map_indexed_owned`] accepts `'static` owned payloads (such as uncompressed `Vec<u8>`
//!   basket buffers in `TreeWriter`) and executes them on a lazily initialized, reusable global
//!   worker pool, avoiding per-call OS thread creation churn across repeated flush waves.
//!
//! Callers that already parallelize externally across files or trees should set their thread
//! setting (`decompression_threads` / `compression_threads`) to `1` to avoid thread
//! oversubscription.
//!
//! Guarantees shared by both entry points:
//! - **Deterministic ordering**: outputs are assembled in exact input index order.
//! - **Deterministic errors**: when one or more items fail, the error with the lowest input index
//!   is returned (identical to sequential execution), while an early-stop flag avoids starting
//!   work past the first failure.
//! - **Zero overhead for small work**: runs inline on the calling thread (without spawning threads
//!   or initializing the global pool) whenever `effective_threads(setting) <= 1`, `items.len() < 2`,
//!   or `total_bytes < PARALLEL_MIN_BYTES`.

use std::any::Any;
use std::collections::VecDeque;
use std::iter::Enumerate;
use std::panic::{catch_unwind, resume_unwind, AssertUnwindSafe};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock, PoisonError};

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

/// Shared work queue processed concurrently by worker threads until drained or halted by an error/panic.
struct Batch<T, U, E, F> {
    state: Mutex<BatchState<T, U, E>>,
    /// Signaled whenever `in_flight` drops to zero.
    idle: Condvar,
    work: F,
}

struct BatchState<T, U, E> {
    items: Enumerate<std::vec::IntoIter<T>>,
    /// Number of items currently executing across worker threads.
    in_flight: usize,
    done: Vec<Option<U>>,
    /// Lowest-index error observed so far.
    error: Option<(usize, E)>,
    panic: Option<Box<dyn Any + Send>>,
}

impl<T, U, E, F: Fn(usize, T) -> Result<U, E>> Batch<T, U, E, F> {
    fn new(items: Vec<T>, work: F) -> Self {
        Batch {
            state: Mutex::new(BatchState {
                done: items.iter().map(|_| None).collect(),
                items: items.into_iter().enumerate(),
                in_flight: 0,
                error: None,
                panic: None,
            }),
            idle: Condvar::new(),
            work,
        }
    }

    /// Pull and execute items in index order until exhausted or an error/panic occurs. Because items
    /// are claimed in ascending index order, any earlier index is already in flight when a failure
    /// happens, guaranteeing the lowest-index error wins regardless of thread scheduling.
    fn run(&self) {
        let mut state = lock(&self.state);
        while state.error.is_none() && state.panic.is_none() {
            let Some((at, item)) = state.items.next() else {
                break;
            };
            state.in_flight += 1;
            drop(state);
            let outcome = catch_unwind(AssertUnwindSafe(|| (self.work)(at, item)));
            state = lock(&self.state);
            state.in_flight -= 1;
            match outcome {
                Ok(Ok(value)) => state.done[at] = Some(value),
                Ok(Err(error)) => {
                    if state.error.as_ref().is_none_or(|(first, _)| at < *first) {
                        state.error = Some((at, error));
                    }
                }
                Err(panic) => state.panic = Some(panic),
            }
            if state.in_flight == 0 {
                self.idle.notify_all();
            }
        }
    }

    /// Wait for all in-flight items to complete and collect results, propagating any worker panic.
    fn finish(&self) -> Result<Vec<U>, E> {
        let mut state = lock(&self.state);
        while state.in_flight > 0 {
            state = self
                .idle
                .wait(state)
                .unwrap_or_else(PoisonError::into_inner);
        }
        // Clear remaining items so any late-starting pool worker exits immediately.
        state.items = Vec::new().into_iter().enumerate();
        if let Some(panic) = state.panic.take() {
            drop(state);
            resume_unwind(panic);
        }
        if let Some((_, error)) = state.error.take() {
            return Err(error);
        }
        let done = std::mem::take(&mut state.done).into_iter();
        Ok(done
            .map(|value| value.expect("every item was worked on"))
            .collect())
    }
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Number of threads to use for `items` totaling `total_bytes` (`<= 1` means run inline on the caller thread).
fn threads_for(setting: usize, total_bytes: usize, items: usize) -> usize {
    if total_bytes < PARALLEL_MIN_BYTES {
        return 1;
    }
    effective_threads(setting).min(items)
}

fn map_inline<T, U, E>(items: Vec<T>, f: impl Fn(usize, T) -> Result<U, E>) -> Result<Vec<U>, E> {
    let items = items.into_iter().enumerate();
    items.map(|(at, item)| f(at, item)).collect()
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
) -> Result<Vec<U>, E>
where
    T: Send,
    U: Send,
    E: Send,
    F: Fn(usize, T) -> Result<U, E> + Sync,
{
    let threads = threads_for(setting, total_bytes, items.len());
    if threads < 2 {
        return map_inline(items, f);
    }
    let batch = Batch::new(items, f);
    std::thread::scope(|scope| {
        for _ in 1..threads {
            scope.spawn(|| batch.run());
        }
        batch.run();
    });
    batch.finish()
}

type PoolTask = Box<dyn FnOnce() + Send + 'static>;

struct PoolQueue {
    tasks: VecDeque<PoolTask>,
    spawned: usize,
}

struct OwnedPool {
    queue: Mutex<PoolQueue>,
    cv: Condvar,
}

impl OwnedPool {
    fn new() -> Self {
        OwnedPool {
            queue: Mutex::new(PoolQueue {
                tasks: VecDeque::new(),
                spawned: 0,
            }),
            cv: Condvar::new(),
        }
    }

    fn worker_loop(&'static self) {
        loop {
            let task = {
                let mut q = lock(&self.queue);
                while q.tasks.is_empty() {
                    q = self.cv.wait(q).unwrap_or_else(PoisonError::into_inner);
                }
                q.tasks.pop_front()
            };
            if let Some(task) = task {
                let _ = catch_unwind(AssertUnwindSafe(task));
            }
        }
    }

    fn submit(&'static self, n_helpers: usize, mut make_task: impl FnMut() -> PoolTask) {
        let mut q = lock(&self.queue);
        let target = n_helpers.min(MAX_DECOMP_THREADS - 1);
        while q.spawned < target {
            let builder =
                std::thread::Builder::new().name(format!("hep-root-worker-{}", q.spawned));
            match builder.spawn(move || self.worker_loop()) {
                Ok(_) => q.spawned += 1,
                Err(_) => break,
            }
        }
        let to_push = n_helpers.min(q.spawned);
        for _ in 0..to_push {
            q.tasks.push_back(make_task());
        }
        if to_push == 1 {
            self.cv.notify_one();
        } else if to_push > 1 {
            self.cv.notify_all();
        }
    }
}

fn global_owned_pool() -> &'static OwnedPool {
    static POOL: OnceLock<OwnedPool> = OnceLock::new();
    POOL.get_or_init(OwnedPool::new)
}

/// Apply `f(index, item)` across owned `'static` `items`, dynamically load-balancing across a
/// lazily initialized reusable global worker pool when
/// `effective_threads(setting) > 1 && items.len() >= 2 && total_bytes >= PARALLEL_MIN_BYTES`.
///
/// The calling thread participates alongside pool workers and waits only for in-flight items (never
/// for unstarted helper tasks), so concurrent or nested invocations cannot deadlock. Outputs
/// preserve exact input index order and errors deterministically return the lowest failing index.
pub(crate) fn try_map_indexed_owned<T, U, E, F>(
    setting: usize,
    total_bytes: usize,
    items: Vec<T>,
    f: F,
) -> Result<Vec<U>, E>
where
    T: Send + 'static,
    U: Send + 'static,
    E: Send + 'static,
    F: Fn(usize, T) -> Result<U, E> + Send + Sync + 'static,
{
    let threads = threads_for(setting, total_bytes, items.len());
    if threads < 2 {
        return map_inline(items, f);
    }
    let batch = Arc::new(Batch::new(items, f));
    global_owned_pool().submit(threads - 1, || {
        let batch = Arc::clone(&batch);
        Box::new(move || batch.run())
    });
    // Run on the calling thread too so work always completes even if all pool workers are busy.
    batch.run();
    batch.finish()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[test]
    fn effective_threads_caps_correctly() {
        let auto = effective_threads(0);
        assert!((1..=AUTO_MAX_THREADS).contains(&auto), "auto={auto}");
        assert_eq!(effective_threads(1), 1);
        assert_eq!(effective_threads(4), 4);
        assert_eq!(effective_threads(MAX_DECOMP_THREADS), MAX_DECOMP_THREADS);
        assert_eq!(
            effective_threads(MAX_DECOMP_THREADS + 50),
            MAX_DECOMP_THREADS
        );
    }

    #[test]
    fn small_inputs_stay_on_calling_thread() {
        let caller = std::thread::current().id();
        // Below byte threshold: runs inline even with setting = 4.
        let ids =
            try_map_indexed::<_, _, (), _>(4, PARALLEL_MIN_BYTES - 1, vec![1, 2, 3, 4], |i, x| {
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
        let empty =
            try_map_indexed::<usize, usize, (), _>(4, PARALLEL_MIN_BYTES * 4, vec![], |_, x| Ok(x))
                .unwrap();
        assert!(empty.is_empty());

        // Single-threaded setting = 1: runs inline even above byte threshold.
        let seq =
            try_map_indexed::<_, _, (), _>(1, PARALLEL_MIN_BYTES * 4, vec![10, 20, 30], |_, x| {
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
        let err = try_map_indexed(
            4,
            PARALLEL_MIN_BYTES,
            items,
            |idx, _| -> std::result::Result<usize, usize> {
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
            },
        )
        .unwrap_err();
        assert_eq!(err, 2);
        // Early stop should prevent processing the entire tail of 200 items.
        assert!(
            started.load(Ordering::Relaxed) < 100,
            "started={}",
            started.load(Ordering::Relaxed)
        );
    }

    #[test]
    fn owned_small_inputs_stay_on_calling_thread() {
        let caller = std::thread::current().id();
        let ids = try_map_indexed_owned::<_, _, (), _>(
            4,
            PARALLEL_MIN_BYTES - 1,
            vec![1, 2, 3, 4],
            move |i, x| {
                assert_eq!(std::thread::current().id(), caller);
                Ok((i, x * 2))
            },
        )
        .unwrap();
        assert_eq!(ids, vec![(0, 2), (1, 4), (2, 6), (3, 8)]);

        let one = try_map_indexed_owned::<_, _, (), _>(
            4,
            PARALLEL_MIN_BYTES * 4,
            vec![42],
            move |_, x| {
                assert_eq!(std::thread::current().id(), caller);
                Ok(x + 1)
            },
        )
        .unwrap();
        assert_eq!(one, vec![43]);

        let empty = try_map_indexed_owned::<usize, usize, (), _>(
            4,
            PARALLEL_MIN_BYTES * 4,
            vec![],
            |_, x| Ok(x),
        )
        .unwrap();
        assert!(empty.is_empty());

        let seq = try_map_indexed_owned::<_, _, (), _>(
            1,
            PARALLEL_MIN_BYTES * 4,
            vec![10, 20, 30],
            move |_, x| {
                assert_eq!(std::thread::current().id(), caller);
                Ok(x)
            },
        )
        .unwrap();
        assert_eq!(seq, vec![10, 20, 30]);
    }

    #[test]
    fn owned_parallel_reuses_pool_preserves_order_and_determinism() {
        let mut all_seen: HashSet<std::thread::ThreadId> = HashSet::new();
        for wave in 0..8usize {
            let items: Vec<usize> = (0..64).collect();
            let out = try_map_indexed_owned::<_, _, (), _>(
                4,
                PARALLEL_MIN_BYTES,
                items,
                move |idx, val| {
                    assert_eq!(idx, val);
                    Ok((val * val + wave, std::thread::current().id()))
                },
            )
            .unwrap();
            for (idx, (v, tid)) in out.into_iter().enumerate() {
                assert_eq!(v, idx * idx + wave);
                all_seen.insert(tid);
            }
        }
        // Across 8 waves with setting=4, the reusable pool keeps total distinct worker IDs bounded
        // (1 caller + at most MAX_DECOMP_THREADS-1 pool threads, far below 8 * 4 fresh OS threads).
        assert!(
            all_seen.len() <= MAX_DECOMP_THREADS,
            "too many distinct threads: {}",
            all_seen.len()
        );
    }

    #[test]
    fn owned_parallel_returns_lowest_index_error_and_stops_early() {
        let started = Arc::new(AtomicUsize::new(0));
        let started_c = Arc::clone(&started);
        let items: Vec<usize> = (0..200).collect();
        let err = try_map_indexed_owned(
            4,
            PARALLEL_MIN_BYTES,
            items,
            move |idx, _| -> std::result::Result<usize, usize> {
                started_c.fetch_add(1, Ordering::Relaxed);
                match idx {
                    2 => {
                        std::thread::sleep(std::time::Duration::from_millis(20));
                        Err(2)
                    }
                    3 | 5 | 7 => Err(idx),
                    _ => Ok(idx),
                }
            },
        )
        .unwrap_err();
        assert_eq!(err, 2);
        assert!(
            started.load(Ordering::Relaxed) < 100,
            "started={}",
            started.load(Ordering::Relaxed)
        );
    }

    #[test]
    fn owned_parallel_nested_and_concurrent_never_deadlocks() {
        // Nested call inside pool workers + concurrent outer callers must complete cleanly.
        let handles: Vec<_> = (0..4usize)
            .map(|t| {
                std::thread::spawn(move || {
                    let outer: Vec<usize> = (0..8).collect();
                    let res = try_map_indexed_owned::<_, _, (), _>(
                        4,
                        PARALLEL_MIN_BYTES,
                        outer,
                        move |i, v| {
                            let inner: Vec<usize> =
                                (0..8).map(|j| t * 100 + i * 10 + j + v).collect();
                            let inner_out = try_map_indexed_owned::<_, _, (), _>(
                                4,
                                PARALLEL_MIN_BYTES,
                                inner,
                                |_, x| Ok(x * 2),
                            )?;
                            Ok(inner_out.into_iter().sum::<usize>())
                        },
                    )
                    .unwrap();
                    assert_eq!(res.len(), 8);
                })
            })
            .collect();
        for h in handles {
            h.join().unwrap();
        }
    }

    #[test]
    fn owned_parallel_propagates_panic_and_keeps_pool_healthy() {
        let panicked = std::panic::catch_unwind(|| {
            let _ = try_map_indexed_owned::<_, _, (), _>(
                4,
                PARALLEL_MIN_BYTES,
                (0..16).collect(),
                |idx, v| {
                    if idx == 3 {
                        panic!("deliberate worker panic");
                    }
                    Ok(v + 1)
                },
            );
        });
        assert!(panicked.is_err());

        // Subsequent parallel batch on the same global pool must still succeed cleanly.
        let ok = try_map_indexed_owned::<_, _, (), _>(
            4,
            PARALLEL_MIN_BYTES,
            (0..32).collect(),
            |_, v| Ok(v * 3),
        )
        .unwrap();
        let expected: Vec<usize> = (0..32).map(|v| v * 3).collect();
        assert_eq!(ok, expected);
    }

    #[test]
    fn scoped_parallel_propagates_the_panic_of_the_work() {
        for threads in [1, 4] {
            let panicked = std::panic::catch_unwind(|| {
                try_map_indexed(threads, PARALLEL_MIN_BYTES, (0..16).collect(), |at, v| {
                    assert_ne!(at, 3, "deliberate panic");
                    Ok::<usize, ()>(v)
                })
            });
            let message = panicked.expect_err("the panic goes on");
            let message = message.downcast_ref::<String>().unwrap();
            assert!(message.contains("deliberate panic"), "{message}");
        }
    }
}
