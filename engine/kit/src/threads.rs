//! Work shared out between threads.

use std::num::NonZero;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::thread;

/// The number of threads the machine runs at once.
pub fn available_threads() -> usize {
    thread::available_parallelism().map_or(1, NonZero::get)
}

/// Locks `mutex`, even if a thread panicked while it held it: everything kept under a lock here
/// (output, files, tallies) is still whole after a panic elsewhere.
pub fn lock<T: ?Sized>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Does the jobs numbered from 0 up to `jobs` on `threads` threads, each with a state of its own,
/// which `start` makes from the thread's number. Returns what they came to, in the order of the
/// jobs. After an error no further job is begun, and the error is returned.
pub fn run_jobs<S, T: Send, E: Send>(
    jobs: u64,
    threads: usize,
    start: impl Fn(usize) -> S + Sync,
    job: impl Fn(&mut S, u64) -> Result<T, E> + Sync,
) -> Result<Vec<T>, E> {
    let next = AtomicU64::new(0);
    let work = |thread| {
        let mut state = start(thread);
        let mut done = Vec::new();
        loop {
            let index = next.fetch_add(1, Relaxed);
            if index >= jobs {
                return Ok(done);
            }
            match job(&mut state, index) {
                Ok(result) => done.push((index, result)),
                Err(error) => {
                    next.store(jobs, Relaxed);
                    return Err(error);
                }
            }
        }
    };
    let done: Result<Vec<_>, E> = thread::scope(|scope| {
        let work = &work;
        let workers: Vec<_> =
            (0..threads.max(1)).map(|thread| scope.spawn(move || work(thread))).collect();
        workers.into_iter().map(|worker| worker.join().expect("no job panics")).collect()
    });
    let mut done: Vec<(u64, T)> = done?.into_iter().flatten().collect();
    done.sort_unstable_by_key(|&(index, _)| index);
    Ok(done.into_iter().map(|(_, result)| result).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_job_is_done_once_and_its_result_kept_in_order() {
        for threads in [0, 1, 3, 8] {
            let squares = run_jobs(100, threads, |_| (), |(), i| Ok::<_, ()>(i * i));
            assert_eq!(squares, Ok((0..100).map(|i| i * i).collect()));
        }
        // Each thread counts its own jobs.
        let counts = run_jobs(50, 4, |_| 0, |count, _| Ok::<_, ()>(std::mem::replace(count, 1)));
        assert!((1..=4).contains(&counts.unwrap().iter().filter(|&&first| first == 0).count()));
    }

    #[test]
    fn an_error_ends_the_work() {
        let begun = AtomicU64::new(0);
        let done = run_jobs(
            1_000_000,
            2,
            |_| (),
            |(), i| {
                begun.fetch_add(1, Relaxed);
                if i == 10 { Err("no more") } else { Ok(()) }
            },
        );
        assert_eq!(done, Err("no more"));
        assert!(begun.into_inner() < 1_000_000);
    }
}
