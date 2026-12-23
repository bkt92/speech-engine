//! A small fork-join pool for work items of a few microseconds. Idle workers poll briefly before they sleep, because a generation
//! step forks every few tens of microseconds, and the caller takes chunks itself, so it never waits for a worker that is asleep.
//! (The same approach as the kernel pool of VieNeu-TTS-Rust.)
use std::cell::UnsafeCell;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::SeqCst};
use std::sync::{Arc, Mutex};
use std::thread::{JoinHandle, Thread};
use std::time::{Duration, Instant};

type Job<'a> = dyn Fn(usize) + Sync + 'a;

const OPEN: u64 = 1 << 31;
const ACTIVE: u64 = OPEN - 1;
const SPIN: Duration = Duration::from_micros(100);

struct Shared {
    /// `round << 32 | OPEN | workers inside the job`. A worker may read `job` only after it entered while OPEN was set; the caller
    /// clears OPEN and waits for the workers to leave before the borrowed closure ends.
    state: AtomicU64,
    job: UnsafeCell<Option<(*const Job<'static>, usize)>>,
    next: AtomicUsize,
    asleep: Vec<AtomicBool>,
    panicked: AtomicBool,
    quit: AtomicBool,
}
// SAFETY: `job` is written only while no worker is inside (see `state`), by the one caller that holds `Pool::caller`.
unsafe impl Sync for Shared {}
unsafe impl Send for Shared {}

impl Shared {
    fn take_chunks(&self, f: &Job, chunks: usize) {
        loop {
            let i = self.next.fetch_add(1, SeqCst);
            if i >= chunks {
                return;
            }
            f(i);
        }
    }

    fn worker(&self, me: usize) {
        let (mut last, mut idle) = (0, Instant::now());
        while !self.quit.load(SeqCst) {
            let s = self.state.load(SeqCst);
            if s & OPEN != 0 && s >> 32 != last {
                if self.state.compare_exchange(s, s + 1, SeqCst, SeqCst).is_ok() {
                    last = s >> 32;
                    // SAFETY: entered while OPEN, so the caller keeps the closure alive until the `fetch_sub`.
                    if let Some((f, chunks)) = unsafe { *self.job.get() } {
                        let run = std::panic::AssertUnwindSafe(|| self.take_chunks(unsafe { &*f }, chunks));
                        if std::panic::catch_unwind(run).is_err() {
                            self.panicked.store(true, SeqCst);
                        }
                    }
                    self.state.fetch_sub(1, SeqCst);
                    idle = Instant::now();
                }
                continue;
            }
            for _ in 0..32 {
                std::hint::spin_loop();
            }
            if idle.elapsed() > SPIN {
                self.asleep[me].store(true, SeqCst);
                let s = self.state.load(SeqCst);
                if !(s & OPEN != 0 && s >> 32 != last) && !self.quit.load(SeqCst) {
                    std::thread::park();
                }
                self.asleep[me].store(false, SeqCst);
                idle = Instant::now();
            }
        }
    }
}

pub struct Pool {
    shared: Arc<Shared>,
    threads: Vec<Thread>,
    handles: Vec<JoinHandle<()>>,
    caller: Mutex<()>,
}

struct Close<'a>(&'a Shared);
impl Drop for Close<'_> {
    fn drop(&mut self) {
        self.0.state.fetch_and(!OPEN, SeqCst);
        let mut polls = 0u32;
        while self.0.state.load(SeqCst) & ACTIVE != 0 {
            polls += 1;
            if polls < 4096 {
                std::hint::spin_loop()
            } else {
                std::thread::yield_now()
            }
        }
    }
}

impl Pool {
    /// `threads` counts the caller: `Pool::new(1)` starts no thread.
    pub fn new(threads: usize) -> Pool {
        let extra = threads.max(1) - 1;
        let shared = Arc::new(Shared {
            state: AtomicU64::new(0),
            job: UnsafeCell::new(None),
            next: AtomicUsize::new(0),
            asleep: (0..extra).map(|_| AtomicBool::new(false)).collect(),
            panicked: AtomicBool::new(false),
            quit: AtomicBool::new(false),
        });
        let handles: Vec<_> = (0..extra)
            .map_while(|i| {
                let s = shared.clone();
                std::thread::Builder::new()
                    .name(format!("dtts-{i}"))
                    .spawn(move || s.worker(i))
                    .ok()
            })
            .collect();
        Pool {
            threads: handles.iter().map(|h| h.thread().clone()).collect(),
            shared,
            handles,
            caller: Mutex::new(()),
        }
    }

    pub fn threads(&self) -> usize {
        self.threads.len() + 1
    }

    /// Runs `f(0..chunks)` in any order and returns when all are done. A nested or concurrent call runs on its own thread only.
    pub fn run(&self, chunks: usize, f: &Job) {
        let guard = if chunks > 1 && !self.threads.is_empty() {
            self.caller.try_lock().ok()
        } else {
            None
        };
        if guard.is_none() {
            return (0..chunks).for_each(f);
        }
        let s = &*self.shared;
        // SAFETY: we hold `caller` and the last round is closed with no worker inside. Only the lifetime is erased: `Close` waits
        // for every worker to leave before this function returns or unwinds.
        unsafe { *s.job.get() = Some((std::mem::transmute::<*const Job<'_>, *const Job<'static>>(f), chunks)) };
        s.next.store(0, SeqCst);
        let round = ((s.state.load(SeqCst) >> 32) + 1) & 0x7fff_ffff;
        s.state.store(round.max(1) << 32 | OPEN, SeqCst);
        {
            let _close = Close(s);
            for (asleep, thread) in s.asleep.iter().zip(&self.threads) {
                if asleep.load(SeqCst) {
                    thread.unpark();
                }
            }
            s.take_chunks(f, chunks);
        }
        if s.panicked.swap(false, SeqCst) {
            panic!("a kernel thread panicked");
        }
    }

    /// Splits `0..n` into ranges whose length is a multiple of `unit` (except the last one) and runs them in parallel.
    pub fn split(&self, n: usize, unit: usize, f: &(dyn Fn(std::ops::Range<usize>) + Sync)) {
        let units = n.div_ceil(unit);
        let chunks = units.min(self.threads() * 2);
        self.run(chunks, &|i| {
            let at = |i: usize| (units * i / chunks * unit).min(n);
            f(at(i)..at(i + 1));
        });
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        self.shared.quit.store(true, SeqCst);
        self.threads.iter().for_each(Thread::unpark);
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}

/// A mutable buffer that parallel chunks write at disjoint places.
#[derive(Clone, Copy)]
pub struct Shards(*mut f32, usize);
unsafe impl Send for Shards {}
unsafe impl Sync for Shards {}

impl Shards {
    pub fn new(x: &mut [f32]) -> Shards {
        Shards(x.as_mut_ptr(), x.len())
    }
    pub fn ptr(self) -> *mut f32 {
        self.0
    }
    /// # Safety
    /// The buffer must be alive and no other thread may use this range meanwhile.
    #[allow(clippy::mut_from_ref)]
    pub unsafe fn slice<'a>(self, at: usize, len: usize) -> &'a mut [f32] {
        assert!(at + len <= self.1);
        std::slice::from_raw_parts_mut(self.0.add(at), len)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_chunk_runs_once() {
        let pool = Pool::new(4);
        for round in 0..3000 {
            let hits: Vec<AtomicUsize> = (0..round % 17).map(|_| AtomicUsize::new(0)).collect();
            pool.run(hits.len(), &|i| {
                hits[i].fetch_add(1, SeqCst);
            });
            assert!(hits.iter().all(|h| h.load(SeqCst) == 1));
            if round % 1000 == 0 {
                std::thread::sleep(Duration::from_millis(1)); // let the workers fall asleep
            }
        }
        let total = AtomicUsize::new(0);
        pool.split(103, 16, &|r| {
            assert!(r.start % 16 == 0);
            total.fetch_add(r.len(), SeqCst);
        });
        assert_eq!(total.into_inner(), 103);
    }

    #[test]
    fn a_panic_reaches_the_caller_and_the_pool_survives() {
        let pool = Pool::new(3);
        let run = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| pool.run(8, &|i| assert!(i != 5))));
        assert!(run.is_err());
        let n = AtomicUsize::new(0);
        pool.run(8, &|_| {
            n.fetch_add(1, SeqCst);
        });
        assert_eq!(n.into_inner(), 8);
    }
}
