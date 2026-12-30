//===----------------------------------------------------------------------===//
// Copyright (c) 2026, Modular Inc. All rights reserved.
//
// Licensed under the MAX License:
// https://modular.com/legal/max-license
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//===----------------------------------------------------------------------===//
//! When an encode is worth spreading across the pool, and into how many
//! pieces.
//!
//! Both sizes are derived per tokenizer from two measured quantities: what one
//! fan-out costs on this host (`Pool::dispatch_secs`) and how fast the serial
//! path runs for this family (`Plan::serial_rate`). The ratios that turn those
//! into sizes are `FAN_OUT_DISPATCHES` and `CHUNK_DISPATCHES`.
//!
//! Chunking can never change an id: every boundary a segmenter hands back is
//! one it has proven safe, so the token stream is the same at any chunk count.

use std::{
    sync::{LazyLock, OnceLock},
    time::Instant,
};

use rayon::{ThreadPoolBuilder, prelude::*};

/// A sample of the agentic corpus, for measuring the serial rate. Eight
/// kilobytes: past that the piece cache is in steady state and per-call
/// overhead is under a percent, and measuring still costs tens of microseconds.
#[doc(hidden)]
pub const RATE_SAMPLE: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/data/serial_rate_sample.txt"
));

/// Serial time, in fan-out costs, above which fanning out pays.
///
/// From `bench_parallel_crossover` on an 18-core M5 Pro (fan-out 15.5 us,
/// serial 738 MiB/s Kimi and 446 Qwen), fan-out pinned on at every size so the
/// losing half of the curve shows: parallel over serial is 0.52-0.61 at 3-5
/// fan-out costs of work, 1.08 at 10, 2.47 at 32. Break-even near 9; twelve,
/// because criterion runs one input back to back and the pool never parks
/// where a serving process leaves gaps. First parallel size is then 141 KB for
/// Kimi, 85 Qwen, 78 Llama, 53 Gemma, against the 128 KB every family shared
/// before. No value here reaches a 16-32 KB serving prompt: at 16 KB a
/// byte-level family holds 2 fan-out costs and measures 0.46-0.99, and it is
/// the 15.5 us fan-out that stands in the way, not where the line is drawn.
const FAN_OUT_DISPATCHES: f64 = 12.0;

/// Serial work per chunk, as a share of one fan-out cost.
///
/// Chunks are `len / chunk_bytes` capped at the pool, so this sets how many
/// workers an input reaches. One, which is 7-12 KB by family here. Parallel
/// over serial at chunks of 4 KB then 8: Kimi 1.31/1.40 at 6D and 2.34/3.32 at
/// 17D, Qwen 0.78/1.62 and 1.39/2.56 -- halving the chunk doubles workers and
/// wake-ups both, and past a few fan-out costs the wake-ups win.
const CHUNK_DISPATCHES: f64 = 1.0;

/// The pool every within-input fan-out runs on, and what a fan-out costs.
pub(crate) struct Pool {
    pool: rayon::ThreadPool,
    dispatch_secs: f64,
}

pub(crate) static POOL: LazyLock<Pool> = LazyLock::new(Pool::build);

impl Pool {
    fn build() -> Self {
        let threads = thread_count();
        let pool = ThreadPoolBuilder::new()
            .num_threads(threads)
            .thread_name(|i| format!("tokenizer-{i}"))
            .stack_size(2 * 1024 * 1024)
            .build()
            .expect("failed to build tokenizer thread pool");
        // Measured from a thread of its own. `install` called from a worker of
        // another rayon pool runs that pool's jobs while it waits, and one of
        // them can need `POOL`, or the plan whose derivation is forcing it,
        // while this build still holds both: the thread would wait on itself.
        let dispatch_secs = override_of("TOKENIZER_PARALLEL_DISPATCH_NANOS").map_or_else(
            || {
                std::thread::scope(|scope| {
                    scope
                        .spawn(|| measure_dispatch(&pool, threads))
                        .join()
                        .expect("measuring the dispatch cost panicked")
                })
            },
            |v| v as f64 / 1e9,
        );
        Self {
            pool,
            dispatch_secs,
        }
    }

    pub(crate) fn threads(&self) -> usize {
        self.pool.current_num_threads()
    }

    /// Seconds a fan-out costs on this host.
    #[doc(hidden)]
    pub fn dispatch_secs(&self) -> f64 {
        self.dispatch_secs
    }

    pub(crate) fn install<R: Send>(&self, f: impl FnOnce() -> R + Send) -> R {
        self.pool.install(f)
    }
}

/// `RAYON_NUM_THREADS`, else what the process is allowed (cgroup-aware in
/// containers).
fn thread_count() -> usize {
    std::env::var("RAYON_NUM_THREADS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or_else(|| {
            std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(1)
        })
}

/// One fan-out to `threads` no-op tasks and the gather back, as the fastest of
/// 32 repetitions. The shape is the encoder's rather than a bare `join`, so
/// the collect the encoder pays is in the number. The fastest, not the median:
/// the median moved between 29 and 226 microseconds across runs on a busy
/// laptop, and every derived size would have moved with it.
fn measure_dispatch(pool: &rayon::ThreadPool, threads: usize) -> f64 {
    let once = || {
        pool.install(|| {
            (0..threads)
                .into_par_iter()
                .with_min_len(1)
                .map(|i| std::hint::black_box(i as u32))
                .collect::<Vec<u32>>()
        })
    };
    // The first fan-outs wake threads that have never run.
    for _ in 0..8 {
        std::hint::black_box(once());
    }
    (0..32)
        .map(|_| {
            let at = Instant::now();
            std::hint::black_box(once());
            at.elapsed().as_secs_f64()
        })
        .fold(f64::INFINITY, f64::min)
}

/// A benchmark's override of a derived number; production sets none.
/// `TOKENIZER_PARALLEL_DISPATCH_NANOS` skips the dispatch measurement;
/// `TOKENIZER_PARALLEL_THRESHOLD_BYTES` and `TOKENIZER_PARALLEL_CHUNK_BYTES`
/// pin the two sizes.
fn override_of(name: &str) -> Option<u64> {
    std::env::var(name).ok()?.trim().parse().ok()
}

/// What this tokenizer should do with an input of a given length. Computed
/// once, on the first input whose segmenter allows chunking; the serial-rate
/// measurement inside costs about what encoding 24 KB does.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Plan {
    /// Bytes a second the serial path ran at on [`RATE_SAMPLE`].
    serial_rate: f64,
    /// At or above this many bytes, fan out.
    threshold: usize,
    chunk: usize,
}

impl Plan {
    pub(crate) fn derive(serial_rate: f64) -> Self {
        let bytes_per_dispatch = serial_rate * POOL.dispatch_secs;
        Self {
            serial_rate,
            threshold: override_of("TOKENIZER_PARALLEL_THRESHOLD_BYTES").map_or_else(
                || (FAN_OUT_DISPATCHES * bytes_per_dispatch) as usize,
                |v| v as usize,
            ),
            chunk: override_of("TOKENIZER_PARALLEL_CHUNK_BYTES")
                .map_or_else(
                    || (CHUNK_DISPATCHES * bytes_per_dispatch) as usize,
                    |v| v as usize,
                )
                .max(1),
        }
    }

    #[inline]
    pub(crate) fn fan_out(&self, len: usize) -> bool {
        len >= self.threshold
    }

    pub(crate) fn chunks(&self, len: usize) -> usize {
        (len / self.chunk).clamp(1, POOL.threads())
    }

    /// The three numbers, for the bench that reports the model.
    #[doc(hidden)]
    #[must_use]
    pub fn as_measured(&self) -> (f64, usize, usize) {
        (self.serial_rate, self.threshold, self.chunk)
    }
}

/// A tokenizer's plan, measured on first use, so a process that never encodes
/// anything large never pays for the measurement.
#[derive(Default)]
pub(crate) struct LazyPlan(OnceLock<Plan>);

impl Clone for LazyPlan {
    /// A clone starts unmeasured: cloning is how a benchmark makes a tokenizer
    /// with one knob moved, and the old rate would describe the wrong thing.
    fn clone(&self) -> Self {
        Self(OnceLock::new())
    }
}

impl std::fmt::Debug for LazyPlan {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.0.get().fmt(f)
    }
}

impl LazyPlan {
    #[inline]
    pub(crate) fn get(&self, rate: impl FnOnce() -> f64) -> &Plan {
        self.0.get_or_init(|| Plan::derive(rate()))
    }

    /// Pin the plan instead of measuring it, for the bench that drives both
    /// halves of the crossover curve: a threshold of 0 fans out at every size.
    #[doc(hidden)]
    pub fn pin(&self, threshold: usize, chunk: usize) {
        let _ = self.0.set(Plan {
            serial_rate: f64::NAN,
            threshold,
            chunk: chunk.max(1),
        });
    }
}

/// Bytes a second `encode` runs at: the fastest of three passes over `sample`,
/// after three discarded ones.
pub(crate) fn measure_rate(sample: &str, mut encode: impl FnMut(&str)) -> f64 {
    // A process's first pass runs against an empty piece cache and untouched
    // blob pages: 2.1x slower for Kimi, 2.6x for Qwen. Under-reading the rate
    // moves the threshold down, which fans out inputs better left alone.
    for _ in 0..3 {
        encode(sample);
    }
    let fastest = (0..3)
        .map(|_| {
            let at = Instant::now();
            encode(sample);
            at.elapsed().as_secs_f64()
        })
        .fold(f64::INFINITY, f64::min);
    // A clock too coarse to see 8 KB of work would divide by zero and make
    // every input look worth fanning out.
    if fastest <= 0.0 {
        return f64::INFINITY;
    }
    sample.len() as f64 / fastest
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_plan_follows_the_measurements() {
        assert!(POOL.dispatch_secs > 0.0, "a fan-out cannot be free");
        assert!(
            POOL.dispatch_secs < 1e-2,
            "a fan-out of empty tasks cannot take 10 ms"
        );
        let plan = Plan::derive(600.0 * 1024.0 * 1024.0);
        assert!(plan.chunk > 0);
        assert!(
            plan.threshold > plan.chunk,
            "an input at the threshold must be worth more than one chunk"
        );
        assert_eq!(plan.chunks(0), 1);
        assert_eq!(plan.chunks(plan.chunk * 4), 4.min(POOL.threads()));
        assert!(plan.chunks(usize::MAX / 2) <= POOL.threads());
    }

    #[test]
    fn the_threshold_is_fan_out_over_chunk_many_chunks() {
        let plan = Plan::derive(1.0e9);
        if std::env::var_os("TOKENIZER_PARALLEL_THRESHOLD_BYTES").is_none()
            && std::env::var_os("TOKENIZER_PARALLEL_CHUNK_BYTES").is_none()
        {
            let ratio = plan.threshold as f64 / plan.chunk as f64;
            assert!((ratio - FAN_OUT_DISPATCHES / CHUNK_DISPATCHES).abs() < 0.1);
        }
    }

    /// Built from a worker of another pool, the build must not run that pool's
    /// queued jobs: the first encode builds `POOL` inside a plan's
    /// initialization, and a stolen job needing the same plan or `POOL`
    /// deadlocked the live parity harness, which encodes from a rayon pool.
    #[test]
    fn building_the_pool_runs_none_of_the_callers_jobs() {
        let outer = ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .expect("builds");
        let building = std::sync::atomic::AtomicBool::new(false);
        let ran_during_build = std::sync::atomic::AtomicUsize::new(0);
        outer.scope(|scope| {
            for _ in 0..4 {
                scope.spawn(|_| {
                    if building.load(std::sync::atomic::Ordering::SeqCst) {
                        ran_during_build.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                    }
                });
            }
            // Spawned last, so the one worker runs it first and the others wait
            // in its queue for the whole build.
            scope.spawn(|_| {
                building.store(true, std::sync::atomic::Ordering::SeqCst);
                std::hint::black_box(Pool::build());
                building.store(false, std::sync::atomic::Ordering::SeqCst);
            });
        });
        assert_eq!(
            ran_during_build.load(std::sync::atomic::Ordering::SeqCst),
            0
        );
    }

    #[test]
    fn a_rate_is_bytes_over_the_time_they_took() {
        let rate = measure_rate("0123456789", |s| {
            std::thread::sleep(std::time::Duration::from_micros(100));
            std::hint::black_box(s);
        });
        assert!(rate > 0.0 && rate < 100_000.0, "rate was {rate}");
    }
}
