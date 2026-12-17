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
//! Microbenchmark: linear-scan vs side-index activate from a FIFO queue
//! of ~2 KB `Request` structs. Drives the eng-ohj design decision (do we
//! ship the `prefill_id_index` side-index or stay with the linear scan?).
//!
//! Two access patterns at queue depths {10, 100, 1000, 10000}:
//! - FIFO order (front-to-back): what `DefaultSchedulingPolicy` does in
//!   practice — the linear scan is amortized O(1) for this pattern.
//! - Random order: worst case for the linear scan. The side-index removes
//!   the ID search, but still pays for `VecDeque::remove(pos)` and index
//!   maintenance, so this benchmark measures the real constant-factor tradeoff.
//!
//! Run with: `cargo test --release -p engine-sched --test activate_bench
//!           -- --ignored --nocapture`
//!
//! Marked `#[ignore]` so it doesn't run in normal CI. ~5 s wall time.
#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::unreadable_literal,
    clippy::items_after_statements
)]

use std::{collections::VecDeque, time::Instant};

use engine_core::request::{Request, RequestId};
use hashbrown::HashMap;
use smallvec::{SmallVec, smallvec};

// ---- Two implementations under test --------------------------------------

/// What the current slim branch ships: linear scan via `.position()`.
struct LinearScan {
    queue: VecDeque<Request>,
}

impl LinearScan {
    fn new() -> Self {
        Self {
            queue: VecDeque::new(),
        }
    }
    fn push_back(&mut self, req: Request) {
        self.queue.push_back(req);
    }
    fn activate(&mut self, id: RequestId) -> Request {
        let pos = self
            .queue
            .iter()
            .position(|r| r.id == id)
            .expect("not in queue");
        self.queue.remove(pos).unwrap()
    }
}

/// What the original side-index commits proposed.
struct SideIndex {
    queue: VecDeque<Request>,
    id_index: HashMap<RequestId, usize>,
}

impl SideIndex {
    fn new() -> Self {
        Self {
            queue: VecDeque::new(),
            id_index: HashMap::new(),
        }
    }
    fn push_back(&mut self, req: Request) {
        let pos = self.queue.len();
        let id = req.id;
        self.queue.push_back(req);
        self.id_index.insert(id, pos);
    }
    fn activate(&mut self, id: RequestId) -> Request {
        let pos = self.id_index.remove(&id).expect("not in index");
        let req = self.queue.remove(pos).expect("queue desync");
        for idx in self.id_index.values_mut() {
            if *idx > pos {
                *idx -= 1;
            }
        }
        req
    }
}

// ---- Workload helpers ----------------------------------------------------

/// Build a `Request` with a 128-token prompt so the inline `SmallVec`
/// fills its stack capacity — same shape the scheduler sees in practice.
fn make_request(id: u64) -> Request {
    let prompt: SmallVec<[i64; 128]> = (0..128).collect();
    Request {
        id: RequestId(id),
        prompt_tokens: prompt,
        max_new_tokens: 64,
        eos_token_ids: smallvec![128_001],
        ..Request::default()
    }
}

/// Simple Lehmer LCG for reproducible random shuffling (no rand dep).
struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.0
    }
    fn shuffle<T>(&mut self, slice: &mut [T]) {
        for i in (1..slice.len()).rev() {
            let j = (self.next() as usize) % (i + 1);
            slice.swap(i, j);
        }
    }
}

fn quantile(sorted: &[u128], q: f64) -> u128 {
    if sorted.is_empty() {
        return 0;
    }
    let idx = ((sorted.len() as f64 - 1.0) * q).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

// ---- Bench drivers --------------------------------------------------------

fn bench<F>(name: &str, depth: usize, mut run: F)
where
    F: FnMut(&[u64]) -> Vec<u128>,
{
    // Build activation order: 0..depth, optionally shuffled by caller.
    let order: Vec<u64> = (0..depth as u64).collect();

    // Warmup + measurement. We rebuild the queue for each repetition so
    // the side-index isn't gradually emptied across reps.
    let reps = if depth <= 100 {
        1000
    } else if depth <= 1000 {
        100
    } else {
        10
    };

    let mut all_per_activate: Vec<u128> = Vec::with_capacity(reps * depth);
    let t_total = Instant::now();
    for _ in 0..reps {
        let rep_samples = run(&order);
        all_per_activate.extend_from_slice(&rep_samples);
    }
    let total_elapsed = t_total.elapsed();

    all_per_activate.sort_unstable();
    let mean = all_per_activate.iter().sum::<u128>() as f64 / all_per_activate.len() as f64;
    let p50 = quantile(&all_per_activate, 0.50);
    let p99 = quantile(&all_per_activate, 0.99);

    println!(
        "  {name:<26} depth={depth:>5} reps={reps:>4} mean={mean:>7.0} ns  p50={p50:>6} ns  p99={p99:>7} ns  total={total_elapsed:?}"
    );
}

fn run_linear_scan(depth: usize, order_shuffle: bool) -> impl FnMut(&[u64]) -> Vec<u128> {
    let mut lcg = Lcg(0xdeadbeefcafef00d);
    move |base_order: &[u64]| {
        // Rebuild fresh queue.
        let mut q = LinearScan::new();
        for i in 0..depth {
            q.push_back(make_request(i as u64));
        }
        // Pick activation order.
        let mut order: Vec<u64> = base_order.to_vec();
        if order_shuffle {
            lcg.shuffle(&mut order);
        }
        let mut samples = Vec::with_capacity(depth);
        for &id in &order {
            let t = Instant::now();
            let _ = q.activate(RequestId(id));
            samples.push(t.elapsed().as_nanos());
        }
        samples
    }
}

fn run_side_index(depth: usize, order_shuffle: bool) -> impl FnMut(&[u64]) -> Vec<u128> {
    let mut lcg = Lcg(0xdeadbeefcafef00d);
    move |base_order: &[u64]| {
        let mut q = SideIndex::new();
        for i in 0..depth {
            q.push_back(make_request(i as u64));
        }
        let mut order: Vec<u64> = base_order.to_vec();
        if order_shuffle {
            lcg.shuffle(&mut order);
        }
        let mut samples = Vec::with_capacity(depth);
        for &id in &order {
            let t = Instant::now();
            let _ = q.activate(RequestId(id));
            samples.push(t.elapsed().as_nanos());
        }
        samples
    }
}

#[test]
#[ignore = "microbenchmark; ~5s wall time, run manually with --ignored"]
fn bench_activate_compare() {
    for depth in [10usize, 100, 1000, 10000] {
        println!("\n=== depth = {depth} ===");

        println!(" FIFO order (front-to-back):");
        bench("linear-scan", depth, run_linear_scan(depth, false));
        bench("side-index ", depth, run_side_index(depth, false));

        println!(" Random order:");
        bench("linear-scan", depth, run_linear_scan(depth, true));
        bench("side-index ", depth, run_side_index(depth, true));
    }
}
