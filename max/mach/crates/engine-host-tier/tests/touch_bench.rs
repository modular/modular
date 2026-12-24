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
//! Microbenchmark: what a released request's host-tier touch costs the engine
//! thread, and how long an engine-thread call waits for the plane while the
//! touch worker applies a backlog of touches.
//!
//! The plane stands in for the connector: a leaf touch spins for what the
//! connector's refreshes cost, `NS_PER_BLOCK` a block, the top of the range
//! `kv-tier-connector`'s `touch_cost` benchmark measures on a populated tier.
//! The touch has the shape of DS 4.1's: a one-block sliding window beside five
//! full-attention leaves, 1,000 blocks a request.
//!
//! Run with: `cargo test --release -p engine-host-tier --test touch_bench
//!           -- --ignored --nocapture`
#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]

use std::{
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
    time::{Duration, Instant},
};

use engine_host_tier::{BlockHash, HostTierStore, PlaneTransfer, TierPlane};
use engine_kv::{LeafLookup, LeafStore, pool::LeafId};

const NS_PER_BLOCK: u64 = 320;
const BLOCKS: u64 = 1000;
const FULL_LEAVES: usize = 5;
const TOUCHES: u64 = 128;
/// How often the engine thread asks for the plane while the worker drains.
const ASK_EVERY: Duration = Duration::from_micros(200);

fn spin(how_long: Duration) {
    let start = Instant::now();
    while start.elapsed() < how_long {
        std::hint::spin_loop();
    }
}

/// A plane whose leaf touches cost what the connector's do and whose other calls
/// cost nothing.
struct SpinPlane {
    refreshed: Arc<AtomicUsize>,
}

impl TierPlane for SpinPlane {
    fn lookup(&mut self, _leaf: usize, hashes: &[BlockHash]) -> Vec<bool> {
        vec![false; hashes.len()]
    }

    fn load(
        &mut self,
        _replica: usize,
        _leaf: usize,
        _hashes: &[BlockHash],
        _dst: &[usize],
    ) -> Result<PlaneTransfer, String> {
        Err("the benchmark plane moves no bytes".to_owned())
    }

    fn offload(
        &mut self,
        _replica: usize,
        _leaf: usize,
        _hashes: &[BlockHash],
        _src: &[usize],
    ) -> Result<PlaneTransfer, String> {
        Err("the benchmark plane moves no bytes".to_owned())
    }

    fn touch_plan(&self, hashes: &[BlockHash]) -> Vec<(usize, Vec<BlockHash>)> {
        let window = (0, hashes[hashes.len().saturating_sub(1)..].to_vec());
        let full = (1..=FULL_LEAVES).map(|leaf| (leaf, hashes.iter().rev().copied().collect()));
        std::iter::once(window).chain(full).collect()
    }

    fn touch_leaf(&mut self, _leaf: usize, ordered: &[BlockHash]) {
        spin(Duration::from_nanos(NS_PER_BLOCK * ordered.len() as u64));
        self.refreshed.fetch_add(ordered.len(), Ordering::Relaxed);
    }

    fn reset_prefix_cache(&mut self) {}

    fn shutdown(&mut self) {}
}

fn percentile(sorted: &[Duration], p: f64) -> Duration {
    sorted[((sorted.len() - 1) as f64 * p).round() as usize]
}

fn us(d: Duration) -> f64 {
    d.as_secs_f64() * 1e6
}

#[test]
#[ignore = "a benchmark: run it in release with --nocapture"]
fn touch_cost_on_the_engine_thread() {
    let requests: Vec<Vec<u64>> = (0..TOUCHES)
        .map(|r| (0..BLOCKS).map(|b| r << 32 | b).collect())
        .collect();
    let blocks_per_touch = 1 + FULL_LEAVES * BLOCKS as usize;

    // The engine-thread cost if every leaf were applied in place.
    let mut inline = SpinPlane {
        refreshed: Arc::new(AtomicUsize::new(0)),
    };
    let start = Instant::now();
    for keys in requests.iter().take(8) {
        let hashes: Vec<BlockHash> = keys
            .iter()
            .map(|k| BlockHash::try_from(k.to_le_bytes().as_slice()).expect("8 bytes"))
            .collect();
        for (leaf, ordered) in inline.touch_plan(&hashes) {
            inline.touch_leaf(leaf, &ordered);
        }
    }
    let inline_per_touch = start.elapsed() / 8;

    let refreshed = Arc::new(AtomicUsize::new(0));
    let store = HostTierStore::new(
        SpinPlane {
            refreshed: Arc::clone(&refreshed),
        },
        vec![true; 1 + FULL_LEAVES],
        1,
    );
    let mut queued = Vec::with_capacity(requests.len());
    let drain = Instant::now();
    for keys in &requests {
        let start = Instant::now();
        LeafStore::touch(&store, 0, LeafId(0), keys, &[]);
        queued.push(start.elapsed());
    }
    let total = blocks_per_touch * requests.len();
    let mut waits = Vec::new();
    while refreshed.load(Ordering::Relaxed) < total {
        let start = Instant::now();
        let ask = LeafLookup {
            leaf: LeafId(0),
            hashes: &[1],
            page_indices: &[],
        };
        assert!(store.lookup_leaves(0, &[ask], None)[0].is_some());
        waits.push(start.elapsed());
        spin(ASK_EVERY);
    }
    let drained = drain.elapsed();
    queued.sort();
    waits.sort();

    println!(
        "inline touch (before): {:.0} us on the engine thread per released request \
         ({blocks_per_touch} blocks at {NS_PER_BLOCK} ns)",
        us(inline_per_touch)
    );
    println!(
        "queued touch (after): {:.1} us p50, {:.1} us max on the engine thread over \
         {TOUCHES} released requests",
        us(percentile(&queued, 0.5)),
        us(*queued.last().expect("a touch")),
    );
    println!(
        "plane wait while the worker drained {TOUCHES} touches in {:.0} ms: \
         {:.1} us p50, {:.1} us p99, {:.1} us max over {} engine-thread lookups",
        drained.as_secs_f64() * 1e3,
        us(percentile(&waits, 0.5)),
        us(percentile(&waits, 0.99)),
        us(*waits.last().expect("a lookup")),
        waits.len(),
    );
}
