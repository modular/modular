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
//! One graph capture policy for speculative decode (DISTINF-814).
//!
//! An adapter declares what it can capture: its ordered boot candidates, its
//! sampling buckets, and how a retained unit's key covers a step's need.
//! [`SpecCaptureManager`] plans the boot captures and owns the retained
//! units through a `CaptureStore` (in its `manager` module), which holds
//! the covering lookup, recency, key minting and eviction; the manager adds
//! the count cap and the free-memory floor as [`LegacyPolicy`].
//!
//! The decisions around the units live in one [`CapturePolicy`] (in its
//! `policy` module) that the manager owns. Every registry decode surface
//! holds that one manager type: plain decode (`GraphCaptureManager`) and each
//! registry spec adapter. The spec adapters share failure memory (what an
//! attempt recorded), the in-flight steps and the one trim and release path
//! through it; their admission caps and floors stay adapter-side. Only plain
//! decode admits through [`CapturePolicy::admit`].
//!
//! Two traits stay because they describe two different axes of a surface:
//! [`SpecCaptureAdapter`] is its key space (the exact key, ordered boot
//! candidates and sampling buckets), and `CaptureTarget` is a forward that a
//! capture drives over one input set (stage, capture, replay). A surface
//! with no candidate plan (plain decode) implements only the forward.
//!
//! Every migrated adapter runs under [`LegacyPolicy`], which reproduces its
//! behavior before the manager: its own candidate order and the warmup's
//! run of failures ([`StopRule`]), or with several verify widths the skip of
//! a refused size ([`FailureSkip`]). M3 `DSpark` keeps a count cap
//! with least-recently-used eviction down to a free-memory floor. Qwen MTP,
//! Gemma MTP and the block adapter capture only at boot
//! and never evict, and still take their boot targets from the
//! engine ladder, except the block adapter at DP > 1. GLM-5.3-Flash MTP
//! pins its boot captures and keeps 16 lazy ones on top, evicted least
//! recently used first and down to the free-memory floor, checked before
//! every eviction.
//!
//! The adapter still records, replays, releases and pads itself: a migrated
//! adapter's overlap launch stages into a retained unit's own map and
//! captures after the feed, which one `capture` call cannot express.
//!
//! Only what the migrated adapters use is here. The plan orders, cache-length
//! bands and padding modes in the DISTINF-814 design arrive with the first
//! adapter that needs them.

mod manager;
mod policy;

use std::{
    fmt::Debug,
    hash::Hash,
    ops::Deref,
    sync::{Arc, Mutex},
};

use engine_core::{DeviceEventToken, RuntimeBridge};
// The store is the crate's own retention bookkeeping; no surface outside
// engine-rt names it.
#[cfg(test)]
pub(crate) use manager::CaptureStore;
pub use manager::{
    CaptureOutcome, FailureRule, FailureSkip, FloorCheck, LegacyPolicy, SizeClass,
    SpecCaptureManager, StopRule, Unit,
};
pub use policy::{
    Admission, Attempt, CapturePolicy, Decline, Eviction, InFlight, OnDemand, StoreAdmission,
};

/// Abandoned launches remain protected until the adapter can wait on the device.
#[derive(Clone, Default)]
pub(crate) struct DroppedOverlap(Arc<Mutex<DroppedOverlapState>>);

#[derive(Default)]
struct DroppedOverlapState {
    pending: Vec<(u64, DeviceEventToken)>,
    count: u64,
}

impl DroppedOverlap {
    pub(crate) fn track(&self, seq: u64, event: DeviceEventToken) -> OverlapEvent {
        OverlapEvent {
            seq,
            event: Some(event),
            dropped: self.clone(),
            retired: false,
        }
    }

    pub(crate) fn drain<R>(&self, rt: &mut dyn RuntimeBridge, in_flight: &mut InFlight<R>) {
        let mut state = self.0.lock().expect("dropped overlap lock");
        for (seq, event) in state.pending.drain(..) {
            rt.event_synchronize(&event);
            in_flight.retired(seq);
        }
    }
}

/// Keeps the completion event when an overlap result is abandoned.
pub(crate) struct OverlapEvent {
    seq: u64,
    event: Option<DeviceEventToken>,
    dropped: DroppedOverlap,
    retired: bool,
}

impl OverlapEvent {
    pub(crate) fn retire(&mut self) {
        self.retired = true;
    }
}

impl Deref for OverlapEvent {
    type Target = DeviceEventToken;

    fn deref(&self) -> &Self::Target {
        self.event.as_ref().expect("live overlap event")
    }
}

impl Drop for OverlapEvent {
    fn drop(&mut self) {
        if !self.retired {
            let mut state = self.dropped.0.lock().expect("dropped overlap lock");
            state.count = state.count.saturating_add(1);
            if state.count == 1 {
                tracing::warn!(
                    dropped_steps = state.count,
                    "overlap launch dropped without retirement; deferring capture retirement until completion"
                );
            }
            state
                .pending
                .push((self.seq, self.event.take().expect("live overlap event")));
        }
    }
}

/// One boot candidate: a graph keyed by `exact` that serves up to `rows`
/// rows (the whole batch, across replicas) at cache lengths from
/// `run_start` to `bound`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Candidate<E> {
    pub exact: E,
    pub rows: usize,
    pub bound: usize,
    /// Below it a step keys another graph; 0 for a key that covers every
    /// shorter length.
    pub run_start: usize,
    /// Cache length to claim for the synthetic warmup batch.
    pub claim: usize,
}

/// How an adapter grows a batch to a captured shape.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PadSupport {
    /// Each replica's rows pad up to a rung and replicas pad to equal rows.
    Rows,
    /// Only the exact batch replays.
    Exact,
}

/// An adapter's capture key space.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CaptureShape {
    pub replicas: usize,
    pub pad: PadSupport,
    /// Input sets captured per shape: one per launch parity an overlapped
    /// step alternates between, plus any synchronous one.
    pub parities: usize,
}

/// What the warmup can capture at: the engine's limits for this boot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CaptureCtx {
    /// The most rows one step can hold, across replicas.
    pub max_batch: usize,
    pub sm_count: usize,
    /// Drafts verified per step.
    pub k: usize,
    pub max_cache_len: usize,
}

/// The planning half of an adapter: what it can capture and in which order
/// it would capture it.
pub trait SpecCaptureAdapter {
    /// The candidate's exact key part: split-K count, parity, ...
    type Exact: Copy + Eq + Hash + Debug;

    /// Ordered boot candidates.
    fn candidates(&self, ctx: &CaptureCtx) -> Vec<Candidate<Self::Exact>>;

    /// The sampling buckets boot captures bake, in warmup order. Empty
    /// means the adapter bakes none: its `boot_capture_sampling` must then
    /// answer `None`, as an empty bucket list runs no warmup pass at all.
    fn sampling_buckets(&self) -> Vec<(i64, f32)> {
        Vec::new()
    }
}

/// A retained unit's key. A unit replays a step whose need it covers;
/// among covering units the cheapest replays, the earliest of a tie. A key
/// need not be `Copy`.
pub trait UnitKey: Eq + Debug {
    fn covers(&self, need: &Self) -> bool {
        self == need
    }

    fn replay_cost(&self) -> u128 {
        0
    }
}

/// Crosses row counts with length-independent exact keys, rows outermost.
/// Each key covers through `bound` and captures with an empty cache.
#[must_use]
pub fn cross_product<E>(
    rows: &[usize],
    bound: usize,
    exact: impl Fn(usize) -> Vec<E>,
) -> Vec<Candidate<E>> {
    rows.iter()
        .flat_map(|&rows| {
            exact(rows).into_iter().map(move |exact| Candidate {
                exact,
                rows,
                bound,
                run_start: 0,
                claim: 0,
            })
        })
        .collect()
}

/// The smallest rung that holds `rows`; `None` above the top rung.
#[must_use]
pub fn pad_to_rung(rows: usize, rungs: &[usize]) -> Option<usize> {
    rungs.iter().copied().find(|&rung| rung >= rows)
}

#[cfg(test)]
/// A plan as the warmup's `(batch rows, claimed cache length)` targets.
#[must_use]
pub fn boot_targets<E>(plan: &[Candidate<E>]) -> Vec<(usize, usize)> {
    plan.iter().map(|c| (c.rows, c.claim)).collect()
}

/// Retains each candidate's rows, coverage and claim after erasing its key.
#[must_use]
pub fn boot_runs<E>(plan: Vec<Candidate<E>>) -> Vec<Candidate<()>> {
    plan.into_iter()
        .map(|c| Candidate {
            exact: (),
            rows: c.rows,
            bound: c.bound,
            run_start: c.run_start,
            claim: c.claim,
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn c(exact: u8, rows: usize, bound: usize) -> Candidate<u8> {
        Candidate {
            exact,
            rows,
            bound,
            run_start: 0,
            claim: 0,
        }
    }

    #[test]
    fn pads_to_the_next_rung_and_refuses_above_the_top() {
        let rungs = [1, 2, 4, 8, 12];
        assert_eq!(pad_to_rung(0, &rungs), Some(1));
        assert_eq!(pad_to_rung(3, &rungs), Some(4));
        assert_eq!(pad_to_rung(8, &rungs), Some(8));
        assert_eq!(pad_to_rung(9, &rungs), Some(12));
        assert_eq!(pad_to_rung(13, &rungs), None);
        assert_eq!(pad_to_rung(1, &[]), None);
    }

    #[test]
    fn cross_product_nests_rows_then_exact_keys() {
        let plan = cross_product(&[2, 4], 64, |_| vec![0_u8, 1]);
        assert_eq!(plan, [c(0, 2, 64), c(1, 2, 64), c(0, 4, 64), c(1, 4, 64)]);
        assert_eq!(boot_targets(&plan), [(2, 0), (2, 0), (4, 0), (4, 0)]);
        let runs: Vec<_> = boot_runs(plan)
            .into_iter()
            .map(|c| (c.run_start, c.bound, c.claim))
            .collect();
        assert_eq!(runs, [(0, 64, 0); 4]);
    }
}
