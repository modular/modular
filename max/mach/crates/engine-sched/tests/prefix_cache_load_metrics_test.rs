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
//! `max.cache.hits`, `max.cache.misses` and `max.cache.hit_rate` for an
//! admission that loads from the external tier, scraped from a real registry:
//! counted once the load settles, with the prefix the request kept. An
//! admission with nothing to load is counted when it is admitted.
//!
//! The admissions under test take the same four-page prompt. In the split rig
//! its first page is resident on the device and the next two only in the tier,
//! so the planned hit is 48 of 64 tokens: 16 `g0`, 32 `external`.

use std::{
    collections::HashMap,
    sync::{Arc, Mutex},
};

use engine_core::{
    RequestTracker, SampledToken,
    pipeline_artifact::test_support::kv_layout,
    ready_batch::ExecutionResult,
    request::{Request, RequestId},
    test_util::FakeBridge,
};
use engine_kv::{
    HandleState, LayoutBounds, LeafStore, LeafTier, PostFailure, StoreHandle, UnifiedKvCache,
    pool::{LeafId, testing::family_prompt},
    test_util::MemStore,
};
use engine_sched::{Scheduler, SchedulerConfig};
use prometheus::Registry;
use smallvec::smallvec;

mod common;

const PAGE: usize = 16;
const FAMILY: u64 = 11;

/// Holds the other tests off the registry while the caller reads it.
fn registry() -> (engine_telemetry::test_scope::TestTelemetry, Registry) {
    let telemetry = engine_telemetry::test_scope::TestTelemetry::install();
    let registry = telemetry.registry().clone();
    (telemetry, registry)
}

/// The prompt under test: four pages of `FAMILY`.
fn prompt() -> Vec<u32> {
    family_prompt(FAMILY, 4 * PAGE, 1, 4 * PAGE)
}

/// The prefix-cache counters, summed over their series.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
struct Counted {
    g0: u64,
    external: u64,
    misses: u64,
    /// `max.cache.hit_rate` observations: one per recorded admission.
    admissions: u64,
    /// Their sum, in percent.
    rate_sum: u64,
}

impl Counted {
    fn read(registry: &Registry) -> Self {
        let hits = common::samples_by_label(registry, "max_cache_hits_total", "tier");
        let misses = common::samples_by_label(registry, "max_cache_misses_total", "tier");
        let (admissions, rate_sum) =
            common::histogram_count_and_sum(registry, "max_cache_hit_rate");
        Self {
            g0: hits.get("g0").copied().unwrap_or(0),
            external: hits.get("external").copied().unwrap_or(0),
            misses: misses.values().sum(),
            admissions,
            rate_sum,
        }
    }

    fn since(self, before: Self) -> Self {
        Self {
            g0: self.g0 - before.g0,
            external: self.external - before.external,
            misses: self.misses - before.misses,
            admissions: self.admissions - before.admissions,
            rate_sum: self.rate_sum - before.rate_sum,
        }
    }

    /// One admission of the 64-token prompt with this split.
    fn admission(g0: u64, external: u64) -> Self {
        let hit = g0 + external;
        Self {
            g0,
            external,
            misses: 64 - hit,
            admissions: 1,
            rate_sum: hit * 100 / 64,
        }
    }
}

/// What the test says a posted load does: land whole (`Some(None)`), or fail
/// with only its first `n` pages landed (`Some(Some(n))`).
type Settle = Arc<Mutex<Option<Option<u32>>>>;

struct SettledHandle(Settle);

impl StoreHandle for SettledHandle {
    fn poll(&mut self) -> HandleState {
        match *self.0.lock().unwrap() {
            None => HandleState::Pending,
            Some(None) => HandleState::Landed,
            Some(Some(_)) => HandleState::Failed,
        }
    }

    fn landed_before_failure(&self) -> usize {
        self.0.lock().unwrap().flatten().map_or(0, |n| n as usize)
    }
}

/// A store that keeps every page saved to it and settles loads when told to.
#[derive(Default)]
struct TestStore {
    pages: MemStore,
    loads: Mutex<Vec<Settle>>,
}

impl TestStore {
    /// Settle every load posted so far: all of it lands (`None`), or only its
    /// first `landed` pages do.
    fn settle(&self, landed: Option<u32>) {
        for load in std::mem::take(&mut *self.loads.lock().unwrap()) {
            *load.lock().unwrap() = Some(landed);
        }
    }

    fn posted(&self) -> usize {
        self.loads.lock().unwrap().len()
    }
}

impl TestStore {
    fn lookup(&self, replica: u32, leaf: LeafId, hashes: &[u64]) -> Option<Vec<bool>> {
        self.pages.lookup(replica, leaf, hashes)
    }

    fn post_load(
        &self,
        _replica: u32,
        _leaf: LeafId,
        _hashes: &[u64],
        _dst: &[u32],
    ) -> Box<dyn StoreHandle> {
        let settle = Settle::default();
        self.loads.lock().unwrap().push(Arc::clone(&settle));
        Box::new(SettledHandle(settle))
    }
}

impl LeafStore for TestStore {
    fn lookup_leaves(
        &self,
        replica: u32,
        asks: &[engine_kv::LeafLookup<'_>],
        _hint: Option<&[u8]>,
    ) -> Vec<Option<Vec<bool>>> {
        asks.iter()
            .map(|ask| self.lookup(replica, ask.leaf, ask.hashes))
            .collect()
    }

    fn post_load_leaves(
        &self,
        replica: u32,
        loads: &[engine_kv::LeafPost<'_>],
        _hint: Option<&[u8]>,
    ) -> Vec<Result<Box<dyn engine_kv::StoreHandle>, engine_kv::PostFailure>> {
        engine_kv::post_leaves_in_turn(loads, |load| {
            Ok(self.post_load(replica, load.leaf, load.hashes, load.dst))
        })
    }

    fn post_save(
        &self,
        replica: u32,
        leaf: LeafId,
        hashes: &[u64],
        src: &[u32],
        placement_keys: &[u64],
    ) -> Result<Box<dyn StoreHandle>, PostFailure> {
        self.pages
            .post_save(replica, leaf, hashes, src, placement_keys)
    }
}

/// A scheduler over the real unified pool with a `TestStore` tier attached; only the
/// forward is faked.
struct Rig {
    sched: Scheduler,
    kv: Arc<UnifiedKvCache>,
    rt: FakeBridge,
    tier: Arc<LeafTier<TestStore>>,
    trackers: HashMap<u64, Arc<RequestTracker>>,
}

impl Rig {
    fn new() -> Self {
        let config = SchedulerConfig {
            max_batch_size: 4,
            max_seq_len: 128,
            enable_prefix_caching: true,
            ..SchedulerConfig::default()
        };
        let kv = Arc::new(UnifiedKvCache::for_scheduler_test(
            &kv_layout(PAGE, &[(2, None)]),
            &LayoutBounds::for_test(config.max_seq_len, config.max_batch_size),
            40,
        ));
        let mut rt = FakeBridge::new();
        kv.allocate(&mut rt).expect("the fake arena allocates");
        let tier = Arc::new(LeafTier::new(TestStore::default(), vec![true]));
        kv.attach_tier(tier.clone());
        let sched = Scheduler::for_test(config, kv.clone(), None, 128_256);
        Self {
            sched,
            kv,
            rt,
            tier,
            trackers: HashMap::new(),
        }
    }

    /// The rig with the prompt's first page resident and its next two pages
    /// only in the tier.
    fn split() -> Self {
        let mut rig = Self::new();
        rig.submit(1, &prompt());
        rig.drain();
        assert!(
            !rig.tier.store().pages.blocks.lock().unwrap().is_empty(),
            "the finished prompt was saved to the tier"
        );
        rig.kv.reset_prefix_cache();
        // Shares only the first page, which it loads back from the tier.
        rig.submit(9, &family_prompt(FAMILY, PAGE, 9, 2 * PAGE));
        rig.drain();
        rig
    }

    fn submit(&mut self, id: u64, prompt: &[u32]) {
        let tracker = Arc::new(RequestTracker::new());
        self.trackers.insert(id, Arc::clone(&tracker));
        self.sched.request_manager().enqueue(Request {
            id: RequestId(id),
            prompt_tokens: prompt.iter().map(|t| i64::from(*t)).collect(),
            max_new_tokens: 2,
            tracker: Some(tracker),
            ..Request::default()
        });
    }

    /// The cached-token figure request `id` reports to its client.
    fn reported(&self, id: u64) -> Option<usize> {
        self.trackers[&id].cached_prompt_tokens()
    }

    /// One tick: construct, apply the steps' page ops, run the fake forward.
    /// False when nothing was built.
    fn step(&mut self) -> bool {
        let Some(batch) = self.sched.construct_batch() else {
            return false;
        };
        for replica in 0..batch.kv_steps.len() {
            let replica = u32::try_from(replica).expect("replica");
            self.kv.apply_pending_ops(&mut self.rt, replica);
        }
        let rows = batch.batch_size();
        self.sched.advance(&ExecutionResult {
            batch,
            sampled_tokens: (0..rows).map(|_| smallvec![SampledToken::new(7)]).collect(),
            ..Default::default()
        });
        true
    }

    /// Run until no work is left, landing every load the scheduler waits on,
    /// then two more ticks so the last saves post and complete.
    fn drain(&mut self) {
        for _ in 0..200 {
            if !self.step() {
                if !self.sched.requests().has_work() {
                    let _ = self.sched.construct_batch();
                    let _ = self.sched.construct_batch();
                    return;
                }
                self.tier.store().settle(None);
            }
        }
        panic!("the scheduler never ran out of work");
    }
}

/// The split rig with the prompt admitted as request 2 and waiting for its
/// tier load, and the counts from before the admission.
fn loading() -> (
    engine_telemetry::test_scope::TestTelemetry,
    Registry,
    Rig,
    Counted,
) {
    let (telemetry, registry) = registry();
    let mut rig = Rig::split();
    let before = Counted::read(&registry);
    rig.submit(2, &prompt());
    assert!(!rig.step(), "the request waits for its load");
    assert_eq!(rig.tier.store().posted(), 1, "one load was posted");
    (telemetry, registry, rig, before)
}

#[tokio::test]
async fn an_admission_without_a_load_is_counted_when_admitted() {
    let (_telemetry, registry) = registry();
    let mut rig = Rig::new();
    rig.submit(1, &prompt());
    rig.drain();
    let before = Counted::read(&registry);
    rig.submit(2, &prompt());
    assert!(rig.step(), "a device hit runs at once");
    assert_eq!(rig.tier.store().posted(), 0, "nothing to load");
    assert_eq!(
        Counted::read(&registry).since(before),
        Counted::admission(48, 0)
    );
}

#[tokio::test]
async fn a_landed_load_is_counted_as_planned_once_it_lands() {
    let (_telemetry, registry, mut rig, before) = loading();
    assert_eq!(
        Counted::read(&registry).since(before),
        Counted::default(),
        "nothing is counted while the load is in flight"
    );
    rig.tier.store().settle(None);
    rig.drain();
    assert_eq!(
        Counted::read(&registry).since(before),
        Counted::admission(16, 32)
    );
}

#[tokio::test]
async fn a_failed_load_counts_only_the_prefix_it_kept() {
    let (_telemetry, registry, mut rig, before) = loading();
    rig.tier.store().settle(Some(0));
    rig.drain();
    assert_eq!(
        Counted::read(&registry).since(before),
        Counted::admission(16, 0),
        "the rollback kept the device page only"
    );
    assert_eq!(rig.reported(2), Some(16));
}

#[tokio::test]
async fn a_short_load_counts_the_tier_pages_that_landed() {
    let (_telemetry, registry, mut rig, before) = loading();
    rig.tier.store().settle(Some(1));
    rig.drain();
    assert_eq!(
        Counted::read(&registry).since(before),
        Counted::admission(16, 16),
        "one of the two tier pages landed"
    );
    assert_eq!(rig.reported(2), Some(32));
}

/// A request preempted while loading is counted once, at the admission that
/// runs it. That admission reloads the two tier pages or finds them published
/// by the cordoned load, so only the total hit is fixed.
#[tokio::test]
async fn a_request_preempted_while_loading_is_counted_at_its_readmission() {
    let (_telemetry, registry, mut rig, before) = loading();
    rig.sched.preempt_for_test(RequestId(2));
    assert_eq!(
        Counted::read(&registry).since(before),
        Counted::default(),
        "the preempted admission is not counted"
    );
    rig.drain();
    assert_eq!(rig.sched.requests().total_preemptions(), 1);
    let counted = Counted::read(&registry).since(before);
    assert_eq!(counted.g0 + counted.external, 48, "{counted:?}");
    assert_eq!(counted, Counted::admission(counted.g0, counted.external));
}

/// A request counted when its load lands adds nothing at its recompute
/// readmission, and keeps reporting the counted admission's prefix.
#[tokio::test]
async fn a_landed_load_preempted_later_is_not_counted_again() {
    let (_telemetry, registry, mut rig, before) = loading();
    rig.tier.store().settle(None);
    assert!(rig.step(), "the landed request runs");
    rig.sched.preempt_for_test(RequestId(2));
    rig.drain();
    assert_eq!(rig.sched.requests().total_preemptions(), 1);
    assert_eq!(
        Counted::read(&registry).since(before),
        Counted::admission(16, 32)
    );
    assert_eq!(rig.reported(2), Some(48));
}

#[tokio::test]
async fn a_request_cancelled_while_loading_is_not_counted() {
    let (_telemetry, registry, mut rig, before) = loading();
    rig.sched.request_manager().enqueue_cancel(RequestId(2));
    assert!(!rig.step(), "the cancel leaves nothing to run");
    rig.tier.store().settle(None);
    rig.drain();
    assert_eq!(Counted::read(&registry).since(before), Counted::default());
}
