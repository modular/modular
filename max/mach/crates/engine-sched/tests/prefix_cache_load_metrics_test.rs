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
//!
//! The registry is process-global, so each test holds `SERIAL` and checks the
//! counts its own requests added.

use std::{
    collections::{HashMap, HashSet},
    sync::{Arc, Mutex, MutexGuard, PoisonError},
};

use engine_core::{
    Config, KVCacheConfig, ModelParams, PageKey, RequestTracker, SampledToken,
    ready_batch::ExecutionResult,
    request::{Request, RequestId},
    test_util::FakeBridge,
};
use engine_kv::{
    TierBackend, TierCompletion, UnifiedKvCache,
    pool::{LeafId, LoadPlan, SaveItem, TierPresence, TierQuery, testing::family_prompt},
};
use engine_sched::Scheduler;
use prometheus::Registry;
use smallvec::smallvec;

mod common;

const PAGE: usize = 16;
const FAMILY: u64 = 11;

static SERIAL: Mutex<()> = Mutex::new(());

/// Holds the other tests off the registry while the caller reads it.
fn registry() -> (MutexGuard<'static, ()>, Registry) {
    let serial = SERIAL.lock().unwrap_or_else(PoisonError::into_inner);
    let registry = engine_telemetry::prometheus::install_meter_provider().unwrap();
    (serial, registry)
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

/// A tier that keeps every page saved to it and settles loads when told to.
#[derive(Default)]
struct TestTier {
    store: Mutex<HashSet<(LeafId, PageKey)>>,
    loads: Mutex<Vec<LoadPlan>>,
    done: Mutex<Vec<TierCompletion>>,
}

impl TestTier {
    /// Settle every load posted so far: all of it lands (`None`), or only its
    /// first `landed` pages do. The rig has one leaf.
    fn settle(&self, landed: Option<u32>) {
        let plans = std::mem::take(&mut *self.loads.lock().unwrap());
        let mut done = self.done.lock().unwrap();
        for plan in plans {
            done.push(TierCompletion::Load {
                replica: 0,
                id: plan.id,
                ok: landed.is_none(),
                landed: landed.iter().map(|&n| (plan.items[0].leaf, n)).collect(),
                remote: Vec::new(),
            });
        }
    }

    fn posted(&self) -> usize {
        self.loads.lock().unwrap().len()
    }
}

impl TierBackend for TestTier {
    fn lookup(&self, _replica: u32, q: &TierQuery) -> TierPresence {
        let store = self.store.lock().unwrap();
        let mut out = TierPresence::default();
        for ask in &q.asks {
            for p in &ask.pages {
                if q.keys
                    .get(*p as usize)
                    .is_some_and(|k| store.contains(&(ask.leaf, *k)))
                {
                    out.set(ask.leaf, *p);
                }
            }
        }
        out
    }

    fn start_load(&self, _replica: u32, plan: &LoadPlan) {
        self.loads.lock().unwrap().push(plan.clone());
    }

    fn start_save(&self, replica: u32, item: &SaveItem) {
        self.store.lock().unwrap().insert((item.leaf, item.key));
        self.done.lock().unwrap().push(TierCompletion::Save {
            replica,
            id: item.id,
            ok: true,
        });
    }

    fn poll(&self) -> Vec<TierCompletion> {
        std::mem::take(&mut *self.done.lock().unwrap())
    }
}

/// A scheduler over the real unified pool with `TestTier` attached; only the
/// forward is faked.
struct Rig {
    sched: Scheduler,
    kv: Arc<UnifiedKvCache>,
    rt: FakeBridge,
    tier: Arc<TestTier>,
    trackers: HashMap<u64, Arc<RequestTracker>>,
}

impl Rig {
    fn new() -> Self {
        let model = ModelParams {
            name: "test/prefix-cache-load-metrics".into(),
            kv_cache_configs: smallvec![KVCacheConfig {
                num_layers: 2,
                num_kv_heads: 2,
                head_dim: 8,
                ..Default::default()
            }],
            page_size: PAGE,
            vocab_size: 128_256,
            ..Default::default()
        };
        let config = Config {
            max_batch_size: 4,
            max_seq_len: 128,
            enable_prefix_caching: true,
            ..Config::default()
        };
        let kv = Arc::new(UnifiedKvCache::for_scheduler_test(&config, &model, 40));
        let mut rt = FakeBridge::new();
        kv.allocate(&mut rt).expect("the fake arena allocates");
        let tier = Arc::new(TestTier::default());
        kv.attach_tier(tier.clone());
        let sched = Scheduler::new(config, &model, kv.clone(), None);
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
            !rig.tier.store.lock().unwrap().is_empty(),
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
        self.sched.enqueue(Request {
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
                if !self.sched.has_work() {
                    let _ = self.sched.construct_batch();
                    let _ = self.sched.construct_batch();
                    return;
                }
                self.tier.settle(None);
            }
        }
        panic!("the scheduler never ran out of work");
    }
}

/// The split rig with the prompt admitted as request 2 and waiting for its
/// tier load, and the counts from before the admission.
fn loading() -> (MutexGuard<'static, ()>, Registry, Rig, Counted) {
    let (serial, registry) = registry();
    let mut rig = Rig::split();
    let before = Counted::read(&registry);
    rig.submit(2, &prompt());
    assert!(!rig.step(), "the request waits for its load");
    assert_eq!(rig.tier.posted(), 1, "one load was posted");
    (serial, registry, rig, before)
}

#[tokio::test]
async fn an_admission_without_a_load_is_counted_when_admitted() {
    let (_serial, registry) = registry();
    let mut rig = Rig::new();
    rig.submit(1, &prompt());
    rig.drain();
    let before = Counted::read(&registry);
    rig.submit(2, &prompt());
    assert!(rig.step(), "a device hit runs at once");
    assert_eq!(rig.tier.posted(), 0, "nothing to load");
    assert_eq!(
        Counted::read(&registry).since(before),
        Counted::admission(48, 0)
    );
}

#[tokio::test]
async fn a_landed_load_is_counted_as_planned_once_it_lands() {
    let (_serial, registry, mut rig, before) = loading();
    assert_eq!(
        Counted::read(&registry).since(before),
        Counted::default(),
        "nothing is counted while the load is in flight"
    );
    rig.tier.settle(None);
    rig.drain();
    assert_eq!(
        Counted::read(&registry).since(before),
        Counted::admission(16, 32)
    );
}

#[tokio::test]
async fn a_failed_load_counts_only_the_prefix_it_kept() {
    let (_serial, registry, mut rig, before) = loading();
    rig.tier.settle(Some(0));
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
    let (_serial, registry, mut rig, before) = loading();
    rig.tier.settle(Some(1));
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
    let (_serial, registry, mut rig, before) = loading();
    rig.sched.preempt_for_test(RequestId(2));
    assert_eq!(
        Counted::read(&registry).since(before),
        Counted::default(),
        "the preempted admission is not counted"
    );
    rig.drain();
    assert_eq!(rig.sched.total_preemptions(), 1);
    let counted = Counted::read(&registry).since(before);
    assert_eq!(counted.g0 + counted.external, 48, "{counted:?}");
    assert_eq!(counted, Counted::admission(counted.g0, counted.external));
}

/// A request counted when its load lands adds nothing at its recompute
/// readmission, and keeps reporting the counted admission's prefix.
#[tokio::test]
async fn a_landed_load_preempted_later_is_not_counted_again() {
    let (_serial, registry, mut rig, before) = loading();
    rig.tier.settle(None);
    assert!(rig.step(), "the landed request runs");
    rig.sched.preempt_for_test(RequestId(2));
    rig.drain();
    assert_eq!(rig.sched.total_preemptions(), 1);
    assert_eq!(
        Counted::read(&registry).since(before),
        Counted::admission(16, 32)
    );
    assert_eq!(rig.reported(2), Some(48));
}

#[tokio::test]
async fn a_request_cancelled_while_loading_is_not_counted() {
    let (_serial, registry, mut rig, before) = loading();
    rig.sched.request_manager().enqueue_cancel(RequestId(2));
    rig.sched.process_cancellations();
    rig.tier.settle(None);
    rig.drain();
    assert!(rig.sched.kv_seated_for_test().is_empty());
    assert_eq!(Counted::read(&registry).since(before), Counted::default());
}
