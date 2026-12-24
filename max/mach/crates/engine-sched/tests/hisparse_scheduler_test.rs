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
//! Hybrid `HiSparse` in the scheduler: a step leases hot regions before it grows,
//! an extend-OOM reclaims cold sparse pages before it preempts a row, pages a
//! launched forward still reads defer the step instead and free at the next
//! step's retire, a sparse request mirrors its decode pages without prefix
//! caching, and `MACH_HISPARSE_FORCE_RELEASE` gives every releasable page up on
//! every step. A model without a sparse leaf keeps today's preemption path.
//!
//! The tests carry no copy engine, so they stage the mirror through the pool's
//! own `commit` and report the copies landed, as the KV manager does when its
//! copies complete.

#![allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]

use std::{
    collections::{BTreeMap, HashMap},
    sync::{Arc, Mutex, MutexGuard, PoisonError},
};

use engine_core::{
    AsyncTokenStream, SampledToken,
    ready_batch::{ExecutionResult, ReadyBatch},
    request::{Request, RequestId},
};
use engine_kv::{
    UnifiedKvCache,
    pool::{
        ReqId,
        spec::LeafClass,
        testing::{TestSpec, family_prompt},
    },
};
use engine_sched::{DefaultSchedulingConfig, DefaultSchedulingPolicy, Scheduler, SchedulerConfig};
use prometheus::Registry;
use smallvec::{SmallVec, smallvec};

const PAGE: usize = 16;

/// Held by every test: one sets `MACH_HISPARSE_FORCE_RELEASE`, which every
/// scheduler reads at construction.
static ENV: Mutex<()> = Mutex::new(());

type Guards = (
    MutexGuard<'static, ()>,
    engine_telemetry::test_scope::TestTelemetry,
);

fn registry() -> (Guards, Registry) {
    let env = ENV.lock().unwrap_or_else(PoisonError::into_inner);
    let telemetry = engine_telemetry::test_scope::TestTelemetry::install();
    let registry = telemetry.registry().clone();
    ((env, telemetry), registry)
}

/// Every sample of `name`, keyed by its labels as exposed.
fn series(registry: &Registry, name: &str) -> BTreeMap<String, u64> {
    let mut buf = String::new();
    prometheus::TextEncoder::new()
        .encode_utf8(&registry.gather(), &mut buf)
        .unwrap();
    let mut out = BTreeMap::new();
    for line in buf.lines().filter(|l| !l.starts_with('#')) {
        let (key, value) = line.rsplit_once(' ').unwrap();
        if key.split('{').next() == Some(name) {
            *out.entry(key.to_owned()).or_insert(0) += value.parse::<f64>().unwrap() as u64;
        }
    }
    out
}

/// The sum of `name`'s samples whose labels contain `label`.
fn sum(registry: &Registry, name: &str, label: &str) -> u64 {
    series(registry, name)
        .into_iter()
        .filter(|(k, _)| k.contains(label))
        .map(|(_, v)| v)
        .sum()
}

struct Rig {
    sched: Scheduler,
    kv: Arc<UnifiedKvCache>,
    prompts: HashMap<u64, Vec<u32>>,
    streams: HashMap<u64, Arc<AsyncTokenStream>>,
}

/// A scheduler over a one-replica pool of `pool_pages` pages of 16 tokens
/// each, with the pool's one full leaf marked `sparse_offload` when `sparse`
/// is set and a `hot_pages` host mirror installed on it.
fn build(
    sparse: bool,
    pool_pages: u64,
    max_seq_len: usize,
    hot_pages: u32,
    mirror_pages: u32,
    prefix_caching: bool,
) -> Rig {
    let ts = TestSpec::new()
        .full("kv", 1)
        .page_size(PAGE as u32)
        .max_seq_len(max_seq_len as u32)
        .max_batch(4)
        .prefix_caching(prefix_caching);
    let mut spec = ts.spec();
    let LeafClass::Full { sparse_offload, .. } = &mut spec.leaves[0].class else {
        panic!("leaf 0 is a full leaf");
    };
    *sparse_offload = sparse;
    let kv = Arc::new(UnifiedKvCache::for_test(spec, ts.pool_bytes(pool_pages)));
    if sparse {
        // Three held sparse pages is the shortest request that may lease, so
        // a six-page request clears it.
        kv.with_engine(0, |e| e.configure_sparse(0..mirror_pages, hot_pages, 3));
    }
    let config = SchedulerConfig {
        max_batch_size: 4,
        max_seq_len,
        enable_prefix_caching: prefix_caching,
        ..SchedulerConfig::default()
    };
    let policy = DefaultSchedulingPolicy::new(DefaultSchedulingConfig {
        prefill_token_budget: 2048,
        ..DefaultSchedulingConfig::default()
    });
    Rig {
        sched: Scheduler::for_test(config, kv.clone(), Some(policy), 1000),
        kv,
        prompts: HashMap::new(),
        streams: HashMap::new(),
    }
}

impl Rig {
    fn submit(&mut self, id: u64, pages: usize, max_new: usize) {
        self.submit_prompt(id, pages * PAGE, max_new);
    }

    /// Submit `id` with an exact prompt length, for geometry a whole number
    /// of pages cannot express.
    fn submit_prompt(&mut self, id: u64, tokens: usize, max_new: usize) {
        let tokens = family_prompt(id, 0, id, tokens);
        let stream = Arc::new(AsyncTokenStream::new(RequestId(id)));
        self.streams.insert(id, Arc::clone(&stream));
        self.prompts.insert(id, tokens.clone());
        self.sched.request_manager().enqueue(Request {
            id: RequestId(id),
            prompt_tokens: tokens.into_iter().map(i64::from).collect(),
            max_new_tokens: max_new,
            stream: Some(stream),
            ..Request::default()
        });
    }

    fn run(batch: ReadyBatch) -> ExecutionResult {
        let mut result = ExecutionResult {
            batch,
            sampled_tokens: SmallVec::new(),
            ..Default::default()
        };
        for _ in 0..result.batch.sequences.len() {
            result.sampled_tokens.push(smallvec![SampledToken::new(9)]);
        }
        result
    }

    /// Construct and retire one step.
    fn step(&mut self) -> Option<ReadyBatch> {
        let batch = self.sched.construct_batch()?;
        self.sched.advance(&Self::run(batch.clone()));
        Some(batch)
    }

    /// Complete the host mirror of every page `id` has computed. Nothing here
    /// copies to a device, so the tests stage the copies and report them landed,
    /// as the KV manager does when its copies complete.
    fn mirror(&self, id: u64) {
        let Some(prompt) = self.prompts.get(&id) else {
            return;
        };
        let prompt = prompt.clone();
        self.kv.with_engine(0, |e| {
            let Some(computed) = e.request(ReqId(id)).map(|r| r.computed) else {
                return;
            };
            let mut tokens = prompt;
            tokens.resize(computed as usize, 9);
            e.commit(ReqId(id), &tokens, computed);
            for job in e.take_mirror_jobs() {
                e.mirror_done(job.req, job.page, true);
            }
        });
    }

    /// Little pages the pool's one leaf holds.
    fn active_pages(&self) -> u64 {
        self.kv.stats().leaves[0].active
    }

    fn hot_regions(&self) -> u64 {
        self.kv.sparse_stats(0).hot_regions
    }

    fn all_done(&self) {
        for (id, stream) in &self.streams {
            assert!(
                stream.error().is_none(),
                "request {id}: {:?}",
                stream.error()
            );
            assert!(stream.is_done(), "request {id} still runs");
        }
    }
}

/// A decoding request that holds a hot region gives up its cold pages when its
/// growth runs out, and retries instead of taking a preemption victim.
#[tokio::test]
async fn an_extend_oom_releases_sparse_pages_instead_of_preempting() {
    let (_telemetry, registry) = registry();
    // Six pages of prompt fill six of the pool's eight; the two-page hot
    // region takes the rest, so the next grown page needs a reclaim.
    let mut rig = build(true, 8, 128, 1, 16, true);
    rig.submit(1, 6, 32);
    rig.step().expect("prefill");
    rig.mirror(1);
    assert_eq!(
        rig.kv.sparse_stats(0).mirrored_pages,
        6,
        "every prompt page has a host copy"
    );

    let gauge = |name: &str| series(&registry, name).into_values().sum::<u64>();
    let preemptions = rig.sched.requests().total_preemptions();
    let released = gauge("max_kv_hisparse_released_pages_total");
    let calls = gauge("max_kv_hisparse_reclaim_calls_total");
    let batch = rig.step().expect("the decode step grew after the reclaim");
    assert_eq!(
        batch.sequences.iter().map(|s| s.id).collect::<Vec<_>>(),
        vec![RequestId(1)],
        "the row survived; nothing was preempted for it"
    );
    assert_eq!(
        rig.sched.requests().total_preemptions(),
        preemptions,
        "no preemption was needed"
    );
    assert_eq!(
        rig.hot_regions(),
        1,
        "the request still holds its hot region"
    );

    // The gauges and the counter deltas are sampled at the construct's start,
    // so the step after the reclaim reports both.
    rig.step().expect("another decode step");
    assert_eq!(
        gauge("max_kv_hisparse_reclaim_calls_total"),
        calls + 1,
        "one reclaim answered the one out-of-pages grow"
    );
    assert_eq!(
        gauge("max_kv_hisparse_released_pages_total"),
        released + 4,
        "the four mirrored pages below the request's last two came back"
    );
    assert_eq!(gauge("max_kv_hisparse_mirrored_pages"), 6);
    assert_eq!(gauge("max_kv_hisparse_host_pages_in_use"), 6);
    assert_eq!(gauge("max_kv_hisparse_hot_regions"), 1);

    for _ in 0..60 {
        if rig.step().is_none() && !rig.sched.requests().has_work() {
            break;
        }
    }
    rig.all_done();
}

/// Under overlap the pages a launched forward still reads free only at its
/// retirement: the row is held one step, and grows on the next.
#[tokio::test]
async fn pages_a_launched_forward_reads_hold_one_step() {
    let (_telemetry, registry) = registry();
    // The hot region is its state page alone, so the two free pages after the
    // prompt go to the lease and the first page crossing still fits: the pool
    // runs dry at the second one, with a step already launched.
    let mut rig = build(true, 8, 128, 0, 16, true);
    rig.submit(1, 6, 32);
    rig.step().expect("prefill");
    rig.mirror(1);
    rig.sched.set_overlap_active(true);

    let holds = || sum(&registry, "max_cache_kv_holds_total", "sparse_retire");
    let carries_row = |batch: &Option<ReadyBatch>| {
        batch.as_ref().is_some_and(|b| {
            b.sequences
                .iter()
                .any(|s| s.id == RequestId(1) && !s.is_prefilling)
        })
    };
    let preemptions = rig.sched.requests().total_preemptions();
    let before = holds();
    let mut prev: Option<ReadyBatch> = None;
    let mut saw_hold = false;
    let mut held_step_carried_row = false;
    let mut grew_after_hold = false;
    for _ in 0..400 {
        let launched = rig.sched.construct_batch();
        // The step built last iteration retires after this construct, as the
        // overlap loop retires its predecessor.
        if let Some(previous) = prev.take() {
            rig.sched.advance(&Rig::run(previous));
            rig.sched.flush_overlap_deferred_releases();
        }
        if !saw_hold && holds() > before {
            saw_hold = true;
            held_step_carried_row = carries_row(&launched);
        } else if saw_hold && !grew_after_hold && carries_row(&launched) {
            grew_after_hold = true;
        }
        prev = launched;
        if prev.is_none() && !rig.sched.requests().has_work() {
            break;
        }
    }
    assert!(holds() > before, "a deferred release held the row");
    assert!(
        !held_step_carried_row,
        "the held step dropped the deferred row"
    );
    assert!(grew_after_hold, "the row grew once its pages came back");
    assert_eq!(
        rig.sched.requests().total_preemptions(),
        preemptions,
        "nothing was preempted"
    );
    rig.all_done();
}

/// `max.kv.hisparse_released_pages` follows a page off the device whichever
/// path releases it: a reclaim that gives its pages up while a launched
/// forward still reads them counts them, even though the pool only sees them
/// back at that retirement.
#[tokio::test]
async fn pages_a_reclaim_defers_to_a_retirement_are_counted() {
    let (_telemetry, registry) = registry();
    // The hold test's scenario: the hot region is its state page alone, so the
    // pool runs dry with a step already launched and the reclaim that answers
    // can only defer every page it gives up.
    let mut rig = build(true, 8, 128, 0, 16, true);
    rig.submit(1, 6, 32);
    rig.step().expect("prefill");
    rig.mirror(1);
    rig.sched.set_overlap_active(true);

    let released = || sum(&registry, "max_kv_hisparse_released_pages_total", "");
    let holds = || sum(&registry, "max_cache_kv_holds_total", "sparse_retire");
    let base = (holds(), released());
    let mut prev: Option<ReadyBatch> = None;
    for _ in 0..400 {
        let launched = rig.sched.construct_batch();
        // The step built last iteration retires after this construct, as the
        // overlap loop retires its predecessor.
        if let Some(previous) = prev.take() {
            rig.sched.advance(&Rig::run(previous));
            rig.sched.flush_overlap_deferred_releases();
        }
        prev = launched;
        if prev.is_none() && !rig.sched.requests().has_work() {
            break;
        }
    }
    assert!(holds() > base.0, "a deferred release held the row");
    // The request mirrors its six prompt pages and holds a seventh from the
    // grow that fits, so the reclaim gives up the five mirrored pages above
    // its last two, and all five free at the retirement, not in it.
    assert_eq!(
        released(),
        base.1 + 5,
        "the five deferred pages are released pages too"
    );
}

/// The pages a reclaim defers to a retirement come back at the next step's
/// retire, not a page of decode later: the row the OOM held grows on the step
/// right after, and no victim pays for pages that were already coming.
#[tokio::test]
async fn deferred_reclaim_pages_free_at_the_next_retire() {
    let (_telemetry, registry) = registry();
    // Request 1 holds six mirrored prompt pages, a hot region and its first
    // decode page; request 2's 24-token prompt holds two more. The pool is
    // full, so 2's crossing onto its third page can only be paid by 1's cold
    // prefix — deferred, with a forward in flight — while 1's depth sits
    // mid-page, short of the commit reach its last commit cached.
    let mut rig = build(true, 10, 128, 0, 16, true);
    rig.submit(1, 6, 32);
    rig.submit_prompt(2, 24, 32);
    rig.step().expect("prefill");
    rig.mirror(1);
    rig.sched.set_overlap_active(true);

    let holds = || sum(&registry, "max_cache_kv_holds_total", "sparse_retire");
    let carries = |batch: &Option<ReadyBatch>, id: u64| {
        batch.as_ref().is_some_and(|b| {
            b.sequences
                .iter()
                .any(|s| s.id == RequestId(id) && !s.is_prefilling)
        })
    };
    let preemptions = rig.sched.requests().total_preemptions();
    let before = holds();
    let mut prev: Option<ReadyBatch> = None;
    let mut freed_at_retire: Option<(u64, u64)> = None;
    let mut grew_after_hold = false;
    for _ in 0..400 {
        let launched = rig.sched.construct_batch();
        let just_held = holds() > before && freed_at_retire.is_none();
        let held_before_retire = rig.active_pages();
        // The step built last iteration retires after this construct, as the
        // overlap loop retires its predecessor.
        if let Some(previous) = prev.take() {
            rig.sched.advance(&Rig::run(previous));
            rig.sched.flush_overlap_deferred_releases();
        }
        // The adapter completes the copies the commits staged.
        rig.kv.with_engine(0, |e| {
            for job in e.take_mirror_jobs() {
                e.mirror_done(job.req, job.page, true);
            }
        });
        if just_held {
            freed_at_retire = Some((held_before_retire, rig.active_pages()));
        } else if freed_at_retire.is_some() && !grew_after_hold {
            grew_after_hold = carries(&launched, 2);
        }
        prev = launched;
        if prev.is_none() && !rig.sched.requests().has_work() {
            break;
        }
    }
    let (before_retire, after_retire) = freed_at_retire.expect("a deferred release held the row");
    assert_eq!(
        after_retire,
        before_retire - 5,
        "the five deferred pages freed at the retire the hold waited on"
    );
    assert!(grew_after_hold, "request 2 grew on the step after the hold");
    assert_eq!(
        rig.sched.requests().total_preemptions(),
        preemptions,
        "nothing was preempted for pages that were coming back"
    );
    rig.all_done();
}

/// With prefix caching off a sparse request still mirrors: its commit reach
/// is the page boundary past its mirror cursor, not `u32::MAX`, so every
/// completed decode page stages a copy instead of waiting forever.
#[tokio::test]
async fn a_sparse_request_mirrors_decode_pages_without_prefix_caching() {
    let (_telemetry, _registry) = registry();
    // Room for the whole maximum-length request: nothing here needs pages
    // back, so only the commit path can stage a copy.
    let mut rig = build(true, 12, 128, 0, 16, false);
    rig.submit(1, 6, 32);
    rig.step().expect("prefill");
    rig.mirror(1);
    assert_eq!(
        rig.kv.sparse_stats(0).mirrored_pages,
        6,
        "every prompt page has a host copy"
    );

    // The scheduler's own commits stage the decode pages; the adapter only
    // completes the copies they queue. The request's tables go with it at
    // its release, so the mirror count is read while it runs.
    let mut decode_jobs = 0;
    let mut mirrored = 0;
    for _ in 0..60 {
        if rig.step().is_none() && !rig.sched.requests().has_work() {
            break;
        }
        rig.kv.with_engine(0, |e| {
            for job in e.take_mirror_jobs() {
                assert!(job.page >= 6, "only decode pages remain to mirror");
                e.mirror_done(job.req, job.page, true);
                decode_jobs += 1;
            }
            assert_eq!(e.sparse_jobs_in_flight(), 0, "every copy landed");
        });
        mirrored = mirrored.max(rig.kv.sparse_stats(0).mirrored_pages);
    }
    assert!(
        decode_jobs > 0,
        "the completed decode pages staged mirror jobs"
    );
    // The prompt's six pages plus the one decode page that completes: the
    // last sampled token is never fed, so the final page never fills.
    assert_eq!(
        mirrored, 7,
        "every completed page of the request has a host copy"
    );
    rig.all_done();
}

/// A model without a sparse leaf keeps today's path: the extend-OOM preempts a
/// victim and the sparse counters stay still.
#[tokio::test]
async fn a_model_without_a_sparse_leaf_preempts_as_before() {
    let (_telemetry, registry) = registry();
    let mut rig = build(false, 6, 64, 0, 0, true);
    for id in 1..=3 {
        rig.submit(id, 1, 40);
    }
    let released = sum(&registry, "max_kv_hisparse_released_pages_total", "");
    let victims = sum(
        &registry,
        "max_cache_extend_oom_count_total",
        "extend_oom_victim",
    );
    for _ in 0..400 {
        if rig.step().is_none() && !rig.sched.requests().has_work() {
            break;
        }
    }
    rig.all_done();
    assert!(
        rig.sched.requests().total_preemptions() > 0,
        "the pool was too tight"
    );
    assert!(
        sum(
            &registry,
            "max_cache_extend_oom_count_total",
            "extend_oom_victim"
        ) > victims,
        "a victim paid for the pages"
    );
    assert_eq!(
        sum(&registry, "max_kv_hisparse_released_pages_total", ""),
        released,
        "a plan without a sparse leaf releases nothing"
    );
    assert_eq!(rig.hot_regions(), 0);
}

/// The debug switch reclaims on every step, so every releasable page leaves
/// the device with no memory pressure at all.
#[tokio::test]
async fn the_force_switch_releases_every_iteration() {
    let (_telemetry, registry) = registry();
    // Room for the whole maximum-length request: nothing here needs pages back.
    // SAFETY: every test here holds `ENV`, and this file is a test binary of its
    // own, so no other thread touches the environment while the scheduler reads
    // it at construction.
    unsafe { std::env::set_var("MACH_HISPARSE_FORCE_RELEASE", "1") };
    let mut rig = build(true, 12, 128, 1, 16, true);
    // SAFETY: as above.
    unsafe { std::env::remove_var("MACH_HISPARSE_FORCE_RELEASE") };
    rig.submit(1, 6, 32);
    rig.step().expect("prefill");
    rig.mirror(1);
    let calls = || sum(&registry, "max_kv_hisparse_reclaim_calls_total", "");
    let released = || sum(&registry, "max_kv_hisparse_released_pages_total", "");
    let held_before = rig.active_pages();

    let mut last = (calls(), released());
    for _ in 0..3 {
        rig.step().expect("a decode step");
        rig.mirror(1);
        let now = (calls(), released());
        assert!(
            now.0 > last.0,
            "every iteration reclaims: {} -> {}",
            last.0,
            now.0
        );
        last = now;
    }
    assert!(
        released() > 0,
        "the forced release gave pages back with no pressure"
    );
    assert!(
        rig.active_pages() < held_before,
        "the request holds fewer pages on the device than it did"
    );

    for _ in 0..60 {
        if rig.step().is_none() && !rig.sched.requests().has_work() {
            break;
        }
    }
    rig.all_done();
}
