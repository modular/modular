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
//! Microbenchmark: the host cost of the `sched.construct.snapshot` detail at
//! a DP8 serving shape. The model registry has no `DeepSeek-V4.1-Flash` DP8 entry,
//! so this runs MiniMax-M3.1's KV geometry at `data_parallel: 8` as a stand-in. The
//! stand-in gives the slope of snapshot cost over queued requests, not
//! the absolute per-request cost, because the hit walks the stage pass
//! makes depend on the model's per-leaf page kinds. Eight DP replicas with
//! cross-replica prefix copies on, every queued prompt sharing a deep
//! prefix, and a queue pinned at 3, 60 or 180 requests. The seats take short prompts of their own, so
//! the shared prefix stays resident only where the leader prefilled it and
//! a queued request's hit is a peer copy its claim would load. Each queued
//! prompt carries a tail longer than the shared prefix, so the DP binder
//! spreads the queue across replicas instead of piling it onto the holder.
//!
//! The queue is pinned, not drained: `MAX_BATCH` rows decode without ending
//! (a huge `max_new_tokens`, `ignore_eos`), so the seats never free and every
//! request past them stays queued for the whole timed window. A queued prompt
//! can still start a chunked prefill and hold a seat between chunks, so the
//! slope line reports the unseated count next to the queue length. Each
//! construct re-walks the same queue — DP bind, tier prefetch, the prefill
//! stage loop with its per-prompt `prefix_depths` — which is the
//! per-queued-request work this bench exists to price. The prefix lookups
//! themselves come from one refresh per step over the queued requests'
//! records, so the slope prices the walks that stay.
//!
//! Each arm prints, over the timed steps:
//!
//! - `construct_batch` per step, and the `sched.construct.snapshot` detail per
//!   step, with mean, median and p99.
//! - The snapshot's own split, in program order — `snapshot.prefix_refresh`,
//!   `snapshot.dp_bind`, `snapshot.tier_prefetch`, `snapshot.prefill_stages`
//!   — and the remainder of the snapshot window none of them covers.
//! - The queued records' counters over the timed window — hits, recomputes,
//!   invalidations — so a slope that moved reads as the records' doing, not
//!   a guess.
//! - The queue length and the hit depth the scheduler resolves for a queued
//!   request, so a run that stopped exercising the queue reads as one.
//!
//! One arm per process, selected by test name:
//! the first touches of a large pool and of the sessions' histories fault
//! pages, and an earlier arm's heap moves a later one. The per-queued-request
//! slope is therefore computed across runs, not inside one: run the
//! `construct_snapshot_at_q3` and `construct_snapshot_at_q180` arms and take
//! `(snapshot_us_180 - snapshot_us_3) / (180 - 3)` from the two
//! `slope input: queue=.. unseated=.. snapshot_us=..` lines each arm prints.
//!
//! Host time only: the fake bridge executes nothing, so a step's cost is what
//! the scheduler spends before and after the device step it would launch.
//! There is no tier attached, so the tier-hit path is the peers' copies alone.
//!
//! Run with: `cargo test --release -p engine-sched --lib -- --ignored
//!           --nocapture scheduler::construct_snapshot_bench::<arm>`
//!
//! It runs on a CPU, with no GPU or model: the timed window takes from a
//! fraction of a second at q3 to about 6 s at q180, and the build check in
//! front of it about 25 s.
//!
//! Marked `#[ignore]` so it doesn't run in normal CI. The phase recorder is
//! process-global, so per-construct deltas of its cumulative counters are
//! immune to anything the arm ran before the timed window.
#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]

use std::{
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::Instant,
};

use engine_core::{
    AsyncTokenStream, PrefixCachePolicy, SampledToken,
    phase::{Phase, snapshot},
    pipeline_artifact::{KVCacheLayout, test_support::minimax_m3_1},
    ready_batch::{ExecutionResult, ReadyBatch},
    request::{Request, RequestId},
};
use engine_kv::{LayoutBounds, PrefixAsk, UnifiedKvCache};
use smallvec::SmallVec;

use crate::{DefaultSchedulingConfig, DefaultSchedulingPolicy, Scheduler, SchedulerConfig};

/// The phase recorder is process-global, so two arms running at once would
/// read each other's phases. Panics on the second arm rather than letting it
/// contaminate the slope, so `--ignored` without `--exact` fails loudly.
static ARM_RUNNING: AtomicBool = AtomicBool::new(false);

/// `--max-batch-size 16`: two seats per replica across DP8. The seats fill and
/// never free, so the queue behind them stays pinned.
const MAX_BATCH: usize = 16;
/// Pages of prompt every request shares, and the pages past it that make
/// each prompt its own. The tail is longer than the shared prefix so the
/// DP binder spreads the queued requests across replicas instead of piling
/// them all onto the replica that holds the prefix: a queued request bound
/// elsewhere reaches its hit only through the peer copy a claim loads.
const SHARED_PAGES: usize = 128;
const TAIL_PAGES: usize = 256;
/// `--max-batch-input-tokens 16384`.
const PREFILL_BUDGET: usize = 16_384;
/// Rows decode without ending, so no seat frees and the queue never drains.
const MAX_NEW: usize = 1 << 20;
const TIMED_STEPS: usize = 1_000;
/// Warm-up cap: enough steps for the leader to finish and the seats to fill.
const WARMUP_CAP: usize = 10_000;
/// Full steps the warm-up runs past the seats filling, so page-fault noise
/// from the first touches stays out of the timed window.
const FULL_WARMUP_STEPS: usize = 100;

/// MiniMax-M3.1's KV caches and page size, one TP1 replica of eight.
fn m31() -> KVCacheLayout {
    minimax_m3_1(1)
}

/// The DP replicas the bench serves across.
const DP: usize = 8;

fn scheduler(max_seq_len: usize, pages: u64) -> (Scheduler, Arc<UnifiedKvCache>) {
    let config = SchedulerConfig {
        max_batch_size: MAX_BATCH,
        max_seq_len,
        enable_prefix_caching: true,
        data_parallel_degree: DP,
        ..SchedulerConfig::default()
    };
    let bounds = LayoutBounds {
        n_devices: DP,
        data_parallel_degree: DP,
        ..LayoutBounds::for_test(max_seq_len, MAX_BATCH)
    };
    let kv = Arc::new(UnifiedKvCache::for_scheduler_test(&m31(), &bounds, pages));
    // The AgentX shape: a prefix page a peer replica holds is a hit there.
    kv.set_cross_replica_prefix_copy(true);
    let policy = DefaultSchedulingPolicy::new(DefaultSchedulingConfig {
        prefill_token_budget: PREFILL_BUDGET,
        enable_chunked_prefill: true,
        ..DefaultSchedulingConfig::default()
    });
    (
        Scheduler::for_test(config, Arc::clone(&kv), Some(policy), 200_061),
        kv,
    )
}

/// One queued request's prompt: the shared prefix plus a tail of its own.
fn prompt(shared: &[i64], page: usize, i: usize) -> Vec<i64> {
    let mut tokens = shared.to_vec();
    tokens.extend(
        engine_kv::pool::testing::gen_tokens(1_000 + i as u64, TAIL_PAGES * page)
            .into_iter()
            .map(i64::from),
    );
    tokens
}

fn execution(batch: ReadyBatch, step: usize) -> ExecutionResult {
    let sampled_tokens = batch
        .sequences
        .iter()
        .enumerate()
        .map(|(i, seq)| {
            let t = 1_000 + (seq.id.0 * 977 + (seq.cached_token_count + i + step) as u64 * 131);
            smallvec::smallvec![SampledToken::new((t % 32_000).cast_signed())]
        })
        .collect();
    ExecutionResult {
        batch,
        sampled_tokens,
        ..ExecutionResult::default()
    }
}

/// Nanoseconds the scheduler recorded in `phase` so far.
// mach-test-layout: allow-process-state ignored benchmark arms, each run on
// its own with --exact.
fn phase_ns(phase: Phase) -> u64 {
    snapshot()
        .iter()
        .find(|a| a.phase == phase)
        .map_or(0, |a| a.total_ns)
}

/// The snapshot detail and its split, read as deltas of the process-global
/// recorder around one construct.
struct PhaseDeltas {
    snapshot: u64,
    dp_bind: u64,
    prefix_refresh: u64,
    tier_prefetch: u64,
    prefill_stages: u64,
}

fn phase_deltas(before: &PhaseDeltas) -> PhaseDeltas {
    PhaseDeltas {
        snapshot: phase_ns(Phase::SchedSnapshot) - before.snapshot,
        dp_bind: phase_ns(Phase::SchedDpBind) - before.dp_bind,
        prefix_refresh: phase_ns(Phase::SchedPrefixRefresh) - before.prefix_refresh,
        tier_prefetch: phase_ns(Phase::SchedTierPrefetch) - before.tier_prefetch,
        prefill_stages: phase_ns(Phase::SchedPrefillStages) - before.prefill_stages,
    }
}

fn phase_totals() -> PhaseDeltas {
    PhaseDeltas {
        snapshot: phase_ns(Phase::SchedSnapshot),
        dp_bind: phase_ns(Phase::SchedDpBind),
        prefix_refresh: phase_ns(Phase::SchedPrefixRefresh),
        tier_prefetch: phase_ns(Phase::SchedTierPrefetch),
        prefill_stages: phase_ns(Phase::SchedPrefillStages),
    }
}

#[derive(Default)]
struct Samples {
    construct: Vec<f64>,
    snapshot: Vec<f64>,
    dp_bind: Vec<f64>,
    prefix_refresh: Vec<f64>,
    tier_prefetch: Vec<f64>,
    prefill_stages: Vec<f64>,
    rows: Vec<f64>,
}

fn mean_us(v: &[f64]) -> f64 {
    if v.is_empty() {
        0.0
    } else {
        v.iter().sum::<f64>() / v.len() as f64 * 1e6
    }
}

/// The `q` quantile in microseconds.
fn quantile_us(v: &mut [f64], q: f64) -> f64 {
    if v.is_empty() {
        return 0.0;
    }
    v.sort_by(f64::total_cmp);
    v[((v.len() as f64 * q) as usize).min(v.len() - 1)] * 1e6
}

fn line(name: &str, v: &mut [f64]) {
    println!(
        "    {name:<16} {:9.1} us/step (p50 {:9.1}, p99 {:9.1})",
        mean_us(v),
        quantile_us(v, 0.5),
        quantile_us(v, 0.99)
    );
}

/// The depths the stage pass resolves for every queued request, through its
/// own calls: the request's prefix keys, its DP-bound replica, the
/// replica's resident run and the admitted hit start, in pages.
fn queued_depths(
    sched: &Scheduler,
    kv: &UnifiedKvCache,
    queue: usize,
) -> Vec<(RequestId, u32, u32, u32)> {
    let requests = sched.requests();
    let mut out = Vec::with_capacity(queue);
    for i in MAX_BATCH..(MAX_BATCH + queue) {
        let id = RequestId(i as u64 + 1);
        let (keys, len) = requests
            .get_queued(id)
            .and_then(|req| {
                let keys = req.prefix_keys.clone().filter(|k| !k.is_empty())?;
                (req.prefix_cache_policy == PrefixCachePolicy::Shared)
                    .then(|| (keys, req.prompt_tokens.len() + req.generated_tokens.len()))
            })
            .unwrap_or_else(|| panic!("request {id:?} left the queue before the probe"));
        let replica = sched
            .dp_replicas
            .get(&id)
            .copied()
            .unwrap_or_else(|| panic!("request {id:?} is not DP-bound"));
        let probe = RequestId(u64::MAX);
        let views = kv.refresh_prefix_views(vec![PrefixAsk {
            id: probe,
            keys,
            len,
            replica: Some(u32::try_from(replica).expect("replica index fits u32")),
            queued: false,
        }]);
        let view = views.get(probe).expect("a view");
        let (local, start) = (view.local(replica), view.start_on(replica));
        let replica = u32::try_from(replica).expect("replica index fits u32");
        out.push((id, replica, local, start));
    }
    out
}

/// The one replica holding the shared prefix before the queued requests'
/// loads can put it anywhere else: the leader's.
fn holder_replica(kv: &UnifiedKvCache, shared: &[i64], replicas: u32) -> u32 {
    // One token past the prefix, so the resident lookup may count every
    // shared page: a claim always computes at least one token.
    let mut tokens = shared.iter().map(|t| *t as u32).collect::<Vec<_>>();
    tokens.push(0);
    let holders = (0..replicas)
        .filter(|&r| kv.resident_prefix_pages(r, &tokens, &[]) as usize == SHARED_PAGES)
        .collect::<Vec<_>>();
    assert_eq!(
        holders.len(),
        1,
        "the shared prefix must sit on the leader's replica alone, \
         found {holders:?}"
    );
    holders[0]
}

/// Every queued request resolves the shared prefix as its hit — `start`, the
/// union residency the stage pass admits from, is the shared depth — and the
/// load path ran on every replica it should have: a queued request bound off
/// the holder holds the prefix resident, and a request that never prefilled
/// can only have gotten it from the peer copy the load its hit started brought
/// in. The load lands within the same construct, so the probe sees its result.
/// Every replica the binder gave a queued request to must show that landed
/// copy: one landed load proves the path exists, but only the per-replica
/// check proves the queue really spreads, which is the load this bench prices.
fn assert_queued_hit(sched: &Scheduler, kv: &UnifiedKvCache, queue: usize, holder: u32) {
    let depths = queued_depths(sched, kv, queue);
    for &(id, _, _, start) in &depths {
        assert_eq!(
            start, SHARED_PAGES as u32,
            "queued request {id:?} resolves a hit depth of {start} pages, \
             not the shared {SHARED_PAGES}"
        );
    }
    let bound_replicas = depths
        .iter()
        .map(|&(_, replica, _, _)| replica)
        .collect::<std::collections::BTreeSet<_>>();
    let off_holder = bound_replicas
        .iter()
        .copied()
        .filter(|&r| r != holder)
        .collect::<Vec<_>>();
    assert!(
        !off_holder.is_empty(),
        "every queued request bound to the holder {holder}; the peer-copy \
         load path is not exercised"
    );
    for replica in off_holder {
        assert!(
            depths
                .iter()
                .any(|&(_, r, local, _)| r == replica && local as usize == SHARED_PAGES),
            "replica {replica} holds queued requests but not the shared \
             prefix; its peer-copy load never landed"
        );
    }
}

/// One queue length: warm the shared prefix with a leader request, fill the
/// seats, then time `TIMED_STEPS` constructs against the pinned queue.
#[allow(clippy::too_many_lines)] // one arm, warm-up to report
fn arm(queue: usize, page: usize, replicas: u32, shared: &[i64]) {
    let prompt_pages = (SHARED_PAGES + TAIL_PAGES) as u64;
    let max_seq_len = (SHARED_PAGES + TAIL_PAGES) * page + MAX_NEW;
    let pages =
        (MAX_BATCH + queue) as u64 * prompt_pages + MAX_BATCH as u64 * (TIMED_STEPS as u64 + 16);
    let (mut sched, kv) = scheduler(max_seq_len, pages);

    // The leader prefills the shared prefix and leaves it resident, so every
    // later request's hit depth is the pages it shares with it.
    let leader_stream = Arc::new(AsyncTokenStream::new(RequestId(0)));
    sched.request_mgr.enqueue(Request {
        id: RequestId(0),
        prompt_tokens: shared.to_vec().into(),
        max_new_tokens: 1,
        ignore_eos: true,
        eos_token_ids: SmallVec::new(),
        stream: Some(Arc::clone(&leader_stream)),
        ..Request::default()
    });
    let mut step = 0;
    while !leader_stream.is_done() {
        if let Some(batch) = sched.construct_batch() {
            sched.advance(&execution(batch, step));
        }
        step += 1;
        assert!(step < WARMUP_CAP, "the leader never finished");
    }

    // The seats take prompts of their own, without the shared prefix, and
    // fill before the deep-hit requests arrive: a seated row prefills its
    // prompt where it sits, so seats sharing the prefix would make it
    // resident on every replica, and seats filling after the deep-hit ones
    // would take those (the fill prefers a hit). Either way a queued
    // request's hit would never need the peer copy this bench exercises.
    let mut streams = Vec::new();
    for i in 0..MAX_BATCH as u64 {
        let id = RequestId(i + 1);
        let stream = Arc::new(AsyncTokenStream::new(id));
        streams.push(Arc::clone(&stream));
        let tokens = engine_kv::pool::testing::gen_tokens(5_000 + i, page)
            .into_iter()
            .map(i64::from)
            .collect::<Vec<_>>();
        sched.request_mgr.enqueue(Request {
            id,
            prompt_tokens: tokens.into(),
            max_new_tokens: MAX_NEW,
            ignore_eos: true,
            eos_token_ids: SmallVec::new(),
            stream: Some(stream),
            ..Request::default()
        });
    }

    // Warm up until the seats fill and stay filled: the batch holds every row
    // it can and no row prefills.
    let mut full_steps = 0;
    while full_steps < FULL_WARMUP_STEPS {
        let Some(batch) = sched.construct_batch() else {
            step += 1;
            assert!(step < WARMUP_CAP, "the seats never filled");
            continue;
        };
        let prefilling = batch.sequences.iter().any(|s| s.is_prefilling);
        full_steps = if batch.batch_size() == MAX_BATCH && !prefilling {
            full_steps + 1
        } else {
            0
        };
        sched.advance(&execution(batch, step));
        step += 1;
        assert!(step < WARMUP_CAP, "the seats never filled");
        for s in &streams {
            drop(s.drain_all());
        }
    }

    // The holder before any load: the leader's replica alone.
    let holder = holder_replica(&kv, shared, replicas);

    // The pinned queue: deep-hit requests that arrive with every seat taken,
    // so none is ever admitted and each construct re-walks all of them.
    for i in MAX_BATCH as u64..(MAX_BATCH + queue) as u64 {
        let id = RequestId(i + 1);
        let stream = Arc::new(AsyncTokenStream::new(id));
        streams.push(Arc::clone(&stream));
        sched.request_mgr.enqueue(Request {
            id,
            prompt_tokens: prompt(shared, page, i as usize).into(),
            max_new_tokens: MAX_NEW,
            ignore_eos: true,
            eos_token_ids: SmallVec::new(),
            stream: Some(stream),
            ..Request::default()
        });
    }
    // One construct binds the queued requests and starts the loads their
    // hits call for; the loads land within it.
    let Some(batch) = sched.construct_batch() else {
        panic!("the first construct after enqueue returned no batch");
    };
    sched.advance(&execution(batch, step));
    step += 1;
    assert_queued_hit(&sched, &kv, queue, holder);

    // Let the DP bindings and the loads they start settle before timing.
    for _ in 0..FULL_WARMUP_STEPS {
        let Some(batch) = sched.construct_batch() else {
            step += 1;
            assert!(step < WARMUP_CAP, "the load wedged");
            continue;
        };
        sched.advance(&execution(batch, step));
        step += 1;
        for s in &streams {
            drop(s.drain_all());
        }
    }

    // The load this arm exists to price: a pinned queue whose every request
    // resolves a deep shared-prefix hit. Check both before timing, so a run
    // that stopped exercising the queue reads as one here, not as a slope.
    let queued = sched.num_requests_queued();
    assert_eq!(
        queued, queue,
        "the queue drained or overfilled; the arm no longer pins {queue} requests"
    );
    assert_queued_hit(&sched, &kv, queue, holder);

    let stats_before = kv.queued_hit_stats();
    let mut out = Samples::default();
    let mut none_ticks = 0_u64;
    let mut timed = 0;
    while timed < TIMED_STEPS {
        let before = phase_totals();
        let t = Instant::now();
        let Some(batch) = sched.construct_batch() else {
            none_ticks += 1;
            assert!(none_ticks < 1_000_000, "the load wedged");
            continue;
        };
        let construct = t.elapsed().as_secs_f64();
        let after = phase_deltas(&before);
        out.construct.push(construct);
        out.snapshot.push(after.snapshot as f64 * 1e-9);
        out.dp_bind.push(after.dp_bind as f64 * 1e-9);
        out.prefix_refresh.push(after.prefix_refresh as f64 * 1e-9);
        out.tier_prefetch.push(after.tier_prefetch as f64 * 1e-9);
        out.prefill_stages.push(after.prefill_stages as f64 * 1e-9);
        out.rows.push(batch.batch_size() as f64);
        sched.advance(&execution(batch, step));
        step += 1;
        timed += 1;
        for s in &streams {
            drop(s.drain_all());
        }
    }
    if none_ticks > 0 {
        println!("    {none_ticks} empty ticks skipped");
    }

    assert_eq!(
        sched.num_requests_queued(),
        queue,
        "admissions during the timed window shrank the pinned queue"
    );
    assert_queued_hit(&sched, &kv, queue, holder);

    println!(
        "DP8, peer copies on, {queue} queued requests ({} submitted, \
         {MAX_BATCH} seats), hit depth {SHARED_PAGES} of {} pages:",
        MAX_BATCH + queue,
        SHARED_PAGES + TAIL_PAGES,
    );
    println!("  construct_batch");
    line("all", &mut out.construct);
    println!("  sched.construct.snapshot");
    line("all", &mut out.snapshot);
    println!(
        "  snapshot split ({:.0}% of construct)",
        mean_us(&out.snapshot) / mean_us(&out.construct) * 100.0
    );
    line("prefix_refresh", &mut out.prefix_refresh);
    line("dp_bind", &mut out.dp_bind);
    line("tier_prefetch", &mut out.tier_prefetch);
    line("prefill_stages", &mut out.prefill_stages);
    let rest = mean_us(&out.snapshot)
        - mean_us(&out.dp_bind)
        - mean_us(&out.prefix_refresh)
        - mean_us(&out.tier_prefetch)
        - mean_us(&out.prefill_stages);
    println!("    rest of snapshot  {rest:9.1} us/step");
    println!(
        "    batch rows: {:.1} of {MAX_BATCH}",
        out.rows.iter().sum::<f64>() / out.rows.len() as f64
    );
    // The per-request figure divides by the unseated requests only: the
    // prefill queue also holds seated prompts (a chunked prefill between
    // chunks), which hold a seat rather than waiting for one.
    let requests = sched.requests();
    let seated_prefills = requests
        .seated_request_count()
        .saturating_sub(requests.running_request_count());
    let unseated = requests.prefill_queue_len().saturating_sub(seated_prefills);
    let stats = kv.queued_hit_stats();
    let hits = stats.hits - stats_before.hits;
    let recomputes = stats.recomputes - stats_before.recomputes;
    let invalidations = stats.invalidations - stats_before.invalidations;
    println!(
        "  queued records over the timed window: hits={hits} recomputes={recomputes} \
         invalidations={invalidations} entries={}",
        kv.queued_hit_stats().entries
    );
    println!(
        "  slope input: queue={queue} unseated={unseated} snapshot_us={:.1} \
         snapshot_us_per_unseated={:.3}",
        mean_us(&out.snapshot),
        mean_us(&out.snapshot) / unseated as f64
    );
}

fn run(queue: usize) {
    assert!(
        !ARM_RUNNING.swap(true, Ordering::SeqCst),
        "a second bench arm started in this process; the phase recorder is \
         process-global, so run one arm per process with --exact"
    );
    let page = m31().page_size;
    assert!(page > 0, "the model must carry a page size");
    let shared: Vec<i64> = engine_kv::pool::testing::gen_tokens(1, SHARED_PAGES * page)
        .into_iter()
        .map(i64::from)
        .collect();
    arm(
        queue,
        page,
        u32::try_from(DP).expect("DP degree fits u32"),
        &shared,
    );
}

/// The scheduler's construct path is deep — `construct_batch`'s frames
/// hold the batch state and the per-request views — and the engine loop
/// runs on a 16 MiB stack, so the bench thread gets 64 MiB to keep a deep
/// construct from overflowing the test default mid-run.
fn on_big_stack(queue: usize) {
    std::thread::Builder::new()
        .stack_size(64 << 20)
        .spawn(move || run(queue))
        .expect("spawn")
        .join()
        .expect("bench thread");
}

#[test]
#[ignore = "microbenchmark; run with --release --ignored --nocapture"]
fn construct_snapshot_at_q3() {
    on_big_stack(3);
}

#[test]
#[ignore = "microbenchmark; run with --release --ignored --nocapture"]
fn construct_snapshot_at_q60() {
    on_big_stack(60);
}

#[test]
#[ignore = "microbenchmark; run with --release --ignored --nocapture"]
fn construct_snapshot_at_q180() {
    on_big_stack(180);
}
