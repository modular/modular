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
//! Decoder observability on the unified KV pool, driven
//! through the real scheduler and scraped from a real registry: each
//! reservation refusal counts under its own outcome, whole requests count as
//! served whole and import fallbacks do not, a prefill-only step that stalls
//! decode is attributed to the first cause among its rows, and the
//! per-replica gauges report what the pool holds.

#![allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]

use std::{collections::BTreeMap, sync::Arc, time::Duration};

use engine_core::{
    AsyncTokenStream, EngineError, SampledToken, SamplerConfig, StreamError,
    disagg::{
        DecodeOccupancy, DisaggConfig, DisaggRole, Disaggregation, ImportRefusal,
        ImportReservation, KvImport,
    },
    pipeline_artifact::test_support::kv_layout,
    ready_batch::{ExecutionResult, ReadyBatch},
    request::{Request, RequestId},
};
use engine_kv::{LayoutBounds, UnifiedKvCache};
use engine_sched::{DefaultSchedulingConfig, DefaultSchedulingPolicy, Scheduler, SchedulerConfig};
use prometheus::Registry;
use smallvec::{SmallVec, smallvec};

const PAGE: usize = 16;
const EOS: i64 = 2;

/// Serializes the binary's tests and returns the process registry.
fn registry() -> (engine_telemetry::test_scope::TestTelemetry, Registry) {
    let telemetry = engine_telemetry::test_scope::TestTelemetry::install();
    let registry = telemetry.registry().clone();
    (telemetry, registry)
}

/// Every sample of `name` carrying `tags`, keyed by the value of `label`
/// (all under `""` when `label` is empty).
fn samples(
    registry: &Registry,
    name: &str,
    label: &str,
    tags: &[(&str, &str)],
) -> BTreeMap<String, u64> {
    let mut buf = String::new();
    prometheus::TextEncoder::new()
        .encode_utf8(&registry.gather(), &mut buf)
        .unwrap();
    let needle = format!("{label}=\"");
    let mut out = BTreeMap::new();
    for line in buf.lines().filter(|line| !line.starts_with('#')) {
        if line.split(['{', ' ']).next() != Some(name)
            || !tags
                .iter()
                .all(|(k, v)| line.contains(&format!("{k}=\"{v}\"")))
        {
            continue;
        }
        let key = (!label.is_empty())
            .then(|| line.split_once(&needle))
            .flatten()
            .and_then(|(_, rest)| rest.split_once('"'))
            .map_or(String::new(), |(value, _)| value.to_string());
        let value = line
            .rsplit_once(' ')
            .and_then(|(_, v)| v.parse::<f64>().ok())
            .unwrap_or(0.0) as u64;
        *out.entry(key).or_insert(0) += value;
    }
    out
}

/// The labels of counter `name` that `act` moved, by how much.
fn delta(
    registry: &Registry,
    name: &str,
    label: &str,
    act: impl FnOnce(),
) -> BTreeMap<String, u64> {
    let before = samples(registry, name, label, &[]);
    act();
    samples(registry, name, label, &[])
        .into_iter()
        .filter_map(|(key, after)| {
            let moved = after - before.get(&key).copied().unwrap_or(0);
            (moved > 0).then_some((key, moved))
        })
        .collect()
}

const OUTCOMES: &str = "max_disagg_reservation_outcome_total";
const FAST_REFUSALS: &str = "max_disagg_reservation_fast_refusal_total";
const SERVED_WHOLE: &str = "max_disagg_served_whole_admitted_total";
const STALLS: &str = "max_scheduler_decode_stall_steps_total";

fn outcomes(entries: &[(&str, u64)]) -> BTreeMap<String, u64> {
    entries.iter().map(|&(k, v)| (k.to_string(), v)).collect()
}

/// Stall steps by `cause/paired`, the counter's two labels joined.
fn stalls(registry: &Registry) -> BTreeMap<String, u64> {
    let mut out = BTreeMap::new();
    for paired in ["true", "false"] {
        for (cause, n) in samples(registry, STALLS, "cause", &[("paired", paired)]) {
            out.insert(format!("{cause}/{paired}"), n);
        }
    }
    out
}

fn stall_delta(registry: &Registry, act: impl FnOnce()) -> BTreeMap<String, u64> {
    let before = stalls(registry);
    act();
    stalls(registry)
        .into_iter()
        .filter_map(|(key, after)| {
            let moved = after - before.get(&key).copied().unwrap_or(0);
            (moved > 0).then_some((key, moved))
        })
        .collect()
}

fn config(role: Option<DisaggRole>) -> SchedulerConfig {
    SchedulerConfig {
        max_batch_size: 4,
        max_seq_len: 256,
        enable_prefix_caching: true,
        disagg: DisaggConfig {
            role,
            ..DisaggConfig::default()
        },
        ..SchedulerConfig::default()
    }
}

/// A scheduler over a unified pool of `pages` pages.
fn harness_with(
    config: SchedulerConfig,
    pages: u64,
    policy: Option<engine_sched::DefaultSchedulingPolicy>,
) -> Scheduler {
    let cache = UnifiedKvCache::for_scheduler_test(
        &kv_layout(PAGE, &[(4, None)]),
        &LayoutBounds::for_test(config.max_seq_len, config.max_batch_size),
        pages,
    );
    Scheduler::for_test(config, Arc::new(cache), policy, 32_000)
}

fn harness(config: SchedulerConfig) -> Scheduler {
    harness_with(config, 64, None)
}

fn prompt(n: usize, base: i64) -> Vec<i64> {
    (0..n).map(|t| base + i64::try_from(t).unwrap()).collect()
}

fn request(id: u64, tokens: &[i64], max_new: usize) -> Request {
    Request {
        id: RequestId(id),
        prompt_tokens: tokens.iter().copied().collect(),
        max_new_tokens: max_new,
        eos_token_ids: smallvec![EOS],
        stream: Some(Arc::new(AsyncTokenStream::new(RequestId(id)))),
        sampling: SamplerConfig {
            seed: 7,
            ..SamplerConfig::default()
        },
        ..Request::default()
    }
}

/// An import whose handle no exporter minted: its plan fails and it computes
/// its prompt locally.
fn import_request(id: u64, tokens: &[i64], max_new: usize) -> Request {
    Request {
        disaggregation: Some(Disaggregation::Import(Arc::new(KvImport::new(Arc::from(
            &b"handle"[..],
        ))))),
        ..request(id, tokens, max_new)
    }
}

/// A preempted request coming back to rebuild its prompt and the tokens it
/// had generated.
fn recompute_request(id: u64, tokens: &[i64]) -> Request {
    let mut req = request(id, tokens, 8);
    req.generated_tokens = smallvec![500, 501];
    req.recompute = true;
    req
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

fn reserve(
    sched: &mut Scheduler,
    id: u64,
    tokens: &[i64],
    max_new: usize,
) -> Result<ImportReservation, EngineError> {
    let mut reply = sched.request_manager().reserve_kv_import(
        RequestId(id),
        tokens.to_vec(),
        max_new,
        Duration::from_secs(30),
        None,
    );
    let _ = sched.construct_batch();
    reply.try_recv().expect("reservation command processed")
}

fn ids(batch: &ReadyBatch) -> Vec<RequestId> {
    batch.sequences.iter().map(|seq| seq.id).collect()
}

/// Runs `id`'s `len`-token prefill alone and returns once it decodes.
fn decoding(sched: &mut Scheduler, id: u64, base: i64, len: usize) {
    sched
        .request_manager()
        .enqueue(request(id, &prompt(len, base), 8));
    let batch = sched.construct_batch().expect("prefill");
    assert_eq!(ids(&batch), vec![RequestId(id)]);
    sched.advance(&run(batch));
}

/// Runs steps until one prefills, asserts it prefilled exactly `ids` and none
/// of the waiting decoders.
fn prefill_only(sched: &mut Scheduler, prefill: &[u64]) {
    let batch = sched.construct_batch().expect("a prefill step");
    assert!(batch.sequences.iter().all(|seq| seq.is_prefilling));
    let mut ran = ids(&batch);
    ran.sort_unstable();
    assert_eq!(
        ran,
        prefill.iter().map(|&id| RequestId(id)).collect::<Vec<_>>()
    );
    sched.advance(&run(batch));
}

#[tokio::test]
async fn a_new_scheduler_registers_its_series_at_zero() {
    let (_telemetry, registry) = registry();
    let _sched = harness(config(Some(DisaggRole::Import)));
    // Every label is present before anything records. Values are checked
    // only for labels nothing in this binary increments.
    let outcomes = samples(&registry, OUTCOMES, "outcome", &[]);
    assert!(outcomes.contains_key("no_kv_budget"));
    assert!(samples(&registry, FAST_REFUSALS, "", &[]).contains_key(""));
    assert_eq!(outcomes.get("replica_closed"), Some(&0));
    assert_eq!(
        samples(&registry, "max_cache_extend_oom_count_total", "reason", &[])
            .get("extend_oom_fatal"),
        Some(&0)
    );
    assert_eq!(
        samples(
            &registry,
            "max_scheduler_admission_held",
            "reason",
            &[("replica", "0")]
        )
        .get("replica_closed"),
        Some(&0)
    );
}

#[tokio::test]
async fn a_grant_counts_as_granted() {
    let (_telemetry, registry) = registry();
    let mut sched = harness(config(Some(DisaggRole::Import)));
    let moved = delta(&registry, OUTCOMES, "outcome", || {
        reserve(&mut sched, 1, &prompt(40, 100), 4).unwrap();
    });
    assert_eq!(moved, outcomes(&[("granted", 1)]));
}

#[tokio::test]
async fn a_decoder_with_every_seat_taken_refuses_no_seat() {
    let (_telemetry, registry) = registry();
    let mut sched = harness(SchedulerConfig {
        max_batch_size: 1,
        ..config(Some(DisaggRole::Import))
    });
    reserve(&mut sched, 1, &prompt(40, 100), 4).unwrap();
    let mut refused = None;
    let mut moved = BTreeMap::new();
    let fast = delta(&registry, FAST_REFUSALS, "", || {
        moved = delta(&registry, OUTCOMES, "outcome", || {
            refused = reserve(&mut sched, 2, &prompt(40, 100), 4).err();
        });
    });
    assert_eq!(moved, outcomes(&[("no_seat", 1)]));
    assert!(fast.is_empty(), "the scheduler's refusal is not a fast one");
    let refused = refused.expect("refused");
    assert_eq!(
        refused,
        EngineError::ImportCapacityExhausted(ImportRefusal::NoSeat)
    );
    assert!(refused.to_string().contains("no_seat"), "{refused}");
}

fn busy(sched: &Scheduler) -> usize {
    sched
        .request_manager()
        .decode_occupancy()
        .expect("an import-role engine publishes its seats")
        .busy
}

/// The occupancy the reservation RPC reads moves with every seat the
/// scheduler counts: grants, seated rows, and their ends.
#[tokio::test]
async fn the_published_occupancy_follows_grants_rows_and_their_ends() {
    let (_telemetry, _registry) = registry();
    let mut sched = harness(SchedulerConfig {
        max_batch_size: 2,
        ..config(Some(DisaggRole::Import))
    });
    assert_eq!(
        sched.request_manager().decode_occupancy(),
        Some(DecodeOccupancy { busy: 0, seats: 2 })
    );
    let first = reserve(&mut sched, 1, &prompt(40, 100), 4).unwrap();
    assert_eq!(busy(&sched), 1, "a grant's answer counts it");
    let second = reserve(&mut sched, 2, &prompt(40, 100), 4).unwrap();
    assert!(reserve(&mut sched, 3, &prompt(40, 100), 4).is_err());
    assert_eq!(
        sched.request_manager().decode_occupancy(),
        Some(DecodeOccupancy { busy: 2, seats: 2 }),
        "a no_seat refusal publishes the full count it refused on"
    );
    sched.request_manager().release_kv_import(first.token);
    let mut retired = sched.request_manager().retire_kv_import(second.token);
    let _ = sched.construct_batch();
    assert!(retired.try_recv().expect("retire processed"));
    assert_eq!(
        busy(&sched),
        0,
        "released and retired grants free their seats"
    );

    decoding(&mut sched, 4, 1000, 20);
    assert_eq!(busy(&sched), 1, "a decoding row holds a seat");
    let mut steps = 0;
    while let Some(batch) = sched.construct_batch() {
        sched.advance(&run(batch));
        steps += 1;
        assert!(steps < 32, "the row finishes within its output budget");
    }
    assert_eq!(busy(&sched), 0, "a finished row frees its seat");
}

#[tokio::test]
async fn an_expired_grant_leaves_the_published_occupancy_at_its_sweep() {
    let (_telemetry, _registry) = registry();
    let mut sched = harness(config(Some(DisaggRole::Import)));
    reserve_for(&mut sched, 1, Duration::from_millis(1));
    assert_eq!(busy(&sched), 1);
    std::thread::sleep(Duration::from_millis(10));
    let _ = sched.construct_batch();
    assert_eq!(busy(&sched), 0);
}

/// A full decoder refuses `no_seat` without the ask reaching the scheduler,
/// counted under the same outcome the scheduler's refusal is.
#[tokio::test]
async fn a_full_decoder_refuses_no_seat_from_its_published_seats() {
    let (_telemetry, registry) = registry();
    let mut sched = harness(SchedulerConfig {
        max_batch_size: 1,
        ..config(Some(DisaggRole::Import))
    });
    let manager = sched.request_manager();
    assert_eq!(manager.refuse_kv_import_for_seats(), None, "a seat is free");
    reserve(&mut sched, 1, &prompt(40, 100), 4).unwrap();
    let mut refused = None;
    let mut moved = BTreeMap::new();
    let fast = delta(&registry, FAST_REFUSALS, "", || {
        moved = delta(&registry, OUTCOMES, "outcome", || {
            refused = manager.refuse_kv_import_for_seats();
        });
    });
    assert_eq!(refused, Some(DecodeOccupancy { busy: 1, seats: 1 }));
    assert_eq!(moved, outcomes(&[("no_seat", 1)]));
    assert_eq!(fast, outcomes(&[("", 1)]));
}

/// A release queued ahead of an ask frees its seat before the scheduler
/// decides the ask, so the ask goes to the scheduler, which grants it.
#[tokio::test]
async fn an_ask_behind_a_queued_release_reaches_the_scheduler() {
    let (_telemetry, _registry) = registry();
    let mut sched = harness(SchedulerConfig {
        max_batch_size: 1,
        ..config(Some(DisaggRole::Import))
    });
    let manager = sched.request_manager();
    let grant = reserve(&mut sched, 1, &prompt(40, 100), 4).unwrap();
    manager.release_kv_import(grant.token);
    assert_eq!(manager.refuse_kv_import_for_seats(), None);
    reserve(&mut sched, 2, &prompt(40, 100), 4).expect("the release freed the seat");
    assert!(
        manager.refuse_kv_import_for_seats().is_some(),
        "the new grant fills the seat again"
    );
}

/// A grant past its deadline is swept before the scheduler decides, so an
/// ask made after the deadline goes to the scheduler even before the sweep.
#[tokio::test]
async fn an_ask_after_a_grant_expired_reaches_the_scheduler() {
    let (_telemetry, _registry) = registry();
    let mut sched = harness(SchedulerConfig {
        max_batch_size: 1,
        ..config(Some(DisaggRole::Import))
    });
    reserve_for(&mut sched, 1, Duration::from_millis(1));
    std::thread::sleep(Duration::from_millis(10));
    assert_eq!(busy(&sched), 1, "the scheduler has not swept it yet");
    assert_eq!(sched.request_manager().refuse_kv_import_for_seats(), None);
    reserve(&mut sched, 2, &prompt(40, 100), 4).expect("the sweep freed the seat");
}

#[tokio::test]
async fn an_engine_that_takes_no_imports_publishes_no_seats() {
    let (_telemetry, _registry) = registry();
    let sched = harness(config(None));
    assert_eq!(sched.request_manager().decode_occupancy(), None);
    assert_eq!(sched.request_manager().refuse_kv_import_for_seats(), None);
}

#[tokio::test]
async fn a_grant_that_does_not_fit_refuses_no_kv_pages() {
    let (_telemetry, registry) = registry();
    // The smallest pool that boots a 256-token request: 32 pages, 26 of them
    // held by two seated decoders.
    let mut sched = harness_with(config(Some(DisaggRole::Import)), 0, None);
    decoding(&mut sched, 1, 100, 200);
    decoding(&mut sched, 2, 1000, 200);
    let mut refused = None;
    let moved = delta(&registry, OUTCOMES, "outcome", || {
        refused = reserve(&mut sched, 3, &prompt(40, 3000), 200).err();
    });
    assert_eq!(moved, outcomes(&[("no_kv_pages", 1)]));
    assert_eq!(
        refused,
        Some(EngineError::ImportCapacityExhausted(
            ImportRefusal::NoKvPages
        ))
    );
}

#[tokio::test]
async fn a_second_reservation_for_one_request_refuses_duplicate() {
    let (_telemetry, registry) = registry();
    let mut sched = harness(config(Some(DisaggRole::Import)));
    reserve(&mut sched, 1, &prompt(40, 100), 4).unwrap();
    let mut refused = None;
    let moved = delta(&registry, OUTCOMES, "outcome", || {
        refused = reserve(&mut sched, 1, &prompt(40, 100), 4).err();
    });
    assert_eq!(moved, outcomes(&[("duplicate", 1)]));
    assert_eq!(
        refused,
        Some(EngineError::ImportCapacityExhausted(
            ImportRefusal::Duplicate
        ))
    );
}

#[tokio::test]
async fn a_malformed_ask_or_a_decoder_without_imports_refuses_invalid() {
    let (_telemetry, registry) = registry();
    let mut importer = harness(config(Some(DisaggRole::Import)));
    let mut colocated = harness(config(None));
    let mut refused = Vec::new();
    let moved = delta(&registry, OUTCOMES, "outcome", || {
        refused.push(reserve(&mut importer, 1, &prompt(1, 100), 4).err());
        refused.push(reserve(&mut colocated, 2, &prompt(40, 100), 4).err());
    });
    assert_eq!(moved, outcomes(&[("invalid", 2)]));
    assert_eq!(
        refused,
        vec![Some(EngineError::DisaggregationNotSupported); 2]
    );
}

#[tokio::test]
async fn a_full_control_queue_refuses_queue_full() {
    let (_telemetry, registry) = registry();
    let sched = harness(config(Some(DisaggRole::Import)));
    let manager = sched.request_manager();
    let mut waiting = Vec::new();
    for id in 0..1024 {
        waiting.push(manager.reserve_kv_import(
            RequestId(id),
            prompt(4, 100),
            4,
            Duration::from_secs(30),
            None,
        ));
    }
    let mut refused = Vec::new();
    let moved = delta(&registry, OUTCOMES, "outcome", || {
        refused.push(
            manager
                .reserve_kv_import(
                    RequestId(5000),
                    prompt(4, 100),
                    4,
                    Duration::from_secs(30),
                    None,
                )
                .try_recv()
                .unwrap()
                .err(),
        );
        let (reply, mut answer) = tokio::sync::oneshot::channel();
        manager.consume_kv_import(request(5001, &prompt(4, 100), 4), vec![0; 24], reply);
        refused.push(answer.try_recv().unwrap().err());
    });
    assert_eq!(
        moved,
        outcomes(&[("queue_full", 1)]),
        "a consume's reservation was already counted granted"
    );
    assert_eq!(
        refused,
        vec![
            Some(EngineError::ImportCapacityExhausted(
                ImportRefusal::QueueFull
            ));
            2
        ]
    );
}

#[tokio::test]
async fn whole_requests_count_as_served_whole_and_import_fallbacks_do_not() {
    let (_telemetry, registry) = registry();
    let mut sched = harness(config(Some(DisaggRole::Import)));
    let moved = delta(&registry, SERVED_WHOLE, "", || {
        sched
            .request_manager()
            .enqueue(request(1, &prompt(20, 100), 4));
        sched
            .request_manager()
            .enqueue(request(2, &prompt(20, 200), 4));
        let _ = sched.construct_batch();
    });
    assert_eq!(moved, outcomes(&[("", 2)]));

    let moved = delta(&registry, SERVED_WHOLE, "", || {
        sched
            .request_manager()
            .enqueue(import_request(3, &prompt(20, 300), 4));
        for _ in 0..4 {
            if let Some(batch) = sched.construct_batch() {
                sched.advance(&run(batch));
            }
        }
    });
    assert_eq!(moved, BTreeMap::new(), "the fallback arrived as an import");

    let mut colocated = harness(config(None));
    let moved = delta(&registry, SERVED_WHOLE, "", || {
        colocated.enqueue(request(4, &prompt(20, 400), 4));
        let _ = colocated.construct_batch();
    });
    assert_eq!(
        moved,
        BTreeMap::new(),
        "a colocated engine serves no imports"
    );
}

#[tokio::test]
async fn a_prefill_stalling_decode_counts_under_its_rows_cause() {
    let (_telemetry, registry) = registry();

    let mut whole = harness(config(Some(DisaggRole::Import)));
    decoding(&mut whole, 1, 100, 20);
    whole.enqueue(request(2, &prompt(20, 200), 4));
    let moved = stall_delta(&registry, || prefill_only(&mut whole, &[2]));
    assert_eq!(moved, outcomes(&[("served_whole/false", 1)]));

    let mut colocated = harness(config(None));
    decoding(&mut colocated, 1, 100, 20);
    colocated.enqueue(request(2, &prompt(20, 200), 4));
    let moved = stall_delta(&registry, || prefill_only(&mut colocated, &[2]));
    assert_eq!(moved, outcomes(&[("other/false", 1)]));

    let mut fallback = harness(config(Some(DisaggRole::Import)));
    decoding(&mut fallback, 1, 100, 20);
    fallback.enqueue(import_request(2, &prompt(20, 200), 4));
    let moved = stall_delta(&registry, || prefill_only(&mut fallback, &[2]));
    assert_eq!(moved, outcomes(&[("import_fallback/false", 1)]));

    let mut recompute = harness(config(Some(DisaggRole::Import)));
    decoding(&mut recompute, 1, 100, 20);
    recompute.enqueue(recompute_request(2, &prompt(20, 200)));
    let moved = stall_delta(&registry, || prefill_only(&mut recompute, &[2]));
    assert_eq!(moved, outcomes(&[("recompute/false", 1)]));
}

/// A mixed step runs decode beside the prefill, so it stalls nothing.
#[tokio::test]
async fn a_prefill_mixed_into_decode_is_not_a_stall() {
    let (_telemetry, registry) = registry();
    let policy = DefaultSchedulingPolicy::new(DefaultSchedulingConfig {
        enable_in_flight_batching: true,
        ..DefaultSchedulingConfig::default()
    });
    let mut sched = harness_with(config(Some(DisaggRole::Import)), 64, Some(policy));
    decoding(&mut sched, 1, 100, 20);
    sched
        .request_manager()
        .enqueue(request(2, &prompt(20, 200), 4));
    let moved = stall_delta(&registry, || {
        let batch = sched.construct_batch().expect("a mixed step");
        let mut ran = ids(&batch);
        ran.sort_unstable();
        assert_eq!(ran, vec![RequestId(1), RequestId(2)]);
    });
    assert_eq!(moved, BTreeMap::new());
}

/// One step counts once, under the first cause in the order recompute,
/// import fallback, served whole.
#[tokio::test]
async fn a_step_mixing_causes_counts_once_under_the_first() {
    let (_telemetry, registry) = registry();

    let mut sched = harness(config(Some(DisaggRole::Import)));
    decoding(&mut sched, 1, 100, 20);
    sched
        .request_manager()
        .enqueue(request(2, &prompt(20, 200), 4));
    sched
        .request_manager()
        .enqueue(import_request(3, &prompt(20, 300), 4));
    let moved = stall_delta(&registry, || prefill_only(&mut sched, &[2, 3]));
    assert_eq!(moved, outcomes(&[("import_fallback/false", 1)]));

    let mut sched = harness(config(Some(DisaggRole::Import)));
    decoding(&mut sched, 1, 100, 20);
    sched
        .request_manager()
        .enqueue(request(2, &prompt(20, 200), 4));
    sched
        .request_manager()
        .enqueue(import_request(3, &prompt(20, 300), 4));
    sched
        .request_manager()
        .enqueue(recompute_request(4, &prompt(20, 400)));
    let moved = stall_delta(&registry, || prefill_only(&mut sched, &[2, 3, 4]));
    assert_eq!(moved, outcomes(&[("recompute/false", 1)]));
}

const WHOLE_SHED: &str = "max_disagg_whole_prefill_shed_total";

fn budgeted(tokens: usize) -> SchedulerConfig {
    let mut config = config(Some(DisaggRole::Import));
    config.disagg.whole_prefill_budget_tokens = tokens;
    config
}

/// Enqueue `req` and keep its stream to read how it ended.
fn tracked(sched: &mut Scheduler, req: Request) -> Arc<AsyncTokenStream> {
    let stream = req.stream.clone().expect("a streamed request");
    sched.request_manager().enqueue(req);
    stream
}

fn overloaded(stream: &AsyncTokenStream) -> bool {
    matches!(stream.error(), Some(StreamError::KvPressureOverloaded(_)))
}

#[tokio::test]
async fn a_request_served_whole_past_the_budget_is_shed() {
    let (_telemetry, registry) = registry();
    let mut sched = harness(budgeted(30));
    let (first, second) = (
        tracked(&mut sched, request(1, &prompt(20, 100), 4)),
        tracked(&mut sched, request(2, &prompt(20, 200), 4)),
    );
    let moved = delta(&registry, WHOLE_SHED, "source", || {
        let _ = sched.construct_batch();
    });
    assert_eq!(moved, outcomes(&[("served_whole", 1)]));
    assert!(first.error().is_none(), "the first fits the budget");
    assert!(overloaded(&second), "20 queued plus 20 passes 30");
    assert!(second.is_done());
}

#[tokio::test]
async fn a_prompt_longer_than_the_budget_is_served_when_none_is_queued() {
    let (_telemetry, registry) = registry();
    let mut sched = harness(budgeted(10));
    let stream = tracked(&mut sched, request(1, &prompt(20, 100), 4));
    let moved = delta(&registry, WHOLE_SHED, "source", || {
        let _ = sched.construct_batch();
    });
    assert_eq!(moved, BTreeMap::new());
    assert!(stream.error().is_none());
}

#[tokio::test]
async fn without_a_budget_whole_requests_are_never_shed() {
    let (_telemetry, registry) = registry();
    let mut sched = harness(config(Some(DisaggRole::Import)));
    let streams: Vec<_> = [(1, 100), (2, 200), (3, 300)]
        .into_iter()
        .map(|(id, base)| tracked(&mut sched, request(id, &prompt(20, base), 4)))
        .collect();
    let moved = delta(&registry, WHOLE_SHED, "source", || {
        let _ = sched.construct_batch();
    });
    assert_eq!(moved, BTreeMap::new());
    assert!(streams.iter().all(|stream| stream.error().is_none()));
}

/// A prefill running a chunk sits outside the queue and still counts.
#[tokio::test]
async fn a_prefill_running_a_chunk_counts_against_the_budget() {
    let (_telemetry, registry) = registry();
    let policy = DefaultSchedulingPolicy::new(DefaultSchedulingConfig {
        enable_chunked_prefill: true,
        prefill_token_budget: 16,
        ..DefaultSchedulingConfig::default()
    });
    let mut sched = harness_with(budgeted(60), 64, Some(policy));
    tracked(&mut sched, request(1, &prompt(64, 100), 4));
    let first = sched.construct_batch().expect("the first chunk");
    assert_eq!(ids(&first), vec![RequestId(1)]);
    let late = tracked(&mut sched, request(2, &prompt(20, 200), 4));
    let moved = delta(&registry, WHOLE_SHED, "source", || {
        let _ = sched.construct_batch();
    });
    assert_eq!(moved, outcomes(&[("served_whole", 1)]));
    assert!(
        overloaded(&late),
        "48 or more still to compute plus 20 passes 60"
    );
}

#[tokio::test]
async fn an_import_falling_back_past_the_budget_is_shed_not_prefilled() {
    let (_telemetry, registry) = registry();
    let mut sched = harness(budgeted(30));
    let whole = tracked(&mut sched, request(1, &prompt(20, 100), 4));
    let import = tracked(&mut sched, import_request(2, &prompt(20, 200), 4));
    let mut moved = BTreeMap::new();
    let imports = delta(
        &registry,
        "max_disagg_import_outcome_total",
        "outcome",
        || {
            moved = delta(&registry, WHOLE_SHED, "source", || {
                let _ = sched.construct_batch();
            });
        },
    );
    assert_eq!(moved, outcomes(&[("import_fallback", 1)]));
    assert_eq!(imports, outcomes(&[("shed", 1)]), "counted once, as shed");
    assert!(whole.error().is_none());
    assert!(
        overloaded(&import),
        "its local prefill would pass the budget"
    );
    assert!(import.is_done());

    let mut unbounded = harness(config(Some(DisaggRole::Import)));
    tracked(&mut unbounded, request(1, &prompt(20, 100), 4));
    let import = tracked(&mut unbounded, import_request(2, &prompt(20, 200), 4));
    let moved = delta(&registry, WHOLE_SHED, "source", || {
        let _ = unbounded.construct_batch();
    });
    assert_eq!(moved, BTreeMap::new());
    assert!(import.error().is_none(), "without a budget it falls back");
}

fn gauge(registry: &Registry, name: &str, tags: &[(&str, &str)]) -> Option<u64> {
    samples(registry, name, "", tags).remove("")
}

/// A grant on the unified pool claims no pages (the import claims its prompt
/// when its transfer starts), so it shows as a live reservation and nothing
/// used or unwritten; a seated prefill's pages show as used.
#[tokio::test]
async fn a_grant_reports_a_live_reservation_and_a_seated_row_its_pages() {
    let (_telemetry, registry) = registry();
    let mut sched = harness(config(Some(DisaggRole::Import)));
    reserve(&mut sched, 1, &prompt(40, 100), 4).unwrap();
    let leaf = [("replica", "0"), ("class", "0")];
    assert_eq!(
        gauge(
            &registry,
            "max_disagg_live_reservations",
            &[("replica", "0")]
        ),
        Some(1)
    );
    assert_eq!(
        gauge(&registry, "max_cache_replica_used_blocks", &leaf),
        Some(0)
    );
    assert_eq!(
        gauge(&registry, "max_cache_reserved_unwritten_pages", &leaf),
        Some(0)
    );

    sched
        .request_manager()
        .enqueue(request(2, &prompt(40, 300), 4));
    let batch = sched.construct_batch().expect("prefill");
    sched.advance(&run(batch));
    let _ = sched.construct_batch();
    let used = gauge(&registry, "max_cache_replica_used_blocks", &leaf).unwrap();
    assert!(used >= 3, "40 tokens of 16 hold three pages: {used}");
}

/// The headroom gauge sets the running rows' decode reserve aside, and the
/// row admission could not fit is held under `budget`.
#[tokio::test]
async fn admission_reports_its_headroom_and_the_row_it_could_not_fit() {
    let (_telemetry, registry) = registry();
    // 32 pages, 26 held by two decoders: a 100-token prompt (7 pages) and
    // the decoders' reserve do not fit.
    let mut sched = harness_with(config(Some(DisaggRole::Import)), 0, None);
    decoding(&mut sched, 1, 100, 200);
    decoding(&mut sched, 3, 1000, 200);
    let leaf = [("replica", "0"), ("class", "0")];

    sched
        .request_manager()
        .enqueue(request(2, &prompt(100, 3000), 40));
    let batch = sched.construct_batch().expect("the decoders run");
    let mut ran = ids(&batch);
    ran.sort_unstable();
    assert_eq!(ran, vec![RequestId(1), RequestId(3)]);
    let headroom = gauge(&registry, "max_cache_replica_budget_pages", &leaf).unwrap();
    assert!(headroom < 7, "less than the second prompt: {headroom}");
    assert_eq!(
        gauge(
            &registry,
            "max_scheduler_admission_held",
            &[("reason", "budget"), ("replica", "0")]
        ),
        Some(1)
    );
}

const GRANT_ENDS: &str = "max_disagg_reservation_terminal_total";
const GRANT_LIFETIME_COUNT: &str = "max_disagg_reservation_lifetime_milliseconds_count";

fn grant_ends(registry: &Registry, act: impl FnOnce()) -> BTreeMap<String, u64> {
    delta(registry, GRANT_ENDS, "outcome", act)
}

fn grant_lifetimes(registry: &Registry, outcome: &str) -> u64 {
    samples(registry, GRANT_LIFETIME_COUNT, "", &[("outcome", outcome)])
        .remove("")
        .unwrap_or(0)
}

/// Asks for a grant with `lease`, for tests that need it to expire.
fn reserve_for(sched: &mut Scheduler, id: u64, lease: Duration) -> ImportReservation {
    let mut reply =
        sched
            .request_manager()
            .reserve_kv_import(RequestId(id), prompt(20, 100), 4, lease, None);
    let _ = sched.construct_batch();
    reply
        .try_recv()
        .expect("reservation command processed")
        .expect("granted")
}

#[tokio::test]
async fn a_consumed_grant_ends_once_as_consumed() {
    let (_telemetry, registry) = registry();
    let mut sched = harness(config(Some(DisaggRole::Import)));
    let grant = reserve_for(&mut sched, 1, Duration::from_secs(30));
    let lifetimes = grant_lifetimes(&registry, "consumed");
    let ended = grant_ends(&registry, || {
        let (reply, mut done) = tokio::sync::oneshot::channel();
        sched.request_manager().consume_kv_import(
            import_request(1, &prompt(20, 100), 4),
            grant.token,
            reply,
        );
        let _ = sched.construct_batch();
        done.try_recv().expect("consume processed").expect("valid");
        let _ = sched.construct_batch();
    });
    assert_eq!(ended, outcomes(&[("consumed", 1)]));
    assert_eq!(grant_lifetimes(&registry, "consumed"), lifetimes + 1);
}

#[tokio::test]
async fn release_and_unused_retirement_end_as_released_and_a_second_release_adds_none() {
    let (_telemetry, registry) = registry();
    let mut sched = harness(config(Some(DisaggRole::Import)));
    let released = reserve_for(&mut sched, 1, Duration::from_secs(30));
    let retired = reserve_for(&mut sched, 2, Duration::from_secs(30));
    let ended = grant_ends(&registry, || {
        sched
            .request_manager()
            .release_kv_import(released.token.clone());
        let _ = sched.construct_batch();
        sched.request_manager().release_kv_import(released.token);
        let mut done = sched.request_manager().retire_kv_import(retired.token);
        let _ = sched.construct_batch();
        assert!(done.try_recv().expect("retire processed"));
    });
    assert_eq!(ended, outcomes(&[("released", 2)]));
}

#[tokio::test]
async fn an_expired_grant_ends_once_and_a_late_consume_adds_no_second_end() {
    let (_telemetry, registry) = registry();
    let mut sched = harness(config(Some(DisaggRole::Import)));
    let grant = reserve_for(&mut sched, 1, Duration::from_millis(1));
    std::thread::sleep(Duration::from_millis(10));
    let ended = grant_ends(&registry, || {
        let _ = sched.construct_batch();
        let (reply, mut done) = tokio::sync::oneshot::channel();
        sched.request_manager().consume_kv_import(
            import_request(1, &prompt(20, 100), 4),
            grant.token,
            reply,
        );
        let _ = sched.construct_batch();
        assert!(matches!(
            done.try_recv().expect("consume processed"),
            Err(EngineError::ImportReservationExpired)
        ));
    });
    assert_eq!(ended, outcomes(&[("expired", 1)]));
}

#[tokio::test]
async fn unconsumed_grants_report_a_count_and_the_oldest_age_then_drop() {
    let (_telemetry, registry) = registry();
    let mut sched = harness(config(Some(DisaggRole::Import)));
    let grant = reserve_for(&mut sched, 1, Duration::from_secs(30));
    reserve_for(&mut sched, 2, Duration::from_secs(30));
    std::thread::sleep(Duration::from_millis(20));
    let _ = sched.construct_batch();
    assert_eq!(
        gauge(&registry, "max_disagg_unconsumed_grants", &[]),
        Some(2)
    );
    let age = samples(
        &registry,
        "max_disagg_oldest_grant_age_milliseconds",
        "",
        &[],
    );
    assert!(
        age[""] >= 20,
        "age rises with no sample completing: {age:?}"
    );

    sched.request_manager().release_kv_import(grant.token);
    let _ = sched.construct_batch();
    assert_eq!(
        gauge(&registry, "max_disagg_unconsumed_grants", &[]),
        Some(1)
    );
}

#[tokio::test]
async fn pending_import_gauges_follow_a_grant_and_reset_when_it_ends() {
    let (_telemetry, registry) = registry();
    let mut sched = harness(config(Some(DisaggRole::Import)));
    let phase = |registry: &Registry, name: &str| {
        gauge(registry, name, &[("phase", "grant")]).expect("series")
    };
    let grant = reserve_for(&mut sched, 1, Duration::from_secs(30));
    std::thread::sleep(Duration::from_millis(20));
    let _ = sched.construct_batch();
    assert_eq!(phase(&registry, "max_disagg_pending_imports"), 1);
    assert_eq!(phase(&registry, "max_disagg_pending_import_tokens"), 19);
    assert!(
        phase(
            &registry,
            "max_disagg_pending_import_oldest_age_milliseconds"
        ) >= 20
    );
    assert_eq!(
        gauge(&registry, "max_disagg_reserved_import_seats", &[]),
        Some(1)
    );

    sched.request_manager().release_kv_import(grant.token);
    let _ = sched.construct_batch();
    assert_eq!(phase(&registry, "max_disagg_pending_imports"), 0);
    assert_eq!(phase(&registry, "max_disagg_pending_import_tokens"), 0);
    assert_eq!(
        phase(
            &registry,
            "max_disagg_pending_import_oldest_age_milliseconds"
        ),
        0
    );
    assert_eq!(
        gauge(&registry, "max_disagg_reserved_import_seats", &[]),
        Some(0)
    );
}
