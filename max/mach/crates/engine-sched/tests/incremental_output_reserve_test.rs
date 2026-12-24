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
//! Incremental output reserve for decode imports on the
//! unified KV pool: a grant is priced at its prompt and expected output
//! instead of its whole cap, a runtime downgrade returns it to `full`,
//! extend-OOM victims go cheapest to recompute first, and a recompute waiter
//! closes its replica after two seconds and fails at its deadline.

#![allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]

use std::{
    collections::HashMap,
    io::Write,
    sync::{Arc, Mutex},
    time::Duration,
};

use engine_core::{
    AsyncTokenStream, EngineError, SampledToken, StreamError,
    disagg::{DisaggConfig, DisaggRole, ImportOutputReserve, ImportRefusal, ImportReservation},
    pipeline_artifact::test_support::kv_layout,
    ready_batch::{ExecutionResult, ReadyBatch},
    request::{Request, RequestId},
};
use engine_kv::{LayoutBounds, UnifiedKvCache, pool::testing::TestSpec};
use engine_sched::{DefaultSchedulingConfig, DefaultSchedulingPolicy, Scheduler, SchedulerConfig};
use prometheus::Registry;
use smallvec::{SmallVec, smallvec};

const PAGE: usize = 16;

// The tests run on a Tokio runtime: with `otel` the meter provider's OTLP
// reader spawns its channel there.

fn registry() -> (engine_telemetry::test_scope::TestTelemetry, Registry) {
    let telemetry = engine_telemetry::test_scope::TestTelemetry::install();
    let registry = telemetry.registry().clone();
    (telemetry, registry)
}

/// The sum of `name`'s samples whose labels contain every one of `labels`.
fn sum(registry: &Registry, name: &str, labels: &[&str]) -> u64 {
    let mut buf = String::new();
    prometheus::TextEncoder::new()
        .encode_utf8(&registry.gather(), &mut buf)
        .unwrap();
    buf.lines()
        .filter(|l| !l.starts_with('#'))
        .filter_map(|l| l.rsplit_once(' '))
        .filter(|(k, _)| k.split('{').next() == Some(name) && labels.iter().all(|l| k.contains(l)))
        .map(|(_, v)| v.parse::<f64>().unwrap() as u64)
        .sum()
}

fn config(reserve: ImportOutputReserve, max_seq_len: usize) -> SchedulerConfig {
    SchedulerConfig {
        max_batch_size: 4,
        max_seq_len,
        enable_prefix_caching: true,
        disagg: DisaggConfig {
            role: Some(DisaggRole::Import),
            output_reserve: reserve,
            output_budget_tokens: 512,
            ..DisaggConfig::default()
        },
        ..SchedulerConfig::default()
    }
}

/// A scheduler over the smallest pool that boots `config`'s longest request
/// (`max_seq_len` / 16 + 16 pages).
fn wide(config: SchedulerConfig) -> Scheduler {
    let cache = UnifiedKvCache::for_scheduler_test(
        &kv_layout(PAGE, &[(4, None)]),
        &LayoutBounds::for_test(config.max_seq_len, config.max_batch_size),
        0,
    );
    Scheduler::for_test(config, Arc::new(cache), None, 32_000)
}

/// A scheduler over a six-page pool, 64-token context: three one-page
/// prompts decoding past their reserves run it out of pages.
fn tight(config: SchedulerConfig) -> Scheduler {
    let ts = TestSpec::new().full("kv", 1).max_seq_len(64).max_batch(4);
    let kv: Arc<UnifiedKvCache> = Arc::new(UnifiedKvCache::for_test(ts.spec(), ts.pool_bytes(6)));
    let policy = DefaultSchedulingPolicy::new(DefaultSchedulingConfig {
        prefill_token_budget: 2048,
        ..DefaultSchedulingConfig::default()
    });
    Scheduler::for_test(config, kv, Some(policy), 32_000)
}

fn tokens(n: usize, base: i64) -> Vec<i64> {
    (0..n).map(|t| base + i64::try_from(t).unwrap()).collect()
}

fn submit(
    sched: &mut Scheduler,
    streams: &mut HashMap<u64, Arc<AsyncTokenStream>>,
    id: u64,
    prompt: &[i64],
    max_new: usize,
) {
    let stream = Arc::new(AsyncTokenStream::new(RequestId(id)));
    streams.insert(id, Arc::clone(&stream));
    sched.request_manager().enqueue(Request {
        id: RequestId(id),
        prompt_tokens: prompt.iter().copied().collect(),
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

fn step(sched: &mut Scheduler) -> Option<ReadyBatch> {
    let batch = sched.construct_batch()?;
    sched.advance(&run(batch.clone()));
    Some(batch)
}

fn reserve(
    sched: &mut Scheduler,
    id: u64,
    prompt: usize,
    max_new: usize,
) -> Result<ImportReservation, EngineError> {
    let mut reply = sched.request_manager().reserve_kv_import(
        RequestId(id),
        tokens(prompt, 5000 + i64::try_from(id).unwrap() * 1000),
        max_new,
        Duration::from_secs(30),
        None,
    );
    let _ = sched.construct_batch();
    reply.try_recv().expect("reservation command processed")
}

/// Seats two 240-token decoders: 30 of the pool's 80 pages.
fn two_decoders(sched: &mut Scheduler, streams: &mut HashMap<u64, Arc<AsyncTokenStream>>) {
    submit(sched, streams, 1, &tokens(240, 100), 400);
    submit(sched, streams, 2, &tokens(240, 1000), 400);
    for _ in 0..2 {
        step(sched).expect("prefill");
    }
}

/// `full` prices a grant at its whole cap, `incremental` at its prompt and
/// expected output: with 50 pages free, 40 + 900 tokens (59 pages) is
/// refused and 40 + 512 (35 pages) is granted.
#[tokio::test]
async fn an_incremental_grant_is_priced_at_its_expected_output() {
    let (_telemetry, registry) = registry();
    let mut streams = HashMap::new();

    let mut full = wide(config(ImportOutputReserve::Full, 1024));
    two_decoders(&mut full, &mut streams);
    assert_eq!(
        reserve(&mut full, 10, 40, 900).err(),
        Some(EngineError::ImportCapacityExhausted(
            ImportRefusal::NoKvPages
        ))
    );

    let mut incremental = wide(config(ImportOutputReserve::Incremental, 1024));
    assert_eq!(
        sum(
            &registry,
            "max_disagg_output_reserve_mode",
            &["startup_mode=\"incremental\""]
        ),
        1
    );
    two_decoders(&mut incremental, &mut streams);
    reserve(&mut incremental, 10, 40, 900).expect("incremental grants it");
}

/// A runtime downgrade applies at the next construct: later grants are
/// priced at their cap again, and the mode gauge reports `full` beside the
/// startup mode.
#[tokio::test]
async fn a_downgrade_prices_later_grants_at_their_cap() {
    let (_telemetry, registry) = registry();
    let mut streams = HashMap::new();
    let mut sched = wide(config(ImportOutputReserve::Incremental, 1024));
    two_decoders(&mut sched, &mut streams);
    reserve(&mut sched, 10, 40, 900).expect("incremental grants it");
    let manager = sched.request_manager();
    manager.request_output_reserve_downgrade();
    assert!(manager.output_reserve_downgrade_pending());
    assert_eq!(
        reserve(&mut sched, 11, 40, 900).err(),
        Some(EngineError::ImportCapacityExhausted(
            ImportRefusal::NoKvBudget
        )),
        "priced at its cap while incrementally priced grants drain"
    );
    assert!(!manager.output_reserve_downgrade_pending());
    assert_eq!(
        sum(
            &registry,
            "max_disagg_output_reserve_mode",
            &["startup_mode=\"incremental\""]
        ),
        0
    );
}

/// `engine::kv_preempt` lines as JSON, captured from the current thread.
#[derive(Clone, Default)]
struct Lines(Arc<Mutex<Vec<u8>>>);

impl Write for Lines {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.0.lock().unwrap().extend_from_slice(buf);
        Ok(buf.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

fn first_victim(mut sched: Scheduler) -> u64 {
    // Other test threads share this process: with one dispatcher registered,
    // a callsite one of them hits first caches `never` for every thread. A
    // second, idle dispatcher makes tracing ask each (as in
    // `engine_core::test_logs`).
    static IDLE: std::sync::OnceLock<tracing::Dispatch> = std::sync::OnceLock::new();
    IDLE.get_or_init(|| tracing::Dispatch::new(tracing::subscriber::NoSubscriber::default()));
    let lines = Lines::default();
    let writer = lines.clone();
    let subscriber = tracing_subscriber::fmt()
        .json()
        .with_writer(move || writer.clone())
        .finish();
    let mut streams = HashMap::new();
    tracing::subscriber::with_default(subscriber, || {
        // Equal pages, different recompute costs: the head 16 tokens, the
        // middle 4, the youngest 12.
        submit(&mut sched, &mut streams, 1, &tokens(16, 100), 40);
        submit(&mut sched, &mut streams, 2, &tokens(4, 200), 40);
        submit(&mut sched, &mut streams, 3, &tokens(12, 300), 40);
        for _ in 0..60 {
            step(&mut sched);
            if sched.requests().total_preemptions() > 0 {
                break;
            }
        }
    });
    let text = String::from_utf8(lines.0.lock().unwrap().clone()).unwrap();
    text.lines()
        .filter_map(|l| serde_json::from_str::<serde_json::Value>(l).ok())
        .find(|v| v["fields"]["reason"] == "extend_oom_victim")
        .and_then(|v| v["fields"]["victim_id"].as_u64())
        .expect("the tight pool needs a victim")
}

/// `full` takes the youngest non-head row; `incremental` the one cheapest to
/// recompute, so a just-landed import (the costliest row) is the last
/// victim rather than the first.
#[tokio::test]
async fn incremental_victims_go_cheapest_to_recompute_first() {
    let (_telemetry, _registry) = registry();
    assert_eq!(
        first_victim(tight(config(ImportOutputReserve::Full, 64))),
        3
    );
    assert_eq!(
        first_victim(tight(config(ImportOutputReserve::Incremental, 64))),
        2
    );
}

/// A preempted row, `t` past its stamp: after 2 s it closes its replica (a
/// grant is refused `replica_closed`, a fresh row is held), and past
/// `--kv-recompute-wait-max-ms` it fails as `kv_recompute_deadline`.
#[tokio::test]
async fn a_recompute_waiter_closes_its_replica_then_fails_at_its_deadline() {
    let (_telemetry, registry) = registry();
    let mut sched = tight(config(ImportOutputReserve::Incremental, 64));
    let mut streams = HashMap::new();
    for id in 1..=3 {
        submit(
            &mut sched,
            &mut streams,
            id,
            &tokens(16, i64::try_from(id).unwrap() * 100),
            40,
        );
    }
    for _ in 0..60 {
        step(&mut sched);
        if sched.requests().total_preemptions() > 0 {
            break;
        }
    }
    let waiter = (1..=3)
        .find(|&id| {
            sched
                .requests()
                .get_queued(RequestId(id))
                .is_some_and(|r| r.preempted_at.is_some())
        })
        .expect("a preempted row waits");

    sched.backdate_recompute_wait_for_test(RequestId(waiter), Duration::from_secs(3));
    assert_eq!(
        reserve(&mut sched, 10, 8, 4).err(),
        Some(EngineError::ImportCapacityExhausted(
            ImportRefusal::ReplicaClosed
        ))
    );
    // The fresh row waits. The pool is past the KV rule's 90% while the
    // other rows decode, so the rule holds it before the closed replica can.
    submit(&mut sched, &mut streams, 4, &tokens(8, 900), 4);
    let batch = sched.construct_batch();
    assert!(batch.is_none_or(|b| b.sequences.iter().all(|s| s.id != RequestId(4))));

    let deadline = |r: &Registry| {
        sum(
            r,
            "max_stream_termination_count_total",
            &["reason=\"kv_recompute_deadline\""],
        )
    };
    let waits = |r: &Registry| {
        sum(
            r,
            "max_cache_recompute_wait_milliseconds_count",
            &["outcome=\"deadline\""],
        )
    };
    let (before, earlier) = (deadline(&registry), waits(&registry));
    sched.backdate_recompute_wait_for_test(RequestId(waiter), Duration::from_secs(200));
    let _ = sched.construct_batch();
    assert!(streams[&waiter].is_done());
    assert!(matches!(
        streams[&waiter].error(),
        Some(StreamError::KvAdmissionExhausted)
    ));
    assert_eq!(deadline(&registry), before + 1);
    assert_eq!(waits(&registry), earlier + 1);
}
