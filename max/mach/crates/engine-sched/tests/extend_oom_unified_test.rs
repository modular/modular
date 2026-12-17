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
//! Main's change P (#104110) on the unified KV pool: extend-OOM victims come
//! only from the extender's replica, a released row's pages stay leased only
//! while an unretired step reads it, a row that cannot grow while leases are
//! outstanding is held instead of taking another victim, and the decisions'
//! signals (`victim_kind`, `kv_release`, `kv_holds`, `recompute_wait`,
//! `cancelled_before_first_token`) and `engine::kv_preempt` fields are main's.
//!
//! The registry is process-global, so every test holds [`SERIAL`] and asserts
//! the change it made.

#![allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]

use std::{
    collections::{BTreeMap, HashMap, HashSet},
    io::Write,
    sync::{Arc, Mutex, MutexGuard, PoisonError},
};

use engine_core::{
    AsyncTokenStream, Config, KVCacheConfig, ModelParams, SampledToken,
    ready_batch::{ExecutionResult, ReadyBatch},
    request::{Request, RequestId},
};
use engine_kv::{
    UnifiedKvCache,
    pool::testing::{TestSpec, family_prompt},
};
use engine_sched::{DefaultSchedulingConfig, DefaultSchedulingPolicy, Scheduler};
use prometheus::Registry;
use smallvec::{SmallVec, smallvec};

const PAGE: usize = 16;

static SERIAL: Mutex<()> = Mutex::new(());

// The tests run on a Tokio runtime: with `otel` the meter provider's OTLP
// reader spawns its channel there.

fn registry() -> (MutexGuard<'static, ()>, Registry) {
    let serial = SERIAL.lock().unwrap_or_else(PoisonError::into_inner);
    (
        serial,
        engine_telemetry::prometheus::install_meter_provider().unwrap(),
    )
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

fn model(dp: u32) -> ModelParams {
    ModelParams {
        name: "test/unified".into(),
        data_parallel: dp as usize,
        kv_cache_configs: smallvec![KVCacheConfig {
            num_layers: 2,
            num_kv_heads: 2,
            head_dim: 16,
            ..Default::default()
        }],
        page_size: PAGE,
        vocab_size: 1000,
        ..Default::default()
    }
}

struct Rig {
    sched: Scheduler,
    streams: HashMap<u64, Arc<AsyncTokenStream>>,
}

/// A scheduler over a unified pool of `pages` pages per replica.
fn build(max_batch: u32, pages: u64, dp: u32) -> Rig {
    let ts = TestSpec::new()
        .full("kv", 1)
        .max_seq_len(64)
        .max_batch(max_batch);
    let mut spec = ts.spec();
    spec.dp_degree = dp;
    let kv: Arc<UnifiedKvCache> = Arc::new(UnifiedKvCache::for_test(spec, ts.pool_bytes(pages)));
    let config = Config {
        max_batch_size: (max_batch * dp) as usize,
        max_seq_len: 64,
        enable_prefix_caching: true,
        device_ordinals: (0..dp as usize).collect(),
        ..Config::default()
    };
    let policy = DefaultSchedulingPolicy::new(DefaultSchedulingConfig {
        prefill_token_budget: 2048,
        ..DefaultSchedulingConfig::default()
    });
    Rig {
        sched: Scheduler::new(config, &model(dp), kv, Some(policy)),
        streams: HashMap::new(),
    }
}

impl Rig {
    fn submit(&mut self, id: u64, pages: usize, max_new: usize) {
        let tokens: Vec<i64> = family_prompt(id, 0, id, pages * PAGE)
            .into_iter()
            .map(i64::from)
            .collect();
        let stream = Arc::new(AsyncTokenStream::new(RequestId(id)));
        self.streams.insert(id, Arc::clone(&stream));
        self.sched.enqueue(Request {
            id: RequestId(id),
            prompt_tokens: tokens.into_iter().collect(),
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

    fn step(&mut self) -> Option<ReadyBatch> {
        let batch = self.sched.construct_batch()?;
        self.sched.advance(&Self::run(batch.clone()));
        Some(batch)
    }

    fn drain(&mut self, limit: usize) {
        for _ in 0..limit {
            if self.step().is_none() && !self.sched.has_work() {
                return;
            }
        }
        panic!("did not finish in {limit} steps");
    }

    /// The overlap loop: construct before the previous launch retires.
    fn drain_overlap(&mut self, limit: usize) {
        self.sched.set_overlap_active(true);
        let mut prev: Option<ReadyBatch> = None;
        for _ in 0..limit {
            match self.sched.construct_batch() {
                Some(batch) => {
                    if batch.sequences.iter().any(|s| s.is_prefilling)
                        && let Some(p) = prev.take()
                    {
                        self.sched.advance(&Self::run(p));
                    }
                    if let Some(p) = prev.replace(batch) {
                        self.sched.advance(&Self::run(p));
                        self.sched.flush_overlap_deferred_releases();
                    }
                }
                None => match prev.take() {
                    Some(p) => {
                        self.sched.advance(&Self::run(p));
                        self.sched.flush_overlap_deferred_releases();
                    }
                    None if !self.sched.has_work() => return,
                    None => {}
                },
            }
        }
        panic!("did not finish in {limit} steps");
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

fn kv_preempt_lines(act: impl FnOnce()) -> Vec<serde_json::Value> {
    let lines = Lines::default();
    let writer = lines.clone();
    let subscriber = tracing_subscriber::fmt()
        .json()
        .with_max_level(tracing::Level::DEBUG)
        .with_writer(move || writer.clone())
        .finish();
    tracing::subscriber::with_default(subscriber, act);
    let text = String::from_utf8(lines.0.lock().unwrap().clone()).unwrap();
    text.lines()
        .filter_map(|l| serde_json::from_str::<serde_json::Value>(l).ok())
        .filter(|v| v["target"] == "engine::kv_preempt")
        .collect()
}

/// A tight pool forces extend-OOM victims on both replicas; every victim is
/// on its extender's replica, and its `victim_kind` says whether it lost its
/// KV before.
#[tokio::test]
async fn extend_oom_victims_stay_on_the_extenders_replica() {
    let (_serial, registry) = registry();
    let mut rig = build(4, 6, 2);
    for id in 1..=6 {
        rig.submit(id, 1, 40);
    }
    let before = sum(
        &registry,
        "max_cache_extend_oom_count_total",
        "extend_oom_victim",
    );
    let lines = kv_preempt_lines(|| rig.drain(2000));
    rig.all_done();
    let victims: Vec<&serde_json::Value> = lines
        .iter()
        .filter(|l| l["fields"]["reason"] == "extend_oom_victim")
        .collect();
    assert!(
        !victims.is_empty(),
        "the pool is tight enough to need victims"
    );
    let mut preempted = HashSet::new();
    for line in &victims {
        let f = &line["fields"];
        assert_eq!(f["replica"], f["extender_replica"], "{line}");
        assert_eq!(f["decision"], "victim");
        let victim = f["victim_id"].as_u64().unwrap();
        let expected = if preempted.contains(&victim) {
            "recompute"
        } else {
            "local"
        };
        assert_eq!(f["victim_kind"], expected, "{line}");
        preempted.insert(victim);
    }
    assert_eq!(
        sum(
            &registry,
            "max_cache_extend_oom_count_total",
            "extend_oom_victim"
        ) - before,
        victims.len() as u64,
        "each victim line is counted once"
    );
}

/// Without overlap nothing is in flight at a release, so every release frees
/// at once; under overlap a row that ends while its next step is launched is
/// leased until that step retires.
#[tokio::test]
async fn a_release_leases_only_rows_an_unretired_step_reads() {
    let (_serial, registry) = registry();
    let path = |p: &str| {
        sum(
            &registry,
            "max_cache_kv_release_total",
            &format!("path=\"{p}\""),
        )
    };

    let mut sync = build(4, 40, 1);
    for id in 1..=3 {
        sync.submit(id, 2, 6);
    }
    let (leased, immediate) = (path("leased"), path("immediate"));
    sync.drain(200);
    sync.all_done();
    assert_eq!(path("leased"), leased, "nothing is in flight off overlap");
    assert!(path("immediate") > immediate);

    let mut overlap = build(4, 40, 1);
    for id in 1..=3 {
        overlap.submit(id, 2, 6);
    }
    let leased = path("leased");
    overlap.drain_overlap(200);
    overlap.all_done();
    assert!(
        path("leased") > leased,
        "a row ending under its launched next step is leased"
    );
}

/// Under overlap a tight pool runs out of pages while released rows' leases
/// are outstanding: the extender is held (`kv_holds{outcome="claimed"}`)
/// rather than cascading through victims, and every request completes.
#[tokio::test]
async fn an_extender_waits_for_outstanding_leases_instead_of_another_victim() {
    let (_serial, registry) = registry();
    let mut rig = build(4, 6, 1);
    for id in 1..=4 {
        rig.submit(id, 1, 40);
    }
    let holds = sum(&registry, "max_cache_kv_holds_total", "claimed");
    rig.drain_overlap(4000);
    rig.all_done();
    assert!(sum(&registry, "max_cache_kv_holds_total", "claimed") > holds);
}

/// A preempted row's wait ends `admitted` at its re-admission, and
/// `cancelled` when its client cancels it in the queue; a request cancelled
/// before its first token counts under its origin.
#[tokio::test]
async fn recompute_waits_and_early_cancels_report_how_they_ended() {
    let (_serial, registry) = registry();
    let waits = |outcome: &str| {
        sum(
            &registry,
            "max_cache_recompute_wait_milliseconds_count",
            &format!("outcome=\"{outcome}\""),
        )
    };
    let early = || {
        sum(
            &registry,
            "max_request_cancelled_before_first_token_total",
            "origin=\"local\"",
        )
    };

    let mut rig = build(4, 6, 1);
    for id in 1..=3 {
        rig.submit(id, 1, 40);
    }
    let admitted = waits("admitted");
    rig.drain(2000);
    rig.all_done();
    assert!(
        rig.sched.total_preemptions() > 0 && waits("admitted") > admitted,
        "a preempted row's re-admission ends its wait"
    );

    let mut rig = build(4, 6, 1);
    for id in 1..=3 {
        rig.submit(id, 1, 40);
    }
    for _ in 0..200 {
        rig.step().expect("a batch");
        if rig.sched.total_preemptions() > 0 {
            break;
        }
    }
    let seated = rig.sched.kv_seated_for_test();
    let waiter = (1..=3)
        .find(|&id| !seated.contains(&RequestId(id)) && !rig.streams[&id].is_done())
        .expect("a preempted request waits in the queue");
    let (cancelled, before) = (waits("cancelled"), early());
    rig.sched
        .request_manager()
        .enqueue_cancel(RequestId(waiter));
    rig.sched.process_cancellations();
    assert_eq!(waits("cancelled"), cancelled + 1);
    assert_eq!(early(), before, "the waiter had streamed tokens");

    rig.submit(4, 1, 4);
    rig.sched.request_manager().enqueue_cancel(RequestId(4));
    rig.sched.process_cancellations();
    assert_eq!(early(), before + 1, "cancelled before its first token");
}
