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
//! `sched.construct`'s detail phases: each region of batch construction
//! records. The one-level details never overlap, so their sum stays inside the
//! leaf and the remainder is time no detail covers; the snapshot's own
//! details nest inside it by dot depth, so they are checked against the
//! snapshot instead.

use std::sync::Arc;

use engine_core::{
    AsyncTokenStream, SampledToken,
    phase::{Kind, Phase, snapshot},
    ready_batch::{ExecutionResult, ReadyBatch},
    request::{Request, RequestId},
};
use engine_kv::{
    UnifiedKvCache,
    pool::testing::{TestSpec, gen_tokens},
};
use engine_sched::{DefaultSchedulingConfig, DefaultSchedulingPolicy, Scheduler, SchedulerConfig};
use smallvec::{SmallVec, smallvec};

const PAGE: u32 = 16;
const ROWS: u64 = 4;

fn scheduler() -> Scheduler {
    let ts = TestSpec::new()
        .page_size(PAGE)
        .full("kv", 1)
        .max_seq_len(512)
        .max_batch(u32::try_from(ROWS).expect("rows fit"));
    let kv = UnifiedKvCache::for_test(ts.spec(), ts.pool_bytes(256));
    let config = SchedulerConfig {
        max_batch_size: usize::try_from(ROWS).expect("rows fit"),
        max_seq_len: 512,
        enable_prefix_caching: true,
        ..SchedulerConfig::default()
    };
    let policy = DefaultSchedulingPolicy::new(DefaultSchedulingConfig::default());
    Scheduler::for_test(config, Arc::new(kv), Some(policy), 32_000)
}

fn execution(batch: ReadyBatch) -> ExecutionResult {
    let mut result = ExecutionResult {
        batch,
        sampled_tokens: SmallVec::new(),
        ..Default::default()
    };
    for seq in &result.batch.sequences {
        let mut v = SmallVec::new();
        v.push(SampledToken::new(1_000 + seq.id.0.cast_signed()));
        result.sampled_tokens.push(v);
    }
    result
}

/// The details on a plain prefill-then-decode path. `prefix_keys`,
/// `prefix_lookup` and `spec_drafts` depend on the policy and on spec decode.
const ALWAYS: [Phase; 15] = [
    Phase::SchedReservations,
    Phase::SchedIntake,
    Phase::SchedImportsPoll,
    Phase::SchedKvPoll,
    Phase::SchedSnapshot,
    Phase::SchedPrefixRefresh,
    Phase::SchedDpBind,
    Phase::SchedTierPrefetch,
    Phase::SchedPrefillStages,
    Phase::SchedPolicy,
    Phase::SchedClaim,
    Phase::SchedDecodeRows,
    Phase::SchedInputs,
    Phase::SchedTelemetry,
    Phase::SchedKvSteps,
];

#[test]
fn construct_details_record_and_stay_inside_the_construct_leaf() {
    let _telemetry = engine_telemetry::test_scope::TestTelemetry::install();
    let mut sched = scheduler();
    let mut streams = Vec::new();
    for id in 1..=ROWS {
        let stream = Arc::new(AsyncTokenStream::new(RequestId(id)));
        streams.push(Arc::clone(&stream));
        sched.request_manager().enqueue(Request {
            id: RequestId(id),
            prompt_tokens: gen_tokens(id, 100).into_iter().map(i64::from).collect(),
            max_new_tokens: 64,
            eos_token_ids: smallvec![],
            stream: Some(stream),
            ..Request::default()
        });
    }
    for _ in 0..32 {
        let Some(batch) = sched.construct_batch() else {
            break;
        };
        sched.advance(&execution(batch));
        for s in &streams {
            drop(s.drain_all());
        }
    }

    let phases = snapshot();
    let get = |p: Phase| phases.iter().find(|a| a.phase == p);
    let construct = get(Phase::SchedConstruct).expect("batches were constructed");
    for p in ALWAYS {
        let a = get(p).unwrap_or_else(|| panic!("{p} recorded nothing"));
        assert!(
            a.count <= construct.count,
            "{p} ran {} times in {} constructs",
            a.count,
            construct.count
        );
    }
    // Only the one-level details roll up into the leaf: the snapshot's own
    // details nest inside it by dot depth, so adding them here would count
    // their time twice.
    let details: u64 = phases
        .iter()
        .filter(|a| {
            a.phase.kind() == Kind::Detail && a.phase.parent_id() == Some("sched.construct")
        })
        .map(|a| a.total_ns)
        .sum();
    assert!(
        details <= construct.total_ns,
        "the construct details sum to {details} ns against {} ns of construct: two of them \
         overlap",
        construct.total_ns
    );
    let snapshot_total = get(Phase::SchedSnapshot)
        .expect("snapshot recorded")
        .total_ns;
    let snapshot_children: u64 = phases
        .iter()
        .filter(|a| {
            a.phase.kind() == Kind::Detail
                && a.phase.parent_id() == Some("sched.construct.snapshot")
        })
        .map(|a| a.total_ns)
        .sum();
    assert!(
        snapshot_children <= snapshot_total,
        "the snapshot details sum to {snapshot_children} ns against {snapshot_total} ns of \
         snapshot: two of them overlap",
    );
}
