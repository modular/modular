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
//! The DISTINF-795 cold-versus-warm split, at the scheduling level.
//!
//! On the `ModuleV3` TP4 build a cold 13,375-token prefill and a prefix-cache
//! re-hit of the same prompt committed different greedy tokens from output
//! token 44, while reuse-versus-reuse stayed bitwise equal. The GPU evidence
//! pins the split to cold-versus-warm; these tests pin, on the CPU, what the
//! host-side step plan does in each run — over MiMo-V2.6-Flash's `ModuleV3`
//! cache geometry, whose two groups are the `Ladder512` split-K policy the
//! divergence was served with.
//!
//! What they assert:
//!
//! * The cold run chunks the prompt at the deployment's 8,192-token budget
//!   (8,192 + 5,183); the warm run restores 104 whole pages (13,312 tokens)
//!   and prefills only the 63-token tail — the exact step-shape split of the
//!   GPU session, with the tail step a different attention shape than the
//!   cold chunk that computed those tokens (`q_max` 63 against 5,183).
//! * Every decode step after the split — run past output token 44, where
//!   the GPU session's greedy streams split — carries byte-identical graph
//!   inputs: the whole `KvStepInputs` the executor wires into the graph,
//!   cache lengths, batch shape, LUT width and contents, row tables,
//!   workspace slots, real-row count, queued device ops and per-group
//!   dispatch records including the split-K partition count. So the flip
//!   cannot come from the host-side step plan. The claim covers the
//!   spec-off, non-verify steps these tests run: no verify-step plan is
//!   built here, and neither a capture key nor a grammar `token_mask` is
//!   recorded, so verify-step plans, capture-key selection and mask
//!   building stay unexercised. The only difference the executor sees is
//!   the KV values the differently-shaped tail step recomputed.
//! * No prompt reaches a zero-tail warm step: the prefix hit is capped at
//!   `(len - 1) / page` pages — a cap enforced at several layers (the
//!   manager's `admit_keys`, the unified scheduler's `unified_admit_one`,
//!   and the pool's `hit_pages_with`), so these tests pin the end-to-end
//!   behavior, not any single site — so even a page-aligned prompt
//!   recomputes its last 128 tokens. Parity is unreachable while that
//!   recompute runs at a shape no cold chunk used — true of both prompts
//!   pinned here, but a prompt of `n * CHUNK + r` tokens
//!   (`1 <= r <= PAGE`) recomputes its tail at exactly the cold run's
//!   final-chunk shape, so some prompt shapes do reach parity.

use std::sync::Arc;

use engine_core::{
    KvOp, LeafId, LeafLut, LeafRows, SampledToken,
    pipeline_artifact::{KVCache, KVCacheLayout, KVPoolGroup, test_support::mha},
    ready_batch::{ExecutionResult, ReadyBatch},
    request::{Request, RequestId},
};
use engine_kv::{LayoutBounds, UnifiedKvCache, test_util::TEST_SM_COUNT};
use engine_sched::{DefaultSchedulingConfig, DefaultSchedulingPolicy, Scheduler, SchedulerConfig};
use smallvec::smallvec;

/// Page size of the `MiMo` cache.
const PAGE: usize = 128;
/// The validation prompt: 104 whole pages plus a 63-token tail.
const PROMPT: usize = 13_375;
const HIT: usize = 13_312;
const TAIL: usize = PROMPT - HIT;
/// The deployment's chunked-prefill budget.
const CHUNK: usize = 8_192;
/// Tokens each run generates: prefill commits the first, and the decodes
/// must run past output token 44, where the GPU session's greedy streams
/// split, so the decode parity below covers the divergence regime instead
/// of stopping short of it.
const NEW_TOKENS: usize = 64;
/// Total `construct_batch` ticks `run` gives one request: a healthy run
/// finishes in ~75 ticks (65 forwards plus the empty-tick misses), so a
/// request that reaches the cap is a scheduler regression issuing batches
/// without retiring the row.
const TICK_CAP: usize = 192;

/// One forward's host-side plan: the rows the scheduler built and every
/// `KvStepInputs` field the executor wires into the graph.
struct Step {
    active: Vec<usize>,
    cached: Vec<usize>,
    prefilling: Vec<bool>,
    /// `KvStepInputs::cache_lengths`, one per row.
    cache_lengths: Vec<u32>,
    /// `[q_max_seq_len, max_cache_valid_len]` of the batch.
    max_lengths: [u32; 2],
    lut_width: u32,
    /// Per-leaf lookup tables, `[batch * lut_width]` row-major.
    luts: Vec<LeafLut>,
    /// Row-id tables of the recurrent and scratch leaves.
    rows: Vec<LeafRows>,
    /// Per-leaf dispatch records, leaf order: `[batch, q_max, num_partitions,
    /// max_cache_valid_len]`.
    dispatch: Vec<Vec<i64>>,
    /// Zero and copy ops the adapter queues, in execution order.
    ops: Vec<KvOp>,
    /// Real rows; the rest of the batch is padding.
    real_rows: usize,
}

impl Step {
    fn take(batch: &ReadyBatch, ops: Vec<KvOp>) -> Self {
        let step = batch.kv_step(0).expect("the unified manager attaches one");
        Self {
            active: batch
                .sequences
                .iter()
                .map(|s| s.active_tokens.len())
                .collect(),
            cached: batch
                .sequences
                .iter()
                .map(|s| s.cached_token_count)
                .collect(),
            prefilling: batch.sequences.iter().map(|s| s.is_prefilling).collect(),
            cache_lengths: step.cache_lengths.to_vec(),
            max_lengths: step.max_lengths,
            lut_width: step.lut_width,
            luts: step.luts.to_vec(),
            rows: step.rows.to_vec(),
            dispatch: step
                .per_group_dispatch
                .iter()
                .map(|record| record.fields.to_vec())
                .collect(),
            ops,
            real_rows: step.real_rows,
        }
    }

    /// The graph-input parity the module doc claims: the batch shape plus
    /// every `KvStepInputs` field, so a warm run that points a LUT entry at
    /// a different page, queues an op after the hit, or pads the batch
    /// differently fails here.
    fn assert_identical_graph_inputs(&self, warm: &Step) {
        self.assert_identical_graph_inputs_from(warm, usize::MAX);
    }

    /// [`Self::assert_identical_graph_inputs`] with LUT entries from page
    /// `fresh` on, the pages decode allocates and writes itself, left free
    /// to name any page, and a zeroing of such a page left out of the ops.
    fn assert_identical_graph_inputs_from(&self, warm: &Step, fresh: usize) {
        assert_eq!(self.active, warm.active);
        assert_eq!(self.cache_lengths, warm.cache_lengths);
        assert_eq!(self.max_lengths, warm.max_lengths);
        assert_eq!(self.lut_width, warm.lut_width);
        assert_eq!(self.luts.len(), warm.luts.len());
        let width = self.lut_width as usize;
        let written = |rows: &[u32]| -> Vec<u32> {
            rows.chunks(width)
                .flat_map(|row| row.iter().take(fresh).copied())
                .collect()
        };
        for (cold, warm) in self.luts.iter().zip(&warm.luts) {
            assert_eq!(cold.leaf, warm.leaf);
            assert_eq!(cold.rows.len(), warm.rows.len());
            assert_eq!(
                written(&cold.rows),
                written(&warm.rows),
                "leaf {:?}",
                cold.leaf
            );
        }
        assert_eq!(self.rows, warm.rows);
        assert_eq!(self.dispatch, warm.dispatch);
        let ops = |step: &Step| -> Vec<KvOp> {
            let fresh_page = |leaf: LeafId, page: u32| {
                step.luts.iter().any(|lut| {
                    lut.leaf == leaf
                        && lut
                            .rows
                            .chunks(width)
                            .any(|row| row.iter().skip(fresh).any(|&p| p == page))
                })
            };
            step.ops
                .iter()
                .filter(|op| !matches!(op, KvOp::Zero { leaf, page } if fresh_page(*leaf, *page)))
                .copied()
                .collect()
        };
        assert_eq!(ops(self), ops(warm));
        assert_eq!(self.real_rows, warm.real_rows);
    }

    fn prefill(&self) -> bool {
        self.prefilling.iter().any(|p| *p)
    }
}

/// MiMo-V2.6-Flash's `ModuleV3` cache at TP4, as its export records it: a
/// 128-key window over 39 layers of 8 KV heads, then 9 full-attention layers
/// of 4, each head a 192-wide key and a 128-wide value. The adapter writes a
/// two-plane bf16 row of half their width, 160, which pages alike.
fn mimo_layout() -> KVCacheLayout {
    let cache = |i: usize, num_layers: usize, n_kv_heads: usize, window: Option<usize>| {
        let mut cache = mha(&format!("g{i}"), num_layers);
        cache.n_kv_heads = n_kv_heads;
        cache.head_dim = 192;
        cache.v_head_dim = Some(128);
        cache.window_size = window;
        cache.slots_per_page = PAGE;
        let leaf = &mut cache.leaves[0];
        leaf.bytes_per_page = 2 * num_layers * PAGE * (n_kv_heads / 4) * 160 * 2;
        leaf.leaf_id = format!("g{i}.full");
        if let Some(w) = window {
            leaf.leaf_id = format!("g{i}.window");
            leaf.group = KVPoolGroup::SlidingWindow;
            leaf.window_size = Some(w);
        }
        KVCache::Mha(cache)
    };
    KVCacheLayout {
        page_size: PAGE,
        caches: vec![cache(0, 39, 8, Some(128)), cache(1, 9, 4, None)],
    }
}

fn scheduler() -> Scheduler {
    let config = SchedulerConfig {
        max_batch_size: 8,
        max_seq_len: 16_384,
        enable_prefix_caching: true,
        ..SchedulerConfig::default()
    };
    let bounds = LayoutBounds {
        n_devices: 4,
        prefix_caching: true,
        ..LayoutBounds::for_test(config.max_seq_len, config.max_batch_size)
    };
    let kv = UnifiedKvCache::from_layout(&mimo_layout(), &bounds, 4 << 30, TEST_SM_COUNT)
        .expect("the MiMo pool plans at TP4");
    // Both set to the step budget: the per-row chunk ceiling
    // (`ring_prefill_width`) otherwise defaults to 2,048 and caps the chunks
    // on its own.
    let policy = DefaultSchedulingPolicy::new(DefaultSchedulingConfig {
        prefill_token_budget: CHUNK,
        ring_prefill_width: CHUNK,
        ..DefaultSchedulingConfig::default()
    });
    Scheduler::for_test(config, Arc::new(kv), Some(policy), 151_675)
}

/// Submit `prompt_tokens` and run the request to completion, recording every
/// forward. The scheduler can answer a housekeeping tick with no batch right
/// after a submit, so the loop tolerates a few misses before giving up — and
/// `TICK_CAP` bounds the total ticks, so a request the scheduler never
/// retires fails the test instead of hanging it.
fn run(sched: &mut Scheduler, id: u64, prompt_tokens: usize) -> Vec<Step> {
    sched.enqueue(Request {
        id: RequestId(id),
        prompt_tokens: (0..i64::try_from(prompt_tokens).expect("prompt fits i64")).collect(),
        max_new_tokens: NEW_TOKENS,
        ..Request::default()
    });
    let mut steps = Vec::new();
    let mut misses = 0;
    for _ in 0..TICK_CAP {
        if misses >= 8 {
            break;
        }
        match sched.construct_batch() {
            Some(batch) => {
                misses = 0;
                let rows = batch.batch_size();
                steps.push(Step::take(&batch, sched.take_pending_kv_ops(0)));
                sched.advance(&ExecutionResult {
                    batch,
                    sampled_tokens: (0..rows).map(|_| smallvec![SampledToken::new(7)]).collect(),
                    ..ExecutionResult::default()
                });
            }
            None => misses += 1,
        }
    }
    assert!(
        misses >= 8,
        "request {id} did not retire within {TICK_CAP} ticks ({} steps recorded)",
        steps.len()
    );
    assert!(
        !steps.is_empty(),
        "request {id} never produced a batch in 8 ticks"
    );
    steps
}

fn rows(steps: &[Step], prefill: bool) -> Vec<(usize, usize)> {
    steps
        .iter()
        .filter(|s| s.prefill() == prefill)
        .map(|s| (s.active[0], s.cached[0]))
        .collect()
}

/// The decode steps of a run: what every forward after the prompt feeds the
/// graph when it generates.
fn decode(steps: &[Step]) -> Vec<&Step> {
    steps.iter().filter(|s| !s.prefill()).collect()
}

/// A cold two-chunk prefill against a warm re-hit of the same prompt: the
/// step plan splits exactly as the GPU validation recorded, and every
/// non-spec decode step — run past output token 44, where the GPU session's
/// greedy streams split — carries identical graph inputs, so the flip the
/// GPU run saw cannot come from anything the host-side step plan builds.
#[test]
fn the_rehit_tail_runs_one_step_and_decode_inputs_stay_identical() {
    let mut sched = scheduler();
    let cold = run(&mut sched, 1, PROMPT);
    let warm = run(&mut sched, 2, PROMPT);

    assert_eq!(
        rows(&cold, true),
        [(CHUNK, 0), (PROMPT - CHUNK, CHUNK)],
        "a 13,375-token prompt chunks at the 8,192-token budget"
    );
    assert_eq!(
        rows(&warm, true),
        [(TAIL, HIT)],
        "the re-hit restores 104 whole pages and prefills only the tail"
    );

    // The tail step is the shape split the divergence hypothesis names: same
    // batch size, same reach, a different query width than the cold chunk
    // that computed those tokens.
    let cold_tail = &cold
        .iter()
        .find(|s| s.prefill() && s.cached[0] == CHUNK)
        .expect("the second cold chunk");
    let warm_tail = &warm
        .iter()
        .find(|s| s.prefill() && s.cached[0] == HIT)
        .expect("the warm tail step");
    assert_ne!(
        cold_tail.max_lengths[0], warm_tail.max_lengths[0],
        "the cold chunk and the warm tail run at different query widths"
    );
    assert_eq!(cold_tail.max_lengths[1], warm_tail.max_lengths[1]);

    // Every decode step must wire the graph identically in both runs: every
    // `KvStepInputs` field — cache lengths, batch shape, LUT width and
    // contents, row tables, workspace slots, queued ops, real-row count —
    // plus the per-leaf dispatch records, split-K partition count included.
    let cold_decode = decode(&cold);
    let warm_decode = decode(&warm);
    assert_eq!(cold_decode.len(), warm_decode.len());
    assert_eq!(
        cold_decode.len(),
        NEW_TOKENS - 1,
        "prefill commits the first token, so the runs decode {} steps and \
         cover output token 44, where the GPU session split",
        NEW_TOKENS - 1
    );
    for (cold_step, warm_step) in cold_decode.iter().zip(&warm_decode) {
        cold_step.assert_identical_graph_inputs(warm_step);
    }

    // The records themselves: the sliding group's 128-token window holds it
    // at one partition however long the cache runs, and the full group's
    // `Ladder512` count is a function of the reach alone — 24 splits at a
    // 13,376-token reach on the test's 132 SMs — so both runs carry the same
    // counts at the same generation position.
    assert_eq!(
        cold_decode[0].dispatch.len(),
        2,
        "one record per KV group, sliding first"
    );
    assert_eq!(cold_decode[0].dispatch[0], vec![1, 1, 1, 13_376]);
    assert_eq!(cold_decode[0].dispatch[1], vec![1, 1, 24, 13_376]);
    assert_eq!(warm_decode[0].dispatch[0], vec![1, 1, 1, 13_376]);
    assert_eq!(warm_decode[0].dispatch[1], vec![1, 1, 24, 13_376]);
}

/// No prompt reaches a zero-tail warm step: the hit claim is capped at
/// `(len - 1) / page` pages (a multi-layer cap — see the module doc), so
/// a page-aligned prompt still recomputes its last page — one 128-token
/// step whose shape no cold chunk ran, so parity stays excluded for this
/// prompt, unlike the `n * CHUNK + r` shapes the module doc names.
#[test]
fn a_page_aligned_prompt_still_recomputes_its_last_page() {
    let prompt = 104 * PAGE;
    let mut sched = scheduler();
    let cold = run(&mut sched, 1, prompt);
    let warm = run(&mut sched, 2, prompt);

    assert_eq!(
        rows(&cold, true),
        [(CHUNK, 0), (prompt - CHUNK, CHUNK)],
        "the aligned prompt chunks the same way cold"
    );
    assert_eq!(
        rows(&warm, true),
        [(PAGE, prompt - PAGE)],
        "the hit caps one page short of the prompt and prefills that page"
    );
    let (cold_decode, warm_decode) = (decode(&cold), decode(&warm));
    assert_eq!(
        cold_decode.len(),
        warm_decode.len(),
        "the aligned prompt's runs decode the same number of steps"
    );
    assert_eq!(
        cold_decode.len(),
        NEW_TOKENS - 1,
        "prefill commits the first token, so a run decodes {} steps",
        NEW_TOKENS - 1
    );
    // The aligned prompt's decodes wire the graph identically too — the
    // full `KvStepInputs` comparison, LUT contents included up to the pages
    // decode writes: the warm run frees its recomputed last page, and
    // whether decode reuses it or zeroes a new one depends on where page ids
    // fall in a huge page.
    for (cold_step, warm_step) in cold_decode.iter().zip(&warm_decode) {
        cold_step.assert_identical_graph_inputs_from(warm_step, prompt / PAGE);
    }
}
