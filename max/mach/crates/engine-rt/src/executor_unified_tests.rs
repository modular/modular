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
//! The executor built over the unified KV cache (`Executor::with_unified_kv`):
//! step ops run on the compute stream before the forward, and a batch without
//! its KV step inputs is refused.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss
)]

use engine_core::{
    BatchRow, BatchView, Executor as _, KvAdmit, ReadyBatch, RequestId, SampledToken, Sampler,
    StepPhase, TensorMapHandle, capi_handle::ModelHandle, ready_batch::SequenceInfo,
    test_util::FakeBridge,
};
use smallvec::{SmallVec, smallvec};

use super::*;
use crate::kv_leaves::test_models::{PAGE, Shape, config, model, unified_for};

struct NullSampler;

impl Sampler for NullSampler {
    fn sample(
        &mut self,
        _: &mut dyn RuntimeBridge,
        _: &mut TensorMapHandle,
        batch: &ReadyBatch,
    ) -> SmallVec<[SampledToken; 32]> {
        batch
            .sequences
            .iter()
            .map(|_| SampledToken::unusable())
            .collect()
    }
}

/// Run `execute`, which reaches `FakeBridge::execute_model` (the fake has no
/// forward and panics there). Everything before the forward has run by then,
/// which is what these tests look at.
fn run_to_the_forward(r: &mut Rig, b: ReadyBatch) {
    let Rig { ex, rt, .. } = r;
    let out = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _ = ex.execute(rt, b);
    }));
    let err = out.expect_err("the fake bridge has no forward");
    let msg = err
        .downcast_ref::<String>()
        .cloned()
        .or_else(|| err.downcast_ref::<&str>().map(|s| (*s).to_owned()))
        .unwrap_or_default();
    assert!(msg.contains("FakeBridge::execute_model"), "{msg}");
}

struct Rig {
    ex: Executor,
    rt: FakeBridge,
    kv: UnifiedKv,
}

fn rig() -> Rig {
    let shape = Shape::default();
    let (cfg, model) = (config(shape), model(shape));
    rig_for_model(&cfg, &model)
}

fn rig_for_model(cfg: &engine_core::Config, model: &engine_core::ModelParams) -> Rig {
    let (kv, mut rt) = unified_for(cfg, model, 256 << 20);
    let mut ex = Executor::new(cfg, model).with_unified_kv(kv.clone());
    ex.input_map = Some(PersistentInputMap::new(cfg, model, &mut rt, &kv, None));
    ex.sampler = Some(Box::new(NullSampler));
    Rig { ex, rt, kv }
}

fn batch(rig: &Rig, with_steps: bool) -> ReadyBatch {
    let len = 2 * PAGE;
    let tokens = vec![0u32; len];
    rig.kv
        .cache()
        .admit(&KvAdmit {
            id: RequestId(1),
            tokens: &tokens,
            media: &[],
            through: len as u32,
            replica: 0,
            tier: None,
            hint: None,
        })
        .expect("admit");
    rig.kv
        .cache()
        .grow(RequestId(1), len as u32, 0)
        .expect("grow");
    let step = rig.kv.cache().build_step(&BatchView {
        forward: 1,
        rows: &[BatchRow {
            id: RequestId(1),
            cache_len: len as u32 - 1,
            query_len: 1,
            phase: StepPhase::Decode,
            speculative: false,
            discarded_tail: 0,
        }],
        pad_to: 1,
        decode_width: 1,
    });
    let mut b = ReadyBatch {
        tokens: smallvec![0],
        row_offsets: smallvec![0, 1],
        ..ReadyBatch::default()
    };
    b.sequences.push(SequenceInfo {
        id: RequestId(1),
        active_tokens: smallvec![0],
        cached_token_count: len - 1,
        ..SequenceInfo::default()
    });
    if with_steps {
        b.attach_kv_steps([step], rig.kv.bindings());
    }
    b
}

#[test]
fn an_idle_step_runs_the_null_forward() {
    let mut r = rig();
    r.ex.config.spec.enabled = false;
    r.ex.config.spec.k = 0;
    let out = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        r.ex.idle_step(&mut r.rt);
    }));
    let err = out.expect_err("the fake bridge has no forward");
    let msg = err
        .downcast_ref::<String>()
        .cloned()
        .or_else(|| err.downcast_ref::<&str>().map(|s| (*s).to_owned()))
        .unwrap_or_default();
    assert!(msg.contains("FakeBridge::execute_model"), "{msg}");
}

#[test]
fn an_idle_step_carries_a_row_for_every_data_parallel_replica() {
    let shape = Shape::default();
    let mut cfg = config(shape);
    cfg.device_ordinals = (0..8).collect();
    let mut model =
        engine_core::model_registry::params_for_id("modular/MiniMax-M3.1-preview-ep8-dp8")
            .expect("registered");
    model.data_parallel = 2;
    let (kv, _rt) = unified_for(&cfg, &model, 256 << 20);
    assert_eq!(kv.replicas(), 2);
    let counts = vec![1; kv.replicas()];
    let batch = crate::unified_warmup::null_probe(&kv, &counts, 0, 0, false);
    assert_eq!(batch.data_parallel_splits.as_slice(), [0, 1, 2]);
}

/// The deployment an idle step lands in: a spec boot over the unified KV,
/// the live cost feed armed, an adapter that accepts and replays.
fn idle_timing_rig() -> Rig {
    let shape = Shape::default();
    let mut cfg = config(shape);
    cfg.spec.enabled = true;
    cfg.spec.k = 3;
    cfg.spec.adaptive_widths = Some(vec![1, 3]);
    let model = model(shape);
    let mut r = rig_for_model(&cfg, &model);
    r.ex.set_max_spec_executor(tests::AcceptingSpec);
    tests::seed_timed_cost(&mut r.ex);
    r.ex.arm_live_cost_feed(&mut r.rt);
    r
}

/// A real verify step's batch: `rows` decode rows that verify `k` drafts.
fn real_verify_batch(rows: usize, k: usize) -> ReadyBatch {
    let mut b = ReadyBatch {
        spec_plan: SpecStepPlan::Verify { k },
        ..Default::default()
    };
    for i in 0..rows {
        b.sequences.push(SequenceInfo {
            id: RequestId(i as u64 + 1),
            active_tokens: smallvec![1],
            ..SequenceInfo::default()
        });
    }
    let drafts = (0..rows).map(|_| smallvec![0_i64; k]).collect();
    b.set_spec_draft_tokens(drafts, k)
        .expect("one row of drafts per row");
    b
}

/// An idle step between two real verify steps leaves the live cost feed
/// alone: it polls and brackets nothing, so the real pair waits for the
/// next real step's poll, and no inert sample lands on a real step's
/// result.
#[test]
fn an_idle_step_skips_the_step_timing_feed() {
    let mut r = idle_timing_rig();
    let first = r.ex.run_fused_step(real_verify_batch(2, 3), 3, &mut r.rt);
    assert!(
        first.step_timing.is_none(),
        "the first step's own result carries no observation yet"
    );

    // The idle step runs while the real step's events are still in flight.
    r.rt.set_events_not_ready();
    assert!(r.ex.idle_step(&mut r.rt), "the rig serves the idle step");
    r.rt.set_events_ready();

    r.rt.set_next_event_elapsed_ms(5.0);
    let second = r.ex.run_fused_step(real_verify_batch(2, 3), 3, &mut r.rt);
    let timing = second
        .step_timing
        .expect("the first real step's observation survived the idle step");
    assert_eq!(timing.width, 3, "the real step's plan width");
    assert_eq!(
        timing.rows, 2,
        "the real step's rows, not the null probe's single row"
    );
    assert!(timing.captured, "the adapter replayed");
    assert!(
        (timing.seconds - 0.005).abs() < 1e-9,
        "the scripted elapsed"
    );

    let third = r.ex.run_fused_step(real_verify_batch(2, 3), 3, &mut r.rt);
    assert!(
        third.step_timing.is_none(),
        "the stride left the second real step untimed"
    );
}

#[test]
fn step_ops_run_on_the_compute_stream_before_the_forward() {
    let mut r = rig();
    let b = batch(&r, true);
    let ops = r.kv.pending_ops(0);
    assert!(
        !ops.is_empty(),
        "admitting a recurrent request queues zeros"
    );
    run_to_the_forward(&mut r, b);
    let zeros = r.rt.zero_tensor_range_calls();
    assert_eq!(zeros.len(), ops.len(), "every queued op ran once");
    // The recurrent leaves' pages are what got zeroed, at their page size.
    let page_bytes: Vec<usize> = [
        crate::kv_leaves::RowLeaf::Conv,
        crate::kv_leaves::RowLeaf::State,
    ]
    .iter()
    .map(|r_| r.kv.row_binding(*r_).unwrap().page_bytes as usize)
    .collect();
    for z in &zeros {
        assert!(page_bytes.contains(&z.byte_len), "{z:?}");
    }
}

/// A prestaged step's ops run once, before the forward's launch: the
/// prestage takes them from the cache, so `execute` enqueues none again.
#[test]
fn prestaged_step_ops_run_once_ahead_of_the_launch() {
    let mut r = rig();
    let mut b = batch(&r, true);
    let ops = r.kv.pending_ops(0).len();
    assert!(ops > 0, "admitting a recurrent request queues zeros");
    r.ex.prestage_kv_ops(&mut r.rt, &mut b);
    assert_eq!(
        r.rt.zero_tensor_range_calls().len(),
        ops,
        "the prestage ran them"
    );
    assert!(!r.kv.has_pending_ops(), "and took them off the cache");
    run_to_the_forward(&mut r, b);
    assert_eq!(
        r.rt.zero_tensor_range_calls().len(),
        ops,
        "the launch enqueued none of them again"
    );
}

/// The steps of `b` padded to `rows`, as a replay of a captured shape pads
/// them: the padded copies carry only tables.
fn padded_steps(
    b: &ReadyBatch,
    rows: usize,
    kv: &UnifiedKv,
) -> Vec<std::sync::Arc<engine_core::KvStepInputs>> {
    (b.kv_steps.iter())
        .map(|step| {
            let padded = crate::kv_leaves::pad_step_without_luts(step, rows, kv.bindings());
            std::sync::Arc::new(padded)
        })
        .collect()
}

/// A launch that holds only the padded form of a step still runs the ops the
/// real step owes: they stay with the cache, not on the step, so padding (or
/// any other rebuild) cannot drop them (DISTINF-900).
#[test]
fn a_padded_step_runs_the_ops_its_real_step_owes() {
    let mut r = rig();
    let b = batch(&r, true);
    let owed = r.kv.pending_ops(0).len();
    assert!(owed > 0, "admitting a recurrent request queues zeros");
    r.kv.apply_step_ops(&mut r.rt, &padded_steps(&b, 4, &r.kv));
    assert_eq!(r.rt.zero_tensor_range_calls().len(), owed);
    assert!(!r.kv.has_pending_ops());
}

/// DISTINF-900's trigger: after a prefix-cache reset the next request takes
/// recycled pages, which hold the previous request's bytes. A replay that
/// launches its step padded must still zero them before the forward.
#[test]
fn a_padded_replay_after_a_prefix_cache_reset_zeroes_the_recycled_pages() {
    let mut r = rig();
    let first = batch(&r, true);
    r.kv.apply_step_ops(&mut r.rt, &first.kv_steps);
    drop(
        r.kv.cache()
            .release(RequestId(1), engine_core::KvRelease::Finish),
    );
    let _ = r.kv.cache().reset_prefix_cache();
    let before = r.rt.zero_tensor_range_calls().len();
    let again = batch(&r, true);
    let owed = r.kv.pending_ops(0);
    assert!(
        owed.iter()
            .any(|op| matches!(op, engine_core::KvOp::Zero { .. })),
        "the recycled pages owe zeros: {owed:?}"
    );
    r.kv.apply_step_ops(&mut r.rt, &padded_steps(&again, 4, &r.kv));
    assert!(r.rt.zero_tensor_range_calls().len() > before);
    assert!(!r.kv.has_pending_ops());
}

#[test]
#[should_panic(expected = "needs the batch's KV step inputs")]
fn a_batch_without_kv_steps_is_refused() {
    let mut r = rig();
    let b = batch(&r, false);
    let _ = r.ex.execute(&mut r.rt, b);
}

// ---- Plain overlap launch and retire ----------------------------------------

mod plain_overlap_wiring {
    use engine_core::{
        AsyncExecToken, Dtype, LaunchedBatch, OverlapError, test_util::FakeTensorMeta,
    };

    use super::*;
    use crate::{
        step_chain::ChainStep,
        unified_test_rig::{POOL, Rig as UnifiedRig, Row},
    };

    /// The sampler output tensor each launch reads its tokens from.
    const TOKENS: u32 = 9_000;

    /// A sampler that chains off the forward's known logits output.
    struct ChainSampler {
        model: ModelHandle,
        inputs: TensorMapHandle,
    }

    // SAFETY: the tests drive these inert sentinel handles on one thread.
    unsafe impl Sync for ChainSampler {}

    impl Sampler for ChainSampler {
        fn sample(
            &mut self,
            _: &mut dyn RuntimeBridge,
            _: &mut TensorMapHandle,
            _: &ReadyBatch,
        ) -> SmallVec<[SampledToken; 32]> {
            unreachable!("every step here rides a chain or panics before sampling")
        }

        fn dispatch_async_from(
            &mut self,
            rt: &mut dyn RuntimeBridge,
            _: &mut TensorMapHandle,
            _: &ReadyBatch,
        ) -> Option<AsyncExecToken> {
            Some(rt.execute_model_async_with(&self.model, &mut self.inputs))
        }
    }

    /// The legacy executor with its plain chains loaded, over a unified cache
    /// on a bridge that records each forward.
    fn overlapped() -> (Executor, UnifiedRig) {
        let shape = Shape::default();
        let cfg = Config {
            overlap_enabled: true,
            overlap_realize_inplace_mef_path: "/fake/realize-inplace".into(),
            enable_graph_capture: false,
            sampler_source: engine_core::SamplerSource::Mef("/fake/sampler".into()),
            ..config(shape)
        };
        let model = model(shape);
        let mut rig = UnifiedRig::of_on(
            &cfg,
            &model,
            POOL,
            FakeBridge::new().with_execute_recording(),
        );
        let mut ex = Executor::new(&cfg, &model).with_unified_kv(rig.kv.clone());
        ex.input_map = Some(PersistentInputMap::new(
            &cfg,
            &model,
            &mut rig.rt,
            &rig.kv,
            None,
        ));
        ex.sampler = Some(Box::new(ChainSampler {
            model: ModelHandle::test_sentinel(8),
            inputs: TensorMapHandle::test_sentinel(2),
        }));
        ex.overlap = OverlapGpuState::new(&cfg, &mut rig.rt).expect("the helpers load");
        rig.rt.set_map_lookup("output0", TOKENS);
        (ex, rig)
    }

    /// Each launch's sampler writes `tokens`.
    fn sample(rig: &UnifiedRig, tokens: &[i64]) {
        rig.rt.set_tensor_meta(
            TOKENS,
            FakeTensorMeta {
                dtype: Dtype::Int64,
                num_elements: tokens.len(),
                data: tokens.iter().flat_map(|t| t.to_ne_bytes()).collect(),
            },
        );
    }

    fn retired(ex: &mut Executor, rig: &mut UnifiedRig, step: LaunchedBatch) -> (u64, Vec<i64>) {
        let result = ex.retire(&mut rig.rt, step).expect("the step retires");
        let tokens = (result.sampled_tokens.iter())
            .map(|row| row[0].get().expect("a usable token"))
            .collect();
        (result.batch.sequences[0].id.0, tokens)
    }

    /// A decode step and a prefill of another request each launch on a
    /// plain chain without waiting on the step before, and each retires its
    /// own tokens through the chain that launched it.
    #[test]
    fn decode_and_prefill_launch_on_the_chains_and_retire_in_order() {
        let (mut ex, mut rig) = overlapped();
        let decode = rig.batch(&[Row::decode(1, 5)]);
        sample(&rig, &[5]);
        let first = ex
            .launch(&mut rig.rt, decode, None)
            .expect("the decode launches");
        assert!(ChainStep::of(&first).is_some() && first.inputs_released());
        assert!(!first.is_synchronous());
        assert!(
            rig.rt.chained_calls().is_empty(),
            "the sampler dispatches from the awaited forward's outputs"
        );
        let prefill = rig.batch(&[Row::prefill(2, 0, 4)]);
        assert!(ex.launches_prefill_async(&prefill));
        let second = ex
            .launch(&mut rig.rt, prefill, Some(&first))
            .expect("the prefill launches");
        assert!(ChainStep::of(&second).is_some() && second.inputs_released());

        assert_eq!(retired(&mut ex, &mut rig, first), (1, vec![5]));
        sample(&rig, &[6]);
        assert_eq!(retired(&mut ex, &mut rig, second), (2, vec![6]));
        assert_eq!(rig.rt.synchronized_event_ids().len(), 2);
    }

    /// The request path admits media only on an engine that encodes it, so a
    /// prefill or mixed step with images and no encoder is a launch error,
    /// raised before any forward is enqueued.
    #[test]
    fn an_image_step_without_an_encoder_is_a_launch_error() {
        let (mut ex, mut rig) = overlapped();
        let prefill = rig.batch(&[Row::prefill(1, 0, 4)]);
        let mixed = rig.batch(&[Row::decode(2, 5), Row::prefill(3, 0, 4)]);
        let mut refuses = |mut batch: ReadyBatch| {
            batch.vision = Some(engine_core::VisionBatchInputs::default());
            assert!(ex.launches_prefill_async(&batch));
            let err = ex
                .launch(&mut rig.rt, batch, None)
                .expect_err("no encoder fills the images");
            assert!(err.to_string().contains("no vision encoder"), "{err}");
        };
        refuses(prefill);
        refuses(mixed);
        assert!(rig.rt.chained_calls().is_empty());
    }

    /// The plain retire claims only a step a chain launched: a handle with
    /// nothing stashed, or with a state no adapter here launched, names no
    /// forward, so retiring it errs without waiting on the device.
    #[test]
    fn a_retire_errs_only_for_a_handle_with_no_launched_forward() {
        let (mut ex, mut rig) = overlapped();
        let empty = LaunchedBatch::new(rig.batch(&[Row::decode(1, 5)]));
        assert!(matches!(
            ex.retire(&mut rig.rt, empty),
            Err(OverlapError(why)) if why.contains("nothing launched")
        ));
        let mut foreign = LaunchedBatch::new(rig.batch(&[Row::decode(2, 5)]));
        foreign.pinned_result = Some(Box::new(()));
        assert!(matches!(
            ex.retire(&mut rig.rt, foreign),
            Err(OverlapError(why)) if why.contains("nothing launched")
        ));
        assert!(rig.rt.synchronized_event_ids().is_empty());

        sample(&rig, &[5]);
        let decode = rig.batch(&[Row::decode(3, 5)]);
        let step = ex
            .launch(&mut rig.rt, decode, None)
            .expect("the decode launches");
        assert_eq!(retired(&mut ex, &mut rig, step), (3, vec![5]));
    }
}
