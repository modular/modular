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
//! One mixed verify suite that every spec adapter declaring
//! [`PromptRows::Taken`](crate::spec_runtime::PromptRows::Taken) runs, at each
//! layout it serves. An adapter's test file implements [`Fixture`] for a
//! layout and expands [`mixed_verify_conformance!`] in a module of its own.

use std::ops::Range;

use engine_core::{ModelHandle, ReadyBatch, ready_batch::SpecStepPlan, test_util::FakeBridge};
use engine_spec_step::SpecStepInputs;

use crate::{
    spec_runtime::{PromptRows, RuntimeSpecStepExecutor},
    unified_test_rig::{Rig, Row, overlap_helpers},
};

/// The request whose prompt chunk rides every mixed verify step here.
pub(crate) const PROMPT: u64 = 100;
/// The token at the prompt row's last cached position.
pub(crate) const BOUNDARY: i64 = 9;

/// An adapter at one registry entry and layout, and the hooks the suite needs
/// to observe it. Hooks for a capability the adapter lacks keep their default.
pub(crate) trait Fixture {
    type Adapter: RuntimeSpecStepExecutor + 'static;

    /// The registry entry the layout serves.
    fn entry(&self) -> &'static str;
    /// The target model the layout serves, without its drafter's groups.
    fn model(&self) -> engine_core::ModelParams {
        engine_core::model_registry::params_for_id(self.entry()).expect("registered")
    }
    /// The exported draft width.
    fn k(&self) -> usize;
    /// Verify widths beyond the floor, the middle and K that only this
    /// fixture's ladder serves; empty where the three cover it.
    fn extra_widths(&self) -> Vec<usize> {
        Vec::new()
    }
    /// The replicas a batch splits over; 1 without data parallelism.
    fn replicas(&self) -> u32;
    /// The adapter over a rig that records executes, graph calls and scalars,
    /// with capture on.
    fn build(&self) -> (Self::Adapter, Rig);
    /// Serves the graph outputs of a step of `rows` rows.
    fn serve_outputs(&self, rt: &FakeBridge, rows: usize);
    /// The device syncs an eager mixed step takes.
    fn syncs_before_a_mixed_step(&self) -> usize;
    /// The device syncs a context step short of room takes on its own, or
    /// `None` for an adapter whose own room checks may sync.
    fn context_syncs_when_short(&self) -> Option<usize> {
        Some(0)
    }

    /// The adapter's own check of a verify batch at `k`, where it has one.
    fn adapter_accepts(&self, _: &Self::Adapter, _: &ReadyBatch, _: usize) -> Option<bool> {
        None
    }

    /// Serves the draft distributions a step over `batch` returns, where the
    /// export samples its proposals.
    fn serve_proposal_outputs(&self, _: &FakeBridge, _: &ReadyBatch) {}
    /// The adapter with proposal stores over a rig, where it keeps them.
    fn build_with_proposals(&self) -> Option<(Self::Adapter, Rig)> {
        None
    }
    /// The adapter over a rig that serves the per-row verify's confidence
    /// outputs, where the layout's export declares them; `None` elsewhere.
    /// `pads` grants the page-locked copies a pinned backend stages at
    /// launch; without them the launch reads the outputs back blocking.
    fn build_with_lengths(&self, _pads: bool) -> Option<(Self::Adapter, Rig)> {
        None
    }
    /// Serves the graph outputs of a step of `rows` rows whose per-row
    /// accepted `counts` and device-verified `lengths` the graph chose.
    fn serve_counts_and_lengths(
        &self,
        _: &FakeBridge,
        _rows: usize,
        _counts: &[i64],
        _lengths: &[u32],
    ) {
        unreachable!("only a fixture that serves the confidence outputs scripts them")
    }
    /// Saves a proposal for every row of `batch`, prompt rows included, and
    /// returns each row's saved tensor.
    fn save_proposals(&self, _: &mut Self::Adapter, _: &mut Rig, _: &ReadyBatch) -> Vec<u32> {
        unreachable!("only a fixture with proposal stores saves them")
    }
    /// After a step over `batch`: each store's draft-distribution input and
    /// the batch rows it holds.
    fn proposal_inputs(&self, _: &Rig, _: &ReadyBatch) -> Vec<(u32, Range<usize>)> {
        unreachable!("only a fixture with proposal stores has their inputs")
    }
    /// The bytes of one row's draft distribution.
    fn proposal_row_bytes(&self) -> usize {
        unreachable!("only a fixture with proposal stores has their rows")
    }

    /// The devices of one replica.
    fn devices_per_replica(&self) -> usize {
        1
    }
    /// Each device's staged context length, from the scalars wired after
    /// `from`; `None` where the graph plans no per-replica context.
    fn device_contexts(&self, _: &Self::Adapter, _: &Rig, _: usize) -> Option<Vec<i32>> {
        None
    }
    /// The positions a row's context counts past its verified drafts.
    fn context_block(&self) -> usize {
        0
    }

    /// The previous-to-current row mapping a launch takes; `None` for an
    /// adapter that does not launch.
    fn launch_mapping(&self) -> Option<&'static [i64]> {
        None
    }
    /// The warmups that cover one shape; an adapter whose capture key adds
    /// a parity mints one capture per warmup until each parity is covered.
    fn warmups_per_shape(&self) -> usize {
        1
    }
    /// The rows a captured step whose widest replica holds `real` rows serves.
    fn launched_rows(&self, _: &Self::Adapter, real: usize) -> usize {
        real
    }
    /// The launches the adapter has counted; only an adapter that launches
    /// counts them.
    fn launches(&self, _: &Self::Adapter) -> usize {
        unreachable!("only a fixture whose adapter launches counts launches")
    }
    /// The value a [`CaptureTrace`] records for runtime graph key `key`,
    /// read once the script ran: the key itself, or for an adapter whose
    /// graph keys used to be its shapes, the shape's old key, so a trace
    /// recorded before the keys were minted still compares.
    fn trace_graph_key(&self, _: &Self::Adapter, key: u64) -> u64 {
        key
    }

    /// Where a context map wires what it stages from its own leases, for an
    /// adapter on the executor's context path
    /// ([`crate::spec_context_conformance`]).
    fn context_slots(
        &self,
        _: &Self::Adapter,
    ) -> Option<crate::spec_context_conformance::ContextSlots> {
        None
    }
}

/// Expands one test per named suite case for the fixture `$fixture`; a
/// layout names the cases its adapter's capabilities reach.
macro_rules! mixed_verify_conformance {
    ($fixture:expr; $($case:ident),+ $(,)?) => {
        $(
            #[test]
            fn $case() {
                $crate::mixed_verify_conformance::$case(&$fixture);
            }
        )+
    };
}
pub(crate) use mixed_verify_conformance;

/// The inputs of `batch` verifying `k` drafts, or a context step at 0: a
/// decode row verifies drafts `1..=k`, a prompt row `k` MAGIC drafts.
pub(crate) fn verify_inputs(batch: &mut ReadyBatch, k: usize, next_k: usize) -> SpecStepInputs {
    if k > 0 {
        let drafts = batch
            .sequences
            .iter()
            .map(|s| {
                if s.is_prefilling {
                    smallvec::smallvec![engine_core::MAGIC_DRAFT_TOKEN_ID; k]
                } else {
                    (1..=i64::try_from(k).expect("k fits i64")).collect()
                }
            })
            .collect();
        batch.set_spec_draft_tokens(drafts, k).unwrap();
    }
    crate::spec_runtime::spec_step_inputs(batch, k, next_k).unwrap()
}

/// `rows` split over the fixture's replicas: one batch without data
/// parallelism, replica bounds with it.
pub(crate) fn batch_of<F: Fixture>(f: &F, rig: &mut Rig, per_replica: &[Vec<Row>]) -> ReadyBatch {
    if f.replicas() == 1 {
        rig.batch(&per_replica[0])
    } else {
        let refs: Vec<&[Row]> = per_replica.iter().map(Vec::as_slice).collect();
        rig.batch_dp(&refs)
    }
}

/// Where and how [`mixed_verify_batch_with`] places the prompt chunk.
#[derive(Clone, Copy)]
struct Shape {
    /// The replica the chunk rides on.
    on: u32,
    /// The decode row beside the chunk carries two query tokens.
    widened: bool,
    /// The chunk comes after that decode row.
    prompt_last: bool,
    /// A second decode row follows on the chunk's replica.
    trailing_decode: bool,
    /// Tokens cached before the chunk; 0 is a prompt's first chunk.
    prompt_cached: usize,
}

impl Shape {
    fn on(on: u32) -> Self {
        Self {
            on,
            widened: false,
            prompt_last: false,
            trailing_decode: false,
            prompt_cached: 16,
        }
    }
}

/// A mixed verify step: decode row `r + 1` on each replica `r`, cached to
/// `16 (r + 1)`, and on replica `shape.on` a two-token chunk of [`PROMPT`]
/// whose last cached token, if any, is [`BOUNDARY`].
fn mixed_verify_batch_with<F: Fixture>(
    f: &F,
    rig: &mut Rig,
    shape: Shape,
) -> (ReadyBatch, SpecStepInputs) {
    let per_replica: Vec<Vec<Row>> = (0..f.replicas())
        .map(|r| {
            let decode = Row::decode(u64::from(r) + 1, 16 * (r as usize + 1)).on(r);
            if r != shape.on {
                return vec![decode];
            }
            let decode = if shape.widened {
                decode.queries(2)
            } else {
                decode
            };
            let prompt = Row::prefill(PROMPT, shape.prompt_cached, 2).on(r);
            let mut rows = if shape.prompt_last {
                vec![decode, prompt]
            } else {
                vec![prompt, decode]
            };
            if shape.trailing_decode {
                rows.push(Row::decode(u64::from(r) + 80, 32).on(r));
            }
            rows
        })
        .collect();
    let mut batch = batch_of(f, rig, &per_replica);
    let prompt = batch
        .sequences
        .iter_mut()
        .find(|s| s.id.0 == PROMPT)
        .expect("the prompt row");
    prompt.prefill_replay_token = (shape.prompt_cached > 0).then_some(BOUNDARY);
    batch.spec_plan = SpecStepPlan::Verify { k: f.k() };
    let inputs = verify_inputs(&mut batch, f.k(), f.k());
    (batch, inputs)
}

/// [`mixed_verify_batch_with`] with a later chunk on the last replica.
pub(crate) fn mixed_verify_batch<F: Fixture>(f: &F, rig: &mut Rig) -> (ReadyBatch, SpecStepInputs) {
    mixed_verify_batch_with(f, rig, Shape::on(f.replicas() - 1))
}

/// The replicas a prompt row is placed on: the first and the last.
fn prompt_replicas<F: Fixture>(f: &F) -> Vec<u32> {
    let last = f.replicas() - 1;
    if last == 0 { vec![0] } else { vec![0, last] }
}

/// Checks the adapter's prompt-row declaration; a verify step takes a prompt
/// chunk beside decode rows, and refuses another K and a widened decode row,
/// in a mixed or a decode batch, on the first or the last replica, at the
/// executor's gate and the adapter's own check.
pub(crate) fn takes_prompt_chunks_and_refuses_other_shapes<F: Fixture>(f: &F) {
    let model = f.model();
    assert_eq!(
        <F::Adapter as RuntimeSpecStepExecutor>::prompt_rows(&model),
        PromptRows::Taken
    );
    for on in prompt_replicas(f) {
        let (adapter, mut rig) = f.build();
        let k = f.k();
        let (mixed, _) = mixed_verify_batch_with(f, &mut rig, Shape::on(on));
        let (widened, _) = mixed_verify_batch_with(
            f,
            &mut rig,
            Shape {
                widened: true,
                ..Shape::on(on)
            },
        );
        // A widened decode row before, after or without a width-one row on
        // replica `on`.
        let widened_decodes: Vec<ReadyBatch> = (0..3)
            .map(|shape| {
                let rows: Vec<Vec<Row>> = (0..f.replicas())
                    .map(|r| {
                        let one = Row::decode(u64::from(r) + 1, 16 * (r as usize + 1)).on(r);
                        let wide = Row::decode(u64::from(r) + 60, 16).queries(2).on(r);
                        match (r == on, shape) {
                            (false, _) => vec![one],
                            (true, 0) => vec![wide, one],
                            (true, 1) => vec![one, wide],
                            (true, _) => vec![wide],
                        }
                    })
                    .collect();
                let mut batch = batch_of(f, &mut rig, &rows);
                batch.spec_plan = SpecStepPlan::Verify { k };
                batch
            })
            .collect();
        let decode: Vec<Vec<Row>> = (0..f.replicas())
            .map(|r| vec![Row::decode(u64::from(r) + 70, 16).on(r)])
            .collect();
        let mut decode = batch_of(f, &mut rig, &decode);
        decode.spec_plan = SpecStepPlan::Verify { k };
        // The width the executor's gate reads, from an engine config at K.
        let mut config = engine_core::Config::default();
        config.spec.k = k;
        let width = Some(config.spec_mixed_width());
        let fits = |batch, k, export_k, width| {
            crate::executor::verify_plan_fits_the_graph(batch, k, export_k, false, width)
        };
        assert!(
            fits(&mixed, k, k, width),
            "a prompt chunk beside decode rows"
        );
        assert!(fits(&decode, k, k, width), "a decode batch");
        for other in [k - 1, k + 1] {
            assert!(!fits(&mixed, other, k, width), "another K: {other}");
            assert!(
                !fits(&decode, other, k, width),
                "another K in a decode batch: {other}"
            );
        }
        assert!(!fits(&widened, k, k, width), "a widened decode row");
        for widened_decode in &widened_decodes {
            assert!(!fits(widened_decode, k, k, width), "a widened decode batch");
        }
        if let Some(accepts) = f.adapter_accepts(&adapter, &mixed, k) {
            assert!(accepts, "the adapter takes the prompt chunk");
            assert_eq!(f.adapter_accepts(&adapter, &decode, k), Some(true));
            for other in [k - 1, k + 1] {
                assert_eq!(f.adapter_accepts(&adapter, &mixed, other), Some(false));
                assert_eq!(f.adapter_accepts(&adapter, &decode, other), Some(false));
            }
            assert_eq!(f.adapter_accepts(&adapter, &widened, k), Some(false));
            for widened_decode in &widened_decodes {
                assert_eq!(f.adapter_accepts(&adapter, widened_decode, k), Some(false));
            }
        }
    }
}

/// A mixed step runs eager, takes the device syncs the adapter declares, and
/// neither captures nor replays, with or without captures retained, for a
/// prompt's first or a later chunk.
pub(crate) fn a_mixed_step_runs_eager<F: Fixture>(f: &F) {
    for (warm, prompt_cached) in [(false, 16), (true, 16), (false, 0), (true, 0)] {
        let (mut adapter, mut rig) = f.build();
        if warm {
            // The mixed step's row count per replica, at a deeper cache, so
            // only the step's shape keeps it off the capture.
            let last = f.replicas() - 1;
            let decode: Vec<Vec<Row>> = (0..f.replicas())
                .map(|r| {
                    let rows = if r == last { 2 } else { 1 };
                    (0..rows)
                        .map(|i| Row::decode(50 + u64::from(2 * r + i), 200).on(r))
                        .collect()
                })
                .collect();
            let mut decode = batch_of(f, &mut rig, &decode);
            let inputs = verify_inputs(&mut decode, f.k(), f.k());
            let rows = decode.batch_size().max(f.launched_rows(&adapter, 2));
            f.serve_outputs(&rig.rt, rows);
            adapter
                .execute_step(&inputs, &decode, &mut rig.rt)
                .expect("a decode step runs");
            if adapter.spec_captured_count() == 0 {
                assert!(
                    adapter
                        .warmup_spec_capture(&mut rig.rt, &decode, f.k())
                        .engaged()
                );
            }
            let graphs = rig.rt.graph_calls().len();
            adapter
                .execute_step(&inputs, &decode, &mut rig.rt)
                .expect("a decode step replays");
            assert!(
                rig.rt.graph_calls().len() > graphs,
                "the capture covers the decode shape"
            );
        }
        let captured = adapter.spec_captured_count();
        assert_eq!(captured > 0, warm);
        let (batch, inputs) = mixed_verify_batch_with(
            f,
            &mut rig,
            Shape {
                prompt_cached,
                ..Shape::on(f.replicas() - 1)
            },
        );
        f.serve_outputs(&rig.rt, batch.batch_size());
        let executes = rig.rt.execute_model_with_calls().len();
        let graphs = rig.rt.graph_calls().len();
        let syncs = rig.rt.synchronize_devices_calls();
        adapter
            .execute_step(&inputs, &batch, &mut rig.rt)
            .expect("the mixed step runs");
        assert_eq!(
            rig.rt.execute_model_with_calls().len(),
            executes + 1,
            "eager, captures retained: {warm}, prompt cached: {prompt_cached}"
        );
        assert_eq!(rig.rt.graph_calls().len(), graphs, "no capture or replay");
        assert_eq!(adapter.spec_captured_count(), captured);
        assert_eq!(
            rig.rt.synchronize_devices_calls(),
            syncs + f.syncs_before_a_mixed_step()
        );
    }
}

/// On an export with proposal stores the mixed step runs eager, each decode
/// row restores its own saved proposal, in its store, and a prompt row reads
/// zeros, on a first chunk and on one an earlier chunk saved for: before or
/// after a decode row, on the first or the last replica, and between two
/// decode rows of one store.
pub(crate) fn restores_each_rows_own_proposal<F: Fixture>(f: &F) {
    let mut shapes: Vec<Shape> = prompt_replicas(f)
        .into_iter()
        .flat_map(|on| {
            [false, true].map(|prompt_last| Shape {
                prompt_last,
                ..Shape::on(on)
            })
        })
        .collect();
    shapes.push(Shape {
        prompt_cached: 0,
        ..Shape::on(f.replicas() - 1)
    });
    // Only a one-replica export holds a third row.
    if f.replicas() == 1 {
        shapes.push(Shape {
            prompt_last: true,
            trailing_decode: true,
            ..Shape::on(0)
        });
    }
    for shape in shapes {
        let (mut adapter, mut rig) = f
            .build_with_proposals()
            .expect("a fixture with proposal stores");
        let (batch, inputs) = mixed_verify_batch_with(f, &mut rig, shape);
        let own = f.save_proposals(&mut adapter, &mut rig, &batch);
        assert_eq!(own.len(), batch.batch_size());
        assert_eq!(
            own.iter().collect::<std::collections::HashSet<_>>().len(),
            own.len(),
            "a tensor per saved row"
        );
        f.serve_outputs(&rig.rt, batch.batch_size());
        f.serve_proposal_outputs(&rig.rt, &batch);
        let executes = rig.rt.execute_model_with_calls().len();
        adapter
            .execute_step(&inputs, &batch, &mut rig.rt)
            .expect("the mixed step runs");
        assert_eq!(
            rig.rt.execute_model_with_calls().len(),
            executes + 1,
            "eager"
        );
        let row = f.proposal_row_bytes();
        let stores = f.proposal_inputs(&rig, &batch);
        assert!(!stores.is_empty());
        for (input, rows) in stores {
            let restored: Vec<_> = rig
                .rt
                .copy_tensor_range_calls()
                .iter()
                .filter(|c| c.dst_id == Some(input))
                .map(|c| (c.dst_offset, c.src_id, c.byte_len))
                .collect();
            let zeroed: Vec<_> = rig
                .rt
                .zero_tensor_range_calls()
                .iter()
                .filter(|z| z.tensor_id == Some(input))
                .map(|z| (z.byte_offset, z.byte_len))
                .collect();
            let start = rows.start;
            let (prompts, decodes): (Vec<_>, Vec<_>) =
                rows.partition(|&r| batch.sequences[r].is_prefilling);
            assert_eq!(
                restored,
                decodes
                    .iter()
                    .map(|&r| ((r - start) * row, Some(own[r]), row))
                    .collect::<Vec<_>>(),
                "each decode row copies its own saved proposal"
            );
            let prompt_rows: Vec<_> = prompts.iter().map(|&r| ((r - start) * row, row)).collect();
            // A prompt row reads zeros. The restore zeroes it, or skips it
            // because the input's zeroed allocation still holds zeros there.
            let allocated_zeroed = rig
                .rt
                .alloc_calls()
                .iter()
                .any(|a| a.id == input && a.zeroed_on_stream);
            assert!(
                zeroed == prompt_rows || (allocated_zeroed && zeroed.is_empty()),
                "only prompt rows read zeros: zeroed {zeroed:?}, prompt rows {prompt_rows:?}"
            );
        }
    }
}

/// Each device plans its own replica's live context: every row's cache,
/// active tokens, verified drafts and the drafter's block.
pub(crate) fn plans_each_replicas_live_context<F: Fixture>(f: &F) {
    assert!(f.replicas() > 1, "a data-parallel layout");
    let (mut adapter, mut rig) = f.build();
    let (batch, inputs) = mixed_verify_batch(f, &mut rig);
    f.serve_outputs(&rig.rt, batch.batch_size());
    let from = rig.rt.wire_scalar_slot_values().len();
    let forward = &batch;
    adapter
        .execute_step(&inputs, forward, &mut rig.rt)
        .expect("the mixed step runs");
    let contexts = f
        .device_contexts(&adapter, &rig, from)
        .expect("a data-parallel graph plans a context per device");
    assert_eq!(
        contexts.len(),
        f.replicas() as usize * f.devices_per_replica(),
        "a context per device"
    );
    let splits = &forward.data_parallel_splits;
    for (device, &context) in contexts.iter().enumerate() {
        let replica = device / f.devices_per_replica();
        let expected: usize = (splits[replica]..splits[replica + 1])
            .map(|row| {
                usize::try_from(forward.kv_inputs.class0().cache_lengths[row]).unwrap()
                    + forward.sequences[row].active_tokens.len()
                    + f.k()
                    + f.context_block()
            })
            .sum();
        assert_eq!(
            usize::try_from(context).unwrap(),
            expected,
            "device {device}"
        );
    }
}

/// The executor runs a mixed step synchronously, which launches nothing and
/// leaves the adapter's launch count, and the next decode launch retires its
/// real rows.
pub(crate) fn a_synchronous_mixed_step_keeps_the_launch_state<F: Fixture>(f: &F) {
    let mapping = f.launch_mapping().expect("an adapter that launches");
    let (mut adapter, mut rig) = f.build();
    let helper = ModelHandle::test_sentinel(9000);
    let helpers = overlap_helpers(&helper);
    let last = f.replicas() - 1;
    let decode: Vec<Vec<Row>> = (0..f.replicas())
        .map(|r| {
            if r == last {
                vec![Row::decode(21, 40).on(r), Row::decode(22, 60).on(r)]
            } else {
                Vec::new()
            }
        })
        .collect();
    let mut decode = batch_of(f, &mut rig, &decode);
    let decode_inputs = verify_inputs(&mut decode, f.k(), f.k());
    f.serve_outputs(&rig.rt, f.launched_rows(&adapter, 2));
    let first = adapter
        .launch_overlap_with(
            &decode_inputs,
            &decode,
            &mut rig.rt,
            &helpers,
            None,
            mapping,
        )
        .map(|(inflight, _)| inflight)
        .expect("a decode step launches");
    adapter
        .retire_overlap(&mut rig.rt, first)
        .expect("the first launch retires");
    let launches = f.launches(&adapter);

    let (mixed, mixed_inputs) = mixed_verify_batch(f, &mut rig);
    assert!(
        !crate::executor::rides_the_spec_overlap_chain(&mixed, false),
        "the executor runs a mixed step synchronously"
    );
    f.serve_outputs(&rig.rt, mixed.batch_size());
    adapter
        .execute_step(&mixed_inputs, &mixed, &mut rig.rt)
        .expect("the mixed step runs synchronously");
    assert_eq!(
        f.launches(&adapter),
        launches,
        "the mixed step launched nothing"
    );

    f.serve_outputs(&rig.rt, f.launched_rows(&adapter, 2));
    let second = adapter
        .launch_overlap_with(
            &decode_inputs,
            &decode,
            &mut rig.rt,
            &helpers,
            None,
            mapping,
        )
        .map(|(inflight, _)| inflight)
        .expect("the next decode step launches");
    assert_eq!(
        f.launches(&adapter),
        launches + 1,
        "the launch count follows the last launch"
    );
    let (outputs, verified) = adapter
        .retire_overlap(&mut rig.rt, second)
        .expect("the second launch retires");
    assert_eq!(outputs.num_accepted.len(), 2, "the real rows retire");
    assert_eq!(
        verified.draft_tokens, decode_inputs.draft_tokens,
        "the host's drafts"
    );
}

/// One step of a scripted capture golden: a decode shape of `rows` rows
/// reaching `cache`, claimed as the warmup claims it.
#[derive(Clone, Copy, Debug)]
pub(crate) enum CaptureScript {
    /// Warm the shape once.
    Warm(usize, usize),
    /// Warm the shape with its capture refused, then warm it again.
    Refused(usize, usize),
    /// Serve one synchronous verify step of the shape.
    Serve(usize, usize),
    /// Launch the shape overlapped and retire it, twice.
    Overlap(usize, usize),
}

/// What a scripted capture golden observed.
#[derive(Debug, Default)]
pub(crate) struct CaptureTrace {
    /// Every graph call in order as `(call, key)`: 1 capture, 2 refused
    /// capture, 3 replay, 4 release.
    pub(crate) graph_calls: Vec<(usize, usize)>,
    /// Each warmup's answer, in order.
    pub(crate) warmed: Vec<bool>,
    /// Per served step or launch: the eager executes and device syncs it took.
    pub(crate) served: Vec<(usize, usize)>,
    /// The captures retained at the end.
    pub(crate) retained: usize,
}

impl CaptureTrace {
    /// The trace as `(graph calls, warmups, served steps)` fingerprints with
    /// their lengths, and the retained count.
    pub(crate) fn summary(&self) -> [(usize, u64); 4] {
        let warmed: Vec<(usize, usize)> = self
            .warmed
            .iter()
            .enumerate()
            .map(|(at, &warmed)| (at, usize::from(warmed)))
            .collect();
        let fingerprint = crate::dp_spec::target_fingerprint;
        [
            (self.graph_calls.len(), fingerprint(&self.graph_calls)),
            (warmed.len(), fingerprint(&warmed)),
            (self.served.len(), fingerprint(&self.served)),
            (self.retained, 0),
        ]
    }
}

/// Runs `script` on a fresh adapter of `f`, after `arm` prepares it, and
/// records every graph call, warmup answer, eager execute and device sync.
pub(crate) fn capture_trace<F: Fixture>(
    f: &F,
    arm: impl FnOnce(&mut F::Adapter),
    script: &[CaptureScript],
) -> CaptureTrace {
    let (mut adapter, mut rig) = f.build();
    arm(&mut adapter);
    let replicas = usize::try_from(f.replicas()).expect("replicas fit usize");
    let helper = ModelHandle::test_sentinel(9000);
    let helpers = overlap_helpers(&helper);
    let mut trace = CaptureTrace::default();
    for &step in script {
        let (CaptureScript::Warm(rows, cache)
        | CaptureScript::Refused(rows, cache)
        | CaptureScript::Serve(rows, cache)
        | CaptureScript::Overlap(rows, cache)) = step;
        // Claimed as warmup claims a shape: each replica's first row holds
        // `cache` and the rest one page; released after the step.
        let (mut batch, held) = crate::executor::claim_spec_capture_batch(&rig.kv, rows, cache)
            .expect("the pool holds the claim");
        rig.kv.apply_step_ops(&mut rig.rt, &batch.kv_steps);
        let widest = rows.div_ceil(replicas);
        let inputs = verify_inputs(&mut batch, f.k(), f.k());
        let outputs = rows.max(f.launched_rows(&adapter, widest));
        let mark = |rig: &Rig| {
            (
                rig.rt.execute_model_with_calls().len(),
                rig.rt.synchronize_devices_calls(),
            )
        };
        let since = |rig: &Rig, (executes, syncs): (usize, usize)| {
            let (now_executes, now_syncs) = mark(rig);
            (now_executes - executes, now_syncs - syncs)
        };
        match step {
            CaptureScript::Warm(..) => {
                trace.warmed.push(
                    adapter
                        .warmup_spec_capture(&mut rig.rt, &batch, f.k())
                        .engaged(),
                );
            }
            CaptureScript::Refused(..) => {
                rig.rt.fail_next_captures(1);
                for _ in 0..2 {
                    trace.warmed.push(
                        adapter
                            .warmup_spec_capture(&mut rig.rt, &batch, f.k())
                            .engaged(),
                    );
                }
            }
            CaptureScript::Serve(..) => {
                f.serve_outputs(&rig.rt, outputs);
                let before = mark(&rig);
                adapter
                    .execute_step(&inputs, &batch, &mut rig.rt)
                    .expect("a decode step runs");
                trace.served.push(since(&rig, before));
            }
            CaptureScript::Overlap(..) => {
                let mapping = f.launch_mapping().expect("an adapter that launches");
                for _ in 0..2 {
                    f.serve_outputs(&rig.rt, outputs);
                    let before = mark(&rig);
                    let launched = adapter
                        .launch_overlap_with(&inputs, &batch, &mut rig.rt, &helpers, None, mapping)
                        .map(|(inflight, _)| inflight)
                        .expect("a decode step launches");
                    adapter
                        .retire_overlap(&mut rig.rt, launched)
                        .expect("the launch retires");
                    trace.served.push(since(&rig, before));
                }
            }
        }
        crate::unified_warmup::release(&rig.kv, &held);
    }
    trace.graph_calls = rig
        .rt
        .graph_calls()
        .into_iter()
        .map(|(call, key)| {
            let call = match call {
                "capture" => 1,
                "capture_failed" => 2,
                "replay" => 3,
                "release" => 4,
                other => panic!("unexpected graph call {other}"),
            };
            let key = f.trace_graph_key(&adapter, key);
            (call, usize::try_from(key).expect("a graph key fits usize"))
        })
        .collect();
    trace.retained = adapter.spec_captured_count();
    trace
}
