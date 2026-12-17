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
//! The overlap chain over a fake forward and bridge: what a launch submits,
//! feeds, reads back and records, and what its retire parses.

use engine_core::{
    ModelHandle, RequestId, TensorMapHandle,
    ready_batch::SpecStepPlan,
    test_util::{FakeBridge, FakeTensorMeta},
};

use super::*;
use crate::graph_capture_manager::CaptureTarget;

/// A forward over one input set that counts its stages.
struct FakeForward {
    /// The model a fed launch runs behind its feed; an unfed one runs the
    /// bridge's main model.
    model: ModelHandle,
    map: TensorMapHandle,
    stages: usize,
    /// The buffers its feed writes, when it can be fed.
    feed: Vec<TensorHandle>,
}

impl FakeForward {
    fn new() -> Self {
        Self {
            model: ModelHandle::test_sentinel(7),
            map: TensorMapHandle::test_sentinel(1),
            stages: 0,
            feed: Vec::new(),
        }
    }

    /// A forward whose feed destinations are sentinel tensors `ids`.
    fn fed(ids: &[u32]) -> Self {
        Self {
            feed: ids
                .iter()
                .map(|&id| TensorHandle::test_sentinel(id))
                .collect(),
            ..Self::new()
        }
    }
}

impl CaptureTarget for FakeForward {
    fn stage(&mut self, _: &mut dyn RuntimeBridge, _: &ReadyBatch) {
        self.stages += 1;
    }

    fn capture(&mut self, rt: &mut dyn RuntimeBridge, batch_id: u64, key: u64) -> TensorMapHandle {
        rt.capture_graph(batch_id, key, &mut self.map)
    }

    fn replay(&mut self, rt: &mut dyn RuntimeBridge, batch_id: u64, key: u64) {
        rt.replay_graph(batch_id, key, &mut self.map);
    }
}

impl OverlapForward for FakeForward {
    fn feed_destinations(&self) -> Option<Vec<&TensorHandle>> {
        (!self.feed.is_empty()).then(|| self.feed.iter().collect())
    }

    fn launch(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        fed: Option<AsyncExecToken>,
    ) -> AsyncExecToken {
        match fed {
            Some(fed) => rt.execute_model_async_after(&self.model, &mut self.map, fed),
            None => rt.execute_model_async(&mut self.map),
        }
    }
}

/// A fused graph's step over `forward`, reading `names`, fed by `feed`.
fn fused<'a>(
    forward: &'a mut FakeForward,
    names: &'a ContextOutputs,
    feed: Option<&'a FeedModel>,
) -> Step<'a, FakeForward> {
    Step {
        forward,
        feed,
        capture: None,
        outputs: Outputs::Fused(names),
        forward_batch: None,
    }
}

/// An artifact's packed feed for `replicas` replicas, with the `_scores`
/// scatter when `draft_scores`.
fn packed(rt: &mut FakeBridge, replicas: usize, draft_scores: bool) -> FeedModel {
    FeedModel::load(
        rt,
        "feed.mef",
        FeedLayout::Packed {
            replicas,
            draft_scores,
        },
    )
}

/// An artifact graph's names, not the registry's positional ones.
fn named() -> ContextOutputs {
    ContextOutputs {
        num_accepted: "num_accepted".to_owned(),
        next_tokens: "next_tokens".to_owned(),
        next_draft_tokens: "next_draft_tokens".to_owned(),
        next_draft_probs: Vec::new(),
        draft_scores: None,
        verify_lengths: None,
    }
}

/// Serves `rows` accepted counts of none, next tokens and `rows × k` drafts
/// under `names`, as int32 so the parse widens them.
fn serve(rt: &FakeBridge, names: &ContextOutputs, rows: usize, k: usize) {
    let value = |n: usize| i32::try_from(n).expect("fits i32");
    let tokens: Vec<i32> = (0..rows).map(|r| 900 + value(r)).collect();
    let drafts: Vec<i32> = (0..rows * k)
        .map(|i| 100 * value(i / k) + value(i % k))
        .collect();
    for (name, id, values) in [
        (&names.num_accepted, 8800, vec![0; rows]),
        (&names.next_tokens, 8801, tokens),
        (&names.next_draft_tokens, 8802, drafts),
    ] {
        rt.set_map_lookup(name, id);
        rt.set_tensor_meta(
            id,
            FakeTensorMeta {
                dtype: Dtype::Int32,
                num_elements: values.len(),
                data: values.iter().flat_map(|v| v.to_ne_bytes()).collect(),
            },
        );
    }
}

/// A verify step's three outputs under `names`, as int32: each row's accepted
/// count, its next token and its `k` drafts. Ids `base..base + 3`.
fn serve_verify(rt: &FakeBridge, names: &ContextOutputs, base: u32, accepted: &[i32], k: usize) {
    let rows = accepted.len();
    let tokens: Vec<i32> = (0..rows)
        .map(|r| 900 + i32::try_from(r).expect("small"))
        .collect();
    let drafts: Vec<i32> = (0..rows * k)
        .map(|i| i32::try_from(i).expect("small"))
        .collect();
    for (name, id, values) in [
        (&names.num_accepted, base, accepted.to_vec()),
        (&names.next_tokens, base + 1, tokens),
        (&names.next_draft_tokens, base + 2, drafts),
    ] {
        rt.set_map_lookup(name, id);
        rt.set_tensor_meta(
            id,
            FakeTensorMeta {
                dtype: Dtype::Int32,
                num_elements: values.len(),
                data: values.iter().flat_map(|v| v.to_ne_bytes()).collect(),
            },
        );
    }
}

/// A verify batch of the requests `ids`, each verifying `k` drafts at its
/// `k + 1` tokens.
fn verify_batch(ids: &[u64], k: usize) -> ReadyBatch {
    let width = u32::try_from(k + 1).expect("a narrow width");
    let rows = u32::try_from(ids.len()).expect("a few rows");
    ReadyBatch {
        spec_plan: SpecStepPlan::Verify { k },
        tokens: std::iter::repeat_n(7, (rows * width) as usize).collect(),
        row_offsets: (0..=rows).map(|row| row * width).collect(),
        sequences: ids
            .iter()
            .map(|&id| engine_core::SequenceInfo {
                id: RequestId(id),
                ..Default::default()
            })
            .collect(),
        ..Default::default()
    }
}

fn bridge() -> FakeBridge {
    FakeBridge::new()
        .with_execute_recording()
        .with_host_pads()
        .with_host_pad_copies()
}

/// A launch stages and submits the forward, waits for its submission once,
/// reads both named outputs back into pads and records the event behind
/// them. The retire parses what the synchronous step would, and hands both
/// pads back, so the next step allocates none.
#[test]
fn a_context_step_reads_its_named_outputs_back_behind_its_event() {
    let mut rt = bridge();
    let names = named();
    serve(&rt, &names, 2, 3);
    let mut chain = StepChain::new();
    let mut forward = FakeForward::new();
    let batch = ReadyBatch::default();

    let launched = chain
        .launch(&mut rt, &batch, None, fused(&mut forward, &names, None))
        .expect("the outputs are named");
    assert_eq!(forward.stages, 1);
    assert_eq!(rt.execution_order(), ["execute", "await", "record"]);
    assert_eq!(rt.host_pad_addrs().len(), 2, "one pad per output");
    assert_eq!(rt.copy_tensor_to_host_calls(), 0);

    let parsed = chain.retire_spec(&mut rt, launched, 2, 3).expect("parses");
    assert_eq!(parsed.num_accepted.as_slice(), [0, 0]);
    assert_eq!(parsed.next_tokens.as_slice(), [900, 901]);
    assert_eq!(parsed.next_draft_tokens[0].as_slice(), [0, 1, 2]);
    assert_eq!(parsed.next_draft_tokens[1].as_slice(), [100, 101, 102]);
    assert_eq!(rt.copy_tensor_to_host_calls(), 0, "no blocking read");

    let again = chain
        .launch(&mut rt, &batch, None, fused(&mut forward, &names, None))
        .expect("launches again");
    assert_eq!(
        rt.host_pad_addrs().len(),
        2,
        "the retired step's pads are reused"
    );
    chain.retire_spec(&mut rt, again, 2, 3).expect("parses");
    assert_eq!(chain.launches(), 2);
}

/// An eager step holds none of its forward's outputs past its launch: each
/// is a view into the block the forward's transients came from, so the ones
/// the next step and the retire read are copied out and the map goes, and the
/// retire parses the copies.
#[test]
fn an_eager_step_copies_out_what_it_holds_and_drops_its_forward_map() {
    let mut rt = bridge();
    let names = ContextOutputs {
        next_draft_probs: vec!["next_draft_probs".to_owned()],
        ..named()
    };
    serve(&rt, &names, 2, 3);
    rt.set_map_lookup("next_draft_probs", 8803);
    let mut chain = StepChain::new();
    let mut forward = FakeForward::new();
    let launched = chain
        .launch(
            &mut rt,
            &ReadyBatch::default(),
            None,
            fused(&mut forward, &names, None),
        )
        .expect("launches");
    assert_eq!(
        rt.copy_tensor_owned_calls(),
        4,
        "its accepted counts, next tokens, drafts and distributions"
    );
    assert!(
        matches!(&launched.state, State::Fused(step) if step.outputs.is_none()),
        "the forward's map is gone"
    );
    assert!(!launched.replayed());
    let parsed = chain
        .retire_spec(&mut rt, launched, 2, 3)
        .expect("parses the copies");
    assert_eq!(parsed.next_tokens.as_slice(), [900, 901]);
    assert_eq!(parsed.next_draft_tokens[1].as_slice(), [100, 101, 102]);
}

/// Warmup sizes the pads two steps in flight take, so neither allocates.
/// The feed carries no draft scores, so the token pads are the whole set.
#[test]
fn warm_pads_cover_two_steps_in_flight() {
    let mut rt = bridge();
    let names = named();
    serve(&rt, &names, 4, 3);
    let mut chain = StepChain::new();
    chain.warmup_pads(&mut rt, 4, 3, false);
    assert_eq!(rt.host_pad_addrs().len(), 6);
    let mut forward = FakeForward::new();
    let batch = ReadyBatch::default();
    let first = chain.launch(&mut rt, &batch, None, fused(&mut forward, &names, None));
    let second = chain.launch(&mut rt, &batch, None, fused(&mut forward, &names, None));
    assert_eq!(rt.host_pad_addrs().len(), 6, "no launch allocates");
    for step in [first, second] {
        chain
            .retire_spec(&mut rt, step.expect("launches"), 4, 3)
            .expect("parses");
    }
}

/// The same pads cover two verify steps in flight, which read back three
/// outputs each. The feed carries no draft scores, so no confidence pad
/// joins them.
#[test]
fn warm_pads_cover_two_verify_steps_in_flight() {
    let mut rt = bridge();
    let names = named();
    let feed = packed(&mut rt, 1, false);
    serve_verify(&rt, &names, 8_800, &[1, 0, 2, 1], 3);
    let mut chain = StepChain::new();
    chain.warmup_pads(&mut rt, 4, 3, false);
    let pads = rt.host_pad_addrs().len();
    let mut forward = FakeForward::fed(&[601, 602, 603]);
    let batch = verify_batch(&[1, 2, 3, 4], 3);
    let first = chain
        .launch(
            &mut rt,
            &batch,
            None,
            fused(&mut forward, &names, Some(&feed)),
        )
        .expect("launches");
    let second = chain
        .launch(
            &mut rt,
            &batch,
            None,
            fused(&mut forward, &names, Some(&feed)),
        )
        .expect("launches");
    assert_eq!(rt.host_pad_addrs().len(), pads, "no launch allocates");
    for step in [first, second] {
        chain.retire_spec(&mut rt, step, 4, 3).expect("parses");
    }
}

/// Without page-locked pads the retire reads each output with the blocking
/// copy, and parses the same outputs.
#[test]
fn without_pads_the_retire_reads_blocking() {
    let mut rt = FakeBridge::new().with_execute_recording();
    let names = named();
    serve(&rt, &names, 2, 3);
    let mut chain = StepChain::new();
    let mut forward = FakeForward::new();
    let launched = chain
        .launch(
            &mut rt,
            &ReadyBatch::default(),
            None,
            fused(&mut forward, &names, None),
        )
        .expect("launches");
    let parsed = chain.retire_spec(&mut rt, launched, 2, 3).expect("parses");
    assert_eq!(rt.copy_tensor_to_host_calls(), 2);
    assert_eq!(parsed.next_tokens.as_slice(), [900, 901]);
    assert_eq!(parsed.next_draft_tokens[1].as_slice(), [100, 101, 102]);
}

/// A graph that names neither output fails the launch once its forward has
/// run, since the caller still holds what the forward reads.
#[test]
fn a_graph_without_the_named_outputs_fails_the_launch_after_its_forward() {
    let mut rt = bridge();
    serve(&rt, &named(), 2, 3);
    let mut chain = StepChain::new();
    let mut forward = FakeForward::new();
    let launched = chain.launch(
        &mut rt,
        &ReadyBatch::default(),
        None,
        fused(&mut forward, &ContextOutputs::positional(), None),
    );
    assert!(matches!(launched, Err(OverlapError(_))));
    assert_eq!(rt.synchronize_devices_calls(), 1);
    assert_eq!(chain.launches(), 0);
}

/// A verify step behind a verify step runs the feed over the staged buffers,
/// then the previous step's three outputs, then the row map and the token
/// offsets, and waits for the feed's submission before its own forward.
#[test]
fn a_verify_step_is_fed_in_the_helpers_input_order() {
    let mut rt = bridge();
    let names = named();
    let feed = packed(&mut rt, 1, false);
    let mut chain = StepChain::new();
    let mut forward = FakeForward::fed(&[601, 602, 603, 604]);

    serve_verify(&rt, &names, 8_800, &[1, 0, 2], 3);
    let first = chain
        .launch(
            &mut rt,
            &verify_batch(&[10, 11, 12], 3),
            None,
            fused(&mut forward, &names, Some(&feed)),
        )
        .expect("launches unfed");
    assert!(
        rt.wire_slot_calls().is_empty(),
        "nothing feeds the first step"
    );
    assert_eq!(rt.execution_order(), ["execute", "await", "record"]);

    serve_verify(&rt, &names, 8_810, &[0, 3], 3);
    // Request 11 finished; 12 moved to row 0 and 10 to row 1.
    let second = chain
        .launch(
            &mut rt,
            &verify_batch(&[12, 10], 3),
            Some(&first),
            fused(&mut forward, &names, Some(&feed)),
        )
        .expect("launches fed");
    assert_eq!(
        rt.execution_order()[3..],
        ["execute", "execute_after", "await", "record"],
        "the forward is launched behind the feed"
    );
    let wired = rt.wire_slot_calls();
    assert_eq!(
        wired.iter().map(|call| call.slot_idx).collect::<Vec<_>>(),
        [0, 1, 2, 3, 4, 5, 6, 7, 8]
    );
    assert_eq!(
        wired[..7]
            .iter()
            .map(|call| call.tensor_id)
            .collect::<Vec<_>>(),
        [601, 602, 603, 604, 8_800, 8_801, 8_802].map(Some),
        "destinations, then accepted counts, next tokens and drafts of the previous step"
    );
    let row_map = wired[7].tensor_id.expect("the row map is staged");
    let bytes = rt.device_bytes_id(row_map);
    let map: Vec<i64> = bytes
        .as_chunks::<8>()
        .0
        .iter()
        .map(|c| i64::from_ne_bytes(*c))
        .collect();
    assert_eq!(
        map,
        [1, 2, 0],
        "prev row -> row now; the finished request is out of range"
    );
    assert_eq!(second.fed_from(), Some(first.seq()));

    let parsed = chain.retire_spec(&mut rt, first, 3, 3).expect("parses");
    assert_eq!(parsed.num_accepted.as_slice(), [1, 0, 2]);
    let parsed = chain.retire_spec(&mut rt, second, 2, 3).expect("parses");
    assert_eq!(parsed.num_accepted.as_slice(), [0, 3]);
    assert_eq!(parsed.next_tokens.as_slice(), [900, 901]);
}

/// A verify step behind a context step is fed the token and drafts the
/// context step sampled for the rows whose prompt it finished. The feed reads
/// the context step's own accepted counts, none per row: the helper advances
/// a joining row by the one token the step commits, from the length the
/// scheduler stages one short of its prompt's end.
#[test]
fn a_verify_step_behind_a_context_step_is_fed_its_first_token_and_drafts() {
    let mut rt = bridge();
    let names = named();
    let feed = packed(&mut rt, 1, false);
    let mut chain = StepChain::new();
    let mut forward = FakeForward::fed(&[601, 602, 603]);

    serve(&rt, &names, 2, 3);
    let mut prompts = verify_batch(&[20, 21], 0);
    prompts.spec_plan = SpecStepPlan::Context;
    for seq in &mut prompts.sequences {
        seq.is_prefilling = true;
    }
    let context = chain
        .launch(&mut rt, &prompts, None, fused(&mut forward, &names, None))
        .expect("the context step launches");
    assert_eq!(context.rows(), [RequestId(20), RequestId(21)]);

    serve_verify(&rt, &names, 8_810, &[0, 0], 3);
    // Request 21 finished its prompt and joins; 30 was decoding already.
    let verify = chain
        .launch(
            &mut rt,
            &verify_batch(&[30, 21], 3),
            Some(&context),
            fused(&mut forward, &names, Some(&feed)),
        )
        .expect("launches fed from the context step");
    let wired = rt.wire_slot_calls();
    assert_eq!(
        wired.iter().map(|call| call.slot_idx).collect::<Vec<_>>(),
        [0, 1, 2, 3, 4, 5, 6, 7]
    );
    assert_eq!(
        [wired[3].tensor_id, wired[4].tensor_id, wired[5].tensor_id],
        [8_800, 8_801, 8_802].map(Some),
        "the context step's accepted counts, next tokens and drafts"
    );
    let map = wired[6].tensor_id.expect("the row map is staged");
    assert_eq!(i64s(&rt, map), [2, 1], "20 is not in the step; 21 is row 1");
    assert_eq!(verify.fed_from(), Some(context.seq()));
    assert_eq!(verify.fed_rows(), [RequestId(21)]);

    chain.retire_spec(&mut rt, context, 2, 3).expect("parses");
    chain.retire_spec(&mut rt, verify, 2, 3).expect("parses");
}

/// A verify step behind a mixed context step reads the context step's own
/// accepted counts on the device, none per row: the helper advances each row
/// by the one token the step commits, a prompt row's too, which the
/// scheduler stages one short of its prompt's end. Nothing is staged.
#[test]
fn a_verify_step_behind_a_mixed_context_step_reads_its_graph_counts() {
    let mut rt = bridge();
    let names = named();
    let feed = packed(&mut rt, 1, false);
    let mut chain = StepChain::new();
    let mut forward = FakeForward::fed(&[601, 602, 603]);

    serve(&rt, &names, 2, 3);
    let mut mixed = verify_batch(&[20, 21], 0);
    mixed.spec_plan = SpecStepPlan::Context;
    mixed.sequences[0].is_prefilling = true;
    let context = chain
        .launch(&mut rt, &mixed, None, fused(&mut forward, &names, None))
        .expect("the mixed context step launches");

    serve_verify(&rt, &names, 8_810, &[0, 0], 3);
    let verify = chain
        .launch(
            &mut rt,
            &verify_batch(&[21, 20], 3),
            Some(&context),
            fused(&mut forward, &names, Some(&feed)),
        )
        .expect("launches fed from the mixed step");
    let wired = rt.wire_slot_calls();
    assert_eq!(
        wired[3].tensor_id,
        Some(8_800),
        "the context step's own counts"
    );
    assert_eq!(verify.fed_rows(), [RequestId(21), RequestId(20)]);

    chain.retire_spec(&mut rt, context, 2, 3).expect("parses");
    chain.retire_spec(&mut rt, verify, 2, 3).expect("parses");
}

/// A forward with nothing to write refuses the feed rather than launching a
/// step whose inputs are stale.
#[test]
fn a_forward_without_feed_destinations_refuses_a_fed_launch() {
    let mut rt = bridge();
    let names = named();
    let feed = packed(&mut rt, 1, false);
    let mut chain = StepChain::new();
    let mut forward = FakeForward::new();
    serve_verify(&rt, &names, 8_800, &[1], 3);
    let first = chain
        .launch(
            &mut rt,
            &verify_batch(&[10], 3),
            None,
            fused(&mut forward, &names, Some(&feed)),
        )
        .expect("launches unfed");
    let second = chain.launch(
        &mut rt,
        &verify_batch(&[10], 3),
        Some(&first),
        fused(&mut forward, &names, Some(&feed)),
    );
    assert!(matches!(second, Err(OverlapError(_))));
}

/// A verify batch of `ids` split across replicas at `splits`.
fn replica_batch(ids: &[u64], k: usize, splits: &[usize]) -> ReadyBatch {
    ReadyBatch {
        data_parallel_splits: splits.iter().copied().collect(),
        ..verify_batch(ids, k)
    }
}

/// A data-parallel feed takes the destinations, the previous step's outputs,
/// the row map and the token offsets, then the launched batch's replica row
/// bounds, borrowed from the host. The row map
/// stays global: a request keeps its replica, and the bounds route each
/// row's bump to its replica's devices.
#[test]
fn a_data_parallel_verify_step_is_fed_its_replica_bounds_after_the_row_map() {
    let mut rt = bridge().with_scalar_recording();
    let names = named();
    let feed = packed(&mut rt, 2, false);
    let mut chain = StepChain::new();
    // Tokens, drafts, then one group's lengths on each of two devices.
    let mut forward = FakeForward::fed(&[601, 602, 603, 604]);

    serve_verify(&rt, &names, 8_800, &[1, 0, 2], 3);
    let first = chain
        .launch(
            &mut rt,
            &replica_batch(&[10, 11, 12], 3, &[0, 2, 3]),
            None,
            fused(&mut forward, &names, Some(&feed)),
        )
        .expect("launches unfed");
    assert!(
        rt.wire_scalar_slot_calls().is_empty(),
        "nothing feeds the first step"
    );

    serve_verify(&rt, &names, 8_810, &[0, 3, 1], 3);
    // Request 11 finished: replica 0 keeps 10, replica 1 keeps 12 and takes
    // the new request 13.
    let second = chain
        .launch(
            &mut rt,
            &replica_batch(&[10, 12, 13], 3, &[0, 1, 3]),
            Some(&first),
            fused(&mut forward, &names, Some(&feed)),
        )
        .expect("launches fed");
    let wired = rt.wire_slot_calls();
    assert_eq!(
        wired.iter().map(|call| call.slot_idx).collect::<Vec<_>>(),
        [0, 1, 2, 3, 4, 5, 6, 7, 8]
    );
    let row_map = wired[7].tensor_id.expect("the row map is staged");
    let map: Vec<i64> = rt
        .device_bytes_id(row_map)
        .as_chunks::<8>()
        .0
        .iter()
        .map(|c| i64::from_ne_bytes(*c))
        .collect();
    assert_eq!(
        map,
        [0, 3, 1],
        "global rows; the finished request is out of range"
    );
    let scalars = rt.wire_scalar_slot_calls();
    assert_eq!(scalars.len(), 1);
    assert_eq!(
        scalars[0].slot_idx, 9,
        "the bounds follow the token offsets"
    );
    assert_eq!(scalars[0].shape, [3]);
    assert_eq!(scalars[0].dtype, Dtype::Int64);
    let (slot, bytes) = &rt.wire_scalar_slot_values()[0];
    assert_eq!(*slot, 9);
    let bounds: Vec<i64> = bytes
        .as_chunks::<8>()
        .0
        .iter()
        .map(|c| i64::from_ne_bytes(*c))
        .collect();
    assert_eq!(
        bounds,
        [0, 1, 3],
        "the launched batch's bounds, not the step in flight's"
    );

    chain.retire_spec(&mut rt, first, 3, 3).expect("parses");
    chain.retire_spec(&mut rt, second, 3, 3).expect("parses");
}

fn i64s(rt: &FakeBridge, id: u32) -> Vec<i64> {
    rt.device_bytes_id(id)
        .as_chunks::<8>()
        .0
        .iter()
        .map(|c| i64::from_ne_bytes(*c))
        .collect()
}

/// A mixed step is fed through the mixed build: the row map, then each
/// previous row's token offset in the packed token input, then the replica
/// bounds. A row the mixed step still prefills is skipped in both, since
/// the host stages its chunk and length.
#[test]
fn a_mixed_step_is_fed_each_bonus_token_at_its_token_offset() {
    let mut rt = bridge().with_scalar_recording();
    let names = named();
    let feed = packed(&mut rt, 1, false);
    let mut chain = StepChain::new();
    let mut forward = FakeForward::fed(&[601, 602, 603]);

    serve_verify(&rt, &names, 8_800, &[1, 0, 2], 3);
    let first = chain
        .launch(
            &mut rt,
            &verify_batch(&[10, 11, 12], 3),
            None,
            fused(&mut forward, &names, Some(&feed)),
        )
        .expect("launches unfed");

    serve_verify(&rt, &names, 8_810, &[0, 0, 0, 0], 3);
    // Request 20 joins with a five-token prompt chunk ahead of the decode
    // rows; 11 is (artificially) still prefilling a chunk.
    let mut mixed = verify_batch(&[20, 12, 10, 11], 3);
    mixed.sequences[0].is_prefilling = true;
    mixed.sequences[3].is_prefilling = true;
    mixed.row_offsets = [0, 5, 9, 13, 16].into_iter().collect();
    mixed.tokens = std::iter::repeat_n(7, 16).collect();
    let second = chain
        .launch(
            &mut rt,
            &mixed,
            Some(&first),
            fused(&mut forward, &names, Some(&feed)),
        )
        .expect("launches fed");
    let wired = rt.wire_slot_calls();
    assert_eq!(
        wired.iter().map(|call| call.slot_idx).collect::<Vec<_>>(),
        [0, 1, 2, 3, 4, 5, 6, 7]
    );
    let row_map = wired[6].tensor_id.expect("the row map is staged");
    assert_eq!(
        i64s(&rt, row_map),
        [2, 4, 1],
        "the prefilling row is skipped"
    );
    let offsets = wired[7].tensor_id.expect("the token offsets are staged");
    assert_eq!(
        i64s(&rt, offsets),
        [9, 16, 5],
        "each bonus token lands at its row's token offset"
    );
    let scalars = rt.wire_scalar_slot_calls();
    assert_eq!(scalars.len(), 1);
    assert_eq!(scalars[0].slot_idx, 8, "the bounds follow the offsets");

    chain.retire_spec(&mut rt, first, 3, 3).expect("parses");
    chain.retire_spec(&mut rt, second, 4, 3).expect("parses");
}

/// A verify step behind a mixed step feeds the prompt row that step
/// finished, now decoding, the graph's count for it: none of its MAGIC
/// drafts accepted, so the helper advances it by one token from the length
/// the scheduler stages one short of its prompt's end. The decode rows'
/// counts are the graph's too, and nothing is staged or copied for them.
#[test]
fn a_prompt_row_a_mixed_step_finished_feeds_its_graph_count() {
    let mut rt = bridge().with_scalar_recording();
    let names = named();
    let feed = packed(&mut rt, 1, false);
    let mut chain = StepChain::new();
    let mut forward = FakeForward::fed(&[601, 602, 603]);

    serve_verify(&rt, &names, 8_800, &[0, 2, 1], 3);
    // Request 20 finishes its five-token prompt beside two decode rows.
    let mut mixed = verify_batch(&[10, 20, 11], 3);
    mixed.sequences[1].is_prefilling = true;
    mixed.row_offsets = [0, 1, 6, 7].into_iter().collect();
    mixed.tokens = std::iter::repeat_n(7, 7).collect();
    let first = chain
        .launch(
            &mut rt,
            &mixed,
            None,
            fused(&mut forward, &names, Some(&feed)),
        )
        .expect("launches unfed");

    serve_verify(&rt, &names, 8_810, &[0, 0, 0], 3);
    let copies = rt.copy_tensor_range_calls().len();
    let second = chain
        .launch(
            &mut rt,
            &verify_batch(&[10, 20, 11], 3),
            Some(&first),
            fused(&mut forward, &names, Some(&feed)),
        )
        .expect("launches fed");
    let wired = rt.wire_slot_calls();
    assert_eq!(wired[3].tensor_id, Some(8_800), "the graph's counts");
    assert_eq!(rt.copy_tensor_range_calls().len(), copies, "no device copy");

    chain.retire_spec(&mut rt, first, 3, 3).expect("parses");
    chain.retire_spec(&mut rt, second, 3, 3).expect("parses");
}

/// A mixed step whose forward replays a cached prompt row's boundary token
/// stages one token more for that row, so each bonus token lands at its
/// row's offset in the replayed forward, past every boundary ahead of it.
#[test]
fn a_replayed_mixed_step_lands_each_bonus_token_past_the_boundaries() {
    let mut rt = bridge().with_scalar_recording();
    let names = named();
    let feed = packed(&mut rt, 1, false);
    let mut chain = StepChain::new();
    let mut forward = FakeForward::fed(&[601, 602, 603]);
    serve_verify(&rt, &names, 8_800, &[1, 0, 2], 3);
    let first = chain
        .launch(
            &mut rt,
            &verify_batch(&[10, 11, 12], 3),
            None,
            fused(&mut forward, &names, Some(&feed)),
        )
        .expect("launches unfed");

    serve_verify(&rt, &names, 8_810, &[0, 0, 0, 0], 3);
    let mut mixed = verify_batch(&[20, 12, 10, 11], 3);
    mixed.sequences[0].is_prefilling = true;
    mixed.sequences[3].is_prefilling = true;
    mixed.row_offsets = [0, 5, 9, 13, 16].into_iter().collect();
    mixed.tokens = std::iter::repeat_n(7, 16).collect();
    // The forward replays request 20's boundary: its row runs 6 tokens.
    let mut replayed = mixed.clone();
    replayed.row_offsets = [0, 6, 10, 14, 17].into_iter().collect();
    replayed.tokens = std::iter::repeat_n(7, 17).collect();
    let second = chain
        .launch(
            &mut rt,
            &mixed,
            Some(&first),
            Step {
                forward_batch: Some(&replayed),
                ..fused(&mut forward, &names, Some(&feed))
            },
        )
        .expect("launches fed");
    let wired = rt.wire_slot_calls();
    let offsets = wired[7].tensor_id.expect("the token offsets are staged");
    assert_eq!(
        i64s(&rt, offsets),
        [10, 17, 6],
        "each bonus token lands at its row's offset in the replayed forward"
    );
    chain.retire_spec(&mut rt, first, 3, 3).expect("parses");
    chain.retire_spec(&mut rt, second, 4, 3).expect("parses");
}

/// A data-parallel batch whose bounds are not the feed's replica split
/// fails the launch before the feed runs: the helper would bump a replica's
/// lengths with another's rows.
#[test]
fn a_data_parallel_feed_refuses_bounds_for_another_replica_split() {
    let mut rt = bridge();
    let names = named();
    let feed = packed(&mut rt, 2, false);
    let mut chain = StepChain::new();
    let mut forward = FakeForward::fed(&[601, 602, 603, 604]);
    serve_verify(&rt, &names, 8_800, &[1, 0], 3);
    let first = chain
        .launch(
            &mut rt,
            &replica_batch(&[10, 11], 3, &[0, 1, 2]),
            None,
            fused(&mut forward, &names, Some(&feed)),
        )
        .expect("launches unfed");
    for splits in [&[][..], &[0, 2][..], &[0, 1, 1][..]] {
        let second = chain.launch(
            &mut rt,
            &replica_batch(&[10, 11], 3, splits),
            Some(&first),
            fused(&mut forward, &names, Some(&feed)),
        );
        assert!(matches!(second, Err(OverlapError(_))), "{splits:?}");
    }
    assert!(rt.wire_slot_calls().is_empty(), "no feed was wired");
}

/// A step of a graph that samples its proposals hands over its draft
/// distributions on the device, one per replica in replica order, read back
/// to no pad, so the step behind it reads them while it is in flight; a
/// graph that names them and does not return each fails the launch.
#[test]
fn a_step_hands_over_its_draft_distributions_without_reading_them_back() {
    let mut rt = bridge();
    let names = ContextOutputs {
        next_draft_probs: vec![
            "next_draft_probs".to_owned(),
            "next_draft_probs_1".to_owned(),
        ],
        ..named()
    };
    serve(&rt, &names, 2, 3);
    let mut chain = StepChain::new();
    let mut forward = FakeForward::new();
    let batch = ReadyBatch::default();
    assert!(
        chain
            .launch(&mut rt, &batch, None, fused(&mut forward, &names, None))
            .is_err(),
        "a named output the forward did not return"
    );

    rt.set_map_lookup("next_draft_probs", 8803);
    assert!(
        chain
            .launch(&mut rt, &batch, None, fused(&mut forward, &names, None))
            .is_err(),
        "one replica's distributions missing"
    );
    rt.set_map_lookup("next_draft_probs_1", 8804);
    let mut launched = chain
        .launch(&mut rt, &batch, None, fused(&mut forward, &names, None))
        .expect("every named output returned");
    assert_eq!(rt.host_pad_addrs().len(), 2, "no pad for the distributions");
    let probs = launched.take_next_draft_probs();
    assert_eq!(probs.len(), 2, "one per replica");
    assert!(probs.iter().all(|probs| !probs.is_null()));
    assert!(
        launched.take_next_draft_probs().is_empty(),
        "handed over once"
    );
    chain.retire_spec(&mut rt, launched, 2, 3).expect("parses");

    let mut argmax = chain
        .launch(&mut rt, &batch, None, fused(&mut forward, &named(), None))
        .expect("launches");
    assert!(argmax.take_next_draft_probs().is_empty());
    chain.retire_spec(&mut rt, argmax, 2, 3).expect("parses");
}

/// Scripts a score-on graph's confidence outputs beside `serve_verify`'s
/// three at `base`: scores at `base + 3` encoded per step and row, one int32
/// verified length per row at `base + 4`.
fn serve_confidence(
    rt: &mut FakeBridge,
    names: &ContextOutputs,
    base: u32,
    step: usize,
    rows: usize,
) {
    // The rig's `script_confidence_values` width: the export's block size.
    let width = 5;
    crate::unified_test_rig::script_confidence_values(
        rt,
        names.draft_scores.as_deref().expect("the scores are named"),
        base + 3,
        rows,
        |i| f32::from(u16::try_from(100 * step + i / width).expect("score fits u16")),
    );
    let lengths: Vec<i32> = (0..rows)
        .map(|r| i32::try_from(step + r + 1).expect("length fits i32"))
        .collect();
    rt.set_map_lookup(
        names
            .verify_lengths
            .as_deref()
            .expect("the lengths are named"),
        base + 4,
    );
    rt.set_tensor_meta(
        base + 4,
        FakeTensorMeta {
            dtype: Dtype::Int32,
            num_elements: rows,
            data: lengths.iter().flat_map(|v| v.to_ne_bytes()).collect(),
        },
    );
}

/// Retires interleave out of order, and each step decodes the values of the
/// generation that launched it, not the latest scripts'.
#[test]
fn an_out_of_order_retire_reads_its_own_generations_scores_and_lengths() {
    const WIDTH: usize = 5;
    let mut rt = bridge();
    let names = ContextOutputs {
        draft_scores: Some("next_draft_scores".to_owned()),
        verify_lengths: Some("verify_lengths".to_owned()),
        ..named()
    };
    let feed = packed(&mut rt, 1, false);
    let mut chain = StepChain::new();
    let mut forward = FakeForward::fed(&[601, 602, 603]);
    let rows = 2;

    serve_verify(&rt, &names, 8_800, &[0, 0], WIDTH);
    serve_confidence(&mut rt, &names, 8_800, 0, rows);
    let first = chain
        .launch(
            &mut rt,
            &verify_batch(&[10, 11], WIDTH),
            None,
            fused(&mut forward, &names, Some(&feed)),
        )
        .expect("launches unfed");
    assert_eq!(
        rt.tensor_num_elements(
            first
                .feed_outputs()
                .expect("a fused step")
                .2
                .expect("the feed carries scores")
        ),
        rows * WIDTH,
    );

    serve_verify(&rt, &names, 8_810, &[0, 0], WIDTH);
    serve_confidence(&mut rt, &names, 8_810, 1, rows);
    let second = chain
        .launch(
            &mut rt,
            &verify_batch(&[10, 11], WIDTH),
            Some(&first),
            fused(&mut forward, &names, Some(&feed)),
        )
        .expect("launches fed");

    // The first retires before the third launches, and reads its own
    // generation's confidence outputs, not the latest scripts'.
    let first = chain
        .retire_spec(&mut rt, first, rows, WIDTH)
        .expect("parses");
    assert_eq!(first.next_tokens.as_slice(), [900, 901]);
    let scores = first.next_draft_scores.expect("the step carries scores");
    assert_eq!(scores[0].as_slice(), [0.0; WIDTH]);
    assert_eq!(scores[1].as_slice(), [1.0; WIDTH]);
    assert_eq!(
        first
            .verify_lengths
            .expect("the step carries lengths")
            .as_slice(),
        [1, 2]
    );

    serve_verify(&rt, &names, 8_820, &[0, 0], WIDTH);
    serve_confidence(&mut rt, &names, 8_820, 2, rows);
    let third = chain
        .launch(
            &mut rt,
            &verify_batch(&[10, 11], WIDTH),
            Some(&second),
            fused(&mut forward, &names, Some(&feed)),
        )
        .expect("launches fed");

    // The second retires after the third launched, still reading its own
    // generation's values.
    let second = chain
        .retire_spec(&mut rt, second, rows, WIDTH)
        .expect("parses");
    let scores = second.next_draft_scores.expect("the step carries scores");
    assert_eq!(scores[0].as_slice(), [100.0; WIDTH]);
    assert_eq!(scores[1].as_slice(), [101.0; WIDTH]);
    assert_eq!(
        second
            .verify_lengths
            .expect("the step carries lengths")
            .as_slice(),
        [2, 3]
    );

    let third = chain
        .retire_spec(&mut rt, third, rows, WIDTH)
        .expect("parses");
    let scores = third.next_draft_scores.expect("the step carries scores");
    assert_eq!(scores[0].as_slice(), [200.0; WIDTH]);
    assert_eq!(scores[1].as_slice(), [201.0; WIDTH]);
    assert_eq!(
        third
            .verify_lengths
            .expect("the step carries lengths")
            .as_slice(),
        [3, 4]
    );
    assert_eq!(
        rt.copy_tensor_to_host_calls(),
        0,
        "every readback landed in a pad"
    );
}

/// A named confidence output that the map lacks, or returns as the wrong
/// dtype, fails the launch: the launch path has no ABI validation, so the
/// dtype check is its only guard.
#[test]
fn a_missing_or_mistyped_confidence_output_fails_the_launch() {
    for mistyped in [false, true] {
        let mut rt = bridge();
        let names = ContextOutputs {
            draft_scores: Some("next_draft_scores".to_owned()),
            verify_lengths: Some("verify_lengths".to_owned()),
            ..named()
        };
        serve(&rt, &names, 2, 3);
        if mistyped {
            rt.set_map_lookup("next_draft_scores", 8_803);
            rt.set_tensor_meta(
                8_803,
                FakeTensorMeta {
                    dtype: Dtype::Int32,
                    num_elements: 6,
                    data: vec![0; 24],
                },
            );
        }
        let mut chain = StepChain::new();
        let mut forward = FakeForward::new();
        let launched = chain.launch(
            &mut rt,
            &ReadyBatch::default(),
            None,
            fused(&mut forward, &names, None),
        );
        assert!(matches!(launched, Err(OverlapError(_))));
        assert_eq!(rt.synchronize_devices_calls(), 1);
        assert_eq!(chain.launches(), 0);
    }
}

/// The `_scores` build's scores destination is flat: the helper declares
/// `input2` as a rank-1 `[rows * k]` float32 buffer, so the feed wires a
/// flat view of the staged `[rows, k]` scores, never the rank-2 view itself.
#[test]
fn a_scores_feed_wires_its_destination_flat() {
    const WIDTH: usize = 5;
    let mut rt = bridge();
    let names = ContextOutputs {
        draft_scores: Some("next_draft_scores".to_owned()),
        verify_lengths: Some("verify_lengths".to_owned()),
        ..named()
    };
    let feed = packed(&mut rt, 1, true);
    let mut chain = StepChain::new();
    // Tokens, drafts, then the scores destination: a `[rows, k]` staged
    // view, whose element count the feed reads its width from.
    rt.set_tensor_meta(
        603,
        FakeTensorMeta {
            dtype: Dtype::Float32,
            num_elements: 2 * WIDTH,
            data: vec![],
        },
    );
    let mut forward = FakeForward::fed(&[601, 602, 603]);

    serve_verify(&rt, &names, 8_800, &[1, 0], WIDTH);
    serve_confidence(&mut rt, &names, 8_800, 0, 2);
    let first = chain
        .launch(
            &mut rt,
            &verify_batch(&[10, 11], WIDTH),
            None,
            fused(&mut forward, &names, Some(&feed)),
        )
        .expect("launches unfed");

    serve_verify(&rt, &names, 8_810, &[0, 1], WIDTH);
    serve_confidence(&mut rt, &names, 8_810, 1, 2);
    let _second = chain
        .launch(
            &mut rt,
            &verify_batch(&[10, 11], WIDTH),
            Some(&first),
            fused(&mut forward, &names, Some(&feed)),
        )
        .expect("launches fed");

    let wired = rt.wire_slot_calls();
    let scores = wired
        .iter()
        .find(|call| call.slot_idx == 2)
        .expect("the scores destination is wired");
    let flat = scores.tensor_id.expect("a staged view");
    assert_ne!(
        flat, 603,
        "the feed takes a flat view, not the rank-2 staged scores"
    );
    let view = (rt.create_view_calls().into_iter())
        .find(|call| call.view_id == flat)
        .expect("the destination is a view the bridge made");
    assert_eq!(view.src_id, Some(603));
    assert_eq!(view.dtype, Dtype::Float32);
    assert_eq!(
        view.new_shape,
        [10],
        "the helper's rank-1 `[rows * k]` scores buffer"
    );
}

/// A retire whose confidence decode fails still returns both confidence
/// pads to the pool: a failed decode of either must not orphan the other's
/// staged pad. Both failure orders run as cases.
#[test]
fn a_failed_confidence_decode_still_returns_every_staged_pad() {
    const ROWS: usize = 2;
    const WIDTH: usize = 5;
    for short in [
        // A scores payload too short for its rows × width: the retire's
        // scores decode fails after the lengths pad was staged beside it.
        (8_803u32, Dtype::Float32, 2usize, 8usize),
        // A lengths payload too short for its rows: the retire's lengths
        // decode fails after the scores pad was staged beside it.
        (8_804, Dtype::Int32, 1, 4),
    ] {
        let (id, dtype, num_elements, bytes) = short;
        let mut rt = bridge();
        let names = ContextOutputs {
            draft_scores: Some("next_draft_scores".to_owned()),
            verify_lengths: Some("verify_lengths".to_owned()),
            ..named()
        };
        let feed = packed(&mut rt, 1, false);
        let mut chain = StepChain::new();
        let mut forward = FakeForward::fed(&[601, 602, 603]);

        serve_verify(&rt, &names, 8_800, &[0, 0], WIDTH);
        serve_confidence(&mut rt, &names, 8_800, 0, ROWS);
        rt.set_tensor_meta(
            id,
            FakeTensorMeta {
                dtype,
                num_elements,
                data: vec![0; bytes],
            },
        );
        let launched = chain
            .launch(
                &mut rt,
                &verify_batch(&[10, 11], WIDTH),
                None,
                fused(&mut forward, &names, Some(&feed)),
            )
            .expect("launches with both confidence pads staged");
        // Five pads in flight: accepted, tokens, drafts, scores, lengths.
        let in_flight = rt.host_pad_addrs().len();
        assert_eq!(in_flight, 5, "the launch staged every readback pad");
        assert!(
            chain.retire_spec(&mut rt, launched, ROWS, WIDTH).is_err(),
            "the short payload fails the decode"
        );
        assert_eq!(
            rt.host_pad_addrs().len(),
            in_flight,
            "no pad was freed: the retire owns them until it returns"
        );

        // The next launch takes every pad from the pool, including the confidence pad the
        // failed retire returned, so none allocates.
        serve_verify(&rt, &names, 8_810, &[0, 0], WIDTH);
        serve_confidence(&mut rt, &names, 8_810, 1, ROWS);
        let mut forward = FakeForward::fed(&[601, 602, 603]);
        let again = chain
            .launch(
                &mut rt,
                &verify_batch(&[10, 11], WIDTH),
                None,
                fused(&mut forward, &names, Some(&feed)),
            )
            .expect("launches again");
        assert_eq!(
            rt.host_pad_addrs().len(),
            in_flight,
            "the failed retire returned every pad, so this launch allocates none"
        );
        chain
            .retire_spec(&mut rt, again, ROWS, WIDTH)
            .expect("parses");
    }
}

/// Warmup presizes the two steps' token pads and confidence pads: ten, not
/// the six a score-free boot needs.
#[test]
fn warm_pads_cover_two_per_row_scores_steps_in_flight() {
    const ROWS: usize = 4;
    const WIDTH: usize = 5;
    let mut rt = bridge();
    let names = ContextOutputs {
        draft_scores: Some("next_draft_scores".to_owned()),
        verify_lengths: Some("verify_lengths".to_owned()),
        ..named()
    };
    serve_verify(&rt, &names, 8_800, &[0, 0, 0, 0], WIDTH);
    serve_confidence(&mut rt, &names, 8_800, 0, ROWS);
    let mut chain = StepChain::new();
    chain.warmup_pads(&mut rt, ROWS, WIDTH, true);
    assert_eq!(
        rt.host_pad_addrs().len(),
        10,
        "two steps' token and confidence pads: (3 + 2) × 2"
    );
    let feed = packed(&mut rt, 1, false);
    let mut forward = FakeForward::fed(&[601, 602, 603]);
    let batch = verify_batch(&[1, 2, 3, 4], WIDTH);
    let first = chain
        .launch(
            &mut rt,
            &batch,
            None,
            fused(&mut forward, &names, Some(&feed)),
        )
        .expect("launches");
    let second = chain
        .launch(
            &mut rt,
            &batch,
            None,
            fused(&mut forward, &names, Some(&feed)),
        )
        .expect("launches");
    assert_eq!(
        rt.host_pad_addrs().len(),
        10,
        "no launch allocates: the presized pool covers both steps' readbacks"
    );
    for step in [first, second] {
        chain
            .retire_spec(&mut rt, step, ROWS, WIDTH)
            .expect("parses");
    }
}

// ---- Sampled steps ----------------------------------------------------------

/// A sampler that dispatches one device execution, whose `output0` holds the
/// tokens [`serve_tokens`] scripts.
struct FakeSampler {
    model: engine_core::ModelHandle,
    inputs: TensorMapHandle,
    /// The logits tensor a scoring step reads, its row width and sampleable
    /// prefix.
    scoring: Option<(u32, usize, usize)>,
    /// The forward's logits output, by name, when the sampler chains onto
    /// an eager forward in flight, as the artifact's sampler does.
    chains: Option<&'static str>,
}

// SAFETY: the tests drive these inert sentinel handles on one thread.
unsafe impl Sync for FakeSampler {}

impl FakeSampler {
    fn new() -> Self {
        Self {
            model: engine_core::ModelHandle::test_sentinel(8),
            inputs: TensorMapHandle::test_sentinel(2),
            scoring: None,
            chains: None,
        }
    }
}

impl Sampler for FakeSampler {
    fn sample(
        &mut self,
        _: &mut dyn RuntimeBridge,
        _: &mut TensorMapHandle,
        _: &ReadyBatch,
    ) -> SmallVec<[SampledToken; 32]> {
        unreachable!("the chain samples asynchronously")
    }

    fn dispatch_async_from(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        _: &mut TensorMapHandle,
        _: &ReadyBatch,
    ) -> Option<AsyncExecToken> {
        Some(rt.execute_model_async_with(&self.model, &mut self.inputs))
    }

    fn dispatch_chained(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        forward: &AsyncExecToken,
        _: &ReadyBatch,
    ) -> Option<AsyncExecToken> {
        let logits = self.chains?;
        Some(rt.execute_chained_async_keep(
            forward,
            &self.model,
            &mut self.inputs,
            logits,
            "input0",
        ))
    }

    fn label_logits(
        &mut self,
        _: &mut dyn RuntimeBridge,
        _: &mut TensorMapHandle,
    ) -> Option<engine_core::traits::LabelLogits> {
        let (logits, vocab_size, sampleable_vocab) = self.scoring?;
        Some(engine_core::traits::LabelLogits {
            logits: TensorHandle::test_sentinel(logits),
            vocab_size,
            sampleable_vocab,
        })
    }
}

/// Scripts the sampler's `output0` as int64 `tokens` under tensor `id`.
fn serve_tokens(rt: &FakeBridge, id: u32, tokens: &[i64]) {
    rt.set_map_lookup("output0", id);
    rt.set_tensor_meta(
        id,
        FakeTensorMeta {
            dtype: Dtype::Int64,
            num_elements: tokens.len(),
            data: tokens.iter().flat_map(|v| v.to_ne_bytes()).collect(),
        },
    );
}

/// One-token rows for the requests `ids`, a prompt row of three tokens where
/// `prompt` holds.
fn rows(ids: &[u64], prompt: &[bool]) -> ReadyBatch {
    let mut offsets = vec![0u32];
    let sequences = (ids.iter().enumerate())
        .map(|(row, &id)| {
            let prefilling = prompt.get(row).copied().unwrap_or(false);
            offsets.push(offsets[row] + if prefilling { 3 } else { 1 });
            engine_core::SequenceInfo {
                id: RequestId(id),
                is_prefilling: prefilling,
                ..Default::default()
            }
        })
        .collect();
    let tokens = *offsets.last().expect("one offset per row and one more");
    ReadyBatch {
        sequences,
        tokens: (0..i64::from(tokens)).collect(),
        row_offsets: offsets.into_iter().collect(),
        ..Default::default()
    }
}

/// A sampled step over `forward`, fed by `feed`.
fn sampled<'a>(
    forward: &'a mut FakeForward,
    sampler: &'a mut FakeSampler,
    feed: Option<&'a FeedModel>,
) -> Step<'a, FakeForward> {
    Step {
        forward,
        feed,
        capture: None,
        outputs: Outputs::Sampled(sampler),
        forward_batch: None,
    }
}

/// A sampled step's retired tokens.
fn tokens(chain: &mut StepChain, rt: &mut FakeBridge, launched: LaunchedBatch) -> Vec<i64> {
    let retired = chain
        .retire(
            rt,
            launched,
            Outputs::Sampled(&mut FakeSampler::new()),
            None,
            0,
        )
        .expect("retires");
    let Ok(Retired::Tokens(tokens)) = retired.outputs else {
        panic!("a sampled step's tokens");
    };
    tokens
        .iter()
        .map(|token| token.get().unwrap_or(-1))
        .collect()
}

/// A sampled step awaits its forward's submission, dispatches its sampler,
/// awaits that, reads the tokens back into a pad and records the event behind
/// it. Two steps in flight read their own pads after their own events.
#[test]
fn a_sampled_step_reads_its_tokens_back_behind_its_sampler() {
    let mut rt = bridge();
    let mut chain = StepChain::new();
    let mut forward = FakeForward::new();
    let mut sampler = FakeSampler::new();
    serve_tokens(&rt, 9_001, &[5, 6]);
    let first = chain
        .launch(
            &mut rt,
            &rows(&[1, 2], &[]),
            None,
            sampled(&mut forward, &mut sampler, None),
        )
        .expect("launches")
        .into_launched(rows(&[1, 2], &[]));
    assert_eq!(
        rt.execution_order(),
        ["execute", "await", "execute", "await", "record"]
    );
    assert!(
        rt.wire_slot_calls().is_empty(),
        "nothing feeds the first step"
    );
    serve_tokens(&rt, 9_002, &[7, 8]);
    let second = chain
        .launch(
            &mut rt,
            &rows(&[3, 4], &[]),
            None,
            sampled(&mut forward, &mut sampler, None),
        )
        .expect("launches")
        .into_launched(rows(&[3, 4], &[]));
    assert_eq!(rt.host_pad_addrs().len(), 2, "one pad per step in flight");
    let held = |chain: &StepChain| {
        (chain.fed_from_tokens.as_deref()).map(|out| std::ptr::from_ref(out).cast::<()>())
    };
    assert!(held(&chain).is_none());
    assert_eq!(tokens(&mut chain, &mut rt, first), [5, 6]);
    // The second step fed from the first's sampler output on the stream, so
    // the chain holds that output until the second retires.
    let first_out = held(&chain).expect("the first step's sampler output");
    assert_eq!(tokens(&mut chain, &mut rt, second), [7, 8]);
    assert_ne!(
        held(&chain),
        Some(first_out),
        "the second retire releases it"
    );
    assert_eq!(rt.copy_tensor_to_host_calls(), 0, "no blocking read");
    assert_eq!(chain.launches(), 2);
}

/// Without page-locked pads the retire reads the tokens with the blocking
/// copy after the event, and parses the same tokens.
#[test]
fn without_pads_a_sampled_retire_reads_blocking() {
    let mut rt = FakeBridge::new().with_execute_recording();
    let mut chain = StepChain::new();
    let mut forward = FakeForward::new();
    let mut sampler = FakeSampler::new();
    serve_tokens(&rt, 9_001, &[5, 6]);
    let launched = chain
        .launch(
            &mut rt,
            &rows(&[1, 2], &[]),
            None,
            sampled(&mut forward, &mut sampler, None),
        )
        .expect("launches")
        .into_launched(rows(&[1, 2], &[]));
    assert_eq!(tokens(&mut chain, &mut rt, launched), [5, 6]);
    assert_eq!(rt.copy_tensor_to_host_calls(), 1);
}

/// A sampler output map without tokens fails the launch.
#[test]
fn a_sampler_output_without_tokens_fails_the_launch() {
    let mut rt = bridge();
    let mut chain = StepChain::new();
    let mut forward = FakeForward::new();
    let mut sampler = FakeSampler::new();
    let launched = chain.launch(
        &mut rt,
        &rows(&[1], &[]),
        None,
        sampled(&mut forward, &mut sampler, None),
    );
    assert!(matches!(launched, Err(OverlapError(_))));
    assert_eq!(chain.launches(), 0);
}

/// The registry's token feed writes each of the previous step's sampled
/// tokens at its row's token offset in the staged token input, skipping a
/// token past the previous step's rows and a row this step still prefills,
/// and the forward that reads it is launched behind it.
#[test]
fn a_token_feed_writes_each_continuing_rows_token_at_its_offset() {
    let mut rt = bridge();
    let feed = FeedModel::load(&mut rt, "feed.mef", FeedLayout::Tokens);
    let mut chain = StepChain::new();
    let mut forward = FakeForward::fed(&[601]);
    let mut sampler = FakeSampler::new();
    // Three tokens for two rows: the sampler's output is padded.
    serve_tokens(&rt, 9_001, &[5, 6, 0]);
    let first = chain
        .launch(
            &mut rt,
            &rows(&[1, 2, 3], &[false, false, true]),
            None,
            sampled(&mut forward, &mut sampler, Some(&feed)),
        )
        .expect("launches unfed");
    serve_tokens(&rt, 9_002, &[7, 8, 9]);
    let order = rt.execution_order().len();
    // Request 3 still prefills; 2 moved to row 0 and 1 to row 2, past it.
    let batch = rows(&[2, 3, 1], &[false, true, false]);
    let second = chain
        .launch(
            &mut rt,
            &batch,
            Some(&first),
            sampled(&mut forward, &mut sampler, Some(&feed)),
        )
        .expect("launches fed");
    assert_eq!(
        rt.execution_order()[order..],
        [
            "execute",
            "execute_after",
            "await",
            "execute",
            "await",
            "record"
        ],
        "the forward is launched behind the feed"
    );
    let wired = rt.wire_slot_calls();
    assert_eq!(
        wired
            .iter()
            .map(|call| (call.slot_idx, call.tensor_id))
            .collect::<Vec<_>>()[..2],
        [(0, Some(601)), (1, Some(9_001))],
        "the staged tokens, then the previous step's"
    );
    let offsets = i64s(&rt, wired[2].tensor_id.expect("the offsets are staged"));
    assert_eq!(
        offsets,
        [4, 0, 5],
        "1 lands past the prompt, 2 at 0, 3 is skipped"
    );
    assert_eq!(second.fed_rows(), [RequestId(2), RequestId(1)]);
    assert_eq!(second.fed_from(), Some(first.seq()));
}

/// An ungated eager plain decode step behind the step in flight, as the
/// artifact executor launches it, makes three submissions (the feed, the
/// forward, the sampler) and two awaits. The forward is launched behind the
/// feed's submission, which orders it behind the feed's in-place writes
/// with no host wait, and the sampler is chained onto the forward's logits
/// before the launch waits on the forward, so no await falls between the
/// three submissions. The token feed stages its token offsets in one
/// arena: one device allocation and one pinned staging pad.
///
/// Before this, the launch awaited the feed's submission before it
/// submitted the forward (`execute, await, execute, sampler_chain, await,
/// await`), a worker wake-up of up to 0.4 ms on every eager step.
#[test]
fn an_eager_plain_decode_step_chains_its_sampler_and_stages_its_feed_once() {
    let mut rt = bridge();
    let feed = FeedModel::load(&mut rt, "feed.mef", FeedLayout::Tokens);
    let mut chain = StepChain::new();
    chain.warmup_token_pads(&mut rt, 2);
    // Tokens, then one cache-length input the token feed leaves alone.
    let mut forward = FakeForward::fed(&[601, 602]);
    let mut sampler = FakeSampler {
        chains: Some("logits"),
        ..FakeSampler::new()
    };
    serve_tokens(&rt, 9_001, &[5, 6]);
    let first = chain
        .launch(
            &mut rt,
            &rows(&[1, 2], &[]),
            None,
            sampled(&mut forward, &mut sampler, Some(&feed)),
        )
        .expect("launches unfed")
        .into_launched(rows(&[1, 2], &[]));
    assert_eq!(
        rt.execution_order(),
        ["execute", "sampler_chain", "await", "await", "record"]
    );
    serve_tokens(&rt, 9_002, &[7, 8]);
    let order = rt.execution_order().len();
    let allocs = rt.alloc_calls().len();
    let pads = rt.host_pad_addrs().len();
    let batch = rows(&[2, 1], &[]);
    let second = chain
        .launch(
            &mut rt,
            &batch,
            ChainStep::of(&first),
            sampled(&mut forward, &mut sampler, Some(&feed)),
        )
        .expect("launches fed")
        .into_launched(batch);
    let tags = rt.execution_order()[order..].to_vec();
    assert_eq!(
        tags,
        [
            "execute",
            "execute_after",
            "sampler_chain",
            "await",
            "await",
            "record"
        ],
        "the feed, the forward behind it, the sampler behind that, then both awaits"
    );
    let count = |of: &[&str]| tags.iter().filter(|tag| of.contains(tag)).count();
    assert_eq!(
        count(&["execute", "execute_after", "sampler_chain"]),
        3,
        "three submissions"
    );
    assert_eq!(count(&["await"]), 2, "two awaits");
    let chained = rt.chained_calls();
    assert_eq!(chained.len(), 2, "one chained sampler per step");
    assert!(
        (chained.iter()).all(|call| call.threads == [("logits".to_owned(), "input0".to_owned())]),
        "the forward's logits feed the sampler's"
    );
    assert_eq!(rt.alloc_calls().len() - allocs, 1, "one staged arena");
    assert_eq!(rt.host_pad_addrs().len() - pads, 1, "one staging pad");
    let wired = rt.wire_slot_calls();
    let slots = &wired[wired.len() - 3..];
    assert_eq!(
        slots[1].tensor_id,
        Some(9_001),
        "the previous step's tokens"
    );
    assert_eq!(i64s(&rt, slots[2].tensor_id.expect("staged")), [1, 0]);
    assert_eq!(tokens(&mut chain, &mut rt, first), [5, 6]);
    assert_eq!(tokens(&mut chain, &mut rt, second), [7, 8]);
}

/// A sampled step over a captured graph awaits the feed's submission before
/// the replay, which has no edge behind the feed's writes otherwise.
#[test]
fn a_replayed_sampled_step_waits_for_the_feed_before_its_replay() {
    struct Replays(TensorMapHandle);
    impl DecodeReplay for Replays {
        fn replay(
            &mut self,
            rt: &mut dyn RuntimeBridge,
            target: &mut dyn CaptureTarget,
            _: &ReadyBatch,
        ) -> Option<u64> {
            target.replay(rt, 0, 3);
            Some(3)
        }

        fn output_map_mut(&mut self, _: u64) -> Option<&mut TensorMapHandle> {
            Some(&mut self.0)
        }
    }
    let mut rt = bridge().with_graph_recording();
    let feed = FeedModel::load(&mut rt, "feed.mef", FeedLayout::Tokens);
    let mut chain = StepChain::new();
    let mut forward = FakeForward::fed(&[601]);
    let mut sampler = FakeSampler::new();
    let mut replays = Replays(TensorMapHandle::test_sentinel(4));
    serve_tokens(&rt, 9_001, &[5]);
    let first = chain
        .launch(
            &mut rt,
            &rows(&[1], &[]),
            None,
            sampled(&mut forward, &mut sampler, Some(&feed)),
        )
        .expect("launches");
    let order = rt.execution_order().len();
    serve_tokens(&rt, 9_002, &[6]);
    chain
        .launch(
            &mut rt,
            &rows(&[1], &[]),
            Some(&first),
            Step {
                capture: Some(&mut replays),
                ..sampled(&mut forward, &mut sampler, Some(&feed))
            },
        )
        .expect("launches fed");
    assert_eq!(
        rt.execution_order()[order..],
        ["execute", "await", "replay", "execute", "await", "record"]
    );
}

/// A shape captured on first use (the registry's on-demand DP capture)
/// records over the inputs the feed writes in place, so the capture, not
/// only the replay after it, waits for the feed's submission.
#[test]
fn a_step_captured_on_first_use_waits_for_the_feed_before_its_capture() {
    struct CapturesThenReplays(TensorMapHandle);
    impl DecodeReplay for CapturesThenReplays {
        fn replay(
            &mut self,
            rt: &mut dyn RuntimeBridge,
            target: &mut dyn CaptureTarget,
            _: &ReadyBatch,
        ) -> Option<u64> {
            self.0 = target.capture(rt, 0, 3);
            target.replay(rt, 0, 3);
            Some(3)
        }

        fn output_map_mut(&mut self, _: u64) -> Option<&mut TensorMapHandle> {
            Some(&mut self.0)
        }
    }
    let mut rt = bridge().with_graph_recording();
    let feed = FeedModel::load(&mut rt, "feed.mef", FeedLayout::Tokens);
    let mut chain = StepChain::new();
    let mut forward = FakeForward::fed(&[601]);
    let mut sampler = FakeSampler::new();
    let mut replays = CapturesThenReplays(TensorMapHandle::test_sentinel(4));
    serve_tokens(&rt, 9_001, &[5]);
    let first = chain
        .launch(
            &mut rt,
            &rows(&[1], &[]),
            None,
            sampled(&mut forward, &mut sampler, Some(&feed)),
        )
        .expect("launches");
    let order = rt.execution_order().len();
    serve_tokens(&rt, 9_002, &[6]);
    chain
        .launch(
            &mut rt,
            &rows(&[1], &[]),
            Some(&first),
            Step {
                capture: Some(&mut replays),
                ..sampled(&mut forward, &mut sampler, Some(&feed))
            },
        )
        .expect("launches fed");
    assert_eq!(
        rt.execution_order()[order..],
        [
            "execute", "await", "capture", "replay", "execute", "await", "record"
        ]
    );
}

fn gated(mut batch: ReadyBatch) -> (ReadyBatch, std::sync::Arc<engine_core::GrammarMaskGate>) {
    let gate = std::sync::Arc::new(engine_core::GrammarMaskGate::default());
    batch.grammar_mask_gate = Some(std::sync::Arc::clone(&gate));
    (batch, gate)
}

/// A gated eager verify step fed from the step in flight returns before its
/// forward's await, its forward launched behind the feed's submission: a
/// forward launched beside the feed would read the host's placeholders.
#[test]
fn a_gated_eager_step_submits_its_forward_behind_its_feeds_submission() {
    let mut rt = bridge();
    let names = named();
    let feed = packed(&mut rt, 1, false);
    let mut chain = StepChain::new();
    let mut forward = FakeForward::fed(&[601, 602, 603, 604]);
    serve_verify(&rt, &names, 8_800, &[1, 0, 2], 3);
    let first = chain
        .launch(
            &mut rt,
            &verify_batch(&[10, 11, 12], 3),
            None,
            fused(&mut forward, &names, Some(&feed)),
        )
        .expect("launches unfed");
    serve_verify(&rt, &names, 8_810, &[0, 3], 3);
    let (batch, _gate) = gated(verify_batch(&[12, 10], 3));
    let second = chain
        .launch(
            &mut rt,
            &batch,
            Some(&first),
            fused(&mut forward, &names, Some(&feed)),
        )
        .expect("launches fed");
    assert_eq!(
        rt.execution_order()[3..],
        ["execute", "execute_after"],
        "the forward is launched behind the feed's submission, and its await \
         waits for the masks"
    );
    assert!(!second.finished());
}

/// An eager step waiting for its masks returns once its forward is
/// submitted: a launch behind it fails loud until the loop finishes it,
/// which samples with the published masks.
#[test]
fn a_gated_eager_step_samples_once_its_masks_are_published() {
    let mut rt = bridge();
    let mut chain = StepChain::new();
    let mut forward = FakeForward::new();
    let mut sampler = FakeSampler::new();
    serve_tokens(&rt, 9_001, &[5, 6]);
    let (batch, gate) = gated(rows(&[1, 2], &[]));
    let mut launched = chain
        .launch(
            &mut rt,
            &batch,
            None,
            sampled(&mut forward, &mut sampler, None),
        )
        .expect("launches")
        .into_launched(batch);
    assert_eq!(rt.execution_order(), ["execute"], "submitted, not awaited");
    assert!(!ChainStep::of(&launched).expect("on the chain").finished());
    let behind = chain.launch(
        &mut rt,
        &rows(&[1, 2], &[]),
        ChainStep::of(&launched),
        sampled(&mut forward, &mut sampler, None),
    );
    assert!(matches!(behind, Err(OverlapError(_))));

    assert!(gate.publish(vec![vec![Some(vec![1])], vec![None]]));
    (chain.finish(&mut rt, &mut launched, Outputs::Sampled(&mut sampler), None)).expect("samples");
    assert_eq!(launched.batch.sequences[0].token_mask, Some(vec![1]));
    assert_eq!(launched.batch.sequences[1].token_mask, None);
    assert_eq!(
        rt.execution_order(),
        ["execute", "await", "execute", "await", "record"]
    );
    assert_eq!(tokens(&mut chain, &mut rt, launched), [5, 6]);
    assert!(!gate.abandoned());
}

/// A gated step retired before its masks are published abandons them and
/// samples unmasked, so commit drops its grammar rows' tokens.
#[test]
fn a_gated_step_retired_unfinished_abandons_its_masks() {
    let mut rt = bridge();
    let mut chain = StepChain::new();
    let mut forward = FakeForward::new();
    let mut sampler = FakeSampler::new();
    serve_tokens(&rt, 9_001, &[5]);
    let (batch, gate) = gated(rows(&[1], &[]));
    let launched = chain
        .launch(
            &mut rt,
            &batch,
            None,
            sampled(&mut forward, &mut sampler, None),
        )
        .expect("launches")
        .into_launched(batch);
    assert_eq!(tokens(&mut chain, &mut rt, launched), [5]);
    assert!(gate.abandoned());
}

/// A step no chain took runs synchronously, unless it re-dispatches a row
/// of the step in flight, whose token exists only on the device; the chain
/// retires no step it did not launch.
#[test]
fn a_synchronous_step_refuses_a_row_in_flight() {
    let mut rt = bridge();
    let mut chain = StepChain::new();
    let mut forward = FakeForward::new();
    let mut sampler = FakeSampler::new();
    serve_tokens(&rt, 9_001, &[5, 6]);
    let decode = chain
        .launch(
            &mut rt,
            &rows(&[1, 2], &[]),
            None,
            sampled(&mut forward, &mut sampler, None),
        )
        .expect("launches")
        .into_launched(rows(&[1, 2], &[]));
    let result = |batch: ReadyBatch| tokens_result(batch, smallvec![SampledToken::new(9)]);
    assert!(matches!(
        run_synchronously(rows(&[2], &[]), Some(&decode), result),
        Err(OverlapError(_))
    ));
    let ran = run_synchronously(rows(&[3], &[]), Some(&decode), result).expect("no shared row");
    assert!(ran.is_synchronous() && ran.inputs_released());
    let refused = chain.retire(&mut rt, ran, Outputs::Sampled(&mut sampler), None, 0);
    assert!(matches!(refused, Err(OverlapError(_))));
}

/// A scoring step copies its raw logits to the host behind its forward and
/// ahead of its sampler, which may edit them in place, and scores them at
/// retire.
#[test]
fn a_scoring_step_reads_its_logits_back_behind_the_forward_and_scores_at_retire() {
    let mut rt = bridge();
    let mut chain = StepChain::new();
    let mut forward = FakeForward::new();
    let mut sampler = FakeSampler {
        scoring: Some((9_100, 4, 3)),
        ..FakeSampler::new()
    };
    rt.set_tensor_meta(
        9_100,
        FakeTensorMeta {
            dtype: Dtype::Float32,
            num_elements: 4,
            data: [0.0f32, 1.0, 2.0, 9.0]
                .iter()
                .flat_map(|v| v.to_ne_bytes())
                .collect(),
        },
    );
    serve_tokens(&rt, 9_001, &[5]);
    let mut batch = rows(&[1], &[]);
    let scoring = std::sync::Arc::new(engine_core::LabelScoring::new(vec![0, 2]));
    batch.sequences[0].label_scoring = Some(std::sync::Arc::clone(&scoring));
    let launched = chain
        .launch(
            &mut rt,
            &batch,
            None,
            sampled(&mut forward, &mut sampler, None),
        )
        .expect("launches")
        .into_launched(batch);
    assert_eq!(
        rt.host_pad_addrs().len(),
        2,
        "the logits pad and the tokens pad"
    );
    assert_eq!(
        rt.copy_tensor_to_host_calls(),
        0,
        "the launch waits for nothing"
    );
    assert!(scoring.result().is_none(), "scored at retire");
    assert_eq!(tokens(&mut chain, &mut rt, launched), [5]);
    let scores = (scoring.result().expect("published").clone()).expect("usable logits");
    // log_softmax over the 3 sampleable ids: the padding id takes no mass.
    let lse = (0.0_f64.exp() + 1.0_f64.exp() + 2.0_f64.exp()).ln();
    for (score, logit) in scores.iter().zip([0.0, 2.0]) {
        assert!(
            (f64::from(*score) - (logit - lse)).abs() < 1e-5,
            "{scores:?}"
        );
    }
}

/// Warmup sizes the two token pads two sampled steps in flight take, so
/// neither allocates.
#[test]
fn warm_token_pads_cover_two_sampled_steps_in_flight() {
    let mut rt = bridge();
    let mut chain = StepChain::new();
    chain.warmup_token_pads(&mut rt, 4);
    assert_eq!(rt.host_pad_addrs().len(), 2);
    let mut forward = FakeForward::new();
    let mut sampler = FakeSampler::new();
    serve_tokens(&rt, 9_001, &[5, 6, 7, 8]);
    let batch = rows(&[1, 2, 3, 4], &[]);
    let first = chain.launch(
        &mut rt,
        &batch,
        None,
        sampled(&mut forward, &mut sampler, None),
    );
    let second = chain.launch(
        &mut rt,
        &batch,
        None,
        sampled(&mut forward, &mut sampler, None),
    );
    assert_eq!(rt.host_pad_addrs().len(), 2, "no launch allocates");
    for step in [first, second] {
        let launched = step.expect("launches").into_launched(batch.clone());
        assert_eq!(tokens(&mut chain, &mut rt, launched), [5, 6, 7, 8]);
    }
}
