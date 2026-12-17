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
//! One context-step case that every spec adapter on the executor's context
//! path runs, at each layout it serves, through the mixed verify suite's
//! [`Fixture`]: the step launched behind the step in flight stages and commits
//! what the adapter's synchronous context step does.

use engine_core::{
    Dtype,
    ready_batch::SpecStepPlan,
    test_util::{FakeBridge, FakeTensorMeta},
};
use engine_spec_step::SpecStepOutputs;

use crate::{
    mixed_verify_conformance::{Fixture, batch_of, verify_inputs},
    pinned_host::BITMASK_FLAG_VALUE,
    spec_context_overlap::SpecContextOverlap,
    spec_runtime::RuntimeSpecStepExecutor,
    unified_test_rig::{Rig, Row},
};

/// Where a context map wires its grammar bitmask and its completion flag, the
/// flag the adapter's other maps share, the prefix of the names its map
/// allocates its device inputs under, and whether its forward grows every
/// replica to the widest one's rows.
pub(crate) struct ContextSlots {
    pub(crate) bitmask: usize,
    pub(crate) flag: usize,
    pub(crate) shared_flag: usize,
    pub(crate) inputs: &'static str,
    pub(crate) pads_replicas: bool,
}

/// The rows of [`context_batch`]'s widest replica.
const WIDEST: usize = 2;

/// Free memory per device that fits any context step, and memory that does not.
const PLENTY: (usize, usize) = (80 << 30, 60 << 30);
const SHORT: (usize, usize) = (80 << 30, 256 << 20);

/// A device input a map allocated: its name, shape, dtype, device and bytes.
type DeviceInput = (String, Vec<i64>, Dtype, usize, Vec<u8>);

/// What one context step staged: each host scalar but the completion flag,
/// and each device input its map allocated.
#[derive(Debug, PartialEq)]
struct Staged {
    scalars: Vec<(usize, Vec<u8>)>,
    inputs: Vec<DeviceInput>,
}

struct Marks {
    scalars: usize,
    allocs: usize,
    syncs: usize,
    order: usize,
}

fn marks(rt: &FakeBridge) -> Marks {
    Marks {
        scalars: rt.wire_scalar_slot_values().len(),
        allocs: rt.alloc_calls().len(),
        syncs: rt.synchronize_devices_calls(),
        order: rt.execution_order().len(),
    }
}

fn staged_since(rt: &FakeBridge, from: &Marks, slots: &ContextSlots) -> Staged {
    Staged {
        scalars: rt.wire_scalar_slot_values()[from.scalars..]
            .iter()
            .filter(|(slot, _)| *slot != slots.flag)
            .cloned()
            .collect(),
        inputs: rt.alloc_calls()[from.allocs..]
            .iter()
            .filter(|a| a.name.starts_with(slots.inputs))
            .map(|a| {
                (
                    a.name.clone(),
                    a.shape.clone(),
                    a.dtype,
                    a.device_index,
                    rt.device_bytes_id(a.id),
                )
            })
            .collect(),
    }
}

/// The flag the last context map waited on.
fn last_flag(rt: &FakeBridge, slots: &ContextSlots) -> usize {
    let (_, payload) = rt
        .wire_scalar_slot_values()
        .into_iter()
        .rfind(|(slot, _)| *slot == slots.flag)
        .expect("a context map wires its flag");
    usize::try_from(i64::from_ne_bytes(payload[..8].try_into().unwrap())).unwrap()
}

/// Serves the outputs of a forward over `rows` rows, `output1` and `output2`
/// with a distinct token per row and distinct drafts.
fn serve_context_outputs<F: Fixture>(f: &F, rt: &FakeBridge, rows: usize) {
    f.serve_outputs(rt, rows);
    let k = f.k();
    let value = |n: usize| i64::try_from(n).expect("fits i64");
    let tokens: Vec<i64> = (0..rows).map(|r| 900 + value(r)).collect();
    let drafts: Vec<i64> = (0..rows * k)
        .map(|i| 100 * value(i / k) + value(i % k))
        .collect();
    for (name, id, values) in [("output1", 7801, tokens), ("output2", 7802, drafts)] {
        rt.set_map_lookup(name, id);
        rt.set_tensor_meta(
            id,
            FakeTensorMeta {
                dtype: Dtype::Int64,
                num_elements: values.len(),
                data: values.iter().flat_map(|v| v.to_ne_bytes()).collect(),
            },
        );
    }
}

/// A context step over two prompts on the first replica and one on each
/// other, so a padding adapter widens the others.
fn context_batch<F: Fixture>(f: &F, rig: &mut Rig) -> engine_core::ReadyBatch {
    let per_replica: Vec<Vec<Row>> = (0..f.replicas())
        .map(|r| {
            let first = Row::prefill(u64::from(r) + 1, 0, 3).on(r);
            if r == 0 {
                vec![first, Row::prefill(50, 0, 2).on(r)]
            } else {
                vec![first]
            }
        })
        .collect();
    let mut batch = batch_of(f, rig, &per_replica);
    batch.spec_plan = SpecStepPlan::Context;
    batch
}

/// A context step launched on the executor's path stages the synchronous
/// step's host scalars and device bytes, and retires with its tokens and
/// drafts. Its adapter submits without awaiting, its map waits on a flag of
/// its own that is open, not on the adapter's shared one, and copies its
/// bitmask from a pooled page-locked pad. Neither path syncs the devices: the
/// executor's launch gate decides that before a launch behind a step in
/// flight. Only an adapter's own room checks sync when memory is short
/// ([`Fixture::context_syncs_when_short`]).
#[allow(clippy::too_many_lines)]
pub(crate) fn a_context_step_runs_as_its_synchronous_step<F: Fixture>(f: &F) {
    let (mut adapter, mut rig) = f.build();
    rig.rt = std::mem::take(&mut rig.rt)
        .with_host_pad_copies()
        .with_scalar_recording();
    rig.rt.set_device_memory(vec![PLENTY; 8]);
    let slots = f
        .context_slots(&adapter)
        .expect("an adapter on the context path");
    let batch = context_batch(f, &mut rig);
    let launched = if slots.pads_replicas {
        WIDEST * f.replicas() as usize
    } else {
        batch.batch_size()
    };
    serve_context_outputs(f, &rig.rt, launched);
    let mut inputs_batch = batch.clone();
    let inputs = verify_inputs(&mut inputs_batch, 0, f.k());
    let real = batch.batch_size();

    let before = marks(&rig.rt);
    let synchronous = adapter
        .execute_step(&inputs, &batch, &mut rig.rt)
        .expect("the synchronous context step");
    assert_eq!(
        rig.rt.synchronize_devices_calls() - before.syncs,
        0,
        "the launch gate, not the step, syncs the devices"
    );
    let staged = staged_since(&rig.rt, &before, &slots);
    assert!(!staged.inputs.is_empty(), "the map's inputs were found");
    assert_eq!(synchronous.next_tokens.len(), real, "only the real rows");

    let mut overlap = SpecContextOverlap::default();
    let launch =
        |adapter: &mut F::Adapter, overlap: &mut SpecContextOverlap, rt: &mut FakeBridge| {
            let context = adapter.context_forward().expect("on the executor's path");
            let step = overlap
                .launch(context, rt, inputs.clone(), &batch)
                .expect("the context step launches");
            let context = adapter.context_forward().expect("on the executor's path");
            overlap.retire(context, rt, step).expect("and retires").0
        };
    let warm = launch(&mut adapter, &mut overlap, &mut rig.rt);
    assert_eq!(warm, synchronous);

    let before = marks(&rig.rt);
    let context = adapter.context_forward().expect("on the executor's path");
    let step = overlap
        .launch(context, &mut rig.rt, inputs.clone(), &batch)
        .expect("the context step launches");
    let order = &rig.rt.execution_order()[before.order..];
    assert_eq!(
        order.iter().filter(|&&op| op == "execute").count(),
        1,
        "{order:?}"
    );
    assert_eq!(
        order.iter().filter(|&&op| op == "await").count(),
        0,
        "the launch leaves the forward's submission to the settle: {order:?}"
    );
    let context = adapter.context_forward().expect("on the executor's path");
    overlap.settle(context, &mut rig.rt, &step);
    let order = &rig.rt.execution_order()[before.order..];
    assert_eq!(
        order.iter().filter(|&&op| op == "await").count(),
        1,
        "only the settle awaits the forward: {order:?}"
    );
    assert_eq!(
        rig.rt.synchronize_devices_calls(),
        before.syncs,
        "nor does an overlapped one"
    );
    let flag = last_flag(&rig.rt, &slots);
    assert_ne!(flag, slots.shared_flag, "the shared gate flag");
    assert_eq!(
        rig.rt.completion_flag_value(flag as *mut core::ffi::c_void),
        BITMASK_FLAG_VALUE,
        "the map's own flag is open"
    );
    let bitmask = rig
        .rt
        .wire_scalar_slot_calls()
        .into_iter()
        .rfind(|c| c.slot_idx == slots.bitmask)
        .expect("a context map wires its bitmask");
    assert!(
        rig.rt.host_pad_addrs().contains(&bitmask.ptr_addr),
        "the bitmask is page-locked"
    );
    let context = adapter.context_forward().expect("on the executor's path");
    let (split, _) = overlap
        .retire(context, &mut rig.rt, step)
        .expect("the context step retires");
    assert_eq!(
        split, synchronous,
        "the split path commits the same outputs"
    );
    assert_eq!(
        overlap.staging().pads().pooled(),
        1,
        "the retired map's pad went back to the pool"
    );
    assert_eq!(staged_since(&rig.rt, &before, &slots), staged);

    rig.rt.set_device_memory(vec![SHORT; 8]);
    let before = marks(&rig.rt);
    let short: SpecStepOutputs = launch(&mut adapter, &mut overlap, &mut rig.rt);
    assert_eq!(short, synchronous);
    let syncs = rig.rt.synchronize_devices_calls() - before.syncs;
    match f.context_syncs_when_short() {
        Some(expected) => assert_eq!(syncs, expected, "only the adapter's own checks sync"),
        None => assert!(syncs > 0, "the adapter's own room check syncs"),
    }
    let flag_after = last_flag(&rig.rt, &slots);
    assert_eq!(
        flag_after, flag,
        "a retired step's flag goes back to the pool"
    );
}
