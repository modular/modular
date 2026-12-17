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
//! One decoder forward over the planned inputs, shared by the executor's
//! synchronous steps and a pipeline stage's: [`align`] a batch to the decode
//! shape a captured graph serves, [`stage`] its inputs, and [`launch`] that
//! graph's replay or the decoder eagerly. [`capture_decode`] captures the
//! graphs at boot. The overlap chain launches through its own path, beside
//! these.

use engine_core::{
    AsyncExecToken, ModelHandle, ReadyBatch, RuntimeBridge, TensorHandle, TensorMapHandle, phase,
    phase::Phase,
};
use engine_rt::{
    graph_capture_manager::{CaptureTarget, DecodeReplay},
    kv_leaves::UnifiedKv,
    step_chain::OverlapForward,
};

use crate::artifact::{
    capture::{CaptureRunner, Prepared, ShapeTarget},
    planned_input_set::{PlannedForward, PlannedInputSet, ShapeRecords},
    spec_decode::SpecDecoder,
};

/// Stages in `inputs` the records of the shape `capture` replays `batch` at,
/// and returns how it replays: in place, or with its replicas padded to the
/// shape's rows, unless it scores labels, which pad rows would join. `None`
/// leaves `batch` for an eager forward, which stages its own records.
pub(crate) fn align(
    capture: Option<&CaptureRunner>,
    inputs: &mut PlannedInputSet,
    kv: &UnifiedKv,
    batch: &ReadyBatch,
) -> Option<Prepared> {
    let pad = !batch.has_label_scoring();
    let (prepared, records) = capture
        .and_then(|capture| capture.prepare(batch, kv, pad))
        .unzip();
    inputs.stage_at_shape(records);
    prepared
}

/// Stages `batch` into `inputs`: under `successor_replay`, with each cached
/// prompt row's boundary token replayed for a successor-reading drafter, and
/// under `spec`, with the draft distributions the fused graph verifies.
pub(crate) fn stage(
    rt: &mut dyn RuntimeBridge,
    inputs: &mut PlannedInputSet,
    batch: &ReadyBatch,
    successor_replay: bool,
    spec: Option<&mut SpecDecoder>,
) {
    phase!(Phase::ExecBuildInputs);
    match forward_batch(successor_replay, batch) {
        std::borrow::Cow::Borrowed(batch) => inputs.update(rt, batch),
        std::borrow::Cow::Owned(replayed) => inputs.update_replayed(rt, &replayed),
    }
    if let Some(spec) = spec {
        spec.prepare(rt, batch, inputs);
    }
}

/// The batch the fused spec graph runs for `batch`: a successor-reading
/// drafter needs each cached prompt row's boundary token.
pub(crate) fn forward_batch(
    successor_replay: bool,
    batch: &ReadyBatch,
) -> std::borrow::Cow<'_, ReadyBatch> {
    let k = batch.spec_plan.verify_width();
    engine_rt::fused_forward_batch(batch, k, successor_replay)
}

/// A forward's outputs: a replayed graph's, which its next replay rewrites
/// and which [`DecodeReplay::output_map_mut`] reads back by `id`, or an eager
/// forward's own.
pub(crate) enum Output<'a> {
    Replayed {
        id: u64,
        map: &'a mut TensorMapHandle,
    },
    Eager(TensorMapHandle),
}

impl Output<'_> {
    pub(crate) fn map(&mut self) -> &mut TensorMapHandle {
        match self {
            Self::Replayed { map, .. } => map,
            Self::Eager(map) => map,
        }
    }
}

/// Launches `batch`'s forward over `inputs`, staged for it: the replay of the
/// graph [`align`] found when `replays`, the decoder eagerly otherwise.
pub(crate) fn launch<'a>(
    rt: &mut dyn RuntimeBridge,
    capture: Option<&'a mut CaptureRunner>,
    inputs: &mut PlannedInputSet,
    decoder: &ModelHandle,
    batch: &ReadyBatch,
    replays: bool,
) -> Output<'a> {
    let mut forward = PlannedForward { inputs, decoder };
    match capture {
        Some(capture) if replays => {
            let id = {
                phase!(Phase::ExecLaunch);
                capture.replay(rt, &mut forward, batch)
            };
            if let Some(id) = id
                && let Some(map) = capture.output_map_mut(id)
            {
                return Output::Replayed { id, map };
            }
        }
        // A step no graph serves never reaches the replay, which books the
        // rest, so its miss books here. It runs eager, correct but slow, so
        // each one warns; width 0 is the per-row cap's deliberate serve, not a
        // miss, and skips the probe.
        Some(capture) => {
            capture.book_replay(batch, false);
            let width = batch.spec_plan.verify_width();
            if width > 0 && capture.missed_decode_shape(batch) {
                tracing::warn!(
                    rows = batch.batch_size(),
                    width,
                    "no captured graph serves this decode step's shape; running the eager forward"
                );
            }
        }
        None => {}
    }
    phase!(Phase::ExecForward);
    Output::Eager(rt.execute_model_with(batch.batch_id, decoder, forward.inputs.map()))
}

/// Runs `run` over the capture target of the decoder's planned forward over
/// `inputs`: under `spec`, one whose staging also fills each probe's draft
/// distributions, as the fused graph's steps do.
pub(crate) fn with_capture_target<R>(
    inputs: &mut PlannedInputSet,
    decoder: &ModelHandle,
    spec: Option<&mut SpecDecoder>,
    run: impl FnOnce(&mut dyn ShapeTarget) -> R,
) -> R {
    let mut forward = PlannedForward { inputs, decoder };
    match spec {
        Some(spec) => run(&mut SpecForward {
            forward,
            spec,
            replayed: None,
        }),
        None => run(&mut forward),
    }
}

/// Captures every key of `capture`'s decode plan over `target`'s inputs, on
/// the sized pool. Every key must capture: a capture that fails ends the
/// process in the bridge. Capture must then leave `floor` free on every device,
/// the eager room the memory ledger kept (`memory_probe::capture_floor`), or
/// the boot fails, as MAX's `memory_ledger.check_capture` holds capture to
/// its measured share after warmup; `check_room: false` skips that check.
/// Returns the floor each device held.
///
/// # Errors
/// A plan that kept no graph ([`CaptureRunner::check`]), or a device that
/// capture left without the eager room free.
pub(crate) fn capture_decode(
    rt: &mut dyn RuntimeBridge,
    capture: &mut CaptureRunner,
    target: &mut dyn ShapeTarget,
    kv: &UnifiedKv,
    floor: &[usize],
    unmeasured: bool,
    check_room: bool,
) -> Result<Vec<usize>, String> {
    let devices = kv.cache().derived().n_devices;
    let floor: Vec<usize> = (0..devices)
        .map(|device| floor.get(device).copied().unwrap_or(0))
        .collect();
    let plan = capture.decode_plan();
    capture.warmup(rt, target, kv, &plan);
    capture.check()?;
    // As MAX's `memory_ledger.check_capture` holds what capture kept to its
    // measured share, the eager room must still be free after it.
    let short = (floor.iter().copied().enumerate()).find(|&(device, bytes)| {
        check_room && bytes > 0 && claim_device_headroom_chunked(rt, bytes, device).is_none()
    });
    if let Some((device, bytes)) = short {
        // On an unmeasured boot the floor is the fallback eager peak plus the
        // margin, and the pool grows by whatever the floor shrinks, so
        // lowering the fallback flag buys capture nothing: the persistent
        // inputs and the captured graphs must fit in the headroom
        // --device-memory-utilization leaves.
        let knobs = if unmeasured {
            "the persistent inputs and the captured graphs must fit in the headroom \
             --device-memory-utilization leaves; lower that flag, disable graph capture, \
             or lower the batch or context that drives capture's size"
        } else {
            "lower --device-memory-utilization"
        };
        return Err(format!(
            "graph capture kept more than its share: device {device} cannot hold the {} MiB \
             eager room free after capture; {knobs}",
            bytes >> 20
        ));
    }
    Ok(floor)
}

/// [`engine_core::traits::claim_device_headroom`] in chunks no larger than
/// `device`'s max single allocation when it reports one, so a claim above that
/// cap still holds. A refused chunk drops, and so frees, the ones already held.
pub(crate) fn claim_device_headroom_chunked(
    rt: &mut dyn RuntimeBridge,
    bytes: usize,
    device: usize,
) -> Option<Vec<TensorHandle>> {
    let chunk = rt
        .max_single_allocation_bytes_on(device)
        .and_then(|cap| usize::try_from(cap).ok())
        .filter(|&cap| cap > 0)
        .unwrap_or(bytes.max(1));
    let mut held = Vec::new();
    let mut remaining = bytes;
    loop {
        let take = remaining.min(chunk);
        held.push(engine_core::traits::claim_device_headroom(
            rt, take, device,
        )?);
        if take == remaining {
            return Some(held);
        }
        remaining -= take;
    }
}

/// The planned forward of a fused speculative graph, whose staging also fills
/// the draft distributions its rows verify from the outputs of the steps that
/// drafted them, the step in flight's included, before the forward reads
/// them.
pub(crate) struct SpecForward<'a> {
    pub(crate) forward: PlannedForward<'a>,
    pub(crate) spec: &'a mut SpecDecoder,
    /// The forward a successor-reading drafter runs for the step it stages,
    /// when it replays a cached prompt row's boundary token
    /// ([`forward_batch`]); `None` stages the step as scheduled.
    pub(crate) replayed: Option<&'a ReadyBatch>,
}

impl CaptureTarget for SpecForward<'_> {
    fn stage(&mut self, rt: &mut dyn RuntimeBridge, batch: &ReadyBatch) {
        match self.replayed {
            Some(forward) => self.forward.inputs.update_replayed(rt, forward),
            None => self.forward.stage(rt, batch),
        }
        self.spec.prepare(rt, batch, self.forward.inputs);
    }

    fn capture(&mut self, rt: &mut dyn RuntimeBridge, batch_id: u64, key: u64) -> TensorMapHandle {
        self.forward.capture(rt, batch_id, key)
    }

    fn replay(&mut self, rt: &mut dyn RuntimeBridge, batch_id: u64, key: u64) {
        self.forward.replay(rt, batch_id, key);
    }
}

impl ShapeTarget for SpecForward<'_> {
    fn stage_at_shape(&mut self, records: Option<ShapeRecords>) {
        self.forward.stage_at_shape(records);
    }

    fn readback(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        output: &mut TensorMapHandle,
        batch: &ReadyBatch,
    ) {
        self.spec
            .readback(rt, output, batch, None, batch.batch_size());
    }
}

impl OverlapForward for SpecForward<'_> {
    fn feed_destinations(&self) -> Option<Vec<&TensorHandle>> {
        self.forward.feed_destinations()
    }

    fn launch(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        fed: Option<AsyncExecToken>,
    ) -> AsyncExecToken {
        self.forward.launch(rt, fed)
    }
}
