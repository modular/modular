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
//! The runtime-backed speculative step contract: a device-backed adapter
//! needs the runtime bridge and the unified KV cache (handed over by
//! `set_unified_kv`) to reach its compiled graph, plus an overlap
//! launch/retire lifecycle.
//!
//! In-flight overlap state crosses as `Box<dyn Any + Send>` because
//! `LaunchedBatch::pinned_result`, which carries it, is already erased; each
//! implementation resolves its own with [`own_predecessor`]. What the next
//! step's feed reads from it, every adapter reports the same way
//! ([`SpecPredecessor`]).

use std::{any::Any, borrow::Cow};

use engine_core::{
    AsyncExecToken, CompiledModelHandle, Dtype, GrammarMaskGate, ModelHandle, ReadyBatch,
    RuntimeBridge, TensorHandle, TensorMapHandle,
};
use engine_spec_step::{PerRowVerify, SpecMetrics, SpecStepError, SpecStepInputs, SpecStepOutputs};
use smallvec::SmallVec;

pub use crate::spec_context_overlap::ContextStaging;
use crate::{
    gemma_mtp_spec_step_executor::{SpecPrevOutputs, SpecReadbackSlot, parse_spec_outputs},
    spec_capture::CaptureOutcome,
    step_chain::ContextOutputs,
};

/// The device-feed helper graphs a `launch_overlap_with` call needs.
pub struct SpecOverlapHelpers<'a> {
    /// Adds the previous step's `num_accepted + 1` (output0) to `cache_lengths`.
    pub update_cache_lengths: &'a ModelHandle,
    /// Scatters the previous step's `next_tokens` (output1) into the token input.
    pub realize_spec_tokens: &'a ModelHandle,
    /// Scatters the previous step's `next_draft_tokens` (output2) into the drafts.
    pub realize_drafts: &'a ModelHandle,
    /// The three feeds above fused into one dispatch that writes IN PLACE, into
    /// the buffers the caller passes as destinations. `Some` selects the
    /// in-place launch path: a replayed forward reads the addresses its graph
    /// was recorded with, so the functional trio — each returning a fresh tensor
    /// to be wired into an input slot — cannot feed it at all.
    pub spec_realize_inplace: Option<&'a ModelHandle>,
}

/// Submitted work and its mask-gate worker can still access the step's buffers.
pub(crate) fn drain_submitted_step(rt: &mut dyn RuntimeBridge, late: Option<&GrammarMaskGate>) {
    if let Some(late) = late {
        late.abandon();
    }
    rt.synchronize_devices();
}

/// What the next step's device feed reads from a spec step in flight: its
/// three outputs and how it laid out its rows.
pub struct PredecessorView<'a> {
    /// Each row's accepted draft count (`output0`).
    pub num_accepted: &'a TensorHandle,
    /// Each row's next token (`output1`).
    pub next_tokens: &'a TensorHandle,
    /// Each row's proposed drafts (`output2`).
    pub next_draft: &'a TensorHandle,
    /// Each real row's row in the launched step, when the adapter records
    /// that order; `None` when the rows are the batch's, or the adapter keeps
    /// its padding in a layout of its own.
    pub rows: Option<&'a [usize]>,
    /// The rows the step launched, padding included: the outputs' row count.
    pub launched_rows: usize,
    /// The capture whose buffers hold the outputs, which eviction must spare
    /// while the next feed reads them. `None` for an eager step.
    pub capture_key: Option<u64>,
}

/// A spec step in flight that the next step's device feed reads.
pub trait SpecPredecessor {
    /// What the feed reads, and the step's row layout.
    fn view(&self) -> PredecessorView<'_>;
}

/// A context step in flight, as the verify step behind it feeds from it: its
/// next tokens and drafts on the device, and an accepted count of -1 per row
/// it launched. The feed adds each fed row's accepted count plus one to its
/// cache length, and a row whose prompt the context step finishes joins at
/// the prompt's end the host stages, so its bump must be zero.
pub struct ContextFeed<'a> {
    accepted: Vec<TensorHandle>,
    next_tokens: &'a TensorHandle,
    next_draft: &'a TensorHandle,
    next_draft_scores: Option<&'a TensorHandle>,
    launched_rows: usize,
}

impl<'a> ContextFeed<'a> {
    /// The feed of a context step that ran `launched_rows` rows, staging its
    /// accepted counts on device 0.
    #[must_use]
    pub(crate) fn new(
        rt: &mut dyn RuntimeBridge,
        next_tokens: &'a TensorHandle,
        next_draft: &'a TensorHandle,
        next_draft_scores: Option<&'a TensorHandle>,
        launched_rows: usize,
    ) -> Self {
        let none = vec![CONTEXT_STEP_ACCEPTED; launched_rows];
        let accepted = crate::graph_input_stager::stage_fresh(
            rt,
            "_spec_ctx_accepted",
            &[crate::graph_input_stager::Input::new((), &[0], &none[..])],
        );
        Self {
            accepted,
            next_tokens,
            next_draft,
            next_draft_scores,
            launched_rows,
        }
    }

    /// Returns the scores a per-row feed scatters beside the drafts.
    #[must_use]
    pub fn draft_scores(&self) -> Option<&'a TensorHandle> {
        self.next_draft_scores
    }

    /// The staged accepted counts, which the launch fed from them holds until
    /// its step retires: the feed reads them on the device.
    #[must_use]
    pub fn into_keepalive(self) -> Vec<TensorHandle> {
        self.accepted
    }
}

/// The accepted count a context step's rows feed ([`ContextFeed`]): the
/// helper bumps a fed row's cache length by its accepted count plus one, the
/// tokens a verify step commits, and a context step's row keeps the length
/// the host stages.
pub const CONTEXT_STEP_ACCEPTED: i64 = -1;

impl SpecPredecessor for ContextFeed<'_> {
    fn view(&self) -> PredecessorView<'_> {
        PredecessorView {
            num_accepted: &self.accepted[0],
            next_tokens: self.next_tokens,
            next_draft: self.next_draft,
            rows: None,
            launched_rows: self.launched_rows,
            capture_key: None,
        }
    }
}

/// The erased `prev` a launch received is another implementation's state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ForeignPredecessor;

/// Resolves the erased step in flight a launch received: `Ok(None)` with no
/// step, this implementation's own state, or [`ForeignPredecessor`].
///
/// # Errors
/// `prev` is not a `T`.
pub fn own_predecessor<T: Any>(
    prev: Option<&(dyn Any + Send)>,
) -> Result<Option<&T>, ForeignPredecessor> {
    prev.map(|p| p.downcast_ref::<T>().ok_or(ForeignPredecessor))
        .transpose()
}

/// The inputs of a step over `batch` that verifies `k` drafts per row (none
/// on a context step, `k == 0`; the average width on a per-row step) and
/// proposes `next_k`. `None` when a verify step's batch carries no drafts.
#[must_use]
pub fn spec_step_inputs(batch: &ReadyBatch, k: usize, next_k: usize) -> Option<SpecStepInputs> {
    if k == 0 {
        // A context step verifies nothing, so it carries no scores either.
        return Some(SpecStepInputs {
            batch_size: batch.batch_size(),
            k,
            next_k,
            draft_tokens: batch.sequences.iter().map(|_| SmallVec::new()).collect(),
            sampling: crate::GemmaMtpSpecStepExecutor::sampling_params_from_batch(batch),
            per_row: None,
        });
    }
    Some(SpecStepInputs {
        batch_size: batch.batch_size(),
        k,
        next_k,
        draft_tokens: batch.spec_draft_tokens.clone()?,
        sampling: crate::GemmaMtpSpecStepExecutor::sampling_params_from_batch(batch),
        per_row: batch.spec_per_row.clone(),
    })
}

/// Records a committed verify step's accepts, counting decode rows only: a
/// prompt row's MAGIC drafts are never accepted.
pub fn record_committed_verify(
    metrics: &mut SpecMetrics,
    batch: &ReadyBatch,
    num_accepted: &[u32],
) {
    debug_assert_eq!(num_accepted.len(), batch.batch_size());
    if batch.is_decode() {
        metrics.record_success(num_accepted);
        return;
    }
    metrics.record_success(&decode_row_accepts(batch, num_accepted));
    metrics.record_mixed_verify();
}

/// The accepted-draft counts of `batch`'s decode rows, in row order.
fn decode_row_accepts(batch: &ReadyBatch, num_accepted: &[u32]) -> Vec<u32> {
    batch
        .sequences
        .iter()
        .zip(num_accepted)
        .filter(|(seq, _)| !seq.is_prefilling)
        .map(|(_, &accepted)| accepted)
        .collect()
}

/// The shape a fused-spec graph is captured at (`spec_capture_key`): its rows
/// and each KV group's split-K fan-out, read off the dispatch records the
/// step stages, so the counts a graph is keyed by are the counts it stages.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct SpecShape {
    pub(crate) rows: usize,
    pub(crate) partitions: engine_kv::PartitionCounts,
}

/// A fused-spec capture's unit key for the capture manager, or a step's need:
/// the shape, the reach the graph baked or the step reaches, and the drafts
/// per row. The shape omits `k`, so a capture covers only a need at its own
/// `k` whose reach fits its bound. The query width is the batch's, which the
/// caller checks before lookup. The runtime graph key is minted per capture,
/// not derived from the shape.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct SpecUnitKey {
    pub(crate) shape: SpecShape,
    pub(crate) reach: u32,
    pub(crate) k: usize,
}

impl crate::spec_capture::UnitKey for SpecUnitKey {
    fn covers(&self, need: &Self) -> bool {
        self.shape == need.shape && need.reach <= self.reach && self.k == need.k
    }
}

/// Whether a verify step may run `k` drafts on an export whose proposal
/// width is `export_k`: one up to the export's width, never zero.
#[must_use]
pub(crate) fn verify_width_in_range(k: usize, export_k: usize) -> bool {
    (1..=export_k).contains(&k)
}

/// Rewrites each fed row's drafts to the leading
/// [`SpecStepInputs::drafts_width`] of the previous step's proposals,
/// matching the device feed; an unmatched row keeps its host drafts.
pub(crate) fn feed_verified_drafts(
    previous: &[SmallVec<[i64; 4]>],
    prev_to_curr: &[i64],
    inputs: &mut SpecStepInputs,
) {
    let width = inputs.drafts_width();
    for (row, &current) in prev_to_curr.iter().enumerate() {
        let Ok(current) = usize::try_from(current) else {
            continue;
        };
        let (Some(slot), Some(drafts)) = (inputs.draft_tokens.get_mut(current), previous.get(row))
        else {
            continue;
        };
        *slot = drafts.iter().take(width).copied().collect();
    }
}

/// Decodes `rows` rows of float32 values from a host byte buffer, `width`
/// values per row — the one decode the blocking read ([`copy_f32_rows`])
/// and the page-locked pads both run on their bytes, chunked exactly as
/// the shared parser chunks the drafts, so the rows align with
/// `next_draft_tokens` whatever the batch's padding.
#[must_use]
pub fn decode_f32_rows(
    bytes: &[u8],
    rows: usize,
    width: usize,
) -> SmallVec<[SmallVec<[f32; 4]>; 32]> {
    assert!(width > 0, "a row of zero values cannot be chunked");
    bytes
        .chunks(width * 4)
        .take(rows)
        .map(|row| {
            row.as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_ne_bytes(*c))
                .collect()
        })
        .collect()
}

/// Decodes `rows` uint32 values from a host byte buffer, one per row:
/// the one decode the int32 lengths output's readers share, exactly as
/// the scores share [`decode_f32_rows`], so a row's verified length
/// decodes identically whichever path read its bytes.
#[must_use]
pub fn decode_u32_rows(bytes: &[u8], rows: usize) -> SmallVec<[u32; 32]> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .take(rows)
        .map(|word| u32::from_ne_bytes(*word))
        .collect()
}

/// One blocking read of an output tensor's host bytes: the copy, the
/// dtype and the minimum element count checked, then `decode` over the
/// borrowed bytes. Every blocking confidence read decodes inside.
pub(crate) fn copy_output_bytes<R>(
    rt: &mut dyn RuntimeBridge,
    tensor: &TensorHandle,
    dtype: Dtype,
    rows: usize,
    width: usize,
    decode: impl FnOnce(&[u8]) -> R,
) -> Result<R, SpecStepError> {
    let host = rt.copy_tensor_to_host(tensor);
    if host.is_null() {
        return Err(SpecStepError::BackendUnavailable);
    }
    // SAFETY: the host copy holds `tensor_num_elements` elements of its
    // dtype and outlives the slice read from it.
    let raw = unsafe { rt.tensor_data(&host) };
    if raw.is_null() {
        return Err(SpecStepError::BackendUnavailable);
    }
    let n = rt.tensor_num_elements(&host);
    let found = rt.tensor_dtype(&host);
    if found != dtype {
        return Err(refused(&format!(
            "a confidence output carries dtype {found:?}, expected the derived {dtype:?}"
        )));
    }
    if n < rows * width {
        return Err(refused(&format!(
            "a confidence output is not the derived [{rows}, {width}] \
             confidence output the sidecar declares"
        )));
    }
    // SAFETY: the data region holds `n` values of `dtype`, each
    // `size_bytes` wide.
    let bytes = unsafe { std::slice::from_raw_parts(raw, n * dtype.size_bytes()) };
    Ok(decode(bytes))
}

/// One blocking float32 read of a `[rows, width]` output tensor, chunked
/// into per-row values exactly as the shared parser chunks the drafts, so
/// the rows align with `next_draft_tokens` whatever the batch's padding.
/// The host copy's bytes decode through [`f32::from_ne_bytes`] — four
/// bytes per value, the same decode the page-locked pads use — rather
/// than an aligned `f32` view of the buffer.
pub fn copy_f32_rows(
    rt: &mut dyn RuntimeBridge,
    tensor: &TensorHandle,
    rows: usize,
    width: usize,
) -> Result<SmallVec<[SmallVec<[f32; 4]>; 32]>, SpecStepError> {
    copy_output_bytes(rt, tensor, Dtype::Float32, rows, width, |bytes| {
        decode_f32_rows(bytes, rows, width)
    })
}

/// One confidence output the boot serves: the graph name it reads and
/// the pad slot it lands in, the one descriptor both staging sites carry.
#[derive(Clone, Copy)]
pub(crate) enum ConfidenceOutput {
    /// The per-position scores, the ABI's fourth output.
    Scores,
    /// The per-row verified lengths a `per_row_verify` export returns
    /// right after the scores.
    VerifyLengths,
}

impl ConfidenceOutput {
    /// The output's fixed graph name.
    pub(crate) const fn name(self) -> &'static str {
        match self {
            Self::Scores => "output3",
            Self::VerifyLengths => "output4",
        }
    }

    pub(crate) const fn slot(self) -> usize {
        match self {
            Self::Scores => 0,
            Self::VerifyLengths => 1,
        }
    }
}

/// Logs why a step was refused: the error carries no reason of its own.
pub(crate) fn refused(reason: &str) -> SpecStepError {
    tracing::error!(reason, "spec step refused");
    SpecStepError::BackendUnavailable
}

/// The previous step's score source a per-row feed wires beside its drafts:
/// one input when the layout or schema carries a score slot, none without.
/// A score slot with no previous scores refuses the launch, because the
/// destinations were fixed at build time and the row map would wire into
/// the score slot.
///
/// # Errors
/// The layout carries a score slot but the previous step scattered no scores.
pub(crate) fn previous_score_source(
    score_slot: bool,
    previous: &SpecPrevOutputs,
) -> Result<(usize, Option<&TensorHandle>), SpecStepError> {
    if !score_slot {
        return Ok((0, None));
    }
    let Some(scores) = previous.next_draft_scores.as_ref() else {
        return Err(refused(
            "a per-row layout's feed needs the previous step's draft scores, which \
             this step in flight scattered none",
        ));
    };
    Ok((1, Some(scores)))
}

/// The flat 1-D view of a per-row feed's scores destination: the helper's
/// store vectorizes, and a k*4-byte row stride misaligns its vectors
/// whenever k is not a multiple of the vector width, so the helper takes
/// the buffer flat and the feed hands it a flat view.
pub(crate) fn flat_scores_view(
    rt: &mut dyn RuntimeBridge,
    scores: &TensorHandle,
    rows: usize,
    width: usize,
) -> TensorHandle {
    let elems = i64::try_from(rows * width).expect("elements fit i64");
    rt.create_view(scores, &[elems], Dtype::Float32)
}

/// Reads a synchronous step's outputs and the confidence pair. A per-row
/// step's rows each accept up to their own length, so the accepts read at
/// the proposal width and each row is checked once the lengths are read.
pub(crate) fn parse_sync_spec_outputs(
    rt: &mut dyn RuntimeBridge,
    output_map: &mut TensorMapHandle,
    confidence: engine_core::config::ConfidenceOutputs,
    batch_size: usize,
    k: usize,
    next_k: usize,
) -> Result<SpecStepOutputs, SpecStepError> {
    let reads_lengths = confidence.verify_lengths && k > 0;
    let bound = if reads_lengths { next_k } else { k };
    let mut parsed = parse_spec_outputs(rt, output_map, batch_size, bound, next_k, None)?;
    attach_sync_confidence(
        rt,
        output_map,
        confidence,
        &mut parsed,
        batch_size,
        k,
        next_k,
    )?;
    if reads_lengths {
        parsed.validate(batch_size, k, next_k)?;
    }
    Ok(parsed)
}

/// Reads the confidence outputs a synchronous step — a captured replay or
/// an eager forward — emitted, onto the parsed outputs: one blocking
/// float32 copy of the scores, chunked into per-row values exactly as the
/// shared parser chunks the drafts, and one int32 value per row for the
/// lengths. The overlap path stages the same reads into page-locked
/// pads at launch instead, because the captured output buffers are
/// overwritten by the next replay of the same key, so a late
/// blocking read is not a fallback there.
pub(crate) fn attach_sync_confidence(
    rt: &mut dyn RuntimeBridge,
    output_map: &mut TensorMapHandle,
    confidence: engine_core::config::ConfidenceOutputs,
    parsed: &mut SpecStepOutputs,
    batch_size: usize,
    k: usize,
    next_k: usize,
) -> Result<(), SpecStepError> {
    if !confidence.emits_scores() {
        return Ok(());
    }
    parsed.next_draft_scores = Some(Box::new(copy_f32_output(
        rt,
        output_map,
        ConfidenceOutput::Scores.name(),
        batch_size,
        next_k,
    )?));
    // A context step verifies nothing, so it reads no lengths whatever
    // the graph wrote.
    if confidence.verify_lengths && k > 0 {
        parsed.verify_lengths = Some(copy_lengths_output(
            rt,
            output_map,
            ConfidenceOutput::VerifyLengths.name(),
            batch_size,
        )?);
    }
    Ok(())
}

/// One output's blocking float32 read out of the step's map.
fn copy_f32_output(
    rt: &mut dyn RuntimeBridge,
    output_map: &mut TensorMapHandle,
    name: &str,
    rows: usize,
    width: usize,
) -> Result<SmallVec<[SmallVec<[f32; 4]>; 32]>, SpecStepError> {
    let tensor = rt.get_tensor_from_map(output_map, name);
    if tensor.is_null() {
        return Err(refused(&format!(
            "the fused graph returned no output {name}"
        )));
    }
    copy_f32_rows(rt, &tensor, rows, width)
}

/// The lengths output's blocking int32 read out of the step's map.
fn copy_lengths_output(
    rt: &mut dyn RuntimeBridge,
    output_map: &mut TensorMapHandle,
    name: &str,
    rows: usize,
) -> Result<SmallVec<[u32; 32]>, SpecStepError> {
    let tensor = rt.get_tensor_from_map(output_map, name);
    if tensor.is_null() {
        return Err(refused(&format!(
            "the fused graph returned no output {name}"
        )));
    }
    copy_lengths_rows(rt, &tensor, rows)
}

/// One blocking int32 read of the lengths output: one value per row.
pub(crate) fn copy_lengths_rows(
    rt: &mut dyn RuntimeBridge,
    tensor: &TensorHandle,
    rows: usize,
) -> Result<SmallVec<[u32; 32]>, SpecStepError> {
    copy_output_bytes(rt, tensor, Dtype::Int32, rows, 1, |bytes| {
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .take(rows)
            .map(|word| u32::from_ne_bytes(*word))
            .collect()
    })
}

/// How a launched step's confidence output reaches the host: copied into
/// this launch parity's page-locked pad, decoded at retire, or the host
/// rows a blocking read took at launch — the captured output buffers are
/// overwritten by the next replay of the same key, so a late blocking
/// read is not a fallback. Score-free steps stage nothing.
pub(crate) enum ConfidenceStaged {
    /// The output is being copied into the readback's pad `[parity][slot]`.
    Pad { parity: usize, slot: usize },
    /// The rows a blocking-at-launch fallback read. Boxed: the rows are
    /// the rare no-pinned-copies path, and the pad arm is two usizes.
    Host(Box<SmallVec<[SmallVec<[f32; 4]>; 32]>>),
    /// The lengths a blocking-at-launch fallback read, one per row.
    HostLengths(Box<SmallVec<[u32; 32]>>),
}

/// The confidence outputs one launched step staged: how each reaches the
/// host. `None` per output the boot's sidecar did not admit.
#[derive(Default)]
pub(crate) struct ConfidenceReadbackStaged {
    pub(crate) scores: Option<ConfidenceStaged>,
    pub(crate) lengths: Option<ConfidenceStaged>,
}

/// One step's readback geometry: the pad pair it stages into, its rows,
/// the scores' width, and the verify width, `0` on a context step, which
/// then stages no lengths.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ConfidenceStep {
    pub(crate) parity: usize,
    pub(crate) rows: usize,
    pub(crate) k: usize,
    pub(crate) width: usize,
}

/// The confidence outputs' page-locked pads and their staging, shared by
/// every adapter whose graph emits scores beside its drafts: one pad per
/// launch parity and output, `[parity][output]`, the scores at 0 and the
/// per-row verified lengths at 1. Allocated lazily on score-emitting
/// boots; empty on a boot that emits no scores, whose launches stage
/// nothing.
pub(crate) struct ConfidenceReadback {
    pads: [[SpecReadbackSlot; 2]; 2],
    fallback_warned: bool,
}

impl ConfidenceReadback {
    pub(crate) fn new() -> Self {
        Self {
            pads: [
                [SpecReadbackSlot::new(), SpecReadbackSlot::new()],
                [SpecReadbackSlot::new(), SpecReadbackSlot::new()],
            ],
            fallback_warned: false,
        }
    }

    /// Stages one confidence output's readback for a launched overlap step:
    /// the page-locked pad when the backend enqueues the copy, else the
    /// rows of a blocking read taken here at launch — the captured output
    /// buffers are overwritten by the next replay of the same key, so a
    /// late blocking read is not a fallback.
    fn stage_output(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        output_map: &mut TensorMapHandle,
        output: ConfidenceOutput,
        parity: usize,
        rows: usize,
        width: usize,
    ) -> Result<ConfidenceStaged, SpecStepError> {
        let name = output.name();
        let tensor = rt.get_tensor_from_map(output_map, name);
        if tensor.is_null() {
            return Err(refused(&format!(
                "the fused graph returned no output {name}"
            )));
        }
        let elems = rt.tensor_num_elements(&tensor);
        let dtype = rt.tensor_dtype(&tensor);
        let elem_bytes = dtype.size_bytes();
        // Each output carries its own dtype; the launch path has no
        // validate_output_abi, so this check is its only ABI guard.
        let want = match output {
            ConfidenceOutput::VerifyLengths => Dtype::Int32,
            ConfidenceOutput::Scores => Dtype::Float32,
        };
        if dtype != want {
            return Err(refused(&format!(
                "output `{name}` carries dtype {dtype:?}, expected the derived {want:?}"
            )));
        }
        if elems < rows * width {
            return Err(refused(&format!(
                "output `{name}` is not the derived [{rows}, {width}] confidence \
                 output the sidecar declares"
            )));
        }
        // The caller's launch parity counts up only after the step's
        // readbacks are staged, so the pads this launch fills are the
        // ones its retire will decode.
        let slot = output.slot();
        let staged = &mut self.pads[parity][slot];
        let bytes = elems * elem_bytes;
        let pad_granted = staged.ensure_capacity(rt, bytes);
        let copied = pad_granted
            && staged
                .pad()
                .is_some_and(|pad| rt.copy_tensor_to_host_pad_async(&tensor, pad));
        let readback = if copied {
            staged.record(dtype, elems);
            ConfidenceStaged::Pad { parity, slot }
        } else {
            if !self.fallback_warned {
                self.fallback_warned = true;
                let step = if pad_granted {
                    "the async copy into it was refused"
                } else {
                    "no pad of its byte size was granted"
                };
                tracing::warn!(
                    "the {name} readback ({bytes} B) falls back to a blocking \
                     host copy: {step}; overlap does not hide the GPU wait"
                );
            }
            if want == Dtype::Int32 {
                ConfidenceStaged::HostLengths(Box::new(copy_lengths_rows(rt, &tensor, rows)?))
            } else {
                ConfidenceStaged::Host(Box::new(copy_f32_rows(rt, &tensor, rows, width)?))
            }
        };
        Ok(readback)
    }

    /// Stages the step's confidence outputs; a pad the backend cannot stage
    /// falls back to a blocking read taken here, because the next replay
    /// of the same capture key overwrites those buffers.
    pub(crate) fn stage(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        output_map: &mut TensorMapHandle,
        confidence: engine_core::config::ConfidenceOutputs,
        step: ConfidenceStep,
    ) -> Result<ConfidenceReadbackStaged, SpecStepError> {
        let scores = confidence
            .emits_scores()
            .then(|| {
                self.stage_output(
                    rt,
                    output_map,
                    ConfidenceOutput::Scores,
                    step.parity,
                    step.rows,
                    step.width,
                )
            })
            .transpose()?;
        // A context step verifies nothing, so it stages no lengths
        // whatever the graph wrote.
        let lengths = (confidence.verify_lengths && step.k > 0)
            .then(|| {
                self.stage_output(
                    rt,
                    output_map,
                    ConfidenceOutput::VerifyLengths,
                    step.parity,
                    step.rows,
                    1,
                )
            })
            .transpose()?;
        Ok(ConfidenceReadbackStaged { scores, lengths })
    }

    /// Decodes one confidence output's page-locked pad at retire: the copy
    /// was enqueued at launch and this retire's event wait already covered
    /// it. Chunks by the same k the drafts decode with, so the rows align
    /// with `next_draft_tokens` before the DP unpadding slices the real
    /// rows out.
    fn decode_pad(
        &self,
        parity: usize,
        slot: usize,
        rows: usize,
        k: usize,
    ) -> Result<SmallVec<[SmallVec<[f32; 4]>; 32]>, SpecStepError> {
        let staged = &self.pads[parity][slot];
        let bytes = staged.bytes();
        // The staging record says the pad holds float32; the byte count is
        // the retire-time check that the copy landed whole.
        if staged.dtype() != Dtype::Float32 || bytes.len() < rows * k * 4 {
            return Err(SpecStepError::BackendUnavailable);
        }
        Ok(decode_f32_rows(bytes, rows, k))
    }

    /// One staged confidence output's rows at retire: the pad decodes
    /// here, the blocking fallback's rows were read at launch.
    pub(crate) fn staged_rows(
        &self,
        staged: ConfidenceStaged,
        rows: usize,
        k: usize,
    ) -> Result<SmallVec<[SmallVec<[f32; 4]>; 32]>, SpecStepError> {
        match staged {
            ConfidenceStaged::Pad { parity, slot } => self.decode_pad(parity, slot, rows, k),
            ConfidenceStaged::Host(rows) => Ok(*rows),
            ConfidenceStaged::HostLengths(_) => unreachable!("the scores stage as rows"),
        }
    }

    /// Decodes the lengths output's page-locked pad at retire: one int32
    /// per launched row, before the DP unpadding slices the real rows out.
    pub(crate) fn staged_lengths(
        &self,
        staged: ConfidenceStaged,
        rows: usize,
    ) -> Result<SmallVec<[u32; 32]>, SpecStepError> {
        match staged {
            ConfidenceStaged::Pad { parity, slot } => {
                let slot = &self.pads[parity][slot];
                let bytes = slot.bytes();
                if slot.dtype() != Dtype::Int32 || bytes.len() < rows * 4 {
                    return Err(SpecStepError::BackendUnavailable);
                }
                Ok(bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .take(rows)
                    .map(|word| u32::from_ne_bytes(*word))
                    .collect())
            }
            ConfidenceStaged::HostLengths(lengths) => Ok(*lengths),
            ConfidenceStaged::Host(_) => unreachable!("the lengths stage as words"),
        }
    }
}

/// A per-row layout's carrier for a step with no scores to rank: zero
/// drafts and scores at the proposal width, zero coefficients.
pub(crate) fn zeroed_per_row(
    batch_size: usize,
    next_k: usize,
) -> (SmallVec<[SmallVec<[i64; 4]>; 32]>, PerRowVerify) {
    (
        (0..batch_size)
            .map(|_| (0..next_k).map(|_| 0_i64).collect())
            .collect(),
        zeroed_scores(batch_size, next_k),
    )
}

pub(crate) fn zeroed_scores(batch_size: usize, next_k: usize) -> PerRowVerify {
    PerRowVerify {
        draft_scores: (0..batch_size)
            .map(|_| (0..next_k).map(|_| 0.0).collect())
            .collect(),
        score_coeffs: smallvec::smallvec![0.0; next_k + 1],
    }
}

/// A context step's inputs on a per-row layout, which binds every proposal
/// and the score pair on every step: zeroed, since the step verifies none.
/// Every executor wraps its sync and overlap context steps through here.
pub(crate) fn per_row_context_inputs(
    per_row_layout: bool,
    inputs: &SpecStepInputs,
) -> Cow<'_, SpecStepInputs> {
    if !per_row_layout || inputs.k != 0 || inputs.per_row.is_some() {
        return Cow::Borrowed(inputs);
    }
    let (draft_tokens, carrier) = zeroed_per_row(inputs.batch_size, inputs.next_k);
    let mut owned = inputs.clone();
    owned.draft_tokens = draft_tokens;
    owned.per_row = Some(Box::new(carrier));
    Cow::Owned(owned)
}

/// Replays each cached prompt row's prefix boundary with its known successor
/// for `NextN`'s cache; decode rows pass through. The caller returns the
/// original batch so scheduler progress excludes replay.
#[must_use]
pub fn boundary_replay_batch(batch: &ReadyBatch) -> ReadyBatch {
    let mut replay = batch.clone();
    replay.tokens.clear();
    replay.row_offsets.clear();
    replay.row_offsets.push(0);
    for (row, seq) in replay.sequences.iter_mut().enumerate() {
        let cached = batch.kv_inputs.class0().cache_lengths[row];
        if seq.is_prefilling && cached > 0 {
            assert_eq!(
                seq.cached_token_count,
                usize::try_from(cached).expect("cache length fits usize")
            );
            let token = seq
                .prefill_replay_token
                .expect("a cached prompt row needs its boundary token");
            seq.active_tokens.insert(0, token);
            seq.cached_token_count -= 1;
            // The boundary is now an active token of the replay itself.
            seq.replays_boundary = false;
            for class in &mut replay.kv_inputs.classes {
                assert_eq!(class.cache_lengths[row], cached);
                class.cache_lengths[row] -= 1;
            }
        }
        replay.tokens.extend_from_slice(&seq.active_tokens);
        replay
            .row_offsets
            .push(u32::try_from(replay.tokens.len()).expect("prefill offsets fit u32"));
    }
    // The prepended boundary shifts every later packed position, so the
    // scatter destinations must follow the replay geometry, not the original.
    // Remap the same rows the scheduler gathered: each sequence's vision
    // window, which already reaches back to the replayed position.
    if let Some(vision) = &mut replay.vision {
        let per_seq: Vec<Vec<i32>> = batch
            .sequences
            .iter()
            .map(|s| {
                let window = s.vision_window();
                s.images
                    .iter()
                    .flat_map(|img| {
                        let rows = img.active_rows(window.start, window.end);
                        img.image_token_indices[rows].iter().copied()
                    })
                    .collect()
            })
            .collect();
        let per_seq: Vec<&[i32]> = per_seq.iter().map(Vec::as_slice).collect();
        let cached: Vec<u32> = replay
            .sequences
            .iter()
            .map(|s| u32::try_from(s.cached_token_count).expect("cached count fits u32"))
            .collect();
        let indices =
            engine_core::compute_multimodal_merge_indices(&per_seq, &cached, &replay.row_offsets);
        assert_eq!(indices.len(), vision.image_token_indices.len());
        vision.image_token_indices = indices;
    }
    replay
}

/// The batch a fused spec adapter runs for `batch` at `k` drafts. A fused
/// `NextN` drafter reads each position's successor token, so for one a context
/// step or a mixed verify step runs [`boundary_replay_batch`].
#[must_use]
pub fn fused_forward_batch(
    batch: &ReadyBatch,
    k: usize,
    fused_next_n: bool,
) -> std::borrow::Cow<'_, ReadyBatch> {
    if fused_next_n && (k == 0 || !batch.is_decode()) {
        std::borrow::Cow::Owned(boundary_replay_batch(batch))
    } else {
        std::borrow::Cow::Borrowed(batch)
    }
}

/// A context step's forward, submitted but not awaited
/// ([`SpecContextForward::submit`]).
pub struct ContextSubmit {
    /// The forward. Its outputs are the step's own: `output1` holds each row's
    /// next token and `output2` its `next_k` drafts.
    pub forward: AsyncExecToken,
    /// What the forward reads, held until the step retires and then handed
    /// to [`SpecContextForward::finish`].
    pub keep: Box<dyn Any + Send>,
    /// The rows the outputs hold: the batch's, or more for a forward that
    /// pads the batch, whose [`SpecContextForward::finish`] maps them back.
    pub rows: usize,
}

/// The context step (`k == 0`) of an adapter whose context steps launch
/// behind the step in flight. The forward reads inputs of its own, so it never
/// writes the input set the step in flight reads. The executor owns the rest
/// of the step, the same for every adapter (`crate::spec_context_overlap`).
pub trait SpecContextForward {
    /// Builds a map of the step's own from `inputs` and submits the forward
    /// with [`RuntimeBridge::execute_model_async_with`], without awaiting it.
    /// A map that copies a grammar bitmask or waits on a completion flag
    /// takes both from `staging`. The executor's launch gate, not the
    /// adapter, syncs the devices first when they are short of room.
    ///
    /// # Errors
    /// A refusal, with nothing submitted.
    fn submit(
        &mut self,
        inputs: &SpecStepInputs,
        batch: &ReadyBatch,
        rt: &mut dyn RuntimeBridge,
        staging: &mut ContextStaging,
    ) -> Result<ContextSubmit, SpecStepError>;

    /// Enqueues work on the forward's outputs once its submission has settled,
    /// ahead of their readback.
    fn after_submit(
        &mut self,
        _rt: &mut dyn RuntimeBridge,
        _outputs: &mut TensorMapHandle,
        _keep: &mut (dyn Any + Send),
    ) {
    }

    /// Names the outputs a successor can use as its device feed.
    fn context_output_names(&self) -> ContextOutputs {
        ContextOutputs::positional()
    }

    /// Takes back [`ContextSubmit::keep`] once the forward has run, with the
    /// outputs read back.
    ///
    /// # Errors
    /// Outputs the adapter refuses; the step commits nothing.
    fn finish(
        &mut self,
        _keep: Box<dyn Any + Send>,
        _outputs: &mut SpecStepOutputs,
    ) -> Result<(), SpecStepError> {
        Ok(())
    }
}

/// Whether an adapter's graph takes multi-token prompt rows in a verify step,
/// which mixed verify needs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PromptRows {
    /// The graph commits per row and accepts none of a prompt row's MAGIC drafts.
    Taken,
    /// Why the graph cannot take them, or that nobody has checked it.
    Refused(&'static str),
}

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct BootSwitches {
    pub(crate) capture: bool,
    pub(crate) adaptive_width: bool,
}

/// Whether a warmup shape is covered, ineligible, or failed during capture.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WarmupCapture {
    /// A retained graph covers the shape.
    Engaged,
    /// The adapter rejected the shape before attempting capture.
    Refused,
    /// The capture attempt failed.
    Failed,
}

impl WarmupCapture {
    #[must_use]
    pub fn engaged(self) -> bool {
        matches!(self, Self::Engaged)
    }

    pub(crate) fn capture_outcome(self) -> CaptureOutcome {
        match self {
            Self::Engaged => CaptureOutcome::Hit,
            Self::Refused => CaptureOutcome::Refused,
            Self::Failed => CaptureOutcome::Failed,
        }
    }
}

/// A speculative step backed by a compiled graph on a device.
pub trait RuntimeSpecStepExecutor: Send {
    /// Installs EP buffers after the engine's communication handshake.
    fn configure_ep(
        &mut self,
        _rt: &mut dyn RuntimeBridge,
        _ep: Option<&crate::ep_init::EpHandshake>,
    ) -> Result<(), String> {
        Ok(())
    }

    /// Takes the tokens of the padding rows this adapter's forwards routed
    /// since the last call: inert rows it grew a captured step's replicas
    /// with, each routing an anchor and its drafts through the experts. The
    /// executor tags them in the EPLB batch mix. Zero for an adapter that
    /// never pads.
    fn take_padding_tokens(&mut self) -> u64 {
        0
    }

    /// Bytes of one EP atomic-counter buffer the fused graph declares, which a
    /// spec-only boot's EP handshake allocates. `None` when the graph takes
    /// no EP inputs.
    fn ep_counter_bytes(&self) -> Option<u64> {
        None
    }

    /// Declares overlap support before artifacts or overlap helpers are
    /// loaded, so a backend that never overlaps can refuse at boot
    /// (`Config::validate_spec_overlap_capability`).
    #[must_use]
    fn supports_overlap() -> bool
    where
        Self: Sized,
    {
        false
    }

    /// Declares, before the artifact loads, whether a verify step may carry
    /// prompt rows for `model`; boot refuses mixed verify on a refusal.
    #[must_use]
    fn prompt_rows(model: &engine_core::ModelParams) -> PromptRows
    where
        Self: Sized,
    {
        let _ = model;
        PromptRows::Refused("mixed verify is not checked end to end on this adapter")
    }

    /// Whether this loaded adapter implements [`Self::launch_overlap_with`]
    /// and [`Self::retire_overlap`].
    fn overlap_capable(&self) -> bool {
        false
    }

    /// This adapter's context step, when it launches behind the step in
    /// flight on the executor's path. `None` drains that step first.
    fn context_forward(&mut self) -> Option<&mut dyn SpecContextForward> {
        None
    }

    /// Whether context output readback needs confidence pads.
    fn context_confidence_outputs(&self) -> bool {
        false
    }

    /// Whether an overlapped launch can take its grammar masks after it
    /// launched ([`ReadyBatch::grammar_mask_gate`]): the graph copies its
    /// bitmask behind a host-wait gate just before acceptance, so a runtime
    /// worker can write the masks while the target forward runs.
    fn grammar_mask_gate(&self) -> bool {
        false
    }

    /// Whether [`Self::launch_overlap_with`] takes a batch carrying prompt rows
    /// (a mixed verify step); one that refuses them runs it synchronously.
    fn spec_overlap_takes_mixed_batches(&self) -> bool {
        false
    }

    /// Whether every overlapped launch runs through the in-place feed
    /// (`spec_realize_inplace`), with no eager feed chain to fall back on.
    /// `Executor::spec_overlap_capable` then requires that helper at any
    /// tensor-parallel degree, so startup refuses rather than every launch.
    fn feeds_in_place_only(&self) -> bool {
        false
    }

    /// Build this adapter over the unified KV cache: its `kv_blocks` are the
    /// leaves' views, its lookup tables and row-id tables come from the batch's
    /// KV steps, and any ring or shadow it needs is a scratch leaf of the same
    /// arena. Returns whether the adapter supports it; the engine refuses a
    /// spec adapter that does not.
    fn set_unified_kv(&mut self, kv: crate::kv_leaves::UnifiedKv) -> bool {
        let _ = kv;
        false
    }

    /// Rewires whatever this adapter wired from the unified cache's views
    /// and still holds, after the engine sized the stand-in cache it was
    /// handed ([`Self::set_unified_kv`]): the handle now reads the sized
    /// cache, whose views live in a new arena. Runs before any capture and
    /// with nothing in flight; the stand-in's arena is freed right after.
    ///
    /// The default does nothing, which is right only for an adapter that
    /// wires every KV view afresh from the handle each time it builds or
    /// stages a map, and keeps no map or view across steps from before
    /// sizing (captures come after it).
    ///
    /// # Errors
    /// When a held input cannot be rewired.
    fn rewire_kv(&mut self, rt: &mut dyn RuntimeBridge) -> Result<(), String> {
        let _ = rt;
        Ok(())
    }

    /// Releases resident checkpoint pages after initialization, keeping the
    /// mappings alive for registry-backed host scalars. Returns bytes advised.
    /// Adapters without their own checkpoint mappings return zero.
    fn release_weight_pages(&self) -> usize {
        0
    }

    /// Wire the compiled program and its initialized model. Until both are set
    /// every runtime path reports [`SpecStepError::BackendUnavailable`].
    ///
    /// `sampleable_vocab` bounds the token ids the fused graph may commit or
    /// draft: ids in `sampleable_vocab..vocab_size` are `lm_head` padding
    /// rows, denied through the grammar-bitmask input's baseline.
    fn set_handles(
        &mut self,
        compiled: CompiledModelHandle,
        model: ModelHandle,
        vocab_size: usize,
        sampleable_vocab: usize,
        hidden_size: usize,
        n_devices: usize,
    );

    /// One forward of the fused graph: verify `inputs.k` drafts per row and
    /// propose `inputs.next_k` for each. A context step verifies none
    /// (`k == 0`), and its rows may be prefill chunks.
    ///
    /// A state-rollback adapter wires the unified cache's live pool leaves
    /// into its fused graph; the executor has already run this batch's KV ops
    /// (row zeroing, copies) on the execution stream, before this call.
    fn execute_step(
        &mut self,
        inputs: &SpecStepInputs,
        batch: &ReadyBatch,
        rt: &mut dyn RuntimeBridge,
    ) -> Result<SpecStepOutputs, SpecStepError>;

    /// A boot cost is meaningful only when the probe reuses a retained graph.
    fn replay_boot_probe(
        &mut self,
        _inputs: &SpecStepInputs,
        _batch: &ReadyBatch,
        _rt: &mut dyn RuntimeBridge,
    ) -> Result<SpecStepOutputs, SpecStepError> {
        Err(SpecStepError::BackendUnavailable)
    }

    /// Dispatch a step without awaiting it, chaining off `prev` when the
    /// previous step's outputs feed this one on the device.
    ///
    /// `prev` and the state returned are this implementation's own, erased.
    /// The executor never passes a synchronous step's result as `prev`.
    /// The flag beside the state says whether a captured graph served the
    /// step, so the executor's bracket closes with the answer at launch.
    #[allow(clippy::too_many_arguments)]
    fn launch_overlap_with(
        &mut self,
        inputs: &SpecStepInputs,
        batch: &ReadyBatch,
        rt: &mut dyn RuntimeBridge,
        helpers: &SpecOverlapHelpers<'_>,
        prev: Option<&(dyn Any + Send)>,
        prev_to_curr: &[i64],
    ) -> Result<(Box<dyn Any + Send>, bool), SpecStepError> {
        let _ = (inputs, batch, rt, helpers, prev, prev_to_curr);
        Err(SpecStepError::BackendUnavailable)
    }

    /// Whether [`Self::launch_overlap_behind_context`] feeds a verify step
    /// from the context step in flight, so the rows whose prompt that step
    /// finishes may join the verify step. Default `false`: they wait for its
    /// commit.
    fn feeds_verify_from_context_steps(&self) -> bool {
        false
    }

    /// [`Self::launch_overlap_with`] behind a context step in flight on the
    /// shared chain, feeding the rows the two steps share from `context`.
    /// `prev_to_curr` maps the context step's rows to this batch's. The
    /// launch keeps `context`'s staged inputs until its step retires.
    ///
    /// # Errors
    /// The adapter's refusal. The default refuses every launch.
    #[allow(clippy::too_many_arguments)]
    fn launch_overlap_behind_context(
        &mut self,
        inputs: &SpecStepInputs,
        batch: &ReadyBatch,
        rt: &mut dyn RuntimeBridge,
        helpers: &SpecOverlapHelpers<'_>,
        context: ContextFeed<'_>,
        prev_to_curr: &[i64],
    ) -> Result<Box<dyn Any + Send>, SpecStepError> {
        let _ = (inputs, batch, rt, helpers, context, prev_to_curr);
        Err(SpecStepError::BackendUnavailable)
    }

    /// The outputs a context step on the shared chain committed, in its
    /// batch's row order, before any step behind it retires; `None` when its
    /// retire failed. A verify step fed from it verified these drafts, which
    /// the host never staged.
    fn context_step_retired(&mut self, outputs: Option<&SpecStepOutputs>) {
        let _ = outputs;
    }

    /// Await a launched step and read its outputs, with the inputs it ran on.
    /// Another implementation's state is refused, not guessed at.
    fn retire_overlap(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        inflight: Box<dyn Any + Send>,
    ) -> Result<(SpecStepOutputs, SpecStepInputs), SpecStepError> {
        let _ = (rt, inflight);
        Err(SpecStepError::BackendUnavailable)
    }

    /// Capture the graph for `batch`'s shape at width `k`; an adapter must
    /// key the capture on `k`. The executor calls it once per allowed width.
    /// A refusal gives the sweep no evidence about which larger shapes fit.
    fn warmup_spec_capture(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        batch: &ReadyBatch,
        k: usize,
    ) -> WarmupCapture;

    /// A cost probe must stay within the partition run that supplied its claim.
    fn boot_capture_plan(
        &self,
        _ctx: &crate::spec_capture::CaptureCtx,
    ) -> Option<Vec<crate::spec_capture::Candidate<()>>> {
        None
    }

    /// Ordered sampling buckets for adapter boot targets. `None` preserves
    /// the synthetic batch's sampling values.
    fn boot_capture_sampling(&self) -> Option<Vec<(i64, f32)>> {
        None
    }

    /// Runs one eager decode for the ledger on stand-in KV, without capturing.
    /// Returns false when this adapter does not support the measurement.
    fn warmup_eager_decode(
        &mut self,
        _rt: &mut dyn RuntimeBridge,
        _batch: &ReadyBatch,
        _k: usize,
    ) -> bool {
        false
    }

    fn spec_captured_count(&self) -> usize;

    /// The fields this adapter's capture key adds past the partition counts
    /// for a warmup batch of `batch_size` rows whose longest row caches
    /// `cache_length` tokens, verifying `k` drafts. Warmup splits a
    /// reachable band where they change, so each part is captured at its own
    /// top. Empty when the key adds none.
    fn capture_split_at(
        &self,
        batch_size: usize,
        cache_length: usize,
        k: usize,
        sm_count: usize,
    ) -> SmallVec<[usize; 3]> {
        let _ = (batch_size, cache_length, k, sm_count);
        SmallVec::new()
    }

    /// The largest decode batch this adapter can capture on `sm_count` SMs.
    /// Warmup nominates nothing above it: a refused shape counts toward the
    /// run of failures that ends the sweep as if the graph pool were full.
    fn max_capture_batch(&self, sm_count: usize) -> usize {
        let _ = sm_count;
        usize::MAX
    }

    /// Whether the adapter can replay a batch padded up to a larger captured
    /// graph. Warmup asks before it picks its batch ladder: the sparse padded
    /// ladder leaves batch sizes off its rungs that only padding can replay,
    /// so an adapter that cannot pad needs the exact-match ladder and its
    /// fill tier.
    fn supports_capture_padding(&self) -> bool {
        false
    }

    /// Let a batch with no exact capture replay a larger captured graph,
    /// padded with inert rows (each leaf's null page in every lookup row and
    /// row table: they read and write only null pages). Warmup calls
    /// it once after its sweep, only when [`Self::supports_capture_padding`]
    /// is true and a capture engaged.
    fn enable_capture_padding(&mut self) {}
}

#[cfg(test)]
pub(crate) mod tests {
    use std::{
        any::{Any, TypeId},
        fs,
        path::PathBuf,
        sync::Arc,
    };

    use engine_core::{ReadyBatch, RequestId, SequenceInfo, test_util::FakeBridge};
    use engine_safetensors::WeightLoader;
    use engine_spec_step::{PerRowVerify, SpecMetrics, SpecStepInputs};
    use smallvec::{SmallVec, smallvec};

    use super::{
        RuntimeSpecStepExecutor, feed_verified_drafts, record_committed_verify, spec_step_inputs,
    };
    use crate::BlockSpecStepExecutor;

    #[test]
    fn submitted_step_abandons_masks_before_waiting_for_devices() {
        let late = Arc::new(super::GrammarMaskGate::default());
        let worker_masks = Arc::clone(&late);
        let mut rt = FakeBridge::new();
        rt.set_device_wait_hook(move |_| assert!(worker_masks.abandoned()));

        super::drain_submitted_step(&mut rt, Some(&late));

        assert_eq!(rt.synchronize_devices_calls(), 1);
    }

    /// No step resolves to none, this implementation's state to itself, and
    /// another's to a refusal rather than to no step.
    #[test]
    fn own_predecessor_tells_no_step_from_a_foreign_one() {
        use std::any::Any;

        use super::{ForeignPredecessor, own_predecessor};
        assert_eq!(own_predecessor::<u32>(None), Ok(None));
        let own: Box<dyn Any + Send> = Box::new(7_u32);
        assert_eq!(own_predecessor::<u32>(Some(own.as_ref())), Ok(Some(&7)));
        let foreign: Box<dyn Any + Send> = Box::new("x");
        assert_eq!(
            own_predecessor::<u32>(Some(foreign.as_ref())),
            Err(ForeignPredecessor)
        );
    }

    pub(crate) struct WeightFixture {
        path: PathBuf,
        pub(crate) mapped_bytes: usize,
    }

    impl WeightFixture {
        pub(crate) fn new(tag: &str) -> Self {
            let path = std::env::temp_dir().join(format!(
                "mach-release-pages-{tag}-{}.safetensors",
                std::process::id()
            ));
            let header = br#"{"weight":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#;
            let mut bytes = Vec::from(u64::try_from(header.len()).unwrap().to_le_bytes());
            bytes.extend_from_slice(header);
            bytes.extend_from_slice(&1.0_f32.to_le_bytes());
            fs::write(&path, &bytes).unwrap();
            Self {
                path,
                mapped_bytes: bytes.len(),
            }
        }

        pub(crate) fn load(&self) -> WeightLoader {
            WeightLoader::load(self.path.to_str().unwrap(), str::to_owned).unwrap()
        }
    }

    impl Drop for WeightFixture {
        fn drop(&mut self) {
            fs::remove_file(&self.path).unwrap();
        }
    }

    #[test]
    fn decode_f32_rows_refuses_a_zero_width() {
        let bytes = 1.0_f32.to_ne_bytes();
        let result = std::panic::catch_unwind(|| super::decode_f32_rows(&bytes, 1, 0));
        assert!(result.is_err(), "width 0 is refused");
    }

    #[test]
    fn decode_u32_rows_chunks_one_word_per_row() {
        let bytes: Vec<u8> = [7_u32, 0x0700_0000, 9]
            .iter()
            .flat_map(|&word| word.to_ne_bytes())
            .collect();
        assert_eq!(
            super::decode_u32_rows(&bytes, 2).to_vec(),
            vec![7_u32, 0x0700_0000],
            "each 4-byte word is one row's length, and only `rows` decode"
        );
    }

    #[test]
    fn release_weight_pages_covers_each_adapter_owned_mapping() {
        let target = WeightFixture::new("target");
        let draft = WeightFixture::new("draft");
        let mut block = BlockSpecStepExecutor::new_unavailable();
        assert_eq!(block.release_weight_pages(), 0);
        block.retain_weight_storage(vec![target.load(), draft.load()], Vec::new());
        let bytes = target.mapped_bytes + draft.mapped_bytes;
        assert_eq!(block.release_weight_pages(), bytes);
        assert_eq!(block.release_weight_pages(), bytes, "mappings stay owned");
    }

    fn verify_batch(n: usize, prefill_row: Option<usize>) -> ReadyBatch {
        let mut batch = ReadyBatch::default();
        for i in 0..n {
            batch.sequences.push(SequenceInfo {
                id: RequestId(i as u64 + 1),
                is_prefilling: prefill_row == Some(i),
                ..Default::default()
            });
        }
        batch
    }

    #[test]
    fn a_decode_only_verify_counts_every_row() {
        let batch = verify_batch(3, None);
        let mut metrics = SpecMetrics::default();
        record_committed_verify(&mut metrics, &batch, &[1, 2, 0]);
        assert_eq!(metrics.committed_batches, 1);
        assert_eq!(metrics.committed_rows, 3);
        assert_eq!(metrics.accepted_draft_tokens, 3);
        assert_eq!(metrics.mixed_verify_batches, 0);
    }

    #[test]
    fn a_mixed_verify_counts_only_decode_rows() {
        let batch = verify_batch(3, Some(0));
        let mut metrics = SpecMetrics::default();
        record_committed_verify(&mut metrics, &batch, &[0, 2, 1]);
        assert_eq!(metrics.committed_batches, 1);
        assert_eq!(metrics.committed_rows, 2);
        assert_eq!(metrics.accepted_draft_tokens, 3);
        assert_eq!(metrics.mixed_verify_batches, 1);
    }

    fn trim_inputs(batch_size: usize, k: usize) -> SpecStepInputs {
        SpecStepInputs {
            batch_size,
            k,
            next_k: k,
            draft_tokens: (0..batch_size)
                .map(|row| {
                    (0..k)
                        .map(|j| i64::try_from(row * 10 + j).unwrap())
                        .collect()
                })
                .collect(),
            sampling: crate::GemmaMtpSpecStepExecutor::sampling_params_from_batch(
                &ReadyBatch::default(),
            ),
            per_row: None,
        }
    }

    #[test]
    fn a_fed_row_gets_the_leading_k_of_its_previous_proposals() {
        let previous: &[SmallVec<[i64; 4]>] = &[smallvec![100, 101, 102, 103, 104]];
        let mut inputs = trim_inputs(1, 3);
        feed_verified_drafts(previous, &[0], &mut inputs);
        assert_eq!(inputs.draft_tokens[0].as_slice(), &[100, 101, 102]);
    }

    #[test]
    fn an_unmatched_mapping_entry_keeps_the_host_drafts() {
        let previous: &[SmallVec<[i64; 4]>] = &[smallvec![100, 101, 102], smallvec![200, 201, 202]];
        let mut inputs = trim_inputs(1, 3);
        let before = inputs.draft_tokens.clone();
        // A negative entry and one past the draft rows keep their host drafts.
        feed_verified_drafts(previous, &[-1, 1, 7], &mut inputs);
        assert_eq!(inputs.draft_tokens, before);
    }

    #[test]
    fn a_row_past_the_previous_rows_keeps_its_host_drafts() {
        let previous: &[SmallVec<[i64; 4]>] = &[smallvec![100, 101, 102], smallvec![200, 201, 202]];
        let mut inputs = trim_inputs(3, 3);
        feed_verified_drafts(previous, &[0, 1, 2], &mut inputs);
        assert_eq!(inputs.draft_tokens[0].as_slice(), &[100, 101, 102]);
        assert_eq!(inputs.draft_tokens[1].as_slice(), &[200, 201, 202]);
        assert_eq!(inputs.draft_tokens[2].as_slice(), &[20, 21, 22]);
    }

    /// A decode batch of `rows` rows carrying `k` drafts and the per-row
    /// verify data, with distinct per-row, per-position scores.
    fn per_row_batch(rows: usize, k: usize) -> ReadyBatch {
        let mut batch = ReadyBatch::default();
        for i in 0..rows {
            let seq = SequenceInfo {
                id: RequestId(u64::try_from(i + 1).unwrap()),
                ..SequenceInfo::default()
            };
            batch.sequences.push(seq);
        }
        let drafts: SmallVec<[SmallVec<[i64; 4]>; 32]> = (0..rows)
            .map(|row| {
                (0..k)
                    .map(|pos| i64::try_from(row * 10 + pos).unwrap())
                    .collect()
            })
            .collect();
        batch.set_spec_draft_tokens(drafts, k).unwrap();
        let scores: SmallVec<[SmallVec<[f32; 4]>; 32]> = (0..rows)
            .map(|row| {
                (0..k)
                    .map(|pos| f32::from(u16::try_from(10 * row + pos).expect("score fits")))
                    .collect()
            })
            .collect();
        batch
            .set_spec_per_row_verify(scores, k, smallvec![0.25, 0.5, 0.75, 1.0])
            .unwrap();
        batch
    }

    /// A decode batch whose rows carry `drafts` per row.
    fn batch_with_drafts(drafts: &[SmallVec<[i64; 4]>]) -> ReadyBatch {
        let mut batch = ReadyBatch::default();
        for row in 0..drafts.len() {
            batch.sequences.push(SequenceInfo {
                id: RequestId(u64::try_from(row).expect("row id")),
                active_tokens: smallvec![1],
                ..Default::default()
            });
        }
        batch
            .set_spec_draft_tokens(drafts.to_vec().into(), drafts[0].len())
            .expect("the carrier matches the rows");
        batch
    }

    #[test]
    fn spec_step_inputs_copies_the_per_row_carrier() {
        let batch = per_row_batch(3, 3);
        let inputs = super::spec_step_inputs(&batch, 2, 3).unwrap();
        let per_row = inputs.per_row.expect("the carrier rides the step");
        assert_eq!(
            Any::type_id(
                batch
                    .spec_per_row
                    .as_deref()
                    .expect("the batch carries scores")
            ),
            TypeId::of::<PerRowVerify>(),
            "the batch's carrier is the spec-step type"
        );
        for row in 0..3 {
            for pos in 0..3 {
                assert_eq!(
                    per_row.draft_scores[row][pos],
                    f32::from(u16::try_from(10 * row + pos).expect("score fits")),
                    "row {row} position {pos}"
                );
            }
        }
        assert_eq!(per_row.score_coeffs.as_slice(), &[0.25, 0.5, 0.75, 1.0]);
    }

    #[test]
    fn spec_step_inputs_drops_the_carrier_on_a_context_step() {
        let batch = per_row_batch(2, 3);
        let inputs = super::spec_step_inputs(&batch, 0, 3).unwrap();
        assert!(inputs.per_row.is_none());
    }

    #[test]
    fn spec_step_inputs_keeps_none_without_a_carrier() {
        let mut batch = ReadyBatch::default();
        batch.sequences.push(SequenceInfo {
            id: RequestId(1),
            ..SequenceInfo::default()
        });
        batch
            .set_spec_draft_tokens(smallvec![smallvec![1, 2, 3]], 3)
            .expect("drafts");
        let inputs = super::spec_step_inputs(&batch, 2, 3).unwrap();
        assert!(inputs.per_row.is_none());
    }

    #[test]
    fn a_narrow_step_binds_w_and_proposes_k() {
        let batch = batch_with_drafts(&[smallvec![10, 11, 12]]);
        let inputs = spec_step_inputs(&batch, 3, 5).expect("a verify step carries drafts");
        assert_eq!(inputs.k, 3, "the step verifies w");
        assert_eq!(inputs.next_k, 5, "the step proposes K");
        assert_eq!(inputs.draft_tokens[0].len(), 3, "the carrier is w wide");
        assert!(inputs.validate().is_ok(), "the carrier matches the step");
        let k_wide = spec_step_inputs(&batch, 5, 5).expect("a verify step carries drafts");
        assert!(
            k_wide.validate().is_err(),
            "a K-wide request off a w-wide carrier is refused"
        );
    }

    /// A two-row batch with one padding row: the readback stages the scores
    /// and lengths of all three launched rows into page-locked pads, then
    /// decodes both at retire.
    #[test]
    fn a_confidence_readback_stages_and_decodes_rows_and_lengths() {
        use engine_core::{
            Dtype, TensorMapHandle, config::ConfidenceOutputs, test_util::FakeTensorMeta,
        };

        use super::{ConfidenceOutput, ConfidenceReadback, ConfidenceStep};

        let mut rt = FakeBridge::new().with_host_pad_copies();
        let scores: Vec<f32> = (0..9)
            .map(|i| f32::from(u16::try_from(i).expect("fits")))
            .collect();
        let score_bytes: Vec<u8> = scores.iter().flat_map(|v| v.to_ne_bytes()).collect();
        let lengths_bytes: Vec<u8> = [2_u32, 0, 0].iter().flat_map(|v| v.to_ne_bytes()).collect();
        for (output, id, dtype, elems, bytes) in [
            (ConfidenceOutput::Scores, 90, Dtype::Float32, 9, score_bytes),
            (
                ConfidenceOutput::VerifyLengths,
                91,
                Dtype::Int32,
                3,
                lengths_bytes,
            ),
        ] {
            rt.set_map_lookup(output.name(), id);
            rt.set_tensor_meta(
                id,
                FakeTensorMeta {
                    dtype,
                    num_elements: elems,
                    data: bytes,
                },
            );
        }
        let mut readback = ConfidenceReadback::new();
        let mut map = TensorMapHandle::default();
        let staged = readback
            .stage(
                &mut rt,
                &mut map,
                ConfidenceOutputs {
                    verify_lengths: true,
                    ..ConfidenceOutputs::default()
                },
                ConfidenceStep {
                    parity: 0,
                    rows: 3,
                    k: 1,
                    width: 3,
                },
            )
            .expect("the confidence outputs stage");
        let rows = readback
            .staged_rows(staged.scores.expect("the scores staged"), 3, 3)
            .expect("the scores decode");
        assert_eq!(rows[0].as_slice(), &[0.0, 1.0, 2.0]);
        assert_eq!(rows[1].as_slice(), &[3.0, 4.0, 5.0]);
        assert_eq!(rows[2].as_slice(), &[6.0, 7.0, 8.0]);
        let lengths = readback
            .staged_lengths(staged.lengths.expect("the lengths staged"), 3)
            .expect("the lengths decode");
        assert_eq!(lengths.as_slice(), &[2, 0, 0]);
    }

    /// A bridge that refuses the pad logs one warning for the first
    /// blocking fallback, naming the output, the refusal and the size —
    /// never one per step.
    #[test]
    fn a_refused_pad_logs_one_fallback_warning_across_two_fallbacks() {
        use engine_core::{
            Dtype, TensorMapHandle, config::ConfidenceOutputs, test_util::FakeTensorMeta,
        };

        use super::{ConfidenceOutput, ConfidenceReadback, ConfidenceStep};

        let mut rt = FakeBridge::new().with_host_pad_copies();
        rt.refuse_host_pads(usize::MAX);
        let score_bytes: Vec<u8> = [1.0_f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]
            .iter()
            .flat_map(|v| v.to_ne_bytes())
            .collect();
        let lengths_bytes: Vec<u8> = [1_u32, 0, 0].iter().flat_map(|v| v.to_ne_bytes()).collect();
        for (output, id, dtype, elems, bytes) in [
            (ConfidenceOutput::Scores, 90, Dtype::Float32, 9, score_bytes),
            (
                ConfidenceOutput::VerifyLengths,
                91,
                Dtype::Int32,
                3,
                lengths_bytes,
            ),
        ] {
            rt.set_map_lookup(output.name(), id);
            rt.set_tensor_meta(
                id,
                FakeTensorMeta {
                    dtype,
                    num_elements: elems,
                    data: bytes,
                },
            );
        }
        let mut readback = ConfidenceReadback::new();
        let mut map = TensorMapHandle::default();
        let step = ConfidenceStep {
            parity: 0,
            rows: 3,
            k: 1,
            width: 3,
        };
        let logs = engine_core::test_logs::captured_logs(tracing::Level::WARN, || {
            for _ in 0..2 {
                readback
                    .stage(
                        &mut rt,
                        &mut map,
                        ConfidenceOutputs {
                            verify_lengths: true,
                            ..ConfidenceOutputs::default()
                        },
                        step,
                    )
                    .expect("the blocking fallback stages");
            }
        });
        let lines: Vec<&str> = logs
            .lines()
            .filter(|line| line.contains("falls back to a blocking host copy"))
            .collect();
        assert_eq!(
            lines.len(),
            1,
            "one warning across two steps' fallbacks: {logs:?}"
        );
        assert!(
            lines[0].contains("output3") && lines[0].contains("36 B"),
            "names the output and its byte size: {lines:?}"
        );
    }
}

/// Returns the selected `DFlash` adapter's declaration before artifact loading.
///
/// Runtime readiness and helper geometry are checked again after initialization.
#[must_use]
pub fn dflash_overlap_support(
    backend: engine_core::model_registry::SpecBackend,
) -> engine_core::config::SpecOverlapSupport {
    use engine_core::model_registry::SpecBackend;

    let supported = match backend {
        SpecBackend::Block => crate::BlockSpecStepExecutor::supports_overlap(),
        SpecBackend::MiniMaxM3Dspark => crate::MiniMaxM3DsparkSpecStepExecutor::supports_overlap(),
        SpecBackend::Standard => false,
    };
    if supported {
        engine_core::config::SpecOverlapSupport::DeviceFeed
    } else {
        engine_core::config::SpecOverlapSupport::Unsupported
    }
}

#[cfg(test)]
mod overlap_declaration_tests {
    use engine_core::model_registry::SpecBackend;

    use super::*;

    #[test]
    fn dflash_preflight_preserves_unsupported_adapter_refusals() {
        for backend in [SpecBackend::MiniMaxM3Dspark, SpecBackend::Block] {
            assert_eq!(
                dflash_overlap_support(backend),
                engine_core::config::SpecOverlapSupport::DeviceFeed,
            );
        }
        assert_eq!(
            dflash_overlap_support(SpecBackend::Standard),
            engine_core::config::SpecOverlapSupport::Unsupported,
        );
    }
}

#[cfg(test)]
mod boundary_replay_tests {
    use engine_core::{ready_batch::SequenceInfo, request::RequestId};
    use smallvec::smallvec;

    use super::*;
    use crate::unified_test_rig::test_image;

    #[test]
    fn prefill_repairs_the_cached_boundary_without_advancing_it_twice() {
        let mut batch = ReadyBatch {
            sequences: smallvec![
                SequenceInfo {
                    id: RequestId(1),
                    active_tokens: smallvec![10, 11],
                    is_prefilling: true,
                    cached_token_count: 128,
                    prefill_replay_token: Some(9),
                    ..SequenceInfo::default()
                },
                SequenceInfo {
                    id: RequestId(2),
                    active_tokens: smallvec![20, 21],
                    is_prefilling: true,
                    ..SequenceInfo::default()
                },
            ],
            data_parallel_splits: smallvec![0, 1, 2],
            tokens: smallvec![10, 11, 20, 21],
            row_offsets: smallvec![0, 2, 4],
            ..ReadyBatch::default()
        };
        batch.kv_inputs.class0_mut().cache_lengths = smallvec![128, 0];
        let replay = boundary_replay_batch(&batch);
        assert_eq!(replay.tokens.as_slice(), &[9, 10, 11, 20, 21]);
        assert_eq!(replay.row_offsets.as_slice(), &[0, 3, 5]);
        assert_eq!(
            replay.kv_inputs.class0().cache_lengths.as_slice(),
            &[127, 0]
        );
        assert_eq!(
            replay.sequences[0].cached_token_count + replay.sequences[0].active_tokens.len(),
            130
        );
        assert_eq!(
            batch.sequences[0].cached_token_count + batch.sequences[0].active_tokens.len(),
            130
        );
        assert_eq!(batch.tokens.as_slice(), &[10, 11, 20, 21]);
        assert_eq!(replay.data_parallel_splits, batch.data_parallel_splits);
    }

    #[test]
    fn mixed_replay_repairs_cached_prompt_rows_and_keeps_decode_rows() {
        let decode = |id, token| SequenceInfo {
            id: RequestId(id),
            active_tokens: smallvec![token],
            cached_token_count: 64,
            ..SequenceInfo::default()
        };
        let mut batch = ReadyBatch {
            sequences: smallvec![
                decode(1, 7),
                SequenceInfo {
                    id: RequestId(2),
                    active_tokens: smallvec![10, 11],
                    is_prefilling: true,
                    cached_token_count: 128,
                    prefill_replay_token: Some(9),
                    ..SequenceInfo::default()
                },
                decode(3, 8),
            ],
            data_parallel_splits: smallvec![0, 2, 3],
            tokens: smallvec![7, 10, 11, 8],
            row_offsets: smallvec![0, 1, 3, 4],
            ..ReadyBatch::default()
        };
        batch.kv_inputs.class0_mut().cache_lengths = smallvec![64, 128, 64];
        let replay = boundary_replay_batch(&batch);
        assert_eq!(replay.tokens.as_slice(), &[7, 9, 10, 11, 8]);
        assert_eq!(replay.row_offsets.as_slice(), &[0, 1, 4, 5]);
        assert_eq!(
            replay.kv_inputs.class0().cache_lengths.as_slice(),
            &[64, 127, 64]
        );
        for row in [0, 2] {
            let (kept, decode) = (&replay.sequences[row], &batch.sequences[row]);
            assert_eq!(kept.active_tokens, decode.active_tokens);
            assert_eq!(kept.cached_token_count, decode.cached_token_count);
        }
        assert_eq!(replay.sequences[1].cached_token_count, 127);
    }

    #[test]
    fn prefill_replay_scatters_images_to_the_replayed_positions() {
        use engine_core::{MM_OOB_INDEX, ready_batch::VisionBatchInputs};
        // Row 0 caches 4 tokens and its image straddles the boundary at
        // position 3; row 1 is uncached with an image at positions 1..3.
        let mut batch = ReadyBatch {
            sequences: smallvec![
                SequenceInfo {
                    id: RequestId(1),
                    active_tokens: smallvec![14, 15, 16, 17],
                    is_prefilling: true,
                    cached_token_count: 4,
                    prefill_replay_token: Some(13),
                    replays_boundary: true,
                    images: smallvec![test_image(3..6)],
                    ..SequenceInfo::default()
                },
                SequenceInfo {
                    id: RequestId(2),
                    active_tokens: smallvec![20, 21, 22],
                    is_prefilling: true,
                    images: smallvec![test_image(1..3)],
                    ..SequenceInfo::default()
                },
            ],
            data_parallel_splits: smallvec![0, 1, 2],
            tokens: smallvec![14, 15, 16, 17, 20, 21, 22],
            row_offsets: smallvec![0, 4, 7],
            vision: Some(VisionBatchInputs {
                rows: 5,
                hidden: 6144,
                image_token_indices: smallvec![MM_OOB_INDEX, 0, 1, 5, 6],
                ..VisionBatchInputs::default()
            }),
            ..ReadyBatch::default()
        };
        batch.kv_inputs.class0_mut().cache_lengths = smallvec![4, 0];
        let replay = boundary_replay_batch(&batch);
        assert_eq!(replay.tokens.as_slice(), &[13, 14, 15, 16, 17, 20, 21, 22]);
        // The boundary row now lands on the replayed token, and row 1 shifts by one.
        assert_eq!(
            replay
                .vision
                .as_ref()
                .unwrap()
                .image_token_indices
                .as_slice(),
            &[0, 1, 2, 6, 7]
        );
        assert_eq!(
            batch
                .vision
                .as_ref()
                .unwrap()
                .image_token_indices
                .as_slice(),
            &[MM_OOB_INDEX, 0, 1, 5, 6]
        );
    }
}
