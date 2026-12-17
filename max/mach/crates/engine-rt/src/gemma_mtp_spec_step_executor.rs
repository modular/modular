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
//! Gemma MTP MAX-backed speculative step adapter.
//!
//! This adapter owns the compiled fused Gemma MTP graph handles and runs each
//! step through `RuntimeSpecStepExecutor::execute_step`, which needs the
//! `RuntimeBridge` and KV-cache access the `Executor` holds.
//!
//! This direct fused-MEF wiring is the `PoC` boundary. A production MAX API should
//! own the model-specific slot ABI, draft-cache details, and output parsing
//! behind a stable `spec_step` call.

// The spec-step adapter has long graph-build routines; these lengths and the
// PoC-boundary style are intentional for this layer. The batch/token/draft
// count -> i64 casts for the MAX C ABI are annotated per function so a stray
// cast elsewhere in the module still lints.
#![allow(
    clippy::too_many_lines,
    clippy::similar_names,
    clippy::used_underscore_binding,
    clippy::assigning_clones,
    clippy::field_reassign_with_default
)]

use std::{
    any::Any,
    borrow::Cow,
    ffi::CString,
    ops::Range,
    time::{Duration, Instant},
};

use engine_core::{
    AsyncExecToken, CompiledModelHandle, DeviceEventToken, Dtype, GrammarMaskGate, HostPadToken,
    ModelHandle, ReadyBatch, RuntimeBridge, TensorHandle, TensorMapHandle,
    mixed_step_split::{MIXED_STEP_SPLIT_SHAPE, MixedStepSplitInputs},
    phase,
    phase::Phase,
};
use engine_safetensors::WeightLoader;
use engine_spec_step::{SpecSamplingParams, SpecStepError, SpecStepInputs, SpecStepOutputs};
use engine_telemetry::spec_trace::{self, SpecPhase};
use max_sys_internal::m_ext_model_named_spec_input_info;
use smallvec::SmallVec;
use tracing::{debug, info, warn};

use crate::{
    WarmupCapture,
    graph_input_stager::{DeviceBacking, GraphInputStager, Input, Sent, as_bytes, stage_fresh},
    kv_leaves::{KvSrc, UnifiedKv},
    pinned_host::BITMASK_FLAG_VALUE,
    sampler::SampleableMask,
    spec_capture::{LegacyPolicy, SpecCaptureManager},
    spec_runtime::{
        PromptRows, RuntimeSpecStepExecutor, SpecOverlapHelpers, SpecShape, SpecUnitKey,
    },
    step_chain::{copy_i64_like, decode_i64_like, dtype_width},
};

// FALLBACK signal-buffer size used only when MEF introspection is unavailable.
// The actual size the fused Gemma MTP MEF expects at input slot `SignalBuffer`
// is read from the MEF's declared input specs in `set_handles` (via the
// `max-sys-internal` model-input-introspection shim) and stored in
// `GemmaMtpSpecStepExecutor::signal_buffer_bytes`. This constant matches
// `Signals.NUM_BYTES` (`max.nn.legacy.comm.allreduce`): 1 MiB for the `Signal` struct +
// 256 MiB comm scratch — the same fallback `PersistentInputMap::SIGNAL_BYTES`
// uses on the non-spec path.
pub(crate) const SPEC_SIGNAL_BYTES: i64 = (1 + 256) * 1024 * 1024;
/// Page-table LUT tail padding; kept only for the parity test that pins the
/// rule (spec metadata uses the KV cache's fixed `effective_lut_width`).
#[cfg(test)]
const LUT_TAIL_PAD: usize = 16;
/// Exported graph name of the submodel the adapter drives, within the fused
/// spec MEF (named by `architectures/gemma4/spec_adapters.py`). Gemma-4 is
/// multimodal, so the compiled artifact bundles a `gemma4_vision` submodel
/// beside this one — the two `m_ext_*_named_*` shim calls below select
/// this submodel by name rather than assuming it is submodel 0.
pub(crate) const GEMMA_MTP_SPEC_MODEL_NAME: &str = "gemma4_with_mtp_graph";
const GEMMA_MTP_KV_GROUPS: usize = 2;
/// The tag this adapter mints its runtime graph keys under, apart from every
/// other adapter's and plain decode's.
const GEMMA_MTP_CAPTURE_KEY_TAG: u64 = 0x6d74_7067_0000_0000;
// 8 inputs per KV group: kv_blocks, cache_lengths, lookup_table,
// max_prompt_length, max_cache_length, page_stride,
// attention_dispatch_metadata, draft_attention_dispatch_metadata. MAX
// #89632 split the old packed `max_lengths [num_steps, 2]` into the two
// `[1]` u32 scalars (max_prompt_length / max_cache_length), widening the
// group 6 -> 7; MAX #99209 added `page_stride` FIFTH (not second, despite
// the PR title/description implying it landed right after `kv_blocks`),
// widening it again 7 -> 8. Confirmed against gen_mef's own
// `*.input-spec.json` sidecar for the compiled MEF.
const GEMMA_MTP_KV_SLOTS_PER_GROUP: usize = 8;
/// A graph exported with the mixed-step split declares one more input, the
/// per-shard `mixed_step_split` record, after the dispatch metadata.
const GEMMA_MTP_KV_SLOTS_PER_GROUP_WITH_SPLIT: usize = GEMMA_MTP_KV_SLOTS_PER_GROUP + 1;
/// The fused spec graph's three output slots, in the order
/// [`parse_spec_outputs`] reads them.
pub(crate) const OUTPUT_NUM_ACCEPTED: &str = "output0";
pub(crate) const OUTPUT_NEXT_TOKENS: &str = "output1";
pub(crate) const OUTPUT_NEXT_DRAFT_TOKENS: &str = "output2";
/// Raw pre-sampling (post-softcap f32) target logits, dumped when
/// `MACH_TARGET_LOGITS_FILE` is set. TODO(DISTINF-119): the `gen_mef` half is
/// on another branch, so no in-tree MEF carries this output and it always
/// reads as missing.
const OUTPUT_TARGET_LOGITS: &str = "output3";
static DECODE_LOGITS_DUMP: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static PREFILL_LOGITS_DUMP: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Append output3's logits to `MACH_TARGET_LOGITS_FILE`. Record: u64 tag,
/// u8 phase (0=prefill, 1=decode), i64 nrows, i64 vocab, then every
/// `[nrows, vocab]` f32 row.
/// The decode `tag` equals the provenance global step (both count decode steps
/// in execution order from 0).
fn dump_target_logits(rt: &mut dyn RuntimeBridge, output_map: &mut TensorMapHandle, phase: u8) {
    if std::env::var_os("MACH_TARGET_LOGITS_FILE").is_none() {
        return;
    }
    let tensor = rt.get_tensor_from_map(output_map, OUTPUT_TARGET_LOGITS);
    if tensor.is_null() {
        eprintln!("TARGET_LOGITS: output3 missing; no in-tree MEF carries it");
        return;
    }
    write_logits_record(rt, &tensor, phase, "MACH_TARGET_LOGITS_FILE");
}

/// Copy a `[rows, vocab]` f32 logits tensor to host and append a record to the
/// file named by `env_key`: u64 tag, u8 phase, i64 nrows, i64 vocab, then
/// every `[nrows, vocab]` f32 row. Reused by the fused (output3) tap and the
/// non-fused eager sampler tap.
pub(crate) fn write_logits_record(
    rt: &mut dyn RuntimeBridge,
    tensor: &TensorHandle,
    phase: u8,
    env_key: &str,
) {
    use std::io::Write as _;
    let Some(path) = std::env::var_os(env_key) else {
        return;
    };
    let host = rt.copy_tensor_to_host(tensor);
    if host.is_null() {
        return;
    }
    if rt.tensor_dtype(&host) != Dtype::Float32 {
        eprintln!("TARGET_LOGITS: the output is not float32");
        return;
    }
    let Some(shape) = rt.tensor_shape(&host) else {
        eprintln!("TARGET_LOGITS: concrete output dimensions are unavailable");
        return;
    };
    let n = rt.tensor_num_elements(&host);
    let raw = unsafe { rt.tensor_data(&host) };
    if raw.is_null() {
        return;
    }
    // SAFETY: the CPU tensor owns n float32 elements until the record is written.
    #[allow(clippy::cast_ptr_alignment)]
    let all = unsafe { std::slice::from_raw_parts(raw.cast::<f32>(), n) };
    let tag = if phase == 1 {
        DECODE_LOGITS_DUMP.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
    } else {
        PREFILL_LOGITS_DUMP.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
    };
    let buf = match logits_record_bytes(tag, phase, &shape, all) {
        Ok(bytes) => bytes,
        Err(reason) => {
            eprintln!("TARGET_LOGITS: {reason}");
            return;
        }
    };
    if let Ok(mut f) = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&path)
    {
        let _ = f.write_all(&buf);
    }
}

fn logits_record_bytes(
    tag: u64,
    phase: u8,
    shape: &[i64],
    values: &[f32],
) -> Result<Vec<u8>, &'static str> {
    let [rows, vocab] = shape else {
        return Err("expected a rank-two [rows, vocab] logits tensor");
    };
    if *rows <= 0 || *vocab <= 0 {
        return Err("logits dimensions must be positive");
    }
    let count = usize::try_from(*rows)
        .ok()
        .and_then(|rows| {
            usize::try_from(*vocab)
                .ok()
                .and_then(|vocab| rows.checked_mul(vocab))
        })
        .ok_or("logits dimensions overflow the element count")?;
    if count != values.len() {
        return Err("logits dimensions disagree with the tensor element count");
    }
    let bytes = count
        .checked_mul(4)
        .and_then(|bytes| bytes.checked_add(25))
        .ok_or("logits record byte count overflows")?;
    let mut buf = Vec::with_capacity(bytes);
    buf.extend_from_slice(&tag.to_le_bytes());
    buf.push(phase);
    buf.extend_from_slice(&rows.to_le_bytes());
    buf.extend_from_slice(&vocab.to_le_bytes());
    for value in values {
        buf.extend_from_slice(&value.to_le_bytes());
    }
    Ok(buf)
}

#[cfg(test)]
mod logits_record_tests {
    use super::logits_record_bytes;

    #[test]
    fn serializes_exact_rows_for_different_vocabularies() {
        for vocab in [200_064_usize, 262_144] {
            let mut values = vec![0.0_f32; 4 * vocab];
            for row in 0..4 {
                values[row * vocab] = f32::from(u8::try_from(row).unwrap());
            }
            let bytes =
                logits_record_bytes(17, 1, &[4, i64::try_from(vocab).unwrap()], &values).unwrap();
            assert_eq!(bytes.len(), 25 + values.len() * 4);
            assert_eq!(&bytes[..8], &17_u64.to_le_bytes());
            assert_eq!(&bytes[9..17], &4_i64.to_le_bytes());
            assert_eq!(&bytes[17..25], &i64::try_from(vocab).unwrap().to_le_bytes());
            for row in 0..4 {
                let offset = 25 + row * vocab * 4;
                assert_eq!(
                    &bytes[offset..offset + 4],
                    &values[row * vocab].to_le_bytes()
                );
            }
        }
    }

    #[test]
    fn refuses_mismatched_counts_and_proposal_distribution_shapes() {
        assert!(logits_record_bytes(0, 0, &[4, 200_064], &[0.0; 10]).is_err());
        assert!(logits_record_bytes(0, 0, &[2, 3, 4], &[0.0; 24]).is_err());
        assert!(logits_record_bytes(0, 0, &[0, 4], &[]).is_err());
        assert!(logits_record_bytes(0, 0, &[2, -1], &[]).is_err());
    }
}

/// Device-major slot layout of the fused Gemma-MTP spec input map for
/// `n_devices` tensor-parallel shards. Sole source of truth for the fused-MEF
/// input ABI (until MAX owns a typed `spec_step` API); an arity/size mismatch
/// against the compiled MEF is caught in [`check_spec_graph_inputs`].
///
/// Field order (matching the fused MTP graph's declared inputs):
/// `tokens`, vision embeddings, image-token indices, device/host row offsets,
/// `return_n_logits`, `data_parallel_splits`, comm signal buffer, the KV groups,
/// `batch_context_lengths`, draft tokens, the sampling scalars, and the grammar
/// bitmask triple. Four fields are replicated per device — vision embeddings,
/// image-token indices, the signal buffer, and `batch_context_lengths` — and
/// each KV group is sharded across devices; everything else is a single dev0/CPU
/// copy (acceptance runs on the already-all-reduced logits, so the
/// draft/sampling/bitmask inputs are device-0-only). A per-device field takes
/// `n_devices` device-major slots (`base + d`); each KV group takes `n_devices *
/// GEMMA_MTP_KV_SLOTS_PER_GROUP` slots group-major/device-minor
/// (`kv_group_start[g] + d * GEMMA_MTP_KV_SLOTS_PER_GROUP`). `n_devices == 1` is
/// the 36-slot single-device layout; `n_devices == 2` the 56-slot layout the
/// exported TP2 MEF declares. The grammar bitmask slots carry the packed
/// `int32[batch, k+1, packed_vocab]` mask + its `[CompletionFlag ptr, value]`
/// wait payload + the device scratch the graph unpacks into.
#[derive(Clone, Debug)]
struct SpecSlotLayout {
    n_devices: usize,
    /// Slots one KV shard takes; one wider when the graph declares the
    /// mixed-step split record, which is then the shard's last slot.
    kv_slots_per_group: usize,
    tokens: usize,
    image_embeddings: usize,
    image_token_indices: usize,
    device_input_row_offsets: usize,
    host_input_row_offsets: usize,
    return_n_logits: usize,
    data_parallel_splits: usize,
    signal_buffer: usize,
    kv_group_start: SmallVec<[usize; 2]>,
    batch_context_lengths: usize,
    draft_tokens: usize,
    seed: usize,
    temperature: usize,
    top_k: usize,
    max_k: usize,
    top_p: usize,
    min_top_p: usize,
    in_thinking_phase: usize,
    pinned_bitmask: usize,
    bitmask_wait_payload: usize,
    device_bitmask_scratch: usize,
    total_slots: usize,
}

impl SpecSlotLayout {
    fn with_mixed_step_split(
        n_devices: usize,
        kv_groups: usize,
        mixed_step_split: MixedStepSplitInputs,
    ) -> Self {
        let nd = n_devices.max(1);
        let kv_slots_per_group = if mixed_step_split.declared() {
            GEMMA_MTP_KV_SLOTS_PER_GROUP_WITH_SPLIT
        } else {
            GEMMA_MTP_KV_SLOTS_PER_GROUP
        };
        // Pack fields in graph-input order: `take(1)` = shared/CPU copy,
        // `take(nd)` = one device-major slot per shard, KV groups nd*7 each.
        let mut base = 0usize;
        let mut take = |width: usize| -> usize {
            let start = base;
            base += width;
            start
        };
        let tokens = take(1);
        let image_embeddings = take(nd);
        let image_token_indices = take(nd);
        let device_input_row_offsets = take(1);
        let host_input_row_offsets = take(1);
        let return_n_logits = take(1);
        let data_parallel_splits = take(1);
        let signal_buffer = take(nd);
        let mut kv_group_start: SmallVec<[usize; 2]> = SmallVec::with_capacity(kv_groups);
        for _ in 0..kv_groups {
            kv_group_start.push(take(nd * kv_slots_per_group));
        }
        let batch_context_lengths = take(nd);
        let draft_tokens = take(1);
        let seed = take(1);
        let temperature = take(1);
        let top_k = take(1);
        let max_k = take(1);
        let top_p = take(1);
        let min_top_p = take(1);
        let in_thinking_phase = take(1);
        let pinned_bitmask = take(1);
        let bitmask_wait_payload = take(1);
        let device_bitmask_scratch = take(1);
        let total_slots = take(0);
        Self {
            n_devices: nd,
            kv_slots_per_group,
            tokens,
            image_embeddings,
            image_token_indices,
            device_input_row_offsets,
            host_input_row_offsets,
            return_n_logits,
            data_parallel_splits,
            signal_buffer,
            kv_group_start,
            batch_context_lengths,
            draft_tokens,
            seed,
            temperature,
            top_k,
            max_k,
            top_p,
            min_top_p,
            in_thinking_phase,
            pinned_bitmask,
            bitmask_wait_payload,
            device_bitmask_scratch,
            total_slots,
        }
    }

    /// Slot of `group`'s `device`-th shard sub-input at `offset` within the
    /// 8-wide shard (0=`kv_blocks`, 1=`cache_lengths`, 2=`lookup_table`,
    /// 3=`max_prompt_length`, 4=`max_cache_length`, 5=`page_stride`,
    /// 6=`attention_dispatch_metadata`, 7=`draft_attention_dispatch_metadata`).
    /// Order confirmed against the compiled MEF's `gen_mef`-emitted
    /// `*.input-spec.json` sidecar (`page_stride` is fifth per group, not
    /// second).
    fn kv_slot(&self, group: usize, device: usize, offset: usize) -> usize {
        self.kv_group_start[group] + device * self.kv_slots_per_group + offset
    }

    fn has_mixed_step_split(&self) -> bool {
        self.kv_slots_per_group == GEMMA_MTP_KV_SLOTS_PER_GROUP_WITH_SPLIT
    }

    /// Slot of `group`'s `device`-th `mixed_step_split` record, the shard's
    /// last slot. Only present when the layout was built with the record.
    fn mixed_step_split_slot(&self, group: usize, device: usize) -> usize {
        self.kv_slot(group, device, GEMMA_MTP_KV_SLOTS_PER_GROUP)
    }
}

/// Name a per-device spec tensor: the bare `base` at single-device (byte-
/// identical to the pre-TP layout) and `base_d{device}` for a multi-device set.
pub(crate) fn per_device_spec_name(base: &str, device: usize, n_devices: usize) -> String {
    if n_devices == 1 {
        base.to_owned()
    } else {
        format!("{base}_d{device}")
    }
}

/// Validate assumptions that the current Rust v1 fused-MEF adapter cannot infer
/// from the MEF without a loaded model handle. The actual K value is still a
/// caller/MEF contract; the input-arity and signal-buffer-size assumptions are
/// validated separately once the MEF is compiled (see [`validate_graph_inputs`]).
pub(crate) fn validate_gemma_mtp_adapter_config(
    model_kv_groups: usize,
    spec_k: usize,
) -> Result<(), String> {
    if spec_k == 0 {
        return Err("Gemma MTP spec adapter requires --num-speculative-tokens > 0".to_owned());
    }
    if model_kv_groups != GEMMA_MTP_KV_GROUPS {
        return Err(format!(
            "Gemma MTP spec adapter expects {GEMMA_MTP_KV_GROUPS} KV groups, got {model_kv_groups}"
        ));
    }
    Ok(())
}

/// Pure ABI/arity gate for [`validate_graph_inputs`], split out so the logic is
/// unit-testable without a compiled model. `num_inputs` and `signal_size_bytes`
/// come from MLRT input introspection (only ever read on a successful query).
///
/// The MEF is the source of truth for the signal-buffer size — the executor
/// sizes its buffer from it (see `set_handles`), so any non-zero size is
/// accepted; only a 0 (which cannot be a real signal input) is rejected. The
/// arity check still guards against graph-ABI drift.
pub(crate) fn check_spec_graph_inputs(
    num_inputs: usize,
    signal_size_bytes: u64,
    expected_slots: usize,
    signal_slot: usize,
) -> Result<(), String> {
    if num_inputs != expected_slots {
        return Err(format!(
            "fused spec MEF declares {num_inputs} inputs; adapter wires \
             {expected_slots} (graph ABI drift)"
        ));
    }
    if signal_size_bytes == 0 {
        return Err(format!(
            "fused spec MEF signal-buffer input (slot {signal_slot}) reports 0 bytes; \
             a real signal input is never empty"
        ));
    }
    Ok(())
}

/// Validate the compiled fused-spec MEF's declared inputs against the adapter's
/// device-major slot layout for `n_devices` shards (36 at N=1, 56 at N=2) and
/// its signal-buffer size, as the bridge's MLRT input introspection reports
/// them.
///
/// Returns `Err` both on a detected mismatch AND on introspection failure: a
/// real spec MEF always declares its signal input, so an un-introspectable or
/// drifted MEF is never silently accepted.
///
/// `getInputSpecs` returns specs in internal tensor order, which is the same
/// positional order the adapter wires `input0..input33` in (and the order the
/// MEF already consumes them — the adapter works end-to-end), so input slot `i`
/// maps to spec `i` and the signal-buffer slot index is meaningful.
///
/// Reads the [`GEMMA_MTP_SPEC_MODEL_NAME`] submodel specifically (NOT
/// submodel 0 — the fused MEF's vision-encoder submodel is exported ahead of
/// it). A later pipeline stage's graph (`stage_boundary`) declares one more
/// input, the previous stage's hidden states, after the spec inputs.
pub(crate) fn validate_graph_inputs(
    rt: &dyn RuntimeBridge,
    compiled: &CompiledModelHandle,
    n_devices: usize,
    stage_boundary: bool,
    kv_mixed_step_split: MixedStepSplitInputs,
) -> Result<(), String> {
    let layout =
        SpecSlotLayout::with_mixed_step_split(n_devices, GEMMA_MTP_KV_GROUPS, kv_mixed_step_split);
    let Some((num_inputs, signal_size_bytes)) =
        rt.named_submodel_input_info(compiled, GEMMA_MTP_SPEC_MODEL_NAME, layout.signal_buffer)
    else {
        return Err(format!(
            "could not introspect fused spec MEF input specs for submodel \
             {GEMMA_MTP_SPEC_MODEL_NAME:?} (not found, no input at signal slot {}, \
             or MLRT getInputSpecs failed)",
            layout.signal_buffer
        ));
    };
    check_spec_graph_inputs(
        num_inputs,
        signal_size_bytes,
        layout.total_slots + usize::from(stage_boundary),
        layout.signal_buffer,
    )
}

/// A device input of a fused spec graph, staged through a
/// [`GraphInputStager`]: device 0 only, or one copy per device for a KV
/// group's metadata.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum SpecInput {
    Tokens,
    RowOffsets,
    DraftTokens,
    Seed,
    Temperature,
    TopK,
    TopP,
    InThinkingPhase,
    CacheLengths(usize),
    LookupTable(usize),
}

/// Per-role CPU buffer indices recorded at build time so
/// [`SpecInputMap::update_in_place`] can address the SAME borrowed buffers on
/// a replay hit. Only per-step-varying roles are recorded; static slots are
/// set once at capture. The device inputs are the map's stager's.
struct SpecBufferSlots {
    /// `_u32_buffers` index of the CPU-borrowed host `row_offsets` scalar.
    host_row_offsets_cpu: usize,
    /// CPU-borrowed rank-0 sampling extrema.
    max_k_cpu: usize,
    min_top_p_cpu: usize,
    /// `_u32_buffers` index of the pinned packed grammar bitmask
    /// (`[batch, num_positions, packed_vocab]` int32).
    pinned_bitmask_cpu: usize,
    /// Per-KV-group dynamic slots, one entry per group (2 for Gemma MTP).
    kv_groups: SmallVec<[SpecKvGroupSlots; 2]>,
}

/// Per-KV-group CPU buffer indices recorded by [`wire_kv_group`]. The CPU
/// scalars are wired once per device to a single shared buffer.
#[allow(clippy::struct_field_names)]
struct SpecKvGroupSlots {
    /// `_u32_buffers` index of this group's CPU-borrowed `[max_prompt_length,
    /// max_cache_length]` scalar pair (the `max_lengths` buffer; elements 0/1).
    max_lengths_cpu: usize,
    /// `_i64_buffers` index of this group's CPU-borrowed target dispatch metadata (`[4]`).
    target_dispatch_cpu: usize,
    /// `_i64_buffers` index of this group's CPU-borrowed draft dispatch metadata (`[4]`).
    draft_dispatch_cpu: usize,
}

struct SpecInputMap {
    map: TensorMapHandle,
    /// The per-step device inputs: tokens, row offsets, drafts, the per-row
    /// sampling rows and each KV group's per-device metadata. `Stable` for a
    /// captured map (every replay restages into the same buffers), `Fresh`
    /// for an eager step's map. Small inputs share one arena per destination
    /// list, so a step copies device 0's inputs once and each device's KV
    /// metadata once.
    stager: GraphInputStager<SpecInput>,
    n_devices: usize,
    /// Device tensors no host copy fills: the image placeholders and the
    /// device bitmask scratch.
    _gpu_tensors: Vec<TensorHandle>,
    i64_buffers: Vec<Vec<i64>>,
    u32_buffers: Vec<Vec<u32>>,
    _i32_buffers: Vec<Vec<i32>>,
    f32_buffers: Vec<Vec<f32>>,
    /// Indices of the per-step-varying buffers, used by [`update_in_place`].
    ///
    /// [`update_in_place`]: SpecInputMap::update_in_place
    slots: SpecBufferSlots,
    /// Pinned bitmask holds live grammar masks; the next step must reset it to
    /// all-allowed or an unconstrained batch inherits stale constraints.
    bitmask_dirty: bool,
}

impl SpecInputMap {
    /// The buffers `spec_realize_inplace` writes through, in its declared input
    /// order: tokens, draft tokens, then `cache_lengths` group-major and
    /// device-minor.
    ///
    /// Tokens and drafts are device-0 only (acceptance runs on the already
    /// all-reduced logits), while `cache_lengths` is replicated per shard, so
    /// this is where the feed stops being dev0-only and becomes device-major.
    /// Takes the staging's [`Sent`]: the feed overwrites staged inputs in
    /// place, so it must follow their copies.
    fn feed_destinations(&self, n_devices: usize, _sent: &Sent) -> Vec<&TensorHandle> {
        let view = |id, device| {
            self.stager
                .staged_view(id, device)
                .expect("staged and wired")
        };
        let mut dests = Vec::with_capacity(2 + self.slots.kv_groups.len() * n_devices);
        dests.push(view(SpecInput::Tokens, 0));
        dests.push(view(SpecInput::DraftTokens, 0));
        for group in 0..self.slots.kv_groups.len() {
            for device in 0..n_devices {
                dests.push(view(SpecInput::CacheLengths(group), device));
            }
        }
        dests
    }

    /// Refresh the captured map's per-step inputs in place — the captured
    /// graph references these exact buffers, so nothing may be reallocated,
    /// rewired, or change shape.
    fn update_in_place(
        &mut self,
        inputs: &RuntimeSpecInputs<'_>,
        batch: &ReadyBatch,
        rt: &mut dyn RuntimeBridge,
        kv_cache: KvSrc<'_>,
        sampleable: &SampleableMask,
    ) -> Sent {
        let n_devices = self.n_devices;
        let metas: Vec<SpecKVMetadata> = (0..self.slots.kv_groups.len())
            .map(|group| make_spec_kv_metadata(batch, inputs, kv_cache, group))
            .collect();
        let shape = staged_shape(batch, kv_cache);
        let sent = self
            .stager
            .send(rt, &spec_staged_inputs(inputs, batch, &metas, n_devices));

        let s = &self.slots;
        // host row_offsets (CPU borrowed): overwrite in place (same length).
        {
            let buf = &mut self.u32_buffers[s.host_row_offsets_cpu];
            debug_assert_eq!(
                buf.len(),
                batch.row_offsets.len(),
                "spec replay: host row_offsets length changed under a captured key",
            );
            buf.clear();
            buf.extend(batch.row_offsets.iter().copied());
        }
        // Scalar sampling extrema. Capture fixes the per-row tensors' shapes,
        // not their values, so they are restaged above every replay.
        self.i64_buffers[s.max_k_cpu][0] = inputs.sampling.max_k;
        self.f32_buffers[s.min_top_p_cpu][0] = inputs.sampling.min_top_p;

        // Per-KV-group CPU-borrowed inputs: max_lengths + target/draft
        // dispatch metadata.
        for (group, (gs, kv_metadata)) in s.kv_groups.iter().zip(&metas).enumerate() {
            // max_lengths (CPU borrowed): [0]=max_prompt_length, [1]=max_cache_length.
            {
                let buf = &mut self.u32_buffers[gs.max_lengths_cpu];
                debug_assert_eq!(
                    buf.len(),
                    kv_metadata.max_lengths.len(),
                    "spec replay: max_lengths length changed under a captured key",
                );
                buf.copy_from_slice(&kv_metadata.max_lengths);
            }

            // target + draft dispatch metadata (CPU borrowed, `[4]` each).
            let (target, draft) =
                spec_group_dispatch(kv_cache, batch, inputs, &shape, kv_metadata, group);
            {
                let buf = &mut self.i64_buffers[gs.target_dispatch_cpu];
                debug_assert_eq!(buf.len(), target.len(), "spec replay: target metadata len");
                buf.copy_from_slice(&target);
            }
            {
                let buf = &mut self.i64_buffers[gs.draft_dispatch_cpu];
                debug_assert_eq!(buf.len(), draft.len(), "spec replay: draft metadata len");
                buf.copy_from_slice(&draft);
            }
        }

        // Pinned grammar bitmask (CPU borrowed).
        {
            let num_positions = inputs.draft_width + 1;
            let buf = &mut self.u32_buffers[s.pinned_bitmask_cpu];
            debug_assert_eq!(
                buf.len(),
                inputs.batch_size * num_positions * sampleable.packed_len(),
                "spec replay: bitmask element count changed under a captured key",
            );
            self.bitmask_dirty = refresh_pinned_bitmask(
                buf,
                batch.spec_bitmasks.as_deref(),
                inputs.batch_size,
                num_positions,
                sampleable,
                self.bitmask_dirty,
            );
        }
        sent
    }
}

/// Every device input of one spec forward, with its bytes: device-0 inputs,
/// then each KV group's metadata for every device. `metas` is each group's
/// [`make_spec_kv_metadata`].
pub(crate) fn spec_staged_inputs<'a, 'b: 'a>(
    inputs: &RuntimeSpecInputs<'a>,
    batch: &'a ReadyBatch,
    metas: impl IntoIterator<Item = &'a SpecKVMetadata<'b>>,
    n_devices: usize,
) -> Vec<Input<'a, SpecInput>> {
    let b = i64::try_from(inputs.batch_size).expect("batch_size fits in i64");
    let k = i64::try_from(inputs.draft_width).expect("spec draft width fits in i64");
    let all: Vec<usize> = (0..n_devices).collect();
    let drafts: Vec<i64> = inputs.draft_tokens.iter().flatten().copied().collect();
    let p = inputs.sampling;
    // Hard 0 selects strict acceptance; gen_mef enables no relaxed thinking
    // path, and `gate_is_suspended` marks only grammar-constrained rows.
    let thinking = vec![0_u8; inputs.batch_size];
    let mut staged = vec![
        Input::new(SpecInput::Tokens, &[0], &batch.tokens),
        Input::new(SpecInput::RowOffsets, &[0], &batch.row_offsets),
        Input::copied(SpecInput::DraftTokens, &[0], &drafts).shaped(&[b, k]),
        Input::new(SpecInput::Seed, &[0], &p.per_row_seed),
        Input::new(SpecInput::Temperature, &[0], &p.per_row_temperature),
        Input::new(SpecInput::TopK, &[0], &p.per_row_top_k),
        Input::new(SpecInput::TopP, &[0], &p.per_row_top_p),
        Input::copied(SpecInput::InThinkingPhase, &[0], &thinking).typed(Dtype::Bool),
    ];
    // Every device reads its own copy of each KV group's metadata.
    for (group, meta) in metas.into_iter().enumerate() {
        let lut_width = i64::try_from(meta.lut_width).expect("lut_width fits i64");
        staged.push(Input::new(
            SpecInput::CacheLengths(group),
            &all,
            &meta.cache_lengths,
        ));
        let lut = Input::new(SpecInput::LookupTable(group), &all, &meta.lookup_table);
        staged.push(lut.shaped(&[b, lut_width]));
    }
    staged
}

/// Reset the packed bitmask to `sampleable`'s unconstrained baseline (every
/// real token id allowed, `lm_head` padding ids denied) when needed and
/// overlay this step's masks, returning whether constraints are present (the
/// next call's `was_dirty`) so an unconstrained batch never inherits a
/// previous batch's masks. Overlaid grammar rows are intersected with the
/// baseline, so a mask bit past the sampleable range cannot resurrect a
/// padding id.
pub(crate) fn refresh_pinned_bitmask(
    buf: &mut [u32],
    row_masks: Option<&[Vec<Option<Vec<u32>>>]>,
    batch_size: usize,
    num_positions: usize,
    sampleable: &SampleableMask,
    was_dirty: bool,
) -> bool {
    let packed_vocab = sampleable.packed_len();
    if was_dirty || row_masks.is_some() {
        for pos in buf.chunks_exact_mut(packed_vocab) {
            sampleable.fill_row(pos);
        }
    }
    overlay_pinned_bitmask(buf, row_masks, batch_size, num_positions, sampleable);
    row_masks.is_some()
}

pub(crate) fn overlay_pinned_bitmask(
    buf: &mut [u32],
    row_masks: Option<&[Vec<Option<Vec<u32>>>]>,
    batch_size: usize,
    num_positions: usize,
    sampleable: &SampleableMask,
) {
    let Some(row_masks) = row_masks else {
        return;
    };
    for (row, masks) in row_masks.iter().enumerate().take(batch_size) {
        overlay_pinned_bitmask_row(buf, row, masks, num_positions, sampleable);
    }
}

pub(crate) fn overlay_pinned_bitmask_row(
    buf: &mut [u32],
    row: usize,
    positions: &[Option<Vec<u32>>],
    num_positions: usize,
    sampleable: &SampleableMask,
) {
    let packed_vocab = sampleable.packed_len();
    for (position, mask) in positions.iter().enumerate().take(num_positions) {
        let Some(allowed) = mask.as_ref() else {
            continue;
        };
        let base = (row * num_positions + position) * packed_vocab;
        let pos = &mut buf[base..base + packed_vocab];
        let n = allowed.len().min(packed_vocab);
        pos[..n].copy_from_slice(&allowed[..n]);
        pos[n..].fill(0);
        sampleable.clamp_row(pos);
    }
}

/// Per-step keepalives: the GPU tensors and helper input maps the launch chain
/// reads on the compute stream. Held until `retire_overlap` awaits the forward,
/// then dropped (the chain has consumed them).
struct SpecOverlapKeepalives {
    _spec_inputs: SpecInputMap,
    _helper_maps: Vec<TensorMapHandle>,
    _tensors: Vec<TensorHandle>,
}

/// In-flight state for one launched spec-overlap step. The `forward` token is
/// dual-consumer: the NEXT launch's helpers chain off it (non-consuming
/// `execute_chained_async_keep`), and THIS step's `retire_overlap` awaits it.
pub struct SpecOverlapInFlight {
    forward: AsyncExecToken,
    event: DeviceEventToken,
    inputs: SpecStepInputs,
    batch_size: usize,
    k: usize,
    /// True when the drafts were device-fed from the previous step's
    /// `next_draft` (the chained path). The forward then verified THOSE drafts,
    /// not `inputs.draft_tokens` (the stale host `SpecState`), so
    /// `assemble_committed_tokens` must reconstruct from the fed drafts.
    drafts_fed: bool,
    /// prev->curr row map used by the realize feed (`realized[prev_to_curr[i]] =
    /// prev_next_draft[i]`). Replays the same remap at retire so the verified
    /// drafts land in the current batch's row order (handles batch shrink /
    /// reorder, not just the identity no-shrink case).
    prev_to_curr: Vec<i64>,
    _keepalives: SpecOverlapKeepalives,
}

/// One captured-overlap step's three device output tensors, held so the NEXT
/// step's in-place feed can read them without a host round trip.
///
/// A replayed step writes into its captured entry's retained output map; an
/// eager step (a shape warmup could not capture) writes into a fresh one, kept
/// alive by `_map`. Either way these handles address the same device memory the
/// feed and the readback need.
pub(crate) struct SpecPrevOutputs {
    pub(crate) num_accepted: TensorHandle,
    pub(crate) next_tokens: TensorHandle,
    pub(crate) next_draft: TensorHandle,
    /// The score output a per-row verify feed scatters beside the drafts;
    /// `None` unless the boot ranks its verified prefix from those scores.
    pub(crate) next_draft_scores: Option<TensorHandle>,
    /// The eager arm's output map. `None` for a replayed step, whose captured
    /// entry owns the map.
    pub(crate) _map: Option<TensorMapHandle>,
}

/// Where a launched step's outputs come from at retire.
pub(crate) enum SpecCapturedReadback {
    /// Index of the page-locked landing pad this step's copies were enqueued
    /// into. Two pads exist because `launch(N+1)` enqueues its own readback
    /// before `retire(N)` reads N's.
    Pad(usize),
    /// Outputs already on the host, read blocking at launch.
    ///
    /// Reading them at retire instead would be wrong, not just slow: a replay
    /// writes into its captured entry's own output map, so two consecutive
    /// replays of one key share those device buffers. A blocking copy issued
    /// from retire is stream-ordered behind `launch(N+1)`'s replay and would
    /// return N+1's outputs as N's.
    ///
    /// The read's error is carried rather than raised, because by then the feed
    /// has already scattered N's outputs into this step's inputs and there is no
    /// launch failure left to report — `execute()` would re-stage host tokens
    /// that are stale for every continuing row.
    Host(Result<Box<SpecStepOutputs>, SpecStepError>),
}

/// One output tensor's page-locked landing pad.
///
/// Page-locked because the point of the readback is to be enqueued right behind
/// its own replay and waited on later: `cuMemcpyDtoHAsync` into pageable memory
/// is synchronous with respect to the host, which would drain the stream and
/// re-serialize the very pipeline this exists to build.
pub(crate) struct SpecReadbackSlot {
    /// `None` before the first allocation, and on a backend with no pinned-host
    /// allocator — the readback then falls back to the blocking read.
    pad: Option<HostPadToken>,
    dtype: Dtype,
    elems: usize,
}

impl SpecReadbackSlot {
    pub(crate) fn new() -> Self {
        Self {
            pad: None,
            dtype: Dtype::Int64,
            elems: 0,
        }
    }

    /// Returns whether a pad of at least `needed` bytes is available; `false`
    /// sends this step to the blocking read.
    pub(crate) fn ensure_capacity(&mut self, rt: &mut dyn RuntimeBridge, needed: usize) -> bool {
        if self.pad.as_ref().is_some_and(|p| p.len() >= needed) {
            return true;
        }
        // Round up so a growing batch reallocates a handful of times, not once
        // per step.
        let Some(pad) = rt.alloc_host_pad(needed.next_power_of_two().max(64), 0) else {
            // Keep a pad that is merely too small: this step reads blocking,
            // but a later smaller step can still use it.
            return false;
        };
        // Dropping the old token queues its release behind every stream that
        // copied into it. The driver owns those pages, so there is nothing here
        // to keep alive until that lands.
        self.pad = Some(pad);
        true
    }

    /// The pad a `copy_tensor_to_host_pad_async` lands in, once
    /// [`Self::ensure_capacity`] granted one.
    pub(crate) fn pad(&self) -> Option<&HostPadToken> {
        self.pad.as_ref()
    }

    /// Records what the pad holds, for the retire-time decode.
    pub(crate) fn record(&mut self, dtype: Dtype, elems: usize) {
        self.dtype = dtype;
        self.elems = elems;
    }

    /// What the pad holds, as [`Self::record`] recorded it.
    pub(crate) fn dtype(&self) -> Dtype {
        self.dtype
    }

    pub(crate) fn bytes(&self) -> &[u8] {
        self.pad.as_ref().map_or(&[], |p| p.bytes())
    }
}

/// The three outputs of one in-flight step, read back asynchronously.
pub(crate) struct SpecReadback {
    num_accepted: SpecReadbackSlot,
    next_tokens: SpecReadbackSlot,
    next_draft: SpecReadbackSlot,
}

impl SpecReadback {
    pub(crate) fn new() -> Self {
        Self {
            num_accepted: SpecReadbackSlot::new(),
            next_tokens: SpecReadbackSlot::new(),
            next_draft: SpecReadbackSlot::new(),
        }
    }

    pub(crate) fn decode_outputs(
        &self,
        batch_size: usize,
        k: usize,
    ) -> Result<SpecStepOutputs, SpecStepError> {
        self.parse_outputs(batch_size, k, k)
    }

    /// [`Self::decode_outputs`] for a step whose next drafts are `next_k` wide:
    /// a verify step proposes the drafts the step after it verifies, which is
    /// not always the width it verified ([`parse_spec_outputs`]).
    pub(crate) fn parse_outputs(
        &self,
        batch_size: usize,
        k: usize,
        next_k: usize,
    ) -> Result<SpecStepOutputs, SpecStepError> {
        assemble_outputs(
            decode_slot(&self.num_accepted)?,
            decode_slot(&self.next_tokens)?,
            &decode_slot(&self.next_draft)?,
            batch_size,
            k,
            next_k,
        )
    }
}

/// In-flight state for one launched captured-overlap spec step.
pub struct SpecCapturedOverlapInFlight {
    /// Recorded after the step's own readback is enqueued, so waiting on it
    /// waits for THIS step and not for whatever was submitted after it.
    event: DeviceEventToken,
    /// Where this step's device outputs live, for the next step's feed.
    outputs: SpecPrevOutputs,
    /// This step's outputs: either the landing pad they are being copied into,
    /// or the bytes themselves when the page-locked copy was unavailable.
    readback: SpecCapturedReadback,
    inputs: SpecStepInputs,
    batch_size: usize,
    k: usize,
    /// True when the drafts were device-fed, so `assemble_committed_tokens` must
    /// reconstruct from the fed drafts rather than the stale host `SpecState`.
    drafts_fed: bool,
    /// Whether a captured graph served this step, as the launch answered.
    replayed: bool,
    prev_to_curr: Vec<i64>,
    /// Per-step tensors and maps the launch chain reads on the compute stream;
    /// dropped once retire has awaited the step.
    _keepalives: SpecCapturedKeepalives,
}

/// Per-step keepalives for a captured-overlap launch: the feed's input map, the
/// uploaded `prev_to_curr` map, and (on a capture miss) the freshly built input
/// map the eager forward ran from.
struct SpecCapturedKeepalives {
    _feed_map: Option<TensorMapHandle>,
    _tensors: Vec<TensorHandle>,
    _eager_inputs: Option<SpecInputMap>,
}

/// Gemma MTP MAX-backed speculative step adapter. The runtime path returns
/// `SpecStepError::BackendUnavailable` until both a compiled spec-graph handle
/// and its initialized model handle are wired via `set_handles`.
///
/// `compiled_handle` must outlive `model_handle` (the MAX runtime requires the
/// compiled program to stay alive while the initialized model is in use —
/// the same pattern as `engine_rt::sampler::GPUSampler`).
/// Field declaration order matches Rust drop order (top-to-bottom).
/// `model_handle` is declared first so it drops BEFORE `compiled_handle`,
/// matching `engine_rt::sampler::GPUSampler` (sampler.rs:230-235).
pub struct GemmaMtpSpecStepExecutor {
    /// Initialized model handle. Drops first — must not outlive
    /// `compiled_handle` below.
    model_handle: Option<ModelHandle>,
    /// Compiled spec graph. Drops last, after `model_handle` is gone.
    compiled_handle: Option<CompiledModelHandle>,
    /// Number of tensor-parallel devices the fused spec graph is sharded across
    /// (1 = single-device). Threaded from `set_handles`; sizes the device-major
    /// input layout and the per-device signal buffers.
    n_devices: usize,
    /// Per-device comm signal buffers required by the fused spec graph, one per
    /// tensor-parallel shard (device-major). Empty until the first step
    /// allocates them via the Lamport-sentinel-initializing allocator. A
    /// zero-filled signal buffer races the first collective — see
    /// `RuntimeBridge::alloc_signal_buffer_on`.
    signal_buffers: SmallVec<[TensorHandle; 2]>,
    /// Model vocab size, threaded from `set_handles`. The grammar bitmask is
    /// packed `int32[batch, k+1, packed_vocab]` (`packed_vocab =
    /// ceil(vocab/32)`), so the executor needs the vocab dimension to size the
    /// pinned bitmask and device scratch.
    vocab_size: usize,
    /// Packed template admitting exactly the model's sampleable id range,
    /// built in `set_handles`. The fused graph picks tokens on-device (verify
    /// and next-draft both), so `lm_head` padding rows are denied through the
    /// bitmask input: this template is the unconstrained baseline every
    /// position is seeded/reset from, and live grammar rows are intersected
    /// with it.
    sampleable: SampleableMask,
    /// Model hidden size, threaded from `set_handles`: the row width of the
    /// image embeddings a context step uploads, and of the empty
    /// `bfloat16[0, hidden_size]` ones every other step wires.
    hidden_size: usize,
    /// `CompletionFlag` object pointer (as `usize` to stay `Send`/`Sync`),
    /// allocated once and signaled before each execute so the graph's in-graph
    /// `wait_host_value` gate passes. `None` until the first execute allocates it.
    completion_flag: Option<usize>,
    /// End timestamp of the previous spec step; `gap_ms` in the timing log
    /// is the host time spent OUTSIDE the spec step (scheduler advance,
    /// batch construct, dispatch) between consecutive steps.
    last_step_end: Option<Instant>,

    /// The previous overlap step's `next_draft_tokens`. Under the chained spec
    /// overlap path these are the drafts device-fed into the NEXT step, i.e. the
    /// drafts that step's forward actually verifies — so the next retire must
    /// `assemble_committed_tokens` from these, not the stale host `SpecState` in
    /// `inputs.draft_tokens`. Set on every overlap retire, consumed by the next.
    prev_overlap_next_draft: Option<SmallVec<[SmallVec<[i64; 4]>; 32]>>,

    /// Signal-buffer size (bytes) the fused spec MEF declares at slot
    /// `SignalBuffer`, read from MEF introspection in `set_handles`. Falls back
    /// to `SPEC_SIGNAL_BYTES` when introspection is unavailable.
    signal_buffer_bytes: i64,

    /// Captured fused-spec graphs, one per `(batch_size, num_partitions)`
    /// shape; replay looks up by `spec_capture_key` and a miss runs eager.
    captured_specs: SpecCaptureManager<SpecUnitKey, CapturedSpec>,

    /// Two page-locked output landing pads for the captured-overlap path,
    /// alternating per launch. Two, because the driver launches step N+1 before
    /// retiring step N, so N's bytes must survive N+1's readback being enqueued.
    readbacks: [SpecReadback; 2],
    /// Launch counter driving `readbacks` parity.
    readback_parity: usize,
    /// One-shot latch for the "readback is not page-locked" warning: without a
    /// host-register primitive the retire falls back to the blocking read, which
    /// is correct but silently un-pipelines the loop.
    readback_fallback_warned: bool,
    /// The unified KV cache, when the executor was built over it
    /// ([`RuntimeSpecStepExecutor::set_unified_kv`]).
    unified: Option<UnifiedKv>,
    /// Whether the fused graph is a later pipeline stage's, which takes the
    /// previous stage's hidden states after every spec input.
    takes_stage_boundary: bool,
    /// Whether the fused graph declares the per-shard `mixed_step_split`
    /// record after each KV shard's inputs.
    kv_mixed_step_split: MixedStepSplitInputs,
    /// Whether captures are built wide enough for a fed step
    /// ([`Self::capture_for_fed_steps`]).
    fed_captures: bool,
    /// This step's boundary activation, wired after the spec inputs.
    stage_boundary: Option<TensorHandle>,
    /// The target and drafter checkpoints the model's weight registry borrows.
    /// Declared last, so they outlive the model and its captured graphs.
    weight_loaders: Vec<WeightLoader>,
}

/// One captured fused-spec graph's own state, produced by
/// `warmup_spec_capture`. Its unit key is the shape, the
/// `absolute_max_cache_len` it was built with (replay gates on it: a reach
/// past the baked bound would attend over a short window) and its drafts per
/// row; its graph key is minted per capture under
/// [`GEMMA_MTP_CAPTURE_KEY_TAG`]. Replay updates `persistent_map` in place and
/// parses the retained `output_map` the graph writes into.
struct CapturedSpec {
    /// Persistent input map whose 36 wired buffers the captured graph holds
    /// device references into; must outlive the captured graph.
    persistent_map: SpecInputMap,
    /// Output map returned by `capture_graph_with`; non-null on success.
    output_map: TensorMapHandle,
}

impl GemmaMtpSpecStepExecutor {
    /// Create a scaffold with no backend wired. Every `execute` call on
    /// structurally valid inputs returns `SpecStepError::BackendUnavailable`
    /// until `set_handles` is called.
    #[must_use]
    pub fn new_unavailable() -> Self {
        Self {
            compiled_handle: None,
            model_handle: None,
            n_devices: 1,
            signal_buffers: SmallVec::new(),
            vocab_size: 0,
            sampleable: SampleableMask::new(0, 0),
            hidden_size: 0,
            completion_flag: None,
            last_step_end: None,
            prev_overlap_next_draft: None,
            signal_buffer_bytes: SPEC_SIGNAL_BYTES,
            // Captures happen only at warmup and are never evicted.
            captured_specs: SpecCaptureManager::new(LegacyPolicy::new(usize::MAX)),
            readbacks: [SpecReadback::new(), SpecReadback::new()],
            readback_parity: 0,
            readback_fallback_warned: false,
            unified: None,
            takes_stage_boundary: false,
            kv_mixed_step_split: MixedStepSplitInputs::Absent,
            fed_captures: false,
            stage_boundary: None,
            weight_loaders: Vec::new(),
        }
    }

    /// Creates a scaffold for a later pipeline stage's fused graph, whose
    /// last input is the previous stage's hidden states over the merged
    /// verify window.
    #[must_use]
    pub fn new_pipeline_stage() -> Self {
        Self {
            takes_stage_boundary: true,
            ..Self::new_unavailable()
        }
    }

    /// Declares whether the compiled graph takes the `mixed_step_split`
    /// record per KV shard. Call before `set_handles`, which sizes the signal
    /// slot from the layout.
    pub fn set_kv_mixed_step_split(&mut self, declared: bool) {
        self.kv_mixed_step_split = MixedStepSplitInputs::for_kv_leaves(declared);
    }

    fn slot_layout(&self, n_devices: usize) -> SpecSlotLayout {
        SpecSlotLayout::with_mixed_step_split(
            n_devices,
            GEMMA_MTP_KV_GROUPS,
            self.kv_mixed_step_split,
        )
    }

    /// The number of inputs the fused graph declares.
    #[must_use]
    pub fn graph_input_count(&self) -> usize {
        self.slot_layout(self.n_devices).total_slots + usize::from(self.takes_stage_boundary)
    }

    /// Sets the boundary activation the next step wires; a pipeline stage
    /// calls this before every step with a view of that step's activation.
    pub fn set_stage_boundary(&mut self, boundary: TensorHandle) {
        debug_assert!(self.takes_stage_boundary, "graph takes no stage boundary");
        self.stage_boundary = Some(boundary);
    }

    /// Keeps the checkpoints the weight registry borrows alive for the
    /// model's lifetime.
    pub(crate) fn retain_weight_storage(&mut self, loaders: Vec<WeightLoader>) {
        self.weight_loaders = loaders;
    }

    /// Build captured graphs wide enough for a step fed by the step in
    /// flight, for an engine that overlaps. A synchronous step reaches only
    /// as far as the host's lengths, so its graphs are built at those.
    pub(crate) fn capture_for_fed_steps(&mut self, fed: bool) {
        self.fed_captures = fed;
    }

    /// Wire the compiled spec-graph handle, its initialized model handle, and the
    /// model vocab size (needed to size the packed grammar bitmask
    /// `int32[batch, k+1, packed_vocab]`).
    /// Replaces model before compiled so the old model drops before the old
    /// compiled program — preserving the lifetime invariant during replacement.
    pub(crate) fn set_handles(
        &mut self,
        compiled: CompiledModelHandle,
        model: ModelHandle,
        vocab_size: usize,
        sampleable_vocab: usize,
        hidden_size: usize,
        n_devices: usize,
    ) {
        self.n_devices = n_devices.max(1);
        // Size the signal buffer from the MEF's declared signal input instead of
        // hardcoding it. Read before the `compiled` handle moves below; fall back
        // to `SPEC_SIGNAL_BYTES` when introspection is unavailable. Query the
        // device-major signal slot (7 at N=1, 9 at N=2). Reads the
        // GEMMA_MTP_SPEC_MODEL_NAME submodel specifically — see
        // `validate_graph_inputs` for why submodel 0 is the wrong target here.
        let signal_slot = self.slot_layout(self.n_devices).signal_buffer;
        let mut num_inputs: usize = 0;
        let mut size_bytes: u64 = 0;
        let model_name = CString::new(GEMMA_MTP_SPEC_MODEL_NAME)
            .expect("GEMMA_MTP_SPEC_MODEL_NAME contains no interior NUL byte");
        // SAFETY: `compiled.as_ptr()` is a live `M_AsyncCompiledModel`; the shim
        // only reads input specs and writes the two out-params on success.
        let ok = unsafe {
            m_ext_model_named_spec_input_info(
                compiled.as_ptr(),
                model_name.as_ptr(),
                signal_slot,
                &raw mut num_inputs,
                &raw mut size_bytes,
            )
        };
        if ok != 0 && size_bytes > 0 {
            self.signal_buffer_bytes = i64::try_from(size_bytes).unwrap_or(SPEC_SIGNAL_BYTES);
        }

        self.model_handle = Some(model); // old model drops first if present
        self.compiled_handle = Some(compiled); // old compiled drops after
        self.vocab_size = vocab_size;
        self.sampleable = SampleableMask::new(vocab_size, sampleable_vocab);
        self.hidden_size = hidden_size;
    }

    /// Allocate the per-device comm signal buffers (idempotent). Uses the
    /// Lamport-sentinel-initializing allocator — a zero-filled signal buffer
    /// reads as "slot already written" and races the first collective (the same
    /// corruption the base TP path's `alloc_signal_buffer_on` fixes). One buffer
    /// per tensor-parallel device, each on its own accelerator; a single
    /// device-0 buffer at N=1 (byte-identical to the pre-TP path).
    fn ensure_signal_buffers(&mut self, rt: &mut dyn RuntimeBridge) {
        if !self.signal_buffers.is_empty() {
            return;
        }
        for d in 0..self.n_devices {
            let name = per_device_spec_name("_spec_signal_buffer", d, self.n_devices);
            self.signal_buffers
                .push(rt.alloc_signal_buffer_on(&name, self.signal_buffer_bytes, d));
        }
    }

    /// Allocate the grammar-bitmask `CompletionFlag` once (idempotent). The flag
    /// is leaked for the device lifetime; we store its object pointer as a `usize`
    /// so the executor stays `Send`/`Sync`.
    fn ensure_completion_flag(&mut self, rt: &mut dyn RuntimeBridge) {
        if self.completion_flag.is_none() {
            let flag = rt.alloc_completion_flag();
            assert!(
                !flag.is_null(),
                "alloc_completion_flag returned null (grammar-bitmask gate unavailable)"
            );
            self.completion_flag = Some(flag as usize);
        }
    }

    /// Signal the grammar-bitmask flag so the graph's in-graph `wait_host_value`
    /// gate passes immediately (the synchronous-prime contract: no async host
    /// callback is in flight). Called before every `execute_model_with`.
    fn signal_bitmask_flag(&self, rt: &mut dyn RuntimeBridge) {
        let flag = self
            .completion_flag
            .expect("completion flag allocated before execute");
        rt.signal_completion_flag(flag as *mut core::ffi::c_void, BITMASK_FLAG_VALUE);
    }

    /// Captures a fused spec graph while the caller holds the dummy KV pages.
    pub(crate) fn warmup_spec_capture(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        kv_cache: KvSrc<'_>,
        batch: &ReadyBatch,
        k: usize,
    ) -> WarmupCapture {
        if self.model_handle.is_none() || self.compiled_handle.is_none() {
            info!("spec graph capture warmup skipped: backend not wired");
            return WarmupCapture::Refused;
        }
        let batch_size = batch.batch_size();

        // Allocate the persistent signal buffer + completion flag exactly as the
        // eager path does before its first step; the captured graph waits on the
        // same (stable) flag pointer and reads the same signal buffer.
        self.ensure_signal_buffers(rt);
        self.ensure_completion_flag(rt);

        // Build the COMPLETE 36-slot map via the single source of truth. No
        // hand-rolled partial map — that omission is the bug we are fixing.
        // The warmup batch's rows are always non-greedy synthetic rows (see
        // `build_synthetic_batch_nongreedy`); the same helper as runtime
        // execution derives the captured tensors from those rows.
        let sampling = Self::sampling_params_from_batch(batch);
        let draft_tokens: SmallVec<[SmallVec<[i64; 4]>; 32]> = (0..batch_size)
            .map(|_| (0..k).map(|_| 0_i64).collect())
            .collect();
        let runtime_inputs = RuntimeSpecInputs {
            batch_size,
            draft_width: k,
            next_draft_width: k,
            draft_tokens: &draft_tokens,
            sampling: &sampling,
        };

        // Warmup builds a partition run's graph at the run's last decode
        // length, where a verify's `k + 1` query tokens key it `k` lengths
        // earlier. A fed step reaches `k + 1` past those, so a graph built
        // without that margin is one short of the run's last fed verify.
        let reach_margin = if self.fed_captures {
            fed_reach_margin(k)
        } else {
            0
        };
        let (mut persistent_map, _sent) = build_spec_input_map(
            self,
            &runtime_inputs,
            batch,
            rt,
            kv_cache,
            reach_margin,
            DeviceBacking::Stable,
        );

        // Every slot must be wired non-null before capture — a dropped slot
        // null-derefs inside libmax's capture. The expected arity is
        // device-count-aware (36 at N=1, 56 at N=2).
        let expected_slots = self.slot_layout(self.n_devices).total_slots;
        let slot_count = rt.input_map_slot_count(&persistent_map.map);
        assert_eq!(
            slot_count, expected_slots,
            "spec capture input map has {slot_count} slots, expected \
             {expected_slots} (a missing slot null-derefs in capture)"
        );

        // Key with the same helper the replay lookup uses so the two cannot
        // drift.
        let Some(shape) = spec_capture_key(batch, batch_size, kv_cache) else {
            info!(
                batch_size,
                "spec graph capture: the batch keys no shape, skipping"
            );
            return WarmupCapture::Refused;
        };
        if self.captured_index(&shape).is_some() {
            info!(
                batch_size,
                partitions = ?shape.partitions,
                "spec graph capture: shape already captured, skipping"
            );
            return WarmupCapture::Engaged;
        }
        // Minted only once the capture succeeds, so a refused capture's key
        // goes to the next one: the runtime records a key only for a capture
        // that succeeded, so a failed attempt leaves no graph under it.
        let key = self
            .captured_specs
            .next_graph_key(GEMMA_MTP_CAPTURE_KEY_TAG);

        // Re-signal the bitmask gate before capture (the synchronous-prime
        // contract), then capture against the SECONDARY spec model handle.
        self.signal_bitmask_flag(rt);
        // Driver-free GPU mem (outside the MAX pool) before capture — logged as
        // pool-growth headroom, not the pool's own free blocks.
        let free_before = rt.free_gpu_memory_bytes();
        info!(
            free_driver_mb = free_before / (1024 * 1024),
            batch_size, k, "spec-capture: driver-free GPU mem BEFORE capture",
        );
        let model = self
            .model_handle
            .as_ref()
            .expect("checked model_handle above");
        let output_map = rt.capture_graph_with(batch.batch_id, model, key, &mut persistent_map.map);
        let free_after = rt.free_gpu_memory_bytes();
        info!(
            free_driver_mb = free_after / (1024 * 1024),
            consumed_mb = (free_before.saturating_sub(free_after)) / (1024 * 1024),
            "spec-capture: driver-free GPU mem AFTER capture attempt",
        );

        if output_map.is_null() {
            // First-class expected outcome (telemetry), not a panic: a null
            // output map at default KV means capture could not allocate its
            // workspace -> pivot signal toward a bounded reserve / Alternative B,
            // NOT a wiring bug (the 36-slot assert above already passed).
            info!(
                key,
                batch_size,
                k,
                "spec graph capture returned NULL output map (no crash); \
                 capture did not engage at this KV config"
            );
            return WarmupCapture::Failed;
        }

        info!(
            key,
            batch_size,
            k,
            np = ?shape.partitions,
            slots = slot_count,
            "spec graph capture SUCCEEDED (warmup); per-step spec \
             workspace alloc/free eliminated under replay"
        );
        let minted = self
            .captured_specs
            .mint_graph_key(GEMMA_MTP_CAPTURE_KEY_TAG);
        debug_assert_eq!(minted, key);
        // The reach the graph baked: the bound its staged records carry.
        let group0 = &persistent_map.slots.kv_groups[0];
        let reach = persistent_map.u32_buffers[group0.max_lengths_cpu][1];
        self.captured_specs.insert(
            SpecUnitKey { shape, reach, k },
            key,
            CapturedSpec {
                persistent_map,
                output_map,
            },
        );
        WarmupCapture::Engaged
    }

    /// Number of fused-spec graphs captured at warmup (one per warmed shape).
    #[must_use]
    pub fn spec_captured_count(&self) -> usize {
        self.captured_specs.len()
    }

    /// Index of the captured entry for `shape` regardless of reach; warmup's
    /// dedupe check. Replay must use [`replay_index`](Self::replay_index).
    fn captured_index(&self, shape: &SpecShape) -> Option<usize> {
        self.captured_specs
            .iter()
            .position(|c| c.shape.shape == *shape)
    }

    /// Index of the captured entry for `shape` whose baked bound covers the
    /// batch's `reach` and whose shape `batch` verifying `k` drafts matches,
    /// or `None` for eager fallback.
    fn replay_index(
        &self,
        batch: &ReadyBatch,
        k: usize,
        shape: SpecShape,
        reach: u32,
    ) -> Option<usize> {
        if !batch.is_width_one_decode() {
            return None;
        }
        self.captured_specs.find(&SpecUnitKey { shape, reach, k })
    }

    /// The batch's KV reach for the overlap replay gate: the baked-bound
    /// formula plus one committed step (`k + 1`), because under overlap the
    /// host's `cache_lengths` lag the device by up to one step. The sync path
    /// gates on the unmargined formula (its host state is current).
    fn overlap_replay_reach(batch: &ReadyBatch, k: usize) -> u32 {
        spec_absolute_max_cache_len(batch, k, k).saturating_add(fed_reach_margin(k))
    }
}

impl GemmaMtpSpecStepExecutor {
    /// Builds speculative sampling inputs from each batch row in row order.
    ///
    /// Greedy rows use effective `top_k = 1`. The scalar bounds summarize the
    /// row tensors: `max_k` is the maximum effective `top_k`, and `min_top_p`
    /// is the minimum `top_p`. Empty batches retain valid scalar identities,
    /// though runtime speculative paths reject empty batches before execution.
    #[must_use]
    pub fn sampling_params_from_batch(batch: &ReadyBatch) -> SpecSamplingParams {
        let mut params = SpecSamplingParams {
            per_row_seed: SmallVec::with_capacity(batch.batch_size()),
            per_row_temperature: SmallVec::with_capacity(batch.batch_size()),
            per_row_top_k: SmallVec::with_capacity(batch.batch_size()),
            per_row_top_p: SmallVec::with_capacity(batch.batch_size()),
            max_k: 1,
            min_top_p: 1.0,
        };
        for sequence in &batch.sequences {
            let row = &sequence.sampling;
            let effective_top_k = if row.temperature == 0.0 { 1 } else { row.top_k };
            params.per_row_seed.push(row.seed);
            params.per_row_temperature.push(row.temperature);
            params.per_row_top_k.push(effective_top_k);
            params.per_row_top_p.push(row.top_p);
            params.max_k = params.max_k.max(effective_top_k);
            params.min_top_p = params.min_top_p.min(row.top_p);
        }
        params
    }
}

impl GemmaMtpSpecStepExecutor {
    /// One verify step, which `execute_step` dispatches here: replays the
    /// captured graph for this shape, or builds the fused Gemma-MTP input map
    /// and runs it, then parses the three output tensors into
    /// `SpecStepOutputs`.
    pub(crate) fn execute_verify<const REPLAY_ONLY: bool>(
        &mut self,
        inputs: &SpecStepInputs,
        batch: &ReadyBatch,
        rt: &mut dyn RuntimeBridge,
        kv_cache: KvSrc<'_>,
    ) -> Result<SpecStepOutputs, SpecStepError> {
        // Images ride context steps only; the executor plans a verify only for
        // a batch without them.
        debug_assert!(
            batch.vision.is_none(),
            "spec decode step must not carry vision inputs (injection is prefill-only)",
        );
        // Both handles must be present: compiled_handle owns the MAX program
        // that model_handle references (see field drop-order comment above).
        if self.model_handle.is_none() || self.compiled_handle.is_none() {
            return Err(SpecStepError::BackendUnavailable);
        }
        inputs.validate()?;

        self.ensure_signal_buffers(rt);
        self.ensure_completion_flag(rt);

        let timing_enabled = spec_timing_enabled();
        let total_start = Instant::now();
        let gap = self
            .last_step_end
            .map_or(Duration::ZERO, |t| total_start.duration_since(t));

        // Per-step OTLP spans (Datadog): the host-side counterpart to the kineto
        // kernel spans. Gated on the batch's kernel-trace opt-in (`sampled`), so
        // untraced serving pays nothing. Entered for the whole step so the phase
        // spans below nest under it; parented to `max.batch.construct`.
        let step_trace = batch
            .sampled
            .then(|| spec_trace::open_step(batch.batch_id, "decode"));

        let runtime_inputs = RuntimeSpecInputs {
            batch_size: inputs.batch_size,
            draft_width: inputs.k,
            next_draft_width: inputs.next_k,
            draft_tokens: &inputs.draft_tokens,
            sampling: &inputs.sampling,
        };

        // A fresh map under a captured key would trip libmax's "unsafe graph
        // key reuse" guard, so a hit reuses the captured buffers in place.
        let replay_idx = spec_capture_key(batch, inputs.batch_size, kv_cache).and_then(|shape| {
            self.replay_index(
                batch,
                inputs.k,
                shape,
                spec_absolute_max_cache_len(batch, inputs.k, inputs.k),
            )
        });
        // This function runs for every MAX-backed spec step regardless of
        // whether graph capture is even enabled -- `enable_graph_capture` off
        // means `warmup_spec_graph_capture` never ran, so `captured_specs` is
        // permanently empty and `replay_index` would always report a
        // (meaningless) miss. Gate on that directly: a non-empty capture set
        // is the only real signal a replay was eligible here. Only fires for
        // a deployment running spec + graph capture together (the main-model
        // GraphCaptureManager stays dormant in that mode -- see
        // `Executor::spec_owns_capture`).
        if !self.captured_specs.is_empty() {
            engine_telemetry::metrics::record_graph_capture_replay_outcome(
                "spec",
                replay_idx.is_some(),
            );
        }

        if REPLAY_ONLY && replay_idx.is_none() {
            return Err(SpecStepError::BackendUnavailable);
        }
        let mut parse_split = None;
        let (build_input, parse_output, max_execute, teardown);
        let result = if let Some(idx) = replay_idx {
            let replay_key = self.captured_specs[idx].graph;
            let build_start = Instant::now();
            {
                let _phase = step_trace.as_ref().map(|t| t.phase(SpecPhase::BuildInput));
                phase!(Phase::SpecBuildInput);
                let _sent = self.captured_specs[idx]
                    .payload
                    .persistent_map
                    .update_in_place(&runtime_inputs, batch, rt, kv_cache, &self.sampleable);
            }
            build_input = build_start.elapsed();

            let execute_start = Instant::now();
            {
                let _phase = step_trace.as_ref().map(|t| t.phase(SpecPhase::Execute));
                phase!(Phase::SpecExecute);
                self.signal_bitmask_flag(rt);
                let model = self
                    .model_handle
                    .as_ref()
                    .expect("checked model_handle above");
                rt.replay_graph_with(
                    batch.batch_id,
                    model,
                    replay_key,
                    &mut self.captured_specs[idx].payload.persistent_map.map,
                );
            }
            max_execute = execute_start.elapsed();
            // Per-step, so at info it drowns the pod's log buffer; the outcome
            // is already counted by `record_graph_capture_replay_outcome`.
            debug!(
                target: "engine::spec_capture",
                key = replay_key,
                batch_size = inputs.batch_size,
                k = inputs.k,
                "spec graph REPLAY hit (captured fused graph)",
            );
            // The captured graph writes into the stored `output_map`.
            let parse_start = Instant::now();
            let r = {
                let _phase = step_trace.as_ref().map(|t| t.phase(SpecPhase::ParseOutput));
                phase!(Phase::SpecParseOutput);
                parse_spec_outputs(
                    rt,
                    &mut self.captured_specs[idx].payload.output_map,
                    inputs.batch_size,
                    inputs.k,
                    inputs.next_k,
                    timing_enabled.then_some(&mut parse_split),
                )
            };
            parse_output = parse_start.elapsed();
            // Replay reuses the persistent captured map; nothing freed per-step.
            teardown = Duration::ZERO;
            r.map(|outputs| outputs.captured(true))
        } else {
            let build_start = Instant::now();
            let mut spec_inputs = {
                let _phase = step_trace.as_ref().map(|t| t.phase(SpecPhase::BuildInput));
                phase!(Phase::SpecBuildInput);
                build_spec_input_map(
                    self,
                    &runtime_inputs,
                    batch,
                    rt,
                    kv_cache,
                    0,
                    DeviceBacking::Fresh,
                )
                .0
            };
            build_input = build_start.elapsed();

            let execute_start = Instant::now();
            let mut output_map = {
                let _phase = step_trace.as_ref().map(|t| t.phase(SpecPhase::Execute));
                phase!(Phase::SpecExecute);
                self.signal_bitmask_flag(rt);
                let model = self
                    .model_handle
                    .as_ref()
                    .expect("checked model_handle above");
                rt.execute_model_with(batch.batch_id, model, &mut spec_inputs.map)
            };
            max_execute = execute_start.elapsed();

            let parse_start = Instant::now();
            let r = {
                let _phase = step_trace.as_ref().map(|t| t.phase(SpecPhase::ParseOutput));
                phase!(Phase::SpecParseOutput);
                parse_spec_outputs(
                    rt,
                    &mut output_map,
                    inputs.batch_size,
                    inputs.k,
                    inputs.next_k,
                    timing_enabled.then_some(&mut parse_split),
                )
            };
            parse_output = parse_start.elapsed();

            // Per-step teardown (free the per-step GPU tensors + maps) is real
            // host/driver work; time it explicitly instead of letting it hide in
            // the inter-step gap.
            let teardown_start = Instant::now();
            {
                let _phase = step_trace.as_ref().map(|t| t.phase(SpecPhase::Teardown));
                phase!(Phase::SpecTeardown);
                drop(output_map);
                drop(spec_inputs);
            }
            teardown = teardown_start.elapsed();
            r.map(|outputs| SpecStepOutputs {
                replayed_captured: false,
                ..outputs
            })
        };

        if timing_enabled {
            let (sync_wait, copies) = parse_split.unwrap_or((Duration::ZERO, Duration::ZERO));
            log_spec_timing(
                "decode",
                inputs.batch_size,
                inputs.k,
                build_input,
                max_execute,
                parse_output,
                sync_wait,
                copies,
                teardown,
                gap,
                total_start.elapsed(),
            );
        }
        self.last_step_end = Some(Instant::now());
        result
    }

    /// Launch one spec step under overlap (dispatch-before-commit) WITHOUT
    /// blocking; `retire_overlap` awaits it later. When `prev` is present, the
    /// three device-feed helpers are chained off its outputs and threaded into
    /// the fused spec forward's input slots in one launch:
    ///   output0 (`num_accepted`) → `update_cache_lengths` → both KV groups' cache
    ///   output1 (`next_tokens`)  → `realize_spec_tokens`   → token input
    ///   output2 (`next_draft`)   → `realize_drafts`        → draft input
    /// On the first overlap step (`prev = None`) the forward runs on the
    /// host-committed inputs with no device feed (bootstrap).
    // Token/batch/draft counts cast to i64 for the MAX C ABI's int64 shapes.
    #[allow(clippy::too_many_arguments, clippy::cast_possible_wrap)]
    fn launch_overlap_typed(
        &mut self,
        inputs: &SpecStepInputs,
        batch: &ReadyBatch,
        rt: &mut dyn RuntimeBridge,
        kv_cache: KvSrc<'_>,
        helpers: &SpecOverlapHelpers<'_>,
        prev: Option<&SpecOverlapInFlight>,
        prev_to_curr: &[i64],
    ) -> Result<SpecOverlapInFlight, SpecStepError> {
        if self.model_handle.is_none() || self.compiled_handle.is_none() {
            return Err(SpecStepError::BackendUnavailable);
        }
        // The overlap device-feed chains address a single dev0 cache/token slot,
        // but under TP the KV metadata is per-device — feeding only dev0 leaves
        // the other shards' cache stale. Overlap is mutually exclusive with graph
        // capture (the validated TP2 path), so fall back to the device-major sync
        // execute under TP rather than ship a half-wired feed.
        // TODO(DISTINF-389): device-major spec overlap feed.
        if self.n_devices > 1 {
            return Err(SpecStepError::BackendUnavailable);
        }
        inputs.validate()?;
        self.ensure_signal_buffers(rt);
        let runtime_inputs = RuntimeSpecInputs {
            batch_size: inputs.batch_size,
            draft_width: inputs.k,
            next_draft_width: inputs.next_k,
            draft_tokens: &inputs.draft_tokens,
            sampling: &inputs.sampling,
        };
        let (mut spec_inputs, _sent) = build_spec_input_map(
            self,
            &runtime_inputs,
            batch,
            rt,
            kv_cache,
            0,
            DeviceBacking::Fresh,
        );
        let model = self
            .model_handle
            .as_ref()
            .expect("checked model_handle above");

        let mut helper_maps: Vec<TensorMapHandle> = Vec::new();
        let mut tensors: Vec<TensorHandle> = Vec::new();
        let mut drafts_fed = false;

        let forward = match prev {
            None => {
                // Bootstrap: no in-flight prev, run the forward on host-committed
                // inputs (first decode after a prefill / sync step).
                rt.execute_model_async_with(model, &mut spec_inputs.map)
            }
            Some(prev) => {
                let batch_i64 = inputs.batch_size as i64;
                let k_i64 = inputs.k as i64;
                // The helpers' inputs, staged together: prev_to_curr (shared by
                // every helper) and the curr placeholders they scatter into or
                // add to. Two cache copies — the two KV groups each need their
                // own fed slot. One fresh arena, one copy.
                let cl: &[u32] = &batch.kv_inputs.class0().cache_lengths;
                let drafts: Vec<i64> = inputs.draft_tokens.iter().flatten().copied().collect();
                // Views first, in input order, then the arena.
                let staged = stage_fresh(
                    rt,
                    "_spec_ovl",
                    &[
                        Input::new(0, &[0], prev_to_curr),
                        Input::new(1, &[0], &batch.tokens),
                        Input::new(2, &[0], cl),
                        Input::new(3, &[0], cl),
                        Input::new(4, &[0], &drafts).shaped(&[batch_i64, k_i64]),
                    ],
                );
                let [p2c, curr_tokens, curr_cache_g0, curr_cache_g1, curr_draft] =
                    [0, 1, 2, 3, 4].map(|i| &staged[i]);

                // Each helper's input0 = curr placeholder, input2 = prev_to_curr;
                // input1 (the prev output) is supplied by the chain, not the map.
                let mut mk = |slot0: &TensorHandle| -> TensorMapHandle {
                    let mut m = rt.create_input_map(3);
                    rt.wire_slot(&mut m, 0, slot0);
                    rt.wire_slot(&mut m, 2, p2c);
                    m
                };
                let mut cache_map_g0 = mk(curr_cache_g0);
                let mut cache_map_g1 = mk(curr_cache_g1);
                let mut tokens_map = mk(curr_tokens);
                let mut draft_map = mk(curr_draft);

                // The cache and token feeds are REQUIRED for correctness under
                // overlap: at construct time the host `cache_lengths` is unbumped
                // and the host token is stale (the previous step has not committed
                // yet), so both must be supplied on-device from the previous
                // step's outputs.
                //
                // All three feeds are ON by default. The draft feed is what
                // raises acceptance (and is bit-exact: the retire reconstructs the
                // committed tokens from the SAME drafts the forward verified — the
                // device-fed prev `next_draft`, remapped by `prev_to_curr` — not
                // the stale host SpecState). Opt out individually for diagnostics.
                let no_cache = std::env::var_os("MACH_SPEC_NO_CACHE").is_some();
                let no_tokens = std::env::var_os("MACH_SPEC_NO_TOKENS").is_some();
                let no_drafts = std::env::var_os("MACH_SPEC_NO_DRAFTS").is_some();

                // Overlap runs single-device only (guarded above), so the N=1
                // layout gives the feed target slots. cache_lengths is shard
                // sub-slot 1 within each group.
                let layout = self.slot_layout(1);
                let cache0_name = format!("input{}", layout.kv_slot(0, 0, 1));
                let cache1_name = format!("input{}", layout.kv_slot(1, 0, 1));
                let tokens_name = format!("input{}", layout.tokens);
                let draft_name = format!("input{}", layout.draft_tokens);

                // Chain each enabled helper off prev's output (non-consuming KEEP
                // — prev is also awaited by ITS retire), threading its realized
                // output into the spec forward's matching input slot.
                let mut priors: Vec<AsyncExecToken> = Vec::new();
                let mut input_names: Vec<&str> = Vec::new();
                let mut out_names: Vec<&str> = Vec::new();
                if !no_cache {
                    let cache_g0 = rt.execute_chained_async_keep(
                        &prev.forward,
                        helpers.update_cache_lengths,
                        &mut cache_map_g0,
                        OUTPUT_NUM_ACCEPTED,
                        "input1",
                    );
                    let cache_g1 = rt.execute_chained_async_keep(
                        &prev.forward,
                        helpers.update_cache_lengths,
                        &mut cache_map_g1,
                        OUTPUT_NUM_ACCEPTED,
                        "input1",
                    );
                    priors.push(cache_g0);
                    input_names.push(cache0_name.as_str());
                    out_names.push(OUTPUT_NUM_ACCEPTED);
                    priors.push(cache_g1);
                    input_names.push(cache1_name.as_str());
                    out_names.push(OUTPUT_NUM_ACCEPTED);
                }
                if !no_tokens {
                    let tokens_tok = rt.execute_chained_async_keep(
                        &prev.forward,
                        helpers.realize_spec_tokens,
                        &mut tokens_map,
                        OUTPUT_NEXT_TOKENS,
                        "input1",
                    );
                    priors.push(tokens_tok);
                    input_names.push(tokens_name.as_str());
                    out_names.push(OUTPUT_NUM_ACCEPTED);
                }
                if !no_drafts {
                    let drafts_tok = rt.execute_chained_async_keep(
                        &prev.forward,
                        helpers.realize_drafts,
                        &mut draft_map,
                        OUTPUT_NEXT_DRAFT_TOKENS,
                        "input1",
                    );
                    priors.push(drafts_tok);
                    input_names.push(draft_name.as_str());
                    out_names.push(OUTPUT_NUM_ACCEPTED);
                    drafts_fed = true;
                }
                let fwd = if priors.is_empty() {
                    rt.execute_model_async_with(model, &mut spec_inputs.map)
                } else {
                    rt.execute_chained_async_multi(
                        model,
                        &mut spec_inputs.map,
                        priors,
                        &out_names,
                        &input_names,
                    )
                };
                helper_maps.extend([cache_map_g0, cache_map_g1, tokens_map, draft_map]);
                tensors.extend(staged);
                fwd
            }
        };

        let event = rt.event_create();
        rt.event_record(&event);

        Ok(SpecOverlapInFlight {
            forward,
            event,
            inputs: inputs.clone(),
            batch_size: inputs.batch_size,
            k: inputs.k,
            drafts_fed,
            prev_to_curr: prev_to_curr.to_vec(),
            _keepalives: SpecOverlapKeepalives {
                _spec_inputs: spec_inputs,
                _helper_maps: helper_maps,
                _tensors: tensors,
            },
        })
    }

    /// Launch one spec step under overlap WITH graph capture: feed the captured
    /// input map in place from the previous step's device outputs, replay, and
    /// enqueue the readback of this step's outputs — all without blocking.
    ///
    /// This is the shape that lets overlap, capture and speculative decoding run
    /// together, and it differs from the eager chain
    /// ([`launch_overlap_typed`](Self::launch_overlap_typed)) on three points,
    /// each forced by replay:
    ///
    /// - **The feed writes in place.** A replay is validated against the buffer
    ///   addresses its graph was captured with, so the eager chain's trick of
    ///   rewiring an input slot to a helper's fresh output is unavailable. The
    ///   fused `spec_realize_inplace` helper scatters into the captured map's own
    ///   buffers instead, including every tensor-parallel shard's `cache_lengths`
    ///   replica — feeding only device 0 is what kept this path off TP.
    /// - **No chaining, only stream order.** A replay yields no async token to
    ///   chain the next step's helper off, but it was submitted on the same
    ///   device stream, so FIFO order already places the feed after it. What
    ///   stream order does NOT give is submission order: `M_replayModelSync`
    ///   reduces its inputs to raw device memories and submits straight onto the
    ///   stream, with no `AsyncRT` edge to the feed that is still being enqueued
    ///   from a worker. Awaiting the feed's submission before the replay is what
    ///   makes submission order match program order.
    /// - **The readback is enqueued here, not at retire.** A blocking
    ///   `copy_tensor_to_host` at retire lands at the current stream tail, which
    ///   by then is behind the NEXT step's replay, so retire would wait for step
    ///   N+1 to finish before it could read step N. Enqueuing the copy right
    ///   behind this step's own replay, into a page-locked pad, is what makes the
    ///   wait cost exactly one step.
    ///
    /// A shape warmup could not capture still runs correctly: the same in-place
    /// feed is applied to a freshly built map and the forward runs eagerly and
    /// synchronously, which keeps its outputs addressable for the next feed. That
    /// step is not pipelined, but it is never fed stale host state — under
    /// overlap the scheduler leaves the cache bump to this feed, so a fallback to
    /// the ordinary synchronous path would attend over a short KV window.
    #[allow(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        clippy::cast_possible_wrap
    )]
    fn launch_overlap_captured_typed(
        &mut self,
        inputs: &SpecStepInputs,
        batch: &ReadyBatch,
        rt: &mut dyn RuntimeBridge,
        kv_cache: KvSrc<'_>,
        feed_model: &ModelHandle,
        prev: Option<&SpecCapturedOverlapInFlight>,
        prev_to_curr: &[i64],
    ) -> Result<(SpecCapturedOverlapInFlight, bool), SpecStepError> {
        if self.model_handle.is_none() || self.compiled_handle.is_none() {
            return Err(SpecStepError::BackendUnavailable);
        }
        inputs.validate()?;
        self.ensure_signal_buffers(rt);
        self.ensure_completion_flag(rt);

        let runtime_inputs = RuntimeSpecInputs {
            batch_size: inputs.batch_size,
            draft_width: inputs.k,
            next_draft_width: inputs.next_k,
            draft_tokens: &inputs.draft_tokens,
            sampling: &inputs.sampling,
        };
        let replay_idx = spec_capture_key(batch, inputs.batch_size, kv_cache).and_then(|shape| {
            self.replay_index(
                batch,
                inputs.k,
                shape,
                Self::overlap_replay_reach(batch, inputs.k),
            )
        });
        engine_telemetry::metrics::record_graph_capture_replay_outcome(
            "spec",
            replay_idx.is_some(),
        );

        // Stage the host's view first: it is the base the feed scatters over, and
        // it is already correct for rows with no previous step (a freshly
        // prefilled row's seeded token and drafts).
        let mut eager_inputs = None;
        let sent = {
            phase!(Phase::SpecBuildInput);
            if let Some(idx) = replay_idx {
                self.captured_specs[idx]
                    .payload
                    .persistent_map
                    .update_in_place(&runtime_inputs, batch, rt, kv_cache, &self.sampleable)
            } else {
                let (map, sent) = build_spec_input_map(
                    self,
                    &runtime_inputs,
                    batch,
                    rt,
                    kv_cache,
                    0,
                    DeviceBacking::Fresh,
                );
                eager_inputs = Some(map);
                sent
            }
        };

        // Feed the step's inputs from the previous step's device outputs.
        let mut feed_map = None;
        let mut tensors: Vec<TensorHandle> = Vec::new();
        let mut drafts_fed = false;
        if let Some(prev) = prev {
            let map_ref = match replay_idx {
                Some(idx) => &self.captured_specs[idx].payload.persistent_map,
                None => eager_inputs
                    .as_ref()
                    .expect("built on the capture-miss arm"),
            };
            let dests = map_ref.feed_destinations(self.n_devices, &sent);

            let p2c = stage_fresh(rt, "_spec_ovl_p2c", &[Input::new((), &[0], prev_to_curr)]);

            let mut map = rt.create_input_map(dests.len() + 4);
            for (slot, tensor) in dests.iter().enumerate() {
                rt.wire_slot(&mut map, slot, tensor);
            }
            rt.wire_slot(&mut map, dests.len(), &prev.outputs.num_accepted);
            rt.wire_slot(&mut map, dests.len() + 1, &prev.outputs.next_tokens);
            rt.wire_slot(&mut map, dests.len() + 2, &prev.outputs.next_draft);
            rt.wire_slot(&mut map, dests.len() + 3, &p2c[0]);

            let feed = rt.execute_model_async_with(feed_model, &mut map);
            // Submission barrier, not a device sync: see the doc comment.
            {
                phase!(Phase::ExecGpuWait);
                let _ = rt.await_async_results(feed);
            }
            drafts_fed = true;
            feed_map = Some(map);
            tensors.extend(p2c);
        }

        // Run the step.
        self.signal_bitmask_flag(rt);
        let mut eager_output_map = None;
        {
            phase!(Phase::SpecExecute);
            let model = self
                .model_handle
                .as_ref()
                .expect("checked model_handle above");
            if let Some(idx) = replay_idx {
                rt.replay_graph_with(
                    batch.batch_id,
                    model,
                    self.captured_specs[idx].graph,
                    &mut self.captured_specs[idx].payload.persistent_map.map,
                );
            } else {
                let map = &mut eager_inputs
                    .as_mut()
                    .expect("built on the capture-miss arm")
                    .map;
                eager_output_map = Some(rt.execute_model_with(batch.batch_id, model, map));
            }
        }
        let outputs = {
            let map: &mut TensorMapHandle = match (&mut eager_output_map, replay_idx) {
                (Some(map), _) => map,
                (None, Some(idx)) => &mut self.captured_specs[idx].payload.output_map,
                (None, None) => unreachable!("one arm above always produced a map"),
            };
            let num_accepted = rt.get_tensor_from_map(map, OUTPUT_NUM_ACCEPTED);
            let next_tokens = rt.get_tensor_from_map(map, OUTPUT_NEXT_TOKENS);
            let next_draft = rt.get_tensor_from_map(map, OUTPUT_NEXT_DRAFT_TOKENS);
            if num_accepted.is_null() || next_tokens.is_null() || next_draft.is_null() {
                return Err(SpecStepError::BackendUnavailable);
            }
            SpecPrevOutputs {
                num_accepted,
                next_tokens,
                next_draft,
                next_draft_scores: None,
                _map: eager_output_map,
            }
        };

        // Enqueue this step's readback behind its own forward, then record the
        // event that retire waits on.
        let parity = self.readback_parity % 2;
        self.readback_parity = self.readback_parity.wrapping_add(1);
        let readback = stage_readback(
            rt,
            &mut self.readbacks[parity],
            parity,
            &outputs,
            inputs.batch_size,
            inputs.k,
            None,
        );
        if matches!(readback, SpecCapturedReadback::Host(_)) && !self.readback_fallback_warned {
            self.readback_fallback_warned = true;
            warn!(
                "captured spec overlap: outputs could not be read back into page-locked \
                 host memory, so every launch drains the stream to read them before the \
                 next step can overwrite the shared capture buffers. The step is correct \
                 but the loop does not pipeline",
            );
        }
        let event = rt.event_create();
        rt.event_record(&event);

        Ok((
            SpecCapturedOverlapInFlight {
                event,
                outputs,
                readback,
                inputs: inputs.clone(),
                batch_size: inputs.batch_size,
                k: inputs.k,
                drafts_fed,
                replayed: replay_idx.is_some(),
                prev_to_curr: prev_to_curr.to_vec(),
                _keepalives: SpecCapturedKeepalives {
                    _feed_map: feed_map,
                    _tensors: tensors,
                    _eager_inputs: eager_inputs,
                },
            },
            replay_idx.is_some(),
        ))
    }

    /// Await a launched captured-overlap step and read its outputs.
    fn retire_overlap_captured_typed(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        inflight: SpecCapturedOverlapInFlight,
    ) -> Result<(SpecStepOutputs, SpecStepInputs), SpecStepError> {
        let SpecCapturedOverlapInFlight {
            event,
            outputs,
            readback,
            mut inputs,
            batch_size,
            k,
            drafts_fed,
            replayed,
            prev_to_curr,
            _keepalives,
        } = inflight;
        {
            phase!(Phase::ExecGpuWait);
            rt.event_synchronize(&event);
        }
        let mut parsed = {
            phase!(Phase::SpecParseOutput);
            match readback {
                SpecCapturedReadback::Pad(parity) => self.decode_readback(parity, batch_size, k),
                // Already read at launch, before the next replay could overwrite
                // the buffers it came from.
                SpecCapturedReadback::Host(parsed) => parsed.map(|outputs| *outputs),
            }
        }?;
        // The readback constructors leave the captured flag false; the
        // launch's own answer is what the retire reports.
        parsed.replayed_captured = replayed;
        drop(outputs);
        drop(_keepalives);

        // The forward verified the drafts the feed scattered in — the PREVIOUS
        // step's `next_draft`, remapped by `prev_to_curr` — not the stale host
        // `SpecState` in `inputs.draft_tokens`, so the committed tokens must be
        // reconstructed from those.
        if drafts_fed && let Some(prev_nd) = self.prev_overlap_next_draft.take() {
            crate::spec_runtime::feed_verified_drafts(&prev_nd, &prev_to_curr, &mut inputs);
        }
        self.prev_overlap_next_draft = Some(
            parsed
                .next_draft_tokens
                .iter()
                .map(|r| r.iter().copied().collect())
                .collect(),
        );
        Ok((parsed, inputs))
    }

    /// Decode one readback pad into `SpecStepOutputs`.
    fn decode_readback(
        &self,
        parity: usize,
        batch_size: usize,
        k: usize,
    ) -> Result<SpecStepOutputs, SpecStepError> {
        self.readbacks[parity].decode_outputs(batch_size, k)
    }

    /// Await a launched spec-overlap step: synchronize its event, await the
    /// forward, parse `output0/1/2`, and return the parsed outputs plus the
    /// inputs (for `assemble_committed_tokens`). Releases the held keepalives.
    fn retire_overlap_typed(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        inflight: SpecOverlapInFlight,
    ) -> Result<(SpecStepOutputs, SpecStepInputs), SpecStepError> {
        let SpecOverlapInFlight {
            forward,
            event,
            mut inputs,
            batch_size,
            k,
            drafts_fed,
            prev_to_curr,
            _keepalives,
        } = inflight;
        rt.event_synchronize(&event);
        let mut output_map = rt.await_async_results(forward);
        let outputs = parse_spec_outputs(rt, &mut output_map, batch_size, k, k, None)?;
        drop(_keepalives);

        // When the drafts were device-fed, the forward verified the PREVIOUS
        // step's `next_draft` (stored at the prior retire), NOT `inputs.draft_
        // tokens` (the stale host SpecState). `assemble_committed_tokens`
        // reconstructs committed = draft_tokens[0..num_accepted] + bonus, so it
        // must use the drafts that were actually verified, or it commits the
        // wrong accepted tokens. (No-shrink identity mapping: prev row i == curr
        // row i; the general reordered/shrunk case would need a prev->curr remap.)
        if drafts_fed && let Some(prev_nd) = self.prev_overlap_next_draft.take() {
            crate::spec_runtime::feed_verified_drafts(&prev_nd, &prev_to_curr, &mut inputs);
        }
        // Record this step's next_draft as the drafts the NEXT step will verify.
        self.prev_overlap_next_draft = Some(
            outputs
                .next_draft_tokens
                .iter()
                .map(|r| r.iter().copied().collect())
                .collect(),
        );
        Ok((outputs, inputs))
    }

    /// Execute a context step: the fused graph takes a `[B, 0]` draft input
    /// and still returns `next_draft_tokens` `inputs.next_k` wide, the drafts
    /// the next decode step verifies.
    pub(crate) fn execute_context(
        &mut self,
        inputs: &SpecStepInputs,
        batch: &ReadyBatch,
        rt: &mut dyn RuntimeBridge,
        kv_cache: KvSrc<'_>,
    ) -> Result<SpecStepOutputs, SpecStepError> {
        if self.model_handle.is_none() || self.compiled_handle.is_none() {
            return Err(SpecStepError::BackendUnavailable);
        }
        inputs.validate()?;
        let batch_size = inputs.batch_size;
        self.ensure_signal_buffers(rt);
        self.ensure_completion_flag(rt);

        let timing_enabled = spec_timing_enabled();
        let total_start = Instant::now();

        // Per-step OTLP spans (Datadog), gated on the batch's kernel-trace
        // opt-in like the decode path. See `execute_verify`.
        let step_trace = batch
            .sampled
            .then(|| spec_trace::open_step(batch.batch_id, "prefill"));

        let runtime_inputs = RuntimeSpecInputs {
            batch_size,
            draft_width: 0,
            next_draft_width: inputs.next_k,
            draft_tokens: &inputs.draft_tokens,
            sampling: &inputs.sampling,
        };

        let build_start = Instant::now();
        let mut spec_inputs = {
            let _phase = step_trace.as_ref().map(|t| t.phase(SpecPhase::BuildInput));
            phase!(Phase::SpecBuildInput);
            build_spec_input_map(
                self,
                &runtime_inputs,
                batch,
                rt,
                kv_cache,
                0,
                DeviceBacking::Fresh,
            )
            .0
        };
        let build_input = build_start.elapsed();
        let model = self
            .model_handle
            .as_ref()
            .expect("checked model_handle above");

        let execute_start = Instant::now();
        let mut output_map = {
            let _phase = step_trace.as_ref().map(|t| t.phase(SpecPhase::Execute));
            phase!(Phase::SpecExecute);
            self.signal_bitmask_flag(rt);
            rt.execute_model_with(batch.batch_id, model, &mut spec_inputs.map)
        };
        let max_execute = execute_start.elapsed();

        let parse_start = Instant::now();
        let result = {
            let _phase = step_trace.as_ref().map(|t| t.phase(SpecPhase::ParseOutput));
            phase!(Phase::SpecParseOutput);
            parse_spec_outputs(rt, &mut output_map, batch_size, 0, inputs.next_k, None)
        };
        let parse_output = parse_start.elapsed();
        if timing_enabled {
            log_spec_timing(
                "prefill",
                batch_size,
                0,
                build_input,
                max_execute,
                parse_output,
                Duration::ZERO,
                Duration::ZERO,
                Duration::ZERO,
                Duration::ZERO,
                total_start.elapsed(),
            );
        }
        // Stamp the prefill end so the next decode step's `gap_ms` measures
        // only the inter-step host time, not the (much longer) prefill it
        // followed — otherwise prefill interleaving skews the decode gap mean.
        self.last_step_end = Some(Instant::now());
        result
    }
}

pub(crate) fn spec_timing_enabled() -> bool {
    std::env::var_os("MACH_ENGINE_SPEC_TIMING").is_some()
}

pub(crate) fn duration_ms(duration: Duration) -> f64 {
    duration.as_secs_f64() * 1000.0
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn log_spec_timing(
    kind: &'static str,
    batch_size: usize,
    draft_width: usize,
    build_input: Duration,
    max_execute: Duration,
    parse_output: Duration,
    sync_wait: Duration,
    copies: Duration,
    teardown: Duration,
    gap: Duration,
    total: Duration,
) {
    info!(
        target: "engine::spec_timing",
        kind,
        batch_size,
        draft_width,
        build_input_ms = duration_ms(build_input),
        max_execute_ms = duration_ms(max_execute),
        parse_output_ms = duration_ms(parse_output),
        sync_wait_ms = duration_ms(sync_wait),
        copies_ms = duration_ms(copies),
        teardown_ms = duration_ms(teardown),
        gap_ms = duration_ms(gap),
        total_ms = duration_ms(total),
        "MAX speculative step timing",
    );
}

pub(crate) struct RuntimeSpecInputs<'a> {
    pub(crate) batch_size: usize,
    pub(crate) draft_width: usize,
    pub(crate) next_draft_width: usize,
    pub(crate) draft_tokens: &'a SmallVec<[SmallVec<[i64; 4]>; 32]>,
    pub(crate) sampling: &'a SpecSamplingParams,
}

/// Builds a spec input map for `batch` and stages it. `reach_margin` widens
/// every group's baked KV reach past the batch's own (see
/// [`GemmaMtpSpecStepExecutor::capture_for_fed_steps`]). `backing` is
/// [`DeviceBacking::Stable`] for a map a capture keeps and restages, and
/// [`DeviceBacking::Fresh`] for an eager step's map, built per forward.
fn build_spec_input_map(
    executor: &mut GemmaMtpSpecStepExecutor,
    inputs: &RuntimeSpecInputs<'_>,
    batch: &ReadyBatch,
    rt: &mut dyn RuntimeBridge,
    kv_cache: KvSrc<'_>,
    reach_margin: u32,
    backing: DeviceBacking,
) -> (SpecInputMap, Sent) {
    let n_devices = executor.n_devices;
    let layout = executor.slot_layout(n_devices);
    let batch_size = inputs.batch_size;
    let batch_i64 = i64::try_from(batch_size).expect("batch_size fits in i64");
    let draft_width_i64 = i64::try_from(inputs.draft_width).expect("spec draft width fits in i64");

    let mut gpu_tensors: Vec<TensorHandle> = Vec::new();
    let mut i64_buffers: Vec<Vec<i64>> = Vec::new();
    let mut u32_buffers: Vec<Vec<u32>> = Vec::new();
    let mut i32_buffers: Vec<Vec<i32>> = Vec::new();
    let mut f32_buffers: Vec<Vec<f32>> = Vec::new();

    // The device inputs, staged and sent in one go before anything is wired.
    let metas = spec_kv_metadata_at_reach(batch, inputs, kv_cache, reach_margin);
    let staged = spec_staged_inputs(inputs, batch, &metas, n_devices);
    let mut stager = GraphInputStager::for_inputs(rt, "_spec", &staged, backing);
    let sent = stager.send(rt, &staged);

    // Image embeddings and their scatter destinations, replicated on every
    // device (device-major), as the base graph takes them: the shim rejects a
    // device-mismatched input. A step without images wires zero-length ones,
    // which make the graph's scatter a no-op; only a context step carries
    // images, so a captured decode map never refreshes them.
    let hidden_size_i64 = i64::try_from(executor.hidden_size).expect("hidden_size fits i64");
    let vision = batch.vision.as_ref();
    if let Some(vision) = vision {
        assert_eq!(
            vision.hidden as usize, executor.hidden_size,
            "vision hidden size must match the model's hidden size",
        );
        assert_eq!(
            vision.embeddings.len(),
            vision.rows as usize * vision.hidden as usize * 2,
            "vision embedding bytes must be rows * hidden * 2 (bf16)",
        );
        assert_eq!(
            vision.rows as usize,
            vision.image_token_indices.len(),
            "vision rows must equal the scatter-index count",
        );
    }
    let rows = vision.map_or(0, |v| i64::from(v.rows));
    // Pulled host rows are left out of the batch buffer; this map uploads one
    // contiguous buffer, so it assembles them.
    let host_embeddings = vision.map(|v| v.host_embeddings()).unwrap_or_default();
    let image_embeddings_base_idx = gpu_tensors.len();
    for d in 0..n_devices {
        let name = per_device_spec_name("_spec_img_emb", d, n_devices);
        gpu_tensors.push(match vision {
            Some(v) => {
                let tensor = rt.upload_to_gpu_on(
                    &name,
                    &host_embeddings,
                    &[rows, hidden_size_i64],
                    Dtype::Bfloat16,
                    d,
                );
                // Rows a pull landed on the GPU, over the zeros uploaded for them.
                crate::vision_landing::copy_rows(rt, &tensor, &v.device_rows);
                tensor
            }
            None => rt.alloc_gpu_tensor_on(&name, &[0, hidden_size_i64], Dtype::Bfloat16, d),
        });
    }
    let image_token_indices_base_idx = gpu_tensors.len();
    for d in 0..n_devices {
        let name = per_device_spec_name("_spec_img_idx", d, n_devices);
        gpu_tensors.push(match vision {
            Some(v) => rt.upload_to_gpu_on(
                &name,
                as_bytes(&v.image_token_indices),
                &[rows],
                Dtype::Int32,
                d,
            ),
            None => rt.alloc_gpu_tensor_on(&name, &[0], Dtype::Int32, d),
        });
    }

    u32_buffers.push(batch.row_offsets.iter().copied().collect());
    let host_row_offsets_idx = u32_buffers.len() - 1;

    i64_buffers.push(vec![draft_width_i64 + 1]);
    let return_n_logits_idx = i64_buffers.len() - 1;
    // data_parallel_splits = [0, batch]: one split over the whole batch. This
    // is the DATA-parallelism axis (batch splitting), distinct from tensor
    // parallelism — TP shards a layer across devices but keeps a single
    // data-parallel split, so the invariant holds under TP. Mach has no
    // data-parallelism knob, so no config can produce >1 split (an invariant,
    // not a runtime check — see validate_spec_compatibility).
    i64_buffers.push(vec![0, batch_i64]);
    let data_parallel_splits_idx = i64_buffers.len() - 1;
    // batch_context_lengths = [0], as MAX Serve passes it: a chunk's earlier
    // context reaches the graph through each row's `cache_lengths`.
    i32_buffers.push(vec![0]);
    let batch_context_lengths_idx = i32_buffers.len() - 1;

    i64_buffers.push(vec![inputs.sampling.max_k]);
    let max_k_idx = i64_buffers.len() - 1;
    f32_buffers.push(vec![inputs.sampling.min_top_p]);
    let min_top_p_idx = f32_buffers.len() - 1;

    // Grammar bitmask slots (31/32/33). The fused MEF takes a PACKED int32
    // bitmask (one bit per token, LSB-first, set bit = allowed) and unpacks it
    // on-device. The sampleable baseline boots the MEF grammar-unconstrained
    // (all real ids set, lm_head padding ids clear); live per-position masks
    // copy the grammar's packed words, intersected with that baseline.
    // `num_positions = draft_width + 1` matches the graph's
    // `device_bitmask_scratch[:, :draft_tokens.shape[1]+1, :]` slice.
    let num_positions = inputs.draft_width + 1;
    let vocab = executor.vocab_size;
    assert!(
        vocab > 0,
        "vocab_size must be set via set_handles before a spec step"
    );
    let packed_vocab = vocab.div_ceil(32);
    let bitmask_len = batch_size
        .checked_mul(num_positions)
        .and_then(|n| n.checked_mul(packed_vocab))
        .expect("bitmask element count overflows usize");
    let bitmask_shape = [
        batch_i64,
        i64::try_from(num_positions).expect("num_positions fits i64"),
        i64::try_from(packed_vocab).expect("packed_vocab fits i64"),
    ];
    // The sampleable baseline boots the MEF grammar-unconstrained but with
    // lm_head padding ids denied; grammar rows overlay the grammar's packed
    // words. All-set for a model with no padding rows.
    let mut bitmask_buf = executor.sampleable.filled_rows(batch_size * num_positions);
    debug_assert_eq!(bitmask_buf.len(), bitmask_len);
    let bitmask_dirty = refresh_pinned_bitmask(
        &mut bitmask_buf,
        batch.spec_bitmasks.as_deref(),
        batch_size,
        num_positions,
        &executor.sampleable,
        false,
    );
    u32_buffers.push(bitmask_buf);
    let pinned_bitmask_idx = u32_buffers.len() - 1;

    let flag_ptr = executor
        .completion_flag
        .expect("completion flag allocated before build_spec_input_map");
    i64_buffers.push(vec![
        i64::try_from(flag_ptr).expect("flag pointer fits i64"),
        i64::try_from(BITMASK_FLAG_VALUE).expect("flag value fits i64"),
    ]);
    let wait_payload_idx = i64_buffers.len() - 1;

    gpu_tensors.push(rt.alloc_gpu_tensor(
        "_spec_device_bitmask_scratch",
        &bitmask_shape,
        Dtype::Int32,
    ));
    let device_bitmask_idx = gpu_tensors.len() - 1;

    let mut map = rt.create_input_map(executor.graph_input_count());
    if executor.takes_stage_boundary {
        let boundary = executor
            .stage_boundary
            .take()
            .expect("a pipeline stage sets its boundary before every step");
        rt.wire_slot(&mut map, layout.total_slots, &boundary);
        // The map holds the view only while the step runs; the stage keeps
        // the activation itself until its forward is fenced.
        gpu_tensors.push(boundary);
    }
    stager.wire(rt, &mut map, &staged, |id, d| match id {
        SpecInput::Tokens => layout.tokens,
        SpecInput::RowOffsets => layout.device_input_row_offsets,
        SpecInput::DraftTokens => layout.draft_tokens,
        SpecInput::Seed => layout.seed,
        SpecInput::Temperature => layout.temperature,
        SpecInput::TopK => layout.top_k,
        SpecInput::TopP => layout.top_p,
        SpecInput::InThinkingPhase => layout.in_thinking_phase,
        SpecInput::CacheLengths(group) => layout.kv_slot(group, d, 1),
        SpecInput::LookupTable(group) => layout.kv_slot(group, d, 2),
    });
    // Per-device image inputs + signal buffers (device-major: field base
    // + d). At N=1 this is a single wire per field, byte-identical to the
    // pre-TP layout.
    for d in 0..n_devices {
        rt.wire_slot(
            &mut map,
            layout.image_embeddings + d,
            &gpu_tensors[image_embeddings_base_idx + d],
        );
        rt.wire_slot(
            &mut map,
            layout.image_token_indices + d,
            &gpu_tensors[image_token_indices_base_idx + d],
        );
        rt.wire_slot(
            &mut map,
            layout.signal_buffer + d,
            &executor.signal_buffers[d],
        );
    }
    unsafe {
        rt.wire_scalar_slot(
            &mut map,
            layout.host_input_row_offsets,
            u32_buffers[host_row_offsets_idx].as_mut_ptr().cast::<u8>(),
            &[i64::try_from(u32_buffers[host_row_offsets_idx].len()).expect("len fits i64")],
            Dtype::Uint32,
        );
        rt.wire_scalar_slot(
            &mut map,
            layout.return_n_logits,
            i64_buffers[return_n_logits_idx].as_mut_ptr().cast::<u8>(),
            &[1],
            Dtype::Int64,
        );
        rt.wire_scalar_slot(
            &mut map,
            layout.data_parallel_splits,
            i64_buffers[data_parallel_splits_idx]
                .as_mut_ptr()
                .cast::<u8>(),
            &[2],
            Dtype::Int64,
        );
    }

    let shape = staged_shape(batch, kv_cache);
    let kv_group_slots: SmallVec<[SpecKvGroupSlots; 2]> = metas
        .into_iter()
        .enumerate()
        .map(|(group, meta)| {
            wire_kv_group(
                rt,
                &mut map,
                kv_cache,
                batch,
                inputs,
                group,
                &shape,
                meta,
                &layout,
                &mut i64_buffers,
                &mut u32_buffers,
            )
        })
        .collect();

    // batch_context_lengths: replicated per device — every device slot borrows
    // the one shared `[0]` buffer (single wire at N=1).
    for d in 0..n_devices {
        unsafe {
            rt.wire_scalar_slot(
                &mut map,
                layout.batch_context_lengths + d,
                i32_buffers[batch_context_lengths_idx]
                    .as_mut_ptr()
                    .cast::<u8>(),
                &[1],
                Dtype::Int32,
            );
        }
    }
    unsafe {
        rt.wire_scalar_slot(
            &mut map,
            layout.max_k,
            i64_buffers[max_k_idx].as_mut_ptr().cast::<u8>(),
            &[],
            Dtype::Int64,
        );
    }
    unsafe {
        rt.wire_scalar_slot(
            &mut map,
            layout.min_top_p,
            f32_buffers[min_top_p_idx].as_mut_ptr().cast::<u8>(),
            &[],
            Dtype::Float32,
        );
    }
    // Grammar bitmask slots (dev0-only: acceptance runs on the already-reduced
    // logits). The CPU buffers are borrowed by `wire_scalar_slot`; they stay
    // alive in `SpecInputMap` below and no further pushes to
    // `u32_buffers`/`i64_buffers` happen after this point, so the borrowed
    // pointers remain valid until the map drops.
    unsafe {
        rt.wire_scalar_slot(
            &mut map,
            layout.pinned_bitmask,
            u32_buffers[pinned_bitmask_idx].as_mut_ptr().cast::<u8>(),
            &bitmask_shape,
            Dtype::Int32,
        );
        rt.wire_scalar_slot(
            &mut map,
            layout.bitmask_wait_payload,
            i64_buffers[wait_payload_idx].as_mut_ptr().cast::<u8>(),
            &[2],
            Dtype::Int64,
        );
    }
    rt.wire_slot(
        &mut map,
        layout.device_bitmask_scratch,
        &gpu_tensors[device_bitmask_idx],
    );

    let map = SpecInputMap {
        map,
        stager,
        n_devices,
        _gpu_tensors: gpu_tensors,
        i64_buffers,
        u32_buffers,
        _i32_buffers: i32_buffers,
        f32_buffers,
        slots: SpecBufferSlots {
            host_row_offsets_cpu: host_row_offsets_idx,
            max_k_cpu: max_k_idx,
            min_top_p_cpu: min_top_p_idx,
            pinned_bitmask_cpu: pinned_bitmask_idx,
            kv_groups: kv_group_slots,
        },
        bitmask_dirty,
    };
    (map, sent)
}

#[allow(clippy::too_many_arguments)]
fn wire_kv_group(
    rt: &mut dyn RuntimeBridge,
    map: &mut TensorMapHandle,
    kv_cache: KvSrc<'_>,
    batch: &ReadyBatch,
    inputs: &RuntimeSpecInputs<'_>,
    group: usize,
    shape: &SpecShape,
    kv_metadata: SpecKVMetadata,
    layout: &SpecSlotLayout,
    i64_buffers: &mut Vec<Vec<i64>>,
    u32_buffers: &mut Vec<Vec<u32>>,
) -> SpecKvGroupSlots {
    let n_devices = layout.n_devices;

    // Dispatch metadata + max_lengths are replicated across devices; each
    // device's slot borrows the one shared CPU buffer.
    let (target, draft) = spec_group_dispatch(kv_cache, batch, inputs, shape, &kv_metadata, group);
    i64_buffers.push(target);
    let dispatch_idx = i64_buffers.len() - 1;
    i64_buffers.push(draft);
    let draft_dispatch_idx = i64_buffers.len() - 1;
    i64_buffers.push(vec![kv_cache.page_stride(group)]);
    let page_stride_idx = i64_buffers.len() - 1;
    u32_buffers.push(kv_metadata.max_lengths);
    let max_lengths_idx = u32_buffers.len() - 1;
    // The adapter runs one replica, so it has one record to read.
    let split_idx = layout.has_mixed_step_split().then(|| {
        u32_buffers.push(batch.sole_step_mixed_step_split_record().to_vec());
        u32_buffers.len() - 1
    });
    for d in 0..n_devices {
        // KV shard sub-slots (8-wide, group-major/device-minor): 0=kv_blocks,
        // 1=cache_lengths, 2=lookup_table, 3=max_prompt_length,
        // 4=max_cache_length, 5=page_stride, 6=attention_dispatch_metadata,
        // 7=draft_attention_dispatch_metadata. Order confirmed against the
        // compiled MEF's own input-spec sidecar (gen_mef's
        // `*.input-spec.json`), which disagreed with the previously assumed
        // "page_stride second" convention: page_stride is FIFTH per KV group
        // in the fused MTP graph.
        rt.wire_slot(
            map,
            layout.kv_slot(group, d, 0),
            kv_cache.kv_blocks_tensor_on(group, d),
        );
        // MAX #89632 split the old packed `max_lengths [num_steps, 2]` input into
        // two rank-1 `[1]` u32 scalars (`max_prompt_length` / `max_cache_length`)
        // = elements [0] and [1] of the shared buffer. The buffer is owned by the
        // returned `SpecInputMap` (`_u32_buffers`), so the pointers stay valid for
        // the map's lifetime; every device's slot borrows the same buffer.
        let max_prompt_ptr = u32_buffers[max_lengths_idx].as_mut_ptr().cast::<u8>();
        // SAFETY: `max_lengths` always has 2 elements, so element 1 is in bounds.
        let max_cache_ptr = unsafe {
            u32_buffers[max_lengths_idx]
                .as_mut_ptr()
                .add(1)
                .cast::<u8>()
        };
        unsafe {
            rt.wire_scalar_slot(
                map,
                layout.kv_slot(group, d, 3),
                max_prompt_ptr,
                &[1],
                Dtype::Uint32,
            );
            rt.wire_scalar_slot(
                map,
                layout.kv_slot(group, d, 4),
                max_cache_ptr,
                &[1],
                Dtype::Uint32,
            );
            rt.wire_scalar_slot(
                map,
                layout.kv_slot(group, d, 5),
                i64_buffers[page_stride_idx].as_mut_ptr().cast::<u8>(),
                &[1],
                Dtype::Int64,
            );
            rt.wire_scalar_slot(
                map,
                layout.kv_slot(group, d, 6),
                i64_buffers[dispatch_idx].as_mut_ptr().cast::<u8>(),
                &[4],
                Dtype::Int64,
            );
            rt.wire_scalar_slot(
                map,
                layout.kv_slot(group, d, 7),
                i64_buffers[draft_dispatch_idx].as_mut_ptr().cast::<u8>(),
                &[4],
                Dtype::Int64,
            );
            if let Some(split_idx) = split_idx {
                rt.wire_scalar_slot(
                    map,
                    layout.mixed_step_split_slot(group, d),
                    u32_buffers[split_idx].as_mut_ptr().cast::<u8>(),
                    &MIXED_STEP_SPLIT_SHAPE,
                    Dtype::Uint32,
                );
            }
        }
    }

    SpecKvGroupSlots {
        max_lengths_cpu: max_lengths_idx,
        target_dispatch_cpu: dispatch_idx,
        draft_dispatch_cpu: draft_dispatch_idx,
    }
}

pub(crate) struct SpecKVMetadata<'a> {
    pub(crate) cache_lengths: Vec<u32>,
    /// Borrowed from the batch: at a long `--max-length` a group's table is
    /// megabytes, and most callers only upload a slice of it.
    pub(crate) lookup_table: Cow<'a, [u32]>,
    pub(crate) lut_width: usize,
    pub(crate) max_lengths: Vec<u32>,
    pub(crate) target_width: usize,
    pub(crate) absolute_max_cache_len: u32,
}

pub(crate) fn make_spec_kv_metadata<'a>(
    batch: &'a ReadyBatch,
    inputs: &RuntimeSpecInputs<'_>,
    kv_cache: KvSrc<'_>,
    group: usize,
) -> SpecKVMetadata<'a> {
    // The fused MTP graph verifies the current target token plus draft tokens,
    // so its target-attention window is wider than a normal 1-token decode
    // step. Build KV metadata for that speculative window: max_lengths and
    // dispatch metadata must cover the verified tokens, and the lookup table
    // (LUT: logical KV page -> physical page) needs the same padding convention
    // the MAX paged-attention kernels expect. Called once per KV group so the
    // lookup table (below) is drawn from `group`'s own allocation class.
    let target_width = batch
        .sequences
        .iter()
        .map(|seq| seq.active_tokens.len() + inputs.draft_width)
        .max()
        .unwrap_or(1)
        .max(1);
    let next_draft_width = inputs.next_draft_width;

    // cache_lengths are per-sequence (`cached_token_count`), so they are
    // identical across allocation classes — a windowed group's valid-KV length
    // equals the full group's (the SWA kernel derives the window from absolute
    // positions). Class 0 is therefore correct for every group; assert the
    // invariance so a future per-class divergence trips here instead of
    // silently feeding one class's bounds to another's kernel.
    debug_assert!(
        batch
            .kv_inputs
            .classes
            .iter()
            .all(|c| c.cache_lengths == batch.kv_inputs.class0().cache_lengths),
        "spec cache_lengths must be class-invariant (per-sequence-derived)",
    );
    let cache_lengths: Vec<u32> = batch
        .kv_inputs
        .class0()
        .cache_lengths
        .iter()
        .copied()
        .collect();
    let absolute_max_cache_len =
        spec_absolute_max_cache_len(batch, inputs.draft_width, next_draft_width);

    // Use the KV cache's fixed `effective_lut_width`, not a per-batch width: a
    // variable LUT shape can't be replayed (capture bakes in input shapes). The
    // width is uniform across groups (the widest class), matching the fused
    // MEF's per-group LUT input shape; only the entries differ per group.
    //
    // Pages are drawn from `group`'s own leaf: each leaf has its own page-id
    // space over its arena view, so another leaf's page ids would index the
    // wrong pages. Short sequences pad with the leaf's null page (the kernel's
    // SIMD populate path dereferences padding entries; MAX #88155).
    let lut_width = kv_cache.effective_lut_width();
    // Each group is its own leaf with its own table, built by the manager
    // from the request's pages for that leaf (its null page as padding).
    // Nothing is derived from a class or copied from group 0.
    assert!(
        batch.is_unified_kv(),
        "an adapter over the unified cache needs the batch's KV step inputs",
    );
    let class = &batch.kv_inputs.classes[group];
    assert_eq!(class.lut_width, lut_width, "one LUT width for every group");
    let lookup_table = Cow::Borrowed(class.lookup_table.as_slice());

    SpecKVMetadata {
        cache_lengths,
        lookup_table,
        lut_width,
        max_lengths: vec![
            u32::try_from(target_width).expect("target width fits u32"),
            absolute_max_cache_len,
        ],
        target_width,
        absolute_max_cache_len,
    }
}

/// Every group's [`make_spec_kv_metadata`] at the reach the KV layer stages
/// for the batch's aligned shape: `batch_size` rows of the verify window over
/// a prefix that reaches the batch's own bound plus `reach_margin`. The bound
/// and `max_lengths` a capture bakes come from that one record, not from a
/// patch over the batch's.
fn spec_kv_metadata_at_reach<'a>(
    batch: &'a ReadyBatch,
    inputs: &RuntimeSpecInputs<'_>,
    kv_cache: KvSrc<'_>,
    reach_margin: u32,
) -> Vec<SpecKVMetadata<'a>> {
    let metas: Vec<SpecKVMetadata> = (0..GEMMA_MTP_KV_GROUPS)
        .map(|group| make_spec_kv_metadata(batch, inputs, kv_cache, group))
        .collect();
    // The adapter adds the fed reach itself; a cache that adds drafts or a
    // fed margin of its own would bake the bound past the reach the replay
    // gate compares against.
    let cache = kv_cache.unified().cache();
    debug_assert!(
        cache.attention().is_some_and(|a| a.drafts.is_none()) && cache.fed_margin() == 0,
        "set_unified_kv refuses a cache that adds drafts or a fed margin",
    );
    // The window and bound are per row, so every group's agree.
    let query_width = u32::try_from(metas[0].target_width).expect("target width fits u32");
    let prefix = (metas[0].absolute_max_cache_len - query_width)
        .checked_add(reach_margin)
        .expect("reach plus margin fits u32");
    let aligned = cache.aligned_row_records(inputs.batch_size, query_width, prefix);
    metas
        .into_iter()
        .map(|meta| SpecKVMetadata {
            max_lengths: aligned.max_lengths.to_vec(),
            absolute_max_cache_len: aligned.max_lengths[1],
            ..meta
        })
        .collect()
}

/// The `absolute_max_cache_len` the fused spec graph bakes for `batch`: the
/// widest row's KV reach (cached + active + draft verify width) plus the next
/// draft width. Shared by [`make_spec_kv_metadata`] and the replay reach gate
/// so the baked bound and the gate's view of it cannot drift.
pub(crate) fn spec_absolute_max_cache_len(
    batch: &ReadyBatch,
    draft_width: usize,
    next_draft_width: usize,
) -> u32 {
    // Zip semantics: a cache-lengths vector shorter than the batch covers
    // only the rows it has entries for.
    let rows = 0..batch
        .sequences
        .len()
        .min(batch.kv_inputs.class0().cache_lengths.len());
    spec_absolute_max_cache_len_over(batch, rows, draft_width, next_draft_width)
}

/// [`spec_absolute_max_cache_len`] over `rows` only: the reach a DP export
/// stages for the one replica that owns them. The block adapter's replay gate
/// and every replica record compute their bounds through this one rule, so
/// the bound a capture bakes and the bound a replay is admitted against can
/// cover exactly the same rows.
pub(crate) fn spec_absolute_max_cache_len_over(
    batch: &ReadyBatch,
    rows: Range<usize>,
    draft_width: usize,
    next_draft_width: usize,
) -> u32 {
    let target_width = batch.sequences[rows.clone()]
        .iter()
        .map(|seq| seq.active_tokens.len() + draft_width)
        .max()
        .unwrap_or(1)
        .max(1);
    let max_cached_len = batch.sequences[rows.clone()]
        .iter()
        .zip(batch.kv_inputs.class0().cache_lengths[rows].iter())
        .map(|(seq, &cache_len)| {
            usize::try_from(cache_len).expect("cache length fits usize")
                + seq.active_tokens.len()
                + draft_width
        })
        .max()
        .unwrap_or(target_width);
    u32::try_from(max_cached_len + next_draft_width).expect("spec max cache length fits u32")
}

/// The reach a step fed by the step in flight adds past the host's lengths:
/// its predecessor commits up to `k + 1` tokens the host has not counted yet.
/// The overlap replay gate and an overlapping engine's captures both add it,
/// so a capture built at its run's last length covers every fed step its key
/// admits. A capture whose build length `MACH_SPEC_CAPTURE_MAX_CACHE_LEN` or
/// the KV pool clamped sends the steps past that length eager, by design.
pub(crate) fn fed_reach_margin(draft_width: usize) -> u32 {
    u32::try_from(draft_width + 1).expect("draft width fits u32")
}

#[cfg(test)]
fn padded_lut_cols(cols: usize) -> usize {
    cols.div_ceil(8) * 8 + LUT_TAIL_PAD
}

/// The shape `batch` captures and replays under at `batch_size` rows: each
/// group's fan-out is the `NumPartitions` its staged dispatch record carries,
/// read through the group's own schema; the fused graph's dispatch records
/// stage the same count ([`spec_dispatch_record`]). MUST match the warmup
/// capture's shape, else every decode step misses the captured graph and
/// falls back to eager. `None` when the batch does not carry one record per
/// KV group of the cache, which no capture covers.
///
/// Shared with Qwen MTP, which this adapter serves too: a per-model copy
/// could drift from this one.
pub(crate) fn spec_capture_key(
    batch: &ReadyBatch,
    batch_size: usize,
    kv: KvSrc<'_>,
) -> Option<SpecShape> {
    spec_capture_key_for(kv, &batch.kv_inputs.per_group_dispatch_metadata, batch_size)
}

/// [`spec_capture_key`] from dispatch records alone, for a batch whose records
/// were re-derived at another size rather than stamped by the scheduler.
pub(crate) fn spec_capture_key_for(
    kv: KvSrc<'_>,
    per_group_dispatch_metadata: &[engine_core::kv_manager::DispatchFields],
    batch_size: usize,
) -> Option<SpecShape> {
    let cache = kv.unified().cache();
    let attention = cache.attention()?;
    if attention.groups.len() != per_group_dispatch_metadata.len() {
        return None;
    }
    // A record too short for its schema's slot keys no shape, so the step
    // runs eager instead of panicking.
    Some(SpecShape {
        rows: batch_size,
        partitions: attention
            .groups
            .iter()
            .zip(per_group_dispatch_metadata)
            .map(|(group, record)| {
                engine_kv::try_staged_num_partitions(record, &group.dispatch_metadata)
                    .map(|count| count.max(1))
            })
            .collect::<Option<_>>()?,
    })
}

/// The step shape a staging builds its dispatch records from: the same read
/// the replay lookup keys on, so the count a graph is keyed by is the count
/// it stages. A batch that keys no shape replays nothing, so it only ever
/// stages eager: each group then stages the count its own record carries, or
/// a single-CTA launch (one partition, legal at every length) for a group
/// whose record is missing or too short for its schema.
fn staged_shape(batch: &ReadyBatch, kv: KvSrc<'_>) -> SpecShape {
    spec_capture_key(batch, batch.batch_size(), kv).unwrap_or_else(|| {
        let records = &batch.kv_inputs.per_group_dispatch_metadata;
        SpecShape {
            rows: batch.batch_size(),
            partitions: (0..GEMMA_MTP_KV_GROUPS)
                .map(|group| {
                    records
                        .get(group)
                        .and_then(|record| {
                            engine_kv::try_staged_num_partitions(record, &group_schema(kv, group))
                        })
                        .map_or(1, |count| count.max(1))
                })
                .collect(),
        }
    })
}

/// Group `group`'s dispatch schema; the boot refuses a cache without one, so
/// the split-K layout stands in only for a cache that never booted.
fn group_schema(kv: KvSrc<'_>, group: usize) -> engine_core::DispatchMetadataSchema {
    kv.unified()
        .cache()
        .attention()
        .and_then(|attention| attention.groups.get(group))
        .map_or_else(engine_core::DispatchMetadataSchema::split_k, |g| {
            g.dispatch_metadata.clone()
        })
}

/// Whether the fused graph's dispatch records can be built in `schema`'s
/// field order: [`spec_dispatch_record`] knows these four fields only.
fn spec_dispatch_schema_supported(schema: &engine_core::DispatchMetadataSchema) -> bool {
    use engine_core::DispatchMetadataField::{
        BatchSize, MaxCacheValidLen, NumPartitions, QMaxSeqLen,
    };
    schema.fields.iter().all(|field| {
        matches!(
            field,
            BatchSize | QMaxSeqLen | NumPartitions | MaxCacheValidLen
        )
    })
}

/// One group's dispatch record for the fused graph, in the group's schema
/// order: `rows` rows of `width` queries, the split-K count `partitions` the
/// step's shape keys on, and the reach `valid` the graph bakes.
fn spec_dispatch_record(
    schema: &engine_core::DispatchMetadataSchema,
    rows: usize,
    width: usize,
    partitions: usize,
    valid: u32,
) -> Vec<i64> {
    use engine_core::DispatchMetadataField::{
        BatchSize, MaxCacheValidLen, NumPartitions, QMaxSeqLen,
    };
    let to_i64 = |v: usize| i64::try_from(v).expect("a dispatch field fits i64");
    schema
        .fields
        .iter()
        .map(|field| match field {
            BatchSize => to_i64(rows),
            QMaxSeqLen => to_i64(width),
            NumPartitions => to_i64(partitions),
            MaxCacheValidLen => i64::from(valid),
            other => panic!("the boot refuses a dispatch schema with {other:?}"),
        })
        .collect()
}

/// The target and draft dispatch records of group `group` for a step of
/// `shape`: the verify window at the batch's rows, and the next drafts at
/// the step's rows, both at the reach `kv_metadata` bakes.
fn spec_group_dispatch(
    kv: KvSrc<'_>,
    batch: &ReadyBatch,
    inputs: &RuntimeSpecInputs<'_>,
    shape: &SpecShape,
    kv_metadata: &SpecKVMetadata<'_>,
    group: usize,
) -> (Vec<i64>, Vec<i64>) {
    let schema = &group_schema(kv, group);
    let partitions = shape.partitions[group];
    let valid = kv_metadata.absolute_max_cache_len;
    (
        spec_dispatch_record(
            schema,
            batch.batch_size(),
            kv_metadata.target_width,
            partitions,
            valid,
        ),
        spec_dispatch_record(
            schema,
            inputs.batch_size,
            inputs.next_draft_width,
            partitions,
            valid,
        ),
    )
}

/// Enqueue the three output tensors into `pad` and return whether every copy
/// was page-locked and enqueued. `false` sends retire to the blocking read.
fn enqueue_readback(
    rt: &mut dyn RuntimeBridge,
    pad: &mut SpecReadback,
    outputs: &SpecPrevOutputs,
) -> bool {
    let targets: [(&TensorHandle, &mut SpecReadbackSlot); 3] = [
        (&outputs.num_accepted, &mut pad.num_accepted),
        (&outputs.next_tokens, &mut pad.next_tokens),
        (&outputs.next_draft, &mut pad.next_draft),
    ];
    for (tensor, slot) in targets {
        let elems = rt.tensor_num_elements(tensor);
        let dtype = rt.tensor_dtype(tensor);
        let Some(width) = dtype_width(dtype) else {
            return false;
        };
        if !slot.ensure_capacity(rt, elems * width) {
            return false;
        }
        slot.record(dtype, elems);
        let Some(pad) = slot.pad.as_ref() else {
            return false;
        };
        if !rt.copy_tensor_to_host_pad_async(tensor, pad) {
            return false;
        }
    }
    true
}

/// Stage how a launched step's outputs will reach the host.
///
/// The page-locked pad is the pipelined path: the copies ride the compute stream
/// right behind the step's own work, so retire only waits on the event. When the
/// pad is unavailable the outputs are read HERE, before the caller returns and
/// the next step is launched — the buffers they live in belong to the capture,
/// not to the step, and the next replay of the same key overwrites them.
pub(crate) fn stage_readback(
    rt: &mut dyn RuntimeBridge,
    pad: &mut SpecReadback,
    parity: usize,
    outputs: &SpecPrevOutputs,
    batch_size: usize,
    k: usize,
    late: Option<&GrammarMaskGate>,
) -> SpecCapturedReadback {
    if enqueue_readback(rt, pad, outputs) {
        return SpecCapturedReadback::Pad(parity);
    }
    if let Some(late) = late {
        late.abandon();
    }
    SpecCapturedReadback::Host(blocking_read_outputs(rt, outputs, batch_size, k).map(Box::new))
}

fn decode_slot(slot: &SpecReadbackSlot) -> Result<Vec<i64>, SpecStepError> {
    decode_i64_like(slot.bytes(), slot.dtype, slot.elems)
}

/// A step's outputs from its three readback vectors: `batch_size` rows of
/// accepted drafts, committed tokens and next drafts, the last `next_k` wide.
fn assemble_outputs(
    accepted: Vec<i64>,
    next_tokens: Vec<i64>,
    next_draft: &[i64],
    batch_size: usize,
    k: usize,
    next_k: usize,
) -> Result<SpecStepOutputs, SpecStepError> {
    let outputs = SpecStepOutputs {
        num_accepted: accepted
            .into_iter()
            .take(batch_size)
            .map(|v| u32::try_from(v).unwrap_or(u32::MAX))
            .collect(),
        next_tokens: next_tokens.into_iter().take(batch_size).collect(),
        next_draft_tokens: next_draft
            .chunks(next_k.max(1))
            .take(batch_size)
            .map(|row| row.iter().take(next_k).copied().collect())
            .collect(),
        next_draft_scores: None,
        verify_lengths: None,
        replayed_captured: false,
    };
    outputs.validate(batch_size, k, next_k)?;
    Ok(outputs)
}

/// Read a step's outputs with the ordinary blocking copies. Only reached when
/// the page-locked readback was unavailable.
fn blocking_read_outputs(
    rt: &mut dyn RuntimeBridge,
    outputs: &SpecPrevOutputs,
    batch_size: usize,
    k: usize,
) -> Result<SpecStepOutputs, SpecStepError> {
    let next_draft = copy_i64_like(rt, &outputs.next_draft)?;
    assemble_outputs(
        copy_i64_like(rt, &outputs.num_accepted)?,
        copy_i64_like(rt, &outputs.next_tokens)?,
        &next_draft,
        batch_size,
        k,
        k,
    )
}

/// Reads the outputs of a step that verified `k` drafts per row and proposed
/// `next_k`. A context step (`k == 0`) verified nothing, so it reads no
/// accepted counts.
pub(crate) fn parse_spec_outputs(
    rt: &mut dyn RuntimeBridge,
    output_map: &mut TensorMapHandle,
    batch_size: usize,
    k: usize,
    next_k: usize,
    timing: Option<&mut Option<(Duration, Duration)>>,
) -> Result<SpecStepOutputs, SpecStepError> {
    let num_accepted_tensor =
        (k > 0).then(|| rt.get_tensor_from_map(output_map, OUTPUT_NUM_ACCEPTED));
    let next_tokens_tensor = rt.get_tensor_from_map(output_map, OUTPUT_NEXT_TOKENS);
    let next_draft_tensor = rt.get_tensor_from_map(output_map, OUTPUT_NEXT_DRAFT_TOKENS);
    if num_accepted_tensor
        .as_ref()
        .is_some_and(TensorHandle::is_null)
        || next_tokens_tensor.is_null()
        || next_draft_tensor.is_null()
    {
        return Err(SpecStepError::BackendUnavailable);
    }

    dump_target_logits(rt, output_map, u8::from(k > 0));

    // The first D2H copy blocks until the graph finishes; it measures GPU
    // wait, not copy cost. The remaining copies measure actual host work.
    let sync_start = Instant::now();
    let next_tokens_raw = copy_i64_like(rt, &next_tokens_tensor)?;
    let sync_wait = sync_start.elapsed();
    let copies_start = Instant::now();
    let accepted_raw = match &num_accepted_tensor {
        Some(tensor) => copy_i64_like(rt, tensor)?,
        None => vec![0; batch_size],
    };
    let next_draft_raw = copy_i64_like(rt, &next_draft_tensor)?;
    if let Some(slot) = timing {
        *slot = Some((sync_wait, copies_start.elapsed()));
    }

    assemble_outputs(
        accepted_raw,
        next_tokens_raw,
        &next_draft_raw,
        batch_size,
        k,
        next_k,
    )
}

/// A synchronously replayed step's readback: the pads its outputs land in and
/// the event those copies fire at.
///
/// One of each is enough — the step waits for its own copies before it
/// returns, so nothing of its is still in flight when the next begins. The
/// event is created on first use, and re-recorded every step after.
///
/// Both live on device 0: the pads are allocated there, the event is created
/// and recorded there, and a replayed model's outputs live there too — one
/// stream, so recording the event after the copies is enough to order them.
pub(crate) struct SpecSyncReadback {
    pad: SpecReadback,
    event: Option<DeviceEventToken>,
    /// Whether the blocking fallback has been reported: a run that silently
    /// reads blocking looks like a slow step with no reason on the log.
    warned: bool,
}

impl SpecSyncReadback {
    pub(crate) fn new() -> Self {
        Self {
            pad: SpecReadback::new(),
            event: None,
            warned: false,
        }
    }
}

/// Reads a replayed verify step's outputs with the three copies enqueued
/// before the host waits.
///
/// Reading them blocking after the launch costs two host round trips on the
/// step's trailing edge: the first copy waits for the graph, and the two that
/// follow it are issued only once it has. Enqueued instead, the copies ride
/// the compute stream behind the graph and the step waits once, on an event
/// recorded after them, leaving only the decode of the pads as host work.
///
/// A `k == 0` step verifies nothing and runs eager, reading through
/// [`parse_spec_outputs`].
pub(crate) fn parse_replayed_outputs(
    rt: &mut dyn RuntimeBridge,
    sync: &mut SpecSyncReadback,
    output_map: &mut TensorMapHandle,
    batch_size: usize,
    k: usize,
    next_k: usize,
) -> Result<SpecStepOutputs, SpecStepError> {
    // Unreachable from `execute_step` today (replays only k>0); kept so a k=0
    // replay reads like the eager step.
    debug_assert!(k > 0, "a replayed step verified no drafts");
    if k == 0 {
        return parse_spec_outputs(rt, output_map, batch_size, k, next_k, None);
    }
    let num_accepted = rt.get_tensor_from_map(output_map, OUTPUT_NUM_ACCEPTED);
    let next_tokens = rt.get_tensor_from_map(output_map, OUTPUT_NEXT_TOKENS);
    let next_draft = rt.get_tensor_from_map(output_map, OUTPUT_NEXT_DRAFT_TOKENS);
    if num_accepted.is_null() || next_tokens.is_null() || next_draft.is_null() {
        return Err(SpecStepError::BackendUnavailable);
    }
    dump_target_logits(rt, output_map, 1);
    let outputs = SpecPrevOutputs {
        num_accepted,
        next_tokens,
        next_draft,
        next_draft_scores: None,
        _map: None,
    };
    read_replayed_outputs(rt, sync, &outputs, batch_size, k, next_k)
}

/// [`parse_replayed_outputs`] for an executor that resolved the replayed
/// graph's output handles once, at capture: the replay rewrites those buffers
/// in place, so the same handles serve every step.
pub(crate) fn read_replayed_outputs(
    rt: &mut dyn RuntimeBridge,
    sync: &mut SpecSyncReadback,
    outputs: &SpecPrevOutputs,
    batch_size: usize,
    k: usize,
    next_k: usize,
) -> Result<SpecStepOutputs, SpecStepError> {
    if enqueue_readback(rt, &mut sync.pad, outputs) {
        let event = sync.event.get_or_insert_with(|| rt.event_create());
        rt.event_record(event);
        rt.event_synchronize(event);
        return sync.pad.parse_outputs(batch_size, k, next_k);
    }
    // No page-locked pad: the blocking read, as a step that cannot enqueue
    // one has always taken. It also drains any copy `enqueue_readback` managed
    // to submit before it failed, so the pads are free for the next step.
    if !sync.warned {
        sync.warned = true;
        warn!(
            "a synchronous spec replay could not enqueue its output copies: reading them \
             blocking, so every step's trailing edge waits on three device reads"
        );
    }
    let next_draft = copy_i64_like(rt, &outputs.next_draft)?;
    assemble_outputs(
        copy_i64_like(rt, &outputs.num_accepted)?,
        copy_i64_like(rt, &outputs.next_tokens)?,
        &next_draft,
        batch_size,
        k,
        next_k,
    )
}

impl RuntimeSpecStepExecutor for GemmaMtpSpecStepExecutor {
    fn prompt_rows(_: &engine_core::ModelParams) -> PromptRows {
        PromptRows::Taken
    }

    fn supports_overlap() -> bool {
        true
    }

    fn release_weight_pages(&self) -> usize {
        self.weight_loaders
            .iter()
            .map(WeightLoader::release_all_pages)
            .sum()
    }

    fn overlap_capable(&self) -> bool {
        self.model_handle.is_some() && self.compiled_handle.is_some()
    }

    fn set_handles(
        &mut self,
        compiled: CompiledModelHandle,
        model: ModelHandle,
        vocab_size: usize,
        sampleable_vocab: usize,
        hidden_size: usize,
        n_devices: usize,
    ) {
        Self::set_handles(
            self,
            compiled,
            model,
            vocab_size,
            sampleable_vocab,
            hidden_size,
            n_devices,
        );
    }

    fn replay_boot_probe(
        &mut self,
        inputs: &SpecStepInputs,
        batch: &ReadyBatch,
        rt: &mut dyn RuntimeBridge,
    ) -> Result<SpecStepOutputs, SpecStepError> {
        let unified = self
            .unified
            .clone()
            .ok_or(SpecStepError::BackendUnavailable)?;
        let kv = KvSrc::new(&unified);
        self.execute_verify::<true>(inputs, batch, rt, kv)
    }

    fn execute_step(
        &mut self,
        inputs: &SpecStepInputs,
        batch: &ReadyBatch,
        rt: &mut dyn RuntimeBridge,
    ) -> Result<SpecStepOutputs, SpecStepError> {
        let unified = self
            .unified
            .clone()
            .ok_or(SpecStepError::BackendUnavailable)?;
        let kv = KvSrc::new(&unified);
        if inputs.k == 0 {
            self.execute_context(inputs, batch, rt, kv)
        } else {
            self.execute_verify::<false>(inputs, batch, rt, kv)
        }
    }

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
        let unified = self
            .unified
            .clone()
            .ok_or(SpecStepError::BackendUnavailable)?;
        let kv_cache = KvSrc::new(&unified);
        // The in-place feed is loaded exactly when graph capture is on, and it
        // is the only feed a replay can take, so its presence selects the path.
        if let Some(feed) = helpers.spec_realize_inplace {
            let prev = prev.and_then(<dyn Any + Send>::downcast_ref::<SpecCapturedOverlapInFlight>);
            return self
                .launch_overlap_captured_typed(
                    inputs,
                    batch,
                    rt,
                    kv_cache,
                    feed,
                    prev,
                    prev_to_curr,
                )
                .map(|(inflight, replayed)| (Box::new(inflight) as Box<dyn Any + Send>, replayed));
        }
        let prev = prev.and_then(<dyn Any + Send>::downcast_ref::<SpecOverlapInFlight>);
        self.launch_overlap_typed(inputs, batch, rt, kv_cache, helpers, prev, prev_to_curr)
            .map(|inflight| (Box::new(inflight) as Box<dyn Any + Send>, false))
    }

    fn retire_overlap(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        inflight: Box<dyn Any + Send>,
    ) -> Result<(SpecStepOutputs, SpecStepInputs), SpecStepError> {
        // Retiring another adapter's state would await a forward this one never
        // launched, so it is refused rather than guessed at.
        let inflight = match inflight.downcast::<SpecCapturedOverlapInFlight>() {
            Ok(captured) => return self.retire_overlap_captured_typed(rt, *captured),
            Err(other) => other,
        };
        let inflight = inflight
            .downcast::<SpecOverlapInFlight>()
            .map_err(|_| SpecStepError::BackendUnavailable)?;
        self.retire_overlap_typed(rt, *inflight)
    }

    fn warmup_spec_capture(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        batch: &ReadyBatch,
        k: usize,
    ) -> WarmupCapture {
        let Some(unified) = self.unified.clone() else {
            return WarmupCapture::Refused;
        };
        let kv = KvSrc::new(&unified);
        Self::warmup_spec_capture(self, rt, kv, batch, k)
    }

    /// Refuses a cache the fused graph's records cannot be staged over: one
    /// without attention dispatch records, one that adds a drafts reach or a
    /// fed margin the adapter adds itself, or a group schema
    /// [`spec_dispatch_record`] cannot lay out.
    fn set_unified_kv(&mut self, kv: UnifiedKv) -> bool {
        let Some(attention) = kv.cache().attention() else {
            warn!("Gemma MTP needs a cache that builds attention dispatch records");
            return false;
        };
        if attention.drafts.is_some()
            || kv.cache().fed_margin() != 0
            || !attention
                .groups
                .iter()
                .all(|group| spec_dispatch_schema_supported(&group.dispatch_metadata))
        {
            warn!("Gemma MTP cannot stage its dispatch records over this cache's schema");
            return false;
        }
        self.unified = Some(kv);
        true
    }

    fn spec_captured_count(&self) -> usize {
        Self::spec_captured_count(self)
    }
}

#[cfg(test)]
mod tests {
    use std::{
        ffi::c_void,
        sync::{
            Arc,
            atomic::{AtomicUsize, Ordering},
        },
    };

    use engine_core::{ready_batch::SequenceInfo, request::RequestId, test_util::FakeBridge};
    use smallvec::smallvec;

    use super::*;

    /// A captured retire that fails does so only after the step's event
    /// synchronized: the scheduler frees the abandoned rows' pages once it
    /// returns.
    #[test]
    fn a_failed_captured_retire_comes_after_the_sync() {
        let mut rt = engine_core::test_util::FakeBridge::new().with_execute_recording();
        let mut exec = GemmaMtpSpecStepExecutor::new_unavailable();
        let event = rt.event_create();
        rt.event_record(&event);
        let state = SpecCapturedOverlapInFlight {
            event,
            outputs: SpecPrevOutputs {
                num_accepted: TensorHandle::default(),
                next_tokens: TensorHandle::default(),
                next_draft: TensorHandle::default(),
                next_draft_scores: None,
                _map: None,
            },
            readback: SpecCapturedReadback::Host(Err(SpecStepError::BackendUnavailable)),
            inputs: SpecStepInputs {
                batch_size: 1,
                k: 2,
                next_k: 2,
                draft_tokens: smallvec![smallvec![0, 0]],
                sampling: GemmaMtpSpecStepExecutor::sampling_params_from_batch(
                    &ReadyBatch::default(),
                ),
                per_row: None,
            },
            batch_size: 1,
            k: 2,
            drafts_fed: false,
            replayed: false,
            prev_to_curr: Vec::new(),
            _keepalives: SpecCapturedKeepalives {
                _feed_map: None,
                _tensors: Vec::new(),
                _eager_inputs: None,
            },
        };
        assert!(exec.retire_overlap(&mut rt, Box::new(state)).is_err());
        assert_eq!(rt.execution_order(), ["record", "synchronize"]);
    }

    /// A test pad is a plain heap allocation. The token's free thunk drops it
    /// and bumps the shared counter, so a test can assert the release ran
    /// without a global (tests run in parallel).
    struct TestPad {
        bytes: Vec<u8>,
        freed: Arc<AtomicUsize>,
    }

    unsafe fn test_pad_free(ptr: *mut c_void) {
        // SAFETY: `ptr` came from `Box::into_raw` in `alloc_host_pad` below.
        let pad = unsafe { Box::from_raw(ptr.cast::<TestPad>()) };
        pad.freed.fetch_add(1, Ordering::Relaxed);
    }

    /// Bridge for the readback-slot tests: scriptable pad allocation and copy,
    /// everything else unreachable so an unexpected call is loud.
    #[derive(Default)]
    struct ReadbackBridge {
        alloc_ok: bool,
        copy_ok: bool,
        allocs: Vec<usize>,
        freed: Arc<AtomicUsize>,
    }

    impl RuntimeBridge for ReadbackBridge {
        fn target_checkpoint_identity(&self) -> engine_core::CheckpointIdentity {
            engine_core::CheckpointIdentity::Unrecorded
        }

        fn alloc_host_pad(&mut self, len: usize, _device_index: usize) -> Option<HostPadToken> {
            if !self.alloc_ok {
                return None;
            }
            self.allocs.push(len);
            let mut pad = Box::new(TestPad {
                bytes: vec![0_u8; len],
                freed: Arc::clone(&self.freed),
            });
            // The heap buffer is independent of where the box lives, so moving
            // the box into `into_raw` leaves `host` valid.
            let host = pad.bytes.as_mut_ptr();
            let raw = Box::into_raw(pad).cast::<c_void>();
            // SAFETY: `host` addresses `len` live bytes owned by the boxed
            // `TestPad` that `test_pad_free` drops exactly once.
            Some(unsafe { HostPadToken::new(raw, host, len, test_pad_free) })
        }

        fn copy_tensor_to_host_pad_async(&mut self, _: &TensorHandle, _: &HostPadToken) -> bool {
            self.copy_ok
        }

        fn alloc_gpu_tensor(&mut self, _: &str, _: &[i64], _: Dtype) -> TensorHandle {
            unimplemented!("not exercised by the readback-slot tests")
        }
        fn create_view(&self, _: &TensorHandle, _: &[i64], _: Dtype) -> TensorHandle {
            unimplemented!("not exercised by the readback-slot tests")
        }
        fn create_view_at(&self, _: &TensorHandle, _: usize, _: &[i64], _: Dtype) -> TensorHandle {
            unimplemented!("create_view_at: not exercised by this fake")
        }
        fn zero_tensor_range(&mut self, _: &TensorHandle, _: usize, _: usize) {
            unimplemented!("not exercised by the readback-slot tests")
        }
        fn copy_tensor_range(
            &mut self,
            _: &TensorHandle,
            _: usize,
            _: &TensorHandle,
            _: usize,
            _: usize,
        ) {
            unimplemented!("copy_tensor_range: not exercised by the readback-slot tests")
        }
        fn copy_to_tensor(&mut self, _: &TensorHandle, _: &[u8]) {
            unimplemented!("not exercised by the readback-slot tests")
        }
        fn create_input_map(&mut self, _: usize) -> TensorMapHandle {
            unimplemented!("not exercised by the readback-slot tests")
        }
        fn wire_slot(&mut self, _: &mut TensorMapHandle, _: usize, _: &TensorHandle) {
            unimplemented!("not exercised by the readback-slot tests")
        }
        fn execute_model(&mut self, _: u64, _: &mut TensorMapHandle) -> TensorMapHandle {
            unimplemented!("not exercised by the readback-slot tests")
        }
        fn replay_graph(&mut self, _: u64, _: u64, _: &mut TensorMapHandle) {
            unimplemented!("not exercised by the readback-slot tests")
        }
        fn get_tensor_from_map(&mut self, _: &mut TensorMapHandle, _: &str) -> TensorHandle {
            unimplemented!("not exercised by the readback-slot tests")
        }
        fn copy_tensor_to_host(&mut self, _: &TensorHandle) -> TensorHandle {
            unimplemented!("not exercised by the readback-slot tests")
        }
        fn tensor_dtype(&self, _: &TensorHandle) -> Dtype {
            Dtype::Int64
        }
        fn tensor_num_elements(&self, _: &TensorHandle) -> usize {
            8
        }
        unsafe fn tensor_data(&self, _: &TensorHandle) -> *const u8 {
            unimplemented!("not exercised by the readback-slot tests")
        }
        fn load_mef(&mut self, _: &str) -> CompiledModelHandle {
            unimplemented!("not exercised by the readback-slot tests")
        }
        fn init_mef(&mut self, _: &CompiledModelHandle) -> ModelHandle {
            unimplemented!("not exercised by the readback-slot tests")
        }
        fn gpu_sm_count(&self) -> usize {
            unimplemented!("not exercised by the readback-slot tests")
        }
        fn free_gpu_memory_bytes(&self) -> usize {
            unimplemented!("not exercised by the readback-slot tests")
        }
        fn upload_to_gpu(&mut self, _: &str, _: &[u8], _: &[i64], _: Dtype) -> TensorHandle {
            unimplemented!("not exercised by the readback-slot tests")
        }
        unsafe fn wire_scalar_slot(
            &mut self,
            _: &mut TensorMapHandle,
            _: usize,
            _: *mut u8,
            _: &[i64],
            _: Dtype,
        ) {
            unimplemented!("not exercised by the readback-slot tests")
        }
        fn execute_model_with(
            &mut self,
            _: u64,
            _: &ModelHandle,
            _: &mut TensorMapHandle,
        ) -> TensorMapHandle {
            unimplemented!("not exercised by the readback-slot tests")
        }
        fn capture_graph(&mut self, _: u64, _: u64, _: &mut TensorMapHandle) -> TensorMapHandle {
            unimplemented!("not exercised by the readback-slot tests")
        }
        unsafe fn init_mef_with_weights(
            &mut self,
            _: &CompiledModelHandle,
            _: &[&str],
            _: &[*const u8],
        ) -> ModelHandle {
            unimplemented!("not exercised by the readback-slot tests")
        }
    }

    /// The pipelined arm: every slot wraps a pad and the copies are enqueued,
    /// so retire reads the pads instead of draining the stream at launch.
    #[test]
    fn staged_readback_rides_the_pads_when_the_copies_enqueue() {
        let mut rt = ReadbackBridge {
            alloc_ok: true,
            copy_ok: true,
            ..ReadbackBridge::default()
        };
        let outputs = SpecPrevOutputs {
            num_accepted: TensorHandle::test_sentinel(1),
            next_tokens: TensorHandle::test_sentinel(2),
            next_draft: TensorHandle::test_sentinel(3),
            next_draft_scores: None,
            _map: None,
        };
        let mut pad = SpecReadback::new();

        let staged = stage_readback(&mut rt, &mut pad, 1, &outputs, 1, 1, None);

        assert!(matches!(staged, SpecCapturedReadback::Pad(1)));
        // One pad per output, each rounded up from 8 elems * 8 bytes.
        assert_eq!(rt.allocs, vec![64, 64, 64]);
        assert_eq!(pad.num_accepted.elems, 8);
        assert_eq!(pad.num_accepted.dtype, Dtype::Int64);
    }

    /// A refused copy must send the step to the blocking read even though the
    /// pads themselves allocated fine.
    #[test]
    fn staged_readback_falls_back_when_the_copy_is_refused() {
        let mut rt = ReadbackBridge {
            alloc_ok: true,
            copy_ok: false,
            ..ReadbackBridge::default()
        };
        let outputs = SpecPrevOutputs {
            num_accepted: TensorHandle::test_sentinel(1),
            next_tokens: TensorHandle::test_sentinel(2),
            next_draft: TensorHandle::test_sentinel(3),
            next_draft_scores: None,
            _map: None,
        };
        let mut pad = SpecReadback::new();

        assert!(!enqueue_readback(&mut rt, &mut pad, &outputs));
    }

    #[test]
    fn readback_slot_allocates_a_power_of_two_pad() {
        let mut rt = ReadbackBridge {
            alloc_ok: true,
            ..ReadbackBridge::default()
        };
        let mut slot = SpecReadbackSlot::new();
        assert!(slot.ensure_capacity(&mut rt, 100));
        assert_eq!(rt.allocs, vec![128]);
        assert!(slot.ensure_capacity(&mut rt, 64));
        assert_eq!(rt.allocs, vec![128]);
    }

    #[test]
    fn readback_slot_regrows_and_releases_the_old_pad() {
        let mut rt = ReadbackBridge {
            alloc_ok: true,
            ..ReadbackBridge::default()
        };
        let freed = Arc::clone(&rt.freed);
        let mut slot = SpecReadbackSlot::new();
        assert!(slot.ensure_capacity(&mut rt, 64));
        assert_eq!(freed.load(Ordering::Relaxed), 0);

        assert!(slot.ensure_capacity(&mut rt, 4096));
        assert_eq!(rt.allocs, vec![64, 4096]);
        // The grow must drop the old token, or the pages are never returned.
        assert_eq!(freed.load(Ordering::Relaxed), 1);

        drop(slot);
        assert_eq!(freed.load(Ordering::Relaxed), 2);
    }

    #[test]
    fn readback_slot_keeps_the_old_pad_when_a_grow_fails() {
        let mut rt = ReadbackBridge {
            alloc_ok: true,
            ..ReadbackBridge::default()
        };
        let freed = Arc::clone(&rt.freed);
        let mut slot = SpecReadbackSlot::new();
        assert!(slot.ensure_capacity(&mut rt, 64));

        rt.alloc_ok = false;
        assert!(!slot.ensure_capacity(&mut rt, 4096));
        assert_eq!(freed.load(Ordering::Relaxed), 0);
        assert!(slot.ensure_capacity(&mut rt, 64));
    }

    /// Without a page-locked pad the outputs must be read while the launching
    /// step still owns the buffers. Two consecutive replays of one capture key
    /// write into the same `CapturedSpec::output_map`, so a blocking copy left
    /// for retire is stream-ordered behind `launch(N+1)` and returns N+1's
    /// outputs as N's.
    #[test]
    fn blocking_readback_reads_at_launch_not_after_the_next_replay() {
        use engine_core::test_util::{FakeBridge as CoreFakeBridge, FakeTensorMeta};

        // `FakeBridge` has no pinned-host allocator, so the pad is refused and
        // `stage_readback` takes the blocking arm — the case under test.
        let mut rt = CoreFakeBridge::new();
        // One row, one draft token: all three outputs are single-element.
        let (batch_size, k) = (1, 1);
        let outputs = SpecPrevOutputs {
            num_accepted: TensorHandle::test_sentinel(1),
            next_tokens: TensorHandle::test_sentinel(2),
            next_draft: TensorHandle::test_sentinel(3),
            next_draft_scores: None,
            _map: None,
        };
        let write_step = |rt: &CoreFakeBridge, accepted: i64, token: i64, draft: i64| {
            for (id, value) in [(1, accepted), (2, token), (3, draft)] {
                rt.set_tensor_meta(
                    id,
                    FakeTensorMeta {
                        dtype: Dtype::Int64,
                        num_elements: 1,
                        data: value.to_ne_bytes().to_vec(),
                    },
                );
            }
        };

        write_step(&rt, 1, 111, 222);
        let mut pad = SpecReadback::new();
        let staged = stage_readback(&mut rt, &mut pad, 0, &outputs, batch_size, k, None);

        // All three outputs were taken while staging, not left for retire.
        assert_eq!(rt.copy_tensor_to_host_calls(), 3);

        // The next replay of the same key overwrites the shared output buffers.
        write_step(&rt, 0, 333, 444);

        let SpecCapturedReadback::Host(parsed) = staged else {
            panic!("no page-lock primitive, so the pad must have been refused");
        };
        let parsed = parsed.expect("single-element outputs decode");
        assert_eq!(&parsed.num_accepted[..], [1]);
        assert_eq!(&parsed.next_tokens[..], [111]);
        assert_eq!(&parsed.next_draft_tokens[0][..], [222]);
        // And retiring read nothing back off the device.
        assert_eq!(rt.copy_tensor_to_host_calls(), 3);
    }

    #[test]
    fn readback_slot_reports_unavailable_when_the_backend_cannot_allocate_a_pad() {
        let mut rt = ReadbackBridge::default();
        let mut slot = SpecReadbackSlot::new();
        assert!(!slot.ensure_capacity(&mut rt, 64));
        assert!(slot.bytes().is_empty());
        assert!(rt.allocs.is_empty());
    }

    fn decode_batch_for_spec_metadata() -> ReadyBatch {
        let mut batch = ReadyBatch::default();
        batch.sequences = smallvec![
            SequenceInfo {
                id: RequestId(1),
                active_tokens: smallvec![10],
                cached_token_count: 127,
                page_ids: smallvec![0, 1],
                is_prefilling: false,
                token_mask: None,
                images: smallvec![],
                ..Default::default()
            },
            SequenceInfo {
                id: RequestId(2),
                active_tokens: smallvec![20],
                cached_token_count: 130,
                page_ids: smallvec![2, 3],
                is_prefilling: false,
                token_mask: None,
                images: smallvec![],
                ..Default::default()
            },
        ];
        batch.tokens = smallvec![10, 20];
        batch.row_offsets = smallvec![0, 1, 2];
        batch.kv_inputs.class0_mut().cache_lengths = smallvec![127, 130];
        batch.kv_inputs.class0_mut().lut_width = 2;
        batch.kv_inputs.class0_mut().lookup_table = vec![0, 1, 2, 3].into();
        batch.kv_inputs.class0_mut().max_lengths = smallvec![1, 131];
        batch.kv_inputs.per_group_dispatch_metadata =
            smallvec![smallvec![2, 1, 1, 131], smallvec![2, 1, 1, 131],];
        batch
    }

    #[test]
    fn gemma_mtp_schema_constants_match_current_fused_mef_contract() {
        assert_eq!(GEMMA_MTP_KV_GROUPS, 2);
        assert_eq!(GEMMA_MTP_KV_SLOTS_PER_GROUP, 8);
        assert_eq!(OUTPUT_NUM_ACCEPTED, "output0");
        assert_eq!(OUTPUT_NEXT_TOKENS, "output1");
        assert_eq!(OUTPUT_NEXT_DRAFT_TOKENS, "output2");
    }

    #[test]
    fn the_split_record_widens_each_kv_shard_by_its_last_slot() {
        // The frozen arities of an export without the record: 36 at one
        // device, 56 at TP2.
        for (nd, old_arity) in [(1usize, 36usize), (2, 56)] {
            let old = SpecSlotLayout::with_mixed_step_split(
                nd,
                GEMMA_MTP_KV_GROUPS,
                MixedStepSplitInputs::Absent,
            );
            let new = SpecSlotLayout::with_mixed_step_split(
                nd,
                GEMMA_MTP_KV_GROUPS,
                MixedStepSplitInputs::Split,
            );
            assert_eq!(old.total_slots, old_arity);
            assert_eq!(new.kv_group_start[0], old.kv_group_start[0]);
            // A record slot before a field shifts that field's slot.
            let groups = GEMMA_MTP_KV_GROUPS;
            assert_eq!(new.total_slots, old.total_slots + groups * nd);
            assert_eq!(
                new.kv_group_start[1],
                old.kv_group_start[1] + nd,
                "group 1 starts after group 0's records",
            );
            assert_eq!(
                new.batch_context_lengths,
                old.batch_context_lengths + groups * nd
            );
            assert_eq!(new.draft_tokens, old.draft_tokens + groups * nd);
            assert_eq!(
                new.device_bitmask_scratch,
                old.device_bitmask_scratch + groups * nd
            );
            // The record sits past each shard's dispatch metadata.
            for g in 0..groups {
                for d in 0..nd {
                    assert_eq!(new.mixed_step_split_slot(g, d), new.kv_slot(g, d, 7) + 1,);
                }
            }
            let last = new.mixed_step_split_slot(groups - 1, nd - 1);
            assert_eq!(last + 1, new.batch_context_lengths);
            assert_eq!(new.signal_buffer, old.signal_buffer);
        }
    }

    #[test]
    fn gemma_mtp_adapter_config_rejects_unsupported_shapes() {
        assert!(validate_gemma_mtp_adapter_config(2, 3).is_ok());
        assert!(validate_gemma_mtp_adapter_config(1, 3).is_err());
        assert!(validate_gemma_mtp_adapter_config(2, 0).is_err());
    }

    #[test]
    fn spec_graph_input_check_accepts_matching_layout() {
        // Exact arity + non-zero signal-buffer size → ok, at both device counts.
        for nd in [1usize, 2] {
            let l = SpecSlotLayout::with_mixed_step_split(
                nd,
                GEMMA_MTP_KV_GROUPS,
                MixedStepSplitInputs::Absent,
            );
            assert!(
                check_spec_graph_inputs(
                    l.total_slots,
                    SPEC_SIGNAL_BYTES as u64,
                    l.total_slots,
                    l.signal_buffer,
                )
                .is_ok()
            );
        }
    }

    #[test]
    fn spec_graph_input_check_accepts_non_default_signal_size() {
        // The MEF is the source of truth for the signal-buffer size (the executor
        // sizes its buffer from it), so a size != SPEC_SIGNAL_BYTES is no longer a
        // drift error — only the arity must match.
        let l = SpecSlotLayout::with_mixed_step_split(
            1,
            GEMMA_MTP_KV_GROUPS,
            MixedStepSplitInputs::Absent,
        );
        assert!(
            check_spec_graph_inputs(
                l.total_slots,
                SPEC_SIGNAL_BYTES as u64 + 1,
                l.total_slots,
                l.signal_buffer,
            )
            .is_ok()
        );
        assert!(
            check_spec_graph_inputs(l.total_slots, 293_650_448, l.total_slots, l.signal_buffer)
                .is_ok()
        );
    }

    #[test]
    fn spec_graph_input_check_rejects_drift() {
        // Wrong input arity → ABI drift. A single-device MEF (36) fails the TP2
        // expectation (56) and vice-versa.
        let l1 = SpecSlotLayout::with_mixed_step_split(
            1,
            GEMMA_MTP_KV_GROUPS,
            MixedStepSplitInputs::Absent,
        );
        let l2 = SpecSlotLayout::with_mixed_step_split(
            2,
            GEMMA_MTP_KV_GROUPS,
            MixedStepSplitInputs::Absent,
        );
        assert!(
            check_spec_graph_inputs(
                l1.total_slots - 1,
                SPEC_SIGNAL_BYTES as u64,
                l1.total_slots,
                l1.signal_buffer,
            )
            .is_err()
        );
        assert!(
            check_spec_graph_inputs(
                l1.total_slots,
                SPEC_SIGNAL_BYTES as u64,
                l2.total_slots,
                l2.signal_buffer,
            )
            .is_err()
        );
    }

    #[test]
    fn spec_graph_input_check_rejects_zero_signal_size() {
        // Right arity but a zero signal size cannot be a real signal input.
        let l = SpecSlotLayout::with_mixed_step_split(
            1,
            GEMMA_MTP_KV_GROUPS,
            MixedStepSplitInputs::Absent,
        );
        assert!(check_spec_graph_inputs(l.total_slots, 0, l.total_slots, l.signal_buffer).is_err());
    }

    #[test]
    fn spec_slot_layout_single_device_matches_pre_tp_abi() {
        // At N=1 the layout is the pre-TP 36-slot single-device ABI — a
        // regression guard pinning the exact slot indices.
        let l = SpecSlotLayout::with_mixed_step_split(
            1,
            GEMMA_MTP_KV_GROUPS,
            MixedStepSplitInputs::Absent,
        );
        assert_eq!(l.total_slots, 36);
        assert_eq!(l.tokens, 0);
        assert_eq!(l.image_embeddings, 1);
        assert_eq!(l.image_token_indices, 2);
        assert_eq!(l.device_input_row_offsets, 3);
        assert_eq!(l.host_input_row_offsets, 4);
        assert_eq!(l.return_n_logits, 5);
        assert_eq!(l.data_parallel_splits, 6);
        assert_eq!(l.signal_buffer, 7);
        assert_eq!(l.kv_group_start[0], 8);
        assert_eq!(l.kv_group_start[1], 16);
        assert_eq!(l.batch_context_lengths, 24);
        assert_eq!(l.draft_tokens, 25);
        assert_eq!(l.in_thinking_phase, 32);
        assert_eq!(l.pinned_bitmask, 33);
        assert_eq!(l.bitmask_wait_payload, 34);
        assert_eq!(l.device_bitmask_scratch, 35);
    }

    #[test]
    fn spec_slot_layout_tp2_matches_exported_mef() {
        // The exported TP2 fused MTP MEF declares 56 device-major inputs; this
        // pins the exact layout the mach adapter wires against it.
        let l = SpecSlotLayout::with_mixed_step_split(
            2,
            GEMMA_MTP_KV_GROUPS,
            MixedStepSplitInputs::Absent,
        );
        assert_eq!(l.total_slots, 56);
        assert_eq!(l.tokens, 0);
        assert_eq!(l.image_embeddings, 1); // dev0=1, dev1=2
        assert_eq!(l.image_token_indices, 3); // dev0=3, dev1=4
        assert_eq!(l.device_input_row_offsets, 5);
        assert_eq!(l.host_input_row_offsets, 6);
        assert_eq!(l.return_n_logits, 7);
        assert_eq!(l.data_parallel_splits, 8);
        assert_eq!(l.signal_buffer, 9); // dev0=9, dev1=10
        // KV region: group-major, device-minor, 8 slots/shard.
        assert_eq!(l.kv_slot(0, 0, 0), 11); // sliding dev0
        assert_eq!(l.kv_slot(0, 1, 0), 19); // sliding dev1
        assert_eq!(l.kv_slot(1, 0, 0), 27); // global dev0
        assert_eq!(l.kv_slot(1, 1, 0), 35); // global dev1
        assert_eq!(l.batch_context_lengths, 43); // dev0=43, dev1=44
        assert_eq!(l.draft_tokens, 45);
        assert_eq!(l.seed, 46);
        assert_eq!(l.in_thinking_phase, 52);
        assert_eq!(l.pinned_bitmask, 53);
        assert_eq!(l.bitmask_wait_payload, 54);
        assert_eq!(l.device_bitmask_scratch, 55);
    }

    #[test]
    fn padded_lut_cols_matches_pipeline_padding_rule() {
        assert_eq!(padded_lut_cols(1), 24);
        assert_eq!(padded_lut_cols(8), 24);
        assert_eq!(padded_lut_cols(9), 32);
    }

    /// Retains a capture of `shape` at two drafts with empty (null) maps,
    /// baked to `bound` — enough to exercise the shape-indexed replay lookup
    /// without a live graph.
    fn fake_capture(exec: &mut GemmaMtpSpecStepExecutor, shape: SpecShape, bound: u32) {
        let graph = exec
            .captured_specs
            .mint_graph_key(GEMMA_MTP_CAPTURE_KEY_TAG);
        exec.captured_specs.insert(
            SpecUnitKey {
                shape,
                reach: bound,
                k: 2,
            },
            graph,
            fake_captured_spec(),
        );
    }

    fn shape(rows: usize, partitions: [usize; 2]) -> SpecShape {
        SpecShape {
            rows,
            partitions: partitions.into_iter().collect(),
        }
    }

    /// A cache of two paged groups whose dispatch records follow `schema`.
    fn two_group_kv(schema: &engine_core::DispatchMetadataSchema) -> UnifiedKv {
        let config = engine_core::Config {
            max_batch_size: 32,
            max_seq_len: 8192,
            ..engine_core::Config::default()
        };
        let group = engine_core::KVCacheConfig {
            num_layers: 2,
            num_kv_heads: 4,
            head_dim: 32,
            dispatch_metadata: schema.clone(),
            ..Default::default()
        };
        let model = engine_core::ModelParams {
            kv_cache_configs: smallvec![group.clone(), group],
            page_size: 16,
            ..engine_core::ModelParams::default()
        };
        crate::kv_leaves::test_models::unified_for(&config, &model, 256 << 20).0
    }

    fn split_k_kv() -> UnifiedKv {
        two_group_kv(&engine_core::DispatchMetadataSchema::split_k())
    }

    fn fake_captured_spec() -> CapturedSpec {
        CapturedSpec {
            persistent_map: SpecInputMap {
                map: TensorMapHandle::null(),
                stager: GraphInputStager::for_inputs(
                    &mut FakeBridge::new(),
                    "_spec",
                    &[],
                    DeviceBacking::Stable,
                ),
                n_devices: 1,
                _gpu_tensors: Vec::new(),
                i64_buffers: Vec::new(),
                u32_buffers: Vec::new(),
                _i32_buffers: Vec::new(),
                f32_buffers: Vec::new(),
                slots: SpecBufferSlots {
                    host_row_offsets_cpu: 0,
                    max_k_cpu: 0,
                    min_top_p_cpu: 0,
                    pinned_bitmask_cpu: 0,
                    kv_groups: SmallVec::new(),
                },
                bitmask_dirty: false,
            },
            output_map: TensorMapHandle::null(),
        }
    }

    /// A decode batch whose only key-relevant state is `batch_size` and the
    /// per-group `num_partitions` (dispatch-metadata slot 2).
    fn decode_batch_with_np(batch_size: usize, np: [i64; 2]) -> ReadyBatch {
        let bs = i64::try_from(batch_size).unwrap();
        let mut batch = ReadyBatch::default();
        batch.kv_inputs.per_group_dispatch_metadata =
            smallvec![smallvec![bs, 1, np[0], 1], smallvec![bs, 1, np[1], 1]];
        batch
    }

    /// A `SpecInputMap` whose feed destinations are staged on a fake: tokens
    /// `[1]`, drafts `[2]`, and group `g`'s cache lengths `[10 + g]` on every
    /// device, so a destination list can be checked by bytes and device.
    fn spec_input_map_with_staged_feed(
        rt: &mut FakeBridge,
        n_devices: usize,
        kv_groups: usize,
    ) -> (SpecInputMap, Sent) {
        let all: Vec<usize> = (0..n_devices).collect();
        let lengths: Vec<u32> = (10..).take(kv_groups).collect();
        let mut inputs = vec![
            Input::new(SpecInput::Tokens, &[0], &[1_i64][..]),
            Input::new(SpecInput::DraftTokens, &[0], &[2_i64][..]),
        ];
        for g in 0..kv_groups {
            inputs.push(Input::new(
                SpecInput::CacheLengths(g),
                &all,
                &lengths[g..=g],
            ));
        }
        let mut map = fake_captured_spec().persistent_map;
        map.stager = GraphInputStager::for_inputs(rt, "_spec", &inputs, DeviceBacking::Stable);
        map.n_devices = n_devices;
        let sent = map.stager.send(rt, &inputs);
        for i in &inputs {
            for &d in &i.devices {
                let _ = map.stager.view(rt, i.id, d);
            }
        }
        map.slots.kv_groups = (0..kv_groups)
            .map(|_| SpecKvGroupSlots {
                max_lengths_cpu: 0,
                target_dispatch_cpu: 0,
                draft_dispatch_cpu: 0,
            })
            .collect();
        (map, sent)
    }

    #[test]
    fn feed_destinations_match_the_helper_graph_input_order() {
        // `spec_realize_inplace` wires positionally: tokens, drafts, then
        // `cache_lengths` group-major and device-minor. Getting the order wrong
        // scatters a bonus token into a cache-length buffer, which is silent.
        let mut rt = FakeBridge::new().with_devices(2);
        let (map, sent) = spec_input_map_with_staged_feed(&mut rt, 2, 2);
        let dests = map.feed_destinations(2, &sent);
        assert_eq!(dests.len(), 2 + 2 * 2);
        let got: Vec<(Vec<u8>, usize)> = dests
            .iter()
            .map(|t| {
                let root = rt.view_root(t).unwrap().0;
                let device = rt
                    .alloc_calls()
                    .iter()
                    .find(|a| a.id == root)
                    .unwrap()
                    .device_index;
                (rt.device_bytes(t), device)
            })
            .collect();
        let want = vec![
            (1_i64.to_ne_bytes().to_vec(), 0),
            (2_i64.to_ne_bytes().to_vec(), 0),
            (10_u32.to_ne_bytes().to_vec(), 0),
            (10_u32.to_ne_bytes().to_vec(), 1),
            (11_u32.to_ne_bytes().to_vec(), 0),
            (11_u32.to_ne_bytes().to_vec(), 1),
        ];
        assert_eq!(got, want);
        // Single-device serving drops the replicas, not the token/draft slots.
        let mut rt = FakeBridge::new();
        let (tp1, sent) = spec_input_map_with_staged_feed(&mut rt, 1, 2);
        assert_eq!(tp1.feed_destinations(1, &sent).len(), 2 + 2);
    }

    #[test]
    fn readback_decode_widens_every_output_dtype() {
        let i32s: Vec<u8> = [1_i32, -2, 3]
            .iter()
            .flat_map(|v| v.to_ne_bytes())
            .collect();
        assert_eq!(
            decode_i64_like(&i32s, Dtype::Int32, 3).unwrap(),
            vec![1, -2, 3]
        );

        let u32s: Vec<u8> = [1_u32, 2, 3].iter().flat_map(|v| v.to_ne_bytes()).collect();
        assert_eq!(
            decode_i64_like(&u32s, Dtype::Uint32, 3).unwrap(),
            vec![1, 2, 3]
        );

        let i64s: Vec<u8> = [7_i64, 8, 9].iter().flat_map(|v| v.to_ne_bytes()).collect();
        assert_eq!(
            decode_i64_like(&i64s, Dtype::Int64, 3).unwrap(),
            vec![7, 8, 9]
        );

        // A dtype the fused graph never emits reads as "cannot decode" rather
        // than as reinterpreted bytes, which sends retire to the blocking read.
        assert!(decode_i64_like(&i64s, Dtype::Float32, 3).is_err());
    }

    #[test]
    fn spec_capture_key_reads_the_staged_partition_counts() {
        // The drift bug the fix targets: warmup and replay must derive the SAME
        // key for a low-batch `[2,2]` step.
        let kv = split_k_kv();
        let batch = decode_batch_with_np(2, [2, 2]);
        assert_eq!(
            spec_capture_key(&batch, 2, KvSrc::new(&kv)),
            Some(shape(2, [2, 2]))
        );
        // A record staging 0 keys and stages one partition, as main did.
        let zero = decode_batch_with_np(2, [0, 2]);
        assert_eq!(
            spec_capture_key(&zero, 2, KvSrc::new(&kv)),
            Some(shape(2, [1, 2]))
        );
        assert_eq!(
            staged_shape(&zero, KvSrc::new(&kv)).partitions,
            [1, 2].into_iter().collect()
        );
    }

    /// A record too short for its schema's slot keys no shape and stages a
    /// single-CTA launch for its group, so the step runs eager instead of
    /// panicking the engine thread.
    #[test]
    fn a_record_shorter_than_its_schema_keys_no_shape_and_stages_eager() {
        let kv = split_k_kv();
        let mut batch = decode_batch_with_np(2, [4, 2]);
        batch.kv_inputs.per_group_dispatch_metadata[1].truncate(2);
        assert_eq!(spec_capture_key(&batch, 2, KvSrc::new(&kv)), None);
        assert_eq!(
            staged_shape(&batch, KvSrc::new(&kv)).partitions,
            [4, 1].into_iter().collect()
        );
    }

    /// A batch without one dispatch record per KV group keys no shape, so its
    /// step runs eager rather than failing.
    #[test]
    fn a_batch_without_a_record_per_group_keys_no_shape() {
        let kv = split_k_kv();
        let mut batch = decode_batch_with_np(2, [2, 2]);
        batch.kv_inputs.per_group_dispatch_metadata.pop();
        assert_eq!(spec_capture_key(&batch, 2, KvSrc::new(&kv)), None);
        let exec = GemmaMtpSpecStepExecutor::new_unavailable();
        assert_eq!(
            spec_capture_key(&batch, 2, KvSrc::new(&kv))
                .and_then(|shape| exec.replay_index(&batch, 2, shape, 100)),
            None
        );
    }

    /// The key reads each group's count from the slot its schema declares,
    /// and the fused graph's dispatch record stages that count in that same
    /// slot, so the key and the staged bytes agree under any field order.
    #[test]
    fn spec_capture_key_reads_the_count_where_the_schema_stages_it() {
        use engine_core::DispatchMetadataField::{
            BatchSize, MaxCacheValidLen, NumPartitions, QMaxSeqLen,
        };
        let kv = two_group_kv(&engine_core::DispatchMetadataSchema {
            fields: smallvec![NumPartitions, BatchSize, QMaxSeqLen, MaxCacheValidLen],
            ..engine_core::DispatchMetadataSchema::split_k()
        });
        let mut batch = ReadyBatch::default();
        batch.kv_inputs.per_group_dispatch_metadata =
            smallvec![smallvec![4, 2, 1, 900], smallvec![8, 2, 1, 900]];
        let key = spec_capture_key(&batch, 2, KvSrc::new(&kv)).expect("one record per group");
        assert_eq!(key, shape(2, [4, 8]));
        let meta = SpecKVMetadata {
            cache_lengths: vec![800, 800],
            lookup_table: Cow::Owned(Vec::new()),
            lut_width: 0,
            max_lengths: vec![4, 900],
            target_width: 4,
            absolute_max_cache_len: 900,
        };
        let drafts: SmallVec<[SmallVec<[i64; 4]>; 32]> = smallvec![smallvec![1, 2, 3]; 2];
        let sampling = GemmaMtpSpecStepExecutor::sampling_params_from_batch(&batch);
        let inputs = RuntimeSpecInputs {
            batch_size: 2,
            draft_width: 3,
            next_draft_width: 3,
            draft_tokens: &drafts,
            sampling: &sampling,
        };
        batch.sequences = smallvec![SequenceInfo::default(); 2];
        for group in 0..2 {
            let np = i64::try_from(key.partitions[group]).expect("fits");
            assert_eq!(
                spec_group_dispatch(KvSrc::new(&kv), &batch, &inputs, &key, &meta, group),
                (vec![np, 2, 4, 900], vec![np, 2, 3, 900]),
                "group {group} stages the keyed count in its schema's slot"
            );
        }
    }

    #[test]
    fn the_spec_capture_key_cannot_tell_a_widened_row_apart() {
        use engine_core::{RequestId, SequenceInfo};

        let kv = split_k_kv();
        let mut narrow = decode_batch_with_np(2, [2, 2]);
        narrow.sequences.push(SequenceInfo {
            id: RequestId(1),
            active_tokens: smallvec![7_i64],
            ..Default::default()
        });
        let mut widened = narrow.clone();
        widened.sequences[0].active_tokens.push(8);

        assert_eq!(
            spec_capture_key(&narrow, 2, KvSrc::new(&kv)),
            spec_capture_key(&widened, 2, KvSrc::new(&kv)),
            "the key is width-blind; only the scheduler's veto keeps the two apart",
        );
    }

    #[test]
    fn low_batch_step_selects_replay_hit_over_eager() {
        let kv = split_k_kv();
        let mut exec = GemmaMtpSpecStepExecutor::new_unavailable();
        // Warmup captures the low-batch buckets at the shadow's `[2,2]` np.
        for b in 1..=4 {
            fake_capture(&mut exec, shape(b, [2, 2]), u32::MAX);
        }
        assert_eq!(exec.spec_captured_count(), 4);

        // A batch-2 `[2,2]` decode step hits a captured entry (replay), not eager.
        let step = decode_batch_with_np(2, [2, 2]);
        let key = spec_capture_key(&step, 2, KvSrc::new(&kv)).expect("keyed");
        assert_eq!(exec.replay_index(&step, 2, key, 100), Some(1));

        // The old single-shape `(16,[1,1])` key the pre-fix warmup captured would
        // miss every real decode step and fall back to eager.
        assert_eq!(exec.replay_index(&step, 2, shape(16, [1, 1]), 100), None);
    }

    /// The capture key ignores width and `k`, so a mixed batch or a narrower mixed step runs eager.
    #[test]
    fn replay_needs_a_width_one_decode_batch_at_the_captured_k() {
        use engine_core::{RequestId, SequenceInfo};

        let kv = split_k_kv();
        let src = KvSrc::new(&kv);
        let mut exec = GemmaMtpSpecStepExecutor::new_unavailable();
        let mut step = decode_batch_with_np(2, [1, 1]);
        step.sequences = (1..=2)
            .map(|id| SequenceInfo {
                id: RequestId(id),
                active_tokens: smallvec![7],
                ..Default::default()
            })
            .collect();
        let key = spec_capture_key(&step, 2, src).expect("keyed");
        fake_capture(&mut exec, key.clone(), u32::MAX);

        assert_eq!(exec.replay_index(&step, 2, key.clone(), 100), Some(0));
        assert_eq!(
            exec.replay_index(&step, 1, key.clone(), 100),
            None,
            "narrower k"
        );
        let mut mixed = step.clone();
        mixed.sequences[1].is_prefilling = true;
        mixed.sequences[1].active_tokens = smallvec![5, 6, 7];
        assert_eq!(
            spec_capture_key(&mixed, 2, src),
            Some(key.clone()),
            "the key cannot tell"
        );
        assert_eq!(exec.replay_index(&mixed, 2, key, 100), None, "mixed batch");
    }

    #[test]
    fn replay_gates_on_built_bound() {
        let mut exec = GemmaMtpSpecStepExecutor::new_unavailable();
        let key = shape(8, [1, 1]);
        fake_capture(&mut exec, key.clone(), 16384);

        // Reach at or under the baked bound replays; past it falls back eager
        // even though the key matches (the graph would attend over a short
        // window).
        let step = decode_batch_with_np(8, [1, 1]);
        assert_eq!(exec.replay_index(&step, 2, key.clone(), 16384), Some(0));
        assert_eq!(exec.replay_index(&step, 2, key.clone(), 16385), None);
        // The dedupe lookup stays key-only: warmup must not re-capture the key.
        assert_eq!(exec.captured_index(&key), Some(0));
    }

    #[test]
    fn overlap_reach_adds_one_step_margin_to_baked_formula() {
        let batch = decode_batch_for_spec_metadata();
        let k = 3;
        let baked = spec_absolute_max_cache_len(&batch, k, k);
        // Only the overlap gate adds the one-committed-step (`k + 1`)
        // staleness margin; the sync gate uses the unmargined formula, so a
        // batch cached exactly at the capture cap still replays there.
        assert_eq!(
            GemmaMtpSpecStepExecutor::overlap_replay_reach(&batch, k),
            baked + u32::try_from(k + 1).unwrap()
        );
        // The helper matches what make_spec_kv_metadata bakes (137 for this
        // fixture) so the gate and the graph cannot drift.
        assert_eq!(baked, 137);
    }

    #[test]
    fn unconstrained_step_resets_stale_grammar_mask() {
        let (batch_size, num_positions, packed_vocab) = (2, 4, 3);
        let mut buf = vec![!0_u32; batch_size * num_positions * packed_vocab];
        let masks: Vec<Vec<Option<Vec<u32>>>> = vec![
            vec![Some(vec![0b1010]), None, None, None],
            vec![None, None, None, None],
        ];

        let dirty = refresh_pinned_bitmask(
            &mut buf,
            Some(&masks),
            batch_size,
            num_positions,
            &SampleableMask::new(packed_vocab * 32, packed_vocab * 32),
            false,
        );
        assert!(dirty);
        assert_eq!(buf[0], 0b1010);
        assert_eq!(&buf[1..3], &[0, 0], "fail-closed pad past the mask words");
        assert!(buf[3..].iter().all(|w| *w == !0_u32));

        // An unconstrained batch replaying on the same captured buffer must not
        // inherit the previous batch's constraints.
        let dirty = refresh_pinned_bitmask(
            &mut buf,
            None,
            batch_size,
            num_positions,
            &SampleableMask::new(packed_vocab * 32, packed_vocab * 32),
            dirty,
        );
        assert!(!dirty);
        assert!(buf.iter().all(|w| *w == !0_u32));
    }

    /// The spec bitmask's unconstrained baseline and its post-constraint reset
    /// both deny `lm_head` padding ids, and a grammar mask cannot resurrect one:
    /// the fused MEF picks tokens on-device, so this baseline is the spec
    /// path's only bound.
    #[test]
    fn spec_bitmask_baseline_denies_padding_ids() {
        let (batch_size, num_positions) = (1, 2);
        // vocab 64 (2 words), ids 0..34 real.
        let bounded = SampleableMask::new(64, 34);
        let mut buf = bounded.filled_rows(batch_size * num_positions);
        assert_eq!(buf, [!0, 0b11, !0, 0b11], "baseline denies ids 34..64");

        // Position 0 constrained — including (wrongly) padding id 40; position
        // 1 unconstrained.
        let masks: Vec<Vec<Option<Vec<u32>>>> = vec![vec![Some(vec![0b10, 1 << 8]), None]];
        let dirty = refresh_pinned_bitmask(
            &mut buf,
            Some(&masks),
            batch_size,
            num_positions,
            &bounded,
            false,
        );
        assert!(dirty);
        assert_eq!(&buf[..2], &[0b10, 0], "grammar row intersected with bound");
        assert_eq!(
            &buf[2..],
            &[!0, 0b11],
            "unconstrained position keeps baseline"
        );

        // Constraint lifts: the reset is the baseline, not all-allowed.
        let dirty =
            refresh_pinned_bitmask(&mut buf, None, batch_size, num_positions, &bounded, dirty);
        assert!(!dirty);
        assert_eq!(buf, [!0, 0b11, !0, 0b11]);
    }
}

#[cfg(test)]
#[path = "gemma_mtp_unified_tests.rs"]
mod unified_tests;
