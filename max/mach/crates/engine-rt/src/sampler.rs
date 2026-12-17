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
//! Token samplers. Direct port of `Sampler.h` / `Sampler.cpp`.
//!
//! Two impls of the [`Sampler`] trait:
//!
//! * [`ArgmaxSampler`] — copies logits to host and picks the highest-
//!   scoring vocab index per sequence. Supports `Float32`, `Bfloat16` and
//!   `Float16`.
//! * [`GPUSampler`] — loads a compiled sampler MEF and dispatches it on
//!   the GPU each step. Wires a persistent 9-slot input map and swaps
//!   slot 0 to the current logits per step.
//!
//! Divergence from C++: both samplers receive `rt: &mut dyn RuntimeBridge`
//! at `sample()` time instead of storing `RuntimeBridge&` as a member —
//! see the trait doc on [`Sampler`].

// A test asserts a sampled token index (already non-negative) as usize.
#![allow(clippy::cast_sign_loss)]

use std::ptr;

use engine_core::{
    async_exec::AsyncExecToken,
    capi_handle::{CompiledModelHandle, ModelHandle, TensorHandle, TensorMapHandle},
    config::SamplerConfig,
    dtype::Dtype,
    penalty::PenaltyCsr,
    phase,
    phase::Phase,
    ready_batch::{ReadyBatch, SequenceInfo},
    token::SampledToken,
    traits::{LabelLogits, RuntimeBridge, Sampler, SamplerCapabilities},
};
use smallvec::{SmallVec, smallvec};
use tracing::warn;

use crate::{
    graph_input_stager::{DeviceBacking, GraphInputStager, InputDescriptor, Staging, as_bytes},
    label_scores::score_label_rows,
    logit_argmax::{Float16Bits, Logit as _, argmax_rows_masked},
};

/// Output-map keys the samplers probe to locate the logits tensor, in
/// fallback order. Matches the C++ candidate list verbatim.
const LOGITS_NAME_CANDIDATES: &[&str] = &["output0", "next_token_logits", "logits", "output1"];

/// Default `top_k`. Matches `Sampler.h`.
pub const DEFAULT_TOP_K: i64 = 50_000;
/// Default `top_p`. Matches `Sampler.h`.
pub const DEFAULT_TOP_P: f32 = 1.0;

/// Input count of the plain GPU sampler MEF (`logits, prev_tokens, top_k,
/// max_k, temperature, top_p, min_top_p, min_p, seed`).
const PLAIN_SAMPLER_INPUT_COUNT: usize = 9;
/// Minimum input count of a grammar-capable sampler MEF. The bitmask
/// variant appends an `int32 [batch, packed_vocab]` packed token-mask input at
/// slot 9 (one bit per token, LSB-first, set bit = allowed); any MEF with at
/// least this many inputs carries it.
const GRAMMAR_SAMPLER_MIN_INPUT_COUNT: usize = PLAIN_SAMPLER_INPUT_COUNT + 1;
/// Slot index of the bitmask input in a grammar-capable sampler MEF.
const BITMASK_SLOT: usize = PLAIN_SAMPLER_INPUT_COUNT;
/// Inputs MAX's sampling graph appends under `enable_penalties`, after the
/// bitmask: penalty CSR data and offsets, repetition CSR data and offsets,
/// then the per-row frequency, presence and repetition penalties.
const PENALTY_INPUT_COUNT: usize = 7;
/// One penalty input's name, host bytes, shape and dtype.
type PenaltyInput<'a> = (&'a str, &'a [u8], SmallVec<[i64; 2]>, Dtype);

/// A persistent device buffer behind one penalty input, sized in elements and
/// grown by powers of two.
struct PenaltyBuffer {
    base: TensorHandle,
    capacity: usize,
    dtype: Dtype,
}

/// Copy `bytes` into `buffer` under `shape`, allocating or growing the buffer
/// first, and return a view of this step's shape. Allocating a fresh tensor
/// per decode step cost more than the copy once a batch held 64k unique prompt
/// tokens. The allocation skips the stream wait: the copy that follows writes
/// every byte the graph reads.
fn stage_penalty_tensor(
    rt: &mut dyn RuntimeBridge,
    buffer: &mut Option<PenaltyBuffer>,
    name: &str,
    bytes: &[u8],
    shape: &[i64],
    dtype: Dtype,
) -> TensorHandle {
    let elems: usize = shape
        .iter()
        .map(|&d| usize::try_from(d).expect("tensor dim is non-negative"))
        .product();
    let capacity = elems.max(1).next_power_of_two();
    let stale = buffer
        .as_ref()
        .is_none_or(|b| b.capacity < capacity || b.dtype != dtype);
    if stale {
        let capacity_i64 = i64::try_from(capacity).expect("buffer capacity fits in i64");
        let base = rt.alloc_gpu_tensor_uninitialized_on(name, &[capacity_i64], dtype, 0);
        *buffer = Some(PenaltyBuffer {
            base,
            capacity,
            dtype,
        });
    }
    let buffer = buffer.as_ref().expect("buffer was just allocated");
    let view = rt.create_view_at(&buffer.base, 0, shape, dtype);
    rt.copy_to_tensor(&view, bytes);
    view
}

/// The inputs a sampler MEF carries beyond the plain nine, read from its
/// input count.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum SamplerAbi {
    Plain,
    /// The packed grammar bitmask at [`BITMASK_SLOT`].
    Grammar,
    /// MAX's `enable_penalties` inputs. `inert_rows`: the rows the wired
    /// penalty tensors were built for while every row was unpenalized; `None`
    /// when they carry a penalty or are not wired.
    Penalties {
        inert_rows: Option<usize>,
    },
    /// The bitmask, then the penalty inputs after it.
    GrammarPenalties {
        inert_rows: Option<usize>,
    },
}

impl SamplerAbi {
    /// What a sampler MEF's input count says it carries.
    fn from_input_count(n: usize) -> Self {
        match n {
            n if n == PLAIN_SAMPLER_INPUT_COUNT + PENALTY_INPUT_COUNT => {
                Self::Penalties { inert_rows: None }
            }
            n if n == GRAMMAR_SAMPLER_MIN_INPUT_COUNT + PENALTY_INPUT_COUNT => {
                Self::GrammarPenalties { inert_rows: None }
            }
            n if n >= GRAMMAR_SAMPLER_MIN_INPUT_COUNT => Self::Grammar,
            _ => Self::Plain,
        }
    }

    const fn grammar(self) -> bool {
        matches!(self, Self::Grammar | Self::GrammarPenalties { .. })
    }

    const fn penalties(self) -> bool {
        matches!(self, Self::Penalties { .. } | Self::GrammarPenalties { .. })
    }

    /// The first penalty input's slot, after the bitmask when there is one.
    fn penalty_slot(self) -> usize {
        PLAIN_SAMPLER_INPUT_COUNT + usize::from(self.grammar())
    }

    /// The MEF's input slots this ABI wires.
    fn input_count(self) -> usize {
        self.penalty_slot()
            + if self.penalties() {
                PENALTY_INPUT_COUNT
            } else {
                0
            }
    }
}

/// Slot, name, dtype and shape defined once, so a copy cannot land at a slot
/// the input map disagrees about. Slots `0`, `3`, `6` and [`BITMASK_SLOT`] are
/// not per-row.
///
/// `all_is_in_discriminant_order_so_it_can_index_the_buffers` pins
/// [`Self::ALL`] to the discriminant order, which is the map's slot order.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
enum ParamTensor {
    PrevTokens,
    TopK,
    Temperature,
    TopP,
    MinP,
    Seed,
}

impl ParamTensor {
    /// In map-slot order.
    const ALL: [Self; 6] = [
        Self::PrevTokens,
        Self::TopK,
        Self::Temperature,
        Self::TopP,
        Self::MinP,
        Self::Seed,
    ];

    const fn slot(self) -> usize {
        match self {
            Self::PrevTokens => 1,
            Self::TopK => 2,
            Self::Temperature => 4,
            Self::TopP => 5,
            Self::MinP => 7,
            Self::Seed => 8,
        }
    }

    /// Everything the buffer and its view need, one arm per variant.
    const fn spec(self) -> ParamSpec {
        match self {
            Self::PrevTokens => ParamSpec {
                name: "_samp_prev_tokens",
                dtype: Dtype::Int64,
                // The one rank-2 input: one previous token per row.
                rank2: true,
            },
            Self::TopK => ParamSpec {
                name: "_samp_top_k",
                dtype: Dtype::Int64,
                rank2: false,
            },
            Self::Temperature => ParamSpec {
                name: "_samp_temperature",
                dtype: Dtype::Float32,
                rank2: false,
            },
            Self::TopP => ParamSpec {
                name: "_samp_top_p",
                dtype: Dtype::Float32,
                rank2: false,
            },
            Self::MinP => ParamSpec {
                name: "_samp_min_p",
                dtype: Dtype::Float32,
                rank2: false,
            },
            Self::Seed => ParamSpec {
                name: "_samp_seed",
                dtype: Dtype::Uint64,
                rank2: false,
            },
        }
    }

    fn shape(self, rows: i64) -> SmallVec<[i64; 2]> {
        if self.spec().rank2 {
            smallvec![rows, 1]
        } else {
            smallvec![rows]
        }
    }

    /// Stages this step's rows of the parameter.
    fn stage(self, st: &mut Staging<'_, SamplerInput>, params: &RowSamplingParams, rows: i64) {
        let id = SamplerInput::Param(self);
        let shape = self.shape(rows);
        match self {
            Self::PrevTokens => st.put(id, &shape, &params.prev_tokens),
            Self::TopK => st.put(id, &shape, &params.top_k),
            Self::Temperature => st.put(id, &shape, &params.temperature),
            Self::TopP => st.put(id, &shape, &params.top_p),
            Self::MinP => st.put(id, &shape, &params.min_p),
            Self::Seed => st.put(id, &shape, &params.seed),
        }
    }
}

/// The sampler's staged device inputs: the per-row parameters and the packed
/// grammar bitmask, all on device 0.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
enum SamplerInput {
    Param(ParamTensor),
    Bitmask,
}

/// Static description of one per-row parameter's device buffer.
struct ParamSpec {
    name: &'static str,
    dtype: Dtype,
    /// Rank 2 (`[rows, 1]`) rather than rank 1 (`[rows]`).
    rank2: bool,
}

/// Log once per call site that a path served a penalized row without
/// applying its penalties, naming why.
pub(crate) fn warn_penalties_ignored(once: &'static std::sync::Once, why: &'static str) {
    once.call_once(|| {
        warn!(
            why,
            "penalties ignored (presence, frequency and repetition): rebuild the \
             MEFs with gen_mef --logit-penalties"
        );
    });
}

// ===== SampleableMask ========================================================

/// Packed allowlist admitting exactly the sampleable id range (`u32` words,
/// LSB-first, set bit = allowed — `formatspec_engine::TokenMask`'s layout).
///
/// `lm_head` is often padded past the tokenizer's id range for tile alignment,
/// and a checkpoint need not train those rows to `-inf` (Qwen3.8-27B ships 243
/// live padding rows), so every token-picking path must exclude them. The GPU
/// samplers express that bound through their existing grammar-bitmask inputs:
/// this template is the "no grammar constraint" row, and a live grammar row is
/// intersected with it so neither mechanism can undo the other. For a model
/// with no padding rows the template is all-ones — bit-identical to the
/// historical all-allowed seed, including the final word's slack bits past
/// `vocab_size`, which no logit column backs.
pub(crate) struct SampleableMask {
    words: Vec<u32>,
    /// Index of the first word that is not all-ones; words before it need no
    /// intersection. `words.len()` when the whole template is all-ones.
    boundary: usize,
}

impl SampleableMask {
    pub(crate) fn new(vocab_size: usize, sampleable_vocab: usize) -> Self {
        let packed = vocab_size.div_ceil(32);
        let bound = sampleable_vocab.min(vocab_size);
        if bound == vocab_size {
            return Self {
                words: vec![!0_u32; packed],
                boundary: packed,
            };
        }
        let full = bound / 32;
        let rem = bound % 32;
        let mut words = vec![0_u32; packed];
        words[..full].fill(!0);
        if rem > 0 {
            words[full] = (1_u32 << rem) - 1;
        }
        Self {
            words,
            boundary: full,
        }
    }

    /// Words per packed row: `vocab_size.div_ceil(32)`.
    pub(crate) fn packed_len(&self) -> usize {
        self.words.len()
    }

    /// The unconstrained (bound-only) allowlist, repeated for `rows` rows.
    pub(crate) fn filled_rows(&self, rows: usize) -> Vec<u32> {
        self.words.repeat(rows)
    }

    /// Overwrite one packed row with the unconstrained allowlist.
    pub(crate) fn fill_row(&self, row: &mut [u32]) {
        row.copy_from_slice(&self.words);
    }

    /// Intersect a grammar row with the bound, so a mask bit set past the
    /// sampleable range cannot resurrect a padding id.
    pub(crate) fn clamp_row(&self, row: &mut [u32]) {
        for (w, t) in row.iter_mut().zip(&self.words).skip(self.boundary) {
            *w &= *t;
        }
    }
}

// ===== ArgmaxSampler =========================================================

/// CPU argmax sampler. Copies logits to host once per step and selects
/// the highest-scoring vocab index per sequence. Supports
/// [`Dtype::Float32`], [`Dtype::Bfloat16`] and [`Dtype::Float16`].
///
/// The `SamplerSource::HostArgmax` fallback: masks, but reads no sampling
/// parameter. Sampling proper is MAX's sampling graph, which [`GPUSampler`] runs
/// from a sampler MEF. Do not re-derive it here.
pub struct ArgmaxSampler {
    vocab_size: usize,
    /// Exclusive id bound the argmax scans to; `lm_head` rows past it are
    /// padding, not tokens ([`ModelParams::sampleable_vocab`]).
    ///
    /// [`ModelParams::sampleable_vocab`]: engine_core::config::ModelParams::sampleable_vocab
    sampleable_vocab: usize,
    cached_output_name: Option<&'static str>,
}

impl ArgmaxSampler {
    /// Build an argmax sampler over rows of `vocab_size` logits, of which only
    /// the first `sampleable_vocab` are real token ids.
    #[must_use]
    pub fn new(vocab_size: usize, sampleable_vocab: usize) -> Self {
        Self {
            vocab_size,
            sampleable_vocab,
            cached_output_name: None,
        }
    }

    fn extract_logits(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        output_map: &mut TensorMapHandle,
    ) -> Option<TensorHandle> {
        if let Some(name) = self.cached_output_name {
            let t = rt.get_tensor_from_map(output_map, name);
            if !t.is_null() {
                return Some(t);
            }
            self.cached_output_name = None;
        }
        for &name in LOGITS_NAME_CANDIDATES {
            let t = rt.get_tensor_from_map(output_map, name);
            if !t.is_null() {
                self.cached_output_name = Some(name);
                return Some(t);
            }
        }
        None
    }
}

impl Sampler for ArgmaxSampler {
    fn sample(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        output_map: &mut TensorMapHandle,
        batch: &ReadyBatch,
    ) -> SmallVec<[SampledToken; 32]> {
        let batch_size = batch.batch_size();
        let Some(logits_tensor) = self.extract_logits(rt, output_map) else {
            warn!("argmax sampler: could not find logits in output map");
            return SmallVec::from_elem(SampledToken::unusable(), batch_size);
        };
        let host = rt.copy_tensor_to_host(&logits_tensor);
        if host.is_null() {
            warn!("argmax sampler: failed to copy logits to host");
            return SmallVec::from_elem(SampledToken::unusable(), batch_size);
        }
        // SAFETY: `host` is alive for the rest of this scope; no other
        // `rt` call mutates it before we read.
        let raw = unsafe { rt.tensor_data(&host) };
        if raw.is_null() {
            warn!("argmax sampler: null host tensor data");
            return SmallVec::from_elem(SampledToken::unusable(), batch_size);
        }
        let dtype = rt.tensor_dtype(&host);
        let num_elements = rt.tensor_num_elements(&host);
        if let Some(path) = std::env::var_os(LOGITS_FILE_ENV) {
            // SAFETY: as for the argmax read below.
            unsafe { append_logit_rows(&path, raw, dtype, num_elements, self.vocab_size, batch) };
        }
        // `raw` is a `*const u8` from the MAX C API but always points
        // to data aligned for its actual dtype; the alignment lint
        // doesn't add safety value here.
        #[allow(clippy::cast_ptr_alignment)]
        match dtype {
            Dtype::Float32 => {
                // SAFETY: `raw` is the start of `num_elements` `f32`s
                // owned by `host`; valid while `host` lives.
                let slice = unsafe { std::slice::from_raw_parts(raw.cast::<f32>(), num_elements) };
                argmax_rows_masked(
                    slice,
                    self.vocab_size,
                    self.sampleable_vocab,
                    batch_size,
                    &batch.sequences,
                )
            }
            Dtype::Bfloat16 => {
                // SAFETY: `raw` is the start of `num_elements` bf16
                // bit-patterns owned by `host`; valid while `host` lives.
                let slice = unsafe { std::slice::from_raw_parts(raw.cast::<u16>(), num_elements) };
                argmax_rows_masked(
                    slice,
                    self.vocab_size,
                    self.sampleable_vocab,
                    batch_size,
                    &batch.sequences,
                )
            }
            Dtype::Float16 => {
                // SAFETY: `raw` is the start of `num_elements` IEEE half
                // bit-patterns owned by `host`; valid while `host` lives.
                // `Float16Bits` is `#[repr(transparent)]` over `u16`.
                let slice =
                    unsafe { std::slice::from_raw_parts(raw.cast::<Float16Bits>(), num_elements) };
                argmax_rows_masked(
                    slice,
                    self.vocab_size,
                    self.sampleable_vocab,
                    batch_size,
                    &batch.sequences,
                )
            }
            other => {
                warn!(dtype = ?other, "argmax sampler: unsupported dtype");
                SmallVec::from_elem(SampledToken::unusable(), batch_size)
            }
        }
    }

    fn score_labels(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        output_map: &mut TensorMapHandle,
        batch: &ReadyBatch,
    ) {
        let logits = self.extract_logits(rt, output_map);
        score_label_rows(
            rt,
            logits.as_ref(),
            self.vocab_size,
            self.sampleable_vocab,
            batch,
        );
    }

    fn label_logits(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        output_map: &mut TensorMapHandle,
    ) -> Option<LabelLogits> {
        Some(LabelLogits {
            logits: self.extract_logits(rt, output_map)?,
            vocab_size: self.vocab_size,
            sampleable_vocab: self.sampleable_vocab,
        })
    }

    fn capabilities(&self) -> SamplerCapabilities {
        SamplerCapabilities {
            // Always applied, in [`argmax_rows_masked`].
            grammar_masks: true,
            sampling_params: false,
            min_tokens_mask: false,
        }
    }
}

/// Appends every pre-sampling row to this file, for logit
/// parity checks between engines: per row, a little-endian `u32` magic
/// `MLG1`, `u32` vocab width, `u64` request ID, `u64` sequence length after the
/// row's tokens, then the row as `f32`.
const LOGITS_FILE_ENV: &str = "MACH_ARGMAX_LOGITS_FILE";

fn dump_logit_tensor(
    rt: &mut dyn RuntimeBridge,
    tensor: &TensorHandle,
    path: &std::ffi::OsStr,
    vocab: usize,
    batch: &ReadyBatch,
) {
    let host = rt.copy_tensor_to_host(tensor);
    if host.is_null() {
        warn!("GPU sampler logits dump: failed to copy logits to host");
        return;
    }
    let dtype = rt.tensor_dtype(&host);
    let num_elements = rt.tensor_num_elements(&host);
    // SAFETY: `host` owns the copied data until this function returns.
    let raw = unsafe { rt.tensor_data(&host) };
    if raw.is_null() {
        warn!("GPU sampler logits dump: null host tensor data");
        return;
    }
    // SAFETY: the host tensor remains alive throughout serialization.
    unsafe { append_logit_rows(path, raw, dtype, num_elements, vocab, batch) };
}

/// # Safety
/// `raw` must point at `num_elements` values of `dtype` that stay alive for
/// the call.
#[allow(clippy::cast_ptr_alignment)]
unsafe fn append_logit_rows(
    path: &std::ffi::OsStr,
    raw: *const u8,
    dtype: Dtype,
    num_elements: usize,
    vocab: usize,
    batch: &ReadyBatch,
) {
    use std::io::Write as _;
    if vocab == 0
        || !num_elements.is_multiple_of(vocab)
        || num_elements / vocab != batch.batch_size()
    {
        warn!(
            num_elements,
            vocab, "sampler logits dump: rows do not match the batch"
        );
        return;
    }
    let values: Vec<f32> = match dtype {
        // SAFETY: the caller guarantees `num_elements` values of `dtype`.
        Dtype::Float32 => {
            unsafe { std::slice::from_raw_parts(raw.cast::<f32>(), num_elements) }.to_vec()
        }
        Dtype::Bfloat16 => unsafe { std::slice::from_raw_parts(raw.cast::<u16>(), num_elements) }
            .iter()
            .map(|&bits| f32::from_bits(u32::from(bits) << 16))
            .collect(),
        Dtype::Float16 => {
            unsafe { std::slice::from_raw_parts(raw.cast::<Float16Bits>(), num_elements) }
                .iter()
                .map(|&bits| bits.score())
                .collect()
        }
        _ => return,
    };
    let mut buf = Vec::with_capacity(num_elements * 4 + batch.batch_size() * 24);
    for (row, sequence) in values.chunks_exact(vocab).zip(&batch.sequences) {
        let length = sequence.cached_token_count + sequence.active_tokens.len();
        buf.extend_from_slice(b"MLG1");
        buf.extend_from_slice(&u32::try_from(vocab).unwrap_or(u32::MAX).to_le_bytes());
        buf.extend_from_slice(&sequence.id.0.to_le_bytes());
        buf.extend_from_slice(&u64::try_from(length).unwrap_or(u64::MAX).to_le_bytes());
        for value in row {
            buf.extend_from_slice(&value.to_le_bytes());
        }
    }
    let written = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .and_then(|mut file| file.write_all(&buf));
    if let Err(error) = written {
        warn!(%error, "sampler logits dump failed");
    }
}

/// Read one token per batch row from a sampler MEF's `output0` tensor.
///
/// Used by [`GPUSampler::sample`]; `what` names the caller in diagnostics.
/// Always `batch_size` long, with rows the tensor does not cover
/// [`SampledToken::unusable`].
pub(crate) fn decode_sampler_output(
    rt: &mut dyn RuntimeBridge,
    out_map: &mut TensorMapHandle,
    batch_size: usize,
    what: &'static str,
) -> SmallVec<[SampledToken; 32]> {
    let token_tensor = rt.get_tensor_from_map(out_map, "output0");
    if token_tensor.is_null() {
        warn!("{what}: sampler output map has no output0 token tensor");
        return SmallVec::from_elem(SampledToken::unusable(), batch_size);
    }
    decode_token_tensor(rt, &token_tensor, batch_size, what)
}

/// Read one token per batch row from a token tensor already resident on the
/// host, without a copy. The caller must know the tensor is host-resident.
pub(crate) fn decode_host_token_tensor(
    rt: &mut dyn RuntimeBridge,
    token_tensor: &TensorHandle,
    batch_size: usize,
    what: &'static str,
) -> SmallVec<[SampledToken; 32]> {
    // SAFETY: the tensor is host-resident and alive for this call.
    let raw = unsafe { rt.tensor_data(token_tensor) };
    if raw.is_null() {
        warn!("{what}: tensor_data returned null");
        return SmallVec::from_elem(SampledToken::unusable(), batch_size);
    }
    read_host_token_bytes(rt, raw, token_tensor, batch_size, what)
}

/// Read one token per batch row from a device token tensor with a blocking
/// copy. [`decode_sampler_output`] once the tensor has been looked up.
pub(crate) fn decode_token_tensor(
    rt: &mut dyn RuntimeBridge,
    token_tensor: &TensorHandle,
    batch_size: usize,
    what: &'static str,
) -> SmallVec<[SampledToken; 32]> {
    let unusable = || SmallVec::from_elem(SampledToken::unusable(), batch_size);

    let host = rt.copy_tensor_to_host(token_tensor);
    if host.is_null() {
        warn!("{what}: failed to copy sampled tokens to host");
        return unusable();
    }
    // SAFETY: `host` is alive for the rest of this scope.
    let raw = unsafe { rt.tensor_data(&host) };
    if raw.is_null() {
        warn!("{what}: tensor_data returned null");
        return unusable();
    }
    read_host_token_bytes(rt, raw, &host, batch_size, what)
}

/// The shared read tail. `raw` points at a host-resident token tensor's
/// elements, owned by `owner`.
fn read_host_token_bytes(
    rt: &mut dyn RuntimeBridge,
    raw: *const u8,
    owner: &TensorHandle,
    batch_size: usize,
    what: &'static str,
) -> SmallVec<[SampledToken; 32]> {
    let num_tokens = rt.tensor_num_elements(owner);
    let dtype = rt.tensor_dtype(owner);
    let Some(width) = token_dtype_width(dtype) else {
        warn!(dtype = ?dtype, "{what}: unexpected token dtype");
        return SmallVec::from_elem(SampledToken::unusable(), batch_size);
    };
    // SAFETY: `raw` points to `num_tokens` elements of `dtype` owned by `owner`.
    let bytes = unsafe { std::slice::from_raw_parts(raw, num_tokens * width) };
    parse_sampled_tokens(bytes, dtype, batch_size, what)
}

/// Byte width of a sampled-token dtype the parsers accept: the sampler MEF emits
/// `int64`, and `int32` is widened.
pub(crate) fn token_dtype_width(dtype: Dtype) -> Option<usize> {
    match dtype {
        Dtype::Int64 => Some(8),
        Dtype::Int32 => Some(4),
        _ => None,
    }
}

/// Parse host-resident sampled-token bytes into one token per batch row.
///
/// The one parser behind both the blocking read and the overlap path's
/// page-locked readback, so the two cannot disagree on a token. Always
/// `batch_size` long; rows `bytes` does not cover are
/// [`SampledToken::unusable`].
pub(crate) fn parse_sampled_tokens(
    bytes: &[u8],
    dtype: Dtype,
    batch_size: usize,
    what: &'static str,
) -> SmallVec<[SampledToken; 32]> {
    let ids: SmallVec<[i64; 32]> = match dtype {
        Dtype::Int64 => bytes
            .as_chunks::<8>()
            .0
            .iter()
            .take(batch_size)
            .map(|c| i64::from_ne_bytes(*c))
            .collect(),
        Dtype::Int32 => bytes
            .as_chunks::<4>()
            .0
            .iter()
            .take(batch_size)
            .map(|c| i64::from(i32::from_ne_bytes(*c)))
            .collect(),
        other => {
            warn!(dtype = ?other, "{what}: unexpected token dtype");
            return SmallVec::from_elem(SampledToken::unusable(), batch_size);
        }
    };

    let mut out: SmallVec<[SampledToken; 32]> = ids.into_iter().map(SampledToken::new).collect();
    out.resize(batch_size, SampledToken::unusable());
    out
}

/// Refresh the host-side packed grammar bitmask (`host`:
/// `dirty.len() * packed_vocab` `u32` words, one bit per token, LSB-first, set
/// bit = allowed) and the per-row `dirty` flags from each sequence's
/// `token_mask`. Returns `true` if any row changed, so the caller knows
/// whether an H2D copy is needed.
///
/// A row with an active mask is written from its packed words, zero-filled up
/// to `packed_vocab`, then intersected with `sampleable` so a mask bit past
/// the model's real id range cannot resurrect a padding logit. A row whose
/// constraint just lifted (was dirty, now `None`) is reset to `sampleable`'s
/// unconstrained row; an untouched row is left as-is (that same row since
/// allocation). Fail-closed parity with the CPU argmax sampler: tokens whose
/// word is beyond the mask's length default to disallowed (zero-filled),
/// closing the padding-logit escape where an out-of-grammar token could slip
/// out. A sequence with no mask still gets every real id allowed, so a
/// non-enforcing sequence is never masked to a dead state.
fn refresh_bitmask_host(
    host: &mut [u32],
    dirty: &mut [bool],
    sampleable: &SampleableMask,
    seqs: &[SequenceInfo],
) -> bool {
    let packed_vocab = sampleable.packed_len();
    let mut changed = false;
    for (i, is_dirty) in dirty.iter_mut().enumerate() {
        let row = &mut host[i * packed_vocab..(i + 1) * packed_vocab];
        match seqs.get(i).and_then(|s| s.token_mask.as_deref()) {
            Some(mask) => {
                let n = mask.len().min(packed_vocab);
                row[..n].copy_from_slice(&mask[..n]);
                row[n..].fill(0); // fail-closed pad
                sampleable.clamp_row(row);
                *is_dirty = true;
                changed = true;
            }
            None => {
                if *is_dirty {
                    sampleable.fill_row(row);
                    *is_dirty = false;
                    changed = true;
                }
            }
        }
    }
    changed
}

/// Where a sampler MEF's inputs and dispatch live.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SamplerPlacement {
    /// The accelerator the sampler MEF was compiled for.
    Device,
    /// The host CPU.
    Host,
}

// ===== GPUSampler ============================================================

/// GPU sampler that dispatches a compiled sampler MEF each step.
///
/// Wires a persistent input map (`input0`..`input8`):
/// `0` logits (rewired every step), `1` `prev_tokens`, `2` `top_k`,
/// `3` `max_k` (rank-0 CPU scalar), `4` `temperature`, `5` `top_p`,
/// `6` `min_top_p` (rank-0 CPU scalar),
/// `7` `min_p` per-sequence threshold (`f32 [batch]` GPU tensor),
/// `8` `seed`. A grammar-capable MEF adds `9` `bitmask`
/// (`int32 [batch, packed_vocab]` GPU tensor, one bit per token, LSB-first,
/// set bit = allowed): the per-step packed grammar token mask the MEF unpacks
/// and applies via a fused `apply_packed_bitmask` kernel before sampling. The
/// map then has 10 slots; a plain MEF keeps 9.
///
/// Slot 7 was inserted in MAX commit `e88bbf06` (2026-04-15); the C++
/// prototype's 8-slot wiring (with `seed` at index 7) was never
/// updated, and recompiling sampler MEFs against post-2026-04-15 MAX
/// against that wiring produces the runtime error
/// `input 'input7': Buffer of type [(1), ui64] does not match
/// expected type [(*), f32]`.
///
/// The bitmask buffer is a persistent fixed-address GPU tensor written
/// in place each step (never reallocated except on batch-size change),
/// so it stays correct if the sampler is ever graph-captured: the
/// captured slot pointer keeps reading fresh per-step bytes.
///
/// Field declaration order is significant: Rust drops fields top-to-
/// bottom, mirroring the C++ "destruct in reverse declaration order"
/// behaviour so the input map releases its slot references before the
/// wired tensors drop, and the model handle drops before its parent
/// compiled-model handle.
pub struct GPUSampler {
    // Drops first: the input map holds borrowed pointers into the
    // views below; it must release them before they drop.
    persistent_sampler_inputs: TensorMapHandle,
    /// The per-row parameters, staged every step, and — under a grammar
    /// [`SamplerAbi`] — the packed grammar token mask
    /// (`int32 [max_batch, packed_vocab]`, one bit per token, LSB-first, set
    /// bit = allowed), viewed at `[batch, packed_vocab]` and wired at
    /// `BITMASK_SLOT`. The mask is staged only on a step that changed a row,
    /// so unconstrained decoding copies nothing for it. Max-sized, allocated
    /// once: the map's addresses move only when the batch size does.
    stager: GraphInputStager<SamplerInput>,
    /// A host-placed sampler's per-row parameters and grammar bitmask, in
    /// one arena wired through `wire_scalar_slot`. Empty for a device
    /// sampler.
    host_inputs: HostInputs,
    /// The host boxes a host-placed sampler's penalty inputs were wired
    /// from.
    penalty_host: Vec<Box<[u64]>>,
    // The seven penalty inputs, staged each step a row is penalized and wired
    // after the bitmask. Empty when the MEF has no penalty inputs.
    penalty_tensors: Vec<TensorHandle>,
    /// Persistent buffers behind those inputs, one per slot. Two of them hold
    /// `[token, count]` CSRs whose bytes grow with a batch's unique tokens;
    /// the rest change only with the batch size. Their address changes when a
    /// buffer grows, so a device-graph capture of the sampler would have to
    /// key on the base or capacity; the sampler is never captured today.
    penalty_buffers: [Option<PenaltyBuffer>; PENALTY_INPUT_COUNT],
    /// The EOS ids MAX's `min_tokens_mask`, the MEF's last input, blocks.
    /// `None` when the MEF has no such input.
    min_tokens_eos: Option<SmallVec<[i64; 4]>>,
    min_tokens_buffer: Option<PenaltyBuffer>,
    min_tokens_tensor: Option<TensorHandle>,
    min_tokens_host: Vec<Box<[u64]>>,
    /// The rows the wired mask was built for while it held no pair.
    min_tokens_inert_rows: Option<usize>,
    /// The MEF's declared input count, `None` when it cannot be read.
    input_count: Option<usize>,
    // Drops before `compiled_model`: model is derived from compiled.
    model_handle: ModelHandle,
    // Held only for its `Drop` — owns the underlying compiled-model
    // memory that `model_handle` references.
    #[allow(dead_code)]
    compiled_model: CompiledModelHandle,

    vocab_size: usize,
    /// Exclusive bound on real token ids, which label scoring normalizes over
    /// (`sampleable` holds the same bound as a mask, which cannot be read back).
    sampleable_vocab: usize,
    max_batch_size: usize,
    cached_output_name: Option<&'static str>,
    /// The forward output the artifact's plan names as the next-token
    /// logits; `None` probes [`LOGITS_NAME_CANDIDATES`].
    logits_output: Option<&'static str>,

    // Which optional inputs the loaded sampler MEF carries. Without the
    // bitmask the GPU sampler ignores grammar masks (the engine reports
    // `supports_grammar=false`) and behaves exactly as before.
    abi: SamplerAbi,
    // Packed template admitting exactly the model's sampleable id range: the
    // baseline every bitmask row is seeded/reset from, and the clamp applied
    // over live grammar rows. All-ones for a model with no padding rows.
    sampleable: SampleableMask,
    // Host-side mirror of `bitmask` (`batch_size * packed_vocab_size`
    // `u32` words, one bit per token, LSB-first, set bit = allowed). Reused
    // across steps to avoid per-step reallocation; only changed rows are
    // rewritten.
    bitmask_host: Vec<u32>,
    // Per-row flag: true while that row holds a non-all-allowed mask, so a
    // sequence whose constraint lifts gets its row reset to all-allowed.
    bitmask_dirty: Vec<bool>,

    // Boxed for stable address: wired into the input map as a rank-0
    // CPU scalar via `wire_scalar_slot`, which retains the pointer
    // until the map is rewired or dropped.
    max_k: Box<i64>,
    min_top_p: Box<f32>,

    // Engine-configured sampling defaults, used only to keep the rank-0
    // `max_k`/`min_top_p` scalars well-defined for an empty batch. Per-row
    // temperature/top_k/top_p/seed always come from each `SequenceInfo`.
    fallback: SamplerConfig,
    current_batch_size: usize,
}

// SAFETY: every field is `Send`; `CAPIHandle` is `!Sync` by design but
// `GPUSampler` is constructed and used on a single thread of ownership
// — the executor that owns the sampler. The trait bound on `Sampler`
// requires `Sync`; we honour it the same way `RuntimeBridge` and
// `KVCacheManager` do: documented single-thread-of-ownership
// invariant, no shared `&self` calls that obtain raw pointers.
unsafe impl Sync for GPUSampler {}

/// A host-placed sampler's inputs, in one arena whose address never moves.
/// `wire_scalar_slot` borrows the pointer, so the box must never reallocate.
/// `u64` words keep every element aligned.
struct HostInputs {
    words: Box<[u64]>,
    /// Byte offset and length of each input's region, indexed by map slot.
    regions: Vec<Option<(usize, usize)>>,
    /// The shape last wired per slot, so only a size change rewires.
    wired: Vec<Option<SmallVec<[i64; 2]>>>,
}

impl HostInputs {
    /// One region per `(slot, size)` pair, each padded to the next `u64`
    /// word.
    fn new(slots: &[(usize, usize)]) -> Self {
        let n = slots.iter().map(|&(slot, _)| slot + 1).max().unwrap_or(0);
        let mut regions = vec![None; n];
        let mut wired = Vec::with_capacity(n);
        let mut total = 0;
        for &(slot, size) in slots {
            regions[slot] = Some((total, size));
            wired.resize(slot + 1, None);
            total += size.next_multiple_of(8);
        }
        wired.resize(n, None);
        Self {
            words: vec![0; (total / 8).max(1)].into(),
            regions,
            wired,
        }
    }

    fn is_empty(&self) -> bool {
        self.regions.is_empty()
    }

    /// Writes `bytes` into slot `slot`'s region and wires it at `shape`.
    ///
    /// # Panics
    /// When `bytes` does not fit the region.
    fn write(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        map: &mut TensorMapHandle,
        slot: usize,
        shape: &[i64],
        dtype: Dtype,
        bytes: &[u8],
    ) {
        let (offset, len) = self
            .regions
            .get(slot)
            .and_then(|region| *region)
            .unwrap_or_else(|| panic!("host sampler input {slot} was never sized"));
        assert!(
            bytes.len() <= len,
            "host sampler input {slot} stages {} bytes over its {} maximum",
            bytes.len(),
            len,
        );
        // SAFETY: the arena holds `len` live bytes at `offset`, and the
        // borrow ends at the next write or rewiring.
        unsafe {
            std::ptr::copy_nonoverlapping(
                bytes.as_ptr(),
                self.words.as_mut_ptr().cast::<u8>().add(offset),
                bytes.len(),
            );
        }
        if self.wired[slot].as_deref() != Some(shape) {
            // SAFETY: the box never reallocates, so the pointer stays valid
            // until the map is rewired or dropped.
            unsafe {
                rt.wire_scalar_slot(
                    map,
                    slot,
                    self.words.as_mut_ptr().cast::<u8>().add(offset),
                    shape,
                    dtype,
                );
            }
            self.wired[slot] = Some(SmallVec::from_slice(shape));
        }
    }
}

/// The host arena's `(slot, bytes)` regions, every input at its maximum.
fn host_regions(
    max_rows: i64,
    max_batch_size: usize,
    vocab_size: usize,
    bitmask_capable: bool,
) -> Vec<(usize, usize)> {
    let mut slots: Vec<(usize, usize)> = ParamTensor::ALL
        .iter()
        .map(|&which| {
            let elements = which.shape(max_rows).iter().product::<i64>();
            (
                which.slot(),
                usize::try_from(elements).expect("the input's maximum fits usize")
                    * which.spec().dtype.size_bytes(),
            )
        })
        .collect();
    if bitmask_capable {
        let packed = vocab_size.div_ceil(32);
        slots.push((BITMASK_SLOT, max_batch_size * packed * 4));
    }
    slots
}

/// Wires a host sampler's penalty CSR from `base` on, from boxes `boxes`
/// keeps alive until the next penalized step replaces them, since `map`
/// borrows them.
fn wire_host_penalties(
    rt: &mut dyn RuntimeBridge,
    map: &mut TensorMapHandle,
    boxes: &mut Vec<Box<[u64]>>,
    base: usize,
    specs: &[PenaltyInput<'_>],
) {
    // The map borrows the old buffers until each slot is rewired below.
    let mut fresh = Vec::with_capacity(specs.len());
    for (i, (_, bytes, shape, dtype)) in specs.iter().enumerate() {
        let mut words = vec![0_u64; bytes.len().div_ceil(8)].into_boxed_slice();
        // SAFETY: the box holds at least `bytes.len()` bytes.
        unsafe {
            std::ptr::copy_nonoverlapping(
                bytes.as_ptr(),
                words.as_mut_ptr().cast::<u8>(),
                bytes.len(),
            );
        }
        // SAFETY: the box outlives the map's borrow in `boxes`.
        unsafe {
            rt.wire_scalar_slot(
                map,
                base + i,
                words.as_mut_ptr().cast::<u8>(),
                shape,
                *dtype,
            );
        }
        fresh.push(words);
    }
    *boxes = fresh;
}

/// Per-row eager-sampling parameters marshalled from a [`ReadyBatch`]'s
/// sequences, plus the two rank-0 scalars the sampler MEF and a fused
/// speculative graph also consume.
///
/// One entry per sequence, in batch order. Greedy rows (`temperature == 0.0`)
/// are coerced to effective `top_k == 1` so the MEF's argmax fast path fires.
/// `max_k` is the maximum effective row `top_k`; `min_top_p` is the minimum row
/// `top_p`. An empty batch falls back to the engine defaults so the scalars
/// stay well-defined. Split out as a pure function so the row derivation is
/// unit-testable without a runtime bridge.
#[derive(PartialEq)]
pub struct RowSamplingParams {
    prev_tokens: Vec<i64>,
    pub top_k: Vec<i64>,
    pub temperature: Vec<f32>,
    pub top_p: Vec<f32>,
    min_p: Vec<f32>,
    pub seed: Vec<u64>,
    pub max_k: i64,
    pub min_top_p: f32,
}

impl RowSamplingParams {
    fn effective_top_k(config: &SamplerConfig) -> i64 {
        if config.temperature == 0.0 {
            1
        } else {
            config.top_k
        }
    }

    #[must_use]
    pub fn from_sequences(sequences: &[SequenceInfo], fallback: &SamplerConfig) -> Self {
        let n = sequences.len();
        let mut top_k = Vec::with_capacity(n);
        let mut temperature = Vec::with_capacity(n);
        let mut top_p = Vec::with_capacity(n);
        let mut min_p = Vec::with_capacity(n);
        let mut seed = Vec::with_capacity(n);
        let mut max_k = 0_i64;
        let mut min_top_p = f32::INFINITY;
        for s in sequences {
            let k = Self::effective_top_k(&s.sampling);
            top_k.push(k);
            temperature.push(s.sampling.temperature);
            top_p.push(s.sampling.top_p);
            min_p.push(s.sampling.min_p);
            seed.push(s.sampling.seed);
            max_k = max_k.max(k);
            min_top_p = min_top_p.min(s.sampling.top_p);
        }
        if sequences.is_empty() {
            max_k = Self::effective_top_k(fallback);
            min_top_p = fallback.top_p;
        }
        Self {
            prev_tokens: vec![0_i64; n],
            min_p,
            top_k,
            temperature,
            top_p,
            seed,
            max_k,
            min_top_p,
        }
    }
}

impl GPUSampler {
    /// Reads the logits from the forward output `name` only, as the decoder's
    /// output plan names it, instead of probing candidate names.
    #[must_use]
    pub fn with_logits_output(mut self, name: Option<&'static str>) -> Self {
        self.logits_output = name;
        self
    }

    /// Build a sampler. Loads the sampler MEF at `mef_path` through `rt`
    /// and initializes it. Subsequent calls to [`sample`](Self::sample)
    /// dispatch this model.
    ///
    /// `vocab_size` is the per-row width of the grammar bitmask buffer when
    /// the MEF is grammar-capable; for a plain MEF it is unused (the sampler
    /// reads vocab from the logits tensor shape). `sampleable_vocab` is the
    /// exclusive bound on real token ids; ids past it are `lm_head` padding
    /// rows, kept out of the sample by seeding the bitmask from
    /// [`SampleableMask`]. The MEF is introspected for its input count: a
    /// count of at least [`GRAMMAR_SAMPLER_MIN_INPUT_COUNT`] means it carries
    /// the bitmask input and grammar masks are enforced.
    ///
    /// `placement` is where the sampler graph's layouts place its inputs.
    /// `Host` stages them in host memory and copies the logits to the host
    /// before each dispatch. `Device` stages them on the accelerator.
    ///
    /// `min_tokens_eos` says the MEF's last input is MAX's `min_tokens_mask`,
    /// which the input count cannot tell from a bitmask, and names the EOS
    /// ids it blocks.
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        vocab_size: usize,
        sampleable_vocab: usize,
        max_batch_size: usize,
        rt: &mut dyn RuntimeBridge,
        mef_path: &str,
        params: &SamplerConfig,
        placement: SamplerPlacement,
        min_tokens_eos: Option<&[i64]>,
    ) -> Self {
        let compiled_model = rt.load_mef(mef_path);
        let model_handle = rt.init_mef(&compiled_model);
        let input_count = rt.model_input_count(&compiled_model);
        let abi = input_count.map_or(SamplerAbi::Plain, |n| {
            SamplerAbi::from_input_count(n - usize::from(min_tokens_eos.is_some()))
        });
        let bitmask_capable = abi.grammar();
        if let Some(n) = input_count {
            tracing::info!(
                input_count = n,
                bitmask_capable,
                penalty_capable = abi.penalties(),
                min_tokens_mask = min_tokens_eos.is_some(),
                "GPU sampler MEF loaded"
            );
        } else {
            warn!(
                "GPU sampler MEF input count not introspectable; assuming \
             no grammar support"
            );
        }
        if !bitmask_capable && sampleable_vocab < vocab_size {
            // The plain 9-slot MEF samples over the raw logits, so the
            // padding-row bound cannot be expressed from the host. The
            // scheduler's streamable-id check still fails such a token
            // loudly, but serving this model wants a grammar-capable MEF.
            warn!(
                vocab_size,
                sampleable_vocab,
                "sampler MEF has no bitmask input: {} lm_head padding rows \
                 stay sampleable on the GPU",
                vocab_size - sampleable_vocab,
            );
        }
        let max_rows = i64::try_from(max_batch_size).expect("max_batch_size fits in i64");
        let mut inputs: Vec<InputDescriptor<SamplerInput>> = ParamTensor::ALL
            .into_iter()
            .map(|which| {
                let spec = which.spec();
                InputDescriptor::new(
                    SamplerInput::Param(which),
                    spec.dtype,
                    &which.shape(max_rows),
                    &[0],
                    spec.name,
                )
            })
            .collect();
        if bitmask_capable {
            let packed = i64::try_from(vocab_size.div_ceil(32)).expect("packed_vocab fits in i64");
            inputs.push(InputDescriptor::new(
                SamplerInput::Bitmask,
                Dtype::Int32,
                &[max_rows, packed],
                &[0],
                "_samp_bitmask",
            ));
        }
        let (stager, host_inputs) = if placement == SamplerPlacement::Host {
            (
                GraphInputStager::new(rt, "_samp", Vec::new(), DeviceBacking::Stable),
                HostInputs::new(&host_regions(
                    max_rows,
                    max_batch_size,
                    vocab_size,
                    bitmask_capable,
                )),
            )
        } else {
            (
                GraphInputStager::new(rt, "_samp", inputs, DeviceBacking::Stable),
                HostInputs::new(&[]),
            )
        };
        Self {
            persistent_sampler_inputs: TensorMapHandle::null(),
            stager,
            host_inputs,
            penalty_host: Vec::new(),
            penalty_tensors: Vec::new(),
            penalty_buffers: [const { None }; PENALTY_INPUT_COUNT],
            min_tokens_eos: min_tokens_eos.map(SmallVec::from_slice),
            min_tokens_buffer: None,
            min_tokens_tensor: None,
            min_tokens_host: Vec::new(),
            min_tokens_inert_rows: None,
            input_count,
            model_handle,
            compiled_model,
            vocab_size,
            sampleable_vocab,
            max_batch_size,
            cached_output_name: None,
            logits_output: None,
            abi,
            sampleable: SampleableMask::new(vocab_size, sampleable_vocab),
            bitmask_host: Vec::new(),
            bitmask_dirty: Vec::new(),
            max_k: Box::new(DEFAULT_TOP_K),
            min_top_p: Box::new(DEFAULT_TOP_P),
            fallback: params.clone(),
            current_batch_size: 0,
        }
    }

    /// The MEF's declared input count, `None` when the runtime cannot read it.
    /// Both capability flags are guesses when this is `None`.
    #[must_use]
    pub fn input_count(&self) -> Option<usize> {
        self.input_count
    }

    /// Whether the MEF carries the grammar bitmask input, and so the
    /// padding-row bound.
    #[must_use]
    pub fn bitmask_capable(&self) -> bool {
        self.abi.grammar()
    }

    /// Whether the MEF applies presence/frequency penalties.
    #[must_use]
    pub fn penalty_capable(&self) -> bool {
        self.abi.penalties()
    }

    /// Upload this step's penalty CSRs and wire them. An all-unpenalized batch
    /// reuses the inert tensors already wired for its size: the graph's
    /// `update_frequency_data` writes into them, but zero penalties make that
    /// a no-op.
    fn update_penalties(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        batch: &ReadyBatch,
        size_changed: bool,
    ) {
        let base = self.abi.penalty_slot();
        let (SamplerAbi::Penalties { inert_rows } | SamplerAbi::GrammarPenalties { inert_rows }) =
            &mut self.abi
        else {
            if batch.sequences.iter().any(|s| s.penalty.is_some()) {
                static WARNED: std::sync::Once = std::sync::Once::new();
                warn_penalties_ignored(&WARNED, "sampler MEF built without penalty inputs");
            }
            return;
        };
        let rows = batch.sequences.len();
        let inert = batch
            .sequences
            .iter()
            .all(|s| s.penalty.as_deref().is_none_or(|p| p.penalties.is_no_op()));
        if inert && !size_changed && *inert_rows == Some(rows) {
            return;
        }
        let mut csr = PenaltyCsr::per_row(batch.sequences.iter().map(|s| s.penalty.as_deref()));
        let entries = csr.data.len().max(1);
        csr.pad_to(entries);
        let mut repetition =
            PenaltyCsr::per_row_repetition(batch.sequences.iter().map(|s| s.penalty.as_deref()));
        let repetition_entries = repetition.data.len().max(1);
        repetition.pad_to(repetition_entries);
        let n = i64::try_from(rows).expect("batch fits in i64");
        let e = i64::try_from(entries).expect("penalty entries fit in i64");
        let r = i64::try_from(repetition_entries).expect("penalty entries fit in i64");
        let specs: [PenaltyInput<'_>; PENALTY_INPUT_COUNT] = [
            (
                "_samp_penalty_data",
                as_bytes(csr.data.as_flattened()),
                smallvec![e, 2],
                Dtype::Int32,
            ),
            (
                "_samp_penalty_offsets",
                as_bytes(&csr.offsets),
                smallvec![n + 1],
                Dtype::Uint32,
            ),
            (
                "_samp_repetition_data",
                as_bytes(repetition.data.as_flattened()),
                smallvec![r, 2],
                Dtype::Int32,
            ),
            (
                "_samp_repetition_offsets",
                as_bytes(&repetition.offsets),
                smallvec![n + 1],
                Dtype::Uint32,
            ),
            (
                "_samp_frequency_penalty",
                as_bytes(&csr.frequency),
                smallvec![n],
                Dtype::Float32,
            ),
            (
                "_samp_presence_penalty",
                as_bytes(&csr.presence),
                smallvec![n],
                Dtype::Float32,
            ),
            (
                "_samp_repetition_penalty",
                as_bytes(&repetition.repetition),
                smallvec![n],
                Dtype::Float32,
            ),
        ];
        if self.host_inputs.is_empty() {
            self.penalty_tensors = specs
                .into_iter()
                .enumerate()
                .map(|(slot, (name, bytes, shape, dtype))| {
                    stage_penalty_tensor(
                        rt,
                        &mut self.penalty_buffers[slot],
                        name,
                        bytes,
                        &shape,
                        dtype,
                    )
                })
                .collect();
            for (i, tensor) in self.penalty_tensors.iter().enumerate() {
                rt.wire_slot(&mut self.persistent_sampler_inputs, base + i, tensor);
            }
        } else {
            wire_host_penalties(
                rt,
                &mut self.persistent_sampler_inputs,
                &mut self.penalty_host,
                base,
                &specs,
            );
        }
        *inert_rows = inert.then_some(rows);
    }

    /// Upload this step's `min_tokens_mask`, one `(row, EOS id)` pair per id a
    /// row must not sample, and wire it last. A step with no pair reuses the
    /// empty mask already wired for its size.
    fn update_min_tokens(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        batch: &ReadyBatch,
        size_changed: bool,
    ) {
        let Some(eos) = &self.min_tokens_eos else {
            return;
        };
        let rows = batch.sequences.len();
        let pairs: Vec<[i32; 2]> = batch
            .sequences
            .iter()
            .enumerate()
            .filter(|(_, s)| s.blocks_eos)
            .flat_map(|(row, _)| {
                let row = i32::try_from(row).expect("batch row fits in i32");
                eos.iter()
                    .map(move |&id| [row, i32::try_from(id).expect("EOS id fits in i32")])
            })
            .collect();
        if pairs.is_empty() && !size_changed && self.min_tokens_inert_rows == Some(rows) {
            return;
        }
        let slot = self.abi.input_count();
        let n = i64::try_from(pairs.len()).expect("mask pairs fit in i64");
        let bytes = as_bytes(pairs.as_flattened());
        if self.host_inputs.is_empty() {
            let tensor = stage_penalty_tensor(
                rt,
                &mut self.min_tokens_buffer,
                "_samp_min_tokens_mask",
                bytes,
                &[n, 2],
                Dtype::Int32,
            );
            rt.wire_slot(&mut self.persistent_sampler_inputs, slot, &tensor);
            self.min_tokens_tensor = Some(tensor);
        } else {
            wire_host_penalties(
                rt,
                &mut self.persistent_sampler_inputs,
                &mut self.min_tokens_host,
                slot,
                &[(
                    "_samp_min_tokens_mask",
                    bytes,
                    smallvec![n, 2],
                    Dtype::Int32,
                )],
            );
        }
        self.min_tokens_inert_rows = pairs.is_empty().then_some(rows);
    }

    /// Stage this step's per-batch inputs and send them in one go.
    ///
    /// One row per sequence: each row's sampling parameters are copied
    /// from its [`SequenceInfo::sampling`], where the scheduler has already
    /// resolved overrides against the engine defaults and advanced the seed by
    /// the logical context length. Greedy rows (`temperature == 0.0`) snap to
    /// effective `top_k == 1` so the sampler MEF takes its argmax fast path.
    /// The rank-0 `max_k` scalar is the maximum effective row `top_k` and
    /// `min_top_p` the minimum row `top_p`, keeping the MEF's global bounds
    /// consistent with the per-row tensors.
    ///
    /// All six parameters are staged every step, as MAX does: they share one
    /// arena, so that is one small copy. The grammar bitmask is re-seeded from
    /// [`SampleableMask`] when the batch size changes (every real token id
    /// allowed, `lm_head` padding ids denied), and otherwise staged only on a
    /// step where [`refresh_bitmask_host`] rewrote a row, so unconstrained
    /// decoding copies nothing for it. A mask not staged keeps the bytes the
    /// sampler last read.
    fn stage_batch_inputs(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        batch: &ReadyBatch,
        size_changed: bool,
    ) {
        let batch_size = batch.sequences.len();
        assert!(
            batch_size <= self.max_batch_size,
            "GPUSampler: batch_size {batch_size} exceeds max {max}",
            max = self.max_batch_size,
        );
        let params = RowSamplingParams::from_sequences(&batch.sequences, &self.fallback);
        let rows = i64::try_from(batch_size).expect("batch_size fits in i64");

        let mut stage_bitmask = false;
        if self.abi.grammar() {
            if size_changed {
                self.bitmask_host = self.sampleable.filled_rows(batch_size);
                self.bitmask_dirty = vec![false; batch_size];
                stage_bitmask = true;
            }
            stage_bitmask |= refresh_bitmask_host(
                &mut self.bitmask_host,
                &mut self.bitmask_dirty,
                &self.sampleable,
                &batch.sequences,
            );
        }

        if !self.host_inputs.is_empty() {
            self.stage_host_inputs(rt, &params, rows, stage_bitmask);
            *self.max_k = params.max_k;
            *self.min_top_p = params.min_top_p;
            self.current_batch_size = batch_size;
            return;
        }
        let mut st = self.stager.begin(rt);
        for which in ParamTensor::ALL {
            which.stage(&mut st, &params, rows);
        }
        if stage_bitmask {
            let w = i64::try_from(self.vocab_size.div_ceil(32)).expect("packed_vocab fits in i64");
            st.put(SamplerInput::Bitmask, &[rows, w], &self.bitmask_host);
        }
        let _sent = st.send();

        *self.max_k = params.max_k;
        *self.min_top_p = params.min_top_p;
        self.current_batch_size = batch_size;
    }

    /// Writes each parameter's rows into the host arena and wires it at its
    /// slot.
    fn stage_host_inputs(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        params: &RowSamplingParams,
        rows: i64,
        stage_bitmask: bool,
    ) {
        let map = &mut self.persistent_sampler_inputs;
        for which in ParamTensor::ALL {
            let spec = which.spec();
            let shape = which.shape(rows);
            let bytes: &[u8] = match which {
                ParamTensor::PrevTokens => as_bytes(&params.prev_tokens),
                ParamTensor::TopK => as_bytes(&params.top_k),
                ParamTensor::Temperature => as_bytes(&params.temperature),
                ParamTensor::TopP => as_bytes(&params.top_p),
                ParamTensor::MinP => as_bytes(&params.min_p),
                ParamTensor::Seed => as_bytes(&params.seed),
            };
            self.host_inputs
                .write(rt, map, which.slot(), &shape, spec.dtype, bytes);
        }
        if stage_bitmask {
            let w = i64::try_from(self.vocab_size.div_ceil(32)).expect("packed_vocab fits in i64");
            let bytes = as_bytes(&self.bitmask_host);
            self.host_inputs
                .write(rt, map, BITMASK_SLOT, &[rows, w], Dtype::Int32, bytes);
        }
    }

    /// Refresh every per-batch input for this step.
    ///
    /// A value change copies bytes into a buffer whose address does not move, so
    /// nothing needs re-pointing. Only a batch-size change re-slices the views,
    /// and that already rebuilds the whole map.
    fn refresh_batch_params(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        batch: &ReadyBatch,
        size_changed: bool,
    ) {
        if self.host_inputs.is_empty() {
            self.stage_batch_inputs(rt, batch, size_changed);
            if size_changed {
                self.rebuild_sampler_input_map(rt);
            }
        } else {
            // The host arena wires into the map itself, so the map must
            // exist before the first staging. A device stager's views need
            // their buffers staged first.
            if size_changed {
                self.rebuild_sampler_input_map(rt);
            }
            self.stage_batch_inputs(rt, batch, size_changed);
        }
        self.update_penalties(rt, batch, size_changed);
        self.update_min_tokens(rt, batch, size_changed);
    }

    fn extract_logits(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        output_map: &mut TensorMapHandle,
    ) -> Option<TensorHandle> {
        if let Some(name) = self.logits_output {
            let t = rt.get_tensor_from_map(output_map, name);
            self.cached_output_name = Some(name);
            return (!t.is_null()).then_some(t);
        }
        if let Some(name) = self.cached_output_name {
            let t = rt.get_tensor_from_map(output_map, name);
            if !t.is_null() {
                return Some(t);
            }
            self.cached_output_name = None;
        }
        for &name in LOGITS_NAME_CANDIDATES {
            let t = rt.get_tensor_from_map(output_map, name);
            if !t.is_null() {
                self.cached_output_name = Some(name);
                return Some(t);
            }
        }
        None
    }

    fn rebuild_sampler_input_map(&mut self, rt: &mut dyn RuntimeBridge) {
        let mut map = rt
            .create_input_map(self.abi.input_count() + usize::from(self.min_tokens_eos.is_some()));
        if !self.host_inputs.is_empty() {
            // `input0` is a placeholder, overwritten with the host logits
            // in `sample_from` each step. The per-row slots are wired by
            // `stage_host_inputs`, which runs after this on a size change.
            // SAFETY: `max_k` and `min_top_p` are boxed; their addresses remain
            // stable until the map is rewired or dropped, both of which release the
            // slot.
            unsafe {
                let max_k_ptr = ptr::from_mut::<i64>(&mut *self.max_k);
                rt.wire_scalar_slot(&mut map, 3, max_k_ptr.cast::<u8>(), &[], Dtype::Int64);
                let min_top_p_ptr = ptr::from_mut::<f32>(&mut *self.min_top_p);
                rt.wire_scalar_slot(&mut map, 6, min_top_p_ptr.cast::<u8>(), &[], Dtype::Float32);
            }
            self.persistent_sampler_inputs = map;
            return;
        }
        // `input0` is a placeholder — overwritten with the live logits
        // tensor in `sample()` each step.
        let prev = self
            .stager
            .view(rt, SamplerInput::Param(ParamTensor::PrevTokens), 0);
        rt.wire_slot(&mut map, 0, prev);
        for which in ParamTensor::ALL {
            let view = self.stager.view(rt, SamplerInput::Param(which), 0);
            rt.wire_slot(&mut map, which.slot(), view);
        }
        // SAFETY: `max_k` and `min_top_p` are boxed; their addresses remain
        // stable until the map is rewired or dropped, both of which release the
        // slot.
        unsafe {
            let max_k_ptr = ptr::from_mut::<i64>(&mut *self.max_k);
            rt.wire_scalar_slot(&mut map, 3, max_k_ptr.cast::<u8>(), &[], Dtype::Int64);
            let min_top_p_ptr = ptr::from_mut::<f32>(&mut *self.min_top_p);
            rt.wire_scalar_slot(&mut map, 6, min_top_p_ptr.cast::<u8>(), &[], Dtype::Float32);
        }
        if self.abi.grammar() {
            let view = self.stager.view(rt, SamplerInput::Bitmask, 0);
            rt.wire_slot(&mut map, BITMASK_SLOT, view);
        }
        self.persistent_sampler_inputs = map;
    }
}

impl Sampler for GPUSampler {
    fn sample(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        output_map: &mut TensorMapHandle,
        batch: &ReadyBatch,
    ) -> SmallVec<[SampledToken; 32]> {
        let size_changed = batch.batch_size() != self.current_batch_size;
        self.refresh_batch_params(rt, batch, size_changed);
        self.sample_from(rt, output_map, batch)
    }

    fn score_labels(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        output_map: &mut TensorMapHandle,
        batch: &ReadyBatch,
    ) {
        let logits = self.extract_logits(rt, output_map);
        score_label_rows(
            rt,
            logits.as_ref(),
            self.vocab_size,
            self.sampleable_vocab,
            batch,
        );
    }

    fn label_logits(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        output_map: &mut TensorMapHandle,
    ) -> Option<LabelLogits> {
        Some(LabelLogits {
            logits: self.extract_logits(rt, output_map)?,
            vocab_size: self.vocab_size,
            sampleable_vocab: self.sampleable_vocab,
        })
    }

    fn dispatch_async_from(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        output_map: &mut TensorMapHandle,
        batch: &ReadyBatch,
    ) -> Option<AsyncExecToken> {
        phase!(Phase::SamplerSample);
        // A host sampler samples from a blocking D2H, not the in-flight map.
        if !self.host_inputs.is_empty() {
            return None;
        }
        // Same refresh as `sample()`: parameters and this step's grammar
        // filter, then the logits wire.
        let size_changed = batch.batch_size() != self.current_batch_size;
        self.refresh_batch_params(rt, batch, size_changed);
        let logits_tensor = self.extract_logits(rt, output_map)?;
        rt.wire_slot(&mut self.persistent_sampler_inputs, 0, &logits_tensor);
        Some(rt.execute_model_async_with(&self.model_handle, &mut self.persistent_sampler_inputs))
    }

    fn dispatch_chained(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        forward: &AsyncExecToken,
        batch: &ReadyBatch,
    ) -> Option<AsyncExecToken> {
        // A host sampler cannot chain onto the forward's device logits.
        if !self.host_inputs.is_empty() {
            return None;
        }
        // The artifact's output tree declares the logits output, so its boot
        // chains from the first step; the registry's learns the name from a
        // dispatch off an awaited map.
        let logits = self.logits_output.or(self.cached_output_name)?;
        phase!(Phase::SamplerSample);
        let size_changed = batch.batch_size() != self.current_batch_size;
        self.refresh_batch_params(rt, batch, size_changed);
        // Slot 0 (`input0`) takes the forward's logits in place of the last
        // step's wire.
        Some(rt.execute_chained_async_keep(
            forward,
            &self.model_handle,
            &mut self.persistent_sampler_inputs,
            logits,
            "input0",
        ))
    }

    fn capabilities(&self) -> SamplerCapabilities {
        SamplerCapabilities {
            grammar_masks: self.abi.grammar(),
            // Every per-row parameter slot feeds MAX's sampling graph (struct doc).
            sampling_params: true,
            min_tokens_mask: self.min_tokens_eos.is_some(),
        }
    }
}

impl GPUSampler {
    /// The body of `sample()` after the per-batch parameter refresh: wire the
    /// logits into slot 0, dispatch the sampler MEF, copy tokens to host.
    fn sample_from(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        output_map: &mut TensorMapHandle,
        batch: &ReadyBatch,
    ) -> SmallVec<[SampledToken; 32]> {
        // The sampler's own GPU work (grammar-mask update, logits wiring, the
        // sampler MEF dispatch, D2H) — nested under the executor's coarse
        // `Executor::sample` range so the sampler MEF is distinguishable on the
        // timeline from the surrounding host-side sample bookkeeping.
        phase!(Phase::SamplerSample);
        let batch_size = batch.batch_size();

        let Some(logits_tensor) = self.extract_logits(rt, output_map) else {
            warn!("GPU sampler: could not find logits in output map");
            return SmallVec::from_elem(SampledToken::unusable(), batch_size);
        };

        if let Some(path) = std::env::var_os(LOGITS_FILE_ENV) {
            dump_logit_tensor(rt, &logits_tensor, &path, self.vocab_size, batch);
        }

        if !self.host_inputs.is_empty() {
            // The host copy is what the dispatch reads. The handle stays
            // alive until the dispatch returns.
            let host = rt.copy_tensor_to_host(&logits_tensor);
            if host.is_null() {
                warn!("host sampler: failed to copy logits to host");
                return SmallVec::from_elem(SampledToken::unusable(), batch_size);
            }
            // The copy is enqueued, not awaited, so the host dispatch would
            // race it. This waits on every device, which is safe only because
            // boot refuses overlap with a host sampler. Allowing overlap
            // needs a stream or event wait on this copy instead.
            rt.synchronize_devices();
            rt.wire_slot(&mut self.persistent_sampler_inputs, 0, &host);
            let mut sampler_output = rt.execute_model_with(
                batch.batch_id,
                &self.model_handle,
                &mut self.persistent_sampler_inputs,
            );
            // The sampler ran on the host, so its output is already
            // host-resident and a copy would race the read.
            let token_tensor = rt.get_tensor_from_map(&mut sampler_output, "output0");
            if token_tensor.is_null() {
                warn!("host sampler: sampler output map has no output0 token tensor");
                return SmallVec::from_elem(SampledToken::unusable(), batch_size);
            }
            return decode_host_token_tensor(rt, &token_tensor, batch_size, "host sampler");
        }

        rt.wire_slot(&mut self.persistent_sampler_inputs, 0, &logits_tensor);

        let mut sampler_output = rt.execute_model_with(
            batch.batch_id,
            &self.model_handle,
            &mut self.persistent_sampler_inputs,
        );

        decode_sampler_output(rt, &mut sampler_output, batch_size, "GPU sampler")
    }
}

// ===== Tests =================================================================

#[cfg(test)]
mod tests {
    // SmallVec literals fire `clippy::cast_possible_truncation` on each
    // index assertion; tests are bounded and the casts are intentional.
    #![allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]

    use super::*;

    /// Test token `tok`'s bit in a packed allowlist (`&[u32]`, LSB-first, set bit =
    /// allowed, `formatspec_engine::TokenMask`'s layout). Token `tok`'s bit is
    /// word `tok >> 5`, bit `tok & 31`. Fail-closed: a token whose word is beyond
    /// the mask length is disallowed, so a padding logit past the mask never wins.
    #[inline]
    fn token_allowed(mask: &[u32], tok: usize) -> bool {
        mask.get(tok >> 5)
            .is_some_and(|w| (w >> (tok & 31)) & 1 == 1)
    }

    /// Per-row ids, `None` where the row produced no usable token.
    fn ids(row: &[SampledToken]) -> Vec<Option<i64>> {
        row.iter().map(|t| t.get()).collect()
    }

    #[test]
    fn logit_dump_preserves_all_columns_and_request_mapping() {
        use engine_core::test_util::{FakeBridge as CoreFakeBridge, FakeTensorMeta};

        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path =
            std::env::temp_dir().join(format!("mach-logits-{}-{nonce}.bin", std::process::id()));
        let mut batch = uniform_batch(2, SamplerConfig::default());
        batch.sequences[0].id = engine_core::request::RequestId(71);
        batch.sequences[0].cached_token_count = 13;
        batch.sequences[0].active_tokens.extend_from_slice(&[4, 5]);
        batch.sequences[1].id = engine_core::request::RequestId(99);
        batch.sequences[1].cached_token_count = 27;
        batch.sequences[1].active_tokens.push(6);
        let values = [1.0_f32, -2.0, 3.5, 4.0, 0.0, -8.0];
        for dtype in [Dtype::Float32, Dtype::Bfloat16] {
            let data: Vec<u8> = match dtype {
                Dtype::Float32 => values
                    .iter()
                    .flat_map(|value| value.to_ne_bytes())
                    .collect(),
                Dtype::Bfloat16 => values
                    .iter()
                    .flat_map(|value| ((value.to_bits() >> 16) as u16).to_ne_bytes())
                    .collect(),
                _ => unreachable!(),
            };
            let mut bridge = CoreFakeBridge::new();
            bridge.set_tensor_meta(
                1,
                FakeTensorMeta {
                    dtype,
                    num_elements: 6,
                    data,
                },
            );
            let tensor = TensorHandle::test_sentinel(1);
            dump_logit_tensor(&mut bridge, &tensor, path.as_os_str(), 3, &batch);
            assert_eq!(bridge.copy_tensor_to_host_calls(), 1);
        }
        let actual = std::fs::read(&path).unwrap();
        std::fs::remove_file(path).unwrap();
        let mut expected = Vec::new();
        for _ in 0..2 {
            for (row, (request_id, sequence_length)) in values
                .as_chunks::<3>()
                .0
                .iter()
                .zip([(71_u64, 15_u64), (99, 28)])
            {
                expected.extend_from_slice(b"MLG1");
                expected.extend_from_slice(&3_u32.to_le_bytes());
                expected.extend_from_slice(&request_id.to_le_bytes());
                expected.extend_from_slice(&sequence_length.to_le_bytes());
                for value in row {
                    expected.extend_from_slice(&value.to_le_bytes());
                }
            }
        }
        assert_eq!(actual, expected);
    }

    /// Rows the device produced are still delivered; only the rest are marked.
    #[test]
    fn the_input_count_names_bitmask_and_penalties() {
        assert_eq!(SamplerAbi::from_input_count(9), SamplerAbi::Plain);
        assert_eq!(SamplerAbi::from_input_count(10), SamplerAbi::Grammar);
        assert_eq!(
            SamplerAbi::from_input_count(16),
            SamplerAbi::Penalties { inert_rows: None }
        );
        assert_eq!(
            SamplerAbi::from_input_count(17),
            SamplerAbi::GrammarPenalties { inert_rows: None }
        );
    }

    #[test]
    fn decode_sampler_output_marks_every_failure_unusable() {
        use engine_core::test_util::{FakeBridge as CoreFakeBridge, FakeTensorMeta};

        // No `output0` tensor at all.
        let mut bridge = CoreFakeBridge::new();
        let mut map = TensorMapHandle::null();
        assert_eq!(
            ids(&decode_sampler_output(&mut bridge, &mut map, 3, "test")),
            [None, None, None],
        );

        // Short tensor: keep row 0, mark the rest.
        let mut bridge = CoreFakeBridge::new();
        bridge.set_map_lookup("output0", 1);
        bridge.set_tensor_meta(
            1,
            FakeTensorMeta {
                dtype: Dtype::Int64,
                num_elements: 1,
                data: 7_i64.to_ne_bytes().to_vec(),
            },
        );
        assert_eq!(
            ids(&decode_sampler_output(&mut bridge, &mut map, 3, "test")),
            [Some(7), None, None],
        );

        // Unreadable dtype.
        let mut bridge = CoreFakeBridge::new();
        bridge.set_map_lookup("output0", 1);
        bridge.set_tensor_meta(
            1,
            FakeTensorMeta {
                dtype: Dtype::Float32,
                num_elements: 2,
                data: vec![0_u8; 8],
            },
        );
        assert_eq!(
            ids(&decode_sampler_output(&mut bridge, &mut map, 2, "test")),
            [None, None],
        );
    }

    #[test]
    fn decode_sampler_output_rejects_a_negative_device_id() {
        use engine_core::test_util::{FakeBridge as CoreFakeBridge, FakeTensorMeta};

        let mut bridge = CoreFakeBridge::new();
        let mut map = TensorMapHandle::null();
        bridge.set_map_lookup("output0", 1);
        let mut data = 5_i64.to_ne_bytes().to_vec();
        data.extend_from_slice(&(-3_i64).to_ne_bytes());
        bridge.set_tensor_meta(
            1,
            FakeTensorMeta {
                dtype: Dtype::Int64,
                num_elements: 2,
                data,
            },
        );
        assert_eq!(
            ids(&decode_sampler_output(&mut bridge, &mut map, 2, "test")),
            [Some(5), None],
        );
    }

    #[test]
    fn argmax_sampler_construct() {
        let sampler = ArgmaxSampler::new(32_000, 32_000);
        assert_eq!(sampler.vocab_size, 32_000);
        assert!(sampler.cached_output_name.is_none());
    }

    // Compile-time check that the public samplers satisfy the trait
    // bounds — including the `Send + Sync` requirement.
    #[test]
    fn samplers_are_send_sync() {
        fn assert_sampler<T: Sampler>() {}
        assert_sampler::<ArgmaxSampler>();
        assert_sampler::<GPUSampler>();
    }

    /// Minimal `RuntimeBridge` impl that drives the non-GPU paths of
    /// `GPUSampler::update_params`: stub `load_mef` / `init_mef` /
    /// `upload_to_gpu` to null handles, leave everything else
    /// `unimplemented!()`.
    #[derive(Default)]
    struct FakeBridge {
        upload_log: Vec<(String, Dtype)>,
        /// Input count returned by `model_input_count` (drives
        /// `bitmask_capable`). `None` → not introspectable.
        sampler_input_count: Option<usize>,
        /// `(name, shape, dtype)` per `alloc_gpu_tensor`.
        alloc_log: Vec<(String, Vec<i64>, Dtype)>,
        /// Slot counts requested via `create_input_map`.
        input_map_slots: Vec<usize>,
        /// Slot indices wired via `wire_slot`.
        wired_slots: Vec<usize>,
        /// Slot indices wired via `wire_scalar_slot`, a host buffer each.
        scalar_slots: Vec<usize>,
        /// Number of H2D copies: `copy_to_tensor`, and the stager's range copies.
        copy_to_tensor_calls: usize,
        /// `(byte offset, bytes)` of every range copy, in issue order. Views are
        /// null here, so the offset into the sampler's one arena is what tells
        /// a parameter copy from a bitmask copy.
        range_copies: Vec<(usize, Vec<u8>)>,
        /// Latest bytes uploaded per tensor name (`shape`, `dtype`, raw bytes),
        /// so tests can assert the exact per-row values marshalled to the GPU.
        uploads: std::collections::HashMap<String, (Vec<i64>, Dtype, Vec<u8>)>,
        /// Bytes copied into a persistent buffer, in call order.
        copies: Vec<Vec<u8>>,
        /// `(byte offset, shape, dtype)` per `create_view_at`.
        views: std::sync::Mutex<Vec<(usize, Vec<i64>, Dtype)>>,
        /// `(forward output, sampler input)` per chained dispatch.
        chained: Vec<(String, String)>,
    }

    /// An in-flight handle on nothing, which drops as a no-op.
    fn inert_token() -> AsyncExecToken {
        unsafe fn free(_: *mut std::ffi::c_void) {}
        // SAFETY: a null handle; `Drop` skips it.
        unsafe { AsyncExecToken::new(ptr::null_mut(), free) }
    }

    fn dtype_size(dtype: Dtype) -> usize {
        match dtype {
            Dtype::Int64 | Dtype::Uint64 => 8,
            Dtype::Float32 | Dtype::Int32 | Dtype::Uint32 => 4,
            other => panic!("unexpected sampler dtype in test bridge: {other:?}"),
        }
    }

    impl RuntimeBridge for FakeBridge {
        fn target_checkpoint_identity(&self) -> engine_core::CheckpointIdentity {
            engine_core::CheckpointIdentity::Unrecorded
        }
        fn alloc_gpu_tensor(&mut self, name: &str, shape: &[i64], dtype: Dtype) -> TensorHandle {
            self.alloc_log
                .push((name.to_string(), shape.to_vec(), dtype));
            TensorHandle::null()
        }
        fn model_input_count(&self, _: &CompiledModelHandle) -> Option<usize> {
            self.sampler_input_count
        }
        fn upload_to_gpu(
            &mut self,
            name: &str,
            data: &[u8],
            shape: &[i64],
            dtype: Dtype,
        ) -> TensorHandle {
            self.upload_log.push((name.to_string(), dtype));
            let elems: usize = shape
                .iter()
                .map(|&d| usize::try_from(d).expect("tensor dim is non-negative"))
                .product();
            let nbytes = elems * dtype_size(dtype);
            let bytes = data[..nbytes].to_vec();
            self.uploads
                .insert(name.to_string(), (shape.to_vec(), dtype, bytes));
            TensorHandle::null()
        }
        /// Null, like every handle this fake hands out: a non-null one would
        /// segfault on drop through `CAPIHandle`'s unconditional free. That is
        /// also why a copy cannot be attributed to a named parameter here, and
        /// why the per-parameter assertions live on `RowSamplingParams` instead.
        fn create_view(&self, _: &TensorHandle, _: &[i64], _: Dtype) -> TensorHandle {
            TensorHandle::null()
        }
        fn create_view_at(
            &self,
            _: &TensorHandle,
            offset: usize,
            shape: &[i64],
            dtype: Dtype,
        ) -> TensorHandle {
            self.views
                .lock()
                .expect("view log")
                .push((offset, shape.to_vec(), dtype));
            TensorHandle::null()
        }
        fn zero_tensor_range(&mut self, _: &TensorHandle, _: usize, _: usize) {
            unimplemented!("zero_tensor_range: no state pool in sampler tests")
        }
        fn copy_tensor_range(
            &mut self,
            _: &TensorHandle,
            _: usize,
            _: &TensorHandle,
            _: usize,
            _: usize,
        ) {
            unimplemented!("copy_tensor_range: no state pool in sampler tests")
        }
        fn copy_to_tensor(&mut self, _: &TensorHandle, src: &[u8]) {
            self.copy_to_tensor_calls += 1;
            self.copies.push(src.to_vec());
        }
        unsafe fn copy_to_tensor_range(
            &mut self,
            _: &TensorHandle,
            dst_offset: usize,
            src: *const u8,
            len: usize,
        ) {
            self.copy_to_tensor_calls += 1;
            // SAFETY: the stager hands `len` live bytes at `src`.
            let bytes = unsafe { std::slice::from_raw_parts(src, len) }.to_vec();
            self.range_copies.push((dst_offset, bytes));
        }
        fn create_input_map(&mut self, num_slots: usize) -> TensorMapHandle {
            self.input_map_slots.push(num_slots);
            TensorMapHandle::null()
        }
        fn wire_slot(&mut self, _: &mut TensorMapHandle, slot_idx: usize, _: &TensorHandle) {
            self.wired_slots.push(slot_idx);
        }
        unsafe fn wire_scalar_slot(
            &mut self,
            _: &mut TensorMapHandle,
            slot_idx: usize,
            _: *mut u8,
            _: &[i64],
            _: Dtype,
        ) {
            self.scalar_slots.push(slot_idx);
        }
        fn execute_model(&mut self, _: u64, _: &mut TensorMapHandle) -> TensorMapHandle {
            unimplemented!()
        }
        fn execute_model_with(
            &mut self,
            _: u64,
            _: &ModelHandle,
            _: &mut TensorMapHandle,
        ) -> TensorMapHandle {
            unimplemented!()
        }
        fn capture_graph(&mut self, _: u64, _: u64, _: &mut TensorMapHandle) -> TensorMapHandle {
            unimplemented!()
        }
        fn replay_graph(&mut self, _: u64, _: u64, _: &mut TensorMapHandle) {
            unimplemented!()
        }
        fn get_tensor_from_map(&mut self, _: &mut TensorMapHandle, _: &str) -> TensorHandle {
            unimplemented!()
        }
        fn copy_tensor_to_host(&mut self, _: &TensorHandle) -> TensorHandle {
            unimplemented!()
        }
        fn tensor_dtype(&self, _: &TensorHandle) -> Dtype {
            unimplemented!()
        }
        fn tensor_num_elements(&self, _: &TensorHandle) -> usize {
            unimplemented!()
        }
        unsafe fn tensor_data(&self, _: &TensorHandle) -> *const u8 {
            unimplemented!()
        }
        fn load_mef(&mut self, _: &str) -> CompiledModelHandle {
            CompiledModelHandle::null()
        }
        fn init_mef(&mut self, _: &CompiledModelHandle) -> ModelHandle {
            ModelHandle::null()
        }
        unsafe fn init_mef_with_weights(
            &mut self,
            _: &CompiledModelHandle,
            _: &[&str],
            _: &[*const u8],
        ) -> ModelHandle {
            ModelHandle::null()
        }
        fn gpu_sm_count(&self) -> usize {
            0
        }
        fn free_gpu_memory_bytes(&self) -> usize {
            0
        }
        fn execute_chained_async_keep(
            &mut self,
            _: &AsyncExecToken,
            _: &ModelHandle,
            _: &mut TensorMapHandle,
            prev_output_name: &str,
            input_name: &str,
        ) -> AsyncExecToken {
            (self.chained).push((prev_output_name.to_owned(), input_name.to_owned()));
            inert_token()
        }
    }

    /// The ceiling every per-row buffer is allocated at.
    const FAKE_MAX_BATCH_SIZE: usize = 8;

    fn fake_sampler(rt: &mut FakeBridge) -> GPUSampler {
        GPUSampler::new(
            32_000,
            32_000,
            FAKE_MAX_BATCH_SIZE,
            rt,
            "/fake.mef",
            &SamplerConfig {
                repetition_penalty: 1.0,
                temperature: 0.0,
                top_k: 50,
                top_p: 1.0,
                min_p: 0.0,
                seed: 42,
                thinking_temperature: None,
            },
            SamplerPlacement::Device,
            None,
        )
    }

    fn sampling(temperature: f32, top_k: i64, top_p: f32, seed: u64) -> SamplerConfig {
        SamplerConfig {
            repetition_penalty: 1.0,
            temperature,
            top_k,
            top_p,
            min_p: 0.0,
            seed,
            thinking_temperature: None,
        }
    }

    fn seq_sampling(id: u64, cfg: SamplerConfig) -> SequenceInfo {
        SequenceInfo {
            id: engine_core::request::RequestId(id),
            sampling: cfg,
            ..Default::default()
        }
    }

    fn batch_from(configs: &[SamplerConfig]) -> ReadyBatch {
        let mut batch = ReadyBatch::default();
        for (i, c) in configs.iter().enumerate() {
            batch.sequences.push(seq_sampling(i as u64, c.clone()));
        }
        batch
    }

    fn uniform_batch(rows: usize, cfg: SamplerConfig) -> ReadyBatch {
        batch_from(&vec![cfg; rows])
    }

    #[test]
    fn row_params_mixed_rows_coerce_greedy_and_track_extrema() {
        // Row 0 greedy (temp 0 → effective top_k 1), rows 1/2 sampled. The
        // scalars must be the max effective top_k and the min top_p across rows,
        // and each row's seed/temperature/top_p preserved in order.
        let seqs = [
            seq_sampling(0, sampling(0.0, 50, 1.0, 100)),
            seq_sampling(1, sampling(0.7, 20, 0.9, 101)),
            seq_sampling(2, sampling(1.2, 5, 0.5, 102)),
        ];
        let p = RowSamplingParams::from_sequences(&seqs, &SamplerConfig::default());
        assert_eq!(p.top_k, vec![1, 20, 5], "greedy row coerces to top_k 1");
        assert_eq!(p.temperature, vec![0.0, 0.7, 1.2]);
        assert_eq!(p.top_p, vec![1.0, 0.9, 0.5]);
        assert_eq!(p.seed, vec![100, 101, 102]);
        assert_eq!(p.max_k, 20, "max_k is the maximum effective row top_k");
        assert!(
            (p.min_top_p - 0.5).abs() < 1e-6,
            "min_top_p is the minimum row top_p"
        );
        assert_eq!(p.prev_tokens, vec![0, 0, 0]);
        assert_eq!(p.min_p, vec![0.0; 3]);
    }

    #[test]
    fn row_params_carry_each_rows_min_p() {
        let with_min_p = |min_p, temperature| SamplerConfig {
            min_p,
            ..sampling(temperature, 50, 1.0, 7)
        };
        let seqs = [
            seq_sampling(0, with_min_p(0.1, 1.0)),
            seq_sampling(1, with_min_p(0.0, 1.0)),
            seq_sampling(2, with_min_p(0.3, 0.0)),
        ];
        let p = RowSamplingParams::from_sequences(&seqs, &SamplerConfig::default());
        assert_eq!(p.min_p, vec![0.1, 0.0, 0.3]);
        assert_eq!(
            p.top_k,
            vec![50, 50, 1],
            "a greedy row keeps the argmax path"
        );
    }

    #[test]
    fn row_params_all_greedy_scalars_are_argmax() {
        let seqs = [
            seq_sampling(0, sampling(0.0, 50, 1.0, 1)),
            seq_sampling(1, sampling(0.0, 999, 0.3, 2)),
        ];
        let p = RowSamplingParams::from_sequences(&seqs, &SamplerConfig::default());
        assert_eq!(p.top_k, vec![1, 1]);
        assert_eq!(p.max_k, 1, "an all-greedy batch samples argmax (max_k 1)");
        assert!((p.min_top_p - 0.3).abs() < 1e-6);
    }

    #[test]
    fn row_params_empty_batch_falls_back_to_defaults() {
        // No rows: the scalars must stay well-defined from the engine fallback
        // rather than the `0`/`+inf` accumulator seeds.
        let fallback = sampling(0.7, 30, 0.8, 7);
        let p = RowSamplingParams::from_sequences(&[], &fallback);
        assert!(p.top_k.is_empty());
        assert!(p.seed.is_empty());
        assert_eq!(p.max_k, 30);
        assert!((p.min_top_p - 0.8).abs() < 1e-6);

        // A greedy fallback still coerces the empty-batch scalar to argmax.
        let p = RowSamplingParams::from_sequences(&[], &SamplerConfig::default());
        assert_eq!(p.max_k, 1);
    }

    #[test]
    fn update_params_marshals_per_row_values_in_order() {
        let batch = batch_from(&[
            sampling(0.0, 50, 1.0, 100), // greedy → top_k 1
            sampling(0.7, 20, 0.9, 101),
        ]);
        let params = RowSamplingParams::from_sequences(&batch.sequences, &SamplerConfig::default());
        assert_eq!(params.top_k.as_slice(), &[1, 20]);
        assert_eq!(params.temperature.as_slice(), &[0.0, 0.7]);
        assert_eq!(params.top_p.as_slice(), &[1.0, 0.9]);
        assert_eq!(params.seed.as_slice(), &[100, 101]);
    }

    /// The bytes a step marshals are `RowSamplingParams`' vectors, so the row
    /// values are pinned here rather than through the bridge: a view handle
    /// carries no name (the fake must return null handles, since a non-null one
    /// segfaults on drop), so a copy cannot be attributed to a parameter.
    ///
    /// Greedy snapping is the part worth pinning: `temperature == 0` forces
    /// effective `top_k == 1` whatever the request asked for.
    #[test]
    fn row_values_marshal_per_row_with_greedy_snapping() {
        let fallback = SamplerConfig::default();
        let batch = batch_from(&[sampling(0.5, 8, 0.6, 200), sampling(0.0, 99, 1.0, 201)]);
        let params = RowSamplingParams::from_sequences(&batch.sequences, &fallback);

        assert_eq!(
            params.top_k.as_slice(),
            &[8, 1],
            "greedy row snaps to top_k 1"
        );
        assert_eq!(params.top_p.as_slice(), &[0.6, 1.0]);
        assert_eq!(params.seed.as_slice(), &[200, 201]);
        assert_eq!(params.temperature.as_slice(), &[0.5, 0.0]);
    }

    /// Every per-row parameter is sized at `max_batch_size` and shares one
    /// arena allocated once at construction, so a later batch is a prefix
    /// view and the addresses the map holds never move.
    #[test]
    fn param_buffers_are_allocated_once_at_max_batch_size() {
        let mut rt = FakeBridge::default();
        let sampler = fake_sampler(&mut rt);
        assert_eq!(
            rt.alloc_log,
            vec![("_samp_arena0".to_owned(), vec![6 * 256], Dtype::Uint8)],
            "six small parameters, one 256-byte-aligned region each",
        );
        for which in ParamTensor::ALL {
            let (dtype, shape) = sampler.stager.descriptor(SamplerInput::Param(which));
            assert_eq!(dtype, which.spec().dtype, "{which:?}");
            assert_eq!(
                shape[0],
                i64::try_from(FAKE_MAX_BATCH_SIZE).unwrap(),
                "{which:?} must be sized at max_batch_size, not the first batch"
            );
        }
    }

    /// `ParamTensor::ALL` is declared in discriminant order, the order the
    /// map's slots and the staging loop walk. Without this the two could drift
    /// silently.
    #[test]
    fn all_is_in_discriminant_order_so_it_can_index_the_buffers() {
        for (i, &which) in ParamTensor::ALL.iter().enumerate() {
            assert_eq!(which as usize, i, "{which:?} is out of declaration order");
        }
    }

    /// A changed value writes bytes into a buffer whose address is fixed, so no
    /// map slot is re-pointed.
    #[test]
    fn a_changed_value_copies_bytes_without_rewiring_any_slot() {
        let mut rt = FakeBridge::default();
        let mut sampler = fake_sampler(&mut rt);

        let step1 = uniform_batch(2, sampling(0.7, 20, 0.9, 100));
        sampler.refresh_batch_params(&mut rt, &step1, true);

        rt.wired_slots.clear();
        let copies_before = rt.copy_to_tensor_calls;
        let step2 = batch_from(&[sampling(0.5, 8, 0.6, 200), sampling(0.0, 99, 1.0, 201)]);
        sampler.refresh_batch_params(&mut rt, &step2, false);

        assert!(
            rt.copy_to_tensor_calls > copies_before,
            "changed rows must be copied to the device"
        );
        assert!(
            rt.wired_slots.is_empty(),
            "a fixed-address buffer needs no rewire; wired {:?}",
            rt.wired_slots
        );
    }

    /// The parameters are staged every step, as MAX does: they share one
    /// arena, so an unchanged batch costs one small copy and no rewire.
    #[test]
    fn unchanged_equal_size_batch_copies_once_and_rewires_nothing() {
        let mut rt = FakeBridge::default();
        let mut sampler = fake_sampler(&mut rt);

        let batch = batch_from(&[sampling(0.7, 20, 0.9, 100), sampling(0.0, 99, 1.0, 101)]);
        sampler.refresh_batch_params(&mut rt, &batch, true);

        rt.wired_slots.clear();
        let copies_before = rt.copy_to_tensor_calls;
        sampler.refresh_batch_params(&mut rt, &batch, false);
        assert_eq!(
            rt.copy_to_tensor_calls,
            copies_before + 1,
            "all six parameters go out in one fused copy"
        );
        assert!(
            rt.wired_slots.is_empty(),
            "unchanged rows keep the existing tensor-map slots"
        );
    }

    /// One fused copy per step in the greedy steady state, not six, and it
    /// carries this step's seeds.
    #[test]
    fn greedy_steady_state_copies_once_per_step() {
        let mut rt = FakeBridge::default();
        let mut sampler = fake_sampler(&mut rt);

        sampler.refresh_batch_params(&mut rt, &uniform_batch(4, sampling(0.0, 50, 1.0, 7)), true);
        let copies_before = rt.copy_to_tensor_calls;

        sampler.refresh_batch_params(&mut rt, &uniform_batch(4, sampling(0.0, 50, 1.0, 8)), false);
        assert_eq!(
            rt.copy_to_tensor_calls - copies_before,
            1,
            "the six parameters share one arena, so exactly one copy"
        );
        let (offset, bytes) = rt.range_copies.last().expect("a copy");
        let (_, seed_at) = sampler
            .stager
            .backing(SamplerInput::Param(ParamTensor::Seed), 0);
        let seed = &bytes[seed_at - offset..seed_at - offset + 8];
        assert_eq!(seed, 8_u64.to_ne_bytes(), "the step's seed is in the copy");
    }

    #[test]
    fn gpu_sampler_greedy_max_k_matches_effective_top_k() {
        let mut rt = FakeBridge::default();
        let mut sampler = fake_sampler(&mut rt);
        // Greedy: temperature == 0 forces effective_top_k = 1; the
        // rank-0 `max_k` scalar must follow so the sampler MEF takes
        // the consistent argmax fast path.
        sampler.stage_batch_inputs(&mut rt, &uniform_batch(4, sampling(0.0, 50, 1.0, 42)), true);
        assert_eq!(*sampler.max_k, 1, "greedy mode must set max_k = 1");
    }

    #[test]
    fn gpu_sampler_nongreedy_max_k_matches_top_k() {
        let mut rt = FakeBridge::default();
        let mut sampler = fake_sampler(&mut rt);
        sampler.stage_batch_inputs(&mut rt, &uniform_batch(4, sampling(0.7, 50, 0.9, 42)), true);
        assert_eq!(*sampler.max_k, 50);
        assert!((*sampler.min_top_p - 0.9).abs() < 1e-6);
    }

    /// Every parameter is staged at its own dtype, in slot order.
    #[test]
    fn gpu_sampler_declares_every_param_with_its_dtype() {
        let mut rt = FakeBridge::default();
        let sampler = fake_sampler(&mut rt);
        let dtypes: Vec<Dtype> = ParamTensor::ALL
            .into_iter()
            .map(|which| sampler.stager.descriptor(SamplerInput::Param(which)).0)
            .collect();
        assert_eq!(
            dtypes,
            vec![
                Dtype::Int64,
                Dtype::Int64,
                Dtype::Float32,
                Dtype::Float32,
                Dtype::Float32,
                Dtype::Uint64,
            ]
        );
    }

    /// Pack a per-token boolean allowlist into the `&[u32]` LSB-first layout
    /// (set bit = allowed) the engine now uses, producing exactly enough words
    /// to cover `bits.len()` tokens. Mirrors `formatspec_engine::TokenMask`.
    fn pack(bits: &[bool]) -> Vec<u32> {
        let mut words = vec![0_u32; bits.len().div_ceil(32)];
        for (i, &b) in bits.iter().enumerate() {
            if b {
                words[i >> 5] |= 1 << (i & 31);
            }
        }
        words
    }

    #[test]
    fn token_allowed_reads_lsb_first_bits() {
        // Tokens 0, 33, 64 allowed; everything else disallowed.
        let mask = pack(
            &(0..70)
                .map(|t| t == 0 || t == 33 || t == 64)
                .collect::<Vec<_>>(),
        );
        assert!(token_allowed(&mask, 0));
        assert!(!token_allowed(&mask, 1));
        assert!(token_allowed(&mask, 33));
        assert!(!token_allowed(&mask, 32));
        assert!(token_allowed(&mask, 64));
        // Beyond the packed range → fail-closed disallowed.
        assert!(!token_allowed(&mask, 200));
    }

    #[test]
    fn argmax_f32_packed_parity_with_bool_mask() {
        // Parity: the packed mask selects the same token the equivalent bool
        // mask would. Allowed set {2, 4}; index 0/1/3 carry the higher logits
        // but are masked out, so the best ALLOWED logit is index 4 (2.0 > 1.0).
        let logits = vec![9.0_f32, 5.0, 1.0, 8.0, 2.0];
        let bits = [false, false, true, false, true];
        let packed = pack(&bits);
        let seq = seq_with_mask(Some(packed));
        let tokens = argmax_rows_masked(&logits, 5, 5, 1, &[seq]);
        assert_eq!(ids(&tokens), [Some(4)]);
    }

    /// An unbounded template `packed_vocab` words wide (no padding rows).
    fn full_template(packed_vocab: usize) -> SampleableMask {
        SampleableMask::new(packed_vocab * 32, packed_vocab * 32)
    }

    fn seq_with_mask(mask: Option<Vec<u32>>) -> SequenceInfo {
        SequenceInfo {
            id: engine_core::request::RequestId(0),
            active_tokens: SmallVec::new(),
            cached_token_count: 0,
            page_ids: SmallVec::new(),
            is_prefilling: false,
            token_mask: mask,
            images: SmallVec::new(),
            ..Default::default()
        }
    }

    #[test]
    fn refresh_bitmask_unconstrained_is_all_allowed_and_no_change() {
        // Two sequences, neither constrained: host stays all-allowed (`!0`) and
        // `changed` is false (so no H2D copy is issued). vocab=5 → 1 packed word
        // per row.
        let packed_vocab = 5_usize.div_ceil(32);
        let mut host = vec![!0_u32; 2 * packed_vocab];
        let mut dirty = vec![false; 2];
        let seqs = [seq_with_mask(None), seq_with_mask(None)];
        let changed =
            refresh_bitmask_host(&mut host, &mut dirty, &full_template(packed_vocab), &seqs);
        assert!(!changed);
        assert_eq!(host, vec![!0_u32; 2 * packed_vocab]);
        assert_eq!(dirty, vec![false, false]);
    }

    #[test]
    fn refresh_bitmask_writes_constrained_row_and_marks_dirty() {
        let packed_vocab = 4_usize.div_ceil(32); // = 1
        let mut host = vec![!0_u32; 2 * packed_vocab];
        let mut dirty = vec![false; 2];
        // Row 0 constrained to allow only token 2; row 1 unconstrained.
        let seqs = [
            seq_with_mask(Some(pack(&[false, false, true, false]))),
            seq_with_mask(None),
        ];
        let changed =
            refresh_bitmask_host(&mut host, &mut dirty, &full_template(packed_vocab), &seqs);
        assert!(changed);
        // Only token 2's bit set in row 0; row 1 stays all-allowed.
        assert_eq!(host[0], 1 << 2);
        assert_eq!(host[1], !0_u32);
        assert_eq!(dirty, vec![true, false]);
    }

    #[test]
    fn refresh_bitmask_fail_closed_disallows_beyond_mask_length() {
        // A mask with fewer packed words than `packed_vocab`: the high words
        // fail closed (0), matching the CPU argmax sampler.
        let packed_vocab = 3; // pretend vocab needs 3 words (tokens 0..95)
        let mut host = vec![!0_u32; packed_vocab];
        let mut dirty = vec![false; 1];
        // Only one packed word supplied (covers tokens 0..31): allow token 1.
        let seqs = [seq_with_mask(Some(pack(&[false, true])))];
        let changed =
            refresh_bitmask_host(&mut host, &mut dirty, &full_template(packed_vocab), &seqs);
        assert!(changed);
        assert_eq!(host[0], 1 << 1); // token 1 allowed in word 0
        assert_eq!(host[1], 0); // high words fail-closed
        assert_eq!(host[2], 0);
    }

    #[test]
    fn short_mask_gpu_cpu_parity_fails_closed() {
        // A mask shorter than the packed vocab must fail closed identically on
        // the CPU argmax path and the GPU host bitmask, and the CPU's pick must
        // be a GPU-allowed token.
        let packed_vocab = 1; // vocab 4 → 1 word
        let mask = pack(&[true, true]); // token bits packed into word 0
        let cpu = argmax_rows_masked(
            &[1.0, 5.0, 0.0, 9.0],
            4,
            4,
            1,
            &[seq_with_mask(Some(mask.clone()))],
        );
        let mut host = vec![!0_u32; packed_vocab];
        let mut dirty = vec![false; 1];
        refresh_bitmask_host(
            &mut host,
            &mut dirty,
            &full_template(packed_vocab),
            &[seq_with_mask(Some(mask))],
        );
        // Only tokens 0 and 1 allowed in word 0.
        assert_eq!(host[0], 0b11);
        // The CPU's pick is GPU-allowed (its bit is set).
        let picked = cpu[0].get().expect("the mask allows tokens 0 and 1");
        assert!(token_allowed(&host, picked as usize));
    }

    #[test]
    fn refresh_bitmask_resets_row_when_constraint_lifts() {
        let packed_vocab = 1; // vocab 3 → 1 word
        let mut host = vec![!0_u32; packed_vocab];
        let mut dirty = vec![false; 1];
        // Step 1: constrained to token 1 only.
        refresh_bitmask_host(
            &mut host,
            &mut dirty,
            &full_template(packed_vocab),
            &[seq_with_mask(Some(pack(&[false, true, false])))],
        );
        assert_eq!(host[0], 1 << 1);
        assert_eq!(dirty, vec![true]);
        // Step 2: constraint lifts -> row resets to all-allowed, changed=true.
        let changed = refresh_bitmask_host(
            &mut host,
            &mut dirty,
            &full_template(packed_vocab),
            &[seq_with_mask(None)],
        );
        assert!(changed);
        assert_eq!(host[0], !0_u32);
        assert_eq!(dirty, vec![false]);
        // Step 3: still unconstrained -> no change.
        let changed = refresh_bitmask_host(
            &mut host,
            &mut dirty,
            &full_template(packed_vocab),
            &[seq_with_mask(None)],
        );
        assert!(!changed);
    }

    /// The template is the packed image of the sampleable range: full words,
    /// a partial boundary word, zeros beyond.
    #[test]
    fn sampleable_mask_packs_the_bound() {
        // vocab 96 (3 words), sampleable 37 = one full word + 5 bits.
        let t = SampleableMask::new(96, 37);
        assert_eq!(t.packed_len(), 3);
        let mut row = [0_u32; 3];
        t.fill_row(&mut row);
        assert_eq!(row, [!0, 0b1_1111, 0]);

        // A word-aligned bound leaves no partial word.
        let t = SampleableMask::new(96, 64);
        let mut row = [0_u32; 3];
        t.fill_row(&mut row);
        assert_eq!(row, [!0, !0, 0]);

        // No padding rows: all-ones, bit-identical to the historical seed,
        // including the final word's slack bits past vocab_size.
        let t = SampleableMask::new(70, 70);
        let mut row = [0_u32; 3];
        t.fill_row(&mut row);
        assert_eq!(row, [!0, !0, !0]);
    }

    /// `clamp_row` clears exactly the bits past the bound and nothing below it.
    #[test]
    fn sampleable_mask_clamps_only_the_padding_tail() {
        let t = SampleableMask::new(96, 37);
        let mut row = [!0_u32; 3];
        t.clamp_row(&mut row);
        assert_eq!(row, [!0, 0b1_1111, 0]);
    }

    /// An unconstrained row for a padded model seeds to the bound, not to
    /// all-allowed, and a lifted constraint resets to the bound.
    #[test]
    fn refresh_bitmask_unconstrained_rows_deny_padding_ids() {
        // vocab 64 (2 words), ids 0..34 real.
        let bounded = SampleableMask::new(64, 34);
        let mut host = bounded.filled_rows(1);
        assert_eq!(host, [!0, 0b11]);
        let mut dirty = vec![false; 1];

        // Constrain, then lift: the reset row is the bound, not `!0`.
        let changed = refresh_bitmask_host(
            &mut host,
            &mut dirty,
            &bounded,
            &[seq_with_mask(Some(vec![0b100, 0]))],
        );
        assert!(changed);
        assert_eq!(host, [0b100, 0]);
        let changed = refresh_bitmask_host(&mut host, &mut dirty, &bounded, &[seq_with_mask(None)]);
        assert!(changed);
        assert_eq!(host, [!0, 0b11], "reset returns to the sampleable baseline");
    }

    /// A grammar mask that (wrongly) allows an id in the padding tail cannot
    /// resurrect it: the two mechanisms intersect.
    #[test]
    fn refresh_bitmask_grammar_mask_cannot_allow_a_padding_id() {
        let bounded = SampleableMask::new(64, 34);
        let mut host = bounded.filled_rows(1);
        let mut dirty = vec![false; 1];
        // Mask allows id 1 (real) and ids 40, 63 (padding tail).
        let mask = vec![0b10_u32, (1 << 8) | (1 << 31)];
        let changed = refresh_bitmask_host(
            &mut host,
            &mut dirty,
            &bounded,
            &[seq_with_mask(Some(mask))],
        );
        assert!(changed);
        assert_eq!(host, [0b10, 0], "padding bits cleared, real bit kept");
    }

    fn capable_sampler(rt: &mut FakeBridge, input_count: usize) -> GPUSampler {
        rt.sampler_input_count = Some(input_count);
        GPUSampler::new(
            32_000,
            32_000,
            8,
            rt,
            "/fake.mef",
            &SamplerConfig {
                repetition_penalty: 1.0,
                temperature: 0.0,
                top_k: 50,
                top_p: 1.0,
                min_p: 0.0,
                seed: 42,
                thinking_temperature: None,
            },
            SamplerPlacement::Device,
            None,
        )
    }

    #[test]
    fn gpu_sampler_capability_follows_input_count() {
        let mut rt = FakeBridge::default();
        assert!(capable_sampler(&mut rt, 10).capabilities().grammar_masks);

        let mut rt = FakeBridge::default();
        assert!(!capable_sampler(&mut rt, 9).capabilities().grammar_masks);

        // Not introspectable -> assume no grammar support.
        let mut rt = FakeBridge::default();
        assert!(!fake_sampler(&mut rt).capabilities().grammar_masks);

        // Sampling parameters do not depend on the bitmask input.
        let mut rt = FakeBridge::default();
        assert!(capable_sampler(&mut rt, 9).capabilities().sampling_params);
    }

    /// A repetition-only row wires the prompt-inclusive CSR and its scalar,
    /// while the frequency pass stays inert.
    #[test]
    fn repetition_inputs_carry_the_prompt_and_the_scalar() {
        use std::sync::Arc;

        use engine_core::penalty::{Penalties, PenaltyState};

        let mut state = PenaltyState::new(Penalties {
            presence: 0.0,
            frequency: 0.0,
            repetition: 1.05,
        });
        state.seed_prompt(&[3, 4]);
        state.add(9);

        let mut batch = ReadyBatch::default();
        batch.sequences.push(SequenceInfo {
            penalty: Some(Arc::new(state.row())),
            ..SequenceInfo::default()
        });

        let mut rt = FakeBridge::default();
        let mut sampler = capable_sampler(&mut rt, 16);
        sampler.update_penalties(&mut rt, &batch, true);

        let i32_rows = |bytes: &[u8]| -> Vec<[i32; 2]> {
            bytes
                .as_chunks::<8>()
                .0
                .iter()
                .map(|row| {
                    [
                        i32::from_ne_bytes(row[..4].try_into().expect("token")),
                        i32::from_ne_bytes(row[4..].try_into().expect("count")),
                    ]
                })
                .collect()
        };
        let u32s = |bytes: &[u8]| -> Vec<u32> {
            bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|word| u32::from_ne_bytes(*word))
                .collect()
        };
        let f32s = |bytes: &[u8]| -> Vec<f32> {
            bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|word| f32::from_ne_bytes(*word))
                .collect()
        };

        // Every penalty input stages through a persistent buffer, in the
        // MEF's slot order: data, offsets, repetition data and offsets, then
        // the three scalars.
        assert_eq!(rt.copies.len(), PENALTY_INPUT_COUNT);
        // The frequency pass sees no entries: presence and frequency are 0, so
        // its one row points at the sole padding entry.
        assert_eq!(i32_rows(&rt.copies[0]), vec![[-1, 0]]);
        assert_eq!(u32s(&rt.copies[1]), vec![0, 1]);
        // Prompt tokens first, then the generated token the prompt lacks.
        assert_eq!(i32_rows(&rt.copies[2]), vec![[3, 1], [4, 1], [9, 1]]);
        assert_eq!(u32s(&rt.copies[3]), vec![0, 3]);
        assert_eq!(f32s(&rt.copies[4]), vec![0.0]);
        assert_eq!(f32s(&rt.copies[5]), vec![0.0]);
        assert_eq!(f32s(&rt.copies[6]), vec![1.05]);
        let views = rt.views.lock().expect("view log");
        assert_eq!(views.len(), PENALTY_INPUT_COUNT);
        assert_eq!(views[0], (0, vec![1, 2], Dtype::Int32));
        assert_eq!(views[2], (0, vec![3, 2], Dtype::Int32));
        assert_eq!(views[3], (0, vec![2], Dtype::Uint32));
        assert_eq!(views[6], (0, vec![1], Dtype::Float32));
    }

    /// A buffer grows by powers of two and is reused afterwards, including
    /// when a later step needs fewer elements than the last.
    #[test]
    fn penalty_buffers_grow_once_and_reuse() {
        let mut rt = FakeBridge::default();
        let mut buffer = None;
        let small = [0_u8; 16]; // [2, 2] Int32
        let large = [0_u8; 32]; // [4, 2] Int32
        stage_penalty_tensor(&mut rt, &mut buffer, "_x", &small, &[2, 2], Dtype::Int32);
        assert_eq!(rt.alloc_log.len(), 1);
        stage_penalty_tensor(&mut rt, &mut buffer, "_x", &large, &[4, 2], Dtype::Int32);
        assert_eq!(rt.alloc_log.len(), 2, "growth allocates once");
        stage_penalty_tensor(&mut rt, &mut buffer, "_x", &small, &[2, 2], Dtype::Int32);
        assert_eq!(rt.alloc_log.len(), 2, "a smaller step reuses the buffer");
        assert_eq!(rt.copies.last().map(Vec::len), Some(16));
        assert_eq!(
            rt.views.lock().expect("view log").last().cloned(),
            Some((0, vec![2, 2], Dtype::Int32))
        );
    }

    #[test]
    fn gpu_sampler_grammar_mef_wires_10_slots_and_bitmask_buffer() {
        let mut rt = FakeBridge::default();
        let mut sampler = capable_sampler(&mut rt, 10);
        sampler.refresh_batch_params(&mut rt, &uniform_batch(4, sampling(0.0, 50, 1.0, 42)), true);

        assert_eq!(rt.input_map_slots, vec![GRAMMAR_SAMPLER_MIN_INPUT_COUNT]);
        assert!(
            rt.wired_slots.contains(&BITMASK_SLOT),
            "bitmask slot must be wired for a grammar-capable MEF"
        );
        // The bitmask is declared at [max_batch, packed_vocab] int32 (32000
        // tokens → ceil(32000/32) = 1000 packed words), then viewed at the
        // step's row count. At this size it shares the parameters' arena,
        // after them, so the one allocation holds both.
        let (dtype, shape) = sampler.stager.descriptor(SamplerInput::Bitmask);
        assert_eq!(dtype, Dtype::Int32);
        assert_eq!(
            shape,
            vec![i64::try_from(FAKE_MAX_BATCH_SIZE).unwrap(), 1_000],
            "sized at the ceiling so its address never moves"
        );
        assert_eq!(
            rt.alloc_log,
            vec![(
                "_samp_arena0".to_owned(),
                vec![6 * 256 + 32_000],
                Dtype::Uint8
            )],
        );
    }

    /// A 10-input MEF exported with `enable_min_tokens` is the plain sampler
    /// and the mask, not a grammar sampler. Slot 9 takes a `(row, EOS id)` pair
    /// per EOS id of a row that blocks EOS, and a step that blocks none reuses
    /// the empty mask.
    #[test]
    fn gpu_sampler_wires_the_min_tokens_mask_last() {
        let mut rt = FakeBridge {
            sampler_input_count: Some(10),
            ..FakeBridge::default()
        };
        let mut sampler = GPUSampler::new(
            32_000,
            32_000,
            FAKE_MAX_BATCH_SIZE,
            &mut rt,
            "/fake.mef",
            &SamplerConfig::default(),
            SamplerPlacement::Device,
            Some(&[2, 7]),
        );
        assert!(!sampler.bitmask_capable());
        assert!(sampler.capabilities().min_tokens_mask);
        let mut batch = uniform_batch(3, sampling(0.0, 50, 1.0, 42));
        batch.sequences[1].blocks_eos = true;
        sampler.refresh_batch_params(&mut rt, &batch, true);
        assert_eq!(rt.input_map_slots, vec![10]);
        assert_eq!(rt.wired_slots.last(), Some(&9));
        assert_eq!(
            rt.copies.last(),
            Some(&as_bytes(&[1_i32, 2, 1, 7]).to_vec())
        );

        let open = uniform_batch(3, sampling(0.0, 50, 1.0, 42));
        sampler.refresh_batch_params(&mut rt, &open, false);
        assert_eq!(rt.copies.last(), Some(&Vec::new()), "the empty mask");
        let wired = rt.wired_slots.len();
        sampler.refresh_batch_params(&mut rt, &open, false);
        assert_eq!(rt.wired_slots.len(), wired, "the empty mask is reused");
    }

    /// With a bitmask and penalties the mask follows the penalty inputs, at
    /// slot 17 of an 18-input MEF.
    #[test]
    fn gpu_sampler_wires_the_min_tokens_mask_after_the_penalties() {
        let mut rt = FakeBridge {
            sampler_input_count: Some(18),
            ..FakeBridge::default()
        };
        let mut sampler = GPUSampler::new(
            32_000,
            32_000,
            FAKE_MAX_BATCH_SIZE,
            &mut rt,
            "/fake.mef",
            &SamplerConfig::default(),
            SamplerPlacement::Device,
            Some(&[2]),
        );
        assert!(sampler.bitmask_capable());
        assert!(sampler.penalty_capable());
        let mut batch = uniform_batch(2, sampling(0.0, 50, 1.0, 42));
        batch.sequences[0].blocks_eos = true;
        sampler.refresh_batch_params(&mut rt, &batch, true);
        assert_eq!(rt.input_map_slots, vec![18]);
        assert_eq!(rt.wired_slots.last(), Some(&17));
        assert_eq!(rt.copies.last(), Some(&as_bytes(&[0_i32, 2]).to_vec()));
    }

    #[test]
    fn gpu_sampler_plain_mef_wires_9_slots_and_no_bitmask() {
        let mut rt = FakeBridge::default();
        let mut sampler = capable_sampler(&mut rt, 9);
        sampler.refresh_batch_params(&mut rt, &uniform_batch(4, sampling(0.0, 50, 1.0, 42)), true);

        assert_eq!(rt.input_map_slots, vec![PLAIN_SAMPLER_INPUT_COUNT]);
        assert!(!rt.wired_slots.contains(&BITMASK_SLOT));
        assert_eq!(
            rt.alloc_log,
            vec![("_samp_arena0".to_owned(), vec![6 * 256], Dtype::Uint8)],
            "a plain MEF declares no bitmask"
        );
    }

    /// A sampler told the forward's logits output (the artifact's output
    /// tree) chains onto an eager forward still in flight from the first
    /// step, wiring that output into `input0` after the step's refresh; one
    /// not told chains nothing and refreshes nothing, so the launch awaits
    /// the forward and dispatches it from the map.
    #[test]
    fn a_declared_logits_output_chains_the_sampler_onto_the_forward() {
        let mut rt = FakeBridge::default();
        let batch = uniform_batch(2, sampling(0.0, 50, 1.0, 42));
        let forward = inert_token();
        let mut probing = fake_sampler(&mut rt);
        let size = probing.current_batch_size;
        assert!(
            probing
                .dispatch_chained(&mut rt, &forward, &batch)
                .is_none()
        );
        assert_eq!(probing.current_batch_size, size, "nothing refreshed");
        assert!(rt.chained.is_empty());

        let mut declared = fake_sampler(&mut rt).with_logits_output(Some("output1"));
        assert!(
            declared
                .dispatch_chained(&mut rt, &forward, &batch)
                .is_some()
        );
        assert_eq!(declared.current_batch_size, 2, "the step's refresh ran");
        assert_eq!(rt.chained, [("output1".to_owned(), "input0".to_owned())]);
    }

    /// The per-step refresh `dispatch_async_from` (the overlap path) runs
    /// before it wires the logits must reload the grammar filter for a
    /// constrained row, like `sample_from` — else it samples against a stale
    /// filter and drops the grammar. The bitmask follows the parameters in
    /// their arena, so it rides the step's one copy.
    #[test]
    fn the_step_refresh_reloads_the_grammar_bitmask() {
        let mut rt = FakeBridge::default();
        let mut sampler = capable_sampler(&mut rt, 10);
        // Fix the batch size so the refresh skips the param rebuild and only
        // the bitmask refresh can issue an H2D copy.
        sampler.refresh_batch_params(&mut rt, &uniform_batch(4, sampling(0.0, 50, 1.0, 42)), true);

        // One constrained row (allow only token 2) + three free rows.
        let mut batch = ReadyBatch::default();
        batch
            .sequences
            .push(seq_with_mask(Some(pack(&[false, false, true, false]))));
        for _ in 0..3 {
            batch.sequences.push(seq_with_mask(None));
        }
        assert_eq!(batch.batch_size(), 4);

        let before = rt.copy_to_tensor_calls;
        sampler.refresh_batch_params(&mut rt, &batch, false);
        assert_eq!(rt.copy_to_tensor_calls, before + 1, "one fused copy");
        let (_, at) = sampler.stager.backing(SamplerInput::Bitmask, 0);
        let (offset, bytes) = rt.range_copies.last().expect("a copy");
        assert_eq!(
            bytes.len(),
            at - offset + 4 * 1_000 * 4,
            "the refresh must H2D-copy the grammar bitmask for the constrained row"
        );
        assert_eq!(
            bytes[at - offset..at - offset + 4],
            4_u32.to_ne_bytes(),
            "row 0 allows only token 2"
        );
    }

    /// The bitmask staging in that refresh is change-gated: an all-free
    /// batch copies only the parameters, never the mask.
    #[test]
    fn an_unconstrained_step_refresh_issues_no_bitmask_copy() {
        let mut rt = FakeBridge::default();
        let mut sampler = capable_sampler(&mut rt, 10);
        sampler.refresh_batch_params(&mut rt, &uniform_batch(2, sampling(0.0, 50, 1.0, 42)), true);

        let mut batch = ReadyBatch::default();
        for _ in 0..2 {
            batch.sequences.push(seq_with_mask(None));
        }

        let before = rt.range_copies.len();
        sampler.refresh_batch_params(&mut rt, &batch, false);
        let (_, at) = sampler.stager.backing(SamplerInput::Bitmask, 0);
        let copies = &rt.range_copies[before..];
        assert_eq!(copies.len(), 1, "the parameters' copy");
        assert!(
            copies
                .iter()
                .all(|(offset, bytes)| offset + bytes.len() <= at),
            "an unconstrained batch triggers no bitmask H2D copy"
        );
    }

    fn host_sampler(rt: &mut FakeBridge, input_count: usize) -> GPUSampler {
        rt.sampler_input_count = Some(input_count);
        GPUSampler::new(
            32_000,
            32_000,
            FAKE_MAX_BATCH_SIZE,
            rt,
            "/fake.mef",
            &SamplerConfig {
                repetition_penalty: 1.0,
                temperature: 0.0,
                top_k: 50,
                top_p: 1.0,
                min_p: 0.0,
                seed: 42,
                thinking_temperature: None,
            },
            SamplerPlacement::Host,
            None,
        )
    }

    /// A host sampler allocates nothing on the device. Its parameters and
    /// bitmask live in a host arena.
    #[test]
    fn host_sampler_stages_params_in_host_memory() {
        let mut rt = FakeBridge::default();
        let mut sampler = host_sampler(&mut rt, 10);
        assert!(
            rt.alloc_log.is_empty(),
            "a host sampler allocates no device buffers"
        );
        sampler.refresh_batch_params(&mut rt, &uniform_batch(4, sampling(0.0, 50, 1.0, 42)), true);
        assert!(
            rt.alloc_log.is_empty(),
            "staging writes host memory, not device arenas"
        );
        assert_eq!(rt.input_map_slots, vec![GRAMMAR_SAMPLER_MIN_INPUT_COUNT]);
        // Every per-row slot is wired as a borrowed host buffer, and the
        // scalars keep their device-sampler wiring.
        assert!(
            rt.wired_slots.is_empty(),
            "host slots wire through wire_scalar_slot, not wire_slot"
        );
    }

    /// Each host input's region starts past the previous one, so staging one
    /// input never overwrites another.
    #[test]
    fn host_input_regions_do_not_overlap() {
        let slots = host_regions(64, 64, 32_000, true);
        let arena = HostInputs::new(&slots);
        let mut spans: Vec<(usize, usize)> = arena.regions.iter().flatten().copied().collect();
        spans.sort_unstable();
        for pair in spans.windows(2) {
            assert!(pair[0].0 + pair[0].1 <= pair[1].0, "{pair:?} overlap");
        }
        let (offset, len) = *spans.last().expect("regions");
        assert!(
            offset + len <= arena.words.len() * 8,
            "the arena holds every region"
        );
    }

    /// A host sampler wires the mask as a host buffer in the last slot, and
    /// reuses the empty one while no row blocks EOS.
    #[test]
    fn host_sampler_wires_the_min_tokens_mask_last() {
        let mut rt = FakeBridge {
            sampler_input_count: Some(10),
            ..FakeBridge::default()
        };
        let mut sampler = GPUSampler::new(
            32_000,
            32_000,
            FAKE_MAX_BATCH_SIZE,
            &mut rt,
            "/fake.mef",
            &SamplerConfig::default(),
            SamplerPlacement::Host,
            Some(&[2, 7]),
        );
        let mut batch = uniform_batch(3, sampling(0.0, 50, 1.0, 42));
        batch.sequences[2].blocks_eos = true;
        sampler.refresh_batch_params(&mut rt, &batch, true);
        assert_eq!(rt.input_map_slots, vec![10]);
        assert!(rt.alloc_log.is_empty(), "the mask stays in host memory");
        assert_eq!(rt.scalar_slots.last(), Some(&9));

        let open = uniform_batch(3, sampling(0.0, 50, 1.0, 42));
        sampler.refresh_batch_params(&mut rt, &open, false);
        assert_eq!(rt.scalar_slots.last(), Some(&9), "the empty mask");
        let wired = rt.scalar_slots.len();
        sampler.refresh_batch_params(&mut rt, &open, false);
        assert_eq!(rt.scalar_slots.len(), wired, "the empty mask is reused");
    }

    /// A host sampler yields no chained or async dispatch.
    #[test]
    fn host_sampler_refuses_chaining() {
        let mut rt = FakeBridge::default();
        let mut sampler = host_sampler(&mut rt, 10).with_logits_output(Some("output1"));
        let batch = uniform_batch(2, sampling(0.0, 50, 1.0, 42));
        assert!(
            sampler
                .dispatch_chained(&mut rt, &inert_token(), &batch)
                .is_none()
        );
        assert!(rt.chained.is_empty());
        let mut map = TensorMapHandle::null();
        assert!(
            sampler
                .dispatch_async_from(&mut rt, &mut map, &batch)
                .is_none()
        );
    }
}
