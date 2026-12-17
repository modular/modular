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
//! Eager execution of one pipeline stage, with sampling confined to the tail.

use std::{
    collections::VecDeque,
    sync::{Arc, Mutex},
};

use engine_core::{
    Config, DeviceEventToken, Dtype, ExtraInputKind, ModelParams, ReadyBatch, RuntimeBridge,
    SampledToken, Sampler, TensorHandle, TensorMapHandle, VisionEmbeddingCache,
    capi_handle::ModelHandle,
};
use engine_proto::v1::PipelineSamples;
use smallvec::SmallVec;

use crate::{
    PersistentInputMap, StageForward, executor::LoadedVisionEncoder, kv_leaves::UnifiedKv,
    validate_activation, vision_executor::fill_batch_vision,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PipelineStageKind {
    Head,
    Middle,
    Tail,
    /// An unsplit artifact, useful for the same-stage numerical reference.
    Single,
}

impl PipelineStageKind {
    /// The kind of stage `stage_id` of `num_stages`.
    #[must_use]
    pub const fn of(stage_id: usize, num_stages: usize) -> Self {
        match (stage_id == 0, stage_id + 1 == num_stages) {
            (true, true) => Self::Single,
            (true, false) => Self::Head,
            (false, true) => Self::Tail,
            (false, false) => Self::Middle,
        }
    }

    /// Whether the stage reads the previous stage's boundary tensors.
    #[must_use]
    pub const fn consumes_activations(self) -> bool {
        matches!(self, Self::Middle | Self::Tail)
    }

    fn samples(self) -> bool {
        matches!(self, Self::Tail | Self::Single)
    }
}

pub enum PipelineStageOutput {
    /// What the stage hands the next, one tensor per boundary tensor in order.
    /// The caller retains each until its matching send completes.
    Activations(Vec<TensorHandle>),
    /// A non-final prompt chunk updated KV without sampling a token.
    PrefillComplete,
    Tokens(Vec<SampledToken>),
    /// A speculating last stage's tokens, emitted counts and next drafts for
    /// its sampling rows, or `None` for a ticket with none.
    Speculated(Option<PipelineSamples>),
    /// What a fused speculative graph committed for every row, its accepted
    /// drafts and the token after them, and the drafts it proposes next. The
    /// runner keeps the sampling rows'.
    Committed {
        tokens: Vec<SmallVec<[SampledToken; 4]>>,
        next_drafts: Vec<SmallVec<[i64; 4]>>,
    },
}

/// A forward launched on the device whose completion has not been awaited.
pub struct PendingForward {
    output: TensorMapHandle,
    /// Index of the completion event recorded behind the forward.
    event: usize,
    tokens: usize,
    sample: bool,
}

/// One tensor every cut carries: `[tokens, width]` of `dtype`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BoundaryTensorShape {
    pub width: usize,
    pub dtype: Dtype,
}

impl BoundaryTensorShape {
    /// The hidden states, BF16 `[tokens, hidden_size]`.
    #[must_use]
    pub const fn hidden(hidden_size: usize) -> Self {
        Self {
            width: hidden_size,
            dtype: Dtype::Bfloat16,
        }
    }

    /// The BF16 width one row of the tensor takes on the wire: the transport
    /// moves BF16, so a tensor of another dtype travels as its bytes.
    #[must_use]
    pub fn transport_width(&self) -> usize {
        self.width * self.dtype.size_bytes() / Dtype::Bfloat16.size_bytes()
    }
}

/// Owns a stage's model and mutable inputs on its execution thread.
///
/// The caller loads only the stage's weights, allocates its local KV arena
/// (a stage-mode [`UnifiedKv`], design 3.15), and supplies step inputs bearing
/// the coordinator's common little page ids in
/// [`ReadyBatch::kv_steps`](engine_core::ReadyBatch::kv_steps). Receive
/// completion must be observed before calling [`Self::execute`].
pub struct PipelineStageExecutor {
    sampler: Option<Box<dyn Sampler>>,
    input_map: PersistentInputMap,
    model: ModelHandle,
    /// One completion event per forward in flight: the runner launches at
    /// most one plan behind the one it is finishing.
    completions: [DeviceEventToken; 2],
    next_completion: usize,
    in_flight: usize,
    /// The forwards the runner launched and has not finished, oldest first.
    launched: VecDeque<PendingForward>,
    kind: PipelineStageKind,
    hidden_size: usize,
    /// Where a stage after the first takes each boundary tensor, after every
    /// other input, in boundary order.
    boundary_slots: Vec<usize>,
    /// The tensors every cut carries: the hidden states, then any a stage
    /// graph adds (a `DSpark` draft's context sum, a GLM top-k selection).
    boundary: Vec<BoundaryTensorShape>,
    /// On a first stage serving images: the encoder it runs before a forward
    /// whose rows carry them.
    vision: Option<StageVision>,
}

/// A first stage's vision encoder and the embeddings it encoded, which a
/// later chunk of the same image, or a later request for it, reads back.
struct StageVision {
    encoder: LoadedVisionEncoder,
    cache: Arc<Mutex<VisionEmbeddingCache>>,
}

impl PipelineStageExecutor {
    #[must_use]
    pub const fn kind(&self) -> PipelineStageKind {
        self.kind
    }

    #[must_use]
    pub const fn hidden_size(&self) -> usize {
        self.hidden_size
    }

    /// The tensors every cut carries.
    #[must_use]
    pub fn boundary_tensors(&self) -> &[BoundaryTensorShape] {
        &self.boundary
    }

    /// Each boundary activation viewed as its tensor's `[tokens, width]`.
    fn boundary_views(
        &self,
        rt: &dyn RuntimeBridge,
        activations: &[TensorHandle],
        tokens: usize,
    ) -> Result<Vec<TensorHandle>, String> {
        let rows = i64::try_from(tokens).map_err(|e| e.to_string())?;
        activations
            .iter()
            .zip(&self.boundary)
            .map(|(tensor, shape)| {
                let width = i64::try_from(shape.width).map_err(|e| e.to_string())?;
                Ok(rt.create_view(tensor, &[rows, width], shape.dtype))
            })
            .collect()
    }

    /// The embedding cache of a stage that encodes the images its batches
    /// carry.
    #[must_use]
    pub fn vision_cache(&self) -> Option<&Arc<Mutex<VisionEmbeddingCache>>> {
        self.vision.as_ref().map(|vision| &vision.cache)
    }

    /// Builds an eager TP1 executor over an already initialized stage model,
    /// whose cuts carry the `boundary` tensors.
    ///
    /// # Errors
    /// Returns an error for unsupported execution features or endpoint setup,
    /// or unless `boundary` leads with the hidden states and holds a whole
    /// number of BF16 elements per row of each tensor.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        config: &Config,
        model_params: &ModelParams,
        rt: &mut dyn RuntimeBridge,
        kv: &UnifiedKv,
        kind: PipelineStageKind,
        model: ModelHandle,
        sampler: Option<Box<dyn Sampler>>,
        boundary: Vec<BoundaryTensorShape>,
    ) -> Result<Self, String> {
        if config.enable_graph_capture
            || config.overlap_enabled
            || config.spec.enabled
            || config.ep_enabled
            || config.device_ordinals.len() > 1
            // M3.1's summed context length is the only extra a stage computes,
            // and the boundary tensors are the stage's own.
            || model_params.input_slots.extra_inputs.iter().any(|extra| {
                !matches!(
                    extra.kind,
                    ExtraInputKind::TotalContextLength | ExtraInputKind::PipelineStageValue
                )
            })
        {
            return Err("pipeline stages require eager TP1 execution".into());
        }
        // The hidden states lead every cut. A stage whose residual is wider
        // than the hidden size (GLM-5.3-Flash's `hc_mult` streams) hands on
        // every stream, flattened: a whole number of hidden-size rows.
        let hidden = |shape: &BoundaryTensorShape| {
            shape.dtype == Dtype::Bfloat16
                && shape.width > 0
                && model_params.hidden_size > 0
                && shape.width.is_multiple_of(model_params.hidden_size)
        };
        if !boundary.first().is_some_and(hidden)
            || boundary.iter().any(|shape| {
                shape.width == 0 || shape.dtype.size_bytes() % Dtype::Bfloat16.size_bytes() != 0
            })
        {
            return Err("pipeline boundary tensors do not match the stage endpoint".into());
        }
        if model_params.hidden_size == 0 || model.is_null() {
            return Err("pipeline stage requires a loaded model and nonzero hidden size".into());
        }
        let slots = &model_params.input_slots;
        let boundary_slots: Vec<usize> = slots
            .extra_inputs
            .iter()
            .enumerate()
            .filter(|(_, extra)| extra.kind == ExtraInputKind::PipelineStageValue)
            .map(|(index, _)| slots.extra_input_slot(index, 1))
            .collect();
        let expected = if kind.consumes_activations() {
            boundary.len()
        } else {
            0
        };
        if boundary_slots.len() != expected {
            return Err(
                "a pipeline stage declares one input per boundary tensor exactly when it \
                 consumes them"
                    .into(),
            );
        }
        if kind.samples() != sampler.is_some() {
            return Err(
                "pipeline tail and single stages require a sampler; head and middle stages must not own one"
                    .into(),
            );
        }
        Ok(Self {
            sampler,
            input_map: PersistentInputMap::new(config, model_params, rt, kv, None),
            model,
            completions: [rt.event_create(), rt.event_create()],
            next_completion: 0,
            in_flight: 0,
            launched: VecDeque::new(),
            kind,
            hidden_size: model_params.hidden_size,
            boundary_slots,
            boundary,
            vision: None,
        })
    }

    /// Has this stage encode the images of the batches it prepares, keeping
    /// up to `cache_bytes` of their embeddings. Only the stage that embeds
    /// tokens merges image rows, so only it encodes; its config must size the
    /// inject buffers (`max_image_embedding_rows`) the input map stages them
    /// through.
    ///
    /// # Errors
    /// Returns an error for a stage after the first.
    pub fn with_vision(
        mut self,
        encoder: LoadedVisionEncoder,
        cache_bytes: usize,
    ) -> Result<Self, String> {
        if self.kind.consumes_activations() {
            return Err("only a pipeline's first stage encodes images".into());
        }
        self.vision = Some(StageVision {
            encoder,
            cache: Arc::new(Mutex::new(VisionEmbeddingCache::new(cache_bytes))),
        });
        Ok(self)
    }

    /// Fills `batch`'s image rows, from the embedding cache or by encoding
    /// each image the cache misses, before [`Self::prepare`] stages them. A
    /// batch without images is left as it is. The encoder runs on the
    /// device's stream, behind any forward already launched, and the host
    /// waits for its rows.
    ///
    /// TODO(MXSERV-928): a miss stalls the stage for a whole encoder run, so
    /// the next stages idle through it. Encoding on a stream of its own,
    /// ahead of the chunk that needs the rows, lifts that.
    ///
    /// # Errors
    /// Returns an error for a batch with images on a stage that does not
    /// encode them.
    pub fn encode_images(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        batch: &mut ReadyBatch,
    ) -> Result<(), String> {
        if batch.vision.is_none() {
            return Ok(());
        }
        let vision = self
            .vision
            .as_mut()
            .ok_or("a pipeline batch carries images, but this stage encodes none")?;
        fill_batch_vision(
            rt,
            vision.encoder.encoder_mut(),
            &vision.cache,
            self.hidden_size,
            batch,
        );
        Ok(())
    }

    /// Rewires every input wired from the stand-in cache's views to the
    /// cache it was sized to (`UnifiedKv::size`). Nothing may be in flight.
    pub fn rewire_kv(&mut self, rt: &mut dyn RuntimeBridge) {
        self.input_map.rewire_kv(rt);
    }

    /// One eager prefill of `width` fresh tokens after `cache_len` resident
    /// ones, on `kv`, a stand-in cache whose rows read and write the null
    /// page, so the boot can measure what the forward allocates before the
    /// pool is sized. `activations` stand in for the previous stage's
    /// boundary tensors, each at least `[width, hidden]` BF16, on a stage
    /// that consumes them. Returns whether the forward ran.
    pub fn warmup_prefill(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        kv: &UnifiedKv,
        width: usize,
        cache_len: usize,
        activations: &[TensorHandle],
    ) -> bool {
        if !kv.is_stand_in() {
            return false;
        }
        let shape = crate::unified_warmup::PrefillShape::row(width, cache_len);
        crate::unified_warmup::prefill(rt, kv, shape, 1, &[], |rt, batch| {
            self.warmup_forward(rt, batch, activations)
                .inspect_err(|e| tracing::warn!(error = %e, "pipeline stage prefill warmup failed"))
                .is_ok()
        })
    }

    /// One eager decode of `rows` rows, each holding `cache_len` tokens, on
    /// the stand-in `kv`, as [`Self::warmup_prefill`]. Returns whether the
    /// forward ran.
    pub fn warmup_decode(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        kv: &UnifiedKv,
        rows: usize,
        cache_len: usize,
        activations: &[TensorHandle],
    ) -> bool {
        if !kv.is_stand_in() {
            return false;
        }
        let Some((batch, held)) = crate::unified_warmup::claim_decode(kv, &[rows], cache_len)
        else {
            tracing::warn!(
                rows,
                cache_len,
                "pipeline stage decode warmup skipped: KV claim failed"
            );
            return false;
        };
        kv.apply_step_ops(rt, &batch.kv_steps);
        let ran = self
            .warmup_forward(rt, &batch, activations)
            .inspect_err(|e| tracing::warn!(error = %e, "pipeline stage decode warmup failed"))
            .is_ok();
        crate::unified_warmup::release(kv, &held);
        ran
    }

    /// The stage's forward over a warmup `batch`, waited for, its outputs
    /// dropped unread: nothing is sampled or sent.
    fn warmup_forward(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        batch: &ReadyBatch,
        activations: &[TensorHandle],
    ) -> Result<(), String> {
        if self.in_flight != 0 {
            return Err("a warmup forward needs an idle stage".into());
        }
        if activations.len() != self.boundary_slots.len() {
            return Err("pipeline activation input does not match the stage endpoint".into());
        }
        self.input_map.update(rt, batch);
        let views = self.boundary_views(&*rt, activations, batch.tokens.len())?;
        for (view, &slot) in views.iter().zip(&self.boundary_slots) {
            rt.wire_slot(self.input_map.map(), slot, view);
        }
        let output = rt.execute_model_with(batch.batch_id, &self.model, self.input_map.map());
        let event = &self.completions[self.next_completion];
        rt.event_record(event);
        rt.event_synchronize(event);
        drop(output);
        Ok(())
    }

    /// Executes a stage after its receive has completed.
    ///
    /// `sample` is true only for decode or a final prompt chunk at the tail.
    /// `activations` holds a stage after the first's received boundary
    /// tensors, in boundary order. Every boundary tensor uses the artifact's
    /// BF16 `[tokens, hidden]` contract. The forward is fenced before any
    /// output is returned.
    ///
    /// # Errors
    /// Returns an error for malformed inputs, unsupported batch features,
    /// invalid sampling requests, or incompatible boundary tensors.
    pub fn execute(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        batch: &ReadyBatch,
        activations: &[TensorHandle],
        sample: bool,
    ) -> Result<PipelineStageOutput, String> {
        self.prepare(rt, batch)?;
        let pending = self.launch(rt, batch, activations, sample)?;
        self.finish(rt, pending, batch)
    }

    /// Checks `batch` and stages its inputs. The copies run on the device's
    /// stream behind every forward already launched, so this may run while
    /// one is in flight; launch the batch with [`Self::launch`] before
    /// preparing another.
    ///
    /// # Errors
    /// Returns an error for malformed or unsupported batches.
    pub fn prepare(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        batch: &ReadyBatch,
    ) -> Result<(), String> {
        if batch.tokens.is_empty()
            || batch.sequences.is_empty()
            || batch.vision.is_some() && self.vision.is_none()
            || !batch.is_unified_kv()
            || batch.spec_draft_tokens.is_some()
            || batch.spec_bitmasks.is_some()
        {
            return Err(
                "pipeline stage requires a nonempty single-step batch, with images only on \
                 the stage that encodes them"
                    .into(),
            );
        }
        if batch.row_offsets.len() != batch.batch_size() + 1
            || batch.row_offsets.first() != Some(&0)
            || batch.row_offsets.last().copied().map(|n| n as usize) != Some(batch.tokens.len())
            || batch.row_offsets.windows(2).any(|pair| pair[0] >= pair[1])
        {
            return Err("pipeline row offsets must cover every token exactly once".into());
        }
        self.input_map.update(rt, batch);
        Ok(())
    }

    /// Launches the forward of `batch`, prepared last, without waiting for
    /// it, and records its completion behind it. At most two forwards may be
    /// in flight.
    ///
    /// # Errors
    /// Returns an error for invalid sampling requests or incompatible
    /// boundary tensors.
    pub fn launch(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        batch: &ReadyBatch,
        activations: &[TensorHandle],
        sample: bool,
    ) -> Result<PendingForward, String> {
        if activations.len() != self.boundary_slots.len() {
            return Err("pipeline activation input does not match the stage endpoint".into());
        }
        if sample && !self.kind.samples() {
            return Err("an intermediate pipeline stage cannot sample".into());
        }
        if !sample && self.kind.samples() && !batch.is_prefill() {
            return Err("the pipeline tail must sample decode batches".into());
        }
        if self.in_flight == self.completions.len() {
            return Err("pipeline stage has too many forwards in flight".into());
        }
        let tokens = batch.tokens.len();
        for (tensor, shape) in activations.iter().zip(&self.boundary) {
            validate_activation(rt, tensor, *shape, tokens)?;
        }
        // PIM fills the model's own inputs; the boundary slots are the stage's.
        // Rewire every forward: each one views new activations of its own
        // row count.
        let input_views = self.boundary_views(&*rt, activations, tokens)?;
        for (view, &slot) in input_views.iter().zip(&self.boundary_slots) {
            rt.wire_slot(self.input_map.map(), slot, view);
        }
        let output = rt.execute_model_with(batch.batch_id, &self.model, self.input_map.map());
        let event = self.next_completion;
        self.next_completion = (event + 1) % self.completions.len();
        self.in_flight += 1;
        rt.event_record(&self.completions[event]);
        Ok(PendingForward {
            output,
            event,
            tokens,
            sample,
        })
    }

    /// Waits for `pending`, the oldest forward in flight, and returns its
    /// outputs.
    ///
    /// # Errors
    /// Returns an error for incompatible output activations.
    pub fn finish(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        pending: PendingForward,
        batch: &ReadyBatch,
    ) -> Result<PipelineStageOutput, String> {
        let PendingForward {
            mut output,
            event,
            tokens,
            sample,
        } = pending;
        // Unlike the normal eager timing fence, these bridge methods fail hard
        // if a GPU event cannot establish completion. Transport must never read
        // a producer that has merely been submitted to AsyncRT.
        rt.event_synchronize(&self.completions[event]);
        self.in_flight -= 1;
        if self.kind.samples() {
            if sample {
                let tokens = self.sampler.as_mut().expect("tail owns sampler").sample(
                    rt,
                    &mut output,
                    batch,
                );
                Ok(PipelineStageOutput::Tokens(tokens.into_vec()))
            } else {
                Ok(PipelineStageOutput::PrefillComplete)
            }
        } else {
            let tensors = self
                .boundary
                .iter()
                .enumerate()
                .map(|(i, shape)| {
                    let tensor = rt.get_tensor_from_map(&mut output, &format!("output{i}"));
                    validate_activation(rt, &tensor, *shape, tokens).map(|()| tensor)
                })
                .collect::<Result<_, _>>()?;
            Ok(PipelineStageOutput::Activations(tensors))
        }
    }
}

impl StageForward for PipelineStageExecutor {
    fn boundary_tensors(&self) -> &[BoundaryTensorShape] {
        &self.boundary
    }

    fn vision_cache(&self) -> Option<&Arc<Mutex<VisionEmbeddingCache>>> {
        Self::vision_cache(self)
    }

    fn encode_images(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        batch: &mut ReadyBatch,
    ) -> Result<(), String> {
        Self::encode_images(self, rt, batch)
    }

    fn prepare(&mut self, rt: &mut dyn RuntimeBridge, batch: &ReadyBatch) -> Result<(), String> {
        Self::prepare(self, rt, batch)
    }

    fn launch(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        batch: &ReadyBatch,
        activations: &[TensorHandle],
        sample: bool,
    ) -> Result<(), String> {
        let pending = Self::launch(self, rt, batch, activations, sample)?;
        self.launched.push_back(pending);
        Ok(())
    }

    fn finish(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        batch: ReadyBatch,
    ) -> Result<PipelineStageOutput, String> {
        let pending = (self.launched.pop_front())
            .ok_or("pipeline stage finished a plan with no forward in flight")?;
        Self::finish(self, rt, pending, &batch)
    }
}
