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
//! Serves one stage of a pipeline-parallel decoder from the pipeline artifact
//! `max export --pipeline-parallel-partition` writes. The stage's graph, KV
//! layout, weight entries and settings all come from its part of the
//! artifact, so it reads no model registry. [`load_stage`] loads the stage's
//! decoder, measures its forward on a stand-in cache, agrees its pool with
//! the other stages, captures its decode, brings up its KV tier, and hands
//! [`PipelineStageRunner`] an [`ArtifactStage`], which runs each plan's
//! forward over the tensors the previous stage handed on through the
//! executor's shared forward ([`crate::artifact::forward`]). The first stage encodes
//! the images its batches carry with the artifact's vision graph.
//! [`read_pipeline`] reads a pipeline artifact for the process that
//! coordinates its stages.

use std::{
    collections::VecDeque,
    path::Path,
    sync::{Arc, Mutex},
};

use engine_batch::{Dim, Field};
use engine_core::{
    DeviceEventToken, Dtype, ReadyBatch, RequestImage, RuntimeBridge as _, SampledToken,
    SamplerConfig, TensorHandle, TensorMapHandle, VisionEmbeddingCache,
    config::{DEFAULT_VISION_CACHE_BYTES, Speculation},
    memory_ledger::Measurement,
    pipeline_artifact::{
        ArtifactDecoder, CheckpointRole, KVCache, KVPoolGroup, PipelineArtifact, Proposer,
    },
    vision_plan::VisionPlan,
};
use engine_kv::{LayoutBounds, UnifiedKvCache, pool::LeafKind};
use engine_pp::worker::WorkerConfig;
use engine_rt::{
    ArgmaxSampler, BoundaryTensorShape, PipelineMedia, PipelineStageKind, PipelineStageOutput,
    PipelineStageRunner, PipelineStageRunnerConfig, RuntimeBridge, StageForward, StageGeometry,
    graph_capture_manager::DecodeReplay, kv_leaves::UnifiedKv, unified_warmup, validate_activation,
};
use tracing::info;

use crate::{
    artifact::{
        Images,
        boot::{
            cache_window, capture_asked, capture_refusal, capture_runner, claim_held_draft_probs,
            decoder_graph, decoder_plan, kernel_dispatch,
        },
        capture::{CaptureRunner, Prepared},
        decoder_plan::DecoderPlan,
        forward::{self, Output},
        model::{Load, Model, Tokens},
        planned_input_set::{PlannedInputSet, boundary_rows},
        spec_decode::draft_probs_layout,
        vision::Vision,
    },
    memory_probe,
    pipeline::{
        PipelineShape, ShapeSpeculation,
        export::{ArtifactHandoff, StageKv, StageRows, artifact_stage_layout},
        stage_tier::{DecoderRead, StageIdentity, TieredStage, decoder_slices},
        startup::{
            ArtifactSource, Bootstrap, agree_stage_plan, artifact_digest, stage_channels,
            stage_device, stage_export, stage_ledger, stage_tier, worker_config,
        },
    },
};

/// A stage's forward over its artifact's decoder: the shared forward's
/// planned inputs and captured graphs, the previous stage's tensors copied
/// into the decoder's `stage_boundary` inputs, and on the last stage how its
/// rows' tokens come out: a sampler, or a fused speculative graph that
/// verifies their drafts.
pub struct ArtifactStage {
    /// `None` when decode runs eagerly. Declared first so the captured graphs
    /// go before the inputs and the model they read.
    capture: Option<CaptureRunner>,
    /// Declared before the model so its map drops before the model it feeds.
    inputs: PlannedInputSet,
    model: Model,
    /// How the last stage's forward becomes tokens; `None` on every other
    /// stage.
    tail: Option<Tokens>,
    /// The first stage's vision graph, when the pipeline serves images;
    /// `None` on every other stage.
    vision: Option<Vision>,
    /// The stage's KV cache, which the runner also holds: a captured shape
    /// pads a step with rows on its null page.
    kv: UnifiedKv,
    kind: PipelineStageKind,
    /// The tensors every cut carries: what the stage takes on a stage after
    /// the first, and what it hands on on a stage before the last.
    boundary: Vec<BoundaryTensorShape>,
    /// The runtime names of the outputs a stage before the last hands on, in
    /// boundary order.
    boundary_outputs: Vec<&'static str>,
    /// The step [`StageForward::prepare`] staged, which the next launch runs.
    staged: Option<Staged>,
    /// The forwards launched and not yet finished, oldest first.
    launched: VecDeque<Launched>,
    /// One completion event per forward in flight: the runner launches at
    /// most one plan behind the one it is finishing.
    completions: [DeviceEventToken; 2],
    next_completion: usize,
}

/// A step staged for its forward: whether a captured graph replays it, and
/// the batch it replays padded to the graph's rows.
struct Staged {
    replays: bool,
    padded: Option<Padded>,
}

/// A step padded to its captured shape: the batch launched, and the launched
/// row each of the scheduled batch's rows landed at.
struct Padded {
    batch: Box<ReadyBatch>,
    real: Vec<usize>,
}

/// A forward in flight: what finishing it reads, the completion event
/// recorded behind it, and the step it ran.
struct Launched {
    outputs: Outputs,
    event: usize,
    sample: bool,
    padded: Option<Padded>,
}

/// What a finished forward hands back.
enum Outputs {
    /// The tensors a stage before the last hands on, `tokens` rows of each.
    /// A replayed graph's next replay rewrites its outputs, so the stage
    /// copies them first.
    Handed(Vec<TensorHandle>),
    /// The last stage's outputs from a replayed graph, read back by its id.
    Replayed(u64),
    /// The last stage's outputs from an eager forward.
    Eager(TensorMapHandle),
}

/// What crosses a stage's cuts, read off its decoder's trees.
struct Cuts {
    /// What the stage takes from the stage before it, in boundary order.
    inputs: Vec<BoundaryTensorShape>,
    /// What the stage hands the stage after it, under which output names.
    outputs: Vec<(&'static str, BoundaryTensorShape)>,
}

impl ArtifactStage {
    /// The stage over `model` and its `inputs`, whose decoder declares the
    /// stage's `cuts`; on the last stage `tail` turns its forward into
    /// tokens, and on the first `vision` encodes its batches' images. The
    /// export cuts every stage the same way, so a stage after the first takes
    /// what one before the last hands on.
    #[allow(clippy::too_many_arguments)] // each is one part of the stage
    fn new(
        rt: &mut dyn engine_core::RuntimeBridge,
        model: Model,
        inputs: PlannedInputSet,
        tail: Option<Tokens>,
        vision: Option<Vision>,
        kv: UnifiedKv,
        kind: PipelineStageKind,
        cuts: Cuts,
    ) -> Self {
        let (boundary_outputs, outbound): (Vec<_>, Vec<_>) = cuts.outputs.into_iter().unzip();
        Self {
            capture: None,
            inputs,
            model,
            tail,
            vision,
            kv,
            kind,
            boundary: if kind.consumes_activations() {
                cuts.inputs
            } else {
                outbound
            },
            boundary_outputs,
            staged: None,
            launched: VecDeque::new(),
            completions: [rt.event_create(), rt.event_create()],
            next_completion: 0,
        }
    }

    /// Copies each of `activations`, the previous stage's tensors of
    /// `tokens` rows, into the start of its boundary input, behind any
    /// forward in flight on the stream.
    fn copy_in(
        &mut self,
        rt: &mut dyn engine_core::RuntimeBridge,
        activations: &[TensorHandle],
        tokens: usize,
    ) -> Result<(), String> {
        let buffers = self.inputs.stage_boundary_buffers();
        for ((tensor, buffer), shape) in activations.iter().zip(buffers).zip(&self.boundary) {
            validate_activation(rt, tensor, *shape, tokens)?;
            let bytes = tokens * shape.width * shape.dtype.size_bytes();
            rt.copy_tensor_range(buffer, 0, tensor, 0, bytes);
        }
        Ok(())
    }

    /// Runs one eager forward of `batch` on the stand-in cache and waits for
    /// it, its outputs dropped unread, for the memory ledger. The boundary
    /// inputs hold whatever their buffers hold: nothing reads the outputs.
    fn warmup_forward(&mut self, rt: &mut dyn engine_core::RuntimeBridge, batch: &ReadyBatch) {
        let spec = match &mut self.tail {
            Some(Tokens::Speculative(spec)) => Some(spec.as_mut()),
            _ => None,
        };
        forward::stage(rt, &mut self.inputs, batch, false, spec);
        let output = forward::launch(
            rt,
            None,
            &mut self.inputs,
            &self.model.decoder,
            batch,
            false,
        );
        let event = &self.completions[self.next_completion];
        rt.event_record(event);
        rt.event_synchronize(event);
        drop(output);
    }

    /// The widest prefills a ticket of `width` tokens runs
    /// ([`unified_warmup::widest_shapes`]), each eager on the stand-in cache,
    /// as a complete engine measures them. Returns whether every forward ran.
    fn warmup_prefill(&mut self, rt: &mut dyn engine_core::RuntimeBridge, width: usize) -> bool {
        let kv = self.kv.clone();
        let spec = &kv.cache().derived().spec;
        let (max_seq_len, max_rows) = (spec.max_seq_len as usize, spec.max_batch_size as usize);
        let mut ran = true;
        for shape in unified_warmup::widest_shapes(width, max_seq_len, max_rows) {
            ran &= unified_warmup::prefill(rt, &kv, shape, 1, &[], |rt, batch| {
                self.warmup_forward(rt, batch);
                true
            });
        }
        ran
    }

    /// One eager decode at the widest ticket, every row at the longest
    /// context, on the stand-in cache, then one row, so capture finds every
    /// kernel a narrower step runs already launched
    /// ([`unified_warmup::decode_warmup_counts`]). On a speculating stage each
    /// row verifies its drafts. Returns whether the widest decode ran.
    fn warmup_decode(&mut self, rt: &mut dyn engine_core::RuntimeBridge) -> bool {
        let kv = self.kv.clone();
        let spec = &kv.cache().derived().spec;
        let verify = self.verify_width();
        // A verify row's token and its drafts must fit the longest sequence.
        let cache_len = (spec.max_seq_len as usize)
            .saturating_sub(1 + verify.unwrap_or(0))
            .max(1);
        let steps = unified_warmup::decode_warmup_counts(spec.max_batch_size as usize, 1);
        let mut forward = |rt: &mut dyn engine_core::RuntimeBridge, batch: &mut ReadyBatch| {
            self.warmup_forward(rt, batch);
            true
        };
        let ran =
            unified_warmup::stand_in_decode(rt, &kv, &steps[0], cache_len, verify, &mut forward);
        if ran {
            for counts in &steps[1..] {
                unified_warmup::stand_in_decode(rt, &kv, counts, cache_len, verify, &mut forward);
            }
        }
        ran
    }

    /// The widest prefill filled with images, as a complete engine measures
    /// its vision encoder ([`Vision::warmup_prefill`]): each image encoded,
    /// then the prefill run through the decoder. Returns whether it ran.
    fn warmup_vision(&mut self, rt: &mut dyn engine_core::RuntimeBridge, width: usize) -> bool {
        let kv = self.kv.clone();
        let Some((shape, images)) =
            (self.vision.as_ref()).and_then(|vision| vision.warmup_prefill(&kv, width))
        else {
            return false;
        };
        let ran = unified_warmup::prefill(rt, &kv, shape, 1, &images, |rt, batch| {
            if let Some(vision) = &mut self.vision {
                vision.encode(rt, batch);
            }
            self.warmup_forward(rt, batch);
            true
        });
        if let Some(vision) = &self.vision {
            vision.clear_cache();
        }
        ran
    }

    /// Captures decode with `runner` on the sized pool, through
    /// [`forward::capture_decode`], holding `floor` free after it. Returns
    /// the floor each device held.
    ///
    /// # Errors
    /// As [`forward::capture_decode`].
    fn capture_decode(
        &mut self,
        rt: &mut dyn engine_core::RuntimeBridge,
        mut runner: CaptureRunner,
        floor: &[usize],
    ) -> Result<Vec<usize>, String> {
        let spec = match &mut self.tail {
            Some(Tokens::Speculative(spec)) => {
                spec.decode_replays();
                Some(spec.as_mut())
            }
            _ => None,
        };
        let floor =
            forward::with_capture_target(&mut self.inputs, &self.model.decoder, spec, |target| {
                forward::capture_decode(rt, &mut runner, target, &self.kv, floor, false, true)
            })?;
        self.capture = Some(runner);
        Ok(floor)
    }

    /// The drafts a speculating stage verifies each decode step; `None` on a
    /// stage that does not speculate.
    fn verify_width(&self) -> Option<usize> {
        match &self.tail {
            Some(Tokens::Speculative(spec)) => Some(spec.width()),
            _ => None,
        }
    }
}

impl StageForward for ArtifactStage {
    fn boundary_tensors(&self) -> &[BoundaryTensorShape] {
        &self.boundary
    }

    fn speculates(&self) -> bool {
        self.verify_width().is_some()
    }

    fn vision_cache(&self) -> Option<&Arc<Mutex<VisionEmbeddingCache>>> {
        self.vision.as_ref().map(Vision::cache)
    }

    fn encode_images(
        &mut self,
        rt: &mut dyn engine_core::RuntimeBridge,
        batch: &mut ReadyBatch,
    ) -> Result<(), String> {
        if let Some(vision) = &mut self.vision
            && batch.vision.is_some()
        {
            vision.encode(rt, batch);
        }
        Ok(())
    }

    fn prepare(
        &mut self,
        rt: &mut dyn engine_core::RuntimeBridge,
        batch: &ReadyBatch,
    ) -> Result<(), String> {
        debug_assert!(self.staged.is_none(), "a prepared plan is launched first");
        // A decode step a graph serves stages the records of the shape it was
        // captured at, padded to that shape's rows.
        let staged = match forward::align(self.capture.as_ref(), &mut self.inputs, &self.kv, batch)
        {
            Some(Prepared::Padded { batch, real }) => Staged {
                replays: true,
                padded: Some(Padded { batch, real }),
            },
            Some(Prepared::InPlace) => Staged {
                replays: true,
                padded: None,
            },
            None => Staged {
                replays: false,
                padded: None,
            },
        };
        let run = staged.padded.as_ref().map_or(batch, |padded| &padded.batch);
        let spec = match &mut self.tail {
            Some(Tokens::Speculative(spec)) => Some(spec.as_mut()),
            _ => None,
        };
        // The coordinator plans any replayed position; the stage stages the
        // rows as planned.
        forward::stage(rt, &mut self.inputs, run, false, spec);
        self.staged = Some(staged);
        Ok(())
    }

    fn launch(
        &mut self,
        rt: &mut dyn engine_core::RuntimeBridge,
        batch: &ReadyBatch,
        activations: &[TensorHandle],
        sample: bool,
    ) -> Result<(), String> {
        debug_assert!(
            self.launched.len() < self.completions.len(),
            "the runner launches at most one plan behind the one it finishes"
        );
        let staged =
            (self.staged.take()).ok_or("pipeline stage launched a plan it did not prepare")?;
        let tokens = boundary_rows(batch);
        if self.kind.consumes_activations() {
            self.copy_in(rt, activations, tokens)?;
        }
        let run = staged.padded.as_ref().map_or(batch, |padded| &padded.batch);
        let mut output = forward::launch(
            rt,
            self.capture.as_mut(),
            &mut self.inputs,
            &self.model.decoder,
            run,
            staged.replays,
        );
        let outputs = if self.tail.is_some() {
            match output {
                Output::Replayed { id, .. } => Outputs::Replayed(id),
                Output::Eager(map) => Outputs::Eager(map),
            }
        } else {
            let replayed = matches!(output, Output::Replayed { .. });
            let rows = i64::try_from(tokens).map_err(|e| e.to_string())?;
            let handed = (self.boundary_outputs.iter().zip(&self.boundary))
                .map(|(name, shape)| {
                    let tensor = rt.get_tensor_from_map(output.map(), name);
                    // A padded step's outputs hold its pad rows after the
                    // scheduled ones.
                    let width = i64::try_from(shape.width).map_err(|e| e.to_string())?;
                    let rows = rt.create_view(&tensor, &[rows, width], shape.dtype);
                    if replayed {
                        rt.copy_tensor_owned(&rows)
                            .ok_or_else(|| "cannot keep a replayed graph's outputs".to_owned())
                    } else {
                        Ok(rows)
                    }
                })
                .collect::<Result<_, String>>()?;
            Outputs::Handed(handed)
        };
        let event = self.next_completion;
        self.next_completion = (event + 1) % self.completions.len();
        rt.event_record(&self.completions[event]);
        self.launched.push_back(Launched {
            outputs,
            event,
            sample,
            padded: staged.padded,
        });
        Ok(())
    }

    fn finish(
        &mut self,
        rt: &mut dyn engine_core::RuntimeBridge,
        batch: ReadyBatch,
    ) -> Result<PipelineStageOutput, String> {
        let Launched {
            outputs,
            event,
            sample,
            padded,
        } = (self.launched.pop_front())
            .ok_or("pipeline stage finished a plan with no forward in flight")?;
        // A send must never read a producer that was only submitted.
        rt.event_synchronize(&self.completions[event]);
        let mut eager;
        let output = match outputs {
            Outputs::Handed(tensors) => return Ok(PipelineStageOutput::Activations(tensors)),
            Outputs::Replayed(id) => (self.capture.as_mut())
                .and_then(|capture| capture.output_map_mut(id))
                .ok_or("a replayed forward's graph is gone")?,
            Outputs::Eager(map) => {
                eager = map;
                &mut eager
            }
        };
        match &mut self.tail {
            Some(Tokens::Sampled(sampler)) => {
                if !sample {
                    return Ok(PipelineStageOutput::PrefillComplete);
                }
                let run = padded.as_ref().map_or(&batch, |padded| &padded.batch);
                let tokens = sampler.sample(rt, output, run);
                Ok(PipelineStageOutput::Tokens(match &padded {
                    // A pad row's token is dropped with the row.
                    Some(padded) => (padded.real.iter())
                        .map(|&row| {
                            tokens
                                .get(row)
                                .copied()
                                .unwrap_or_else(SampledToken::unusable)
                        })
                        .collect(),
                    None => tokens.into_vec(),
                }))
            }
            Some(Tokens::Speculative(spec)) => {
                let committed = match &padded {
                    Some(padded) => spec.finish_padded(
                        rt,
                        output,
                        batch,
                        &padded.real,
                        padded.batch.batch_size(),
                    ),
                    None => spec.finish(rt, output, batch),
                };
                Ok(PipelineStageOutput::Committed {
                    tokens: committed.sampled_tokens.into_vec(),
                    next_drafts: (committed.spec_next_draft_tokens)
                        .ok_or("the fused speculative graph proposed no drafts")?
                        .into_vec(),
                })
            }
            Some(Tokens::BlockDiffusion(_)) | None => {
                Err("a pipeline stage with no tokens to sample finished a sampling forward".into())
            }
        }
    }
}

/// A boundary tensor `[tokens, width]` of `dtype`, as a layout declares it.
fn boundary_shape(
    dtype: &str,
    width: Option<usize>,
    path: &str,
) -> Result<BoundaryTensorShape, String> {
    match (Dtype::from_max_name(dtype), width) {
        (Some(dtype), Some(width)) if width > 0 => Ok(BoundaryTensorShape { width, dtype }),
        _ => Err(format!(
            "{path}: a stage boundary tensor is [tokens, width] of a dtype the engine moves"
        )),
    }
}

/// What crosses `stage`'s cuts, read off its decoder's plan and layouts.
fn cuts(stage: ArtifactDecoder<'_>, plan: &DecoderPlan) -> Result<Cuts, String> {
    let inputs = (plan.inputs.iter().zip(&plan.shapes))
        .filter(|(slot, _)| slot.field == Field::StageBoundaryInputs)
        .map(|(slot, shape)| {
            let width = match shape.as_slice() {
                [_, Dim::Static(width)] => usize::try_from(*width).ok(),
                _ => None,
            };
            boundary_shape(&slot.dtype, width, &slot.path)
        })
        .collect::<Result<_, String>>()?;
    let decoder = decoder_graph(stage)?;
    let slots: Vec<_> = (plan.outputs.iter().enumerate())
        .filter(|(_, slot)| slot.field == Field::StageBoundaryOutputs)
        .collect();
    let names = plan.output_names(Field::StageBoundaryOutputs);
    if names.len() != slots.len() {
        return Err("the engine names too few graph outputs for its stage boundary".into());
    }
    let outputs = (slots.into_iter().zip(names))
        .map(|((i, slot), name)| {
            let layout = &decoder.outputs[i];
            let width = match layout.shape.as_slice() {
                [_, width] => width.as_u64().and_then(|n| usize::try_from(n).ok()),
                _ => None,
            };
            Ok((name, boundary_shape(&layout.dtype, width, &slot.path)?))
        })
        .collect::<Result<Vec<_>, String>>()?;
    Ok(Cuts { inputs, outputs })
}

/// Refuses a pipeline the stage path does not serve, read off its
/// `artifact`, whose speculation the last stage runs.
///
/// # Errors
/// Stages on several devices, speculation other than by one draft forward
/// per draft that every decode step verifies in full without a successor
/// replay, a synthetic acceptance verdict, a block-diffusion denoiser, or a
/// default `min_new_tokens`.
fn check_pipeline(artifact: &PipelineArtifact) -> Result<(), String> {
    let engine = &artifact.engine_config;
    if engine.devices.len() != 1 || engine.replicas() != 1 {
        return Err("a pipeline stage runs on one device".into());
    }
    if let Some(spec) = &engine.speculative
        && (spec.proposer != Proposer::Sequential
            || spec.successor_replay
            || spec.per_row_verify
            || !spec.verify_widths.contains(&spec.num_speculative_tokens))
    {
        return Err(format!(
            "its {} speculation is not one a pipeline's last stage serves: one draft forward \
             per draft, every draft verified each step, and no successor replay",
            spec.speculative_method
        ));
    }
    // A pipeline replica takes no --synthetic-acceptance-length to
    // acknowledge the verdict with.
    if let Some(length) =
        (engine.speculative.as_ref()).and_then(|spec| spec.synthetic_acceptance_length)
    {
        return Err(format!(
            "it records synthetic_acceptance_length {length}, which a pipeline stage does not \
             serve; re-export without --synthetic-acceptance-rate"
        ));
    }
    if artifact.block_diffusion.is_some() {
        return Err("a pipeline stage runs no block-diffusion denoiser".into());
    }
    let min_tokens = artifact.sampling_defaults.min_new_tokens;
    if min_tokens > 0 {
        return Err(format!(
            "its sampling_defaults.min_new_tokens is {min_tokens}, which a pipeline does not \
             apply: re-export without min_new_tokens in the checkpoint's \
             generation_config.json, or serve without pipeline parallelism"
        ));
    }
    Ok(())
}

/// A pipeline artifact's stages, as the coordinating process reads them.
pub struct StagedPipeline {
    /// What the coordinator reads of the stages.
    pub shape: PipelineShape,
    /// The artifact's export digest.
    pub digest: String,
    /// Whether a stage loads draft weights: a speculating last stage's.
    pub loads_draft: bool,
    /// The logit width, and the token ids that end a turn.
    pub vocab_size: usize,
    pub eos_token_ids: Vec<i64>,
    /// The artifact, whose vision graph serves the pipeline's images when it
    /// records one, and whose stages hand their KV off under
    /// [`pipeline_handoff`].
    pub artifact: PipelineArtifact,
}

/// Reads the pipeline artifact at `path`. One export writes every stage, so
/// the stages share the checkpoint, the capacities and the page size, and
/// each takes what the stage before it hands on.
///
/// # Errors
/// An artifact that does not load, holds the whole decoder, or holds a
/// stage this path does not serve.
pub fn read_pipeline(path: &Path) -> Result<StagedPipeline, String> {
    let refuse = |e: String| format!("pipeline artifact {}: {e}", path.display());
    let artifact = PipelineArtifact::load_pipeline(path).map_err(refuse)?;
    check_pipeline(&artifact).map_err(refuse)?;
    let last = artifact.num_stages() - 1;
    let (mut leaves, mut loads_draft, mut earlier_stages_recur) = (0, false, false);
    for (index, stage) in artifact.stages().enumerate() {
        let (derived, _) =
            engine_kv::artifact::derive_layout(stage.kv_cache(), &stage_bounds(stage))
                .map_err(|e| refuse(e.to_string()))?;
        // Each stage's leaves lead the agreed list, so the pipeline's are the
        // most any stage holds, a verify ring not among them.
        let held = (derived.spec.leaves.iter())
            .filter(|leaf| leaf.class.kind() != LeafKind::Scratch)
            .count();
        leaves = leaves.max(held);
        loads_draft |= (artifact.weight_naming)
            .transform(stage.role(), CheckpointRole::Draft)
            .is_some();
        // Only the last stage speculates. A stage before it that holds
        // recurrent state advances it over every draft it computes.
        earlier_stages_recur |= index < last
            && (stage.kv_cache().caches.iter()).any(|cache| matches!(cache, KVCache::Recurrent(_)));
    }
    let engine = &artifact.engine_config;
    let tokenizer =
        (artifact.tokenizer.as_ref()).ok_or_else(|| refuse("it records no tokenizer".into()))?;
    let speculation = (engine.speculative.as_ref()).map(|spec| ShapeSpeculation {
        draft_width: spec.num_speculative_tokens,
        stochastic: spec.samples_rows(),
        // [`check_pipeline`] refuses a successor replay.
        replays_successors: false,
        drafts_for_decoder: earlier_stages_recur,
    });
    Ok(StagedPipeline {
        shape: PipelineShape {
            stages: artifact.num_stages(),
            max_rows: engine.max_batch_size,
            max_tokens: engine.max_batch_input_tokens,
            max_context: engine.max_length,
            page_size: artifact.kv_cache.page_size,
            leaves,
            speculation,
        },
        digest: artifact.export_digest(),
        loads_draft,
        vocab_size: tokenizer.vocab_size,
        eos_token_ids: tokenizer.eos_token_ids.clone(),
        artifact,
    })
}

/// What the stages of `artifact` hand their KV off under, for a KV export or
/// a decoder share.
///
/// # Errors
/// A stage whose layout does not derive or that carries per-request state
/// other than recurrent state rows, or stages the contract refuses.
pub fn pipeline_handoff(artifact: &PipelineArtifact) -> Result<ArtifactHandoff, String> {
    let stages: Vec<_> = (artifact.stages())
        .enumerate()
        .map(|(index, stage)| stage_kv(stage).map_err(|e| format!("pipeline stage {index}: {e}")))
        .collect::<Result<_, _>>()?;
    ArtifactHandoff::new(
        artifact.transfer_model_id()?,
        &stages,
        artifact.kv_cache.page_size,
    )
}

/// `stage`'s KV as its export hands it off ([`StageKv`]): its attention
/// groups in leaf order, each with the layers the stage holds of it, then
/// its recurrent state rows in leaf order. A stage padded to the widest
/// stage's records the layers its first slots hold (`held_layers`). A
/// scratch region after the state rows is a verify ring, the verify's own
/// record, which the hand-off never carries.
///
/// # Errors
/// A layout that does not derive, a cache that holds more layers than slots,
/// or per-request state other than recurrent state rows (a scratch ring a
/// decode resumes from), which a pipeline artifact's stages do not hand off.
fn stage_kv(stage: ArtifactDecoder<'_>) -> Result<StageKv, String> {
    let (derived, attention) =
        engine_kv::artifact::derive_layout(stage.kv_cache(), &stage_bounds(stage))
            .map_err(|e| e.to_string())?;
    let paged = (derived.spec.leaves.iter())
        .filter(|leaf| matches!(leaf.class.kind(), LeafKind::Full | LeafKind::Window { .. }))
        .count();
    if paged != attention.groups.len() {
        return Err("its paged leaves are not its attention groups".into());
    }
    let mut held = Vec::with_capacity(paged);
    let mut rows = Vec::new();
    let mut verify_rings = 0;
    for cache in &stage.kv_cache().caches {
        let (held_layers, leaves) = match cache {
            KVCache::Mha(c) | KVCache::Msa(c) | KVCache::MsaIndex(c) => (c.held_layers, &c.leaves),
            KVCache::Mla(c) => (c.held_layers, &c.leaves),
            KVCache::Recurrent(recurrent) => {
                for region in &recurrent.regions {
                    if region.scratch {
                        verify_rings += 1;
                        continue;
                    }
                    if verify_rings > 0 {
                        return Err("a scratch state region precedes its state rows, which a \
                                    pipeline does not hand off"
                            .into());
                    }
                    let dtype = Dtype::from_max_name(&region.dtype)
                        .ok_or_else(|| format!("unknown state dtype {}", region.dtype))?;
                    rows.push(StageRows {
                        layers: region.held_layers.unwrap_or(region.num_layers),
                        slots: region.num_layers,
                        row_bytes: region.row_shape.iter().product::<usize>() * dtype.size_bytes(),
                        dtype,
                    });
                }
                continue;
            }
        };
        for leaf in leaves {
            if !matches!(leaf.group, KVPoolGroup::Full | KVPoolGroup::SlidingWindow) {
                return Err(format!(
                    "its {} leaf carries per-request state, which a pipeline does not hand off",
                    leaf.leaf_id
                ));
            }
            let slots = attention.groups[held.len()].num_layers;
            held.push(held_layers.unwrap_or(slots));
        }
    }
    // Each scratch leaf the derivation counts as state is a skipped verify
    // ring; any other is state this stage could not hand off.
    let scratch_state = (derived.spec.leaves.iter())
        .filter(|leaf| leaf.class.carries_state() && leaf.class.kind() == LeafKind::Scratch)
        .count();
    if scratch_state != verify_rings {
        return Err(
            "its KV carries per-request scratch state, which a pipeline does not hand off".into(),
        );
    }
    if (held.iter().zip(&attention.groups)).any(|(&layers, kv)| layers > kv.num_layers)
        || rows.iter().any(|row| row.layers > row.slots)
    {
        return Err("a cache holds more layers than its slots".into());
    }
    Ok(StageKv {
        groups: attention.groups,
        held,
        rows,
    })
}

/// The bounds `stage` lays its KV layout out with. Only the coordinator's
/// pool caches prefixes; a stage plans without them, as every stage does. A
/// speculating stage's caches take its draft forward's records.
fn stage_bounds(stage: ArtifactDecoder<'_>) -> LayoutBounds {
    let engine = &stage.artifact().engine_config;
    LayoutBounds {
        n_devices: 1,
        data_parallel_degree: 1,
        max_seq_len: engine.max_length,
        max_batch_size: engine.max_batch_size,
        prefix_caching: false,
        image_row_bytes: None,
        draft_query_len: stage.speculative().map_or(0, |spec| spec.draft_query_len),
    }
}

/// Loads `bootstrap`'s stage from `source`, its part of the pipeline
/// artifact, sizes its pool at the plan every stage agrees on, captures its
/// decode when asked, brings up its KV tier, and returns its worker
/// configuration and the runner its worker service drives. `media` reaches
/// only the first stage of a pipeline that serves images: the registry the
/// coordinator files each request's images in, and the largest image the
/// media preprocessor lays out, which the stage measures its vision encoder
/// with.
///
/// # Errors
/// An artifact other than the one the replica's identity was taken from, a
/// checkpoint that does not load, a forward that cannot be measured, an
/// agreement the stage's pool cannot honor, or a decode that does not
/// capture.
#[allow(clippy::too_many_lines)] // one linear stage boot
pub fn load_stage(
    bootstrap: &Bootstrap,
    source: &ArtifactSource,
    media: Option<(Arc<PipelineMedia>, Option<RequestImage>)>,
) -> Result<(WorkerConfig, TieredStage<PipelineStageRunner>), String> {
    let stage_id = bootstrap.stage_id;
    let path = &source.artifact;
    let refuse = |e: String| {
        format!(
            "stage {stage_id} of pipeline artifact {}: {e}",
            path.display()
        )
    };
    let artifact = PipelineArtifact::load_pipeline(path).map_err(refuse)?;
    // The supervisor checked the pipeline it read ([`read_pipeline`]).
    if bootstrap.manifest_sha256 != artifact_digest(&artifact.export_digest()) {
        return Err(refuse("it changed after the supervisor read it".into()));
    }
    let num_stages = artifact.num_stages();
    let stage = (artifact.stage(stage_id))
        .ok_or_else(|| refuse("the pipeline has no such stage".into()))?;
    // The hand-off a KV export binds to, and a decoder share is read by, as
    // the supervisor builds it, with the stage's own layout.
    let handoff = (bootstrap.disagg_export || bootstrap.dkv_decoder_share.is_some())
        .then(|| {
            let layout = artifact_stage_layout(&stage_kv(stage)?, artifact.kv_cache.page_size);
            Ok::<_, String>((pipeline_handoff(&artifact)?, layout))
        })
        .transpose()
        .map_err(refuse)?;
    let engine = &artifact.engine_config;
    let tokenizer = artifact
        .tokenizer
        .as_ref()
        .ok_or_else(|| refuse("it records no tokenizer".into()))?;
    let (max_rows, max_tokens, max_context) = (
        engine.max_batch_size,
        engine.max_batch_input_tokens,
        engine.max_length,
    );
    let plan = decoder_plan(stage).map_err(refuse)?;
    let cuts = cuts(stage, &plan).map_err(refuse)?;
    let kind = PipelineStageKind::of(stage_id, num_stages);
    let last = stage_id + 1 == num_stages;
    // A stage before a speculating last stage takes each decode row with its
    // drafts, a shape no decode graph it would capture serves.
    let capture =
        capture_asked(source.capture_decode, engine) && (last || engine.speculative.is_none());
    if capture && let Some(why) = capture_refusal(engine, stage.speculative(), &plan) {
        return Err(refuse(format!(
            "device graph capture does not serve it: {why}; pass --no-device-graph-capture"
        )));
    }
    engine_core::nvtx::set_enabled(true);
    // The stage sees its own GPU alone.
    let mut rt = RuntimeBridge::open(&[0])?;
    let weights_path = source.weights.to_str().ok_or("weight path is not UTF8")?;
    let draft_weights_path = (source.draft_weights.as_deref())
        .map(|path| path.to_str().ok_or("draft weight path is not UTF8"))
        .transpose()?;
    let load = Load {
        weights_path,
        draft_weights_path,
        sampler: &SamplerConfig::default(),
        token_bound: tokenizer.sampleable_vocab_size,
        eos_token_ids: &tokenizer.eos_token_ids,
        max_batch_size: max_rows,
        release_weight_pages: true,
    };
    let (model, tail) = match (last, bootstrap.no_sampler) {
        (false, _) => (
            Model::load_decoder(&mut rt, stage, &plan, &load).map_err(refuse)?,
            None,
        ),
        (true, false) => {
            let (model, tokens) = Model::load(&mut rt, stage, &plan, &load).map_err(refuse)?;
            (model, Some(tokens))
        }
        // Greedy on the host, which the coordinator enforces.
        (true, true) => (
            Model::load_decoder(&mut rt, stage, &plan, &load).map_err(refuse)?,
            Some(Tokens::Sampled(Box::new(ArgmaxSampler::new(
                tokenizer.vocab_size,
                tokenizer.sampleable_vocab_size,
            )))),
        ),
    };
    // The first stage's vision graph loads before the pool is sized, so its
    // weights count as resident.
    let (media, warmup) = media.unzip();
    let images = warmup
        .map(|warmup_image| {
            let plan = VisionPlan::for_artifact(&artifact)?
                .ok_or("its vision graph names no inputs; re-export it")?;
            Ok::<_, String>(Images {
                plan: Arc::new(plan),
                // Each image row is one of a ticket's tokens.
                rows: max_tokens,
                cache_bytes: DEFAULT_VISION_CACHE_BYTES,
                // Only the coordinator's pool caches prefixes, and the stages'
                // pool agreement holds no embedding leaf.
                device_cache: false,
                warmup_image,
            })
        })
        .transpose()
        .map_err(refuse)?;
    let vision = (images.as_ref())
        .map(|images| Vision::load(&mut rt, &artifact, &plan, images, weights_path))
        .transpose()
        .map_err(refuse)?;
    // A stage after the first receives each boundary tensor into a slot per
    // window slot, and a stage before the last holds each tensor it hands on
    // until its send completes, one per window slot. They come out of the
    // budget before the pool does.
    let window_bytes = |shapes: &mut dyn Iterator<Item = &BoundaryTensorShape>| {
        let row: usize = shapes
            .map(|shape| shape.width * shape.dtype.size_bytes())
            .sum();
        max_tokens.checked_mul(row)?.checked_mul(bootstrap.window)
    };
    let activation_bytes = window_bytes(&mut cuts.inputs.iter())
        .zip(window_bytes(
            &mut cuts.outputs.iter().map(|(_, shape)| shape),
        ))
        .and_then(|(received, handed)| received.checked_add(handed))
        .and_then(|bytes| u64::try_from(bytes).ok())
        .ok_or("activation reservation overflow")?;
    // A speculating stage keeps the draft distributions of the step that
    // drafted for its rows past its own forward, which the measured forwards
    // never hold.
    let held_draft_probs = (stage.speculative())
        .map(|spec| draft_probs_layout(&plan, spec.num_speculative_tokens))
        .transpose()
        .map_err(refuse)?
        .unwrap_or_default();
    if let Some(why) = memory_probe::unmeasurable(&rt, 1) {
        return Err(format!("stage {stage_id}: {why}"));
    }
    // The stage measures its forward on a stand-in cache, as a complete
    // engine does, and sizes its pool from the measurement.
    let bounds = stage_bounds(stage);
    let reference = stage_ledger(None, activation_bytes, 0)
        .budget(&[stage_device(&rt)], bootstrap.device_memory_utilization)
        .map_err(|e| e.to_string())?;
    let sm_count = rt.gpu_sm_count();
    let mut stand_in = UnifiedKvCache::stand_in_from_layout(
        stage.kv_cache(),
        &bounds,
        reference.pool_bytes,
        sm_count,
    )
    .map_err(|e| e.to_string())?;
    kernel_dispatch(&rt, &mut stand_in).map_err(refuse)?;
    stand_in.allocate(&mut rt).map_err(|e| e.to_string())?;
    let kv = UnifiedKv::new(stand_in);
    let at_arena = stage_device(&rt);
    let at_mark = memory_probe::mark(&rt, 1);
    let image_rows = images.as_ref().map_or(0, |images| images.rows);
    let inputs = PlannedInputSet::new(
        max_rows,
        image_rows,
        &plan,
        &mut rt,
        &kv,
        None,
        vision.is_some(),
        false,
    )
    .map_err(|e| refuse(format!("cannot bind its decoder's inputs: {e}")))?
    .with_token_bound(tokenizer.vocab_size)
    .with_cache_window(cache_window(stage.kv_cache()))
    .map_err(|e| refuse(format!("cannot bind its decoder's inputs: {e}")))?;
    let mut compute =
        ArtifactStage::new(&mut rt, model, inputs, tail, vision, kv.clone(), kind, cuts);
    let mut shapes = Vec::new();
    let prefill = compute.warmup_prefill(&mut rt, max_tokens);
    if prefill {
        shapes.push(memory_probe::measure(&rt, &at_mark));
        memory_probe::log_shape("pipeline stage prefill", shapes.last().expect("pushed"));
    }
    let at_decode = memory_probe::mark(&rt, 1);
    let mut decode_transients = None;
    if compute.warmup_decode(&mut rt) {
        shapes.push(memory_probe::measure(&rt, &at_mark));
        decode_transients = Some(memory_probe::measure(&rt, &at_decode));
        memory_probe::log_shape("pipeline stage decode", shapes.last().expect("pushed"));
    }
    // The encoder's transients and the image rows ride beside the prefill's
    // own. Before the decode shape, which stays last.
    if prefill && compute.warmup_vision(&mut rt, max_tokens) {
        let probes = memory_probe::measure(&rt, &at_mark);
        memory_probe::log_shape(
            "pipeline stage vision (images filling the widest prefill)",
            &probes,
        );
        let at = shapes.len() - usize::from(decode_transients.is_some());
        shapes.insert(at, probes);
    }
    if let Some(why) = memory_probe::unmeasured_forward(!shapes.is_empty()) {
        return Err(why);
    }
    // The stage captures after it sizes its pool, so its captured graphs keep
    // the widest decode's transients, as on a complete boot that does.
    let measurement = Measurement::new(&shapes, decode_transients.as_deref().filter(|_| capture));
    let mut ledger = stage_ledger(Some(&measurement), activation_bytes, 0);
    claim_held_draft_probs(&mut ledger, &held_draft_probs);
    let pool_bytes = ledger
        .budget(&[at_arena], bootstrap.device_memory_utilization)
        .map_err(|e| e.to_string())?
        .pool_bytes;
    #[allow(clippy::cast_precision_loss)] // a log field
    let pool_gib = pool_bytes as f64 / f64::from(1u32 << 30);
    info!(
        target: "max.engine.memory",
        pool_gib,
        "memory ledger: pipeline stage KV pool sized from its measured forward\n{}",
        ledger.table()
    );
    // The stage plans on its own bytes; the stages then agree on the ratios
    // and the smallest M (design 3.15) before anything is allocated.
    let own = UnifiedKvCache::from_layout(stage.kv_cache(), &bounds, pool_bytes, sm_count)
        .map_err(|e| format!("stage {stage_id}: {e}"))?;
    let (proposal, agreed, huge_bytes) = agree_stage_plan(bootstrap, own.plan())?;
    drop(own);
    let mut cache = UnifiedKvCache::from_layout_agreed(
        stage.kv_cache(),
        &bounds,
        pool_bytes,
        huge_bytes,
        agreed.huge_pages,
        sm_count,
    )
    .map_err(|e| format!("stage {stage_id}: {e}"))?;
    kernel_dispatch(&rt, &mut cache).map_err(refuse)?;
    // The inputs move from the stand-in to the agreed arena, then the
    // stand-in's is freed.
    rt.synchronize_devices();
    kv.size(&mut rt, cache.clone())?;
    compute.inputs.rewire_kv(&mut rt);
    // SAFETY: the device is idle, the stage rewired every input it wired from
    // a stand-in view, nothing was captured, and no other handle to the
    // stand-in reads its arena again.
    unsafe { kv.release_stand_in() }?;
    info!(
        stage = stage_id,
        agreed_huge_pages = agreed.huge_pages,
        own_huge_pages = proposal.huge_pages,
        realized_huge_pages = cache.plan().huge_pages,
        leaf_ratios = ?agreed.leaves.iter().map(|l| l.ratio).collect::<Vec<_>>(),
        "pipeline stage KV pool allocated at the agreed M"
    );
    if capture {
        compute
            .inputs
            .pin_host_inputs(&plan, &engine.capture)
            .map_err(refuse)?;
        // A speculating last stage verifies every draft each step, in steps
        // of their own ([`check_pipeline`]).
        let speculation =
            (stage.speculative()).map_or_else(Speculation::default, |spec| Speculation {
                enabled: true,
                k: spec.num_speculative_tokens,
                ..Speculation::default()
            });
        let runner = capture_runner(stage, None, &cache, &[0], &speculation).map_err(refuse)?;
        let floor = memory_probe::capture_floor(&measurement, 1, 0, 0);
        let floor = compute
            .capture_decode(&mut rt, runner, &floor)
            .map_err(|why| refuse(format!("device graph capture does not serve it: {why}")))?;
        let captured = compute
            .capture
            .as_ref()
            .map_or(0, CaptureRunner::captured_count);
        memory_probe::log_capture(&mut rt, captured, &floor, false);
    }
    // The stage holds only the ledger's margin for what comes up after its
    // pool was sized: its KV tier, export fabric and NCCL channels allocate
    // outside MLRT.
    // Its tier keys on the pipeline's identity, so no stage reattaches KV
    // that another export wrote.
    let before_bring_up = stage_device(&rt);
    let model_id = artifact.transfer_model_id().map_err(refuse)?;
    let identity = StageIdentity::Artifact {
        model_id: &model_id,
        digest: &bootstrap.manifest_sha256,
        images: artifact.serves_images(),
    };
    let layers = engine.pipeline_stages()[stage_id];
    let decoder = (bootstrap.dkv_decoder_share.as_ref())
        .zip(handoff.as_ref())
        .map(|(share, (handoff, layout))| DecoderRead {
            share,
            slices: decoder_slices(&handoff.contract, stage_id, &layout.0, share),
        });
    let tier = stage_tier(
        &mut rt,
        &cache,
        &identity,
        decoder,
        bootstrap,
        (layers.layer_start, layers.layer_end),
    )?;
    let export = match handoff {
        Some((handoff, layout)) if bootstrap.disagg_export => Some(stage_export(
            &rt,
            &cache,
            &handoff.contract,
            layout,
            artifact.kv_cache.page_size,
            bootstrap,
            None,
        )?),
        _ => None,
    };
    drop(cache);
    let (inbound, outbound) = stage_channels(&rt, bootstrap, num_stages)?;
    memory_probe::check_after_sizing(
        "the stage's KV tier, export fabric and NCCL channels",
        &memory_probe::grown_bytes(&[before_bring_up], &[stage_device(&rt)]),
        engine_core::memory_ledger::margin_bytes(),
    );
    let geometry = StageGeometry::of_kv(&kv);
    let runner = PipelineStageRunner::new(
        PipelineStageRunnerConfig {
            stage_id,
            num_stages,
            window: bootstrap.window,
            max_rows,
            max_tokens,
            max_context,
        },
        geometry,
        Box::new(rt),
        kv,
        Box::new(compute) as Box<dyn StageForward>,
        inbound,
        outbound,
    )?;
    let runner = match media {
        Some(media) => runner.with_media(media)?,
        None => runner,
    };
    let worker = worker_config(bootstrap, &agreed, num_stages, max_rows, max_tokens)?;
    let stage = TieredStage::new(runner, tier);
    Ok((
        worker,
        match export {
            Some(export) => stage.with_export(export),
            None => stage,
        },
    ))
}

#[cfg(test)]
mod tests {
    use engine_core::pipeline_artifact::{ParallelConfig, PipelineArtifact, Proposer};

    use super::check_pipeline;

    /// A one-device artifact whose sequential speculation verifies every
    /// draft, which the stage path serves.
    fn served() -> PipelineArtifact {
        let mut artifact = crate::artifact::test_fixtures::artifact(1, 8, 64);
        let engine = &mut artifact.engine_config;
        engine.devices.truncate(1);
        engine.parallel = ParallelConfig {
            dp: 1,
            tp: 1,
            ep: 1,
            ..engine.parallel
        };
        if let Some(spec) = engine.speculative.as_mut() {
            spec.proposer = Proposer::Sequential;
        }
        artifact
    }

    #[test]
    fn a_pipeline_refuses_a_recorded_synthetic_verdict() {
        let mut artifact = served();
        assert_eq!(check_pipeline(&artifact), Ok(()));
        if let Some(spec) = artifact.engine_config.speculative.as_mut() {
            spec.synthetic_acceptance_length = Some(2.5);
        }
        let refusal = check_pipeline(&artifact).expect_err("a synthetic verdict");
        assert!(
            refusal.contains("synthetic_acceptance_length 2.5"),
            "{refusal}"
        );
    }

    #[test]
    fn a_pipeline_refuses_a_default_min_new_tokens() {
        let mut artifact = served();
        artifact.sampling_defaults.min_new_tokens = 4;
        let refusal = check_pipeline(&artifact).expect_err("no pipeline applies the default");
        assert!(
            refusal.contains("sampling_defaults.min_new_tokens is 4"),
            "{refusal}"
        );
        artifact.sampling_defaults.min_new_tokens = 0;
        assert_eq!(check_pipeline(&artifact), Ok(()));
    }
}
