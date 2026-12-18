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
//! artifact. [`load_stage`] loads the stage's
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

use engine_batch::{Device, Dim, Field};
use engine_core::{
    DeviceEventToken, Dtype, ReadyBatch, RequestImage, RuntimeBridge as _, SampledToken,
    SamplerConfig, TensorHandle, TensorMapHandle, VisionEmbeddingCache,
    config::{DEFAULT_VISION_CACHE_BYTES, Speculation},
    memory_ledger::Measurement,
    pipeline_artifact::{
        ArtifactDecoder, CheckpointRole, GraphRole, KVCache, KVCacheLayout, KVPoolGroup,
        PipelineArtifact, Proposer,
    },
    vision_plan::VisionPlan,
};
use engine_kv::{
    LayoutBounds, UnifiedKvCache,
    pool::{LeafKind, spec::LeafClass},
};
use engine_pp::worker::WorkerConfig;
use engine_rt::{
    BoundaryTensorShape, PipelineMedia, PipelineStageOutput, PipelineStageRunner,
    PipelineStageRunnerConfig, RuntimeBridge, StageForward, capture_target::DecodeReplay,
    ep_init::EpHandshake, kv_leaves::UnifiedKv, unified_warmup, validate_activation,
};
use tracing::{info, warn};

use crate::{
    artifact::{
        Images,
        boot::{
            cache_window, capture_asked, capture_refusal, capture_runner, claim_held_carried,
            decoder_graph, decoder_plan, device_memory, ep_handshake, kernel_dispatch,
            unserved_rows, unserved_sampling,
        },
        capture::{CaptureRunner, Prepared},
        decoder_plan::DecoderPlan,
        forward::{self, Output},
        model::{Load, Model, Tokens},
        planned_input_set::{PlannedInputSet, boundary_rows},
        spec_decode::carried_layouts,
        vision::Vision,
    },
    memory_probe,
    pipeline::{
        PipelineShape, ShapeSpeculation,
        export::{
            ArtifactHandoff, StageKv, StageRows, artifact_stage_layout, leaf_order, ring_groups,
        },
        stage_tier::{
            DecoderRead, StageIdentity, TieredStage, decoder_slices, handoff_pool_leaves,
        },
        startup::{
            Bootstrap, agree_stage_plan, artifact_digest, stage_channels, stage_export,
            stage_ledger, stage_tier, worker_config,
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
    /// The stage's expert-parallel handshake, whose counters `inputs` wires.
    /// Declared after `inputs` so the map drops before them.
    _ep: Option<EpHandshake>,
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
    /// The stage reads the previous stage's boundary tensors: every stage
    /// after the first.
    reads_activations: bool,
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
        ep: Option<EpHandshake>,
        tail: Option<Tokens>,
        vision: Option<Vision>,
        kv: UnifiedKv,
        reads_activations: bool,
        cuts: Cuts,
    ) -> Self {
        let (boundary_outputs, outbound): (Vec<_>, Vec<_>) = cuts.outputs.into_iter().unzip();
        Self {
            capture: None,
            inputs,
            _ep: ep,
            model,
            tail,
            vision,
            kv,
            reads_activations,
            boundary: if reads_activations {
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
        // The event is the first device's; the ledger reads every device's
        // peak.
        rt.synchronize_devices();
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
        match &mut self.vision {
            Some(vision) if batch.vision.is_some() => vision.encode(rt, batch),
            Some(vision) => vision.settle(rt),
            None => {}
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
        if self.reads_activations {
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
            Some(Tokens::BlockDiffusion(_) | Tokens::LabelScores(_)) | None => {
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

/// Checks that `plan` places every boundary tensor on the stage's first
/// device.
///
/// # Errors
/// The first boundary tensor on another device.
fn boundary_on_first_device(plan: &DecoderPlan) -> Result<(), String> {
    let boundary = [Field::StageBoundaryInputs, Field::StageBoundaryOutputs];
    match (plan.inputs.iter().chain(&plan.outputs))
        .find(|slot| boundary.contains(&slot.field) && slot.device != Device::Gpu(0))
    {
        Some(slot) => Err(format!(
            "{}: a stage boundary tensor is on {:?}, and a stage hands its boundary on from \
             its first device",
            slot.path, slot.device
        )),
        None => Ok(()),
    }
}

/// What crosses `stage`'s cuts, read off its decoder's plan and layouts.
///
/// # Errors
/// A boundary tensor that is not `[tokens, width]`, or that the decoder
/// places on a device other than the stage's first, where the channels to
/// the neighboring stages are.
fn cuts(stage: ArtifactDecoder<'_>, plan: &DecoderPlan) -> Result<Cuts, String> {
    boundary_on_first_device(plan)?;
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
/// Stages of several replicas, of context-parallel ranks, or whose experts
/// span more than a stage's devices, speculation other than by one draft
/// forward per draft that every decode step verifies in full, a synthetic
/// acceptance verdict, a block-diffusion denoiser, a default
/// `min_new_tokens`, or logit rows no artifact path serves.
fn check_pipeline(artifact: &PipelineArtifact) -> Result<(), String> {
    let engine = &artifact.engine_config;
    // One device's copy of a boundary tensor crosses a cut, and each replica
    // holds its own rows.
    if engine.replicas() != 1 {
        return Err(format!(
            "its stages run {} data-parallel replicas, and a pipeline stage runs one",
            engine.replicas()
        ));
    }
    // The coordinator pages a request by the artifact's page size, which a
    // context-parallel group's devices share out.
    if engine.parallel.dcp > 1 || engine.parallel.pcp > 1 {
        return Err(format!(
            "its stages split token positions over context-parallel ranks (dcp {}, pcp {}), \
             which a pipeline stage does not page",
            engine.parallel.dcp, engine.parallel.pcp
        ));
    }
    // A stage process sets up expert parallelism over its own devices.
    if engine.parallel.ep > engine.devices.len() {
        return Err(format!(
            "its experts span {} devices, more than the {} a pipeline stage runs on",
            engine.parallel.ep,
            engine.devices.len()
        ));
    }
    if let Some(spec) = &engine.speculative
        && (spec.proposer != Proposer::Sequential
            || spec.per_row_verify
            || !spec.verify_widths.contains(&spec.num_speculative_tokens))
    {
        return Err(format!(
            "its {} speculation is not one a pipeline's last stage serves: one draft forward \
             per draft, and every draft verified each step",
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
    if let Some(feature) = unserved_rows(artifact.logit_row_kind) {
        return Err(format!(
            "it was exported with {feature}, which this path does not serve yet"
        ));
    }
    // Only a whole-decoder boot sets up a collective group.
    // An export lists the graph once, or once a stage.
    if artifact.graph(GraphRole::CollectiveInit).is_some()
        || (artifact.stages()).any(|stage| stage.graph(GraphRole::CollectiveInit).is_some())
    {
        return Err(
            "it records a collective_init graph, which a pipeline stage does not run".into(),
        );
    }
    Ok(())
}

/// The sampling a pipeline request that sets none takes: each of
/// `temperature`, `top_k` and `top_p` the supervisor was started with, else
/// `artifact`'s `sampling_defaults`, as a complete engine resolves them.
/// `seed` starts the seeds that unseeded requests get. The last stage applies
/// no penalties, so it drops the artifact's default repetition penalty.
///
/// # Errors
/// A sampled default on a last stage whose graph samples no rows.
#[allow(clippy::float_cmp)] // `1` is the API's exact no-op sentinel.
pub fn pipeline_sampler(
    artifact: &PipelineArtifact,
    temperature: Option<f32>,
    top_k: Option<i64>,
    top_p: Option<f32>,
    seed: u64,
) -> Result<SamplerConfig, String> {
    let mut sampler = artifact
        .sampling_defaults
        .sampler(temperature, top_k, top_p, seed);
    let speculative = artifact.engine_config.speculative.as_ref();
    if let Some(refusal) = unserved_sampling(speculative, sampler.temperature) {
        return Err(refusal);
    }
    if sampler.repetition_penalty != 1.0 {
        warn!(
            repetition_penalty = sampler.repetition_penalty,
            "a pipeline applies no penalties, so it serves without the artifact's default \
             repetition penalty"
        );
        sampler.repetition_penalty = 1.0;
    }
    Ok(sampler)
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
    staged_pipeline(artifact).map_err(refuse)
}

/// [`read_pipeline`] of a loaded `artifact`.
fn staged_pipeline(artifact: PipelineArtifact) -> Result<StagedPipeline, String> {
    check_pipeline(&artifact)?;
    let last = artifact.num_stages() - 1;
    let (mut leaves, mut loads_draft, mut earlier_stages_recur) = (0, false, false);
    for (index, stage) in artifact.stages().enumerate() {
        let (derived, _) =
            engine_kv::artifact::derive_layout(stage.kv_cache(), &stage_bounds(stage))
                .map_err(|e| e.to_string())?;
        // Each stage's leaves lead the agreed list, so the pipeline's are the
        // most any stage holds, a verify ring (a row scratch) not among them.
        // A KV group's ring is a paged scratch leaf, which the stages hand
        // off.
        let held = (derived.spec.leaves.iter())
            .filter(|leaf| !matches!(leaf.class, LeafClass::Scratch { .. }))
            .count();
        leaves = leaves.max(held);
        loads_draft |= stage
            .weight_transform(stage.role(), CheckpointRole::Draft)
            .is_some();
        // Only the last stage speculates. A stage before it that holds
        // recurrent state advances it over every draft it computes.
        earlier_stages_recur |= index < last
            && (stage.kv_cache().caches.iter()).any(|cache| matches!(cache, KVCache::Recurrent(_)));
    }
    let engine = &artifact.engine_config;
    let tokenizer = (artifact.tokenizer.as_ref()).ok_or("it records no tokenizer")?;
    let speculation = (engine.speculative.as_ref()).map(|spec| ShapeSpeculation {
        draft_width: spec.num_speculative_tokens,
        stochastic: spec.samples_rows(),
        replays_successors: spec.successor_replay,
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
/// other than a ring or recurrent state rows, or stages the contract refuses.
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
/// groups in leaf order, the paged groups then the per-request rings (a
/// scratch cache, such as an indexer's tail), each with the layers the stage
/// holds of it, then its recurrent state rows in leaf order, and the pool
/// leaf id of each. A stage padded to the widest stage's records the layers
/// its first slots hold (`held_layers`). A scratch region after the state
/// rows is a verify ring, the verify's own record, which the hand-off never
/// carries.
///
/// # Errors
/// A layout that does not derive, a cache that holds more layers than slots,
/// or per-request state other than a ring or recurrent state rows, which a
/// pipeline artifact's stages do not hand off.
fn stage_kv(stage: ArtifactDecoder<'_>) -> Result<StageKv, String> {
    let layout = stage.kv_cache();
    stage_kv_of(layout, &handoff_bounds(stage)).map_err(|e| {
        let own = stage_bounds(stage);
        // The stage's own devices lay the cache out, and one device does not.
        let split = engine_kv::artifact::derive_layout(layout, &own).is_ok()
            && engine_kv::artifact::derive_layout(layout, &handoff_bounds(stage)).is_err();
        if split {
            format!(
                "its KV does not hand off as one device's, which each of a stage's {} devices \
                 must hold whole: {e}",
                own.n_devices
            )
        } else {
            e
        }
    })
}

/// [`stage_kv`] of a stage whose KV layout `layout` lays out with `bounds`.
fn stage_kv_of(layout: &KVCacheLayout, bounds: &LayoutBounds) -> Result<StageKv, String> {
    let (derived, attention) =
        engine_kv::artifact::derive_layout(layout, bounds).map_err(|e| e.to_string())?;
    let paged = (derived.spec.leaves.iter())
        .filter(|leaf| matches!(leaf.class.kind(), LeafKind::Full | LeafKind::Window { .. }))
        .count();
    let rings = ring_groups(&attention.groups);
    if paged + rings != attention.groups.len() {
        return Err("its paged leaves and rings are not its attention groups".into());
    }
    let mut held = Vec::with_capacity(attention.groups.len());
    let mut group_ids = Vec::with_capacity(attention.groups.len());
    let mut rows = Vec::new();
    let mut row_ids = Vec::new();
    let mut verify_rings = 0;
    for cache in &layout.caches {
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
                    row_ids.push(region.leaf_id.clone());
                }
                continue;
            }
        };
        for leaf in leaves {
            let kv = (attention.groups.get(held.len()))
                .ok_or("its leaves outnumber its attention groups")?;
            // A scratch cache's leaf is its ring, which travels as a row.
            let handed_off = match leaf.group {
                KVPoolGroup::Full | KVPoolGroup::SlidingWindow => kv.ring_rows().is_none(),
                KVPoolGroup::Scratch => kv.ring_rows().is_some(),
                KVPoolGroup::Recurrent => false,
            };
            if !handed_off {
                return Err(format!(
                    "its {} leaf carries per-request state, which a pipeline does not hand off",
                    leaf.leaf_id
                ));
            }
            held.push(held_layers.unwrap_or(kv.num_layers));
            group_ids.push(leaf.leaf_id.clone());
        }
    }
    // Each scratch leaf the derivation counts as state is a ring or a
    // skipped verify ring; any other is state this stage could not hand off.
    let scratch_state = (derived.spec.leaves.iter())
        .filter(|leaf| leaf.class.carries_state() && leaf.class.kind() == LeafKind::Scratch)
        .count();
    if held.len() != attention.groups.len() || scratch_state != rings + verify_rings {
        return Err(
            "its KV carries per-request scratch state, which a pipeline does not hand off".into(),
        );
    }
    if (held.iter().zip(&attention.groups)).any(|(&layers, kv)| layers > kv.num_layers)
        || rows.iter().any(|row| row.layers > row.slots)
    {
        return Err("a cache holds more layers than its slots".into());
    }
    let order: Vec<usize> = leaf_order(&attention.groups).collect();
    Ok(StageKv {
        groups: order.iter().map(|&g| attention.groups[g].clone()).collect(),
        held: order.iter().map(|&g| held[g]).collect(),
        rows,
        leaf_ids: (order.iter().map(|&g| group_ids[g].clone()))
            .chain(row_ids)
            .collect(),
    })
}

/// The bounds `stage` lays its KV layout out with, over the devices the
/// stage runs on. Only the coordinator's pool caches prefixes; a stage plans
/// without them, as every stage does. A speculating stage's caches take its
/// draft forward's records.
fn stage_bounds(stage: ArtifactDecoder<'_>) -> LayoutBounds {
    LayoutBounds {
        n_devices: stage.artifact().engine_config.devices.len(),
        ..handoff_bounds(stage)
    }
}

/// The bounds `stage` hands its KV off under: one device's layout, which a
/// decoder of one-device replicas reads. A stage of several devices hands
/// off its first device's copy, so every device must hold each leaf whole.
fn handoff_bounds(stage: ArtifactDecoder<'_>) -> LayoutBounds {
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

/// Loads `bootstrap`'s stage, its part of the pipeline artifact, sizes its
/// pool at the plan every stage agrees on, captures its decode when asked,
/// brings up its KV tier, and returns its worker configuration and the runner
/// its worker service drives. `media` reaches only the first stage of a
/// pipeline that serves images: the registry the coordinator files each
/// request's images in, and the largest image the media preprocessor lays
/// out, which the stage measures its vision encoder with.
///
/// # Errors
/// An artifact other than the one the replica's identity was taken from, a
/// checkpoint that does not load, a forward that cannot be measured, an
/// agreement the stage's pool cannot honor, or a decode that does not
/// capture.
#[allow(clippy::too_many_lines)] // one linear stage boot
pub fn load_stage(
    bootstrap: &Bootstrap,
    media: Option<(Arc<PipelineMedia>, Option<RequestImage>)>,
) -> Result<(WorkerConfig, TieredStage<PipelineStageRunner>), String> {
    let stage_id = bootstrap.stage_id;
    let source = &bootstrap.source;
    let path = &source.artifact;
    let refuse = |e: String| {
        format!(
            "stage {stage_id} of pipeline artifact {}: {e}",
            path.display()
        )
    };
    let artifact = PipelineArtifact::load_pipeline(path).map_err(refuse)?;
    // The supervisor checked the pipeline it read ([`read_pipeline`]).
    if bootstrap.artifact_digest != artifact_digest(&artifact.export_digest()) {
        return Err(refuse("it changed after the supervisor read it".into()));
    }
    let num_stages = artifact.num_stages();
    let stage = (artifact.stage(stage_id))
        .ok_or_else(|| refuse("the pipeline has no such stage".into()))?;
    // The hand-off a KV export binds to, and a decoder share is read by, as
    // the supervisor builds it, with the stage's own layout.
    let handoff = (bootstrap.disagg_export || !bootstrap.dkv_decoder_shares.is_empty())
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
    // Only a whole-decoder boot sets up a collective group.
    if plan.input(Field::CollectiveRegionData).is_some() {
        return Err(refuse(
            "its decoder reads collective regions, which a pipeline stage does not set up".into(),
        ));
    }
    let cuts = cuts(stage, &plan).map_err(refuse)?;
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
    // The stage process sees its own GPUs alone, numbered as the export
    // numbers a stage's devices.
    let ordinals = engine.gpu_ordinals().map_err(refuse)?;
    let devices = ordinals.len();
    let mut rt = RuntimeBridge::open(&ordinals)?;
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
    let (model, tail) = if last {
        let (model, tokens) = Model::load(&mut rt, stage, &plan, &load).map_err(refuse)?;
        (model, Some(tokens))
    } else {
        (
            Model::load_decoder(&mut rt, stage, &plan, &load).map_err(refuse)?,
            None,
        )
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
                // A stage has no scheduler: the coordinator's media registry
                // refuses an image an encoder-only pipeline would encode.
                pulls_required: false,
                landing_bytes: 0,
            })
        })
        .transpose()
        .map_err(refuse)?;
    let vision = (images.as_ref())
        .map(|images| Vision::load(&mut rt, &artifact, &plan, images, weights_path))
        .transpose()
        .map_err(refuse)?;
    // Only the current and next receives can be live locally. Sends
    // still lease their sources until the downstream stage consumes them.
    let window_bytes = |shapes: &mut dyn Iterator<Item = &BoundaryTensorShape>, slots| {
        let row: usize = shapes
            .map(|shape| shape.width * shape.dtype.size_bytes())
            .sum();
        max_tokens.checked_mul(row)?.checked_mul(slots)
    };
    let receive_slots = PipelineStageRunnerConfig::receive_slots(bootstrap.window);
    let activation_bytes = window_bytes(&mut cuts.inputs.iter(), receive_slots)
        .zip(window_bytes(
            &mut cuts.outputs.iter().map(|(_, shape)| shape),
            bootstrap.window,
        ))
        .and_then(|(received, handed)| received.checked_add(handed))
        .and_then(|bytes| u64::try_from(bytes).ok())
        .ok_or("activation reservation overflow")?;
    // A speculating stage keeps what the steps before it carried to its rows
    // past its own forward, which the measured forwards never hold.
    let held_carried = (stage.speculative())
        .map(|spec| carried_layouts(&plan, spec.num_speculative_tokens))
        .transpose()
        .map_err(refuse)?
        .unwrap_or_default();
    // Before the pool is sized, so the buffers it allocates count as
    // resident.
    let ep = ep_handshake(&mut rt, stage, &plan, devices).map_err(refuse)?;
    if let Some(why) = memory_probe::unmeasurable(&rt, devices) {
        return Err(format!("stage {stage_id}: {why}"));
    }
    // The stage measures its forward on a stand-in cache and sizes its pool
    // from the measurement.
    let bounds = stage_bounds(stage);
    let reference = stage_ledger(None, activation_bytes, devices)
        .budget(
            &device_memory(&rt, devices),
            bootstrap.device_memory_utilization,
        )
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
    let at_arena = device_memory(&rt, devices);
    let at_mark = memory_probe::mark(&rt, devices);
    let image_rows = images.as_ref().map_or(0, |images| images.rows);
    let inputs = PlannedInputSet::new(
        max_rows,
        image_rows,
        &plan,
        &mut rt,
        &kv,
        ep.as_ref(),
        vision.is_some(),
    )
    .map_err(|e| refuse(format!("cannot bind its decoder's inputs: {e}")))?
    .with_token_bound(tokenizer.vocab_size)
    .with_cache_window(cache_window(stage.kv_cache()))
    .map_err(|e| refuse(format!("cannot bind its decoder's inputs: {e}")))?;
    let mut compute = ArtifactStage::new(
        &mut rt,
        model,
        inputs,
        ep,
        tail,
        vision,
        kv.clone(),
        stage_id > 0,
        cuts,
    );
    let mut shapes = Vec::new();
    let prefill = compute.warmup_prefill(&mut rt, max_tokens);
    if prefill {
        shapes.push(memory_probe::measure(&rt, &at_mark));
        memory_probe::log_shape("pipeline stage prefill", shapes.last().expect("pushed"));
    }
    let at_decode = memory_probe::mark(&rt, devices);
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
    // the widest decode's transients.
    let measurement = Measurement::new(&shapes, decode_transients.as_deref().filter(|_| capture));
    let mut ledger = stage_ledger(Some(&measurement), activation_bytes, devices);
    let seats = engine.total_max_batch_size() / engine.replicas().max(1);
    claim_held_carried(&mut ledger, &held_carried, seats);
    let pool_bytes = ledger
        .budget(&at_arena, bootstrap.device_memory_utilization)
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
    // and the smallest M before anything is allocated.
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
        let runner =
            capture_runner(stage, None, &cache, &ordinals, &speculation).map_err(refuse)?;
        let floor = memory_probe::capture_floor(&measurement, devices);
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
    let before_bring_up = device_memory(&rt, devices);
    let model_id = artifact.transfer_model_id().map_err(refuse)?;
    let identity = StageIdentity {
        model_id: &model_id,
        digest: &bootstrap.artifact_digest,
        images: artifact.serves_images(),
    };
    let layers = engine.pipeline_stages()[stage_id];
    let decoders = handoff.as_ref().map_or_else(Vec::new, |(handoff, layout)| {
        (bootstrap.dkv_decoder_shares.iter())
            .map(|share| DecoderRead {
                share,
                slices: decoder_slices(
                    &handoff.contract,
                    stage_id,
                    &layout.0,
                    &handoff_pool_leaves(&cache),
                    share,
                ),
            })
            .collect()
    });
    let tier = stage_tier(
        &mut rt,
        &cache,
        &identity,
        decoders,
        bootstrap,
        (layers.layer_start, layers.layer_end),
    )?;
    let share = tier.as_ref().and_then(|tier| tier.share.clone());
    let export = match handoff {
        Some((handoff, layout)) if bootstrap.disagg_export => Some(stage_export(
            &rt,
            &cache,
            &handoff.contract,
            layout,
            artifact.kv_cache.page_size,
            bootstrap,
            share,
        )?),
        _ => None,
    };
    drop(cache);
    let (inbound, outbound) = stage_channels(&rt, bootstrap, num_stages)?;
    memory_probe::check_after_sizing(
        "the stage's KV tier, export fabric and NCCL channels",
        &memory_probe::grown_bytes(&before_bring_up, &device_memory(&rt, devices)),
        engine_core::memory_ledger::margin_bytes(),
    );
    let runner = PipelineStageRunner::new(
        PipelineStageRunnerConfig {
            stage_id,
            num_stages,
            window: bootstrap.window,
            max_rows,
            max_tokens,
            max_context,
        },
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
    use std::sync::Arc;

    use engine_batch::{Device, Field};
    use engine_core::{
        Dtype,
        pipeline_artifact::{
            ARTIFACT_FILE, DeviceSpec, KVCacheLayout, ParallelConfig, PipelineArtifact, Proposer,
            TokenizerIds,
            test_support::{self, mha_cache},
        },
    };
    use engine_kv::{
        LayoutBounds, UnifiedKvCache,
        pool::{Plan, spec::LeafClass},
    };
    use engine_rt::BoundaryTensorShape;
    use serde_json::Value;

    use super::{
        boundary_on_first_device, check_pipeline, cuts, decoder_plan, handoff_bounds,
        pipeline_handoff, pipeline_sampler, read_pipeline, stage_bounds, stage_kv, stage_kv_of,
        staged_pipeline,
    };
    use crate::pipeline::{
        agreement::{PoolShape, StageProposal, agree_stages},
        export::{ArtifactHandoff, class_layout_of, ring_groups},
        serves_leaves,
    };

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

    /// What [`cache`] builds: a full-attention cache, a per-request ring of
    /// eight rows, or a 256-token window.
    #[derive(Clone, Copy)]
    enum CacheKind {
        Full,
        Ring,
        Window,
    }

    /// A `kind` cache of `layers` layers, bfloat16 at 8 heads of 128, whose
    /// one leaf the artifact names `leaf_id`.
    fn cache(name: &str, leaf_id: &str, layers: usize, kind: CacheKind) -> Value {
        let mut cache = mha_cache(name, layers);
        cache["leaves"][0]["leaf_id"] = leaf_id.into();
        match kind {
            CacheKind::Full => {}
            CacheKind::Ring => {
                cache["scratch"] = true.into();
                cache["slots_per_page"] = 8.into();
                cache["leaves"][0]["group"] = "scratch".into();
                cache["leaves"][0]["bytes_per_page"] = (2 * layers * 8 * 8 * 128 * 2).into();
            }
            CacheKind::Window => {
                cache["window_size"] = 256.into();
                cache["attention_mask_window"] = 256.into();
                cache["num_q_heads"] = 32.into();
                cache["leaves"][0]["group"] = "sliding_window".into();
                cache["leaves"][0]["window_size"] = 256.into();
            }
        }
        cache
    }

    /// A layout whose indexer keeps `tail_k` and `tail_pos` rings: `main` and
    /// `index` full caches and the rings, of `layers` layers each, under
    /// `target` with the `DSpark` draft's one-layer window cache after them
    /// when `draft` is set, as a speculating decoder's cache tree and a last
    /// stage that writes the draft's context put them. The export names a
    /// target's leaves as the target's own.
    fn pro_layout(layers: usize, draft: bool) -> KVCacheLayout {
        let path = |name: &str| {
            if draft {
                format!("target.{name}")
            } else {
                name.to_owned()
            }
        };
        let mut caches = vec![
            cache(&path("main"), "main.full", layers, CacheKind::Full),
            cache(&path("index"), "index.full", layers, CacheKind::Full),
            cache(&path("tail_k"), "tail_k.scratch", layers, CacheKind::Ring),
            cache(
                &path("tail_pos"),
                "tail_pos.scratch",
                layers,
                CacheKind::Ring,
            ),
        ];
        if draft {
            caches.push(cache(
                "draft",
                "draft.sliding_window(256)",
                1,
                CacheKind::Window,
            ));
        }
        serde_json::from_value(serde_json::json!({"page_size": 128, "caches": caches}))
            .expect("layout")
    }

    const BOUNDS: LayoutBounds = LayoutBounds {
        n_devices: 1,
        data_parallel_degree: 1,
        max_seq_len: 1024,
        max_batch_size: 4,
        prefix_caching: false,
        image_row_bytes: None,
        draft_query_len: 0,
    };

    /// The hand-off digest a pipeline decoder of `layout`'s caches
    /// advertises: its groups in leaf order, its rings as row leaves.
    fn decoder_digest(layout: &KVCacheLayout) -> Vec<u8> {
        use engine_core::disagg::{DisaggConfig, DisaggRole};

        let (_, attention) =
            engine_kv::artifact::derive_layout(layout, &BOUNDS).expect("the decoder's layout");
        let configs = &attention.groups;
        let (kv_layout, windows) = class_layout_of(configs, 128, 1, &[]);
        let n = kv_layout.groups.len();
        let paged = n - ring_groups(configs);
        let leaf = engine_disagg::LeafLayout {
            transfer: engine_disagg::TransferLayout {
                groups: (kv_layout.groups.iter())
                    .map(|g| engine_disagg::GroupTransferLayout {
                        page_bytes: g.bytes_per_page_per_device,
                        data_bytes: g.bytes_per_page_per_device,
                        tensor_bytes: 0,
                        bases: vec![0],
                    })
                    .collect(),
                arenas: Vec::new(),
            },
            kv_layout,
            windows,
            leaves: (0..n)
                .map(|i| engine_core::LeafId(u16::try_from(i).unwrap()))
                .collect(),
            rows: (0..n).map(|i| i >= paged).collect(),
            scratch: (0..n).map(|i| i >= paged).collect(),
        };
        let facts = crate::TransferFacts {
            model_id: "pipeline/pro".into(),
            dcp: (1, 1),
        };
        let fabric = engine_disagg::LoopbackFabric::new();
        // SAFETY: nothing is read or written.
        let transport: Arc<dyn engine_disagg::KvTransport> =
            Arc::new(unsafe { engine_disagg::LoopbackTransport::new(fabric, 1) });
        let ordinary =
            crate::connector_setup(DisaggRole::Import, DisaggConfig::default(), &facts, &leaf);
        let connector =
            crate::carried_pipeline_connector(configs, 128, (1, 1), ordinary, &leaf, &transport)
                .expect("the decoder's pipeline import");
        engine_kv::KvTransferConnector::capabilities(&*connector).compat_digest
    }

    /// A stage hands off its paged groups, then its rings, each named by its
    /// pool leaf, whatever order its cache tree lists them in.
    #[test]
    fn a_stage_hands_off_its_rings_after_its_paged_groups() {
        let stage = stage_kv_of(&pro_layout(2, true), &BOUNDS).expect("the stage's KV");
        assert_eq!(
            stage.leaf_ids,
            [
                "main.full",
                "index.full",
                "draft.sliding_window(256)",
                "tail_k.scratch",
                "tail_pos.scratch"
            ]
        );
        let rings: Vec<_> = (stage.groups.iter())
            .map(engine_core::KVCacheConfig::ring_rows)
            .collect();
        assert_eq!(rings, [None, None, None, Some(8), Some(8)]);
        assert_eq!(stage.held, [2, 2, 1, 2, 2]);
    }

    /// A pipeline whose last stage writes the `DSpark` draft's context hands
    /// off to a `DSpark` decoder: the draft is a leaf of its own that only
    /// the last stage holds, before the rings, as in the
    /// decoder's leaf order, so both sides' hand-off digests agree. Without
    /// the draft, the pipeline hands off to a decoder without one.
    #[test]
    fn a_pro_pipeline_with_a_draft_hands_off_to_a_dspark_decoder() {
        let earlier = stage_kv_of(&pro_layout(3, false), &BOUNDS).expect("stage 0");
        let last = stage_kv_of(&pro_layout(2, true), &BOUNDS).expect("stage 1");
        let handoff = ArtifactHandoff::new("pipeline/pro".into(), &[earlier.clone(), last], 128)
            .expect("the stages' hand-off");
        let contract = &handoff.contract;
        assert_eq!(contract.held_leaves(0), [0, 1, 3, 4]);
        assert_eq!(contract.held_leaves(1), [0, 1, 2, 3, 4]);
        assert!(contract.layers[0][2].is_empty());
        assert_eq!(contract.layers[1][2], [0]);
        assert_eq!(contract.row_leaves, [false, false, false, true, true]);
        assert_eq!(contract.split(), [vec![3, 3, 0, 3, 3], vec![2, 2, 1, 2, 2]]);
        assert_eq!(handoff.digest, decoder_digest(&pro_layout(5, true)));
        assert_ne!(handoff.digest, decoder_digest(&pro_layout(5, false)));

        let plain = stage_kv_of(&pro_layout(2, false), &BOUNDS).expect("stage 1");
        let handoff = ArtifactHandoff::new("pipeline/pro".into(), &[earlier, plain], 128)
            .expect("the stages' hand-off");
        assert_eq!(handoff.contract.split(), [vec![3; 4], vec![2; 4]]);
        assert_eq!(handoff.digest, decoder_digest(&pro_layout(5, false)));
    }

    /// Only the last stage may hold a leaf the others lack: a leaf of a
    /// middle stage that the last stage does not hold has no place in the
    /// decoder's leaves.
    #[test]
    fn a_leaf_only_a_middle_stage_holds_is_refused() {
        let plain = stage_kv_of(&pro_layout(2, false), &BOUNDS).expect("a plain stage");
        let drafting = stage_kv_of(&pro_layout(2, true), &BOUNDS).expect("a drafting stage");
        let error = ArtifactHandoff::new(
            "pipeline/pro".into(),
            &[plain.clone(), drafting, plain],
            128,
        )
        .err()
        .expect("a middle stage's own leaf");
        assert!(
            error.contains("stage 1 holds the draft.sliding_window(256) leaf"),
            "{error}"
        );
    }

    /// A one-device pipeline artifact of two stages whose indexers keep
    /// `tail_k` and `tail_pos` rings, the last writing the `DSpark` draft's
    /// context when `draft` is set.
    fn pro_pipeline(draft: bool) -> PipelineArtifact {
        let mut artifact = served();
        artifact.stage_kv_caches = vec![pro_layout(3, false), pro_layout(2, draft)];
        artifact.tokenizer = Some(TokenizerIds {
            vocab_size: 64,
            sampleable_vocab_size: 64,
            eos_token_ids: vec![2],
            family: None,
            flavor: None,
            tables: None,
            descriptor: None,
            reasoning_token_ids: None,
        });
        artifact
    }

    /// The KV plan `artifact`'s stages agree on: each stage plans its own
    /// leaves, in cache order, and the agreement takes the longest list.
    fn agreed_plan(artifact: &PipelineArtifact) -> Plan {
        let proposals: Vec<StageProposal> = (artifact.stages())
            .map(|stage| {
                let own = UnifiedKvCache::from_layout(
                    stage.kv_cache(),
                    &stage_bounds(stage),
                    64 << 20,
                    148,
                )
                .expect("the stage's plan");
                StageProposal::from_plan(own.plan()).expect("the stage's proposal")
            })
            .collect();
        let engine = &artifact.engine_config;
        let shape = PoolShape {
            page_size: 128,
            max_seq_len: u32::try_from(engine.max_length).unwrap(),
            max_batch_size: u32::try_from(engine.max_batch_size).unwrap(),
            prefix_caching: true,
        };
        agree_stages(&proposals, &shape)
            .expect("the stages agree")
            .1
    }

    /// The coordinator serves a Pro pipeline's plan with and without the
    /// draft. The rings are pipeline leaves, and the plan lists the last
    /// stage's draft after them in cache order, where the hand-off lists it
    /// before them. Counting only the paged leaves would leave the draft past
    /// the pipeline's leaves, which only a verify ring may be. A plan with a
    /// leaf no stage serves is refused.
    #[test]
    fn a_pro_pipelines_plan_serves_its_rings_and_draft() {
        for draft in [false, true] {
            let artifact = pro_pipeline(draft);
            let staged = staged_pipeline(artifact.clone()).expect("the staged pipeline");
            let leaves = staged.shape.leaves;
            assert_eq!(leaves, 4 + usize::from(draft));
            let plan = agreed_plan(&artifact);
            let names: Vec<&str> = plan.leaves.iter().map(|leaf| leaf.name).collect();
            let mut expected = vec![
                "main.full",
                "index.full",
                "tail_k.scratch",
                "tail_pos.scratch",
            ];
            if draft {
                expected.push("draft.sliding_window(256)");
            }
            assert_eq!(names, expected);
            assert!(serves_leaves(&plan, leaves), "draft {draft}");
            assert!(!serves_leaves(&plan, leaves + 1));
            assert_eq!(serves_leaves(&plan, 2 + usize::from(draft)), !draft);

            let mut embedding = plan.clone();
            embedding.leaves[1].class = LeafClass::Embedding;
            assert!(!serves_leaves(&embedding, leaves));
        }
    }

    /// A draft head that reads each position's successor token, as
    /// GLM-5.3's `NextN` does, has the coordinator replay a resumed prompt
    /// chunk's boundary token on every stage.
    #[test]
    fn a_successor_reading_draft_replays_a_resumed_chunks_boundary() {
        for replays in [false, true] {
            let mut artifact = pro_pipeline(false);
            let spec = (artifact.engine_config.speculative.as_mut()).expect("a speculating export");
            spec.successor_replay = replays;
            let staged = staged_pipeline(artifact).expect("the staged pipeline");
            let speculation = staged.shape.speculation.expect("the last stage speculates");
            assert_eq!(speculation.replays_successors, replays);
        }
    }

    /// A pipeline request that sets no sampling takes the artifact's
    /// defaults unless the supervisor's flags set them, a greedy-acceptance
    /// graph refuses a sampled default as a complete engine's boot does, and
    /// the default repetition penalty, which no stage applies, is dropped.
    #[test]
    fn a_pipeline_samples_with_the_artifacts_defaults() {
        let mut artifact = served();
        artifact.sampling_defaults.temperature = 1.0;
        artifact.sampling_defaults.repetition_penalty = 1.1;
        let spec = (artifact.engine_config.speculative.as_mut()).expect("a speculating export");
        spec.acceptance_mode = engine_core::config::SpecAcceptanceMode::Greedy;
        let refusal = pipeline_sampler(&artifact, None, None, None, 7).unwrap_err();
        assert!(refusal.contains("stochastic acceptance"), "{refusal}");
        let greedy = pipeline_sampler(&artifact, Some(0.0), None, None, 7).unwrap();
        assert_eq!((greedy.temperature, greedy.seed), (0.0, 7));
        assert_eq!(greedy.repetition_penalty, 1.0);
        let spec = (artifact.engine_config.speculative.as_mut()).expect("a speculating export");
        spec.acceptance_mode = engine_core::config::SpecAcceptanceMode::Stochastic;
        let sampled = pipeline_sampler(&artifact, None, None, None, 7).unwrap();
        assert_eq!(sampled.temperature, 1.0);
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

    /// An echo export's head returns every row, and the last stage's sampler
    /// would read the batch's first rows, so the stage path refuses it as the
    /// whole-decoder boot does.
    #[test]
    fn a_pipeline_refuses_an_all_rows_artifact() {
        let mut engine_config = test_support::engine_config();
        engine_config["pipeline_partition"] = serde_json::json!([16, 16]);
        let mha = test_support::mha_cache;
        let dir = test_support::write_artifact(
            &test_support::temp_artifact("stage-all-rows"),
            &[("decoder", b"decoder mef")],
            &serde_json::json!({
                "engine_config": engine_config,
                "kv_cache": {"page_size": 128, "stage_caches": [[mha("", 16)], [mha("t", 16)]]},
                "batch_processor": {"dims": {"d0": 16}, "logit_row_kind": "all"},
            }),
        );
        let file = dir.join(ARTIFACT_FILE);
        let mut sections: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&file).expect("read sections"))
                .expect("parse sections");
        let decoder = sections["model"]["decoder"].take();
        sections["model"]["decoder"] = serde_json::json!([decoder.clone(), decoder]);
        std::fs::write(&file, sections.to_string()).expect("write sections");
        test_support::write_metadata(
            &dir,
            &[ARTIFACT_FILE.to_string(), "decoder/model.mef".to_string()],
        );

        let Err(refusal) = read_pipeline(&dir) else {
            panic!("an all-rows pipeline is refused");
        };
        assert!(
            refusal.contains("every logit row") && refusal.contains("last-row slice"),
            "{refusal}"
        );
        std::fs::remove_dir_all(&dir).expect("remove artifact");
    }

    /// The width of the hidden states a Gemma stage hands the next, and the
    /// vocabulary its last stage's logits span.
    const BOUNDARY_WIDTH: usize = 5376;
    const VOCAB: usize = 262_144;

    fn stage_layout(dtype: &str, shape: Value, device: &str, buffer: bool) -> Value {
        let mut layout = test_support::layout(dtype, 0, buffer);
        layout["shape"] = shape;
        layout["mesh"]["devices"] = serde_json::json!([{"type": device, "id": 0}]);
        layout
    }

    fn leaf() -> Value {
        serde_json::json!({"kind": "leaf"})
    }

    fn per_device() -> Value {
        serde_json::json!({"kind": "tuple", "children": [leaf()]})
    }

    fn group(kind: &str, keys: &[&str], children: &[Value]) -> Value {
        serde_json::json!({"kind": "node", "type": kind, "keys": keys, "children": children})
    }

    fn boundary_layout() -> Value {
        let shape = serde_json::json!(["total_seq_len", BOUNDARY_WIDTH]);
        stage_layout("bfloat16", shape, "gpu", false)
    }

    /// The batch, vision, signal and KV input groups every Gemma stage takes.
    fn common_input_groups() -> Vec<Value> {
        let kv_keys = [
            "kv_blocks",
            "cache_lengths",
            "lookup_table",
            "max_prompt_length",
            "max_cache_length",
            "page_stride",
        ];
        vec![
            group(
                "ragged_batch",
                &["tokens", "return_n_logits", "row_offsets"],
                &[leaf(), leaf(), leaf()],
            ),
            group(
                "vision_merge",
                &["image_embeddings", "image_token_indices"],
                &[per_device(), per_device()],
            ),
            group("tp_signals", &["signal"], &[per_device()]),
            group(
                "paged_kv",
                &kv_keys,
                &[
                    per_device(),
                    per_device(),
                    per_device(),
                    per_device(),
                    per_device(),
                    per_device(),
                ],
            ),
        ]
    }

    /// The layouts of the input leaves, in the order the groups flatten.
    fn common_input_layouts() -> Vec<Value> {
        let dims = |dims: &[&str]| serde_json::json!(dims);
        vec![
            stage_layout("int64", dims(&["total_seq_len"]), "gpu", false),
            stage_layout("int64", dims(&["return_n_logits"]), "cpu", false),
            stage_layout("uint32", dims(&["input_row_offsets_len"]), "gpu", false),
            stage_layout(
                "bfloat16",
                serde_json::json!(["num_image_tokens", BOUNDARY_WIDTH]),
                "gpu",
                false,
            ),
            stage_layout("int32", dims(&["total_image_tokens"]), "gpu", false),
            stage_layout("uint8", serde_json::json!([1024]), "gpu", true),
            stage_layout(
                "bfloat16",
                serde_json::json!(["total_num_pages", 2, 2, 128, 8, 128]),
                "gpu",
                true,
            ),
            stage_layout("uint32", dims(&["batch_size"]), "gpu", false),
            stage_layout(
                "uint32",
                dims(&["batch_size", "max_num_pages"]),
                "gpu",
                false,
            ),
            stage_layout("uint32", serde_json::json!([1]), "cpu", false),
            stage_layout("uint32", serde_json::json!([1]), "cpu", false),
            stage_layout("int64", serde_json::json!([1]), "cpu", false),
        ]
    }

    /// The `decoder` section of one stage of a Gemma graph-API pipeline
    /// export: the common inputs, the previous stage's hidden states last on a
    /// stage that takes them, and either those hidden states under
    /// `stage_boundary` or the last-token `logits` as output.
    fn gemma_stage(takes_boundary: bool, hands_on: bool) -> Value {
        let mut keys = vec!["batch", "vision", "signals", "kv"];
        let mut groups = common_input_groups();
        let mut layouts = common_input_layouts();
        if takes_boundary {
            keys.push("stage_boundary");
            groups.push(group("stage_boundary", &["values"], &[per_device()]));
            layouts.push(boundary_layout());
        }
        let (out_tree, out_layouts) = if hands_on {
            let hidden = group("hidden_states", &["stage_boundary"], &[per_device()]);
            (
                group("decoder_outputs", &["hidden_states"], &[hidden]),
                vec![boundary_layout()],
            )
        } else {
            let logits = group("logits", &["logits"], &[leaf()]);
            let shape = serde_json::json!(["batch_size", VOCAB]);
            (
                group("decoder_outputs", &["logits"], &[logits]),
                vec![stage_layout("float32", shape, "gpu", false)],
            )
        };
        serde_json::json!({
            "mef": {"$file": "decoder/model.mef"},
            "in_layouts": layouts,
            "in_tree": {"kind": "tuple", "children": [
                {"kind": "tuple", "children": [
                    {"kind": "ordered_dict", "keys": keys, "children": groups},
                ]},
                {"kind": "dict", "keys": [], "children": []},
            ]},
            "out_layouts": out_layouts,
            "out_tree": out_tree,
        })
    }

    /// The stage path reads what crosses a Gemma pipeline's cut and where
    /// the last stage's logits come out from the traced trees alone: the
    /// first stage hands its hidden states on as the runtime's first output,
    /// the last takes them back as its boundary input, and the semantic
    /// `logits` field is the runtime's positional `output0`.
    #[test]
    fn a_gemma_pipeline_plans_its_handoff_and_positional_logits() {
        let mut engine_config = test_support::engine_config();
        engine_config["pipeline_partition"] = serde_json::json!([16, 16]);
        let mha = test_support::mha_cache;
        let dir = test_support::write_artifact(
            &test_support::temp_artifact("stage-gemma-handoff"),
            &[("decoder", b"decoder mef")],
            &serde_json::json!({
                "engine_config": engine_config,
                "kv_cache": {"page_size": 128, "stage_caches": [[mha("", 16)], [mha("t", 16)]]},
                "batch_processor": {"dims": {
                    "total_seq_len": 64,
                    "return_n_logits": 1,
                    "input_row_offsets_len": 9,
                    "num_image_tokens": 16,
                    "total_image_tokens": 16,
                    "batch_size": 8,
                    "max_num_pages": 32,
                }},
            }),
        );
        let file = dir.join(ARTIFACT_FILE);
        let mut sections: Value =
            serde_json::from_slice(&std::fs::read(&file).expect("read sections"))
                .expect("parse sections");
        sections["model"]["decoder"] =
            serde_json::json!([gemma_stage(false, true), gemma_stage(true, false)]);
        std::fs::write(&file, sections.to_string()).expect("write sections");
        test_support::write_metadata(
            &dir,
            &[ARTIFACT_FILE.to_string(), "decoder/model.mef".to_string()],
        );
        let artifact = PipelineArtifact::load_pipeline(&dir).expect("load the two-stage artifact");
        std::fs::remove_dir_all(&dir).expect("remove artifact");

        let first = artifact.stage(0).expect("the first stage");
        let first_plan = decoder_plan(first).expect("plan the first stage");
        let first_cuts = cuts(first, &first_plan).expect("the first stage's cuts");
        let last = artifact.stage(1).expect("the last stage");
        let last_plan = decoder_plan(last).expect("plan the last stage");
        let last_cuts = cuts(last, &last_plan).expect("the last stage's cuts");

        let hidden = BoundaryTensorShape {
            width: BOUNDARY_WIDTH,
            dtype: Dtype::Bfloat16,
        };
        assert!(first_cuts.inputs.is_empty());
        assert_eq!(first_cuts.outputs, vec![("output0", hidden)]);
        assert_eq!(first_plan.output(Field::Logits), None);
        assert_eq!(last_cuts.inputs, vec![hidden]);
        assert!(last_cuts.outputs.is_empty());
        assert_eq!(last_plan.output(Field::Logits), Some(0));
        assert_eq!(last_plan.logits_output(), Some("output0"));
        assert!(
            last_plan
                .output_names(Field::StageBoundaryOutputs)
                .is_empty()
        );
        assert_eq!(
            last_plan.input(Field::StageBoundaryInputs),
            Some(last_plan.inputs.len() - 1),
            "the boundary is the last stage's last input"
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

    /// `artifact` exported for stages of `devices` devices each, which split
    /// the stage's heads and its experts.
    fn on_devices(mut artifact: PipelineArtifact, devices: usize) -> PipelineArtifact {
        let engine = &mut artifact.engine_config;
        let first = engine.devices[0];
        engine.devices = (0..devices)
            .map(|id| DeviceSpec {
                id: i64::try_from(id).unwrap(),
                ..first
            })
            .collect();
        engine.parallel = ParallelConfig {
            tp: devices,
            ep: devices,
            ..engine.parallel
        };
        artifact
    }

    /// A stage runs on every device its export lists: one replica whose
    /// experts its own devices hold. Replicas each hold their own rows, and
    /// experts on more devices span stages or nodes.
    #[test]
    fn a_pipeline_serves_stages_of_several_devices() {
        let artifact = on_devices(served(), 4);
        assert_eq!(check_pipeline(&artifact), Ok(()));

        let mut replicas = artifact.clone();
        replicas.engine_config.parallel.dp = 2;
        replicas.engine_config.parallel.tp = 2;
        let refusal = check_pipeline(&replicas).expect_err("each replica holds its own rows");
        assert!(refusal.contains("2 data-parallel replicas"), "{refusal}");

        let mut wide = artifact.clone();
        wide.engine_config.parallel.ep = 8;
        let refusal = check_pipeline(&wide).expect_err("experts beyond the stage");
        assert!(refusal.contains("experts span 8 devices"), "{refusal}");

        // A context-parallel group's page covers a page of every rank, which
        // the coordinator's page tables do not count.
        for (dcp, pcp) in [(2, 1), (2, 2)] {
            let mut ranks = artifact.clone();
            ranks.engine_config.parallel.dcp = dcp;
            ranks.engine_config.parallel.pcp = pcp;
            let refusal = check_pipeline(&ranks).expect_err("context-parallel ranks");
            assert!(refusal.contains("context-parallel ranks"), "{refusal}");
        }
    }

    /// Every tensor that crosses a cut is on the stage's first device, where
    /// the channels to its neighbors are: a boundary input or output that
    /// the decoder places on another device is refused.
    #[test]
    fn a_boundary_tensor_off_the_first_device_is_refused() {
        let plan = crate::artifact::test_fixtures::capture_plan_with(&served(), false);
        let boundary = |field, device| {
            let mut slot = plan.inputs[0].clone();
            slot.field = field;
            slot.device = Device::Gpu(device);
            slot.path = format!("stage_boundary.{device}");
            slot
        };
        let mut placed = plan.clone();
        placed.inputs.push(boundary(Field::StageBoundaryInputs, 0));
        placed
            .outputs
            .push(boundary(Field::StageBoundaryOutputs, 0));
        assert_eq!(boundary_on_first_device(&placed), Ok(()));

        let mut input = placed.clone();
        input.inputs.push(boundary(Field::StageBoundaryInputs, 1));
        let refusal = boundary_on_first_device(&input).expect_err("an input on device 1");
        assert!(refusal.contains("stage_boundary.1"), "{refusal}");

        let mut output = placed;
        output
            .outputs
            .push(boundary(Field::StageBoundaryOutputs, 2));
        let refusal = boundary_on_first_device(&output).expect_err("an output on device 2");
        assert!(refusal.contains("Gpu(2)"), "{refusal}");
    }

    /// A layout of `layers` layers whose one key head every device of a
    /// stage holds whole: a full cache, a window cache as a draft keeps, and
    /// a per-request ring.
    fn whole_layout(layers: usize) -> KVCacheLayout {
        let kinds = [
            ("main", CacheKind::Full),
            ("draft", CacheKind::Window),
            ("tail", CacheKind::Ring),
        ];
        let caches: Vec<Value> = kinds
            .into_iter()
            .map(|(name, kind)| {
                let mut cache = cache(name, &format!("{name}.leaf"), layers, kind);
                let heads = cache["n_kv_heads"].as_u64().expect("the fixture's heads");
                let bytes = cache["leaves"][0]["bytes_per_page"]
                    .as_u64()
                    .expect("the fixture's page");
                cache["n_kv_heads"] = 1.into();
                cache["allow_kv_head_replication"] = true.into();
                cache["leaves"][0]["bytes_per_page"] = (bytes / heads).into();
                cache
            })
            .collect();
        serde_json::from_value(serde_json::json!({"page_size": 128, "caches": caches}))
            .expect("layout")
    }

    /// A stage of several devices hands its KV off as one device's: each
    /// device holds every leaf whole, so the stage's own layout pages a
    /// device as the hand-off's does, and the hand-off's digest is the one a
    /// decoder of one-device replicas advertises.
    #[test]
    fn a_stage_of_several_devices_hands_off_one_devices_layout() {
        let mut artifact = on_devices(served(), 4);
        artifact.stage_kv_caches = vec![whole_layout(3), whole_layout(2)];
        let pages = |bounds: &LayoutBounds| -> Vec<Vec<usize>> {
            (artifact.stages())
                .map(|stage| {
                    let (_, attention) =
                        engine_kv::artifact::derive_layout(stage.kv_cache(), bounds)
                            .expect("the stage's layout");
                    let (layout, _) = class_layout_of(&attention.groups, 128, 1, &[]);
                    (layout.groups.iter())
                        .map(|group| group.bytes_per_page_per_device)
                        .collect()
                })
                .collect()
        };
        let stage = artifact.stages().next().expect("a stage");
        let (own, handed) = (stage_bounds(stage), handoff_bounds(stage));
        assert_eq!((own.n_devices, handed.n_devices), (4, 1));
        assert_eq!(pages(&own), pages(&handed));

        let stages: Vec<_> = (artifact.stages())
            .map(|stage| stage_kv(stage).expect("the stage's KV"))
            .collect();
        let handoff = ArtifactHandoff::new("pipeline/pro".into(), &stages, 128)
            .expect("the stages' hand-off");
        assert_eq!(handoff.digest, decoder_digest(&whole_layout(5)));
    }

    /// A cache that splits its heads over a stage's devices is no one
    /// device's to hand off: the stage's own devices lay it out, and its
    /// hand-off is refused.
    #[test]
    fn a_stage_that_splits_its_heads_does_not_hand_off() {
        let mut artifact = on_devices(served(), 4);
        // Eight heads over four devices: a device's page holds two.
        let mut split = cache("main", "main.full", 2, CacheKind::Full);
        let bytes = split["leaves"][0]["bytes_per_page"]
            .as_u64()
            .expect("the fixture's page");
        split["leaves"][0]["bytes_per_page"] = (bytes / 4).into();
        let layout: KVCacheLayout =
            serde_json::from_value(serde_json::json!({"page_size": 128, "caches": [split]}))
                .expect("layout");
        artifact.stage_kv_caches = vec![layout.clone(), layout];
        let stage = artifact.stages().next().expect("a stage");
        engine_kv::artifact::derive_layout(stage.kv_cache(), &stage_bounds(stage))
            .expect("the stage lays its own devices out");
        let refusal = pipeline_handoff(&artifact)
            .err()
            .expect("no device holds the leaf whole");
        assert!(
            refusal.contains("each of a stage's 4 devices must hold whole"),
            "{refusal}"
        );
    }

    #[test]
    fn a_pipeline_refuses_a_collective_group() {
        let mut artifact = pro_pipeline(false);
        let graph = (artifact.graphs.values().next().cloned()).expect("the fixture's graph");
        artifact
            .stage_graphs
            .insert("collective_init".into(), vec![None, Some(graph.clone())]);
        let refusal = check_pipeline(&artifact).expect_err("the second stage needs a group");
        assert!(refusal.contains("collective_init"), "{refusal}");

        artifact.stage_graphs.remove("collective_init");
        artifact.graphs.insert("collective_init".into(), graph);
        let refusal = check_pipeline(&artifact).expect_err("no stage sets up the group");
        assert!(refusal.contains("collective_init"), "{refusal}");
    }
}
