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
//! Runs an artifact's graphs for each batch the scheduler builds: encodes the
//! batch's images, stages the batch into the decoder's inputs, runs the
//! decoder (replaying its captured graph on a decode step when it has one),
//! and samples each row's next token from its logits, or reads the tokens a
//! fused speculative-decoding graph committed and drafted. Under overlap a
//! step launches on the one overlap chain without waiting on the step before
//! it, fed from that step's outputs on the device.

use std::sync::Arc;

use engine_core::{
    ExecutionResult, ExecutorFacts, LaunchedBatch, OverlapError, ReadyBatch, RequestId,
    RetireResult, RuntimeBridge, SampledToken, SamplerCapabilities, StepTimingFeed,
    TensorMapHandle, phase, phase::Phase, pipeline_artifact::PrefillContextParallel,
    ready_batch::SpecStepPlan, scope, traits::CapturedVerifyCost,
};
use engine_rt::{
    batch_trace::BatchTrace,
    capture_target::{CaptureTarget, DecodeReplay},
    ep_init::EpHandshake,
    kv_leaves::UnifiedKv,
    spec_feed::{FeedLayout, FeedModel, derive_prev_to_curr_map, replica_bounds},
    step_chain::{
        ChainStep, ContextOutputs, Outputs, Retired, Step, StepChain, fill_images, scored_result,
        tokens_result,
    },
    unified_warmup,
};
use smallvec::{SmallVec, smallvec};
use tracing::warn;

use crate::artifact::{
    capture::{CaptureRunner, Prepared, ShapeTarget},
    forward::{self, SpecForward},
    model::{Model, Tokens},
    planned_input_set::{PlannedForward, PlannedInputSet},
    verify_cost_sweep::{VerifyCostSweep, replay_measure},
    vision::Vision,
};

/// A [`DecodeReplay`] that brackets the replay alone with the live cost feed's
/// events, so the sample excludes the staging, the feed and the readback
/// copies around it, as the boot sweep's window does.
struct TimedReplay<'a> {
    capture: &'a mut CaptureRunner,
    /// The feed with the verify width and rows to price.
    timing: (&'a mut StepTimingFeed, usize, usize),
}

impl DecodeReplay for TimedReplay<'_> {
    fn replay(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        target: &mut dyn CaptureTarget,
        batch: &ReadyBatch,
    ) -> Option<u64> {
        self.timing.0.open(rt);
        let id = self.capture.replay(rt, target, batch);
        if id.is_none() {
            // The miss's bracket timed no device work; the eager fallback
            // that follows runs outside it.
            self.timing.0.drop_open();
            return None;
        }
        self.timing.0.close(rt, self.timing.1, self.timing.2, true);
        id
    }

    fn output_map_mut(&mut self, id: u64) -> Option<&mut TensorMapHandle> {
        self.capture.output_map_mut(id)
    }
}

/// Runs [`Model`], one forward per batch: a captured graph's replay on a
/// decode step it captured, eagerly otherwise.
///
/// Its state, whose device pieces are cleared on shutdown (`capture` and
/// `parts` become `None`, `overlap` `None`) so their handles go
/// while the runtime that owns their memory is still alive; `kv` lives as
/// long as the executor:
/// - `kv`: the topology and the KV caches ([`UnifiedKv`] holds the derived
///   replica and device layout every other piece reads);
/// - `capture`: the captured decode graphs;
/// - `overlap`: the chain a step launches on behind the step in flight;
/// - `parts`: the inputs, model, sampler and encoder a step runs ([`Parts`]).
pub struct ModelExecutor {
    /// `None` when decode runs eagerly. Declared first so the captured graphs
    /// go before the inputs and the model they read.
    capture: Option<CaptureRunner>,
    /// `None` when every step runs synchronously, as after shutdown.
    overlap: Option<Box<Chained>>,
    /// `None` only after shutdown.
    parts: Option<Parts>,
    kv: UnifiedKv,
    /// Whether a fused spec forward replays each cached prompt row's
    /// boundary token, as the boot resolved from the artifact.
    successor_replay: bool,
    /// When a prefill step takes the graphs' prefill context parallel path,
    /// as the artifact records it.
    prefill_context_parallel: Option<PrefillContextParallel>,
    /// The most rows a warmup prefill holds, when the graphs take fewer than
    /// a replica's batch bound; `None` for any rows within that bound.
    prefill_rows: Option<usize>,
    /// The steps on a chain that replay padded: each launched its padded
    /// batch, and retires as the batch the scheduler built.
    padded: Vec<PaddedLaunch>,
    /// The boot capture sweep's timed graphs, one entry per (width, rows)
    /// it captured: the handoff's table the driver's seam hands the
    /// scheduler's width choice. Empty until the sweep ran, as a boot
    /// without the ladder keys leaves it.
    captured_verify_costs: Vec<CapturedVerifyCost>,
    /// The live cost feed: brackets a captured verify step's device work
    /// and resolves the elapsed by polling, at the next step's launch on
    /// the sync route and at the step's own retire on the overlap route.
    step_timing: engine_core::StepTimingFeed,
}

/// What a step runs, which shutdown drops at once; its fields drop in
/// declaration order.
struct Parts {
    /// The planned input set every forward stages into. Declared before the
    /// model so its map drops before the model it feeds.
    inputs: PlannedInputSet,
    /// The expert-parallel buffers `inputs` reads, which outlive it.
    #[allow(dead_code)] // held for its drop
    ep: Option<EpHandshake>,
    /// The decoder.
    model: Model,
    /// How the decoder's tokens come out of it.
    sampler: Tokens,
    /// `None` on an engine that serves text only.
    vision: Option<Vision>,
}

impl Parts {
    /// The parts of an executor that has not shut down.
    ///
    /// # Panics
    /// After shutdown: the engine runs no step past it.
    fn live(parts: &mut Option<Self>) -> &mut Self {
        parts.as_mut().expect("ModelExecutor used after shutdown")
    }
}

/// A step a chain launched padded to its captured shape: the batch the
/// scheduler built, and the launched row each of its rows landed at.
struct PaddedLaunch {
    batch: Box<ReadyBatch>,
    real: Vec<usize>,
}

/// The overlap chain a step launches on behind the step in flight, and what
/// feeds it.
struct Chained {
    chain: StepChain,
    /// The feed that writes a step's rows continuing from the step in
    /// flight.
    feed: FeedModel,
    /// A speculative graph's; `None` for a sampled decoder's chain.
    spec: Option<SpecSteps>,
}

/// What a speculative graph's steps on the chain read beside it.
struct SpecSteps {
    /// The names of the outputs a step reads.
    outputs: ContextOutputs,
    /// Whether the engine schedules mixed verify steps, which the feed lands
    /// at each row's token offset.
    mixed_batches: bool,
    /// The drafts the last step on the chain proposed: the ones the verify
    /// step it fed verified, which the host never saw.
    drafted: Option<Drafted>,
}

/// A retired step's rows and the drafts it proposed for each, `None` when
/// its retire failed and the rows fed from it have no drafts to verify.
struct Drafted {
    seq: u64,
    rows: Vec<RequestId>,
    drafts: Option<SmallVec<[SmallVec<[i64; 4]>; 32]>>,
}

impl ModelExecutor {
    pub(crate) fn new(
        (model, sampler): (Model, Tokens),
        vision: Option<Vision>,
        inputs: PlannedInputSet,
        ep: Option<EpHandshake>,
        kv: UnifiedKv,
        successor_replay: bool,
    ) -> Self {
        Self {
            capture: None,
            overlap: None,
            parts: Some(Parts {
                inputs,
                ep,
                model,
                sampler,
                vision,
            }),
            kv,
            successor_replay,
            prefill_context_parallel: None,
            prefill_rows: None,
            padded: Vec::new(),
            captured_verify_costs: Vec::new(),
            step_timing: engine_core::StepTimingFeed::new(),
        }
    }

    /// Warms the step that fills prefill context parallelism's scratch too
    /// ([`Self::warmup_prefill`]), under the artifact's `pcp` record.
    pub(crate) fn with_prefill_context_parallel(
        mut self,
        pcp: Option<PrefillContextParallel>,
    ) -> Self {
        self.prefill_context_parallel = pcp;
        self
    }

    /// Bounds the rows of each warmup prefill ([`Self::warmup_prefill`]) by
    /// `rows`, for graphs that refuse a wider prefill step.
    pub(crate) fn with_prefill_rows(mut self, rows: Option<usize>) -> Self {
        self.prefill_rows = rows;
        self
    }

    /// Replaces the model's sampler arm with the block-diffusion denoiser,
    /// once the KV pool is sized: the denoiser's planned input map wires
    /// views into the cache's buffers, which the sizing moves, so it loads
    /// after `size` the way capture loads after it.
    pub(crate) fn serve_block_diffusion(
        &mut self,
        denoiser: Box<crate::artifact::block_diffusion::BlockDiffusion>,
    ) {
        Parts::live(&mut self.parts).sampler = Tokens::BlockDiffusion(denoiser);
    }

    /// Holds image rows in the sized cache's embedding leaf, when it declares
    /// one ([`Vision::hold_in_arena`]).
    pub(crate) fn hold_images_in_arena(
        &mut self,
        rt: &mut dyn RuntimeBridge,
    ) -> Option<engine_core::kv_manager::KvImageLayout> {
        (self.parts.as_mut()?.vision.as_mut())?.hold_in_arena(rt, &self.kv)
    }

    /// Stages, for every step from here on, the value the export pins each
    /// host input of `capture`'s `pinned` mode at (`capture.host_inputs`):
    /// a bound every row keeps, which a captured graph may bake.
    ///
    /// # Errors
    /// A pinned value the input's dtype cannot hold.
    pub(crate) fn pin_host_inputs(
        &mut self,
        plan: &crate::artifact::decoder_plan::DecoderPlan,
        capture: &engine_core::pipeline_artifact::CaptureConfig,
    ) -> Result<(), String> {
        match self.parts.as_mut() {
            Some(parts) => parts.inputs.pin_host_inputs(plan, capture),
            None => Ok(()),
        }
    }

    /// Captures decode with `capture` on the sized pool, through
    /// [`forward::capture_decode`]: the memory ledger measured the widest
    /// prefill and decode on the stand-in first
    /// ([`Self::warmup_prefill`], [`Self::warmup_decode`]) and claimed room for them
    /// and for capture's pool. Returns the floor each device held.
    ///
    /// `check_room: false` skips the room check, for a boot that measures
    /// capture's allocations around this call and checks the room itself
    /// later (`vmm_grow`, once its pool is backed): the check allocates the
    /// floor, which would otherwise count as capture's.
    ///
    /// # Errors
    /// As [`forward::capture_decode`].
    pub(crate) fn capture_decode(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        mut capture: CaptureRunner,
        floor: &[usize],
        unmeasured: bool,
        check_room: bool,
    ) -> Result<Vec<usize>, String> {
        let Parts {
            inputs,
            model,
            sampler,
            ..
        } = Parts::live(&mut self.parts);
        let spec = match sampler {
            Tokens::Speculative(spec) => Some(spec.as_mut()),
            Tokens::Sampled(_) | Tokens::BlockDiffusion(_) | Tokens::LabelScores(_) => None,
        };
        let floor = forward::with_capture_target(inputs, &model.decoder, spec, |target| {
            forward::capture_decode(
                rt,
                &mut capture,
                target,
                &self.kv,
                floor,
                unmeasured,
                check_room,
            )
        })?;
        self.capture = Some(capture);
        Ok(floor)
    }

    /// Times each captured verify graph through the capture's own replay, so a missing key
    /// records `None`, never the eager forward's cost; [`Self::captured_verify_costs`] holds it.
    pub(crate) fn sweep_verify_costs(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        sweep: &VerifyCostSweep,
    ) -> Vec<CapturedVerifyCost> {
        let Some(capture) = self.capture.as_mut() else {
            return Vec::new();
        };
        let Some(Parts {
            inputs,
            model,
            sampler,
            ..
        }) = self.parts.as_mut()
        else {
            return Vec::new();
        };
        let probes = capture.captured_cost_probes();
        let forward = PlannedForward {
            inputs,
            decoder: &model.decoder,
        };
        // A speculative graph's replay stages each probe's draft
        // distributions too, as its steps do.
        let mut target: Box<dyn ShapeTarget> = match sampler {
            Tokens::Speculative(spec) => Box::new(SpecForward {
                forward,
                spec,
                replayed: None,
            }),
            Tokens::Sampled(_) | Tokens::BlockDiffusion(_) | Tokens::LabelScores(_) => {
                Box::new(forward)
            }
        };
        let costs = crate::artifact::verify_cost_sweep::run(
            &probes,
            sweep,
            &mut replay_measure(capture, &self.kv, rt, target.as_mut(), sweep.timing_reserve),
        );
        self.captured_verify_costs.clone_from(&costs);
        // Without a ladder, or a timed cost to compare against, no controller
        // reads a live cost, so no step pays the events.
        if sweep.adaptive && engine_core::has_timed_cost(&costs) {
            self.step_timing.arm(rt, sweep.floor);
        }
        costs
    }

    /// Launches a sampled or label-scoring decoder's steps on the overlap
    /// chain behind the step in flight, each fed from that step's sampled
    /// tokens by `feed`, reading their tokens, or scores, back into
    /// page-locked pads pre-sized for `max_rows` rows.
    pub(crate) fn overlap(&mut self, rt: &mut dyn RuntimeBridge, feed: FeedModel, max_rows: usize) {
        let mut chain = StepChain::new();
        if matches!(
            self.parts.as_ref().map(|p| &p.sampler),
            Some(Tokens::LabelScores(_))
        ) {
            chain.warmup_score_pads(rt, max_rows);
        } else {
            chain.warmup_token_pads(rt, max_rows);
        }
        self.overlap = Some(Box::new(Chained {
            chain,
            feed,
            spec: None,
        }));
    }

    /// Launches the speculative graph's steps on the overlap chain behind the
    /// step in flight, each fed from that step through `feed`, and the mixed
    /// verify steps too when `mixed` (the engine schedules them). Outputs
    /// are read back into page-locked pads, pre-sized for `max_rows` rows,
    /// the confidence pads only for a feed that carries draft scores. Every
    /// step's length bounds reach `k + 1` tokens past the host's lengths, the
    /// most the step in flight commits that the host has not counted.
    ///
    /// An eager step launches behind the step in flight without a sync: the
    /// boot leaves each device's eager room free when serving starts
    /// (`boot::check_eager_room`), and that room is the whole guarantee.
    ///
    /// # Panics
    /// A model that is not a speculative graph, which the boot refuses first.
    pub(crate) fn overlap_speculative(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        feed: FeedModel,
        max_rows: usize,
        mixed: bool,
    ) {
        let Some(Tokens::Speculative(spec)) = self.parts.as_ref().map(|p| &p.sampler) else {
            panic!("only a speculative graph has context and verify steps");
        };
        // A per-row feed's launches read the confidence outputs back.
        let scores = matches!(
            feed.layout(),
            FeedLayout::Packed {
                draft_scores: true,
                ..
            }
        );
        let mut chain = StepChain::new();
        chain.warmup_pads(rt, max_rows, spec.width(), scores);
        let mut outputs = spec.context_outputs();
        if scores {
            outputs.draft_scores = spec.next_draft_scores().map(str::to_owned);
            outputs.verify_lengths = spec.verify_lengths().map(str::to_owned);
        }
        let margin = u32::try_from(spec.width() + 1).expect("draft width fits u32");
        self.overlap = Some(Box::new(Chained {
            chain,
            feed,
            spec: Some(SpecSteps {
                outputs,
                mixed_batches: mixed,
                drafted: None,
            }),
        }));
        self.kv.cache().set_fed_margin(margin);
    }

    /// How many staged inputs the decoder offers the overlap feed to write at
    /// the sidecar's per-row flag, `None` when it lacks a token, draft or
    /// cache-length input the feed writes.
    pub(crate) fn feed_destination_count(&self, per_row_verify: bool) -> Option<usize> {
        self.parts
            .as_ref()?
            .inputs
            .feed_destination_count(per_row_verify)
    }

    /// How many steps launched on the chain.
    #[cfg(test)]
    fn overlap_launch_count(&self) -> u64 {
        (self.overlap.as_deref()).map_or(0, |chained| chained.chain.launches())
    }

    /// The speculative steps' state on the chain, `None` on a sampled
    /// decoder's chain or without one.
    #[cfg(test)]
    fn spec_steps(&self) -> Option<&SpecSteps> {
        self.overlap.as_deref()?.spec.as_ref()
    }

    /// Checks that the chain takes `batch`, the step behind the step in
    /// flight: every step the scheduler plans. A row of `batch` that the step
    /// in flight ran is fed from its outputs; a prompt's next chunk behind
    /// its chunk in flight reads only the KV that chunk writes, so it is fed
    /// nothing.
    ///
    /// # Errors
    /// A step the scheduler never plans, which nothing runs synchronously
    /// instead: any step on an executor without a chain, or a verify step the
    /// feed cannot write ([`Self::unfeedable_verify_step`]).
    fn chain_takes(&self, batch: &ReadyBatch) -> Result<(), OverlapError> {
        let refuse = |why: &str| {
            Err(OverlapError(format!(
                "the overlap chain cannot launch {why} (plan {:?}, rows {}, mixed {}); the \
                 scheduler plans none",
                batch.spec_plan,
                batch.batch_size(),
                batch.is_mixed(),
            )))
        };
        let Some(chained) = self.overlap.as_deref() else {
            return refuse("a step on an executor that booted without overlap");
        };
        let Some(spec) = &chained.spec else {
            return Ok(());
        };
        debug_assert!(
            !matches!(batch.spec_plan, SpecStepPlan::Plain),
            "the scheduler plans every step of a speculative engine"
        );
        if matches!(batch.spec_plan, SpecStepPlan::Verify { .. })
            && let Some(why) = Self::unfeedable_verify_step(spec, &chained.feed, batch)
        {
            return refuse(&why);
        }
        Ok(())
    }

    /// Launches `batch` on the chain behind `prev`, the step in flight, which
    /// [`Self::chain_takes`]: at its captured shape, padded to it when its
    /// rows fall short, which its retire drops. A context step never replays
    /// a captured graph, so it stages its own summed lengths, whatever shape
    /// the verify step before it replayed at. Its rows that `prev` ran on the
    /// chain are fed from `prev`'s outputs.
    ///
    /// # Errors
    /// A step with images on an engine with no encoder, which the request
    /// path never admits, a graph without the outputs the chain reads, or
    /// inputs the feed cannot write.
    #[allow(clippy::too_many_lines)] // Pad, fill, then launch either decoder's kind.
    fn launch_on_the_chain(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        mut batch: ReadyBatch,
        prev: Option<&LaunchedBatch>,
    ) -> Result<LaunchedBatch, OverlapError> {
        let prev_step = prev.and_then(ChainStep::of);
        let context = matches!(batch.spec_plan, SpecStepPlan::Context);
        // The floor gate reads the scheduler's unpadded rows; an unarmed feed
        // reads none, so a flag-off step scans nothing.
        let real_rows =
            (self.step_timing.is_armed() && !context).then(|| batch.widest_replica_row_count());
        let padded = if context {
            if let Some(parts) = self.parts.as_mut() {
                parts.inputs.stage_at_shape(None);
            }
            None
        } else {
            self.pad_for_replay(&mut batch)
        };
        let chained = (self.overlap.as_deref_mut()).expect("the chain takes the step");
        let Parts {
            inputs,
            model: Model { decoder, .. },
            sampler,
            vision,
            ..
        } = Parts::live(&mut self.parts);
        let mut images = vision.as_mut().map(Vision::images);
        fill_images(images.as_mut(), rt, &mut batch)?;
        self.kv.apply_step_ops(rt, &batch.kv_steps);
        let forward = PlannedForward { inputs, decoder };
        let feed = Some(&chained.feed);
        let step = match (sampler, chained.spec.as_ref()) {
            (Tokens::Sampled(sampler), None) => {
                let mut forward = forward;
                let capture =
                    (self.capture.as_mut()).map(|capture| capture as &mut dyn DecodeReplay);
                (chained.chain).launch(
                    rt,
                    &batch,
                    prev_step,
                    Step {
                        forward: &mut forward,
                        feed,
                        capture,
                        outputs: Outputs::Sampled(sampler.as_mut()),
                        forward_batch: None,
                    },
                )?
            }
            (Tokens::LabelScores(scorer), None) => {
                let mut forward = forward;
                let capture =
                    (self.capture.as_mut()).map(|capture| capture as &mut dyn DecodeReplay);
                (chained.chain).launch(
                    rt,
                    &batch,
                    prev_step,
                    Step {
                        forward: &mut forward,
                        feed,
                        capture,
                        outputs: Outputs::Scored(scorer.as_mut()),
                        forward_batch: None,
                    },
                )?
            }
            (Tokens::Speculative(spec), Some(steps)) => {
                let in_flight = verify_rows_in_flight(&batch, prev.filter(|_| prev_step.is_some()));
                // Built once the images are filled: the replay remaps their
                // rows. The forward a successor-reading drafter runs, as
                // `execute` stages it: each cached prompt row starts at its
                // boundary token.
                let replayed = (self.successor_replay && resumes_a_cached_prompt(&batch))
                    .then(|| forward::forward_batch(true, &batch).into_owned());
                forward.inputs.set_rows_in_flight(in_flight);
                let mut forward = SpecForward {
                    forward,
                    spec,
                    replayed: replayed.as_ref(),
                };
                // Mixed and width-0 steps open no bracket; of the rest, only
                // the stride's sampled step is timed.
                let bracket =
                    real_rows.is_some() && batch.spec_plan.verify_width() > 0 && !batch.is_mixed();
                let sampled =
                    real_rows.is_some_and(|rows| bracket && self.step_timing.take_sample(rows));
                // The wrapper costs a field read per launch, so only a sampled
                // step builds it; the rest pass the capture directly.
                let replay: Option<&mut dyn DecodeReplay> =
                    match (self.capture.as_mut().filter(|_| !context), sampled) {
                        (Some(capture), true) => {
                            let timing = (
                                &mut self.step_timing,
                                batch.spec_plan.verify_width(),
                                batch.widest_replica_row_count(),
                            );
                            Some(&mut TimedReplay { capture, timing })
                        }
                        (capture, false) => capture.map(|capture| capture as &mut dyn DecodeReplay),
                        (None, true) => None,
                    };
                let launched = (chained.chain).launch(
                    rt,
                    &batch,
                    prev_step,
                    Step {
                        forward: &mut forward,
                        feed,
                        capture: replay,
                        outputs: Outputs::Fused(&steps.outputs),
                        forward_batch: replayed.as_ref(),
                    },
                );
                forward.forward.inputs.set_rows_in_flight(Vec::new());
                match launched {
                    Ok(launched) => launched,
                    Err(e) => {
                        // Uncounts the step's launch; the replay brackets
                        // itself, so no start event stays open.
                        if bracket {
                            self.step_timing.abandon(sampled);
                        }
                        return Err(e);
                    }
                }
            }
            _ => unreachable!("a chain of the decoder's own kind"),
        };
        self.padded.extend(padded);
        Ok(step.into_launched(batch))
    }

    /// `batch` aligned to the captured shape it replays at, for a chain to
    /// launch: the shape's records staged beside it, the scheduler's steps left
    /// as they are, and its replicas padded to the shape's rows with inert rows
    /// on the null page. A padded step becomes the padded batch and returns the
    /// record its retire unpads by. A step no graph serves (a prompt row, a
    /// reach past every probe) launches as scheduled and runs eagerly.
    fn pad_for_replay(&mut self, batch: &mut ReadyBatch) -> Option<PaddedLaunch> {
        let inputs = &mut self.parts.as_mut()?.inputs;
        match forward::align(self.capture.as_ref(), inputs, &self.kv, batch) {
            Some(Prepared::Padded {
                batch: mut launched,
                real,
            }) => {
                std::mem::swap(batch, &mut launched);
                Some(PaddedLaunch {
                    batch: launched,
                    real,
                })
            }
            Some(Prepared::InPlace) | None => None,
        }
    }

    /// The record of `launched`, a step a chain launched padded, which its
    /// retire unpads by; `None` for a step launched as scheduled.
    fn take_padded(&mut self, launched: &LaunchedBatch) -> Option<PaddedLaunch> {
        let at = (self.padded.iter())
            .position(|padded| padded.batch.batch_id == launched.batch.batch_id)?;
        Some(self.padded.swap_remove(at))
    }

    /// Whether the chain takes `batch` as a verify step: any verify step once
    /// the feed loaded, which [`Self::unfeedable_verify_step`] checks the
    /// scheduler planned as the chain feeds it. A mixed step under successor
    /// replay that resumes a cached prompt stages the replay, as `execute`
    /// does, and its feed lands each bonus token at the replay's offsets.
    ///
    /// Grammar rows ride too. The graph reads its bitmask from one page-locked
    /// buffer, which the step in flight may still read, so every write to it,
    /// gated masks, masks known at launch, or the reset after a grammar step,
    /// is a host task the stream runs behind that step, and the launch never
    /// waits for it.
    #[cfg(test)]
    fn takes_verify_step(&self, batch: &ReadyBatch) -> bool {
        self.spec_steps().is_some() && matches!(batch.spec_plan, SpecStepPlan::Verify { .. })
    }

    /// Why the chain cannot launch `batch`, a verify step it takes, `None`
    /// when it can. The scheduler plans
    /// none of these, so each is a broken invariant the launch fails on
    /// rather than a step that silently runs synchronously: a mixed step on
    /// an engine that schedules none (`SpecSteps::mixed_batches`), a step
    /// the feed has no replica bounds for, a widened row, or a pure prompt
    /// step.
    fn unfeedable_verify_step(
        spec: &SpecSteps,
        feed: &FeedModel,
        batch: &ReadyBatch,
    ) -> Option<String> {
        if batch.is_mixed() && !spec.mixed_batches {
            return Some("a mixed verify step on an engine that schedules none".into());
        }
        if let FeedLayout::Packed { replicas, .. } = feed.layout()
            && replica_bounds(&batch.data_parallel_splits, replicas, batch.batch_size()).is_none()
        {
            return Some(format!(
                "a verify step without bounds for the feed's {replicas} replicas (splits {:?})",
                batch.data_parallel_splits
            ));
        }
        if !(batch.is_width_one_decode() || batch.is_mixed()) {
            return Some("a verify step that is neither a width-one decode nor mixed".into());
        }
        None
    }

    /// One eager mixed verify step on the stand-in cache, for the memory
    /// ledger, shaped by [`unified_warmup::mixed_warmup_shape`]: the widest
    /// decode's rows at the longest context verifying every draft, beside the
    /// widest prompt chunk the step's budget leaves them. No other warmup runs
    /// this forward, whose transients can pass both the prefill's and the
    /// decode's. `false` (nothing ran) without a speculative sampler or on a
    /// sized pool.
    pub(crate) fn warmup_mixed(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        prefill_cap: Option<usize>,
        prompt_cache_len: usize,
    ) -> bool {
        scope!(Phase::CaptureWarmup);
        let Some(Parts {
            inputs,
            model,
            sampler: Tokens::Speculative(spec),
            ..
        }) = self.parts.as_mut()
        else {
            return false;
        };
        let k = spec.width();
        let cache = self.kv.cache();
        let max_seq_len = cache.derived().spec.max_seq_len as usize;
        let (prompt, decode) = unified_warmup::mixed_warmup_shape(
            prefill_cap,
            cache.replicas(),
            cache.derived().spec.max_batch_size as usize,
            max_seq_len,
            prompt_cache_len,
        );
        let cache_len = max_seq_len.saturating_sub(1 + k).max(1);
        unified_warmup::stand_in_mixed(rt, &self.kv, prompt, &decode, cache_len, k, |rt, batch| {
            inputs.update(rt, batch);
            drop(rt.execute_model_with(batch.batch_id, &model.decoder, inputs.map()));
            true
        })
    }

    /// The widest prefill filled with images, for the memory ledger: as many
    /// copies of the largest image as the step's embedding rows take, at the
    /// tail of the longest sequence, encoded by the vision graph and then
    /// run through the decoder.
    /// Each copy carries its own key, so the encoder runs every one, as it
    /// does for a request of distinct images. Returns whether it ran.
    pub(crate) fn warmup_vision(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        prefill_cap: Option<usize>,
    ) -> bool {
        scope!(Phase::CaptureWarmup);
        let Some(Parts {
            inputs,
            model,
            vision: Some(vision),
            ..
        }) = self.parts.as_mut()
        else {
            return false;
        };
        if !self.kv.is_stand_in() {
            // Only a stand-in holds the widest chunk at the longest context.
            return false;
        }
        let cache = self.kv.cache();
        let replicas = cache.replicas().max(1);
        let max_seq_len = cache.derived().spec.max_seq_len as usize;
        let width = unified_warmup::prefill_warmup_requested(
            prefill_cap.map(|cap| cap / replicas),
            max_seq_len,
        );
        let Some((shape, images)) = vision.warmup_prefill(&self.kv, width) else {
            return false;
        };
        let ran = unified_warmup::prefill(rt, &self.kv, shape, replicas, &images, |rt, batch| {
            vision.encode(rt, batch);
            inputs.update(rt, batch);
            drop(rt.execute_model_with(batch.batch_id, &model.decoder, inputs.map()));
            true
        });
        vision.clear_cache();
        ran
    }
}

/// `result`, which a chain retired for a step it launched `padded`, as the
/// result of the batch the scheduler built: each real row's tokens and
/// drafts, the pad rows' dropped. A step launched as scheduled keeps its
/// result.
fn unpad(result: ExecutionResult, padded: Option<PaddedLaunch>) -> ExecutionResult {
    let Some(PaddedLaunch { batch, real }) = padded else {
        return result;
    };
    let ExecutionResult {
        mut sampled_tokens,
        spec_next_draft_tokens,
        request_errors,
        ..
    } = result;
    let sampled_tokens = (real.iter())
        .map(|&at| {
            (sampled_tokens.get_mut(at))
                .map_or_else(|| smallvec![SampledToken::unusable()], std::mem::take)
        })
        .collect();
    let spec_next_draft_tokens = spec_next_draft_tokens.map(|mut drafts| {
        (real.iter())
            .map(|&at| drafts.get_mut(at).map(std::mem::take).unwrap_or_default())
            .collect()
    });
    ExecutionResult {
        batch: *batch,
        sampled_tokens,
        spec_next_draft_tokens,
        spec_next_draft_scores: None,
        spec_verify_lengths: None,
        step_timing: None,
        request_errors,
    }
}

/// The rows of `batch` that the step in flight `prev` ran, each with its row
/// in `prev`: the device recorded their history at that row. A row the step
/// in flight prefilled is left out: its history is the prompt, which the host
/// knows, so it reads the host lookback.
fn verify_rows_in_flight(
    batch: &ReadyBatch,
    prev: Option<&LaunchedBatch>,
) -> Vec<(RequestId, usize)> {
    let Some(prev) = prev else {
        return Vec::new();
    };
    batch
        .sequences
        .iter()
        .filter(|seq| !seq.is_padding)
        .filter_map(|seq| {
            let at = prev
                .batch
                .sequences
                .iter()
                .position(|p| !p.is_padding && p.id == seq.id)?;
            (!prev.batch.sequences[at].is_prefilling).then_some((seq.id, at))
        })
        .collect()
}

/// Whether `batch` prefills a row whose prompt starts past cached tokens:
/// the step a successor-reading drafter replays a boundary token for.
fn resumes_a_cached_prompt(batch: &ReadyBatch) -> bool {
    (batch.sequences.iter()).any(|seq| seq.is_prefilling && seq.cached_token_count > 0)
}

/// Replaces the host's drafts for the rows of `batch` that `prev` fed with the
/// drafts `prev` proposed, which the step verified on the device.
fn feed_verified_drafts(
    batch: &mut ReadyBatch,
    prev_rows: &[RequestId],
    prev_drafts: &[SmallVec<[i64; 4]>],
) {
    let ids: Vec<RequestId> = batch.sequences.iter().map(|seq| seq.id).collect();
    let Some(verified) = batch.spec_draft_tokens.as_mut() else {
        return;
    };
    for (row, &to) in derive_prev_to_curr_map(prev_rows, &ids).iter().enumerate() {
        let (Ok(to), Some(drafts)) = (usize::try_from(to), prev_drafts.get(row)) else {
            continue;
        };
        if let Some(slot) = verified.get_mut(to) {
            let k = slot.len();
            *slot = drafts.iter().take(k).copied().collect();
        }
    }
}

// SAFETY: the MAX handles inside are `!Sync` by design. The engine hands the
// executor to its one loop thread, which alone calls it, behind the executor
// mutex; no `&self` method reaches a raw pointer. The legacy executor and
// `RuntimeBridge` rely on the same single owner.
unsafe impl Sync for ModelExecutor {}

impl ModelExecutor {
    /// Installs the Hybrid `HiSparse` host mirror again on the pool its
    /// inputs read, which sizing in place replaced; a no-op without one or
    /// after shutdown.
    pub(crate) fn install_hisparse(&self, rt: &mut dyn RuntimeBridge) {
        if let Some(parts) = self.parts.as_ref() {
            parts.inputs.install_hisparse(rt);
        }
    }

    /// Rewires every input slot that holds a KV view after the boot sized
    /// the stand-in cache: the sized cache's views live in a new arena.
    /// Nothing may be in flight.
    pub(crate) fn rewire_kv(&mut self, rt: &mut dyn RuntimeBridge) {
        if let Some(parts) = self.parts.as_mut() {
            parts.inputs.rewire_kv(rt);
        }
    }

    /// The widest prefills a served step runs, for the memory ledger, and
    /// under prefill context parallelism the step that fills its
    /// whole-context scratch. On a stand-in cache every shape runs, the tail
    /// of the longest sequence included; a sized pool holds no stand-in rows,
    /// so only the empty-cache shapes run there.
    pub(crate) fn warmup_prefill(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        prefill_cap: Option<usize>,
    ) -> bool {
        scope!(Phase::CaptureWarmup);
        let Parts { inputs, model, .. } = Parts::live(&mut self.parts);
        let cache = self.kv.cache();
        // The budget splits across replicas, and a step fills every
        // replica's share over the most rows it holds.
        let replicas = cache.replicas().max(1);
        let max_seq_len = cache.derived().spec.max_seq_len as usize;
        let width = unified_warmup::prefill_warmup_requested(
            prefill_cap.map(|cap| cap / replicas),
            max_seq_len,
        );
        let max_rows =
            (self.prefill_rows).unwrap_or_else(|| unified_warmup::max_rows_per_replica(&self.kv));
        let stand_in = self.kv.is_stand_in();
        let mut shapes = unified_warmup::widest_shapes(width, max_seq_len, max_rows);
        let page_size = cache.derived().spec.page_size as usize;
        if let Some(shape) = self.prefill_context_parallel.and_then(|pcp| {
            unified_warmup::pcp_widest_context(width, max_seq_len, max_rows, page_size, &pcp)
        }) && !shapes.contains(&shape)
        {
            shapes.push(shape);
        }
        let mut ran = true;
        for shape in shapes
            .into_iter()
            .filter(|shape| stand_in || shape.cache_len == 0)
        {
            ran &= unified_warmup::prefill(rt, &self.kv, shape, replicas, &[], |rt, batch| {
                inputs.update(rt, batch);
                drop(rt.execute_model_with(batch.batch_id, &model.decoder, inputs.map()));
                true
            });
        }
        ran
    }

    /// One eager decode at the widest batch, every row at the longest
    /// context, on the stand-in cache, for the memory ledger: what a decode
    /// step allocates, and with capture on, what capture's pool keeps. A
    /// speculative graph's decode is its verify step of every row's drafts.
    /// Then one row per replica, so capture finds every kernel a narrower
    /// step runs already launched ([`unified_warmup::decode_warmup_counts`]).
    pub(crate) fn warmup_decode(&mut self, rt: &mut dyn RuntimeBridge) -> bool {
        scope!(Phase::CaptureWarmup);
        let Parts {
            inputs,
            model,
            sampler,
            ..
        } = Parts::live(&mut self.parts);
        // The denoise loop runs inside the step's sample phase, so a
        // block-diffusion warmup decode is the encoder's plain forward.
        let verify = match sampler {
            Tokens::Speculative(spec) => Some(spec.width()),
            Tokens::Sampled(_) | Tokens::BlockDiffusion(_) | Tokens::LabelScores(_) => None,
        };
        let cache = self.kv.cache();
        let replicas = cache.replicas().max(1);
        let rows = (cache.derived().spec.max_batch_size as usize).max(1);
        let max_seq_len = cache.derived().spec.max_seq_len as usize;
        // The query and its drafts must fit the longest sequence.
        let cache_len = max_seq_len.saturating_sub(1 + verify.unwrap_or(0)).max(1);
        // The batch bound is global: spread it over the replicas.
        let steps = unified_warmup::decode_warmup_counts(rows, replicas);
        let mut forward = |rt: &mut dyn RuntimeBridge, batch: &mut ReadyBatch| {
            inputs.update(rt, batch);
            drop(rt.execute_model_with(batch.batch_id, &model.decoder, inputs.map()));
            true
        };
        let ran = unified_warmup::stand_in_decode(
            rt,
            &self.kv,
            &steps[0],
            cache_len,
            verify,
            &mut forward,
        );
        if ran {
            for counts in &steps[1..] {
                unified_warmup::stand_in_decode(
                    rt,
                    &self.kv,
                    counts,
                    cache_len,
                    verify,
                    &mut forward,
                );
            }
        }
        ran
    }

    /// How many decode graphs the capture runner holds.
    pub(crate) fn graph_captured_count(&self) -> usize {
        self.capture
            .as_ref()
            .map_or(0, CaptureRunner::captured_count)
    }
}

impl engine_core::Executor for ModelExecutor {
    fn idle_step(&mut self, rt: &mut dyn RuntimeBridge) -> bool {
        // The row joins a forward another node started; it verifies and commits
        // nothing a request asked for, so the metrics its step records are put
        // back.
        let spec = match self.parts.as_ref().map(|p| &p.sampler) {
            Some(Tokens::Speculative(spec)) => Some((spec.width(), spec.metrics())),
            _ => None,
        };
        let width = spec.as_ref().map(|&(width, _)| width);
        // One row on every data-parallel replica: a DP step carries a row
        // bound per replica, and every replica joins the EP collectives.
        let counts = vec![1; self.kv.cache().replicas().max(1)];
        let batch =
            unified_warmup::null_probe(&self.kv, &counts, 0, width.unwrap_or(0), width.is_some());
        drop(self.execute(rt, batch));
        if let (Some((_, metrics)), Some(Tokens::Speculative(spec))) =
            (spec, self.parts.as_mut().map(|p| &mut p.sampler))
        {
            spec.restore_metrics(metrics);
        }
        true
    }

    #[allow(clippy::too_many_lines)] // Stage, launch or replay, then sample.
    fn execute(&mut self, rt: &mut dyn RuntimeBridge, mut batch: ReadyBatch) -> ExecutionResult {
        scope!(Phase::ExecExecute);
        // Advance the on-demand profiler's step and reconcile its capture on
        // this thread, which holds the device context.
        engine_rt::profiling::step();
        engine_rt::reconcile_capture();
        let _trace = BatchTrace::begin(&batch);
        let Parts {
            inputs,
            model,
            sampler,
            vision,
            ..
        } = Parts::live(&mut self.parts);
        self.kv.apply_step_ops(rt, &batch.kv_steps);
        if batch.vision.is_some() {
            vision
                .as_mut()
                .expect("the request path admits media only on an engine that encodes it")
                .encode(rt, &mut batch);
        } else if let Some(vision) = vision.as_mut() {
            vision.settle(rt);
        }
        // The scheduler published this step's masks before it ran; a spec
        // graph's bitmask fill takes its own copy at staging.
        if matches!(sampler, Tokens::Sampled(_)) {
            batch.take_published_token_masks();
        }
        // A decode step a graph serves stages the records of the shape it
        // was captured at, its replicas padded to that shape's rows.
        let prepared = forward::align(self.capture.as_ref(), inputs, &self.kv, &batch);
        let aligned = prepared.is_some();
        let (padded, real) = match prepared {
            Some(Prepared::Padded { batch, real }) => (Some(batch), Some(real)),
            Some(Prepared::InPlace) | None => (None, None),
        };
        let run = padded.as_deref().unwrap_or(&batch);
        forward::stage(rt, inputs, run, self.successor_replay);
        // Only a sampled decode verify step opens a new bracket.
        let armed = self.step_timing.is_armed();
        let bracket = armed
            && matches!(batch.spec_plan, SpecStepPlan::Verify { k } if k > 0)
            && !batch.is_mixed();
        let timed = bracket
            && self
                .step_timing
                .take_sample(batch.widest_replica_row_count());
        if timed {
            self.step_timing.open(rt);
        }
        let mut launched = forward::launch(
            rt,
            self.capture.as_mut(),
            inputs,
            &model.decoder,
            run,
            aligned,
        );
        let replayed_captured = matches!(launched, forward::Output::Replayed { .. });
        let output = launched.map();
        let run_rows = timed.then(|| run.widest_replica_row_count());
        // The encoder's device rows were this forward's input alone.
        if let Some(vision) = &mut batch.vision {
            vision.device_embeddings = None;
        }
        let verify_width = batch.spec_plan.verify_width();
        let sampler = match sampler {
            Tokens::Sampled(sampler) => sampler,
            Tokens::Speculative(spec) => {
                // Closed before the readback, so the window is compute alone;
                // the last readback drained the stream, so the poll sees finished pairs.
                if armed {
                    self.step_timing.poll(rt);
                    if let Some(rows) = run_rows {
                        self.step_timing
                            .close(rt, verify_width, rows, replayed_captured);
                    }
                }
                let mut result = match (&padded, &real) {
                    (Some(padded), Some(real)) => {
                        spec.finish_padded(rt, output, batch, real, padded.batch_size())
                    }
                    _ => spec.finish(rt, output, batch),
                };
                if armed {
                    result.step_timing = self.step_timing.observe(rt);
                }
                return result;
            }
            Tokens::BlockDiffusion(bd) => return bd_finish(rt, bd, batch),
            Tokens::LabelScores(scorer) => {
                phase!(Phase::ExecSample);
                // The launched batch, whose rows the forward's logits follow.
                scorer.score(rt, output, padded.as_deref().unwrap_or(&batch));
                return scored_result(batch);
            }
        };
        let mut tokens: SmallVec<[SampledToken; 32]> = {
            phase!(Phase::ExecSample);
            let launched = sampler.sample(rt, output, padded.as_deref().unwrap_or(&batch));
            match &real {
                // A pad row's token is dropped with the row.
                Some(real) => real
                    .iter()
                    .map(|&row| {
                        launched
                            .get(row)
                            .copied()
                            .unwrap_or_else(SampledToken::unusable)
                    })
                    .collect(),
                None => launched,
            }
        };
        let rows = batch.batch_size();
        if tokens.len() != rows {
            warn!(
                returned = tokens.len(),
                rows, "sampler token count mismatch; failing the unsampled rows",
            );
            tokens.resize(rows, SampledToken::unusable());
        }
        ExecutionResult {
            batch,
            sampled_tokens: tokens.into_iter().map(|token| smallvec![token]).collect(),
            request_errors: Vec::new(),
            spec_next_draft_tokens: None,
            spec_next_draft_scores: None,
            spec_verify_lengths: None,
            step_timing: None,
        }
    }

    fn launch(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        batch: ReadyBatch,
        prev: Option<&LaunchedBatch>,
    ) -> Result<LaunchedBatch, OverlapError> {
        phase!(Phase::ExecLaunch);
        // No launch starts while the step in flight still waits for its
        // masks. This launch can wait for the device: a kernel module the
        // runtime loads mid-submission (`cuModuleLoadDataEx`), the feed's
        // submission before a replay. The device waits at that step's gate,
        // which only the loop after this launch would publish. The loop
        // publishes or abandons each step's masks before the next launch.
        if let Some(prev) = prev
            && (prev.batch.grammar_mask_gate.as_ref()).is_some_and(|gate| !gate.decided())
        {
            return Err(OverlapError(format!(
                "step {} launched while step {}'s mask gate was closed: the loop publishes or \
                 abandons a step's masks before the next launch",
                batch.batch_id, prev.batch.batch_id,
            )));
        }
        self.chain_takes(&batch)?;
        // The chain launches without `execute`, so the window opens here.
        let _trace = BatchTrace::begin(&batch);
        // An eager step behind a step in flight allocates its inputs and
        // transients from the eager room the boot left free
        // (`boot::check_eager_room`) while that step may still be on the
        // device. It never syncs.
        self.launch_on_the_chain(rt, batch, prev)
    }

    #[allow(clippy::too_many_lines)] // Finish, retire either decoder's kind, then commit.
    fn retire(&mut self, rt: &mut dyn RuntimeBridge, mut launched: LaunchedBatch) -> RetireResult {
        let Some(finished) = ChainStep::of(&launched).map(ChainStep::finished) else {
            return Err(OverlapError("retire: nothing launched to retire".into()));
        };
        // A step retired before its launch finished: its masks never come
        // now, and finishing it waits on its gate, so it runs without them.
        if !finished {
            if let Some(late) = &launched.batch.grammar_mask_gate {
                late.abandon();
            }
            engine_core::Executor::sample_after_masks(self, rt, &mut launched)?;
        }
        let padded = self.take_padded(&launched);
        let (Some(chained), Some(parts)) = (self.overlap.as_deref_mut(), self.parts.as_mut())
        else {
            return Err(OverlapError(
                "a chain step retires on an executor with no chain".into(),
            ));
        };
        let spec = match &mut parts.sampler {
            Tokens::Sampled(sampler) => {
                let capture =
                    (self.capture.as_mut()).map(|capture| capture as &mut dyn DecodeReplay);
                let retired = (chained.chain).retire(
                    rt,
                    launched,
                    Outputs::Sampled(sampler.as_mut()),
                    capture,
                    0,
                )?;
                return match retired.outputs {
                    Ok(Retired::Tokens(tokens)) => {
                        Ok(unpad(tokens_result(retired.batch, tokens), padded))
                    }
                    Ok(Retired::Spec(_) | Retired::Scored) | Err(_) => Err(OverlapError(
                        "a sampled step retired without its tokens".into(),
                    )),
                };
            }
            Tokens::LabelScores(scorer) => {
                let capture =
                    (self.capture.as_mut()).map(|capture| capture as &mut dyn DecodeReplay);
                let retired = (chained.chain).retire(
                    rt,
                    launched,
                    Outputs::Scored(scorer.as_mut()),
                    capture,
                    0,
                )?;
                return match retired.outputs {
                    Ok(Retired::Scored) => Ok(unpad(scored_result(retired.batch), padded)),
                    Ok(Retired::Tokens(_) | Retired::Spec(_)) | Err(_) => Err(OverlapError(
                        "a label-scoring step retired without its scores".into(),
                    )),
                };
            }
            Tokens::Speculative(spec) => spec,
            Tokens::BlockDiffusion(_) => {
                return Err(OverlapError(
                    "a block-diffusion step never rides the chain".into(),
                ));
            }
        };
        let steps = (chained.spec.as_mut()).expect("a speculative graph's chain");
        let retired = (chained.chain).retire(
            rt,
            launched,
            Outputs::Fused(&steps.outputs),
            None,
            spec.width(),
        )?;
        // A padded step commits as the batch the scheduler built.
        let mut batch = retired.batch;
        let real = padded.map(|PaddedLaunch { batch: built, real }| {
            batch = *built;
            real
        });
        let (seq, fed_from, rows, fed_rows) = (
            retired.seq,
            retired.fed_from,
            retired.rows,
            retired.fed_rows,
        );
        // Taken before the outputs are read, which may fail: the next step
        // fed from this one then finds a step with no drafts, not a stale one.
        let predecessor = fed_from.and_then(|from| steps.drafted.take_if(|p| p.seq == from));
        let outputs = match retired.outputs {
            Ok(Retired::Spec(outputs)) => Ok(outputs),
            Ok(Retired::Tokens(_) | Retired::Scored) => Err(OverlapError(
                "spec context retire: a fused step without its outputs".into(),
            )),
            Err(e) => Err(OverlapError(format!("spec context retire: {e:?}"))),
        };
        steps.drafted = Some(Drafted {
            seq,
            rows,
            drafts: outputs.as_ref().ok().map(|o| o.next_draft_tokens.clone()),
        });
        let outputs = outputs.map(|outputs| match &real {
            Some(real) => engine_rt::dp_spec::real_spec_outputs(&outputs, real),
            None => outputs,
        })?;
        // A fed row verified the drafts the step before it proposed, not
        // the placeholders the host staged for it. Without that step's
        // drafts (its retire failed, and the driver abandoned its rows)
        // those rows have nothing to commit.
        let lost = match predecessor
            .as_ref()
            .and_then(|p| Some((&p.rows, p.drafts.as_ref()?)))
        {
            Some((prev_rows, prev_drafts)) => {
                feed_verified_drafts(&mut batch, prev_rows, prev_drafts);
                false
            }
            None => fed_from.is_some(),
        };
        // The encoder's device rows were this step's input alone; they go
        // once no gate is closed.
        if let Some(embeddings) = (batch.vision.as_mut()).and_then(|v| v.device_embeddings.take()) {
            chained.chain.release_later(embeddings);
        }
        phase!(Phase::ExecSample);
        let mut result = spec.commit(batch, outputs);
        // This retire's sync covers only pairs older than its step: the
        // step's own end event may follow its readback.
        if self.step_timing.is_armed() {
            self.step_timing.poll_at_retire(rt);
            result.step_timing = self.step_timing.observe(rt);
        }
        if lost {
            for (row, seq) in result.batch.sequences.iter().enumerate() {
                if fed_rows.contains(&seq.id) {
                    result.sampled_tokens[row] = smallvec![SampledToken::unusable()];
                }
            }
        }
        Ok(result)
    }

    /// The step's grammar masks are final, published or abandoned: finish
    /// the launch of a step that returned once its forward was submitted, or
    /// before its sampler ran ([`StepChain::finish`]). A sampled step's
    /// sampler dispatches with the published masks; a speculative step
    /// samples and accepts in its graph, which waits on the bitmask its gated
    /// fill writes from the same masks. Any other step's launch has finished.
    ///
    /// Then dump the step's debug outputs, if any. The dump waits for the
    /// device, and the device waits at a gated step's gate for these masks, so
    /// no launch dumps, not even a replay's, which finishes without them.
    fn sample_after_masks(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        launched: &mut LaunchedBatch,
    ) -> Result<(), OverlapError> {
        if ChainStep::of(launched).is_none() {
            return Ok(());
        }
        let (Some(chained), Some(parts)) = (self.overlap.as_deref_mut(), self.parts.as_mut())
        else {
            return Err(OverlapError(
                "a step pends on an executor with no chain".into(),
            ));
        };
        match (&mut parts.sampler, chained.spec.as_ref()) {
            (Tokens::Sampled(sampler), None) => {
                let capture =
                    (self.capture.as_mut()).map(|capture| capture as &mut dyn DecodeReplay);
                (chained.chain).finish(rt, launched, Outputs::Sampled(sampler.as_mut()), capture)
            }
            (Tokens::LabelScores(scorer), None) => {
                let capture =
                    (self.capture.as_mut()).map(|capture| capture as &mut dyn DecodeReplay);
                (chained.chain).finish(rt, launched, Outputs::Scored(scorer.as_mut()), capture)
            }
            (Tokens::Speculative(spec), Some(steps)) => {
                (chained.chain).finish(rt, launched, Outputs::Fused(&steps.outputs), None)?;
                let debug = (ChainStep::of_mut(launched))
                    .map(ChainStep::take_debug)
                    .unwrap_or_default();
                spec.dump_launched(rt, &launched.batch, &debug);
                Ok(())
            }
            _ => Err(OverlapError(
                "a step pends on a chain of another decoder's kind".into(),
            )),
        }
    }

    fn shutdown(&mut self) {
        self.capture = None;
        self.overlap = None;
        self.parts = None;
    }

    fn spec_metrics_snapshot(&self) -> Option<engine_core::SpecMetricsSnapshot> {
        match &self.parts.as_ref()?.sampler {
            Tokens::Speculative(spec) => Some(spec.metrics_snapshot()),
            Tokens::Sampled(_) | Tokens::BlockDiffusion(_) | Tokens::LabelScores(_) => None,
        }
    }

    fn facts(&self) -> ExecutorFacts {
        let parts = self.parts.as_ref();
        let vision = parts.and_then(|parts| parts.vision.as_ref());
        ExecutorFacts {
            graph_captured_count: self.graph_captured_count(),
            captured_verify_costs: self.captured_verify_costs.clone(),
            sampler: parts.map_or_else(SamplerCapabilities::none, |parts| match &parts.sampler {
                Tokens::Sampled(sampler) => sampler.capabilities(),
                Tokens::Speculative(spec) => spec.capabilities(),
                // The denoiser replaces sampling: its argmax IS the output. The
                // scorer samples nothing.
                Tokens::BlockDiffusion(_) | Tokens::LabelScores(_) => SamplerCapabilities::none(),
            }),
            label_scoring: matches!(parts.map(|p| &p.sampler), Some(Tokens::LabelScores(_))),
            vision_cache: vision.map(|vision| Arc::clone(vision.cache())),
            device_images: vision.and_then(Vision::arena_layout),
            ..ExecutorFacts::default()
        }
    }
}

/// Runs the denoise loop for each block-diffusion row of `batch` and
/// returns the accepted canvases as the rows' multi-token windows. The
/// encoder forward already committed each row's pending tokens; its logits
/// are discarded. A prompt chunk that leaves prompt tokens has no context to
/// denoise from yet, so its window is empty.
///
/// Serves one canvas per row per step, looping the rows sequentially; a step
/// takes at most the denoiser's canvas batch rows.
fn bd_finish(
    rt: &mut dyn RuntimeBridge,
    bd: &mut crate::artifact::block_diffusion::BlockDiffusion,
    batch: ReadyBatch,
) -> ExecutionResult {
    phase!(Phase::ExecDenoise);
    let contract = bd.contract();
    let canvas_batch = contract.max_canvas_batch as usize;
    let rows = batch.batch_size();
    assert!(
        rows <= canvas_batch,
        "a block-diffusion step takes {rows} rows, past the denoiser's canvas batch \
         of {canvas_batch}",
    );
    let mut windows: SmallVec<[SmallVec<[SampledToken; 4]>; 32]> = SmallVec::new();
    for (row, seq) in batch.sequences.iter().enumerate() {
        if seq.is_prefilling && !seq.ends_prompt {
            windows.push(SmallVec::new());
            continue;
        }
        // The canvas draws from the row's resolved sampling seed — the
        // client's `seed` when it passed one — mixed with the row's
        // committed context length, so each canvas of a request starts from
        // its own noise instead of replaying the first block's draws.
        let seed = engine_core::block_diffusion::BlockDiffusionJob::from_step(
            seq.sampling.seed,
            seq.cached_token_count,
        )
        .seed;
        let canvas = bd.denoise(rt, batch.batch_id, &batch, row, seed);
        windows.push(canvas.into_iter().map(SampledToken::new).collect());
    }
    ExecutionResult {
        batch,
        sampled_tokens: windows,
        request_errors: Vec::new(),
        spec_next_draft_tokens: None,
        spec_next_draft_scores: None,
        spec_verify_lengths: None,
        step_timing: None,
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use std::borrow::Cow;

    use engine_core::{
        AsyncExecToken, BatchRow, BatchView, Dtype, Executor as _, KvAdmit, ModelHandle, RequestId,
        Sampler, StepPhase, TensorMapHandle,
        pipeline_artifact::{
            KVCache, KVCacheLayout, PipelineArtifact, Proposer,
            test_support::{self, graphs, temp_artifact, write_artifact},
        },
        ready_batch::{KVCacheInputs, KVClassInputs, LogitRows, SequenceInfo, SpecStepPlan},
        safetensors::WeightLoader,
        test_util::{FakeBridge, FakeTensorMeta},
    };
    use engine_kv::{LayoutBounds, UnifiedKvCache};
    use smallvec::smallvec;

    use super::*;

    /// Captures every decode shape the attached runner plans, as the boot's
    /// capture does, without its memory checks.
    fn warm_capture(executor: &mut ModelExecutor, rt: &mut dyn RuntimeBridge) {
        let (
            Some(capture),
            Some(Parts {
                inputs,
                model,
                sampler,
                ..
            }),
        ) = (executor.capture.as_mut(), executor.parts.as_mut())
        else {
            return;
        };
        let plan = capture.decode_plan();
        let spec = match sampler {
            Tokens::Speculative(spec) => Some(spec.as_mut()),
            Tokens::Sampled(_) | Tokens::BlockDiffusion(_) | Tokens::LabelScores(_) => None,
        };
        forward::with_capture_target(inputs, &model.decoder, spec, |target| {
            capture.warmup(rt, target, &executor.kv, &plan);
        });
    }
    use crate::artifact::{
        debug_outputs::DebugOutputs,
        decoder_plan::{DecoderPlan, Resources},
        spec_decode::SpecDecoder,
    };

    struct NoVisionMisses;

    impl engine_rt::vision_executor::VisionEncoder for NoVisionMisses {
        fn encode_misses(
            &mut self,
            _: &mut dyn RuntimeBridge,
            _: u64,
            _: &[&engine_core::EmbeddingSource],
        ) -> engine_rt::vision_executor::EncodedMisses {
            panic!("host image rows need no encoder")
        }
    }

    fn vision_verify_runs_eager(hit: bool) {
        use crate::artifact::test_fixtures as fixture;
        let artifact = fixture::artifact(2, 8, 4096);
        let mut rt = FakeBridge::new()
            .with_graph_recording()
            .with_execute_recording();
        let kv = fixture::cache(&artifact, &mut rt);
        let plan = fixture::capture_plan_with(&artifact, true);
        let inputs = PlannedInputSet::new(8, 1, &plan, &mut rt, &kv, None, true).unwrap();
        let model = Model::fake_spec(
            ModelHandle::test_sentinel(3),
            SpecDecoder::fake(7),
            weights("vision-verify-model"),
        );
        let vision = Vision::fake(
            Box::new(NoVisionMisses),
            weights("vision-verify-encoder"),
            64,
        );
        let mut executor = ModelExecutor::new(model, Some(vision), inputs, None, kv.clone(), false);
        if hit {
            executor.capture = Some(fixture::runner(&artifact, &kv));
            warm_capture(&mut executor, &mut rt);
        }
        let captured = executor.graph_captured_count();
        assert_eq!(captured > 0, hit);
        for (name, id, n, dtype) in [
            ("output0", 91000, 2, Dtype::Int64),
            ("output1", 91001, 2, Dtype::Int32),
            ("output2", 91002, 14, Dtype::Int32),
        ] {
            rt.set_map_lookup(name, id);
            rt.set_tensor_meta(
                id,
                FakeTensorMeta {
                    dtype,
                    num_elements: n,
                    data: vec![0; n * dtype.size_bytes()],
                },
            );
        }
        assert!(unified_warmup::verify(
            &mut rt,
            &kv,
            &[1, 1],
            32,
            7,
            |rt, batch| {
                if hit {
                    executor.execute(rt, batch.clone());
                }
                let seq = &mut batch.sequences[0];
                seq.images.push(engine_core::RequestImage {
                    content_key: 1,
                    image_token_indices: smallvec![i32::try_from(seq.cached_token_count).unwrap()],
                    num_tokens: 1,
                    source: engine_core::EmbeddingSource::HostBytes(Arc::from([42_u8; 128])),
                    grid: engine_core::request::MediaGrid::Image { h: 1, w: 1 },
                    positions: None,
                });
                batch.vision = Some(engine_core::VisionBatchInputs {
                    embeddings: Vec::new(),
                    rows: 1,
                    hidden: 64,
                    image_token_indices: smallvec![0],
                    device_embeddings: None,
                    cache_lease: None,
                    device_rows: Vec::new(),
                    host_rows: Vec::new(),
                });
                executor.execute(rt, batch.clone());
                assert_eq!(executor.graph_captured_count(), captured);
                true
            }
        ));
        // The text step replays; the step with an image row runs eager.
        let graph_ops: Vec<_> = rt.graph_calls().into_iter().map(|(op, _)| op).collect();
        let replays = graph_ops.iter().filter(|&&op| op == "replay").count();
        assert_eq!(replays, usize::from(hit));
        assert_eq!(graph_ops.len(), captured + replays);
        assert_eq!(rt.execute_model_with_calls().len(), 1);
    }

    #[test]
    fn vision_verify_runs_eager_on_capture_hit() {
        vision_verify_runs_eager(true);
    }

    #[test]
    fn vision_verify_runs_eager_on_capture_miss() {
        vision_verify_runs_eager(false);
    }

    /// An image encoded on one step is still copying to the host when the
    /// steps after it, which carry no images, run on the plain path: those
    /// steps settle it without waiting, freeing its pinned pad.
    #[test]
    fn an_image_less_step_settles_a_pinned_cache_entry() {
        use crate::artifact::test_fixtures as fixture;
        let artifact = fixture::artifact(2, 8, 4096);
        let mut rt = FakeBridge::new()
            .with_execute_recording()
            .with_host_pad_copies();
        let kv = fixture::cache(&artifact, &mut rt);
        let plan = fixture::capture_plan_with(&artifact, true);
        let inputs = PlannedInputSet::new(8, 1, &plan, &mut rt, &kv, None, true).unwrap();
        let model = Model::fake_spec(
            ModelHandle::test_sentinel(3),
            SpecDecoder::fake(7),
            weights("settle-model"),
        );
        let vision = Vision::fake(Box::new(NoVisionMisses), weights("settle-encoder"), 64);
        let cache = Arc::clone(vision.cache());
        let mut executor = ModelExecutor::new(model, Some(vision), inputs, None, kv.clone(), false);
        for (name, id, n, dtype) in [
            ("output0", 91000, 2, Dtype::Int64),
            ("output1", 91001, 2, Dtype::Int32),
            ("output2", 91002, 14, Dtype::Int32),
        ] {
            rt.set_map_lookup(name, id);
            rt.set_tensor_meta(
                id,
                FakeTensorMeta {
                    dtype,
                    num_elements: n,
                    data: vec![0; n * dtype.size_bytes()],
                },
            );
        }
        rt.set_tensor_meta(
            5,
            FakeTensorMeta {
                dtype: Dtype::Bfloat16,
                num_elements: 64,
                data: vec![7; 128],
            },
        );
        let output =
            engine_core::PinnedOutput::copy(&mut rt, &engine_core::TensorHandle::test_sentinel(5))
                .unwrap();
        let rows = engine_core::PinnedRows::new(&output, 0..128);
        cache.lock().unwrap().insert_pinned(1, rows, 1);
        drop(output);
        let host = |cache: &std::sync::Mutex<engine_core::VisionEmbeddingCache>| {
            let mut cache = cache.lock().unwrap();
            cache.lookup(1).unwrap().bytes.host().map(|b| b.to_vec())
        };
        let mut step = |rt: &mut FakeBridge| {
            assert!(unified_warmup::verify(
                rt,
                &kv,
                &[1, 1],
                32,
                7,
                |rt, batch| {
                    assert!(batch.vision.is_none());
                    executor.execute(rt, batch.clone());
                    true
                }
            ));
        };

        rt.set_events_not_ready();
        step(&mut rt);
        assert_eq!(host(&cache), None, "a step does not wait for the copy");
        assert_eq!(rt.held_host_pads(), vec![128]);
        rt.set_events_ready();
        step(&mut rt);
        assert_eq!(host(&cache), Some(vec![7; 128]));
        assert!(rt.held_host_pads().is_empty(), "the pad is freed");
    }

    /// The sampler output tensor each launch reads its tokens from.
    const TOKENS: u32 = 9_000;

    /// A sampler that chains off the forward's known logits output.
    struct ChainSampler {
        model: ModelHandle,
        inputs: TensorMapHandle,
    }

    // SAFETY: the tests drive these inert sentinel handles on one thread.
    unsafe impl Sync for ChainSampler {}

    impl Sampler for ChainSampler {
        fn sample(
            &mut self,
            _: &mut dyn RuntimeBridge,
            _: &mut TensorMapHandle,
            _: &engine_core::ReadyBatch,
        ) -> SmallVec<[SampledToken; 32]> {
            unreachable!("every step here rides a chain or panics before sampling")
        }

        fn dispatch_async_from(
            &mut self,
            rt: &mut dyn RuntimeBridge,
            _: &mut TensorMapHandle,
            _: &engine_core::ReadyBatch,
        ) -> Option<AsyncExecToken> {
            Some(rt.execute_model_async_with(&self.model, &mut self.inputs))
        }
    }

    /// A one-device decoder over a ragged batch and one paged KV cache group,
    /// laid out as the test artifact's `kv_cache` records it.
    fn paged_decoder() -> engine_batch::Node {
        decoder_with(&[])
    }

    /// [`paged_decoder`] with a `spec_decode` group of `spec` inputs after it.
    fn decoder_with(spec: &[serde_json::Value]) -> engine_batch::Node {
        decoder_of(spec, false)
    }

    /// [`decoder_with`], taking 3-axis positions when `positions`.
    fn decoder_of(spec: &[serde_json::Value], positions: bool) -> engine_batch::Node {
        serde_json::from_value(decoder_groups(spec, positions)).expect("the decoder's inputs")
    }

    /// The fake speculative decoder, whose acceptance waits on a grammar
    /// bitmask of 8 positions over a 32-token vocabulary.
    fn grammar_decoder() -> engine_batch::Node {
        let mut groups = decoder_groups(&spec_inputs(), false);
        groups
            .as_array_mut()
            .expect("a list of groups")
            .push(serde_json::json!(
                {"name": "mask", "kind": "token_bitmask", "children": [
                    {"name": "pinned_bitmask", "dtype": "int32", "shape": ["batch_size", 8, 1],
                     "device": "cpu:0"},
                    {"name": "wait_payload", "dtype": "int64", "shape": [1], "device": "cpu:0",
                     "buffer": true},
                    {"name": "device_bitmask_scratch", "dtype": "int32",
                     "shape": ["batch_size", 8, 1], "device": "gpu:0"}
                ]}
            ));
        serde_json::from_value(groups).expect("the decoder's inputs")
    }

    /// The input groups of [`decoder_of`].
    fn decoder_groups(spec: &[serde_json::Value], positions: bool) -> serde_json::Value {
        let mut groups = serde_json::json!([
            {"name": "batch", "kind": "ragged_batch", "children": [
                {"name": "tokens", "dtype": "int64", "shape": ["total_seq_len"], "device": "gpu:0"},
                {"name": "row_offsets", "dtype": "uint32", "shape": ["rows"], "device": "gpu:0"},
                {"name": "logit_rows", "dtype": "int32", "shape": ["logit_rows"], "device": "cpu:0"}
            ]},
            {"name": "kv", "kind": "paged_kv", "children": [[
                {"name": "kv_blocks", "dtype": "bfloat16", "shape": ["pages", 2, 32, 128, 8, 128],
                 "device": "gpu:0", "buffer": true},
                {"name": "cache_lengths", "dtype": "uint32", "shape": ["batch_size"], "device": "gpu:0"},
                {"name": "lookup_table", "dtype": "uint32", "shape": ["batch_size", "max_pages"],
                 "device": "gpu:0"},
                {"name": "max_prompt_length", "dtype": "uint32", "shape": [1], "device": "cpu:0"},
                {"name": "max_cache_length", "dtype": "uint32", "shape": [1], "device": "cpu:0"},
                {"name": "page_stride", "dtype": "int64", "shape": [1], "device": "cpu:0"},
                {"name": "attention_dispatch_metadata", "dtype": "int64", "shape": [4],
                 "device": "cpu:0"},
                {"name": "mixed_step_split", "dtype": "uint32", "shape": [7], "device": "cpu:0"}
            ]]}
        ]);
        if !spec.is_empty() {
            groups
                .as_array_mut()
                .expect("a list of groups")
                .push(serde_json::json!({"name": "spec", "kind": "spec_decode", "children": spec}));
        }
        if positions {
            groups.as_array_mut().expect("a list of groups").push(
                serde_json::json!({"name": "positions", "kind": "mrope_positions", "children": [
                    {"name": "position_ids", "dtype": "int64", "shape": [3, "total_seq_len"],
                     "device": "gpu:0"}
                ]}),
            );
        }
        groups
    }

    /// A generous maximum for every symbolic dim of `tree`.
    fn dims(tree: &engine_batch::Node) -> std::collections::BTreeMap<String, i64> {
        (engine_batch::tree::leaves(tree).into_iter())
            .flat_map(|(_, tensor)| tensor.shape.iter())
            .filter_map(|dim| match dim {
                engine_batch::Dim::Symbolic(name) => Some((name.clone(), 4096)),
                engine_batch::Dim::Static(_) => None,
            })
            .collect()
    }

    /// A checkpoint of no tensors, which a load keeps resident.
    fn weights(test: &str) -> WeightLoader {
        let dir = temp_artifact(&format!("{test}-weights"));
        std::fs::create_dir_all(&dir).expect("create the checkpoint dir");
        let header = b"{}";
        let mut file = (header.len() as u64).to_le_bytes().to_vec();
        file.extend_from_slice(header);
        std::fs::write(dir.join("model.safetensors"), file).expect("write the checkpoint");
        WeightLoader::load(&dir, str::to_owned).expect("an empty checkpoint loads")
    }

    /// The artifact executor over the test artifact's decoder, which takes
    /// its tokens alone, serving the model `model` builds over its weights.
    fn executor(
        test: &str,
        rt: &mut FakeBridge,
        model: impl FnOnce(WeightLoader) -> (Model, Tokens),
    ) -> ModelExecutor {
        executor_over(test, rt, &paged_decoder(), false, model)
    }

    /// The one-device plan of the decoder whose inputs are `tree`.
    fn decoder_plan(tree: &engine_batch::Node) -> DecoderPlan {
        // The fixtures gather each request's last row, as every decoder they
        // mirror does.
        DecoderPlan::gathering(
            tree,
            None,
            &dims(tree),
            &Resources {
                data_parallel_degree: 1,
                n_devices: 1,
                compute: engine_batch::Compute::Gpus,
            },
            Some(LogitRows::Last),
        )
        .expect("the plan")
    }

    const TEST_POOL_BYTES: u64 = 512 << 20;

    /// [`executor`] over `tree`, on a stand-in cache when `stand_in`, as the
    /// boot measures its warmups.
    fn executor_over(
        test: &str,
        rt: &mut FakeBridge,
        tree: &engine_batch::Node,
        stand_in: bool,
        model: impl FnOnce(WeightLoader) -> (Model, Tokens),
    ) -> ModelExecutor {
        let (artifact, bounds) = test_artifact(test);
        let kv = test_cache(rt, &artifact.kv_cache, &bounds, TEST_POOL_BYTES, stand_in);
        executor_on(test, rt, tree, kv, model)
    }

    fn test_cache(
        rt: &mut FakeBridge,
        layout: &KVCacheLayout,
        bounds: &LayoutBounds,
        pool_bytes: u64,
        stand_in: bool,
    ) -> UnifiedKv {
        let planned = if stand_in {
            UnifiedKvCache::stand_in_from_layout
        } else {
            UnifiedKvCache::from_layout
        };
        let cache = planned(layout, bounds, pool_bytes).expect("the layout plans");
        cache.allocate(rt).expect("the fake arena allocates");
        UnifiedKv::new(cache)
    }

    /// The test artifact and the bounds its one-device cache is laid out
    /// for.
    pub(crate) fn test_artifact(test: &str) -> (PipelineArtifact, LayoutBounds) {
        let dir = write_artifact(&temp_artifact(test), &graphs(), &serde_json::json!({}));
        let artifact = PipelineArtifact::load(&dir).expect("the artifact loads");
        (artifact, test_bounds())
    }

    /// A one-device cache's bounds: 16 rows of up to 512 tokens.
    pub(crate) fn test_bounds() -> LayoutBounds {
        LayoutBounds {
            n_devices: 1,
            data_parallel_degree: 1,
            max_seq_len: 512,
            max_batch_size: 16,
            prefix_caching: false,
            image_row_bytes: None,
            draft_query_len: 0,
        }
    }

    /// [`executor_over`] on `kv`, a cache of [`test_artifact`]'s layout.
    fn executor_on(
        test: &str,
        rt: &mut FakeBridge,
        tree: &engine_batch::Node,
        kv: UnifiedKv,
        model: impl FnOnce(WeightLoader) -> (Model, Tokens),
    ) -> ModelExecutor {
        let plan = decoder_plan(tree);
        let inputs =
            PlannedInputSet::new(16, 0, &plan, rt, &kv, None, false).expect("bound from the plan");
        ModelExecutor::new(model(weights(test)), None, inputs, None, kv, false)
    }

    /// The artifact executor over the test artifact's decoder on `kv`, as
    /// the boot builds it on its stand-in.
    pub(crate) fn plain_executor_on(
        test: &str,
        rt: &mut FakeBridge,
        kv: UnifiedKv,
    ) -> ModelExecutor {
        let sampler = ChainSampler {
            model: ModelHandle::test_sentinel(8),
            inputs: TensorMapHandle::test_sentinel(2),
        };
        executor_on(test, rt, &paged_decoder(), kv, |weights| {
            Model::fake(ModelHandle::test_sentinel(3), Box::new(sampler), weights)
        })
    }

    /// The decoder plan [`plain_executor_on`]'s input set is bound from,
    /// which the boot's capture path reads.
    pub(crate) fn plain_decoder_plan() -> DecoderPlan {
        decoder_plan(&paged_decoder())
    }

    /// The artifact executor with the chain loaded, on a bridge that
    /// records each forward.
    fn overlapped(test: &str) -> (ModelExecutor, FakeBridge) {
        let mut rt = FakeBridge::new().with_execute_recording();
        let sampler = ChainSampler {
            model: ModelHandle::test_sentinel(8),
            inputs: TensorMapHandle::test_sentinel(2),
        };
        let mut executor = executor(test, &mut rt, |weights| {
            Model::fake(ModelHandle::test_sentinel(3), Box::new(sampler), weights)
        });
        let feed = FeedModel::load(&mut rt, "feed.mef", FeedLayout::Tokens);
        executor.overlap(&mut rt, feed, 0);
        rt.set_map_lookup("output0", TOKENS);
        (executor, rt)
    }

    /// The speculative feed at `feed.mef`, the packed build over `replicas`
    /// replicas that scatters draft scores when `scores`.
    fn packed_feed(rt: &mut FakeBridge, replicas: usize, scores: bool) -> FeedModel {
        FeedModel::load(
            rt,
            "feed.mef",
            FeedLayout::Packed {
                replicas,
                draft_scores: scores,
                signals: 0,
            },
        )
    }

    impl ModelExecutor {
        /// Swaps the speculative chain's feed for `feed`, and whether it
        /// takes mixed verify steps.
        fn refeed(&mut self, feed: FeedModel, mixed: bool) {
            let Some(Tokens::Speculative(spec)) = self.parts.as_ref().map(|p| &p.sampler) else {
                panic!("only a speculative graph's chain");
            };
            let chained = self.overlap.as_deref_mut().expect("on the chain");
            let steps = chained.spec.as_mut().expect("a speculative chain");
            if matches!(
                feed.layout(),
                FeedLayout::Packed {
                    draft_scores: true,
                    ..
                }
            ) {
                steps.outputs.draft_scores = spec.next_draft_scores().map(str::to_owned);
                steps.outputs.verify_lengths = spec.verify_lengths().map(str::to_owned);
            }
            steps.mixed_batches = mixed;
            chained.feed = feed;
        }
    }

    /// The models launched on `rt` so far, in order.
    fn executed(rt: &FakeBridge) -> Vec<Option<u32>> {
        (rt.execute_model_with_calls().into_iter())
            .map(|call| call.model_id)
            .collect()
    }

    /// Runs `batch` through `execute`, as the synchronous loop does.
    fn synchronously(
        executor: &mut ModelExecutor,
        rt: &mut FakeBridge,
        batch: ReadyBatch,
    ) -> ExecutionResult {
        engine_core::Executor::execute(executor, rt, batch)
    }

    /// A step a test commits: one the chain launched, which it retires, or
    /// one [`synchronously`] ran.
    trait Retires {
        fn retired(self, executor: &mut ModelExecutor, rt: &mut FakeBridge) -> ExecutionResult;
    }

    impl Retires for LaunchedBatch {
        fn retired(self, executor: &mut ModelExecutor, rt: &mut FakeBridge) -> ExecutionResult {
            executor.retire(rt, self).expect("the step retires")
        }
    }

    impl Retires for ExecutionResult {
        fn retired(self, _: &mut ModelExecutor, _: &mut FakeBridge) -> ExecutionResult {
            self
        }
    }

    /// A gate whose masks the scheduler already published.
    fn published(masks: engine_core::SpecBitmaskRows) -> Arc<engine_core::GrammarMaskGate> {
        let gate = Arc::new(engine_core::GrammarMaskGate::default());
        assert!(gate.publish(masks));
        gate
    }

    /// Whether `launched` launched on the overlap chain.
    fn launched_on_the_chain(launched: &LaunchedBatch) -> bool {
        ChainStep::of(launched).is_some()
    }

    /// The drafts the fake speculative graph proposes per row.
    const WIDTH: usize = 3;

    /// The artifact executor over a fused speculative-decoding graph, with
    /// its context steps on the chain when `context`, on a bridge
    /// that records each forward and allocates page-locked pads.
    fn speculative(test: &str, context: bool) -> (ModelExecutor, FakeBridge) {
        speculative_on(test, context, FakeBridge::new())
    }

    /// [`speculative`] on `rt`.
    fn speculative_on(test: &str, context: bool, rt: FakeBridge) -> (ModelExecutor, FakeBridge) {
        speculative_over(test, context, rt, &decoder_of(&spec_inputs(), false))
    }

    /// [`speculative`] over [`grammar_decoder`], with its verify steps fed on
    /// the chain, on a bridge that orders gated host tasks.
    fn grammar_speculative(test: &str) -> (ModelExecutor, FakeBridge) {
        let rt = FakeBridge::new()
            .with_completion_flags()
            .with_gated_host_tasks();
        grammar_speculative_on(test, rt)
    }

    /// [`grammar_speculative`] on `rt`.
    fn grammar_speculative_on(test: &str, rt: FakeBridge) -> (ModelExecutor, FakeBridge) {
        let (mut executor, mut rt) = speculative_over(test, true, rt, &grammar_decoder());
        let feed = packed_feed(&mut rt, 1, false);
        // The feed's kernels are loaded by its first step, so its submission
        // never waits behind a gate; the forward's may.
        rt.submits_without_gates(feed.model());
        executor.refeed(feed, false);
        (executor, rt)
    }

    /// [`speculative_on`], over the decoder whose inputs are `tree`.
    fn speculative_over(
        test: &str,
        context: bool,
        mut rt: FakeBridge,
        tree: &engine_batch::Node,
    ) -> (ModelExecutor, FakeBridge) {
        let (artifact, bounds) = test_artifact(test);
        let kv = test_cache(&mut rt, &artifact.kv_cache, &bounds, TEST_POOL_BYTES, false);
        speculative_on_cache(test, context, rt, tree, kv)
    }

    fn speculative_on_cache(
        test: &str,
        context: bool,
        rt: FakeBridge,
        tree: &engine_batch::Node,
        kv: UnifiedKv,
    ) -> (ModelExecutor, FakeBridge) {
        let mut rt = rt
            .with_execute_recording()
            .with_host_pads()
            .with_host_pad_copies();
        let mut executor = executor_on(test, &mut rt, tree, kv, |weights| {
            Model::fake_spec(
                ModelHandle::test_sentinel(3),
                SpecDecoder::fake(WIDTH),
                weights,
            )
        });
        if context {
            let feed = packed_feed(&mut rt, 1, false);
            executor.overlap_speculative(&mut rt, feed, 16, false);
        }
        (executor, rt)
    }

    /// The fake speculative graph's `spec_decode` inputs.
    fn spec_inputs() -> [serde_json::Value; 7] {
        let input = |name: &str, dtype: &str, shape: serde_json::Value, device: &str| serde_json::json!({"name": name, "dtype": dtype, "shape": shape, "device": device});
        let rows = serde_json::json!(["batch_size"]);
        [
            input(
                "draft_tokens",
                "int64",
                serde_json::json!(["batch_size", "k"]),
                "gpu:0",
            ),
            input("seed", "uint64", rows.clone(), "gpu:0"),
            input("temperature", "float32", rows.clone(), "gpu:0"),
            input("top_k", "int64", rows.clone(), "gpu:0"),
            input("max_k", "int64", serde_json::json!([]), "cpu:0"),
            input("top_p", "float32", rows, "gpu:0"),
            input("min_top_p", "float32", serde_json::json!([]), "cpu:0"),
        ]
    }

    /// The graph's outputs for a step: each row's accepted draft count (int64),
    /// its next token and the drafts it proposes (int32), row after row.
    fn serve_spec(rt: &FakeBridge, accepted: &[i64], tokens: &[i64], drafts: &[i64]) {
        let int32 = |values: &[i64]| -> Vec<u8> {
            (values.iter())
                .flat_map(|v| i32::try_from(*v).expect("an i32 token").to_ne_bytes())
                .collect()
        };
        for (name, id, dtype, num_elements, data) in [
            (
                "output0",
                9_100,
                Dtype::Int64,
                accepted.len(),
                accepted.iter().flat_map(|v| v.to_ne_bytes()).collect(),
            ),
            ("output1", 9_101, Dtype::Int32, tokens.len(), int32(tokens)),
            ("output2", 9_102, Dtype::Int32, drafts.len(), int32(drafts)),
        ] {
            rt.set_map_lookup(name, id);
            rt.set_tensor_meta(
                id,
                FakeTensorMeta {
                    dtype,
                    num_elements,
                    data,
                },
            );
        }
    }

    /// Scripts one graph output: the name the output map answers to, with
    /// the tensor's metadata and bytes.
    pub(crate) fn script(
        rt: &mut FakeBridge,
        name: &str,
        id: u32,
        dtype: Dtype,
        shape: Vec<i64>,
        data: Vec<u8>,
    ) {
        let num_elements: usize = shape
            .iter()
            .map(|&n| usize::try_from(n).expect("shape is non-negative"))
            .product();
        rt.set_map_lookup(name, id);
        rt.set_tensor_meta(
            id,
            FakeTensorMeta {
                dtype,
                num_elements,
                data,
            },
        );
        rt.set_tensor_shape(id, shape);
    }

    /// The five outputs a per-row verify's step returns for `rows` rows at
    /// width `width`, every value naming its row, as the crafted readback
    /// tests script them: the runtime names graph outputs positionally, so
    /// the map answers to `output0`..`output4` in the tree's leaf order.
    pub(crate) fn script_per_row_outputs(rt: &mut FakeBridge, rows: usize, width: usize) {
        let i64s = |values: &[i64]| {
            values
                .iter()
                .flat_map(|v| v.to_ne_bytes())
                .collect::<Vec<_>>()
        };
        let i32s = |values: &[i32]| {
            values
                .iter()
                .flat_map(|v| v.to_ne_bytes())
                .collect::<Vec<_>>()
        };
        let f32s = |values: &[f32]| {
            values
                .iter()
                .flat_map(|v| v.to_ne_bytes())
                .collect::<Vec<_>>()
        };
        let rows_i64 = i64::try_from(rows).expect("rows fit");
        let width_i64 = i64::try_from(width).expect("width fits");
        script(
            rt,
            "output0",
            9001,
            Dtype::Int64,
            vec![rows_i64],
            i64s(&vec![1; rows]),
        );
        script(
            rt,
            "output1",
            9002,
            Dtype::Int32,
            vec![rows_i64],
            i32s(
                &(0..rows)
                    .map(|row| 100 + i32::try_from(row).expect("row fits"))
                    .collect::<Vec<_>>(),
            ),
        );
        let drafts: Vec<i32> = (0..rows * width)
            .map(|i| i32::try_from(i).expect("draft fits"))
            .collect();
        script(
            rt,
            "output2",
            9003,
            Dtype::Int32,
            vec![rows_i64, width_i64],
            i32s(&drafts),
        );
        let scores: Vec<f32> = (0..rows)
            .flat_map(|row| {
                (0..width).map(move |pos| {
                    f32::from(u16::try_from(row).expect("rows fit u16"))
                        + f32::from(u16::try_from(pos).expect("width fits u16")) / 10.0
                })
            })
            .collect();
        script(
            rt,
            "output3",
            9004,
            Dtype::Float32,
            vec![rows_i64, width_i64],
            f32s(&scores),
        );
        let lengths: Vec<i32> = (0..rows)
            .map(|row| i32::try_from(row % width.max(1) + 1).expect("length fits"))
            .collect();
        script(
            rt,
            "output4",
            9005,
            Dtype::Int32,
            vec![rows_i64],
            i32s(&lengths),
        );
    }

    /// The `forward`th batch as a context step: a prompt of each request in
    /// `ids`, verifying no drafts.
    fn context_step(kv: &UnifiedKv, forward: u64, ids: &[u64]) -> ReadyBatch {
        let mut step = batch(kv, forward, ids, true);
        step.batch_id = 100 + forward;
        step.spec_plan = SpecStepPlan::Context;
        step
    }

    /// Each row's committed tokens and the drafts it proposed, once `step`
    /// retires.
    fn committed(
        executor: &mut ModelExecutor,
        rt: &mut FakeBridge,
        step: impl Retires,
    ) -> (Vec<Vec<i64>>, Vec<Vec<i64>>) {
        let result = step.retired(executor, rt);
        let tokens = (result.sampled_tokens.iter())
            .map(|row| {
                row.iter()
                    .map(|token| token.get().expect("a usable token"))
                    .collect()
            })
            .collect();
        let drafts = (result
            .spec_next_draft_tokens
            .expect("a spec step drafts")
            .iter())
        .map(|row| row.to_vec())
        .collect();
        (tokens, drafts)
    }

    /// How many gated host tasks the launches so far queued on the stream.
    fn gated_tasks(rt: &FakeBridge) -> usize {
        (rt.execution_order().iter())
            .filter(|&&tag| tag == "gated_task")
            .count()
    }

    /// The batch ids of the forwards run so far; a forward submitted
    /// without waiting records batch 0.
    fn forwards(rt: &FakeBridge) -> Vec<u64> {
        (rt.execute_model_with_calls().into_iter())
            .map(|call| call.batch_id)
            .collect()
    }

    /// The `forward`th batch: one step of each request in `ids`, a 4-token
    /// prefill of a new one or a decode of one 4 tokens in, with the KV step
    /// the cache builds for it.
    fn batch(kv: &UnifiedKv, forward: u64, ids: &[u64], prefill: bool) -> ReadyBatch {
        let (cached, query): (u32, u32) = if prefill { (0, 4) } else { (4, 1) };
        let mut batch = ReadyBatch::default();
        batch.row_offsets.push(0);
        let mut rows = Vec::new();
        for &id in ids {
            let tokens = vec![1; (cached + query) as usize];
            let cache = kv.cache();
            cache
                .admit(&KvAdmit {
                    id: RequestId(id),
                    tokens: &tokens,
                    media: &[],
                    through: cached + query,
                    replica: 0,
                    hint: None,
                })
                .expect("admit");
            cache.grow(RequestId(id), cached + query, 0).expect("grow");
            rows.push(BatchRow {
                id: RequestId(id),
                cache_len: cached,
                query_len: query,
                phase: if prefill {
                    StepPhase::Prefill
                } else {
                    StepPhase::Decode
                },
                speculative: false,
                discarded_tail: 0,
            });
            batch.sequences.push(SequenceInfo {
                id: RequestId(id),
                active_tokens: smallvec![1; query as usize],
                cached_token_count: cached as usize,
                is_prefilling: prefill,
                ..Default::default()
            });
            batch.tokens.extend(std::iter::repeat_n(1, query as usize));
            batch
                .row_offsets
                .push(u32::try_from(batch.tokens.len()).expect("small batch"));
        }
        let step = kv.cache().build_step(&BatchView {
            forward,
            rows: &rows,
            pad_to: rows.len(),
            decode_width: 1,
        });
        batch.attach_kv_steps([step], kv.bindings());
        batch
    }

    /// The second 4-token chunk of request `id`'s prompt, whose first chunk
    /// [`batch`] built: it starts where that one ends.
    fn next_chunk(kv: &UnifiedKv, forward: u64, id: u64) -> ReadyBatch {
        let id = RequestId(id);
        kv.cache().grow(id, 8, 0).expect("grow");
        let mut next = ReadyBatch::default();
        next.row_offsets.extend([0, 4]);
        next.tokens.extend([2; 4]);
        next.sequences.push(SequenceInfo {
            id,
            active_tokens: smallvec![2; 4],
            cached_token_count: 4,
            is_prefilling: true,
            ..Default::default()
        });
        let step = kv.cache().build_step(&BatchView {
            forward,
            rows: &[BatchRow {
                id,
                cache_len: 4,
                query_len: 4,
                phase: StepPhase::Prefill,
                speculative: false,
                discarded_tail: 0,
            }],
            pad_to: 1,
            decode_width: 1,
        });
        next.attach_kv_steps([step], kv.bindings());
        next
    }

    /// Each launch's sampler writes `tokens`.
    fn sample(rt: &FakeBridge, tokens: &[i64]) {
        rt.set_tensor_meta(
            TOKENS,
            FakeTensorMeta {
                dtype: Dtype::Int32,
                num_elements: tokens.len(),
                data: (tokens.iter())
                    .flat_map(|t| i32::try_from(*t).expect("an i32 token").to_ne_bytes())
                    .collect(),
            },
        );
    }

    fn retired(
        executor: &mut ModelExecutor,
        rt: &mut FakeBridge,
        step: LaunchedBatch,
    ) -> (u64, Vec<i64>) {
        let result = executor.retire(rt, step).expect("the step retires");
        let tokens = (result.sampled_tokens.iter())
            .map(|row| row[0].get().expect("a usable token"))
            .collect();
        (result.batch.sequences[0].id.0, tokens)
    }

    /// A decode step and a prefill of another request each launch on a
    /// plain chain through the decoder's own handle, without waiting on the
    /// step before, and each retires its own tokens.
    #[test]
    fn decode_and_prefill_launch_on_the_chains_and_retire_in_order() {
        let (mut executor, mut rt) = overlapped("model-executor-chains");
        sample(&rt, &[5, 6]);
        let first = executor
            .launch(&mut rt, batch(&executor.kv, 1, &[1, 2], false), None)
            .expect("the decode launches");
        assert!(launched_on_the_chain(&first));
        assert_eq!(
            executed(&rt),
            [Some(3), Some(8)],
            "the decoder, then the sampler behind it on the stream"
        );
        assert!(rt.chained_calls().is_empty(), "nothing chains");
        let prefill = batch(&executor.kv, 2, &[3], true);
        let second = executor
            .launch(&mut rt, prefill, Some(&first))
            .expect("the prefill launches");
        assert!(launched_on_the_chain(&second));
        assert_eq!(executor.overlap_launch_count(), 2);

        assert_eq!(retired(&mut executor, &mut rt, first), (1, vec![5, 6]));
        sample(&rt, &[7]);
        assert_eq!(retired(&mut executor, &mut rt, second), (3, vec![7]));
        assert_eq!(rt.synchronized_event_ids().len(), 2);
    }

    /// A prompt's next chunk launches on the plain prefill chain right behind
    /// its chunk in flight, as the scheduler requeues a continuing prompt
    /// under overlap (MXSERV-1179), and each chunk retires its own token.
    #[test]
    fn a_prompts_next_chunk_launches_behind_its_chunk_in_flight() {
        let (mut executor, mut rt) = overlapped("model-executor-next-chunk");
        let first = batch(&executor.kv, 1, &[1], true);
        sample(&rt, &[5]);
        let first = executor
            .launch(&mut rt, first, None)
            .expect("the first chunk launches");
        assert!(launched_on_the_chain(&first));

        let next = next_chunk(&executor.kv, 2, 1);
        assert!(next.shares_a_row_with(&first.batch));
        assert!(!next.shares_a_fed_row_with(&first.batch));
        let next = executor
            .launch(&mut rt, next, Some(&first))
            .expect("the next chunk launches");
        assert!(launched_on_the_chain(&next));
        assert_eq!(executor.overlap_launch_count(), 2);
        assert_eq!(retired(&mut executor, &mut rt, first), (1, vec![5]));
        sample(&rt, &[6]);
        assert_eq!(retired(&mut executor, &mut rt, next), (1, vec![6]));
    }

    /// A step waiting for its gated grammar masks launches the decoder without
    /// its sampler, which `sample_after_masks` dispatches with the published masks.
    #[test]
    fn a_late_masked_decode_samples_after_its_masks_are_published() {
        let (mut executor, mut rt) = overlapped("model-executor-late-masks");
        assert!(executor.overlap.is_some());
        let mut decode = batch(&executor.kv, 1, &[1], false);
        let late = Arc::new(engine_core::GrammarMaskGate::default());
        decode.grammar_mask_gate = Some(Arc::clone(&late));
        let mut step = executor
            .launch(&mut rt, decode, None)
            .expect("the decode launches");
        assert!(launched_on_the_chain(&step));
        assert_eq!(executed(&rt), [Some(3)], "no sampler before the masks");

        assert!(late.publish(vec![vec![Some(vec![1])]]));
        sample(&rt, &[5]);
        executor
            .sample_after_masks(&mut rt, &mut step)
            .expect("the sampler dispatches");
        assert_eq!(step.batch.sequences[0].token_mask, Some(vec![1]));
        assert_eq!(retired(&mut executor, &mut rt, step), (1, vec![5]));
    }

    /// The request path admits media only on an engine that encodes it, so a
    /// prefill or mixed step with images and no encoder is a launch error,
    /// raised before any forward is enqueued.
    #[test]
    fn an_image_step_without_an_encoder_is_a_launch_error() {
        let (mut executor, mut rt) = overlapped("model-executor-images");
        let prefill = batch(&executor.kv, 1, &[1], true);
        let mut mixed = batch(&executor.kv, 2, &[2, 3], false);
        mixed.sequences[1].is_prefilling = true;
        let mut refuses = |mut batch: ReadyBatch| {
            batch.vision = Some(engine_core::VisionBatchInputs::default());
            let err = executor
                .launch(&mut rt, batch, None)
                .expect_err("no encoder fills the images");
            assert!(err.to_string().contains("no vision encoder"), "{err}");
        };
        refuses(prefill);
        refuses(mixed);
        assert!(rt.chained_calls().is_empty());
        assert_eq!(executor.overlap_launch_count(), 0);
    }

    /// The retire claims only a step a chain launched: a handle with nothing
    /// stashed, or with a state no chain here launched, names no forward, so
    /// retiring it errs without waiting on the device.
    #[test]
    fn a_retire_errs_only_for_a_handle_with_no_launched_forward() {
        let (mut executor, mut rt) = overlapped("model-executor-retire");
        let empty = LaunchedBatch::new(batch(&executor.kv, 1, &[1], false));
        assert!(matches!(
            executor.retire(&mut rt, empty),
            Err(OverlapError(why)) if why.contains("nothing launched")
        ));
        let mut foreign = LaunchedBatch::new(batch(&executor.kv, 2, &[2], false));
        foreign.pinned_result = Some(Box::new(()));
        assert!(matches!(
            executor.retire(&mut rt, foreign),
            Err(OverlapError(why)) if why.contains("nothing launched")
        ));
        assert!(rt.synchronized_event_ids().is_empty());

        sample(&rt, &[5]);
        let decode = batch(&executor.kv, 3, &[3], false);
        let step = executor
            .launch(&mut rt, decode, None)
            .expect("the decode launches");
        assert_eq!(retired(&mut executor, &mut rt, step), (3, vec![5]));
    }

    /// The boot's prefill warmup runs an eager forward of each empty-cache
    /// widest prefill through the decoder's own handle, over at most the
    /// rows the graphs take.
    #[test]
    fn the_prefill_warmup_runs_the_decoder_eagerly() {
        let warmed = |rows: Option<usize>| {
            let (executor, mut rt) = overlapped("model-executor-warmup");
            let mut executor = executor.with_prefill_rows(rows);
            assert!(executor.warmup_prefill(&mut rt, Some(96)));
            let forwards: Vec<_> = (rt.execute_model_with_calls().into_iter())
                .map(|call| call.model_id)
                .collect();
            assert!(rt.chained_calls().is_empty());
            let shapes: Vec<_> = unified_warmup::widest_shapes(
                96,
                executor.kv.cache().derived().spec.max_seq_len as usize,
                rows.unwrap_or_else(|| unified_warmup::max_rows_per_replica(&executor.kv)),
            )
            .into_iter()
            .filter(|shape| shape.cache_len == 0)
            .collect();
            assert_eq!(forwards, vec![Some(3); shapes.len()]);
            shapes
        };
        let wide = warmed(None);
        assert!(wide.iter().any(|shape| shape.rows > 1));
        let one_row = warmed(Some(1));
        assert!(!one_row.is_empty());
        assert!(one_row.iter().all(|shape| shape.rows == 1));
        assert!(one_row.len() < wide.len());
    }

    /// The boot's decode warmup runs an eager forward of the widest batch,
    /// then of one row, through the decoder's own handle.
    #[test]
    fn the_decode_warmup_runs_the_widest_batch_then_one_row() {
        let mut rt = FakeBridge::new().with_execute_recording();
        let sampler = ChainSampler {
            model: ModelHandle::test_sentinel(8),
            inputs: TensorMapHandle::test_sentinel(2),
        };
        let mut executor = executor_over(
            "model-executor-decode-warmup",
            &mut rt,
            &paged_decoder(),
            true,
            |weights| Model::fake(ModelHandle::test_sentinel(3), Box::new(sampler), weights),
        );
        assert!(executor.warmup_decode(&mut rt));
        let forwards: Vec<_> = (rt.execute_model_with_calls().into_iter())
            .map(|call| call.model_id)
            .collect();
        assert_eq!(forwards, vec![Some(3); 2]);
        // Each forward wires the tokens, the decoder's first input, to a view
        // of its rows.
        let views = rt.create_view_at_calls();
        let rows: Vec<i64> = (rt.wire_slot_calls().into_iter())
            .filter(|wire| wire.slot_idx == 0)
            .filter_map(|wire| views.iter().find(|v| Some(v.view_id) == wire.tensor_id))
            .map(|view| view.new_shape[0])
            .collect();
        assert_eq!(rows, [16, 1]);
        assert_eq!(executor.kv.cache().stats().seated, 0);
    }

    /// A pool allocated at its final size runs the decode warmup on its null
    /// page while it warms, and skips it once it settles.
    #[test]
    fn a_warming_pool_runs_the_decode_warmup_until_it_settles() {
        let mut rt = FakeBridge::new().with_execute_recording();
        let sampler = ChainSampler {
            model: ModelHandle::test_sentinel(8),
            inputs: TensorMapHandle::test_sentinel(2),
        };
        let mut executor = executor_over(
            "model-executor-warming",
            &mut rt,
            &paged_decoder(),
            false,
            |weights| Model::fake(ModelHandle::test_sentinel(3), Box::new(sampler), weights),
        );
        assert!(!executor.warmup_decode(&mut rt));
        let kv = UnifiedKv::warming(executor.kv.cache().clone());
        executor.kv = kv.clone();
        assert!(executor.warmup_decode(&mut rt));
        assert_eq!(rt.execute_model_with_calls().len(), 2);
        assert_eq!(kv.cache().stats().seated, 0);
        kv.settle();
        assert!(!executor.warmup_decode(&mut rt));
    }

    /// A context step launches on the chain behind the step in
    /// flight: its forward is submitted without being waited on, its outputs
    /// read back behind an event, and its retire commits the tokens and
    /// drafts the synchronous step commits.
    #[test]
    fn a_context_step_launches_behind_the_step_in_flight_and_commits_as_a_synchronous_one() {
        let outputs = |rt: &FakeBridge| serve_spec(rt, &[0, 0], &[7, 8], &[1, 2, 3, 4, 5, 6]);
        let synchronous = {
            let (mut executor, mut rt) = speculative("spec-context-sync", false);
            outputs(&rt);
            let prompt = context_step(&executor.kv, 1, &[1, 2]);
            assert!(executor.overlap.is_none());
            let step = synchronously(&mut executor, &mut rt, prompt);
            assert_eq!(forwards(&rt), [101]);
            committed(&mut executor, &mut rt, step)
        };
        assert_eq!(
            synchronous,
            (vec![vec![7], vec![8]], vec![vec![1, 2, 3], vec![4, 5, 6]])
        );

        let (mut executor, mut rt) = speculative("spec-context-chain", true);
        outputs(&rt);
        let in_flight = LaunchedBatch::new(context_step(&executor.kv, 1, &[3]));
        let prompt = context_step(&executor.kv, 2, &[1, 2]);
        let step = executor
            .launch(&mut rt, prompt, Some(&in_flight))
            .expect("the context step launches");
        assert_eq!(executor.overlap_launch_count(), 1);
        assert_eq!(forwards(&rt), [0], "submitted, not run synchronously");
        assert!(rt.synchronized_event_ids().is_empty());
        assert_eq!(committed(&mut executor, &mut rt, step), synchronous);
        assert_eq!(rt.synchronized_event_ids().len(), 1);
    }

    /// A prompt's next chunk launches on the chain right behind the
    /// context step carrying its chunk, as the scheduler requeues a
    /// continuing prompt under overlap (MXSERV-1179): it is fed nothing and
    /// commits what the synchronous step would.
    #[test]
    fn a_prompts_next_context_step_launches_behind_its_chunk_in_flight() {
        let (mut executor, mut rt) = speculative("spec-context-next-chunk", true);
        assert!(executor.overlap.is_some());
        serve_spec(&rt, &[0], &[7], &[1, 2, 3]);
        let in_flight = LaunchedBatch::new(context_step(&executor.kv, 1, &[3]));
        let mut next = next_chunk(&executor.kv, 2, 3);
        next.batch_id = 102;
        next.spec_plan = SpecStepPlan::Context;
        assert!(next.shares_a_row_with(&in_flight.batch));
        let step = executor
            .launch(&mut rt, next, Some(&in_flight))
            .expect("the next chunk launches");
        assert_eq!(executor.overlap_launch_count(), 1);
        assert_eq!(forwards(&rt), [0], "submitted, not run synchronously");
        assert_eq!(
            committed(&mut executor, &mut rt, step),
            (vec![vec![7]], vec![vec![1, 2, 3]])
        );
    }

    /// An idle step joins a forward another node started, and commits no
    /// work a request on this node asked for: the counters the published
    /// acceptance figures read stay where the served steps left them.
    #[test]
    fn an_idle_step_counts_no_speculative_work() {
        let (mut executor, mut rt) = speculative("spec-idle-step", false);
        let rows = executor.kv.cache().replicas();
        serve_spec(&rt, &[1], &[9], &[1, 2, 3]);
        let mut verify = batch(&executor.kv, 1, &[1], false);
        verify.batch_id = 101;
        verify.spec_plan = SpecStepPlan::Verify { k: WIDTH };
        verify.spec_draft_tokens = Some(smallvec![smallvec![1, 2, 3]]);
        synchronously(&mut executor, &mut rt, verify);
        let served = executor
            .spec_metrics_snapshot()
            .expect("a speculative graph counts");
        assert_eq!(served.committed_batches, 1);
        assert_eq!(served.committed_rows, 1);

        serve_spec(
            &rt,
            &vec![1_i64; rows],
            &vec![9_i64; rows],
            &vec![1_i64; rows * WIDTH],
        );
        assert!(executor.idle_step(&mut rt));
        assert_eq!(executor.spec_metrics_snapshot(), Some(served));
    }

    /// A context step of decode rows only (here a width-0 choice for rows
    /// of the verify step in flight) rides the chain: its rows are fed from
    /// that step's outputs on the device, as a verify step of width 0 is, so
    /// the loop never drains that step first, and it commits what the
    /// synchronous step commits behind that step's commit.
    #[test]
    fn a_context_step_without_a_prompt_row_rides_the_chain_fed_from_the_step_in_flight() {
        let decode_only = |step: &ReadyBatch| {
            let mut next = again(step, 2, &[[0; WIDTH]; 2]);
            next.spec_plan = SpecStepPlan::Context;
            next.spec_draft_tokens = None;
            next
        };
        let synchronous = {
            let (mut executor, mut rt) = speculative("spec-context-decode-rows-sync", false);
            let first = verify_step(&executor.kv, 1, &[1, 2], &[[1, 2, 3], [4, 5, 6]]);
            serve_spec(&rt, &[0, 0], &[40, 41], &[7, 8, 9, 10, 11, 12]);
            let step = synchronously(&mut executor, &mut rt, decode_only(&first));
            committed(&mut executor, &mut rt, step)
        };

        let (mut executor, mut rt) = speculative("spec-context-decode-rows", true);
        executor.refeed(packed_feed(&mut rt, 1, false), false);
        let first = verify_step(&executor.kv, 1, &[1, 2], &[[1, 2, 3], [4, 5, 6]]);
        serve_spec(&rt, &[2, 1], &[9, 10], &[11, 12, 13, 14, 15, 16]);
        let a = executor
            .launch(&mut rt, first.clone(), None)
            .expect("launches");
        let step = decode_only(&first);
        assert!(step.shares_a_fed_row_with(&a.batch));
        let wired = rt.wire_slot_calls().len();
        serve_spec(&rt, &[0, 0], &[40, 41], &[7, 8, 9, 10, 11, 12]);
        let b = executor
            .launch(&mut rt, step, Some(&a))
            .expect("the context step launches");
        assert!(launched_on_the_chain(&b), "on the chain");
        assert_eq!(executor.overlap_launch_count(), 2);
        assert!(
            (rt.wire_slot_calls()[wired..].iter()).any(|call| call.tensor_id == Some(9_100)),
            "fed from the step in flight's accepted counts"
        );
        assert!(rt.synchronized_event_ids().is_empty(), "nothing waited");
        committed(&mut executor, &mut rt, a);
        assert_eq!(committed(&mut executor, &mut rt, b), synchronous);
    }

    /// A context step with a grammar row rides the chain without
    /// waiting for the chained step in flight, which may still read the
    /// bitmask: a host task the stream runs behind that step writes it.
    #[test]
    fn a_context_step_with_a_grammar_row_rides_the_chain_behind_the_step_in_flight() {
        let (mut executor, mut rt) = grammar_speculative("spec-context-grammar");
        serve_spec(&rt, &[1, 0], &[9, 10], &[4, 5, 6, 7, 8, 9]);
        let a = executor
            .launch(
                &mut rt,
                verify_step(&executor.kv, 1, &[1, 2], &[[1, 2, 3], [4, 5, 6]]),
                None,
            )
            .expect("launches");
        serve_spec(&rt, &[0, 0], &[7, 8], &[1, 2, 3, 4, 5, 6]);
        let mut prompt = context_step(&executor.kv, 2, &[3, 4]);
        prompt.grammar_mask_gate = Some(published(vec![vec![Some(vec![1])], vec![None]]));
        let b = executor
            .launch(&mut rt, prompt, Some(&a))
            .expect("the context step launches");
        assert!(launched_on_the_chain(&b));
        assert_eq!(executor.overlap_launch_count(), 2);
        assert!(
            rt.synchronized_event_ids().is_empty(),
            "nothing waited for the step in flight"
        );
        assert_eq!(gated_tasks(&rt), 1, "the bitmask write, behind it");
        committed(&mut executor, &mut rt, a);
        assert_eq!(rt.run_host_tasks(), 1);
        assert_eq!(
            committed(&mut executor, &mut rt, b),
            (vec![vec![7], vec![8]], vec![vec![1, 2, 3], vec![4, 5, 6]])
        );
    }

    /// With the boundary replay on, a context step that resumes a cached
    /// prompt rides the chain and stages the forward that replays
    /// the row's boundary token, as the synchronous step does: the same
    /// widened prompt row, and the same tokens and drafts committed.
    #[test]
    fn a_context_step_that_replays_a_boundary_rides_the_chain_as_it_runs_synchronously() {
        let max_prompt = decoder_plan(&decoder_of(&spec_inputs(), false))
            .input(engine_batch::Field::MaxPromptLength)
            .expect("the decoder takes the longest query");
        let run = |test: &str, chained: bool| {
            let rt = FakeBridge::new().with_scalar_recording();
            let (mut executor, mut rt) = speculative_on(test, chained, rt);
            executor.successor_replay = true;
            // The prompt's first chunk is in the cache; its last token is
            // the boundary the next chunk replays.
            drop(batch(&executor.kv, 1, &[1], true));
            let mut next = next_chunk(&executor.kv, 2, 1);
            next.batch_id = 102;
            next.spec_plan = SpecStepPlan::Context;
            next.sequences[0].prefill_replay_token = Some(1);
            serve_spec(&rt, &[0], &[7], &[1, 2, 3]);
            let (launched, ran) = if chained {
                let launched = executor.launch(&mut rt, next, None).expect("launches");
                assert!(launched_on_the_chain(&launched));
                (Some(launched), None)
            } else {
                (None, Some(synchronously(&mut executor, &mut rt, next)))
            };
            let (_, bytes) = (rt.wire_scalar_slot_values().into_iter().rev())
                .find(|(slot, _)| *slot == max_prompt)
                .expect("the step stages its longest query");
            let longest = u32::from_le_bytes(bytes[..4].try_into().expect("a u32"));
            let committed = match launched {
                Some(launched) => committed(&mut executor, &mut rt, launched),
                None => committed(&mut executor, &mut rt, ran.expect("ran synchronously")),
            };
            (committed, longest)
        };
        let synchronous = run("spec-context-replay-sync", false);
        assert_eq!(synchronous.1, 5, "the chunk and its boundary token");
        assert_eq!(run("spec-context-replay-chain", true), synchronous);
    }

    /// Setting the chain up runs no forward on the sized pool, so no eager
    /// workspace is left for graph capture to find on the memory manager's
    /// stream frees.
    #[test]
    fn setting_up_the_context_chain_runs_no_forward() {
        let (mut executor, mut rt) = speculative("spec-context-room", false);
        let forwards = rt.execute_model_with_calls().len();
        let feed = packed_feed(&mut rt, 1, false);
        executor.overlap_speculative(&mut rt, feed, 16, false);
        assert_eq!(rt.execute_model_with_calls().len(), forwards);
        assert!(executor.spec_steps().is_some(), "on the chain");
    }

    /// A context step behind a step in flight, with or without grammar rows,
    /// never syncs the devices, however little the free figure shows: the
    /// boot left the eager room free, and the launch reads no memory figure.
    #[test]
    fn a_context_step_behind_a_step_in_flight_never_syncs() {
        let (mut executor, mut rt) = speculative("spec-context-gate", true);
        serve_spec(&rt, &[0, 0], &[7, 8], &[1, 2, 3, 4, 5, 6]);
        let in_flight = LaunchedBatch::new(context_step(&executor.kv, 1, &[3]));
        for (forward, grammar, free) in [
            (2, false, 60 << 30),
            (3, false, 256 << 20),
            (4, true, 60 << 30),
            (5, true, 256 << 20),
        ] {
            rt.set_device_memory(vec![(80 << 30, free)]);
            let mut prompt = context_step(&executor.kv, forward, &[2 * forward, 2 * forward + 1]);
            if grammar {
                prompt.grammar_mask_gate = Some(published(vec![vec![Some(vec![1])], vec![None]]));
            }
            let before = rt.synchronize_devices_calls();
            let step = executor
                .launch(&mut rt, prompt, Some(&in_flight))
                .expect("the context step launches");
            assert!(launched_on_the_chain(&step), "on the chain");
            assert_eq!(rt.synchronize_devices_calls(), before, "{grammar} {free}");
            committed(&mut executor, &mut rt, step);
        }
    }

    /// The runner that captures the test artifact's verify steps over `kv`.
    fn verify_capture_runner(test: &str, kv: &UnifiedKv) -> CaptureRunner {
        verify_capture_runner_widths(test, kv, &[WIDTH])
    }

    /// [`verify_capture_runner`] capturing `widths` instead of `WIDTH` alone.
    fn verify_capture_runner_widths(test: &str, kv: &UnifiedKv, widths: &[usize]) -> CaptureRunner {
        let (artifact, _) = test_artifact(test);
        test_capture_runner(&artifact.kv_cache, kv, widths, 16, 512)
    }

    fn test_capture_runner(
        layout: &KVCacheLayout,
        kv: &UnifiedKv,
        widths: &[usize],
        max_rows: usize,
        max_cache_length: usize,
    ) -> CaptureRunner {
        let cache = kv.cache();
        let tree = engine_kv::KvTree::new(layout, cache.attention().expect("an attention cache"))
            .expect("the tree builds");
        CaptureRunner::new(tree, 1, max_rows, widths.to_vec(), None, max_cache_length)
    }

    /// A claim above the device's max single allocation is held in chunks of
    /// that cap: one allocation could never hold it. Without a cap the claim
    /// is one allocation, as on CUDA.
    #[test]
    fn headroom_above_the_max_single_allocation_is_held_in_chunks() {
        let mut rt = FakeBridge::new().with_reservable_devices(&[0]);
        rt.set_max_single_allocation_bytes(&[4 << 30]);
        let claim = 10 << 30;
        let held = forward::claim_device_headroom_chunked(&mut rt, claim, 0);
        assert_eq!(held.expect("held").len(), 3, "4, 4 and 2 GiB");
        rt.set_max_single_allocation_bytes(&[]);
        let held = forward::claim_device_headroom_chunked(&mut rt, claim, 0);
        assert_eq!(held.expect("held").len(), 1);
    }

    /// Decode capture under the chain must leave the eager room free on
    /// every device, and fails the boot naming --device-memory-utilization
    /// when it did not. A context step behind a step in flight then launches
    /// without a sync, with only the room free.
    #[test]
    fn decode_capture_under_the_context_chain_holds_the_room() {
        const GIB: usize = 1 << 30;
        let geometry = "spec-capture-room-geometry";
        // The peak plus the ledger's 1 GiB margin.
        let room = 2 * GIB;
        for reservable in [false, true] {
            let rt = FakeBridge::new()
                .with_graph_recording()
                .with_reservable_devices(&[0][..usize::from(reservable)]);
            let (mut executor, mut rt) = speculative_on("spec-capture-room", true, rt);
            serve_spec(&rt, &[0, 0], &[7, 8], &[1, 2, 3, 4, 5, 6]);
            rt.set_alloc_stats(engine_core::test_util::FakeAllocStats::new(&[GIB as u64]));
            rt.set_device_memory(vec![(80 * GIB, 10 * GIB)]);
            let captured = executor.capture_decode(
                &mut rt,
                verify_capture_runner(geometry, &executor.kv),
                &[room],
                false,
                true,
            );
            if !reservable {
                let why = captured.expect_err("the room is not free after capture");
                assert!(
                    why.contains("2048 MiB") && why.contains("--device-memory-utilization"),
                    "{why}"
                );
                continue;
            }
            captured.expect("every verify step captures");
            assert!(executor.graph_captured_count() > 0);
            let in_flight = LaunchedBatch::new(context_step(&executor.kv, 1, &[3]));
            rt.set_device_memory(vec![(80 * GIB, room)]);
            let prompt = context_step(&executor.kv, 2, &[4, 5]);
            let before = rt.synchronize_devices_calls();
            let step = executor
                .launch(&mut rt, prompt, Some(&in_flight))
                .expect("the context step launches");
            assert_eq!(rt.synchronize_devices_calls(), before);
            committed(&mut executor, &mut rt, step);
        }
    }

    /// A boot that measures capture's allocations around `capture_decode`
    /// and checks the eager room itself later (`vmm_grow`) has capture claim
    /// no room after it: the claim would count as capture's in that
    /// measurement. The boot checks the room once the pool is backed.
    #[test]
    fn decode_capture_without_the_room_check_claims_no_room() {
        const GIB: usize = 1 << 30;
        for check_room in [true, false] {
            // A device that can hold no room: only the check can fail.
            let rt = FakeBridge::new()
                .with_graph_recording()
                .with_reservable_devices(&[]);
            let (mut executor, mut rt) = speculative_on("spec-capture-no-check", true, rt);
            serve_spec(&rt, &[0, 0], &[7, 8], &[1, 2, 3, 4, 5, 6]);
            let captured = executor.capture_decode(
                &mut rt,
                verify_capture_runner("spec-capture-no-check-geometry", &executor.kv),
                &[2 * GIB],
                false,
                check_room,
            );
            if check_room {
                let why = captured.expect_err("the check claims the room");
                assert!(why.contains("2048 MiB"), "{why}");
            } else {
                assert_eq!(captured.expect("no room is claimed"), vec![2 * GIB]);
                assert!(executor.graph_captured_count() > 0);
            }
        }
    }

    fn timing_layout() -> KVCacheLayout {
        KVCacheLayout {
            page_size: 128,
            caches: vec![KVCache::Mha(test_support::mha("", 1))],
        }
    }

    fn timing_speculative(
        test: &str,
        context: bool,
        mut rt: FakeBridge,
    ) -> (ModelExecutor, FakeBridge) {
        let kv = test_cache(&mut rt, &timing_layout(), &test_bounds(), 8 << 20, false);
        let mut groups = decoder_groups(&spec_inputs(), false);
        groups[1]["children"][0][0]["shape"][2] = 1.into();
        let tree = serde_json::from_value(groups).expect("the timing decoder's inputs");
        speculative_on_cache(test, context, rt, &tree, kv)
    }

    const TIMING_CAPTURE_LENGTH: usize = 32;

    fn timing_capture_runner(kv: &UnifiedKv, widths: &[usize], rows: usize) -> CaptureRunner {
        test_capture_runner(&timing_layout(), kv, widths, rows, TIMING_CAPTURE_LENGTH)
    }

    fn sweep_capture_runner(kv: &UnifiedKv) -> CaptureRunner {
        test_capture_runner(&timing_layout(), kv, &[1, 3, 7], 2, 512).with_floor(2, vec![7])
    }

    /// The timing sweep runs at the end of warmup — after capture, before the
    /// boot returns — over the captured grid, with the real closure wired:
    /// every entry the lifted skip rules leave uncovered replays its
    /// captured graph at its cost length, warmup's captures all before the
    /// sweep's replays, and no eager model execution anywhere (a miss would
    /// record `None`, never fall back to one).
    #[test]
    fn the_sweep_runs_at_the_end_of_warmup_over_the_captured_grid() {
        let rt = FakeBridge::new()
            .with_execute_recording()
            .with_graph_recording();
        let (mut executor, mut rt) = timing_speculative("sweep-at-end-of-warmup", false, rt);
        executor
            .capture_decode(
                &mut rt,
                sweep_capture_runner(&executor.kv),
                &[],
                false,
                true,
            )
            .expect("every verify step captures");
        // The outputs the sweep's readback reads, as a served step's finish does.
        serve_spec(&rt, &[2], &[9], &[11, 12, 13]);
        // Clamps the context to 400, not the boot's 8192, to exercise the
        // cost-length clamp.
        let sweep = VerifyCostSweep {
            adaptive: true,
            floor: 2,
            cost_context_length: 400,
            max_seq_len: 512,
            plan_max_seq_len: 512,
            timing_reserve: 14,
        };
        let copies_before = rt.copy_tensor_to_host_calls();
        let costs = executor.sweep_verify_costs(&mut rt, &sweep);

        // Warmup's four captures, then one warmup and three timed replays per
        // at-floor (width, rows) pair at its cost length.
        let calls = rt.graph_calls();
        let captures = calls.iter().filter(|(op, _)| *op == "capture").count();
        let replays = calls.iter().filter(|(op, _)| *op == "replay").count();
        assert_eq!(captures, 4, "one capture per key of the plan");
        assert_eq!(
            replays, 12,
            "one warmup and three timed replays per uncovered entry"
        );

        // The readback wiring decided: the fake names no scores or
        // lengths, so each replay's readback alone copies three outputs.
        assert!(
            rt.copy_tensor_to_host_calls() - copies_before >= 3 * replays,
            "the sweep's replays read their outputs back through the \
             SpecForward readback"
        );
        let last_capture = calls
            .iter()
            .rposition(|(op, _)| *op == "capture")
            .expect("warmup captured");
        let first_replay = calls
            .iter()
            .position(|(op, _)| *op == "replay")
            .expect("the sweep replayed");
        assert!(
            last_capture < first_replay,
            "the sweep runs after capture, at the end of warmup"
        );

        // Three at-floor pairs time at the 400 clamp; the below-floor pair is
        // recorded untimed, never a silent gap.
        let expected = [
            (1, 2, 400, true),
            (3, 2, 400, true),
            (7, 1, 1, false),
            (7, 2, 400, true),
        ];
        assert_eq!(costs.len(), expected.len());
        for (cost, &(width, rows, cache_length, timed)) in costs.iter().zip(&expected) {
            assert_eq!(
                (cost.width, cost.rows, cost.cache_length),
                (width, rows, cache_length),
                "one entry per (width, rows), the longest timed length winning"
            );
            assert_eq!(
                cost.step_time_s.is_some(),
                timed,
                "the entry is timed exactly when a replay ran"
            );
        }
        // The sweep replays captured graphs only, never the eager fallback.
        assert!(
            rt.execute_model_with_calls().is_empty(),
            "the sweep runs no eager model execution"
        );
    }

    /// An artifact without the ladder keys runs no sweep through the real
    /// wiring: the boot still captures its grid, the boot-derived knobs say
    /// no ladder, and the sweep at the end of warmup replays nothing and
    /// records no table.
    #[test]
    fn a_ladderless_artifact_runs_no_sweep_at_the_end_of_warmup() {
        let rt = FakeBridge::new()
            .with_execute_recording()
            .with_graph_recording();
        let (mut executor, mut rt) = timing_speculative("sweep-ladderless", false, rt);
        executor
            .capture_decode(
                &mut rt,
                timing_capture_runner(&executor.kv, &[WIDTH], 1),
                &[],
                false,
                true,
            )
            .expect("every verify step captures");
        let dir = write_artifact(
            &temp_artifact("sweep-ladderless-artifact"),
            &graphs(),
            &serde_json::json!({}),
        );
        let artifact = PipelineArtifact::load(&dir).expect("the artifact loads");
        let sweep = crate::artifact::boot::verify_cost_sweep(
            &artifact.engine_config,
            &engine_core::config::Speculation::default(),
            executor.kv.cache(),
            artifact.engine_config.max_length,
            &crate::artifact::boot::default_test_settings(),
        );
        assert!(!sweep.adaptive, "the artifact records no ladder");

        let costs = executor.sweep_verify_costs(&mut rt, &sweep);
        assert!(costs.is_empty(), "no table: the sweep never ran");
        assert!(
            rt.graph_calls().iter().all(|(op, _)| *op != "replay"),
            "zero replays through the real closure"
        );
        assert!(
            rt.execute_model_with_calls().is_empty(),
            "no eager model execution either"
        );
    }

    /// The boot's sweep path, on the helper the boot itself runs rather than
    /// a hand-copied sequence: the helper's sweep leaves its result in the
    /// override's storage, and the override is what the driver's seam hands
    /// the scheduler's controller.
    #[test]
    fn the_boot_sweep_path_leaves_its_cost_table_in_the_overrides_storage() {
        let rt = FakeBridge::new()
            .with_execute_recording()
            .with_graph_recording();
        let (mut executor, mut rt) = timing_speculative("call-site-closure", false, rt);
        executor
            .capture_decode(
                &mut rt,
                sweep_capture_runner(&executor.kv),
                &[],
                false,
                true,
            )
            .expect("every verify step captures");
        serve_spec(&rt, &[2], &[9], &[11, 12, 13]);

        // The boot's exact knobs, derived from a ladder artifact whose grid the runner
        // captured, handed to the boot's own sweep path.
        let mut ladder = crate::artifact::test_fixtures::artifact(1, 2, 512);
        let spec = ladder
            .engine_config
            .speculative
            .as_mut()
            .expect("speculative");
        spec.verify_widths = vec![1, 3, 7];
        spec.adaptive_verify_widths = Some(vec![1, 3, 7]);
        spec.adaptive_verify_min_batch_size = Some(2);
        let speculation = engine_core::config::Speculation {
            enabled: true,
            k: 7,
            block_reach: 8,
            ..engine_core::config::Speculation::default()
        };
        let cache = executor.kv.cache().clone();
        let costs: std::cell::RefCell<Vec<CapturedVerifyCost>> =
            std::cell::RefCell::new(Vec::new());
        let logs = engine_core::test_logs::captured_logs(tracing::Level::WARN, || {
            *costs.borrow_mut() = crate::artifact::boot::run_verify_cost_sweep(
                &ladder.engine_config,
                &speculation,
                &cache,
                ladder.engine_config.max_length,
                &crate::artifact::boot::default_test_settings(),
                &mut executor,
                &mut rt,
            );
        });
        let costs = costs.into_inner();
        assert_eq!(
            engine_core::Executor::facts(&executor).captured_verify_costs,
            costs,
            "the sweep's result sits in the override's storage"
        );
        // The table the scheduler narrows by: the three pairs at the floor timed at
        // the clamped default context, the below-floor pair untimed but recorded.
        let expected = [
            (1, 2, 496, true),
            (3, 2, 496, true),
            (7, 1, 1, false),
            (7, 2, 496, true),
        ];
        assert_eq!(costs.len(), expected.len());
        for (cost, &(width, rows, cache_length, timed)) in costs.iter().zip(&expected) {
            assert_eq!(
                (cost.width, cost.rows, cost.cache_length),
                (width, rows, cache_length),
                "one entry per (width, rows), the longest timed length winning"
            );
            assert_eq!(
                cost.step_time_s.is_some(),
                timed,
                "the entry is timed exactly when a replay ran"
            );
        }
        // Zero-eager proof for the whole composition: the sweep replays captured graphs
        // only.
        assert!(
            rt.execute_model_with_calls().is_empty(),
            "the wired boot path runs no eager model execution"
        );
        // The untimed-widths log stays silent as every narrow width is timed; the
        // untimed-warning clone covers the gap.
        assert!(!logs.contains("no boot replay timed"), "{logs}");
    }

    /// The miss probe runs only on a step the replay missed: a served step
    /// probes nothing, a missed step probes once, at its fallback.
    #[test]
    fn the_miss_probe_runs_only_on_a_missed_step() {
        let rt = FakeBridge::new().with_graph_recording();
        let (mut executor, mut rt) = timing_speculative("miss-probe-lazy", false, rt);
        executor
            .capture_decode(
                &mut rt,
                sweep_capture_runner(&executor.kv),
                &[],
                false,
                true,
            )
            .expect("every verify step captures");
        let probes =
            |executor: &ModelExecutor| executor.capture.as_ref().expect("captured").miss_probes();
        // A served step: its shape's graph replays, and the probe never runs.
        serve_spec(&rt, &[2, 2], &[9, 10], &[11, 12, 13, 14, 15, 16]);
        executor.execute(
            &mut rt,
            verify_step(&executor.kv, 1, &[1, 2], &[[1, 2, 3], [4, 5, 6]]),
        );
        assert_eq!(probes(&executor), 0, "a served step probes nothing");
        // A missed step: no captured graph serves its shape, and the probe
        // runs once.
        serve_spec(&rt, &[2], &[9], &[11, 12, 13]);
        executor.execute(&mut rt, verify_step(&executor.kv, 2, &[3], &[[1, 2, 3]]));
        assert_eq!(probes(&executor), 1, "a missed step probes once");
    }

    /// A width-0 step, the per-row cap's below-floor serve, a decode row
    /// advancing one token with no drafts to verify, runs the eager
    /// forward without the miss warn: no captured graph holds width 0, but
    /// the serve is deliberate, so the tripwire skips it and the probe
    /// never runs.
    #[test]
    fn a_width_zero_step_runs_eager_without_the_miss_warn() {
        let rt = FakeBridge::new()
            .with_graph_recording()
            .with_execute_recording();
        let (mut executor, mut rt) = timing_speculative("width-zero-eager", false, rt);
        executor
            .capture_decode(
                &mut rt,
                sweep_capture_runner(&executor.kv),
                &[],
                false,
                true,
            )
            .expect("every verify step captures");
        let probes =
            |executor: &ModelExecutor| executor.capture.as_ref().expect("captured").miss_probes();
        serve_spec(&rt, &[2], &[9], &[11, 12, 13]);
        // Crafted by hand: below the floor the scheduler serves K or 0, so the executor
        // sees one decode row at width 0 only because the test builds the step.
        let mut context = verify_step(&executor.kv, 1, &[1], &[[1, 2, 3]]);
        context.spec_plan = SpecStepPlan::Context;
        context.spec_draft_tokens = None;
        let logs = engine_core::test_logs::captured_logs(tracing::Level::WARN, || {
            let _ = executor.execute(&mut rt, context);
        });
        assert!(
            !logs.contains("no captured graph serves this decode step's shape"),
            "the deliberate width-0 serve is not a miss: {logs}"
        );
        assert_eq!(probes(&executor), 0, "a width-0 step probes nothing");
        assert_eq!(
            rt.execute_model_with_calls().len(),
            1,
            "the width-0 step runs the eager forward"
        );
    }

    /// Below the ladder's floor a narrowed width no captured graph serves
    /// runs the eager forward, warns on every step that misses, and
    /// commits the tokens the same step runs without capture.
    #[test]
    fn a_below_floor_narrowed_step_runs_eager_and_warns_every_step() {
        let rt = FakeBridge::new()
            .with_graph_recording()
            .with_execute_recording();
        let (mut executor, mut rt) = timing_speculative("below-floor-eager", false, rt);
        executor
            .capture_decode(
                &mut rt,
                sweep_capture_runner(&executor.kv),
                &[],
                false,
                true,
            )
            .expect("every verify step captures");
        serve_spec(&rt, &[2], &[9], &[11, 12, 13]);
        // Crafted by hand to reach the eager fallback: below the floor the scheduler serves
        // K or 0, so a width-3 row has no graph only because the test builds the step.
        let (first, second, third) = (
            verify_step(&executor.kv, 1, &[1], &[[1, 2, 3]]),
            verify_step(&executor.kv, 2, &[2], &[[1, 2, 3]]),
            verify_step(&executor.kv, 3, &[3], &[[1, 2, 3]]),
        );
        let mut missed = None;
        let logs = engine_core::test_logs::captured_logs(tracing::Level::WARN, || {
            missed = Some(executor.execute(&mut rt, first.clone()));
            let _ = executor.execute(&mut rt, second.clone());
        });
        // The fallback warns on every missing step until the next construct re-chooses from
        // the surviving rows.
        assert_eq!(
            logs.matches("no captured graph serves this decode step's shape")
                .count(),
            2,
            "every missed step warns"
        );
        // Both steps ran the eager forward.
        assert_eq!(rt.execute_model_with_calls().len(), 2);
        // The eager fallback commits the tokens the same step runs without
        // capture.
        executor.capture = None;
        let eager = executor.execute(&mut rt, third);
        let tokens = |result: &ExecutionResult| {
            result
                .sampled_tokens
                .iter()
                .map(|row| {
                    row.iter()
                        .map(|token| token.get().expect("a usable token"))
                        .collect::<Vec<i64>>()
                })
                .collect::<Vec<Vec<i64>>>()
        };
        assert_eq!(
            tokens(missed.as_ref().expect("the missed step ran")),
            tokens(&eager),
            "the fallback commits the eager tokens"
        );
    }

    /// A verify step of the requests `ids` verifying `drafts`.
    pub(crate) fn verify_step(
        kv: &UnifiedKv,
        forward: u64,
        ids: &[u64],
        drafts: &[[i64; WIDTH]],
    ) -> ReadyBatch {
        let mut step = batch(kv, forward, ids, false);
        step.batch_id = 100 + forward;
        step.spec_plan = SpecStepPlan::Verify { k: WIDTH };
        step.spec_draft_tokens = Some(
            drafts
                .iter()
                .map(|row| row.iter().copied().collect())
                .collect(),
        );
        step
    }

    /// `step` as the next forward, verifying `drafts`.
    fn again(step: &ReadyBatch, forward: u64, drafts: &[[i64; WIDTH]]) -> ReadyBatch {
        let mut next = step.clone();
        next.batch_id = 100 + forward;
        next.spec_draft_tokens = Some(
            drafts
                .iter()
                .map(|row| row.iter().copied().collect())
                .collect(),
        );
        next
    }

    /// A verify step launched behind a verify step in flight rides the chain
    /// fed from it, and commits what the synchronous path commits: the
    /// drafts it verified are the ones the step before it proposed, not the
    /// placeholders the host staged.
    #[test]
    fn a_verify_step_behind_a_verify_step_commits_as_the_synchronous_path_does() {
        // The engine loop runs launches on a 16 MiB stack; a debug launch
        // outgrows a test thread's default 2 MiB.
        std::thread::Builder::new()
            .stack_size(16 << 20)
            .spawn(verify_behind_a_verify_step)
            .unwrap()
            .join()
            .unwrap();
    }

    /// The body of [`a_verify_step_behind_a_verify_step_commits_as_the_synchronous_path_does`].
    fn verify_behind_a_verify_step() {
        let first_drafts = [[1, 2, 3], [4, 5, 6]];
        let proposed = [[11, 12, 13], [14, 15, 16]];
        let first_out =
            |rt: &FakeBridge| serve_spec(rt, &[2, 1], &[9, 10], &[11, 12, 13, 14, 15, 16]);
        let second_out =
            |rt: &FakeBridge| serve_spec(rt, &[3, 0], &[20, 21], &[31, 32, 33, 34, 35, 36]);

        let synchronous = {
            let (mut executor, mut rt) = speculative("spec-verify-chain-sync", true);
            first_out(&rt);
            let first_batch = verify_step(&executor.kv, 1, &[1, 2], &first_drafts);
            let a = executor
                .launch(&mut rt, first_batch.clone(), None)
                .expect("runs");
            let a = committed(&mut executor, &mut rt, a);
            second_out(&rt);
            let b = executor
                .launch(&mut rt, again(&first_batch, 2, &proposed), None)
                .expect("runs");
            (a, committed(&mut executor, &mut rt, b))
        };
        assert_eq!(
            synchronous.0,
            (
                vec![vec![1, 2, 9], vec![4, 10]],
                vec![vec![11, 12, 13], vec![14, 15, 16]]
            )
        );
        assert_eq!(synchronous.1.0, vec![vec![11, 12, 13, 20], vec![21]]);

        let (mut executor, mut rt) = speculative("spec-verify-chain", true);
        executor.refeed(packed_feed(&mut rt, 1, false), false);
        assert!(executor.overlap.is_some());
        first_out(&rt);
        let first_batch = verify_step(&executor.kv, 1, &[1, 2], &first_drafts);
        let a = executor
            .launch(&mut rt, first_batch.clone(), None)
            .expect("launches");
        second_out(&rt);
        // The host has not seen the first step's drafts: it stages zeros.
        let b = executor
            .launch(&mut rt, again(&first_batch, 2, &[[0; WIDTH]; 2]), Some(&a))
            .expect("launches");
        assert_eq!(executor.overlap_launch_count(), 2);
        assert_eq!(
            forwards(&rt),
            [0, 0, 0],
            "feed and both forwards were submitted, not run"
        );
        let a = committed(&mut executor, &mut rt, a);
        let b = committed(&mut executor, &mut rt, b);
        assert_eq!((a, b), synchronous);
    }

    /// A data-parallel feed launches a verify step whose batch carries
    /// replica bounds for its replica count. The scheduler stamps them on
    /// every data-parallel batch, so a batch without them is a broken
    /// invariant: its launch fails rather than running synchronously.
    #[test]
    fn a_data_parallel_feed_fails_a_verify_step_not_split_for_its_replicas() {
        let (mut executor, mut rt) = speculative("spec-verify-chain-dp", true);
        let feed = packed_feed(&mut rt, 2, false);
        executor.refeed(feed, false);
        let batch = verify_step(&executor.kv, 1, &[1, 2], &[[1, 2, 3], [4, 5, 6]]);
        let split = |splits: &[usize]| ReadyBatch {
            data_parallel_splits: splits.iter().copied().collect(),
            ..batch.clone()
        };
        let context = executor.spec_steps().expect("on the chain");
        let feed = (executor.overlap.as_deref())
            .map(|chained| &chained.feed)
            .expect("the feed");
        let unfeedable = |batch: &ReadyBatch| {
            assert!(executor.takes_verify_step(batch));
            ModelExecutor::unfeedable_verify_step(context, feed, batch)
        };
        assert_eq!(unfeedable(&split(&[0, 1, 2])), None);
        assert_eq!(unfeedable(&split(&[0, 0, 2])), None, "an empty replica");
        assert!(unfeedable(&batch).is_some(), "no replica bounds");
        assert!(
            unfeedable(&split(&[0, 2])).is_some(),
            "another replica count"
        );
        let err = executor
            .launch(&mut rt, batch, None)
            .expect_err("a batch without bounds fails its launch");
        assert!(err.to_string().contains("2 replicas"), "{err}");
        assert_eq!(executor.overlap_launch_count(), 0);
        assert!(forwards(&rt).is_empty(), "nothing ran synchronously");
    }

    /// A one-replica artifact's feed takes replica bounds too, while the
    /// scheduler stamps no splits on a one-replica batch: an unsplit verify
    /// step still rides the chain, fed from the one in flight, and commits
    /// what the synchronous path commits.
    #[test]
    fn a_one_replica_feed_takes_unsplit_verify_steps_on_the_chain() {
        let (mut executor, mut rt) = speculative("spec-verify-chain-dp1", true);
        let feed = packed_feed(&mut rt, 1, false);
        executor.refeed(feed, false);
        serve_spec(&rt, &[2, 1], &[9, 10], &[11, 12, 13, 14, 15, 16]);
        let first = verify_step(&executor.kv, 1, &[1, 2], &[[1, 2, 3], [4, 5, 6]]);
        assert!(first.data_parallel_splits.is_empty());
        assert!(executor.takes_verify_step(&first));
        let a = executor
            .launch(&mut rt, first.clone(), None)
            .expect("launches");
        serve_spec(&rt, &[3, 0], &[20, 21], &[31, 32, 33, 34, 35, 36]);
        let b = executor
            .launch(&mut rt, again(&first, 2, &[[0; WIDTH]; 2]), Some(&a))
            .expect("launches");
        assert_eq!(executor.overlap_launch_count(), 2, "both ride the chain");
        committed(&mut executor, &mut rt, a);
        assert_eq!(
            committed(&mut executor, &mut rt, b).0,
            vec![vec![11, 12, 13, 20], vec![21]]
        );
    }

    /// The plan of a per-row verify's fused graph: the plain spec group
    /// plus the score pair its rows rank by — the previous step's draft
    /// scores and the calibrator's coefficients — and the output tree that
    /// returns the confidence outputs beside the three every fused graph
    /// returns.
    fn per_row_decoder_plan() -> DecoderPlan {
        let k = WIDTH;
        let mut children = spec_inputs().to_vec();
        children.push(serde_json::json!(
            {"name": "draft_scores", "dtype": "float32", "shape": ["batch_size", k],
             "device": "gpu:0"}
        ));
        children.push(serde_json::json!(
            {"name": "draft_score_coeffs", "dtype": "float32", "shape": [k + 1],
             "device": "gpu:0"}
        ));
        let tree = decoder_of(&children, false);
        let outputs: engine_batch::Node = serde_json::from_value(serde_json::json!([
            {"name": "spec", "kind": "spec_decode_outputs", "children": [
                {"name": "num_accepted", "dtype": "int64", "shape": ["batch_size"],
                 "device": "gpu:0"},
                {"name": "next_tokens", "dtype": "int64", "shape": ["batch_size"],
                 "device": "gpu:0"},
                {"name": "next_draft_tokens", "dtype": "int64", "shape": ["batch_size", k],
                 "device": "gpu:0"},
                {"name": "next_draft_scores", "dtype": "float32", "shape": ["batch_size", k],
                 "device": "gpu:0"},
                {"name": "verify_lengths", "dtype": "int32", "shape": ["batch_size"],
                 "device": "gpu:0"},
            ]},
        ]))
        .expect("the per-row output tree");
        DecoderPlan::gathering(
            &tree,
            Some(&outputs),
            &dims(&tree),
            &Resources {
                data_parallel_degree: 1,
                n_devices: 1,
                compute: engine_batch::Compute::Gpus,
            },
            Some(LogitRows::Last),
        )
        .expect("plan the per-row decoder")
    }

    /// The artifact executor over a per-row verify's fused graph, with its
    /// context steps on the chain and its verify steps fed by the per-row
    /// `_scores` build — the boot a paired per-row+overlap export produces.
    fn per_row_speculative(test: &str) -> (ModelExecutor, FakeBridge) {
        let mut spec = test_support::speculative("greedy", "argmax");
        spec["per_row_verify"] = true.into();
        let (executor, rt, _) = per_row_spec_over(test, spec);
        (executor, rt)
    }

    /// [`per_row_speculative`] over `spec`'s sidecar section.
    fn per_row_spec_over(
        test: &str,
        spec: serde_json::Value,
    ) -> (ModelExecutor, FakeBridge, PipelineArtifact) {
        let mut rt = FakeBridge::new()
            .with_execute_recording()
            .with_host_pads()
            .with_host_pad_copies();
        let mut engine_config = test_support::engine_config();
        engine_config["speculative"] = spec;
        let dir = write_artifact(
            &temp_artifact(test),
            &[("spec_decoder", b"spec mef" as &[u8])],
            &serde_json::json!({"engine_config": engine_config}),
        );
        let artifact = PipelineArtifact::load(&dir).expect("the artifact loads");
        let plan = per_row_decoder_plan();
        let bounds = LayoutBounds {
            n_devices: 1,
            data_parallel_degree: 1,
            max_seq_len: 512,
            max_batch_size: 16,
            prefix_caching: false,
            image_row_bytes: None,
            draft_query_len: 0,
        };
        let cache = UnifiedKvCache::from_layout(&artifact.kv_cache, &bounds, 256 << 20)
            .expect("the layout plans");
        cache.allocate(&mut rt).expect("the fake arena allocates");
        let kv = UnifiedKv::new(cache);
        let inputs = PlannedInputSet::new(16, 0, &plan, &mut rt, &kv, None, false)
            .expect("bound from the plan");
        let decoder = SpecDecoder::new(artifact.decoder(), &plan).expect("the per-row decoder");
        let mut executor = ModelExecutor::new(
            Model::fake_spec(ModelHandle::test_sentinel(3), decoder, weights(test)),
            None,
            inputs,
            None,
            kv,
            false,
        );
        let feed = packed_feed(&mut rt, 1, true);
        executor.overlap_speculative(&mut rt, feed, 16, false);
        (executor, rt, artifact)
    }

    /// The per-row graph's outputs for a step: the three every fused graph
    /// returns, beside the confidence outputs its rows rank by — the next
    /// drafts' scores and each row's verified length — at sentinel ids
    /// `base` to `base + 4`. The runtime names graph outputs positionally,
    /// so the map answers to `output0`..`output4` in the tree's leaf order.
    fn serve_per_row_spec(
        rt: &FakeBridge,
        base: u32,
        accepted: &[i64],
        tokens: &[i64],
        drafts: &[i64],
        scores: &[f32],
        lengths: &[i64],
    ) {
        let i64s =
            |values: &[i64]| -> Vec<u8> { values.iter().flat_map(|v| v.to_ne_bytes()).collect() };
        let i32s = |values: &[i64]| -> Vec<u8> {
            values
                .iter()
                .flat_map(|v| i32::try_from(*v).expect("a small count").to_ne_bytes())
                .collect()
        };
        for (name, id, dtype, data) in [
            ("output0", base, Dtype::Int64, i64s(accepted)),
            ("output1", base + 1, Dtype::Int32, i32s(tokens)),
            ("output2", base + 2, Dtype::Int32, i32s(drafts)),
            (
                "output3",
                base + 3,
                Dtype::Float32,
                scores.iter().flat_map(|v| v.to_ne_bytes()).collect(),
            ),
            ("output4", base + 4, Dtype::Int32, i32s(lengths)),
        ] {
            rt.set_map_lookup(name, id);
            rt.set_tensor_meta(
                id,
                FakeTensorMeta {
                    dtype,
                    num_elements: data.len() / dtype.size_bytes(),
                    data,
                },
            );
        }
    }

    /// `values` as the little-endian bytes a float32 tensor carries.
    fn f32s(values: &[f32]) -> Vec<u8> {
        values.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    /// A retired per-row step's readback: each row's committed tokens, its
    /// proposed drafts, its draft scores and its verified length.
    type CommittedPerRow = (Vec<Vec<i64>>, Vec<Vec<i64>>, Vec<Vec<f32>>, Vec<u32>);

    /// Each row's committed tokens and proposed drafts, with the confidence
    /// outputs a per-row step returns — the scores its rows rank by and
    /// each row's verified length — once `step` retires.
    fn committed_per_row(
        executor: &mut ModelExecutor,
        rt: &mut FakeBridge,
        step: impl Retires,
    ) -> CommittedPerRow {
        let result = step.retired(executor, rt);
        let tokens = (result.sampled_tokens.iter())
            .map(|row| {
                row.iter()
                    .map(|token| token.get().expect("a usable token"))
                    .collect()
            })
            .collect();
        let drafts = (result
            .spec_next_draft_tokens
            .expect("a spec step drafts")
            .iter())
        .map(|row| row.to_vec())
        .collect();
        let scores = (result
            .spec_next_draft_scores
            .expect("a per-row step scores")
            .iter())
        .map(|row| row.to_vec())
        .collect();
        let lengths = result
            .spec_verify_lengths
            .expect("a per-row step verifies")
            .to_vec();
        (tokens, drafts, scores, lengths)
    }

    /// A per-row verify step behind one rides the chain fed from it through
    /// the `_scores` build: the feed's map holds the scores destination the
    /// plan stages beside the drafts and the previous step's draft scores
    /// beside its drafts, at the slots the Python build's scatter reads, and
    /// both steps commit as the synchronous path does with the confidence
    /// outputs flowing back.
    #[test]
    fn a_per_row_verify_step_behind_one_feeds_the_scores_build() {
        // The engine loop runs launches on a 16 MiB stack; a debug launch
        // outgrows a test thread's default 2 MiB.
        std::thread::Builder::new()
            .stack_size(16 << 20)
            .spawn(per_row_verify_behind_a_verify_step)
            .unwrap()
            .join()
            .unwrap();
    }

    /// The body of [`a_per_row_verify_step_behind_one_feeds_the_scores_build`].
    fn per_row_verify_behind_a_verify_step() {
        let (mut executor, mut rt) = per_row_speculative("spec-per-row-chain");
        serve_per_row_spec(
            &rt,
            9_100,
            &[2, 1],
            &[9, 10],
            &[11, 12, 13, 14, 15, 16],
            &[0.0, 0.1, 0.2, 0.3, 0.4, 0.5],
            &[3, 2],
        );
        let first_batch = verify_step(&executor.kv, 1, &[1, 2], &[[1, 2, 3], [4, 5, 6]]);
        let a = executor
            .launch(&mut rt, first_batch.clone(), None)
            .expect("launches");
        serve_per_row_spec(
            &rt,
            9_200,
            &[1, 0],
            &[20, 21],
            &[31, 32, 33, 34, 35, 36],
            &[0.6, 0.7, 0.8, 0.9, 1.0, 1.1],
            &[2, 1],
        );
        let b = executor
            .launch(&mut rt, again(&first_batch, 2, &[[0; WIDTH]; 2]), Some(&a))
            .expect("launches");
        assert_eq!(executor.overlap_launch_count(), 2, "both ride the chain");

        // The feed's map is the `_scores` build's eleven inputs: four destinations, the
        // previous step's five, the token offsets and the replica bounds.
        let maps = rt.create_input_map_calls();
        let feed_map = maps.last().expect("the feed's map");
        assert_eq!(
            feed_map.num_slots, 11,
            "the `_scores` build's inputs: {maps:?}"
        );
        let wires = rt.wire_slot_calls();
        let fed = &wires[wires.len() - 10..];
        assert_eq!(
            (fed.iter().map(|wire| wire.slot_idx).collect::<Vec<_>>()),
            [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
            "the destinations, then the previous step's outputs, its scores, the row map, \
             the token offsets"
        );
        // The scores destination: a flat view of the staged draft_scores input right after
        // the drafts, as the Python build's `graph.inputs[2]`.
        let scores_view = Parts::live(&mut executor.parts)
            .inputs
            .score_input_id(&mut rt, engine_batch::Field::DraftScores, 0)
            .expect("the plan declares the scores input");
        let flat = fed[2].tensor_id.expect("the flat scores view");
        assert_ne!(flat, scores_view, "the feed takes the scores flat");
        let view = (rt.create_view_calls().into_iter())
            .find(|call| call.view_id == flat)
            .expect("the bridge made the flat view");
        assert_eq!(view.src_id, Some(scores_view));
        assert_eq!(view.dtype, Dtype::Float32);
        assert_eq!(view.new_shape, [6], "the helper's `[rows * k]` buffer");
        // The previous step's draft scores: the tensor its launch read
        // back, wired right after its drafts — `graph.inputs[n_dest + 3]`.
        assert_eq!(
            fed[7].tensor_id,
            Some(9_103),
            "the first step's next_draft_scores output"
        );
        let scalars = rt.wire_scalar_slot_calls();
        assert_eq!(
            scalars.last().expect("the bounds").slot_idx,
            10,
            "the bounds follow the token offsets"
        );

        // Both commit as the synchronous path does, the confidence outputs
        // flowing back through the retire.
        assert_eq!(
            committed_per_row(&mut executor, &mut rt, a),
            (
                vec![vec![1, 2, 9], vec![4, 10]],
                vec![vec![11, 12, 13], vec![14, 15, 16]],
                vec![vec![0.0, 0.1, 0.2], vec![0.3, 0.4, 0.5]],
                vec![3, 2],
            )
        );
        assert_eq!(
            committed_per_row(&mut executor, &mut rt, b),
            (
                vec![vec![11, 20], vec![21]],
                vec![vec![31, 32, 33], vec![34, 35, 36]],
                vec![vec![0.6, 0.7, 0.8], vec![0.9, 1.0, 1.1]],
                vec![2, 1],
            )
        );
    }

    /// The plan of a per-row verify's fused graph at the recipe geometry: the
    /// batch group takes the replica row bounds beside its ragged inputs,
    /// the KV group spans all four devices — the cache-length input each
    /// device's own replica feeds — and the spec group plus the score pair
    /// its rows rank by, over the output tree that returns the confidence
    /// outputs beside the three every fused graph returns.
    fn per_row_dp4_decoder_plan() -> DecoderPlan {
        let k = WIDTH;
        let kv: Vec<serde_json::Value> = (0..4)
            .map(|d| {
                let gpu = format!("gpu:{d}");
                serde_json::json!([
                    {"name": "kv_blocks", "dtype": "bfloat16",
                     "shape": ["pages", 2, 32, 128, 8, 128], "device": gpu,
                     "buffer": true},
                    {"name": "cache_lengths", "dtype": "uint32", "shape": ["replica_rows"],
                     "device": gpu},
                    {"name": "lookup_table", "dtype": "uint32",
                     "shape": ["replica_rows", "max_pages"], "device": gpu},
                    {"name": "max_prompt_length", "dtype": "uint32", "shape": [1],
                     "device": "cpu:0"},
                    {"name": "max_cache_length", "dtype": "uint32", "shape": [1],
                     "device": "cpu:0"},
                    {"name": "page_stride", "dtype": "int64", "shape": [1],
                     "device": "cpu:0"},
                    {"name": "attention_dispatch_metadata", "dtype": "int64", "shape": [4],
                     "device": "cpu:0"},
                    {"name": "mixed_step_split", "dtype": "uint32", "shape": [7],
                     "device": "cpu:0"}
                ])
            })
            .collect();
        let mut spec = spec_inputs().to_vec();
        spec.push(serde_json::json!(
            {"name": "draft_scores", "dtype": "float32", "shape": ["batch_size", k],
             "device": "gpu:0"}
        ));
        spec.push(serde_json::json!(
            {"name": "draft_score_coeffs", "dtype": "float32", "shape": [k + 1],
             "device": "gpu:0"}
        ));
        let tree: engine_batch::Node = serde_json::from_value(serde_json::json!([
            {"name": "batch", "kind": "ragged_batch", "children": [
                {"name": "tokens", "dtype": "int64", "shape": ["total_seq_len"],
                 "device": "gpu:0"},
                {"name": "row_offsets", "dtype": "uint32", "shape": ["rows"],
                 "device": "gpu:0"},
                {"name": "return_n_logits", "dtype": "int64", "shape": ["return_n_logits"],
                 "device": "cpu:0"},
                {"name": "data_parallel_splits", "dtype": "int64", "shape": [5],
                 "device": "cpu:0"}
            ]},
            {"name": "kv", "kind": "paged_kv", "children": kv},
            {"name": "spec", "kind": "spec_decode", "children": spec}
        ]))
        .expect("the dp4 per-row decoder's inputs");
        let outputs: engine_batch::Node = serde_json::from_value(serde_json::json!([
            {"name": "spec", "kind": "spec_decode_outputs", "children": [
                {"name": "num_accepted", "dtype": "int64", "shape": ["batch_size"],
                 "device": "gpu:0"},
                {"name": "next_tokens", "dtype": "int64", "shape": ["batch_size"],
                 "device": "gpu:0"},
                {"name": "next_draft_tokens", "dtype": "int64", "shape": ["batch_size", k],
                 "device": "gpu:0"},
                {"name": "next_draft_scores", "dtype": "float32", "shape": ["batch_size", k],
                 "device": "gpu:0"},
                {"name": "verify_lengths", "dtype": "int32", "shape": ["batch_size"],
                 "device": "gpu:0"},
            ]},
        ]))
        .expect("the per-row output tree");
        DecoderPlan::gathering(
            &tree,
            Some(&outputs),
            &dims(&tree),
            &Resources {
                data_parallel_degree: 4,
                n_devices: 4,
                compute: engine_batch::Compute::Gpus,
            },
            Some(LogitRows::Last),
        )
        .expect("plan the dp4 per-row decoder")
    }

    /// The per-row-decoder artifact over the recipe geometry — four devices,
    /// dp=4/ep4, one attention replica a device — the artifact the
    /// adapter's export records: the same sidecar as
    /// the one-replica rig over a plan whose KV group spans the devices and
    /// whose batch group takes the replica row bounds. With `chain` its
    /// verify steps ride the chain fed by the DP-sliced `_scores`
    /// build; without it they run synchronously through `execute` — the
    /// parity rig. Returns the loaded artifact beside the executor, for
    /// the sidecar's resolved facts.
    fn dspark_per_row_dp4_over(
        test: &str,
        chain: bool,
    ) -> (ModelExecutor, FakeBridge, PipelineArtifact) {
        let mut rt = FakeBridge::new()
            .with_execute_recording()
            .with_host_pads()
            .with_host_pad_copies()
            .with_scalar_recording();
        let mut engine_config = test_support::engine_config();
        engine_config["devices"] = test_support::gpus(4);
        engine_config["parallel"] = serde_json::json!(
            {"dp": 4, "tp": 1, "ep": 4, "dcp": 1, "pcp": 1, "dcp_interleave": 1}
        );
        let mut spec = test_support::speculative("greedy", "argmax");
        spec["speculative_method"] = "dspark".into();
        spec["proposer"] = "block".into();
        spec["draft_query_len"] = WIDTH.into();
        spec["verify_widths"] = serde_json::json!([1, WIDTH]);
        spec["adaptive_verify_widths"] = serde_json::json!([1, WIDTH]);
        spec["adaptive_verify_min_batch_size"] = 2.into();
        spec["per_row_verify"] = true.into();
        engine_config["speculative"] = spec;
        let dir = write_artifact(
            &temp_artifact(test),
            &[("spec_decoder", b"spec mef" as &[u8])],
            &serde_json::json!({"engine_config": engine_config}),
        );
        let artifact = PipelineArtifact::load(&dir).expect("the artifact loads");
        let plan = per_row_dp4_decoder_plan();
        let bounds = LayoutBounds {
            n_devices: 4,
            data_parallel_degree: 4,
            max_seq_len: 512,
            max_batch_size: 16,
            prefix_caching: false,
            image_row_bytes: None,
            draft_query_len: 0,
        };
        let cache = UnifiedKvCache::from_layout(&artifact.kv_cache, &bounds, 256 << 20)
            .expect("the layout plans");
        cache.allocate(&mut rt).expect("the fake arena allocates");
        let kv = UnifiedKv::new(cache);
        let inputs = PlannedInputSet::new(16, 0, &plan, &mut rt, &kv, None, false)
            .expect("bound from the plan");
        let decoder = SpecDecoder::new(artifact.decoder(), &plan).expect("the per-row decoder");
        let mut executor = ModelExecutor::new(
            Model::fake_spec(ModelHandle::test_sentinel(3), decoder, weights(test)),
            None,
            inputs,
            None,
            kv,
            false,
        );
        if chain {
            let feed = packed_feed(&mut rt, 4, true);
            executor.overlap_speculative(&mut rt, feed, 16, false);
        }
        (executor, rt, artifact)
    }

    /// The `forward`th batch across the fixture's four replicas: one decode
    /// row of each request in `ids`, row `i` admitted on replica `i`'s pool,
    /// the KV step each replica's own rows build, and the replica row bounds
    /// a data-parallel batch carries — one bound per replica, then the rows.
    fn dp_batch(kv: &UnifiedKv, forward: u64, ids: &[u64]) -> ReadyBatch {
        let (cached, query): (u32, u32) = (4, 1);
        let mut batch = ReadyBatch::default();
        batch.row_offsets.push(0);
        let mut rows = Vec::new();
        for (replica, &id) in ids.iter().enumerate() {
            let tokens = vec![1; (cached + query) as usize];
            let cache = kv.cache();
            cache
                .admit(&KvAdmit {
                    id: RequestId(id),
                    tokens: &tokens,
                    media: &[],
                    through: cached + query,
                    replica: u32::try_from(replica).expect("replica fits u32"),
                    hint: None,
                })
                .expect("admit");
            cache.grow(RequestId(id), cached + query, 0).expect("grow");
            rows.push(BatchRow {
                id: RequestId(id),
                cache_len: cached,
                query_len: query,
                phase: StepPhase::Decode,
                speculative: false,
                discarded_tail: 0,
            });
            batch.sequences.push(SequenceInfo {
                id: RequestId(id),
                active_tokens: smallvec![1; query as usize],
                cached_token_count: cached as usize,
                is_prefilling: false,
                ..Default::default()
            });
            batch.tokens.extend(std::iter::repeat_n(1, query as usize));
            batch
                .row_offsets
                .push(u32::try_from(batch.tokens.len()).expect("small batch"));
        }
        let steps = (0..ids.len())
            .map(|replica| {
                kv.cache().build_step_for(
                    u32::try_from(replica).expect("replica fits u32"),
                    &BatchView {
                        forward,
                        rows: &rows[replica..=replica],
                        pad_to: 1,
                        decode_width: 1,
                    },
                )
            })
            .collect::<Vec<_>>();
        batch.attach_kv_steps(steps, kv.bindings());
        batch.data_parallel_splits = (0..=ids.len()).collect();
        batch
    }

    /// A verify step across the fixture's four replicas of the requests
    /// `ids`, verifying `drafts`.
    fn dp_verify_step(
        kv: &UnifiedKv,
        forward: u64,
        ids: &[u64],
        drafts: &[[i64; WIDTH]],
    ) -> ReadyBatch {
        let mut step = dp_batch(kv, forward, ids);
        step.batch_id = 100 + forward;
        step.spec_plan = SpecStepPlan::Verify { k: WIDTH };
        step.spec_draft_tokens = Some(
            drafts
                .iter()
                .map(|row| row.iter().copied().collect())
                .collect(),
        );
        step
    }

    /// The per-row-decoder artifact serves OVERLAPPED at the
    /// geometry the dp=1 rig cannot reach: four devices split dp=4/ep4, the
    /// `_scores` build's DP slicing — a cache-length destination per device,
    /// the scores view beside the drafts, the previous step's draft scores
    /// beside its drafts, and the four-replica row bounds the feed slices
    /// each device's bump by. A narrowed ladder step and a full-width one
    /// behind it ride the chain fed from it, and both commit what the
    /// synchronous path commits.
    #[test]
    fn a_dspark_per_row_dp4_artifact_serves_overlapped_through_the_dp_scores_build() {
        // The engine loop runs launches on a 16 MiB stack; a debug launch
        // outgrows a test thread's default 2 MiB.
        std::thread::Builder::new()
            .stack_size(16 << 20)
            .spawn(dspark_per_row_dp4_serves_overlapped)
            .unwrap()
            .join()
            .unwrap();
    }

    /// The body of
    /// [`a_dspark_per_row_dp4_artifact_serves_overlapped_through_the_dp_scores_build`].
    /// The sidecar the boot's gate reads, resolved at load: the decoder
    /// facts, the ladder, the per-row marker — over the dp4/ep4 parallel
    /// section the artifact declares.
    fn assert_dspark_dp4_sidecar(artifact: &PipelineArtifact) {
        let spec = artifact
            .engine_config
            .speculative
            .as_ref()
            .expect("the per-row-decoder export speculates");
        assert_eq!(spec.speculative_method, "dspark");
        assert_eq!(spec.proposer, Proposer::Block);
        assert_eq!(spec.adaptive_verify_widths, Some(vec![1, WIDTH]));
        assert_eq!(spec.adaptive_verify_min_batch_size, Some(2));
        assert!(spec.per_row_verify);
        assert_eq!(artifact.engine_config.parallel.dp, 4, "four replicas");
        assert_eq!(
            artifact.engine_config.parallel.ep, 4,
            "the experts split too"
        );
    }

    /// The geometry the boot's pairing gate checks at dp=4: the DP-sliced
    /// `_scores` build — a cache-length destination per device beside the
    /// scores view, the previous step's draft scores beside its drafts,
    /// and the four-replica row bounds after the row map and token offsets.
    fn assert_dspark_dp4_feed_geometry() {
        let feed = engine_rt::spec_feed::SpecFeed::artifact(2 + 4, 4, true);
        assert_eq!(feed.expected_inputs, 14, "the dp4 `_scores` build's inputs");
        assert_eq!(
            feed.destinations(),
            7,
            "the scores view beside four lengths"
        );
        assert_eq!(
            feed.scores_destination(),
            2,
            "the scatter lands after the drafts"
        );
        assert_eq!(
            feed.prev_scores_input(),
            10,
            "the previous scores after its drafts"
        );
        assert_eq!(
            feed.replica_bounds,
            Some(4),
            "the bounds the feed slices by"
        );
    }

    /// A narrowed step — the ladder's own width, one staged draft a row
    /// across the four replicas — that the DP gate takes only with the
    /// bounds of its four replicas: the batch's own splits, empty
    /// replicas included, refusing any other split.
    fn dspark_dp4_narrowed_step(executor: &ModelExecutor) -> ReadyBatch {
        let mut narrowed = dp_verify_step(&executor.kv, 1, &[1, 2, 3, 4], &[[0; WIDTH]; 4]);
        narrowed.spec_plan = SpecStepPlan::Verify { k: 1 };
        narrowed.spec_draft_tokens = Some(smallvec![
            smallvec![1],
            smallvec![4],
            smallvec![7],
            smallvec![10]
        ]);
        assert!(
            executor.takes_verify_step(&narrowed),
            "the batch's own bounds"
        );
        let split = |splits: &[usize]| ReadyBatch {
            data_parallel_splits: splits.iter().copied().collect(),
            ..narrowed.clone()
        };
        // A split the feed cannot slice is a launch error, not a refusal.
        let context = executor.spec_steps().expect("on the chain");
        let feed = (executor.overlap.as_deref())
            .map(|chained| &chained.feed)
            .expect("the feed");
        let unfeedable = |batch: &ReadyBatch| {
            assert!(executor.takes_verify_step(batch));
            ModelExecutor::unfeedable_verify_step(context, feed, batch)
        };
        assert_eq!(unfeedable(&narrowed), None, "the batch's own bounds");
        assert!(unfeedable(&split(&[])).is_some(), "no replica bounds");
        assert_eq!(unfeedable(&split(&[0, 0, 0, 0, 4])), None, "empty replicas");
        assert!(
            unfeedable(&split(&[0, 2, 4])).is_some(),
            "another replica count"
        );
        assert!(
            unfeedable(&split(&[0, 1, 2, 3, 5])).is_some(),
            "bounds past the batch's rows"
        );
        narrowed
    }

    /// The wiring: the feed's map is the DP-sliced `_scores` build's
    /// fourteen inputs — the seven destinations (the scores view beside
    /// the drafts, a cache length per device), the previous step's five
    /// (its scores beside its drafts), the row map, the token offsets and
    /// the replica row bounds.
    fn assert_dspark_dp4_wiring(executor: &mut ModelExecutor, rt: &mut FakeBridge) {
        let maps = rt.create_input_map_calls();
        let feed_map = maps.last().expect("the feed's map");
        assert_eq!(
            feed_map.num_slots, 14,
            "the dp4 `_scores` build's inputs: {maps:?}"
        );
        let wires = rt.wire_slot_calls();
        let fed = &wires[wires.len() - 13..];
        assert_eq!(
            (fed.iter().map(|wire| wire.slot_idx).collect::<Vec<_>>()),
            [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12],
            "the destinations, then the previous step's outputs, its scores, the row map, \
             the token offsets"
        );
        // The scores destination: a flat view of the staged draft_scores input right after
        // the drafts, as the Python build's `graph.inputs[2]`.
        let scores_view = Parts::live(&mut executor.parts)
            .inputs
            .score_input_id(rt, engine_batch::Field::DraftScores, 0)
            .expect("the plan declares the scores input");
        let flat = fed[2].tensor_id.expect("the flat scores view");
        assert_ne!(flat, scores_view, "the feed takes the scores flat");
        let view = (rt.create_view_calls().into_iter())
            .find(|call| call.view_id == flat)
            .expect("the bridge made the flat view");
        assert_eq!(view.src_id, Some(scores_view));
        assert_eq!(view.dtype, Dtype::Float32);
        assert_eq!(view.new_shape, [12], "the helper's `[rows * k]` buffer");
        // The previous step's draft scores: the tensor its launch read
        // back, wired right after its drafts — `graph.inputs[n_dest + 3]`.
        assert_eq!(
            fed[10].tensor_id,
            Some(9_103),
            "the narrowed step's next_draft_scores output scatters into the feed"
        );
        // The replica row bounds: the last slot, a bound a replica then the
        // rows, wired as the int64 scalar the DP build declares.
        let scalars = rt.wire_scalar_slot_calls();
        let bounds = scalars.last().expect("the bounds");
        assert_eq!(bounds.slot_idx, 13, "the bounds follow the token offsets");
        assert_eq!(bounds.shape, [5], "a bound per replica, then the rows");
        assert_eq!(bounds.dtype, Dtype::Int64);
        let (_, bytes) = (rt.wire_scalar_slot_values().into_iter().rev())
            .find(|(wired, _)| *wired == 13)
            .expect("the bounds payload recorded");
        let payload: Vec<i64> = bytes
            .chunks(8)
            .map(|chunk| i64::from_le_bytes(chunk.try_into().expect("an i64")))
            .collect();
        assert_eq!(
            payload,
            [0, 1, 2, 3, 4],
            "each replica's rows bounded for its own devices"
        );
    }

    /// The three overlapped steps' committed readbacks: A's own, then B's
    /// behind it, then C's behind B — each step's confidence outputs its
    /// own generation's.
    fn assert_dspark_dp4_commits(overlapped: &(CommittedPerRow, CommittedPerRow, CommittedPerRow)) {
        assert_eq!(
            overlapped.0,
            (
                vec![vec![1, 9], vec![10], vec![7, 11], vec![12]],
                vec![
                    vec![11, 12, 13],
                    vec![14, 15, 16],
                    vec![17, 18, 19],
                    vec![20, 21, 22]
                ],
                vec![
                    vec![0.0, 0.1, 0.2],
                    vec![0.3, 0.4, 0.5],
                    vec![0.6, 0.7, 0.8],
                    vec![0.9, 1.0, 1.1]
                ],
                vec![2, 1, 2, 1],
            )
        );
        assert_eq!(
            overlapped.1,
            (
                vec![vec![11, 20], vec![21], vec![17, 22], vec![23]],
                vec![
                    vec![31, 32, 33],
                    vec![34, 35, 36],
                    vec![37, 38, 39],
                    vec![40, 41, 42]
                ],
                vec![
                    vec![1.2, 1.3, 1.4],
                    vec![1.5, 1.6, 1.7],
                    vec![1.8, 1.9, 2.0],
                    vec![2.1, 2.2, 2.3]
                ],
                vec![2, 1, 2, 1],
            )
        );
        assert_eq!(
            overlapped.2,
            (
                vec![vec![31, 30], vec![31], vec![37, 32], vec![33]],
                vec![
                    vec![51, 52, 53],
                    vec![54, 55, 56],
                    vec![57, 58, 59],
                    vec![60, 61, 62]
                ],
                vec![
                    vec![2.4, 2.5, 2.6],
                    vec![2.7, 2.8, 2.9],
                    vec![3.0, 3.1, 3.2],
                    vec![3.3, 3.4, 3.5]
                ],
                vec![2, 1, 2, 1],
            )
        );
    }

    /// The synchronous path's commits: the same artifact without the verify
    /// chain runs the steps through `execute`, the host staging the drafts
    /// and scores the step in flight proposed.
    fn dspark_dp4_synchronous_commits() -> (CommittedPerRow, CommittedPerRow, CommittedPerRow) {
        let (mut executor, mut rt, _) =
            dspark_per_row_dp4_over("spec-dspark-per-row-dp4-sync", false);
        serve_per_row_spec(
            &rt,
            9_100,
            &[1, 0, 1, 0],
            &[9, 10, 11, 12],
            &[11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22],
            &[0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1],
            &[2, 1, 2, 1],
        );
        let mut narrowed = dp_verify_step(&executor.kv, 1, &[1, 2, 3, 4], &[[0; WIDTH]; 4]);
        narrowed.spec_plan = SpecStepPlan::Verify { k: 1 };
        narrowed.spec_draft_tokens = Some(smallvec![
            smallvec![1],
            smallvec![4],
            smallvec![7],
            smallvec![10]
        ]);
        let a = synchronously(&mut executor, &mut rt, narrowed.clone());
        let a = committed_per_row(&mut executor, &mut rt, a);
        serve_per_row_spec(
            &rt,
            9_200,
            &[1, 0, 1, 0],
            &[20, 21, 22, 23],
            &[31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42],
            &[1.2, 1.3, 1.4, 1.5, 1.6, 1.7, 1.8, 1.9, 2.0, 2.1, 2.2, 2.3],
            &[2, 1, 2, 1],
        );
        let mut full = again(
            &narrowed,
            2,
            &[[11, 12, 13], [14, 15, 16], [17, 18, 19], [20, 21, 22]],
        );
        full.spec_plan = SpecStepPlan::Verify { k: WIDTH };
        let scores: engine_core::ready_batch::DraftScoreRows = smallvec![
            smallvec![0.0, 0.1, 0.2],
            smallvec![0.3, 0.4, 0.5],
            smallvec![0.6, 0.7, 0.8],
            smallvec![0.9, 1.0, 1.1]
        ];
        full.set_spec_per_row_verify(scores, WIDTH, smallvec![0.1, 0.2, 0.3, 0.4])
            .expect("the carrier attaches");
        let b = synchronously(&mut executor, &mut rt, full);
        let b = committed_per_row(&mut executor, &mut rt, b);
        serve_per_row_spec(
            &rt,
            9_300,
            &[1, 0, 1, 0],
            &[30, 31, 32, 33],
            &[51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62],
            &[2.4, 2.5, 2.6, 2.7, 2.8, 2.9, 3.0, 3.1, 3.2, 3.3, 3.4, 3.5],
            &[2, 1, 2, 1],
        );
        let mut third = again(
            &narrowed,
            3,
            &[[31, 32, 33], [34, 35, 36], [37, 38, 39], [40, 41, 42]],
        );
        third.spec_plan = SpecStepPlan::Verify { k: WIDTH };
        let scores: engine_core::ready_batch::DraftScoreRows = smallvec![
            smallvec![1.2, 1.3, 1.4],
            smallvec![1.5, 1.6, 1.7],
            smallvec![1.8, 1.9, 2.0],
            smallvec![2.1, 2.2, 2.3]
        ];
        third
            .set_spec_per_row_verify(scores, WIDTH, smallvec![0.1, 0.2, 0.3, 0.4])
            .expect("the carrier attaches");
        let c = synchronously(&mut executor, &mut rt, third);
        (a, b, committed_per_row(&mut executor, &mut rt, c))
    }

    fn dspark_per_row_dp4_serves_overlapped() {
        let (mut executor, mut rt, artifact) =
            dspark_per_row_dp4_over("spec-dspark-per-row-dp4", true);
        assert_dspark_dp4_sidecar(&artifact);
        assert_dspark_dp4_feed_geometry();
        let narrowed = dspark_dp4_narrowed_step(&executor);
        serve_per_row_spec(
            &rt,
            9_100,
            &[1, 0, 1, 0],
            &[9, 10, 11, 12],
            &[11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22],
            &[0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1],
            &[2, 1, 2, 1],
        );
        let a = executor
            .launch(&mut rt, narrowed.clone(), None)
            .expect("the narrowed step launches");
        serve_per_row_spec(
            &rt,
            9_200,
            &[1, 0, 1, 0],
            &[20, 21, 22, 23],
            &[31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42],
            &[1.2, 1.3, 1.4, 1.5, 1.6, 1.7, 1.8, 1.9, 2.0, 2.1, 2.2, 2.3],
            &[2, 1, 2, 1],
        );
        // The full-width step behind it: the host has not seen the narrowed
        // step's drafts, so it stages zeros; the chain feeds what it proposed.
        let mut full = again(&narrowed, 2, &[[0; WIDTH]; 4]);
        full.spec_plan = SpecStepPlan::Verify { k: WIDTH };
        let b = executor.launch(&mut rt, full, Some(&a)).expect("launches");
        assert_eq!(executor.overlap_launch_count(), 2, "both ride the chain");

        assert_dspark_dp4_wiring(&mut executor, &mut rt);

        // A retires while B is in flight: its commit is its own
        // generation's, the confidence outputs its launch read back.
        let a_committed = committed_per_row(&mut executor, &mut rt, a);

        // Step C behind B, launched after A's retire: a launch after a retire rides the
        // same chain and reads the same staged views.
        serve_per_row_spec(
            &rt,
            9_300,
            &[1, 0, 1, 0],
            &[30, 31, 32, 33],
            &[51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62],
            &[2.4, 2.5, 2.6, 2.7, 2.8, 2.9, 3.0, 3.1, 3.2, 3.3, 3.4, 3.5],
            &[2, 1, 2, 1],
        );
        let mut third = again(&narrowed, 3, &[[0; WIDTH]; 4]);
        third.spec_plan = SpecStepPlan::Verify { k: WIDTH };
        let c = executor.launch(&mut rt, third, Some(&b)).expect("launches");
        assert_eq!(
            executor.overlap_launch_count(),
            3,
            "all three ride the chain"
        );
        // C's feed map is the same `_scores` build's, its prev-scores input
        // wired to B's next_draft_scores output.
        let maps = rt.create_input_map_calls();
        assert_eq!(
            maps.last().expect("the feed's map").num_slots,
            14,
            "every fed step's map is the dp4 `_scores` build's: {maps:?}"
        );
        let wires = rt.wire_slot_calls();
        let c_fed = &wires[wires.len() - 13..];
        assert_eq!(
            c_fed[10].tensor_id,
            Some(9_203),
            "B's next_draft_scores output scatters into C's feed"
        );

        // B and C retire in order behind A, each committing its own generation's confidence
        // outputs.
        let b_committed = committed_per_row(&mut executor, &mut rt, b);
        let c_committed = committed_per_row(&mut executor, &mut rt, c);
        // Every confidence readback the chain took landed in a pad: no
        // retire fell back to the blocking copy.
        assert_eq!(rt.copy_tensor_to_host_calls(), 0);

        let overlapped = (a_committed, b_committed, c_committed);
        assert_dspark_dp4_commits(&overlapped);

        // The synchronous path commits the same: without the verify chain, `execute` stages
        // the drafts and scores the step in flight proposed.
        let synchronous = dspark_dp4_synchronous_commits();
        assert_eq!(overlapped, synchronous);
    }

    /// The executor's own dispatch serves a per-row step's carrier: the
    /// scheduler's batch reaches the staged score inputs through
    /// `ModelExecutor::execute` — the `inputs.update` inside it — and the
    /// confidence outputs a per-row graph returns flow back through its
    /// commit.
    #[test]
    fn the_executor_dispatch_serves_a_per_row_step_s_carrier() {
        let (mut executor, mut rt) = per_row_speculative("spec-per-row-serve");
        serve_per_row_spec(
            &rt,
            9_100,
            &[2, 1],
            &[9, 10],
            &[11, 12, 13, 14, 15, 16],
            &[0.25, 0.5, 0.75, -1.0, -2.0, -3.0],
            &[3, 2],
        );
        let mut verify = verify_step(&executor.kv, 1, &[1, 2], &[[1, 2, 3], [4, 5, 6]]);
        let scores: engine_core::ready_batch::DraftScoreRows =
            smallvec![smallvec![0.25, 0.5, 0.75], smallvec![-1.0, -2.0, -3.0],];
        verify
            .set_spec_per_row_verify(scores, WIDTH, smallvec![0.1, 0.2, 0.3, 0.4])
            .expect("the carrier attaches");
        let result = executor.execute(&mut rt, verify);

        // The carrier landed in the score inputs through the dispatch.
        let inputs = &mut Parts::live(&mut executor.parts).inputs;
        let staged = inputs
            .score_input_id(&mut rt, engine_batch::Field::DraftScores, 0)
            .expect("the graph declares the scores");
        assert_eq!(
            rt.device_bytes_id(staged),
            f32s(&[0.25, 0.5, 0.75, -1.0, -2.0, -3.0])
        );
        let coeffs = inputs
            .score_input_id(&mut rt, engine_batch::Field::DraftScoreCoeffs, 0)
            .expect("the graph declares the coefficients");
        assert_eq!(rt.device_bytes_id(coeffs), f32s(&[0.1, 0.2, 0.3, 0.4]));

        // The step commits as the synchronous path does, the confidence
        // outputs flowing back with the tokens.
        let tokens = (result.sampled_tokens.iter())
            .map(|row| {
                row.iter()
                    .map(|token| token.get().expect("a usable token"))
                    .collect::<Vec<i64>>()
            })
            .collect::<Vec<Vec<i64>>>();
        assert_eq!(tokens, vec![vec![1, 2, 9], vec![4, 10]]);
        let scores = result
            .spec_next_draft_scores
            .expect("the graph names the scores");
        assert_eq!(scores[0].as_slice(), &[0.25, 0.5, 0.75]);
        assert_eq!(scores[1].as_slice(), &[-1.0, -2.0, -3.0]);
        assert_eq!(
            result.spec_verify_lengths.as_deref(),
            Some(&[3_u32, 2][..]),
            "the lengths read one value per row"
        );
    }

    /// The plan of a per-row verify's fused graph that ALSO takes 3-axis
    /// M-RoPE positions — the composed geometry a per-row export of a
    /// positions-reading model's vision recipe shape records:
    /// the score pair beside the plain spec group, the positions group
    /// after the cache, and the confidence outputs in the tree.
    fn per_row_positions_decoder_plan() -> DecoderPlan {
        let k = WIDTH;
        let mut children = spec_inputs().to_vec();
        children.push(serde_json::json!(
            {"name": "draft_scores", "dtype": "float32", "shape": ["batch_size", k],
             "device": "gpu:0"}
        ));
        children.push(serde_json::json!(
            {"name": "draft_score_coeffs", "dtype": "float32", "shape": [k + 1],
             "device": "gpu:0"}
        ));
        let tree = decoder_of(&children, true);
        let outputs: engine_batch::Node = serde_json::from_value(serde_json::json!([
            {"name": "spec", "kind": "spec_decode_outputs", "children": [
                {"name": "num_accepted", "dtype": "int64", "shape": ["batch_size"],
                 "device": "gpu:0"},
                {"name": "next_tokens", "dtype": "int64", "shape": ["batch_size"],
                 "device": "gpu:0"},
                {"name": "next_draft_tokens", "dtype": "int64", "shape": ["batch_size", k],
                 "device": "gpu:0"},
                {"name": "next_draft_scores", "dtype": "float32", "shape": ["batch_size", k],
                 "device": "gpu:0"},
                {"name": "verify_lengths", "dtype": "int32", "shape": ["batch_size"],
                 "device": "gpu:0"},
            ]},
        ]))
        .expect("the per-row output tree");
        DecoderPlan::gathering(
            &tree,
            Some(&outputs),
            &dims(&tree),
            &Resources {
                data_parallel_degree: 1,
                n_devices: 1,
                compute: engine_batch::Compute::Gpus,
            },
            Some(LogitRows::Last),
        )
        .expect("plan the per-row positions decoder")
    }

    /// The artifact executor over a per-row verify's fused graph that
    /// takes 3-axis positions — the boot a per-row+overlap export of a
    /// positions-reading model produces, whose `_scores` feed writes the
    /// positions view after the cache lengths.
    fn per_row_positions_speculative(test: &str) -> (ModelExecutor, FakeBridge) {
        let mut rt = FakeBridge::new()
            .with_execute_recording()
            .with_host_pads()
            .with_host_pad_copies();
        let mut engine_config = test_support::engine_config();
        let mut spec = test_support::speculative("greedy", "argmax");
        spec["per_row_verify"] = true.into();
        engine_config["speculative"] = spec;
        let dir = write_artifact(
            &temp_artifact(test),
            &[("spec_decoder", b"spec mef" as &[u8])],
            &serde_json::json!({"engine_config": engine_config}),
        );
        let artifact = PipelineArtifact::load(&dir).expect("the artifact loads");
        let plan = per_row_positions_decoder_plan();
        let bounds = LayoutBounds {
            n_devices: 1,
            data_parallel_degree: 1,
            max_seq_len: 512,
            max_batch_size: 16,
            prefix_caching: false,
            image_row_bytes: None,
            draft_query_len: 0,
        };
        let cache = UnifiedKvCache::from_layout(&artifact.kv_cache, &bounds, 256 << 20)
            .expect("the layout plans");
        cache.allocate(&mut rt).expect("the fake arena allocates");
        let kv = UnifiedKv::new(cache);
        let inputs = PlannedInputSet::new(16, 0, &plan, &mut rt, &kv, None, false)
            .expect("bound from the plan");
        let decoder = SpecDecoder::new(artifact.decoder(), &plan).expect("the per-row decoder");
        let mut executor = ModelExecutor::new(
            Model::fake_spec(ModelHandle::test_sentinel(3), decoder, weights(test)),
            None,
            inputs,
            None,
            kv,
            false,
        );
        let feed = packed_feed(&mut rt, 1, true);
        executor.overlap_speculative(&mut rt, feed, 16, false);
        (executor, rt)
    }

    /// The positions input and the per-row scores input exercised TOGETHER:
    /// a per-row verify whose decoder also takes 3-axis positions feeds
    /// through the `_scores` build with the positions destination in the
    /// map — one more destination after the cache lengths, the scores view
    /// still right after the drafts, the previous step's scores still right
    /// after its drafts — and the overlapped steps scatter and retire with
    /// the confidence outputs flowing back. The composed geometry the
    /// separate positions and scores tests each cover alone: the layout
    /// closes by construction, and this pins it. Unlike the dp4 overlap
    /// tests this has no synchronous-parity arm by design: their arms pin
    /// overlap parity, which is their subject; this test's subject is the
    /// composed geometry itself, which the tensor-id and slot-sequence
    /// asserts pin directly.
    #[test]
    fn a_per_row_positions_decoder_serves_overlapped_through_the_scores_build() {
        // The engine loop runs launches on a 16 MiB stack; a debug launch
        // outgrows a test thread's default 2 MiB.
        std::thread::Builder::new()
            .stack_size(16 << 20)
            .spawn(per_row_positions_serves_overlapped)
            .unwrap()
            .join()
            .unwrap();
    }

    /// The body of
    /// [`a_per_row_positions_decoder_serves_overlapped_through_the_scores_build`].
    /// The wiring: the feed's map is the composed build's eleven inputs —
    /// the five destinations (the scores view beside the drafts, the
    /// cache length, the positions view), the previous step's five (its
    /// scores beside its drafts), the row map, and the bounds.
    fn assert_positions_wiring(executor: &mut ModelExecutor, rt: &mut FakeBridge) {
        let maps = rt.create_input_map_calls();
        assert_eq!(
            maps.last().expect("the feed's map").num_slots,
            12,
            "the composed `_scores` build's inputs: {maps:?}"
        );
        let wires = rt.wire_slot_calls();
        let fed = &wires[wires.len() - 11..];
        assert_eq!(
            (fed.iter().map(|wire| wire.slot_idx).collect::<Vec<_>>()),
            [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
            "the destinations, then A's outputs, its scores, the row map, the token offsets"
        );
        // The scores destination: the draft_scores view after the drafts, as the Python
        // build's `graph.inputs[2]`, unchanged by the positions destination.
        let scores_view = Parts::live(&mut executor.parts)
            .inputs
            .score_input_id(rt, engine_batch::Field::DraftScores, 0)
            .expect("the plan declares the scores input");
        let flat = fed[2].tensor_id.expect("the flat scores view");
        assert_ne!(flat, scores_view, "the feed takes the scores flat");
        let view = (rt.create_view_calls().into_iter())
            .find(|call| call.view_id == flat)
            .expect("the bridge made the flat view");
        assert_eq!(view.src_id, Some(scores_view));
        assert_eq!(view.dtype, Dtype::Float32);
        assert_eq!(view.new_shape, [6], "the helper's `[rows * k]` buffer");
        // The positions destination: the position_ids view after the cache length, as the
        // Python build's `graph.inputs[first_cache + n_cache]`.
        let positions_view = Parts::live(&mut executor.parts)
            .inputs
            .score_input_id(rt, engine_batch::Field::PositionIds, 0)
            .expect("the plan declares the positions input");
        assert_eq!(
            fed[4].tensor_id,
            Some(positions_view),
            "the positions view after the cache length"
        );
        // The previous step's draft scores: the tensor its launch read
        // back, wired right after its drafts — `graph.inputs[n_dest + 3]`.
        assert_eq!(
            fed[8].tensor_id,
            Some(9_103),
            "A's next_draft_scores output scatters into the feed"
        );
        assert_eq!(
            rt.wire_scalar_slot_calls()
                .last()
                .expect("the bounds")
                .slot_idx,
            11,
            "the replica bounds follow the token offsets"
        );
    }

    fn per_row_positions_serves_overlapped() {
        let (mut executor, mut rt) = per_row_positions_speculative("spec-per-row-positions");

        // The composed geometry: the `_scores` build over a positions-taking decoder has
        // one destination more than the positions-less plan's four.
        let feed = engine_rt::spec_feed::SpecFeed::artifact(2 + 1 + 1, 1, true);
        assert_eq!(feed.expected_inputs, 12, "the composed build's inputs");
        assert_eq!(
            feed.destinations(),
            5,
            "the scores view, the cache length, then the positions"
        );
        assert_eq!(
            feed.scores_destination(),
            2,
            "the scatter lands after the drafts"
        );
        assert_eq!(
            feed.prev_scores_input(),
            8,
            "the previous scores after its drafts"
        );
        assert_eq!(
            executor.feed_destination_count(true),
            Some(5),
            "the plan stages the scores view beside the four the plan declares"
        );

        // Step A, the first verify step, behind none: its rows carry the
        // 3-axis positions the batch producer fills.
        serve_per_row_spec(
            &rt,
            9_100,
            &[2, 1],
            &[9, 10],
            &[11, 12, 13, 14, 15, 16],
            &[0.0, 0.1, 0.2, 0.3, 0.4, 0.5],
            &[3, 2],
        );
        let mut first = verify_step(&executor.kv, 1, &[1, 2], &[[1, 2, 3], [4, 5, 6]]);
        first.decoder_position_ids = vec![4; 3 * first.tokens.len()];
        let a = executor
            .launch(&mut rt, first.clone(), None)
            .expect("launches");

        // Step B behind A: its feed scatters A's scores beside its drafts
        // and writes the positions view after the cache length.
        serve_per_row_spec(
            &rt,
            9_200,
            &[1, 0],
            &[20, 21],
            &[31, 32, 33, 34, 35, 36],
            &[0.6, 0.7, 0.8, 0.9, 1.0, 1.1],
            &[2, 1],
        );
        let mut second = again(&first, 2, &[[0; WIDTH]; 2]);
        second.decoder_position_ids = vec![4; 3 * second.tokens.len()];
        let b = executor
            .launch(&mut rt, second, Some(&a))
            .expect("launches");
        assert_eq!(executor.overlap_launch_count(), 2, "both ride the chain");

        // The feed's map is the composed build's twelve inputs: five destinations, the
        // previous step's five, the token offsets, and the bounds.
        assert_positions_wiring(&mut executor, &mut rt);

        // Both retire with confidence outputs flowing back, serving the same per-row
        // commits as the positions-less plan.
        assert_eq!(
            committed_per_row(&mut executor, &mut rt, a),
            (
                vec![vec![1, 2, 9], vec![4, 10]],
                vec![vec![11, 12, 13], vec![14, 15, 16]],
                vec![vec![0.0, 0.1, 0.2], vec![0.3, 0.4, 0.5]],
                vec![3, 2],
            )
        );
        assert_eq!(
            committed_per_row(&mut executor, &mut rt, b),
            (
                vec![vec![11, 20], vec![21]],
                vec![vec![31, 32, 33], vec![34, 35, 36]],
                vec![vec![0.6, 0.7, 0.8], vec![0.9, 1.0, 1.1]],
                vec![2, 1],
            )
        );
        // Every confidence readback the chain took landed in a pad: no
        // retire fell back to the blocking copy.
        assert_eq!(rt.copy_tensor_to_host_calls(), 0);
    }

    /// A boot without the per-row flag has no scores destination or input, and
    /// it wires the plain feed's slots in order.
    #[test]
    fn a_plain_boot_s_feed_stays_today_s_slot_for_slot() {
        let (mut executor, mut rt) = speculative("spec-verify-chain-parity", true);
        executor.refeed(packed_feed(&mut rt, 1, false), false);
        serve_spec(&rt, &[2, 1], &[9, 10], &[11, 12, 13, 14, 15, 16]);
        let first_batch = verify_step(&executor.kv, 1, &[1, 2], &[[1, 2, 3], [4, 5, 6]]);
        let a = executor
            .launch(&mut rt, first_batch.clone(), None)
            .expect("launches");
        serve_spec(&rt, &[1, 0], &[20, 21], &[31, 32, 33, 34, 35, 36]);
        let b = executor
            .launch(&mut rt, again(&first_batch, 2, &[[0; WIDTH]; 2]), Some(&a))
            .expect("launches");
        let maps = rt.create_input_map_calls();
        let feed_map = maps.last().expect("the feed's map");
        assert_eq!(
            feed_map.num_slots, 9,
            "three destinations, the previous step's four, the token offsets, the bounds"
        );
        let wires = rt.wire_slot_calls();
        let fed = &wires[wires.len() - 8..];
        assert_eq!(
            (fed.iter().map(|wire| wire.slot_idx).collect::<Vec<_>>()),
            [0, 1, 2, 3, 4, 5, 6, 7],
            "the destinations, then the previous step's outputs, the row map, the token offsets"
        );
        assert_eq!(
            rt.wire_scalar_slot_calls()
                .last()
                .expect("the bounds")
                .slot_idx,
            8,
            "the bounds follow the token offsets"
        );
        committed(&mut executor, &mut rt, a);
        committed(&mut executor, &mut rt, b);
    }

    /// A verify step replayed at its captured shape stages the shape's
    /// aligned cache bound and leaves its step, which step reuse shares with
    /// the scheduler, as it is: no copy of its lookup tables.
    #[test]
    fn a_replayed_verify_step_stages_its_shape_and_shares_its_step() {
        let rt = FakeBridge::new().with_graph_recording();
        let (mut executor, mut rt) = speculative_on("spec-replay-shares-step", true, rt);
        executor.refeed(packed_feed(&mut rt, 1, false), false);
        executor
            .capture_decode(
                &mut rt,
                verify_capture_runner("spec-replay-shares-step-geometry", &executor.kv),
                &[],
                false,
                true,
            )
            .expect("every verify step captures");
        serve_spec(&rt, &[2], &[9], &[11, 12, 13]);
        let step = verify_step(&executor.kv, 1, &[1], &[[1, 2, 3]]);
        let held = std::sync::Arc::clone(&step.kv_steps[0]);
        let own = held.max_lengths;
        let verify = executor.launch(&mut rt, step, None).expect("launches");
        let records = (executor.parts.as_ref())
            .map(|parts| &parts.inputs)
            .expect("an input set")
            .shape_records()
            .cloned()
            .expect("the verify step replayed at its shape");
        assert!(
            std::sync::Arc::ptr_eq(&verify.batch.kv_steps[0], &held),
            "the launched step is the scheduler's own"
        );
        assert_eq!(held.max_lengths, own, "the step keeps its own lengths");
        assert!(records.max_lengths[1] > own[1], "the reach aligns up");
        let bytes = (executor.parts.as_ref())
            .and_then(|parts| parts.inputs.host_bytes(engine_batch::Field::MaxCacheLength))
            .expect("the decoder takes a host cache bound");
        let staged = u32::from_le_bytes(bytes[..4].try_into().expect("a u32"));
        assert_eq!(
            staged, records.max_lengths[1],
            "the shape's bound is staged"
        );
        committed(&mut executor, &mut rt, verify);
    }

    /// A per-row narrowed step (rows at or above the floor, `w < K`) stages
    /// the same per-row query bound and dispatch records on the replay path
    /// as on the eager path: the eager path's steps carry the export's
    /// `K + 1` (the scheduler's stamp widens them), and the replay path's
    /// shape records must bound the query there too, or a replayed launch
    /// never computes the rows past `w + 1`.
    #[test]
    fn a_per_row_narrowed_step_stages_the_same_records_eager_and_replayed() {
        // The export's K; the ladder narrows a step to w = 1.
        let (k, w) = (3_usize, 1_usize);
        let rt = FakeBridge::new().with_graph_recording();
        // A per-row decoder: the spec group carries the score carrier at K,
        // so the input set binds its drafts at K on every step.
        let tree = decoder_of(&per_row_spec_inputs(k), false);
        let (mut executor, mut rt) =
            speculative_over("spec-per-row-replay-parity", false, rt, &tree);
        let runner = per_row_capture_runner("spec-per-row-replay-parity", &executor.kv, k, w);
        executor
            .capture_decode(&mut rt, runner, &[], false, true)
            .expect("every verify step captures");
        // The narrowed step: two rows above the floor, its steps stamped at
        // the export's K + 1 by the scheduler's per-row widening.
        let step = per_row_verify_step(&executor.kv, 1, &[1, 2], k, w, 256);
        let records = (executor.capture.as_ref())
            .and_then(|capture| capture.replay_records(&step))
            .expect("a captured graph serves the narrowed step");
        let inputs = &mut Parts::live(&mut executor.parts).inputs;
        // The eager path: the step's own records, stamped at K + 1.
        inputs.update(&mut rt, &step);
        let eager = staged_records(inputs);
        // The replay path: the captured shape's records.
        inputs.stage_at_shape(Some(records));
        inputs.update(&mut rt, &step);
        let replayed = staged_records(inputs);
        inputs.stage_at_shape(None);
        assert_eq!(
            eager.max_prompt_length, replayed.max_prompt_length,
            "the query bound agrees between the eager and the replay path"
        );
        assert_eq!(
            eager.max_prompt_length,
            u32::try_from(k + 1).expect("a small width"),
            "both paths bound the query at the export's K + 1"
        );
        // The cache-length field differs by design: a replay aligns the
        // reach up to a probed length.
        let field = |records: &StagedVerifyRecords, at: usize| {
            records.dispatch.get(at).copied().unwrap_or_default()
        };
        assert_eq!(
            field(&eager, 1),
            field(&replayed, 1),
            "the dispatch records' query bounds agree between the two paths"
        );
        assert_eq!(
            field(&eager, 2),
            field(&replayed, 2),
            "the dispatch records' partition counts agree between the two paths"
        );
    }

    /// The MLA artifact: one latent cache whose group takes the device
    /// dispatch record and the host partition scalar.
    fn mla_artifact(test: &str) -> PipelineArtifact {
        let mut engine_config = test_support::engine_config();
        engine_config["speculative"] = test_support::speculative("greedy", "argmax");
        let dir = write_artifact(
            &temp_artifact(test),
            &graphs(),
            &serde_json::json!({
                "engine_config": engine_config,
                "kv_cache": {"page_size": 128, "caches": [
                    {"kind": "mla", "name": "", "dtype": "bfloat16",
                     "num_layers": 2, "num_q_heads": 64, "head_dim": 512,
                     "v_head_dim": null, "window_size": null, "slots_per_page": 128,
                     "sparse_indices_stride": null, "sparse_kv_form": null,
                     "stride_alignment": null, "scratch": false,
                     "kvcache_quant_config": null, "speculative_method": null,
                     "num_draft_tokens": 0,
                     "leaves": [{"leaf_id": "full_group", "group": "full",
                         "window_size": null,
                         "bytes_per_page": 2 * 128 * 512 * 2,
                         "stride_alignment": null}]}
                ]},
            }),
        );
        PipelineArtifact::load(&dir).expect("the MLA artifact loads")
    }

    /// The decoder the MLA cache feeds: the latent group's device
    /// dispatch record and host partition scalar, with the per-row score
    /// pair at the export's K.
    fn mla_per_row_tree(k: usize) -> engine_batch::Node {
        let input = |name: &str, dtype: &str, shape: serde_json::Value, device: &str| {
            serde_json::json!({"name": name, "dtype": dtype, "shape": shape,
                "device": device})
        };
        let kv_group = serde_json::json!([
            {"name": "kv_blocks", "dtype": "bfloat16",
             "shape": ["pages", 2, 2, 128, 1, 128], "device": "gpu:0", "buffer": true},
            input("cache_lengths", "uint32", serde_json::json!(["batch_size"]), "gpu:0"),
            input("lookup_table", "uint32",
                  serde_json::json!(["batch_size", "max_pages"]), "gpu:0"),
            input("max_prompt_length", "uint32", serde_json::json!([1]), "cpu:0"),
            input("max_cache_length", "uint32", serde_json::json!([1]), "cpu:0"),
            input("page_stride", "int64", serde_json::json!([1]), "cpu:0"),
            input("attention_dispatch_metadata", "int64", serde_json::json!([6]), "gpu:0"),
            input("mla_num_partitions", "int64", serde_json::json!([2]), "cpu:0"),
            input("mixed_step_split", "uint32", serde_json::json!([7]), "cpu:0"),
        ]);
        let mut spec = per_row_spec_inputs(k).to_vec();
        spec.push(serde_json::json!({
            "name": "draft_scores", "dtype": "float32",
            "shape": ["batch_size", k], "device": "gpu:0"
        }));
        spec.push(serde_json::json!({
            "name": "draft_score_coeffs", "dtype": "float32",
            "shape": [k + 1], "device": "gpu:0"
        }));
        serde_json::from_value(serde_json::json!([
            {"name": "batch", "kind": "ragged_batch", "children": [
                {"name": "tokens", "dtype": "int64", "shape": ["total_seq_len"],
                 "device": "gpu:0"},
                {"name": "row_offsets", "dtype": "uint32", "shape": ["rows"],
                 "device": "gpu:0"},
                {"name": "return_n_logits", "dtype": "int64", "shape": ["return_n_logits"],
                 "device": "cpu:0"}
            ]},
            {"name": "kv", "kind": "paged_kv", "children": [kv_group]},
            {"name": "spec", "kind": "spec_decode", "children": spec}
        ]))
        .expect("the MLA per-row decoder's inputs")
    }

    /// A per-row narrowed step over an MLA cache stages the same MLA
    /// partition scalar on the replay path as on the eager path: the scalar
    /// a captured graph bakes must be the one the eager step's own records
    /// derive, or a replayed launch splits differently than an eager one.
    #[test]
    fn a_per_row_narrowed_step_stages_the_same_mla_partitions_eager_and_replayed() {
        // The export's K; the ladder narrows a step to w = 1.
        let (k, w) = (3_usize, 1_usize);
        let mut rt = FakeBridge::new().with_graph_recording();
        let artifact = mla_artifact("spec-per-row-mla-parity");
        let bounds = LayoutBounds {
            n_devices: 1,
            data_parallel_degree: 1,
            max_seq_len: 512,
            max_batch_size: 16,
            prefix_caching: false,
            image_row_bytes: None,
            draft_query_len: 0,
        };
        let cache = UnifiedKvCache::from_layout(&artifact.kv_cache, &bounds, 256 << 20)
            .expect("the MLA layout plans");
        cache.allocate(&mut rt).expect("the fake arena allocates");
        let kv = UnifiedKv::new(cache);
        let tree = mla_per_row_tree(k);
        let mut executor = executor_on(
            "spec-per-row-mla-parity",
            &mut rt,
            &tree,
            kv.clone(),
            |weights| {
                Model::fake_spec(ModelHandle::test_sentinel(3), SpecDecoder::fake(k), weights)
            },
        );
        let runner = crate::artifact::capture::CaptureRunner::new(
            engine_kv::KvTree::new(
                &artifact.kv_cache,
                executor.kv.cache().attention().expect("an attention cache"),
            )
            .expect("the tree builds"),
            1,
            16,
            vec![w, k],
            None,
            512,
        )
        .with_per_row_query(Some(k + 1));
        executor
            .capture_decode(&mut rt, runner, &[], false, true)
            .expect("every per-row shape captures");
        // The narrowed step, its rows' reach on a probed length.
        let step = per_row_verify_step(&executor.kv, 1, &[1, 2], k, w, 256);
        let records = (executor.capture.as_ref())
            .and_then(|capture| capture.replay_records(&step))
            .expect("a captured graph serves the narrowed step");
        let inputs = &mut Parts::live(&mut executor.parts).inputs;
        // The eager path: the step's own records, stamped at K + 1.
        inputs.update(&mut rt, &step);
        let eager = staged_records(inputs);
        // The replay path: the captured shape's records.
        inputs.stage_at_shape(Some(records));
        inputs.update(&mut rt, &step);
        let replayed = staged_records(inputs);
        inputs.stage_at_shape(None);
        assert_eq!(
            eager.max_prompt_length,
            u32::try_from(k + 1).expect("a small width"),
            "the eager step bounds the query at the export's K + 1"
        );
        assert_eq!(
            eager.max_prompt_length, replayed.max_prompt_length,
            "the query bound agrees between the eager and the replay path"
        );
        assert_eq!(
            eager.mla_partitions, replayed.mla_partitions,
            "the MLA partition scalars agree between the two paths"
        );
        assert!(
            !eager.mla_partitions.is_empty(),
            "the MLA group stages its partition scalar: {:?}",
            eager.mla_partitions
        );
    }

    /// The `spec_decode` inputs of a per-row verify's graph: the plain
    /// group's, plus the score carrier and its coefficients at the export's
    /// width `k`.
    fn per_row_spec_inputs(k: usize) -> [serde_json::Value; 9] {
        let mut inputs = spec_inputs().to_vec();
        inputs.push(serde_json::json!({
            "name": "draft_scores", "dtype": "float32",
            "shape": ["batch_size", k], "device": "gpu:0"
        }));
        inputs.push(serde_json::json!({
            "name": "draft_score_coeffs", "dtype": "float32",
            "shape": [k + 1], "device": "gpu:0"
        }));
        inputs.try_into().expect("nine inputs")
    }

    /// The capture runner of a per-row export: the ladder's widths `[w, K]`
    /// floored at two rows, its records and probes bounded at the export's
    /// `K + 1`.
    fn per_row_capture_runner(test: &str, kv: &UnifiedKv, k: usize, w: usize) -> CaptureRunner {
        let dir = write_artifact(&temp_artifact(test), &graphs(), &serde_json::json!({}));
        let artifact = PipelineArtifact::load(&dir).expect("the artifact loads");
        let cache = kv.cache();
        let tree = engine_kv::KvTree::new(
            &artifact.kv_cache,
            cache.attention().expect("an attention cache"),
        )
        .expect("the tree builds");
        CaptureRunner::new(tree, 1, 16, vec![w, k], None, 512)
            .with_per_row_query(Some(k + 1))
            .with_floor(2, vec![k])
    }

    /// A per-row narrowed verify step of the requests `ids`: `w` of the
    /// export's `k` drafts verified, each row `cache_len` tokens in, its
    /// steps stamped at the export's `k + 1` as the scheduler's per-row
    /// stamp widens them, its score carrier at `k`.
    fn per_row_verify_step(
        kv: &UnifiedKv,
        forward: u64,
        ids: &[u64],
        k: usize,
        w: usize,
        cache_len: u32,
    ) -> ReadyBatch {
        let mut step = ReadyBatch {
            batch_id: 100 + forward,
            spec_plan: SpecStepPlan::Verify { k: w },
            ..ReadyBatch::default()
        };
        step.row_offsets.push(0);
        let decode_width = u32::try_from(k + 1).expect("a small width");
        let mut rows = Vec::new();
        for &id in ids {
            let tokens = vec![1; cache_len as usize];
            let cache = kv.cache();
            cache
                .admit(&KvAdmit {
                    id: RequestId(id),
                    tokens: &tokens,
                    media: &[],
                    through: cache_len,
                    replica: 0,
                    hint: None,
                })
                .expect("admit");
            cache.grow(RequestId(id), cache_len, 0).expect("grow");
            rows.push(BatchRow {
                id: RequestId(id),
                cache_len,
                query_len: decode_width,
                phase: StepPhase::Decode,
                speculative: true,
                discarded_tail: 0,
            });
            step.sequences.push(SequenceInfo {
                id: RequestId(id),
                active_tokens: smallvec![1],
                cached_token_count: cache_len as usize,
                ..SequenceInfo::default()
            });
            step.tokens.push(1);
            step.row_offsets
                .push(u32::try_from(step.tokens.len()).expect("small batch"));
        }
        let row_count = rows.len();
        step.set_spec_draft_tokens((0..row_count).map(|_| smallvec![1; k]).collect(), k)
            .expect("one row of K drafts per row");
        step.set_spec_per_row_verify(
            (0..row_count).map(|_| smallvec![0.25; k]).collect(),
            k,
            smallvec![0.5, 1.0, 2.0, 3.0],
        )
        .expect("the carrier's shape");
        let built = kv.cache().build_step(&BatchView {
            forward,
            rows: &rows,
            pad_to: rows.len(),
            decode_width,
        });
        step.attach_kv_steps([built], kv.bindings());
        step
    }

    /// The records a staging just wrote for the verify's host inputs: the
    /// query bound and the dispatch record.
    fn staged_records(inputs: &PlannedInputSet) -> StagedVerifyRecords {
        let host_u32 = |field| {
            let bytes = inputs.host_bytes(field).expect("the decoder takes it");
            u32::from_le_bytes(bytes[..4].try_into().expect("a u32"))
        };
        let host_i64s = |field| {
            inputs.host_bytes(field).map(|bytes| {
                bytes
                    .as_chunks::<8>()
                    .0
                    .iter()
                    .map(|chunk| i64::from_le_bytes(*chunk))
                    .collect()
            })
        };
        StagedVerifyRecords {
            max_prompt_length: host_u32(engine_batch::Field::MaxPromptLength),
            dispatch: host_i64s(engine_batch::Field::AttentionDispatchMetadata).unwrap_or_default(),
            mla_partitions: host_i64s(engine_batch::Field::MlaNumPartitions).unwrap_or_default(),
        }
    }

    /// The host records a verify step's staging writes, for the parity
    /// check.
    struct StagedVerifyRecords {
        max_prompt_length: u32,
        dispatch: Vec<i64>,
        mla_partitions: Vec<i64>,
    }

    /// A context step launched behind a verify step that replayed at its
    /// captured shape stages its own summed lengths, not the shape's.
    #[test]
    fn a_context_step_behind_a_replayed_verify_step_stages_its_own_lengths() {
        let rt = FakeBridge::new().with_graph_recording();
        let (mut executor, mut rt) = speculative_on("spec-context-after-replay", true, rt);
        executor.refeed(packed_feed(&mut rt, 1, false), false);
        executor
            .capture_decode(
                &mut rt,
                verify_capture_runner("spec-context-after-replay-geometry", &executor.kv),
                &[],
                false,
                true,
            )
            .expect("every verify step captures");
        serve_spec(&rt, &[2], &[9], &[11, 12, 13]);
        let verify = executor
            .launch(
                &mut rt,
                verify_step(&executor.kv, 1, &[1], &[[1, 2, 3]]),
                None,
            )
            .expect("launches");
        let inputs = |executor: &ModelExecutor| {
            (executor.parts.as_ref())
                .map(|parts| &parts.inputs)
                .expect("an input set")
                .shape_records()
                .is_some()
        };
        assert!(inputs(&executor), "the verify step replayed at its shape");
        let before = executor.overlap_launch_count();
        let prompt = executor
            .launch(&mut rt, context_step(&executor.kv, 2, &[5]), Some(&verify))
            .expect("launches");
        assert_eq!(executor.overlap_launch_count(), before + 1, "on the chain");
        assert!(
            !inputs(&executor),
            "the context step stages its own lengths"
        );
        committed(&mut executor, &mut rt, verify);
        committed(&mut executor, &mut rt, prompt);
    }

    /// A mixed verify step rides the chain only on an engine that schedules
    /// them, and the scheduler is told so: otherwise the scheduler plans
    /// none, and one that arrives fails its launch. A mixed step that resumes
    /// a cached prompt under successor replay rides it too.
    #[test]
    fn a_mixed_step_rides_the_chain_only_on_an_engine_that_schedules_them() {
        let (mut executor, mut rt) = speculative("spec-verify-chain-mixed", true);
        let mut mixed = verify_step(&executor.kv, 1, &[1, 2], &[[1, 2, 3], [4, 5, 6]]);
        mixed.sequences[1].is_prefilling = true;
        assert!(mixed.is_mixed());
        executor.refeed(packed_feed(&mut rt, 1, false), false);
        assert!(!executor.spec_steps().expect("on the chain").mixed_batches);
        let err = executor
            .launch(&mut rt, mixed.clone(), None)
            .expect_err("no mixed steps scheduled");
        assert!(err.to_string().contains("schedules none"), "{err}");
        assert!(forwards(&rt).is_empty(), "nothing ran synchronously");
        executor.refeed(packed_feed(&mut rt, 1, false), true);
        assert!(executor.spec_steps().expect("on the chain").mixed_batches);
        assert!(executor.takes_verify_step(&mixed));

        executor.successor_replay = true;
        mixed.sequences[1].cached_token_count = 2;
        assert!(
            executor.takes_verify_step(&mixed),
            "a resumed cached prompt stages its replay on the chain"
        );
    }

    /// Under capture, a verify step on the chain replays its captured graph,
    /// fed in place first: the feed is on the stream before the replay, and
    /// the steps commit what the eager chain commits.
    #[test]
    fn a_captured_verify_step_replays_behind_its_feed() {
        let rt = FakeBridge::new().with_graph_recording();
        let (mut executor, mut rt) = speculative_on("spec-verify-chain-captured", true, rt);
        executor.refeed(packed_feed(&mut rt, 1, false), false);
        executor
            .capture_decode(
                &mut rt,
                verify_capture_runner("spec-verify-chain-captured-geometry", &executor.kv),
                &[],
                false,
                true,
            )
            .expect("every verify step captures");
        assert!(executor.graph_captured_count() > 0);
        let replays = |rt: &FakeBridge| {
            (rt.graph_calls().iter())
                .filter(|(call, _)| *call == "replay")
                .count()
        };
        let before = replays(&rt);

        serve_spec(&rt, &[2], &[9], &[11, 12, 13]);
        let first = verify_step(&executor.kv, 1, &[1], &[[1, 2, 3]]);
        let a = executor
            .launch(&mut rt, first.clone(), None)
            .expect("launches");
        serve_spec(&rt, &[3], &[20], &[31, 32, 33]);
        let order = rt.execution_order().len();
        let b = executor
            .launch(&mut rt, again(&first, 2, &[[0; WIDTH]]), Some(&a))
            .expect("launches");
        assert_eq!(replays(&rt) - before, 2, "both steps replay");
        assert_eq!(
            rt.execution_order()[order..][..3],
            ["execute", "await", "replay"],
            "the feed is submitted before the replay"
        );
        assert_eq!(
            committed(&mut executor, &mut rt, a),
            (vec![vec![1, 2, 9]], vec![vec![11, 12, 13]])
        );
        assert_eq!(
            committed(&mut executor, &mut rt, b).0,
            vec![vec![11, 12, 13, 20]]
        );
    }

    /// A verify step behind a context step in flight never syncs, whether it
    /// replays its captured graph or launches eagerly, and rides the chain.
    #[test]
    fn a_verify_step_behind_a_context_step_never_syncs() {
        for captured in [true, false] {
            let rt = FakeBridge::new().with_graph_recording();
            let (mut executor, mut rt) = speculative_on("spec-verify-gate-replay", true, rt);
            let feed = packed_feed(&mut rt, 1, false);
            executor.refeed(feed, false);
            if captured {
                executor
                    .capture_decode(
                        &mut rt,
                        verify_capture_runner("spec-verify-gate-replay-geometry", &executor.kv),
                        &[],
                        false,
                        true,
                    )
                    .expect("every verify step captures");
            }

            serve_spec(&rt, &[0], &[7], &[1, 2, 3]);
            let prompt = context_step(&executor.kv, 1, &[1]);
            let a = executor.launch(&mut rt, prompt, None).expect("launches");
            let next = joined(&executor.kv, 2, &[1], &[[0; WIDTH]]);
            assert!(executor.takes_verify_step(&next));
            serve_spec(&rt, &[2], &[9], &[11, 12, 13]);
            let before = rt.synchronize_devices_calls();
            let b = executor
                .launch(&mut rt, next, Some(&a))
                .expect("the verify step launches");
            assert_eq!(
                rt.synchronize_devices_calls(),
                before,
                "captured {captured}"
            );
            assert!(launched_on_the_chain(&b), "on the chain");
            committed(&mut executor, &mut rt, a);
            committed(&mut executor, &mut rt, b);
        }
    }

    /// A one-replica block-draft engine with capture
    /// on joins the rows of the context step in flight into the next verify
    /// step, on which the scheduler stamps no replica splits, at a cache reach
    /// between two probes. The step rides the chain, fed from that context
    /// step, and replays the graph captured at the probe above, instead of
    /// falling to the synchronous path that cannot run a row in flight.
    #[test]
    fn a_one_replica_verify_step_behind_a_context_step_replays_on_the_chain() {
        let rt = FakeBridge::new().with_graph_recording();
        let (mut executor, mut rt) = speculative_on("spec-joined-replay", true, rt);
        let feed = packed_feed(&mut rt, 1, false);
        executor.refeed(feed, false);
        executor
            .capture_decode(
                &mut rt,
                verify_capture_runner("spec-joined-replay-geometry", &executor.kv),
                &[],
                false,
                true,
            )
            .expect("every verify step captures");
        let replays = |rt: &FakeBridge| {
            (rt.graph_calls().iter())
                .filter(|(call, _)| *call == "replay")
                .count()
        };
        let before = replays(&rt);
        serve_spec(&rt, &[0], &[7], &[1, 2, 3]);
        let prompt = executor
            .launch(&mut rt, context_step(&executor.kv, 1, &[1]), None)
            .expect("the context step launches");
        serve_spec(&rt, &[2], &[9], &[11, 12, 13]);
        let joined_step = joined(&executor.kv, 2, &[1], &[[0; WIDTH]]);
        assert!(joined_step.data_parallel_splits.is_empty());
        let decode = executor
            .launch(&mut rt, joined_step, Some(&prompt))
            .expect("the joined verify step launches");
        assert!(launched_on_the_chain(&decode), "on the chain");
        assert_eq!(replays(&rt) - before, 1, "the verify step replays");
        assert_eq!(
            committed(&mut executor, &mut rt, prompt),
            (vec![vec![7]], vec![vec![1, 2, 3]])
        );
        assert_eq!(
            committed(&mut executor, &mut rt, decode),
            (vec![vec![1, 2, 9]], vec![vec![11, 12, 13]])
        );
    }

    /// A data-parallel verify step whose replicas are uneven rides the chain
    /// padded to its captured shape: each replica grows to the widest one's
    /// rows with inert rows on the null page, the graph replays, and the step
    /// retires as the batch the scheduler built, its pad rows' outputs dropped.
    #[test]
    fn an_uneven_data_parallel_verify_step_replays_padded_on_the_chain() {
        use crate::artifact::test_fixtures as fixture;
        let artifact = fixture::artifact(2, 8, 4096);
        let mut rt = FakeBridge::new()
            .with_graph_recording()
            .with_execute_recording()
            .with_host_pads()
            .with_host_pad_copies();
        let kv = fixture::cache(&artifact, &mut rt);
        let plan = fixture::capture_plan_with(&artifact, false);
        let inputs = PlannedInputSet::new(8, 1, &plan, &mut rt, &kv, None, false)
            .expect("bound from the plan");
        let model = Model::fake_spec(
            ModelHandle::test_sentinel(3),
            SpecDecoder::fake(7),
            weights("uneven-dp-verify"),
        );
        let mut executor = ModelExecutor::new(model, None, inputs, None, kv.clone(), false);
        let feed = packed_feed(&mut rt, 2, false);
        executor.overlap_speculative(&mut rt, feed, 8, false);
        executor.capture = Some(fixture::runner(&artifact, &kv));
        warm_capture(&mut executor, &mut rt);
        assert!(executor.graph_captured_count() > 0);
        let replays = |rt: &FakeBridge| {
            (rt.graph_calls().iter())
                .filter(|(call, _)| *call == "replay")
                .count()
        };
        let before = replays(&rt);
        // One row on replica 0 and two on replica 1: two rows a replica once
        // padded, the pad row second. It accepts nothing and proposes 99s.
        let drafts: Vec<i64> = (0..4).flat_map(|row| [10 * row; 7]).collect();
        serve_spec(&rt, &[0, 0, 0, 0], &[9, 99, 10, 11], &drafts);
        assert!(unified_warmup::verify(
            &mut rt,
            &kv,
            &[1, 2],
            32,
            7,
            |rt, batch| {
                assert_eq!(batch.data_parallel_splits.as_slice(), [0, 1, 3]);
                let launched = executor
                    .launch(rt, batch.clone(), None)
                    .expect("the uneven step launches");
                assert!(launched_on_the_chain(&launched), "on the chain");
                assert_eq!(launched.batch.batch_size(), 4, "padded to two a replica");
                let result = executor.retire(rt, launched).expect("the step retires");
                assert_eq!(result.batch.batch_size(), 3, "the scheduled rows");
                let tokens: Vec<i64> = (result.sampled_tokens.iter())
                    .map(|row| row.last().and_then(|token| token.get()).expect("a token"))
                    .collect();
                assert_eq!(tokens, [9, 10, 11], "the pad row's token is dropped");
                let proposed: Vec<i64> = (result.spec_next_draft_tokens.as_ref())
                    .expect("drafts")
                    .iter()
                    .map(|row| row[0])
                    .collect();
                assert_eq!(proposed, [0, 20, 30]);
                true
            }
        ));
        assert_eq!(replays(&rt) - before, 1, "the padded step replays");
    }

    /// A replayed verify step whose outputs no pad took reads them at launch:
    /// the next step's replay rewrites the capture's buffers before this step
    /// retires, and its retire still commits its own outputs.
    #[test]
    fn a_replayed_verify_step_without_pads_reads_its_outputs_at_launch() {
        let rt = FakeBridge::new().with_graph_recording();
        let (mut executor, mut rt) = speculative_on("spec-verify-replay-blocking", true, rt);
        executor.refeed(packed_feed(&mut rt, 1, false), false);
        executor
            .capture_decode(
                &mut rt,
                verify_capture_runner("spec-verify-replay-blocking-geometry", &executor.kv),
                &[],
                false,
                true,
            )
            .expect("every verify step captures");

        serve_spec(&rt, &[2], &[9], &[11, 12, 13]);
        rt.fail_next_host_pad_copies(3);
        let first = verify_step(&executor.kv, 1, &[1], &[[1, 2, 3]]);
        let a = executor
            .launch(&mut rt, first.clone(), None)
            .expect("launches");
        // The second replay rewrites the outputs the first one left.
        serve_spec(&rt, &[3], &[20], &[31, 32, 33]);
        let b = executor
            .launch(&mut rt, again(&first, 2, &[[0; WIDTH]]), Some(&a))
            .expect("launches");
        assert_eq!(
            committed(&mut executor, &mut rt, a),
            (vec![vec![1, 2, 9]], vec![vec![11, 12, 13]])
        );
        assert_eq!(
            committed(&mut executor, &mut rt, b).0,
            vec![vec![11, 12, 13, 20]]
        );
    }

    /// The artifact executor with capture on and the feed armed: the shape
    /// the timing feed's tests bracket.
    fn timing_feed_executor(test: &str) -> (ModelExecutor, FakeBridge) {
        let rt = FakeBridge::new().with_graph_recording();
        let (mut executor, mut rt) = timing_speculative(test, true, rt);
        executor.refeed(packed_feed(&mut rt, 1, false), false);
        executor
            .capture_decode(
                &mut rt,
                timing_capture_runner(&executor.kv, &[WIDTH], 1),
                &[],
                false,
                false,
            )
            .expect("every verify step captures");
        arm_through_the_sweep(&mut executor, &mut rt);
        (executor, rt)
    }

    /// No chain: every verify step runs through `execute`, as under
    /// `--no-overlap`.
    fn timing_synchronous_executor(test: &str, rows: usize) -> (ModelExecutor, FakeBridge) {
        let rt = FakeBridge::new().with_graph_recording();
        let (mut executor, mut rt) = timing_speculative(test, false, rt);
        executor
            .capture_decode(
                &mut rt,
                timing_capture_runner(&executor.kv, &[WIDTH], rows),
                &[],
                false,
                false,
            )
            .expect("every verify step captures");
        arm_through_the_sweep(&mut executor, &mut rt);
        (executor, rt)
    }

    /// Arms the live cost feed through the boot's sweep, the production gate:
    /// `boot::run_verify_cost_sweep` calls the same method with the boot's
    /// knobs.
    fn arm_through_the_sweep(executor: &mut ModelExecutor, rt: &mut FakeBridge) {
        // The sweep's readback reads the outputs a served step reads.
        serve_spec(rt, &[2], &[9], &[11, 12, 13]);
        executor.sweep_verify_costs(
            rt,
            &VerifyCostSweep {
                adaptive: true,
                floor: 1,
                cost_context_length: TIMING_CAPTURE_LENGTH,
                max_seq_len: TIMING_CAPTURE_LENGTH,
                plan_max_seq_len: executor.kv.cache().plan().max_seq_len as usize,
                timing_reserve: WIDTH + 1,
            },
        );
    }

    /// The artifact overlap feed brackets the replay alone: the window the
    /// pair times holds the feed's start record, the replayed graph and the
    /// end record, with the chain's readback after it and no timed record
    /// beyond the end; the observation rides the second step's retire,
    /// whose sync follows the first step's end event.
    #[test]
    fn the_artifact_overlap_feed_brackets_the_replay_alone() {
        let (mut executor, mut rt) = timing_feed_executor("spec-timing-overlap");
        serve_spec(&rt, &[2], &[9], &[11, 12, 13]);
        let first = verify_step(&executor.kv, 1, &[1], &[[1, 2, 3]]);
        let timed_before = rt.recorded_timed_event_count();
        let order_before = rt.execution_order().len();
        let a = executor
            .launch(&mut rt, first.clone(), None)
            .expect("launches");
        // The bracket straddles the chain's replay alone: the only later
        // record is the chain's own readback event.
        {
            let window = &rt.execution_order()[order_before..];
            let replay = window
                .iter()
                .position(|tag| *tag == "replay")
                .expect("the chain launch replays the captured graph");
            assert_eq!(
                window[replay - 1],
                "record",
                "the start event records immediately before the replay"
            );
            assert_eq!(
                window[replay + 1],
                "record",
                "the end event records immediately after the replay"
            );
            assert_eq!(
                window[replay + 2..],
                ["record"],
                "only the chain's own readback event records after the bracket: {window:?}"
            );
            assert_eq!(
                rt.recorded_timed_event_count() - timed_before,
                2,
                "the feed's two events alone are timed"
            );
        }
        serve_spec(&rt, &[3], &[20], &[31, 32, 33]);
        let b = executor
            .launch(&mut rt, again(&first, 2, &[[0; WIDTH]]), Some(&a))
            .expect("launches");
        let queried = rt.queried_event_ids().len();
        let result = executor.retire(&mut rt, a).expect("retires");
        assert!(
            result.step_timing.is_none(),
            "the step's own retire reads nothing"
        );
        assert_eq!(
            rt.queried_event_ids().len(),
            queried,
            "nor queries its pair"
        );
        serve_spec(&rt, &[3], &[20], &[31, 32, 33]);
        let c = executor
            .launch(&mut rt, again(&first, 3, &[[0; WIDTH]]), Some(&b))
            .expect("launches");
        rt.set_next_event_elapsed_ms(4.0);
        let result = executor.retire(&mut rt, b).expect("retires");
        let timing = result.step_timing.expect("the first step's observation");
        assert_eq!(timing.width, WIDTH);
        assert_eq!(timing.rows, 1);
        assert!(timing.captured, "the chain's launch replayed");
        assert!((timing.seconds - 0.004).abs() < 1e-9);
        executor.retire(&mut rt, c).expect("retires");
    }

    /// A chain launch that refuses is uncounted and abandons its bracket: the
    /// first step's pair still waits for the retire behind it and observes
    /// there.
    #[test]
    fn a_failed_artifact_launch_leaves_the_feed_observable() {
        std::thread::Builder::new()
            .stack_size(16 << 20)
            .spawn(failed_artifact_launch_leaves_the_feed_observable)
            .expect("the big-stack thread spawns")
            .join()
            .expect("the test body does not panic");
    }

    fn failed_artifact_launch_leaves_the_feed_observable() {
        let (mut executor, mut rt) = timing_feed_executor("spec-timing-failed-launch");
        serve_spec(&rt, &[2], &[9], &[11, 12, 13]);
        let first = verify_step(&executor.kv, 1, &[1], &[[1, 2, 3]]);
        let a = executor
            .launch(&mut rt, first.clone(), None)
            .expect("launches");
        // A feed that scatters the previous step's draft scores cannot read
        // them from a predecessor launched without scores: the launch refuses.
        executor.refeed(packed_feed(&mut rt, 1, true), false);
        let failed = executor.launch(&mut rt, again(&first, 2, &[[0; WIDTH]]), Some(&a));
        assert!(
            matches!(failed, Err(OverlapError(_))),
            "the chain launch refuses the feed it cannot resolve"
        );
        // The refusal counts as no launch, so the first step's own retire
        // still reads nothing, and the feed is not wedged.
        executor.refeed(packed_feed(&mut rt, 1, false), false);
        serve_spec(&rt, &[3], &[20], &[31, 32, 33]);
        let b = executor
            .launch(&mut rt, again(&first, 3, &[[0; WIDTH]]), Some(&a))
            .expect("launches");
        rt.set_next_event_elapsed_ms(4.0);
        let result = executor.retire(&mut rt, a).expect("retires");
        assert!(
            result.step_timing.is_none(),
            "the step's own retire reads nothing"
        );
        serve_spec(&rt, &[3], &[20], &[31, 32, 33]);
        let c = executor
            .launch(&mut rt, again(&first, 4, &[[0; WIDTH]]), Some(&b))
            .expect("launches");
        let result = executor.retire(&mut rt, b).expect("retires");
        let timing = result.step_timing.expect("the first step's sample");
        assert_eq!(timing.width, WIDTH);
        assert!(timing.captured, "the chain's launch replayed");
        assert!((timing.seconds - 0.004).abs() < 1e-9);
        executor.retire(&mut rt, c).expect("retires");
    }

    /// The artifact route's captured graph is keyed at the plan width
    /// (`q = 1 + plan width`), so the graph binds the plan width.
    #[test]
    fn an_artifact_narrowed_step_times_at_its_plan_width() {
        let rt = FakeBridge::new().with_graph_recording();
        let (mut executor, mut rt) = timing_speculative("spec-timing-narrowed", true, rt);
        executor.refeed(packed_feed(&mut rt, 1, false), false);
        executor
            .capture_decode(
                &mut rt,
                timing_capture_runner(&executor.kv, &[1, WIDTH], 1),
                &[],
                false,
                false,
            )
            .expect("every verify step captures");
        arm_through_the_sweep(&mut executor, &mut rt);
        serve_spec(&rt, &[1], &[9], &[11, 12, 13]);
        let mut narrowed = verify_step(&executor.kv, 1, &[1], &[[1, 2, 3]]);
        narrowed.spec_plan = SpecStepPlan::Verify { k: 1 };
        narrowed.spec_draft_tokens = Some(smallvec![smallvec![1]]);
        let a = executor
            .launch(&mut rt, narrowed.clone(), None)
            .expect("launches");
        serve_spec(&rt, &[3], &[20], &[31, 32, 33]);
        let second = verify_step(&executor.kv, 2, &[2], &[[0; WIDTH]]);
        let b = executor
            .launch(&mut rt, second.clone(), Some(&a))
            .expect("launches");
        executor.retire(&mut rt, a).expect("retires");
        serve_spec(&rt, &[3], &[20], &[31, 32, 33]);
        let c = executor
            .launch(&mut rt, again(&second, 3, &[[0; WIDTH]]), Some(&b))
            .expect("launches");
        rt.set_next_event_elapsed_ms(4.0);
        let result = executor.retire(&mut rt, b).expect("retires");
        let timing = result.step_timing.expect("the narrowed step's observation");
        assert_eq!(timing.width, 1, "the artifact graph binds the plan width");
        assert_eq!(timing.rows, 1);
        assert!(timing.captured, "the chain's launch replayed");
        executor.retire(&mut rt, c).expect("retires");
    }

    /// The artifact sync feed brackets the replay alone: a captured verify
    /// step that runs through `execute` records the feed's two events before
    /// the spec finish's readback (the boot window), and the observation
    /// resolves one step late.
    #[test]
    fn the_artifact_sync_feed_brackets_the_replay_window() {
        // The engine loop runs launches on a 16 MiB stack; a debug launch
        // outgrows a test thread's default 2 MiB.
        std::thread::Builder::new()
            .stack_size(16 << 20)
            .spawn(artifact_sync_feed_window)
            .expect("the big-stack thread spawns")
            .join()
            .expect("the test body does not panic");
    }

    fn artifact_sync_feed_window() {
        let (mut executor, mut rt) = timing_synchronous_executor("spec-timing-sync", 1);
        serve_spec(&rt, &[2], &[9], &[11, 12, 13]);
        let first = verify_step(&executor.kv, 1, &[1], &[[1, 2, 3]]);
        // The readback's first blocking copy runs after the window closes:
        // both events are recorded by then. The hook counts the records.
        let records_at_readback = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        // The boot sweep's own window events precede the step's.
        let boot_records = rt
            .execution_order()
            .iter()
            .filter(|&&tag| tag == "record")
            .count();
        {
            let seen = std::sync::Arc::clone(&records_at_readback);
            rt.set_device_wait_hook(move |order| {
                let records = order.iter().filter(|&&tag| tag == "record").count() - boot_records;
                let mut seen = seen.lock().expect("the readback hook owns the only lock");
                if seen.is_empty() {
                    seen.push(records);
                }
            });
        }
        let events_before = rt.recorded_event_ids().len();
        let result = synchronously(&mut executor, &mut rt, first.clone());
        assert_eq!(
            rt.recorded_event_ids().len() - events_before,
            2,
            "the feed's two bracket events, no chain readback event"
        );
        assert!(
            result.step_timing.is_none(),
            "the first step's own result carries no observation yet"
        );
        assert_eq!(
            records_at_readback
                .lock()
                .expect("the test thread owns the only lock")
                .as_slice(),
            &[2],
            "the readback ran outside the window: both events were recorded"
        );

        // The poll precedes the step's readback and reads only the previous
        // step's pair, which its own readback drained.
        let queries_at_readback = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        {
            let seen = std::sync::Arc::clone(&queries_at_readback);
            rt.set_device_wait_hook(move |order| {
                let queries = order.iter().filter(|&&tag| tag == "query").count();
                seen.lock()
                    .expect("the readback hook owns the only lock")
                    .push(queries);
            });
        }
        serve_spec(&rt, &[3], &[20], &[31, 32, 33]);
        rt.set_next_event_elapsed_ms(5.0);
        let result = synchronously(&mut executor, &mut rt, again(&first, 2, &[[0; WIDTH]]));
        assert_eq!(
            queries_at_readback
                .lock()
                .expect("the test thread owns the only lock")
                .first(),
            Some(&2),
            "the poll read the previous pair's two events before this step's readback"
        );
        let timing = result.step_timing.expect("the first step's observation");
        assert_eq!(timing.width, WIDTH, "the width comes from the step's plan");
        assert_eq!(timing.rows, 1, "the rows the graph ran");
        assert!(timing.captured, "the replay arm returned Some");
        assert!(
            (timing.seconds - 0.005).abs() < 1e-9,
            "the scripted elapsed"
        );

        // The poll adds no sync of its own: no feed event is ever
        // synchronized.
        let feed_events = rt.created_timed_event_ids();
        assert!(
            rt.synchronized_event_ids()
                .iter()
                .all(|id| !feed_events.contains(id)),
            "the poll synchronizes no feed event"
        );
    }

    /// Rows key per replica like the boot table: the fresh arm samples a
    /// two-replica step and keys the widest replica's one row.
    #[test]
    fn the_artifact_sync_feed_keys_the_widest_replica_rows() {
        // The engine loop runs launches on a 16 MiB stack; a debug launch
        // outgrows a test thread's default 2 MiB.
        std::thread::Builder::new()
            .stack_size(16 << 20)
            .spawn(artifact_sync_feed_widest_replica_rows)
            .expect("the big-stack thread spawns")
            .join()
            .expect("the test body does not panic");
    }

    fn artifact_sync_feed_widest_replica_rows() {
        let (mut executor, mut rt) = timing_synchronous_executor("spec-timing-sync-padded", 2);
        serve_spec(&rt, &[3, 3], &[20, 21], &[31, 32, 33, 34, 35, 36]);
        let mut two = verify_step(&executor.kv, 1, &[2, 3], &[[0; WIDTH]; 2]);
        two.data_parallel_splits = smallvec![0, 1, 2];
        synchronously(&mut executor, &mut rt, two);
        serve_spec(&rt, &[3], &[20], &[31, 32, 33]);
        rt.set_next_event_elapsed_ms(6.0);
        let one = verify_step(&executor.kv, 2, &[4], &[[0; WIDTH]]);
        let result = synchronously(&mut executor, &mut rt, one);
        let timing = result
            .step_timing
            .expect("the sampled step's observation, resolved by the next step");
        assert_eq!(
            timing.rows, 1,
            "the widest replica's rows, not the padded batch's total"
        );
    }

    /// The artifact feed opens no bracket for a context step and none at all
    /// on an unarmed boot: only a captured decode verify step is timed.
    #[test]
    fn the_artifact_feed_brackets_no_context_step_and_no_unarmed_boot() {
        // The engine loop runs launches on a 16 MiB stack; a debug launch
        // outgrows a test thread's default 2 MiB.
        std::thread::Builder::new()
            .stack_size(16 << 20)
            .spawn(artifact_feed_gates)
            .expect("the big-stack thread spawns")
            .join()
            .expect("the test body does not panic");
    }

    fn artifact_feed_gates() {
        let (mut executor, mut rt) = timing_feed_executor("spec-timing-context");
        serve_spec(&rt, &[0], &[7], &[1, 2, 3]);
        let events_before = rt.recorded_event_ids().len();
        let prompt = executor
            .launch(&mut rt, context_step(&executor.kv, 1, &[1]), None)
            .expect("the context step launches");
        assert_eq!(
            rt.recorded_event_ids().len() - events_before,
            1,
            "only the chain's own readback event; the feed adds no bracket"
        );
        executor.retire(&mut rt, prompt).expect("retires");

        // A Verify plan of width 0 opens no bracket either: the ladder holds
        // no width-0 cell, whatever the scheduler maps a zero width to.
        serve_spec(&rt, &[0], &[7], &[1, 2, 3]);
        let events_before = rt.recorded_event_ids().len();
        let mut zero = batch(&executor.kv, 2, &[4], false);
        zero.batch_id = 102;
        zero.spec_plan = SpecStepPlan::Verify { k: 0 };
        let zero = executor
            .launch(&mut rt, zero, None)
            .expect("the zero-width step runs");
        assert_eq!(
            rt.recorded_event_ids().len() - events_before,
            1,
            "only the chain's own readback event; a width-0 plan opens no bracket"
        );
        executor.retire(&mut rt, zero).expect("retires");

        drop(executor);
        drop(rt);

        // Unarmed: the same boot without arming records nothing.
        let rt = FakeBridge::new().with_graph_recording();
        let (mut executor, mut rt) = timing_speculative("spec-timing-unarmed", false, rt);
        executor
            .capture_decode(
                &mut rt,
                timing_capture_runner(&executor.kv, &[WIDTH], 1),
                &[],
                false,
                false,
            )
            .expect("every verify step captures");
        serve_spec(&rt, &[2], &[9], &[11, 12, 13]);
        let first = verify_step(&executor.kv, 1, &[1], &[[1, 2, 3]]);
        let result = synchronously(&mut executor, &mut rt, first.clone());
        assert!(
            rt.recorded_event_ids().is_empty(),
            "an unarmed boot records no events"
        );
        assert!(
            result.step_timing.is_none(),
            "an unarmed boot observes nothing"
        );
    }

    /// An eager artifact step records no pair: the chain's replay miss
    /// dropped its bracket, so the eager fallback it runs is untimed and
    /// no observation carries a captured=false tag on this route.
    #[test]
    fn an_eager_artifact_step_records_no_pair() {
        let (mut executor, mut rt) = timing_feed_executor("spec-timing-eager");
        serve_spec(&rt, &[0], &[9], &[11, 12, 13]);
        // The capture holds only the widest width: a narrowed plan misses.
        let mut narrowed = verify_step(&executor.kv, 1, &[1], &[[1, 2, 3]]);
        narrowed.spec_plan = SpecStepPlan::Verify { k: 1 };
        narrowed.spec_draft_tokens = Some(smallvec![smallvec![1]]);
        let records_before = rt.recorded_timed_event_count();
        let a = executor
            .launch(&mut rt, narrowed.clone(), None)
            .expect("launches");
        executor.retire(&mut rt, a).expect("retires");
        assert_eq!(
            rt.recorded_timed_event_count() - records_before,
            1,
            "the miss's bracket recorded only its start"
        );

        serve_spec(&rt, &[1], &[20], &[31, 32, 33]);
        let mut second = narrowed.clone();
        second.batch_id = 102;
        second.spec_draft_tokens = Some(smallvec![smallvec![0]]);
        let b = executor
            .launch(&mut rt, second.clone(), None)
            .expect("launches");
        executor.retire(&mut rt, b).expect("retires");
        serve_spec(&rt, &[1], &[20], &[31, 32, 33]);
        let mut third = second;
        third.batch_id = 103;
        let c = executor.launch(&mut rt, third, None).expect("launches");
        let result = executor.retire(&mut rt, c).expect("retires");
        assert!(
            result.step_timing.is_none(),
            "the miss's dropped bracket left no pair to observe"
        );
    }

    /// A decode step of the requests `ids` whose prompt (4 tokens) the step
    /// before finished, verifying `drafts`: each row starts at its prompt's
    /// end.
    fn joined(kv: &UnifiedKv, forward: u64, ids: &[u64], drafts: &[[i64; WIDTH]]) -> ReadyBatch {
        let mut batch = ReadyBatch::default();
        batch.row_offsets.push(0);
        let mut rows = Vec::new();
        for &id in ids {
            kv.cache().grow(RequestId(id), 5, 0).expect("grow");
            rows.push(BatchRow {
                id: RequestId(id),
                cache_len: 4,
                query_len: 1,
                phase: StepPhase::Decode,
                speculative: false,
                discarded_tail: 0,
            });
            batch.sequences.push(SequenceInfo {
                id: RequestId(id),
                active_tokens: smallvec![1],
                cached_token_count: 4,
                ..Default::default()
            });
            batch.tokens.push(1);
            batch
                .row_offsets
                .push(u32::try_from(batch.tokens.len()).expect("small batch"));
        }
        let step = kv.cache().build_step(&BatchView {
            forward,
            rows: &rows,
            pad_to: rows.len(),
            decode_width: 1,
        });
        batch.attach_kv_steps([step], kv.bindings());
        batch.batch_id = 100 + forward;
        batch.spec_plan = SpecStepPlan::Verify { k: WIDTH };
        batch.spec_draft_tokens = Some(
            drafts
                .iter()
                .map(|row| row.iter().copied().collect())
                .collect(),
        );
        batch
    }

    /// A verify step behind a context step in flight rides the chain, and a
    /// row whose prompt the context step finished verifies the drafts that
    /// step proposed, not the placeholders the host staged: it commits what
    /// it would behind the context step's commit.
    #[test]
    fn a_verify_step_behind_a_context_step_verifies_its_drafts() {
        let (mut executor, mut rt) = speculative("spec-verify-behind-context", true);
        executor.refeed(packed_feed(&mut rt, 1, false), false);
        serve_spec(&rt, &[0], &[7], &[1, 2, 3]);
        let prompt = executor
            .launch(&mut rt, context_step(&executor.kv, 1, &[1]), None)
            .expect("the context step launches");
        serve_spec(&rt, &[2], &[9], &[11, 12, 13]);
        let decode = executor
            .launch(
                &mut rt,
                joined(&executor.kv, 2, &[1], &[[0; WIDTH]]),
                Some(&prompt),
            )
            .expect("the verify step launches");
        assert_eq!(executor.overlap_launch_count(), 2, "both ride the chain");
        assert!(launched_on_the_chain(&decode));
        assert_eq!(
            committed(&mut executor, &mut rt, prompt),
            (vec![vec![7]], vec![vec![1, 2, 3]])
        );
        assert_eq!(
            committed(&mut executor, &mut rt, decode),
            (vec![vec![1, 2, 9]], vec![vec![11, 12, 13]])
        );
    }

    /// A mixed step: a 300-token prompt chunk of `prompt` beside a verify
    /// row of `verify` with its `drafts`, the batch a DCP layout serves.
    /// The prompt row's query runs past the split's decode cap, so the
    /// record the cache builds for the step splits; without `split` the
    /// step carries zeros, the record of a step the ops serve unsplit.
    fn mixed_step(
        kv: &UnifiedKv,
        forward: u64,
        prompt: u64,
        verify: u64,
        drafts: &[[i64; WIDTH]],
        split: bool,
    ) -> ReadyBatch {
        let mut batch = ReadyBatch::default();
        batch.row_offsets.push(0);
        let mut rows = Vec::new();
        for (id, cached, query, prefill) in [(prompt, 0, 300, true), (verify, 4, 1, false)] {
            let tokens = vec![1; (cached + query) as usize];
            let cache = kv.cache();
            cache
                .admit(&KvAdmit {
                    id: RequestId(id),
                    tokens: &tokens,
                    media: &[],
                    through: cached + query,
                    replica: 0,
                    hint: None,
                })
                .expect("admit");
            cache.grow(RequestId(id), cached + query, 0).expect("grow");
            rows.push(BatchRow {
                id: RequestId(id),
                cache_len: cached,
                query_len: query,
                phase: if prefill {
                    StepPhase::Prefill
                } else {
                    StepPhase::Decode
                },
                speculative: false,
                discarded_tail: 0,
            });
            batch.sequences.push(SequenceInfo {
                id: RequestId(id),
                active_tokens: smallvec![1; query as usize],
                cached_token_count: cached as usize,
                is_prefilling: prefill,
                ..Default::default()
            });
            batch.tokens.extend(std::iter::repeat_n(1, query as usize));
            batch
                .row_offsets
                .push(u32::try_from(batch.tokens.len()).expect("small batch"));
        }
        let mut step = kv.cache().build_step(&BatchView {
            forward,
            rows: &rows,
            pad_to: rows.len(),
            decode_width: 1,
        });
        if !split {
            step.mixed_step_split = [0; engine_core::mixed_step_split::MIXED_STEP_SPLIT_SIZE];
        }
        batch.attach_kv_steps([step], kv.bindings());
        batch.batch_id = 100 + forward;
        batch.spec_plan = SpecStepPlan::Verify { k: WIDTH };
        // The prompt row verifies no drafts; the placeholders keep the
        // staged draft tokens one row per batch row.
        batch.spec_draft_tokens = Some(
            std::iter::once(smallvec![0; WIDTH])
                .chain(drafts.iter().map(|row| row.iter().copied().collect()))
                .collect(),
        );
        batch
    }

    /// A mixed verify step that carries no row of the step in flight, here a
    /// context step of other prompts, is one the chain takes behind that
    /// step, and it commits what it commits alone.
    #[test]
    fn a_mixed_verify_step_behind_other_prompts_launches_on_the_chain() {
        std::thread::Builder::new()
            .stack_size(16 << 20)
            .spawn(mixed_verify_step_behind_other_prompts)
            .unwrap()
            .join()
            .unwrap();
    }

    /// The body of [`a_mixed_verify_step_behind_other_prompts_launches_on_the_chain`].
    fn mixed_verify_step_behind_other_prompts() {
        let drafts = [[1, 2, 3]];
        let outputs =
            |rt: &FakeBridge| serve_spec(rt, &[2, 1], &[9, 10], &[11, 12, 13, 14, 15, 16]);
        let alone = {
            let (mut executor, mut rt) = speculative("spec-mixed-alone", false);
            outputs(&rt);
            let mixed = mixed_step(&executor.kv, 1, 3, 4, &drafts, true);
            let step = synchronously(&mut executor, &mut rt, mixed);
            committed(&mut executor, &mut rt, step)
        };

        let (mut executor, mut rt) = speculative("spec-mixed-behind-prompts", true);
        executor.refeed(packed_feed(&mut rt, 1, false), true);
        serve_spec(&rt, &[0, 0], &[7, 8], &[1, 2, 3, 4, 5, 6]);
        let prompts = executor
            .launch(&mut rt, context_step(&executor.kv, 1, &[1, 2]), None)
            .expect("the context step launches");
        let mixed = mixed_step(&executor.kv, 2, 3, 4, &drafts, true);
        assert!(!mixed.is_decode() && !mixed.shares_a_row_with(&prompts.batch));
        outputs(&rt);
        let step = executor
            .launch(&mut rt, mixed, Some(&prompts))
            .expect("the mixed step launches");
        assert!(launched_on_the_chain(&step), "on the chain");
        assert_eq!(executor.overlap_launch_count(), 2);
        committed(&mut executor, &mut rt, prompts);
        assert_eq!(committed(&mut executor, &mut rt, step), alone);
    }

    /// The split record a launch staged into the decoder's
    /// `mixed_step_split` input, as the words the host wired.
    fn staged_split_record(rt: &FakeBridge, slot: usize) -> Vec<u32> {
        let (_, bytes) = (rt.wire_scalar_slot_values().into_iter())
            .find(|(wired, _)| *wired == slot)
            .expect("the launch staged the split record");
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|word| u32::from_le_bytes(*word))
            .collect()
    }

    /// A mixed step at a DCP layout — a wide prompt row beside verify rows —
    /// stages the split's record in its `mixed_step_split` input, and the
    /// chain commits what the eager run commits; the switch's off arm
    /// stages the same zeros on the same MEF.
    #[test]
    fn a_mixed_step_with_the_split_record_commits_as_the_eager_run() {
        // The engine loop runs launches on a 16 MiB stack; a debug launch
        // outgrows a test thread's default 2 MiB.
        std::thread::Builder::new()
            .stack_size(16 << 20)
            .spawn(mixed_step_with_the_split_record)
            .unwrap()
            .join()
            .unwrap();
    }

    /// The body of [`a_mixed_step_with_the_split_record_commits_as_the_eager_run`].
    fn mixed_step_with_the_split_record() {
        let drafts = [[1, 2, 3]];
        let outputs =
            |rt: &FakeBridge| serve_spec(rt, &[2, 1], &[9, 10], &[11, 12, 13, 14, 15, 16]);
        let split_slot = decoder_plan(&decoder_of(&spec_inputs(), false))
            .input(engine_batch::Field::MixedStepSplit)
            .expect("the decoder takes the split record");
        let zeros = vec![0; engine_core::mixed_step_split::MIXED_STEP_SPLIT_SIZE];
        let mixed = |kv: &UnifiedKv, split: bool| mixed_step(kv, 1, 1, 2, &drafts, split);

        let eager = {
            let (mut executor, mut rt) = speculative_on(
                "spec-mixed-dcp-eager",
                false,
                FakeBridge::new().with_scalar_recording(),
            );
            outputs(&rt);
            let eager_step = mixed(&executor.kv, true);
            let step = synchronously(&mut executor, &mut rt, eager_step);
            assert_ne!(
                staged_split_record(&rt, split_slot),
                zeros,
                "the eager step stages the split's record"
            );
            committed(&mut executor, &mut rt, step)
        };

        let (mut executor, mut rt) = speculative_on(
            "spec-mixed-dcp",
            true,
            FakeBridge::new().with_scalar_recording(),
        );
        executor.refeed(packed_feed(&mut rt, 1, false), true);
        outputs(&rt);
        let step = executor
            .launch(&mut rt, mixed(&executor.kv, true), None)
            .expect("the mixed step launches");
        assert!(
            launched_on_the_chain(&step),
            "the mixed step rides the chain"
        );
        assert_ne!(
            staged_split_record(&rt, split_slot),
            zeros,
            "the chained step stages the split's record"
        );
        assert_eq!(committed(&mut executor, &mut rt, step), eager);

        // The switch's off arm: the same step on the chain carries zeros.
        let (mut executor, mut rt) = speculative_on(
            "spec-mixed-dcp-zeros",
            true,
            FakeBridge::new().with_scalar_recording(),
        );
        executor.refeed(packed_feed(&mut rt, 1, false), true);
        outputs(&rt);
        let step = executor
            .launch(&mut rt, mixed(&executor.kv, false), None)
            .expect("the mixed step launches");
        assert_eq!(
            staged_split_record(&rt, split_slot),
            zeros,
            "the off switch stages zeros"
        );
        assert_eq!(committed(&mut executor, &mut rt, step), eager);
    }

    /// The boot counts the feed's destinations from the plan before any step
    /// has staged a view: tokens, drafts and one cache length per device.
    #[test]
    fn the_feed_destinations_are_counted_from_the_staged_inputs() {
        let (executor, _rt) = speculative("spec-feed-destinations", true);
        assert_eq!(executor.feed_destination_count(false), Some(3));
    }

    /// A decoder that takes 3-axis positions offers the feed one destination
    /// more, and the feed writes the positions view after the cache lengths:
    /// the helper is wired by index, in the order it declares its inputs.
    #[test]
    fn the_feed_writes_the_positions_after_the_cache_lengths() {
        let (mut executor, mut rt) = speculative_over(
            "spec-feed-positions",
            true,
            FakeBridge::new(),
            &decoder_of(&spec_inputs(), true),
        );
        assert_eq!(executor.feed_destination_count(false), Some(4));
        executor.refeed(packed_feed(&mut rt, 1, false), false);
        serve_spec(&rt, &[2], &[9], &[11, 12, 13]);
        let mut first = verify_step(&executor.kv, 1, &[1], &[[1, 2, 3]]);
        first.decoder_position_ids = vec![4; 3 * first.tokens.len()];
        let a = executor
            .launch(&mut rt, first.clone(), None)
            .expect("launches");
        let wired = rt.wire_slot_calls().len();
        serve_spec(&rt, &[3], &[20], &[31, 32, 33]);
        let _b = executor
            .launch(&mut rt, again(&first, 2, &[[0; WIDTH]]), Some(&a))
            .expect("launches");
        // The feed's map takes its destinations, then the step in flight's
        // accepted counts (`output0`'s tensor), next tokens and drafts.
        let calls = &rt.wire_slot_calls()[wired..];
        let accepted = calls
            .iter()
            .position(|call| call.tensor_id == Some(9_100))
            .expect("the feed reads the accepted counts");
        let (forward, feed) = calls[..accepted].split_at(accepted - 4);
        assert_eq!(
            feed.iter().map(|call| call.slot_idx).collect::<Vec<_>>(),
            [0, 1, 2, 3]
        );
        let plan = decoder_plan(&decoder_of(&spec_inputs(), true));
        let view = |field: engine_batch::Field| {
            let slot = plan.input(field).expect("the decoder takes it");
            (forward.iter().rev())
                .find(|call| call.slot_idx == slot)
                .and_then(|call| call.tensor_id)
                .expect("the forward wires its staged view")
        };
        assert_eq!(
            feed.iter().map(|call| call.tensor_id).collect::<Vec<_>>(),
            [
                engine_batch::Field::Tokens,
                engine_batch::Field::DraftTokens,
                engine_batch::Field::CacheLengths,
                engine_batch::Field::PositionIds,
            ]
            .map(|field| Some(view(field))),
            "tokens, drafts, the cache length, then the positions"
        );
    }

    /// A step with grammar masks the scheduler computed before launch rides
    /// the chain without waiting for the chained step in flight, which reads
    /// the same bitmask: a host task the stream runs behind that step writes
    /// the masks, and the step's graph waits on it.
    #[test]
    fn a_grammar_step_rides_the_chain_without_waiting_to_write_the_bitmask() {
        let (mut executor, mut rt) = grammar_speculative("spec-verify-grammar-wait");
        serve_spec(&rt, &[1, 0], &[9, 10], &[4, 5, 6, 7, 8, 9]);
        let a = executor
            .launch(
                &mut rt,
                verify_step(&executor.kv, 1, &[1, 2], &[[1, 2, 3], [4, 5, 6]]),
                None,
            )
            .expect("launches");
        assert!(rt.synchronized_event_ids().is_empty());
        let mut grammar = verify_step(&executor.kv, 2, &[3], &[[1, 2, 3]]);
        grammar.grammar_mask_gate = Some(published(vec![vec![Some(vec![1])]]));
        serve_spec(&rt, &[1], &[9], &[4, 5, 6]);
        let b = executor.launch(&mut rt, grammar, Some(&a)).expect("runs");
        assert!(launched_on_the_chain(&b));
        assert_eq!(executor.overlap_launch_count(), 2);
        assert!(
            rt.synchronized_event_ids().is_empty(),
            "nothing waited for the step in flight"
        );
        assert_eq!(gated_tasks(&rt), 1, "the masks' write, behind it");
        committed(&mut executor, &mut rt, a);
        assert_eq!(rt.run_host_tasks(), 1);
        committed(&mut executor, &mut rt, b);
    }

    /// A verify step whose retire fails loses the rows fed from it and no
    /// others: the steps behind it still retire and commit.
    #[test]
    fn a_failed_verify_retire_fails_only_the_rows_fed_from_it() {
        let (mut executor, mut rt) = speculative("spec-verify-retire-fails", true);
        executor.refeed(packed_feed(&mut rt, 1, false), false);
        let none = [[0; WIDTH]; 2];
        // More accepted drafts than the step verified.
        serve_spec(&rt, &[9, 0], &[9, 10], &[1, 2, 3, 4, 5, 6]);
        let first = verify_step(&executor.kv, 1, &[1, 2], &none);
        let a = executor
            .launch(&mut rt, first.clone(), None)
            .expect("launches");
        serve_spec(&rt, &[1, 0], &[20, 21], &[11, 12, 13, 14, 15, 16]);
        let mut second = again(&first, 2, &none);
        second.sequences[1] =
            verify_step(&executor.kv, 9, &[3], &[[0; WIDTH]]).sequences[0].clone();
        let b = executor
            .launch(&mut rt, second.clone(), Some(&a))
            .expect("launches");
        serve_spec(&rt, &[0, 2], &[30, 31], &[21, 22, 23, 24, 25, 26]);
        let c = executor
            .launch(&mut rt, again(&second, 3, &none), Some(&b))
            .expect("launches");

        executor
            .retire(&mut rt, a)
            .expect_err("the accepted count exceeds the drafts");
        let b = executor
            .retire(&mut rt, b)
            .expect("only the row a fed is lost");
        assert_eq!(b.sampled_tokens[0].as_slice(), [SampledToken::unusable()]);
        assert_eq!(b.sampled_tokens[1][0].get(), Some(21));
        let c = executor.retire(&mut rt, c).expect("the chain recovers");
        assert!(
            c.sampled_tokens
                .iter()
                .flatten()
                .all(|token| token.get().is_some())
        );
    }

    /// A verify step whose grammar rows wait for gated masks rides the chain
    /// behind the step in flight without waiting for it: the runtime writes
    /// its bitmask once the stream has run that step and the masks are
    /// published, then releases the graph's wait. The step behind it, with no
    /// grammar row, resets the bitmask the gated step's graph reads the same
    /// way, without waiting for that step either.
    #[test]
    fn a_late_masked_verify_step_rides_the_chain_without_waiting() {
        let (mut executor, mut rt) = grammar_speculative("spec-verify-grammar-late");
        assert!(executor.overlap.is_some());
        serve_spec(&rt, &[2, 1], &[9, 10], &[11, 12, 13, 14, 15, 16]);
        let first = verify_step(&executor.kv, 1, &[1, 2], &[[1, 2, 3], [4, 5, 6]]);
        let a = executor
            .launch(&mut rt, first.clone(), None)
            .expect("launches");
        serve_spec(&rt, &[3, 0], &[20, 21], &[31, 32, 33, 34, 35, 36]);
        let mut second = again(&first, 2, &[[0; WIDTH]; 2]);
        let late = Arc::new(engine_core::GrammarMaskGate::default());
        second.grammar_mask_gate = Some(Arc::clone(&late));
        let b = executor
            .launch(&mut rt, second.clone(), Some(&a))
            .expect("a gated step launches");
        assert!(launched_on_the_chain(&b), "on the chain");
        assert_eq!(executor.overlap_launch_count(), 2);
        assert!(
            rt.synchronized_event_ids().is_empty(),
            "nothing waited for the step in flight"
        );
        let order = rt.execution_order();
        assert_eq!(
            order.iter().filter(|&&tag| tag == "gated_task").count(),
            1,
            "{order:?}"
        );
        assert_eq!(
            order.iter().rposition(|&tag| tag == "signal"),
            order.iter().position(|&tag| tag == "signal"),
            "only the set's construction opens the gate: {order:?}"
        );

        // The commit before it publishes the masks the fill writes.
        committed(&mut executor, &mut rt, a);
        assert!(late.publish(vec![vec![Some(vec![1]); WIDTH + 1], vec![None; WIDTH + 1]]));
        assert_eq!(rt.run_host_tasks(), 1);
        assert!(late.worker_wait().is_some(), "the fill took the masks");
        // The loop finishes the late step's launch before the next launch.
        let mut b = b;
        executor
            .sample_after_masks(&mut rt, &mut b)
            .expect("finishes");

        serve_spec(&rt, &[0, 0], &[40, 41], &[1, 2, 3, 4, 5, 6]);
        let mut third = again(&second, 3, &[[0; WIDTH]; 2]);
        third.grammar_mask_gate = None;
        let waited = rt.synchronized_event_ids().len();
        let c = executor.launch(&mut rt, third, Some(&b)).expect("launches");
        assert!(launched_on_the_chain(&c));
        assert_eq!(
            rt.synchronized_event_ids().len(),
            waited,
            "nothing waited for the gated step before the reset of its bitmask"
        );
        assert_eq!(gated_tasks(&rt), 2, "the reset, behind the gated fill");
        assert_eq!(
            committed(&mut executor, &mut rt, b).0,
            vec![vec![11, 12, 13, 20], vec![21]]
        );
        committed(&mut executor, &mut rt, c);
    }

    /// A late-masked step on a bridge whose submission waits for the device
    /// to reach it (a kernel module load mid-submission): `a` launched, and
    /// `b`, eager and waiting for its masks, behind it.
    fn late_step_behind_gates(
        test: &str,
    ) -> (
        ModelExecutor,
        FakeBridge,
        LaunchedBatch,
        LaunchedBatch,
        Arc<engine_core::GrammarMaskGate>,
    ) {
        let rt = FakeBridge::new()
            .with_completion_flags()
            .with_gated_host_tasks()
            .with_submission_behind_gates();
        let (mut executor, mut rt) = grammar_speculative_on(test, rt);
        serve_spec(&rt, &[2, 1], &[9, 10], &[11, 12, 13, 14, 15, 16]);
        let first = verify_step(&executor.kv, 1, &[1, 2], &[[1, 2, 3], [4, 5, 6]]);
        let a = executor
            .launch(&mut rt, first.clone(), None)
            .expect("launches");
        serve_spec(&rt, &[3, 0], &[20, 21], &[31, 32, 33, 34, 35, 36]);
        let mut second = again(&first, 2, &[[0; WIDTH]; 2]);
        let late = Arc::new(engine_core::GrammarMaskGate::default());
        second.grammar_mask_gate = Some(Arc::clone(&late));
        let b = executor
            .launch(&mut rt, second, Some(&a))
            .expect("a late-masked step launches");
        (executor, rt, a, b, late)
    }

    /// The retire between a late-masked step's launch and its publication
    /// releases nothing of the retired step: a release the allocator hands
    /// to the driver (`cuMemFree`, a reclaim's unmap) waits for the device
    /// to drain, which waits at the late step's gate for the masks only the
    /// commit after that retire publishes. What the step leaves goes
    /// once the late step finishes its launch.
    #[test]
    fn the_retire_before_a_late_step_publishes_releases_nothing_that_waits_on_its_gate() {
        let (mut executor, mut rt, a, mut b, late) = late_step_behind_gates("spec-late-free");
        // What the step before `a` left, which the chain holds until a
        // launch or finish releases it.
        let chained = executor.overlap.as_mut().expect("overlap is on");
        chained.chain.release_later(rt.context_sync_on_drop());
        committed(&mut executor, &mut rt, a);
        assert!(!late.decided(), "the retire waited on the late step's gate");
        assert!(!rt.execution_order().contains(&"context_sync"));
        assert!(late.publish(vec![vec![Some(vec![1]); WIDTH + 1], vec![None; WIDTH + 1]]));
        executor
            .sample_after_masks(&mut rt, &mut b)
            .expect("finishes");
        assert!(late.worker_wait().is_some(), "the fill took the masks");
        let order = rt.execution_order();
        let released = order.iter().position(|&tag| tag == "context_sync");
        assert!(
            released > order.iter().rposition(|&tag| tag == "task_ran"),
            "released once the gate opened: {order:?}"
        );
        assert_eq!(
            committed(&mut executor, &mut rt, b).0,
            vec![vec![11, 12, 13, 20], vec![21]]
        );
    }

    /// A launch behind a step whose masks are neither published nor
    /// abandoned fails: the launch may wait for the device, which waits at
    /// that gate, and the loop never launches so.
    #[test]
    fn a_launch_behind_a_closed_mask_gate_fails_loud() {
        let (mut executor, mut rt, a, b, late) = late_step_behind_gates("spec-late-closed");
        committed(&mut executor, &mut rt, a);
        let mut third = again(&b.batch, 3, &[[0; WIDTH]; 2]);
        third.grammar_mask_gate = None;
        let refused = executor.launch(&mut rt, third, Some(&b));
        assert!(
            matches!(&refused, Err(OverlapError(why)) if why.contains("mask gate was closed")),
            "{:?}",
            refused.map(|_| ())
        );
        assert!(!late.decided(), "the gate stays closed");
    }

    /// An eager step waiting for its late masks returns from its launch once
    /// its forward is submitted, and finishes the launch once its masks are
    /// published. Waiting for the submission at launch waits on the step's
    /// own gate, which opens only after the launch returns.
    #[test]
    fn a_late_masked_eager_step_finishes_its_launch_after_its_masks() {
        let (mut executor, mut rt, a, mut b, late) = late_step_behind_gates("spec-late-cycle");
        assert!(
            late.worker_wait().is_none() && !late.abandoned(),
            "the launch waited on its own gate"
        );
        committed(&mut executor, &mut rt, a);
        assert!(late.publish(vec![vec![Some(vec![1]); WIDTH + 1], vec![None; WIDTH + 1]]));
        executor
            .sample_after_masks(&mut rt, &mut b)
            .expect("finishes");
        assert!(late.worker_wait().is_some(), "the fill took the masks");
        assert_eq!(
            committed(&mut executor, &mut rt, b).0,
            vec![vec![11, 12, 13, 20], vec![21]]
        );
    }

    /// A replayed step finishes its launch before its late masks come, while
    /// the device still waits at its gate. The dump of its debug outputs waits
    /// for the device, so it follows the masks: at launch it would wait on
    /// the step's own gate, which opens only after the launch returns.
    #[test]
    fn a_late_masked_replayed_step_dumps_after_its_masks() {
        let rt = FakeBridge::new()
            .with_completion_flags()
            .with_gated_host_tasks()
            .with_graph_recording();
        let (mut executor, mut rt) = grammar_speculative_on("spec-late-dump", rt);
        let path = std::env::temp_dir().join(format!("spec-late-dump-{}", std::process::id()));
        let file = std::fs::File::create(&path).expect("create the dump");
        let Some(Tokens::Speculative(spec)) = executor.parts.as_mut().map(|p| &mut p.sampler)
        else {
            panic!("a speculative graph")
        };
        spec.dump_to(DebugOutputs::fake(file, &[("debug.x.0", "output3")]));
        let feed = packed_feed(&mut rt, 1, false);
        executor.overlap_speculative(&mut rt, feed, 16, false);
        executor
            .capture_decode(
                &mut rt,
                verify_capture_runner("spec-late-dump-geometry", &executor.kv),
                &[],
                false,
                true,
            )
            .expect("every verify step captures");
        script(&mut rt, "output3", 9_103, Dtype::Uint8, vec![2], vec![5, 6]);

        serve_spec(&rt, &[2, 1], &[9, 10], &[11, 12, 13, 14, 15, 16]);
        let first = verify_step(&executor.kv, 1, &[1, 2], &[[1, 2, 3], [4, 5, 6]]);
        let mut a = executor
            .launch(&mut rt, first.clone(), None)
            .expect("launches");
        executor.sample_after_masks(&mut rt, &mut a).expect("dumps");

        serve_spec(&rt, &[3, 0], &[20, 21], &[31, 32, 33, 34, 35, 36]);
        let late = Arc::new(engine_core::GrammarMaskGate::default());
        let gate = Arc::clone(&late);
        rt.set_device_wait_hook(move |_| {
            assert!(gate.decided(), "waited for the device behind a closed gate");
        });
        let mut second = again(&first, 2, &[[0; WIDTH]; 2]);
        second.grammar_mask_gate = Some(Arc::clone(&late));
        let mut b = executor
            .launch(&mut rt, second, Some(&a))
            .expect("launches");
        assert!(ChainStep::of(&b).is_some_and(ChainStep::replayed));
        committed(&mut executor, &mut rt, a);
        assert!(late.publish(vec![vec![Some(vec![1]); WIDTH + 1], vec![None; WIDTH + 1]]));
        executor.sample_after_masks(&mut rt, &mut b).expect("dumps");
        committed(&mut executor, &mut rt, b);

        let dump = std::fs::read_to_string(&path).expect("read the dump");
        let headers = dump.matches(r#"{"batch":"#).count();
        assert_eq!(headers, 2, "each step, once");
        std::fs::remove_file(&path).expect("remove the dump");
    }

    /// A late-masked step retired before its launch finished (an error or a
    /// drain path) abandons its masks first, so finishing its launch never
    /// waits on its gate, and retires without them.
    #[test]
    fn a_late_masked_step_retired_before_its_launch_finished_abandons_its_masks() {
        let (mut executor, mut rt, a, b, late) = late_step_behind_gates("spec-late-retire");
        committed(&mut executor, &mut rt, a);
        executor.retire(&mut rt, b).expect("retires");
        assert!(late.abandoned());
    }

    /// The step behind a late-masked step launches only once that step's
    /// launch finished, so its feed reads outputs that exist.
    #[test]
    fn the_step_behind_a_late_masked_step_launches_after_its_launch_finished() {
        let (mut executor, mut rt, a, mut b, late) = late_step_behind_gates("spec-late-next");
        committed(&mut executor, &mut rt, a);
        assert!(late.publish(vec![vec![Some(vec![1]); WIDTH + 1], vec![None; WIDTH + 1]]));
        let mut third = again(&b.batch, 3, &[[0; WIDTH]; 2]);
        third.grammar_mask_gate = None;
        let refused = executor.launch(&mut rt, third.clone(), Some(&b));
        assert!(
            matches!(&refused, Err(OverlapError(why)) if why.contains("not finished")),
            "{:?}",
            refused.map(|_| ())
        );
        let awaits = |rt: &FakeBridge| {
            (rt.execution_order().iter())
                .filter(|&&tag| tag == "await")
                .count()
        };
        let before = awaits(&rt);
        executor
            .sample_after_masks(&mut rt, &mut b)
            .expect("finishes");
        assert!(awaits(&rt) > before, "the launch finished here");
        serve_spec(&rt, &[0, 0], &[40, 41], &[1, 2, 3, 4, 5, 6]);
        let c = executor
            .launch(&mut rt, third, Some(&b))
            .expect("launches behind the finished step");
        assert!(launched_on_the_chain(&c));
        committed(&mut executor, &mut rt, b);
        committed(&mut executor, &mut rt, c);
    }

    /// A verify step carrying rows of the chained step in flight never runs
    /// synchronously, which stages their tokens, drafts and lengths from the
    /// host a step behind and so refused it: with grammar rows too, it is
    /// realized from that step's outputs on the chain. Its bitmask, which that
    /// step may still read, is written behind it on the stream, and it commits
    /// what it would behind that step's commit.
    #[test]
    fn a_grammar_verify_step_carrying_rows_in_flight_rides_the_chain() {
        let (mut executor, mut rt) = grammar_speculative("spec-verify-grammar-carried");
        serve_spec(&rt, &[2, 1], &[9, 10], &[11, 12, 13, 14, 15, 16]);
        let first = verify_step(&executor.kv, 1, &[1, 2], &[[1, 2, 3], [4, 5, 6]]);
        let a = executor
            .launch(&mut rt, first.clone(), None)
            .expect("launches");
        assert!(rt.synchronized_event_ids().is_empty());
        serve_spec(&rt, &[3, 0], &[20, 21], &[31, 32, 33, 34, 35, 36]);
        // The host has not seen the first step's drafts: it stages zeros.
        let mut second = again(&first, 2, &[[0; WIDTH]; 2]);
        second.grammar_mask_gate = Some(published(vec![vec![Some(vec![1])], vec![None]]));
        let b = executor
            .launch(&mut rt, second, Some(&a))
            .expect("a step carrying rows in flight launches");
        assert!(launched_on_the_chain(&b), "realized on the chain");
        assert_eq!(executor.overlap_launch_count(), 2);
        assert!(
            rt.synchronized_event_ids().is_empty(),
            "nothing waited for the step in flight"
        );
        assert_eq!(gated_tasks(&rt), 1);
        committed(&mut executor, &mut rt, a);
        assert_eq!(
            committed(&mut executor, &mut rt, b).0,
            vec![vec![11, 12, 13, 20], vec![21]]
        );
    }

    /// A mixed verify batch: one decode row and one prefill row with a
    /// cached prefix, as the scheduler builds for a replaying drafter.
    fn replayable_batch() -> ReadyBatch {
        let decode = SequenceInfo {
            active_tokens: smallvec![10],
            ..SequenceInfo::default()
        };
        let prefill = SequenceInfo {
            is_prefilling: true,
            cached_token_count: 2,
            active_tokens: smallvec![30, 31],
            prefill_replay_token: Some(29),
            ..SequenceInfo::default()
        };
        ReadyBatch {
            spec_plan: SpecStepPlan::Verify { k: 3 },
            sequences: smallvec![decode, prefill],
            tokens: smallvec![10, 30, 31],
            row_offsets: smallvec![0, 1, 3],
            kv_inputs: KVCacheInputs {
                classes: smallvec![KVClassInputs {
                    cache_lengths: smallvec![0, 2],
                    ..KVClassInputs::default()
                }],
                ..KVCacheInputs::default()
            },
            ..ReadyBatch::default()
        }
    }

    /// Without the replay the forward is the batch itself; with it, each
    /// cached prompt row starts at its boundary token.
    #[test]
    fn forward_batch_replays_only_cached_prefill_rows() {
        let batch = replayable_batch();
        let plain = forward::forward_batch(false, &batch);
        let Cow::Borrowed(same) = plain else {
            panic!("without the replay the forward is the batch");
        };
        assert!(std::ptr::eq(same, std::ptr::from_ref(&batch)));
        assert_eq!(same.tokens, batch.tokens);

        let replayed = forward::forward_batch(true, &batch);
        let Cow::Owned(forward) = replayed else {
            panic!("with the replay the forward is a replayed batch");
        };
        let prefill = &forward.sequences[1];
        assert_eq!(prefill.active_tokens.to_vec(), [29, 30, 31]);
        assert_eq!(prefill.cached_token_count, 1);
        assert_eq!(forward.tokens.to_vec(), [10, 29, 30, 31]);
        assert_eq!(forward.kv_inputs.class0().cache_lengths.to_vec(), [0, 1]);

        let mut decode_only = replayable_batch();
        decode_only.sequences[1] = SequenceInfo {
            active_tokens: smallvec![30, 31],
            ..SequenceInfo::default()
        };
        let plain = forward::forward_batch(true, &decode_only);
        let Cow::Borrowed(same) = plain else {
            panic!("a decode-only step runs the batch itself");
        };
        assert!(std::ptr::eq(same, std::ptr::from_ref(&decode_only)));
    }

    /// A replayed forward stages the KV records of its own rows: its prompt
    /// row, one boundary token longer and verifying the drafts, sets the
    /// longest query, not the step the cache built for the scheduled rows.
    #[test]
    fn a_replayed_forward_stages_the_records_of_its_own_rows() {
        const K: usize = 3;
        let width = u32::try_from(1 + K).expect("a small width");
        let mut rt = FakeBridge::new().with_scalar_recording();
        let sampler = ChainSampler {
            model: ModelHandle::test_sentinel(8),
            inputs: TensorMapHandle::test_sentinel(2),
        };
        let tree = paged_decoder();
        let mut executor = executor_over("spec-replay-records", &mut rt, &tree, false, |weights| {
            Model::fake(ModelHandle::test_sentinel(3), Box::new(sampler), weights)
        });
        // A decode row 8 tokens in and a prompt chunk of 4 behind 4 cached.
        let (decode, prompt) = ((1, 8, width), (2, 4, 4));
        let mut batch = ReadyBatch::default();
        batch.row_offsets.push(0);
        let mut rows = Vec::new();
        for (id, cached, query) in [decode, prompt] {
            let cache = executor.kv.cache();
            let tokens = vec![1; (cached + query) as usize];
            (cache.admit(&KvAdmit {
                id: RequestId(id),
                tokens: &tokens,
                media: &[],
                through: cached + query,
                replica: 0,
                hint: None,
            }))
            .expect("admit");
            cache.grow(RequestId(id), cached + query, 0).expect("grow");
            let prefill = id == prompt.0;
            rows.push(BatchRow {
                id: RequestId(id),
                cache_len: cached,
                query_len: query,
                phase: if prefill {
                    StepPhase::Prefill
                } else {
                    StepPhase::Decode
                },
                speculative: !prefill,
                discarded_tail: 0,
            });
            let active = if prefill { 4 } else { 1 };
            batch.sequences.push(SequenceInfo {
                id: RequestId(id),
                active_tokens: smallvec![1; active],
                cached_token_count: cached as usize,
                is_prefilling: prefill,
                prefill_replay_token: prefill.then_some(9),
                ..SequenceInfo::default()
            });
            batch.tokens.extend(std::iter::repeat_n(1, active));
            (batch.row_offsets).push(u32::try_from(batch.tokens.len()).expect("small batch"));
        }
        let step = executor.kv.cache().build_step(&BatchView {
            forward: 1,
            rows: &rows,
            pad_to: rows.len(),
            decode_width: width,
        });
        batch.attach_kv_steps([step], executor.kv.bindings());
        batch.spec_plan = SpecStepPlan::Verify { k: K };

        let Cow::Owned(forward) = forward::forward_batch(true, &batch) else {
            panic!("the prompt row replays its boundary");
        };
        let inputs = &mut Parts::live(&mut executor.parts).inputs;
        inputs.update_replayed(&mut rt, &forward);

        let plan = decoder_plan(&tree);
        let staged = |field| {
            let slot = plan.input(field).expect("the decoder takes it");
            let (_, bytes) = (rt.wire_scalar_slot_values().into_iter().rev())
                .find(|(wired, _)| *wired == slot)
                .expect("the step wires the host slot");
            u32::from_le_bytes(bytes[..4].try_into().expect("a u32"))
        };
        // The replayed prompt row runs its 4 tokens, the boundary and the
        // drafts; the step was built for 4.
        assert_eq!(staged(engine_batch::Field::MaxPromptLength), 4 + width);
        assert_eq!(batch.kv_inputs.class0().max_lengths[0], width);
    }

    /// A row the step in flight prefilled reads its lookback from the host:
    /// only a row the step in flight decoded is fed its device history.
    #[test]
    fn a_row_the_step_in_flight_prefilled_reads_the_host_lookback() {
        let row = |id: u64, is_prefilling: bool| SequenceInfo {
            id: RequestId(id),
            is_prefilling,
            ..SequenceInfo::default()
        };
        let mut prev = ReadyBatch::default();
        prev.sequences.extend([row(1, false), row(2, true)]);
        let prev = LaunchedBatch::new(prev);
        let mut next = ReadyBatch::default();
        next.sequences
            .extend([row(1, false), row(2, false), row(3, false)]);
        assert_eq!(
            verify_rows_in_flight(&next, Some(&prev)),
            [(RequestId(1), 0)]
        );
    }
}
