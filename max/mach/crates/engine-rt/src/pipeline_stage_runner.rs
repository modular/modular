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
//! Worker execution with stage-local KV, immutable page tables, and leased boundaries.

use std::{
    sync::{Arc, Mutex},
    time::Instant,
};

use engine_core::{
    Dtype, KvOp, KvStepInputs, LeafId, LeafLut, LeafRows, ReadyBatch, RuntimeBridge, SampledToken,
    SamplerConfig, TensorHandle, VisionEmbeddingCache,
    ready_batch::{SequenceInfo, SpecStepPlan},
    request::RequestId,
};
use engine_pp::{coordinator::validate_rows, worker::StageExecution};
use engine_proto::v1::{PipelinePlan, PipelineRow, PipelineSamples};
use hashbrown::HashSet;
use smallvec::SmallVec;

use crate::{
    PipelineActivationTransport, PipelineMedia, kv_leaves::UnifiedKv,
    unified_warmup::max_rows_per_replica,
};

pub enum PipelineStageOutput {
    /// What the stage hands the next, one tensor per boundary tensor in order.
    /// The caller retains each until its matching send completes.
    Activations(Vec<TensorHandle>),
    /// A non-final prompt chunk updated KV without sampling a token.
    PrefillComplete,
    Tokens(Vec<SampledToken>),
    /// What a fused speculative graph committed for every row, its accepted
    /// drafts and the token after them, and the drafts it proposes next. The
    /// runner keeps the sampling rows'.
    Committed {
        tokens: Vec<SmallVec<[SampledToken; 4]>>,
        next_drafts: Vec<SmallVec<[i64; 4]>>,
    },
}

/// One tensor every cut carries: `[tokens, width]` of `dtype`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BoundaryTensorShape {
    pub width: usize,
    pub dtype: Dtype,
}

impl BoundaryTensorShape {
    /// The BF16 width one row of the tensor takes on the wire: the transport
    /// moves BF16, so a tensor of another dtype travels as its bytes.
    #[must_use]
    pub fn transport_width(&self) -> usize {
        self.width * self.dtype.size_bytes() / Dtype::Bfloat16.size_bytes()
    }
}

/// A stage's forward as [`crate::PipelineStageRunner`] drives it. The runner
/// stages each plan's inputs with [`Self::prepare`], launches its forward
/// once the previous stage's activations arrived with [`Self::launch`], and
/// waits for the oldest forward in flight with [`Self::finish`]. The stage
/// keeps what each forward in flight needs until then.
pub trait StageForward: Send {
    /// The tensors every cut carries, in boundary order.
    fn boundary_tensors(&self) -> &[BoundaryTensorShape];

    /// The embedding cache of a stage that encodes the images its batches
    /// carry; `None` for one that encodes none.
    fn vision_cache(&self) -> Option<&Arc<Mutex<VisionEmbeddingCache>>>;

    /// Whether the stage runs a fused speculative graph that verifies a
    /// ticket's drafts and proposes the next, as a complete engine's step
    /// does. Its batches then hold each verify row's token with its drafts
    /// beside it, and their records count the drafts.
    fn speculates(&self) -> bool;

    /// Fills `batch`'s image rows before [`Self::prepare`] stages them.
    ///
    /// # Errors
    /// A batch with images on a stage that encodes none.
    fn encode_images(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        batch: &mut ReadyBatch,
    ) -> Result<(), String>;

    /// Checks `batch` and stages its inputs behind any forward in flight.
    ///
    /// # Errors
    /// A malformed or unsupported batch.
    fn prepare(&mut self, rt: &mut dyn RuntimeBridge, batch: &ReadyBatch) -> Result<(), String>;

    /// Launches the forward of `batch`, prepared last, over the previous
    /// stage's `activations` in boundary order, without waiting for it.
    ///
    /// # Errors
    /// An invalid sampling request or activations of the wrong shape.
    fn launch(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        batch: &ReadyBatch,
        activations: &[TensorHandle],
        sample: bool,
    ) -> Result<(), String>;

    /// Waits for the oldest forward in flight, `batch`'s, and returns what it
    /// hands the next stage, or its tokens on the last.
    ///
    /// # Errors
    /// No forward in flight, or outputs of the wrong shape.
    fn finish(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        batch: ReadyBatch,
    ) -> Result<PipelineStageOutput, String>;
}

/// Refuses a boundary activation that is not `tokens` rows of `shape`.
///
/// # Errors
/// A null tensor, or one of another dtype or element count.
pub fn validate_activation(
    rt: &dyn RuntimeBridge,
    tensor: &TensorHandle,
    shape: BoundaryTensorShape,
    tokens: usize,
) -> Result<(), String> {
    if tensor.is_null()
        || rt.tensor_dtype(tensor) != shape.dtype
        || Some(rt.tensor_num_elements(tensor)) != tokens.checked_mul(shape.width)
    {
        return Err("pipeline boundary activation does not match its tensor's shape".into());
    }
    Ok(())
}

/// The KV geometry a stage checks each plan's page tables against: the page
/// size, and each KV group's window and prefix caching, in the cache's group
/// order.
#[derive(Clone, Debug, PartialEq, Eq)]
struct StageGeometry {
    page_size: usize,
    groups: Vec<StageGroup>,
}

/// One KV group of a [`StageGeometry`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct StageGroup {
    sliding_window: Option<usize>,
    /// Whether the prefix cache holds the group's pages. A replayed window (a
    /// `DSpark` draft's) counts as outside it here: it holds below a row only
    /// the pages its prompt end reads. A request-private window counts as
    /// cached here: a hit rebuilds its whole window, so a row holds the same
    /// pages a cached window's does. This decides only how far back a row's
    /// table must reach; whether a hit shares the pages below it is
    /// `hit_shares`, which is true for a replayed window.
    prefix_cached: bool,
    /// Whether the group is a request's scratch page (a `PagedScratch`
    /// leaf): the request's one page, which the graph reads at column 0
    /// whatever the context's length.
    paged_scratch: bool,
}

impl StageGeometry {
    /// The geometry of a cache laid out from a pipeline artifact's KV layout,
    /// read off each group's leaf.
    fn of_kv(kv: &UnifiedKv) -> Self {
        let spec = &kv.cache().derived().spec;
        Self {
            page_size: spec.page_size as usize,
            groups: (0..kv.n_groups())
                .map(|group| {
                    let leaf = &spec.leaves[usize::from(kv.group_leaf(group).0)];
                    StageGroup {
                        sliding_window: match leaf.class.kind() {
                            engine_kv::pool::LeafKind::Window { tokens } => Some(tokens as usize),
                            _ => None,
                        },
                        prefix_cached: leaf.class.cacheable() && !leaf.class.replayed_window(),
                        paged_scratch: matches!(
                            leaf.class,
                            engine_kv::pool::spec::LeafClass::PagedScratch { .. }
                        ),
                    }
                })
                .collect(),
        }
    }
}

#[derive(Clone, Debug)]
pub struct PipelineStageRunnerConfig {
    pub stage_id: usize,
    pub num_stages: usize,
    pub window: usize,
    pub max_rows: usize,
    pub max_tokens: usize,
    pub max_context: usize,
}

impl PipelineStageRunnerConfig {
    /// Bounds inbound storage by the two plans the runner can hold locally.
    /// A stage finishes its current forward before taking a third plan.
    #[must_use]
    pub fn receive_slots(window: usize) -> usize {
        window.min(2)
    }
}

struct Resources {
    // Destroy communicators before any of their device storage or contexts.
    inbound: Option<Box<dyn PipelineActivationTransport>>,
    outbound: Option<Box<dyn PipelineActivationTransport>>,
    executor: Box<dyn StageForward>,
    /// Activations whose posted sends have not completed, oldest first: one
    /// per send, a plan posting one send per boundary tensor. Each keeps the
    /// BF16 view the transport reads of a tensor that is not BF16.
    source_leases: std::collections::VecDeque<(TensorHandle, Option<TensorHandle>)>,
    /// The tensors each cut carries, in boundary order.
    boundary: Vec<BoundaryTensorShape>,
    /// Per local receive slot, one buffer per boundary tensor, BF16 on the wire's
    /// width ([`BoundaryTensorShape::transport_width`]).
    receive_buffers: Vec<Vec<TensorHandle>>,
    next_receive: usize,
    kv: UnifiedKv,
    rt: Box<dyn RuntimeBridge>,
}

impl Resources {
    /// Posts a plan's activations to the next stage, one send per boundary
    /// tensor, leasing each until its send completes.
    fn post_sends(&mut self, tensors: Vec<TensorHandle>, tokens: usize) -> Result<(), String> {
        let channel = self
            .outbound
            .as_mut()
            .ok_or("intermediate stage has no send channel")?;
        let rows = i64::try_from(tokens).map_err(|e| e.to_string())?;
        for (tensor, shape) in tensors.into_iter().zip(&self.boundary) {
            let elements = wire_elements(*shape, tokens)?;
            let wire = if shape.dtype == Dtype::Bfloat16 {
                None
            } else {
                let width = i64::try_from(shape.transport_width()).map_err(|e| e.to_string())?;
                Some(
                    self.rt
                        .create_view(&tensor, &[rows, width], Dtype::Bfloat16),
                )
            };
            self.source_leases.push_back((tensor, wire));
            let (tensor, wire) = self.source_leases.back().expect("just inserted");
            let completed =
                channel.post_send(self.rt.as_mut(), wire.as_ref().unwrap_or(tensor), elements)?;
            // The next stage may still be busy with earlier work: the send
            // completes when it receives, and this stage moves on.
            if completed {
                self.source_leases.pop_back();
            }
        }
        Ok(())
    }
}

/// A plan whose host work is done: its batch is built, its fresh pages are
/// zeroed and its inputs staged, all on the device's stream.
struct Prepared {
    work: u64,
    batch: ReadyBatch,
    prefill: bool,
    tokens: usize,
}

/// A plan whose forward is on the device.
struct Started {
    prepared: Prepared,
    receive_us: u128,
    launched_at: Instant,
}

/// The plan after the current one, taken early when the worker already
/// queued it.
enum Ahead {
    Prepared(Prepared),
    /// Launched behind the current plan: only a stage without a receive.
    Started(Started),
}

impl Ahead {
    const fn work(&self) -> u64 {
        match self {
            Self::Prepared(prepared) => prepared.work,
            Self::Started(started) => started.prepared.work,
        }
    }
}

/// Dedicated-thread stage worker. A failed transfer permanently quarantines all
/// device resources until its process supervisor terminates the failed worker.
pub struct PipelineStageRunner {
    resources: Option<Resources>,
    /// The plan launched for this turn, awaiting completion.
    current: Option<Started>,
    ahead: Option<Ahead>,
    /// Device events marking executed steps, oldest first, by fence id.
    fences: std::collections::VecDeque<(u64, engine_core::DeviceEventToken)>,
    next_fence: u64,
    config: PipelineStageRunnerConfig,
    geometry: StageGeometry,
    /// On a first stage serving images: each request's images, which the
    /// coordinator registers in this process.
    media: Option<Arc<PipelineMedia>>,
    failed: bool,
    drained: bool,
    diagnostics: bool,
}

impl PipelineStageRunner {
    /// Takes an initialized stage executor, its stage-mode KV arena, and adjacent
    /// NCCL channels.
    ///
    /// # Errors
    /// Returns mismatched stage topology or unsupported resource geometry.
    pub fn new(
        config: PipelineStageRunnerConfig,
        mut rt: Box<dyn RuntimeBridge>,
        kv: UnifiedKv,
        executor: impl Into<Box<dyn StageForward>>,
        inbound: Option<Box<dyn PipelineActivationTransport>>,
        outbound: Option<Box<dyn PipelineActivationTransport>>,
    ) -> Result<Self, String> {
        let geometry = StageGeometry::of_kv(&kv);
        if config.num_stages == 0
            || config.stage_id >= config.num_stages
            || !(1..=engine_pp::coordinator::MAX_WINDOW).contains(&config.window)
            || config.max_rows == 0
            || config.max_tokens < config.max_rows
            || config.max_context == 0
            || geometry.page_size == 0
            || inbound.is_some() != (config.stage_id > 0)
            || outbound.is_some() != (config.stage_id + 1 < config.num_stages)
        {
            return Err("invalid pipeline runner geometry or adjacent channels".into());
        }
        let executor = executor.into();
        let boundary = executor.boundary_tensors().to_vec();
        let row_bytes: usize = boundary
            .iter()
            .map(|shape| shape.transport_width() * Dtype::Bfloat16.size_bytes())
            .sum();
        let receive_slots = PipelineStageRunnerConfig::receive_slots(config.window);
        config
            .max_tokens
            .checked_mul(row_bytes)
            .and_then(|bytes| bytes.checked_mul(receive_slots))
            .ok_or("pipeline receive buffer size overflow")?;
        let max_tokens = i64::try_from(config.max_tokens).map_err(|e| e.to_string())?;
        let mut receive_buffers = Vec::new();
        if inbound.is_some() {
            for slot in 0..receive_slots {
                receive_buffers.push(
                    boundary
                        .iter()
                        .enumerate()
                        .map(|(tensor, shape)| {
                            let width = i64::try_from(shape.transport_width())
                                .map_err(|e| e.to_string())?;
                            Ok(rt.alloc_gpu_tensor(
                                &format!("pp_receive_slot_{slot}_{tensor}"),
                                &[max_tokens, width],
                                Dtype::Bfloat16,
                            ))
                        })
                        .collect::<Result<_, String>>()?,
                );
            }
        }
        Ok(Self {
            resources: Some(Resources {
                inbound,
                outbound,
                executor,
                source_leases: std::collections::VecDeque::new(),
                boundary,
                receive_buffers,
                next_receive: 0,
                kv,
                rt,
            }),
            current: None,
            ahead: None,
            fences: std::collections::VecDeque::new(),
            next_fence: 1,
            config,
            geometry,
            media: None,
            failed: false,
            drained: false,
            diagnostics: std::env::var_os("MACH_PP_DIAGNOSTICS").is_some(),
        })
    }

    /// Has a first stage read each planned row's images from `media`, which
    /// the coordinator in this process fills, and encode them before the
    /// forward.
    ///
    /// # Errors
    /// Returns an error for a stage after the first, one whose executor
    /// encodes no images, or a registry another stage already reads.
    pub fn with_media(mut self, media: Arc<PipelineMedia>) -> Result<Self, String> {
        let cache = self
            .resources
            .as_ref()
            .and_then(|resources| resources.executor.vision_cache().map(Arc::clone))
            .filter(|_| self.config.stage_id == 0)
            .ok_or("only a pipeline's first stage, loaded with an encoder, reads images")?;
        media.set_vision_cache(cache)?;
        self.media = Some(media);
        Ok(self)
    }

    #[must_use]
    pub const fn stage_id(&self) -> usize {
        self.config.stage_id
    }

    fn check_plan(&self, plan: &PipelinePlan) -> Result<(), String> {
        if plan.slot_id as usize >= self.config.window
            || plan.rows.len() > self.config.max_rows
            || plan.token_ids.len() > self.config.max_tokens
            || plan.logical_tokens as usize != plan.token_ids.len()
            || plan.padded_tokens != plan.logical_tokens
        {
            return Err("pipeline plan exceeds runner capacity".into());
        }
        // A ticket may mix final and non-final prompt chunks: the tail samples
        // every row and returns only the tokens of rows that asked for one.
        if plan.rows.is_empty() {
            return Err("empty pipeline batch".into());
        }
        Ok(())
    }

    /// Takes `plan` for this turn: from ahead if it was taken early,
    /// otherwise prepared and started now.
    fn launch_inner(&mut self, plan: &PipelinePlan) -> Result<(), String> {
        self.check_plan(plan)?;
        if self.current.is_some() {
            return Err("pipeline stage launched a plan before completing the last".into());
        }
        let resources = self
            .resources
            .as_mut()
            .ok_or("pipeline resources already released")?;
        if let Some(channel) = &mut resources.outbound {
            let completed = channel.poll_sends().map_err(|e| {
                format!(
                    "stage {} before work {}: {e}",
                    self.config.stage_id, plan.work_id
                )
            })?;
            for _ in 0..completed {
                resources.source_leases.pop_front();
            }
        }
        let started = match self.ahead.take() {
            Some(Ahead::Started(started)) if started.prepared.work == plan.work_id => started,
            Some(Ahead::Prepared(prepared)) if prepared.work == plan.work_id => {
                self.start(plan, prepared)?
            }
            Some(ahead) => {
                return Err(format!(
                    "pipeline stage took work {} ahead but was handed work {}",
                    ahead.work(),
                    plan.work_id
                ));
            }
            None => {
                let prepared = self.prepare(plan)?;
                self.start(plan, prepared)?
            }
        };
        self.current = Some(started);
        Ok(())
    }

    fn complete_inner(
        &mut self,
        plan: &PipelinePlan,
        next: Option<&PipelinePlan>,
    ) -> Result<Option<PipelineSamples>, String> {
        if self.current.is_none() {
            self.launch_inner(plan)?;
        }
        let started = self.current.take().expect("launched above");
        if started.prepared.work != plan.work_id {
            return Err("pipeline stage completed a plan it did not launch".into());
        }
        // Take the queued plan's host work, and on a stage without a receive
        // its launch, while this plan computes: the device then runs the two
        // back to back instead of idling through the hand-off.
        // A chunk with an image to encode waits until this plan's sends are
        // posted. Its encoder holds the host, and taken early it would keep
        // them from the next stage for a whole encoder run. Rows an encoder
        // sent are only copied, like the tokens.
        if let Some(next) = next
            && self.resources.is_some()
            && !self.needs_encode(next)
        {
            self.check_plan(next)?;
            let prepared = self.prepare(next)?;
            let receives = self.resources.as_ref().is_some_and(|r| r.inbound.is_some());
            self.ahead = Some(if receives {
                Ahead::Prepared(prepared)
            } else {
                Ahead::Started(self.start(next, prepared)?)
            });
        }
        self.finish(plan, started)
    }

    /// Whether a row of `plan` reaches one of its request's images that
    /// stage 0 may have to encode.
    fn needs_encode(&self, plan: &PipelinePlan) -> bool {
        plan_needs_encode(self.media.as_deref(), plan)
    }

    /// Builds `plan`'s batch, zeroes its fresh pages and stages its inputs.
    fn prepare(&mut self, plan: &PipelinePlan) -> Result<Prepared, String> {
        let _range = engine_core::nvtx::Range::with_dynamic_name(
            || {
                format!(
                    "pp.prepare stage={} work={}",
                    self.config.stage_id, plan.work_id
                )
            },
            engine_core::nvtx::color::EXECUTOR_EXECUTE,
        );
        let resources = self
            .resources
            .as_mut()
            .ok_or("pipeline resources already released")?;
        let speculating = resources.executor.speculates();
        let mut batch = plan_to_batch(
            plan,
            &self.geometry,
            &resources.kv,
            self.config.max_context,
            speculating,
        )?;
        if let Some(media) = &self.media {
            attach_images(&mut batch, plan, media);
        }
        let mut ops = plan_kv_ops(plan, &resources.kv)?;
        ops.extend(fresh_page_zero_ops(plan, &self.geometry, &resources.kv)?);
        resources
            .kv
            .cache()
            .apply_ops(resources.rt.as_mut(), 0, &ops);
        let tokens = plan.token_ids.len();
        resources
            .executor
            .encode_images(resources.rt.as_mut(), &mut batch)?;
        resources.executor.prepare(resources.rt.as_mut(), &batch)?;
        if let Some(media) = &self.media {
            for row in &plan.rows {
                media.retain_past(row.request_id, chunk(row));
            }
        }
        Ok(Prepared {
            work: plan.work_id,
            prefill: batch.is_prefill(),
            batch,
            tokens,
        })
    }

    /// Receives `plan`'s activations and launches its forward.
    fn start(&mut self, plan: &PipelinePlan, prepared: Prepared) -> Result<Started, String> {
        let resources = self
            .resources
            .as_mut()
            .ok_or("pipeline resources already released")?;
        let receive_start = Instant::now();
        let mut receive_views = Vec::new();
        if let Some(channel) = &mut resources.inbound {
            let _receive = engine_core::nvtx::Range::with_dynamic_name(
                || {
                    format!(
                        "pp.receive stage={} work={}",
                        self.config.stage_id, plan.work_id
                    )
                },
                engine_core::nvtx::color::EXECUTOR_EXECUTE,
            );
            let rows = i64::try_from(prepared.tokens).map_err(|e| e.to_string())?;
            // Coordinator slot ids can arrive in any order. Rotate locally
            // only after the previous forward has fenced its input copies.
            let slot =
                take_receive_slot(&mut resources.next_receive, resources.receive_buffers.len());
            // In boundary order, as the previous stage posts its sends.
            for (buffer, shape) in resources.receive_buffers[slot]
                .iter()
                .zip(&resources.boundary)
            {
                let elements = wire_elements(*shape, prepared.tokens)?;
                channel
                    .receive(resources.rt.as_mut(), buffer, elements)
                    .map_err(|e| {
                        format!(
                            "stage {} work {} slot {} receive buffer {slot} ({} rows, {} tokens): {e}",
                            self.config.stage_id,
                            plan.work_id,
                            plan.slot_id,
                            plan.rows.len(),
                            prepared.tokens
                        )
                    })?;
                let width = i64::try_from(shape.width).map_err(|e| e.to_string())?;
                receive_views.push(
                    resources
                        .rt
                        .create_view(buffer, &[rows, width], shape.dtype),
                );
            }
        }
        let receive_us = receive_start.elapsed().as_micros();
        let launched_at = Instant::now();
        let _launch = engine_core::nvtx::Range::with_dynamic_name(
            || {
                format!(
                    "pp.launch stage={} work={}",
                    self.config.stage_id, plan.work_id
                )
            },
            engine_core::nvtx::color::EXECUTOR_EXECUTE,
        );
        let tail = self.config.stage_id + 1 == self.config.num_stages;
        let sample = plan.rows.iter().any(|row| row.sample);
        resources.executor.launch(
            resources.rt.as_mut(),
            &prepared.batch,
            &receive_views,
            sample && tail,
        )?;
        Ok(Started {
            prepared,
            receive_us,
            launched_at,
        })
    }

    /// Waits for `plan`'s forward, then posts its sends or returns its tokens.
    fn finish(
        &mut self,
        plan: &PipelinePlan,
        started: Started,
    ) -> Result<Option<PipelineSamples>, String> {
        let Started {
            prepared,
            receive_us,
            launched_at,
        } = started;
        let resources = self
            .resources
            .as_mut()
            .ok_or("pipeline resources already released")?;
        let wait_start = Instant::now();
        let output = {
            let _compute = engine_core::nvtx::Range::with_dynamic_name(
                || {
                    format!(
                        "pp.compute stage={} work={}",
                        self.config.stage_id, plan.work_id
                    )
                },
                engine_core::nvtx::color::EXECUTOR_EXECUTE,
            );
            resources
                .executor
                .finish(resources.rt.as_mut(), prepared.batch)?
        };
        if self.diagnostics {
            tracing::info!(
                stage = self.config.stage_id,
                work = plan.work_id,
                tokens = plan.logical_tokens,
                rows = plan.rows.len(),
                prefill = prepared.prefill,
                receive_us,
                compute_us = launched_at.elapsed().as_micros(),
                wait_us = wait_start.elapsed().as_micros(),
                ahead = matches!(self.ahead, Some(Ahead::Started(_))),
                "pp.timing"
            );
        }
        match output {
            PipelineStageOutput::Activations(tensors) => {
                let _send = engine_core::nvtx::Range::with_dynamic_name(
                    || {
                        format!(
                            "pp.send stage={} work={}",
                            self.config.stage_id, plan.work_id
                        )
                    },
                    engine_core::nvtx::color::EXECUTOR_EXECUTE,
                );
                resources.post_sends(tensors, prepared.tokens)?;
                Ok(None)
            }
            PipelineStageOutput::PrefillComplete => Ok(None),
            PipelineStageOutput::Tokens(tokens) => {
                if tokens.len() != plan.rows.len() {
                    return Err("pipeline sampler did not return one token per row".into());
                }
                sampled_tokens(
                    tokens
                        .into_iter()
                        .zip(&plan.rows)
                        .filter_map(|(token, row)| row.sample.then_some(token))
                        .collect(),
                )
                .map(|tokens| {
                    Some(PipelineSamples {
                        tokens,
                        ..PipelineSamples::default()
                    })
                })
            }
            PipelineStageOutput::Committed {
                tokens,
                next_drafts,
            } => committed_samples(plan, tokens, next_drafts),
        }
    }
}

/// Fences a runner keeps; waiting on a dropped one waits on the oldest kept,
/// which marks later work.
const MAX_FENCES: usize = 64;

impl StageExecution for PipelineStageRunner {
    fn synchronize(&mut self) {
        if let Some(resources) = &mut self.resources {
            resources.rt.synchronize_devices();
        }
    }

    fn record_fence(&mut self) -> u64 {
        let Some(resources) = &mut self.resources else {
            return 0;
        };
        let event = resources.rt.event_create();
        resources.rt.event_record(&event);
        let id = self.next_fence;
        self.next_fence += 1;
        self.fences.push_back((id, event));
        while self.fences.len() > MAX_FENCES {
            self.fences.pop_front();
        }
        id
    }

    fn wait_fence(&mut self, fence: u64) {
        let Some(resources) = &mut self.resources else {
            return;
        };
        // The first kept fence at or after `fence` marks at least its work.
        match self.fences.iter().position(|(id, _)| *id >= fence) {
            Some(index) => {
                resources.rt.event_synchronize(&self.fences[index].1);
                self.fences.drain(..=index);
            }
            None => resources.rt.synchronize_devices(),
        }
    }

    fn execute(&mut self, plan: &PipelinePlan) -> Result<Option<PipelineSamples>, String> {
        self.complete(plan, None)
    }

    fn launch(&mut self, plan: &PipelinePlan) -> Result<(), String> {
        if self.failed || self.drained {
            return Err("pipeline stage is failed or drained".into());
        }
        let result = self.launch_inner(plan);
        if result.is_err() {
            self.failed = true;
        }
        result
    }

    fn complete(
        &mut self,
        plan: &PipelinePlan,
        next: Option<&PipelinePlan>,
    ) -> Result<Option<PipelineSamples>, String> {
        if self.failed || self.drained {
            return Err("pipeline stage is failed or drained".into());
        }
        let _work = engine_core::nvtx::Range::with_dynamic_name(
            || {
                format!(
                    "pp stage={} epoch={} work={} slot={}:{} rows={} tokens={}",
                    self.config.stage_id,
                    plan.identity.as_ref().map_or(0, |i| i.epoch),
                    plan.work_id,
                    plan.slot_id,
                    plan.slot_generation,
                    plan.rows.len(),
                    plan.logical_tokens
                )
            },
            engine_core::nvtx::color::EXECUTOR_EXECUTE,
        );
        let _span = tracing::info_span!(
            "max.pp.work",
            stage = self.config.stage_id,
            work = plan.work_id,
            slot = plan.slot_id,
            generation = plan.slot_generation
        )
        .entered();
        let result = self.complete_inner(plan, next);
        if self.diagnostics
            && let Some(resources) = &self.resources
        {
            tracing::info!(
                stage = self.config.stage_id,
                work = plan.work_id,
                retained_sources = resources.source_leases.len(),
                receive_buffers = resources.receive_buffers.len(),
                "pp.retained"
            );
        }
        if result.is_err() {
            self.failed = true;
        }
        result
    }

    fn drain(&mut self) -> Result<(), String> {
        if self.drained {
            return Ok(());
        }
        if let Some(resources) = &mut self.resources {
            // A plan launched or taken ahead still reads and writes device
            // memory.
            if self.current.take().is_some() | self.ahead.take().is_some() {
                resources.rt.synchronize_devices();
            }
            let inbound = resources
                .inbound
                .as_mut()
                .map_or(Ok(()), |channel| channel.drain());
            let outbound = resources
                .outbound
                .as_mut()
                .map_or(Ok(()), |channel| channel.drain());
            if let Err(error) = inbound.and(outbound) {
                self.failed = true;
                return Err(error);
            }
        }
        self.drained = true;
        if self.failed {
            return Err("pipeline stage failed; restart its entire process".into());
        }
        Ok(())
    }
}

impl Drop for PipelineStageRunner {
    fn drop(&mut self) {
        let _ = self.drain();
        if self.failed {
            // Abort does not prove GPU visibility or safe allocator reuse.
            // Keep the complete runtime alive until the supervisor exits this
            // worker; freeing only the output would let its address be recycled.
            if let Some(resources) = self.resources.take() {
                std::mem::forget(resources);
            }
        }
    }
}

/// The tail's parameters for `row`: greedy when the coordinator sent none.
fn row_sampling(row: &PipelineRow) -> Result<SamplerConfig, String> {
    let Some(sampling) = row.sampling else {
        return Ok(SamplerConfig::default());
    };
    let config = SamplerConfig {
        repetition_penalty: 1.0,
        temperature: sampling.temperature,
        top_k: sampling.top_k,
        top_p: sampling.top_p,
        min_p: 0.0,
        seed: sampling.seed,
        thinking_temperature: None,
    };
    config
        .validate()
        .map_err(|e| format!("pipeline row sampling: {e}"))?;
    Ok(config)
}

/// Reshapes a verify ticket's plain batch, whose rows each hold a first token
/// and then `k` drafts, into the fused graph's: one token a row, with the
/// drafts beside it. The KV inputs stay as they are: they already start at
/// each row's cached length.
pub(crate) fn split_drafts(batch: &mut ReadyBatch, k: usize) -> Result<(), String> {
    let mut drafts = SmallVec::new();
    let mut tokens = SmallVec::new();
    for sequence in &mut batch.sequences {
        if sequence.active_tokens.len() != k + 1 {
            return Err("a verify row holds its first token and its drafts".into());
        }
        drafts.push(SmallVec::from_slice(&sequence.active_tokens[1..]));
        sequence.active_tokens.truncate(1);
        sequence.is_prefilling = false;
        tokens.push(sequence.active_tokens[0]);
    }
    batch.row_offsets = (0..=u32::try_from(tokens.len()).map_err(|e| e.to_string())?).collect();
    batch.tokens = tokens;
    batch.spec_draft_tokens = Some(drafts);
    // The scores pair with the drafts they ranked; new drafts drop them.
    batch.spec_per_row = None;
    Ok(())
}

/// Converts the coordinator's per-leaf page tables into the step inputs of the
/// stage's unified cache: one lookup table per paged leaf, in the little page
/// ids the coordinator's pool assigned. Window leaves keep absolute logical
/// positions; the columns before a table's start map to the leaf's null page,
/// never to another request's live page.
///
/// With `speculating`, for a stage whose fused graph verifies the ticket's
/// drafts ([`StageForward::speculates`]), its verify rows hold their token
/// with the drafts beside it, the step is a verify step (a context step for a
/// ticket without drafts), and its records count the drafts as a complete
/// engine's step does.
///
/// # Errors
/// Returns invalid row/chunk geometry, missing leaves, out-of-range physical
/// pages, insufficient retained context, and lookup-table capacity violations.
#[allow(clippy::too_many_lines)]
fn plan_to_batch(
    plan: &PipelinePlan,
    geometry: &StageGeometry,
    kv: &UnifiedKv,
    max_context: usize,
    speculating: bool,
) -> Result<ReadyBatch, String> {
    validate_rows(&plan.rows, &plan.token_ids, &plan.row_offsets)?;
    let drafts = speculating.then(|| ticket_drafts(plan)).transpose()?;
    let page_size = geometry.page_size;
    if page_size == 0
        || plan
            .rows
            .iter()
            .any(|row| row.chunk_end as usize > max_context)
    {
        return Err("pipeline batch has invalid cache geometry or context length".into());
    }
    let to_i32 = |bound: u32| i32::try_from(bound).map_err(|e| e.to_string());
    let mut sequences = SmallVec::new();
    for (row, bounds) in plan.rows.iter().zip(plan.row_offsets.windows(2)) {
        sequences.push(SequenceInfo {
            id: RequestId(row.request_id),
            seat: row.seat,
            first_in_seat: row.step_id == 0,
            active_tokens: SmallVec::from_slice(
                &plan.token_ids[bounds[0] as usize..bounds[1] as usize],
            ),
            cached_token_count: row.cached_length as usize,
            is_prefilling: !row.sample || bounds[1] - bounds[0] > 1,
            sampling: row_sampling(row)?,
            // The coordinator's replay bounds: the forward clips window reads at
            // `swa_begin` and writes no shared page below `global_write_floor`.
            swa_begin: to_i32(row.window_start)?,
            global_write_floor: to_i32(row.write_floor)?,
            ..SequenceInfo::default()
        });
    }
    // Each row as `(query_len, cache_len)`; `validate_rows` checked that
    // the two sum to its `chunk_end`.
    let row_dims: Vec<(u32, u32)> = (plan.rows.iter())
        .zip(plan.row_offsets.windows(2))
        .map(|(row, bounds)| (bounds[1] - bounds[0], row.cached_length))
        .collect();
    if row_dims.is_empty() {
        return Err("empty query".into());
    }
    // The graph checks no bounds on the rows its requests' seats name.
    let seats = 1..=max_rows_per_replica(kv);
    if (plan.rows.iter()).any(|row| !seats.contains(&(row.seat as usize))) {
        return Err("pipeline row holds no seat of its stage".into());
    }
    let lut_width = kv.lut_width();
    let mut luts = SmallVec::new();
    for group in 0..kv.n_groups() {
        let leaf = kv.group_leaf(group);
        let binding = &kv.bindings()[usize::from(leaf.0)];
        let group_geometry = &geometry.groups[group];
        let mut lookup = vec![binding.null_id; plan.rows.len() * lut_width];
        for (index, row) in plan.rows.iter().enumerate() {
            let table = row
                .page_tables
                .iter()
                .find(|table| table.cache_class == u32::from(leaf.0))
                .ok_or("pipeline row is missing its local KV leaf")?;
            if group_geometry.paged_scratch {
                // The request's one scratch page, as the single-engine path's
                // `LutCols::Scratch` lays it out: column 0, the rest null.
                let &[page] = table.pages.as_slice() else {
                    return Err("pipeline scratch table holds other than one page".into());
                };
                if table.start_position != 0
                    || page == binding.null_id
                    || u64::from(page) >= binding.blocks
                {
                    return Err("pipeline scratch table names no live page".into());
                }
                lookup[index * lut_width] = page;
                continue;
            }
            let mut distinct_pages = HashSet::with_capacity(table.pages.len());
            if table.pages.iter().any(|page| !distinct_pages.insert(*page)) {
                return Err("pipeline page table repeats a physical page".into());
            }
            let start = table.start_position as usize;
            // A replayed window (a `DSpark` draft's) holds below the row only
            // the pages its prompt end reads: the row needs the one it writes
            // first on.
            let first_required = if group_geometry.prefix_cached {
                group_geometry.sliding_window.map_or(0, |window| {
                    (row.cached_length as usize).saturating_sub(window.saturating_sub(1))
                })
            } else {
                row.cached_length as usize / page_size * page_size
            };
            let first_page = start / page_size;
            let needed_pages = (row.chunk_end as usize).div_ceil(page_size);
            // Page `null_id` is never a live page: the pool holds it for life,
            // and a window leaf's reclaimed head is simply not sent.
            if !start.is_multiple_of(page_size)
                || start > first_required
                || first_page + table.pages.len() < needed_pages
                || first_page + table.pages.len() > lut_width
                || table
                    .pages
                    .iter()
                    .any(|&page| page == binding.null_id || u64::from(page) >= binding.blocks)
            {
                return Err("pipeline page table cannot cover its active attention context".into());
            }
            let dst = index * lut_width + first_page;
            lookup[dst..dst + table.pages.len()].copy_from_slice(&table.pages);
        }
        luts.push(LeafLut { leaf, rows: lookup });
    }
    // A recurrent leaf's table is the request's one live row, which the
    // graph reads through a `[layers * batch]` row-id table, layer-major; a
    // speculating stage's verify ring is a scratch row the plan carries the
    // same way.
    let mut rows = SmallVec::new();
    let batch_rows = plan.rows.len();
    for leaf in kv.staged_row_leaves() {
        let binding = &kv.bindings()[usize::from(leaf.0)];
        let layers = kv.leaf_layers(leaf);
        let mut table = vec![0; layers * batch_rows];
        for (index, row) in plan.rows.iter().enumerate() {
            let table_of = row
                .page_tables
                .iter()
                .find(|table| table.cache_class == u32::from(leaf.0))
                .ok_or("pipeline row is missing its row leaf")?;
            let page = match table_of.pages.as_slice() {
                [page] if *page != binding.null_id && u64::from(*page) < binding.blocks => *page,
                _ => return Err("pipeline recurrent page table is not one live row".into()),
            };
            let layers_u32 = u32::try_from(layers).map_err(|e| e.to_string())?;
            for layer in 0..layers_u32 {
                table[layer as usize * batch_rows + index] = page * layers_u32 + layer;
            }
        }
        rows.push(LeafRows {
            leaf,
            layers: u32::try_from(layers).map_err(|e| e.to_string())?,
            rows: table,
        });
    }
    let step = if let Some(k) = drafts {
        // A fused speculative graph reads the records a complete engine's
        // step stages, its drafts' included.
        let records = kv
            .cache()
            .row_records(&row_dims, u32::try_from(1 + k).map_err(|e| e.to_string())?);
        KvStepInputs {
            cache_lengths: plan.rows.iter().map(|row| row.cached_length).collect(),
            max_lengths: records.max_lengths,
            mixed_step_split: records.mixed_step_split,
            lut_width: u32::try_from(lut_width).map_err(|e| e.to_string())?,
            luts,
            rows,
            sparse: None,
            // A pipeline stage stamps no in-forward rung.
            checkpoint_slots: 0,
            checkpoint_tokens: SmallVec::new(),
            checkpoint_rows: SmallVec::new(),
            per_group_dispatch: records.per_group_dispatch,
            per_group_draft_dispatch: records.per_group_draft_dispatch,
            real_rows: plan.rows.len(),
        }
    } else {
        // The stage's records come from the KV layer over its rows, unsplit:
        // the step binds no split record, and its rows carry their drafts as
        // queries.
        let records = kv.cache().unsplit_row_records(&row_dims);
        KvStepInputs {
            cache_lengths: plan.rows.iter().map(|row| row.cached_length).collect(),
            max_lengths: records.max_lengths,
            // A stage step binds no split: zeros give the unsplit launch, so a
            // mixed stage step stays correct, only slower.
            mixed_step_split: [0; engine_core::mixed_step_split::MIXED_STEP_SPLIT_SIZE],
            lut_width: u32::try_from(lut_width).map_err(|e| e.to_string())?,
            luts,
            rows,
            // A pipeline stage holds no sparse leaf.
            sparse: None,
            checkpoint_slots: 0,
            checkpoint_tokens: SmallVec::new(),
            checkpoint_rows: SmallVec::new(),
            per_group_dispatch: records.per_group_dispatch,
            per_group_draft_dispatch: SmallVec::new(),
            real_rows: plan.rows.len(),
        }
    };
    let mut batch = ReadyBatch {
        data_parallel_splits: smallvec::SmallVec::new(),
        batch_id: plan.work_id,
        sequences,
        tokens: SmallVec::from_slice(&plan.token_ids),
        row_offsets: SmallVec::from_slice(&plan.row_offsets),
        ..ReadyBatch::default()
    };
    batch.attach_kv_steps([step], kv.bindings());
    match drafts {
        Some(0) => batch.spec_plan = SpecStepPlan::Context,
        Some(k) => {
            split_drafts(&mut batch, k)?;
            batch.spec_plan = SpecStepPlan::Verify { k };
        }
        None => {}
    }
    Ok(batch)
}

/// The drafts every row of `plan` verifies: 0 for a ticket of none.
fn ticket_drafts(plan: &PipelinePlan) -> Result<usize, String> {
    let k = plan.rows.first().map_or(0, |row| row.draft_tokens as usize);
    if plan.rows.iter().any(|row| row.draft_tokens as usize != k) {
        return Err("a speculating ticket verifies every row's drafts or none".into());
    }
    Ok(k)
}

/// Gives each of `batch`'s rows the images of its request whose placeholder
/// run meets the row's tokens, as a complete engine's scheduler copies a
/// request's in-window images, then builds the batch's image inputs, which
/// pin their cached rows. An image a row's chunk only starts or finishes is
/// copied whole: the encoder encodes and caches all of it, and the batch
/// takes the rows in the window.
fn attach_images(batch: &mut ReadyBatch, plan: &PipelinePlan, media: &PipelineMedia) {
    for (seq, row) in batch.sequences.iter_mut().zip(&plan.rows) {
        let Some(images) = media.images(row.request_id) else {
            continue;
        };
        let window = seq.vision_window();
        seq.images.extend(
            images
                .iter()
                .filter(|image| !image.active_rows(window.start, window.end).is_empty())
                .cloned(),
        );
    }
    batch.build_vision();
    media.lease(batch);
}

fn plan_needs_encode(media: Option<&PipelineMedia>, plan: &PipelinePlan) -> bool {
    media.is_some_and(|media| {
        plan.rows
            .iter()
            .any(|row| media.needs_encode(row.request_id, chunk(row)))
    })
}

/// The prompt positions `row` computes.
fn chunk(row: &PipelineRow) -> std::ops::Range<usize> {
    row.cached_length as usize..row.chunk_end as usize
}

/// Zero ops for the pages `plan` writes for the first time. The coordinator's
/// pool marks a recycled page stale and zeroes it on the coordinator side only,
/// so a stage would otherwise read the bytes a finished request left in the
/// unwritten tail of a row's last page, and a NaN there reaches the logits.
fn fresh_page_zero_ops(
    plan: &PipelinePlan,
    geometry: &StageGeometry,
    kv: &UnifiedKv,
) -> Result<Vec<KvOp>, String> {
    let spec = &kv.cache().derived().spec;
    let mut ops = Vec::new();
    for group in 0..kv.n_groups() {
        let leaf = kv.group_leaf(group);
        let null_id = kv.bindings()[usize::from(leaf.0)].null_id;
        let leaf_shared = hit_shares(spec.leaves[usize::from(leaf.0)].class);
        for row in &plan.rows {
            for page in fresh_pages(
                row,
                leaf_shared,
                u32::from(leaf.0),
                geometry.page_size,
                null_id,
            )? {
                ops.push(KvOp::Zero { leaf, page });
            }
        }
    }
    Ok(ops)
}

/// The ops the coordinator's pool queued for the plan's rows, in order: a
/// recurrent leaf's live row zeroed or restored from a checkpoint, and a
/// rung's live pages copied onto their successor. A zero is a copy from the
/// leaf's null page.
fn plan_kv_ops(plan: &PipelinePlan, kv: &UnifiedKv) -> Result<Vec<KvOp>, String> {
    let bindings = kv.bindings();
    plan.kv_ops
        .iter()
        .filter_map(|op| {
            let leaf = usize::try_from(op.leaf).map_err(|e| e.to_string());
            // An op on a leaf only a later stage holds (its scratch) is not
            // this stage's to apply.
            match leaf {
                Ok(leaf) if leaf >= bindings.len() => None,
                _ => Some(leaf.map(|leaf| (leaf, op))),
            }
        })
        .map(|leaf| {
            let (leaf, op) = leaf?;
            let binding = bindings
                .get(leaf)
                .ok_or("pipeline plan op names a leaf the stage lacks")?;
            let page = |page: u32| {
                (page != binding.null_id && u64::from(page) < binding.blocks)
                    .then_some(page)
                    .ok_or("pipeline plan op names a page outside the leaf")
            };
            let leaf = LeafId(u16::try_from(leaf).map_err(|e| e.to_string())?);
            Ok(if op.src == 0 {
                KvOp::Zero {
                    leaf,
                    page: page(op.dst)?,
                }
            } else {
                KvOp::Copy {
                    leaf,
                    src: page(op.src)?,
                    dst: page(op.dst)?,
                }
            })
        })
        .collect()
}

/// Whether a prefix hit shares `class`'s pages below the hit, so a replay
/// below it must leave them as they are: a paged leaf the hit does not rebuild.
/// A request-private window's replay and a scratch page are the row's own.
fn hit_shares(class: engine_kv::pool::spec::LeafClass) -> bool {
    use engine_kv::pool::spec::LeafClass;
    matches!(class, LeafClass::Full { .. } | LeafClass::Window { .. }) && !class.private_pages()
}

/// The pages of `leaf` that `row` writes first: from its cached length up to
/// its chunk end. The page holding the cached length is never one of them: it
/// already holds the row's earlier tokens. When the prefix hit shares `leaf`
/// (`leaf_shared`), its pages below the row's `write_floor` belong to the
/// prefix cache, which other requests and the tiers read, so they are not
/// fresh either.
fn fresh_pages(
    row: &PipelineRow,
    leaf_shared: bool,
    leaf: u32,
    page_size: usize,
    null_id: u32,
) -> Result<Vec<u32>, String> {
    let table = row
        .page_tables
        .iter()
        .find(|table| table.cache_class == leaf)
        .ok_or("pipeline row is missing its local KV leaf")?;
    let first_page = table.start_position as usize / page_size;
    let from = if leaf_shared {
        row.cached_length.max(row.write_floor)
    } else {
        row.cached_length
    };
    let fresh = (from as usize).div_ceil(page_size)..(row.chunk_end as usize).div_ceil(page_size);
    Ok(fresh
        .filter_map(|page| table.pages.get(page.checked_sub(first_page)?).copied())
        .filter(|&id| id != null_id)
        .collect())
}

/// The samples of `plan`'s sampling rows, from what a fused speculative
/// graph committed for every row.
fn committed_samples(
    plan: &PipelinePlan,
    tokens: Vec<SmallVec<[engine_core::SampledToken; 4]>>,
    next_drafts: Vec<SmallVec<[i64; 4]>>,
) -> Result<Option<PipelineSamples>, String> {
    if tokens.len() != plan.rows.len() || next_drafts.len() != plan.rows.len() {
        return Err("a speculating stage did not commit every planned row".into());
    }
    let mut samples = PipelineSamples::default();
    for ((committed, drafts), row) in tokens.into_iter().zip(next_drafts).zip(&plan.rows) {
        if !row.sample {
            continue;
        }
        if committed.is_empty() {
            return Err("a speculating stage committed no token for a sampling row".into());
        }
        samples
            .emitted
            .push(u32::try_from(committed.len()).map_err(|e| e.to_string())?);
        samples.tokens.extend(sampled_tokens(committed.into_vec())?);
        samples.next_drafts.extend(drafts);
    }
    Ok((!samples.emitted.is_empty()).then_some(samples))
}

fn sampled_tokens(tokens: Vec<engine_core::SampledToken>) -> Result<Vec<i64>, String> {
    tokens
        .into_iter()
        .map(|token| {
            token
                .get()
                .ok_or_else(|| "pipeline sampler returned an unusable token".into())
        })
        .collect()
}

fn take_receive_slot(next: &mut usize, slots: usize) -> usize {
    let slot = *next;
    *next = (slot + 1) % slots;
    slot
}

/// The BF16 elements the transport moves for `tokens` rows of `shape`.
fn wire_elements(shape: BoundaryTensorShape, tokens: usize) -> Result<usize, String> {
    tokens
        .checked_mul(shape.transport_width())
        .ok_or_else(|| "pipeline activation size overflow".into())
}

#[cfg(test)]
mod tests {
    use engine_proto::v1::PipelinePageTable;

    use super::*;

    #[test]
    fn receive_storage_is_bounded_by_local_forward_depth() {
        assert_eq!(PipelineStageRunnerConfig::receive_slots(1), 1);
        for window in 2..=engine_pp::coordinator::MAX_WINDOW {
            assert_eq!(PipelineStageRunnerConfig::receive_slots(window), 2);
        }
    }

    #[test]
    fn receive_slots_rotate_and_wrap() {
        for (window, expected) in [(1, [0; 6]), (16, [0, 1, 0, 1, 0, 1])] {
            let slots = PipelineStageRunnerConfig::receive_slots(window);
            let mut next = 0;
            for slot in expected {
                assert_eq!(take_receive_slot(&mut next, slots), slot);
            }
            assert_eq!(next, 0);
        }
    }

    const PAGE: usize = 128;
    const NULL: u32 = 0;

    fn batch(rows: &[&[i64]]) -> ReadyBatch {
        let mut offsets = vec![0];
        let mut tokens = SmallVec::new();
        let mut sequences = SmallVec::new();
        for row in rows {
            tokens.extend_from_slice(row);
            offsets.push(u32::try_from(tokens.len()).unwrap());
            sequences.push(SequenceInfo {
                active_tokens: SmallVec::from_slice(row),
                is_prefilling: true,
                ..SequenceInfo::default()
            });
        }
        ReadyBatch {
            sequences,
            tokens,
            row_offsets: SmallVec::from_vec(offsets),
            ..ReadyBatch::default()
        }
    }

    #[test]
    fn a_verify_row_keeps_its_first_token_beside_its_drafts() {
        let mut verify = batch(&[&[10, 1, 2], &[20, 3, 4]]);
        split_drafts(&mut verify, 2).unwrap();
        assert_eq!(verify.tokens.as_slice(), [10, 20]);
        assert_eq!(verify.row_offsets.as_slice(), [0, 1, 2]);
        let drafts: Vec<Vec<i64>> = verify
            .spec_draft_tokens
            .unwrap()
            .iter()
            .map(|d| d.to_vec())
            .collect();
        assert_eq!(drafts, [vec![1, 2], vec![3, 4]]);
        assert!(
            verify
                .sequences
                .iter()
                .all(|s| !s.is_prefilling && s.active_tokens.len() == 1)
        );
    }

    #[test]
    fn a_verify_row_holds_exactly_its_drafts() {
        assert!(split_drafts(&mut batch(&[&[10, 1]]), 2).is_err());
    }

    /// A row's seat is one of the stage's, counted from 1: its row in the
    /// state the stage's graph keeps, which its first step starts from zeros.
    #[test]
    fn a_row_off_its_stages_seats_is_refused() {
        let spec = (engine_kv::pool::testing::TestSpec::new().full("kv", 1))
            .max_seq_len(64)
            .max_batch(4);
        let kv = UnifiedKv::new(engine_kv::UnifiedKvCache::for_test(
            spec.spec(),
            spec.pool_bytes(8),
        ));
        let staged = |seat, step_id| {
            let plan = PipelinePlan {
                rows: vec![PipelineRow {
                    seat,
                    step_id,
                    page_tables: vec![PipelinePageTable {
                        cache_class: 0,
                        pages: vec![1],
                        start_position: 0,
                    }],
                    ..row(0, 3, 0, &[])
                }],
                token_ids: vec![5, 6, 7],
                row_offsets: vec![0, 3],
                ..PipelinePlan::default()
            };
            plan_to_batch(&plan, &StageGeometry::of_kv(&kv), &kv, 64, false)
        };
        for seat in [0, 5] {
            let err = staged(seat, 0).expect_err("the stage has seats 1 to 4");
            assert!(err.contains("holds no seat"), "{err}");
        }
        for (seat, step_id) in [(1, 0), (4, 0), (4, 1)] {
            let batch = staged(seat, step_id).expect("a seat of the stage");
            let row = &batch.sequences[0];
            assert_eq!((row.seat, row.first_in_seat), (seat, step_id == 0));
        }
    }

    /// A row's images come from the coordinator's registry: a chunk takes
    /// the image rows its tokens cover, scattered to their batch rows, and a
    /// text row or one past its image takes none.
    #[test]
    fn a_chunk_takes_the_image_rows_its_tokens_cover() {
        let media = Arc::new(PipelineMedia::default());
        let image = crate::pipeline_media::tests::image;
        let _first = media.attach(7, Arc::from(vec![image(1, 2, 6)]));
        let _past = media.attach(10, Arc::from(vec![image(2, 2, 6)]));
        let rows = [(7, 0, 4), (8, 0, 3), (10, 10, 2)];
        let plan = PipelinePlan {
            rows: rows
                .iter()
                .map(|&(request_id, cached, _)| PipelineRow {
                    request_id,
                    cached_length: cached,
                    ..PipelineRow::default()
                })
                .collect(),
            ..PipelinePlan::default()
        };
        let mut offsets = vec![0u32];
        let mut sequences = SmallVec::new();
        for &(id, cached, tokens) in &rows {
            offsets.push(offsets.last().unwrap() + tokens);
            sequences.push(SequenceInfo {
                id: RequestId(id),
                active_tokens: (0..i64::from(tokens)).collect(),
                cached_token_count: cached as usize,
                is_prefilling: true,
                ..SequenceInfo::default()
            });
        }
        let mut batch = ReadyBatch {
            sequences,
            row_offsets: SmallVec::from_slice(&offsets),
            ..ReadyBatch::default()
        };
        attach_images(&mut batch, &plan, &media);
        let counts: Vec<_> = batch.sequences.iter().map(|seq| seq.images.len()).collect();
        assert_eq!(counts, [1, 0, 0]);
        let vision = batch
            .vision
            .expect("the first row's chunk covers image rows");
        // Placeholders 2 and 3 of request 7's first four tokens.
        assert_eq!(vision.rows, 2);
        assert_eq!(vision.image_token_indices.as_slice(), [2, 3]);
    }

    /// Rows a disaggregated encoder sent fill a chunk's image rows as they
    /// came: stage 0 copies them through, caches nothing, and never calls
    /// its encoder.
    #[test]
    fn pulled_rows_fill_a_chunk_without_the_encoder() {
        use std::sync::Mutex;

        use engine_core::{
            VisionEmbeddingCache,
            request::{EmbeddingSource, MediaGrid, RequestImage},
        };

        use crate::vision_executor::{EncodedMisses, VisionEncoder, fill_batch_vision};

        struct Unreachable;
        impl VisionEncoder for Unreachable {
            fn encode_misses(
                &mut self,
                _: &mut dyn RuntimeBridge,
                _: u64,
                _: &[&EmbeddingSource],
            ) -> EncodedMisses {
                panic!("a pulled image must not be encoded");
            }
        }

        const HIDDEN: usize = 2;
        const ROWS: usize = 4;
        let pulled: Vec<u8> = (0..ROWS * HIDDEN * 2)
            .map(|i| u8::try_from(i).unwrap())
            .collect();
        let media = Arc::new(PipelineMedia::default());
        let _images = media.attach(
            7,
            Arc::from(vec![RequestImage {
                content_key: 1,
                image_token_indices: (2..6).collect(),
                num_tokens: 4,
                source: EmbeddingSource::HostBytes(Arc::from(pulled.clone().into_boxed_slice())),
                grid: MediaGrid::Unknown,
                positions: None,
            }]),
        );
        let plan = PipelinePlan {
            rows: vec![PipelineRow {
                request_id: 7,
                ..PipelineRow::default()
            }],
            ..PipelinePlan::default()
        };
        let mut batch = ReadyBatch {
            sequences: SmallVec::from_vec(vec![SequenceInfo {
                id: RequestId(7),
                active_tokens: (0..8).collect(),
                is_prefilling: true,
                ..SequenceInfo::default()
            }]),
            row_offsets: SmallVec::from_slice(&[0, 8]),
            ..ReadyBatch::default()
        };
        attach_images(&mut batch, &plan, &media);
        let cache = Mutex::new(VisionEmbeddingCache::new(1 << 20));
        let mut rt = engine_core::test_util::FakeBridge::new();
        fill_batch_vision(&mut rt, &mut Unreachable, &cache, None, HIDDEN, &mut batch);
        let vision = batch.vision.expect("the chunk covers the image");
        assert_eq!(vision.rows, 4);
        assert_eq!(&*vision.host_embeddings(), pulled.as_slice());
        assert!(cache.lock().unwrap().lookup(1).is_none());
    }

    /// A plan whose images all came from an encoder is prepared ahead like a
    /// text one; a plan with an image stage 0 encodes waits.
    #[test]
    fn only_a_plan_with_an_image_to_encode_waits_to_be_prepared() {
        use engine_core::request::EmbeddingSource;

        let media = Arc::new(PipelineMedia::default());
        let image = crate::pipeline_media::tests::image;
        let _pulled = media.attach(7, Arc::from(vec![image(1, 2, 4)]));
        let encoded = engine_core::request::RequestImage {
            source: EmbeddingSource::Pull(engine_core::request::EmbeddingHandle {
                content_key: 2,
                rows: 4,
                hidden: 8,
            }),
            ..image(2, 2, 4)
        };
        let _encoded = media.attach(8, Arc::from(vec![encoded]));
        let plan = |request_id| PipelinePlan {
            rows: vec![PipelineRow {
                request_id,
                cached_length: 0,
                chunk_end: 8,
                ..PipelineRow::default()
            }],
            ..PipelinePlan::default()
        };
        assert!(!plan_needs_encode(Some(&media), &plan(7)));
        assert!(plan_needs_encode(Some(&media), &plan(8)));
        assert!(!plan_needs_encode(Some(&media), &plan(9)));
        assert!(!plan_needs_encode(None, &plan(8)));
    }

    fn row(cached_length: u32, chunk_end: u32, start_position: u32, pages: &[u32]) -> PipelineRow {
        PipelineRow {
            sampling: None,
            cached_length,
            chunk_end,
            page_tables: vec![PipelinePageTable {
                cache_class: 3,
                pages: pages.to_vec(),
                start_position,
            }],
            ..PipelineRow::default()
        }
    }

    #[test]
    fn a_first_chunk_zeroes_every_page_it_covers_including_the_partial_last_one() {
        let pages = fresh_pages(&row(0, 300, 0, &[11, 12, 13]), true, 3, PAGE, NULL).unwrap();
        assert_eq!(pages, [11, 12, 13]);
    }

    #[test]
    fn the_page_holding_the_cached_length_is_kept() {
        // 130 cached tokens: page 1 holds tokens 128..130 and must keep them.
        let pages = fresh_pages(&row(130, 300, 0, &[11, 12, 13]), true, 3, PAGE, NULL).unwrap();
        assert_eq!(pages, [13]);
        // On a page boundary the next page is the first one written.
        let pages = fresh_pages(&row(256, 300, 0, &[11, 12, 13]), true, 3, PAGE, NULL).unwrap();
        assert_eq!(pages, [13]);
    }

    #[test]
    fn a_page_table_that_starts_late_is_indexed_from_its_start() {
        // A window leaf sends pages from absolute page 2.
        let pages = fresh_pages(&row(300, 400, 256, &[21, 22]), true, 3, PAGE, NULL).unwrap();
        assert_eq!(pages, [22]);
    }

    #[test]
    fn null_pages_and_pages_the_table_does_not_hold_are_skipped() {
        let pages = fresh_pages(&row(0, 400, 0, &[11, NULL]), true, 3, PAGE, NULL).unwrap();
        assert_eq!(pages, [11]);
    }

    #[test]
    fn a_replaying_row_zeroes_no_shared_page_below_its_hit() {
        // The row resumes at 128, a window below its 256-token hit.
        let replaying = PipelineRow {
            write_floor: 256,
            ..row(128, 300, 0, &[11, 12, 13])
        };
        assert_eq!(fresh_pages(&replaying, true, 3, PAGE, NULL).unwrap(), [13]);
        // A window the hit rebuilds holds its own pages from the replay start.
        assert_eq!(
            fresh_pages(&replaying, false, 3, PAGE, NULL).unwrap(),
            [12, 13]
        );
    }

    #[test]
    fn only_a_leaf_the_hit_shares_keeps_its_pages_below_the_write_floor() {
        use engine_kv::pool::spec::{Caching, LeafClass};
        let full = |caching| LeafClass::Full {
            group_index: 0,
            caching,
            sparse_offload: false,
        };
        let window = |caching| LeafClass::Window {
            tokens: std::num::NonZeroU32::new(16).expect("a window"),
            group_index: 1,
            caching,
        };
        assert!(hit_shares(full(Caching::Shared)));
        assert!(hit_shares(window(Caching::Shared)));
        assert!(hit_shares(window(Caching::Replayed)));
        assert!(!hit_shares(window(Caching::Private)));
        assert!(!hit_shares(LeafClass::PagedScratch { group_index: 2 }));
    }

    #[test]
    fn a_row_without_the_leaf_is_refused() {
        assert!(fresh_pages(&row(0, 128, 0, &[11]), true, 4, PAGE, NULL).is_err());
    }

    /// A speculating stage commits every row; only the rows that sample
    /// return their tokens and next drafts.
    #[test]
    fn committed_tokens_come_back_for_sampling_rows_only() {
        let plan = PipelinePlan {
            rows: [false, true]
                .into_iter()
                .map(|sample| PipelineRow {
                    sample,
                    draft_tokens: 2,
                    ..PipelineRow::default()
                })
                .collect(),
            ..PipelinePlan::default()
        };
        let tokens = |ids: &[i64]| {
            ids.iter()
                .map(|&id| engine_core::SampledToken::new(id))
                .collect()
        };
        let samples = committed_samples(
            &plan,
            vec![tokens(&[1]), tokens(&[5, 6, 7])],
            vec![SmallVec::from_slice(&[2, 3]), SmallVec::from_slice(&[8, 9])],
        )
        .unwrap()
        .expect("a sampling row");
        assert_eq!(samples.tokens, [5, 6, 7]);
        assert_eq!(samples.emitted, [3]);
        assert_eq!(samples.next_drafts, [8, 9]);
        let mut uneven = plan;
        uneven.rows[0].draft_tokens = 0;
        assert!(ticket_drafts(&uneven).is_err());
    }
}
