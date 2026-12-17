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
//! The overlap chain: every step launched behind the step in flight, and the
//! retire that reads what it left.
//!
//! A launch stages its step and, when a row of it continues a row of the step
//! in flight, runs the one in-place feed ([`FeedModel`]) over the staged
//! inputs first: the feed writes each continuing row's token (and a fused
//! speculative graph's drafts) and bumps its staged cache lengths from that
//! step's outputs on the device, as Python MAX's `update_with_future_token`
//! does. It then replays the step's captured graph, or launches its forward
//! eagerly, and returns once every kernel of the step is on the stream, so
//! the next launch may rewrite the inputs the step read.
//!
//! A sampled decoder's step dispatches its sampler over the forward's logits,
//! copying a scoring step's raw logits to the host first ([`LabelReadback`]);
//! a fused speculative graph's step holds the tokens and drafts it committed
//! ([`ContextOutputs`]). Either reads its outputs back into page-locked pads
//! behind its kernels and records the event its retire waits on.
//!
//! A step waiting for its gated grammar masks ([`ReadyBatch::grammar_mask_gate`])
//! launches only this far when it runs eagerly: its graph waits on its bitmask
//! gate, which opens once the step before it commits, after this launch
//! returns. Waiting for the submission here could wait on that gate (a kernel
//! the runtime loads mid-submission, `cuModuleLoadDataEx`, blocks until the
//! device drains, and the device is parked at the gate). [`StepChain::finish`]
//! completes it once the masks are published, dispatching a sampled step's
//! sampler with them.
//!
//! The chain takes no model type. A forward reaches it through
//! [`OverlapForward`], the registry boot's over the bridge's main model, the
//! artifact boot's over its decoder's handle, or already submitted by a
//! registry adapter's [`crate::spec_runtime::SpecContextForward`]
//! ([`StepChain::launch_submitted`]).

use std::sync::Mutex;

use engine_core::{
    AsyncExecToken, DeviceEventToken, Dtype, ExecutionResult, HostPadToken, LaunchedBatch,
    OverlapError, ReadyBatch, RequestId, RuntimeBridge, SampledToken, Sampler, TensorHandle,
    TensorMapHandle, VisionEmbeddingCache, phase, phase::Phase, ready_batch::SpecStepPlan,
};
use engine_spec_step::{DraftScoreRows, SpecStepError, SpecStepOutputs};
use smallvec::{SmallVec, smallvec};
use tracing::{debug, info, warn};

use crate::{
    graph_capture_manager::{CaptureTarget, DecodeReplay},
    graph_input_stager::{Input, stage_fresh},
    label_scores::score_label_rows_from_host,
    persistent_input_map::PersistentInputMap,
    sampler::{decode_token_tensor, parse_sampled_tokens, token_dtype_width},
    spec_feed::{
        FeedLayout, FeedModel, SPEC_FEED_SCORES_DESTINATION, derive_prev_to_curr_map,
        replica_bounds,
    },
    spec_runtime::{decode_f32_rows, decode_u32_rows, flat_scores_view},
    vision_executor::{ArenaImages, VisionEncoder, fill_batch_vision_in_arena},
};

/// A [`CaptureTarget`] a step can also launch without waiting on it: the one
/// input set it stages, and the model that reads it.
pub trait OverlapForward: CaptureTarget {
    /// The staged buffers the feed writes through, in its graph's input
    /// order: tokens, then a fused graph's drafts and draft scores, then
    /// cache lengths group-major and device-minor, then 3-axis positions.
    /// `None` when this forward cannot be fed.
    fn feed_destinations(&self) -> Option<Vec<&TensorHandle>>;

    /// Launches the forward over the staged set, behind `fed`, the feed's
    /// submission when one writes the set: the forward reads what the feed
    /// writes in place, and no runtime edge orders it behind those writes
    /// otherwise (its inputs are ready once staged).
    fn launch(&mut self, rt: &mut dyn RuntimeBridge, fed: Option<AsyncExecToken>)
    -> AsyncExecToken;
}

/// The registry boot's forward: the bridge's main model, fed its tokens only
/// ([`FeedLayout::Tokens`]).
impl OverlapForward for PersistentInputMap {
    fn feed_destinations(&self) -> Option<Vec<&TensorHandle>> {
        Some(vec![self.tokens_tensor()?])
    }

    /// The bridge launches its main model behind no execution, so this
    /// waits for the feed's submission first.
    fn launch(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        fed: Option<AsyncExecToken>,
    ) -> AsyncExecToken {
        if let Some(fed) = fed {
            await_feed(rt, fed);
        }
        rt.execute_model_async(self.map())
    }
}

/// What fills a batch's image embedding rows ahead of its forward.
pub struct Images<'a> {
    pub encoder: &'a mut dyn VisionEncoder,
    pub cache: &'a Mutex<VisionEmbeddingCache>,
    /// The decoder's hidden size, the width of an embedding row.
    pub hidden: usize,
    /// The KV arena's embedding leaf, when the GPU vision cache is on: the
    /// images the scheduler gave pages are served and written there.
    pub arena: Option<ArenaImages<'a>>,
}

/// Fills `batch`'s embedding rows through `images`, as Python MAX does
/// before a step's forward. A cache hit copies them on the host; a miss runs
/// the vision encoder and waits for it, which also waits out the step in
/// flight.
///
/// # Errors
/// `batch` carries images on an engine with no vision encoder, which the
/// request path never admits.
pub fn fill_images(
    images: Option<&mut Images<'_>>,
    rt: &mut dyn RuntimeBridge,
    batch: &mut ReadyBatch,
) -> Result<(), OverlapError> {
    match images {
        Some(images) => images.fill(rt, batch),
        None if batch.vision.is_some() => {
            return Err(OverlapError(
                "a step carries images, but the engine has no vision encoder to fill \
                 them; the request path admits media only on an engine that encodes it"
                    .into(),
            ));
        }
        None => {}
    }
    Ok(())
}

impl Images<'_> {
    /// Fills `batch`'s embedding rows from the arena and the cache, encoding
    /// each image it misses. A no-op without images.
    pub fn fill(&mut self, rt: &mut dyn RuntimeBridge, batch: &mut ReadyBatch) {
        fill_batch_vision_in_arena(
            rt,
            self.encoder,
            self.cache,
            self.arena.as_mut(),
            self.hidden,
            batch,
        );
    }
}

/// The names a fused speculative-decoding graph gives the outputs a step
/// reads: each row's next token, and the drafts it proposes for the step that
/// verifies them, and, for a verify step, how many drafts each row accepted.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ContextOutputs {
    pub num_accepted: String,
    pub next_tokens: String,
    pub next_draft_tokens: String,
    /// The distributions a draft that samples its proposals drew them from,
    /// which stay on the device for the step that verifies them: one output
    /// for the whole batch, or one per data-parallel replica in replica
    /// order. Empty for a draft that proposes by argmax.
    pub next_draft_probs: Vec<String>,
    /// The per-position confidence scores the graph emits beside its
    /// drafts (the ABI's fourth output): `None` on a graph that emits no
    /// scores, whose steps retire without them.
    pub draft_scores: Option<String>,
    /// The per-row verified lengths a `per_row_verify` export returns
    /// right after the scores: `None` on a graph without them, and read
    /// only by a step that verified drafts.
    pub verify_lengths: Option<String>,
}

impl ContextOutputs {
    /// The positional names a registry spec graph's outputs carry.
    #[must_use]
    pub fn positional() -> Self {
        Self {
            num_accepted: "output0".to_owned(),
            next_tokens: "output1".to_owned(),
            next_draft_tokens: "output2".to_owned(),
            next_draft_probs: Vec::new(),
            draft_scores: None,
            verify_lengths: None,
        }
    }
}

/// How a step's tokens come out of its forward.
pub enum Outputs<'a> {
    /// A sampled decoder's: the sampler picks each row's token from the
    /// forward's logits.
    Sampled(&'a mut dyn Sampler),
    /// A fused speculative graph's, by the names it gives them.
    Fused(&'a ContextOutputs),
}

/// What a launch drives besides the chain's own pads.
pub struct Step<'a, F> {
    pub forward: &'a mut F,
    /// The feed that writes the rows continuing from the step in flight;
    /// `None` when nothing can feed them, which a launch carrying such a row
    /// refuses.
    pub feed: Option<&'a FeedModel>,
    /// The captured graphs a step replays when one serves it.
    pub capture: Option<&'a mut dyn DecodeReplay>,
    pub outputs: Outputs<'a>,
    /// The batch the forward stages when it is not the step's own: a
    /// boundary replay, whose cached prompt rows run one token more, so the
    /// feed lands each token at that batch's offsets. `None` stages the
    /// step's own batch.
    pub forward_batch: Option<&'a ReadyBatch>,
}

/// The chain's page-locked pads, which no step in flight holds: a launch
/// takes one per output it reads back and its retire gives them back. An
/// output the backend grants no pad for is read with the blocking copy at
/// retire.
pub struct StepChain {
    pads: Vec<HostPadToken>,
    /// The pads a scoring step's logits land in, sized for the vocabulary.
    label_pads: Vec<HostPadToken>,
    launches: u64,
    /// The sampler output of the last sampled step retired, whose tokens the
    /// step after it fed from on the stream: that step's retire releases it.
    fed_from_tokens: Option<Box<dyn Send>>,
    /// The device references retired steps left: their output copies, feed
    /// buffers, events and sampler outputs, released by
    /// [`Self::release_retired`] at the next launch or finish, once no gate
    /// is closed. A retire runs between the launch of a step that waits for
    /// its masks and their publication, and a release the allocator hands
    /// back to the driver (a `cuMemFree`, a reclaim's unmap) waits for the
    /// device to drain, which waits at that step's gate.
    retired: Vec<Box<dyn Send>>,
}

impl Default for StepChain {
    fn default() -> Self {
        Self::new()
    }
}

/// A step the chain launched, until its retire: the one in-flight state
/// [`LaunchedBatch::pinned_result`] holds for it.
pub struct ChainStep {
    /// The requests of its rows, in row order, which the next step's feed
    /// matches its own rows against.
    rows: Vec<RequestId>,
    /// Per row, whether it pads the step to its captured shape: a pad row
    /// shares its replica's scratch id across steps, and neither feeds nor
    /// is fed.
    padding: Vec<bool>,
    /// The drafts per row it verified.
    verified: usize,
    /// Its place in the chain's launches, which names the step a later step
    /// was fed from.
    seq: u64,
    /// The launch whose outputs fed this step's rows, if any.
    fed_from: Option<u64>,
    /// The rows of this step that launch fed: the ones whose host state is
    /// stale.
    fed_rows: Vec<RequestId>,
    /// What the feed that launched it reads until the stream passes it.
    #[allow(dead_code)]
    feed: Option<FeedKeepalive>,
    /// A sampled step's sampler output map. The next step's feed reads
    /// this step's token buffer on the stream, and this step retires before
    /// that read is known to have run, so the chain holds it until the next
    /// step retires ([`StepChain::retire`]).
    sampler_out: Option<Box<dyn Send>>,
    state: State,
}

/// How far a step's launch got. One per step in flight, behind the
/// launched batch's box, so the fused step's size is not worth a box of its own.
#[allow(clippy::large_enum_variant)]
enum State {
    /// Its eager forward is submitted, behind its feed's submission, and its
    /// launch finishes once its gated masks are final ([`StepChain::finish`]).
    Pending { forward: AsyncExecToken },
    /// A sampled step whose forward is on the stream and whose sampler
    /// waits for its gated masks.
    Unsampled(StepLogits),
    /// A sampled step's tokens, reading back behind its event.
    Sampled(SampledStep),
    /// A fused graph's outputs, reading back behind its event.
    Fused(FusedStep),
    /// Between states while a finish runs; a step left here failed to finish.
    Finishing,
}

struct SampledStep {
    /// The sampler's `output0`: the next step's feed scatters from it, and
    /// the readback copies it.
    tokens: TensorHandle,
    readback: TokenReadback,
    /// A scoring step's logits, scored once the event has fired.
    labels: Option<LabelReadback>,
    /// Recorded behind the readback, so it fires once the tokens have landed
    /// and for nothing submitted after them.
    event: DeviceEventToken,
    /// The launched batch's rows, which the token output is parsed by.
    batch_size: usize,
}

struct FusedStep {
    /// Recorded behind the readback, so it fires once the outputs have landed.
    event: DeviceEventToken,
    /// The eager forward's output map, kept only on a bridge that cannot
    /// copy the outputs the step holds out of it
    /// ([`RuntimeBridge::copy_tensor_owned`]). `None` otherwise, and for a
    /// replayed graph, whose capture owns its outputs.
    outputs: Option<TensorMapHandle>,
    /// Whether it replayed a captured graph: each replay of it rewrites its
    /// outputs, so they are copied out at launch.
    replayed: bool,
    /// Each row's accepted drafts, which the next step's feed advances the
    /// row's cache lengths by, plus one; read back for a verify step only.
    num_accepted: (TensorHandle, Option<Readback>),
    next_tokens: (TensorHandle, Readback),
    next_drafts: (TensorHandle, Readback),
    /// The step's draft scores (the graph's fourth output) and how their
    /// readback reaches the host; `None` on a score-free step.
    draft_scores: Option<(TensorHandle, ConfidenceReadback)>,
    /// The per-row verified lengths a per-row step's graph chose on the
    /// device, and their readback; `None` on a step that verified nothing.
    verify_lengths: Option<(TensorHandle, ConfidenceReadback)>,
    /// Its draft distributions on the device, one per name
    /// [`ContextOutputs::next_draft_probs`] gives, until the caller takes them.
    next_draft_probs: Vec<TensorHandle>,
}

/// What a retired step's outputs read, handed straight to the commit.
#[allow(clippy::large_enum_variant)]
pub enum Retired {
    /// A sampled step's token per row.
    Tokens(SmallVec<[SampledToken; 32]>),
    /// A fused graph's committed tokens and drafts.
    Spec(SpecStepOutputs),
}

/// A step [`StepChain::retire`] retired: the batch it ran, what the chain
/// knew of it, and its outputs, or why they did not parse.
pub struct RetiredStep {
    pub batch: ReadyBatch,
    pub seq: u64,
    pub fed_from: Option<u64>,
    pub rows: Vec<RequestId>,
    pub fed_rows: Vec<RequestId>,
    pub outputs: Result<Retired, SpecStepError>,
}

/// How a launched step's output reaches the host.
enum Readback {
    /// Lands behind the step's event, or is read then.
    Behind(TokenReadback),
    /// Already read at launch: a replayed step's output that no pad took,
    /// since the next replay rewrites its buffer before this step retires.
    Read(Result<Vec<i64>, SpecStepError>),
}

/// How a launched step's confidence output — the draft scores beside its
/// drafts, or the per-row verified lengths after them — reaches the host.
enum ConfidenceReadback {
    /// An async copy into this page-locked pad, enqueued behind the step
    /// with its other outputs: the retire decodes it once the step's event
    /// has fired, and hands the pad back to the pool. Each step owns its
    /// pads until it retires, so retires that interleave out of order
    /// decode their own generation's values.
    Pad {
        pad: HostPadToken,
        dtype: Dtype,
        elems: usize,
    },
    /// The bytes a blocking read took at launch: a replayed step's output,
    /// which the next replay of its capture rewrites.
    Read(Result<(Vec<u8>, Dtype), SpecStepError>),
    /// The blocking copy at retire: an eager step's copied-out output, or
    /// a backend that granted no pad.
    Blocking,
}

/// How a launched step's output tokens reach the host.
enum TokenReadback {
    /// An async copy into this page-locked pad, enqueued right behind the
    /// kernel that wrote the tokens. The retire reads the first `elems`
    /// tokens once the step's event fires and hands the pad back to the
    /// pool.
    Pad {
        pad: HostPadToken,
        dtype: Dtype,
        elems: usize,
    },
    /// No page-locked copy (no pinned-host allocator, or a token dtype the
    /// parser rejects): the retire reads the token tensor with the blocking
    /// copy.
    Blocking,
}

/// The input map, staged row map, token offsets and accepted counts, and
/// borrowed replica bounds a feed launch reads.
struct FeedKeepalive {
    _map: TensorMapHandle,
    _staged: Vec<TensorHandle>,
    _bounds: Vec<i64>,
    _flat_scores: Option<TensorHandle>,
}

/// A launch's feed, submitted: what the step it feeds records of it.
struct Fed {
    submission: AsyncExecToken,
    keepalive: FeedKeepalive,
    /// The rows of this step the feed writes, in its order.
    rows: Vec<RequestId>,
}

/// The raw output tensors a finished forward reads back: the accepted
/// counts, the next tokens and drafts, the per-position
/// draft probabilities, and the confidence pair a score-on graph returns.
type ContextOutputTensors = (
    TensorHandle,
    TensorHandle,
    TensorHandle,
    Vec<TensorHandle>,
    Option<TensorHandle>,
    Option<TensorHandle>,
);

/// A forward on the stream: an eager launch, whose outputs come back in a map
/// of its own, or a captured graph's replay, whose outputs its capture holds.
enum Submitted<'a> {
    Eager(AsyncExecToken),
    Replayed(&'a mut TensorMapHandle),
}

impl ChainStep {
    /// The step the chain launched for `launched`, `None` for a step it did
    /// not: one that ran synchronously, or another path's.
    #[must_use]
    pub fn of(launched: &LaunchedBatch) -> Option<&Self> {
        launched.pinned_result.as_ref()?.downcast_ref()
    }

    /// [`Self::of`], mutably.
    pub fn of_mut(launched: &mut LaunchedBatch) -> Option<&mut Self> {
        launched.pinned_result.as_mut()?.downcast_mut()
    }

    /// Takes the step [`Self::of`] finds out of `launched`.
    pub fn take(launched: &mut LaunchedBatch) -> Option<Self> {
        let state = (launched.pinned_result).take_if(|state| state.is::<Self>())?;
        state.downcast().ok().map(|step| *step)
    }

    /// `batch`, launched as this step.
    #[must_use]
    pub fn into_launched(self, batch: ReadyBatch) -> LaunchedBatch {
        let mut launched = LaunchedBatch::new(batch);
        launched.pinned_result = Some(Box::new(self));
        launched
    }

    /// Whether its launch finished: every kernel is on the stream and its
    /// outputs read back behind them.
    #[must_use]
    pub fn finished(&self) -> bool {
        matches!(self.state, State::Sampled(_) | State::Fused(_))
    }

    /// This step's place in the chain's launches.
    #[must_use]
    pub fn seq(&self) -> u64 {
        self.seq
    }

    /// The launch whose device outputs fed this step's rows: the host's
    /// drafts for them are stale, and are the ones that launch proposed.
    #[must_use]
    pub fn fed_from(&self) -> Option<u64> {
        self.fed_from
    }

    /// Whether the step replayed a captured graph, whose outputs that
    /// graph's next replay writes over.
    #[must_use]
    pub fn replayed(&self) -> bool {
        matches!(&self.state, State::Fused(step) if step.replayed)
    }

    /// The requests of its rows, in row order.
    #[must_use]
    pub fn rows(&self) -> &[RequestId] {
        &self.rows
    }

    /// The rows the launch it was fed from fed.
    #[must_use]
    pub fn fed_rows(&self) -> &[RequestId] {
        &self.fed_rows
    }

    /// A fused step's device outputs, which feed the next step: its next
    /// tokens, drafts and draft scores.
    #[must_use]
    pub(crate) fn feed_outputs(
        &self,
    ) -> Option<(&TensorHandle, &TensorHandle, Option<&TensorHandle>)> {
        let State::Fused(step) = &self.state else {
            return None;
        };
        Some((
            &step.next_tokens.0,
            &step.next_drafts.0,
            step.draft_scores.as_ref().map(|(scores, _)| scores),
        ))
    }

    /// Its draft distributions on the device, one per name the graph gives
    /// them ([`ContextOutputs::next_draft_probs`]), empty after the first
    /// take. An eager step's are copies of their own, which outlive its
    /// forward's block; a replayed step's are its capture's.
    pub fn take_next_draft_probs(&mut self) -> Vec<TensorHandle> {
        match &mut self.state {
            State::Fused(step) => std::mem::take(&mut step.next_draft_probs),
            _ => Vec::new(),
        }
    }
}

impl StepChain {
    /// A chain whose readback lands in page-locked pads.
    #[must_use]
    pub fn new() -> Self {
        Self {
            pads: Vec::new(),
            label_pads: Vec::new(),
            launches: 0,
            fed_from_tokens: None,
            retired: Vec::new(),
        }
    }

    /// Releases what the steps retired so far left. A launch and a finish
    /// call it: the step in flight has its masks then, published or
    /// abandoned, so no release waits on a closed gate.
    pub fn release_retired(&mut self) {
        self.retired.clear();
    }

    /// Keeps `held` until [`Self::release_retired`].
    pub fn release_later(&mut self, held: impl Send + 'static) {
        self.retired.push(Box::new(held));
    }

    /// How many steps launched on the chain.
    #[must_use]
    pub fn launches(&self) -> u64 {
        self.launches
    }

    /// Counts a launch, and returns its place in the chain's launches.
    fn next_seq(&mut self) -> u64 {
        self.launches = self.launches.wrapping_add(1);
        self.launches
    }

    /// Pre-allocates the pads two fused steps in flight read back into: the
    /// accepted counts, next tokens and drafts of `max_rows` rows proposing
    /// `next_k` drafts, and, when `confidence`, the draft scores and verified
    /// lengths a per-row-scores graph returns. Without this a step at each new
    /// width allocates on the launch path (485 ms observed on the M3 C32
    /// trace, both GPUs idle).
    pub fn warmup_pads(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        max_rows: usize,
        next_k: usize,
        confidence: bool,
    ) {
        let pool = &mut self.pads;
        let tokens = max_rows.saturating_mul(8);
        let drafts = tokens.saturating_mul(next_k.max(1));
        let scores = max_rows.saturating_mul(next_k.max(1)).saturating_mul(4);
        let lengths = max_rows.saturating_mul(4);
        // The confidence pads wait for a feed that carries draft scores,
        // which no step of a score-free boot reads back.
        let confidence = confidence.then_some([scores, scores, lengths, lengths]);
        presize_token_pads(
            rt,
            pool,
            [tokens, tokens, tokens, drafts, drafts, drafts]
                .into_iter()
                .chain(confidence.into_iter().flatten()),
        );
    }

    /// Pre-allocates the pads two sampled steps in flight read their
    /// `max_tokens` tokens back into, sized for int64, the widest sampled
    /// token dtype. `None` from the backend (no pinned-host allocator) is not
    /// an error: launches then take the blocking read at retire.
    pub fn warmup_token_pads(&mut self, rt: &mut dyn RuntimeBridge, max_tokens: usize) {
        let pool = &mut self.pads;
        let bytes = max_tokens.saturating_mul(8);
        let missing = 2usize.saturating_sub(pool.len());
        if !presize_token_pads(rt, pool, std::iter::repeat_n(bytes, missing)) {
            // Warn once: the pool stays empty, so the fallback would
            // otherwise re-fire, and re-log, on every launch.
            if pool.is_empty() {
                warn!(
                    bytes,
                    "overlap: no pinned-host allocator for token pads; \
                     the token readback stays blocking at retire"
                );
            }
            return;
        }
        info!(
            pads = pool.len(),
            bytes, "overlap: token pads pre-sized at warmup"
        );
    }

    /// Stages `batch` into `step`'s forward and launches it behind `prev`,
    /// the step in flight, feeding the rows they share from `prev`'s outputs
    /// on the device. The caller has filled the step's images and run its
    /// page ops.
    ///
    /// The feed ([`Self::feed`]) writes each continuing row's token, and a
    /// fused graph's drafts, over the staged ones, and advances its staged
    /// cache lengths by the tokens `prev` committed that the host has not
    /// counted. A row `prev` did not run, or one `batch` still prefills,
    /// keeps what the host staged.
    ///
    /// With a capture, a step whose shape was captured replays its graph
    /// once the feed's submission is done ([`await_feed`]): a replay has no
    /// edge behind the feed's writes otherwise. A replay rewrites the
    /// outputs the step before it left, so a fused graph replays only when
    /// its readback lands in page-locked pads, enqueued behind it at launch.
    /// Any other step launches its forward eagerly over the same staged set,
    /// gated or not, behind the feed's submission
    /// ([`OverlapForward::launch`]): the runtime holds the forward's inputs
    /// until the feed has dispatched its in-place writes, with no host wait.
    /// An ungated eager sampled step then chains its sampler onto the
    /// forward's logits ([`Sampler::dispatch_chained`]) before it awaits the
    /// forward, so the sampler's refresh and submission do not wait for the
    /// forward's.
    ///
    /// # Errors
    /// `prev` has not finished its launch; a row continuing from `prev` with
    /// no feed, a forward the feed cannot write, or a data-parallel batch
    /// whose replica bounds are not the feed's; a sampler that cannot
    /// dispatch, or a fused graph without the outputs it names. The driver
    /// exits on any.
    #[allow(clippy::too_many_lines)]
    pub fn launch<F: OverlapForward>(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        batch: &ReadyBatch,
        prev: Option<&ChainStep>,
        step: Step<'_, F>,
    ) -> Result<ChainStep, OverlapError> {
        // The loop publishes the step in flight's masks before this launch,
        // so no gate is closed.
        self.release_retired();
        // The loop finishes each launch (`sample_after_masks`) before it
        // builds the next step, so a feed never runs before what it reads.
        if prev.is_some_and(|prev| !prev.finished()) {
            return Err(OverlapError(
                "the step in flight has not finished its launch; the loop finishes it \
                 (sample_after_masks) once its masks are published, before the next launch"
                    .into(),
            ));
        }
        let Step {
            forward,
            feed,
            mut capture,
            outputs,
            forward_batch,
        } = step;
        {
            phase!(Phase::ExecBuildInputs);
            forward.stage(rt, batch);
        }
        let rows: Vec<RequestId> = batch.sequences.iter().map(|seq| seq.id).collect();
        let fed = match prev {
            Some(prev) => Self::feed(rt, &*forward, feed, prev, batch, &rows, forward_batch)?
                .map(|fed| (prev.seq, fed)),
            None => None,
        };
        let gated = batch.grammar_mask_gate.is_some();
        let (fed_from, fed_rows, keepalive, mut submission) = match fed {
            Some((from, fed)) => (
                Some(from),
                fed.rows,
                Some(fed.keepalive),
                Some(fed.submission),
            ),
            None => (None, Vec::new(), None, None),
        };
        // Every forward, replayed or eager, gated or not, runs behind the
        // feed's submission: nothing else orders it behind the feed's
        // in-place writes to the inputs it reads (they are marked ready when
        // staged), so a forward submitted beside the feed can read the
        // placeholder tokens, drafts and lengths. A replay, or a capture
        // before it, waits for the submission on the host; an eager forward
        // is launched behind it, or after the wait when a capture took it.
        let verified = batch.spec_plan.verify_width();
        let with_accepted = matches!(batch.spec_plan, SpecStepPlan::Verify { .. });
        let mut sampler_out = None;
        let replayed = (capture.as_deref_mut()).and_then(|c| {
            phase!(Phase::ExecLaunch);
            let mut target = FeedFirst {
                forward: &mut *forward,
                fed: &mut submission,
            };
            c.replay(rt, &mut target, batch)
        });
        debug_assert!(
            replayed.is_none() || submission.is_none(),
            "a replay waits for the feed's submission through its target"
        );
        let eager = if replayed.is_some() {
            None
        } else {
            let submitted = {
                phase!(Phase::ExecLaunch);
                forward.launch(rt, submission)
            };
            if gated {
                let pending = State::Pending { forward: submitted };
                let fed = (fed_from, fed_rows, keepalive);
                return Ok(self.step(batch, rows, fed, None, pending));
            }
            Some(submitted)
        };
        let state = match outputs {
            Outputs::Sampled(sampler) => {
                // An ungated eager step enqueues its sampler onto the forward's
                // logits before it waits on the forward, as one submission
                // chain; a scoring step copies the logits out first, from the
                // awaited map.
                let chained = (eager.as_ref())
                    .filter(|_| !batch.has_label_scoring())
                    .and_then(|forward| sampler.dispatch_chained(rt, forward, batch));
                if let Some(sampled) = chained {
                    let Some(forward) = eager else {
                        unreachable!("a sampler chains only onto an eager forward")
                    };
                    {
                        phase!(Phase::ExecGpuWait);
                        drop(rt.await_async_results(forward));
                    }
                    let (read, kept) = self.sampled(rt, sampled, None, batch)?;
                    return Ok(self.step(
                        batch,
                        rows,
                        (fed_from, fed_rows, keepalive),
                        Some(kept),
                        State::Sampled(read),
                    ));
                }
                let logits = match (eager, replayed) {
                    (Some(submitted), _) => {
                        phase!(Phase::ExecGpuWait);
                        StepLogits::Eager(rt.await_async_results(submitted))
                    }
                    (None, Some(key)) => StepLogits::Replay(key),
                    (None, None) => unreachable!("a step not launched eagerly replayed"),
                };
                if gated {
                    State::Unsampled(logits)
                } else {
                    // `as_deref_mut` would keep the step's trait-object
                    // lifetime, which the sampler's shorter borrow cannot take.
                    #[allow(clippy::option_as_ref_deref)]
                    let capture = (capture.as_mut()).map(|c| -> &mut dyn DecodeReplay { &mut **c });
                    let (read, kept) = self.sample(rt, logits, sampler, capture, batch)?;
                    sampler_out = Some(kept);
                    State::Sampled(read)
                }
            }
            Outputs::Fused(names) => {
                let submitted = match (eager, replayed) {
                    (Some(submitted), _) => Submitted::Eager(submitted),
                    (None, key) => Submitted::Replayed(
                        (capture.zip(key))
                            .and_then(|(c, key)| c.output_map_mut(key))
                            .ok_or_else(|| {
                                OverlapError("a replayed graph holds no output map".into())
                            })?,
                    ),
                };
                let fused = self
                    .finish_fused(rt, submitted, names, with_accepted, verified, |_, _| {})
                    .map_err(|e| OverlapError(format!("spec launch failed: {e:?}")))?;
                State::Fused(fused)
            }
        };
        Ok(self.step(
            batch,
            rows,
            (fed_from, fed_rows, keepalive),
            sampler_out,
            state,
        ))
    }

    /// The step `batch` launched as, counted among the chain's launches.
    fn step(
        &mut self,
        batch: &ReadyBatch,
        rows: Vec<RequestId>,
        (fed_from, fed_rows, feed): (Option<u64>, Vec<RequestId>, Option<FeedKeepalive>),
        sampler_out: Option<Box<dyn Send>>,
        state: State,
    ) -> ChainStep {
        ChainStep {
            rows,
            padding: batch.sequences.iter().map(|seq| seq.is_padding).collect(),
            verified: batch.spec_plan.verify_width(),
            seq: self.next_seq(),
            fed_from,
            fed_rows,
            feed,
            sampler_out,
            state,
        }
    }

    /// Finishes the launch of `launched`'s step when it waits for its gated
    /// masks, which are now final, published or abandoned: waits until every
    /// kernel of its forward is on the stream, then a sampled step samples,
    /// with the masks once published, unmasked once abandoned (commit then
    /// drops the grammar rows' tokens), and either reads its outputs back
    /// behind them. A no-op for any other step.
    ///
    /// # Errors
    /// A sampler that cannot dispatch from the forward's outputs, or a fused
    /// graph without the outputs it names.
    pub fn finish(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        launched: &mut LaunchedBatch,
        outputs: Outputs<'_>,
        capture: Option<&mut dyn DecodeReplay>,
    ) -> Result<(), OverlapError> {
        // The masks are final, so the step's gate is open.
        self.release_retired();
        let LaunchedBatch {
            batch,
            pinned_result,
            ..
        } = launched;
        let Some(step) =
            (pinned_result.as_mut()).and_then(|state| state.downcast_mut::<ChainStep>())
        else {
            return Ok(());
        };
        if !matches!(step.state, State::Pending { .. } | State::Unsampled(_)) {
            return Ok(());
        }
        let logits = match std::mem::replace(&mut step.state, State::Finishing) {
            State::Pending { forward } => {
                if let Outputs::Fused(names) = outputs {
                    let with_accepted = matches!(batch.spec_plan, SpecStepPlan::Verify { .. });
                    let fused = self
                        .finish_fused(
                            rt,
                            Submitted::Eager(forward),
                            names,
                            with_accepted,
                            step.verified,
                            |_, _| {},
                        )
                        .map_err(|e| OverlapError(format!("spec launch failed: {e:?}")))?;
                    step.state = State::Fused(fused);
                    return Ok(());
                }
                phase!(Phase::ExecGpuWait);
                StepLogits::Eager(rt.await_async_results(forward))
            }
            State::Unsampled(logits) => logits,
            _ => unreachable!("checked unfinished above"),
        };
        let Outputs::Sampled(sampler) = outputs else {
            return Err(OverlapError(
                "a sampled step finishes on a chain without its sampler".into(),
            ));
        };
        let masks = (batch.grammar_mask_gate.as_ref())
            .and_then(|gate| gate.take(std::time::Duration::ZERO));
        if let Some(masks) = masks {
            // The masks are the scheduled rows'; a step padded to its
            // captured shape carries pad rows, which take none.
            let rows = (batch.sequences.iter_mut()).filter(|seq| !seq.is_padding);
            for (seq, row) in rows.zip(masks) {
                seq.token_mask = row.into_iter().next().flatten();
            }
        }
        let (read, sampler_out) = self.sample(rt, logits, sampler, capture, batch)?;
        step.state = State::Sampled(read);
        step.sampler_out = Some(sampler_out);
        Ok(())
    }

    /// Retires `launched`, which this chain launched: a step still waiting
    /// for its gated masks abandons them and finishes without them first,
    /// then the retire waits on its event and reads its outputs
    /// ([`Self::retire_step`]).
    ///
    /// # Errors
    /// [`Self::finish`]'s, or a step this chain did not launch.
    pub fn retire(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        mut launched: LaunchedBatch,
        outputs: Outputs<'_>,
        capture: Option<&mut dyn DecodeReplay>,
        next_k: usize,
    ) -> Result<RetiredStep, OverlapError> {
        if ChainStep::of(&launched).is_some_and(|step| !step.finished()) {
            if let Some(gate) = &launched.batch.grammar_mask_gate {
                gate.abandon();
            }
            self.finish(rt, &mut launched, outputs, capture)?;
        }
        let mut step = ChainStep::take(&mut launched).ok_or_else(|| {
            OverlapError("retiring a step the overlap chain did not launch".into())
        })?;
        // The step before it fed this step's rows on the stream, which this
        // retire has passed; this step's tokens feed the step in flight.
        let passed = std::mem::replace(&mut self.fed_from_tokens, step.sampler_out.take());
        self.release_later(passed);
        let (seq, fed_from) = (step.seq, step.fed_from);
        let rows = step.rows.clone();
        let fed_rows = step.fed_rows.clone();
        let launched_rows = launched.batch.batch_size();
        let outputs = self.retire_step(rt, step, &launched.batch, launched_rows, next_k);
        let batch = std::mem::take(&mut launched.batch);
        self.release_later(launched);
        Ok(RetiredStep {
            batch,
            seq,
            fed_from,
            rows,
            fed_rows,
            outputs,
        })
    }

    /// Waits for `step`, which `batch` launched as, and reads its outputs: a
    /// sampled step's token per row, scoring its scoring rows first, or a
    /// fused graph's `rows` next tokens and `next_k` drafts per row, the
    /// accepted counts when it verified drafts (zeros for a context step),
    /// and the confidence outputs a score-on graph returned — each the
    /// values this step's own generation produced, however its retire
    /// interleaves with the others.
    ///
    /// # Errors
    /// A step whose launch never finished, or outputs that do not parse as
    /// the synchronous step's.
    pub fn retire_step(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        step: ChainStep,
        batch: &ReadyBatch,
        rows: usize,
        next_k: usize,
    ) -> Result<Retired, SpecStepError> {
        let ChainStep {
            verified,
            feed,
            state,
            ..
        } = step;
        let retired = match state {
            State::Sampled(SampledStep {
                tokens,
                readback,
                labels,
                event,
                batch_size,
            }) => {
                // Waiting on the event is the device wait, not the retire:
                // `exec.gpu_wait` is the blocking leaf for exactly this.
                {
                    phase!(Phase::ExecGpuWait);
                    phase!(Phase::ExecTokenReadbackWait);
                    rt.event_synchronize(&event);
                }
                phase!(Phase::ExecRetire);
                if let Some(labels) = labels {
                    labels.score(batch);
                    self.label_pads.push(labels.pad);
                }
                let read = self.read_staged_tokens(rt, &tokens, readback, batch_size);
                self.release_later((tokens, event));
                Retired::Tokens(read)
            }
            State::Fused(fused) => {
                Retired::Spec(self.retire_fused(rt, fused, rows, next_k, verified)?)
            }
            State::Pending { .. } | State::Unsampled(_) | State::Finishing => {
                return Err(SpecStepError::BackendUnavailable);
            }
        };
        // The forward and the feed have consumed what it staged.
        self.release_later(feed);
        Ok(retired)
    }

    /// [`Self::retire_step`] for a fused step, whose retire reads no batch:
    /// its committed tokens and drafts.
    ///
    /// # Errors
    /// [`Self::retire_step`]'s, or a sampled step.
    pub fn retire_spec(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        step: ChainStep,
        rows: usize,
        next_k: usize,
    ) -> Result<SpecStepOutputs, SpecStepError> {
        match self.retire_step(rt, step, &ReadyBatch::default(), rows, next_k)? {
            Retired::Spec(outputs) => Ok(outputs),
            Retired::Tokens(_) => Err(SpecStepError::BackendUnavailable),
        }
    }

    /// Parses a sampled step's tokens once its event has fired, handing its
    /// pad back to the pool.
    fn read_staged_tokens(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        tokens: &TensorHandle,
        readback: TokenReadback,
        batch_size: usize,
    ) -> SmallVec<[SampledToken; 32]> {
        match readback {
            TokenReadback::Pad { pad, dtype, elems } => {
                let len = elems * token_dtype_width(dtype).unwrap_or(0);
                let flat =
                    parse_sampled_tokens(&pad.bytes()[..len], dtype, batch_size, "overlap retire");
                self.pads.push(pad);
                flat
            }
            TokenReadback::Blocking => {
                decode_token_tensor(rt, tokens, batch_size, "overlap retire")
            }
        }
    }

    /// Dispatches `sampler` over `logits`, which a scoring step first copies
    /// to the host behind the forward, then awaits the sampler's submission
    /// and reads its tokens back behind it ([`read_back_behind`]). Returns
    /// the step and the sampler's output map, which the next step's feed
    /// reads.
    ///
    /// The await is a submission barrier, not a device sync: MLRT resolves a
    /// device output once its kernel is on the stream. It makes the token
    /// buffer available to copy from, and to feed the next step, at launch,
    /// and orders every later input write behind the step's kernels.
    ///
    /// # Errors
    /// The sampler cannot dispatch from the forward's outputs, or leaves no
    /// tokens.
    fn sample(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        logits: StepLogits,
        sampler: &mut dyn Sampler,
        capture: Option<&mut dyn DecodeReplay>,
        batch: &ReadyBatch,
    ) -> Result<(SampledStep, Box<dyn Send>), OverlapError> {
        let (token, labels) = logits
            .sample(rt, sampler, capture, &mut self.label_pads, batch)
            .ok_or_else(|| {
                OverlapError(
                    "overlap: the sampler could not dispatch from the forward's output map \
                     (logits not found)"
                        .to_owned(),
                )
            })?;
        self.sampled(rt, token, labels, batch)
    }

    /// The tail of [`Self::sample`] once the sampler is dispatched, as
    /// `token`, however it was wired: awaits its submission and reads its
    /// tokens back behind it.
    ///
    /// # Errors
    /// A sampler output without tokens.
    fn sampled(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        token: AsyncExecToken,
        labels: Option<LabelReadback>,
        batch: &ReadyBatch,
    ) -> Result<(SampledStep, Box<dyn Send>), OverlapError> {
        let mut sampler_out = {
            phase!(Phase::ExecSamplerSubmit);
            rt.await_async_results(token)
        };
        let tokens = rt.get_tensor_from_map(&mut sampler_out, "output0");
        if tokens.is_null() {
            return Err(OverlapError(
                "overlap: the sampler output map has no output0 token tensor".to_owned(),
            ));
        }
        let ([readback], event) = read_back_behind(rt, &mut self.pads, [&tokens]);
        Ok((
            SampledStep {
                tokens,
                readback,
                labels,
                event,
                batch_size: batch.batch_size(),
            },
            Box::new(sampler_out),
        ))
    }

    /// The row map the feed stages: each of `prev`'s rows paired with its
    /// row in `rows`, with a row `batch` still prefills (a prompt chunked
    /// across the two steps) mapped to the skip sentinel — the host stages
    /// its chunk and length, which `prev`'s sample must not overwrite — and
    /// a pad row of either step too.
    fn prev_to_curr_map(
        prev: &ChainStep,
        batch: &ReadyBatch,
        rows: &[RequestId],
        skip: i64,
    ) -> Vec<i64> {
        let mut prev_to_curr = derive_prev_to_curr_map(&prev.rows, rows);
        for (at, row) in prev_to_curr.iter_mut().enumerate() {
            if prev.padding.get(at).copied().unwrap_or(false)
                || usize::try_from(*row)
                    .ok()
                    .and_then(|row| batch.sequences.get(row))
                    .is_some_and(|seq| seq.is_prefilling || seq.is_padding)
            {
                *row = skip;
            }
        }
        prev_to_curr
    }

    /// Runs `feed` over `forward`'s staged inputs when a row of `batch`
    /// continues a row of `prev`, and returns its submission, which the
    /// forward that reads what it wrote runs behind;
    /// `None` when no row continues, and the staged host values stand.
    ///
    /// [`FeedLayout::Packed`] takes the destinations in the helper's declared
    /// order, then `prev`'s accepted counts and next tokens, then a fused
    /// graph's drafts and draft scores, then the row map pairing `prev`'s
    /// rows with `rows`, then the token offset each of `prev`'s rows lands
    /// at, then `batch`'s replica row bounds on the host. The accepted counts,
    /// what each row's cache lengths advance by less one, are `prev`'s
    /// graph's, which reports none for a row that verified nothing, a prompt
    /// row too: the scheduler stages a row whose prompt `prev` finishes one
    /// short of the prompt's end.
    ///
    /// [`FeedLayout::Tokens`], a sampled decoder's, takes the staged token
    /// input, `prev`'s sampled tokens and the token offsets: the host counts
    /// a sampled step's tokens in flight.
    ///
    /// # Errors
    /// A continuing row with no feed or no destinations to write, a feed
    /// whose layout `prev`'s outputs do not fit, or a data-parallel batch
    /// whose replica bounds are not the feed's.
    #[allow(clippy::too_many_lines)]
    fn feed<F: OverlapForward>(
        rt: &mut dyn RuntimeBridge,
        forward: &F,
        feed: Option<&FeedModel>,
        prev: &ChainStep,
        batch: &ReadyBatch,
        rows: &[RequestId],
        forward_batch: Option<&ReadyBatch>,
    ) -> Result<Option<Fed>, OverlapError> {
        let refuse = |why: &str| Err(OverlapError(format!("overlap feed: {why}")));
        let skip = i64::try_from(rows.len()).expect("rows fit i64");
        let mut prev_to_curr = Self::prev_to_curr_map(prev, batch, rows, skip);
        if prev_to_curr.iter().all(|&row| row >= skip) {
            return Ok(None);
        }
        let Some(feed) = feed else {
            return refuse("a row continues from the step in flight, and no feed writes it");
        };
        let Some(dests) = forward.feed_destinations() else {
            return refuse("the forward stages no inputs the feed writes");
        };
        let tokens = match &prev.state {
            State::Sampled(step) => &step.tokens,
            State::Fused(step) => &step.next_tokens.0,
            _ => return refuse("the step in flight has not finished its launch"),
        };
        if matches!(prev.state, State::Sampled(_)) {
            // The helper gives every previous-step input one `prev_batch`
            // dim, and the input check rejects a mismatch. Token rows past
            // the batch have no destination, so they get the skip sentinel.
            let n_tokens = rt.tensor_num_elements(tokens);
            if n_tokens < prev_to_curr.len() {
                return refuse(&format!(
                    "the previous step sampled {n_tokens} tokens for {} rows",
                    prev_to_curr.len()
                ));
            }
            prev_to_curr.resize(n_tokens, skip);
        }
        let fed_rows = (rows.iter().enumerate())
            .filter(|&(row, _)| prev_to_curr.contains(&i64::try_from(row).expect("rows fit i64")))
            .map(|(_, id)| *id)
            .collect();
        // A row's index is the same in a replay of the batch; its token
        // offset moves past every replayed boundary ahead of it.
        let offsets = forward_batch.unwrap_or(batch).token_offsets(&prev_to_curr);
        let FeedLayout::Packed {
            replicas,
            draft_scores: with_scores,
        } = feed.layout()
        else {
            let mut map = rt.create_input_map(3);
            rt.wire_slot(&mut map, 0, dests[0]);
            rt.wire_slot(&mut map, 1, tokens);
            let staged = stage_fresh(rt, "_ovl_feed", &[Input::new((), &[0], &offsets[..])]);
            rt.wire_slot(&mut map, 2, &staged[0]);
            let submission = rt.execute_model_async_with(feed.model(), &mut map);
            return Ok(Some(Fed {
                submission,
                keepalive: FeedKeepalive {
                    _map: map,
                    _staged: staged,
                    _bounds: Vec::new(),
                    _flat_scores: None,
                },
                rows: fed_rows,
            }));
        };
        let State::Fused(fused) = &prev.state else {
            return refuse("a sampled step feeds the next through the token feed");
        };
        // Checked before anything is staged: bounds that are not the feed's
        // would bump a replica's lengths with another replica's rows.
        let Some(mut bounds) = replica_bounds(&batch.data_parallel_splits, replicas, rows.len())
        else {
            return refuse(&format!(
                "a step without bounds for the feed's {replicas} replicas (splits {:?})",
                batch.data_parallel_splits
            ));
        };
        let prev_scores = match (with_scores, &fused.draft_scores) {
            (true, Some((scores, _))) => Some(scores),
            (false, _) => None,
            (true, None) => return refuse("the step in flight scored no drafts to feed"),
        };
        // The row map and the token offsets share one arena: one allocation
        // and one copy per step.
        let staged = stage_fresh(
            rt,
            "_spec_ovl_feed",
            &[
                Input::new(0_usize, &[0], &prev_to_curr[..]),
                Input::new(1, &[0], &offsets[..]),
            ],
        );
        let n = dests.len();
        let prev_inputs = 3 + usize::from(with_scores);
        let mut map = rt.create_input_map(n + prev_inputs + 3);
        let flat_scores = wire_feed_destinations(rt, &mut map, &dests, with_scores, batch);
        rt.wire_slot(&mut map, n, &fused.num_accepted.0);
        rt.wire_slot(&mut map, n + 1, tokens);
        let mut slot = n + 2;
        for source in [Some(&fused.next_drafts.0), prev_scores]
            .into_iter()
            .flatten()
        {
            rt.wire_slot(&mut map, slot, source);
            slot += 1;
        }
        rt.wire_slot(&mut map, slot, &staged[0]);
        rt.wire_slot(&mut map, slot + 1, &staged[1]);
        let edges = i64::try_from(bounds.len()).expect("replica count fits i64");
        // SAFETY: the helper reads the host bounds when its dispatch runs,
        // after this returns; the keepalive owns the buffer, whose heap
        // address the move into it keeps, until the step retires.
        unsafe {
            rt.wire_scalar_slot(
                &mut map,
                slot + 2,
                bounds.as_mut_ptr().cast(),
                &[edges],
                Dtype::Int64,
            );
        }
        let submission = rt.execute_model_async_with(feed.model(), &mut map);
        Ok(Some(Fed {
            submission,
            keepalive: FeedKeepalive {
                _map: map,
                _staged: staged,
                _bounds: bounds,
                _flat_scores: flat_scores,
            },
            rows: fed_rows,
        }))
    }

    /// Finishes the launch of a submitted forward: waits until every kernel
    /// of it is on the stream, lets `after_submit` enqueue work on its
    /// outputs, then reads the outputs `names` names back behind them and
    /// records the event the retire waits on. For a registry adapter's
    /// context step, whose rows the chain does not know: its outputs feed no
    /// launch here.
    ///
    /// # Errors
    /// A graph without the outputs `names` names. The forward is waited out
    /// first, since the caller still holds what it reads.
    pub fn launch_submitted(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        forward: AsyncExecToken,
        names: &ContextOutputs,
        after_submit: impl FnOnce(&mut dyn RuntimeBridge, &mut TensorMapHandle),
    ) -> Result<ChainStep, SpecStepError> {
        self.release_retired();
        let fused =
            self.finish_fused(rt, Submitted::Eager(forward), names, false, 0, after_submit)?;
        Ok(ChainStep {
            rows: Vec::new(),
            padding: Vec::new(),
            verified: 0,
            seq: self.next_seq(),
            fed_from: None,
            fed_rows: Vec::new(),
            feed: None,
            sampler_out: None,
            state: State::Fused(fused),
        })
    }

    /// The outputs a finished forward reads from `map`, with every
    /// null-or-wrong-dtype output refused: the launch path has no ABI
    /// validation, so the dtype check is the confidence outputs' only
    /// guard. The confidence outputs a score-on graph returns are the
    /// scores beside the drafts, and the lengths a step that verified
    /// reads — a context step verifies nothing, so it reads no lengths
    /// whatever the graph wrote.
    fn context_output_tensors(
        rt: &mut dyn RuntimeBridge,
        map: &mut TensorMapHandle,
        names: &ContextOutputs,
        verified: usize,
    ) -> Result<ContextOutputTensors, SpecStepError> {
        let accepted = rt.get_tensor_from_map(map, &names.num_accepted);
        let next_tokens = rt.get_tensor_from_map(map, &names.next_tokens);
        let next_drafts = rt.get_tensor_from_map(map, &names.next_draft_tokens);
        let next_draft_probs: Vec<TensorHandle> = (names.next_draft_probs.iter())
            .map(|name| rt.get_tensor_from_map(map, name))
            .collect();
        let draft_scores = names
            .draft_scores
            .as_ref()
            .map(|name| rt.get_tensor_from_map(map, name));
        let verify_lengths = names
            .verify_lengths
            .as_ref()
            .filter(|_| verified > 0)
            .map(|name| rt.get_tensor_from_map(map, name));
        if next_tokens.is_null()
            || next_drafts.is_null()
            || accepted.is_null()
            || next_draft_probs.iter().any(TensorHandle::is_null)
            || draft_scores.as_ref().is_some_and(TensorHandle::is_null)
            || verify_lengths.as_ref().is_some_and(TensorHandle::is_null)
            || draft_scores
                .as_ref()
                .is_some_and(|scores| rt.tensor_dtype(scores) != Dtype::Float32)
            || verify_lengths
                .as_ref()
                .is_some_and(|lengths| rt.tensor_dtype(lengths) != Dtype::Int32)
        {
            rt.synchronize_devices();
            return Err(SpecStepError::BackendUnavailable);
        }
        Ok((
            accepted,
            next_tokens,
            next_drafts,
            next_draft_probs,
            draft_scores,
            verify_lengths,
        ))
    }

    /// Pads a confidence output for its retire-time read behind the event
    /// the shared tail records: each step owns its pad until it retires,
    /// so retires that interleave out of order decode their own
    /// generation's values.
    fn staged_confidence(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        tensor: Option<TensorHandle>,
    ) -> Option<(TensorHandle, ConfidenceReadback)> {
        tensor.map(|tensor| {
            let readback = self.stage_confidence(rt, &tensor);
            (tensor, readback)
        })
    }

    /// Whether a replayed step must read its blocking readbacks at launch:
    /// the next replay of its capture rewrites the output. An eager step's
    /// outputs were copied out at launch, so its blocking reads can wait
    /// for the retire.
    fn reads_blocking_now(
        replayed: bool,
        num_accepted: Option<&TokenReadback>,
        next_tokens: &(TensorHandle, TokenReadback),
        next_drafts: &(TensorHandle, TokenReadback),
        draft_scores: Option<&(TensorHandle, ConfidenceReadback)>,
        verify_lengths: Option<&(TensorHandle, ConfidenceReadback)>,
    ) -> bool {
        replayed
            && ([Some(&next_tokens.1), Some(&next_drafts.1), num_accepted]
                .into_iter()
                .flatten()
                .any(|readback| matches!(readback, TokenReadback::Blocking))
                || [draft_scores, verify_lengths]
                    .into_iter()
                    .flatten()
                    .any(|(_, readback)| matches!(readback, ConfidenceReadback::Blocking)))
    }

    /// A token output's readback, settled: a blocking readback a replayed
    /// step reads at launch, everything else lands behind the step's
    /// event.
    fn settled_readback(
        rt: &mut dyn RuntimeBridge,
        (tensor, readback): (TensorHandle, TokenReadback),
        read_now: bool,
    ) -> (TensorHandle, Readback) {
        match readback {
            TokenReadback::Blocking if read_now => {
                let read = copy_i64_like(rt, &tensor);
                (tensor, Readback::Read(read))
            }
            readback => (tensor, Readback::Behind(readback)),
        }
    }

    /// Finishes a fused graph's launch: waits until every kernel of its
    /// forward is on the stream (a replay is, once it returns), lets
    /// `after_submit` enqueue work on its outputs, then reads the outputs
    /// `names` names back behind them and records the event the retire
    /// waits on.
    fn finish_fused(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        submitted: Submitted<'_>,
        names: &ContextOutputs,
        with_accepted: bool,
        verified: usize,
        after_submit: impl FnOnce(&mut dyn RuntimeBridge, &mut TensorMapHandle),
    ) -> Result<FusedStep, SpecStepError> {
        let mut owned;
        let map: &mut TensorMapHandle = match submitted {
            Submitted::Eager(forward) => {
                phase!(Phase::SpecExecute);
                owned = Some(rt.await_async_results(forward));
                owned.as_mut().expect("set above")
            }
            Submitted::Replayed(map) => {
                owned = None;
                map
            }
        };
        after_submit(rt, map);
        let (
            mut accepted,
            mut next_tokens,
            mut next_drafts,
            mut next_draft_probs,
            mut draft_scores,
            mut verify_lengths,
        ) = Self::context_output_tensors(rt, map, names, verified)?;
        let replayed = owned.is_none();
        // An eager step holds none of its forward's outputs past its launch.
        // Each is a view into the one block the forward's transients came
        // from, so a held output keeps that whole block, which the memory
        // ledger counts once, for the forward that is running: the next eager
        // step, launched behind this one, would need a second. The outputs a
        // later step or the retire reads are copied out and the map goes, as
        // a sampled step drops its forward's map at launch.
        if !replayed {
            let mut held: Vec<&mut TensorHandle> =
                [&mut accepted, &mut next_tokens, &mut next_drafts]
                    .into_iter()
                    .chain(next_draft_probs.iter_mut())
                    .chain(draft_scores.iter_mut())
                    .chain(verify_lengths.iter_mut())
                    .collect();
            if own_copies(rt, &mut held) {
                owned = None;
            }
        }
        // The confidence pads enqueue ahead of the shared tail's event, so
        // the retire's wait covers them.
        let draft_scores = self.staged_confidence(rt, draft_scores);
        let verify_lengths = self.staged_confidence(rt, verify_lengths);
        // Only a verify step's commit reads its accepted counts.
        let (accepted_readback, next_tokens, next_drafts, event) = if with_accepted {
            let ([a, t, d], event) =
                read_back_behind(rt, &mut self.pads, [&accepted, &next_tokens, &next_drafts]);
            (Some(a), (next_tokens, t), (next_drafts, d), event)
        } else {
            let ([t, d], event) =
                read_back_behind(rt, &mut self.pads, [&next_tokens, &next_drafts]);
            (None, (next_tokens, t), (next_drafts, d), event)
        };
        let read_now = Self::reads_blocking_now(
            replayed,
            accepted_readback.as_ref(),
            &next_tokens,
            &next_drafts,
            draft_scores.as_ref(),
            verify_lengths.as_ref(),
        );
        if read_now {
            phase!(Phase::ExecGpuWait);
            rt.event_synchronize(&event);
        }
        let num_accepted = match accepted_readback {
            Some(readback) => {
                let (accepted, readback) =
                    Self::settled_readback(rt, (accepted, readback), read_now);
                (accepted, Some(readback))
            }
            None => (accepted, None),
        };
        let next_tokens = Self::settled_readback(rt, next_tokens, read_now);
        let next_drafts = Self::settled_readback(rt, next_drafts, read_now);
        // A replayed step's confidence readback reads at launch, since the
        // next replay rewrites the output; an eager step's waits for its retire.
        let draft_scores = draft_scores.map(|(tensor, readback)| {
            let readback = read_confidence_now(rt, &tensor, readback, read_now);
            (tensor, readback)
        });
        let verify_lengths = verify_lengths.map(|(tensor, readback)| {
            let readback = read_confidence_now(rt, &tensor, readback, read_now);
            (tensor, readback)
        });
        Ok(FusedStep {
            event,
            outputs: owned,
            replayed,
            num_accepted,
            next_tokens,
            next_drafts,
            draft_scores,
            verify_lengths,
            next_draft_probs,
        })
    }

    /// Waits for a fused step and parses its outputs.
    fn retire_fused(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        step: FusedStep,
        rows: usize,
        next_k: usize,
        verified: usize,
    ) -> Result<SpecStepOutputs, SpecStepError> {
        let FusedStep {
            event,
            outputs,
            num_accepted,
            next_tokens,
            next_drafts,
            draft_scores,
            verify_lengths,
            replayed: step_replayed,
            next_draft_probs,
        } = step;
        self.release_later(next_draft_probs);
        {
            phase!(Phase::ExecGpuWait);
            rt.event_synchronize(&event);
        }
        self.release_later(event);
        let (accepted, accepted_readback) = num_accepted;
        let num_accepted = if let Some(readback) = accepted_readback {
            Some(self.read(rt, (accepted, readback)))
        } else {
            self.release_later(accepted);
            None
        };
        let next_tokens = self.read(rt, next_tokens);
        let next_drafts = self.read(rt, next_drafts);
        // Both confidence readbacks run before either decode's error
        // propagates, so a failed decode of one cannot orphan the other's pad.
        let verify_lengths = verify_lengths.map(|lengths| {
            self.read_confidence(rt, lengths, |bytes, dtype| {
                decode_lengths(bytes, dtype, rows)
            })
        });
        let next_draft_scores = draft_scores.map(|scores| {
            self.read_confidence(rt, scores, |bytes, dtype| {
                decode_scores(bytes, dtype, rows, next_k)
            })
        });
        let verify_lengths = verify_lengths.transpose()?;
        let next_draft_scores = next_draft_scores.transpose()?.map(Box::new);
        self.release_later(outputs);
        let num_accepted = match num_accepted {
            Some(read) => read?
                .into_iter()
                .take(rows)
                .map(|n| u32::try_from(n).unwrap_or(u32::MAX))
                .collect(),
            None => smallvec![0; rows],
        };
        let parsed = SpecStepOutputs {
            num_accepted,
            next_tokens: next_tokens?.into_iter().take(rows).collect(),
            next_draft_tokens: next_drafts?
                .chunks(next_k.max(1))
                .take(rows)
                .map(|row| row.iter().take(next_k).copied().collect())
                .collect(),
            next_draft_scores,
            verify_lengths,
            replayed_captured: step_replayed,
        };
        parsed.validate(rows, verified, next_k)?;
        Ok(parsed)
    }

    /// An output once its event has fired, handing its pad back to the pool.
    fn read(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        (tensor, readback): (TensorHandle, Readback),
    ) -> Result<Vec<i64>, SpecStepError> {
        let read = match readback {
            Readback::Behind(TokenReadback::Pad { pad, dtype, elems }) => {
                let read = decode_i64_like(pad.bytes(), dtype, elems);
                self.pads.push(pad);
                read
            }
            Readback::Behind(TokenReadback::Blocking) => copy_i64_like(rt, &tensor),
            Readback::Read(read) => read,
        };
        self.release_later(tensor);
        read
    }

    /// One confidence output's readback: an async copy into a page-locked
    /// pad this step owns until it retires — enqueued ahead of the event
    /// the shared tail records, so the retire's wait covers it — or the
    /// blocking copy. The dtype was checked against the map.
    fn stage_confidence(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        tensor: &TensorHandle,
    ) -> ConfidenceReadback {
        let pool = &mut self.pads;
        let dtype = rt.tensor_dtype(tensor);
        let elems = rt.tensor_num_elements(tensor);
        let bytes = elems * dtype.size_bytes();
        let Some(pad) = take_token_pad(rt, pool, bytes) else {
            return ConfidenceReadback::Blocking;
        };
        if !rt.copy_tensor_to_host_pad_async(tensor, &pad) {
            pool.push(pad);
            debug!("the padded confidence readback failed; falling back to the blocking copy");
            return ConfidenceReadback::Blocking;
        }
        ConfidenceReadback::Pad { pad, dtype, elems }
    }

    /// One confidence output's values at retire: the pad decodes here and
    /// returns to the pool, the launch's early read returns its bytes,
    /// and the blocking fallback copies now. `decode` checks the bytes'
    /// dtype and chunks them into rows.
    fn read_confidence<R>(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        (tensor, readback): (TensorHandle, ConfidenceReadback),
        decode: impl FnOnce(&[u8], Dtype) -> Result<R, SpecStepError>,
    ) -> Result<R, SpecStepError> {
        let read = match readback {
            ConfidenceReadback::Pad { pad, dtype, elems } => {
                let read = decode(&pad.bytes()[..elems * dtype.size_bytes()], dtype);
                self.pads.push(pad);
                read
            }
            ConfidenceReadback::Read(read) => read.and_then(|(bytes, dtype)| decode(&bytes, dtype)),
            ConfidenceReadback::Blocking => {
                copy_confidence_bytes(rt, &tensor).and_then(|(bytes, dtype)| decode(&bytes, dtype))
            }
        };
        self.release_later(tensor);
        read
    }
}

/// Runs `batch`, which the chain did not take, with the synchronous `run`,
/// and hands the driver the finished step to retire.
///
/// # Errors
/// `batch` re-dispatches a row of `prev`, the step in flight. The forward
/// builds every row from host state, which for such a row is a step behind:
/// its token and cache length exist only on device. The scheduler keeps such
/// rows out of a batch it expects to run here, and out of the batch after one
/// that ran here (`mark_synchronous`), so this is a broken invariant, and the
/// driver exits on it. A prompt row continuing `prev`'s chunk of its prompt is
/// not such a row: the scheduler built it from where that chunk ends, and it
/// reads only the KV that chunk writes ahead of it.
pub fn run_synchronously(
    batch: ReadyBatch,
    prev: Option<&LaunchedBatch>,
    run: impl FnOnce(ReadyBatch) -> ExecutionResult,
) -> Result<LaunchedBatch, OverlapError> {
    if let Some(prev) = prev
        && batch.shares_a_fed_row_with(&prev.batch)
    {
        return Err(OverlapError(format!(
            "a batch re-dispatching an in-flight row cannot run synchronously \
             (rows {}, tokens {}, mixed {}): no overlap chain took it, though the \
             scheduler re-dispatches a row only into a step it expects a chain to take",
            batch.batch_size(),
            batch.tokens.len(),
            batch.is_mixed(),
        )));
    }
    // The handle carries the batch for the driver's bookkeeping, and `run`
    // consumes the original.
    let launched = batch.clone();
    let result = run(batch);
    Ok(LaunchedBatch::new(launched)
        .__retire_result(result)
        .mark_synchronous()
        .with_inputs_released())
}

/// `batch`'s result from the tokens a sampled step retired, one per row.
#[must_use]
pub fn tokens_result(batch: ReadyBatch, tokens: SmallVec<[SampledToken; 32]>) -> ExecutionResult {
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

/// A scoring step's raw logits, copied into a page-locked pad behind its
/// forward and ahead of its sampler, which may edit them in place: the retire
/// scores them once the step's event has fired, so no launch waits for the
/// forward to finish.
struct LabelReadback {
    pad: HostPadToken,
    dtype: Dtype,
    elems: usize,
    vocab_size: usize,
    sampleable_vocab: usize,
}

impl LabelReadback {
    /// Enqueues the copy of `logits` into a pad from `pool`. `None` when no
    /// pad or copy is available; the caller then scores synchronously.
    fn enqueue(
        rt: &mut dyn RuntimeBridge,
        pool: &mut Vec<HostPadToken>,
        logits: &engine_core::traits::LabelLogits,
    ) -> Option<Self> {
        let dtype = rt.tensor_dtype(&logits.logits);
        let elems = rt.tensor_num_elements(&logits.logits);
        let bytes = elems * dtype.size_bytes();
        let fits = (pool.iter().enumerate())
            .filter(|(_, pad)| pad.len() >= bytes)
            .min_by_key(|(_, pad)| pad.len())
            .map(|(at, _)| at);
        let pad = match fits {
            Some(at) => pool.swap_remove(at),
            None => rt.alloc_host_pad(bytes.next_power_of_two().max(64), 0)?,
        };
        if !rt.copy_tensor_to_host_pad_async(&logits.logits, &pad) {
            pool.push(pad);
            return None;
        }
        Some(Self {
            pad,
            dtype,
            elems,
            vocab_size: logits.vocab_size,
            sampleable_vocab: logits.sampleable_vocab,
        })
    }

    /// Publishes every scoring row of `batch` from the landed logits.
    fn score(&self, batch: &ReadyBatch) {
        let len = self.elems * self.dtype.size_bytes();
        score_label_rows_from_host(
            &self.pad.bytes()[..len],
            self.dtype,
            self.vocab_size,
            self.sampleable_vocab,
            batch,
        );
    }
}

/// Where a sampled step's logits live until its sampler reads them.
enum StepLogits {
    /// The eager forward's output map, awaited at launch.
    Eager(TensorMapHandle),
    /// A replayed capture's output map, by capture key. The next replay of
    /// that key comes from a later launch, which follows this step's sampling.
    Replay(u64),
}

impl StepLogits {
    /// Copies these logits to the host for the batch's scored rows, into a
    /// pad from `label_pads`, then dispatches `sampler` over them, which
    /// follows the copy on the stream. Without a pad the rows are scored
    /// here, waiting for the forward. `None` when the sampler cannot
    /// dispatch, or the capture under the key is gone.
    fn sample(
        self,
        rt: &mut dyn RuntimeBridge,
        sampler: &mut dyn Sampler,
        capture: Option<&mut dyn DecodeReplay>,
        label_pads: &mut Vec<HostPadToken>,
        batch: &ReadyBatch,
    ) -> Option<(AsyncExecToken, Option<LabelReadback>)> {
        let mut eager;
        let output = match self {
            Self::Eager(output) => {
                eager = output;
                &mut eager
            }
            Self::Replay(key) => capture?.output_map_mut(key)?,
        };
        let mut labels = None;
        if batch.has_label_scoring() {
            labels = (sampler.label_logits(rt, output))
                .and_then(|logits| LabelReadback::enqueue(rt, label_pads, &logits));
            if labels.is_none() {
                sampler.score_labels(rt, output, batch);
            }
        }
        Some((sampler.dispatch_async_from(rt, output, batch)?, labels))
    }
}

/// Adds a page-locked pad of each of `sizes` bytes to `pool`, so the launches
/// that take them never allocate on the launch path. `false`, having added
/// what it could, when the backend has no pinned-host allocator.
fn presize_token_pads(
    rt: &mut dyn RuntimeBridge,
    pool: &mut Vec<HostPadToken>,
    sizes: impl IntoIterator<Item = usize>,
) -> bool {
    for bytes in sizes {
        let Some(pad) = rt.alloc_host_pad(bytes, 0) else {
            return false;
        };
        pool.push(pad);
    }
    true
}

/// Take the smallest page-locked pad of at least `needed` bytes from `pool`,
/// allocating one when none fits, so a chain reading back outputs of several
/// sizes keeps the larger pads for the larger outputs. `None` when the backend
/// has no pinned-host allocator.
fn take_token_pad(
    rt: &mut dyn RuntimeBridge,
    pool: &mut Vec<HostPadToken>,
    needed: usize,
) -> Option<HostPadToken> {
    let fits = (pool.iter().enumerate())
        .filter(|(_, p)| p.len() >= needed)
        .min_by_key(|(_, p)| p.len())
        .map(|(i, _)| i);
    if let Some(i) = fits {
        return Some(pool.swap_remove(i));
    }
    // Retire the too-small pad this one replaces, so the pool stays at the
    // in-flight depth. The driver defers releasing its pages behind any copy
    // still landing in them.
    pool.pop();
    warn!(
        needed,
        "overlap: pinned readback pad pool miss; allocating on the launch path \
         (a synchronous cuMemAllocHost stall — warmup should have pre-sized the pool)"
    );
    // Rounded up so a growing batch reallocates a handful of times, not once
    // per step.
    rt.alloc_host_pad(needed.next_power_of_two().max(64), 0)
}

/// Enqueue an async copy of `tokens` into a page-locked pad from `pool`, on the
/// tokens' own stream right behind the kernel that wrote them.
///
/// Page-locked because `cuMemcpyDtoHAsync` into pageable memory holds the
/// stream until the copy is done: the runtime worker then blocks submitting
/// the next step until the whole in-flight forward drains, which leaves the
/// device idle between steps.
fn enqueue_token_readback(
    rt: &mut dyn RuntimeBridge,
    pool: &mut Vec<HostPadToken>,
    tokens: &TensorHandle,
) -> TokenReadback {
    let dtype = rt.tensor_dtype(tokens);
    let elems = rt.tensor_num_elements(tokens);
    let Some(width) = token_dtype_width(dtype) else {
        return TokenReadback::Blocking;
    };
    let Some(pad) = take_token_pad(rt, pool, elems * width) else {
        return TokenReadback::Blocking;
    };
    if !rt.copy_tensor_to_host_pad_async(tokens, &pad) {
        pool.push(pad);
        return TokenReadback::Blocking;
    }
    TokenReadback::Pad { pad, dtype, elems }
}

/// The tail every launch shares once each kernel of its step is on the
/// stream: enqueue the readback of `outputs` into page-locked pads from
/// `pool`, then record the event the retire waits on behind those copies.
fn read_back_behind<const N: usize>(
    rt: &mut dyn RuntimeBridge,
    pool: &mut Vec<HostPadToken>,
    outputs: [&TensorHandle; N],
) -> ([TokenReadback; N], DeviceEventToken) {
    let readbacks = outputs.map(|tensor| enqueue_token_readback(rt, pool, tensor));
    let event = rt.event_create();
    rt.event_record(&event);
    (readbacks, event)
}

/// Waits until the feed helper `fed` is on the stream: a submission barrier,
/// not a device sync, and not optional before a replay.
///
/// MLRT enqueues an execution from an `AsyncRT` worker, so `execute` returning
/// does not mean the work has reached a stream. An eager forward is launched
/// behind the feed's execution ([`OverlapForward::launch`]): its inputs wait
/// on the feed's chain. A replay has no such edge — `M_replayModelSync`
/// reduces its inputs to raw `DeviceMemory*` (`collectInputMemories` in
/// `max/lib/max_license/API/c/model.cpp`) and submits straight onto the
/// device-context stream. Without this await the replay can be submitted
/// before the feed is; with it, submission order matches program order and the
/// shared stream orders execution, as MAX Serve's overlap pipeline awaits its
/// realize graph before `replay` (`max/python/max/pipelines/lib/graph_capture.py`).
fn await_feed(rt: &mut dyn RuntimeBridge, fed: AsyncExecToken) {
    phase!(Phase::ExecGpuWait);
    drop(rt.await_async_results(fed));
}

/// A step's forward as its capture replays it: a replay, and a capture on
/// first use (the registry's on-demand DP capture records over the inputs the
/// feed writes in place), wait for the feed's submission first
/// ([`await_feed`]). A miss waits for nothing, and leaves the submission for
/// the eager launch to run behind.
struct FeedFirst<'a, F> {
    forward: &'a mut F,
    fed: &'a mut Option<AsyncExecToken>,
}

impl<F: CaptureTarget> CaptureTarget for FeedFirst<'_, F> {
    fn stage(&mut self, rt: &mut dyn RuntimeBridge, batch: &ReadyBatch) {
        self.forward.stage(rt, batch);
    }

    fn capture(&mut self, rt: &mut dyn RuntimeBridge, batch_id: u64, key: u64) -> TensorMapHandle {
        if let Some(fed) = self.fed.take() {
            await_feed(rt, fed);
        }
        self.forward.capture(rt, batch_id, key)
    }

    fn replay(&mut self, rt: &mut dyn RuntimeBridge, batch_id: u64, key: u64) {
        if let Some(fed) = self.fed.take() {
            await_feed(rt, fed);
        }
        self.forward.replay(rt, batch_id, key);
    }
}

/// Wires the feed's destinations into `map`, flattening the rank-2 scores
/// destination a `_scores` build declares. Returns the flattened view, which
/// the keepalive must outlive the step.
fn wire_feed_destinations(
    rt: &mut dyn RuntimeBridge,
    map: &mut TensorMapHandle,
    dests: &[&TensorHandle],
    draft_scores: bool,
    batch: &ReadyBatch,
) -> Option<TensorHandle> {
    let mut flat_scores = None;
    for (slot, tensor) in dests.iter().enumerate() {
        if draft_scores && slot == SPEC_FEED_SCORES_DESTINATION {
            // The helper declares its scores destination rank 1, so its
            // store's vectors stay aligned whatever the staged width is.
            let rows = batch.batch_size();
            let width = rt.tensor_num_elements(tensor) / rows;
            let view = flat_scores_view(rt, tensor, rows, width);
            rt.wire_slot(map, slot, &view);
            flat_scores = Some(view);
            continue;
        }
        rt.wire_slot(map, slot, tensor);
    }
    flat_scores
}

/// Replaces each of `tensors` with a copy in a buffer of its own
/// ([`RuntimeBridge::copy_tensor_owned`]), and returns whether it could.
fn own_copies(rt: &mut dyn RuntimeBridge, tensors: &mut [&mut TensorHandle]) -> bool {
    let Some(copies) = (tensors.iter())
        .map(|tensor| rt.copy_tensor_owned(tensor))
        .collect::<Option<Vec<_>>>()
    else {
        return false;
    };
    for (tensor, copy) in tensors.iter_mut().zip(copies) {
        **tensor = copy;
    }
    true
}

/// Byte width of the dtypes a fused spec graph emits for its integer outputs.
/// `None` for anything else, which routes the caller to the blocking read rather
/// than misreading the bytes.
pub(crate) fn dtype_width(dtype: Dtype) -> Option<usize> {
    match dtype {
        Dtype::Int32 | Dtype::Uint32 => Some(4),
        Dtype::Int64 | Dtype::Uint64 => Some(8),
        _ => None,
    }
}

/// A replayed step's blocking confidence readback reads at launch, since
/// the next replay of its capture rewrites the output; every other
/// readback waits, on the pad's copy or the retire's blocking read.
fn read_confidence_now(
    rt: &mut dyn RuntimeBridge,
    tensor: &TensorHandle,
    readback: ConfidenceReadback,
    read_now: bool,
) -> ConfidenceReadback {
    match readback {
        ConfidenceReadback::Blocking if read_now => {
            ConfidenceReadback::Read(copy_confidence_bytes(rt, tensor))
        }
        readback => readback,
    }
}

/// One confidence output's host bytes, by the blocking copy: the launch's
/// early read of a replayed step's output, and the retire's fallback.
fn copy_confidence_bytes(
    rt: &mut dyn RuntimeBridge,
    tensor: &TensorHandle,
) -> Result<(Vec<u8>, Dtype), SpecStepError> {
    let host = rt.copy_tensor_to_host(tensor);
    if host.is_null() {
        return Err(SpecStepError::BackendUnavailable);
    }
    let raw = unsafe { rt.tensor_data(&host) };
    if raw.is_null() {
        return Err(SpecStepError::BackendUnavailable);
    }
    let elems = rt.tensor_num_elements(&host);
    let dtype = rt.tensor_dtype(&host);
    let width = dtype.size_bytes();
    // SAFETY: `raw` points to `elems` elements of `dtype` owned by `host`.
    let bytes = unsafe { std::slice::from_raw_parts(raw, elems * width) }.to_vec();
    Ok((bytes, dtype))
}

/// The scores output's rows: float32 values chunked at the drafts' width,
/// exactly as the retire chunks the drafts themselves.
fn decode_scores(
    bytes: &[u8],
    dtype: Dtype,
    rows: usize,
    next_k: usize,
) -> Result<DraftScoreRows, SpecStepError> {
    if dtype != Dtype::Float32 || bytes.len() < rows * next_k * 4 {
        return Err(SpecStepError::BackendUnavailable);
    }
    Ok(decode_f32_rows(bytes, rows, next_k.max(1))
        .into_iter()
        .map(|row| row.into_iter().take(next_k).collect())
        .collect())
}

/// The lengths output's rows: one int32 word per row, as the registry's
/// staged lengths decode.
fn decode_lengths(
    bytes: &[u8],
    dtype: Dtype,
    rows: usize,
) -> Result<smallvec::SmallVec<[u32; 32]>, SpecStepError> {
    if dtype != Dtype::Int32 || bytes.len() < rows * 4 {
        return Err(SpecStepError::BackendUnavailable);
    }
    Ok(decode_u32_rows(bytes, rows))
}

/// Widen `elems` values of `dtype` to `i64`, mirroring `copy_i64_like`'s dtype
/// handling for bytes already on the host.
pub(crate) fn decode_i64_like(
    bytes: &[u8],
    dtype: Dtype,
    elems: usize,
) -> Result<Vec<i64>, SpecStepError> {
    let n = elems;
    let width = dtype_width(dtype).ok_or(SpecStepError::BackendUnavailable)?;
    if bytes.len() < n * width {
        return Err(SpecStepError::BackendUnavailable);
    }
    let raw = &bytes[..n * width];
    Ok(match dtype {
        Dtype::Int64 => raw
            .as_chunks::<8>()
            .0
            .iter()
            .map(|c| i64::from_ne_bytes(*c))
            .collect(),
        Dtype::Uint64 => raw
            .as_chunks::<8>()
            .0
            .iter()
            .map(|c| i64::try_from(u64::from_ne_bytes(*c)).unwrap_or(i64::MAX))
            .collect(),
        Dtype::Int32 => raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| i64::from(i32::from_ne_bytes(*c)))
            .collect(),
        _ => raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| i64::from(u32::from_ne_bytes(*c)))
            .collect(),
    })
}

pub(crate) fn copy_i64_like(
    rt: &mut dyn RuntimeBridge,
    tensor: &TensorHandle,
) -> Result<Vec<i64>, SpecStepError> {
    let host = rt.copy_tensor_to_host(tensor);
    if host.is_null() {
        return Err(SpecStepError::BackendUnavailable);
    }
    let raw = unsafe { rt.tensor_data(&host) };
    if raw.is_null() {
        return Err(SpecStepError::BackendUnavailable);
    }
    let n = rt.tensor_num_elements(&host);
    #[allow(clippy::cast_ptr_alignment)]
    let out = match rt.tensor_dtype(&host) {
        Dtype::Int64 => unsafe { std::slice::from_raw_parts(raw.cast::<i64>(), n) }.to_vec(),
        Dtype::Int32 => unsafe { std::slice::from_raw_parts(raw.cast::<i32>(), n) }
            .iter()
            .map(|&v| i64::from(v))
            .collect(),
        Dtype::Uint32 => unsafe { std::slice::from_raw_parts(raw.cast::<u32>(), n) }
            .iter()
            .map(|&v| i64::from(v))
            .collect(),
        Dtype::Uint64 => unsafe { std::slice::from_raw_parts(raw.cast::<u64>(), n) }
            .iter()
            .map(|&v| i64::try_from(v).unwrap_or(i64::MAX))
            .collect(),
        _ => return Err(SpecStepError::BackendUnavailable),
    };
    Ok(out)
}

#[cfg(test)]
#[path = "step_chain_tests.rs"]
mod tests;
