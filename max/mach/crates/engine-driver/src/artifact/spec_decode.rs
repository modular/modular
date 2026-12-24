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
//! A fused speculative-decoding graph's steps: the outputs it names, the
//! proposal distributions it carries from the step that drafts them to the
//! step that verifies them, and how a step's outputs become each row's
//! committed tokens.

use std::{collections::VecDeque, sync::Once};

use engine_batch::{Dim, Field};
use engine_core::{
    Dtype, ExecutionResult, ReadyBatch, RequestId, RowWatermark, RuntimeBridge, SampledToken,
    SamplerCapabilities, SequenceInfo, SpecMetricsSnapshot, TensorHandle, TensorMapHandle, phase,
    phase::Phase,
    pipeline_artifact::{ArtifactDecoder, DraftProposal},
    ready_batch::SpecStepPlan,
    watermark::WatermarkLayout,
};
use engine_rt::{
    spec_runtime::{decode_f32_rows, decode_u32_rows},
    step_chain::ContextOutputs,
};
use engine_spec_step::{DraftScoreRows, SpecMetrics, SpecStepOutputs, assemble_committed_tokens};
use smallvec::SmallVec;
use tracing::warn;

use crate::artifact::{
    debug_outputs::DebugOutputs, decoder_plan::DecoderPlan, planned_input_set::PlannedInputSet,
};

/// The fused speculative-decoding graph: the outputs each step reads, named
/// as the runtime names graph outputs, and what a step carries to the next.
pub(crate) struct SpecDecoder {
    num_accepted: &'static str,
    next_tokens: &'static str,
    next_draft_tokens: &'static str,
    /// The next drafts' per-position confidence scores, a per-row verify
    /// graph's output, or `None` on a graph that names none.
    next_draft_scores: Option<&'static str>,
    /// Each row's verified draft count, a per-row verify graph's output,
    /// or `None` on a graph that names none.
    verify_lengths: Option<&'static str>,
    /// The drafts each step proposes for the next.
    width: usize,
    /// Whether the graph masks acceptance with a grammar bitmask.
    grammar: bool,
    samples_rows: bool,
    /// What a step carries to the steps after it, one store per input the
    /// graph takes: a sampled proposal's draft distributions, then a
    /// watermark's state, each for the whole batch or one per data-parallel
    /// replica. Empty when the draft proposes by argmax, which a watermark
    /// cannot use.
    carried: Vec<Carried>,
    /// The dump of the graph's debug outputs, when it is on.
    debug: Option<DebugOutputs>,
    /// What the steps verified and accepted.
    metrics: SpecMetrics,
}

impl SpecDecoder {
    /// Reads the outputs of `decoder`'s `spec_decoder` graph by the names
    /// `plan` gives them.
    ///
    /// # Errors
    /// A graph that names no output a step reads, or whose draft
    /// distributions this path does not carry.
    pub(crate) fn new(decoder: ArtifactDecoder<'_>, plan: &DecoderPlan) -> Result<Self, String> {
        let name = |field: Field| {
            plan.output_name(field)
                .ok_or_else(|| format!("its spec_decoder graph names no {field} output"))
        };
        let speculative =
            (decoder.speculative()).expect("a spec_decoder serves a speculative export");
        let width = speculative.num_speculative_tokens;
        let layouts = carried_layouts(plan, width)?;
        let mut carried = Vec::with_capacity(layouts.len());
        for (carry, field, what) in [
            (
                Carry::DraftProbs,
                Field::NextDraftProbs,
                "draft distributions",
            ),
            (
                Carry::Watermark,
                Field::NextWatermarkState,
                "watermark states",
            ),
        ] {
            let layouts: Vec<&CarriedLayout> = layouts
                .iter()
                .filter(|layout| layout.carry == carry)
                .collect();
            let outputs = plan.output_names(field);
            if (!layouts.is_empty() || carry == Carry::Watermark) && outputs.len() != layouts.len()
            {
                return Err(format!(
                    "its spec_decoder graph takes {} {what} but returns {}",
                    layouts.len(),
                    outputs.len()
                ));
            }
            let per_replica = layouts.len() > 1;
            carried.extend((layouts.iter().zip(outputs).enumerate()).map(
                |(replica, (layout, next))| Carried {
                    replica: per_replica.then_some(replica),
                    ..Carried::new(**layout, next)
                },
            ));
        }
        if speculative.draft_proposal == DraftProposal::Sampled
            && !carried.iter().any(|store| store.carry == Carry::DraftProbs)
        {
            return Err(
                "its engine_config records a sampled draft proposal, but its spec_decoder \
                 graph takes no draft distributions, so the artifact and its graph disagree; \
                 re-export it with the draft_proposal the graph was built for"
                    .into(),
            );
        }
        // A graph that takes the previous step's draft scores needs its own
        // next_draft_scores output as their source; one that names none refuses.
        if plan.input(Field::DraftScores).is_some()
            && plan.output_name(Field::NextDraftScores).is_none()
        {
            return Err(
                "its spec_decoder graph takes draft_scores, the previous step's scores its \
                 rows rank, but names no next_draft_scores output to read them back from, so \
                 no step could serve the scores a later one stages; re-export it with the \
                 confidence outputs a per-row verify returns"
                    .into(),
            );
        }
        Ok(Self {
            num_accepted: name(Field::NumAccepted)?,
            next_tokens: name(Field::NextTokens)?,
            next_draft_tokens: name(Field::NextDraftTokens)?,
            // The confidence outputs are optional; a graph that names none
            // keeps the readback head-off.
            next_draft_scores: plan.output_name(Field::NextDraftScores),
            verify_lengths: plan.output_name(Field::VerifyLengths),
            width,
            grammar: plan.input(Field::PinnedBitmask).is_some(),
            samples_rows: speculative.samples_rows(),
            carried,
            debug: DebugOutputs::from_env(plan)?,
            metrics: SpecMetrics::default(),
        })
    }

    /// Fills `inputs`' draft distributions, the ones the step's drafts came
    /// from, when the draft samples its proposals. Call it after the step is
    /// staged and before its forward launches. The graph applies no presence
    /// or frequency penalty, so a row's penalties go
    /// unapplied with a warning; a `DSpark` drafter's admission refuses them
    /// instead ([`engine_core::config::SpecCapabilities::penalty_rows`]).
    pub(crate) fn prepare(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        batch: &ReadyBatch,
        inputs: &mut PlannedInputSet,
    ) {
        warn_penalties(&batch.sequences);
        for store in &mut self.carried {
            if let Some(seated) = &batch.watermarked {
                store.keep_seated(seated);
            }
            let rows =
                &batch.sequences[store.rows(&batch.data_parallel_splits, batch.batch_size())];
            store.restore(rt, rows, inputs);
        }
    }

    /// Keeps what a step of `batch` launched on the context chain carries,
    /// one output per store in store order, so the steps behind it read it
    /// while it is still in flight. `next` is empty when the graph proposes
    /// by argmax, which a watermark cannot use. The debug outputs follow the
    /// stores' while the dump is on.
    pub(crate) fn keep_launched(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        batch: &ReadyBatch,
        mut next: Vec<TensorHandle>,
    ) {
        if let Some(debug) = &mut self.debug {
            let tensors = next.split_off(next.len().saturating_sub(debug.names().len()));
            debug.write(rt, batch, None, batch.batch_size(), &tensors);
        }
        assert_eq!(
            next.len(),
            self.carried.len(),
            "a step keeps every carried output"
        );
        for (store, next) in self.carried.iter_mut().zip(next) {
            let rows =
                &batch.sequences[store.rows(&batch.data_parallel_splits, batch.batch_size())];
            let ids = rows.iter().map(|seq| store.row_id(seq)).collect();
            store.keep(rt, ids, &next);
        }
    }

    /// Decode replays captured graphs from here on, so each step copies
    /// what it carries into its own inputs ([`Carried::replays`]).
    pub(crate) fn decode_replays(&mut self) {
        for store in &mut self.carried {
            store.replays = true;
        }
    }

    /// The tokens the step committed for each row of `batch`, the drafts it
    /// accepted and the token after them, and the drafts it proposed for the
    /// next step, whose distributions a sampled proposal keeps for the step
    /// that verifies them. A spec boot has no other forward, so a step whose
    /// outputs do not read back is fatal.
    pub(crate) fn finish(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        output: &mut TensorMapHandle,
        batch: ReadyBatch,
    ) -> ExecutionResult {
        let rows = batch.batch_size();
        self.finish_rows(rt, output, batch, None, rows)
    }

    /// `real_rows[i]` maps real batch row `i` to its launched row. Padding is
    /// per replica, so real rows need not be a global prefix (for example,
    /// [0, 2, 3] with a pad at row 1). Outputs and saved probabilities must
    /// use this mapping; truncating to the total real-row count loses rows.
    pub(crate) fn finish_padded(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        output: &mut TensorMapHandle,
        batch: ReadyBatch,
        real_rows: &[usize],
        rows: usize,
    ) -> ExecutionResult {
        self.finish_rows(rt, output, batch, Some(real_rows), rows)
    }

    fn finish_rows(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        output: &mut TensorMapHandle,
        batch: ReadyBatch,
        real_rows: Option<&[usize]>,
        rows: usize,
    ) -> ExecutionResult {
        phase!(Phase::ExecSample);
        let outputs = self.readback(rt, output, &batch, real_rows, rows);
        if let Some(debug) = &mut self.debug {
            debug.read(rt, output, &batch, real_rows, rows);
        }
        self.commit(batch, outputs)
    }

    /// The readback a step pays after its forward: the blocking reads of
    /// its outputs and the draft distributions it carries for the next
    /// step, everything a served step does before it commits. The boot
    /// sweep times exactly this, so its window covers what a served step
    /// pays; the values it returns are the sweep's to discard.
    pub(crate) fn readback(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        output: &mut TensorMapHandle,
        batch: &ReadyBatch,
        real_rows: Option<&[usize]>,
        rows: usize,
    ) -> SpecStepOutputs {
        let k = step_k(batch);
        // The next tokens' read waits for the forward.
        let next_tokens = read_i64s(rt, output, self.next_tokens);
        // A step that verifies nothing accepts nothing.
        let num_accepted = if k > 0 {
            read_i64s(rt, output, self.num_accepted)
        } else {
            vec![0; rows]
        };
        let next_drafts = read_i64s(rt, output, self.next_draft_tokens);
        let outputs = SpecStepOutputs {
            num_accepted: num_accepted
                .iter()
                .take(rows)
                .map(|&n| u32::try_from(n).unwrap_or(u32::MAX))
                .collect(),
            next_tokens: next_tokens.into_iter().take(rows).collect(),
            next_draft_tokens: next_drafts
                .chunks(self.width.max(1))
                .take(rows)
                .map(|row| row.iter().take(self.width).copied().collect())
                .collect(),
            // The confidence outputs beside the drafts: the scores the
            // next drafts carry, and each verified row's length.
            next_draft_scores: self
                .next_draft_scores
                .map(|name| Box::new(read_f32_rows(rt, output, name, rows, self.width))),
            verify_lengths: (k > 0)
                .then(|| {
                    self.verify_lengths
                        .map(|name| read_lengths(rt, output, name, rows))
                })
                .flatten(),
            replayed_captured: false,
        };
        // A padded step's rows by launched row: every replica `rows /
        // replicas` wide.
        let padded = real_rows.map(|real_rows| {
            let mut padded = vec![None; rows];
            for (&row, seq) in real_rows.iter().zip(&batch.sequences) {
                padded[row] = Some(seq);
            }
            padded
        });
        let replicas = |carry| {
            (self.carried.iter())
                .filter(|store| store.carry == carry)
                .count()
                .max(1)
        };
        let (draft_replicas, state_replicas) =
            (replicas(Carry::DraftProbs), replicas(Carry::Watermark));
        for store in &mut self.carried {
            let next = rt.get_tensor_from_map(output, store.next);
            assert!(!next.is_null(), "the forward returned no {}", store.next);
            let ids = if let Some(padded) = &padded {
                let replicas = match store.carry {
                    Carry::DraftProbs => draft_replicas,
                    Carry::Watermark => state_replicas,
                };
                let width = rows / replicas;
                let span = store
                    .replica
                    .map_or(0..rows, |r| r * width..(r + 1) * width);
                (padded[span].iter())
                    .map(|seq| seq.and_then(|seq| store.row_id(seq)))
                    .collect()
            } else {
                let span = store.rows(&batch.data_parallel_splits, batch.batch_size());
                (batch.sequences[span].iter())
                    .map(|seq| store.row_id(seq))
                    .collect()
            };
            store.keep(rt, ids, &next);
        }
        match real_rows {
            Some(rows) => engine_rt::dp_spec::real_spec_outputs(&outputs, rows),
            None => outputs,
        }
    }

    /// Commits a step's outputs: a synchronous step's from [`Self::finish`],
    /// or a context step's that the chain's retire read. Its draft
    /// distributions were kept when it ran.
    pub(crate) fn commit(
        &mut self,
        batch: ReadyBatch,
        outputs: SpecStepOutputs,
    ) -> ExecutionResult {
        let k = step_k(&batch);
        let inputs = engine_rt::spec_step_inputs(&batch, k, self.width)
            .expect("a verify step carries every row's drafts");
        let committed = assemble_committed_tokens(&inputs, &outputs)
            .unwrap_or_else(|e| panic!("the fused speculative step returned {e}"));
        record_step(&mut self.metrics, &batch, k, &outputs.num_accepted);
        ExecutionResult {
            batch,
            sampled_tokens: committed
                .into_iter()
                .map(|row| row.into_iter().map(SampledToken::new).collect())
                .collect(),
            request_errors: Vec::new(),
            spec_next_draft_tokens: Some(outputs.next_draft_tokens),
            spec_next_draft_scores: outputs.next_draft_scores,
            spec_verify_lengths: outputs.verify_lengths,
            step_timing: None,
        }
    }

    /// The outputs a step reads, by the names this graph gives them.
    pub(crate) fn context_outputs(&self) -> ContextOutputs {
        ContextOutputs {
            num_accepted: self.num_accepted.to_owned(),
            next_tokens: self.next_tokens.to_owned(),
            next_draft_tokens: self.next_draft_tokens.to_owned(),
            carried: (self.carried.iter().map(|store| store.next))
                .chain(
                    self.debug
                        .iter()
                        .flat_map(|debug| debug.names().iter().copied()),
                )
                .map(str::to_owned)
                .collect(),
            // The confidence outputs stay unnamed until the boot arms the
            // score-on graph's readback.
            draft_scores: None,
            verify_lengths: None,
        }
    }

    /// The drafts each step proposes for the next.
    pub(crate) fn width(&self) -> usize {
        self.width
    }

    /// The name of the graph's next-draft-scores output, when it names
    /// one: the output a per-row feed's launches read back, the scores the
    /// next step's scatter feeds.
    pub(crate) fn next_draft_scores(&self) -> Option<&'static str> {
        self.next_draft_scores
    }

    /// The name of the graph's verified-lengths output, when it names
    /// one: the output a per-row step that verified reads back.
    pub(crate) fn verify_lengths(&self) -> Option<&'static str> {
        self.verify_lengths
    }

    /// A graph whose outputs are `output0` to `output2`, in the order
    /// [`Self::new`] reads them, drafting `width` tokens by argmax.
    #[cfg(test)]
    pub(crate) fn fake(width: usize) -> Self {
        Self {
            num_accepted: "output0",
            next_tokens: "output1",
            next_draft_tokens: "output2",
            next_draft_scores: None,
            verify_lengths: None,
            width,
            grammar: false,
            samples_rows: true,
            carried: Vec::new(),
            debug: None,
            metrics: SpecMetrics::default(),
        }
    }

    /// [`Self::fake`] over a graph that samples its proposals: one store
    /// of the whole batch's rows, kept from the `next_draft_probs`
    /// output, `row_bytes` per row.
    #[cfg(test)]
    pub(crate) fn fake_sampled(width: usize, row_bytes: usize) -> Self {
        Self {
            carried: vec![Carried::draft_probs(row_bytes, 8, 0)],
            ..Self::fake(width)
        }
    }

    /// The grammar masks and per-row sampling the fused graph serves.
    pub(crate) fn capabilities(&self) -> SamplerCapabilities {
        SamplerCapabilities {
            grammar_masks: self.grammar,
            sampling_params: self.samples_rows,
            min_tokens_mask: false,
        }
    }

    /// The metrics the steps so far counted, which [`Self::restore_metrics`]
    /// puts back after a step that ran no request's work.
    pub(crate) fn metrics(&self) -> SpecMetrics {
        self.metrics.clone()
    }

    /// Restores the metrics [`Self::metrics`] read before such a step.
    pub(crate) fn restore_metrics(&mut self, metrics: SpecMetrics) {
        self.metrics = metrics;
    }

    pub(crate) fn metrics_snapshot(&self) -> SpecMetricsSnapshot {
        let m = &self.metrics;
        SpecMetricsSnapshot {
            decode_batches: m.decode_batches,
            attempted_batches: m.attempted_batches,
            committed_batches: m.committed_batches,
            committed_rows: m.committed_rows,
            accepted_draft_tokens: m.accepted_draft_tokens,
            mixed_verify_batches: m.mixed_verify_batches,
        }
    }
}

/// How many drafts `batch` verifies per row.
fn step_k(batch: &ReadyBatch) -> usize {
    match batch.spec_plan {
        SpecStepPlan::Verify { k } => k,
        SpecStepPlan::Context => 0,
        SpecStepPlan::Plain => panic!("a speculative export plans every step"),
    }
}

/// Warns once that the graph applies no penalty when a row asks for one. The
/// fused graph has no penalty inputs.
pub(crate) fn warn_penalties(rows: &[SequenceInfo]) {
    if rows.iter().any(|seq| seq.penalty.is_some()) {
        static WARNED: Once = Once::new();
        WARNED.call_once(|| {
            warn!(
                "penalties ignored: the speculative-decoding graph applies none \
                 (presence, frequency and repetition)"
            );
        });
    }
}

/// What a carried input holds, which decides what a missing row means and
/// how long a kept copy stays.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Carry {
    /// A sampled proposal's draft distributions, which only the next verify
    /// reads. A row no kept copy holds reads zeros, as no distribution, and
    /// the oldest copy goes once the copies hold more than one widest step.
    DraftProbs,
    /// A watermark's state, which the request's next step continues. A
    /// continuing row must find its request's, so a copy stays while a
    /// seated request reads it.
    Watermark,
}

/// Where a graph keeps what a step carries to the steps after it, and how
/// large it is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CarriedLayout {
    pub carry: Carry,
    /// The input the executor fills.
    pub slot: usize,
    /// The bytes of one batch row: for draft distributions, one per draft
    /// over the vocabulary.
    pub row_bytes: usize,
    /// The rows of the widest step.
    pub max_rows: usize,
    /// The GPU they live on.
    pub device: usize,
}

impl CarriedLayout {
    /// The bytes of one step's rows at the widest step.
    pub(crate) fn max_bytes(&self) -> usize {
        self.row_bytes.saturating_mul(self.max_rows)
    }
}

/// The layout of each input the graph carries from step to step, in store
/// order: a sampled proposal's draft distributions (none when it proposes
/// by argmax, one for the whole batch, or one per data-parallel replica, in
/// replica order), then a watermark's state, one per replica.
///
/// # Errors
/// A vocabulary or state without a static width, a distributions dtype
/// other than float32 or bfloat16, or an input on the host.
pub(crate) fn carried_layouts(
    plan: &DecoderPlan,
    width: usize,
) -> Result<Vec<CarriedLayout>, String> {
    let draft_probs = (plan.inputs.iter().zip(&plan.shapes).enumerate())
        .filter(|(_, (slot, _))| slot.field == Field::DraftProbs)
        .map(|(at, (slot, shape))| slot_layout(at, slot, shape, width));
    let states = (plan.watermark.as_ref())
        .map_or_else(Vec::new, WatermarkLayout::carried)
        .into_iter()
        .map(|at| state_layout(at, &plan.inputs[at], &plan.shapes[at]));
    draft_probs.chain(states).collect()
}

fn state_layout(
    at: usize,
    slot: &engine_batch::Slot,
    shape: &[Dim],
) -> Result<CarriedLayout, String> {
    let width = match shape.last() {
        Some(Dim::Static(n)) => usize::try_from(*n).ok(),
        _ => None,
    }
    .ok_or("its watermark state has no static width")?;
    let dtype = Dtype::from_max_name(&slot.dtype)
        .ok_or_else(|| format!("its watermark state is {}", slot.dtype))?;
    let max_rows = (slot.max_shape.as_ref())
        .and_then(|shape| usize::try_from(*shape.first()?).ok())
        .ok_or("its watermark state has no batch bound")?;
    let engine_batch::Device::Gpu(device) = slot.device else {
        return Err("its watermark state lives on the host".into());
    };
    Ok(CarriedLayout {
        carry: Carry::Watermark,
        slot: at,
        row_bytes: width * dtype.size_bytes(),
        max_rows,
        device: device as usize,
    })
}

fn slot_layout(
    at: usize,
    slot: &engine_batch::Slot,
    shape: &[Dim],
    width: usize,
) -> Result<CarriedLayout, String> {
    let vocab = match shape.last() {
        Some(Dim::Static(n)) => usize::try_from(*n).ok(),
        _ => None,
    }
    .ok_or("its draft distributions have no static vocabulary width")?;
    let dtype = Dtype::from_max_name(&slot.dtype)
        .filter(|dtype| matches!(dtype, Dtype::Float32 | Dtype::Bfloat16))
        .ok_or_else(|| format!("its draft distributions are {}", slot.dtype))?;
    let max_rows = (slot.max_shape.as_ref())
        .and_then(|shape| usize::try_from(*shape.first()?).ok())
        .ok_or("its draft distributions have no batch bound")?;
    let device = match slot.device {
        engine_batch::Device::Gpu(d) => d as usize,
        engine_batch::Device::Cpu => return Err("its draft distributions live on the host".into()),
    };
    Ok(CarriedLayout {
        carry: Carry::DraftProbs,
        slot: at,
        row_bytes: width * vocab * dtype.size_bytes(),
        max_rows,
        device,
    })
}

/// What a step carries to the steps after it, in the graph's own input: one
/// row per batch row, which each step fills from the output of the last step
/// that ran that row's request. A sampled proposal's distributions come from
/// the step that drafted for the row; a watermark's state from the step that
/// last advanced it.
///
/// Each step's output is copied into a buffer of its own, so a step in flight
/// and the one launched behind it hold separate copies. Holding the output
/// itself would hold more than its rows: an eager output can share one
/// allocation with the step's other buffers, several GiB at a large
/// vocabulary, and a captured graph's next replay writes over its own. A step
/// behind a verify step that ran other rows (a context step of another
/// replica's prompts) adds its copy beside the verify step's and never
/// replaces it, so the verify step's rows still find theirs. When a step's
/// rows are exactly the rows of the copy that drafted for them, in order, its
/// input points at that copy instead of copying again, except once decode
/// replays captured graphs ([`Self::replays`]).
///
/// A distributions row that no kept copy drafted for gets zeros. The
/// acceptance reads a zero row as no distribution and judges its drafts as
/// point masses: it accepts a draft with the target's probability of it, and
/// otherwise samples the target without it. That keeps the target's
/// distribution exactly, and only accepts less often for that step. A
/// watermark's state has no such fallback, so its copies stay while a seated
/// request reads them, and a continuing row always finds its request's.
struct Carried {
    carry: Carry,
    /// The graph output that holds a step's rows.
    next: &'static str,
    /// The input this store fills.
    slot: usize,
    /// One row's bytes.
    row_bytes: usize,
    /// The rows the kept copies hold in all, the widest step's, past which
    /// the oldest copy goes. The memory ledger claims this many rows.
    max_rows: usize,
    device: usize,
    /// The data-parallel replica whose rows the store holds, `None` for a
    /// store of the whole batch.
    replica: Option<usize>,
    /// The copies some row's request still reads, oldest first.
    sources: VecDeque<Source>,
    /// The output the last step's input pointed at, held until the next
    /// step's input is wired back to its own buffer.
    pointed: Option<TensorHandle>,
    /// Decode replays captured graphs. A replay reads the buffer its capture
    /// recorded, so no step's input points at another, and it writes its
    /// outputs over the ones its capture's last replay left.
    replays: bool,
}

/// A copy into a step's distributions: the kept output and the byte offset
/// it reads from (`None` zeroes), the offset it writes, and the bytes.
type Run = (Option<(usize, usize)>, usize, usize);

/// How a step reads its distributions.
#[derive(Debug, PartialEq, Eq)]
enum Fill {
    /// In place, from the kept output at this index.
    Point(usize),
    /// Copied run by run.
    Copy(Vec<Run>),
}

/// One step's kept rows and the request of each: `None` for a row no
/// request reads from this copy, such as a padding row or one a later step
/// ran again.
struct Source {
    rows: Vec<Option<RequestId>>,
    output: TensorHandle,
}

impl Carried {
    fn new(layout: CarriedLayout, next: &'static str) -> Self {
        Self {
            carry: layout.carry,
            next,
            slot: layout.slot,
            row_bytes: layout.row_bytes,
            max_rows: layout.max_rows,
            device: layout.device,
            replica: None,
            sources: VecDeque::new(),
            pointed: None,
            replays: false,
        }
    }

    /// A store of `next_draft_probs` for the first input, as a test's plan
    /// lays it out.
    #[cfg(test)]
    fn draft_probs(row_bytes: usize, max_rows: usize, device: usize) -> Self {
        let layout = CarriedLayout {
            carry: Carry::DraftProbs,
            slot: 0,
            row_bytes,
            max_rows,
            device,
        };
        Self::new(layout, "next_draft_probs")
    }

    /// The request whose row this store keeps from a step's `seq`: a draft
    /// distributions row for every request, a state row only for a request
    /// the watermark runs on.
    fn row_id(&self, seq: &SequenceInfo) -> Option<RequestId> {
        let keeps = match self.carry {
            Carry::DraftProbs => true,
            Carry::Watermark => seq.watermark.is_some(),
        };
        (!seq.is_padding && keeps).then_some(seq.id)
    }

    /// Whether `seq` reads its request's kept row: a decode row its draft
    /// distributions, a watermarked row that continues its state.
    fn wants(&self, seq: &SequenceInfo) -> bool {
        !seq.is_padding
            && match self.carry {
                Carry::DraftProbs => !seq.is_prefilling,
                Carry::Watermark => {
                    (seq.watermark.as_deref()).is_some_and(RowWatermark::carries_state)
                }
            }
    }

    /// Drops the rows of every request that left its seat: only `seated`
    /// reads a watermark's state again. A store of draft distributions keeps
    /// its own bound instead.
    fn keep_seated(&mut self, seated: &[RequestId]) {
        if self.carry != Carry::Watermark {
            return;
        }
        for source in &mut self.sources {
            for row in &mut source.rows {
                if row.is_some_and(|id| seated.binary_search(&id).is_err()) {
                    *row = None;
                }
            }
        }
        self.sources
            .retain(|source| source.rows.iter().any(Option::is_some));
    }

    /// The rows of a batch of `size` rows split at `splits` that this store
    /// holds.
    fn rows(&self, splits: &[usize], size: usize) -> std::ops::Range<usize> {
        match self.replica {
            Some(r) if splits.len() > r + 1 => splits[r]..splits[r + 1],
            Some(0) | None => 0..size,
            Some(_) => 0..0,
        }
    }

    /// Fills `inputs`' carried input, when this step reads it: each row that
    /// wants its request's kept row with that row, and any other row with
    /// zeros. Points the input at a kept output instead when it holds exactly
    /// this step's rows.
    fn restore(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        rows: &[SequenceInfo],
        inputs: &mut PlannedInputSet,
    ) {
        // The staging before this rewired the input to its own buffer.
        self.pointed = None;
        let Some(tensor) = inputs.carried_at(self.slot) else {
            return;
        };
        match self.plan(rows, self.input_row_bytes(rt, tensor, rows.len())) {
            Fill::Point(at) => {
                let source = self.sources.remove(at).expect("a kept output");
                inputs.point_carried_at(rt, self.slot, &source.output);
                self.pointed = Some(source.output);
            }
            Fill::Copy(_) => self.restore_into(rt, rows, inputs.carried_at(self.slot)),
        }
    }

    fn restore_into(
        &self,
        rt: &mut dyn RuntimeBridge,
        rows: &[SequenceInfo],
        input: Option<&TensorHandle>,
    ) {
        let Some(input) = input else {
            return;
        };
        let runs = match self.plan(rows, self.input_row_bytes(rt, input, rows.len())) {
            Fill::Point(at) => vec![(Some((at, 0)), 0, rows.len() * self.row_bytes)],
            Fill::Copy(runs) => runs,
        };
        for (source, dst, len) in runs {
            match source {
                Some((at, offset)) => {
                    rt.copy_tensor_range(input, dst, &self.sources[at].output, offset, len);
                }
                None => rt.zero_tensor_range(input, dst, len),
            }
        }
        if self.carry == Carry::Watermark {
            self.write_initial_states(rt, rows, input);
        }
    }

    /// Writes the non-zero parts of the state a profile built on the host for
    /// each row that starts its state over, over the zeros above. Each copy
    /// queues on the input's stream after the fill and before the step reads
    /// it.
    fn write_initial_states(
        &self,
        rt: &mut dyn RuntimeBridge,
        rows: &[SequenceInfo],
        input: &TensorHandle,
    ) {
        let row = self.input_row_bytes(rt, input, rows.len());
        for (at, seq) in rows.iter().enumerate() {
            if seq.is_padding || self.wants(seq) {
                continue;
            }
            let Some(segments) = (seq.watermark.as_deref()).and_then(RowWatermark::initial_state)
            else {
                continue;
            };
            for segment in segments {
                assert!(
                    segment.offset + segment.bytes.len() <= row,
                    "an initial watermark state stays inside the carried row"
                );
                // SAFETY: the bytes live for the call, and the copy reads
                // them before it returns.
                unsafe {
                    rt.copy_to_tensor_range(
                        input,
                        at * row + segment.offset,
                        segment.bytes.as_ptr(),
                        segment.bytes.len(),
                    );
                };
            }
        }
    }

    /// How a step of `rows` reads its carried input, `row` bytes of each kept
    /// row: in place from the one kept output that holds exactly its rows at
    /// full width, or copied run by run, each row's prefix (for draft
    /// distributions, the drafts it verifies).
    fn plan(&self, rows: &[SequenceInfo], row: usize) -> Fill {
        let found: Vec<Option<(usize, usize)>> = rows
            .iter()
            .map(|seq| {
                let wants = self.wants(seq);
                let found = wants.then(|| self.source_of(seq.id)).flatten();
                // The scheduler keeps a copy for every seated request whose
                // state started, so a miss is a bookkeeping bug that can reach
                // every watermarked request here. Unlike the distributions,
                // the state has no exact stand-in to fall back on.
                assert!(
                    found.is_some() || !wants || self.carry == Carry::DraftProbs,
                    "request {:?} continues a watermark state no kept copy holds",
                    seq.id
                );
                found
            })
            .collect();
        if !self.replays
            && row == self.row_bytes
            && let Some(at) = self.pointable(&found)
        {
            return Fill::Point(at);
        }
        let mut runs: Vec<Run> = Vec::new();
        for (i, source) in found.into_iter().enumerate() {
            let source = source.map(|(at, r)| (at, r * self.row_bytes));
            let dst = i * row;
            if let Some((from, to, len)) = runs.last_mut()
                && *to + *len == dst
                && match (*from, source) {
                    (Some((a, x)), Some((b, y))) => a == b && x + *len == y,
                    (None, None) => true,
                    _ => false,
                }
            {
                *len += row;
                continue;
            }
            runs.push((source, dst, row));
        }
        Fill::Copy(runs)
    }

    /// The bytes of each row of a step's `rows` in `input`: a prefix of a
    /// kept row. A step's draft distributions hold one per draft it
    /// verifies, which can be fewer than the graph drafts.
    fn input_row_bytes(
        &self,
        rt: &mut dyn RuntimeBridge,
        input: &TensorHandle,
        rows: usize,
    ) -> usize {
        let bytes = rt.tensor_num_elements(input) * rt.tensor_dtype(input).size_bytes();
        let row = bytes.checked_div(rows).unwrap_or(self.row_bytes);
        assert!(
            row * rows == bytes && row <= self.row_bytes,
            "a step's carried input holds a prefix of a kept row per batch row"
        );
        row
    }

    /// The newest kept output that holds request `id`'s row, and the row.
    fn source_of(&self, id: RequestId) -> Option<(usize, usize)> {
        (self.sources.iter().enumerate().rev()).find_map(|(at, source)| {
            (source.rows.iter())
                .position(|&row| row == Some(id))
                .map(|row| (at, row))
        })
    }

    /// The kept output whose rows are exactly the step's, row for row, which
    /// its input can read in place of a copy.
    fn pointable(&self, found: &[Option<(usize, usize)>]) -> Option<usize> {
        let (at, _) = (*found.first()?)?;
        let source = &self.sources[at];
        (source.rows.len() == found.len()
            && (found.iter().enumerate()).all(|(row, &f)| f == Some((at, row))))
        .then_some(at)
    }

    /// Keeps a copy of `output`, a step's rows for the requests `ids` (one
    /// per row, `None` for a row no later step reads), for the steps that read
    /// them. An older copy no longer serves the rows this step ran again, and
    /// goes once it serves none, or, for draft distributions, once the kept
    /// copies hold more than [`Self::max_rows`] rows.
    fn keep(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        ids: Vec<Option<RequestId>>,
        output: &TensorHandle,
    ) {
        self.check(rt, output, ids.len());
        if ids.iter().all(Option::is_none) {
            return;
        }
        let rows = i64::try_from(ids.len()).expect("rows fit i64");
        let dtype = rt.tensor_dtype(output);
        let shape = match rt.tensor_shape(output) {
            Some(mut dims) => {
                dims[0] = rows;
                dims
            }
            None => vec![rows * i64::try_from(self.row_bytes / dtype.size_bytes()).expect("fits")],
        };
        let name = match self.carry {
            Carry::DraftProbs => "_draft_probs",
            Carry::Watermark => "_watermark_state",
        };
        let copy = rt.alloc_gpu_tensor_zeroed_on(name, &shape, dtype, self.device);
        rt.copy_tensor_range(&copy, 0, output, 0, ids.len() * self.row_bytes);
        self.record_ids(ids, copy);
    }

    fn record_ids(&mut self, ids: Vec<Option<RequestId>>, output: TensorHandle) {
        for source in &mut self.sources {
            for row in &mut source.rows {
                if row.is_some() && ids.contains(row) {
                    *row = None;
                }
            }
        }
        self.sources
            .retain(|source| source.rows.iter().any(Option::is_some));
        self.sources.push_back(Source { rows: ids, output });
        while self.carry == Carry::DraftProbs
            && self.sources.len() > 1
            && self.sources.iter().map(|s| s.rows.len()).sum::<usize>() > self.max_rows
        {
            self.sources.pop_front();
        }
    }

    fn check(&self, rt: &mut dyn RuntimeBridge, tensor: &TensorHandle, rows: usize) {
        let bytes = rt.tensor_num_elements(tensor) * rt.tensor_dtype(tensor).size_bytes();
        assert_eq!(
            bytes,
            rows * self.row_bytes,
            "a step's carried output holds a whole row per batch row"
        );
    }
}

/// Graph output `name`'s integers, copied to the host.
fn read_i64s(rt: &mut dyn RuntimeBridge, output: &mut TensorMapHandle, name: &str) -> Vec<i64> {
    let tensor = rt.get_tensor_from_map(output, name);
    assert!(!tensor.is_null(), "the forward returned no {name}");
    let host = rt.copy_tensor_to_host(&tensor);
    assert!(!host.is_null(), "{name} did not copy to the host");
    let n = rt.tensor_num_elements(&host);
    // SAFETY: the host copy holds `n` elements of its dtype and outlives
    // the slices read from it.
    let data = unsafe { rt.tensor_data(&host) };
    assert!(!data.is_null(), "{name}'s host copy holds no data");
    #[allow(clippy::cast_ptr_alignment)]
    match rt.tensor_dtype(&host) {
        Dtype::Int64 => unsafe { std::slice::from_raw_parts(data.cast::<i64>(), n) }.to_vec(),
        Dtype::Int32 => unsafe { std::slice::from_raw_parts(data.cast::<i32>(), n) }
            .iter()
            .map(|&v| i64::from(v))
            .collect(),
        Dtype::Uint32 => unsafe { std::slice::from_raw_parts(data.cast::<u32>(), n) }
            .iter()
            .map(|&v| i64::from(v))
            .collect(),
        Dtype::Uint64 => unsafe { std::slice::from_raw_parts(data.cast::<u64>(), n) }
            .iter()
            .map(|&v| i64::try_from(v).unwrap_or(i64::MAX))
            .collect(),
        other => panic!("{name} is {other:?}, not integers"),
    }
}

/// Graph output `name`'s float32 confidence values, copied to the host and
/// chunked into per-row values exactly as the drafts chunk, so the rows
/// align with `next_draft_tokens` whatever the batch's padding.
fn read_f32_rows(
    rt: &mut dyn RuntimeBridge,
    output: &mut TensorMapHandle,
    name: &str,
    rows: usize,
    width: usize,
) -> DraftScoreRows {
    let tensor = rt.get_tensor_from_map(output, name);
    assert!(!tensor.is_null(), "the forward returned no {name}");
    let host = rt.copy_tensor_to_host(&tensor);
    assert!(!host.is_null(), "{name} did not copy to the host");
    let n = rt.tensor_num_elements(&host);
    assert_eq!(
        rt.tensor_dtype(&host),
        Dtype::Float32,
        "{name} is not the float32 confidence output"
    );
    assert!(
        n >= rows * width,
        "{name} holds {n} values, not the {rows}x{width} confidence output"
    );
    // SAFETY: the host copy holds `n` elements of its dtype and outlives
    // the slices read from it.
    let data = unsafe { rt.tensor_data(&host) };
    assert!(!data.is_null(), "{name}'s host copy holds no data");
    // SAFETY: the data region holds `n` float32 values; the byte-pointer cast
    // carries no alignment assumption.
    let bytes = unsafe { std::slice::from_raw_parts(data.cast::<u8>(), n * 4) };
    decode_f32_rows(bytes, rows, width)
}

/// Graph output `name`'s verified lengths, copied to the host: one int32
/// value per row.
fn read_lengths(
    rt: &mut dyn RuntimeBridge,
    output: &mut TensorMapHandle,
    name: &str,
    rows: usize,
) -> SmallVec<[u32; 32]> {
    let tensor = rt.get_tensor_from_map(output, name);
    assert!(!tensor.is_null(), "the forward returned no {name}");
    let host = rt.copy_tensor_to_host(&tensor);
    assert!(!host.is_null(), "{name} did not copy to the host");
    let n = rt.tensor_num_elements(&host);
    assert_eq!(
        rt.tensor_dtype(&host),
        Dtype::Int32,
        "{name} is not the int32 lengths output"
    );
    assert!(n >= rows, "{name} holds {n} values, not one per row");
    // SAFETY: the host copy holds `n` elements of its dtype and outlives
    // the slices read from it.
    let data = unsafe { rt.tensor_data(&host) };
    assert!(!data.is_null(), "{name}'s host copy holds no data");
    // SAFETY: the data region holds `n` int32 values; the byte-pointer
    // cast carries no alignment assumption.
    let bytes = unsafe { std::slice::from_raw_parts(data.cast::<u8>(), n * 4) };
    decode_u32_rows(bytes, rows)
}

/// Counts a finished step and records its committed verify.
fn record_step(metrics: &mut SpecMetrics, batch: &ReadyBatch, k: usize, num_accepted: &[u32]) {
    if !batch.is_prefill() {
        metrics.record_decode_batch();
    }
    if k > 0 {
        metrics.record_attempt();
        engine_rt::record_committed_verify(metrics, batch, num_accepted);
    }
}

#[cfg(test)]
mod tests {
    // Test fixtures cast small loop indices to f32 and compare exact float
    // literals they just set; neither is a real hazard here.
    #![allow(clippy::cast_precision_loss)]

    use std::sync::Arc;

    use engine_batch::Node;
    use engine_core::{ready_batch::SequenceInfo, watermark::dual_key};
    use engine_kv::{LayoutBounds, UnifiedKvCache};
    use engine_rt::kv_leaves::UnifiedKv;
    use smallvec::smallvec;

    use super::*;

    const ROW: usize = 8;

    fn decode(id: u64) -> SequenceInfo {
        SequenceInfo {
            id: RequestId(id),
            ..Default::default()
        }
    }

    fn prompt(id: u64) -> SequenceInfo {
        SequenceInfo {
            is_prefilling: true,
            ..decode(id)
        }
    }

    fn rows(ids: &[u64]) -> Vec<SequenceInfo> {
        ids.iter().map(|&id| decode(id)).collect()
    }

    /// The request of each row of a step, `None` for a padding row.
    fn row_ids(rows: &[SequenceInfo]) -> Vec<Option<RequestId>> {
        rows.iter()
            .map(|seq| (!seq.is_padding).then_some(seq.id))
            .collect()
    }

    fn output(id: u32) -> TensorHandle {
        TensorHandle::test_sentinel(id)
    }

    impl Carried {
        fn record(&mut self, rows: &[SequenceInfo], output: TensorHandle) {
            self.record_ids(row_ids(rows), output);
        }
    }

    /// The kept outputs' row ids, oldest first, by sentinel.
    fn kept(probs: &Carried) -> Vec<(usize, Vec<Option<u64>>)> {
        (probs.sources.iter())
            .map(|s| {
                (
                    s.output.as_ptr() as usize >> 3,
                    s.rows.iter().map(|r| r.map(|id| id.0)).collect(),
                )
            })
            .collect()
    }

    /// A verify step behind the step in flight that drafted for exactly its
    /// rows reads that step's output in place.
    #[test]
    fn a_step_of_the_same_rows_points_at_the_output_that_drafted_them() {
        let mut probs = Carried::draft_probs(ROW, 8, 0);
        probs.record(&rows(&[1, 2, 3]), output(1));
        assert_eq!(probs.plan(&rows(&[1, 2, 3]), ROW), Fill::Point(0));
        // Another order, or another row, copies instead.
        assert!(matches!(probs.plan(&rows(&[2, 1, 3]), ROW), Fill::Copy(_)));
        assert!(matches!(probs.plan(&rows(&[1, 2]), ROW), Fill::Copy(_)));
    }

    /// Once decode replays captured graphs, a step of the same rows copies
    /// its distributions: a replay reads the buffer its capture recorded.
    #[test]
    fn a_step_copies_its_distributions_once_decode_replays() {
        let mut probs = Carried::draft_probs(ROW, 8, 0);
        probs.replays = true;
        probs.record(&rows(&[1, 2, 3]), output(1));
        assert_eq!(
            probs.plan(&rows(&[1, 2, 3]), ROW),
            Fill::Copy(vec![(Some((0, 0)), 0, 3 * ROW)])
        );
    }

    /// A step that verifies fewer drafts than the graph proposes reads each
    /// row's prefix, never in place: one copy per row.
    #[test]
    fn a_narrower_step_copies_each_rows_prefix() {
        let mut probs = Carried::draft_probs(ROW, 8, 0);
        probs.record(&rows(&[1, 2, 3]), output(1));
        let half = ROW / 2;
        assert_eq!(
            probs.plan(&rows(&[1, 2, 3, 4]), half),
            Fill::Copy(vec![
                (Some((0, 0)), 0, half),
                (Some((0, ROW)), half, half),
                (Some((0, 2 * ROW)), 2 * half, half),
                (None, 3 * half, half),
            ])
        );
    }

    /// An input narrower than a kept row is filled with each row's prefix
    /// rather than refused.
    #[test]
    fn a_narrower_input_is_filled_with_each_rows_prefix() {
        let mut rt = engine_core::test_util::FakeBridge::new();
        rt.set_tensor_meta(
            9002,
            engine_core::test_util::FakeTensorMeta {
                dtype: Dtype::Uint8,
                num_elements: 3 * ROW / 2,
                data: Vec::new(),
            },
        );
        let mut probs = Carried::draft_probs(ROW, 8, 0);
        probs.record(&rows(&[1, 2, 3]), output(1));
        probs.restore_into(&mut rt, &rows(&[1, 2, 3]), Some(&output(9002)));
        let copies = rt.copy_tensor_range_calls();
        assert_eq!(
            (copies.iter())
                .map(|c| (c.dst_offset, c.src_offset, c.byte_len))
                .collect::<Vec<_>>(),
            [
                (0, 0, ROW / 2),
                (ROW / 2, ROW, ROW / 2),
                (ROW, 2 * ROW, ROW / 2)
            ]
        );
    }

    /// A step keeps a copy of its distributions, never its output, which can
    /// share an allocation with the step's other buffers or be rewritten by a
    /// replay; the copy holds the step's rows and nothing more.
    #[test]
    fn a_step_keeps_a_copy_of_its_distributions_not_its_output() {
        let mut rt = engine_core::test_util::FakeBridge::new();
        let mut probs = Carried::draft_probs(ROW, 8, 0);
        rt.set_tensor_meta(
            9001,
            engine_core::test_util::FakeTensorMeta {
                dtype: Dtype::Uint8,
                num_elements: 2 * ROW,
                data: Vec::new(),
            },
        );
        probs.keep(&mut rt, row_ids(&rows(&[1, 2])), &output(9001));
        let [source] = Vec::from(std::mem::take(&mut probs.sources))
            .try_into()
            .unwrap_or_else(|_| panic!("one kept copy"));
        assert_ne!(source.output.as_ptr(), output(9001).as_ptr());
        assert_eq!(source.rows, vec![Some(RequestId(1)), Some(RequestId(2))]);
        assert_eq!(rt.tensor_num_elements(&source.output), 2 * ROW);
        let copies = rt.copy_tensor_range_calls();
        assert_eq!(copies.len(), 1);
        assert_eq!(copies[0].src_id, Some(9001));
    }

    /// A context step of other rows, launched behind a verify step, keeps its
    /// own output beside the verify step's: the verify step behind it reads
    /// each row from the step that drafted it, never zeros for the rows the
    /// context step did not run.
    #[test]
    fn a_context_step_behind_a_verify_step_keeps_the_verify_steps_distributions() {
        let mut probs = Carried::draft_probs(ROW, 8, 0);
        probs.record(&rows(&[1, 2]), output(1));
        probs.record(&[prompt(5), prompt(6)], output(2));
        assert_eq!(
            kept(&probs),
            vec![(1, vec![Some(1), Some(2)]), (2, vec![Some(5), Some(6)])]
        );
        // Rows 1 and 2 from the verify step's output, row 5 (its prompt done)
        // from the context step's, row 7 (no output drafted it) zeroed.
        let plan = probs.plan(&rows(&[1, 2, 5, 7]), ROW);
        assert_eq!(
            plan,
            Fill::Copy(vec![
                (Some((0, 0)), 0, 2 * ROW),
                (Some((1, 0)), 2 * ROW, ROW),
                (None, 3 * ROW, ROW),
            ])
        );
    }

    /// A step's output takes over the rows it drafted for again, and an older
    /// output goes once it serves no row.
    #[test]
    fn a_newer_output_takes_over_its_rows_and_frees_an_unused_one() {
        let mut probs = Carried::draft_probs(ROW, 8, 0);
        probs.record(&rows(&[1, 2]), output(1));
        probs.record(&rows(&[3]), output(2));
        probs.record(&rows(&[2, 3]), output(3));
        assert_eq!(
            kept(&probs),
            vec![(1, vec![Some(1), None]), (3, vec![Some(2), Some(3)])]
        );
        probs.record(&rows(&[1]), output(4));
        assert_eq!(
            kept(&probs),
            vec![(3, vec![Some(2), Some(3)]), (4, vec![Some(1)])]
        );
    }

    /// A step on the chain of a graph that keeps a distribution per replica
    /// hands each store its replica's output and rows.
    #[test]
    fn a_chained_step_keeps_each_replicas_output_in_its_store() {
        let mut rt = engine_core::test_util::FakeBridge::new();
        for (id, rows) in [(1, 1), (2, 2)] {
            rt.set_tensor_meta(
                id,
                engine_core::test_util::FakeTensorMeta {
                    dtype: Dtype::Uint8,
                    num_elements: rows * ROW,
                    data: Vec::new(),
                },
            );
        }
        let mut spec = SpecDecoder::fake(3);
        spec.carried = (0..2)
            .map(|replica| {
                let mut probs = Carried::draft_probs(ROW, 8, replica);
                probs.replica = Some(replica);
                probs
            })
            .collect();
        let batch = ReadyBatch {
            sequences: rows(&[1, 2, 3]).into_iter().collect(),
            data_parallel_splits: [0, 1, 3].into_iter().collect(),
            ..ReadyBatch::default()
        };
        spec.keep_launched(&mut rt, &batch, vec![output(1), output(2)]);
        // Each store keeps a copy of its replica's output, for its rows.
        let rows_of = |probs: &Carried| -> Vec<Vec<Option<u64>>> {
            kept(probs).into_iter().map(|(_, rows)| rows).collect()
        };
        assert_eq!(rows_of(&spec.carried[0]), vec![vec![Some(1)]]);
        assert_eq!(rows_of(&spec.carried[1]), vec![vec![Some(2), Some(3)]]);
        let copies = rt.copy_tensor_range_calls();
        assert_eq!(
            copies.iter().map(|c| c.src_id).collect::<Vec<_>>(),
            [Some(1), Some(2)]
        );
    }

    /// While the dump is on, a chained step also hands over the graph's debug
    /// outputs, behind the stores', and no store keeps them.
    #[test]
    fn a_chained_step_hands_its_debug_outputs_to_the_dump() {
        let mut rt = engine_core::test_util::FakeBridge::new();
        for id in [1, 2] {
            rt.set_tensor_meta(
                id,
                engine_core::test_util::FakeTensorMeta {
                    dtype: Dtype::Uint8,
                    num_elements: 2 * ROW,
                    data: vec![0; 2 * ROW],
                },
            );
        }
        let path = std::env::temp_dir().join(format!("spec-debug-dump-{}", std::process::id()));
        let mut spec = SpecDecoder::fake_sampled(3, ROW);
        let stores = spec.context_outputs().carried;
        spec.debug = Some(DebugOutputs::fake(
            std::fs::File::create(&path).expect("create the dump"),
            &[("debug.x.0", "output9")],
        ));
        assert_eq!(
            spec.context_outputs().carried,
            [stores, vec!["output9".to_owned()]].concat()
        );
        let batch = ReadyBatch {
            sequences: rows(&[1, 2]).into_iter().collect(),
            ..ReadyBatch::default()
        };
        spec.keep_launched(&mut rt, &batch, vec![output(1), output(2)]);
        assert_eq!(
            kept(&spec.carried[0])
                .into_iter()
                .map(|(_, rows)| rows)
                .collect::<Vec<_>>(),
            [vec![Some(1), Some(2)]]
        );
        let dump = std::fs::read(&path).expect("read the dump");
        assert!(dump.starts_with(br#"{"batch":0,"splits":[0,2],"requests":[1,2],"#));
        std::fs::remove_file(&path).expect("remove the dump");
    }

    /// The kept outputs never hold more rows than the widest step, the bound
    /// the KV memory plan counts: past it the oldest goes, and its rows read
    /// zeros.
    #[test]
    fn the_kept_outputs_hold_at_most_the_widest_steps_rows() {
        let mut probs = Carried::draft_probs(ROW, 4, 0);
        probs.record(&rows(&[1, 2, 3]), output(1));
        probs.record(&rows(&[4, 5]), output(2));
        assert_eq!(kept(&probs), vec![(2, vec![Some(4), Some(5)])]);
        assert_eq!(
            probs.plan(&rows(&[1, 4]), ROW),
            Fill::Copy(vec![(None, 0, ROW), (Some((0, 0)), ROW, ROW)])
        );
    }

    /// A watermark store of `ROW`-byte rows, at most 4 to a step.
    fn watermark_store() -> Carried {
        let layout = CarriedLayout {
            carry: Carry::Watermark,
            slot: 0,
            row_bytes: ROW,
            max_rows: 4,
            device: 0,
        };
        Carried::new(layout, "next_watermark_state")
    }

    /// Request `id`'s decode row under the watermark, starting its state
    /// with `start` or, when `None`, continuing it.
    fn watermarked(id: u64, start: Option<dual_key::Start>) -> SequenceInfo {
        let row = dual_key::Row {
            marker: None,
            start,
        };
        SequenceInfo {
            watermark: Some(Arc::new(RowWatermark::DualKey(row))),
            ..decode(id)
        }
    }

    /// A watermark's state stays while its request is seated, past the
    /// widest step's rows, and only a row that continues it reads it.
    #[test]
    fn a_watermark_store_keeps_each_seated_requests_state() {
        let mut state = watermark_store();
        state.record(&rows(&[1, 2, 3]), output(1));
        state.record(&rows(&[4, 5]), output(2));
        let both = vec![
            (1, vec![Some(1), Some(2), Some(3)]),
            (2, vec![Some(4), Some(5)]),
        ];
        assert_eq!(kept(&state), both);
        let seated = |ids: &[u64]| ids.iter().map(|&id| RequestId(id)).collect::<Vec<_>>();
        state.keep_seated(&seated(&[1, 3, 4, 5]));
        assert_eq!(kept(&state)[0], (1, vec![Some(1), None, Some(3)]));
        state.keep_seated(&seated(&[4, 5]));
        assert_eq!(kept(&state), vec![(2, vec![Some(4), Some(5)])]);
        let step = [
            watermarked(4, None),
            watermarked(5, Some(dual_key::Start::Waiting)),
            decode(6),
        ];
        assert_eq!(
            state.plan(&step, ROW),
            Fill::Copy(vec![(Some((0, 0)), 0, ROW), (None, ROW, 2 * ROW)])
        );
    }

    /// A row that starts a binomial state over reads the state its profile
    /// built on the host, queued after the zero fill; a dual-key start and a
    /// padding row read zeros, and a continuing row its kept copy.
    #[test]
    fn a_starting_binomial_row_reads_its_initial_state() {
        use engine_core::{
            Request,
            watermark::{
                WatermarkSession,
                binomial::{Config, Dims},
            },
        };
        let dims = Dims {
            window: 4,
            capacity: 8,
        };
        let row = dims.slot_words() * 4;
        let width = i64::try_from(row).unwrap();
        let session = WatermarkSession::Binomial(Config::new(dims).session([
            1,
            1,
            1,
            0,
            0x104,
            4,
            u64::MAX,
            u64::MAX,
        ]));
        // A restart: sampled output already marked contexts to rebuild.
        let binomial = |id, start| SequenceInfo {
            watermark: Some(Arc::new(session.row(
                &Request {
                    prompt_tokens: [1, 2, 3].into_iter().collect(),
                    generated_tokens: [4, 5, 6, 7, 8, 9].into_iter().collect(),
                    sampling: engine_core::SamplerConfig {
                        temperature: 1.0,
                        top_k: 8,
                        ..Default::default()
                    },
                    ..Default::default()
                },
                start,
            ))),
            ..decode(id)
        };
        let mut rt = engine_core::test_util::FakeBridge::new().with_deferred_copies();
        let kept = rt.alloc_zeroed_gpu_tensor_on("kept", &[1, width], Dtype::Uint8, 0);
        let (root, _) = rt.view_root(&kept).unwrap();
        rt.write_device_bytes_id(root, 0, &vec![7; row]);
        let mut state = Carried::new(
            CarriedLayout {
                carry: Carry::Watermark,
                slot: 0,
                row_bytes: row,
                max_rows: 4,
                device: 0,
            },
            "next_watermark_state",
        );
        state.record(&[binomial(9, false)], kept);
        let padded = SequenceInfo {
            is_padding: true,
            ..binomial(4, true)
        };
        let step = [
            binomial(1, true),
            watermarked(2, Some(dual_key::Start::Waiting)),
            padded,
            binomial(9, false),
        ];
        let input = rt.alloc_zeroed_gpu_tensor_on("input", &[4, width], Dtype::Uint8, 0);
        rt.copy_to_tensor(&input, &vec![0xAA; 4 * row]);
        state.restore_into(&mut rt, &step, Some(&input));
        rt.drain_all();
        let bytes = rt.device_bytes(&input);
        let initial = (step[0].watermark.as_deref())
            .and_then(RowWatermark::initial_state)
            .unwrap();
        let mut expected = vec![0u8; row];
        for segment in initial {
            expected[segment.offset..][..segment.bytes.len()].copy_from_slice(&segment.bytes);
        }
        assert!(initial.len() > 1, "a restart uploads its index too");
        assert_eq!(&bytes[..row], &expected[..]);
        assert!(bytes[row..3 * row].iter().all(|&b| b == 0));
        assert!(bytes[3 * row..].iter().all(|&b| b == 7));
    }

    /// A row that continues a state no kept copy holds would watermark from
    /// a lost history, so it stops the engine rather than reading zeros.
    #[test]
    #[should_panic(expected = "continues a watermark state no kept copy holds")]
    fn a_continuing_row_needs_its_kept_state() {
        let state = watermark_store();
        let _ = state.plan(&[watermarked(7, None)], ROW);
    }

    /// A per-replica store holds its replica's rows of the batch; a store of
    /// the whole batch holds every row.
    #[test]
    fn a_per_replica_store_holds_its_replicas_rows() {
        let mut probs = Carried::draft_probs(ROW, 8, 0);
        assert_eq!(probs.rows(&[0, 2, 5], 5), 0..5);
        probs.replica = Some(1);
        assert_eq!(probs.rows(&[0, 2, 5], 5), 2..5);
        assert_eq!(probs.rows(&[], 5), 0..0);
        // An unsplit batch belongs to the first replica.
        probs.replica = Some(0);
        assert_eq!(probs.rows(&[], 5), 0..5);
    }

    /// A prompt row and a padding row read zeros, whatever is kept for them.
    #[test]
    fn prompt_and_padding_rows_read_zeros() {
        let mut probs = Carried::draft_probs(ROW, 8, 0);
        probs.record(&rows(&[1, 2]), output(1));
        let padding = SequenceInfo {
            is_padding: true,
            ..decode(2)
        };
        assert_eq!(
            probs.plan(&[prompt(1), padding], ROW),
            Fill::Copy(vec![(None, 0, 2 * ROW)])
        );
    }

    fn row(id: u64, is_prefilling: bool) -> SequenceInfo {
        SequenceInfo {
            id: RequestId(id),
            active_tokens: smallvec![1],
            is_prefilling,
            ..Default::default()
        }
    }

    fn batch(plan: SpecStepPlan, rows: &[(u64, bool)]) -> ReadyBatch {
        let mut batch = ReadyBatch {
            spec_plan: plan,
            ..Default::default()
        };
        for (id, is_prefilling) in rows {
            batch.sequences.push(row(*id, *is_prefilling));
        }
        batch
    }

    #[test]
    fn a_mixed_verify_step_counts_only_its_decode_rows() {
        let mut metrics = SpecMetrics::default();
        let mixed = batch(
            SpecStepPlan::Verify { k: 3 },
            &[(1, false), (2, false), (3, true)],
        );
        record_step(&mut metrics, &mixed, 3, &[2, 3, 0]);
        assert_eq!(metrics.decode_batches, 1);
        assert_eq!(metrics.attempted_batches, 1);
        assert_eq!(metrics.committed_batches, 1);
        assert_eq!(metrics.committed_rows, 2, "the prompt row is left out");
        assert_eq!(metrics.accepted_draft_tokens, 5);
        assert_eq!(metrics.mixed_verify_batches, 1);
    }

    #[test]
    fn a_prefill_only_context_step_records_nothing() {
        let mut metrics = SpecMetrics::default();
        let context = batch(SpecStepPlan::Context, &[(1, true), (2, true)]);
        record_step(&mut metrics, &context, 0, &[0, 0]);
        assert_eq!(metrics.decode_batches, 0);
        assert_eq!(metrics.attempted_batches, 0);
        assert_eq!(metrics.committed_batches, 0);
        assert_eq!(metrics.committed_rows, 0);
        assert_eq!(metrics.accepted_draft_tokens, 0);
        assert_eq!(metrics.mixed_verify_batches, 0);
    }

    #[test]
    fn a_mixed_context_step_without_mixed_verify_is_a_decode_batch() {
        let mut metrics = SpecMetrics::default();
        let mixed = batch(SpecStepPlan::Context, &[(1, false), (2, true)]);
        record_step(&mut metrics, &mixed, 0, &[0, 0]);
        assert_eq!(metrics.decode_batches, 1);
        assert_eq!(metrics.attempted_batches, 0);
        assert_eq!(metrics.committed_batches, 0);
        assert_eq!(metrics.committed_rows, 0);
        assert_eq!(metrics.accepted_draft_tokens, 0);
        assert_eq!(metrics.mixed_verify_batches, 0);
    }

    #[test]
    fn a_decode_only_verify_step_counts_every_row() {
        let mut metrics = SpecMetrics::default();
        let decode = batch(SpecStepPlan::Verify { k: 3 }, &[(1, false), (2, false)]);
        record_step(&mut metrics, &decode, 3, &[1, 2]);
        assert_eq!(metrics.decode_batches, 1);
        assert_eq!(metrics.attempted_batches, 1);
        assert_eq!(metrics.committed_batches, 1);
        assert_eq!(metrics.committed_rows, 2);
        assert_eq!(metrics.accepted_draft_tokens, 3);
        assert_eq!(metrics.mixed_verify_batches, 0);
    }

    use engine_core::{
        pipeline_artifact::{
            ARTIFACT_FILE, GraphRole, METADATA_FILE, PipelineArtifact, test_support,
        },
        test_util::{FakeBridge, FakeTensorMeta},
    };

    use crate::artifact::decoder_plan::Resources;

    /// Writes a spec artifact whose `spec_decoder` graph names `outputs` —
    /// the three every fused spec graph returns, plus the confidence
    /// outputs a score-on export adds — and returns the loaded artifact
    /// with its planned decoder.
    fn spec_plan(outputs: &[&str]) -> (PipelineArtifact, DecoderPlan) {
        spec_plan_accepting("greedy", outputs)
    }

    /// [`spec_plan`] with the artifact's acceptance mode: a stochastic
    /// export is the one that serves sampled rows.
    fn spec_plan_accepting(acceptance: &str, outputs: &[&str]) -> (PipelineArtifact, DecoderPlan) {
        let mut engine = test_support::engine_config();
        engine["speculative"] = test_support::speculative(acceptance, "argmax");
        let dir = test_support::write_artifact(
            &test_support::temp_artifact("spec-decode-scores"),
            &[("spec_decoder", b"spec mef")],
            &serde_json::json!({
                "engine_config": engine,
                "batch_processor": {"dims": {"d0": 16}},
            }),
        );
        // `write_artifact`'s trees serve the plain decoder; the spec graph
        // takes the decoder call structure and the spec outputs tree.
        let path = dir.join(ARTIFACT_FILE);
        let raw = std::fs::read_to_string(&path).expect("read sections");
        let mut sections: serde_json::Value = serde_json::from_str(&raw).expect("parse sections");
        sections["model"]["spec_decoder"]["in_tree"] = serde_json::json!({
            "kind": "tuple", "children": [
                {"kind": "tuple", "children": [
                    {"kind": "ordered_dict", "keys": ["batch"], "children": [
                        {"kind": "node", "type": "ragged_batch",
                         "keys": ["tokens", "row_offsets", "return_n_logits"],
                         "children": [{"kind": "leaf"}, {"kind": "leaf"}, {"kind": "leaf"}]},
                    ]},
                ]},
                {"kind": "dict", "keys": [], "children": []},
            ],
        });
        // The planner requires every ragged_batch field the engine stages:
        // tokens int64, row_offsets uint32, and return_n_logits int64 rank-1
        // on the host.
        let mut count = test_support::layout("int64", 1, false);
        count["mesh"]["devices"] = serde_json::json!([{"type": "cpu", "id": 0}]);
        sections["model"]["spec_decoder"]["in_layouts"] = serde_json::Value::Array(vec![
            test_support::layout("int64", 1, false),
            test_support::layout("uint32", 1, false),
            count,
        ]);
        let leaves: Vec<_> = outputs
            .iter()
            .map(|_| serde_json::json!({"kind": "leaf"}))
            .collect();
        sections["model"]["spec_decoder"]["out_tree"] = serde_json::json!({
            "kind": "node", "type": "decoder_outputs", "keys": ["spec"], "children": [
                {"kind": "node", "type": "spec_decode_outputs", "keys": outputs,
                 "children": leaves},
            ],
        });
        // One layout per declared output, at the ABI's dtype: the tokens
        // int64, the scores float32, the lengths int32.
        let out_layouts = outputs
            .iter()
            .map(|&name| {
                let dtype = match name {
                    "next_draft_scores" => "float32",
                    "verify_lengths" => "int32",
                    _ => "int64",
                };
                test_support::layout(dtype, 2, false)
            })
            .collect::<Vec<_>>();
        sections["model"]["spec_decoder"]["out_layouts"] = serde_json::Value::Array(out_layouts);
        std::fs::write(&path, sections.to_string()).expect("write sections");
        // `artifact.json` is hash-bound: refresh the metadata.
        let raw = std::fs::read_to_string(dir.join(METADATA_FILE)).expect("read metadata");
        let metadata: serde_json::Value = serde_json::from_str(&raw).expect("parse metadata");
        let names: Vec<String> = metadata["files"]
            .as_object()
            .expect("files object")
            .keys()
            .cloned()
            .collect();
        test_support::write_metadata(&dir, &names);

        let artifact = PipelineArtifact::load(&dir).expect("load the spec artifact");
        let graph = artifact
            .graph(GraphRole::SpecDecoder)
            .expect("the spec graph");
        let inputs = graph
            .input_tree()
            .expect("build the input tree")
            .expect("a named input tree");
        let plan = DecoderPlan::new(
            &inputs,
            graph.output_tree().expect("build the output tree").as_ref(),
            &artifact.dims,
            &Resources {
                data_parallel_degree: 1,
                n_devices: 1,
                compute: engine_batch::Compute::Gpus,
            },
        )
        .expect("plan the spec decoder");
        (artifact, plan)
    }

    /// A decode batch of `rows` rows verifying `k` drafts each.
    fn verify_batch(rows: usize, k: usize) -> ReadyBatch {
        let mut batch = ReadyBatch {
            sequences: (1..=rows)
                .map(|i| SequenceInfo {
                    id: RequestId(u64::try_from(i).expect("id fits")),
                    ..SequenceInfo::default()
                })
                .collect(),
            ..ReadyBatch::default()
        };
        batch.spec_plan = SpecStepPlan::Verify { k };
        batch.spec_draft_tokens = Some(
            (0..rows)
                .map(|row| {
                    (0..k)
                        .map(|pos| i64::try_from(row * 10 + pos).expect("token fits"))
                        .collect()
                })
                .collect(),
        );
        batch
    }

    /// Scripts one graph output: the name the output map answers to, and
    /// the tensor's metadata and bytes.
    fn script(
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

    /// Scripts the fused graph's outputs for `rows` rows at draft width
    /// `width`: the three every spec graph returns. Every value names its
    /// row, so a readback's row order is readable from what survives it.
    fn script_outputs(rt: &mut FakeBridge, rows: usize, width: usize) {
        let i64s = |values: &[i64]| {
            values
                .iter()
                .flat_map(|v| v.to_ne_bytes())
                .collect::<Vec<_>>()
        };
        let i32s = |values: &[i64]| {
            values
                .iter()
                .flat_map(|v| i32::try_from(*v).expect("an i32 token").to_ne_bytes())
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
                    .map(|row| 100 + i64::try_from(row).expect("row fits"))
                    .collect::<Vec<_>>(),
            ),
        );
        let drafts: Vec<i64> = (0..rows * width)
            .map(|i| i64::try_from(i).expect("draft fits"))
            .collect();
        script(
            rt,
            "output2",
            9003,
            Dtype::Int32,
            vec![rows_i64, width_i64],
            i32s(&drafts),
        );
    }

    /// Scripts the confidence outputs a per-row verify graph returns for
    /// `rows` rows at draft width `width`: the next drafts' per-position
    /// scores and each row's verified length. Every value names its row,
    /// so a readback's row order is readable from what survives it.
    fn script_confidence_outputs(rt: &mut FakeBridge, rows: usize, width: usize) {
        let rows_i64 = i64::try_from(rows).expect("rows fit");
        let width_i64 = i64::try_from(width).expect("width fits");
        let scores: Vec<f32> = (0..rows)
            .flat_map(|row| (0..width).map(move |pos| row as f32 + pos as f32 / 10.0))
            .collect();
        let f32s = |values: &[f32]| {
            values
                .iter()
                .flat_map(|v| v.to_ne_bytes())
                .collect::<Vec<_>>()
        };
        script(
            rt,
            "output3",
            9004,
            Dtype::Float32,
            vec![rows_i64, width_i64],
            f32s(&scores),
        );
        // One length per row, each inside `0..=width` and at least the
        // accepted count every row scripts.
        let lengths: Vec<i32> = (0..rows)
            .map(|row| i32::try_from(row % width.max(1) + 1).expect("length fits"))
            .collect();
        let i32s = |values: &[i32]| {
            values
                .iter()
                .flat_map(|v| v.to_ne_bytes())
                .collect::<Vec<_>>()
        };
        script(
            rt,
            "output4",
            9005,
            Dtype::Int32,
            vec![rows_i64],
            i32s(&lengths),
        );
    }

    /// A plan naming no confidence output reads none: a score-free
    /// artifact's steps read the three outputs alone.
    #[test]
    fn a_score_free_plan_reads_no_confidence_output() {
        let (artifact, plan) = spec_plan(&["num_accepted", "next_tokens", "next_draft_tokens"]);
        let mut decoder =
            SpecDecoder::new(artifact.decoder(), &plan).expect("the score-free plan builds");
        let mut rt = FakeBridge::new();
        let batch = verify_batch(2, 3);
        script_outputs(&mut rt, 2, 3);
        let mut output = TensorMapHandle::default();
        let result = decoder.finish(&mut rt, &mut output, batch);
        assert!(result.spec_next_draft_scores.is_none());
    }

    /// The outputs a per-row verify graph declares, for the crafted tests.
    const PER_ROW: [&str; 5] = [
        "num_accepted",
        "next_tokens",
        "next_draft_tokens",
        "next_draft_scores",
        "verify_lengths",
    ];

    /// A graph that names the confidence outputs reads them: a verify
    /// step's scores and lengths reach the result through `commit`,
    /// row-aligned with the drafts the same step read.
    #[test]
    fn a_graph_that_names_its_confidence_outputs_reads_them_back() {
        let (artifact, plan) = spec_plan(&PER_ROW);
        let mut decoder =
            SpecDecoder::new(artifact.decoder(), &plan).expect("the per-row plan builds");
        let mut rt = FakeBridge::new();
        let batch = verify_batch(2, 3);
        script_outputs(&mut rt, 2, 3);
        script_confidence_outputs(&mut rt, 2, 3);
        let mut output = TensorMapHandle::default();
        let result = decoder.finish(&mut rt, &mut output, batch);
        let scores = result
            .spec_next_draft_scores
            .expect("the graph names the scores");
        assert_eq!(scores[0].as_slice(), &[0.0, 0.1, 0.2]);
        assert_eq!(scores[1].as_slice(), &[1.0, 1.1, 1.2]);
        assert_eq!(
            result.spec_verify_lengths.as_deref(),
            Some(&[1_u32, 2][..]),
            "the lengths read one value per row"
        );
        // The scores chunk at the drafts' width, so each row aligns with
        // the drafts the same row read.
        assert_eq!(
            result.spec_next_draft_tokens.as_deref(),
            Some(&[smallvec![0, 1, 2], smallvec![3, 4, 5]][..])
        );
    }

    /// A graph that names no confidence output stays head-off on both:
    /// the scores and the lengths, parity with every graph today.
    #[test]
    fn a_graph_that_names_no_confidence_output_stays_head_off() {
        let (artifact, plan) = spec_plan(&["num_accepted", "next_tokens", "next_draft_tokens"]);
        let mut decoder =
            SpecDecoder::new(artifact.decoder(), &plan).expect("the score-free plan builds");
        let mut rt = FakeBridge::new();
        let batch = verify_batch(2, 3);
        script_outputs(&mut rt, 2, 3);
        let mut output = TensorMapHandle::default();
        let result = decoder.finish(&mut rt, &mut output, batch);
        assert!(result.spec_next_draft_scores.is_none());
        assert!(result.spec_verify_lengths.is_none());
    }

    /// A padded step's confidence outputs slice to its real rows exactly
    /// as its drafts do: the readback reads the launched rows and the
    /// unpadding picks the real rows out, so a pad row's values never
    /// reach the result.
    #[test]
    fn a_padded_steps_confidence_outputs_slice_to_its_real_rows() {
        let (artifact, plan) = spec_plan(&PER_ROW);
        let mut decoder =
            SpecDecoder::new(artifact.decoder(), &plan).expect("the per-row plan builds");
        let mut rt = FakeBridge::new();
        let batch = verify_batch(2, 3);
        // Four launched rows, the real two at 0 and 2; padding at 1 and 3.
        script_outputs(&mut rt, 4, 3);
        script_confidence_outputs(&mut rt, 4, 3);
        let mut output = TensorMapHandle::default();
        let result = decoder.finish_padded(&mut rt, &mut output, batch, &[0, 2], 4);
        let scores = result
            .spec_next_draft_scores
            .expect("the graph names the scores");
        assert_eq!(scores[0].as_slice(), &[0.0, 0.1, 0.2]);
        assert_eq!(scores[1].as_slice(), &[2.0, 2.1, 2.2]);
        assert_eq!(
            result.spec_verify_lengths.as_deref(),
            Some(&[1_u32, 3][..]),
            "the lengths slice with the same rows the drafts do"
        );
    }

    /// A step off the chain finds the dump's tensors in its own output, and
    /// a padded one names its real rows where they launched.
    #[test]
    fn a_padded_step_reads_its_debug_outputs_for_the_dump() {
        let (artifact, plan) = spec_plan(&PER_ROW);
        let mut decoder =
            SpecDecoder::new(artifact.decoder(), &plan).expect("the per-row plan builds");
        let path = std::env::temp_dir().join(format!("spec-debug-read-{}", std::process::id()));
        decoder.debug = Some(DebugOutputs::fake(
            std::fs::File::create(&path).expect("create the dump"),
            &[("debug.x.0", "output9")],
        ));
        let mut rt = FakeBridge::new();
        script_outputs(&mut rt, 4, 3);
        script_confidence_outputs(&mut rt, 4, 3);
        let bytes = vec![5, 6, 7, 8];
        script(&mut rt, "output9", 9010, Dtype::Uint8, vec![4], bytes);
        let mut output = TensorMapHandle::default();
        decoder.finish_padded(&mut rt, &mut output, verify_batch(2, 3), &[0, 2], 4);
        let dump = std::fs::read(&path).expect("read the dump");
        assert!(dump.starts_with(br#"{"batch":0,"splits":[0,4],"requests":[1,null,2,null],"#));
        assert!(dump.ends_with(&[b'\n', 5, 6, 7, 8]));
        std::fs::remove_file(&path).expect("remove the dump");
    }

    /// A context step reads the scores its drafts carry but no lengths: it
    /// verified nothing, so the registry reads no lengths whatever the
    /// graph wrote.
    #[test]
    fn a_context_step_reads_scores_but_no_lengths() {
        let (artifact, plan) = spec_plan(&PER_ROW);
        let mut decoder =
            SpecDecoder::new(artifact.decoder(), &plan).expect("the per-row plan builds");
        let mut rt = FakeBridge::new();
        let mut batch = verify_batch(2, 0);
        batch.spec_plan = SpecStepPlan::Context;
        script_outputs(&mut rt, 2, 3);
        script_confidence_outputs(&mut rt, 2, 3);
        let mut output = TensorMapHandle::default();
        let result = decoder.finish(&mut rt, &mut output, batch);
        let scores = result
            .spec_next_draft_scores
            .expect("the graph names the scores");
        assert_eq!(scores[0].as_slice(), &[0.0, 0.1, 0.2]);
        assert_eq!(scores[1].as_slice(), &[1.0, 1.1, 1.2]);
        assert!(
            result.spec_verify_lengths.is_none(),
            "a context step verified nothing, so it reads no lengths"
        );
    }

    /// The `spec_decode` group of the 3.1 fixture's per-row verify tree: the
    /// drafts and each row's sampling inputs, then the score pair a per-row
    /// verify ranks its rows by. The fixture's drafts are
    /// `[batch_size, num_steps]`; the plan helper bounds no `num_steps`, so
    /// the drafts sit at the static width the scores declare.
    fn per_row_spec_group() -> serde_json::Value {
        serde_json::json!({"name": "spec", "kind": "spec_decode", "children": [
            {"name": "draft_tokens", "dtype": "int64", "shape": ["batch_size", 4], "device": "gpu:0"},
            {"name": "seed", "dtype": "uint64", "shape": ["batch_size"], "device": "gpu:0"},
            {"name": "temperature", "dtype": "float32", "shape": ["batch_size"], "device": "gpu:0"},
            {"name": "top_k", "dtype": "int64", "shape": ["batch_size"], "device": "gpu:0"},
            {"name": "max_k", "dtype": "int64", "shape": [], "device": "cpu:0"},
            {"name": "top_p", "dtype": "float32", "shape": ["batch_size"], "device": "gpu:0"},
            {"name": "min_top_p", "dtype": "float32", "shape": [], "device": "cpu:0"},
            {"name": "draft_scores", "dtype": "float32", "shape": ["batch_size", 4], "device": "gpu:0"},
            {"name": "draft_score_coeffs", "dtype": "float32", "shape": [5], "device": "gpu:0"},
        ]})
    }

    /// The `spec_decode_outputs` tree a per-row verify graph returns, one
    /// leaf per `outputs` at the ABI's dtypes: the counts and lengths int32,
    /// the scores float32, the tokens int64. The fixture's per-position
    /// outputs are `[batch_size, num_steps]`; the drafts sit at the static
    /// width the scores declare, as above.
    fn per_row_output_tree(outputs: &[&str]) -> Node {
        let children: Vec<serde_json::Value> = outputs
            .iter()
            .map(|&name| {
                let (dtype, shape) = match name {
                    "num_accepted" | "verify_lengths" => {
                        ("int32", serde_json::json!(["batch_size"]))
                    }
                    "next_tokens" => ("int64", serde_json::json!(["batch_size"])),
                    "next_draft_tokens" => ("int64", serde_json::json!(["batch_size", 4])),
                    "next_draft_scores" => ("float32", serde_json::json!(["batch_size", 4])),
                    other => panic!("the ABI names no spec output {other}"),
                };
                serde_json::json!({"name": name, "dtype": dtype, "shape": shape, "device": "gpu:0"})
            })
            .collect();
        serde_json::from_value(serde_json::json!([
            {"name": "spec", "kind": "spec_decode_outputs", "children": children},
        ]))
        .expect("the per-row output tree")
    }

    /// A per-row verify graph's fixture: an artifact whose `spec_decoder`
    /// serves an argmax proposal over no cache — the staging tests build
    /// their batches by hand, so the plan declares no KV group to feed —
    /// planned over the 3.1 fixture's input group and its `outputs` tree.
    fn per_row_fixture(outputs: &[&str]) -> (PipelineArtifact, DecoderPlan) {
        let mut engine = test_support::engine_config();
        engine["speculative"] = test_support::speculative("greedy", "argmax");
        let dir = test_support::write_artifact(
            &test_support::temp_artifact("per-row-staging"),
            &[("spec_decoder", b"spec mef")],
            &serde_json::json!({
                "engine_config": engine,
                "kv_cache": {"page_size": 128, "caches": []},
            }),
        );
        let artifact = PipelineArtifact::load(&dir).expect("load the per-row artifact");
        let inputs: Node = serde_json::from_value(serde_json::json!([per_row_spec_group()]))
            .expect("the per-row input tree");
        let dims = [("batch_size".to_owned(), 16_i64)].into();
        let plan = DecoderPlan::new(
            &inputs,
            Some(&per_row_output_tree(outputs)),
            &dims,
            &Resources {
                data_parallel_degree: 1,
                n_devices: 1,
                compute: engine_batch::Compute::Gpus,
            },
        )
        .expect("plan the per-row decoder");
        (artifact, plan)
    }

    /// The batches a per-row verify graph's score inputs take, one row per
    /// case of the parameterized staging test: the serve batch and the
    /// mixed batch carry the scheduler's carrier, and the null batches —
    /// the boot's capture probe, the cost sweep's claimed rows — carry
    /// none, staging the zeroed synthesis the capture path pins.
    enum ScoreCarrierCase {
        /// A decode-only verify batch: every row's scores are the previous
        /// step's readback.
        ServeBatch,
        /// A mixed batch: the row the previous step scored none carries the
        /// scheduler's lowest-bound fill, never zeros.
        MixedBatch,
        /// The boot's null probe: a capture warmup's batch — zero drafts on
        /// the null page, no score carrier — whose staging synthesizes the
        /// zeros a per-row graph's score inputs take.
        NullProbe,
        /// The cost sweep's claimed rows: the measurement closure replays
        /// captured graphs on null pages, and its batches carry no carrier
        /// either — the replays stage through the same zeroed path.
        SweepBatch,
    }

    impl ScoreCarrierCase {
        /// The case's two-row batch, and the flat scores and the
        /// coefficients its carrier holds — or, for the null batches that
        /// carry none, the zeros its staging synthesizes at the declared
        /// width, the registry's `zeroed_scores`.
        fn batch(self) -> (ReadyBatch, Vec<f32>, Vec<f32>) {
            // The scheduler's fill for an unscored row: its lowest bound, past which the
            // logistic saturates.
            use engine_sched::spec_calibrator::SCORE_LIMIT;
            // The null batches (capture probe, sweep claims) carry no score carrier: zeros
            // as `zeroed_scores` gives, shaped `[rows, width]` and `[width + 1]`.
            if matches!(self, Self::NullProbe | Self::SweepBatch) {
                let mut batch = ReadyBatch {
                    spec_plan: SpecStepPlan::Verify { k: 4 },
                    ..ReadyBatch::default()
                };
                for id in 1..=2 {
                    batch.sequences.push(decode(id));
                }
                let drafts: SmallVec<[SmallVec<[i64; 4]>; 32]> =
                    smallvec![smallvec![0; 4], smallvec![0; 4]];
                batch
                    .set_spec_draft_tokens(drafts, 4)
                    .expect("the drafts fit the batch");
                return (batch, vec![0.0; 8], vec![0.0; 5]);
            }
            let (second, second_is_prefilling) = match self {
                Self::ServeBatch => (vec![10.0, 11.0, 12.0, 13.0], false),
                Self::MixedBatch => (vec![-SCORE_LIMIT; 4], true),
                // The null batches returned above: they carry no carrier.
                Self::NullProbe | Self::SweepBatch => {
                    unreachable!("the null batches carry no scheduler carrier")
                }
            };
            let scores = [vec![0.0, 1.0, 2.0, 3.0], second];
            let coeffs = vec![0.5, 1.0, 2.0, 3.0, 4.0];
            let mut batch = ReadyBatch {
                spec_plan: SpecStepPlan::Verify { k: 4 },
                ..ReadyBatch::default()
            };
            for (id, is_prefilling) in [(1_u64, false), (2, second_is_prefilling)] {
                batch.sequences.push(SequenceInfo {
                    id: RequestId(id),
                    is_prefilling,
                    ..SequenceInfo::default()
                });
            }
            let drafts: SmallVec<[SmallVec<[i64; 4]>; 32]> = (0..2)
                .map(|row| (0..4).map(|pos| 1000 + row * 10 + pos).collect())
                .collect();
            batch
                .set_spec_draft_tokens(drafts, 4)
                .expect("the drafts fit the batch");
            let rows: DraftScoreRows = scores.iter().map(|row| SmallVec::from_slice(row)).collect();
            batch
                .set_spec_per_row_verify(rows, 4, SmallVec::from_slice(&coeffs))
                .expect("the carrier fits the batch");
            (batch, scores.concat(), coeffs)
        }
    }

    /// The score inputs a per-row verify graph declares stage the carrier
    /// the scheduler carries beside the drafts — the previous step's
    /// readback scores and the calibrator's coefficients — over the zeros a
    /// carrier-less step staged, and a mixed batch's fill rows stage filled,
    /// never zeroed. The null batches — the boot's capture probe, the cost
    /// sweep's claimed rows — carry no carrier: their staging synthesizes
    /// the same zeros at the declared width, byte-golden against the
    /// registry's `zeroed_scores`. The registry's restage-over-zeros test
    /// is the template for the overwrite assert.
    #[test]
    fn a_per_row_verify_stages_its_carrier_into_the_score_inputs() {
        let f32s = |values: &[f32]| {
            values
                .iter()
                .flat_map(|v| v.to_ne_bytes())
                .collect::<Vec<u8>>()
        };
        for case in [
            ScoreCarrierCase::ServeBatch,
            ScoreCarrierCase::MixedBatch,
            ScoreCarrierCase::NullProbe,
            ScoreCarrierCase::SweepBatch,
        ] {
            let (artifact, plan) = per_row_fixture(&PER_ROW);
            // The graph names the output its staged scores read back from,
            // so its decoder builds.
            SpecDecoder::new(artifact.decoder(), &plan).expect("the per-row plan builds");
            let cache = UnifiedKvCache::from_layout(
                &artifact.kv_cache,
                &LayoutBounds {
                    n_devices: 1,
                    data_parallel_degree: 1,
                    max_seq_len: 512,
                    max_batch_size: 16,
                    prefix_caching: false,
                    image_row_bytes: None,
                    draft_query_len: 0,
                },
                256 << 20,
            )
            .expect("layout");
            let mut rt = FakeBridge::new();
            cache.allocate(&mut rt).expect("arena");
            let kv = UnifiedKv::new(cache);
            let mut set =
                PlannedInputSet::new(8, 0, &plan, &mut rt, &kv, None, false).expect("set");

            // A carrier-less step — a context step, a warmup — stages zeros
            // at the width the graph declares.
            let mut warmup = ReadyBatch {
                spec_plan: SpecStepPlan::Context,
                ..ReadyBatch::default()
            };
            for id in 1..=2 {
                warmup.sequences.push(decode(id));
            }
            set.update(&mut rt, &warmup);
            let scores = set
                .score_input_id(&mut rt, Field::DraftScores, 0)
                .expect("the graph declares the scores");
            let coeffs = set
                .score_input_id(&mut rt, Field::DraftScoreCoeffs, 0)
                .expect("the graph declares the coefficients");
            assert_eq!(rt.device_bytes_id(scores), f32s(&[0.0; 8]));
            assert_eq!(rt.device_bytes_id(coeffs), f32s(&[0.0; 5]));

            // The carrier's scores restage over the warmup's zeros.
            let (batch, scores_golden, coeffs_golden) = case.batch();
            set.update(&mut rt, &batch);
            let scores = set
                .score_input_id(&mut rt, Field::DraftScores, 0)
                .expect("the graph declares the scores");
            let coeffs = set
                .score_input_id(&mut rt, Field::DraftScoreCoeffs, 0)
                .expect("the graph declares the coefficients");
            assert_eq!(rt.device_bytes_id(scores), f32s(&scores_golden));
            assert_eq!(rt.device_bytes_id(coeffs), f32s(&coeffs_golden));
        }
    }

    /// A graph that takes the previous step's draft scores names the output
    /// it reads them back from: one that declares the score inputs without
    /// that output refuses at staging.
    #[test]
    fn a_graph_declaring_lengths_without_scores_refuses_at_staging() {
        let (artifact, plan) = per_row_fixture(&[
            "num_accepted",
            "next_tokens",
            "next_draft_tokens",
            "verify_lengths",
        ]);
        let refusal = SpecDecoder::new(artifact.decoder(), &plan)
            .err()
            .expect("a graph that scatters no scores cannot serve the ones it reads");
        assert!(
            refusal.contains("next_draft_scores"),
            "the refusal names the output the scores it stages read back from: {refusal}"
        );
    }
}
