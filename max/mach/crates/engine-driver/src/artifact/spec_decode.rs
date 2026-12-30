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
//! A fused speculative-decoding graph's steps: the outputs it names, and how
//! they become each row's committed tokens.

use std::sync::Once;

use engine_batch::Field;
use engine_core::{
    Dtype, ExecutionResult, ReadyBatch, RuntimeBridge, SampledToken, SamplerCapabilities,
    SequenceInfo, SpecMetricsSnapshot, TensorHandle, TensorMapHandle, phase, phase::Phase,
    pipeline_artifact::ArtifactDecoder, ready_batch::SpecStepPlan,
};
use engine_rt::{
    spec_runtime::{decode_f32_rows, decode_u32_rows},
    step_chain::ContextOutputs,
};
use engine_spec_step::{DraftScoreRows, SpecMetrics, SpecStepOutputs, assemble_committed_tokens};
use smallvec::SmallVec;
use tracing::warn;

use crate::artifact::{debug_outputs::DebugOutputs, decoder_plan::DecoderPlan};

/// The fused speculative-decoding graph's outputs, named as the runtime names
/// graph outputs, and what a step reads of them.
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
    /// A graph that names no output a step reads.
    pub(crate) fn new(decoder: ArtifactDecoder<'_>, plan: &DecoderPlan) -> Result<Self, String> {
        let name = |field: Field| {
            plan.output_name(field)
                .ok_or_else(|| format!("its spec_decoder graph names no {field} output"))
        };
        let speculative =
            (decoder.speculative()).expect("a spec_decoder serves a speculative export");
        let width = speculative.num_speculative_tokens;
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
            debug: DebugOutputs::from_env(plan)?,
            metrics: SpecMetrics::default(),
        })
    }

    /// Dumps `tensors`, the debug outputs a step of `batch` launched on the
    /// context chain returned, while the dump is on.
    pub(crate) fn dump_launched(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        batch: &ReadyBatch,
        tensors: &[TensorHandle],
    ) {
        if let Some(debug) = &mut self.debug {
            debug.write(rt, batch, None, batch.batch_size(), tensors);
        }
    }

    /// The tokens the step committed for each row of `batch`, the drafts it
    /// accepted and the token after them, and the drafts it proposed for the
    /// next step. A spec boot has no other forward, so a step whose outputs
    /// do not read back is fatal.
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
    /// [0, 2, 3] with a pad at row 1). Outputs must use this mapping;
    /// truncating to the total real-row count loses rows.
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
    /// its outputs, everything a served step does before it commits. The
    /// boot sweep times exactly this, so its window covers what a served
    /// step pays; the values it returns are the sweep's to discard.
    pub(crate) fn readback(
        &self,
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
        match real_rows {
            Some(rows) => engine_rt::dp_spec::real_spec_outputs(&outputs, rows),
            None => outputs,
        }
    }

    /// Commits a step's outputs: a synchronous step's from [`Self::finish`],
    /// or a context step's that the chain's retire read.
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
        warn_penalties(&batch.sequences);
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
            debug: (self.debug.iter())
                .flat_map(DebugOutputs::names)
                .map(|&name| name.to_owned())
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
            debug: None,
            metrics: SpecMetrics::default(),
        }
    }

    /// Turns the dump on, into `debug`.
    #[cfg(test)]
    pub(crate) fn dump_to(&mut self, debug: DebugOutputs) {
        self.debug = Some(debug);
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
/// fused graph has no penalty inputs; a `DSpark` drafter's admission refuses
/// the row instead ([`engine_core::config::SpecCapabilities::penalty_rows`]).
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

    use engine_batch::Node;
    use engine_core::RequestId;
    use engine_kv::{LayoutBounds, UnifiedKvCache};
    use engine_rt::kv_leaves::UnifiedKv;
    use smallvec::smallvec;

    use super::*;

    fn decode(id: u64) -> SequenceInfo {
        SequenceInfo {
            id: RequestId(id),
            ..Default::default()
        }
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

    use crate::artifact::{decoder_plan::Resources, planned_input_set::PlannedInputSet};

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

    /// The chain takes the dump's tensors by the names the step's context
    /// outputs give, and the dump writes what it hands back.
    #[test]
    fn a_chained_step_hands_its_debug_outputs_to_the_dump() {
        let path = std::env::temp_dir().join(format!("spec-debug-dump-{}", std::process::id()));
        let mut spec = SpecDecoder::fake(3);
        assert!(spec.context_outputs().debug.is_empty(), "the dump is off");
        spec.debug = Some(DebugOutputs::fake(
            std::fs::File::create(&path).expect("create the dump"),
            &[("debug.x.0", "output9")],
        ));
        assert_eq!(spec.context_outputs().debug, ["output9"]);
        let mut rt = FakeBridge::new();
        let bytes = vec![5, 6, 7, 8];
        script(&mut rt, "output9", 9010, Dtype::Uint8, vec![4], bytes);
        spec.dump_launched(
            &mut rt,
            &verify_batch(2, 3),
            &[TensorHandle::test_sentinel(9010)],
        );
        let dump = std::fs::read(&path).expect("read the dump");
        assert!(dump.starts_with(br#"{"batch":0,"splits":[0,2],"requests":[1,2],"#));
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
