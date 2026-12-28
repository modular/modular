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
//! The decoder's planned inputs and outputs, checked against what the engine
//! stages into them. See `max/mach/docs/batch-processor.md`.
//!
//! [`engine_batch::plan()`] resolves a pipeline artifact's tree into slots
//! without knowing the model. A leaf the engine cannot feed fails the load,
//! naming the leaf, rather than reaching a forward. The KV cache laid out from
//! the artifact's KV layout feeds every `paged_kv` and `recurrent_state` input
//! itself, so the plan leaves them to it.

use std::collections::{BTreeMap, BTreeSet};

use engine_batch::{Binding, Device, Dim, Field, Kind, Node, Slot};
use engine_core::{
    DeclaredTensor, Dtype, LOOKBACK_DEPTH,
    mixed_step_split::MIXED_STEP_SPLIT_SIZE,
    ready_batch::LogitRows,
    tree_signature::check_leaves,
    watermark::{WatermarkLayout, WatermarkProfileId},
};

/// The devices the engine runs a decoder on, which the plan checks each leaf
/// against.
#[derive(Clone, Copy, Debug)]
pub struct Resources {
    /// Attention replicas.
    pub data_parallel_degree: usize,
    pub n_devices: usize,
    /// Where the graph computes.
    pub compute: engine_batch::Compute,
}

/// A decoder graph's inputs and outputs, in slot order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DecoderPlan {
    pub inputs: Vec<Slot>,
    /// Empty when the artifact records no output tree for the decoder.
    pub outputs: Vec<Slot>,
    /// The leaf shapes the graph declares, by input slot.
    pub shapes: Vec<Vec<Dim>>,
    /// Profile-specific bindings, checked before allocating any state.
    pub watermark: Option<WatermarkLayout>,
    /// The trees the plan came from, kept to check against the compiled graph.
    input_tree: Node,
    output_tree: Option<Node>,
    /// The rows the artifact declares its head gathers; `None` only on a
    /// graph that takes no `logit_rows` input.
    pub(crate) row_kind: Option<LogitRows>,
}

impl DecoderPlan {
    /// Plans `inputs` (and `outputs`, if recorded) and checks the plan against
    /// what the engine allocates for it, for a decoder without a watermark or
    /// gathered logit rows.
    ///
    /// # Errors
    /// As [`Self::gathering`] with no recorded row kind.
    pub fn new(
        inputs: &Node,
        output_tree: Option<&Node>,
        dims: &BTreeMap<String, i64>,
        resources: &Resources,
    ) -> Result<Self, String> {
        Self::gathering(inputs, output_tree, dims, resources, None)
    }

    /// [`Self::new`] for a graph whose head gathers the `row_kind` rows its
    /// artifact records.
    ///
    /// # Errors
    /// A message naming the leaf the engine cannot feed, or the first leaf
    /// whose declared shape or dtype disagrees with the model, or a
    /// `logit_rows` input with no recorded kind.
    pub fn gathering(
        inputs: &Node,
        output_tree: Option<&Node>,
        dims: &BTreeMap<String, i64>,
        resources: &Resources,
        row_kind: Option<LogitRows>,
    ) -> Result<Self, String> {
        Self::plan(inputs, output_tree, dims, resources, row_kind, None)
    }

    /// [`Self::new`] for a decoder with its recorded `row_kind` and `watermark`.
    ///
    /// # Errors
    /// As [`Self::gathering`], or the decoder's watermark inputs disagree with
    /// the recorded profile.
    pub(crate) fn plan(
        inputs: &Node,
        output_tree: Option<&Node>,
        dims: &BTreeMap<String, i64>,
        resources: &Resources,
        row_kind: Option<LogitRows>,
        watermark: Option<WatermarkProfileId>,
    ) -> Result<Self, String> {
        let mut slots =
            engine_batch::plan_on(inputs, dims, resources.compute).map_err(|e| e.to_string())?;
        let outputs = match output_tree {
            Some(node) => {
                engine_batch::plan_outputs_on(node, resources.compute).map_err(|e| e.to_string())?
            }
            None => Vec::new(),
        };
        let shapes: Vec<_> = engine_batch::tree::leaves(inputs)
            .into_iter()
            .map(|(_, t)| t.shape.clone())
            .collect();
        let plan = Self {
            watermark: WatermarkLayout::from_inputs(
                &mut slots,
                &shapes,
                dims,
                resources.data_parallel_degree,
                resources.n_devices,
                watermark,
            )?,
            inputs: slots,
            outputs,
            shapes,
            input_tree: inputs.clone(),
            output_tree: output_tree.cloned(),
            row_kind,
        };
        plan.check(resources)?;
        if row_kind.is_none() && plan.input(Field::LogitRows).is_some() {
            return Err(
                "the graph gathers logit rows, but the artifact records no logit_row_kind".into(),
            );
        }
        Ok(plan)
    }

    /// The device a per-device slot belongs to: its position in the group's
    /// device list, which is the accelerator it feeds even when the leaf
    /// itself lives on the host. A workspace buffer is on the device it
    /// declares, since a decoder may declare several per device, and so is a
    /// device batch-context leaf, a draft distributions or watermark input,
    /// whose list position is its replica rather than a device, and a pipeline
    /// stage's boundary input, whose list position is its order in the
    /// hand-off. A host batch-context leaf (`length`, `total_length`) is
    /// listed per device, so its position is its device.
    #[must_use]
    pub fn device_of(slot: &Slot) -> usize {
        let declared = match slot.kind {
            Kind::EpPayload | Kind::DecoderScratch | Kind::StageBoundary | Kind::Watermark => true,
            Kind::BatchContext => matches!(slot.device, Device::Gpu(_)),
            _ => slot.field == Field::DraftProbs,
        };
        match (slot.index.first(), slot.device) {
            (Some(&d), _) if !declared => d,
            (_, Device::Gpu(d)) => d as usize,
            _ => 0,
        }
    }

    /// The most tokens one step may carry: the artifact's bound on the token
    /// slot. `None` when the decoder has no token slot.
    #[must_use]
    pub fn max_step_tokens(&self) -> Option<usize> {
        let slot = &self.inputs[self.input(Field::Tokens)?];
        let max = slot.max_shape.as_ref()?.first()?;
        usize::try_from(*max).ok()
    }

    /// Sizes every input sharing a step-row dimension for the scheduler's
    /// limit. Per-row verify can add a logits slot to each merged row span.
    pub fn widen_step_tokens(&mut self, tokens: usize, per_row_verify: bool) -> bool {
        let Ok(tokens) = i64::try_from(tokens) else {
            return false;
        };
        let token_dim =
            self.input(Field::Tokens)
                .and_then(|slot| match self.shapes[slot].first() {
                    Some(Dim::Symbolic(dim)) => Some(dim),
                    _ => None,
                });
        let mut merged_dims = BTreeSet::new();
        if per_row_verify {
            for (input, shape) in self.inputs.iter().zip(&self.shapes) {
                let dim = match input.field {
                    Field::MergedRows
                    | Field::ImageTokenMask
                    | Field::ReplayRowIndices
                    | Field::ReplayLongest => shape.first(),
                    Field::PositionIds => shape.get(1),
                    _ => None,
                };
                if let Some(Dim::Symbolic(name)) = dim {
                    merged_dims.insert(name);
                }
            }
        } else if token_dim.is_none() {
            return false;
        }

        let mut widened = false;
        for (input, shape) in self.inputs.iter_mut().zip(&self.shapes) {
            let Some(max) = input.max_shape.as_mut() else {
                continue;
            };
            for (bound, dim) in max.iter_mut().zip(shape) {
                if let Dim::Symbolic(name) = dim
                    && *bound < tokens
                    && (token_dim == Some(name) || (per_row_verify && merged_dims.contains(name)))
                {
                    *bound = tokens;
                    widened = true;
                }
            }
        }
        widened
    }

    /// Checks the artifact's trees against the compiled graph's declared
    /// inputs and outputs: their counts, and each leaf's dtype, device, rank
    /// and static dims. A symbolic dim in a tree must be dynamic in the MEF.
    ///
    /// # Errors
    /// A message naming the first leaf whose declaration disagrees with the
    /// graph it will feed, or the count that differs.
    pub fn check_signature(
        &self,
        inputs: &[DeclaredTensor],
        outputs: &[DeclaredTensor],
    ) -> Result<(), String> {
        check_leaves(
            "input",
            &engine_batch::tree::leaves(&self.input_tree),
            inputs,
        )?;
        if let Some(tree) = &self.output_tree {
            check_leaves("output", &engine_batch::tree::leaves(tree), outputs)?;
        }
        Ok(())
    }

    /// How many predecessors per row the lookback inputs declare, the static
    /// width of their `[rows, depth]` shape; 0 without one.
    ///
    /// # Errors
    /// The lookback tokens and their mask declare different depths, or a
    /// lookback mask or source comes without the tokens: the scheduler builds
    /// its lookback rows only for a decoder that takes the tokens.
    pub fn lookback_depth(&self) -> Result<usize, String> {
        let depth = |field| (self.input(field)).and_then(|slot| lookback_width(&self.shapes[slot]));
        let Some(tokens) = depth(Field::LookbackTokens) else {
            return match [Field::LookbackMask, Field::LookbackSource]
                .into_iter()
                .find(|&field| self.input(field).is_some())
            {
                Some(field) => Err(format!(
                    "{field} needs a {} input, whose rows it reads",
                    Field::LookbackTokens
                )),
                None => Ok(0),
            };
        };
        match depth(Field::LookbackMask) {
            Some(mask) if mask != tokens => Err(format!(
                "{} declares a lookback of {tokens}, {} one of {mask}",
                Field::LookbackTokens,
                Field::LookbackMask
            )),
            _ => Ok(tokens),
        }
    }

    /// The slot of `field`, the first one in slot order.
    #[must_use]
    pub fn input(&self, field: Field) -> Option<usize> {
        self.inputs.iter().position(|s| s.field == field)
    }

    /// The size in bytes of input `slot`, when every dim of its leaf is static.
    #[must_use]
    pub fn static_bytes(&self, slot: usize) -> Option<u64> {
        let elements = self.shapes[slot].iter().try_fold(1u64, |n, d| match d {
            Dim::Static(d) => u64::try_from(*d).ok().map(|d| n * d),
            Dim::Symbolic(_) => None,
        })?;
        let dtype = Dtype::from_max_name(&self.inputs[slot].dtype)?;
        Some(elements * dtype.size_bytes() as u64)
    }

    /// The output slot of `field`, the first one in output order.
    #[must_use]
    pub fn output(&self, field: Field) -> Option<usize> {
        self.outputs.iter().position(|s| s.field == field)
    }

    /// The runtime names of every output of `field`, in output order: one per
    /// data-parallel replica for a per-replica output.
    #[must_use]
    pub fn output_names(&self, field: Field) -> Vec<&'static str> {
        (self.outputs.iter().enumerate())
            .filter(|(_, slot)| slot.field == field)
            .filter_map(|(i, _)| OUTPUT_NAMES.get(i).copied())
            .collect()
    }

    /// The rank the graph declares for its output of `field`, or `None` when
    /// the graph names no such output.
    #[must_use]
    pub fn output_rank(&self, field: Field) -> Option<usize> {
        let slot = self.output(field)?;
        let tree = self.output_tree.as_ref()?;
        // Output slots are planned one per leaf, in leaf order.
        engine_batch::tree::leaves(tree)
            .get(slot)
            .map(|(_, tensor)| tensor.shape.len())
    }

    /// The slot of the logits the sampler reads, or `None` when the graph
    /// names no logits output. A legacy graph that returns both reads its
    /// last-token logits.
    #[must_use]
    pub fn logits_slot(&self) -> Option<usize> {
        self.output(Field::NextTokenLogits)
            .or_else(|| self.output(Field::Logits))
    }

    /// The runtime name of the forward's logits output, `output{slot}`, or
    /// `None` when the graph names no logits output.
    #[must_use]
    pub fn logits_output(&self) -> Option<&'static str> {
        self.logits_slot()
            .and_then(|i| OUTPUT_NAMES.get(i).copied())
    }

    /// The forward's output of `field`, named as the runtime names graph
    /// outputs, or `None` when the graph names no such output.
    #[must_use]
    pub fn output_name(&self, field: Field) -> Option<&'static str> {
        self.output(field)
            .and_then(|i| OUTPUT_NAMES.get(i).copied())
    }

    fn check(&self, model: &Resources) -> Result<(), String> {
        for (slot, shape) in self.inputs.iter().zip(&self.shapes) {
            check_leaf(slot, shape, model)?;
        }
        if let Some(i) = self.logits_slot()
            && i >= OUTPUT_NAMES.len()
        {
            return Err(format!(
                "{}: the engine names the first {} graph outputs, not output {i}",
                self.outputs[i].path,
                OUTPUT_NAMES.len()
            ));
        }
        Ok(())
    }
}

/// Checks one input leaf against what the engine stages into it, so a
/// mismatch fails the load instead of the first forward.
fn check_leaf(slot: &Slot, shape: &[Dim], model: &Resources) -> Result<(), String> {
    let n_devices = model.n_devices;
    let fail = |why: String| Err(format!("{}: {why}", slot.path));
    if let Device::Gpu(d) = slot.device
        && d as usize >= n_devices
    {
        return fail(format!(
            "lives on gpu:{d}, but the engine runs {n_devices} devices"
        ));
    }
    let Some(dtype) = Dtype::from_max_name(&slot.dtype) else {
        return fail(format!(
            "dtype {} is not one the engine can allocate",
            slot.dtype
        ));
    };
    if matches!(slot.kind, Kind::PagedKv | Kind::RecurrentState) {
        return Ok(());
    }
    if let Some(want) = staged_dtype(slot.field)
        && dtype != want
        && narrow_dtype(slot.field) != Some(dtype)
    {
        let want = match narrow_dtype(slot.field) {
            Some(narrow) => format!("{want:?} or {narrow:?}"),
            None => format!("{want:?}"),
        };
        return fail(format!("declares {dtype:?}, the engine stages {want}"));
    }
    match slot.field {
        // One bound per replica, then the batch's rows.
        Field::DataParallelSplits if !fits(shape, &[model.data_parallel_degree.max(1) + 1]) => {
            return fail(format!(
                "declares {}, the engine stages a row bound per attention replica, then the \
                 batch's rows ({} in all)",
                show(shape),
                model.data_parallel_degree.max(1) + 1
            ));
        }
        Field::LookbackTokens | Field::LookbackMask
            if !matches!(lookback_width(shape), Some(1..=LOOKBACK_DEPTH)) =>
        {
            return fail(format!(
                "declares {}, the engine stages each row's newest predecessors, \
                 [rows, depth] with a static depth of 1 to {LOOKBACK_DEPTH}",
                show(shape)
            ));
        }
        Field::MixedStepSplit if !fits(shape, &[MIXED_STEP_SPLIT_SIZE]) => {
            return fail(format!(
                "declares {}, the engine stages a {MIXED_STEP_SPLIT_SIZE}-slot split record",
                show(shape)
            ));
        }
        _ => {}
    }
    let is_static = shape.iter().all(|d| matches!(d, Dim::Static(_)));
    if slot.binding == Binding::Persistent && slot.kind == Kind::TpSignals && !is_static {
        return fail("a signal buffer needs a static size".into());
    }
    if slot.kind == Kind::DecoderScratch && !is_static {
        return fail("a workspace buffer needs a static size".into());
    }
    // The engine wraps each region as the bytes the group allocated on the
    // device the region's list position names.
    if slot.kind == Kind::CollectiveRegions {
        let device = DecoderPlan::device_of(slot);
        if dtype != Dtype::Uint8 || shape.len() != 1 {
            return fail(format!(
                "declares {dtype:?} {}, a collective region is rank-1 uint8 bytes",
                show(shape)
            ));
        }
        if slot.device != Device::Gpu(u32::try_from(device).unwrap_or(u32::MAX)) {
            return fail(format!(
                "lives on {:?}, but it is device {device}'s region",
                slot.device
            ));
        }
    }
    Ok(())
}

/// How the runtime names a compiled graph's outputs in its output map.
const OUTPUT_NAMES: [&str; 32] = [
    "output0", "output1", "output2", "output3", "output4", "output5", "output6", "output7",
    "output8", "output9", "output10", "output11", "output12", "output13", "output14", "output15",
    "output16", "output17", "output18", "output19", "output20", "output21", "output22", "output23",
    "output24", "output25", "output26", "output27", "output28", "output29", "output30", "output31",
];

/// The static depth of a `[rows, depth]` lookback shape.
fn lookback_width(shape: &[Dim]) -> Option<usize> {
    match shape {
        [_, Dim::Static(width)] => usize::try_from(*width).ok(),
        _ => None,
    }
}

/// Whether `staged` fits `shape`: the same rank, and every static dim equal.
fn fits(shape: &[Dim], staged: &[usize]) -> bool {
    shape.len() == staged.len()
        && shape.iter().zip(staged).all(|(d, &s)| match d {
            Dim::Static(n) => usize::try_from(*n) == Ok(s),
            Dim::Symbolic(_) => true,
        })
}

/// The narrower dtype a per-step `field` may declare instead of
/// [`staged_dtype`], for a device without 64-bit integers or bools. Token ids
/// narrow to int32 and the thinking flags are one byte either way.
fn narrow_dtype(field: Field) -> Option<Dtype> {
    match field {
        Field::Tokens | Field::DraftTokens => Some(Dtype::Int32),
        Field::InThinkingPhase => Some(Dtype::Uint8),
        _ => None,
    }
}

/// The dtype [`crate::artifact::planned_input_set`] stages for a per-step `field`, or
/// `None` for one bound from a resource the engine owns.
#[must_use]
#[allow(clippy::too_many_lines)] // Keep the staging decision exhaustive over Field.
pub fn staged_dtype(field: Field) -> Option<Dtype> {
    Some(match field {
        Field::Tokens
        | Field::ReturnNLogits
        | Field::DataParallelSplits
        | Field::PositionIds
        | Field::PageStride
        | Field::ScalesPageStride
        | Field::AttentionDispatchMetadata
        | Field::DraftAttentionDispatchMetadata
        | Field::MlaNumPartitions
        | Field::DraftMlaNumPartitions
        | Field::DraftTokens
        | Field::TopK
        | Field::MaxK
        | Field::WaitPayload
        | Field::LookbackTokens
        | Field::LookbackSource => Dtype::Int64,
        Field::Temperature
        | Field::TopP
        | Field::MinTopP
        | Field::DraftProbs
        | Field::DraftScores
        | Field::DraftScoreCoeffs => Dtype::Float32,
        Field::InThinkingPhase => Dtype::Bool,
        Field::RowOffsets
        | Field::HostRowOffsets
        | Field::CacheLengths
        | Field::LookupTable
        | Field::ScalesLookupTable
        | Field::MaxPromptLength
        | Field::MaxCacheLength
        | Field::MixedStepSplit
        | Field::LiveRowIds
        | Field::CheckpointRowIds
        | Field::TotalLength
        | Field::ReplayOffsets
        | Field::HiSparseHotTable => Dtype::Uint32,
        Field::ImageTokenIndices
        | Field::Length
        | Field::PinnedBitmask
        | Field::DeviceBitmaskScratch
        | Field::WindowStart
        | Field::WriteFloor
        | Field::ReplaySkip
        | Field::ReplayRowIndices
        | Field::LogitRows
        | Field::CheckpointTokens
        | Field::HiSparseHostTable => Dtype::Int32,
        Field::WindowRows
        | Field::LookbackMask
        | Field::ImageTokenMask
        | Field::MergedRows
        | Field::ReplayLongest => Dtype::Uint8,
        Field::ImageEmbeddings => Dtype::Bfloat16,
        Field::Seed | Field::SendBufPtrs | Field::RecvBufPtrs | Field::RecvCountPtrs => {
            Dtype::Uint64
        }
        Field::Signal
        | Field::CollectiveRegionData
        | Field::CollectiveRegionSignal
        | Field::CollectiveRegionTcm
        | Field::KvBlocks
        | Field::KvScales
        | Field::Pool
        | Field::ScratchBuffer
        | Field::StaticBuffer
        | Field::HiSparseHostMirror
        | Field::AtomicCounters
        | Field::EplbExpertLoad
        | Field::NextTokenLogits
        | Field::Logits
        | Field::LogitOffsets
        | Field::LastHiddenState
        | Field::LastHiddenStatePerDevice
        | Field::AllHiddenStates
        | Field::AllNormalizedHiddenStates
        | Field::SelectedLayerHiddenStates
        | Field::HiddenStateTap
        | Field::StageBoundaryOutputs
        | Field::StageBoundaryInputs
        | Field::ConvStates
        | Field::SparseIndexRows
        | Field::VisionRow
        | Field::VisionSegment
        | Field::VisionRowIndex
        | Field::VisionSelfIndex
        | Field::VisionHostMax
        | Field::VisionEmbeddings
        | Field::ItemPositionIds
        | Field::PositionAdvance
        | Field::NumAccepted
        | Field::NextTokens
        | Field::NextDraftTokens
        | Field::NextDraftScores
        | Field::VerifyLengths
        | Field::NextDraftProbs
        | Field::NextWatermarkState
        | Field::DebugOutput
        | Field::BlockDiffusionTokens
        | Field::BlockDiffusionRowOffsets
        | Field::BlockDiffusionScLogits
        | Field::BlockDiffusionScEnabled
        | Field::BlockDiffusionTemperature
        | Field::WatermarkInput => return None,
    })
}

fn show(shape: &[Dim]) -> String {
    format!(
        "[{}]",
        shape
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join(", ")
    )
}

#[cfg(test)]
mod tests {
    use engine_core::DeclaredDevice;

    use super::*;

    fn one_gpu() -> Resources {
        Resources {
            data_parallel_degree: 1,
            n_devices: 1,
            compute: engine_batch::Compute::Gpus,
        }
    }

    fn llama_plan(outputs: serde_json::Value) -> DecoderPlan {
        let inputs: Node = serde_json::from_value(serde_json::json!([
            {"name": "batch", "kind": "ragged_batch", "children": [
                {"name": "tokens", "dtype": "int64", "shape": ["total_seq_len"], "device": "gpu:0"},
                {"name": "row_offsets", "dtype": "uint32", "shape": ["rows"], "device": "gpu:0"},
                {"name": "logit_rows", "dtype": "int32", "shape": ["logit_rows"], "device": "cpu:0"}
            ]}
        ]))
        .expect("inputs");
        let outputs: Node = serde_json::from_value(outputs).expect("outputs");
        let dims = BTreeMap::from([
            ("total_seq_len".to_string(), 8),
            ("rows".to_string(), 3),
            ("logit_rows".to_string(), 16),
        ]);
        DecoderPlan::gathering(
            &inputs,
            Some(&outputs),
            &dims,
            &one_gpu(),
            Some(LogitRows::Last),
        )
        .expect("plan")
    }

    const TAP: &str = "tap:layers=31:final_norm=1:rows=last:per_device=1";

    #[test]
    fn a_fused_spec_graph_feeds_its_int64_count() {
        let tree = |count: serde_json::Value| -> Node {
            serde_json::from_value(serde_json::json!([
                {"name": "batch", "kind": "ragged_batch", "children": [
                    {"name": "tokens", "dtype": "int64", "shape": ["total_seq_len"], "device": "gpu:0"},
                    {"name": "input_row_offsets", "dtype": "uint32", "shape": ["rows"], "device": "gpu:0"},
                    count
                ]}
            ]))
            .expect("inputs")
        };
        let dims = BTreeMap::from([
            ("total_seq_len".to_string(), 8),
            ("rows".to_string(), 3),
            ("return_n_logits".to_string(), 1),
            ("logit_rows".to_string(), 16),
        ]);
        let spec = tree(serde_json::json!(
            {"name": "return_n_logits", "dtype": "int64",
             "shape": ["return_n_logits"], "device": "cpu:0"}
        ));
        let plan = DecoderPlan::new(&spec, None, &dims, &one_gpu()).expect("the spec plan");
        assert_eq!(plan.input(Field::ReturnNLogits), Some(2));

        let decoder = tree(serde_json::json!(
            {"name": "logit_rows", "dtype": "int32",
             "shape": ["logit_rows"], "device": "gpu:0"}
        ));
        let plan = DecoderPlan::gathering(&decoder, None, &dims, &one_gpu(), Some(LogitRows::Last))
            .expect("the decoder plan");
        assert_eq!(plan.input(Field::LogitRows), Some(2));
        assert_eq!(staged_dtype(Field::LogitRows), Some(Dtype::Int32));
    }

    fn logits_after(leading: usize) -> serde_json::Value {
        let hidden: Vec<_> = (0..leading)
            .map(|_| serde_json::json!({"name": TAP, "dtype": "bfloat16", "shape": [4, 8], "device": "gpu:0"}))
            .collect();
        serde_json::json!([
            {"name": "logits", "kind": "logits", "children": [
                {"name": "logits", "dtype": "float32", "shape": [4, 16], "device": "gpu:0"}
            ]},
            {"name": "hidden_states", "kind": "hidden_states", "children": hidden}
        ])
    }

    /// The runtime names graph outputs positionally, in leaf order, so the
    /// sampler reads the logits under `output{slot}`, not the tree's leaf.
    #[test]
    fn the_logits_output_is_named_positionally() {
        assert_eq!(llama_plan(logits_after(0)).logits_output(), Some("output0"));
        let reordered = serde_json::json!([
            {"name": "hidden_states", "kind": "hidden_states", "children": [
                {"name": TAP, "dtype": "bfloat16", "shape": [4, 8], "device": "gpu:0"}
            ]},
            {"name": "logits", "kind": "logits", "children": [
                {"name": "logits", "dtype": "float32", "shape": [4, 16], "device": "gpu:0"}
            ]}
        ]);
        assert_eq!(llama_plan(reordered).logits_output(), Some("output1"));
    }

    /// A graph-API decoder takes `return_n_logits` and returns its last-token
    /// logits before its row logits, their offsets and a mode's hidden state;
    /// the sampler reads the last-token logits.
    #[test]
    fn a_legacy_decoder_samples_its_last_token_logits() {
        let inputs: Node = serde_json::from_value(serde_json::json!([
            {"name": "batch", "kind": "ragged_batch", "children": [
                {"name": "tokens", "dtype": "int64", "shape": ["total_seq_len"], "device": "gpu:0"},
                {"name": "input_row_offsets", "dtype": "uint32", "shape": ["rows"], "device": "gpu:0"},
                {"name": "return_n_logits", "dtype": "int64", "shape": [1], "device": "cpu:0"}
            ]}
        ]))
        .expect("inputs");
        let outputs: Node = serde_json::from_value(serde_json::json!([
            {"name": "logits", "kind": "logits", "children": [
                {"name": "next_token_logits", "dtype": "float32", "shape": [4, 16], "device": "gpu:0"},
                {"name": "logits", "dtype": "float32", "shape": [6, 16], "device": "gpu:0"},
                {"name": "logit_offsets", "dtype": "uint32", "shape": [5], "device": "gpu:0"}
            ]},
            {"name": "hidden_states", "kind": "hidden_states", "children": [
                {"name": "last", "dtype": "bfloat16", "shape": [4, 8], "device": "gpu:0"}
            ]}
        ]))
        .expect("outputs");
        let dims = BTreeMap::from([("total_seq_len".to_string(), 8), ("rows".to_string(), 3)]);
        let plan = DecoderPlan::new(&inputs, Some(&outputs), &dims, &one_gpu())
            .expect("a graph-API decoder plans");
        assert_eq!(plan.input(Field::ReturnNLogits), Some(2));
        assert_eq!(plan.logits_slot(), Some(0));
        assert_eq!(plan.logits_output(), Some("output0"));
        assert_eq!(plan.output(Field::LastHiddenState), Some(3));
    }

    #[test]
    fn a_tap_is_read_by_its_declaration() {
        let plan = llama_plan(logits_after(1));
        let tap = (plan.outputs.iter())
            .find(|slot| slot.field == Field::HiddenStateTap)
            .expect("the plan names the tap");
        assert_eq!(tap.name, TAP);
    }

    #[test]
    fn a_workspace_buffer_of_dynamic_size_fails_the_load() {
        let inputs: Node = serde_json::from_value(serde_json::json!([
            {"name": "batch", "kind": "ragged_batch", "children": [
                {"name": "tokens", "dtype": "int64", "shape": ["total_seq_len"], "device": "gpu:0"},
                {"name": "row_offsets", "dtype": "uint32", "shape": ["rows"], "device": "gpu:0"},
                {"name": "logit_rows", "dtype": "int32", "shape": ["logit_rows"], "device": "cpu:0"}
            ]},
            {"name": "scratch", "kind": "decoder_scratch", "children": [
                {"name": "buffers", "children": [
                    {"dtype": "float32", "shape": [2, "rows"], "device": "gpu:0"}
                ]}
            ]}
        ]))
        .expect("inputs");
        let dims = BTreeMap::from([
            ("total_seq_len".to_string(), 8),
            ("rows".to_string(), 3),
            ("logit_rows".to_string(), 16),
        ]);
        let err = DecoderPlan::new(&inputs, None, &dims, &one_gpu()).expect_err("a dynamic size");
        assert_eq!(
            err,
            "scratch.buffers.0: a workspace buffer needs a static size"
        );
    }

    /// A per-replica draft distributions or watermark input is indexed by its
    /// replica and lives on the device it declares, the replica's first.
    #[test]
    fn a_replicas_inputs_live_on_their_declared_device() {
        let slot = |kind: Kind, group: &str, field: Field| Slot {
            path: format!("{group}.{}.1", field.as_str()),
            kind,
            group: group.into(),
            group_path: group.into(),
            field,
            name: field.as_str().into(),
            index: vec![1],
            device: Device::Gpu(4),
            dtype: "float32".into(),
            binding: Binding::DeviceView,
            max_shape: None,
        };
        let draft_probs = slot(Kind::SpecDecode, "spec", Field::DraftProbs);
        assert_eq!(DecoderPlan::device_of(&draft_probs), 4);
        let watermark_input = slot(Kind::Watermark, "watermark", Field::WatermarkInput);
        assert_eq!(DecoderPlan::device_of(&watermark_input), 4);
    }

    /// A paged-KV leaf may declare `float16`: the check refuses a dtype the
    /// engine cannot allocate, and fp16 KV is one it can.
    #[test]
    fn a_paged_kv_leaf_may_declare_float16() {
        let slot = Slot {
            path: "kv.target.sliding_attention.kv_blocks".to_owned(),
            kind: Kind::PagedKv,
            group: "sliding_attention".to_owned(),
            group_path: "kv.target.sliding_attention".to_owned(),
            field: Field::KvBlocks,
            name: "kv_blocks".to_owned(),
            index: vec![0],
            device: Device::Gpu(0),
            dtype: "float16".to_owned(),
            binding: Binding::Persistent,
            max_shape: Some(vec![4, 128, 8, 128, 16, 256]),
        };
        assert_eq!(check_leaf(&slot, &[], &one_gpu()), Ok(()));
    }

    #[test]
    fn no_output_tree_leaves_the_sampler_probing() {
        let inputs: Node = Vec::new();
        let plan = DecoderPlan::new(&inputs, None, &BTreeMap::new(), &one_gpu()).expect("plan");
        assert_eq!(plan.logits_output(), None);
    }

    /// A declared tensor; a negative dim is dynamic.
    fn tensor(dtype: Dtype, shape: &[i64], device: DeclaredDevice) -> DeclaredTensor {
        DeclaredTensor {
            dtype,
            shape: Some(shape.iter().map(|&d| u64::try_from(d).ok()).collect()),
            device: Some(device),
        }
    }

    struct Signature {
        inputs: Vec<DeclaredTensor>,
        outputs: Vec<DeclaredTensor>,
    }

    /// The signature `llama_plan` compiles to: tokens, row offsets and the
    /// logit-rows buffer, and one logits output.
    fn compiled() -> Signature {
        let gpu = DeclaredDevice::Gpu(0);
        Signature {
            inputs: vec![
                tensor(Dtype::Int64, &[-1], gpu),
                tensor(Dtype::Uint32, &[-1], gpu),
                tensor(Dtype::Int32, &[-1], DeclaredDevice::Cpu),
            ],
            outputs: vec![tensor(Dtype::Float32, &[4, 16], gpu)],
        }
    }

    fn check(signature: &Signature) -> Result<(), String> {
        llama_plan(logits_after(0)).check_signature(&signature.inputs, &signature.outputs)
    }

    #[test]
    fn a_tree_that_matches_its_compiled_graph_is_confirmed() {
        assert_eq!(check(&compiled()), Ok(()));
    }

    #[test]
    fn a_leaf_the_graph_disagrees_with_is_named() {
        let mut dtype = compiled();
        dtype.inputs[1].dtype = Dtype::Int32;
        assert_eq!(
            check(&dtype),
            Err("batch.row_offsets: the tree declares uint32, the compiled graph Int32".into())
        );
        let mut device = compiled();
        device.inputs[0].device = Some(DeclaredDevice::Gpu(1));
        assert_eq!(
            check(&device),
            Err("batch.tokens: the tree declares gpu:0, the compiled graph gpu:1".into())
        );
        let mut fixed = compiled();
        fixed.inputs[0].shape = Some(vec![Some(8)]);
        assert!(
            check(&fixed)
                .unwrap_err()
                .starts_with("batch.tokens: the tree declares [total_seq_len]")
        );
        let mut fixed_rows = compiled();
        fixed_rows.inputs[2].shape = Some(vec![Some(16)]);
        assert!(
            check(&fixed_rows)
                .unwrap_err()
                .starts_with("batch.logit_rows: the tree declares [logit_rows]")
        );
    }

    #[test]
    fn a_different_leaf_count_is_refused() {
        let mut fewer = compiled();
        fewer.inputs.pop();
        assert!(
            check(&fewer)
                .unwrap_err()
                .contains("3 leaves but the compiled graph has 2 inputs")
        );
        let mut outputs = compiled();
        outputs.outputs.clear();
        assert!(
            check(&outputs)
                .unwrap_err()
                .contains("1 leaves but the compiled graph has 0 outputs")
        );
    }

    #[test]
    fn an_unplaced_tensor_matches_any_device() {
        let mut unplaced = compiled();
        unplaced.inputs[0].device = None;
        assert_eq!(check(&unplaced), Ok(()));
    }

    fn plan_batch(leaves: &serde_json::Value) -> Result<DecoderPlan, String> {
        let inputs: Node = serde_json::from_value(serde_json::json!([
            {"name": "batch", "kind": "ragged_batch", "children": leaves}
        ]))
        .expect("inputs");
        let dims = BTreeMap::from([
            ("total_seq_len".to_string(), 8),
            ("rows".to_string(), 3),
            ("logit_rows".to_string(), 16),
        ]);
        DecoderPlan::gathering(&inputs, None, &dims, &one_gpu(), Some(LogitRows::Last))
    }

    #[test]
    fn a_leaf_the_engine_stages_differently_is_refused() {
        let tokens = |dtype: &str| serde_json::json!({"name": "tokens", "dtype": dtype, "shape": ["total_seq_len"], "device": "gpu:0"});
        let rest = [
            serde_json::json!({"name": "row_offsets", "dtype": "uint32", "shape": ["rows"], "device": "gpu:0"}),
            serde_json::json!({"name": "logit_rows", "dtype": "int32", "shape": ["logit_rows"], "device": "cpu:0"}),
        ];
        let leaves = |first: serde_json::Value, extra: Option<serde_json::Value>| {
            serde_json::Value::Array(
                std::iter::once(first)
                    .chain(rest.iter().cloned())
                    .chain(extra)
                    .collect(),
            )
        };
        assert_eq!(
            plan_batch(&leaves(tokens("int16"), None)).unwrap_err(),
            "batch.tokens: declares Int16, the engine stages Int64 or Int32"
        );
        assert!(plan_batch(&leaves(tokens("int32"), None)).is_ok());
        let splits = |n: i64| {
            Some(
                serde_json::json!({"name": "data_parallel_splits", "dtype": "int64", "shape": [n], "device": "cpu:0"}),
            )
        };
        assert_eq!(
            plan_batch(&leaves(tokens("int64"), splits(3))).unwrap_err(),
            "batch.data_parallel_splits: declares [3], the engine stages a row bound per \
             attention replica, then the batch's rows (2 in all)"
        );
        assert!(plan_batch(&leaves(tokens("int64"), splits(2))).is_ok());
    }

    #[test]
    fn spec_inputs_take_narrow_tokens_and_byte_flags() {
        let spec = |drafts: &str, thinking: &str| {
            let leaf = |name: &str, dtype: &str, shape: serde_json::Value, device: &str| serde_json::json!({"name": name, "dtype": dtype, "shape": shape, "device": device});
            let inputs: Node = serde_json::from_value(serde_json::json!([
                {"name": "batch", "kind": "ragged_batch", "children": [
                    leaf("tokens", "int32", serde_json::json!(["total_seq_len"]), "gpu:0"),
                    leaf("row_offsets", "uint32", serde_json::json!(["rows"]), "gpu:0"),
                    leaf("return_n_logits", "int64", serde_json::json!(["return_n_logits"]), "cpu:0"),
                ]},
                {"name": "spec", "kind": "spec_decode", "children": [
                    leaf("draft_tokens", drafts, serde_json::json!(["rows", 2]), "gpu:0"),
                    leaf("seed", "uint64", serde_json::json!(["rows"]), "gpu:0"),
                    leaf("temperature", "float32", serde_json::json!(["rows"]), "gpu:0"),
                    leaf("top_k", "int64", serde_json::json!(["rows"]), "gpu:0"),
                    leaf("max_k", "int64", serde_json::json!([]), "cpu:0"),
                    leaf("top_p", "float32", serde_json::json!(["rows"]), "gpu:0"),
                    leaf("min_top_p", "float32", serde_json::json!([]), "cpu:0"),
                    leaf("in_thinking_phase", thinking, serde_json::json!(["rows"]), "gpu:0"),
                ]}
            ]))
            .expect("inputs");
            let dims = BTreeMap::from([
                ("total_seq_len".to_string(), 8),
                ("rows".to_string(), 3),
                ("return_n_logits".to_string(), 1),
            ]);
            DecoderPlan::new(&inputs, None, &dims, &one_gpu())
        };
        for (drafts, thinking) in [("int64", "bool"), ("int32", "uint8"), ("int32", "bool")] {
            assert!(
                spec(drafts, thinking).is_ok(),
                "{drafts} drafts, {thinking} flags"
            );
        }
        assert_eq!(
            spec("int16", "bool").unwrap_err(),
            "spec.draft_tokens: declares Int16, the engine stages Int64 or Int32"
        );
        assert_eq!(
            spec("int64", "int32").unwrap_err(),
            "spec.in_thinking_phase: declares Int32, the engine stages Bool or Uint8"
        );
    }

    #[test]
    fn the_lookback_depth_is_the_one_the_graph_declares() {
        let plan = |tokens: serde_json::Value, mask: serde_json::Value| {
            let inputs: Node = serde_json::from_value(serde_json::json!([
                {"name": "context", "kind": "batch_context", "children": [
                    {"name": "lookback_tokens", "dtype": "int64", "shape": ["rows", tokens], "device": "gpu:0"},
                    {"name": "lookback_mask", "dtype": "uint8", "shape": ["rows", mask], "device": "gpu:0"}
                ]}
            ]))
            .expect("inputs");
            let dims = BTreeMap::from([("rows".to_string(), 3)]);
            DecoderPlan::new(&inputs, None, &dims, &one_gpu())
        };
        let depth = |plan: Result<DecoderPlan, String>| plan.and_then(|p| p.lookback_depth());
        assert_eq!(depth(plan(2.into(), 2.into())), Ok(2));
        assert_eq!(
            depth(plan(LOOKBACK_DEPTH.into(), LOOKBACK_DEPTH.into())),
            Ok(LOOKBACK_DEPTH)
        );
        let deeper = LOOKBACK_DEPTH + 1;
        assert_eq!(
            depth(plan(deeper.into(), deeper.into())).unwrap_err(),
            format!(
                "context.lookback_tokens: declares [rows, {deeper}], the engine stages each \
                 row's newest predecessors, [rows, depth] with a static depth of 1 to \
                 {LOOKBACK_DEPTH}"
            )
        );
        assert!(
            depth(plan("depth".into(), 2.into())).is_err(),
            "a symbolic depth"
        );
        assert_eq!(
            depth(plan(2.into(), 1.into())).unwrap_err(),
            "lookback_tokens declares a lookback of 2, lookback_mask one of 1"
        );
        let none = DecoderPlan::new(&Vec::new(), None, &BTreeMap::new(), &one_gpu()).expect("plan");
        assert_eq!(none.lookback_depth(), Ok(0));
    }

    /// A lookback mask or source without the tokens is refused: the scheduler
    /// collects lookback rows only for a decoder that takes the tokens.
    #[test]
    fn a_lookback_mask_or_source_needs_the_tokens() {
        for (name, dtype, shape) in [
            ("lookback_mask", "uint8", serde_json::json!(["rows", 3])),
            ("lookback_source", "int64", serde_json::json!(["rows"])),
        ] {
            let inputs: Node = serde_json::from_value(serde_json::json!([
                {"name": "context", "kind": "batch_context", "children": [
                    {"name": name, "dtype": dtype, "shape": shape, "device": "gpu:0"}
                ]}
            ]))
            .expect("inputs");
            let dims = BTreeMap::from([("rows".to_string(), 3)]);
            let plan = DecoderPlan::new(&inputs, None, &dims, &one_gpu()).expect("plan");
            assert_eq!(
                plan.lookback_depth().unwrap_err(),
                format!("{name} needs a lookback_tokens input, whose rows it reads")
            );
        }
    }

    /// A host batch-context leaf is listed per device and routes by its
    /// position; a device one is listed per replica, and a stage boundary
    /// input in hand-off order, so both route by the device they declare.
    #[test]
    fn host_batch_context_leaves_route_by_position() {
        let slot = |kind: Kind, field: Field, index: usize, device: Device| Slot {
            path: format!("context.{field}.{index}"),
            kind,
            group: "context".into(),
            group_path: "context".into(),
            field,
            name: field.to_string(),
            index: vec![index],
            device,
            dtype: "int32".into(),
            binding: Binding::HostScalar,
            max_shape: None,
        };
        let context = Kind::BatchContext;
        assert_eq!(
            DecoderPlan::device_of(&slot(context, Field::Length, 5, Device::Cpu)),
            5
        );
        assert_eq!(
            DecoderPlan::device_of(&slot(context, Field::TotalLength, 7, Device::Cpu)),
            7
        );
        assert_eq!(
            DecoderPlan::device_of(&slot(context, Field::ReplayOffsets, 1, Device::Gpu(4))),
            4
        );
        assert_eq!(
            DecoderPlan::device_of(&slot(
                Kind::StageBoundary,
                Field::StageBoundaryInputs,
                1,
                Device::Gpu(0)
            )),
            0
        );
    }
}
