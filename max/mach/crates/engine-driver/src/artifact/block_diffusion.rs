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
//! The block-diffusion denoiser: the artifact's `block_diffusion` graph,
//! loaded with the checkpoint's weights, and the denoise loop that turns a
//! row's committed context into its accepted canvas
//! (`docs/design/block-diffusion-serving.md`).
//!
//! One engine-loop iteration is one canvas per block-diffusion row: the
//! encoder forward (the decoder graph, run by [`crate::artifact::executor`]) commits
//! the row's pending tokens, then this loop runs up to
//! `max_denoising_steps` denoiser dispatches over the canvas — a linear
//! temperature schedule, self-conditioning feedback held device-resident,
//! entropy-bound acceptance with uniform renoise, and stable-and-confident
//! early stopping — and returns the accepted canvas as the row's
//! multi-token window, the same shape a speculative verify step returns.
//!
//! The denoiser's KV inputs read the same `batch.kv_steps` the encoder's
//! forward did: the scheduler already built them with
//! `query = active + canvas_length`, so the canvas slots are claimed and
//! the denoiser writes their keys and values uncommitted. The per-step
//! canvas fields and KV metadata stage through a [`GraphInputStager`]; the
//! KV leaves' pages wire once at load, exactly as
//! [`crate::artifact::planned_input_set`] wires the decoder's.

use std::collections::BTreeMap;

use engine_batch::{Field, Kind};
use engine_core::{
    CompiledModelHandle, Dtype, ModelHandle, ReadyBatch, RuntimeBridge, TensorHandle,
    TensorMapHandle,
    block_diffusion::{BlockDiffusionContract, BlockDiffusionParams, schedule_temperature},
    pipeline_artifact::{CheckpointRole, GraphRole, PipelineArtifact},
};
use engine_kv::KvInput;
use engine_rt::{
    graph_staging::{DeviceBacking, GraphInputStager, InputDescriptor, as_bytes},
    kv_leaves::UnifiedKv,
};
use engine_safetensors::WeightLoader;
use smallvec::{SmallVec, smallvec};
use tracing::info;

use crate::artifact::decoder_plan::{DecoderPlan, Resources, staged_dtype};

/// How the runtime names a compiled graph's outputs in its output map.
const OUTPUT_NAMES: [&str; 16] = [
    "output0", "output1", "output2", "output3", "output4", "output5", "output6", "output7",
    "output8", "output9", "output10", "output11", "output12", "output13", "output14", "output15",
];

/// One planned input slot of the denoiser's tree: what it is and where it
/// lives, resolved once at load.
enum SlotKind {
    /// A KV leaf's pages, wired once.
    Fixed,
    /// A host-resident KV field (a bound, a page stride, a mixed-step
    /// split), wired from a host cell the step rewrites in place.
    Host {
        slot: usize,
        field: Field,
        group: Option<usize>,
        leaf: Option<engine_core::LeafId>,
    },
    /// A per-step input staged through the stager: a canvas field, or a KV
    /// metadata field the step feeds. `group` is the paged-KV group a KV
    /// field belongs to; `leaf` the recurrent leaf a row table indexes.
    Staged {
        slot: usize,
        field: Field,
        device: usize,
        group: Option<usize>,
        leaf: Option<engine_core::LeafId>,
    },
}

/// The block-diffusion denoiser: its model, its planned inputs, and the
/// contract its export recorded.
///
/// Field order is the drop order: the model drops before the compiled graph
/// and the weights its registry borrows, the map before the stager whose
/// buffers it views.
pub(crate) struct BlockDiffusion {
    /// Declared first so it drops before the compiled graph and the weights.
    model: ModelHandle,
    _compiled: CompiledModelHandle,
    _weights: WeightLoader,
    /// The cache the encoder serves from, cloned: the denoiser's per-step
    /// KV metadata reads its geometry (page strides, dispatch widths).
    kv: UnifiedKv,
    /// Declared before the stager: it holds views into the stager's buffers.
    map: TensorMapHandle,
    stager: GraphInputStager<usize>,
    /// The host-resident KV fields' backing cells, keyed by slot: the map
    /// wires each as a borrowed CPU pointer, and the step rewrites the
    /// cell in place.
    host_cells: std::collections::BTreeMap<usize, Box<[u8]>>,
    /// Every planned slot, in slot order.
    slots: Vec<SlotKind>,
    /// The canvas fields' slots, staged per denoise step.
    tokens: usize,
    row_offsets: usize,
    temperature: usize,
    sc_enabled: usize,
    /// The self-conditioning logits' slot: the zeroed first-step buffer, or
    /// the previous step's held logits output.
    sc_logits: usize,
    /// The zeroed bf16 `[max_tokens, vocab]` buffer a canvas's first denoise
    /// step reads, allocated once at load.
    sc_zero: TensorHandle,
    /// The denoiser's outputs, named as the runtime names graph outputs.
    out_logits: &'static str,
    out_argmax: &'static str,
    out_top_k_probs: &'static str,
    out_top_k_indices: &'static str,
    out_entropy: &'static str,
    /// The canvas geometry and denoise schedule.
    params: BlockDiffusionParams,
    /// The checkpoint's vocabulary width: the `sc_logits` buffer's shape
    /// and the canvas init's sampling bound, from the artifact's tokenizer
    /// section rather than the block-diffusion contract.
    vocab: u32,
}

impl BlockDiffusion {
    /// Loads `artifact`'s `block_diffusion` graph with the checkpoint's
    /// weights and plans its inputs from the graph's recorded tree.
    ///
    /// `kv` is the cache the encoder serves from, which feeds the denoiser's
    /// paged-KV leaves the same way it feeds the decoder's; `max_batch_size`
    /// bounds the canvas batch the stager's buffers take.
    ///
    /// # Errors
    /// An artifact that carries the graph but no `block_diffusion` section
    /// or no weight entry for the role, a tree the planner cannot feed, or a
    /// graph whose outputs the loop reads but cannot name.
    #[allow(clippy::too_many_lines, clippy::cast_possible_wrap)]
    pub(crate) fn load(
        rt: &mut dyn RuntimeBridge,
        artifact: &PipelineArtifact,
        kv: &UnifiedKv,
        weights_path: &str,
        max_batch_size: usize,
        vocab: u32,
    ) -> Result<Self, String> {
        let params = artifact
            .block_diffusion
            .clone()
            .ok_or("it carries a block_diffusion graph but no block_diffusion section")?;
        let contract = &params.contract;
        let graph = artifact
            .graph(GraphRole::BlockDiffusion)
            .ok_or("it carries a block_diffusion section but no block_diffusion graph")?;
        let inputs = graph
            .input_tree()?
            .ok_or("its block_diffusion graph does not name its inputs")?;
        // The denoiser's canvas runs at the contract's own geometry: one
        // canvas per row, at most `max_canvas_batch` of them.
        let canvas_batch = (contract.max_canvas_batch as usize).min(max_batch_size.max(1));
        let canvas_len = contract.canvas_length as usize;
        let mut dims: BTreeMap<String, i64> = artifact.dims.clone();
        dims.insert("total_seq_len".into(), (canvas_batch * canvas_len) as i64);
        dims.insert("input_row_offsets_len".into(), (canvas_batch + 1) as i64);
        dims.insert("batch_size".into(), canvas_batch as i64);
        let plan = DecoderPlan::new(
            &inputs,
            None,
            &dims,
            &Resources {
                data_parallel_degree: 1,
                n_devices: kv.n_devices(),
            },
        )
        .map_err(|e| format!("its block_diffusion graph: {e}"))?;
        // The outputs the loop reads, by name: the graph returns its fields
        // in `BlockDiffusionOutputs` order, so output `i` is field `i`.
        let outputs = graph
            .output_tree()?
            .ok_or("its block_diffusion graph does not name its outputs")?;
        let leaves = engine_batch::tree::leaves(&outputs);
        if leaves.len() != 5 {
            return Err(format!(
                "its block_diffusion graph returns {} outputs, not the five \
                 BlockDiffusionOutputs carries",
                leaves.len(),
            ));
        }
        // The loop reads each output at a fixed dtype and width; a graph
        // that disagrees would panic on its first request instead, so the
        // load names it now.
        for (what, want, leaf) in [
            ("logits", Dtype::Bfloat16, &leaves[0].1),
            ("argmax", Dtype::Int64, &leaves[1].1),
            ("top_k_probs", Dtype::Float32, &leaves[2].1),
            ("top_k_indices", Dtype::Int64, &leaves[3].1),
            ("entropy", Dtype::Float32, &leaves[4].1),
        ] {
            let got = Dtype::from_max_name(&leaf.dtype)
                .ok_or_else(|| format!("its {what} output's dtype {} is unknown", leaf.dtype))?;
            if got != want {
                return Err(format!("its {what} output is {got:?}, not {want:?}"));
            }
        }
        let top_k = i64::from(contract.top_k);
        let k_width = leaves[2]
            .1
            .shape
            .last()
            .and_then(|d| match d {
                engine_batch::tree::Dim::Static(n) => Some(*n),
                engine_batch::tree::Dim::Symbolic(_) => None,
            })
            .unwrap_or(top_k);
        if k_width != top_k {
            return Err(format!(
                "its top_k outputs carry a width of {k_width}, but the \
                 block_diffusion section declares a top-k of {top_k}"
            ));
        }
        let out = |i: usize| -> Result<&'static str, String> {
            OUTPUT_NAMES
                .get(i)
                .copied()
                .ok_or_else(|| "its block_diffusion graph names too many outputs".to_owned())
        };
        // Weights: the artifact's entry names the role's checkpoint tensors.
        let naming = artifact
            .weight_naming
            .transform(GraphRole::BlockDiffusion, CheckpointRole::Target)
            .ok_or(
                "it records no weight entry naming the block_diffusion graph's \
                 checkpoint weights"
                    .to_owned(),
            )?;
        let weights = WeightLoader::load_with_transform(weights_path, naming)
            .map_err(|e| format!("cannot load the weights in {weights_path}: {e}"))?;
        for ignored in weights.ignored() {
            info!(
                count = ignored.count,
                reason = %ignored.reason,
                "the weight_loader entry ignored checkpoint weights",
            );
        }
        let mef_path = graph.path()?;
        info!(mef_path, "loading the block-diffusion denoiser");
        let compiled = rt.load_mef(&mef_path);
        let (names, data): (Vec<&str>, Vec<*const u8>) = weights
            .iter()
            .map(|(name, bytes)| (name, bytes.as_ptr()))
            .unzip();
        info!(tensors = names.len(), "uploading the denoiser's weights");
        // SAFETY: each pointer is a tensor of `weights`' mapping, which
        // `Self` keeps until after the model it registers drops.
        let model = unsafe { rt.init_mef_with_weights(&compiled, &names, &data) };

        // Plan the input map: the KV leaves' pages wire once; the canvas
        // fields and the per-step KV metadata stage through the stager.
        let mut map = rt.create_input_map(plan.inputs.len());
        // The cache's flat input list, reordered to this graph's slot order
        // and checked against each slot's declared field, device and cache
        // — the same pairing the decoder's input set makes.
        let mut fed = crate::artifact::planned_input_set::kv_inputs_in_order(
            &plan.inputs,
            kv.cache().inputs(),
            kv.cache().input_sources(),
        )?
        .into_iter();
        let mut described = Vec::new();
        let mut host_fields: Vec<(usize, Field)> = Vec::new();
        let mut slots = Vec::with_capacity(plan.inputs.len());
        let mut tokens = None;
        let mut row_offsets = None;
        let mut temperature = None;
        let mut sc_enabled = None;
        let mut sc_logits = None;
        for (slot_idx, slot) in plan.inputs.iter().enumerate() {
            let fail = |why: String| format!("{}: {why}", slot.path);
            match slot.kind {
                Kind::PagedKv | Kind::RecurrentState => {
                    let input = fed
                        .next()
                        .ok_or_else(|| fail("the KV cache feeds no input for this slot".into()))?;
                    match input {
                        KvInput::Blocks { group, device } | KvInput::Scales { group, device } => {
                            rt.wire_slot(&mut map, slot_idx, kv.kv_blocks(group, device));
                            slots.push(SlotKind::Fixed);
                        }
                        _ if !is_feedable(slot.field) => {
                            return Err(fail(format!(
                                "the engine cannot feed a {} input to a \
                                 block-diffusion graph",
                                slot.field,
                            )));
                        }
                        fed_input if slot.device == engine_batch::Device::Cpu => {
                            // A host-resident field: the graph declares it
                            // on the CPU, so it wires from a host cell the
                            // step rewrites, never through the stager.
                            host_fields.push((slot_idx, slot.field));
                            slots.push(SlotKind::Host {
                                slot: slot_idx,
                                field: slot.field,
                                group: fed_group(fed_input),
                                leaf: fed_leaf(fed_input, kv),
                            });
                        }
                        fed_input => {
                            let dtype = staged_dtype(slot.field).unwrap_or(Dtype::Uint32);
                            let device = fed_device(fed_input);
                            let max_shape = fed_shape(fed_input, kv, canvas_batch);
                            described.push(InputDescriptor::new(
                                slot_idx,
                                dtype,
                                &max_shape,
                                &[device],
                                &format!("_bd_{slot_idx}"),
                            ));
                            slots.push(SlotKind::Staged {
                                slot: slot_idx,
                                field: slot.field,
                                device,
                                group: fed_group(fed_input),
                                leaf: fed_leaf(fed_input, kv),
                            });
                        }
                    }
                }
                Kind::BlockDiffusionInputs => {
                    let dtype = Dtype::from_max_name(&slot.dtype)
                        .ok_or_else(|| fail(format!("dtype {} is unknown", slot.dtype)))?;
                    let max_shape = slot
                        .max_shape
                        .clone()
                        .ok_or_else(|| fail("a canvas field needs a maximum shape".into()))?;
                    match slot.field {
                        Field::BlockDiffusionTokens => tokens = Some(slot_idx),
                        Field::BlockDiffusionRowOffsets => row_offsets = Some(slot_idx),
                        Field::BlockDiffusionTemperature => temperature = Some(slot_idx),
                        Field::BlockDiffusionScEnabled => sc_enabled = Some(slot_idx),
                        Field::BlockDiffusionScLogits => {
                            sc_logits = Some(slot_idx);
                            // Wired directly from the held previous-step
                            // logits (or the zeroed first-step buffer), not
                            // staged: the stager never sees it.
                            slots.push(SlotKind::Fixed);
                            continue;
                        }
                        _ => return Err(fail(format!("the engine feeds no {}", slot.field))),
                    }
                    let device = DecoderPlan::device_of(slot);
                    described.push(InputDescriptor::new(
                        slot_idx,
                        dtype,
                        &max_shape,
                        &[device],
                        &format!("_bd_{slot_idx}"),
                    ));
                    slots.push(SlotKind::Staged {
                        slot: slot_idx,
                        field: slot.field,
                        device,
                        group: None,
                        leaf: None,
                    });
                }
                _ => {
                    return Err(fail(format!(
                        "the engine feeds no {} input of a block-diffusion graph",
                        slot.kind,
                    )));
                }
            }
        }
        let (Some(tokens), Some(row_offsets), Some(temperature), Some(sc_enabled), Some(sc_logits)) =
            (tokens, row_offsets, temperature, sc_enabled, sc_logits)
        else {
            return Err(
                "its block_diffusion graph does not take every canvas field \
                 (tokens, input_row_offsets, sc_logits, sc_enabled, temperature)"
                    .into(),
            );
        };
        // The sc_logits slot's maximum shape is only a bound; the buffer is
        // sized from the contract below.
        // The first step's self-conditioning signal: zeroed bf16, wired
        // whenever a canvas's first step reads it. One canvas's rows, not
        // the slot's maximum: the graph shares its `total_seq_len` dim
        // between the canvas tokens and this signal, so a first step feeds
        // [canvas_length, vocab] zeros against the [canvas_length] tokens
        // it denoises — the shape every later step's held logits output
        // has too. The slot's maximum would be [max_canvas_batch *
        // canvas_length, vocab], a shape mismatch inside the graph.
        let sc_zero_shape = [i64::from(contract.canvas_length), i64::from(vocab)];
        let sc_zero = rt.alloc_gpu_tensor_zeroed_on(
            "_bd_sc_zero",
            &sc_zero_shape,
            Dtype::Bfloat16,
            DecoderPlan::device_of(&plan.inputs[sc_logits]),
        );
        let stager = GraphInputStager::new(rt, "_bd", described, DeviceBacking::Stable);
        // Each host-resident field wires as a borrowed pointer to its own
        // cell, sized to the field's widest value and rewritten per step.
        let mut host_cells = std::collections::BTreeMap::new();
        for (slot_idx, field) in &host_fields {
            let slot = &plan.inputs[*slot_idx];
            let dtype = staged_dtype(*field).unwrap_or(Dtype::Uint32);
            // The cell takes the slot's declared maximum: a lookup-table row
            // or a dispatch record is as wide as its shape says, and the
            // step's value must fit the shape the graph was planned with.
            let max_shape = slot.max_shape.clone().unwrap_or_else(|| vec![1_i64]);
            let elems: usize = max_shape
                .iter()
                .map(|&d| usize::try_from(d).unwrap_or(1))
                .product();
            let cell = vec![0u8; elems * dtype.size_bytes()].into_boxed_slice();
            // SAFETY: the cell is owned by `Self`, outlives the map, and is
            // rewritten only between dispatches on the one loop thread.
            unsafe {
                rt.wire_scalar_slot(
                    &mut map,
                    *slot_idx,
                    cell.as_ptr().cast_mut(),
                    &max_shape,
                    dtype,
                );
            }
            host_cells.insert(*slot_idx, cell);
        }
        Ok(Self {
            model,
            _compiled: compiled,
            _weights: weights,
            kv: kv.clone(),
            map,
            stager,
            host_cells,
            slots,
            tokens,
            row_offsets,
            temperature,
            sc_enabled,
            sc_logits,
            sc_zero,
            out_logits: out(0)?,
            out_argmax: out(1)?,
            out_top_k_probs: out(2)?,
            out_top_k_indices: out(3)?,
            out_entropy: out(4)?,
            params,
            vocab,
        })
    }

    /// The contract the artifact's `block_diffusion` section recorded.
    pub(crate) fn contract(&self) -> &BlockDiffusionContract {
        &self.params.contract
    }

    /// Denoises `row`'s canvas over the context the encoder just committed,
    /// and returns the accepted canvas, whole.
    ///
    /// `kv` is the batch's step inputs (the same ones the encoder's forward
    /// read), whose `cache_lengths` cover the row's committed context; the
    /// canvas slots past it are the row's claimed, uncommitted tail. EOS and
    /// the request's bounds are the scheduler's concern: the whole canvas
    /// goes back as the row's window.
    ///
    /// # Panics
    /// When the graph's outputs do not read back, or a shape disagrees with
    /// the contract the artifact recorded — both are load-time facts a
    /// serving run already checked, so a failure here is a defect, not a
    /// client error.
    #[allow(
        clippy::too_many_lines,
        clippy::cast_possible_truncation,
        clippy::cast_possible_wrap,
        clippy::cast_precision_loss
    )]
    pub(crate) fn denoise(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        batch_id: u64,
        batch: &ReadyBatch,
        row: usize,
        seed: u64,
    ) -> SmallVec<[i64; 32]> {
        let contract = &self.params.contract;
        let canvas_len = contract.canvas_length as usize;
        let vocab = u64::from(self.vocab);
        let top_k = contract.top_k as usize;
        let max_steps = contract.max_denoising_steps;
        let n = canvas_len;
        // Canvas init: uniform over the vocabulary, from the request's seed.
        let mut rng = SplitMix64::new(seed);
        let mut current: Vec<i64> = (0..n).map(|_| rng.below(vocab) as i64).collect();
        // The row's canvas fields: one canvas, so the offsets are [0, n].
        let offsets: SmallVec<[u32; 2]> = smallvec![0, n as u32];
        // The self-conditioning signal: the zeroed buffer on the first step,
        // then the previous step's held logits output.
        let mut sc: TensorHandle = TensorHandle::default();
        let mut sc_on = false;
        // Stable-and-confident stopping: the argmax history ring, the
        // finished flag, and the canvas the row froze at.
        let stability = contract.stability_threshold.max(1) as usize;
        let mut history: Vec<Vec<i64>> = vec![vec![-1; n]; stability];
        let mut final_argmax = vec![0i64; n];
        let mut finished = false;
        let mut argmax: Vec<i64> = Vec::with_capacity(n);
        for cur_step in (1..=max_steps).rev() {
            let temperature = schedule_temperature(contract, cur_step);
            // Stage the canvas fields and the step's KV metadata, then wire
            // each staged slot's view.
            {
                let mut st = self.stager.begin(rt);
                st.put_bytes(self.tokens, &[n as i64], as_bytes(&current));
                st.put_bytes(
                    self.row_offsets,
                    &[offsets.len() as i64],
                    as_bytes(&offsets),
                );
                st.put_bytes(self.temperature, &[1], as_bytes(&[temperature]));
                st.put_bytes(
                    self.sc_enabled,
                    &[1],
                    as_bytes(&[if sc_on { 1.0f32 } else { 0.0 }]),
                );
                let mut host_writes = Vec::new();
                stage_kv(
                    &self.slots,
                    &self.kv,
                    &mut self.host_cells,
                    &mut host_writes,
                    &mut st,
                    batch,
                    row,
                );
                let _sent = st.send();
                // The host cells' writes land outside the stager's borrow of
                // the runtime; each wires at its staged shape.
                for (slot, field, shape) in &host_writes {
                    // The cells are owned by `Self` and outlive the map.
                    wire_host_cell(rt, &mut self.map, &self.host_cells, *slot, *field, shape);
                }
            }
            for slot in &self.slots {
                if let SlotKind::Staged { slot, device, .. } = *slot {
                    let view = self.stager.view(rt, slot, device);
                    rt.wire_slot(&mut self.map, slot, view);
                }
            }
            // The self-conditioning signal: the zeroed buffer on the first
            // step, the previous step's held logits after.
            let sc_tensor = if sc.is_null() { &self.sc_zero } else { &sc };
            rt.wire_slot(&mut self.map, self.sc_logits, sc_tensor);
            let mut output = rt.execute_model_with(batch_id, &self.model, &mut self.map);
            // Hold the step's logits: they are the next dispatch's
            // self-conditioning signal (the FlowKind keepalive pattern).
            let next_sc = rt.get_tensor_from_map(&mut output, self.out_logits);
            assert!(
                !next_sc.is_null(),
                "the denoiser returned no {} output",
                self.out_logits
            );
            // Per-step D2H: the argmax, entropy and top-k the host math
            // reads. Only these cross; the logits stay device-resident.
            argmax.clear();
            argmax.extend(read_i64s(rt, &mut output, self.out_argmax, n, "argmax"));
            let entropy = read_f32s(rt, &mut output, self.out_entropy, n, "entropy");
            let top_k_p = read_f32s(
                rt,
                &mut output,
                self.out_top_k_probs,
                n * top_k,
                "top_k_probs",
            );
            let top_k_i = read_i64s(
                rt,
                &mut output,
                self.out_top_k_indices,
                n * top_k,
                "top_k_indices",
            );
            sc = next_sc;
            sc_on = true;
            // Host categorical over the renormalized top-k.
            let sampled: Vec<i64> = (0..n)
                .map(|i| {
                    let probs = &top_k_p[i * top_k..(i + 1) * top_k];
                    let ids = &top_k_i[i * top_k..(i + 1) * top_k];
                    categorical(probs, ids, rng.next_f32())
                })
                .collect();
            // Entropy-bound acceptance + uniform renoise.
            accept_and_renoise(
                &mut current,
                &sampled,
                &entropy,
                contract.entropy_bound,
                vocab,
                &mut rng,
            );
            // Stable-and-confident early stopping, frozen once finished.
            if !finished {
                let stable = history.iter().all(|h| h[..] == argmax[..]);
                let confident = entropy_mean(&entropy) < contract.confidence_threshold;
                if stable && confident {
                    final_argmax.copy_from_slice(&argmax);
                    finished = true;
                }
            }
            history.rotate_left(1);
            history[stability - 1].copy_from_slice(&argmax);
            if finished {
                break;
            }
        }
        if !finished {
            final_argmax.copy_from_slice(&argmax);
        }
        final_argmax.into_iter().collect()
    }
}

/// Stages the denoiser's per-step KV metadata from `batch`'s step inputs,
/// the same fields the decoder's forward staged
/// (`planned_input_set::stage`'s KV arms): the row's cache length, its
/// lookup table, the step's bounds, page strides, dispatch records and
/// mixed-step split.
#[allow(
    clippy::cast_possible_wrap,
    clippy::needless_continue,
    clippy::semicolon_if_nothing_returned
)] // shape dims and record lengths fit i64
/// Writes a host-resident KV field's value into its wired cell and re-wires
/// the slot at the value's staged shape, as the decoder's input set feeds a
/// host store: the cell holds the bytes, the map borrows a pointer to them,
/// and the shape the graph sees is the step's, not the slot's maximum.
///
/// Every field the step can feed may land here: the graph's tree decides
/// which slots are host-resident, and a field the decoder's input set
/// stages on the device can be a host input of the denoiser's.
#[allow(clippy::too_many_arguments)] // the field's feed needs its group, leaf, step and row
fn host_cell_bytes(
    host_cells: &mut std::collections::BTreeMap<usize, Box<[u8]>>,
    slot: usize,
    field: Field,
    group: Option<usize>,
    leaf: Option<engine_core::LeafId>,
    step: &engine_core::KvStepInputs,
    kv: &UnifiedKv,
    row: usize,
) -> SmallVec<[i64; 2]> {
    let (bytes, shape): (Vec<u8>, SmallVec<[i64; 2]>) = match field {
        Field::MaxPromptLength => (step.max_lengths[0].to_le_bytes().to_vec(), smallvec![1_i64]),
        Field::MaxCacheLength => (step.max_lengths[1].to_le_bytes().to_vec(), smallvec![1_i64]),
        Field::PageStride | Field::ScalesPageStride => {
            let group = group.expect("a page stride is fed for a paged group");
            // The graph's page_stride input is int64: -1 for packed pages,
            // else the padded stride. Writing it as i64 keeps -1 negative;
            // a u32 write would turn it into 4294967295 and the attention
            // kernel's row-span arithmetic overflows.
            let stride = kv.group_page_stride(group);
            (stride.to_le_bytes().to_vec(), smallvec![1_i64])
        }
        Field::MixedStepSplit => {
            let mut bytes = vec![0u8; engine_core::mixed_step_split::MIXED_STEP_SPLIT_SIZE * 4];
            for (i, word) in step.mixed_step_split.iter().enumerate() {
                bytes[i * 4..(i + 1) * 4].copy_from_slice(&word.to_le_bytes());
            }
            (
                bytes,
                smallvec![engine_core::mixed_step_split::MIXED_STEP_SPLIT_SIZE as i64],
            )
        }
        Field::CacheLengths => {
            let length = step.cache_lengths.get(row).copied().unwrap_or_default();
            (length.to_le_bytes().to_vec(), smallvec![1_i64])
        }
        Field::LookupTable | Field::ScalesLookupTable => {
            let width = step.lut_width as usize;
            let leaf = leaf.expect("a lookup table is fed for a paged leaf");
            let lut = step
                .lut_of(leaf)
                .expect("the step carries the leaf's lookup table");
            let mut bytes = vec![0u8; width * 4];
            for (i, word) in lut.rows[row * width..(row + 1) * width].iter().enumerate() {
                bytes[i * 4..(i + 1) * 4].copy_from_slice(&word.to_le_bytes());
            }
            (bytes, smallvec![1_i64, width as i64])
        }
        Field::AttentionDispatchMetadata
        | Field::DraftAttentionDispatchMetadata
        | Field::MlaNumPartitions
        | Field::DraftMlaNumPartitions => {
            let leaf = leaf.expect("a dispatch record is fed for a paged leaf");
            let record = match field {
                Field::DraftAttentionDispatchMetadata | Field::DraftMlaNumPartitions => step
                    .per_group_draft_dispatch
                    .iter()
                    .find(|d| d.leaf == leaf)
                    .map_or_else(SmallVec::new, |d| d.fields.clone()),
                _ => step.dispatch_of(leaf).cloned().unwrap_or_default(),
            };
            let mut bytes = vec![0u8; record.len() * 8];
            for (i, word) in record.iter().enumerate() {
                bytes[i * 8..(i + 1) * 8].copy_from_slice(&word.to_le_bytes());
            }
            (bytes, smallvec![record.len() as i64])
        }
        _ => unreachable!("the engine feeds no other host-resident KV field"),
    };
    let cell = host_cells
        .get_mut(&slot)
        .expect("a host cell is wired for every Host slot at load");
    assert!(
        bytes.len() <= cell.len(),
        "the host cell for slot {slot} is {} bytes, but the step's value is {}",
        cell.len(),
        bytes.len()
    );
    cell[..bytes.len()].copy_from_slice(&bytes);
    shape
}

/// Wires a host cell the step just wrote, at the value's staged shape.
///
/// # Safety
/// The cell must be owned by the caller and outlive the map.
fn wire_host_cell(
    rt: &mut dyn RuntimeBridge,
    map: &mut engine_core::TensorMapHandle,
    host_cells: &std::collections::BTreeMap<usize, Box<[u8]>>,
    slot: usize,
    field: Field,
    shape: &SmallVec<[i64; 2]>,
) {
    let cell = host_cells
        .get(&slot)
        .expect("a host cell is wired for every Host slot at load");
    // SAFETY: the caller guarantees the cell outlives the map and is
    // rewritten only between dispatches on the one loop thread.
    unsafe {
        rt.wire_scalar_slot(
            map,
            slot,
            cell.as_ptr().cast_mut(),
            shape,
            staged_dtype(field).unwrap_or(Dtype::Uint32),
        );
    }
}

#[allow(clippy::cast_possible_wrap)] // shape dims and record lengths fit i64
fn stage_kv(
    slots: &[SlotKind],
    kv: &UnifiedKv,
    host_cells: &mut std::collections::BTreeMap<usize, Box<[u8]>>,
    host_writes: &mut Vec<(usize, Field, SmallVec<[i64; 2]>)>,
    st: &mut engine_rt::graph_staging::Staging<'_, usize>,
    batch: &ReadyBatch,
    row: usize,
) {
    let step = batch
        .kv_step(0)
        .expect("a block-diffusion batch carries its KV step");
    // The step was built before the encoder's forward, so its lengths
    // are the pre-commit count. The denoiser reads the cache the
    // encoder just committed into: the row's active tokens are part of
    // its context, and its canvas writes start after them.
    #[allow(clippy::cast_possible_truncation)] // a row's tokens fit u32
    let active = batch.sequences[row].active_tokens.len() as u32;
    let cache_length = step.cache_lengths.get(row).copied().unwrap_or_default() + active;
    for slot in slots {
        let (slot, field, group, leaf) = match *slot {
            SlotKind::Host {
                slot,
                field,
                group,
                leaf,
            } => {
                let shape = host_cell_bytes(host_cells, slot, field, group, leaf, step, kv, row);
                host_writes.push((slot, field, shape));
                continue;
            }
            SlotKind::Staged {
                slot,
                field,
                group,
                leaf,
                ..
            } => (slot, field, group, leaf),
            SlotKind::Fixed => continue,
        };
        // The canvas fields are staged by `denoise` itself, before this
        // runs; they carry no per-step KV metadata.
        if matches!(
            field,
            Field::BlockDiffusionTokens
                | Field::BlockDiffusionRowOffsets
                | Field::BlockDiffusionTemperature
                | Field::BlockDiffusionScEnabled
        ) {
            continue;
        }
        match field {
            Field::CacheLengths => st.put_bytes(slot, &[1], as_bytes(&[cache_length])),
            Field::LookupTable | Field::ScalesLookupTable => {
                let width = step.lut_width as usize;
                let leaf = leaf.expect("a lookup table is staged for a paged leaf");
                let lut = step
                    .lut_of(leaf)
                    .expect("the step carries the leaf's lookup table");
                st.put_bytes(
                    slot,
                    &[1, width as i64],
                    as_bytes(&lut.rows[row * width..(row + 1) * width]),
                );
            }
            Field::MaxPromptLength => {
                st.put_bytes(slot, &[1], as_bytes(&[step.max_lengths[0]]));
            }
            Field::MaxCacheLength => {
                st.put_bytes(slot, &[1], as_bytes(&[step.max_lengths[1]]));
            }
            Field::PageStride | Field::ScalesPageStride => {
                let group = group.expect("a page stride is staged for a paged group");
                // The stride is -1 (packed) or a small padded count; the
                // graph input is i64 and every real value fits.
                let stride = kv.group_page_stride(group);
                st.put_bytes(slot, &[1], as_bytes(&[stride]));
            }
            Field::MixedStepSplit => {
                #[allow(clippy::cast_possible_wrap)]
                let size = engine_core::mixed_step_split::MIXED_STEP_SPLIT_SIZE as i64;
                st.put_bytes(slot, &[size], as_bytes(&step.mixed_step_split));
            }
            Field::AttentionDispatchMetadata
            | Field::DraftAttentionDispatchMetadata
            | Field::MlaNumPartitions
            | Field::DraftMlaNumPartitions => {
                let leaf = leaf.expect("a dispatch record is staged for a paged leaf");
                let record = match field {
                    Field::DraftAttentionDispatchMetadata | Field::DraftMlaNumPartitions => step
                        .per_group_draft_dispatch
                        .iter()
                        .find(|d| d.leaf == leaf)
                        .map_or_else(SmallVec::new, |d| d.fields.clone()),
                    _ => step.dispatch_of(leaf).cloned().unwrap_or_default(),
                };
                st.put_bytes(slot, &[record.len() as i64], as_bytes(&record));
            }
            Field::LiveRowIds => {
                let leaf = leaf.expect("live row ids are staged for a recurrent leaf");
                let table = step
                    .rows_of(leaf)
                    .expect("the step carries the leaf's row table");
                let rows = (table.rows.len() / table.layers.max(1) as usize) as i64;
                st.put_bytes(
                    slot,
                    &[i64::from(table.layers), rows],
                    as_bytes(&table.rows),
                );
            }
            _ => unreachable!("load refused every field the loop does not feed"),
        }
    }
}

/// Whether the denoise loop knows how to feed this KV field: the load
/// refuses a graph that declares one it does not, rather than staging
/// zeros for it.
fn is_feedable(field: Field) -> bool {
    matches!(
        field,
        Field::CacheLengths
            | Field::LookupTable
            | Field::ScalesLookupTable
            | Field::MaxPromptLength
            | Field::MaxCacheLength
            | Field::PageStride
            | Field::ScalesPageStride
            | Field::MixedStepSplit
            | Field::AttentionDispatchMetadata
            | Field::DraftAttentionDispatchMetadata
            | Field::MlaNumPartitions
            | Field::DraftMlaNumPartitions
            | Field::LiveRowIds
    )
}

/// The device a fed KV input stages onto.
fn fed_device(fed: KvInput) -> usize {
    use engine_kv::KvInput as K;
    match fed {
        K::Blocks { device, .. }
        | K::CacheLengths { device, .. }
        | K::LookupTable { device, .. }
        | K::MaxPromptLength { device }
        | K::MaxCacheLength { device }
        | K::PageStride { device, .. }
        | K::Scales { device, .. }
        | K::ScalesPageStride { device, .. }
        | K::ScalesLookupTable { device, .. }
        | K::DispatchMetadata { device, .. }
        | K::DraftDispatchMetadata { device, .. }
        | K::MlaNumPartitions { device, .. }
        | K::DraftMlaNumPartitions { device, .. }
        | K::MixedStepSplit { device, .. }
        | K::Pool { device, .. }
        | K::LiveRowIds { device, .. } => device,
    }
}

/// The paged-KV group a fed input belongs to, when it names one.
fn fed_group(fed: KvInput) -> Option<usize> {
    use engine_kv::KvInput as K;
    match fed {
        K::Blocks { group, .. }
        | K::CacheLengths { group, .. }
        | K::LookupTable { group, .. }
        | K::PageStride { group, .. }
        | K::Scales { group, .. }
        | K::ScalesPageStride { group, .. }
        | K::ScalesLookupTable { group, .. }
        | K::DispatchMetadata { group, .. }
        | K::DraftDispatchMetadata { group, .. }
        | K::MlaNumPartitions { group, .. }
        | K::DraftMlaNumPartitions { group, .. }
        | K::MixedStepSplit { group, .. } => Some(group),
        _ => None,
    }
}

/// The leaf a fed input belongs to: a paged group's leaf, or a recurrent
/// leaf's own id.
fn fed_leaf(fed: KvInput, kv: &UnifiedKv) -> Option<engine_core::LeafId> {
    use engine_kv::KvInput as K;
    match fed {
        K::Pool { leaf, .. } | K::LiveRowIds { leaf, .. } => Some(leaf),
        _ => fed_group(fed).map(|g| kv.group_leaf(g)),
    }
}

/// The maximum shape the stager's buffer for `fed` takes, at the canvas
/// batch the engine serves.
#[allow(clippy::cast_possible_wrap)]
fn fed_shape(fed: KvInput, kv: &UnifiedKv, canvas_batch: usize) -> Vec<i64> {
    use engine_kv::KvInput as K;
    match fed {
        K::CacheLengths { .. } => vec![canvas_batch as i64],
        K::LookupTable { .. } | K::ScalesLookupTable { .. } => {
            vec![canvas_batch as i64, kv.lut_width() as i64]
        }
        K::LiveRowIds { leaf, .. } => {
            vec![kv.leaf_layers(leaf) as i64, canvas_batch as i64]
        }
        K::DispatchMetadata { group, .. } | K::DraftDispatchMetadata { group, .. } => {
            let attention = kv
                .cache()
                .attention()
                .expect("a cache staging dispatch metadata sizes it from its geometry");
            vec![i64::try_from(attention.groups[group].dispatch_metadata.len()).expect("fits i64")]
        }
        K::MixedStepSplit { .. } => {
            vec![engine_core::mixed_step_split::MIXED_STEP_SPLIT_SIZE as i64]
        }
        _ => vec![1],
    }
}

/// The mean of `entropy`, the confidence a stable canvas is judged by.
#[allow(clippy::cast_precision_loss)] // a canvas's mean entropy needs no more
fn entropy_mean(entropy: &[f32]) -> f32 {
    entropy.iter().sum::<f32>() / entropy.len().max(1) as f32
}

/// Graph output `name`'s integers, copied to the host, `n` of them.
fn read_i64s(
    rt: &mut dyn RuntimeBridge,
    output: &mut TensorMapHandle,
    name: &str,
    n: usize,
    what: &str,
) -> Vec<i64> {
    let tensor = rt.get_tensor_from_map(output, name);
    assert!(!tensor.is_null(), "the denoiser returned no {what} output");
    let host = rt.copy_tensor_to_host(&tensor);
    assert!(
        !host.is_null(),
        "the denoiser's {what} did not copy to the host"
    );
    let count = rt.tensor_num_elements(&host);
    assert_eq!(
        count, n,
        "the denoiser's {what} holds {count} values, not {n}"
    );
    // SAFETY: the host copy holds `count` elements of its dtype and outlives
    // the slice read from it.
    let data = unsafe { rt.tensor_data(&host) };
    match rt.tensor_dtype(&host) {
        // SAFETY: the runtime's host copies are aligned for their dtype.
        #[allow(clippy::cast_ptr_alignment)]
        Dtype::Int64 => unsafe { std::slice::from_raw_parts(data.cast::<i64>(), count) }.to_vec(),
        other => panic!("the denoiser's {what} is {other:?}, not int64"),
    }
}

/// Graph output `name`'s floats, copied to the host, `n` of them.
fn read_f32s(
    rt: &mut dyn RuntimeBridge,
    output: &mut TensorMapHandle,
    name: &str,
    n: usize,
    what: &str,
) -> Vec<f32> {
    let tensor = rt.get_tensor_from_map(output, name);
    assert!(!tensor.is_null(), "the denoiser returned no {what} output");
    let host = rt.copy_tensor_to_host(&tensor);
    assert!(
        !host.is_null(),
        "the denoiser's {what} did not copy to the host"
    );
    let count = rt.tensor_num_elements(&host);
    assert_eq!(
        count, n,
        "the denoiser's {what} holds {count} values, not {n}"
    );
    // SAFETY: as `read_i64s`.
    let data = unsafe { rt.tensor_data(&host) };
    match rt.tensor_dtype(&host) {
        // SAFETY: the runtime's host copies are aligned for their dtype.
        #[allow(clippy::cast_ptr_alignment)]
        Dtype::Float32 => unsafe { std::slice::from_raw_parts(data.cast::<f32>(), count) }.to_vec(),
        other => panic!("the denoiser's {what} is {other:?}, not float32"),
    }
}

/// Host categorical sampling over `probs` (renormalized) with `ids`, at
/// the inverse-CDF point `u` in `[0, 1)`: the first bucket whose cumulative
/// share passes `u` wins.
fn categorical(probs: &[f32], ids: &[i64], u: f32) -> i64 {
    let total: f32 = probs.iter().sum();
    let mut cdf = 0.0;
    for (p, id) in probs.iter().zip(ids) {
        cdf += p / total;
        if u < cdf {
            return *id;
        }
    }
    ids.last().copied().unwrap_or(0)
}

/// Entropy-bound acceptance (HF `EntropyBoundSampler`): accepts the
/// lowest-entropy canvas tokens whose sorted cumulative entropy minus the
/// head stays within `bound`; the accepted tokens take the categorical
/// sample, the rest are re-sampled uniformly over the vocabulary.
#[allow(clippy::cast_possible_wrap)] // vocab ids fit i64
fn accept_and_renoise(
    current: &mut [i64],
    sampled: &[i64],
    entropy: &[f32],
    bound: f32,
    vocab: u64,
    rng: &mut SplitMix64,
) {
    let n = current.len();
    // Argsort the entropies ascending, stable by index.
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| {
        entropy[a]
            .partial_cmp(&entropy[b])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    // The Python rule: `cumsum(H_sorted) - H_sorted <= bound`, so the head's
    // own entropy never counts against it.
    let mut accept = vec![false; n];
    let mut cum = 0.0f32;
    for &i in &order {
        let h = entropy[i];
        if cum > bound {
            break;
        }
        cum += h;
        accept[i] = true;
    }
    for i in 0..n {
        if accept[i] {
            current[i] = sampled[i];
        } else {
            current[i] = rng.below(vocab) as i64;
        }
    }
}

/// `SplitMix64`: the host RNG the canvas init and per-step categorical draw
/// from. Deterministic per seed; cross-stack parity with the Python
/// pipeline's RNG is explicitly not claimed.
struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// A uniform `u64` below `bound` (Lemire's rejection-free method).
    fn below(&mut self, bound: u64) -> u64 {
        let m = (u128::from(self.next())) * (u128::from(bound));
        (m >> 64) as u64
    }

    /// A uniform `f32` in `[0, 1)`.
    #[allow(clippy::cast_precision_loss)] // 24 bits of mantissa is the point
    fn next_f32(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u32 << 24) as f32
    }
}

#[cfg(test)]
#[allow(clippy::cast_possible_wrap)] // vocab ids fit i64
mod tests {
    use super::*;

    fn contract() -> BlockDiffusionContract {
        BlockDiffusionContract {
            canvas_length: 8,
            max_denoising_steps: 4,
            t_min: 0.4,
            t_max: 0.8,
            entropy_bound: 0.1,
            stability_threshold: 1,
            confidence_threshold: 0.005,
            pad_token_id: 0,
            top_k: 4,
            max_canvas_batch: 16,
        }
    }

    #[test]
    fn the_schedule_maps_step_to_temperature() {
        let c = contract();
        assert!((schedule_temperature(&c, 4) - 0.8).abs() < 1e-6);
        assert!((schedule_temperature(&c, 1) - (0.4 + 0.4 / 4.0)).abs() < 1e-6);
    }

    #[test]
    fn categorical_picks_the_inverse_cdf_bucket() {
        let probs = [0.5f32, 0.25, 0.25];
        let ids = [10i64, 20, 30];
        // u in [0, 0.5) -> 10; [0.5, 0.75) -> 20; [0.75, 1) -> 30.
        assert_eq!(categorical(&probs, &ids, 0.0), 10);
        assert_eq!(categorical(&probs, &ids, 0.49), 10);
        assert_eq!(categorical(&probs, &ids, 0.5), 20);
        assert_eq!(categorical(&probs, &ids, 0.74), 20);
        assert_eq!(categorical(&probs, &ids, 0.75), 30);
        // A u past the last bucket (rounding) falls back to the last id.
        assert_eq!(categorical(&probs, &ids, 0.999), 30);
    }

    #[test]
    fn entropy_bound_accepts_the_lowest_entropy_tokens() {
        let mut current = vec![7i64; 4];
        let sampled = vec![1i64, 2, 3, 4];
        // Entropies: token 0 lowest, token 3 highest.
        let entropy = [0.01f32, 0.05, 0.2, 0.9];
        let mut rng = SplitMix64::new(1);
        accept_and_renoise(&mut current, &sampled, &entropy, 0.1, 100, &mut rng);
        // Sorted [0.01, 0.05, 0.2, 0.9]; cumsum [0.01, 0.06, 0.26, 1.16];
        // the rule keeps the prefix whose cumsum stays within 0.1: the
        // first two. The rest renoise uniformly.
        assert_eq!(current[0], 1);
        assert_eq!(current[1], 2);
        assert!((0..100).contains(&current[2]));
        assert!((0..100).contains(&current[3]));
    }

    #[test]
    fn a_bound_below_every_entropy_accepts_only_the_head() {
        let mut current = vec![7i64; 2];
        let sampled = vec![1i64, 2];
        // Both entropies sit above the bound, so only the sorted head (the
        // token with no predecessors) is accepted; the other renoises.
        let entropy = [0.5f32, 0.6];
        let mut rng = SplitMix64::new(1);
        accept_and_renoise(&mut current, &sampled, &entropy, 0.1, 100, &mut rng);
        assert_eq!(current[0], 1);
        assert_ne!(current[1], 2);
        assert!((0..100).contains(&current[1]));
    }

    #[test]
    fn zero_entropy_tokens_are_accepted_even_at_a_zero_bound() {
        // The Python rule is `cumsum(H_sorted) - H_sorted <= bound`: a
        // token's own entropy never counts against it, so a zero-entropy
        // canvas accepts whole at bound 0.
        let mut current = vec![7i64; 2];
        let sampled = vec![1i64, 2];
        let entropy = [0.0f32, 0.0];
        let mut rng = SplitMix64::new(1);
        accept_and_renoise(&mut current, &sampled, &entropy, 0.0, 100, &mut rng);
        assert_eq!(current, vec![1, 2]);
    }

    #[test]
    fn the_argmax_history_ring_detects_stability() {
        // The ring holds `stability` steps of argmax; a canvas is stable
        // when every entry matches the current one.
        let stability = 2;
        let n = 3;
        let mut history: Vec<Vec<i64>> = vec![vec![-1; n]; stability];
        let argmax = vec![5i64, 6, 7];
        assert!(!history.iter().all(|h| h[..] == argmax[..]));
        history.rotate_left(1);
        history[stability - 1].copy_from_slice(&argmax);
        assert!(!history.iter().all(|h| h[..] == argmax[..]));
        history.rotate_left(1);
        history[stability - 1].copy_from_slice(&argmax);
        assert!(history.iter().all(|h| h[..] == argmax[..]));
    }

    #[test]
    fn canvas_init_reproduces_per_seed() {
        let a: Vec<i64> = {
            let mut rng = SplitMix64::new(42);
            (0..16).map(|_| rng.below(100) as i64).collect()
        };
        let b: Vec<i64> = {
            let mut rng = SplitMix64::new(42);
            (0..16).map(|_| rng.below(100) as i64).collect()
        };
        assert_eq!(a, b);
        let mut rng = SplitMix64::new(43);
        let c: Vec<i64> = (0..16).map(|_| rng.below(100) as i64).collect();
        assert_ne!(a, c);
        // Every id is in the vocabulary.
        assert!(a.iter().all(|&t| (0..100).contains(&t)));
    }
}
