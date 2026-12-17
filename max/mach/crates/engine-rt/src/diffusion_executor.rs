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
//! The diffusion executor: a manifest-driven N-stage interpreter riding the
//! engine loop at the [`Executor`] seam.
//!
//! One image request maps onto the token spine as follows. The prefill row
//! runs the text encode, seeds the initial latents from the request's seed,
//! and runs denoise step 0; each decode row runs one more denoise step; the
//! row that completes the last step chains the VAE decode in the same
//! `execute` call and lands the finished image in the
//! [`DiffusionOutputStore`]. Every row answers one token — the completed
//! step index — which is the progress signal the service streams, and the
//! request retires by the scheduler's ordinary `Length` countdown
//! (`max_new_tokens = num_denoise_steps`).
//!
//! Stage graphs, their I/O signatures, and the constant inputs all come from
//! the bundle manifest (`engine_core::diffusion`), so a graph-signature
//! change is a re-export, not a Rust edit. Stages partition into phases by
//! what they consume: a stage reading `token_ids`/`attention_mask` runs at
//! prefill, one reading `timestep`/`dt`/`prev_output` runs every denoise
//! step (in manifest order, `prev_output` chaining the previous stage's
//! output on-device), and the rest form the final tail after the last step.
//! The last step-stage's output becomes the next step's latents.
//!
//! Device state and residency:
//!
//! - Per-stage input maps are created once at `initialize` and kept; const
//!   tensors upload once, host-resident inputs (the VAE's shape carriers)
//!   wire once as borrowed CPU pointers, and the per-step scalars
//!   (`timestep`/`dt`/`guidance`) refresh in place — a 4-byte H2D into a
//!   persistent device scalar, or a host write when the MEF declares the
//!   input host-resident. This is the `PersistentInputMap` idiom applied
//!   per stage.
//! - Prompt tokens and the attention bias live in persistent device homes,
//!   fully rewritten per request.
//! - Flowing tensors (latents across steps, the text embeds, the chained
//!   `noise_pred`) stay device-resident as held output `TensorHandle`s:
//!   `get_tensor_from_map` returns an owned reference, so holding it keeps
//!   the buffer alive across dispatches — the same keepalive discipline the
//!   overlap path uses for in-flight outputs. Nothing round-trips the host
//!   between denoise steps; the one D2H is the finished image.
//! - Request lifecycle follows the recurrent-state-pool design
//!   (claim/release via [`SeatTable`]): a seat is claimed at prefill,
//!   released when the image lands, and stale seats (a cancelled request's)
//!   are reclaimed — dropping their held tensors and any uncollected store
//!   entry — before a new claim. The pool's zero-wipe half has no surface
//!   here: per-request device state is handle-owned and freed rather than
//!   recycled (the bridge exposes no device-to-device copy, so pooled
//!   latents/embeds homes would force the per-step host round-trip this
//!   design retires), and the persistent homes are fully overwritten before
//!   every read.

use std::{
    collections::HashMap,
    path::{Path, PathBuf},
    sync::Arc,
};

use engine_core::{
    Dtype,
    capi_handle::{CompiledModelHandle, ModelHandle, TensorHandle, TensorMapHandle},
    diffusion::{
        BUNDLE_SCHEMA_V2, DiffusionOutputStore, DiffusionParams, GeneratedImage, StageInput,
        StageInputKind, StageManifest, StagePlacement,
    },
    diffusion_schedule::{
        FLUX2_BASE_IMAGE_SEQ_LEN, FLUX2_BASE_SHIFT, FLUX2_MAX_IMAGE_SEQ_LEN, FLUX2_MAX_SHIFT,
        SigmaScheduleParams, attention_bias, seeded_normal_latents, sigma_schedule,
        timesteps_and_dts,
    },
    ready_batch::{ExecutionResult, ReadyBatch},
    request::RequestId,
    token::SampledToken,
    traits::{Executor, ExecutorFacts, RuntimeBridge, TensorSide},
};
use engine_safetensors::SafeTensorsFile;
use smallvec::SmallVec;
use tracing::info;

use crate::graph_input_stager::{DeviceBacking, GraphInputStager, InputDescriptor, as_bytes};

/// Parses the shared MAX dtype spelling used by bundle manifests.
pub(crate) fn parse_dtype(s: &str) -> Result<Dtype, String> {
    Dtype::from_max_name(s)
        .ok_or_else(|| format!("unsupported manifest dtype {s:?}; re-export the bundle"))
}

fn elem_count(shape: &[i64]) -> usize {
    shape
        .iter()
        .map(|&d| usize::try_from(d).expect("DiffusionParams::validate rejects negative dims"))
        .product()
}

/// f32 -> bf16 with round-to-nearest-even — how the exporting pipeline casts
/// the seeded latents to the transformer dtype.
// A 32-bit value shifted right by 16 fits u16; the truncating casts are the
// point of the conversion.
#[allow(clippy::cast_possible_truncation)]
fn f32_to_bf16_bits(x: f32) -> u16 {
    let bits = x.to_bits();
    if x.is_nan() {
        // Quiet NaN, preserving the sign; never produced by the generator,
        // handled so the cast is total.
        return ((bits >> 16) | 0x0040) as u16;
    }
    let rounding_bias = 0x7FFF + ((bits >> 16) & 1);
    (bits.wrapping_add(rounding_bias) >> 16) as u16
}

/// Which per-step scalar a refreshed slot carries.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ScalarKind {
    Timestep,
    Dt,
    Guidance,
}

/// A per-step scalar slot: refreshed in place before every dispatch.
struct ScalarSlot {
    kind: ScalarKind,
    /// The slot, staged through the stage's stager into its persistent device
    /// `[1]` f32 home before every dispatch. `None` for a host-declared input,
    /// whose backing cell in `host_cells` is rewritten directly.
    device: Option<usize>,
    /// Index into `LoadedStage::host_cells` when the input is host-resident.
    host_cell: Option<usize>,
}

/// A slot rewired every dispatch to a flowing tensor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FlowKind {
    Latents,
    TextEmbeds,
    PrevOutput,
}

/// One loaded stage: initialized model, persistent input map, and the wiring
/// plan derived from its manifest signature.
struct LoadedStage {
    name: String,
    /// Initialized model. Declared before `compiled` so it drops first — the
    /// MAX runtime requires the compiled program to outlive the model.
    model: ModelHandle,
    #[allow(dead_code)] // Held for lifetime only; `model` references into it.
    compiled: CompiledModelHandle,
    /// Registry payload pointers borrow this mmap during execution. Declared
    /// after both native handles so their destruction precedes its release.
    #[allow(dead_code)]
    weights: SafeTensorsFile,
    /// Persistent input map, fully wired at `initialize` except `flow` slots.
    map: TensorMapHandle,
    /// Everything wired once and kept alive for the map's lifetime: the
    /// const uploads.
    #[allow(dead_code)]
    pinned: Vec<TensorHandle>,
    /// The per-dispatch device inputs: the step scalars and the prompt's
    /// token and bias homes, keyed by slot. `Stable`, so the homes keep the
    /// addresses the map is wired to.
    stager: GraphInputStager<usize>,
    /// Host memory backing `wire_scalar_slot` wirings (host consts and host
    /// scalar cells). Boxed so addresses survive this vector growing.
    host_cells: Vec<Box<[u8]>>,
    scalars: Vec<ScalarSlot>,
    /// Slots rewired per dispatch, in slot order.
    flow: Vec<(usize, FlowKind)>,
    /// Slot of the padded prompt's device home (prefill stages).
    token_home: Option<usize>,
    token_elems: usize,
    /// Slot of the attention bias's device home (prefill stages).
    bias_home: Option<usize>,
    bias_elems: usize,
    /// The stage's primary output name (`outputs[0]`).
    output_name: String,
}

/// Per-request denoise state between engine-loop iterations.
struct JobState {
    /// Steps completed so far; also the next step to run.
    step: u32,
    num_denoise_steps: u32,
    guidance: f32,
    seed: u64,
    /// Current latents: the seeded upload at prefill, then each step's last
    /// stage output. Held so the device buffer stays alive across calls.
    latents: TensorHandle,
    /// The prefill stage's output, wired into every denoise step.
    embeds: TensorHandle,
    timesteps: Vec<f32>,
    dts: Vec<f32>,
}

/// Manifest-driven diffusion stage interpreter. Constructed by the boot path
/// from the served bundle's [`DiffusionParams`], then driven through the
/// ordinary [`Executor`] seam.
pub struct DiffusionExecutor {
    params: DiffusionParams,
    schedule: SigmaScheduleParams,
    latents_dtype: Dtype,
    latents_shape: Vec<i64>,
    /// Packed latent sequence length, the resolution input to the mu shift.
    image_seq_len: u32,
    stages: Vec<LoadedStage>,
    prefill_stages: Vec<usize>,
    step_stages: Vec<usize>,
    final_stages: Vec<usize>,
    seats: SeatTable,
    jobs: HashMap<RequestId, JobState>,
    store: Arc<DiffusionOutputStore>,
}

// SAFETY: every field is `Send`; the `CAPIHandle`s inside are `!Sync` by
// design. The executor is constructed and then handed to the single engine
// loop thread that owns it for its serving lifetime; the scheduler/tokio
// side never aliases it. Same opt-in convention as `engine_rt::Executor`,
// `RuntimeBridge`, and `GPUSampler`: documented single-thread-of-ownership,
// no shared `&self` calls that obtain raw pointers.
unsafe impl Sync for DiffusionExecutor {}

impl DiffusionExecutor {
    /// Builds the executor for a loaded bundle. GPU state is allocated in
    /// [`initialize`](Executor::initialize), not here.
    ///
    /// # Errors
    /// A schema v2 bundle, a bundle with a mesh-placed stage, or a malformed
    /// v1 stage contract. The CLI constructs this executor before
    /// `Engine::initialize` runs [`DiffusionParams::validate`].
    // One linear pass over independent structural invariants.
    #[allow(clippy::too_many_lines)]
    pub fn new(params: DiffusionParams) -> Result<Self, String> {
        let manifest = &params.manifest;
        if manifest.schema_version == BUNDLE_SCHEMA_V2 {
            let placeholders: Vec<&str> = manifest
                .stages
                .iter()
                .filter(|s| s.is_placeholder())
                .map(|s| s.name.as_str())
                .collect();
            let mut constructs = Vec::new();
            if !placeholders.is_empty() {
                constructs.push(format!("placeholder stages {placeholders:?}"));
            }
            if manifest.geometry.audio_video.is_some() {
                constructs.push("latent streams video/audio".to_string());
            }
            if let Some(output) = &manifest.output {
                constructs.push(format!("output {:?}", output.container).to_lowercase());
            }
            return Err(format!(
                "schema v2 (audio-video) bundles are served by AvDiffusionExecutor, not this executor: {}",
                constructs.join(", "),
            ));
        }
        let input_dtypes = manifest
            .stages
            .iter()
            .map(|stage| {
                stage
                    .inputs
                    .iter()
                    .map(|input| parse_dtype(&input.dtype))
                    .collect::<Result<Vec<_>, _>>()
            })
            .collect::<Result<Vec<_>, _>>()?;
        let mut prefill_stages = Vec::new();
        let mut step_stages = Vec::new();
        let mut final_stages = Vec::new();
        // The image executor wires one device per stage input map; a mesh
        // stage additionally needs one signal buffer per device appended after
        // its tensor inputs, which only the audio-video executor allocates.
        let mesh: Vec<&str> = manifest
            .stages
            .iter()
            .filter(|s| s.placement == StagePlacement::Mesh)
            .map(|s| s.name.as_str())
            .collect();
        if !mesh.is_empty() {
            return Err(format!(
                "stages {mesh:?} are placed on the mesh; multi-device stages are \
                 served by AvDiffusionExecutor, not this executor"
            ));
        }
        for (idx, stage) in manifest.stages.iter().enumerate() {
            let kinds: Vec<StageInputKind> = stage.inputs.iter().map(|i| i.kind).collect();
            if kinds
                .iter()
                .any(|k| matches!(k, StageInputKind::TokenIds | StageInputKind::AttentionMask))
            {
                prefill_stages.push(idx);
            } else if kinds.iter().any(|k| {
                matches!(
                    k,
                    StageInputKind::Timestep | StageInputKind::Dt | StageInputKind::PrevOutput
                )
            }) {
                step_stages.push(idx);
            } else {
                final_stages.push(idx);
            }
        }
        if prefill_stages.len() != 1 {
            return Err(format!(
                "the interpreter needs exactly one prefill (text-encode) stage; manifest declares {}",
                prefill_stages.len(),
            ));
        }
        if step_stages.is_empty() {
            return Err("the manifest declares no denoise (per-step) stage".to_string());
        }
        // Without a final stage, the last denoise step has no image to land.
        if final_stages.is_empty() {
            return Err("the manifest declares no final (image-producing) stage".to_string());
        }
        let phases_in_order = prefill_stages
            .iter()
            .chain(&step_stages)
            .chain(&final_stages)
            .copied()
            .collect::<Vec<_>>();
        if !phases_in_order.windows(2).all(|w| w[0] < w[1]) {
            return Err("manifest stages must be listed in dispatch order (prefill, then per-step, then final)".to_string());
        }
        let first_step = &manifest.stages[step_stages[0]];
        if first_step
            .inputs
            .iter()
            .any(|i| i.kind == StageInputKind::PrevOutput)
        {
            return Err(format!(
                "stage '{}' consumes prev_output but no stage precedes it in the step chain",
                first_step.name
            ));
        }

        // The latents signature every latents-consuming stage must agree on.
        let (latents_input, &latents_dtype) = manifest
            .stages
            .iter()
            .zip(&input_dtypes)
            .flat_map(|(stage, dtypes)| stage.inputs.iter().zip(dtypes))
            .find(|(input, _)| input.kind == StageInputKind::Latents)
            .ok_or_else(|| "no stage consumes latents; the bundle cannot denoise".to_string())?;
        let latents_shape = latents_input.shape.clone();
        if latents_shape.len() != 3 {
            return Err(format!(
                "latents inputs are packed [batch, seq, channels]; got {latents_shape:?}"
            ));
        }
        // Equal element counts can hide incompatible layouts ([1, 512, 128]
        // versus [1, 1024, 64]); a dtype change reinterprets the same bytes.
        for (stage, dtypes) in manifest.stages.iter().zip(&input_dtypes) {
            for (input, &dtype) in stage.inputs.iter().zip(dtypes) {
                if input.kind == StageInputKind::Latents {
                    if input.shape != latents_shape {
                        return Err(format!(
                            "stage '{}' declares a latents shape {:?} disagreeing with the bundle's {:?}",
                            stage.name, input.shape, latents_shape
                        ));
                    }
                    if dtype != latents_dtype {
                        return Err(format!(
                            "stage '{}' declares a latents dtype {dtype:?} disagreeing with the bundle's {latents_dtype:?}",
                            stage.name
                        ));
                    }
                }
            }
        }
        let image_seq_len = u32::try_from(latents_shape[1])
            .map_err(|_| format!("latent sequence length ({}) must fit u32", latents_shape[1]))?;

        let schedule = SigmaScheduleParams {
            use_empirical_mu: manifest.schedule.use_empirical_mu,
            use_dynamic_shifting: true,
            base_image_seq_len: FLUX2_BASE_IMAGE_SEQ_LEN,
            max_image_seq_len: FLUX2_MAX_IMAGE_SEQ_LEN,
            base_shift: FLUX2_BASE_SHIFT,
            max_shift: FLUX2_MAX_SHIFT,
            shift_terminal: manifest.schedule.shift_terminal,
        };

        let seats = manifest.geometry.batch_size as usize;
        Ok(Self {
            schedule,
            latents_dtype,
            latents_shape,
            image_seq_len,
            stages: Vec::new(),
            prefill_stages,
            step_stages,
            final_stages,
            seats: SeatTable::new(seats),
            jobs: HashMap::new(),
            // Seats + 1: a finished image whose service task has not yet
            // taken it must survive the NEXT request completing (delivery
            // and reclaim are the real cleanup paths; capacity is the
            // abandoned-image backstop, not the delivery mechanism).
            store: Arc::new(DiffusionOutputStore::new(seats + 1)),
            params,
        })
    }

    fn bundle_path(&self, rel: &str) -> PathBuf {
        self.params.bundle_dir.join(rel)
    }

    /// Loads one stage: MEF + weights registry, persistent map, static
    /// wiring (consts, homes, scalar slots), and the per-dispatch flow plan.
    // One linear pass over the input kinds, each arm wiring one kind;
    // splitting it would only scatter the per-kind wiring table.
    #[allow(clippy::too_many_lines)]
    fn load_stage(&self, rt: &mut dyn RuntimeBridge, stage: &StageManifest) -> LoadedStage {
        let n_devices = self.params.manifest.devices.ordinals.len();
        let (compiled, model, weights) =
            load_stage_model(rt, &self.params.bundle_dir, stage, n_devices);

        let mut map = rt.create_input_map(stage.inputs.len());
        let mut pinned = Vec::new();
        let mut host_cells: Vec<Box<[u8]>> = Vec::new();
        let mut scalars = Vec::new();
        let mut flow = Vec::new();
        let mut token_home = None;
        let mut token_elems = 0;
        let mut bias_home = None;
        let mut bias_elems = 0;
        let mut homes: Vec<InputDescriptor<usize>> = Vec::new();
        let home = |slot, dtype, input: &StageInput| {
            InputDescriptor::new(slot, dtype, &input.shape, &[0], &input.name)
        };

        for (slot, input) in stage.inputs.iter().enumerate() {
            let dtype =
                parse_dtype(&input.dtype).expect("dtypes checked in DiffusionExecutor::new");
            match input.kind {
                StageInputKind::Const => {
                    // Const payloads live at const/<name>.bin by convention;
                    // the manifest carries only the signature.
                    let path = self.bundle_path(&format!("const/{}.bin", input.name));
                    let bytes = std::fs::read(&path).unwrap_or_else(|e| {
                        panic!(
                            "stage '{}' const input '{}': {e} ({})",
                            stage.name,
                            input.name,
                            path.display(),
                        )
                    });
                    let expect = elem_count(&input.shape) * dtype.size_bytes();
                    assert_eq!(
                        bytes.len(),
                        expect,
                        "const '{}' carries {} bytes but {:?} {dtype:?} needs {expect}",
                        input.name,
                        bytes.len(),
                        input.shape,
                    );
                    if input.host {
                        // Host-resident graph input (the VAE's shape
                        // carriers): a borrowed CPU pointer, never uploaded.
                        let cell: Box<[u8]> = bytes.into_boxed_slice();
                        // SAFETY: the boxed allocation is owned by this
                        // stage and outlives the map; nothing writes it.
                        unsafe {
                            rt.wire_scalar_slot(
                                &mut map,
                                slot,
                                cell.as_ptr().cast_mut(),
                                &input.shape,
                                dtype,
                            );
                        }
                        host_cells.push(cell);
                    } else {
                        let tensor = rt.upload_to_gpu(&input.name, &bytes, &input.shape, dtype);
                        rt.wire_slot(&mut map, slot, &tensor);
                        pinned.push(tensor);
                    }
                }
                StageInputKind::TokenIds => {
                    assert_eq!(dtype, Dtype::Int64, "token_ids inputs are int64");
                    token_elems = elem_count(&input.shape);
                    assert_eq!(
                        token_elems, self.params.manifest.geometry.max_prompt_tokens as usize,
                        "token_ids shape {:?} disagrees with geometry.max_prompt_tokens",
                        input.shape,
                    );
                    homes.push(home(slot, dtype, input));
                    token_home = Some(slot);
                }
                StageInputKind::AttentionMask => {
                    assert_eq!(dtype, Dtype::Float32, "the attention bias is float32");
                    bias_elems = elem_count(&input.shape);
                    let padded = self.params.manifest.geometry.max_prompt_tokens as usize;
                    assert_eq!(
                        bias_elems,
                        padded * padded,
                        "attention bias shape {:?} is not [.., S, S] over \
                         max_prompt_tokens",
                        input.shape,
                    );
                    homes.push(home(slot, dtype, input));
                    bias_home = Some(slot);
                }
                StageInputKind::Timestep | StageInputKind::Dt | StageInputKind::Guidance => {
                    assert_eq!(dtype, Dtype::Float32, "step scalars are float32");
                    assert_eq!(
                        elem_count(&input.shape),
                        1,
                        "step scalar '{}' must hold one element",
                        input.name,
                    );
                    let kind = match input.kind {
                        StageInputKind::Timestep => ScalarKind::Timestep,
                        StageInputKind::Dt => ScalarKind::Dt,
                        _ => ScalarKind::Guidance,
                    };
                    if input.host {
                        let cell: Box<[u8]> = vec![0u8; 4].into_boxed_slice();
                        // SAFETY: the cell is stage-owned and outlives the
                        // map; refreshed only between dispatches on the one
                        // loop thread.
                        unsafe {
                            rt.wire_scalar_slot(
                                &mut map,
                                slot,
                                cell.as_ptr().cast_mut(),
                                &input.shape,
                                dtype,
                            );
                        }
                        host_cells.push(cell);
                        scalars.push(ScalarSlot {
                            kind,
                            device: None,
                            host_cell: Some(host_cells.len() - 1),
                        });
                    } else {
                        homes.push(home(slot, dtype, input));
                        scalars.push(ScalarSlot {
                            kind,
                            device: Some(slot),
                            host_cell: None,
                        });
                    }
                }
                StageInputKind::Latents => flow.push((slot, FlowKind::Latents)),
                StageInputKind::TextEmbeds => flow.push((slot, FlowKind::TextEmbeds)),
                StageInputKind::PrevOutput => flow.push((slot, FlowKind::PrevOutput)),
                StageInputKind::VideoLatents
                | StageInputKind::AudioLatents
                | StageInputKind::VideoImgRows
                | StageInputKind::VideoTimestep
                | StageInputKind::AudioTimestep
                | StageInputKind::VideoSigmaRatio
                | StageInputKind::AudioSigmaRatio
                | StageInputKind::TimestepTable
                | StageInputKind::TimestepIndex
                | StageInputKind::AdalnIndex
                | StageInputKind::RowSource
                | StageInputKind::RopeCos
                | StageInputKind::RopeSin
                | StageInputKind::CuSeqlens
                | StageInputKind::MaxSeqLen
                | StageInputKind::VideoTargetRows
                | StageInputKind::AudioRowIndex
                | StageInputKind::VaeRopeCos
                | StageInputKind::VaeRopeSin
                | StageInputKind::VaeTileRows
                | StageInputKind::VaeTileCols
                | StageInputKind::VaeRowC
                | StageInputKind::VaeRowU
                | StageInputKind::VaeColC
                | StageInputKind::VaeColL
                | StageInputKind::VaeWy
                | StageInputKind::VaeWx
                | StageInputKind::VaePrevTail
                | StageInputKind::VaeTemporalRamp
                | StageInputKind::MropePositionIds
                | StageInputKind::ImageEmbeds
                | StageInputKind::ImageTokenIndex
                | StageInputKind::DeepstackEmbeds
                | StageInputKind::PixelValues
                | StageInputKind::VisionPosWeights
                | StageInputKind::VisionPosIndices
                | StageInputKind::VisionRotPosIds
                | StageInputKind::VisionMaxGridSize
                | StageInputKind::ImageGridThw
                | StageInputKind::VisionCuSeqlens
                | StageInputKind::VisionMaxSeqlen
                | StageInputKind::KeyframeImage
                | StageInputKind::KeyframeEps => {
                    unreachable!("DiffusionExecutor::new refuses schema v2 bundles")
                }
            }
        }

        // The homes keep their full shape, so they are wired once here.
        let slots: Vec<usize> = homes.iter().map(|d| d.id).collect();
        let mut stager = GraphInputStager::new(rt, "_diffusion", homes, DeviceBacking::Stable);
        for slot in slots {
            let view = stager.view_full(rt, slot, 0);
            rt.wire_slot(&mut map, slot, view);
        }

        LoadedStage {
            name: stage.name.clone(),
            model,
            compiled,
            weights,
            map,
            pinned,
            stager,
            host_cells,
            scalars,
            flow,
            token_home,
            token_elems,
            bias_home,
            bias_elems,
            output_name: stage
                .outputs
                .first()
                .unwrap_or_else(|| panic!("stage '{}' declares no outputs", stage.name))
                .clone(),
        }
    }

    /// Refreshes a stage's per-step scalars and rewires its flow slots, then
    /// dispatches it. Returns the primary output handle (owned, so holding
    /// it keeps the device buffer alive).
    fn dispatch(
        rt: &mut dyn RuntimeBridge,
        batch_id: u64,
        stage: &mut LoadedStage,
        step: usize,
        job: &JobState,
        prev: Option<&TensorHandle>,
    ) -> TensorHandle {
        let mut st = stage.stager.begin(rt);
        for scalar in &mut stage.scalars {
            let value = match scalar.kind {
                ScalarKind::Timestep => job.timesteps[step],
                ScalarKind::Dt => job.dts[step],
                ScalarKind::Guidance => job.guidance,
            };
            if let Some(slot) = scalar.device {
                st.put_full(slot, &[value]);
            } else {
                let cell = &mut stage.host_cells
                    [scalar.host_cell.expect("host scalar has a backing cell")];
                cell.copy_from_slice(&value.to_le_bytes());
            }
        }
        let _sent = st.send();
        for (slot, kind) in &stage.flow {
            let tensor = match kind {
                FlowKind::Latents => &job.latents,
                FlowKind::TextEmbeds => &job.embeds,
                FlowKind::PrevOutput => {
                    prev.expect("prev_output slot on a stage with no predecessor (validated)")
                }
            };
            rt.wire_slot(&mut stage.map, *slot, tensor);
        }
        let mut out = rt.execute_model_with(batch_id, &stage.model, &mut stage.map);
        let tensor = rt.get_tensor_from_map(&mut out, &stage.output_name);
        assert!(
            !tensor.is_null(),
            "stage '{}' output '{}' missing from the execute output map",
            stage.name,
            stage.output_name,
        );
        tensor
    }

    /// One denoise step: the step-stage chain in manifest order, each
    /// stage's output feeding the next's `prev_output`, the last output
    /// becoming the next step's latents.
    fn run_denoise_step(&mut self, rt: &mut dyn RuntimeBridge, batch_id: u64, job: &mut JobState) {
        let step = job.step as usize;
        assert!(
            job.step < job.num_denoise_steps,
            "scheduler over-ran the step budget ({}/{})",
            job.step,
            job.num_denoise_steps,
        );
        let mut prev: Option<TensorHandle> = None;
        for &si in &self.step_stages {
            let stage = &mut self.stages[si];
            let out = Self::dispatch(rt, batch_id, stage, step, job, prev.as_ref());
            prev = Some(out);
        }
        job.latents = prev.expect("at least one step stage (validated)");
        job.step += 1;
    }

    /// The final tail (VAE decode) plus the one D2H, landing the image in
    /// the output store and releasing the request's seat.
    fn finish(&mut self, rt: &mut dyn RuntimeBridge, batch_id: u64, id: RequestId, job: &JobState) {
        let mut prev: Option<TensorHandle> = None;
        for &fi in &self.final_stages {
            let stage = &mut self.stages[fi];
            let out = Self::dispatch(rt, batch_id, stage, 0, job, prev.as_ref());
            prev = Some(out);
        }
        let image_tensor = prev.expect("bundle declares a final (vae) stage");

        let geometry = &self.params.manifest.geometry;
        let expect_len = geometry.width as usize * geometry.height as usize * 3;
        let rgb8 = read_stable(rt, &image_tensor, expect_len);
        self.store.insert(
            id,
            GeneratedImage {
                rgb8,
                width: geometry.width,
                height: geometry.height,
                seed: job.seed,
            },
        );
        self.seats.release(id);
    }

    /// Frees seats whose requests are no longer scheduled (cancelled
    /// mid-loop): their held tensors drop and any uncollected image goes
    /// with the seat. Runs only when a new claim finds the table full, so
    /// the common path pays nothing.
    fn reclaim_stale_seats(&mut self, batch: &ReadyBatch) {
        let live: SmallVec<[RequestId; 4]> = batch.sequences.iter().map(|s| s.id).collect();
        let stale: Vec<RequestId> = self
            .jobs
            .keys()
            .filter(|id| !live.contains(id))
            .copied()
            .collect();
        for id in stale {
            info!(
                request = id.0,
                "reclaiming a cancelled request's diffusion seat"
            );
            self.jobs.remove(&id);
            self.seats.release(id);
            self.store.remove(id);
        }
    }

    /// Prefill: pad + upload the prompt, build the attention bias, encode,
    /// seed the latents, and run denoise step 0 (the prefill row's token is
    /// step index 0 — `max_new_tokens = num_denoise_steps` counts it).
    fn run_prefill(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        batch: &ReadyBatch,
        id: RequestId,
        tokens: &[i64],
        job_params: &engine_core::diffusion::DiffusionJob,
    ) -> JobState {
        if !self.seats.has_free() && !self.seats.contains(id) {
            self.reclaim_stale_seats(batch);
        }
        self.seats
            .claim(id)
            .expect("scheduler admitted a diffusion request beyond the engine's seats");

        let geometry = &self.params.manifest.geometry;
        let padded_len = geometry.max_prompt_tokens as usize;
        assert!(
            tokens.len() <= padded_len,
            "prompt of {} tokens exceeds max_prompt_tokens ({padded_len}); \
             admission must bound it",
            tokens.len(),
        );
        let mut padded = vec![geometry.pad_token_id; padded_len];
        padded[..tokens.len()].copy_from_slice(tokens);
        let bias = attention_bias(tokens.len(), padded_len);

        let sigmas = sigma_schedule(
            &self.schedule,
            self.image_seq_len,
            job_params.num_denoise_steps,
        );
        let (timesteps, dts) = timesteps_and_dts(&sigmas);

        // Text encode through the prefill stage, with the prompt and bias
        // refreshed into their persistent homes.
        let pi = self.prefill_stages[0];
        let embeds = {
            let stage = &mut self.stages[pi];
            let token_home = stage.token_home.expect("prefill stage takes tokens");
            assert_eq!(stage.token_elems, padded.len());
            let mut st = stage.stager.begin(rt);
            st.put_full(token_home, &padded);
            if let Some(bias_home) = stage.bias_home {
                assert_eq!(stage.bias_elems, bias.len());
                st.put_full(bias_home, &bias);
            }
            let _sent = st.send();
            let mut out = rt.execute_model_with(batch.batch_id, &stage.model, &mut stage.map);
            let tensor = rt.get_tensor_from_map(&mut out, &stage.output_name);
            assert!(
                !tensor.is_null(),
                "stage '{}' output '{}' missing from the execute output map",
                stage.name,
                stage.output_name,
            );
            tensor
        };

        // Seeded initial latents, generated in the packed layout and cast to
        // the transformer dtype host-side.
        let normals = seeded_normal_latents(job_params.seed, elem_count(&self.latents_shape));
        let latents = match self.latents_dtype {
            Dtype::Float32 => rt.upload_to_gpu(
                "diffusion_latents_init",
                as_bytes(&normals),
                &self.latents_shape,
                Dtype::Float32,
            ),
            Dtype::Bfloat16 => {
                let bf16: Vec<u16> = normals.iter().map(|&v| f32_to_bf16_bits(v)).collect();
                rt.upload_to_gpu(
                    "diffusion_latents_init",
                    as_bytes(&bf16),
                    &self.latents_shape,
                    Dtype::Bfloat16,
                )
            }
            other => panic!("unsupported latents dtype {other:?}; re-export the bundle"),
        };

        let mut job = JobState {
            step: 0,
            num_denoise_steps: job_params.num_denoise_steps,
            guidance: job_params.guidance,
            seed: job_params.seed,
            latents,
            embeds,
            timesteps,
            dts,
        };
        self.run_denoise_step(rt, batch.batch_id, &mut job);
        job
    }
}

/// Loads a compiled stage's MEF and binds its weights by name. The returned
/// model must drop before the compiled program, and both before the weights
/// mmap its registry pointers borrow.
///
/// `n_devices` is the bundle's `devices.ordinals` count; a
/// [`StagePlacement::Mesh`] stage requires at least two (see
/// [`stage_bindings`]).
///
/// # Panics
/// On a placeholder stage, unreadable weights, a mesh stage in a one-device
/// bundle, or a declared weight the weights file cannot satisfy.
pub(crate) fn load_stage_model(
    rt: &mut dyn RuntimeBridge,
    bundle_dir: &Path,
    stage: &StageManifest,
    n_devices: usize,
) -> (CompiledModelHandle, ModelHandle, SafeTensorsFile) {
    let (Some(mef), Some(weights)) = (stage.mef.as_deref(), stage.weights.as_deref()) else {
        panic!("stage '{}' carries no artifact", stage.name);
    };
    let mef_path = bundle_dir.join(mef);
    let mef_str = mef_path.to_str().expect("bundle paths are UTF-8");
    info!(stage = %stage.name, mef = %mef_str, "loading diffusion stage");
    let compiled = rt.load_mef(mef_str);

    let weights = SafeTensorsFile::open(bundle_dir.join(weights))
        .unwrap_or_else(|e| panic!("stage '{}' weights: {e}", stage.name));
    let names_owned: Vec<String> = weights.tensors().keys().cloned().collect();
    let model = if names_owned.is_empty() {
        rt.init_mef(&compiled)
    } else {
        let bindings =
            stage_bindings(stage, &names_owned, n_devices).unwrap_or_else(|e| panic!("{e}"));
        let names: Vec<&str> = bindings.iter().map(|b| b.name.as_str()).collect();
        let ptrs: Vec<*const u8> = bindings
            .iter()
            .map(|b| {
                weights
                    .tensor_bytes(&b.entry)
                    .expect("a binding resolves to a file entry")
                    .as_ptr()
            })
            .collect();
        info!(
            stage = %stage.name,
            tensors = names.len(),
            placement = ?stage.placement,
            declared = !stage.external_weights.is_empty(),
            "binding stage weights"
        );
        // SAFETY: every pointer references the safetensors mmap, which the
        // caller keeps alive past the initialized model.
        unsafe { rt.init_mef_with_weights(&compiled, &names, &ptrs) }
    };
    (compiled, model, weights)
}

/// One registry entry a stage binds: the name its MEF looks up, and the
/// weights-file entry that holds its bytes.
///
/// `entry` is the same as `name` unless the file collapsed a replicated
/// weight, which is the only case where the two differ.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct StageBinding {
    pub name: String,
    pub entry: String,
}

/// The registry names a stage binds, resolved to their weights-file entries.
///
/// A MEF looks weights up by the names its graph declared, and the exporter
/// writes the stage's weights file from that same declaration -- so the
/// file's entries are the names to bind, for both placements. What
/// [`StageManifest::external_weights`] adds is the part the file cannot say:
/// which names the compiled graph actually asks for, so a bundle whose file
/// and graph disagree fails here, naming the weight, instead of at init
/// three seconds later with `unable to look up weight by name`.
///
/// Nothing is renamed. In particular a mesh stage does not expand a name to a
/// per-device `._shard.<i>` alias: a sequence-parallel graph declares one
/// external constant per weight and broadcasts it over the mesh, so an alias
/// addresses an entry the MEF never asks for -- the SP-2 init failure of
/// 2026-11-12 (`unable to look up weight by name:
/// transformer.final_layer.norm.weight`), where all 534 names were rewritten
/// and none matched.
///
/// The one exception is a graph that really does declare per-device shards:
/// its names are `<base>._shard.<i>` while the bundle stores the group once,
/// under `<base>`. Such a name resolves to the collapsed entry, which is the
/// one copy on disk and the same bytes for every rank.
///
/// This is also the CPU preflight: the dry-load test runs it for every stage
/// against the real weights file, so a name the file cannot satisfy fails
/// before a device is touched.
///
/// # Errors
/// A mesh stage in a one-device bundle; a declared name whose bytes are
/// neither in the file nor under its collapsed base name.
pub(crate) fn stage_bindings(
    stage: &StageManifest,
    file_names: &[String],
    n_devices: usize,
) -> Result<Vec<StageBinding>, String> {
    if stage.placement == StagePlacement::Mesh && n_devices < 2 {
        return Err(format!(
            "stage '{}' is placed on the mesh but the bundle registers {n_devices} \
             device(s)",
            stage.name
        ));
    }
    let have: std::collections::HashSet<&str> = file_names.iter().map(String::as_str).collect();
    // Every stored tensor, under its own name: the MEF can ask for any of
    // them, including the ones whose declaration only exists as a placeholder
    // that the compiler prefixes at the call site.
    let mut bindings: Vec<StageBinding> = file_names
        .iter()
        .map(|name| StageBinding {
            name: name.clone(),
            entry: name.clone(),
        })
        .collect();
    // Then any declared name the file does not hold under that spelling.
    for name in &stage.external_weights {
        if have.contains(name.as_str()) {
            continue;
        }
        let base = shard_base(name).filter(|b| have.contains(b));
        let Some(entry) = base else {
            return Err(format!(
                "stage '{}' (placement {}): its MEF looks up weight '{name}', and \
                 its weights file holds neither '{name}' nor a collapsed base of it; \
                 the {} entry(ies) it does hold are not what this graph declares",
                stage.name,
                match stage.placement {
                    StagePlacement::Primary => "primary",
                    StagePlacement::Mesh => "mesh",
                },
                file_names.len(),
            ));
        };
        bindings.push(StageBinding {
            name: name.clone(),
            entry: entry.to_owned(),
        });
    }
    Ok(bindings)
}

/// The base name of a per-device weight entry, i.e. `a.b` for `a.b._shard.3`,
/// or `None` when `name` carries no `._shard.<i>` infix.
///
/// The infix is `max.tensor.tensor.external_shard_names`'s: a graph that
/// declares a weight replicated on every device names each copy
/// `<name>._shard.<i>`, and the exporter stores the group once under the base
/// name.
fn shard_base(name: &str) -> Option<&str> {
    let (base, index) = name.rsplit_once("._shard.")?;
    (!index.is_empty() && index.bytes().all(|b| b.is_ascii_digit())).then_some(base)
}

/// One device's collective signal buffer for a mesh stage: the byte extent of
/// the stage MEF's signal slot, which follows the stage's tensor inputs.
///
/// Read from the compiled MEF's declared inputs — the graph, not the engine,
/// sizes the Lamport region `alloc_signal_buffer_on` initializes — and an
/// error when the bridge cannot report them: `Signals.NUM_BYTES`
/// ([`crate::persistent_input_map::SIGNAL_BYTES`]) is smaller than what the
/// mesh graphs declare, so defaulting to it would undersize the collectives.
pub(crate) fn mesh_signal_bytes(
    rt: &dyn RuntimeBridge,
    compiled: &CompiledModelHandle,
    stage: &str,
    slot: usize,
) -> Result<i64, String> {
    let declared = rt
        .submodel_tensors(compiled, None, TensorSide::Inputs)
        .and_then(|inputs| inputs.get(slot).cloned())
        .and_then(|tensor| {
            let elements = tensor
                .shape?
                .iter()
                .try_fold(1u64, |acc, dim| acc.checked_mul((*dim)?))?;
            elements.checked_mul(u64::try_from(tensor.dtype.size_bytes()).ok()?)
        })
        .and_then(|bytes| i64::try_from(bytes).ok())
        .filter(|&bytes| bytes > 0);
    declared.ok_or_else(|| {
        format!(
            "stage '{stage}' placement mesh: the MEF's signal input #{slot} has no \
             readable byte extent (its declared shape is missing, empty, or not \
             representable); the runtime cannot size the collective signal buffer from \
             Signals.NUM_BYTES, which the mesh graphs can exceed — re-export the bundle"
        )
    })
}

/// The engine's fixed seats for in-flight image requests: a seat is claimed at
/// prefill and released when the image lands or the request is cancelled.
struct SeatTable {
    seats: Vec<Option<RequestId>>,
}

impl SeatTable {
    fn new(seats: usize) -> Self {
        Self {
            seats: vec![None; seats],
        }
    }

    fn has_free(&self) -> bool {
        self.seats.iter().any(Option::is_none)
    }

    fn contains(&self, id: RequestId) -> bool {
        self.seats.contains(&Some(id))
    }

    /// The seat `id` holds, or a free one. Idempotent: a request that already
    /// holds a seat gets it back. `None` when every seat is taken.
    fn claim(&mut self, id: RequestId) -> Option<usize> {
        if let Some(seat) = self.seats.iter().position(|s| *s == Some(id)) {
            return Some(seat);
        }
        let seat = self.seats.iter().position(Option::is_none)?;
        self.seats[seat] = Some(id);
        Some(seat)
    }

    fn release(&mut self, id: RequestId) {
        for seat in &mut self.seats {
            if *seat == Some(id) {
                *seat = None;
            }
        }
    }
}

impl Executor for DiffusionExecutor {
    fn initialize(&mut self, rt: &mut dyn RuntimeBridge) {
        assert!(self.stages.is_empty(), "initialize() called twice");
        let manifests = self.params.manifest.stages.clone();
        let stages: Vec<LoadedStage> = manifests.iter().map(|s| self.load_stage(rt, s)).collect();
        self.stages = stages;
        info!(
            stages = self.stages.len(),
            steps_per_iteration = self.step_stages.len(),
            "diffusion stages loaded",
        );
    }

    fn execute(&mut self, rt: &mut dyn RuntimeBridge, batch: ReadyBatch) -> ExecutionResult {
        let mut sampled: SmallVec<[SmallVec<[SampledToken; 4]>; 32]> =
            SmallVec::with_capacity(batch.batch_size());

        // Row data is copied out so the borrow of `batch` does not pin
        // `self` while stages dispatch.
        let rows: Vec<(
            RequestId,
            bool,
            Vec<i64>,
            Arc<engine_core::diffusion::DiffusionJob>,
        )> = batch
            .sequences
            .iter()
            .map(|seq| {
                let job = seq.diffusion.clone().unwrap_or_else(|| {
                    panic!(
                        "request {} reached the diffusion executor without a \
                             diffusion job; only submit_image requests can be \
                             scheduled on a diffusion engine",
                        seq.id.0,
                    )
                });
                (seq.id, seq.is_prefilling, seq.active_tokens.to_vec(), job)
            })
            .collect();

        for (id, is_prefilling, tokens, job_params) in rows {
            let job = if is_prefilling {
                self.run_prefill(rt, &batch, id, &tokens, &job_params)
            } else {
                let mut job = self
                    .jobs
                    .remove(&id)
                    .expect("decode row without a diffusion job in flight");
                self.run_denoise_step(rt, batch.batch_id, &mut job);
                job
            };

            // The row's token is the step just completed (0-based); the
            // scheduler's Length countdown over num_denoise_steps retires the
            // request after the last one.
            let completed = job.step - 1;
            sampled.push(smallvec::smallvec![SampledToken::from_index(
                completed as usize
            )]);

            if job.step == job.num_denoise_steps {
                self.finish(rt, batch.batch_id, id, &job);
            } else {
                self.jobs.insert(id, job);
            }
        }

        ExecutionResult {
            batch,
            sampled_tokens: sampled,
            ..Default::default()
        }
    }

    fn warmup_graph_capture(&mut self, _rt: &mut dyn RuntimeBridge) {
        // Graph capture is rejected for diffusion at config validation;
        // dispatch overhead is negligible against multi-hundred-ms denoise
        // steps.
    }

    fn shutdown(&mut self) {
        self.jobs.clear();
        self.stages.clear();
    }

    fn graph_captured_count(&self) -> usize {
        0
    }

    fn facts(&self) -> ExecutorFacts {
        ExecutorFacts {
            diffusion_outputs: Some(Arc::clone(&self.store)),
            ..ExecutorFacts::default()
        }
    }
}

/// Copies `tensor` to the host, re-reading until two consecutive reads
/// agree, and returns its bytes.
///
/// `copy_tensor_to_host` can return before every producer of a dispatch
/// output has landed — reproduced on CUDA as a stale first cache line of the
/// VAE output; device events on the compute stream do not order it, and the
/// copy self-heals with time. The guarded double read on this single final
/// D2H is the honest posture until the runtime grows completion tracking
/// for that writer.
/// TODO(fabio): drop the stable-read guard once the MAX runtime's
/// copy-completion gap is fixed; the trigger is a runtime release whose
/// `M_copyTensorToDevice` orders behind the producing dispatch.
fn read_stable(rt: &mut dyn RuntimeBridge, tensor: &TensorHandle, expect_len: usize) -> Vec<u8> {
    let mut prev = read_once(rt, tensor, expect_len);
    for attempt in 0..500 {
        // Agreement between two copies is a heuristic, not a fence: separate
        // the compared reads in time so a producer still in flight has a
        // window to land between them, which is the observed self-healing
        // class. Only the runtime fix in the TODO above makes this a proof.
        std::thread::sleep(std::time::Duration::from_millis(2));
        let cur = read_once(rt, tensor, expect_len);
        if cur == prev {
            if attempt > 0 {
                info!(attempt, "image output stabilized after re-copy");
            }
            return cur;
        }
        prev = cur;
    }
    panic!("image output never stabilized across 500 re-copies");
}

fn read_once(rt: &mut dyn RuntimeBridge, tensor: &TensorHandle, expect_len: usize) -> Vec<u8> {
    let host = rt.copy_tensor_to_host(tensor);
    assert!(!host.is_null(), "image D2H copy failed");
    let dtype = rt.tensor_dtype(&host);
    assert_eq!(dtype, Dtype::Uint8, "the image output must be uint8");
    let n = rt.tensor_num_elements(&host);
    assert_eq!(
        n, expect_len,
        "image output carries {n} bytes but the bundle geometry needs {expect_len}",
    );
    // SAFETY: `host` is alive and unmutated for the duration of the copy.
    unsafe { std::slice::from_raw_parts(rt.tensor_data(&host), n) }.to_vec()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The W0b numeric bound for the two-device mesh toy: the spike measured
    /// `max_abs` 6.664276e-3 against numpy, and that is the bound, not a free
    /// choice.
    const NUMERIC_BOUND: f32 = 6.67e-3;

    #[test]
    fn bf16_cast_rounds_to_nearest_even() {
        assert_eq!(f32_to_bf16_bits(1.0), 0x3F80);
        assert_eq!(f32_to_bf16_bits(-1.0), 0xBF80);
        assert_eq!(f32_to_bf16_bits(0.0), 0x0000);
        // 1.0 + 2^-9 rounds down to 1.0 (tie to even); 1.0 + 3 * 2^-10
        // rounds up to the next bf16.
        assert_eq!(f32_to_bf16_bits(f32::from_bits(0x3F80_8000)), 0x3F80);
        assert_eq!(f32_to_bf16_bits(f32::from_bits(0x3F80_C000)), 0x3F81);
        assert!(f32_to_bf16_bits(f32::NAN) & 0x7FC0 != 0);
    }

    /// The CPU half of the bundle dry-load: every compiled stage's declared
    /// weight names must be satisfiable from its own weights file under its
    /// placement, with no device touched. This is the check SP-2 failed.
    #[test]
    #[ignore = "needs an exported H3 bundle in H3_BUNDLE_DIR"]
    fn h3_bundle_weight_names_dry_load() {
        let dir = PathBuf::from(std::env::var("H3_BUNDLE_DIR").expect("set H3_BUNDLE_DIR"));
        let params = DiffusionParams::load(&dir).unwrap_or_else(|e| panic!("load: {e}"));
        let manifest = &params.manifest;
        let n_devices = manifest.devices.ordinals.len();
        eprintln!(
            "bundle {} registers {n_devices} device(s)",
            manifest.model_id
        );
        let mut checked = 0;
        for stage in &manifest.stages {
            let Some((mef, _, weights)) = stage.artifact().expect("whole artifact") else {
                eprintln!("{}: placeholder", stage.name);
                continue;
            };
            assert!(
                dir.join(mef).is_file(),
                "stage '{}' MEF {mef} missing",
                stage.name
            );
            let file = SafeTensorsFile::open(dir.join(weights))
                .unwrap_or_else(|e| panic!("stage '{}' weights {weights}: {e}", stage.name));
            let file_names: Vec<String> = file.tensors().keys().cloned().collect();
            let bindings = stage_bindings(stage, &file_names, n_devices)
                .unwrap_or_else(|e| panic!("stage '{}' cannot bind its weights: {e}", stage.name));
            let collapsed = bindings.iter().filter(|b| b.name != b.entry).count();
            eprintln!(
                "{}: {:?} binds {} name(s) from {} stored tensor(s), {} from a \
                 collapsed base, declared {} name(s)",
                stage.name,
                stage.placement,
                bindings.len(),
                file_names.len(),
                collapsed,
                stage.external_weights.len(),
            );
            checked += 1;
        }
        assert!(checked > 0, "the bundle binds no compiled stage");
    }

    /// Boots the bridge the way the CLI's diffusion path does and binds
    /// every compiled stage's MEF to its weights, without the executor,
    /// which refuses schema v2 until v2 serving lands.
    #[test]
    #[ignore = "needs a GPU and an exported H3 bundle in H3_BUNDLE_DIR"]
    fn h3_bundle_dry_load_gpu() {
        let dir = PathBuf::from(std::env::var("H3_BUNDLE_DIR").expect("set H3_BUNDLE_DIR"));
        let params = DiffusionParams::load(&dir).unwrap_or_else(|e| panic!("load: {e}"));
        let manifest = &params.manifest;
        let main = manifest
            .stages
            .iter()
            .find(|s| s.name == "denoise_predict")
            .and_then(|s| s.mef.as_deref())
            .expect("denoise_predict MEF is the bridge's main-model shim");
        let config = engine_core::config::Config {
            model_path: dir.join(main).to_str().expect("UTF-8").to_owned(),
            weights_path: dir.join("main_weights").to_str().expect("UTF-8").to_owned(),
            max_batch_size: 1,
            max_seq_len: (manifest.geometry.max_prompt_tokens + manifest.schedule.max_steps + 1)
                as usize,
            device_memory_utilization: 0.0,
            gpu_ordinal: manifest.devices.ordinals[0] as usize,
            device_ordinals: manifest
                .devices
                .ordinals
                .iter()
                .map(|&o| o as usize)
                .collect(),
            ..engine_core::config::Config::default()
        };
        let model = engine_core::ModelParams {
            name: manifest.model_id.clone(),
            kv_cache_configs: smallvec::smallvec![],
            vocab_size: manifest.geometry.vocab_size as usize,
            eos_token_ids: smallvec::smallvec![],
            ..engine_core::ModelParams::default()
        };
        let mut rt = crate::runtime_bridge::RuntimeBridge::new();
        rt.initialize(&config, &model);
        let n_devices = manifest.devices.ordinals.len();
        for stage in &manifest.stages {
            let Some((mef, _, _)) = stage.artifact().expect("whole artifact") else {
                continue;
            };
            let (_compiled, _model, weights) = load_stage_model(&mut rt, &dir, stage, n_devices);
            eprintln!(
                "{}: loaded from {mef} with {} weights",
                stage.name,
                weights.tensors().len()
            );
        }
    }

    /// The loader, on real GPUs, against the W0b two-device toy: a mesh stage
    /// whose bundle stores its replicated weight **once** must bind, size its
    /// signal buffers from the MEF, and produce the same bits as the same
    /// arithmetic on one device.
    ///
    /// `MACH_MESH_TOY_DIR` holds the W0b export (`spike.mef`, `ref.mef`,
    /// `x.safetensors`, `ref_bf16.bin`, `meta.json`) plus
    /// `spike.weights.one-copy.safetensors`, the collapsed file the exporter now
    /// writes; `MACH_MESH_TOY_DEVICES` is the ordinal list (default `0,1`).
    #[test]
    #[ignore = "GPU: needs two free GPUs and the W0b toy export in MACH_MESH_TOY_DIR"]
    #[allow(clippy::too_many_lines)] // One GPU scenario, read top to bottom.
    fn mesh_stage_binds_one_copy_and_runs_gpu() {
        let dir = PathBuf::from(std::env::var("MACH_MESH_TOY_DIR").expect("set MACH_MESH_TOY_DIR"));
        let ordinals: Vec<usize> = std::env::var("MACH_MESH_TOY_DEVICES")
            .unwrap_or_else(|_| String::from("0,1"))
            .split(',')
            .filter(|s| !s.is_empty())
            .map(|s| s.parse().expect("ordinals are integers"))
            .collect();
        let meta: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(dir.join("meta.json")).expect("meta.json"),
        )
        .expect("meta.json parses");
        let seq = meta["seq"].as_i64().expect("seq");
        let heads = meta["heads"].as_i64().expect("heads");
        let head_dim = meta["head_dim"].as_i64().expect("head_dim");
        let w0b_signal_bytes = meta["signal_buffer_bytes"]
            .as_i64()
            .expect("signal_buffer_bytes");
        let out_len = usize::try_from(seq * heads * head_dim * 2).expect("output bytes");

        // The runtime is a C API: when it refuses a device set it can exit the
        // process without a Rust panic, so say where we are first.
        eprintln!(
            "open: ordinals={ordinals:?} CUDA_VISIBLE_DEVICES={:?}",
            std::env::var("CUDA_VISIBLE_DEVICES").ok()
        );
        crate::ensure_mojo_jit_lib_paths();
        let mut rt = crate::runtime_bridge::RuntimeBridge::open(&ordinals)
            .unwrap_or_else(|e| panic!("bridge open on {ordinals:?}: {e}"));
        eprintln!("open: ready");
        // The W0b toy graph declares one replicated weight per device
        // (`<base>._shard.<i>`, `external_shard_names`'s spelling) and its
        // export stores the group once under the base name, so the manifest
        // records the per-device names and the loader resolves them to that
        // one copy.
        let stored = SafeTensorsFile::open(dir.join("spike.weights.one-copy.safetensors"))
            .expect("one-copy weights");
        let base = stored
            .tensors()
            .keys()
            .next()
            .expect("one stored weight")
            .clone();
        drop(stored);
        let declared: Vec<String> = (0..ordinals.len())
            .map(|device| format!("{base}._shard.{device}"))
            .collect();
        let stage: StageManifest = serde_json::from_value(serde_json::json!({
            "name": "spike",
            "placement": "mesh",
            "mef": "spike.mef",
            "weights": "spike.weights.one-copy.safetensors",
            "external_weights": declared,
            "inputs": [],
            "outputs": ["output0"],
        }))
        .expect("stage manifest");
        let (compiled, model, weights) = load_stage_model(&mut rt, &dir, &stage, ordinals.len());
        assert_eq!(
            weights.tensors().len(),
            1,
            "the bundle stores the replicated weight once: {:?}",
            weights.tensors().keys().collect::<Vec<_>>()
        );
        eprintln!(
            "one-copy file: {:?}, bound as {declared:?} over {} devices",
            weights.tensors().keys().collect::<Vec<_>>(),
            ordinals.len()
        );
        // The signal slot the MEF declares must size the buffers: the extent
        // is the graph's, not a constant this executor picked.
        let signal_bytes = mesh_signal_bytes(&rt, &compiled, "spike", 1)
            .expect("the MEF declares its signal slot");
        eprintln!("signal extent: MEF slot 1 = {signal_bytes} B, W0b meta = {w0b_signal_bytes} B");
        assert_eq!(
            signal_bytes, w0b_signal_bytes,
            "the declared slot must match the extent W0b measured"
        );

        let signals: Vec<TensorHandle> = ordinals
            .iter()
            .map(|&device| {
                rt.alloc_signal_buffer_on(&format!("_mesh_signal_d{device}"), signal_bytes, device)
            })
            .collect();
        let x_file = SafeTensorsFile::open(dir.join("x.safetensors")).expect("x.safetensors");
        let x_bytes = x_file.tensor_bytes("x").expect("x tensor").to_vec();
        let x = rt.upload_to_gpu_on(
            "mesh_x",
            &x_bytes,
            &[seq, heads, head_dim],
            Dtype::Bfloat16,
            0,
        );
        assert!(!x.is_null(), "input upload");
        let mut map = rt.create_input_map(1 + signals.len());
        rt.wire_slot(&mut map, 0, &x);
        for (i, signal) in signals.iter().enumerate() {
            rt.wire_slot(&mut map, 1 + i, signal);
        }
        let mut out_map = rt.execute_model_with(0, &model, &mut map);
        let out = rt.get_tensor_from_map(&mut out_map, "output0");
        assert!(!out.is_null(), "no output0 in the executed map");
        assert_eq!(rt.tensor_dtype(&out), Dtype::Bfloat16, "output dtype");
        let host = rt.copy_tensor_to_host(&out);
        assert!(!host.is_null(), "D2H copy");
        let n = rt.tensor_num_elements(&host) * 2;
        assert_eq!(n, out_len, "output carries {n} bytes, expected {out_len}");
        // SAFETY: `host` is alive and unmutated for the duration of the copy.
        let got = unsafe { std::slice::from_raw_parts(rt.tensor_data(&host), n) }.to_vec();
        // `weights` and `compiled` own the mmap and the handles: they outlive
        // the execute above.
        assert_eq!(
            weights.tensors().len(),
            1,
            "the one-copy file must not grow a second entry"
        );

        // The bit-exact baseline is the W0b single-device graph: run `ref.mef`
        // on one device and require equality, exactly the `ref_bit_equal`
        // comparison W0b made. `ref_bf16.bin` is the numpy reference and is
        // *not* expected to match bit for bit (32 of 131,072 values one ULP
        // off), so it is a bound instead: `<= 6.67e-3`, W0b's own measurement.
        let ref_stage: StageManifest = serde_json::from_value(serde_json::json!({
            "name": "ref",
            "placement": "primary",
            "mef": "ref.mef",
            "weights": "ref.weights.safetensors",
            "inputs": [],
            "outputs": ["output0"],
        }))
        .expect("ref stage manifest");
        let (ref_compiled, ref_model, ref_weights) = load_stage_model(&mut rt, &dir, &ref_stage, 1);
        assert_eq!(
            ref_weights.tensors().len(),
            1,
            "the one-device toy's weights"
        );
        eprintln!("one-device reference: ref.mef + ref.weights.safetensors loaded");
        let ref_x = rt.upload_to_gpu_on(
            "ref_x",
            &x_bytes,
            &[seq, heads, head_dim],
            Dtype::Bfloat16,
            0,
        );
        assert!(!ref_x.is_null(), "reference input upload");
        let mut ref_map = rt.create_input_map(1);
        rt.wire_slot(&mut ref_map, 0, &ref_x);
        let mut ref_out_map = rt.execute_model_with(0, &ref_model, &mut ref_map);
        let ref_out = rt.get_tensor_from_map(&mut ref_out_map, "output0");
        assert!(!ref_out.is_null(), "no output0 in the reference map");
        let ref_host = rt.copy_tensor_to_host(&ref_out);
        assert!(!ref_host.is_null(), "reference D2H copy");
        assert_eq!(rt.tensor_num_elements(&ref_host) * 2, out_len);
        // SAFETY: `ref_host` is alive and unmutated for the duration of the copy.
        let want = unsafe { std::slice::from_raw_parts(rt.tensor_data(&ref_host), n) }.to_vec();

        // W0b's gate, not a free choice: see `NUMERIC_BOUND`.
        let numeric = std::fs::read(dir.join("ref_bf16.bin")).expect("ref_bf16.bin");
        let bf16 = |b: &[u8]| f32::from_bits(u32::from(u16::from_le_bytes([b[0], b[1]])) << 16);
        let max_abs = got
            .as_chunks::<2>()
            .0
            .iter()
            .zip(numeric.as_chunks::<2>().0.iter())
            .map(|(a, b)| (bf16(a) - bf16(b)).abs())
            .fold(0.0f32, f32::max);

        let bit_equal = got == want;
        eprintln!(
            "MESH-LOADER-RESULT bit_equal={bit_equal} ref_max_abs={max_abs:.3e} bytes={n} \
             files=1 aliases={} signal_bytes={signal_bytes}",
            ordinals.len()
        );
        assert_eq!(
            got, want,
            "the two-device mesh run must be bit-identical to the same arithmetic on one device"
        );
        assert!(
            max_abs <= NUMERIC_BOUND,
            "the mesh run is {max_abs:.3e} from the numeric reference, above the {NUMERIC_BOUND:.2e} W0b measured"
        );
        drop((ref_weights, ref_compiled));
    }

    fn stage(name: &str, placement: StagePlacement, external: &[&str]) -> StageManifest {
        StageManifest {
            name: name.to_string(),
            placement,
            mef: Some(format!("{name}.mef")),
            mef_sha256: Some("0".repeat(64)),
            weights: Some(format!("{name}.weights.safetensors")),
            external_weights: external.iter().map(|s| (*s).to_string()).collect(),
            inputs: vec![],
            outputs: vec!["output0".to_string()],
            output_streams: std::collections::BTreeMap::new(),
        }
    }

    /// The regression: a mesh stage binds its file's names and invents no
    /// per-device alias. SP-2 failed at init because the loader rewrote all
    /// 534 names to `._shard.<i>` and the MEF asks for the names it declared.
    #[test]
    fn a_mesh_stage_binds_the_names_in_its_weights_file() {
        let file_names = vec![
            "transformer.final_layer.norm.weight".to_owned(),
            "transformer.blocks.0.attn.qkv_proj.weight".to_owned(),
        ];
        // The manifest declares one of the two: a placeholder the compiler
        // prefixes at the call site is a name the file holds but the receipt
        // cannot spell, so the receipt must never shrink the binding set.
        let stage = stage(
            "denoise_compute",
            StagePlacement::Mesh,
            &["transformer.final_layer.norm.weight"],
        );
        let bindings = stage_bindings(&stage, &file_names, 2).expect("names bind");
        assert_eq!(
            bindings,
            file_names
                .iter()
                .map(|n| StageBinding {
                    name: n.clone(),
                    entry: n.clone(),
                })
                .collect::<Vec<_>>(),
            "one entry per stored tensor, no alias, nothing dropped"
        );
    }

    /// A declared name the file holds under a prefixed spelling: the binding
    /// still covers every entry, and the declared name resolves to its own
    /// entry rather than being dropped or aliased.
    #[test]
    fn a_declared_name_adds_nothing_when_the_file_holds_it() {
        let file_names = vec!["transformer.blocks.0.adaln_proj.linear.weight".to_owned()];
        let stage = stage(
            "denoise_compute",
            StagePlacement::Mesh,
            &["transformer.blocks.0.adaln_proj.linear.weight"],
        );
        let bindings = stage_bindings(&stage, &file_names, 2).expect("names bind");
        assert_eq!(
            bindings.len(),
            1,
            "one stored entry, bound once: {bindings:?}"
        );
        assert_eq!(bindings[0].name, bindings[0].entry);
    }

    /// The old rule, kept as a test so the regression stays reproducible: with
    /// every name expanded to `._shard.<i>`, the declaration no longer binds.
    #[test]
    fn the_old_per_device_alias_rule_cannot_satisfy_a_declared_name() {
        let file_names = ["transformer.final_layer.norm.weight".to_owned()];
        let aliased: Vec<String> = (0..2)
            .map(|d| format!("transformer.final_layer.norm.weight._shard.{d}"))
            .collect();
        // What the MEF asks for is the declared name, not the alias.
        assert!(!aliased.iter().any(|a| a == &file_names[0]));
        let stage = stage(
            "denoise_compute",
            StagePlacement::Mesh,
            &["transformer.final_layer.norm.weight"],
        );
        // With the declared names the same file binds, so the declaration --
        // not the alias -- is what a bundle must carry.
        assert!(
            stage_bindings(&stage, &aliased, 2)
                .expect_err("aliases are not the declared name")
                .contains("holds neither")
        );
    }

    /// A graph that does declare per-device shards records those names, and
    /// the collapsed one-copy file satisfies them (the W0b toy's shape).
    #[test]
    fn a_declared_shard_name_resolves_to_the_collapsed_entry() {
        let file_names = vec!["linear.weight".to_owned()];
        let stage = stage(
            "denoise_compute",
            StagePlacement::Mesh,
            &["linear.weight._shard.0", "linear.weight._shard.1"],
        );
        let bindings = stage_bindings(&stage, &file_names, 2).expect("collapsed base binds");
        assert_eq!(
            bindings
                .iter()
                .map(|b| (b.name.as_str(), b.entry.as_str()))
                .collect::<Vec<_>>(),
            [
                ("linear.weight", "linear.weight"),
                ("linear.weight._shard.0", "linear.weight"),
                ("linear.weight._shard.1", "linear.weight"),
            ],
            "the stored entry plus both declared names, all one copy"
        );
    }

    /// A bundle exported before the field existed binds its file's names
    /// verbatim, which is what the file holds.
    #[test]
    fn a_manifest_without_declared_names_binds_the_file_names() {
        let file_names = vec!["linear.weight".to_owned(), "linear.bias".to_owned()];
        let stage = stage("denoise_compute", StagePlacement::Mesh, &[]);
        let bindings = stage_bindings(&stage, &file_names, 2).expect("file names bind");
        assert_eq!(
            bindings.iter().map(|b| b.name.as_str()).collect::<Vec<_>>(),
            ["linear.weight", "linear.bias"]
        );
    }

    #[test]
    fn a_declared_name_the_file_lacks_is_named() {
        let file_names = vec!["linear.weight".to_owned()];
        let stage = stage("denoise_compute", StagePlacement::Mesh, &["linear.bias"]);
        let err = stage_bindings(&stage, &file_names, 2).expect_err("missing name");
        assert!(err.contains("looks up weight 'linear.bias'"), "{err}");
        assert!(err.contains("placement mesh"), "{err}");
    }

    #[test]
    fn a_mesh_stage_in_a_one_device_bundle_is_refused() {
        let file_names = vec!["linear.weight".to_owned()];
        let stage = stage("denoise_compute", StagePlacement::Mesh, &["linear.weight"]);
        let err = stage_bindings(&stage, &file_names, 1).expect_err("one device");
        assert!(err.contains("registers 1 device"), "{err}");
    }

    #[test]
    fn a_one_device_bundle_binds_every_entry_once() {
        let file_names = vec!["linear.weight".to_owned()];
        let stage = stage("denoise_predict", StagePlacement::Primary, &[]);
        let bindings = stage_bindings(&stage, &file_names, 1).expect("primary binds");
        assert_eq!(bindings.len(), 1);
        assert_eq!(shard_base("linear.weight"), None);
        assert_eq!(shard_base("linear.weight._shard.3"), Some("linear.weight"));
        assert_eq!(shard_base("linear.weight._shard.x"), None);
    }

    #[test]
    fn mesh_signal_bytes_reads_the_declared_slot() {
        use engine_core::{Dtype, traits::DeclaredTensor};
        let bridge = engine_core::test_util::FakeBridge::new();
        let compiled = engine_core::capi_handle::CompiledModelHandle::test_sentinel(1);
        // Not a declared extent any of these ways: a bridge that reports no
        // shapes must fail the boot, since Signals.NUM_BYTES (269,484,032 B) is
        // smaller than the 294,387,728 B the H3 graphs declare.
        let err = mesh_signal_bytes(&bridge, &compiled, "denoise_compute", 1)
            .expect_err("no introspectable extent is an error, not a default");
        assert!(err.contains("'denoise_compute'"), "{err}");
        assert!(err.contains("signal input #1"), "{err}");
        bridge.set_submodel_tensors(
            "",
            TensorSide::Inputs,
            vec![
                DeclaredTensor {
                    dtype: Dtype::Bfloat16,
                    shape: Some(vec![Some(4), Some(8)]),
                    device: None,
                },
                DeclaredTensor {
                    dtype: Dtype::Uint8,
                    shape: Some(vec![Some(1024)]),
                    device: None,
                },
            ],
        );
        assert_eq!(
            mesh_signal_bytes(&bridge, &compiled, "denoise_compute", 1),
            Ok(1024)
        );
    }

    /// A slot the MEF does not declare (past its inputs), or one whose declared
    /// shape is not a positive byte extent, is the same error — named after the
    /// stage and the input, never a silent `Signals.NUM_BYTES`.
    #[test]
    fn mesh_signal_bytes_refuses_an_unreadable_extent() {
        use engine_core::{Dtype, traits::DeclaredTensor};
        let bridge = engine_core::test_util::FakeBridge::new();
        let compiled = engine_core::capi_handle::CompiledModelHandle::test_sentinel(1);
        let declared = |shape: Option<Vec<Option<u64>>>| DeclaredTensor {
            dtype: Dtype::Bfloat16,
            shape,
            device: None,
        };
        bridge.set_submodel_tensors(
            "",
            TensorSide::Inputs,
            vec![
                declared(Some(vec![Some(4)])),
                // The signal slot, declared with no shape.
                declared(None),
            ],
        );
        let err = mesh_signal_bytes(&bridge, &compiled, "vae_decode", 1)
            .expect_err("an unshaped signal slot is an error");
        assert!(err.contains("'vae_decode'"), "{err}");
        assert!(err.contains("signal input #1"), "{err}");
        let err = mesh_signal_bytes(&bridge, &compiled, "vae_decode", 7)
            .expect_err("a slot past the MEF's inputs is an error");
        assert!(err.contains("signal input #7"), "{err}");
        // A zero-byte extent cannot size a buffer either.
        bridge.set_submodel_tensors(
            "",
            TensorSide::Inputs,
            vec![declared(Some(vec![Some(4)])), declared(Some(vec![Some(0)]))],
        );
        assert!(
            mesh_signal_bytes(&bridge, &compiled, "vae_decode", 1).is_err(),
            "a zero-byte extent is an error"
        );
    }
}
