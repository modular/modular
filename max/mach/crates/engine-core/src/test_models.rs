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
//! Model fixtures shared by the engine crates' tests. Gated like
//! `test_spec_boot`, not inside `test_util`, so engine-core's own tests reach
//! it through `cfg(test)` without the `test-util` feature.

use std::num::NonZeroUsize;

use smallvec::smallvec;

use crate::{
    Dcp, Dtype, KvAttn, KvQuant, KvStorage, ModalityTokens, ModelParams, MultimodalTokens,
    config::{
        Cardinality, DispatchMetadataSchema, ExtraInputKind, ExtraInputSpec, InputSlotMap,
        KVCacheConfig, VisionFamily, WeightAdaptation,
    },
};

/// Gemma 4's multimodal token ids, as its `config.json` declares them
/// (`image_token_id` 258880, `boi_token_id` 255999, `eoi_token_id` 258882,
/// `video_token_id` 258884), for tests of the `gemma4` preprocessing profile.
/// A video frame takes the image markers.
pub const GEMMA4_MULTIMODAL_TOKENS: MultimodalTokens = MultimodalTokens {
    image: ModalityTokens {
        soft_token_id: 258_880,
        begin_token_id: Some(255_999),
        end_token_id: Some(258_882),
    },
    video: Some(ModalityTokens {
        soft_token_id: 258_884,
        begin_token_id: Some(255_999),
        end_token_id: Some(258_882),
    }),
    video_span: None,
};

/// MiniMax-M3's multimodal token ids (`added_tokens.json`: `]<]image[>[`
/// 200025, `]<]video[>[` 200026, `]<]start of image[>[` 200029,
/// `]<]end of image[>[` 200030; the same in every M3 and M3.1 checkpoint),
/// for tests of the `minimax-m3` preprocessing profile. Image and video runs
/// both take the image markers.
pub const MINIMAX_M3_MULTIMODAL_TOKENS: MultimodalTokens = MultimodalTokens {
    image: ModalityTokens {
        soft_token_id: 200_025,
        begin_token_id: Some(200_029),
        end_token_id: Some(200_030),
    },
    video: Some(ModalityTokens {
        soft_token_id: 200_026,
        begin_token_id: Some(200_029),
        end_token_id: Some(200_030),
    }),
    video_span: None,
};

/// A short-convolution hybrid shaped like Inkling-Small: a global and a
/// sliding-window KV group, and eight coupled recurrent leaves, a `[3, width]`
/// f32 ring per (layer kind, conv site). The K and V widths split under tensor
/// parallelism; the two residual sites hold full width on every device. The
/// pooled run starts at slot 17, after the two seven-slot KV groups.
#[must_use]
pub fn short_conv_hybrid() -> ModelParams {
    let leaf = |id, num_layers, width, split: bool| crate::RecurrentLeafConfig {
        id,
        num_layers,
        row_shape: smallvec::smallvec![3, width],
        dtype: Dtype::Float32,
        tp_split_axis: split.then_some(1),
    };
    let group = |num_layers, sliding_window| crate::KVCacheConfig {
        num_layers,
        num_kv_heads: 8,
        head_dim: 128,
        storage: KvStorage::paged(sliding_window),
        ..crate::KVCacheConfig::default()
    };
    ModelParams {
        name: "test/short-conv-hybrid".to_owned(),
        kv_cache_configs: smallvec::smallvec![group(7, None), group(35, Some(512))],
        input_slots: crate::InputSlotMap {
            tokens: 0,
            row_offsets: 1,
            return_n_logits: 2,
            kv_cache_group_start: smallvec::smallvec![3, 10],
            state_pool: Some(crate::StatePoolSlots::pooled_leaves_from_devices(17, 8, 1)),
            ..crate::InputSlotMap::default()
        },
        recurrent_leaves: vec![
            leaf("conv/global/k", 7, 1024, true),
            leaf("conv/global/v", 7, 1024, true),
            leaf("conv/global/attn_out", 7, 4096, false),
            leaf("conv/global/mlp_out", 7, 4096, false),
            leaf("conv/local/k", 35, 1024, true),
            leaf("conv/local/v", 35, 1024, true),
            leaf("conv/local/attn_out", 35, 4096, false),
            leaf("conv/local/mlp_out", 35, 4096, false),
        ],
        ..ModelParams::default()
    }
}

/// The id [`windowed_full_hybrid`] serves under.
pub const WINDOWED_FULL_HYBRID: &str = "test/windowed-full-hybrid";

/// A windowed-plus-full attention hybrid shaped like Laguna S-2.1: 36
/// sliding-window layers at a 512-token window, then 12 full ones, each 8 KV
/// heads at 128 on 128-token pages, verifying drafts in mixed batches. The
/// windowed group leads, as the graph's KV tree orders it. The spec capture
/// and scheduling goldens were taken on this layout.
#[must_use]
pub fn windowed_full_hybrid() -> ModelParams {
    let group = |num_layers, sliding_window| crate::KVCacheConfig {
        num_layers,
        num_kv_heads: 8,
        head_dim: 128,
        storage: KvStorage::paged(sliding_window),
        ..crate::KVCacheConfig::default()
    };
    ModelParams {
        name: WINDOWED_FULL_HYBRID.to_owned(),
        kv_cache_configs: smallvec::smallvec![group(36, Some(512)), group(12, None)],
        page_size: 128,
        vocab_size: 100_352,
        hidden_size: 3_072,
        eos_token_ids: smallvec::smallvec![2, 24],
        input_slots: crate::InputSlotMap {
            tokens: 0,
            row_offsets: 1,
            return_n_logits: 2,
            kv_cache_group_start: smallvec::smallvec![3, 10],
            ..crate::InputSlotMap::default()
        },
        spec_mixed_verify: &[crate::SpecAlgorithm::Dflash],
        ..ModelParams::default()
    }
}

/// [`windowed_full_hybrid`] with a block drafter's group appended, as a spec
/// boot appends it: six bf16 layers of 8 KV heads at 128 over the same
/// 512-token window.
#[must_use]
pub fn windowed_full_hybrid_with_block_drafter() -> ModelParams {
    let mut params = windowed_full_hybrid();
    params.kv_cache_configs.push(crate::KVCacheConfig {
        num_layers: 6,
        num_kv_heads: 8,
        head_dim: 128,
        dtype: Dtype::Bfloat16,
        dtype_pinned: true,
        storage: KvStorage::window(512),
        ..crate::KVCacheConfig::default()
    });
    params
}

/// The name [`minimax_m3_dense`] carries. No registry entry has it.
pub const MINIMAX_M3_DENSE: &str = "test/minimax-m3-dense";

/// MiniMax-M3's TP decoder: three dense GQA layers, whose depth-128 group
/// takes the dense decode route, then 57 MSA layers. The registry served it
/// until the model moved to its pipeline artifact; graph-capture tests of
/// the dense route keep its geometry here.
#[must_use]
pub fn minimax_m3_dense() -> ModelParams {
    ModelParams {
        vision_family: crate::VisionFamily::MiniMaxM3,
        ..crate::model_registry::minimax_m3_with(MINIMAX_M3_DENSE, 3, 57)
    }
}

/// The name [`glm_5_3_nvfp4`] and its variants carry. No registry entry has it,
/// so no id-keyed registry decision applies to the fixture.
pub const GLM_5_3_NVFP4: &str = "test/glm-5.3-nvfp4";

/// GLM-5.3 NVFP4's `ModuleV3` decoder at attention TP8 and expert EP8: 78 MLA
/// layers with a DSA lightning indexer and three KV groups (the MLA latent,
/// the indexer's FP8 keys and their per-token scales). The registry served it
/// until the model moved to its pipeline artifact; tests of the legacy boot's
/// MLA, DCP, PCP and `HiSparse` handling keep its geometry here.
#[must_use]
pub fn glm_5_3_nvfp4() -> ModelParams {
    glm_5_3_nvfp4_tp8(GLM_5_3_NVFP4)
}

/// [`glm_5_3_nvfp4`] exported with `--data-parallel-degree 8`: eight TP1
/// attention replicas, with the uint32 host row offsets, the replica splits
/// and one host context length per replica. Two registry facts are keyed on
/// the model name and do not follow the fixture: it reports
/// `data_parallel_degree()` 1, and its expanded slots carry no trailing
/// signal buffers.
#[must_use]
pub fn glm_5_3_nvfp4_dp8() -> ModelParams {
    let mut p = glm_5_3_nvfp4();
    p.mla_decode_capture_supported = false;
    let slots = &mut p.input_slots;
    slots.field_cardinality.batch_context_length = Cardinality::PerDevice;
    slots.host_row_offsets = 2;
    slots.return_n_logits = 3;
    slots.data_parallel_splits = 4;
    for start in &mut slots.kv_cache_group_start {
        *start += 2;
    }
    slots.batch_context_length += 2;
    p
}

/// [`glm_5_3_nvfp4`] with decode context parallelism: every KV group sharded
/// by position over `dcp` ranks, `interleave` consecutive positions per rank,
/// and a replicated query. With `dcp` below the TP degree, the TP group splits
/// into `8 / dcp` DCP groups that each store every page.
#[must_use]
pub fn glm_5_3_nvfp4_dcp(dcp: usize, interleave: usize) -> ModelParams {
    let mut p = glm_5_3_nvfp4();
    p.page_size *= dcp;
    for kv in &mut p.kv_cache_configs {
        kv.storage = kv
            .storage
            .with_dcp(Dcp::new(dcp, interleave).expect("a DCP layout"));
        // Under DCP every step runs the sparse decode op, so the prefill op's
        // FP8 conversion scratch is not reserved.
        if let KvQuant::Fp4 {
            prefill_convert_top_k,
            ..
        } = &mut kv.quant
        {
            *prefill_convert_top_k = None;
        }
    }
    p.dcp_q_replicate = true;
    p
}

/// `model` as an export with prefill context parallelism serves it: prefill
/// rows split over the DCP groups, and the latent group takes the prefill
/// op's FP8 conversion again (GLM-5.3's `index_topk`).
#[must_use]
pub fn with_prefill_split(mut model: ModelParams) -> ModelParams {
    model.prefill_context_parallel = true;
    let KvQuant::Fp4 {
        prefill_convert_top_k,
        ..
    } = &mut model.kv_cache_configs[0].quant
    else {
        panic!("the latent group packs as NVFP4");
    };
    *prefill_convert_top_k = NonZeroUsize::new(2048);
    model
}

fn glm_5_3_nvfp4_tp8(id: &str) -> ModelParams {
    // config.json `num_attention_heads`: MLA's split-K fan-out reads it for
    // both records (`construct_kv_params` passes it to the indexer too).
    const Q_HEADS: usize = 64;
    // Only the `full` layers of config.json's `indexer_types` run the
    // indexer, so only they hold a slot: layers 0-2 and every fourth from 6,
    // 21 of 78 (`num_indexer_cache_layers`).
    let (layers, indexer_layers) = (78, 21);
    let mla = KVCacheConfig {
        num_layers: layers,
        num_kv_heads: 1,
        // kv_lora_rank 512 + qk_rope_head_dim 64.
        head_dim: 512 + 64,
        arity: 1,
        dtype: Dtype::Bfloat16,
        dispatch_metadata: DispatchMetadataSchema::mla(),
        // Under `float4_e2m1fn` MAX packs the latent as E2M1 with one E4M3
        // scale per 16 elements and keeps the 64 rope dims FP8
        // (`mla_kv_cache_quant_config`), and sparse prefill converts the
        // step's context to FP8 once for its `index_topk` selections.
        attn: KvAttn::mla(Q_HEADS),
        quant: KvQuant::Fp4 {
            block: NonZeroUsize::new(16).expect("nonzero"),
            fp8_tail: 64,
            prefill_convert_top_k: NonZeroUsize::new(2048),
        },
        ..Default::default()
    };
    // MAX always stores the indexer keys in FP8, whatever the MLA cache's
    // dtype, so the group pins it.
    let indexer = KVCacheConfig {
        num_layers: indexer_layers,
        // config.json `index_head_dim`.
        head_dim: 128,
        dtype: Dtype::Float8E4M3fn,
        dtype_pinned: true,
        quant: KvQuant::None,
        ..mla.clone()
    };
    // One `float32` scale per token: the indexer quantizes over the whole
    // head (`quantization_granularity = index_head_dim`).
    let indexer_scales = KVCacheConfig {
        head_dim: 1,
        dtype: Dtype::Float32,
        dtype_pinned: true,
        quant: KvQuant::Scales,
        ..indexer.clone()
    };
    ModelParams {
        name: id.to_string(),
        kv_cache_configs: smallvec![mla, indexer, indexer_scales],
        page_size: 128,
        vocab_size: 154_880,
        // tokenizer.json has 154,856 ids; lm_head pads 24 rows past them. The
        // export masks them to -inf only when MAX could read the tokenizer,
        // so the samplers bound them too.
        sampleable_vocab_size: Some(154_856),
        hidden_size: 6_144,
        // generation_config.json.
        eos_token_ids: smallvec![154_820, 154_827, 154_829],
        weight_name_prefixes: smallvec!["model.".to_string()],
        // The graph's names for the parameters the checkpoint
        // spells differently: the router's scoring linear, the latent
        // norm, and the MLA projections MAX registers as bare tensors.
        weight_name_replacements: smallvec![
            (
                ".mlp.gate.weight".to_string(),
                ".mlp.gate.gate_score.weight".to_string()
            ),
            (
                ".self_attn.kv_a_layernorm.weight".to_string(),
                ".self_attn.kv_a_proj_layernorm".to_string()
            ),
            (
                ".self_attn.kv_a_proj_with_mqa.weight".to_string(),
                ".self_attn.kv_a_proj_with_mqa".to_string()
            ),
            (
                ".self_attn.kv_b_proj.weight".to_string(),
                ".self_attn.kv_b_proj".to_string()
            ),
            (
                ".self_attn.q_a_proj.weight".to_string(),
                ".self_attn.q_a_proj".to_string()
            ),
            (
                ".self_attn.q_b_proj.weight".to_string(),
                ".self_attn.q_b_proj".to_string()
            ),
        ],
        input_slots: InputSlotMap {
            tokens: 0,
            row_offsets: 1,
            return_n_logits: 2,
            kv_cache_group_start: smallvec![3, 11],
            // Past the MLA record (8 slots) and the indexer's, which carries
            // its scales (11 slots).
            batch_context_length: 22,
            kv_group_width: InputSlotMap::MLA_KV_GROUP_WIDTH,
            // The indexer's record (group 1) carries group 2's scales.
            kv_group_scales: smallvec![None, Some(2)],
            extra_inputs: smallvec![
                ExtraInputSpec {
                    name: "ep_atomic_counters",
                    kind: ExtraInputKind::EpAtomicCounters,
                },
                ExtraInputSpec {
                    name: "ep_pointer_tensors",
                    kind: ExtraInputKind::EpPointerTensors,
                },
            ],
            ..InputSlotMap::default()
        },
        weight_adaptation: WeightAdaptation::Standard,
        state_pool: None,
        vision_family: VisionFamily::default(),
        vision: None,
        served_model_id: Some("RadixArk/GLM-5.3-NVFP4"),
        indexer_scratch_geometry: None,
        // The MLA record is device-resident, so a replay reads each step's
        // split. The removed entry also pinned the indexer's host cache bound
        // by name, which the fixture does not.
        mla_decode_capture_supported: true,
        ..ModelParams::default()
    }
}
