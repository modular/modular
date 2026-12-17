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
//! Tests for the `model_registry::params_for_id` lookup.
//!
//! Round-trips the supported `HuggingFace` IDs and confirms unknown IDs
//! return `None`. The expected per-architecture shapes mirror
//! `ModelRegistry.cpp` directly — not the broader test fixtures used by
//! the T3 config tests, which were inlined for `ConfigTest.cpp` parity.

use engine_core::{
    Config, Dtype, KvQuant, SpecAlgorithm, SpecCompatibilityError, SpecCompatibilityOptions,
    model_registry::{
        model_supports_spec_algorithm, params_for_id, requires_strict_load, spec_draft_block_size,
        spec_draft_kv_group,
    },
};

#[test]
fn unknown_id_returns_none() {
    assert!(params_for_id("not/a/model").is_none());
    assert!(params_for_id("").is_none());
    // Not servable by this engine build, so intentionally not registered:
    // - E-series (E2B/E4B): Gemma-3n (Per-Layer Embeddings + cross-layer KV
    //   sharing), not implemented in the MAX graph.
    // - 31B and 26B-A4B: serve from their pipeline artifacts.
    assert!(params_for_id("google/gemma-4-E2B").is_none());
    assert!(params_for_id("google/gemma-4-E4B").is_none());
    assert!(params_for_id("google/gemma-4-31B-it").is_none());
    assert!(params_for_id("google/gemma-4-26B-A4B").is_none());
}

/// MiniMax-M3.1's TP entry and a real TP2 export of it.
const M31_TP: &str = "modular/MiniMax-M3.1-preview-tp";
const M31_TP2_SPEC: &str = include_str!("testdata/m31_preview2_tp2_input_spec.json");

fn m31_tp2_expectations() -> Vec<engine_core::slot_map_check::SlotExpectation> {
    let mut p = params_for_id(M31_TP).expect("registered");
    p.input_slots = p.input_slots.device_major(2).expect("expands");
    engine_core::slot_map_check::base_slot_expectations(&p, 2)
}

/// An export that predates `page_stride`, sixth within each KV record, is
/// refused as an arity gap, which tells an operator to re-export, rather than
/// as a dtype mismatch, which would send them to the slot map.
#[test]
fn an_export_predating_page_stride_is_refused_as_an_arity_gap() {
    let mut manifest: serde_json::Value =
        serde_json::from_str(M31_TP2_SPEC).expect("fixture parses");
    let inputs = manifest["inputs"].as_array_mut().expect("inputs array");
    // The four records' `kv_blocks`, back to front so each index still holds.
    for start in [32, 25, 18, 11] {
        inputs.remove(start + 5);
    }
    for (i, slot) in inputs.iter_mut().enumerate() {
        slot["index"] = serde_json::json!(i);
    }
    let err = engine_core::slot_map_check::check_slot_map(&manifest, &m31_tp2_expectations())
        .expect_err("a six-wide KV record cannot satisfy a seven-wide map");
    let engine_core::slot_map_check::SlotMapError::Arity {
        declared,
        wired_past_end,
    } = &err
    else {
        panic!("a stale export is an arity gap, not a reorder: {err:?}");
    };
    assert_eq!(*declared, 37);
    assert!(
        !wired_past_end.is_empty(),
        "the message must name the slots the engine wires past the end",
    );
}

/// A map that is genuinely wrong must fail. Moving `page_stride` back to
/// second within one record lands an `int64` scalar where the graph declares
/// the `uint32` cache lengths.
#[test]
fn the_slot_check_catches_a_reordered_kv_record() {
    let mut manifest: serde_json::Value =
        serde_json::from_str(M31_TP2_SPEC).expect("fixture parses");
    {
        let inputs = manifest["inputs"].as_array_mut().expect("inputs array");
        // Group 0 on device 1 has kv_blocks at 18 and page_stride at 23.
        let moved = inputs.remove(23);
        inputs.insert(19, moved);
        for (i, slot) in inputs.iter_mut().enumerate() {
            slot["index"] = serde_json::json!(i);
        }
    }
    let err = engine_core::slot_map_check::check_slot_map(&manifest, &m31_tp2_expectations())
        .expect_err("page_stride second within a record must be rejected");
    assert!(
        err.to_string().contains("page_stride"),
        "the message must name the field that moved: {err}",
    );
}

#[test]
fn strict_load_is_opt_in() {
    assert!(!requires_strict_load("not/a/model"));
}

/// MiniMax-M3.1's `DSpark` drafter geometry is declared for its TP entry, as
/// recorded from MAX's graph (`m31_dspark_contract.json`): five bf16 layers
/// of 4 KV heads at head dim 128 in their own windowed class, and a 7-wide
/// block sampled from the anchor. The registry admits the pair: the fused
/// M3 graph is served by `MiniMaxM3DsparkSpecStepExecutor`, so
/// `--spec-algorithm dflash` passes the algorithm gate at startup. Its
/// 6-layer slice, which lacks the tapped layers, has no drafter at all.
#[test]
fn minimax_m3_1_dspark_geometry_is_declared_and_admitted() {
    use engine_core::model_registry::{
        expected_spec_kv_groups, spec_draft_samples_from_anchor, spec_drafter,
    };
    const M31: &str = "modular/MiniMax-M3.1-preview-tp";
    // The graph family is registered under two method names: `dspark`, the
    // name MAX's production configs and gen_mef use, and `dflash`, the name
    // the first exports and the parity scripts use. Both resolve the SAME
    // drafter declaration and both are admitted, so either spelling serves
    // the one fused graph.
    for algorithm in [SpecAlgorithm::Dspark, SpecAlgorithm::Dflash] {
        assert!(spec_drafter(M31, algorithm).is_some(), "{algorithm}");
        assert!(model_supports_spec_algorithm(M31, algorithm), "{algorithm}");
    }
    assert_eq!(
        spec_drafter(M31, SpecAlgorithm::Dspark),
        spec_drafter(M31, SpecAlgorithm::Dflash)
    );
    let draft = spec_draft_kv_group(M31, SpecAlgorithm::Dflash).expect("declared");
    assert_eq!(
        (draft.num_layers, draft.num_kv_heads, draft.head_dim),
        (5, 4, 128)
    );
    assert_eq!(draft.dtype, Dtype::Bfloat16);
    assert!(draft.dtype_pinned);
    assert_eq!(draft.sliding_window(), Some(4096));
    assert_eq!(expected_spec_kv_groups(M31, SpecAlgorithm::Dflash), Some(3));
    assert_eq!(expected_spec_kv_groups(M31, SpecAlgorithm::Dspark), Some(3));
    assert_eq!(spec_draft_block_size(M31, SpecAlgorithm::Dflash), Some(7));
    assert_eq!(spec_draft_block_size(M31, SpecAlgorithm::Dspark), Some(7));
    assert!(spec_draft_samples_from_anchor(M31, SpecAlgorithm::Dflash));
    assert!(spec_draft_samples_from_anchor(M31, SpecAlgorithm::Dspark));
    assert!(spec_draft_kv_group(M31, SpecAlgorithm::Mtp).is_none());
    let slice = "modular/MiniMax-M3.1-preview-6L";
    assert!(spec_draft_kv_group(slice, SpecAlgorithm::Dflash).is_none());
    assert_eq!(spec_draft_block_size(slice, SpecAlgorithm::Dflash), None);

    let mut model = params_for_id(M31).expect("registered");
    model.kv_cache_configs.push(draft);
    let mut config = Config::default();
    config.spec.enabled = true;
    config.spec.k = 7;
    config.spec.spec_model_path = "/ckpt/MiniMax-M3.1/dspark".to_owned();
    config.spec.spec_mef_path = "/mefs/m31-dspark-spec.mef".to_owned();
    // The registry's algorithm gate admits both spellings; the paths they
    // were given do not exist, which `validate_artifact_paths` reports
    // separately.
    for algorithm in [SpecAlgorithm::Dspark, SpecAlgorithm::Dflash] {
        config.spec.algorithm = algorithm;
        assert!(model_supports_spec_algorithm(M31, algorithm));
        assert!(
            config
                .validate_spec_compatibility(&model, SpecCompatibilityOptions::default())
                .is_ok(),
            "{algorithm}"
        );
    }
}

#[test]
fn fp4_kv_packs_m3_1_groups_and_adds_their_scales() {
    const M31: &str = "modular/MiniMax-M3.1-preview-ep8-dp8";
    let dense = params_for_id(M31).expect("registered");
    assert_eq!(dense.kv_cache_configs.len(), 2);
    let before = dense.input_slots.kv_cache_group_start.clone();

    let mut fp4 = dense.clone();
    fp4.apply_kv_cache_format("float4_e2m1fn").unwrap();
    let g = &fp4.kv_cache_configs;
    assert_eq!(g.len(), 4, "sparse, indexer, then their two scales groups");

    // Values: two E2M1 per byte, so half the head width.
    for (values, orig) in [
        (&g[0], &dense.kv_cache_configs[0]),
        (&g[1], &dense.kv_cache_configs[1]),
    ] {
        assert_eq!(values.dtype, Dtype::Uint8);
        assert_eq!(values.head_dim, orig.head_dim / 2);
        assert!(values.dtype_pinned && values.quant != KvQuant::Scales);
        assert_eq!(
            (values.num_layers, values.num_kv_heads, values.arity),
            (orig.num_layers, orig.num_kv_heads, orig.arity)
        );
    }
    // One E4M3 scale per 16 elements, same layers, heads and arity.
    for (scales, values) in [(&g[2], &g[0]), (&g[3], &g[1])] {
        assert_eq!(scales.dtype, Dtype::Float8E4M3fn);
        assert_eq!(scales.head_dim, 8);
        assert!(scales.dtype_pinned && scales.quant == KvQuant::Scales);
        assert_eq!(
            (scales.num_layers, scales.num_kv_heads, scales.arity),
            (values.num_layers, values.num_kv_heads, values.arity)
        );
    }
    // 73,728 B per sparse page per layer against 131,072 B in fp8, and
    // 9,216 B against 32,768 B (bf16) for the indexer.
    let page = fp4.page_size;
    let per_layer = |k: &engine_core::config::KVCacheConfig| k.bytes_per_page(page) / k.num_layers;
    assert_eq!(per_layer(&g[0]) + per_layer(&g[2]), 73_728);
    assert_eq!(per_layer(&g[1]) + per_layer(&g[3]), 9_216);

    // The values' records carry the scales; the second record moves down by
    // the first one's three extra slots.
    let s = &fp4.input_slots;
    assert_eq!(s.kv_group_scales.as_slice(), &[Some(2), Some(3)]);
    assert_eq!(s.kv_cache_group_start[0], before[0]);
    assert_eq!(
        s.kv_cache_group_start[1],
        before[1] + engine_core::config::InputSlotMap::KV_SCALES_WIDTH
    );
    assert_eq!(s.group_width(0), s.kv_group_width + 3);

    // Idempotent, and a later dense override cannot unpack the groups.
    let once = fp4.clone();
    fp4.apply_kv_cache_format("float4_e2m1fn").unwrap();
    fp4.apply_kv_cache_dtype_override(Dtype::Float8E4M3fn);
    assert_eq!(fp4.kv_cache_configs, once.kv_cache_configs);
    assert_eq!(
        fp4.input_slots.kv_cache_group_start,
        once.input_slots.kv_cache_group_start
    );
}

#[test]
fn fp4_kv_inserts_scales_ahead_of_an_appended_draft_group() {
    let mut model = params_for_id("modular/MiniMax-M3.1-preview-ep8-dp8").expect("registered");
    let drafts = engine_core::model_registry::spec_draft_kv_groups(
        "modular/MiniMax-M3.1-preview-ep8-dp8",
        SpecAlgorithm::Dspark,
    );
    assert_eq!(drafts.len(), 1);
    model.kv_cache_configs.extend(drafts.clone());
    model.apply_kv_cache_format("float4_e2m1fn").unwrap();
    let g = &model.kv_cache_configs;
    assert_eq!(g.len(), 5);
    assert!(g[2].quant == KvQuant::Scales && g[3].quant == KvQuant::Scales);
    assert_eq!(g[4], drafts[0], "the drafter's own cache is untouched");
}

/// MAX's GLM NVFP4 latent row: 256 B of E2M1 latent and the 64 rope dims as
/// FP8 bytes (320 B), with 32 E4M3 scales in a group of their own. The
/// indexer keeps its FP8 keys and the `float32` scales group it already had.
#[test]
fn fp4_kv_packs_the_glm_latent_beside_the_indexer_scales() {
    let dense = engine_core::test_models::glm_5_3_nvfp4();
    let mut fp4 = dense.clone();
    fp4.apply_kv_cache_format("float4_e2m1fn").unwrap();
    let g = &fp4.kv_cache_configs;
    assert_eq!(g.len(), 4, "latent, indexer, indexer scales, latent scales");

    assert_eq!((g[0].dtype, g[0].head_dim), (Dtype::Uint8, 320));
    assert_eq!(g[0].logical_head_dim(), 576);
    assert_eq!(g[0].kv_cache_format_name(), Some("float4_e2m1fn"));
    assert_eq!(g[1..3], dense.kv_cache_configs[1..3], "indexer untouched");
    assert_eq!(g[3].quant, KvQuant::Scales);
    assert_eq!((g[3].dtype, g[3].head_dim), (Dtype::Float8E4M3fn, 32));
    assert_eq!(g[3].num_layers, g[0].num_layers);
    let page = fp4.page_size;
    let per_token =
        |k: &engine_core::config::KVCacheConfig| k.bytes_per_page(page) / k.num_layers / page;
    assert_eq!(per_token(&g[0]) + per_token(&g[3]), 352);

    // The latent's record carries the new scales and grows by three slots,
    // which moves the indexer's record; the indexer keeps its own scales.
    let s = &fp4.input_slots;
    assert_eq!(s.kv_group_scales.as_slice(), &[Some(3), Some(2)]);
    assert_eq!(s.kv_cache_group_start.as_slice(), &[3, 14]);
    // The context length declared after both records moves with the latent's.
    assert_eq!(s.batch_context_length, 25);
    assert_eq!(s.group_width(0), s.group_width(1));

    let once = fp4.clone();
    fp4.apply_kv_cache_format("float4_e2m1fn").unwrap();
    assert_eq!(fp4, once);
}

/// A packed NVFP4 cache adds a scales group per packed group, so the spec
/// group-count check expects them beside the base groups and the drafter's.
#[test]
fn spec_expects_the_scales_groups_of_a_packed_cache() {
    const M31: &str = "modular/MiniMax-M3.1-preview-ep8-dp8";
    let mut config = Config::default();
    config.spec.enabled = true;
    config.spec.k = 7;
    config.spec.algorithm = SpecAlgorithm::Dspark;
    config.spec.spec_model_path = "/models/dspark".to_owned();
    config.spec.spec_mef_path = "/mefs/spec.mef".to_owned();
    let drafts = engine_core::model_registry::spec_draft_kv_groups(M31, SpecAlgorithm::Dspark);
    let group_count_error = |model: &engine_core::ModelParams| {
        matches!(
            config.validate_spec_compatibility(model, SpecCompatibilityOptions::default()),
            Err(SpecCompatibilityError::UnsupportedKvGroupCount { .. })
        )
    };

    let mut dense = params_for_id(M31).expect("registered");
    dense.kv_cache_configs.extend(drafts.clone());
    assert!(!group_count_error(&dense));

    let mut packed = dense.clone();
    packed.apply_kv_cache_format("float4_e2m1fn").unwrap();
    assert_eq!(
        packed.kv_cache_configs.len(),
        dense.kv_cache_configs.len() + 2
    );
    assert!(
        !group_count_error(&packed),
        "two scales groups are expected"
    );

    // A packed model missing its drafter's group is still refused.
    let mut headless = params_for_id(M31).expect("registered");
    headless.apply_kv_cache_format("float4_e2m1fn").unwrap();
    assert!(group_count_error(&headless));
}
