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
//! Port of `tests/ConfigTest.cpp` and `tests/TestModelParams.h` from the
//! C++ prototype. Verifies the `Config` / `ModelParams` value types and
//! the two architecture fixtures (`LLaMA` 3.1 8B, Gemma 4 31B).

use engine_core::{
    Config, Dtype, InputSlotMap, InputSlotValidationError, KVCacheConfig, ModelParams,
};
use smallvec::{SmallVec, smallvec};

// -- Test fixtures (port of `TestModelParams.h`) -----------------------------
//
// These provide the two architecture shapes the engine supports without
// requiring a real HuggingFace model ID or `ModelRegistry` lookup. The
// productionized fixtures land with T4 (`ModelRegistry`).

/// `LLaMA` 3.1 8B architecture: single KV cache group, uniform attention,
/// `page_size = 128`. Matches `meta-llama/Llama-3.1-8B-Instruct`.
fn llama3_1_8b() -> ModelParams {
    ModelParams {
        name: "meta-llama/Llama-3.1-8B-Instruct".to_string(),
        kv_cache_configs: smallvec![KVCacheConfig {
            num_layers: 32,
            num_kv_heads: 8,
            head_dim: 128,
            ..Default::default()
        }],
        page_size: 128,
        vocab_size: 128_256,
        sampleable_vocab_size: None,
        hidden_size: 0,
        eos_token_ids: smallvec![128_001, 128_008, 128_009],
        weight_name_prefixes: smallvec!["model.".to_string()],
        weight_name_replacements: smallvec![],
        input_slots: InputSlotMap {
            tokens: 0,
            row_offsets: 1,
            return_n_logits: 2,
            kv_cache_group_start: smallvec![3],
            ..InputSlotMap::default()
        },
        weight_adaptation: engine_core::WeightAdaptation::Standard,
        state_pool: None,
        ..Default::default()
    }
}

/// Gemma 4 31B architecture: dual KV cache groups (sliding-window + global
/// attention), `page_size = 256`, vision inputs. Matches `google/gemma-4-31B-it`.
fn gemma4_31b() -> ModelParams {
    ModelParams {
        name: "google/gemma-4-31B-it".to_string(),
        kv_cache_configs: smallvec![
            KVCacheConfig {
                num_layers: 50,
                num_kv_heads: 16,
                head_dim: 256,
                ..Default::default()
            },
            KVCacheConfig {
                num_layers: 10,
                num_kv_heads: 4,
                head_dim: 512,
                ..Default::default()
            },
        ],
        page_size: 256,
        vocab_size: 262_144,
        sampleable_vocab_size: None,
        hidden_size: 5_376,
        eos_token_ids: smallvec![1, 106],
        weight_name_prefixes: smallvec![
            "model.language_model.".to_string(),
            "model.vision_tower.".to_string(),
            "model.".to_string(),
        ],
        weight_name_replacements: smallvec![(".linear.".to_string(), ".".to_string())],
        input_slots: InputSlotMap {
            tokens: 0,
            return_n_logits: 1,
            row_offsets: 2,
            image_embeddings: 3,
            image_token_indices: 4,
            signal_buffer: 5,
            kv_cache_group_start: smallvec![6, 13],
            ..InputSlotMap::default()
        },
        weight_adaptation: engine_core::WeightAdaptation::Standard,
        state_pool: None,
        ..Default::default()
    }
}

// -- Tests (port of `ConfigTest.cpp`) ----------------------------------------

/// Absolute-tolerance float comparison. The ported C++ uses
/// `EXPECT_FLOAT_EQ` (4-ULP), but every value here is a literal that
/// survives the assignment exactly, so a small absolute tolerance is
/// equivalent and avoids clippy's `float_cmp` lint.
#[track_caller]
fn assert_float_eq(actual: f32, expected: f32) {
    assert!(
        (actual - expected).abs() < 1e-6,
        "expected {expected}, got {actual}",
    );
}

#[test]
fn model_params_llama3_defaults() {
    let p = llama3_1_8b();
    assert_eq!(p.kv_cache_configs.len(), 1);
    assert_eq!(p.kv_cache_configs[0].num_layers, 32);
    assert_eq!(p.kv_cache_configs[0].num_kv_heads, 8);
    assert_eq!(p.kv_cache_configs[0].head_dim, 128);
    assert_eq!(p.page_size, 128);
    assert_eq!(p.vocab_size, 128_256);
    assert_eq!(p.total_num_layers(), 32);
    assert_eq!(p.eos_token_ids.as_slice(), [128_001, 128_008, 128_009]);
}

#[test]
fn model_params_llama3_input_slots() {
    let p = llama3_1_8b();
    let s = &p.input_slots;
    assert_eq!(s.tokens, 0);
    assert_eq!(s.row_offsets, 1);
    assert_eq!(s.return_n_logits, 2);
    assert!(!s.has_slot(s.image_embeddings));
    assert!(!s.has_slot(s.image_token_indices));
    assert!(!s.has_slot(s.signal_buffer));
    assert_eq!(s.kv_cache_group_start.len(), 1);
    assert_eq!(s.kv_blocks(0, 0), 3);
    assert_eq!(s.cache_lengths(0, 0), 4);
    assert_eq!(s.lookup_table(0, 0), 5);
    assert_eq!(s.max_prompt_length(0, 0), 6);
    assert_eq!(s.max_cache_length(0, 0), 7);
    assert_eq!(s.page_stride(0, 0), 8);
    assert_eq!(s.dispatch_metadata(0, 0), 9);
    assert_eq!(s.total_slots(1), Some(10));
}

#[test]
fn model_params_gemma4_defaults() {
    let p = gemma4_31b();
    assert_eq!(p.kv_cache_configs.len(), 2);
    // Sliding window cache.
    assert_eq!(p.kv_cache_configs[0].num_layers, 50);
    assert_eq!(p.kv_cache_configs[0].num_kv_heads, 16);
    assert_eq!(p.kv_cache_configs[0].head_dim, 256);
    // Global attention cache.
    assert_eq!(p.kv_cache_configs[1].num_layers, 10);
    assert_eq!(p.kv_cache_configs[1].num_kv_heads, 4);
    assert_eq!(p.kv_cache_configs[1].head_dim, 512);
    assert_eq!(p.page_size, 256);
    assert_eq!(p.vocab_size, 262_144);
    assert_eq!(p.total_num_layers(), 60);
    assert_eq!(p.eos_token_ids.as_slice(), [1, 106]);
}

#[test]
fn model_params_gemma4_input_slots() {
    let p = gemma4_31b();
    let s = &p.input_slots;
    assert_eq!(s.tokens, 0);
    assert_eq!(s.return_n_logits, 1);
    assert_eq!(s.row_offsets, 2);
    assert_eq!(s.image_embeddings, 3);
    assert_eq!(s.image_token_indices, 4);
    assert_eq!(s.signal_buffer, 5);
    assert_eq!(s.kv_cache_group_start.len(), 2);
    // Sliding KV group.
    assert_eq!(s.kv_blocks(0, 0), 6);
    assert_eq!(s.cache_lengths(0, 0), 7);
    assert_eq!(s.lookup_table(0, 0), 8);
    assert_eq!(s.max_prompt_length(0, 0), 9);
    assert_eq!(s.max_cache_length(0, 0), 10);
    assert_eq!(s.page_stride(0, 0), 11);
    assert_eq!(s.dispatch_metadata(0, 0), 12);
    // Global KV group.
    assert_eq!(s.kv_blocks(1, 0), 13);
    assert_eq!(s.cache_lengths(1, 0), 14);
    assert_eq!(s.lookup_table(1, 0), 15);
    assert_eq!(s.max_prompt_length(1, 0), 16);
    assert_eq!(s.max_cache_length(1, 0), 17);
    assert_eq!(s.page_stride(1, 0), 18);
    assert_eq!(s.dispatch_metadata(1, 0), 19);
    assert_eq!(s.total_slots(1), Some(20));
}

#[test]
fn model_params_bytes_per_page() {
    let llama = llama3_1_8b();
    // 2 * 32 * 128 * 8 * 128 * 2 = 134,217,728
    assert_eq!(llama.bytes_per_page(), 2 * 32 * 128 * 8 * 128 * 2);

    let gemma = gemma4_31b();
    // Sliding: 2 * 50 * 256 * 16 * 256 * 2
    // Global:  2 * 10 * 256 *  4 * 512 * 2
    let sliding_bpp = 2 * 50 * 256 * 16 * 256 * 2;
    let global_bpp = 2 * 10 * 256 * 4 * 512 * 2;
    assert_eq!(gemma.bytes_per_page(), sliding_bpp + global_bpp);
}

#[test]
fn fp8_kv_dtype_halves_bytes_per_page() {
    let mut model = llama3_1_8b();
    let bf16_bpp = model.kv_cache_configs[0].bytes_per_page(model.page_size);

    model.kv_cache_configs[0].dtype = Dtype::Float8E4M3fn;
    let fp8_bpp = model.kv_cache_configs[0].bytes_per_page(model.page_size);

    assert_eq!(fp8_bpp * 2, bf16_bpp, "fp8 KV is half the bf16 page bytes");
}

#[test]
fn config_defaults() {
    let config = Config::default();
    assert_eq!(config.max_batch_size, 32);
    assert_eq!(config.max_seq_len, 2048);
    assert_eq!(config.default_max_new_tokens, 256);
    assert!(!config.enable_graph_capture);
    assert_float_eq(config.sampler.temperature, 0.0);
    assert_eq!(config.sampler.top_k, 50_000);
    assert_float_eq(config.sampler.top_p, 1.0);
    assert_eq!(config.sampler.seed, 42);
}

#[test]
fn config_sampling_params() {
    let mut config = Config::default();
    config.sampler.temperature = 1.0;
    config.sampler.top_k = 50;
    config.sampler.top_p = 0.9;
    config.sampler.seed = 123;
    assert_float_eq(config.sampler.temperature, 1.0);
    assert_eq!(config.sampler.top_k, 50);
    assert_float_eq(config.sampler.top_p, 0.9);
    assert_eq!(config.sampler.seed, 123);
}

// ---- InputSlotMap::validate -----------------------------------------------

fn one_group_map() -> InputSlotMap {
    InputSlotMap {
        tokens: 0,
        row_offsets: 1,
        return_n_logits: 2,
        kv_cache_group_start: SmallVec::from_slice(&[3]),
        ..InputSlotMap::default()
    }
}

#[test]
fn input_slot_map_default_is_all_unused_and_invalid() {
    let s = InputSlotMap::default();
    assert_eq!(s.tokens, InputSlotMap::UNUSED);
    assert_eq!(s.row_offsets, InputSlotMap::UNUSED);
    assert_eq!(s.return_n_logits, InputSlotMap::UNUSED);
    assert_eq!(s.image_embeddings, InputSlotMap::UNUSED);
    assert_eq!(s.image_token_indices, InputSlotMap::UNUSED);
    assert_eq!(s.signal_buffer, InputSlotMap::UNUSED);
    assert!(s.kv_cache_group_start.is_empty());
    // A bare `Default` is a builder starting point, not a usable map.
    // `total_slots()` reports `None` instead of panicking; `validate()`
    // surfaces the missing required field as a typed error.
    assert_eq!(s.total_slots(1), None);
    assert_eq!(
        s.validate(),
        Err(InputSlotValidationError::MissingRequiredField { name: "tokens" }),
    );
}

#[test]
fn input_slot_map_validate_rejects_missing_required_field() {
    let mut s = one_group_map();
    s.row_offsets = InputSlotMap::UNUSED;
    assert_eq!(
        s.validate(),
        Err(InputSlotValidationError::MissingRequiredField {
            name: "row_offsets"
        }),
    );
}

#[test]
fn input_slot_map_validate_accepts_well_formed_map() {
    assert_eq!(one_group_map().validate(), Ok(()));
    assert_eq!(llama3_1_8b().input_slots.validate(), Ok(()));
    assert_eq!(gemma4_31b().input_slots.validate(), Ok(()));
}

#[test]
fn input_slot_map_validate_rejects_duplicate_field_assignment() {
    let mut s = one_group_map();
    s.row_offsets = s.tokens; // both 0
    match s.validate() {
        Err(InputSlotValidationError::DuplicateAssignment { first, second }) => {
            assert_eq!(first.0, "tokens");
            assert_eq!(second.0, "row_offsets");
            assert_eq!(first.1, 0);
        }
        other => panic!("expected DuplicateAssignment, got {other:?}"),
    }
}

#[test]
fn input_slot_map_validate_rejects_kv_group_overlap_with_field() {
    let mut s = one_group_map();
    // Group claims slots 3..10; collide tokens onto slot 5.
    s.tokens = 5;
    match s.validate() {
        Err(InputSlotValidationError::KvGroupOverlap {
            group_index,
            conflicts_with,
            ..
        }) => {
            assert_eq!(group_index, 0);
            assert_eq!(conflicts_with, "tokens");
        }
        other => panic!("expected KvGroupOverlap, got {other:?}"),
    }
}

#[test]
fn input_slot_map_validate_rejects_overlapping_kv_groups() {
    let s = InputSlotMap {
        tokens: 0,
        row_offsets: 1,
        return_n_logits: 2,
        // Group 0 claims 3..10; group 1 claims 5..12 — overlaps.
        kv_cache_group_start: SmallVec::from_slice(&[3, 5]),
        ..InputSlotMap::default()
    };
    match s.validate() {
        Err(InputSlotValidationError::KvGroupOverlap { conflicts_with, .. }) => {
            assert_eq!(conflicts_with, "another KV group");
        }
        other => panic!("expected KvGroupOverlap, got {other:?}"),
    }
}

#[test]
fn input_slot_map_total_slots_covers_fields_above_kv_groups() {
    // Regression: a top-level field at a slot higher than every KV
    // group's region must extend total_slots(), otherwise the
    // executor's `create_input_map(num_slots)` undersizes the map
    // and a later `wire_slot` writes out of bounds. Groups at 3..10,
    // signal_buffer at slot 100 → upper bound is 101, not 10.
    let s = InputSlotMap {
        tokens: 0,
        row_offsets: 1,
        return_n_logits: 2,
        signal_buffer: 100,
        kv_cache_group_start: SmallVec::from_slice(&[3]),
        ..InputSlotMap::default()
    };
    assert_eq!(s.total_slots(1), Some(101));
    assert_eq!(s.validate(), Ok(()));
}

#[test]
fn input_slot_map_total_slots_with_only_fields_and_no_groups_is_field_bound() {
    let s = InputSlotMap {
        tokens: 0,
        row_offsets: 1,
        return_n_logits: 2,
        ..InputSlotMap::default()
    };
    // Field-only upper bound is max(field) + 1 = 3. (validate() still
    // fails on missing KV groups; total_slots is independent.)
    assert_eq!(s.total_slots(1), Some(3));
    assert_eq!(s.validate(), Err(InputSlotValidationError::NoKvCacheGroups));
}

#[test]
fn input_slot_map_total_slots_uses_max_group_start_not_last() {
    // Unsorted groups: last entry is 6, but max is 13. The upper-
    // bound result must reflect the highest claimed region, not the
    // declaration order. Group 0 claims 13..20, group 1 claims 6..13.
    let s = InputSlotMap {
        tokens: 0,
        row_offsets: 1,
        return_n_logits: 2,
        kv_cache_group_start: SmallVec::from_slice(&[13, 6]),
        ..InputSlotMap::default()
    };
    assert_eq!(s.total_slots(1), Some(20));
    // Still passes validate — the groups are well-formed and disjoint.
    assert_eq!(s.validate(), Ok(()));
}

#[test]
fn input_slot_map_validate_ignores_unused_optional_fields() {
    // tokens=0 and image_embeddings=UNUSED must not collide on UNUSED.
    let s = one_group_map();
    assert_eq!(s.image_embeddings, InputSlotMap::UNUSED);
    assert_eq!(s.image_token_indices, InputSlotMap::UNUSED);
    assert_eq!(s.signal_buffer, InputSlotMap::UNUSED);
    assert_eq!(s.validate(), Ok(()));
}

/// A hand-built `ModelParams` never passes through `params_for_id`, so
/// `validate_for_model` is the only place these three states are caught.
/// Each one boots cleanly and then misbehaves silently: no pickable id, a
/// stream guard wider than the logit row, or a stop token nothing can emit.
#[test]
fn validate_for_model_rejects_an_unusable_sampleable_bound() {
    let cfg = Config::default();
    let ok = llama3_1_8b();
    assert_eq!(cfg.validate_for_model(&ok), Ok(()));

    let zero = ModelParams {
        sampleable_vocab_size: Some(0),
        ..llama3_1_8b()
    };
    assert!(
        cfg.validate_for_model(&zero)
            .expect_err("zero bound must be refused")
            .contains("sampleable_vocab_size 0"),
    );

    let past_end = ModelParams {
        sampleable_vocab_size: Some(128_257),
        ..llama3_1_8b()
    };
    assert!(
        cfg.validate_for_model(&past_end)
            .expect_err("a bound past the logit width must be refused")
            .contains("outside"),
    );

    // The full width is the identity, not an overrun.
    let exact = ModelParams {
        sampleable_vocab_size: Some(128_256),
        ..llama3_1_8b()
    };
    assert_eq!(cfg.validate_for_model(&exact), Ok(()));

    // Llama's EOS ids are 128_001..=128_009, all above this bound.
    let eos_beyond = ModelParams {
        sampleable_vocab_size: Some(128_000),
        ..llama3_1_8b()
    };
    assert!(
        cfg.validate_for_model(&eos_beyond)
            .expect_err("an unreachable EOS must be refused")
            .contains("could never stop"),
    );
}
