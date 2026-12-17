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
//! The boot-time `kv_blocks` shape check against a `gen_mef --input-spec`
//! sidecar.
//!
//! `check_slot_map` pins each KV slot's dtype; nothing pinned the SHAPE of
//! the `kv_blocks` buffers against the group the engine allocates. A model
//! with six heterogeneous groups (compressed in-page axes, an fp32 state
//! group) makes a silent disagreement an out-of-bounds kernel read, so
//! `check_kv_block_shapes` compares every static dim of every group's
//! `kv_blocks` input against `[arity, layers, slots_per_page,
//! kv_heads_per_device, head_dim]`, naming the group.

use std::num::NonZeroUsize;

use engine_core::{
    InputSlotMap, KVCacheConfig, KvStorage, ModelParams, VisionFamily, WeightAdaptation,
};
use smallvec::smallvec;

const PAGE_SIZE: usize = 128;

/// Two-group fixture: a ratio-2 compressed latent group and an fp32 pinned
/// state group, in the class layout the plan's model declares.
fn model() -> ModelParams {
    let compressed = KVCacheConfig {
        num_layers: 3,
        num_kv_heads: 1,
        head_dim: 512,
        arity: 1,
        tokens_per_slot: NonZeroUsize::new(2).expect("nonzero"),
        ..Default::default()
    };
    let state = KVCacheConfig {
        num_layers: 3,
        num_kv_heads: 1,
        head_dim: 512,
        arity: 2,
        dtype: engine_core::Dtype::Float32,
        dtype_pinned: true,
        storage: KvStorage::window(8),
        ..Default::default()
    };
    ModelParams {
        name: "test/shape-check".into(),
        data_parallel: 1,
        kv_cache_configs: smallvec![compressed, state],
        page_size: PAGE_SIZE,
        vocab_size: 129_280,
        sampleable_vocab_size: None,
        hidden_size: 5_120,
        eos_token_ids: smallvec![],
        weight_name_prefixes: smallvec![],
        weight_name_replacements: smallvec![],
        input_slots: InputSlotMap {
            tokens: 0,
            row_offsets: 1,
            return_n_logits: 2,
            kv_cache_group_start: smallvec![3, 10],
            ..InputSlotMap::default()
        },
        weight_adaptation: WeightAdaptation::Standard,
        state_pool: None,
        recurrent_leaves: Vec::new(),
        vision_family: VisionFamily::default(),
        vision: None,
        vision_device_policy: engine_core::VisionDevicePolicy::default(),
        tp_servable: false,
        ep_servable: false,
        mla_decode_capture_supported: false,
        mtp_drafter: engine_core::model_registry::MtpDrafter::None,
        spec_mixed_verify: &[],
        served_model_id: None,
        dcp_q_replicate: false,
        prefill_context_parallel: false,
        indexer_scratch_geometry: None,
    }
}

/// A sidecar whose `inputs` array carries a `kv_blocks`-shaped entry per
/// slot. `blocks[g]` gives the five static dims past the dynamic pages axis
/// for group `g`; the fp32 state group's record declares its true dtype.
fn sidecar(blocks: &[[usize; 5]]) -> serde_json::Value {
    sidecar_with_state_dtype(blocks, "DType.float32")
}

/// [`sidecar`] with the state group's declared dtype overridable — the
/// contract pins FP32 there, and a wrong export flips only that.
fn sidecar_with_state_dtype(blocks: &[[usize; 5]], state_dtype: &str) -> serde_json::Value {
    // Groups occupy slots 3..10 and 10..17; kv_blocks is the first slot of
    // each record. The dynamic pages axis is null, the five static dims
    // follow it.
    #[allow(clippy::needless_pass_by_value)] // json! consumes the vec once
    fn record(index: usize, dtype: &str, shape: Vec<serde_json::Value>) -> serde_json::Value {
        serde_json::json!({ "index": index, "dtype": dtype, "shape": shape })
    }
    let kv_shape = |dims: &[usize; 5]| -> Vec<serde_json::Value> {
        std::iter::once(serde_json::Value::Null)
            .chain(dims.iter().map(|v| serde_json::json!(v)))
            .collect()
    };
    let inputs: Vec<serde_json::Value> = (0..17)
        .map(|slot| match slot {
            3 => record(slot, "DType.bfloat16", kv_shape(&blocks[0])),
            10 => record(slot, state_dtype, kv_shape(&blocks[1])),
            _ => record(slot, "DType.uint32", vec![serde_json::Value::Null]),
        })
        .collect();
    serde_json::json!({ "inputs": inputs })
}

#[test]
fn a_matching_export_passes() {
    let m = model();
    // The engine's own allocation geometry, as the sidecar would record it:
    // group 0 in-page axis 64 (ratio 2), group 1 full 128.
    let matching = [[1, 3, 64, 1, 512], [2, 3, 128, 1, 512]];
    assert_eq!(
        engine_core::slot_map_check::check_kv_block_shapes(&sidecar(&matching), &m, 1),
        Ok(())
    );
}

#[test]
fn a_mismatched_leaf_is_named_by_group_and_axis() {
    let m = model();
    // The export declares the ratio-2 group with 128 in-page slots — one
    // slot per token, where the engine allocates 64 packed pairs.
    let wider = [[1, 3, 128, 1, 512], [2, 3, 128, 1, 512]];
    let err = engine_core::slot_map_check::check_kv_block_shapes(&sidecar(&wider), &m, 1)
        .expect_err("the wider in-page axis must be refused");
    assert!(
        err.contains("KV group 0") && err.contains("axis 3") && err.contains("64"),
        "the error must name the group, the axis and the engine's dim: {err}"
    );
    // And the mirror image: the ENGINE's group sized one slot per token
    // against the correctly packed export — refused from the other side.
    let mut twin = model();
    twin.kv_cache_configs[0].tokens_per_slot = NonZeroUsize::new(1).expect("nonzero");
    let matching = [[1, 3, 64, 1, 512], [2, 3, 128, 1, 512]];
    let err = engine_core::slot_map_check::check_kv_block_shapes(&sidecar(&matching), &twin, 1)
        .expect_err(
            "a model that sizes one slot per token against a ratio-2 \
                     export must be refused",
        );
    assert!(err.contains("KV group 0"), "{err}");
}

#[test]
fn a_swapped_leaf_order_is_refused_by_geometry_not_index() {
    // Two groups with DISJOINT geometry swapped: the fp32 state group's
    // record where the compressed group's belongs. A name-blind check keyed
    // only on position order would pass the swap; the geometry comparison
    // cannot.
    let m = model();
    let swapped = [[2, 3, 128, 1, 512], [1, 3, 64, 1, 512]];
    let err = engine_core::slot_map_check::check_kv_block_shapes(&sidecar(&swapped), &m, 1)
        .expect_err("swapped groups must be refused");
    assert!(
        err.contains("KV group 0") && err.contains("KV group 1"),
        "{err}"
    );
}

#[test]
fn group_axes_take_slots_per_page_not_tokens() {
    // `check_kv_group_axes` runs before `check_kv_block_shapes` at every
    // boot and compares the same pool axes; its page axis is slots per page
    // (page_size divided by tokens_per_slot), never the raw token count —
    // a compressed group packs several tokens into one slot.
    let m = model();
    let matching = [[1, 3, 64, 1, 512], [2, 3, 128, 1, 512]];
    assert_eq!(
        engine_core::slot_map_check::check_kv_group_axes(&sidecar(&matching), &m, 1),
        Ok(()),
        "a ratio-2 group's 64-slot page axis must pass"
    );
    // The mirror refusal: the engine's group sized one slot per token
    // against the same packed export names the page_size axis.
    let mut twin = model();
    twin.kv_cache_configs[0].tokens_per_slot = NonZeroUsize::new(1).expect("nonzero");
    let err = engine_core::slot_map_check::check_kv_group_axes(&sidecar(&matching), &twin, 1)
        .expect_err("a one-slot-per-token group must be refused against a 64-slot export");
    assert!(err.to_string().contains("page_size"), "{err}");
}

#[test]
fn a_missing_kv_blocks_slot_is_reported() {
    let m = model();
    let mut s = sidecar(&[[1, 3, 64, 1, 512], [2, 3, 128, 1, 512]]);
    s["inputs"].as_array_mut().expect("inputs").truncate(10); // group 1's record gone entirely
    let err = engine_core::slot_map_check::check_kv_block_shapes(&s, &m, 1)
        .expect_err("a sidecar past the wired slot must be refused");
    assert!(err.contains("KV group 1"), "{err}");
}

#[test]
fn an_appended_drafter_group_is_ignored() {
    // The spec-decode path appends a drafter group to `kv_cache_configs`
    // without widening the base map; the check must stop at the map's own
    // group count, exactly as `base_slot_expectations` does.
    let mut m = model();
    m.kv_cache_configs.push(KVCacheConfig {
        num_layers: 1,
        ..Default::default()
    });
    let matching = [[1, 3, 64, 1, 512], [2, 3, 128, 1, 512]];
    assert_eq!(
        engine_core::slot_map_check::check_kv_block_shapes(&sidecar(&matching), &m, 1),
        Ok(())
    );
}

#[test]
fn tp2_checks_each_device_record() {
    // At two devices the map is device-major: group 0's record occupies
    // slots [base, base+7) per device. Expand, then verify each device's
    // kv_blocks slot against the same geometry.
    let m = model();
    let expanded = ModelParams {
        input_slots: m.input_slots.device_major(2).expect("compact template"),
        ..m
    };
    // 3 top-level fields + 2 groups x 2 devices x 7 slots = 31 inputs.
    let matching = [[1, 3, 64, 1, 512], [2, 3, 128, 1, 512]];
    let mut s = sidecar(&matching);
    s["inputs"] = serde_json::json!([]);
    // Build a device-major sidecar: every kv_blocks slot (group g, device d)
    // at input_slots.kv_blocks(g, d).
    let mut inputs = Vec::new();
    for slot in 0..31 {
        // kv_blocks is the first slot of each group/device record; the shape
        // check compares only those entries' static dims.
        let owner = (0..2).find_map(|g| {
            (0..2)
                .find(|d| expanded.input_slots.kv_blocks(g, *d) == slot)
                .map(|d| (g, d))
        });
        let shape: Vec<serde_json::Value> = match owner {
            Some((g, _)) => std::iter::once(serde_json::Value::Null)
                .chain(matching[g].iter().map(|v| serde_json::json!(v)))
                .collect(),
            None => vec![serde_json::Value::Null],
        };
        let dtype = match owner {
            Some((1, _)) => "DType.float32",
            Some(_) => "DType.bfloat16",
            None => "DType.uint32",
        };
        inputs.push(serde_json::json!({
            "index": slot,
            "dtype": dtype,
            "shape": shape,
        }));
    }
    s["inputs"] = serde_json::json!(inputs);
    assert_eq!(
        engine_core::slot_map_check::check_kv_block_shapes(&s, &expanded, 2),
        Ok(()),
        "both devices' records must pass at the expanded layout"
    );
}

/// The per-group dtype gate: the pinned FP32 state leaf exported as BF16 —
/// six dims unchanged, the coarse runtime dtype still BF16 — must be
/// refused, naming the group and the two dtypes.
#[test]
fn a_state_leaf_exported_bfloat16_is_refused() {
    let m = model();
    let matching = [[1, 3, 64, 1, 512], [2, 3, 128, 1, 512]];
    let bad = sidecar_with_state_dtype(&matching, "DType.bfloat16");
    let err = engine_core::slot_map_check::check_kv_block_shapes(&bad, &m, 1)
        .expect_err("the fp32 state leaf exported as bf16 must be refused");
    assert!(
        err.contains("KV group 1")
            && err.contains("DType.bfloat16")
            && err.contains("DType.float32"),
        "the error must name the group and both dtypes: {err}"
    );
}

/// Shapes resolve by the record's DECLARED index, never its array
/// position: a reversed array of unchanged records is the same contract
/// and must pass.
#[test]
fn a_reordered_inputs_array_is_still_accepted() {
    let m = model();
    let original = sidecar(&[[1, 3, 64, 1, 512], [2, 3, 128, 1, 512]]);
    let mut reordered = original.clone();
    let mut inputs = original["inputs"].as_array().expect("inputs").clone();
    inputs.reverse();
    reordered["inputs"] = serde_json::json!(inputs);
    assert_eq!(
        engine_core::slot_map_check::check_kv_block_shapes(&reordered, &m, 1),
        Ok(()),
        "array order is the exporter's; the declared indices are the contract"
    );
}

/// The index-swap mirror: exchange ONLY the `index` values of the two
/// `kv_blocks` records (both shapes otherwise unchanged). A position-keyed
/// checker passes this corrupted contract; the index-keyed one refuses it, because
/// the graph's input at the compressed group's slot now claims the state
/// group's geometry.
#[test]
fn an_index_only_swap_is_refused() {
    let m = model();
    let matching = [[1, 3, 64, 1, 512], [2, 3, 128, 1, 512]];
    let mut swapped = sidecar(&matching);
    swapped["inputs"][3]["index"] = serde_json::json!(10);
    swapped["inputs"][10]["index"] = serde_json::json!(3);
    let err = engine_core::slot_map_check::check_kv_block_shapes(&swapped, &m, 1)
        .expect_err("an index swap changes which record each slot reads");
    assert!(
        err.contains("KV group 0") && err.contains("KV group 1"),
        "both wired slots now read the other group's record: {err}"
    );
}

/// A duplicate declared index is ambiguous wiring, not a contract — the
/// checker refuses rather than guessing which record the graph means.
#[test]
fn a_duplicate_index_is_refused() {
    let m = model();
    let matching = [[1, 3, 64, 1, 512], [2, 3, 128, 1, 512]];
    let mut dup = sidecar(&matching);
    dup["inputs"][4]["index"] = serde_json::json!(3); // slot 4 claims slot 3's index
    let err = engine_core::slot_map_check::check_kv_block_shapes(&dup, &m, 1)
        .expect_err("one slot declared twice is ambiguous wiring");
    assert!(err.contains("more than once"), "{err}");
}
