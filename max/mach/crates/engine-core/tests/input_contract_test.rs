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

use std::num::NonZeroUsize;

use engine_core::{
    ModelParams,
    model_registry::params_for_id,
    slot_map_check::{KvAxisError, check_kv_group_axes},
    test_models,
};

/// The entry's map as the engine consumes it for `manifest`: widened by
/// the sidecar's KV split record, laid out for the module API it records.
fn consumed(id: &str, manifest: &serde_json::Value, n_devices: usize) -> ModelParams {
    let module_api = engine_core::config::module_api_of(manifest)
        .unwrap_or_else(|e| panic!("{id} fixture: {e}"));
    let mut model = params_for_id(id).expect("registered");
    model.input_slots = model
        .consumed_input_slots(Some(manifest), module_api, n_devices)
        .expect("consumed map");
    model
}

/// The GLM-5.3 NVFP4 fixture laid out for its TP8/EP8 export.
fn glm_expanded() -> ModelParams {
    let mut model = test_models::glm_5_3_nvfp4();
    model.input_slots = model.expanded_input_slots(8).expect("expands");
    model
}

fn glm_sidecar() -> serde_json::Value {
    serde_json::from_str(include_str!(
        "testdata/glm53_nvfp4_v3_tp8_ep8_input_spec.json"
    ))
    .expect("fixture parses")
}

/// Every real export fixture of a base graph agrees with the pool its entry
/// allocates, so the boot check refuses none of them.
#[test]
fn recorded_exports_match_their_entries_pool_axes() {
    let cases: [(&str, &[&str], usize); 1] = [(
        include_str!("testdata/m31_preview2_tp2_input_spec.json"),
        &["modular/MiniMax-M3.1-preview-tp"],
        2,
    )];
    for (raw, ids, n_devices) in cases {
        let manifest: serde_json::Value = serde_json::from_str(raw).expect("fixture parses");
        for id in ids {
            assert_eq!(
                check_kv_group_axes(&manifest, &consumed(id, &manifest, n_devices), n_devices),
                Ok(()),
                "{id} at {n_devices} device(s)"
            );
        }
    }
    assert_eq!(
        check_kv_group_axes(&glm_sidecar(), &glm_expanded(), 8),
        Ok(())
    );
}

/// A `--kv-cache-dtype float4_e2m1fn` export of the GLM base graph declares
/// the packed latent and its scales pool where the packed model allocates
/// them, and passes the slot check; the FP8 model's pool does not fit it.
#[test]
fn the_packed_glm_latent_matches_its_export() {
    let manifest: serde_json::Value = serde_json::from_str(include_str!(
        "testdata/glm53_nvfp4_v3_tp8_ep8_fp4_kv_input_spec.json"
    ))
    .expect("fixture parses");
    assert_eq!(manifest["num_inputs"], 210);
    let mut packed = test_models::glm_5_3_nvfp4();
    packed.apply_kv_cache_format("float4_e2m1fn").unwrap();
    packed.input_slots = packed.expanded_input_slots(8).expect("expands");
    let expectations = engine_core::slot_map_check::base_slot_expectations(&packed, 8);
    engine_core::slot_map_check::check_slot_map(&manifest, &expectations)
        .unwrap_or_else(|e| panic!("the packed GLM export must pass its slot check: {e}"));
    assert_eq!(check_kv_group_axes(&manifest, &packed, 8), Ok(()));
    assert!(check_kv_group_axes(&manifest, &glm_expanded(), 8).is_err());
}

/// The disagreement this check exists for: an indexer pool sized for every
/// MLA layer staged against an export that holds only the 21 `full` indexer
/// layers.
#[test]
fn a_78_layer_indexer_pool_is_refused_against_the_21_layer_export() {
    let manifest = glm_sidecar();
    let mut model = glm_expanded();
    model.kv_cache_configs[1].num_layers = 78;
    let error = check_kv_group_axes(&manifest, &model, 8).unwrap_err();
    let KvAxisError::Mismatched(mismatches) = &error else {
        panic!("{error}");
    };
    // The indexer's kv_blocks on each of the eight devices; its scales live
    // in group 2, which still matches.
    assert_eq!(mismatches.len(), 8);
    assert!(mismatches.iter().all(|m| m.field == "kv_blocks"));
    assert_eq!(mismatches[0].slot, model.input_slots.kv_blocks(1, 0));
    let message = error.to_string();
    assert!(
        message.contains("layers: engine allocates 78, graph declares 21"),
        "{message}"
    );

    let mut scales = glm_expanded();
    scales.kv_cache_configs[2].num_layers = 78;
    let message = check_kv_group_axes(&manifest, &scales, 8)
        .unwrap_err()
        .to_string();
    assert!(message.contains("kv_scales"), "{message}");
}

#[test]
fn each_pool_axis_is_named_when_the_export_disagrees() {
    let model = glm_expanded();
    let correct = glm_sidecar();
    let slot = model.input_slots.kv_blocks(0, 0);
    assert_eq!(correct["inputs"][slot]["index"], slot);
    for (axis, name) in [
        (1, "arity"),
        (2, "layers"),
        (3, "page_size"),
        (4, "kv_heads"),
        (5, "head_dim"),
    ] {
        let mut wrong = correct.clone();
        wrong["inputs"][slot]["shape"][axis] = serde_json::json!(999);
        let message = check_kv_group_axes(&wrong, &model, 8)
            .unwrap_err()
            .to_string();
        assert!(
            message.contains(&format!("{name}: engine allocates")),
            "{message}"
        );
        assert!(message.contains("graph declares 999"), "{message}");
    }

    let scales = model.input_slots.kv_scales(1, 0).expect("indexer scales");
    let mut wrong = correct.clone();
    wrong["inputs"][scales]["shape"][5] = serde_json::json!(2);
    let message = check_kv_group_axes(&wrong, &model, 8)
        .unwrap_err()
        .to_string();
    assert!(message.contains("kv_scales"), "{message}");

    let mut wrong_rank = correct.clone();
    wrong_rank["inputs"][slot]["shape"]
        .as_array_mut()
        .unwrap()
        .push(serde_json::json!(1));
    assert!(
        check_kv_group_axes(&wrong_rank, &model, 8)
            .unwrap_err()
            .to_string()
            .contains("rank")
    );
    wrong_rank["inputs"][slot]["shape"] = serde_json::json!("not an axis list");
    assert!(
        check_kv_group_axes(&wrong_rank, &model, 8)
            .unwrap_err()
            .to_string()
            .contains("rank")
    );

    let mut symbolic = correct;
    symbolic["inputs"][slot]["shape"][2] = serde_json::Value::Null;
    assert!(
        check_kv_group_axes(&symbolic, &model, 8)
            .unwrap_err()
            .to_string()
            .contains("layers: engine allocates 78, graph declares no number")
    );
}

/// A compressed group's pool axis counts storage slots — `page_size /
/// tokens_per_slot` — not tokens, so a ratio-4 group's pool declaring 32
/// slots per 128-token page matches the allocation. Keying the axis on
/// `page_size` alone refused every compressed group's export at boot.
#[test]
fn a_compressed_groups_pool_axis_counts_slots_not_tokens() {
    let mut model = glm_expanded();
    model.kv_cache_configs[0].tokens_per_slot = NonZeroUsize::new(4).expect("nonzero");
    let group = 0;
    assert_eq!(
        model.kv_cache_configs[group].slots_per_page(model.page_size),
        32
    );
    let mut manifest = glm_sidecar();
    for device in 0..8 {
        let slot = model.input_slots.kv_blocks(group, device);
        let input = (manifest["inputs"].as_array_mut().expect("inputs"))
            .iter_mut()
            .find(|input| input["index"] == slot)
            .expect("the group's kv_blocks input");
        input["shape"][3] = serde_json::json!(32);
    }
    assert_eq!(
        check_kv_group_axes(&manifest, &model, 8),
        Ok(()),
        "a ratio-4 group's 32-slot page is the allocated geometry"
    );

    // The false positive the bug produced: the check demanding a
    // 128-slot page for a group that holds 32.
    for device in 0..8 {
        let slot = model.input_slots.kv_blocks(group, device);
        let input = (manifest["inputs"].as_array_mut().expect("inputs"))
            .iter_mut()
            .find(|input| input["index"] == slot)
            .expect("the group's kv_blocks input");
        input["shape"][3] = serde_json::json!(128);
    }
    let message = check_kv_group_axes(&manifest, &model, 8)
        .unwrap_err()
        .to_string();
    assert!(
        message.contains("page_size: engine allocates 32, graph declares 128"),
        "{message}"
    );
}

#[test]
fn a_record_without_an_allocation_config_is_unreadable() {
    let manifest = glm_sidecar();
    let mut model = glm_expanded();
    model.kv_cache_configs.pop();
    let error = check_kv_group_axes(&manifest, &model, 8).unwrap_err();
    assert!(matches!(error, KvAxisError::Unreadable(_)), "{error}");
    assert!(error.to_string().contains("KV group 2"), "{error}");

    model.kv_cache_configs.clear();
    assert!(
        check_kv_group_axes(&manifest, &model, 8)
            .unwrap_err()
            .to_string()
            .contains("KV group 0")
    );
    assert!(matches!(
        check_kv_group_axes(&serde_json::json!({}), &model, 8),
        Err(KvAxisError::Unreadable(_))
    ));
}

/// The GLM-5.3 NVFP4 fixture's slot map at device 0, widened the way the boot
/// widens it from the sidecar and expanded to the device-major layout the
/// sidecar's rows are recorded in, so the fixture's row indexes line up with
/// the map.
fn mla_model_with_sidecar_slots() -> ModelParams {
    let mut model = test_models::glm_5_3_nvfp4();
    let manifest = glm_sidecar();
    model.input_slots =
        engine_core::mixed_step_split::slot_map_for_sidecar(&model.input_slots, &manifest);
    model.input_slots = model.expanded_input_slots(8).expect("expands");
    model
}

/// The sidecar's dispatch and scalar rows, re-shaped in code: every
/// `attention_dispatch_metadata` row to `dispatch`, every `mla_num_partitions`
/// row to `scalar`.
fn sidecar_reshaped(dispatch: u64, scalar: u64) -> serde_json::Value {
    let model = mla_model_with_sidecar_slots();
    let mut manifest = glm_sidecar();
    let wired = model.input_slots.kv_cache_group_start.len();
    for g in 0..wired {
        let slot = model.input_slots.dispatch_metadata(g, 0);
        manifest["inputs"][slot]["shape"] = serde_json::json!([dispatch]);
        if let Some(slot) = model.input_slots.mla_num_partitions(g, 0) {
            manifest["inputs"][slot]["shape"] = serde_json::json!([scalar]);
        }
    }
    manifest
}

#[test]
fn the_sidecar_binds_the_dispatch_width_each_group_serves() {
    let model = mla_model_with_sidecar_slots();
    // The recorded 3-wide export narrows every MLA group to three fields.
    let schemas =
        engine_core::slot_map_check::dispatch_metadata_for_sidecar(&model, &glm_sidecar())
            .expect("the recorded export binds");
    for (g, schema) in schemas.iter().enumerate() {
        assert_eq!(schema.len(), 3, "group {g}");
        assert_eq!(schema.host_num_partitions_len(), 1, "group {g}");
        assert_eq!(schema.decode_view_start(), None, "group {g}");
    }
    // A 6-wide export with the 2-value scalar keeps the engine's schema.
    let schemas =
        engine_core::slot_map_check::dispatch_metadata_for_sidecar(&model, &sidecar_reshaped(6, 2))
            .expect("a 6-wide export binds");
    assert_eq!(schemas[0], model.kv_cache_configs[0].dispatch_metadata);
    assert_eq!(schemas[0].host_num_partitions_len(), 2);
}

#[test]
fn a_dispatch_width_the_engine_cannot_serve_is_refused_by_field() {
    let model = mla_model_with_sidecar_slots();
    let error =
        engine_core::slot_map_check::dispatch_metadata_for_sidecar(&model, &sidecar_reshaped(4, 1))
            .unwrap_err();
    assert!(error.contains("attention_dispatch_metadata"), "{error}");
    assert!(error.contains("KV group 0"), "{error}");

    // A row that records no shape leaves the width unreadable.
    let mut no_shape = glm_sidecar();
    let slot = model.input_slots.dispatch_metadata(0, 0);
    no_shape["inputs"][slot]
        .as_object_mut()
        .expect("row")
        .remove("shape");
    let error =
        engine_core::slot_map_check::dispatch_metadata_for_sidecar(&model, &no_shape).unwrap_err();
    assert!(error.contains("attention_dispatch_metadata"), "{error}");
    assert!(error.contains("KV group 0"), "{error}");

    // A missing row is refused naming the group.
    let mut no_row = glm_sidecar();
    let slot = model.input_slots.dispatch_metadata(0, 0);
    no_row["inputs"][slot]
        .as_object_mut()
        .expect("row")
        .remove("index");
    let error =
        engine_core::slot_map_check::dispatch_metadata_for_sidecar(&model, &no_row).unwrap_err();
    assert!(error.contains("attention_dispatch_metadata"), "{error}");
    assert!(error.contains("KV group 0"), "{error}");
}

#[test]
fn a_group_without_an_allocation_config_is_refused() {
    let mut model = mla_model_with_sidecar_slots();
    model.kv_cache_configs.clear();
    let error = engine_core::slot_map_check::dispatch_metadata_for_sidecar(&model, &glm_sidecar())
        .unwrap_err();
    assert!(error.contains("2 KV cache groups but only 0"), "{error}");
}

#[test]
fn a_scalar_width_that_disagrees_with_the_record_is_refused_by_field() {
    let model = mla_model_with_sidecar_slots();
    let error =
        engine_core::slot_map_check::dispatch_metadata_for_sidecar(&model, &sidecar_reshaped(6, 1))
            .unwrap_err();
    assert!(error.contains("mla_num_partitions"), "{error}");
    assert!(error.contains("KV group 0"), "{error}");
}

/// The per-group helper binds the width a fused graph's own sidecar row
/// declares: 3-wide narrows, 6-wide keeps the schema, anything else is
/// refused by field. A base export's narrowed schema does not cap a spec
/// MEF's own width.
#[test]
fn declared_dispatch_schema_binds_a_fused_graphs_declared_width() {
    let model = mla_model_with_sidecar_slots();
    let schema = &model.kv_cache_configs[0].dispatch_metadata;
    let dispatch_slot = model.input_slots.dispatch_metadata(0, 0);
    let scalar_slot = model.input_slots.mla_num_partitions(0, 0);
    let bind = |manifest: &serde_json::Value, schema: &engine_core::DispatchMetadataSchema| {
        engine_core::slot_map_check::declared_dispatch_schema(
            manifest,
            schema,
            dispatch_slot,
            scalar_slot,
            0,
        )
    };
    // The recorded 3-wide export narrows the schema to three fields.
    let narrowed = bind(&glm_sidecar(), schema).expect("the recorded export binds");
    assert_eq!(narrowed.len(), 3);
    assert_eq!(narrowed.host_num_partitions_len(), 1);
    // A 6-wide export with the 2-value scalar keeps the engine's schema.
    let full = bind(&sidecar_reshaped(6, 2), schema).expect("a 6-wide export binds");
    assert_eq!(full, *schema);
    assert_eq!(full.host_num_partitions_len(), 2);
    // Any other width is refused, naming the field.
    let error = bind(&sidecar_reshaped(4, 1), schema).unwrap_err();
    assert!(error.contains("attention_dispatch_metadata"), "{error}");
    // A base MEF that narrowed the group to 3 cannot cap a spec MEF that
    // declares 6, which is why the spec initializers read the registry
    // schema: a narrowed schema has no decode view, so it binds unchanged
    // and the full schema binds the spec side's own width.
    assert_eq!(
        bind(&sidecar_reshaped(6, 2), &narrowed).expect("a narrowed schema binds unchanged"),
        narrowed
    );
    let mixed = bind(&sidecar_reshaped(6, 2), schema).expect("the spec width binds");
    assert_eq!(mixed.len(), 6);
    assert_eq!(mixed.host_num_partitions_len(), 2);
}

/// Both width readers take the same row: a row that records only
/// `symbolic_shape` binds, a two-integer `shape` is refused by both.
#[test]
fn both_width_readers_take_a_symbolic_only_row_and_refuse_a_two_integer_shape() {
    let model = mla_model_with_sidecar_slots();
    let schema = &model.kv_cache_configs[0].dispatch_metadata;
    let dispatch_slot = model.input_slots.dispatch_metadata(0, 0);
    let scalar_slot = model.input_slots.mla_num_partitions(0, 0);
    let bind = |manifest: &serde_json::Value| {
        engine_core::slot_map_check::declared_dispatch_schema(
            manifest,
            schema,
            dispatch_slot,
            scalar_slot,
            0,
        )
    };
    // Only the symbolic shape names the width, so both readers bind it.
    let mut symbolic_only = glm_sidecar();
    let row = symbolic_only["inputs"][dispatch_slot]
        .as_object_mut()
        .expect("row");
    row.remove("shape");
    row.insert("symbolic_shape".to_owned(), serde_json::json!([3]));
    let narrowed = bind(&symbolic_only).expect("a symbolic-only row binds");
    assert_eq!(narrowed.len(), 3);
    assert_eq!(
        engine_core::slot_map_check::declared_dispatch_width(&symbolic_only, dispatch_slot)
            .expect("the width reader binds"),
        3
    );
    // Two integers name no single width, so both readers refuse.
    let mut two_integer = glm_sidecar();
    two_integer["inputs"][dispatch_slot]["shape"] = serde_json::json!([3, 2]);
    let error = bind(&two_integer).unwrap_err();
    assert!(error.contains("attention_dispatch_metadata"), "{error}");
    assert!(error.contains("KV group 0"), "{error}");
    assert!(
        engine_core::slot_map_check::declared_dispatch_width(&two_integer, dispatch_slot).is_err()
    );
}

/// A schema with no decode view serves one width only, so its group binds
/// the registry schema without reading the sidecar's dispatch row: a
/// missing row or a non-integer shape leaves the boot unchanged.
#[test]
fn a_schema_without_a_decode_view_binds_without_reading_the_row() {
    let model = mla_model_with_sidecar_slots();
    let schema = engine_core::config::DispatchMetadataSchema::split_k();
    let dispatch_slot = model.input_slots.dispatch_metadata(0, 0);
    let scalar_slot = model.input_slots.mla_num_partitions(0, 0);
    let bind = |manifest: &serde_json::Value| {
        engine_core::slot_map_check::declared_dispatch_schema(
            manifest,
            &schema,
            dispatch_slot,
            scalar_slot,
            0,
        )
    };
    // A missing row binds the schema unchanged.
    let mut no_row = glm_sidecar();
    no_row["inputs"][dispatch_slot]
        .as_object_mut()
        .expect("row")
        .remove("index");
    assert_eq!(bind(&no_row).expect("binds"), schema);
    // A row whose shape is not one integer binds the schema unchanged.
    let mut not_integer = glm_sidecar();
    not_integer["inputs"][dispatch_slot]["shape"] = serde_json::json!(["dispatch_width"]);
    assert_eq!(bind(&not_integer).expect("binds"), schema);
}
