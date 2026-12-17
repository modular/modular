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
//! Mach's MiniMax-M3.1 `DSpark` slot list against the graph's recorded
//! contract.
//!
//! `testdata/m31_dspark_contract.json` is staged from the real MAX graph by
//! `//max/mach/tools/minimax-m3-contract:record_m31_dspark_contract`. Every input must sit
//! where [`DsparkSlots`] puts it, with the recorded kind, dtype and device, and
//! the startup check must accept a sidecar carrying exactly those dtypes. The
//! recorded graphs end every KV record with its mixed-step split record; an
//! older export lacks them and is the recorded inputs without those entries.

use engine_core::minimax_m3_dspark_contract::{
    DRAFT_KV_GROUP, DsparkSlots, Kind, Placement, check_inputs,
};

const CONTRACT: &str = include_str!("testdata/m31_dspark_contract.json");
/// The recorded TP layouts: devices and name.
const LAYOUTS: [(usize, &str); 4] = [(1, "tp1"), (2, "tp2"), (4, "tp4"), (8, "tp8")];
/// Every recorded layout: devices, EP and name.
const ALL_LAYOUTS: [(usize, bool, &str); 6] = [
    (1, false, "tp1"),
    (2, false, "tp2"),
    (4, false, "tp4"),
    (8, false, "tp8"),
    (8, true, "ep8_dp2"),
    (8, true, "ep8_dp8"),
];
/// The recorded target cache (`kv_cache_format float8_e4m3fn`).
const TARGET_KV_DTYPE: &str = "float8_e4m3fn";

#[derive(serde::Deserialize)]
struct Input {
    index: usize,
    name: String,
    kind: String,
    dtype: String,
    shape: Vec<serde_json::Value>,
    device: String,
}

fn raw() -> serde_json::Value {
    serde_json::from_str(CONTRACT).expect("contract parses")
}

fn contract(layout: &str) -> Vec<Input> {
    serde_json::from_value(raw()["layouts"][layout].clone()).expect("layout present")
}

/// The recorded inputs of an export without the split records, renumbered.
fn without_split_records(inputs: &serde_json::Value) -> serde_json::Value {
    let kept: Vec<serde_json::Value> = inputs
        .as_array()
        .expect("array")
        .iter()
        .filter(|input| {
            !input["name"]
                .as_str()
                .unwrap()
                .ends_with(".mixed_step_split")
        })
        .enumerate()
        .map(|(slot, input)| {
            let mut input = input.clone();
            input["index"] = slot.into();
            input
        })
        .collect();
    kept.into()
}

fn sidecar(inputs: &serde_json::Value, ep: bool, with_split_records: bool) -> serde_json::Value {
    let mut manifest = serde_json::json!({
        "submodel": "dspark_minimax_m3_graph",
        "num_inputs": inputs.as_array().expect("array").len(),
        "inputs": inputs.clone(),
        "m31_dspark_contract": {"ep_size": if ep { 8 } else { 1 }},
    });
    if with_split_records {
        manifest["kv_mixed_step_split"] = true.into();
    }
    manifest
}

fn placement(device: &str) -> Placement {
    if let Some(id) = device.strip_prefix("gpu:") {
        Placement::Gpu(id.parse().expect("device id"))
    } else {
        assert_eq!(device, "cpu");
        Placement::Cpu
    }
}

#[test]
fn the_derived_slots_match_the_recorded_graph() {
    for (n_devices, layout) in LAYOUTS {
        let recorded = contract(layout);
        let expected = DsparkSlots::new(n_devices)
            .with_mixed_step_split(true)
            .expected_inputs(TARGET_KV_DTYPE);
        assert_eq!(recorded.len(), expected.len(), "{layout}: arity");
        for (slot, (got, want)) in recorded.iter().zip(&expected).enumerate() {
            assert_eq!(got.index, slot);
            assert_eq!(got.name, want.name, "{layout} slot {slot}");
            assert_eq!(got.dtype, format!("DType.{}", want.dtype), "{}", got.name);
            assert_eq!(placement(&got.device), want.placement, "{}", got.name);
            let kind = match got.kind.as_str() {
                "buffer" => Kind::Buffer,
                _ => Kind::Tensor,
            };
            assert_eq!(kind, want.kind, "{}", got.name);
        }
    }
}

#[test]
fn the_startup_check_accepts_the_recorded_graph() {
    for (n_devices, layout) in LAYOUTS {
        let manifest = sidecar(&raw()["layouts"][layout], false, true);
        check_inputs(&manifest, n_devices, TARGET_KV_DTYPE)
            .unwrap_or_else(|e| panic!("{layout}: {e}"));
        // Another layout's export is refused.
        let other = if n_devices == 1 { 2 } else { n_devices / 2 };
        check_inputs(&manifest, other, TARGET_KV_DTYPE).expect_err("wrong layout");
    }
}

/// The shapes the adapter relies on: TP-split KV heads, the two dispatch
/// records, and a verify width of K + 1 in the indexer scratch rows.
#[test]
fn the_recorded_shapes_are_the_ones_the_adapter_sizes() {
    let draft = &raw()["draft"];
    assert_eq!(draft["num_layers"], 5);
    assert_eq!(draft["num_kv_heads"], 4);
    assert_eq!(draft["head_dim"], 128);
    assert_eq!(draft["sliding_window"], 4096);
    assert_eq!(draft["block_size"], 7);
    assert_eq!(draft["mask_token_id"], 200_058);
    assert_eq!(
        draft["target_layer_ids"],
        serde_json::json!([3, 17, 31, 45, 59])
    );
    // The staged graph used shallower taps, which only change `fc`'s width.
    assert_eq!(
        draft["staged_target_layer_ids"],
        serde_json::json!([0, 1, 2, 3, 4])
    );
    for (n_devices, layout) in LAYOUTS {
        let recorded = contract(layout);
        let slots = DsparkSlots::new(n_devices).with_mixed_step_split(true);
        let shape = |slot: usize| recorded[slot].shape.clone();
        // Four KV and index heads, replicated past TP4.
        let heads_per_device = serde_json::json!((4 / n_devices).max(1));
        for group in 0..3 {
            let blocks = shape(slots.kv_slot(group, 0, 0));
            if group == 1 {
                // Index-K: one head, K only.
                assert_eq!(blocks[1], 1);
                assert_eq!(blocks[4], 1);
            } else {
                assert_eq!(blocks[1], 2);
                assert_eq!(blocks[4], heads_per_device, "{layout} group {group}");
            }
            assert_eq!(blocks[3], 128, "page size");
            let dispatch = shape(slots.kv_slot(group, 0, 6));
            let width = if group == DRAFT_KV_GROUP { 4 } else { 2 };
            assert_eq!(
                dispatch,
                vec![serde_json::json!(width)],
                "{layout} group {group}"
            );
        }
        // [index heads per device, max_batch_size * (K + 1), blocks].
        let scratch = shape(slots.indexer_score_scratch);
        assert_eq!(scratch[0], heads_per_device);
        assert_eq!(scratch[1], 64 * (7 + 1));
    }
}

#[test]
fn ep8_dp2_slots_match_the_staged_graph() {
    let expected = DsparkSlots::with_ep(8, true)
        .with_mixed_step_split(true)
        .expected_inputs(TARGET_KV_DTYPE);
    let recorded = contract("ep8_dp2");
    assert_eq!(expected.len(), 294);
    for (got, want) in recorded.iter().zip(&expected) {
        assert_eq!(got.name, want.name);
        assert_eq!(got.dtype, format!("DType.{}", want.dtype));
        assert_eq!(placement(&got.device), want.placement);
        assert_eq!(
            got.kind,
            match want.kind {
                Kind::Tensor => "tensor",
                Kind::Buffer => "buffer",
            }
        );
    }
}

/// An export from before the leaf record is the recorded layout without the
/// `.mixed_step_split` entries, and the sidecar without the key still passes
/// the startup check.
#[test]
fn an_export_without_split_records_is_the_recorded_layout_without_them() {
    for (n_devices, ep, layout) in ALL_LAYOUTS {
        let recorded = contract(layout);
        let records = recorded
            .iter()
            .filter(|input| input.name.ends_with(".mixed_step_split"))
            .count();
        assert_eq!(records, 3 * n_devices, "{layout}");
        for input in recorded
            .iter()
            .filter(|i| i.name.ends_with(".mixed_step_split"))
        {
            assert_eq!(input.shape, [serde_json::json!(7)], "{}", input.name);
            assert_eq!(
                (input.dtype.as_str(), input.device.as_str()),
                ("DType.uint32", "cpu")
            );
        }

        let old = without_split_records(&raw()["layouts"][layout]);
        let slots = DsparkSlots::with_ep(n_devices, ep).with_mixed_step_split(false);
        let expected = slots.expected_inputs(TARGET_KV_DTYPE);
        let old_inputs = old.as_array().expect("array");
        assert_eq!(old_inputs.len(), expected.len(), "{layout}: arity");
        assert_eq!(old_inputs.len() + records, recorded.len(), "{layout}");
        for (slot, (got, want)) in old_inputs.iter().zip(&expected).enumerate() {
            assert_eq!(got["index"], slot);
            assert_eq!(got["name"], want.name.as_str(), "{layout} slot {slot}");
            assert_eq!(
                got["dtype"],
                format!("DType.{}", want.dtype),
                "{}",
                want.name
            );
            assert_eq!(placement(got["device"].as_str().unwrap()), want.placement);
        }
        check_inputs(&sidecar(&old, ep, false), n_devices, TARGET_KV_DTYPE)
            .unwrap_or_else(|e| panic!("{layout}: {e}"));

        let inputs = raw()["layouts"][layout].clone();
        let manifest = sidecar(&inputs, ep, true);
        check_inputs(&manifest, n_devices, TARGET_KV_DTYPE)
            .unwrap_or_else(|e| panic!("{layout}: {e}"));
        assert_eq!(
            DsparkSlots::with_ep(n_devices, ep).with_declared_mixed_step_split(&manifest),
            DsparkSlots::with_ep(n_devices, ep).with_mixed_step_split(true),
            "{layout}"
        );
        // The recorded layout without its key is the old layout's size, so it is refused.
        assert!(
            check_inputs(&sidecar(&inputs, ep, false), n_devices, TARGET_KV_DTYPE).is_err(),
            "{layout}: records the sidecar does not declare"
        );
    }
}

/// The sidecar a `gen_mef --kv-cache-dtype float4_e2m1fn` EP8/DP8 export wrote
/// (trimmed to what the engine reads), against the packed layout: the slot
/// count, every dtype, and the page geometry the registry derives for each
/// values and scales group.
#[test]
fn the_exported_fp4_kv_sidecar_matches_the_packed_layout() {
    let manifest: serde_json::Value = serde_json::from_str(include_str!(
        "testdata/m31_dspark_fp4kv_ep8_dp8.input-spec.json"
    ))
    .unwrap();
    check_inputs(&manifest, 8, "uint8").unwrap();
    // The dense layout is refused: a different input count.
    assert!(check_inputs(&manifest, 8, "float8_e4m3fn").is_err());

    let slots = DsparkSlots::with_kv_layout(8, true, true, true);
    assert_eq!(manifest["num_inputs"], slots.total);
    let mut model =
        engine_core::model_registry::params_for_id("modular/MiniMax-M3.1-preview-ep8-dp8")
            .expect("registered");
    model.apply_kv_cache_format("float4_e2m1fn").unwrap();
    let tail = |slot: usize| -> Vec<i64> {
        manifest["inputs"][slot]["shape"]
            .as_array()
            .expect("shape")
            .iter()
            .skip(1)
            .map(|v| v.as_i64().expect("static tail"))
            .collect()
    };
    let geometry = |group: usize| -> Vec<i64> {
        let kv = &model.kv_cache_configs[group];
        [
            kv.arity,
            kv.num_layers,
            model.page_size,
            kv.num_kv_heads,
            kv.head_dim,
        ]
        .map(|n| i64::try_from(n).unwrap())
        .to_vec()
    };
    let scales = model.input_slots.kv_group_scales.clone();
    for group in 0..2 {
        let scales_group = scales[group].expect("a packed group has scales");
        for device in 0..8 {
            assert_eq!(tail(slots.kv_slot(group, device, 0)), geometry(group));
            assert_eq!(
                tail(slots.kv_scale_slot(group, device, 0).unwrap()),
                geometry(scales_group)
            );
        }
    }
    // The drafter's cache is bf16 and unscaled whatever the target stores.
    assert_eq!(
        tail(slots.kv_slot(DRAFT_KV_GROUP, 0, 0)),
        [2, 5, 128, 4, 128].map(i64::from).to_vec()
    );
    assert_eq!(slots.kv_scale_slot(DRAFT_KV_GROUP, 0, 0), None);
}

/// The staged EP8 graph with one EPLB expert-load tally per device added after
/// the pointer tables, as a counting export declares it.
fn counting_ep8_manifest(flag: bool) -> serde_json::Value {
    let mut inputs: Vec<serde_json::Value> = without_split_records(&raw()["layouts"]["ep8_dp2"])
        .as_array()
        .expect("array")
        .clone();
    let after_pointers = DsparkSlots::with_ep(8, true)
        .ep_pointer_tensors
        .expect("an EP layout")
        + 6;
    let tallies = (0..8).map(|d| {
        serde_json::json!({
            "index": 0, "name": format!("ep_input[{}]", 2 * (8 + 3) + d), "kind": "buffer",
            "dtype": "DType.uint64", "shape": [62, 32], "device": format!("gpu:{d}"),
        })
    });
    inputs.splice(after_pointers..after_pointers, tallies);
    for (i, input) in inputs.iter_mut().enumerate() {
        input["index"] = i.into();
    }
    serde_json::json!({
        "submodel": "dspark_minimax_m3_graph",
        "num_inputs": inputs.len(),
        "inputs": inputs,
        "m31_dspark_contract": {"ep_size": 8, "eplb_expert_load": flag},
    })
}

#[test]
fn a_counting_export_takes_one_tally_per_device_after_the_pointer_tables() {
    let plain = DsparkSlots::with_ep(8, true);
    let counting = DsparkSlots::with_expert_load(8, true, None, false, true);
    let pointers = plain.ep_pointer_tensors.expect("an EP layout");
    assert_eq!(plain.eplb_expert_load, None);
    assert_eq!(counting.eplb_expert_load, Some(pointers + 6));
    assert_eq!(counting.draft_tokens, plain.draft_tokens + 8);
    assert_eq!(counting.total, plain.total + 8);
    // Without EP there is nothing to count into.
    assert_eq!(
        DsparkSlots::with_expert_load(2, false, None, false, true).eplb_expert_load,
        None
    );

    let tallies: Vec<_> = counting
        .expected_inputs(TARGET_KV_DTYPE)
        .into_iter()
        .skip(pointers + 6)
        .take(8)
        .collect();
    for (d, tally) in tallies.iter().enumerate() {
        assert_eq!((tally.field, tally.dtype), ("eplb_expert_load", "uint64"));
        assert_eq!(tally.kind, Kind::Buffer);
        assert_eq!(tally.placement, Placement::Gpu(d));
    }

    check_inputs(&counting_ep8_manifest(true), 8, TARGET_KV_DTYPE).unwrap();
    // The contract flag is what tells the layouts apart.
    check_inputs(&counting_ep8_manifest(false), 8, TARGET_KV_DTYPE)
        .expect_err("tallies the contract does not name");
}
