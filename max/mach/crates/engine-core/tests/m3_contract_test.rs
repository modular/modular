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
//! Mach's MiniMax-M3.1 slot layout against the graph's recorded contract.
//!
//! `testdata/m31_contract.json` is staged from the real MAX graph by `//max/mach/tools/minimax-m3-contract:record_graph_contract`, one
//! record per input with its name, dtype and device. Every named input must
//! sit where Mach wires it, at every layout the contract records. The
//! recorded graphs end each KV leaf with its `mixed_step_split` record; the
//! unwidened registry map is held to the same contract without those records,
//! which is the layout of an older export.

use engine_core::{DispatchMetadataSchema, ExtraInputKind, InputSlotMap};

/// M3.1 runs MSA on every layer, so MAX builds no `dense` group.
const M31_CONTRACT: &str = include_str!("testdata/m31_contract.json");
const M31_KV_GROUPS: &[&str] = &["sparse", "sparse_indexer"];
/// The layouts without EP (`ep_size` 1), which the registered entries serve.
/// The contract also records EP layouts; no EP entry is registered.
const TP_LAYOUTS: [(usize, &str); 2] = [(1, "tp1"), (2, "tp2")];

#[derive(serde::Deserialize)]
struct Input {
    index: usize,
    name: String,
    dtype: String,
    shape: Vec<serde_json::Value>,
}

fn contract_in(recorded: &str, layout: &str) -> Vec<Input> {
    let raw: serde_json::Value = serde_json::from_str(recorded).expect("contract parses");
    serde_json::from_value(raw["layouts"][layout].clone()).expect("layout present")
}

/// The contract of an export from before the leaf record: the recorded inputs
/// without the `.mixed_step_split` entries, renumbered.
fn old_contract_in(recorded: &str, layout: &str) -> Vec<Input> {
    let mut inputs = contract_in(recorded, layout);
    inputs.retain(|input| !input.name.ends_with(".mixed_step_split"));
    for (slot, input) in inputs.iter_mut().enumerate() {
        input.index = slot;
    }
    inputs
}

/// Where `map` wires the contract input called `name`, with `groups` the
/// model's KV groups in order.
fn slot_of(map: &InputSlotMap, n_devices: usize, name: &str, groups: &[&str]) -> usize {
    let indexed = |prefix: &str| -> Option<usize> {
        name.strip_prefix(prefix)?.strip_suffix(']')?.parse().ok()
    };
    // `None` for a kind the map does not declare.
    let extra = |kind: ExtraInputKind| {
        map.extra_input_of_kind(kind)
            .map(|(idx, _)| map.extra_input_slot(idx, n_devices))
    };
    if let Some(rest) = name.strip_prefix("kv.") {
        let (group, rest) = rest.split_once('[').expect("kv.<group>[<d>].<field>");
        let (d, field) = rest.split_once("].").expect("kv.<group>[<d>].<field>");
        let g = groups
            .iter()
            .position(|k| *k == group)
            .expect("known group");
        let d: usize = d.parse().expect("device index");
        return match field {
            "kv_blocks" => map.kv_blocks(g, d),
            "cache_lengths" => map.cache_lengths(g, d),
            "lookup_table" => map.lookup_table(g, d),
            "max_prompt_length" => map.max_prompt_length(g, d),
            "max_cache_length" => map.max_cache_length(g, d),
            "page_stride" => map.page_stride(g, d),
            "attention_dispatch_metadata" => map.dispatch_metadata(g, d),
            "mixed_step_split" => map
                .mixed_step_split(g, d)
                .expect("the map declares the split record"),
            other => panic!("the graph grew a per-device KV field Mach does not wire: {other}"),
        };
    }
    match name {
        "tokens" => return map.tokens,
        "input_row_offsets" => return map.row_offsets,
        "return_n_logits" => return map.return_n_logits,
        _ => {}
    }
    for (prefix, base) in [
        ("indexer_score_scratch[", Some(map.indexer_score_scratch)),
        ("image_embeddings[", Some(map.image_embeddings)),
        ("image_token_indices[", Some(map.image_token_indices)),
        ("signal_buffer[", Some(map.signal_buffer)),
        (
            "batch_context_length[",
            extra(ExtraInputKind::TotalContextLength),
        ),
    ] {
        if let Some(i) = indexed(prefix) {
            let base = base.unwrap_or_else(|| panic!("`{name}` is an input Mach does not declare"));
            return base + i;
        }
    }
    panic!("the graph grew an input Mach does not wire: {name}");
}

/// `template` is the entry's compact slot map: widened for the recorded
/// graph, as it is for an export that declares the leaf record, and as is
/// against the same graph without the records.
fn check_layout_in(
    recorded: &str,
    groups: &[&str],
    template: &InputSlotMap,
    n_devices: usize,
    layout: &str,
) {
    let widened = template
        .with_kv_mixed_step_split()
        .device_major(n_devices)
        .expect("compact");
    check_inputs_against(
        &widened,
        n_devices,
        groups,
        layout,
        &contract_in(recorded, layout),
    );
    let plain = template.device_major(n_devices).expect("compact");
    check_inputs_against(
        &plain,
        n_devices,
        groups,
        layout,
        &old_contract_in(recorded, layout),
    );
}

fn check_inputs_against(
    map: &InputSlotMap,
    n_devices: usize,
    groups: &[&str],
    layout: &str,
    inputs: &[Input],
) {
    assert_eq!(map.validate_device_major(n_devices), Ok(()));
    assert_eq!(
        map.total_slots(n_devices),
        Some(inputs.len()),
        "{layout}: Mach wires a different input count than the graph declares",
    );
    for input in inputs {
        assert_eq!(
            slot_of(map, n_devices, &input.name, groups),
            input.index,
            "{layout}: `{}` is graph input {}",
            input.name,
            input.index,
        );
    }
}

/// One `gen_mef` export, from before the leaf record, against the recorded
/// contract without it at `layout` and against registry entry `id`'s slot map
/// and KV groups at `n_devices`.
///
/// The KV layer count and the EP counter length are fixture-sized in the
/// contract, and the indexer scratch follows the export's batch size and
/// length, so those are checked against the entry instead.
fn check_export_in(
    recorded: &str,
    groups: &[&str],
    sidecar: &str,
    layout: &str,
    id: &str,
    n_devices: usize,
) {
    let sidecar: serde_json::Value = serde_json::from_str(sidecar).expect("sidecar parses");
    let exported = sidecar["inputs"].as_array().expect("inputs");
    let recorded = old_contract_in(recorded, layout);
    assert_eq!(exported.len(), recorded.len());
    for (e, r) in exported.iter().zip(&recorded) {
        assert_eq!(e["index"].as_u64(), Some(r.index as u64));
        assert_eq!(e["dtype"].as_str(), Some(r.dtype.as_str()), "{}", r.name);
        let dims = e["shape"].as_array().expect("shape");
        assert_eq!(dims.len(), r.shape.len(), "{}", r.name);
        for (axis, (x, y)) in dims.iter().zip(&r.shape).enumerate() {
            let fixture_sized = (r.name.ends_with(".kv_blocks") && axis == 2)
                || r.name.starts_with("ep_atomic_counters[")
                || r.name.starts_with("indexer_score_scratch[");
            match (x.as_u64(), y.as_u64()) {
                (Some(a), Some(b)) if !fixture_sized => assert_eq!(a, b, "{} axis {axis}", r.name),
                (None, None) | (Some(_), Some(_)) => {}
                _ => panic!("{}: axis {axis} is {x} in the export, {y} recorded", r.name),
            }
        }
    }

    let mut params = engine_core::model_registry::params_for_id(id).expect("registered");
    let shapes = &sidecar["runtime_shapes"];
    // The run's `--kv-cache-dtype` reaches the model before any boot check, and
    // the export records the dtype it was built for.
    if let Some(name) = shapes["kv_cache_dtype"].as_str() {
        params.apply_kv_cache_dtype_override(
            engine_core::Dtype::parse_kv_cache_format(name).expect("a KV cache format"),
        );
    }
    let dim = |key: &str| {
        usize::try_from(shapes[key].as_u64().expect("recorded runtime shape")).expect("fits")
    };
    let scratch = params
        .indexer_score_scratch_shape(dim("max_batch_size"), dim("max_length"), n_devices)
        .expect("declared");
    let expanded = engine_core::ModelParams {
        input_slots: params.input_slots.device_major(n_devices).expect("compact"),
        ..params
    };
    for device in 0..n_devices {
        let slot = expanded.input_slots.indexer_score_scratch + device;
        let exported_scratch: Vec<i64> = exported[slot]["shape"]
            .as_array()
            .expect("shape")
            .iter()
            .map(|d| d.as_i64().expect("static"))
            .collect();
        assert_eq!(exported_scratch, scratch, "indexer_score_scratch[{device}]");
    }
    let expectations = engine_core::slot_map_check::base_slot_expectations(&expanded, n_devices);
    engine_core::slot_map_check::check_slot_map(&sidecar, &expectations)
        .expect("the registry's slot map must match the exported graph");
    // The same export's kv_blocks static dims against the allocation
    // geometry (the boot check's fixture coverage; the compressed-group
    // axis is `slots_per_page`, exercised in kv_blocks_shape_check_test).
    engine_core::slot_map_check::check_kv_block_shapes(&sidecar, &expanded, n_devices)
        .expect("the registry's kv_blocks geometry must match the export");
    // The entry's KV groups against the exported blocks'
    // `[pages, arity, layers, slots_per_page, heads, head_dim]`.
    for (g, group) in groups.iter().enumerate() {
        let kv = &expanded.kv_cache_configs[g];
        let blocks = recorded
            .iter()
            .find(|r| r.name == format!("kv.{group}[0].kv_blocks"))
            .expect("recorded");
        let dims: Vec<Option<u64>> = exported[blocks.index]["shape"]
            .as_array()
            .expect("shape")
            .iter()
            .map(serde_json::Value::as_u64)
            .collect();
        let as_u64 = |v: usize| Some(u64::try_from(v).expect("fits"));
        assert_eq!(
            dims[1..],
            [
                as_u64(kv.arity),
                as_u64(kv.num_layers),
                as_u64(kv.slots_per_page(expanded.page_size)),
                as_u64(kv.kv_heads_per_device(n_devices)),
                as_u64(kv.head_dim),
            ],
            "{group}",
        );
    }
}

const M31_TP: &str = "modular/MiniMax-M3.1-preview-tp";
const M31_SLICE: &str = "modular/MiniMax-M3.1-preview-6L";

/// M3.1's graph has one KV group fewer than M3's, so every input after the
/// signal buffers sits one group earlier; the split record still ends every
/// KV record.
#[test]
fn the_m3_1_tp_entry_matches_the_recorded_all_sparse_graph() {
    let params = engine_core::model_registry::params_for_id(M31_TP).expect("registered");
    assert!(engine_core::model_registry::is_tp_servable(M31_TP));
    assert!(!engine_core::model_registry::is_ep_servable(M31_TP));
    assert!(params.decode_capture_blocker().is_none());
    for (n_devices, layout) in TP_LAYOUTS {
        check_layout_in(
            M31_CONTRACT,
            M31_KV_GROUPS,
            &params.input_slots,
            n_devices,
            layout,
        );
    }
}

#[test]
fn the_m3_1_slice_entry_matches_the_recorded_all_sparse_graph() {
    let params = engine_core::model_registry::params_for_id(M31_SLICE).expect("registered");
    assert!(!engine_core::model_registry::is_ep_servable(M31_SLICE));
    check_layout_in(M31_CONTRACT, M31_KV_GROUPS, &params.input_slots, 1, "tp1");
    assert_eq!(
        params
            .kv_cache_configs
            .iter()
            .map(|g| g.num_layers)
            .collect::<Vec<_>>(),
        [6, 6]
    );
    assert_eq!(
        params.weight_adaptation,
        engine_core::WeightAdaptation::MiniMaxM3 {
            num_hidden_layers: 6
        }
    );
    assert_eq!(
        params.indexer_score_scratch_shape(64, 8192, 1),
        Some([4, 64, 65])
    );
}

/// Two groups, both MSA-dispatched, over all 60 layers. At FP8 main KV and
/// the pinned BF16 index-K, TP2: sparse 60 layers x 2 planes x 128 x (2
/// heads x 128) B = 3,932,160; index-K 60 layers x 128 x 128 x 2 B =
/// 1,966,080; 5,898,240 B per page per device.
#[test]
fn the_m3_1_kv_groups_cost_5_898_240_bytes_per_page_per_device_at_tp2() {
    let mut params = engine_core::model_registry::params_for_id(M31_TP).expect("registered");
    params.apply_kv_cache_dtype_override(engine_core::Dtype::Float8E4M3fn);
    let groups = &params.kv_cache_configs;
    assert_eq!(
        groups.iter().map(|g| g.num_layers).collect::<Vec<_>>(),
        [60, 60]
    );
    assert!(groups.iter().all(|g| {
        g.sliding_window().is_none()
            && g.dispatch_metadata == DispatchMetadataSchema::device_batch_cache_length()
    }));
    assert_eq!((groups[1].arity, groups[1].num_kv_heads), (1, 1));
    assert_eq!(groups[1].dtype, engine_core::Dtype::Bfloat16);
    assert_eq!(params.page_size, 128);
    assert_eq!(params.bytes_per_page_on_device(2), 5_898_240);
    assert_eq!(
        params.weight_adaptation,
        engine_core::WeightAdaptation::MiniMaxM3 {
            num_hidden_layers: 60
        }
    );
}

/// M3's tokenizer, stop token (preview2's `generation_config.json`: 200020)
/// and padded vocab.
#[test]
fn the_m3_1_entry_stops_on_its_eos_and_masks_the_padded_vocab() {
    let m31 = engine_core::model_registry::params_for_id(M31_TP).expect("registered");
    assert_eq!(m31.eos_token_ids.as_slice(), &[200_020]);
    assert_eq!(m31.vocab_size, 200_064);
    assert_eq!(m31.sampleable_vocab(), 200_061);
    assert_eq!(m31.hidden_size, 6_144);
}

/// Artifact and head geometry admit the generic M3.1 TP layout.
#[test]
fn the_m3_1_tp_entry_admits_valid_head_shards() {
    let params = engine_core::model_registry::params_for_id(M31_TP).expect("registered");
    for n in [1, 2, 4, 8] {
        let config = engine_core::Config {
            device_ordinals: (0..n).collect(),
            ..engine_core::Config::default()
        };
        assert_eq!(config.validate_for_model(&params), Ok(()), "TP{n}");
        assert_eq!(config.validate_indexer_inputs(&params), Ok(()), "TP{n}");
    }
}

/// MAX's MiniMax-M3.1 preview2 checkpoint exported at TP2 without EP on two
/// virtual SM100 devices (bs32, length 32,768, FP8 KV, prefill budget 4,096):
/// the real graph against the recorded all-sparse contract and the entry.
#[test]
fn the_exported_m3_1_preview2_tp2_mef_matches_the_contract_and_the_registry() {
    check_export_in(
        M31_CONTRACT,
        M31_KV_GROUPS,
        include_str!("testdata/m31_preview2_tp2_input_spec.json"),
        "tp2",
        M31_TP,
        2,
    );
}

/// Preview2's first six layers exported at TP1 without EP on one virtual
/// SM100 device (bs32, length 32,768, FP8 KV, prefill budget 4,096).
#[test]
fn the_exported_m3_1_preview2_6l_tp1_mef_matches_the_contract_and_the_registry() {
    check_export_in(
        M31_CONTRACT,
        M31_KV_GROUPS,
        include_str!("testdata/m31_preview2_6l_tp1_input_spec.json"),
        "tp1",
        M31_SLICE,
        1,
    );
}
