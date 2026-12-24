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
//! Plans input trees, including the vision encoders' trees MAX's own snapshot
//! records, so the Python export and this planner cannot drift apart.

use std::collections::BTreeMap;

use engine_batch::{
    Binding, Compute, Device, Dim, Field, Item, Kind, Layout, Node, Slot, TreeDef, plan, plan_on,
    plan_unbounded,
    tree::{input_tree, leaves, output_tree},
};

/// A decoder role's inputs as `artifact.json` records them.
#[derive(serde::Deserialize)]
struct Inputs {
    in_layouts: Vec<Layout>,
    in_tree: TreeDef,
}

/// The vision encoders' input trees MAX's snapshot records.
fn vision_golden() -> BTreeMap<String, Node> {
    snapshot(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../../../max/tests/tests/pipelines/testdata/vision_input_trees.json"
    ))
}

fn snapshot(path: &str) -> BTreeMap<String, Node> {
    let json = std::fs::read_to_string(path).expect("read MAX's input tree snapshot");
    let cases: BTreeMap<String, Inputs> = serde_json::from_str(&json).expect("parse input trees");
    cases
        .into_iter()
        .map(|(name, inputs)| {
            let node = input_tree(&inputs.in_tree, &inputs.in_layouts)
                .unwrap_or_else(|e| panic!("{name}: {e}"))
                .unwrap_or_else(|| panic!("{name} has no named input tree"));
            (name, node)
        })
        .collect()
}

/// A maximum for every symbolic dim in `node`.
fn dims(node: &Node) -> BTreeMap<String, i64> {
    leaves(node)
        .into_iter()
        .flat_map(|(_, t)| t.shape.iter())
        .filter_map(|d| match d {
            Dim::Symbolic(name) => Some((name.clone(), 4)),
            Dim::Static(_) => None,
        })
        .collect()
}

fn slot<'a>(slots: &'a [Slot], path: &str) -> &'a Slot {
    slots
        .iter()
        .find(|s| s.path == path)
        .unwrap_or_else(|| panic!("no slot {path}"))
}

fn tree(json: serde_json::Value) -> Node {
    serde_json::from_value(json).expect("parse tree")
}

fn tokens_batch(extra: serde_json::Value) -> serde_json::Value {
    let mut children = vec![
        serde_json::json!({"name": "tokens", "dtype": "int64", "shape": ["total_seq_len"], "device": "gpu:0"}),
        serde_json::json!({"name": "row_offsets", "dtype": "uint32", "shape": ["rows"], "device": "gpu:0"}),
        serde_json::json!({"name": "logit_rows", "dtype": "int32", "shape": ["logit_rows"], "device": "gpu:0"}),
    ];
    if !extra.is_null() {
        children.push(extra);
    }
    serde_json::json!({"name": "batch", "kind": "ragged_batch", "children": children})
}

fn refusal(node: &Node, dims: &[(&str, i64)]) -> String {
    let dims = dims.iter().map(|(k, v)| ((*k).to_string(), *v)).collect();
    plan(node, &dims).expect_err("refused").to_string()
}

#[test]
fn a_per_step_dim_needs_a_maximum() {
    let node = tree(serde_json::json!([tokens_batch(serde_json::Value::Null)]));
    assert_eq!(
        refusal(&node, &[("total_seq_len", 8)]),
        r#"batch.row_offsets: dim "rows" has no maximum"#
    );
    let slots = plan(
        &node,
        &[
            ("total_seq_len".into(), 8),
            ("rows".into(), 3),
            ("logit_rows".into(), 3),
        ]
        .into(),
    )
    .expect("plan");
    assert_eq!(slots[0].max_shape, Some(vec![8]));
}

#[test]
fn a_group_missing_a_required_field_is_refused() {
    let node = tree(serde_json::json!([
        {"name": "batch", "kind": "ragged_batch", "children": [
            {"name": "tokens", "dtype": "int64", "shape": [8], "device": "gpu:0"}
        ]}
    ]));
    assert_eq!(
        refusal(&node, &[]),
        "batch: a ragged_batch group needs row_offsets"
    );
}

#[test]
fn a_batch_group_takes_the_rows_the_count_or_neither() {
    let group = |field: Option<serde_json::Value>| {
        let mut children = vec![
            serde_json::json!({"name": "tokens", "dtype": "int64", "shape": [8], "device": "gpu:0"}),
            serde_json::json!({"name": "row_offsets", "dtype": "uint32", "shape": [3], "device": "gpu:0"}),
        ];
        if let Some(field) = field {
            children.push(field);
        }
        tree(serde_json::json!([
            {"name": "batch", "kind": "ragged_batch", "children": children}
        ]))
    };
    let count = || serde_json::json!({"name": "return_n_logits", "dtype": "int64", "shape": [1], "device": "cpu:0"});
    let rows = || serde_json::json!({"name": "logit_rows", "dtype": "int32", "shape": [3], "device": "gpu:0"});
    let no_dims = std::collections::BTreeMap::new();
    // A graph that derives its last rows from the offsets names neither.
    assert!(plan(&group(None), &no_dims).is_ok());
    assert!(plan(&group(Some(count())), &no_dims).is_ok());
    assert!(plan(&group(Some(rows())), &no_dims).is_ok());
}

#[test]
fn a_field_on_the_wrong_side_of_the_bus_is_refused() {
    let node = tree(serde_json::json!([tokens_batch(serde_json::json!(
        {"name": "host_row_offsets", "dtype": "uint32", "shape": [3], "device": "gpu:0"}
    ))]));
    assert_eq!(
        refusal(
            &node,
            &[("total_seq_len", 8), ("rows", 3), ("logit_rows", 3)],
        ),
        "batch.host_row_offsets: host_row_offsets must not live on gpu:0"
    );
}

#[test]
fn leaves_need_a_kinded_group() {
    let node = tree(serde_json::json!([
        {"name": "loose", "dtype": "int64", "shape": [1], "device": "cpu:0"}
    ]));
    assert_eq!(refusal(&node, &[]), "loose: is not in a group with a kind");

    let node = tree(serde_json::json!([
        {"name": "x", "kind": "warp_drive", "children": []}
    ]));
    assert_eq!(refusal(&node, &[]), r#"x: unknown group kind "warp_drive""#);
}

/// Inputs Mach has no producer for: EAGLE drafting, EPLB rebalancing and EPLB
/// profiling. Each must fail its load at the input it cannot feed, rather
/// than serve with that input left unwired.
#[test]
fn an_input_the_engine_cannot_feed_fails_the_load() {
    let hidden_states = tokens_batch(serde_json::json!(
        {"name": "hidden_states", "dtype": "bfloat16", "shape": ["total_seq_len", 64], "device": "gpu:0"}
    ));
    let eplb_log2phy = serde_json::json!(
        {"name": "ep", "kind": "ep_payload", "children": [
            {"name": "eplb_log2phy", "children": [
                {"dtype": "int32", "shape": [16], "device": "gpu:0"}
            ]}
        ]}
    );
    let eplb_profile =
        serde_json::json!({"name": "eplb_profile", "kind": "eplb_profile", "children": []});
    for (item, path) in [
        (hidden_states, "batch.hidden_states"),
        (eplb_log2phy, "ep.eplb_log2phy.0"),
        (eplb_profile, "eplb_profile"),
    ] {
        let node = tree(serde_json::json!([item]));
        let err = plan(&node, &dims(&node)).expect_err(path);
        assert_eq!(err.path, path, "{err}");
    }
}

#[test]
fn every_input_kind_holds_a_required_field() {
    let node: Node = Vec::new();
    assert!(plan(&node, &BTreeMap::new()).expect("empty").is_empty());
    for kind in [
        Kind::RaggedBatch,
        Kind::TpSignals,
        Kind::CollectiveRegions,
        Kind::VisionMerge,
        Kind::MropePositions,
        Kind::PagedKv,
        Kind::RecurrentState,
        Kind::EpPayload,
        Kind::SpecDecode,
        Kind::TokenBitmask,
        Kind::BlockDiffusionInputs,
    ] {
        assert!(!kind.is_output(), "{kind}");
        assert!(kind.fields().any(Field::is_required), "{kind}");
        assert_eq!(Kind::parse(kind.as_str()), Some(kind));
    }
}

/// A `collective_regions` group of three fields, each one rank-1 `uint8`
/// buffer per device with one symbolic size per field, plans as persistent
/// device inputs, field-major.
#[test]
fn collective_regions_are_persistent_per_device_bytes() {
    let field = |name: &str| {
        let dim = format!("collective_regions_{name}_bytes");
        serde_json::json!({"name": name, "children": [
            {"dtype": "uint8", "shape": [dim], "device": "gpu:0"},
            {"dtype": "uint8", "shape": [dim], "device": "gpu:1"}
        ]})
    };
    let node = tree(serde_json::json!([
        {"name": "collective_regions", "kind": "collective_regions", "children": [
            field("data"), field("signal"), field("tcm")
        ]}
    ]));
    let slots = plan(&node, &BTreeMap::new()).expect("plan");
    assert_eq!(
        slots
            .iter()
            .map(|s| (s.path.as_str(), s.field, s.device, s.binding))
            .collect::<Vec<_>>(),
        [
            (
                "collective_regions.data.0",
                Field::CollectiveRegionData,
                Device::Gpu(0),
                Binding::Persistent
            ),
            (
                "collective_regions.data.1",
                Field::CollectiveRegionData,
                Device::Gpu(1),
                Binding::Persistent
            ),
            (
                "collective_regions.signal.0",
                Field::CollectiveRegionSignal,
                Device::Gpu(0),
                Binding::Persistent
            ),
            (
                "collective_regions.signal.1",
                Field::CollectiveRegionSignal,
                Device::Gpu(1),
                Binding::Persistent
            ),
            (
                "collective_regions.tcm.0",
                Field::CollectiveRegionTcm,
                Device::Gpu(0),
                Binding::Persistent
            ),
            (
                "collective_regions.tcm.1",
                Field::CollectiveRegionTcm,
                Device::Gpu(1),
                Binding::Persistent
            ),
        ]
    );
    assert!(slots.iter().all(|s| s.max_shape.is_none()));
    assert_eq!(slot(&slots, "collective_regions.tcm.1").index, [1]);
    // A region on the host is no device memory the group owns.
    let host = tree(serde_json::json!([
        {"name": "collective_regions", "kind": "collective_regions", "children": [
            {"name": "data", "children": [{"dtype": "uint8", "shape": [8], "device": "cpu:0"}]}
        ]}
    ]));
    let err = plan(&host, &BTreeMap::new()).expect_err("a host region");
    assert_eq!(err.path, "collective_regions.data.0", "{err}");
    // The group needs all three regions.
    let partial = tree(serde_json::json!([
        {"name": "collective_regions", "kind": "collective_regions", "children": [field("data")]}
    ]));
    assert!(plan(&partial, &BTreeMap::new()).is_err());
}

/// Group kinds MAX declares that the engine deliberately does not serve; a
/// graph holding one fails its load.
const UNSERVED_KINDS: [&str; 3] = ["collective_regions", "eplb_profile", "hisparse"];

/// Kinds that only wrap a graph's whole tree, whose children the planner
/// reads by their own kinds.
const ROOT_KINDS: [&str; 3] = [
    "decoder_inputs",
    "decoder_outputs",
    "block_diffusion_inputs",
];

#[test]
fn the_engine_knows_every_group_kind_max_declares() {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../../../max/tests/tests/pipelines/testdata/graph_group_kinds.json"
    );
    let json = std::fs::read_to_string(path).expect("read MAX's group kinds");
    let kinds: Vec<String> = serde_json::from_str(&json).expect("parse group kinds");
    for kind in &kinds {
        assert!(
            Kind::parse(kind).is_some()
                || UNSERVED_KINDS.contains(&kind.as_str())
                || ROOT_KINDS.contains(&kind.as_str()),
            "MAX declares a {kind:?} group the engine's kind table does not name"
        );
    }
}

/// A pipeline cut as MAX exports it: the earlier stage returns its tensors
/// under `hidden_states.stage_boundary`, and the later stage takes them, in
/// that order, as its `stage_boundary` group's values.
#[test]
fn a_stage_boundary_is_read_from_one_stage_and_fed_to_the_next() {
    let tensor = || serde_json::json!({"dtype": "bfloat16", "shape": ["total_seq_len", 64], "device": "gpu:0"});
    let outputs = tree(serde_json::json!([
        {"name": "hidden_states", "kind": "hidden_states", "children": [
            {"name": "stage_boundary", "children": [tensor(), tensor()]}
        ]}
    ]));
    let read = engine_batch::plan_outputs(&outputs).expect("plan outputs");
    assert_eq!(
        read.iter()
            .map(|s| (s.path.as_str(), s.field, s.binding))
            .collect::<Vec<_>>(),
        [
            (
                "hidden_states.stage_boundary.0",
                Field::StageBoundaryOutputs,
                Binding::Read
            ),
            (
                "hidden_states.stage_boundary.1",
                Field::StageBoundaryOutputs,
                Binding::Read
            ),
        ]
    );

    let inputs = tree(serde_json::json!([
        tokens_batch(serde_json::Value::Null),
        {"name": "stage_boundary", "kind": "stage_boundary", "children": [
            {"name": "values", "children": [tensor(), tensor()]}
        ]}
    ]));
    let plan = plan(&inputs, &dims(&inputs)).expect("plan");
    for path in ["stage_boundary.values.0", "stage_boundary.values.1"] {
        let fed = slot(&plan, path);
        assert_eq!(
            (fed.kind, fed.field, fed.device),
            (
                Kind::StageBoundary,
                Field::StageBoundaryInputs,
                Device::Gpu(0)
            )
        );
    }
}

fn logits(name: &str) -> serde_json::Value {
    serde_json::json!({"name": name, "dtype": "float32", "shape": ["rows", 8], "device": "gpu:0"})
}

#[test]
fn decoder_outputs_are_read_by_path() {
    let tap = "tap:layers=31:final_norm=1:rows=all:per_device=1";
    let node = tree(serde_json::json!([
        {"name": "logits", "kind": "logits", "children": [
            logits("logits"),
        ]},
        {"name": "hidden_states", "kind": "hidden_states", "children": [
            {"name": tap, "children": [
                {"dtype": "bfloat16", "shape": ["tokens", 64], "device": "gpu:0"},
                {"dtype": "bfloat16", "shape": ["tokens", 64], "device": "gpu:1"}
            ]}
        ]}
    ]));
    let slots = engine_batch::plan_outputs(&node).expect("plan outputs");
    let paths: Vec<_> = slots.iter().map(|s| (s.path.as_str(), s.field)).collect();
    assert_eq!(
        paths,
        [
            ("logits.logits", Field::Logits),
            (
                "hidden_states.tap:layers=31:final_norm=1:rows=all:per_device=1.0",
                Field::HiddenStateTap
            ),
            (
                "hidden_states.tap:layers=31:final_norm=1:rows=all:per_device=1.1",
                Field::HiddenStateTap
            ),
        ]
    );
    assert!(
        slots
            .iter()
            .all(|s| s.binding == Binding::Read && s.max_shape.is_none())
    );
    assert_eq!(slots[2].index, [1]);
    assert_eq!(slots[2].device, Device::Gpu(1));
}

/// A decoder whose device cannot cut its logits to the step's rows returns
/// them on the host, and the engine reads them there.
#[test]
fn decoder_logits_may_live_on_the_host() {
    let node = tree(serde_json::json!([
        {"name": "logits", "kind": "logits", "children": [
            {"name": "logits", "dtype": "float32", "shape": ["rows", 8], "device": "cpu:0"}
        ]}
    ]));
    let slots = engine_batch::plan_outputs(&node).expect("plan outputs");
    let logits = slot(&slots, "logits.logits");
    assert_eq!(
        (logits.field, logits.device, logits.binding),
        (Field::Logits, Device::Cpu, Binding::Read)
    );
}

/// The plan refuses a hidden-states leaf MAX's export does not write: the
/// tap row's bare name, and a tap with no layer, a repeated key or its keys
/// out of order.
#[test]
fn a_hidden_states_leaf_that_is_no_declaration_is_refused() {
    for name in [
        "tap",
        "tap:layers=:final_norm=0:rows=last:per_device=0",
        "tap:layers=1:final_norm=0:rows=last:per_device=0:per_device=1",
        "tap:final_norm=0:layers=1:rows=last:per_device=0",
    ] {
        let node = tree(serde_json::json!([
            {"name": "hidden_states", "kind": "hidden_states", "children": [
                {"name": name, "children": [
                    {"dtype": "bfloat16", "shape": ["tokens", 64], "device": "gpu:0"}
                ]}
            ]}
        ]));
        let err = engine_batch::plan_outputs(&node).expect_err("no declaration");
        assert_eq!(err.path, format!("hidden_states.{name}.0"));
        assert_eq!(
            err.reason,
            format!("the engine cannot feed \"{name}\" of a hidden_states group")
        );
    }
}

/// A graph-API export names its logits leaves `next_token_logits`, `logits`
/// and `logit_offsets`, and its hidden states by mode, and the engine reads
/// each.
#[test]
fn a_graph_api_export_plans_its_logits_and_hidden_states() {
    let modes = [
        ("last", Field::LastHiddenState),
        ("last_per_device", Field::LastHiddenStatePerDevice),
        ("all", Field::AllHiddenStates),
        ("all_normalized", Field::AllNormalizedHiddenStates),
        ("selected_layers", Field::SelectedLayerHiddenStates),
    ];
    for (mode, field) in modes {
        let node = tree(serde_json::json!([
            {"name": "logits", "kind": "logits", "children": [
                logits("next_token_logits"),
                logits("logits"),
                {"name": "logit_offsets", "dtype": "uint32", "shape": ["offsets"], "device": "gpu:0"}
            ]},
            {"name": "hidden_states", "kind": "hidden_states", "children": [
                {"name": mode, "children": [
                    {"dtype": "bfloat16", "shape": ["tokens", 64], "device": "gpu:0"}
                ]}
            ]}
        ]));
        let slots = engine_batch::plan_outputs(&node).expect("plan outputs");
        let paths: Vec<_> = slots.iter().map(|s| (s.path.clone(), s.field)).collect();
        assert_eq!(
            paths,
            [
                (
                    "logits.next_token_logits".to_string(),
                    Field::NextTokenLogits
                ),
                ("logits.logits".to_string(), Field::Logits),
                ("logits.logit_offsets".to_string(), Field::LogitOffsets),
                (format!("hidden_states.{mode}.0"), field),
            ]
        );
    }
}

#[test]
fn inputs_and_outputs_keep_to_their_own_kinds() {
    let outputs = tree(serde_json::json!([
        {"name": "logits", "kind": "logits", "children": [logits("logits")]}
    ]));
    assert_eq!(
        refusal(&outputs, &[("rows", 4)]),
        "logits.logits: a logits group is an output group"
    );
    let inputs = tree(serde_json::json!([tokens_batch(serde_json::Value::Null)]));
    assert_eq!(
        engine_batch::plan_outputs(&inputs)
            .expect_err("refused")
            .to_string(),
        "batch.tokens: a ragged_batch group is an input group"
    );
}

/// A decoder taking MAX's `DecoderInputs` contract, as `artifact.json`
/// records it: its fields in `order`, the KV tree one record per device.
fn decoder_inputs(order: &[&str]) -> Node {
    let paged_kv = serde_json::json!({"kind": "node", "type": "paged_kv",
        "keys": ["kv_blocks", "cache_lengths", "lookup_table", "max_prompt_length",
                 "max_cache_length", "page_stride"],
        "children": [{"kind": "leaf"}, {"kind": "leaf"}, {"kind": "leaf"},
                     {"kind": "leaf"}, {"kind": "leaf"}, {"kind": "leaf"}]});
    let layout = |dtype: &str, shape: serde_json::Value, device: &str| {
        let (kind, id) = device.split_once(':').expect("device");
        serde_json::json!({"buffer": false, "dtype": dtype, "shape": shape,
            "mesh": {"devices": [{"type": kind, "id": id.parse::<u32>().expect("id")}]}})
    };
    let mut children = Vec::new();
    let mut layouts = Vec::new();
    for field in order {
        match *field {
            "tokens" => {
                children.push(serde_json::json!({"kind": "leaf"}));
                layouts.push(layout(
                    "int64",
                    serde_json::json!(["total_seq_len"]),
                    "gpu:0",
                ));
            }
            "input_row_offsets" => {
                children.push(serde_json::json!({"kind": "leaf"}));
                layouts.push(layout(
                    "uint32",
                    serde_json::json!(["input_row_offsets_len"]),
                    "gpu:0",
                ));
            }
            "logit_rows" => {
                children.push(serde_json::json!({"kind": "leaf"}));
                layouts.push(layout("int32", serde_json::json!(["logit_rows"]), "gpu:0"));
            }
            "kv" => {
                children.push(serde_json::json!({"kind": "tuple", "children": [paged_kv]}));
                layouts.extend([
                    layout(
                        "bfloat16",
                        serde_json::json!(["total_num_pages", 2, 2, 128, 8, 16]),
                        "gpu:0",
                    ),
                    layout("uint32", serde_json::json!(["batch"]), "gpu:0"),
                    layout(
                        "uint32",
                        serde_json::json!(["batch", "max_num_pages"]),
                        "gpu:0",
                    ),
                    layout("uint32", serde_json::json!([1]), "cpu:0"),
                    layout("uint32", serde_json::json!([1]), "cpu:0"),
                    layout("int64", serde_json::json!([1]), "cpu:0"),
                ]);
            }
            other => panic!("DecoderInputs has no field {other}"),
        }
    }
    let in_tree: TreeDef = serde_json::from_value(serde_json::json!(
        {"kind": "tuple", "children": [
            {"kind": "tuple", "children": [
                {"kind": "node", "type": "decoder_inputs", "keys": order, "children": children}
            ]},
            {"kind": "dict", "keys": [], "children": []}
        ]}
    ))
    .expect("in_tree");
    let layouts: Vec<Layout> =
        serde_json::from_value(serde_json::Value::Array(layouts)).expect("layouts");
    input_tree(&in_tree, &layouts)
        .expect("build the tree")
        .expect("a named tree")
}

fn fields_in_slot_order(node: &Node) -> Vec<(String, Field)> {
    plan(node, &dims(node))
        .expect("plan")
        .into_iter()
        .map(|s| (s.path, s.field))
        .collect()
}

#[test]
fn a_decoder_inputs_tree_plans_its_fields_in_declared_order() {
    let canonical = decoder_inputs(&["tokens", "input_row_offsets", "logit_rows", "kv"]);
    let slots = plan(&canonical, &dims(&canonical)).expect("plan");
    let head: Vec<_> = slots[..3]
        .iter()
        .map(|s| (s.path.as_str(), s.kind, s.field, s.binding))
        .collect();
    assert_eq!(
        head,
        [
            (
                "tokens",
                Kind::RaggedBatch,
                Field::Tokens,
                Binding::DeviceView
            ),
            (
                "input_row_offsets",
                Kind::RaggedBatch,
                Field::RowOffsets,
                Binding::DeviceView
            ),
            (
                "logit_rows",
                Kind::RaggedBatch,
                Field::LogitRows,
                Binding::DeviceView
            ),
        ]
    );
    let blocks = slot(&slots, "kv.0.kv_blocks");
    assert_eq!(
        (blocks.kind, blocks.group.as_str(), blocks.index.as_slice()),
        (Kind::PagedKv, "kv", [0].as_slice())
    );
    assert_eq!(slots.len(), 9);
}

/// Reordering a decoder's inputs needs only a re-export: the plan follows the
/// tree, and every field keeps its binding wherever it lands.
#[test]
fn a_reordered_decoder_inputs_tree_moves_only_its_slots() {
    let canonical = fields_in_slot_order(&decoder_inputs(&[
        "tokens",
        "input_row_offsets",
        "logit_rows",
        "kv",
    ]));
    let reordered = fields_in_slot_order(&decoder_inputs(&[
        "kv",
        "logit_rows",
        "tokens",
        "input_row_offsets",
    ]));
    assert_eq!(reordered[0].0, "kv.0.kv_blocks");
    assert_eq!(reordered[6], ("logit_rows".into(), Field::LogitRows));
    assert_eq!(reordered[7], ("tokens".into(), Field::Tokens));
    assert_eq!(
        reordered[8],
        ("input_row_offsets".into(), Field::RowOffsets)
    );
    let mut a = canonical.clone();
    let mut b = reordered;
    a.sort();
    b.sort();
    assert_eq!(a, b);
}

#[test]
fn a_decoder_inputs_tree_still_needs_every_batch_field() {
    let node = decoder_inputs(&["tokens", "logit_rows", "kv"]);
    assert_eq!(
        refusal(
            &node,
            &[
                ("total_seq_len", 8),
                ("total_num_pages", 4),
                ("batch", 2),
                ("max_num_pages", 2),
                ("logit_rows", 2),
            ]
        ),
        "<root>: a ragged_batch group needs row_offsets"
    );
}

#[test]
fn vision_inputs_plan_by_their_packing_kind_whatever_their_names() {
    let trees = vision_golden();
    assert_eq!(
        trees.keys().collect::<Vec<_>>(),
        [
            "gemma4",
            "glm5_next",
            "inkling",
            "lfm2_vl",
            "muse_glimmer",
            "qwen2_5vl",
            "qwen3_5"
        ]
    );
    for (name, node) in &trees {
        let slots = plan_unbounded(node).unwrap_or_else(|e| panic!("{name}: {e}"));
        let paths: Vec<_> = leaves(node).into_iter().map(|(p, _)| p).collect();
        let planned: Vec<_> = slots.iter().map(|s| s.path.clone()).collect();
        assert_eq!(planned, paths, "{name}");
        assert!(slots.iter().all(|s| s.max_shape.is_none()), "{name}");
    }
    let gemma4 = plan_unbounded(&trees["gemma4"]).expect("plan gemma4");
    let gather = slot(&gemma4, "pooling.pool_gather_index.1");
    assert_eq!(
        (
            gather.kind,
            gather.field,
            gather.name.as_str(),
            gather.device
        ),
        (
            Kind::VisionRowIndex,
            Field::VisionRowIndex,
            "pool_gather_index",
            Device::Gpu(1)
        )
    );
    assert_eq!(gather.binding, Binding::DeviceView);
    let bound = slot(&gemma4, "segment_bound.max_seq_len");
    assert_eq!(
        (bound.kind, bound.binding),
        (Kind::VisionHostMax, Binding::HostScalar)
    );
    let qwen = plan_unbounded(&trees["qwen3_5"]).expect("plan qwen3_5");
    assert_eq!(slot(&qwen, "signals.signal.0").binding, Binding::Persistent);
    assert_eq!(slot(&qwen, "grids.grid_thw.0").kind, Kind::VisionRows);
}

#[test]
fn a_vision_host_bound_must_live_on_the_host() {
    let node = tree(serde_json::json!([
        {"name": "bound", "kind": "vision_host_max", "children": [
            {"name": "max_seqlen", "dtype": "uint32", "shape": [1], "device": "gpu:0"}
        ]}
    ]));
    let err = plan_unbounded(&node).expect_err("a device bound");
    assert_eq!(err.path, "bound.max_seqlen");
}

#[test]
fn vision_embeddings_are_read_by_path() {
    let node = tree(serde_json::json!([
        {"name": "embeddings", "kind": "vision_embeddings", "children": [
            {"name": "image_embeddings", "children": [
                {"dtype": "bfloat16", "shape": ["rows", 8], "device": "gpu:0"}
            ]}
        ]}
    ]));
    let slots = engine_batch::plan_outputs(&node).expect("plan outputs");
    assert_eq!(
        (slots[0].path.as_str(), slots[0].field),
        ("embeddings.image_embeddings.0", Field::VisionEmbeddings)
    );
}

/// A spec-decode graph's trees as MAX's snapshot records them: the input
/// tree a per-row verify's driver declares, and the outputs
/// `spec_decode_outputs` names.
#[derive(serde::Deserialize)]
struct SpecDecodeTrees {
    in_layouts: Vec<Layout>,
    in_tree: TreeDef,
    out_layouts: Vec<Layout>,
    out_tree: TreeDef,
}

/// The spec-decode input and output trees MAX's snapshot records, planned
/// from the same generated bytes the Python snapshot test reads.
fn spec_decode_golden() -> BTreeMap<String, (Node, Node)> {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../../../max/tests/tests/pipelines/testdata/spec_decode_input_trees.json"
    );
    let json = std::fs::read_to_string(path).expect("read MAX's spec-decode tree snapshot");
    let cases: BTreeMap<String, SpecDecodeTrees> =
        serde_json::from_str(&json).expect("parse the spec-decode trees");
    cases
        .into_iter()
        .map(|(name, trees)| {
            let inputs = input_tree(&trees.in_tree, &trees.in_layouts)
                .unwrap_or_else(|e| panic!("{name}: {e}"))
                .unwrap_or_else(|| panic!("{name} has no named input tree"));
            let outputs = output_tree(&trees.out_tree, &trees.out_layouts)
                .unwrap_or_else(|e| panic!("{name}: {e}"));
            (name, (inputs, outputs))
        })
        .collect()
}

#[test]
fn spec_decode_snapshot_fields_bind_by_name() {
    let trees = spec_decode_golden();
    let (inputs, outputs) = &trees["per_row_verify"];
    // Every leaf the builder declares binds, in tree order.
    let slots = plan_unbounded(inputs).unwrap_or_else(|e| panic!("plan: {e}"));
    let paths: Vec<_> = leaves(inputs).into_iter().map(|(p, _)| p).collect();
    let planned: Vec<_> = slots.iter().map(|s| s.path.clone()).collect();
    assert_eq!(planned, paths);
    // The per-row verify's score carrier, by name.
    let carrier = slot(&slots, "spec.draft_scores");
    assert_eq!(
        (carrier.kind, carrier.field, carrier.name.as_str()),
        (Kind::SpecDecode, Field::DraftScores, "draft_scores")
    );
    let coeffs = slot(&slots, "spec.draft_score_coeffs");
    assert_eq!(
        (coeffs.kind, coeffs.field, coeffs.name.as_str()),
        (
            Kind::SpecDecode,
            Field::DraftScoreCoeffs,
            "draft_score_coeffs"
        )
    );
    // The confidence and verify-lengths outputs, by name.
    let read = engine_batch::plan_outputs(outputs).expect("plan the outputs");
    let out_paths: Vec<_> = leaves(outputs).into_iter().map(|(p, _)| p).collect();
    let read_paths: Vec<_> = read.iter().map(|s| s.path.clone()).collect();
    assert_eq!(read_paths, out_paths);
    let scores = slot(&read, "spec.next_draft_scores");
    assert_eq!(
        (scores.kind, scores.field, scores.name.as_str()),
        (
            Kind::SpecDecodeOutputs,
            Field::NextDraftScores,
            "next_draft_scores"
        )
    );
    let lengths = slot(&read, "spec.verify_lengths");
    assert_eq!(
        (lengths.kind, lengths.field, lengths.name.as_str()),
        (
            Kind::SpecDecodeOutputs,
            Field::VerifyLengths,
            "verify_lengths"
        )
    );
}

/// A block-diffusion denoiser's inputs, as MAX's `BlockDiffusionInputs`
/// contract records them: the root `block_diffusion_inputs` node's five
/// canvas fields, then the `kv` tree of paged-KV groups.
fn block_diffusion_inputs() -> Node {
    let paged_kv = serde_json::json!({"kind": "node", "type": "paged_kv",
        "keys": ["kv_blocks", "cache_lengths", "lookup_table", "max_prompt_length",
                 "max_cache_length", "page_stride"],
        "children": [{"kind": "leaf"}, {"kind": "leaf"}, {"kind": "leaf"},
                     {"kind": "leaf"}, {"kind": "leaf"}, {"kind": "leaf"}]});
    let layout = |dtype: &str, shape: serde_json::Value, device: &str| {
        let (kind, id) = device.split_once(':').expect("device");
        serde_json::json!({"buffer": false, "dtype": dtype, "shape": shape,
            "mesh": {"devices": [{"type": kind, "id": id.parse::<u32>().expect("id")}]}})
    };
    let gpu = |dtype: &str, shape: serde_json::Value| layout(dtype, shape, "gpu:0");
    let cpu = |dtype: &str, shape: serde_json::Value| layout(dtype, shape, "cpu:0");
    let children = serde_json::json!([
        {"kind": "leaf"}, {"kind": "leaf"}, {"kind": "leaf"},
        {"kind": "leaf"}, {"kind": "leaf"},
        {"kind": "tuple", "children": [paged_kv]}
    ]);
    let layouts = serde_json::json!([
        gpu("int64", serde_json::json!(["total_seq_len"])),
        gpu("uint32", serde_json::json!(["input_row_offsets_len"])),
        gpu("bfloat16", serde_json::json!(["total_seq_len", 1000])),
        gpu("float32", serde_json::json!([1])),
        gpu("float32", serde_json::json!([1])),
        gpu(
            "bfloat16",
            serde_json::json!(["total_num_pages", 2, 2, 128, 8, 16])
        ),
        gpu("uint32", serde_json::json!(["batch"])),
        gpu("uint32", serde_json::json!(["batch", "max_num_pages"])),
        cpu("uint32", serde_json::json!([1])),
        cpu("uint32", serde_json::json!([1])),
        cpu("int64", serde_json::json!([1]))
    ]);
    let in_tree: TreeDef = serde_json::from_value(serde_json::json!(
        {"kind": "tuple", "children": [
            {"kind": "tuple", "children": [
                {"kind": "node", "type": "block_diffusion_inputs",
                 "keys": ["tokens", "input_row_offsets", "sc_logits",
                          "sc_enabled", "temperature", "kv"],
                 "children": children}
            ]},
            {"kind": "dict", "keys": [], "children": []}
        ]}
    ))
    .expect("in_tree");
    let layouts: Vec<Layout> = serde_json::from_value(layouts).expect("layouts");
    input_tree(&in_tree, &layouts)
        .expect("build the tree")
        .expect("a named tree")
}

#[test]
fn a_block_diffusion_denoiser_plans_its_canvas_fields_and_kv() {
    let node = block_diffusion_inputs();
    let slots = plan(&node, &dims(&node)).expect("plan");
    let head: Vec<_> = slots[..5]
        .iter()
        .map(|s| (s.path.as_str(), s.kind, s.field, s.binding))
        .collect();
    assert_eq!(
        head,
        [
            (
                "tokens",
                Kind::BlockDiffusionInputs,
                Field::BlockDiffusionTokens,
                Binding::DeviceView
            ),
            (
                "input_row_offsets",
                Kind::BlockDiffusionInputs,
                Field::BlockDiffusionRowOffsets,
                Binding::DeviceView
            ),
            (
                "sc_logits",
                Kind::BlockDiffusionInputs,
                Field::BlockDiffusionScLogits,
                Binding::DeviceView
            ),
            (
                "sc_enabled",
                Kind::BlockDiffusionInputs,
                Field::BlockDiffusionScEnabled,
                Binding::DeviceView
            ),
            (
                "temperature",
                Kind::BlockDiffusionInputs,
                Field::BlockDiffusionTemperature,
                Binding::DeviceView
            ),
        ]
    );
    let blocks = slot(&slots, "kv.0.kv_blocks");
    assert_eq!(
        (blocks.kind, blocks.group.as_str(), blocks.field),
        (Kind::PagedKv, "kv", Field::KvBlocks)
    );
    assert_eq!(blocks.binding, Binding::Persistent);
    assert_eq!(slots.len(), 11);
}

#[test]
fn a_block_diffusion_denoiser_needs_every_canvas_field() {
    let node = block_diffusion_inputs();
    // Drop the sc_logits leaf: the group must refuse the plan by name.
    let mut stripped = node.clone();
    if let Some(Item::Group(group)) = stripped.first_mut() {
        group.children.retain(
            |item| !matches!(item, Item::Tensor(t) if t.name.as_deref() == Some("sc_logits")),
        );
    }
    assert_eq!(
        refusal(
            &stripped,
            &[
                ("total_seq_len", 8),
                ("input_row_offsets_len", 2),
                ("total_num_pages", 4),
                ("batch", 2),
                ("max_num_pages", 2)
            ]
        ),
        "<root>: a block_diffusion_inputs group needs sc_logits"
    );
}

#[test]
fn replay_and_lookback_context_fields_keep_their_residency() {
    let node = tree(serde_json::json!([{
        "name": "context", "kind": "batch_context", "children": [
            {"name": "window_start", "dtype": "int32", "shape": ["rows"], "device": "gpu:0"},
            {"name": "write_floor", "dtype": "int32", "shape": ["rows"], "device": "gpu:0"},
            {"name": "image_token_mask", "dtype": "uint8", "shape": ["merged_seq_len"], "device": "gpu:0"},
            {"name": "lookback_tokens", "dtype": "int64", "shape": ["rows", 3], "device": "gpu:0"},
            {"name": "lookback_source", "dtype": "int64", "shape": ["rows"], "device": "gpu:0"},
            {"name": "lookback_mask", "dtype": "uint8", "shape": ["rows", 3], "device": "gpu:0"},
            {"name": "window_rows", "dtype": "uint8", "shape": ["decoder_rows"], "device": "gpu:0"},
            {"name": "replay_skip", "dtype": "int32", "shape": ["rows"], "device": "gpu:0"},
            {"name": "replay_row_indices", "children": [
                {"dtype": "int32", "shape": ["replay_kept_rows_0"], "device": "gpu:0"},
                {"dtype": "int32", "shape": ["replay_kept_rows_1"], "device": "gpu:1"}
            ]},
            {"name": "replay_offsets", "children": [
                {"dtype": "uint32", "shape": ["replay_bounds_0"], "device": "gpu:0"},
                {"dtype": "uint32", "shape": ["replay_bounds_1"], "device": "gpu:1"}
            ]},
            {"name": "replay_longest", "children": [
                {"dtype": "uint8", "shape": ["replay_longest_0"], "device": "gpu:0"},
                {"dtype": "uint8", "shape": ["replay_longest_1"], "device": "gpu:1"}
            ]}
        ]
    }, {
        "name": "constants", "kind": "static_buffers", "children": [
            {"name": "table_0_weight", "dtype": "uint8", "shape": [100, 256], "device": "cpu:0"},
            {"name": "table_0_scale", "dtype": "uint8", "shape": [100, 8], "device": "cpu:0"}
        ]
    }]));
    let bounds = BTreeMap::from([
        ("rows".into(), 16),
        ("merged_seq_len".into(), 96),
        ("decoder_rows".into(), 64),
        ("replay_bounds_0".into(), 17),
        ("replay_bounds_1".into(), 17),
        ("replay_kept_rows_0".into(), 96),
        ("replay_kept_rows_1".into(), 96),
        ("replay_longest_0".into(), 64),
        ("replay_longest_1".into(), 64),
    ]);
    let slots = plan(&node, &bounds).expect("every context field is a step input");
    assert_eq!(slots.len(), 16);
    for input in slots.iter().filter(|s| s.kind == Kind::BatchContext) {
        let expected = if input.device == Device::Cpu {
            Binding::HostScalar
        } else {
            Binding::DeviceView
        };
        assert_eq!(input.binding, expected, "{}", input.path);
    }
    let offsets = slot(&slots, "context.replay_offsets.1");
    assert_eq!(
        (offsets.field, offsets.device, offsets.binding),
        (Field::ReplayOffsets, Device::Gpu(1), Binding::DeviceView)
    );
    assert_eq!(offsets.index, [1]);
    assert_eq!(offsets.max_shape, Some(vec![17]));
    assert_eq!(
        slot(&slots, "context.lookback_tokens").max_shape,
        Some(vec![16, 3])
    );
    let table = slot(&slots, "constants.table_0_weight");
    assert_eq!(
        (table.field, table.binding),
        (Field::StaticBuffer, Binding::Persistent)
    );
    assert_eq!(table.name, "table_0_weight");

    // Replay offsets staged on the host would bake into a captured step, so
    // they are refused at load.
    let misplaced = tree(serde_json::json!([{
        "name": "context", "kind": "batch_context", "children": [
            {"name": "replay_offsets", "dtype": "uint32", "shape": ["replay_bounds_0"], "device": "cpu:0"}
        ]
    }]));
    assert!(
        plan(&misplaced, &bounds)
            .expect_err("replay offsets live on the device")
            .to_string()
            .contains("replay_offsets must not live on cpu:0")
    );
}

/// Hybrid `HiSparse`'s tables stage each step on their devices, beside the
/// one host mirror the engine binds at boot.
#[test]
fn hisparse_tables_stage_per_device_beside_a_persistent_mirror() {
    let node = tree(serde_json::json!([{
        "name": "hisparse", "kind": "hisparse", "children": [
            {"name": "host_table", "children": [
                {"dtype": "int32", "shape": ["rows", "pages"], "device": "gpu:0"},
                {"dtype": "int32", "shape": ["rows", "pages"], "device": "gpu:1"}
            ]},
            {"name": "hot_table", "children": [
                {"dtype": "uint32", "shape": ["rows", 5], "device": "gpu:0"},
                {"dtype": "uint32", "shape": ["rows", 5], "device": "gpu:1"}
            ]},
            {"name": "host_mirror", "dtype": "uint8", "shape": ["hisparse_mirror_bytes"],
             "device": "cpu:0"}
        ]
    }]));
    let bounds = BTreeMap::from([("rows".into(), 16), ("pages".into(), 24)]);
    let slots = plan(&node, &bounds).expect("a hisparse group is planned");
    let fields: Vec<_> = (slots.iter())
        .map(|s| (s.path.as_str(), s.field, s.binding))
        .collect();
    assert_eq!(
        fields,
        [
            (
                "hisparse.host_table.0",
                Field::HiSparseHostTable,
                Binding::DeviceView
            ),
            (
                "hisparse.host_table.1",
                Field::HiSparseHostTable,
                Binding::DeviceView
            ),
            (
                "hisparse.hot_table.0",
                Field::HiSparseHotTable,
                Binding::DeviceView
            ),
            (
                "hisparse.hot_table.1",
                Field::HiSparseHotTable,
                Binding::DeviceView
            ),
            (
                "hisparse.host_mirror",
                Field::HiSparseHostMirror,
                Binding::Persistent
            ),
        ]
    );
    let hot = slot(&slots, "hisparse.hot_table.1");
    assert_eq!(
        (hot.device, hot.index.as_slice()),
        (Device::Gpu(1), &[1][..])
    );
    assert_eq!(hot.max_shape, Some(vec![16, 5]));
    assert_eq!(slot(&slots, "hisparse.host_mirror").max_shape, None);

    let no_mirror = tree(serde_json::json!([{
        "name": "hisparse", "kind": "hisparse", "children": [
            {"name": "host_table", "dtype": "int32", "shape": ["rows", "pages"], "device": "gpu:0"},
            {"name": "hot_table", "dtype": "uint32", "shape": ["rows", 5], "device": "gpu:0"}
        ]
    }]));
    assert_eq!(
        refusal(&no_mirror, &[("rows", 16), ("pages", 24)]),
        "hisparse: a hisparse group needs host_mirror"
    );
}

/// Tokens or row offsets declared on the host get a host buffer that the
/// engine writes each step.
#[test]
fn tokens_and_row_offsets_may_live_on_the_host() {
    let node = tree(serde_json::json!([
        {"name": "batch", "kind": "ragged_batch", "children": [
            {"name": "tokens", "dtype": "int64", "shape": ["total_seq_len"], "device": "cpu:0"},
            {"name": "row_offsets", "dtype": "uint32", "shape": ["rows"], "device": "cpu:0"},
            {"name": "logit_rows", "dtype": "int32", "shape": ["logit_rows"], "device": "cpu:0"}
        ]}
    ]));
    let slots = plan(&node, &dims(&node)).expect("plan");
    for slot in &slots {
        assert_eq!(slot.device, Device::Cpu);
        assert_eq!(slot.binding, Binding::HostScalar, "{}", slot.path);
    }
}

/// A paged KV group's per-row inputs declared on the host get a host buffer
/// that the engine writes each step, as a graph that pads its rows on the
/// host declares them.
#[test]
fn per_row_kv_inputs_may_live_on_the_host() {
    let node = tree(serde_json::json!([
        tokens_batch(serde_json::Value::Null),
        {"name": "kv", "kind": "paged_kv", "children": [
            {"name": "kv_blocks", "dtype": "bfloat16", "shape": ["pages", 2, 1, 128, 1, 16], "device": "gpu:0"},
            {"name": "cache_lengths", "dtype": "uint32", "shape": ["rows"], "device": "cpu:0"},
            {"name": "lookup_table", "dtype": "uint32", "shape": ["rows", "pages_per_row"], "device": "cpu:0"},
            {"name": "max_prompt_length", "dtype": "uint32", "shape": [1], "device": "cpu:0"},
            {"name": "max_cache_length", "dtype": "uint32", "shape": [1], "device": "cpu:0"},
            {"name": "page_stride", "dtype": "int64", "shape": [1], "device": "cpu:0"},
            {"name": "kv_scales", "dtype": "float32", "shape": ["pages", 2, 1, 128, 1, 1], "device": "gpu:0"},
            {"name": "scales_page_stride", "dtype": "int64", "shape": [1], "device": "cpu:0"},
            {"name": "scales_lookup_table", "dtype": "uint32", "shape": ["rows", "pages_per_row"], "device": "cpu:0"}
        ]}
    ]));
    let slots = plan(&node, &dims(&node)).expect("plan");
    for path in [
        "kv.cache_lengths",
        "kv.lookup_table",
        "kv.scales_lookup_table",
    ] {
        let slot = slot(&slots, path);
        assert_eq!(slot.device, Device::Cpu, "{path}");
        assert_eq!(slot.binding, Binding::HostScalar, "{path}");
    }
    assert_eq!(slot(&slots, "kv.kv_blocks").device, Device::Gpu(0));
}

/// A graph exported for the CPU puts every leaf on `cpu:0`. On the host the
/// planner treats `cpu:0` as the compute device, so a device-resident field
/// such as the KV blocks plans as the device's own buffer; on GPUs the same
/// tree is refused.
#[test]
fn a_cpu_export_plans_its_device_fields_on_the_host_compute_device() {
    let node = tree(serde_json::json!([
        {"name": "batch", "kind": "ragged_batch", "children": [
            {"name": "tokens", "dtype": "int64", "shape": ["total_seq_len"], "device": "cpu:0"},
            {"name": "row_offsets", "dtype": "uint32", "shape": ["rows"], "device": "cpu:0"},
            {"name": "return_n_logits", "dtype": "int64", "shape": [1], "device": "cpu:0"}
        ]},
        {"name": "kv", "kind": "paged_kv", "children": [
            {"name": "kv_blocks", "dtype": "float32", "shape": ["pages", 2, 1, 128, 1, 16], "device": "cpu:0"},
            {"name": "cache_lengths", "dtype": "uint32", "shape": ["rows"], "device": "cpu:0"},
            {"name": "lookup_table", "dtype": "uint32", "shape": ["rows", "pages_per_row"], "device": "cpu:0"},
            {"name": "max_prompt_length", "dtype": "uint32", "shape": [1], "device": "cpu:0"},
            {"name": "max_cache_length", "dtype": "uint32", "shape": [1], "device": "cpu:0"},
            {"name": "page_stride", "dtype": "int64", "shape": [1], "device": "cpu:0"}
        ]}
    ]));
    let slots = plan_on(&node, &dims(&node), Compute::Host).expect("plan on the host");
    let blocks = slot(&slots, "kv.kv_blocks");
    assert_eq!(
        (blocks.device, blocks.binding),
        (Device::Gpu(0), Binding::Persistent)
    );
    assert_eq!(
        slot(&slots, "batch.return_n_logits").binding,
        Binding::HostScalar
    );
    assert_eq!(slot(&slots, "kv.cache_lengths").device, Device::Cpu);

    let err = plan(&node, &dims(&node))
        .expect_err("kv blocks on cpu:0 for GPUs")
        .to_string();
    assert!(err.contains("kv_blocks must not live on cpu:0"), "{err}");
}

/// A speculative graph's drafts, sampling parameters, accepted counts and
/// tokens may live on either side of the bus. Its draft distributions stay
/// on a device.
#[test]
fn spec_token_domain_inputs_and_outputs_may_live_on_the_host() {
    let inputs = tree(serde_json::json!([
        {"name": "batch", "kind": "ragged_batch", "children": [
            {"name": "tokens", "dtype": "int64", "shape": ["total_seq_len"], "device": "gpu:0"},
            {"name": "row_offsets", "dtype": "uint32", "shape": ["rows"], "device": "gpu:0"},
            {"name": "logit_rows", "dtype": "int32", "shape": ["logit_rows"], "device": "cpu:0"}
        ]},
        {"name": "spec", "kind": "spec_decode", "children": [
            {"name": "draft_tokens", "dtype": "int64", "shape": ["rows", "k"], "device": "cpu:0"},
            {"name": "seed", "dtype": "uint64", "shape": ["rows"], "device": "cpu:0"},
            {"name": "temperature", "dtype": "float32", "shape": ["rows"], "device": "cpu:0"},
            {"name": "top_k", "dtype": "int64", "shape": ["rows"], "device": "cpu:0"},
            {"name": "top_p", "dtype": "float32", "shape": ["rows"], "device": "cpu:0"},
            {"name": "max_k", "dtype": "int64", "shape": [1], "device": "cpu:0"},
            {"name": "min_top_p", "dtype": "float32", "shape": [1], "device": "cpu:0"}
        ]}
    ]));
    let slots = plan(&inputs, &dims(&inputs)).expect("plan");
    for path in [
        "spec.draft_tokens",
        "spec.seed",
        "spec.temperature",
        "spec.top_k",
        "spec.top_p",
    ] {
        let slot = slot(&slots, path);
        assert_eq!(slot.device, Device::Cpu, "{path}");
        assert_eq!(slot.binding, Binding::HostScalar, "{path}");
    }

    let outputs = tree(serde_json::json!([
        {"name": "spec", "kind": "spec_decode_outputs", "children": [
            {"name": "num_accepted", "dtype": "int32", "shape": ["rows"], "device": "cpu:0"},
            {"name": "next_tokens", "dtype": "int64", "shape": ["rows"], "device": "cpu:0"},
            {"name": "next_draft_tokens", "dtype": "int64", "shape": ["rows", "k"], "device": "cpu:0"}
        ]}
    ]));
    let slots = engine_batch::plan_outputs(&outputs).expect("plan outputs");
    assert!(slots.iter().all(|s| s.device == Device::Cpu));
    assert!(slots.iter().all(|s| s.binding == Binding::Read));

    let host_probs = tree(serde_json::json!([
        {"name": "spec", "kind": "spec_decode_outputs", "children": [
            {"name": "num_accepted", "dtype": "int32", "shape": ["rows"], "device": "cpu:0"},
            {"name": "next_tokens", "dtype": "int64", "shape": ["rows"], "device": "cpu:0"},
            {"name": "next_draft_tokens", "dtype": "int64", "shape": ["rows", "k"], "device": "cpu:0"},
            {"name": "next_draft_probs", "dtype": "float32", "shape": ["rows", "k", 16], "device": "cpu:0"}
        ]}
    ]));
    let err = engine_batch::plan_outputs(&host_probs)
        .expect_err("host draft distributions")
        .to_string();
    assert!(err.contains("must not live on cpu:0"), "{err}");
}
