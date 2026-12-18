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
//! A compiled graph's input or output tree, built from what `artifact.json`
//! records for a role: its layouts in graph order, and the `max.tree`
//! structure of the call (`in_layouts` and `in_tree`, or `out_layouts` and
//! `out_tree`).
//!
//! Leaf order is graph slot order; a group's `kind` names the feature it
//! feeds wherever it sits, and names give each leaf a path such as
//! `kv.sliding_attention.0.cache_lengths`. Python writes the structure with
//! `max/_artifact/value_types.py` and the layouts with
//! `max/tensor/tensor_spec_serialization.py`.

use std::fmt;

use serde::Deserialize;

/// A list of children: tensors, groups, or further positional lists. Tests
/// write one in this compact form as JSON.
pub type Node = Vec<Item>;

#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
#[serde(untagged)]
pub enum Item {
    Group(Group),
    Tensor(Tensor),
    Node(Node),
}

#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Group {
    pub name: String,
    /// Absent on a group that only organizes, such as the `kv` container.
    #[serde(default)]
    pub kind: Option<String>,
    pub children: Node,
}

#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Tensor {
    /// Absent on a positional leaf, such as one device's copy of an input.
    #[serde(default)]
    pub name: Option<String>,
    /// The `DType` name, e.g. `bfloat16`.
    pub dtype: String,
    pub shape: Vec<Dim>,
    /// `gpu:<i>` or `cpu:<i>`.
    pub device: String,
    /// Mutated in place by the graph rather than read.
    #[serde(default)]
    pub buffer: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
#[serde(untagged)]
pub enum Dim {
    Static(i64),
    /// A symbol's name, or an expression over symbols such as an output's
    /// `input_row_offsets_len + -1`.
    Symbolic(String),
}

/// One graph input or output as MAX records its layout. The mesh's shape and
/// axis names are not read.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
pub struct Layout {
    /// Whether the graph may write through the input.
    pub buffer: bool,
    /// The dtype as MAX names it, such as `"int64"`.
    pub dtype: String,
    /// One entry per dimension: a size, a symbol's name, or an expression.
    pub shape: Vec<serde_json::Value>,
    pub mesh: Mesh,
    /// How the tensor maps onto each mesh axis.
    #[serde(default)]
    pub placements: Vec<Placement>,
}

impl Layout {
    /// Whether every device of the mesh holds the whole tensor. A layout
    /// that records no placements says nothing, so it is not.
    fn is_replicated(&self) -> bool {
        !self.placements.is_empty() && self.placements.iter().all(|p| p.kind == "replicated")
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
pub struct Placement {
    /// `replicated`, `sharded`, `partial` or `unknown`.
    #[serde(rename = "type")]
    pub kind: String,
}

#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
pub struct Mesh {
    pub devices: Vec<MeshDevice>,
}

#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
pub struct MeshDevice {
    #[serde(rename = "type")]
    pub kind: String,
    pub id: u32,
}

/// The structure of a call's arguments or results, as `max.tree.TreeDef`
/// serializes it.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum TreeDef {
    Leaf,
    Ref {
        meta: serde_json::Value,
    },
    Static {
        meta: serde_json::Value,
    },
    List {
        children: Vec<TreeDef>,
    },
    Tuple {
        children: Vec<TreeDef>,
    },
    Dict {
        keys: Vec<String>,
        children: Vec<TreeDef>,
    },
    OrderedDict {
        keys: Vec<String>,
        children: Vec<TreeDef>,
    },
    /// A node of a class `max.tree.kind` names, such as a graph group or a
    /// KV cache record.
    Node {
        #[serde(rename = "type")]
        node_type: String,
        keys: Vec<String>,
        children: Vec<TreeDef>,
    },
}

impl TreeDef {
    fn children(&self) -> &[TreeDef] {
        match self {
            Self::Leaf | Self::Ref { .. } | Self::Static { .. } => &[],
            Self::List { children }
            | Self::Tuple { children }
            | Self::Dict { children, .. }
            | Self::OrderedDict { children, .. }
            | Self::Node { children, .. } => children,
        }
    }

    fn keys(&self) -> Option<&[String]> {
        match self {
            Self::Dict { keys, .. } | Self::OrderedDict { keys, .. } | Self::Node { keys, .. } => {
                Some(keys)
            }
            _ => None,
        }
    }

    fn node_type(&self) -> Option<&str> {
        match self {
            Self::Node { node_type, .. } => Some(node_type),
            _ => None,
        }
    }
}

/// Builds a role's input tree from its call structure and input layouts.
///
/// The call structure is `(args, kwargs)`. A graph traced from a named tree
/// takes that tree as its one argument, and gets it back; a graph called
/// with positional inputs only has no tree, so `None`.
///
/// # Errors
///
/// When the structure does not match the layouts, or holds a static value
/// or a repeated leaf, which no graph input is.
pub fn input_tree(call: &TreeDef, layouts: &[Layout]) -> Result<Option<Node>, String> {
    let TreeDef::Tuple { children } = call else {
        return Err("a call's structure must be an (args, kwargs) tuple".into());
    };
    let [args, kwargs] = children.as_slice() else {
        return Err("a call's structure must be an (args, kwargs) tuple".into());
    };
    if !kwargs.children().is_empty() {
        return Err("a graph's call takes no keyword arguments".into());
    }
    match args.children() {
        [only] if only.node_type() == Some(DECODER_INPUTS) => {
            output_tree(only, layouts).map(|node| Some(group_leaves(node, "ragged_batch")))
        }
        [only] if only.node_type() == Some(BLOCK_DIFFUSION_INPUTS) => {
            output_tree(only, layouts).map(|node| Some(group_leaves(node, BLOCK_DIFFUSION_INPUTS)))
        }
        [only] if only.keys().is_some() => output_tree(only, layouts).map(Some),
        _ => {
            // Still checks the structure against the layouts.
            output_tree(args, layouts)?;
            Ok(None)
        }
    }
}

/// The root kind of a decoder that takes MAX's `DecoderInputs` contract.
pub const DECODER_INPUTS: &str = "decoder_inputs";

/// The root kind of a denoiser that takes MAX's `BlockDiffusionInputs`
/// contract.
pub const BLOCK_DIFFUSION_INPUTS: &str = "block_diffusion_inputs";

/// Gives the leaves directly under a root their own group of `kind`, so the
/// engine finds each field by name. The root's kinded children, such as the
/// `kv` tree, are untouched, and each run of leaves keeps its place in slot
/// order.
fn group_leaves(node: Node, kind: &str) -> Node {
    let mut grouped = Node::new();
    for item in node {
        match (item, grouped.last_mut()) {
            (Item::Tensor(tensor), Some(Item::Group(Group { name, children, .. })))
                if name.is_empty() =>
            {
                children.push(Item::Tensor(tensor));
            }
            (Item::Tensor(tensor), _) => grouped.push(Item::Group(Group {
                name: String::new(),
                kind: Some(kind.into()),
                children: vec![Item::Tensor(tensor)],
            })),
            (other, _) => grouped.push(other),
        }
    }
    grouped
}

/// Builds a role's output tree, or any tree whose leaves are `layouts` in
/// order, from its structure.
///
/// # Errors
///
/// When the structure does not match the layouts, or holds a static value
/// or a repeated leaf.
pub fn output_tree(structure: &TreeDef, layouts: &[Layout]) -> Result<Node, String> {
    let mut leaves = layouts.iter();
    let node = Builder {
        leaves: &mut leaves,
    }
    .node(structure, "", false)?;
    if leaves.next().is_some() {
        return Err(format!(
            "the structure holds fewer leaves than the {} layouts",
            layouts.len()
        ));
    }
    Ok(node)
}

struct Builder<'a, 'b> {
    leaves: &'a mut std::slice::Iter<'b, Layout>,
}

impl Builder<'_, '_> {
    /// Builds the children of an interior node. Inside a kinded group, the
    /// kinds of nested nodes, such as a recurrent leaf's, are not the
    /// engine's concern and are dropped.
    fn node(&mut self, def: &TreeDef, path: &str, in_kind: bool) -> Result<Node, String> {
        if let Some(keys) = def.keys() {
            let mut node = Node::new();
            for (key, child) in keys.iter().zip(def.children()) {
                node.push(self.named(key, child, &join(path, key), in_kind)?);
            }
            return Ok(node);
        }
        match def {
            TreeDef::List { children } | TreeDef::Tuple { children } => children
                .iter()
                .enumerate()
                .map(|(i, child)| self.positional(child, &join(path, &i.to_string()), in_kind))
                .collect(),
            other => Err(format!("{}: expected a node, got {other:?}", show(path))),
        }
    }

    fn named(
        &mut self,
        name: &str,
        def: &TreeDef,
        path: &str,
        in_kind: bool,
    ) -> Result<Item, String> {
        if matches!(def, TreeDef::Leaf) {
            return self.leaf(Some(name), path);
        }
        let kind = if in_kind {
            None
        } else {
            def.node_type()
                .map(str::to_owned)
                .or(lifted_kind(def, path)?)
        };
        let children = self.node(def, path, in_kind || kind.is_some())?;
        Ok(Item::Group(Group {
            name: name.into(),
            kind,
            children,
        }))
    }

    fn positional(&mut self, def: &TreeDef, path: &str, in_kind: bool) -> Result<Item, String> {
        if matches!(def, TreeDef::Leaf) {
            return self.leaf(None, path);
        }
        if !in_kind && def.node_type().is_some() {
            return Err(format!(
                "{}: a kinded node needs a name, or a named list of its kind",
                show(path)
            ));
        }
        Ok(Item::Node(self.node(def, path, in_kind)?))
    }

    /// Builds a leaf. A leaf replicated over several devices is one graph
    /// input per device, in mesh order, so it becomes those per-device
    /// copies: a group of positional leaves under its name, as a tuple of
    /// one copy per device would be.
    fn leaf(&mut self, name: Option<&str>, path: &str) -> Result<Item, String> {
        let layout = self.leaves.next().ok_or_else(|| {
            format!(
                "{}: the structure holds more leaves than layouts",
                show(path)
            )
        })?;
        let shape: Vec<Dim> = layout
            .shape
            .iter()
            .map(|d| parse_dim(d).ok_or_else(|| format!("{}: malformed dim {d}", show(path))))
            .collect::<Result<_, _>>()?;
        let tensor = |name: Option<String>, device: &MeshDevice| Tensor {
            name,
            dtype: layout.dtype.clone(),
            shape: shape.clone(),
            device: format!("{}:{}", device.kind, device.id),
            buffer: layout.buffer,
        };
        match layout.mesh.devices.as_slice() {
            [device] => Ok(Item::Tensor(tensor(name.map(str::to_owned), device))),
            devices if !devices.is_empty() && layout.is_replicated() => {
                let copies = devices
                    .iter()
                    .map(|d| Item::Tensor(tensor(None, d)))
                    .collect();
                Ok(match name {
                    Some(name) => Item::Group(Group {
                        name: name.into(),
                        kind: None,
                        children: copies,
                    }),
                    None => Item::Node(copies),
                })
            }
            _ => Err(format!(
                "{}: a graph input lives on one device, or is replicated over several",
                show(path)
            )),
        }
    }
}

/// The kind of a list of per-device records, such as a cache's
/// `[paged_kv, paged_kv]`: every child is a node of the one kind.
fn lifted_kind(def: &TreeDef, path: &str) -> Result<Option<String>, String> {
    let (TreeDef::List { children } | TreeDef::Tuple { children }) = def else {
        return Ok(None);
    };
    let kinds: Vec<_> = children.iter().map(TreeDef::node_type).collect();
    match kinds.first() {
        Some(Some(first)) if kinds.iter().all(|k| k == &Some(*first)) => {
            Ok(Some((*first).to_owned()))
        }
        _ if kinds.iter().any(Option::is_some) => Err(format!(
            "{}: a list of kinded nodes holds nodes of one kind only",
            show(path)
        )),
        _ => Ok(None),
    }
}

/// Parses a dim as `layout_to_json` writes it: a size, a symbol, or an
/// operator over dims, formatted as `AlgebraicDim` prints it.
fn parse_dim(value: &serde_json::Value) -> Option<Dim> {
    if let Some(n) = value.as_i64() {
        return Some(Dim::Static(n));
    }
    expr(value).map(Dim::Symbolic)
}

fn expr(value: &serde_json::Value) -> Option<String> {
    if let Some(n) = value.as_i64() {
        return Some(n.to_string());
    }
    if let Some(name) = value.as_str() {
        return Some(name.to_owned());
    }
    let op = match value.get("op")?.as_str()? {
        "add" => " + ",
        "mul" => " * ",
        "div" => " // ",
        _ => return None,
    };
    let operands = value
        .get("operands")?
        .as_array()?
        .iter()
        .map(|operand| {
            let text = expr(operand)?;
            Some(if operand.is_object() {
                format!("({text})")
            } else {
                text
            })
        })
        .collect::<Option<Vec<_>>>()?;
    Some(operands.join(op))
}

/// Every leaf of `node` in slot order, with its dotted path.
#[must_use]
pub fn leaves(node: &Node) -> Vec<(String, &Tensor)> {
    let mut out = Vec::new();
    walk(node, "", &mut out);
    out
}

fn walk<'a>(node: &'a Node, path: &str, out: &mut Vec<(String, &'a Tensor)>) {
    for (index, item) in node.iter().enumerate() {
        match item {
            Item::Group(g) => walk(&g.children, &join(path, &g.name), out),
            Item::Tensor(t) => {
                let key = t.name.clone().unwrap_or_else(|| index.to_string());
                out.push((join(path, &key), t));
            }
            Item::Node(n) => walk(n, &join(path, &index.to_string()), out),
        }
    }
}

fn join(path: &str, key: &str) -> String {
    if path.is_empty() {
        key.to_string()
    } else {
        format!("{path}.{key}")
    }
}

fn show(path: &str) -> &str {
    if path.is_empty() { "<root>" } else { path }
}

impl fmt::Display for Dim {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Static(n) => write!(f, "{n}"),
            Self::Symbolic(s) => f.write_str(s),
        }
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    fn layout(dtype: &str, shape: &serde_json::Value, device: &str, buffer: bool) -> Layout {
        let (kind, id) = device.split_once(':').expect("device");
        serde_json::from_value(json!({
            "buffer": buffer,
            "dtype": dtype,
            "shape": shape,
            "mesh": {
                "devices": [{"type": kind, "id": id.parse::<u32>().expect("id")}],
                "shape": [1],
                "axis_names": ["x"],
            },
            "placements": [{"type": "replicated"}],
        }))
        .expect("layout")
    }

    fn leaf() -> serde_json::Value {
        json!({"kind": "leaf"})
    }

    fn call(arg: &serde_json::Value) -> TreeDef {
        serde_json::from_value(json!({"kind": "tuple", "children": [
            {"kind": "tuple", "children": [arg]},
            {"kind": "dict", "keys": [], "children": []},
        ]}))
        .expect("call structure")
    }

    #[test]
    fn builds_groups_tensors_and_per_device_records() {
        let structure = call(
            &json!({"kind": "ordered_dict", "keys": ["batch", "kv", "signals"], "children": [
                {"kind": "node", "type": "ragged_batch", "keys": ["tokens"], "children": [leaf()]},
                {"kind": "dict", "keys": ["sliding_attention"], "children": [
                    {"kind": "list", "children": [
                        {"kind": "node", "type": "paged_kv", "keys": ["kv_blocks"], "children": [leaf()]},
                    ]},
                ]},
                {"kind": "node", "type": "tp_signals", "keys": ["signal"], "children": [
                    {"kind": "tuple", "children": [leaf()]},
                ]},
            ]}),
        );
        let layouts = [
            layout("int64", &json!(["total_seq_len"]), "gpu:0", false),
            layout("bfloat16", &json!(["pages", 2, 128]), "gpu:0", true),
            layout("uint8", &json!([64]), "gpu:0", true),
        ];
        let node = input_tree(&structure, &layouts)
            .expect("build tree")
            .expect("a named tree");

        let paths: Vec<_> = leaves(&node).into_iter().map(|(p, _)| p).collect();
        assert_eq!(
            paths,
            [
                "batch.tokens",
                "kv.sliding_attention.0.kv_blocks",
                "signals.signal.0",
            ]
        );
        let Item::Group(kv) = &node[1] else {
            panic!("kv is a group")
        };
        assert_eq!(kv.kind, None);
        let Item::Group(sliding) = &kv.children[0] else {
            panic!("sliding_attention is a group")
        };
        assert_eq!(sliding.kind.as_deref(), Some("paged_kv"));
        let (_, blocks) = &leaves(&node)[1];
        assert_eq!(
            blocks.shape,
            [
                Dim::Symbolic("pages".into()),
                Dim::Static(2),
                Dim::Static(128)
            ]
        );
        assert!(blocks.buffer);
    }

    #[test]
    fn a_replicated_leaf_is_one_copy_per_device() {
        let structure = call(
            &json!({"kind": "ordered_dict", "keys": ["vision"], "children": [
                {"kind": "node", "type": "vision_merge", "keys": ["image_embeddings"], "children": [leaf()]},
            ]}),
        );
        let mut replicated = layout("bfloat16", &json!(["rows", 64]), "gpu:0", false);
        replicated.mesh.devices.push(MeshDevice {
            kind: "gpu".into(),
            id: 1,
        });
        let node = input_tree(&structure, std::slice::from_ref(&replicated))
            .expect("build tree")
            .expect("a named tree");
        let built: Vec<_> = leaves(&node)
            .into_iter()
            .map(|(path, t)| (path, t.device.clone()))
            .collect();
        assert_eq!(
            built,
            [
                ("vision.image_embeddings.0".to_string(), "gpu:0".to_string()),
                ("vision.image_embeddings.1".to_string(), "gpu:1".to_string()),
            ]
        );

        // A layout without placements may be sharded, so it is refused too.
        let mut unplaced = replicated.clone();
        unplaced.placements.clear();
        let err = input_tree(&structure, &[unplaced]).expect_err("no placements");
        assert!(err.contains("replicated over several"), "{err}");

        // A sharded leaf's copies differ in shape, which the engine does not
        // stage.
        replicated.placements = vec![Placement {
            kind: "sharded".into(),
        }];
        let err = input_tree(&structure, &[replicated]).expect_err("sharded");
        assert!(err.contains("replicated over several"), "{err}");
    }

    #[test]
    fn positional_inputs_have_no_tree() {
        let structure: TreeDef = serde_json::from_value(json!({"kind": "tuple", "children": [
            {"kind": "tuple", "children": [leaf(), leaf()]},
            {"kind": "dict", "keys": [], "children": []},
        ]}))
        .expect("call structure");
        let layouts = [
            layout("int64", &json!([1]), "cpu:0", false),
            layout("int64", &json!([1]), "cpu:0", false),
        ];
        assert_eq!(input_tree(&structure, &layouts), Ok(None));
    }

    #[test]
    fn drops_kinds_nested_in_a_kinded_group() {
        let structure = json!({"kind": "dict", "keys": ["state"], "children": [
            {"kind": "list", "children": [
                {"kind": "node", "type": "recurrent_state", "keys": ["leaves"], "children": [
                    {"kind": "tuple", "children": [
                        {"kind": "node", "type": "recurrent_leaf", "keys": ["pool"], "children": [leaf()]},
                    ]},
                ]},
            ]},
        ]});
        let layouts = [layout("float32", &json!(["rows", 4]), "gpu:0", true)];
        let node = input_tree(&call(&structure), &layouts)
            .expect("build tree")
            .expect("a named tree");
        let Item::Group(state) = &node[0] else {
            panic!("state is a group")
        };
        assert_eq!(state.kind.as_deref(), Some("recurrent_state"));
        assert_eq!(leaves(&node)[0].0, "state.0.leaves.0.pool");
    }

    #[test]
    fn formats_an_algebraic_dim() {
        let structure: TreeDef = serde_json::from_value(json!(
            {"kind": "dict", "keys": ["logits"], "children": [leaf()]}
        ))
        .expect("structure");
        let shape = json!([{"op": "add", "operands": ["input_row_offsets_len", -1]}]);
        let node = output_tree(&structure, &[layout("float32", &shape, "gpu:0", false)])
            .expect("build tree");
        assert_eq!(
            leaves(&node)[0].1.shape,
            [Dim::Symbolic("input_row_offsets_len + -1".into())]
        );
    }

    #[test]
    fn a_decoder_outputs_root_holds_the_kinded_groups() {
        let structure: TreeDef = serde_json::from_value(json!(
            {"kind": "node", "type": "decoder_outputs", "keys": ["logits"], "children": [
                {"kind": "node", "type": "logits", "keys": ["next_token_logits"],
                 "children": [leaf()]}
            ]}
        ))
        .expect("structure");
        let node = output_tree(
            &structure,
            &[layout("float32", &json!(["rows", 8]), "gpu:0", false)],
        )
        .expect("build tree");
        let [Item::Group(logits)] = node.as_slice() else {
            panic!("expected one group, got {node:?}");
        };
        assert_eq!(logits.kind.as_deref(), Some("logits"));
        assert_eq!(leaves(&node)[0].0, "logits.next_token_logits");
    }

    #[test]
    fn a_decoder_inputs_root_groups_its_leaves_as_the_ragged_batch() {
        let record = json!({"kind": "node", "type": "paged_kv",
            "keys": ["kv_blocks", "cache_lengths"], "children": [leaf(), leaf()]});
        let structure = call(&json!({"kind": "node", "type": "decoder_inputs",
            "keys": ["tokens", "input_row_offsets", "kv", "return_n_logits"],
            "children": [leaf(), leaf(), {"kind": "tuple", "children": [record]}, leaf()]}));
        let layouts = [
            layout("int64", &json!(["total_seq_len"]), "gpu:0", false),
            layout("uint32", &json!(["input_row_offsets_len"]), "gpu:0", false),
            layout("bfloat16", &json!(["pages", 2, 128]), "gpu:0", true),
            layout("uint32", &json!(["batch"]), "gpu:0", false),
            layout("int64", &json!([1]), "cpu:0", false),
        ];
        let node = input_tree(&structure, &layouts)
            .expect("build tree")
            .expect("a named tree");

        let paths: Vec<_> = leaves(&node).into_iter().map(|(p, _)| p).collect();
        assert_eq!(
            paths,
            [
                "tokens",
                "input_row_offsets",
                "kv.0.kv_blocks",
                "kv.0.cache_lengths",
                "return_n_logits",
            ]
        );
        let kinds: Vec<_> = node
            .iter()
            .map(|item| match item {
                Item::Group(g) => (g.name.as_str(), g.kind.as_deref()),
                other => panic!("expected a group, got {other:?}"),
            })
            .collect();
        assert_eq!(
            kinds,
            [
                ("", Some("ragged_batch")),
                ("kv", Some("paged_kv")),
                ("", Some("ragged_batch")),
            ]
        );
    }

    #[test]
    fn refuses_a_leaf_count_mismatch() {
        let structure: TreeDef = serde_json::from_value(json!(
            {"kind": "dict", "keys": ["x"], "children": [leaf()]}
        ))
        .expect("structure");
        assert!(output_tree(&structure, &[]).is_err());
        let two = [
            layout("int64", &json!([1]), "cpu:0", false),
            layout("int64", &json!([1]), "cpu:0", false),
        ];
        assert!(output_tree(&structure, &two).is_err());
    }
}
