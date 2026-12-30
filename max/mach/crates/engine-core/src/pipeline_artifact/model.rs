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
//! The `model` section: the compiled graph of each role.

use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
};

use engine_batch::{Dim, Item, Layout, Node, TreeDef, tree};
use serde::Deserialize;

use super::{ARTIFACT_FILE, ArtifactMetadata, METADATA_FILE};

/// The graph roles the engine serves, named as MAX's text-generation
/// `GraphRole` names them in the `model` section of `artifact.json`. The exporter's
/// task defines the keys, so the loader keeps a role it does not know and the
/// engine ignores it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum GraphRole {
    /// The forward pass.
    Decoder,
    /// The fused target-and-draft speculative step, which serves every forward
    /// of a speculative-decoding export.
    SpecDecoder,
    /// The GPU sampler.
    Sampler,
    /// The GPU sampler with a structured-output bitmask input.
    SamplerBitmask,
    /// The vision encoder.
    Vision,
    /// One image's preprocessing for the vision encoder, run on the CPU.
    VisionPreprocess,
    /// One encoder attention segment of a clip's preprocessing for the
    /// vision encoder, run on the CPU.
    VisionPreprocessVideo,
    /// The one-time expert-parallel handshake.
    EpInit,
    /// The block-diffusion denoiser: one denoise step over a canvas,
    /// reading the committed context and writing the canvas's keys and
    /// values into the slots after it, without committing them.
    BlockDiffusion,
    /// Overlap's one feed: writes a step's tokens (and a speculative
    /// graph's drafts), and bumps its staged cache lengths, in place, from
    /// the outputs of the step in flight, each token at its row's offset in
    /// the packed token input. An export from before the role took this
    /// name stores it as `spec_realize_mixed_inplace`, which no boot reads.
    OverlapFeed,
    /// Fills the decoder's host constants (`static_buffers`) once at boot.
    StaticInit,
    /// Sets up the devices' collective group once at boot and returns the
    /// address and size of each device's regions, which the decoder reads as
    /// its `collective_regions` inputs.
    CollectiveInit,
}

impl GraphRole {
    /// The role's name in `artifact.json`.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Decoder => "decoder",
            Self::SpecDecoder => "spec_decoder",
            Self::Sampler => "sampler",
            Self::SamplerBitmask => "sampler_bitmask",
            Self::Vision => "vision",
            Self::VisionPreprocess => "vision_preprocess",
            Self::VisionPreprocessVideo => "vision_preprocess_video",
            Self::EpInit => "ep_init",
            Self::BlockDiffusion => "block_diffusion",
            Self::OverlapFeed => "overlap_feed",
            Self::StaticInit => "static_init",
            Self::CollectiveInit => "collective_init",
        }
    }
}

/// A compiled graph, resolved against the artifact directory.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompiledGraph {
    /// The role's MEF, which holds only its graph.
    pub mef_path: PathBuf,
    /// The graph's inputs, in order.
    pub inputs: Vec<Layout>,
    /// The structure of the Python call: `(args, kwargs)`.
    pub in_tree: TreeDef,
    /// The graph's outputs, in order.
    pub outputs: Vec<Layout>,
    /// The structure of the call's return value.
    pub out_tree: TreeDef,
}

impl CompiledGraph {
    /// The graph's named input tree, or `None` for a graph called with
    /// positional inputs, whose architecture does not name them yet.
    ///
    /// # Errors
    /// When the structure does not match the layouts.
    pub fn input_tree(&self) -> Result<Option<Node>, String> {
        tree::input_tree(&self.in_tree, &self.inputs)
    }

    /// The graph's named output tree, or `None` for a graph that returns its
    /// outputs positionally.
    ///
    /// # Errors
    /// When the structure does not match the layouts.
    pub fn output_tree(&self) -> Result<Option<Node>, String> {
        if !matches!(
            self.out_tree,
            TreeDef::Dict { .. } | TreeDef::OrderedDict { .. } | TreeDef::Node { .. }
        ) {
            return Ok(None);
        }
        tree::output_tree(&self.out_tree, &self.outputs).map(Some)
    }

    /// The KV block counts and lookup-table widths the graph's layouts pin,
    /// or `None` when its KV dims are symbolic.
    ///
    /// # Errors
    /// When the graph's tree does not match its layouts, or its caches pin
    /// their KV dims inconsistently.
    pub fn fixed_kv(&self) -> Result<Option<FixedKv>, String> {
        let Some(node) = self.input_tree()? else {
            return Ok(None);
        };
        graph_fixed_kv(&node)
    }

    /// The MEF path as the runtime loads it.
    ///
    /// # Errors
    /// A path that is not UTF-8.
    pub fn path(&self) -> Result<String, String> {
        self.mef_path
            .to_str()
            .map(str::to_string)
            .ok_or_else(|| format!("non-UTF-8 MEF path {}", self.mef_path.display()))
    }
}

/// The KV block counts and lookup-table widths a graph's layouts pin, keyed
/// by the cache each `kv_blocks` and `lookup_table` input reads.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct FixedKv {
    /// Each cache's `kv_blocks` inputs' static length, its pool's block
    /// count including the null page.
    pub blocks: BTreeMap<String, i64>,
    /// Each cache's `lookup_table` inputs' static second dim, its pool's
    /// LUT width.
    pub widths: BTreeMap<String, i64>,
}

/// Reads the KV block counts and lookup widths of one graph's named input
/// tree, or `None` when every KV dim is symbolic.
///
/// # Errors
/// When a counted field's dim is neither a size nor a symbol, one cache
/// pins one of its `kv_blocks` count and `lookup_table` width but not the
/// other, or one cache pins its dims and another does not.
fn graph_fixed_kv(node: &Node) -> Result<Option<FixedKv>, String> {
    // Each cache's fixed counts, `None` while its dim is symbolic.
    let mut blocks: BTreeMap<String, Option<i64>> = BTreeMap::new();
    let mut widths: BTreeMap<String, Option<i64>> = BTreeMap::new();
    for item in node {
        fixed_groups(item, "", &mut blocks, &mut widths)?;
    }
    let mut fixed = FixedKv::default();
    let mut symbolic = None;
    for cache in blocks.keys().chain(widths.keys()) {
        let count = blocks.get(cache).copied().flatten();
        match (count, widths.get(cache).copied().flatten()) {
            (Some(count), Some(width)) => {
                fixed.blocks.insert(cache.clone(), count);
                fixed.widths.insert(cache.clone(), width);
            }
            (None, None) => symbolic = symbolic.or(Some(cache)),
            (Some(_), None) => {
                return Err(format!(
                    "the {cache} cache pins its kv_blocks count but not its lookup_table width"
                ));
            }
            (None, Some(_)) => {
                return Err(format!(
                    "the {cache} cache pins its lookup_table width but not its kv_blocks count"
                ));
            }
        }
    }
    match (fixed.blocks.keys().next(), symbolic) {
        (Some(fixed), Some(symbolic)) => Err(format!(
            "the {fixed:?} cache pins its kv_blocks count, but the {symbolic:?} cache leaves \
             it symbolic. One pool cannot be both fixed and sized from the memory budget"
        )),
        (Some(_), None) => Ok(Some(fixed)),
        (None, _) => Ok(None),
    }
}

/// Walks `item` recording every paged-KV group's fixed counts, keyed by
/// each group's path below the graph's `kv` group.
fn fixed_groups(
    item: &Item,
    path: &str,
    blocks: &mut BTreeMap<String, Option<i64>>,
    widths: &mut BTreeMap<String, Option<i64>>,
) -> Result<(), String> {
    match item {
        Item::Group(group) => {
            let path = if path.is_empty() {
                group.name.clone()
            } else {
                format!("{path}.{}", group.name)
            };
            if group.kind.as_deref() == Some("paged_kv") {
                let cache = path
                    .strip_prefix("kv")
                    .map_or(path.as_str(), |rest| rest.strip_prefix('.').unwrap_or(rest));
                for device in &group.children {
                    fixed_dims(cache, device, None, blocks, widths)?;
                }
            } else {
                for child in &group.children {
                    fixed_groups(child, &path, blocks, widths)?;
                }
            }
        }
        Item::Node(children) => {
            for child in children {
                fixed_groups(child, path, blocks, widths)?;
            }
        }
        Item::Tensor(_) => {}
    }
    Ok(())
}

/// Records the `kv_blocks` count and `lookup_table` width one device's
/// paged-KV record pins. `field` names the copies of a replicated input.
///
/// # Errors
/// When a counted field's dim is neither a size nor a symbol, or two of
/// one cache's inputs pin different sizes.
fn fixed_dims(
    cache: &str,
    item: &Item,
    field: Option<&str>,
    blocks: &mut BTreeMap<String, Option<i64>>,
    widths: &mut BTreeMap<String, Option<i64>>,
) -> Result<(), String> {
    match item {
        Item::Tensor(tensor) => {
            let Some(name) = tensor.name.as_deref().or(field) else {
                return Ok(());
            };
            let (sizes, position) = match name {
                "kv_blocks" => (blocks, 0),
                "lookup_table" => (widths, 1),
                _ => return Ok(()),
            };
            let size = static_dim(name, &tensor.shape, position)?;
            match sizes.entry(cache.to_owned()) {
                std::collections::btree_map::Entry::Occupied(held) if held.get() != &size => {
                    return Err(format!(
                        "{name} pins {size:?}, but the cache's other input pins {:?}",
                        held.get()
                    ));
                }
                entry => {
                    entry.or_insert(size);
                }
            }
        }
        Item::Node(children) => {
            for child in children {
                fixed_dims(cache, child, field, blocks, widths)?;
            }
        }
        Item::Group(group) => {
            for copy in &group.children {
                fixed_dims(cache, copy, Some(&group.name), blocks, widths)?;
            }
        }
    }
    Ok(())
}

/// The static size of `shape[position]`, or `None` when it is symbolic.
fn static_dim(path: &str, shape: &[Dim], position: usize) -> Result<Option<i64>, String> {
    match shape.get(position) {
        Some(Dim::Static(size)) => Ok(Some(*size)),
        Some(Dim::Symbolic(_)) => Ok(None),
        None => Err(format!("{path}: has no dim {position}")),
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct FileRef {
    #[serde(rename = "$file")]
    pub(super) file: String,
}

/// One role's graph: MAX's serialized `CompiledCallable`, whose MEF holds
/// only that graph.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct CompiledSection {
    mef: FileRef,
    in_layouts: Vec<Layout>,
    in_tree: TreeDef,
    out_layouts: Vec<Layout>,
    out_tree: TreeDef,
}

/// The graphs of the `model` section.
#[derive(Default)]
pub(super) struct Graphs {
    /// Each role's graph.
    pub(super) roles: BTreeMap<String, CompiledGraph>,
    /// In an artifact of a decoder cut into pipeline stages, each stage's own
    /// graph of a role the artifact lists per stage, in stage order; `None`
    /// for a stage that does not run the role.
    pub(super) stages: BTreeMap<String, Vec<Option<CompiledGraph>>>,
}

/// Reads the `model` section: one MEF per role, or a list of one per
/// pipeline stage, keyed by role, resolved against `dir`. Each graph's MEF
/// must be one of the files `metadata` binds a hash to.
pub(super) fn read_graphs(
    dir: &Path,
    metadata: &ArtifactMetadata,
    section: Option<serde_json::Value>,
) -> Result<Graphs, String> {
    let model = section.ok_or_else(|| {
        format!(
            "{}: {ARTIFACT_FILE} has no model section; the engine needs compiled graphs",
            dir.display()
        )
    })?;
    let model: BTreeMap<String, serde_json::Value> = serde_json::from_value(model)
        .map_err(|e| format!("{}: malformed model section: {e}", dir.display()))?;
    if model.is_empty() {
        return Err(format!(
            "{}: the model section has no graphs",
            dir.display()
        ));
    }
    let graph = |role: &str, raw: serde_json::Value| -> Result<CompiledGraph, String> {
        let compiled: CompiledSection = serde_json::from_value(raw)
            .map_err(|e| format!("{}: malformed model section: {role}: {e}", dir.display()))?;
        if !metadata.files.contains_key(&compiled.mef.file) {
            return Err(format!(
                "{}: the {} graph's MEF {} is not listed in {METADATA_FILE}, so \
                 its hash is not bound",
                dir.display(),
                role,
                compiled.mef.file
            ));
        }
        Ok(CompiledGraph {
            mef_path: dir.join(&compiled.mef.file),
            inputs: compiled.in_layouts,
            in_tree: compiled.in_tree,
            outputs: compiled.out_layouts,
            out_tree: compiled.out_tree,
        })
    };
    let mut graphs = Graphs::default();
    for (role, raw) in model {
        if let serde_json::Value::Array(stages) = raw {
            let stages = (stages.into_iter())
                .map(|raw| (!raw.is_null()).then(|| graph(&role, raw)).transpose())
                .collect::<Result<_, _>>()?;
            graphs.stages.insert(role, stages);
        } else {
            let compiled = graph(&role, raw)?;
            graphs.roles.insert(role, compiled);
        }
    }
    Ok(graphs)
}

#[cfg(test)]
mod tests {
    use super::{
        super::{
            ARTIFACT_FILE, GraphRole, PipelineArtifact,
            test_support::{self, graphs, temp_artifact, write_artifact},
        },
        Dim, Item, graph_fixed_kv,
    };

    #[test]
    fn rejects_a_mef_whose_hash_is_not_bound() {
        let dir = write_artifact(&temp_artifact("unbound"), &graphs(), &serde_json::json!({}));
        test_support::write_metadata(&dir, &[ARTIFACT_FILE.to_string()]);
        let err = PipelineArtifact::load(&dir).expect_err("unbound mef must refuse");
        assert!(err.contains("not listed"), "{err}");
        std::fs::remove_dir_all(&dir).expect("remove artifact");
    }

    #[test]
    fn keeps_a_role_the_engine_does_not_serve() {
        let dir = write_artifact(
            &temp_artifact("role"),
            &[("decoder", b"decoder mef"), ("draft", b"draft mef")],
            &serde_json::json!({}),
        );
        let artifact = PipelineArtifact::load(&dir).expect("unknown roles load");
        assert!(artifact.graph(GraphRole::Decoder).is_some());
        assert_eq!(
            artifact.graphs["draft"].mef_path,
            dir.join("draft/model.mef")
        );
        std::fs::remove_dir_all(&dir).expect("remove artifact");
    }

    #[test]
    fn rejects_an_artifact_without_a_model_section() {
        let dir = temp_artifact("no-model");
        std::fs::create_dir_all(&dir).expect("create artifact dir");
        std::fs::write(dir.join(ARTIFACT_FILE), r#"{"tokenizer": {}}"#).expect("write sections");
        test_support::write_metadata(&dir, &[ARTIFACT_FILE.to_string()]);
        let err = PipelineArtifact::load(&dir).expect_err("no model section must refuse");
        assert!(err.contains("no model section"), "{err}");
        std::fs::remove_dir_all(&dir).expect("remove artifact");
    }

    /// Writes an artifact whose decoder takes one paged KV cache's inputs,
    /// `kv_blocks` shaped `blocks` and `lookup_table` shaped `width`.
    fn kv_artifact(
        test: &str,
        blocks: &serde_json::Value,
        width: &serde_json::Value,
    ) -> std::path::PathBuf {
        let dir = temp_artifact(test);
        let layout = |dtype: &str, shape: serde_json::Value, device: &str| {
            serde_json::json!({
                "buffer": false, "dtype": dtype, "shape": shape,
                "mesh": {"devices": [{"type": device, "id": 0}]},
            })
        };
        let leaf = serde_json::json!({"kind": "leaf"});
        let paged_kv = serde_json::json!({
            "kind": "node", "type": "paged_kv",
            "keys": ["kv_blocks", "cache_lengths", "lookup_table", "max_prompt_length",
                     "max_cache_length", "page_stride"],
            "children": [leaf.clone(), leaf.clone(), leaf.clone(), leaf.clone(),
                          leaf.clone(), leaf.clone()],
        });
        let sections = serde_json::json!({
            "model": {"decoder": {
                "mef": {"$file": "decoder/model.mef"},
                "in_layouts": [
                    layout("bfloat16", serde_json::json!([blocks, 2, 2, 128, 8, 128]), "gpu"),
                    layout("uint32", serde_json::json!(["batch"]), "gpu"),
                    layout("uint32", serde_json::json!(["batch", width]), "gpu"),
                    layout("uint32", serde_json::json!([1]), "cpu"),
                    layout("uint32", serde_json::json!([1]), "cpu"),
                    layout("int64", serde_json::json!([1]), "cpu"),
                ],
                "in_tree": {"kind": "tuple", "children": [
                    {"kind": "tuple", "children": [
                        {"kind": "ordered_dict", "keys": ["kv"], "children": [paged_kv]},
                    ]},
                    {"kind": "dict", "keys": [], "children": []},
                ]},
                "out_layouts": [],
                "out_tree": {"kind": "tuple", "children": []},
            }},
            "engine_config": test_support::engine_config(),
            "kv_cache": test_support::kv_cache(),
            "sampling_defaults": test_support::sampling_defaults(),
        });
        std::fs::create_dir_all(dir.join("decoder")).expect("role dir");
        std::fs::write(dir.join("decoder/model.mef"), b"decoder mef").expect("mef");
        std::fs::write(dir.join(ARTIFACT_FILE), sections.to_string()).expect("sections");
        test_support::write_metadata(
            &dir,
            &[ARTIFACT_FILE.to_string(), "decoder/model.mef".into()],
        );
        dir
    }

    #[test]
    fn fixed_kv_reads_the_static_counts_by_cache() {
        let dir = kv_artifact("fixed-kv", &serde_json::json!(1024), &serde_json::json!(40));
        let artifact = PipelineArtifact::load(&dir).expect("artifact loads");
        let decoder = artifact.graph(GraphRole::Decoder).expect("decoder");
        let fixed = decoder
            .fixed_kv()
            .expect("tree parses")
            .expect("counts pin");
        assert_eq!(fixed.blocks[""], 1024);
        assert_eq!(fixed.widths[""], 40);
        std::fs::remove_dir_all(&dir).expect("remove artifact");
    }

    #[test]
    fn fixed_kv_is_none_while_a_dim_is_symbolic() {
        let dir = kv_artifact(
            "fixed-kv-symbolic",
            &serde_json::json!("total_num_pages"),
            &serde_json::json!("max_num_pages"),
        );
        let artifact = PipelineArtifact::load(&dir).expect("artifact loads");
        let decoder = artifact.graph(GraphRole::Decoder).expect("decoder");
        assert!(decoder.fixed_kv().expect("tree parses").is_none());
        std::fs::remove_dir_all(&dir).expect("remove artifact");
    }

    /// A replicated input of a paged-KV record names its copies by its
    /// group, and its static dims pin as a single device's would.
    #[test]
    fn fixed_kv_reads_a_replicated_input() {
        let tensor = |name: Option<&str>, shape: Vec<Dim>| {
            Item::Tensor(engine_batch::Tensor {
                name: name.map(str::to_owned),
                dtype: "uint32".into(),
                shape,
                device: "gpu:0".into(),
                buffer: false,
            })
        };
        let replicated = |name: &str, shape: Vec<Dim>| {
            Item::Group(engine_batch::Group {
                name: name.into(),
                kind: None,
                children: vec![tensor(None, shape.clone()), tensor(None, shape)],
            })
        };
        let record = Item::Group(engine_batch::Group {
            name: "kv".into(),
            kind: Some("paged_kv".into()),
            children: vec![Item::Node(vec![
                tensor(Some("kv_blocks"), vec![Dim::Static(1024), Dim::Static(2)]),
                replicated("max_prompt_length", vec![Dim::Static(1)]),
                replicated(
                    "lookup_table",
                    vec![Dim::Symbolic("batch".into()), Dim::Static(40)],
                ),
            ])],
        });
        let fixed = graph_fixed_kv(&vec![record])
            .expect("the dims agree")
            .expect("the dims pin");
        assert_eq!(fixed.blocks[""], 1024);
        assert_eq!(fixed.widths[""], 40);
    }

    #[test]
    fn fixed_kv_refuses_a_count_pinned_without_its_width() {
        let dir = kv_artifact(
            "fixed-kv-mixed",
            &serde_json::json!(1024),
            &serde_json::json!("max_num_pages"),
        );
        let artifact = PipelineArtifact::load(&dir).expect("artifact loads");
        let decoder = artifact.graph(GraphRole::Decoder).expect("decoder");
        let err = decoder
            .fixed_kv()
            .expect_err("a half-pinned cache must refuse");
        assert!(err.contains("lookup_table width"), "{err}");
        std::fs::remove_dir_all(&dir).expect("remove artifact");
    }

    #[test]
    fn fixed_kv_refuses_a_width_pinned_without_its_count() {
        let dir = kv_artifact(
            "fixed-kv-width-only",
            &serde_json::json!("total_num_pages"),
            &serde_json::json!(40),
        );
        let artifact = PipelineArtifact::load(&dir).expect("artifact loads");
        let decoder = artifact.graph(GraphRole::Decoder).expect("decoder");
        let err = decoder
            .fixed_kv()
            .expect_err("a half-pinned cache must refuse");
        assert!(err.contains("kv_blocks count"), "{err}");
        std::fs::remove_dir_all(&dir).expect("remove artifact");
    }

    /// The `kv` group of paged-KV caches with these `kv_blocks` counts and
    /// `lookup_table` widths.
    fn caches(dims: &[(&str, Dim, Dim)]) -> Vec<Item> {
        let tensor = |name: &str, shape: Vec<Dim>| {
            Item::Tensor(engine_batch::Tensor {
                name: Some(name.into()),
                dtype: "uint32".into(),
                shape,
                device: "gpu:0".into(),
                buffer: false,
            })
        };
        let cache = |(name, blocks, width): &(&str, Dim, Dim)| {
            Item::Group(engine_batch::Group {
                name: (*name).into(),
                kind: Some("paged_kv".into()),
                children: vec![Item::Node(vec![
                    tensor("kv_blocks", vec![blocks.clone(), Dim::Static(2)]),
                    tensor(
                        "lookup_table",
                        vec![Dim::Symbolic("batch".into()), width.clone()],
                    ),
                ])],
            })
        };
        vec![Item::Group(engine_batch::Group {
            name: "kv".into(),
            kind: None,
            children: dims.iter().map(cache).collect(),
        })]
    }

    fn symbolic(name: &str) -> Dim {
        Dim::Symbolic(name.into())
    }

    /// A symbolic cache that sorts first does not hide a later cache's
    /// half-pinned dims.
    #[test]
    fn fixed_kv_checks_every_cache_whatever_its_order() {
        let dims = [
            ("a", symbolic("a_pages"), symbolic("a_width")),
            ("b", symbolic("b_pages"), Dim::Static(40)),
        ];
        let err = graph_fixed_kv(&caches(&dims)).expect_err("b is half pinned");
        assert!(err.contains("the b cache"), "{err}");
        let dims = [
            ("a", symbolic("a_pages"), symbolic("a_width")),
            ("b", Dim::Static(1024), symbolic("b_width")),
        ];
        let err = graph_fixed_kv(&caches(&dims)).expect_err("b is half pinned");
        assert!(err.contains("the b cache"), "{err}");
    }

    /// One pool cannot be fixed for one cache and measured for another,
    /// whichever sorts first.
    #[test]
    fn fixed_kv_refuses_fixed_and_symbolic_caches() {
        let fixed = ("fixed", Dim::Static(1024), Dim::Static(40));
        let free = ("free", symbolic("pages"), symbolic("width"));
        for dims in [[fixed.clone(), free.clone()], [free.clone(), fixed.clone()]] {
            let err = graph_fixed_kv(&caches(&dims)).expect_err("a mixed graph must refuse");
            assert!(err.contains("leaves it symbolic"), "{err}");
        }
        let both = [free.clone(), ("other", symbolic("p"), symbolic("w"))];
        assert_eq!(graph_fixed_kv(&caches(&both)), Ok(None));
    }
}
