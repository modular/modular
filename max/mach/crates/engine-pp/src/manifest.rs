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
//! Validated stage ownership and artifact identities.

use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    io::Read,
    path::{Path, PathBuf},
};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

/// 3: an optional [`DsparkDraft`] whose context KV the stages write. A manifest
/// without one is still written and read as version 2.
pub const SCHEMA_VERSION: u32 = 3;
/// The file of a `max export` artifact that binds every other one by digest.
const VISION_METADATA: &str = "metadata.json";
const SCHEMA_VERSION_WITHOUT_DRAFT: u32 = 2;
/// 3: the PP-only `Tier` RPC (a stage dKV tier over the unified pool).
/// 4: a failed tier load reports each leaf's landed run (`TierDone::landed`).
/// 5: every tier save carries its placement key (`WireSaveItem::placement_key`).
pub const PROTOCOL_VERSION: u32 = 5;

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Artifact {
    pub path: String,
    pub sha256: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct BoundaryTensor {
    pub name: String,
    pub dtype: String,
    pub shape: Vec<usize>,
    pub layout: String,
    pub sharding: String,
}

/// Where one of a stage's layers sits in one cache class: its index among
/// the stage's layers of that class. A layer in two classes, such as a GLM
/// full layer (MLA and the indexer), has one record per class.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CacheLayer {
    pub global_layer_id: usize,
    pub cache_class: usize,
    pub local_layer_index: usize,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Stage {
    pub stage_id: usize,
    pub layer_start: usize,
    pub layer_end: usize,
    pub tp_width: usize,
    pub embedding: bool,
    pub head: bool,
    pub sampler: bool,
    pub mef: Artifact,
    pub inputs: Artifact,
    pub weights: Artifact,
    pub weight_contract: Artifact,
    pub boundary_inputs: Vec<BoundaryTensor>,
    pub boundary_outputs: Vec<BoundaryTensor>,
    /// The last stage's sampler MEF, built for the manifest's vocabulary and
    /// row capacity. Without one the tail takes the argmax and only greedy
    /// requests are served.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sampler_mef: Option<Artifact>,
    /// Set on a last stage whose MEF fuses verification and drafting.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub speculation: Option<Speculation>,
}

impl Stage {
    /// Every file the stage loads, each checked against its digest.
    pub fn artifacts(&self) -> impl Iterator<Item = &Artifact> {
        [
            &self.mef,
            &self.inputs,
            &self.weights,
            &self.weight_contract,
        ]
        .into_iter()
        .chain(&self.sampler_mef)
        .chain(self.speculation.as_ref().map(|spec| &spec.draft_weights))
    }
}

/// A `DSpark` draft whose context KV the stages write, so a pipeline prefill
/// hands it to decoders beside the target's KV. Every boundary carries the
/// draft's running context sum after the hidden states, and the last stage
/// writes the draft's cache: one more KV leaf, after the target's.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct DsparkDraft {
    /// The draft checkpoint's shards, which the stages load `draft.` weights
    /// from.
    pub checkpoint_weights_sha256: BTreeMap<String, String>,
    /// SHA-256 of the draft checkpoint's `config.json`.
    pub config_sha256: String,
    /// Target layers whose outputs feed the draft's context, ascending.
    pub target_layer_ids: Vec<usize>,
    pub num_layers: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub kv_dtype: String,
    /// The draft's sliding attention window: the last stage keeps, and an
    /// export ships, only the window ending at the prompt's end.
    pub window: usize,
}

/// The second boundary tensor of a manifest with a [`DsparkDraft`].
pub const DSPARK_CONTEXT_BOUNDARY: &str = "dspark_context";

/// The second boundary tensor of a GLM pipeline: the last top-k selection
/// ([`PipelineManifest::selection_width`]).
pub const SELECTION_BOUNDARY: &str = "selection";

/// How a speculating last stage drafts and verifies.
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Speculation {
    /// The draft is the target checkpoint's own `NextN` layer.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub self_draft: bool,
    /// Only `mtp`: a draft over the final hidden states and the stage's own
    /// last sliding and full caches.
    pub method: String,
    /// Drafts each step verifies and proposes per row.
    pub draft_tokens: usize,
    /// `greedy` accepts a draft only when it is the target's argmax;
    /// `stochastic` rejection-samples it with the row's sampling parameters.
    pub acceptance: String,
    /// Names the draft checkpoint the stage MEF's draft weights load from.
    pub draft_weights: Artifact,
    /// The draft checkpoint's shards, checked before the stage loads them.
    pub checkpoint_weights_sha256: BTreeMap<String, String>,
    /// SHA-256 of the draft checkpoint's `config.json`.
    pub config_sha256: String,
}

/// Most drafts a speculating stage may verify per row.
pub const MAX_DRAFT_TOKENS: usize = 16;

/// The manifest `kv_dtype` of a packed NVFP4 KV cache: `uint8` values of two
/// E2M1 elements with `float8_e4m3fn` scales in companion leaves.
pub const FP4_KV_DTYPE: &str = "float4_e2m1fn";

/// A model family with a stage graph exporter.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StageArchitecture {
    /// Gemma 4: sliding-window layers in layer class 0, full attention in 1.
    /// Each class is one KV leaf (a window leaf and a full leaf).
    Gemma4,
    /// MiniMax-M3.1: MSA on every layer, so one layer class covers both KV
    /// groups, and each group (MSA and index-K) is its own full leaf.
    MiniMaxM3,
    /// GLM-5.3 (`glm_moe_dsa`): MLA on every layer (class 0) and the indexer
    /// on full layers only (class 1). A full layer is in both classes.
    GlmMoeDsa,
    /// GLM-5.3-Flash (`glm5_next`): KDA linear attention (class 0), whose
    /// state is a per-request row, and sparse MLA (class 1), whose latent,
    /// indexer keys and scales are paged and whose k-pool tail ring is a row.
    /// The MTP layer the last stage drafts with is one more sparse layer of
    /// the target's own leaves. Every stage holds the widest stage's slots
    /// per class, so the stages' leaves agree.
    Glm5Next,
}

impl StageArchitecture {
    fn parse(name: &str) -> Option<Self> {
        match name {
            "gemma4" => Some(Self::Gemma4),
            "minimax_m3" => Some(Self::MiniMaxM3),
            "glm_moe_dsa" => Some(Self::GlmMoeDsa),
            "glm5_next" => Some(Self::Glm5Next),
            _ => None,
        }
    }

    /// Layer classes an attention type belongs to. A leaf covers one class
    /// ([`Self::leaf_classes`]). Empty means the architecture does not know
    /// the type. A GLM full layer is in both the MLA class and the indexer
    /// class; every other known type is in one class.
    #[must_use]
    pub fn cache_classes(self, attention: &str) -> &'static [usize] {
        match (self, attention) {
            (Self::Gemma4, "sliding_attention")
            | (Self::MiniMaxM3, "sparse_attention")
            | (Self::GlmMoeDsa, "shared")
            | (Self::Glm5Next, "linear_attention") => &[0],
            (Self::Gemma4, "full_attention") | (Self::Glm5Next, "deepseek_sparse_attention") => {
                &[1]
            }
            (Self::GlmMoeDsa, "full") => &[0, 1],
            _ => &[],
        }
    }

    /// Layer classes of the architecture.
    #[must_use]
    pub const fn num_cache_classes(self) -> usize {
        match self {
            Self::Gemma4 | Self::GlmMoeDsa | Self::Glm5Next => 2,
            Self::MiniMaxM3 => 1,
        }
    }

    /// The layer class each KV leaf covers, in leaf order (the KV groups'
    /// order). M3.1's MSA and index-K groups both cover every layer of class
    /// 0, so they are two leaves of one class. GLM's three groups are the MLA
    /// latent over every layer, then the indexer's keys and scales over the
    /// full layers only. Flash's paged leaves are the sparse layers' latent,
    /// indexer keys and scales (class 1); its row leaves follow
    /// ([`Self::row_leaf_classes`]).
    #[must_use]
    pub const fn leaf_classes(self) -> &'static [usize] {
        match self {
            Self::Gemma4 => &[0, 1],
            Self::MiniMaxM3 => &[0, 0],
            Self::GlmMoeDsa => &[0, 1, 1],
            Self::Glm5Next => &[1, 1, 1],
        }
    }

    /// The layer class of each per-request row leaf the pool holds after the
    /// paged leaves (and any packed scales), in leaf order: a recurrent
    /// model's state. Flash's are the KDA conv window and recurrent state
    /// (class 0) and the k-pool tail ring over the sparse layers (class 1),
    /// the order the complete engine declares `rec.conv`, `rec.state` and
    /// `rec.tail`. Empty for an attention-only family.
    #[must_use]
    pub const fn row_leaf_classes(self) -> &'static [usize] {
        match self {
            Self::Gemma4 | Self::MiniMaxM3 | Self::GlmMoeDsa => &[],
            Self::Glm5Next => &[0, 0, 1],
        }
    }

    /// KV leaves a stage holds.
    #[must_use]
    pub const fn num_leaves(self) -> usize {
        self.leaf_classes().len()
    }

    /// The layer class of each scales leaf a packed NVFP4 cache
    /// ([`FP4_KV_DTYPE`]) appends after [`Self::leaf_classes`], one per
    /// packed group in group order. Empty when the family has no packed
    /// cache. M3.1 packs both of its groups; GLM packs only the MLA latent,
    /// since its indexer keys stay FP8.
    #[must_use]
    pub const fn packed_scales_classes(self) -> &'static [usize] {
        match self {
            Self::Gemma4 | Self::Glm5Next => &[],
            Self::MiniMaxM3 => &[0, 0],
            Self::GlmMoeDsa => &[0],
        }
    }

    /// Whether the graph fixes the dtype of each leaf of
    /// [`Self::leaf_classes`] under a dense `kv_dtype`, in leaf order. M3.1's
    /// index-K keys stay BF16, and GLM's and Flash's indexer keys stay FP8
    /// beside `float32` scales. The other leaves store `kv_dtype`.
    #[must_use]
    pub const fn leaf_dtype_pinned(self) -> &'static [bool] {
        match self {
            Self::Gemma4 => &[false, false],
            Self::MiniMaxM3 => &[false, true],
            Self::GlmMoeDsa | Self::Glm5Next => &[false, true, true],
        }
    }

    /// Whether the last stage drafts with a layer the target checkpoint
    /// ships, whose caches are the target's own leaves (Flash's MTP layer,
    /// one more sparse layer) or leaves of their own after them (GLM-5.3's
    /// `NextN` layer).
    #[must_use]
    pub const fn self_drafts(self) -> bool {
        matches!(self, Self::GlmMoeDsa | Self::Glm5Next)
    }

    /// Whether a self-drafting last stage's draft layer takes one more slot
    /// of the target's own sparse class rather than leaves of its own.
    #[must_use]
    pub const fn draft_in_target_leaves(self) -> bool {
        matches!(self, Self::Glm5Next)
    }
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct PipelineManifest {
    pub schema_version: u32,
    pub architecture: String,
    pub checkpoint_revision: String,
    /// Original checkpoint shard identities for cross-graph handoff validation.
    #[serde(default)]
    pub checkpoint_weights_sha256: std::collections::BTreeMap<String, String>,
    pub config_sha256: String,
    pub checkpoint_config: Artifact,
    pub max_build: String,
    pub num_layers: usize,
    pub hidden_size: usize,
    pub max_rows: usize,
    pub max_tokens: usize,
    pub max_context: usize,
    pub page_size: usize,
    pub attention_types: Vec<String>,
    pub kv_dtype: String,
    pub weight_dtype: String,
    pub stages: Vec<Stage>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dspark_draft: Option<DsparkDraft>,
    /// The int32 width of the top-k selection every cut of a GLM pipeline
    /// carries beside the hidden states: the selected keys' token positions,
    /// which a stage that starts on a shared layer resolves against its own
    /// cache and reuses.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub selection_width: Option<usize>,
    /// The width of the hidden states a cut carries when it is not the hidden
    /// size: GLM-5.3-Flash hands on its `hc_mult` residual streams flattened,
    /// `hc_mult * hidden_size` wide.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub boundary_hidden_size: Option<usize>,
    /// The `max export` artifact (`.m`) whose vision graphs a GLM-5.3-Flash
    /// pipeline's first stage encodes images with, as `--vision-mef-path`
    /// names one. Its digest is its `metadata.json`'s, which binds every
    /// other file of the artifact.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vision: Option<Artifact>,
}

/// Folded into [`PipelineManifest::checkpoint_identity_digest`] in place of
/// shard digests by a manifest that records none — plain text, so the line
/// never collides with a `shard.` one — keeping such a manifest's share
/// distinct from every recorded checkpoint's.
const UNRECORDED_SHARDS: &str = "unrecorded-shards";

impl PipelineManifest {
    /// Reads and verifies every artifact before constructing a runtime.
    pub fn load(path: &Path) -> Result<(Self, [u8; 32]), String> {
        Self::load_selected(path, None)
    }

    /// Verifies only the worker's own artifacts and the common checkpoint configuration.
    pub fn load_stage(path: &Path, stage_id: usize) -> Result<(Self, [u8; 32]), String> {
        Self::load_selected(path, Some(stage_id))
    }

    /// Verifies the common checkpoint configuration but no stage artifact. A
    /// node of a multi-node pipeline holds only its own stages, and each of
    /// its workers verifies its own artifacts as it loads.
    pub fn read(path: &Path) -> Result<(Self, [u8; 32]), String> {
        let bytes = fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let manifest: Self = serde_json::from_slice(&bytes).map_err(|e| e.to_string())?;
        manifest.validate()?;
        manifest
            .checkpoint_config
            .verify(path.parent().ok_or("manifest has no parent")?)?;
        Ok((manifest, Sha256::digest(&bytes).into()))
    }

    /// The vision artifact of the bundle whose manifest sits in `root`, once
    /// its `metadata.json` matches the manifest's digest of it.
    ///
    /// # Errors
    /// A missing or modified `metadata.json`, or a path outside `root`.
    pub fn vision_artifact(&self, root: &Path) -> Result<Option<PathBuf>, String> {
        let Some(vision) = &self.vision else {
            return Ok(None);
        };
        Artifact {
            path: format!("{}/{VISION_METADATA}", vision.path),
            sha256: vision.sha256.clone(),
        }
        .verify(root)
        .map_err(|e| format!("the bundle's vision artifact: {e}"))?;
        Ok(Some(root.join(&vision.path)))
    }

    fn load_selected(path: &Path, stage_id: Option<usize>) -> Result<(Self, [u8; 32]), String> {
        let (manifest, hash) = Self::read(path)?;
        let root = path.parent().ok_or("manifest has no parent")?;
        if stage_id.is_some_and(|id| id >= manifest.stages.len()) {
            return Err("stage ID outside manifest".into());
        }
        for stage in manifest
            .stages
            .iter()
            .filter(|stage| stage_id.is_none_or(|id| stage.stage_id == id))
        {
            for artifact in stage.artifacts() {
                artifact.verify(root)?;
            }
        }
        Ok((manifest, hash))
    }

    /// The layer class each KV leaf of a stage covers, in leaf order. A
    /// packed NVFP4 cache ([`FP4_KV_DTYPE`]) follows them with one scales
    /// leaf per packed group, over the same layers
    /// ([`StageArchitecture::packed_scales_classes`]).
    ///
    /// # Errors
    /// An unsupported architecture.
    pub fn leaf_classes(&self) -> Result<Vec<usize>, String> {
        let architecture = self.stage_architecture()?;
        let scales = if self.kv_dtype == FP4_KV_DTYPE {
            architecture.packed_scales_classes()
        } else {
            &[]
        };
        Ok(architecture
            .leaf_classes()
            .iter()
            .chain(scales)
            .copied()
            .collect())
    }

    /// `NextN`'s KV leaf classes, in decoder group order. Only the last stage
    /// holds these leaves when it self-drafts with a layer that has leaves of
    /// its own; a draft layer in the target's leaves adds none.
    ///
    /// # Errors
    /// An unsupported architecture.
    pub fn nextn_draft_leaf_classes(&self) -> Result<Vec<usize>, String> {
        let architecture = self.stage_architecture()?;
        if self.speculation().is_some_and(|spec| spec.self_draft)
            && !architecture.draft_in_target_leaves()
        {
            self.leaf_classes()
        } else {
            Ok(Vec::new())
        }
    }

    /// The layer class of each per-request row leaf every stage holds after
    /// its paged leaves ([`StageArchitecture::row_leaf_classes`]).
    ///
    /// # Errors
    /// An unsupported architecture.
    pub fn row_leaf_classes(&self) -> Result<Vec<usize>, String> {
        Ok(self.stage_architecture()?.row_leaf_classes().to_vec())
    }

    /// KV leaves of the pipeline's pool: target leaves, scales included, the
    /// row leaves of a recurrent model, then the `DSpark` draft's or
    /// `NextN`'s leaves, held only by the last stage.
    ///
    /// # Errors
    /// An unsupported architecture.
    pub fn num_leaves(&self) -> Result<usize, String> {
        Ok(self.leaf_classes()?.len()
            + self.row_leaf_classes()?.len()
            + usize::from(self.dspark_draft.is_some())
            + self.nextn_draft_leaf_classes()?.len())
    }

    /// Whether each leaf of [`Self::num_leaves`], in order, is a packed
    /// cache's scales leaf ([`StageArchitecture::packed_scales_classes`])
    /// rather than a values leaf, a row leaf or a scales group of the
    /// architecture's own.
    ///
    /// # Errors
    /// An unsupported architecture.
    pub fn packed_scales_leaves(&self) -> Result<Vec<bool>, String> {
        let values = self.stage_architecture()?.num_leaves();
        let target: Vec<bool> = (0..self.leaf_classes()?.len())
            .map(|leaf| leaf >= values)
            .collect();
        let nextn = !self.nextn_draft_leaf_classes()?.is_empty();
        Ok(target
            .iter()
            .copied()
            .chain(self.row_leaf_classes()?.iter().map(|_| false))
            .chain(self.dspark_draft.as_ref().map(|_| false))
            .chain(target.iter().copied().filter(|_| nextn))
            .collect())
    }

    /// The width of the hidden states every cut carries.
    #[must_use]
    pub fn boundary_hidden_size(&self) -> usize {
        self.boundary_hidden_size.unwrap_or(self.hidden_size)
    }

    /// The layer class a self-drafting last stage's draft layer adds one
    /// layer of to the target's own leaves (Flash's MTP layer, a sparse-MLA
    /// layer), or `None` when the draft has leaves of its own or there is
    /// no draft.
    #[must_use]
    pub fn draft_layer_class(&self) -> Option<usize> {
        let architecture = StageArchitecture::parse(&self.architecture)?;
        (self.speculation().is_some_and(|spec| spec.self_draft)
            && architecture.draft_in_target_leaves())
        .then_some(1)
    }

    /// The stage whose graph writes the `DSpark` draft's cache, the last, when
    /// the manifest has a draft.
    #[must_use]
    pub fn dspark_draft_stage(&self) -> Option<usize> {
        self.dspark_draft
            .as_ref()
            .map(|_| self.stages.len().saturating_sub(1))
    }

    /// The target-checkpoint term a pipeline stage's dKV share keys on
    /// (`kv_config_hash` v5): a digest of the manifest's checkpoint identity
    /// — its revision, its shard digests and its config digest — so a
    /// stage restarting on a revised checkpoint rekeys its share instead of
    /// reattaching stale KV. A manifest that records no shards (older or
    /// hand-built; the stage then loads its checkpoint without checking any
    /// shard against a digest) folds the [`UNRECORDED_SHARDS`] marker in
    /// their place, so its term keys apart from every recorded
    /// checkpoint's. The stage composition and the MEF digests are
    /// deliberately not folded, so re-exporting the same checkpoint keeps a
    /// stage's share, and a repartition rekeys only through the layer range
    /// (`pipeline_layers`), never through the checkpoint term.
    #[must_use]
    pub fn checkpoint_identity_digest(&self) -> String {
        use std::fmt::Write as _;

        let mut text = format!(
            "checkpoint_revision={}\nconfig_sha256={}\n",
            self.checkpoint_revision, self.config_sha256
        );
        if self.checkpoint_weights_sha256.is_empty() {
            let _ = writeln!(text, "shards={UNRECORDED_SHARDS}");
        } else {
            for (shard, digest) in &self.checkpoint_weights_sha256 {
                let _ = writeln!(text, "shard.{shard}={digest}");
            }
        }
        digest_hex(text.as_bytes())
    }

    /// The drafter term a pipeline stage's dKV share keys on: a digest of the
    /// `DSpark` draft's identity — its shard digests, its config digest and
    /// the target layers it taps — folded for every stage, conservative by
    /// design: one identity per pipeline, though only the last stage's
    /// stored KV depends on the draft. The draft's geometry (layers, heads,
    /// window, dtype) is its leaf's layout, already folded there. `None`
    /// without a draft; the caller folds its no-drafter term.
    #[must_use]
    pub fn dspark_draft_identity_digest(&self) -> Option<String> {
        use std::fmt::Write as _;

        let draft = self.dspark_draft.as_ref()?;
        let mut text = format!("config_sha256={}\n", draft.config_sha256);
        for (shard, digest) in &draft.checkpoint_weights_sha256 {
            let _ = writeln!(text, "shard.{shard}={digest}");
        }
        let taps = draft
            .target_layer_ids
            .iter()
            .map(usize::to_string)
            .collect::<Vec<_>>()
            .join(",");
        let _ = writeln!(text, "target_layer_ids={taps}");
        Some(digest_hex(text.as_bytes()))
    }

    /// The last stage has a sampler MEF, so requests may sample.
    #[must_use]
    pub fn samples(&self) -> bool {
        self.stages
            .last()
            .is_some_and(|stage| stage.sampler_mef.is_some())
    }

    /// The tensors every boundary carries, in order: the hidden states, the
    /// `DSpark` draft's context sum when the manifest has a draft, and GLM's
    /// last top-k selection when it has a selection width.
    #[must_use]
    pub fn boundary_tensors(&self) -> Vec<BoundaryTensor> {
        let tensor = |name: &str| BoundaryTensor {
            name: name.into(),
            dtype: "bfloat16".into(),
            shape: vec![self.max_tokens, self.boundary_hidden_size()],
            layout: "contiguous".into(),
            sharding: "replicated".into(),
        };
        let mut tensors = vec![tensor("hidden_states")];
        if self.dspark_draft.is_some() {
            tensors.push(tensor(DSPARK_CONTEXT_BOUNDARY));
        }
        if let Some(width) = self.selection_width {
            tensors.push(BoundaryTensor {
                name: SELECTION_BOUNDARY.into(),
                dtype: "int32".into(),
                shape: vec![self.max_tokens, width],
                ..tensor(SELECTION_BOUNDARY)
            });
        }
        tensors
    }

    /// The stage graph family, for a manifest that validates.
    pub fn stage_architecture(&self) -> Result<StageArchitecture, String> {
        StageArchitecture::parse(&self.architecture)
            .ok_or_else(|| format!("unsupported pipeline architecture {}", self.architecture))
    }

    /// The cache slots stage `stage_id` gives each layer class, in class
    /// order: its layer count in that class, except on a GLM stage of a
    /// pipeline of two or more. Stages share one KV pool, which needs the
    /// same latent-to-indexer proportion on each, so a GLM stage gives its
    /// indexer class (1) one slot per selection group its layers touch (a
    /// full layer and the shared layers after it), and its latent class (0)
    /// the widest group's width per indexer slot. A stage holding narrower
    /// groups leaves the slots past its layers unused. The stage graph's
    /// export sizes its caches the same way.
    ///
    /// # Errors
    /// As [`Self::stage_cache_layers`].
    pub fn stage_class_slots(&self, stage_id: usize) -> Result<Vec<usize>, String> {
        let architecture = self.stage_architecture()?;
        let mut slots = vec![0; architecture.num_cache_classes()];
        for layer in self.stage_cache_layers(stage_id)? {
            slots[layer.cache_class] += 1;
        }
        if architecture == StageArchitecture::Glm5Next {
            // Every stage holds the widest stage's slots per class, so the
            // stages' leaves have one size; the last stage's MTP layer is one
            // more sparse slot, which every stage then holds too.
            let last = self.stages.len().saturating_sub(1);
            let draft = usize::from(self.speculation().is_some_and(|spec| spec.self_draft));
            for (class, slot) in slots.iter_mut().enumerate() {
                let mut widest = 0;
                for stage in 0..self.stages.len() {
                    let mut count = self
                        .stage_cache_layers(stage)?
                        .iter()
                        .filter(|layer| layer.cache_class == class)
                        .count();
                    if class == 1 && stage == last {
                        count += draft;
                    }
                    widest = widest.max(count);
                }
                *slot = widest;
            }
            return Ok(slots);
        }
        if architecture == StageArchitecture::GlmMoeDsa && self.stages.len() > 1 {
            // A stage that starts on a shared layer also holds the end of the
            // group its previous stage started: one more indexer slot, unused.
            let start = self.stages[stage_id].layer_start;
            if self.attention_types[start] == "shared" {
                slots[1] += 1;
            }
            slots[0] = self.widest_selection_group() * slots[1];
        }
        Ok(slots)
    }

    /// The most layers one GLM full layer's top-k selection serves: itself
    /// and the shared layers after it.
    fn widest_selection_group(&self) -> usize {
        let (mut widest, mut group) = (1, 0);
        for attention in &self.attention_types {
            group = if attention == "shared" { group + 1 } else { 1 };
            widest = widest.max(group);
        }
        widest
    }

    /// A stage's layers in order. A layer that belongs to several cache
    /// classes contributes one record per class, each with its index among
    /// the stage's layers of that class, for a manifest that validates.
    pub fn stage_cache_layers(&self, stage_id: usize) -> Result<Vec<CacheLayer>, String> {
        let architecture = self.stage_architecture()?;
        let stage = self
            .stages
            .get(stage_id)
            .ok_or("stage ID outside manifest")?;
        let mut counts = vec![0; architecture.num_cache_classes()];
        let mut layers = Vec::new();
        for global in stage.layer_start..stage.layer_end {
            let classes = architecture.cache_classes(&self.attention_types[global]);
            if classes.is_empty() {
                return Err(format!("unknown attention type at global layer {global}"));
            }
            for &class in classes {
                layers.push(CacheLayer {
                    global_layer_id: global,
                    cache_class: class,
                    local_layer_index: counts[class],
                });
                counts[class] += 1;
            }
        }
        Ok(layers)
    }

    /// Drafts the last stage verifies and proposes per row; zero without
    /// speculation.
    #[must_use]
    pub fn draft_width(&self) -> usize {
        self.speculation().map_or(0, |spec| spec.draft_tokens)
    }

    /// How the last stage speculates, if it does.
    #[must_use]
    pub fn speculation(&self) -> Option<&Speculation> {
        self.stages
            .last()
            .and_then(|stage| stage.speculation.as_ref())
    }

    fn validate_speculation(&self) -> Result<(), String> {
        let last = self.stages.len().saturating_sub(1);
        let architecture = self.stage_architecture()?;
        for stage in &self.stages {
            let Some(spec) = &stage.speculation else {
                continue;
            };
            if stage.stage_id != last
                || last == 0
                || spec.method != "mtp"
                || !matches!(spec.acceptance.as_str(), "greedy" | "stochastic")
                || !(1..=MAX_DRAFT_TOKENS).contains(&spec.draft_tokens)
            {
                return Err(format!(
                    "only the last of two or more stages speculates, with MTP, greedy or \
                     stochastic acceptance and 1–{MAX_DRAFT_TOKENS} drafts"
                ));
            }
            if stage.sampler_mef.is_some() {
                return Err(
                    "a speculating last stage samples in its fused graph and takes no sampler MEF"
                        .into(),
                );
            }
            if architecture.self_drafts() != spec.self_draft {
                return Err(
                    "GLM speculation requires self_draft; other architectures refuse it".into(),
                );
            }
        }
        Ok(())
    }

    pub fn validate(&self) -> Result<(), String> {
        let expected_version = if self.dspark_draft.is_some() {
            SCHEMA_VERSION
        } else {
            SCHEMA_VERSION_WITHOUT_DRAFT
        };
        if self.schema_version != expected_version {
            return Err("unsupported pipeline manifest version or architecture".into());
        }
        if self.dspark_draft.is_some() && self.stages.iter().any(|s| s.speculation.is_some()) {
            return Err("a pipeline either speculates or writes a DSpark draft's context".into());
        }
        self.validate_speculation()?;
        let architecture = self.stage_architecture()?;
        if self.checkpoint_revision.is_empty() || self.max_build.is_empty() {
            return Err("checkpoint revision and MAX build identity are required".into());
        }
        check_digest(&self.config_sha256)?;
        if let Some(vision) = &self.vision {
            check_vision(vision, architecture)?;
        }
        if self.checkpoint_config.sha256 != self.config_sha256 {
            return Err("checkpoint config artifact digest disagrees with config identity".into());
        }
        if self.num_layers == 0
            || self.hidden_size == 0
            || self.max_rows == 0
            || self.max_tokens < self.max_rows
            || self.max_context == 0
            || self.page_size == 0
            || self.attention_types.len() != self.num_layers
            || self.stages.is_empty()
        {
            return Err("invalid pipeline dimensions or attention pattern".into());
        }
        let packed_kv =
            self.kv_dtype == FP4_KV_DTYPE && !architecture.packed_scales_classes().is_empty();
        if !(packed_kv || matches!(self.kv_dtype.as_str(), "bfloat16" | "float8_e4m3fn"))
            || !matches!(self.weight_dtype.as_str(), "bfloat16" | "nvfp4")
        {
            return Err(
                "PP supports BF16 or FP8 KV (and packed NVFP4 KV on MiniMax-M3.1 and GLM-5.3) \
                 and BF16 or NVFP4 weights"
                    .into(),
            );
        }
        if let Some(draft) = &self.dspark_draft {
            self.validate_dspark_draft(architecture, draft)?;
        }
        self.validate_cut_widths(architecture)?;
        let boundary = self.boundary_tensors();
        let mut start = 0;
        let mut artifacts = BTreeSet::new();
        for (id, stage) in self.stages.iter().enumerate() {
            let tail = id + 1 == self.stages.len();
            if stage.stage_id != id
                || stage.layer_start != start
                || stage.layer_end <= start
                || stage.layer_end > self.num_layers
                || stage.tp_width != 1
                || stage.embedding != (id == 0)
                || stage.head != tail
                || stage.sampler != tail
                || (stage.sampler_mef.is_some() && !tail)
            {
                return Err(format!(
                    "stage {id}: invalid coverage, roles, or local TP width"
                ));
            }
            let expected_inputs = if id == 0 { vec![] } else { boundary.clone() };
            let expected_outputs = if tail { vec![] } else { boundary.clone() };
            if stage.boundary_inputs != expected_inputs
                || stage.boundary_outputs != expected_outputs
            {
                return Err(format!("stage {id}: incompatible boundary tensors"));
            }
            for global in start..stage.layer_end {
                if architecture
                    .cache_classes(&self.attention_types[global])
                    .is_empty()
                {
                    return Err(format!("unknown attention type at global layer {global}"));
                }
            }
            for artifact in stage.artifacts() {
                check_digest(&artifact.sha256)?;
                if artifact.path.is_empty() || !artifacts.insert(&artifact.path) {
                    return Err(format!("stage {id}: missing or shared artifact path"));
                }
            }
            start = stage.layer_end;
        }
        if start != self.num_layers {
            return Err("pipeline does not cover every decoder layer".into());
        }
        Ok(())
    }

    /// The optional widths a cut carries beyond the hidden states: GLM's
    /// top-k selection and Flash's residual streams.
    fn validate_cut_widths(&self, architecture: StageArchitecture) -> Result<(), String> {
        // A shared layer may start a stage: it reuses the selection of the
        // full layer before it, which every cut of a GLM pipeline carries.
        let selects = architecture == StageArchitecture::GlmMoeDsa && self.stages.len() > 1;
        if self.selection_width.is_some_and(|width| width == 0)
            || self.selection_width.is_some() != selects
        {
            return Err(
                "exactly a GLM pipeline of several stages carries a nonzero top-k selection width"
                    .into(),
            );
        }
        // Only Flash's cut is wider than the hidden size: its residual streams.
        let streams = architecture == StageArchitecture::Glm5Next;
        if self.boundary_hidden_size.is_some() != streams
            || self
                .boundary_hidden_size
                .is_some_and(|width| width == 0 || !width.is_multiple_of(self.hidden_size))
        {
            return Err(
                "exactly a GLM-5.3-Flash pipeline carries residual streams wider than its \
                 hidden size, a whole number of hidden-size rows"
                    .into(),
            );
        }
        Ok(())
    }

    fn validate_dspark_draft(
        &self,
        architecture: StageArchitecture,
        draft: &DsparkDraft,
    ) -> Result<(), String> {
        check_digest(&draft.config_sha256)?;
        for digest in draft.checkpoint_weights_sha256.values() {
            check_digest(digest)?;
        }
        let taps = &draft.target_layer_ids;
        let first_stage_end = self.stages.first().map_or(0, |stage| stage.layer_end);
        if architecture != StageArchitecture::MiniMaxM3
            || draft.checkpoint_weights_sha256.is_empty()
            || draft.kv_dtype != "bfloat16"
            || draft.num_layers == 0
            || draft.num_kv_heads == 0
            || draft.head_dim == 0
            || draft.window == 0
            || taps.is_empty()
            || !taps.windows(2).all(|pair| pair[0] < pair[1])
            || taps.last().is_some_and(|&last| last >= self.num_layers)
            // The first stage starts the context sum from one of its taps.
            || taps[0] >= first_stage_end
        {
            return Err("invalid DSpark draft for this pipeline".into());
        }
        Ok(())
    }

    /// Cross-checks with the unsliced checkpoint rather than a worker's local config.
    pub fn validate_checkpoint(
        &self,
        config: &[u8],
        attention_types: &[String],
    ) -> Result<(), String> {
        self.validate_config(config)?;
        if attention_types != self.attention_types {
            return Err("unsliced checkpoint configuration disagrees with manifest".into());
        }
        Ok(())
    }

    /// Checks that `config` is the unsliced checkpoint configuration the
    /// manifest was exported from.
    pub fn validate_config(&self, config: &[u8]) -> Result<(), String> {
        self.validate()?;
        if digest_hex(config) != self.config_sha256 {
            return Err("unsliced checkpoint configuration disagrees with manifest".into());
        }
        Ok(())
    }
}

impl Artifact {
    pub fn verify(&self, root: &Path) -> Result<(), String> {
        check_digest(&self.sha256)?;
        let root = fs::canonicalize(if root.as_os_str().is_empty() {
            Path::new(".")
        } else {
            root
        })
        .map_err(|e| format!("{}: {e}", root.display()))?;
        let path =
            fs::canonicalize(root.join(&self.path)).map_err(|e| format!("{}: {e}", self.path))?;
        if !path.starts_with(&root) {
            return Err(format!(
                "artifact escapes manifest directory: {}",
                self.path
            ));
        }
        let mut file = fs::File::open(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        let mut digest = Sha256::new();
        let mut buffer = vec![0u8; 64 * 1024];
        loop {
            let count = file.read(&mut buffer).map_err(|e| e.to_string())?;
            if count == 0 {
                break;
            }
            digest.update(&buffer[..count]);
        }
        if hex_digest(&digest.finalize()) != self.sha256 {
            return Err(format!("artifact digest mismatch: {}", path.display()));
        }
        Ok(())
    }
}

/// Refuses a vision artifact a pipeline of `architecture` cannot name.
fn check_vision(vision: &Artifact, architecture: StageArchitecture) -> Result<(), String> {
    check_digest(&vision.sha256)?;
    if architecture != StageArchitecture::Glm5Next {
        return Err("only a GLM-5.3-Flash pipeline names a vision artifact".into());
    }
    if vision.path.is_empty() {
        return Err("the manifest's vision artifact has no path".into());
    }
    Ok(())
}

fn check_digest(digest: &str) -> Result<(), String> {
    if digest.len() != 64 || !digest.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err("expected a SHA256 hex digest".into());
    }
    Ok(())
}

#[must_use]
pub fn digest_hex(bytes: &[u8]) -> String {
    hex_digest(&Sha256::digest(bytes))
}

fn hex_digest(digest: &[u8]) -> String {
    use std::fmt::Write as _;
    let mut hex = String::with_capacity(64);
    for byte in digest {
        write!(hex, "{byte:02x}").expect("writing into a string cannot fail");
    }
    hex
}
