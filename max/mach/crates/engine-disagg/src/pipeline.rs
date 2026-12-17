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
//! Versioned assembly of independently leased pipeline-stage KV pages.
//!
//! Over the unified pool this is a PP-only path (design 3.15, Appendix C):
//! each stage exports its leaves' pages, and [`PipelineImportConnector`]
//! scatters every stage's layers into the decoder's pages in the complete
//! model's class geometry (a KV group's leaf page holds a class page's bytes).

use std::{
    collections::HashMap,
    sync::{Arc, Mutex},
    time::Duration,
};

use engine_core::{
    KVCacheConfig, KvQuant, RequestId,
    disagg::{DisaggCapabilities, DisaggRole, ImportOutcome, KvTransferError},
};
use engine_kv::{
    ExportSnapshot, ImportTargets, KVLayout, KvTransferConnector, LayerSlice, TransferPoll,
};
use engine_pp::manifest::{CacheLayer, PipelineManifest, StageArchitecture};
use prost::Message;
use sha2::{Digest, Sha256};

use crate::{
    Clock, ConnectorSetup, DisaggConnector, KvHandle, KvTransport, MAX_HANDLE_BYTES, SystemClock,
    connector::{ScatterGroup, TokenDigest},
    handle::token_digest,
    layout::compat_digest,
};

/// The pipeline hand-off envelope's schema version. 3: the stage fragments
/// are per KV leaf of the unified pool (a leaf list replaces the class list,
/// and the hand-off digest is v3), so a coordinator and a decoder of another
/// version refuse each other.
pub const PIPELINE_SCHEMA_VERSION: u32 = 3;

/// Artifact identity and exact global-to-leaf-local layer assignment.
#[derive(Clone)]
pub struct PipelineContract {
    pub digest: Vec<u8>,
    /// The model both legs name in their physical layout digest. The
    /// artifact digest already binds the checkpoint, so a registry ID would
    /// only keep a decoder entry (such as an EP/DP layout) from pairing with
    /// the stages of its own checkpoint.
    pub model: String,
    /// The manifest layer class each exported KV leaf covers, in leaf order
    /// (a leaf is a KV group: Gemma 4's window and full leaves, M3.1's MSA and
    /// index-K leaves). `NextN` adds the target's classes after its leaves.
    /// A manifest's `DSpark` draft adds one last leaf, of class
    /// [`StageArchitecture::num_cache_classes`](engine_pp::manifest::StageArchitecture::num_cache_classes),
    /// whose layers only the last stage holds. A pipeline artifact's leaf is
    /// its own class ([`Self::from_stage_leaves`]).
    pub leaves: Vec<usize>,
    /// `[stage][leaf][source layer]` maps into the complete decoder's group.
    /// A stage holds a prefix of the leaves; `NextN`'s source layer maps to
    /// decoder layer zero on the last stage and is empty on earlier stages.
    pub layers: Vec<Vec<Vec<usize>>>,
    /// `[stage][leaf]` layer slots of the stage's page, at least its layers:
    /// a GLM stage's latent page has spare slots past them
    /// ([`PipelineManifest::stage_class_slots`]), which no decoder reads.
    pub slots: Vec<Vec<usize>>,
    /// The `DSpark` draft's leaf, if the manifest has one. It is outside the
    /// exporter's prefix cache, so it is the one leaf whose fragment may start
    /// past its window's start.
    pub draft_leaf: Option<usize>,
    /// Per leaf, whether it is a per-request row (a recurrent model's state:
    /// Flash's KDA conv window, recurrent state and tail ring) rather than
    /// pages over positions. A row's fragment is the request's one live row,
    /// and its layers scatter into the decoder's row the same way a page's do.
    pub row_leaves: Vec<bool>,
}

impl PipelineContract {
    /// The contract of a pipeline artifact's stages, whose split every
    /// hand-off carries. `model` is the model the artifact records.
    /// `stages[s]` is stage `s`'s layers of each leaf it holds, a prefix of
    /// the pipeline's leaves in the agreed order. Stages hold consecutive
    /// layers, so a stage's layers of a leaf follow the earlier stages' in the
    /// complete decoder's group. `slots[s]`, when given, is the layer slots
    /// stage `s`'s page reserves for each of those leaves: a stage padded to
    /// the widest stage's holds its layers in its first slots and leaves the
    /// rest spare. Without it every slot holds a layer. The pipeline's last
    /// `rows` leaves are per-request rows (a recurrent model's state), whose
    /// fragment is a request's one live row. The digest names the model and
    /// the split ([`artifact_split_digest`]).
    ///
    /// # Errors
    /// No stages, a stage that holds no leaf, slots that do not match the
    /// stage's leaves or hold fewer than its layers, or more rows than leaves.
    pub fn from_stage_leaves(
        model: String,
        stages: &[Vec<usize>],
        slots: Option<&[Vec<usize>]>,
        rows: usize,
    ) -> Result<Self, String> {
        let num_leaves = stages
            .iter()
            .map(Vec::len)
            .max()
            .ok_or("a pipeline has stages")?;
        if stages.iter().any(Vec::is_empty) {
            return Err("every pipeline stage holds a leaf".into());
        }
        let stage_slots = slots.unwrap_or(stages);
        if stage_slots.len() != stages.len()
            || (stages.iter().zip(stage_slots)).any(|(held, slots)| {
                held.len() != slots.len() || held.iter().zip(slots).any(|(l, s)| l > s)
            })
        {
            return Err("a stage's slots must cover each leaf's layers it holds".into());
        }
        if rows > num_leaves {
            return Err("a pipeline has more row leaves than leaves".into());
        }
        let digest = artifact_split_digest(&model, stages, stage_slots, rows);
        let mut offsets = vec![0; num_leaves];
        let mut layers = Vec::with_capacity(stages.len());
        let mut slots = Vec::with_capacity(stages.len());
        for (held, held_slots) in stages.iter().zip(stage_slots) {
            let mut stage_layers = vec![Vec::new(); num_leaves];
            let mut stage_slots = vec![0; num_leaves];
            for (leaf, (&count, &leaf_slots)) in held.iter().zip(held_slots).enumerate() {
                stage_layers[leaf] = (offsets[leaf]..offsets[leaf] + count).collect();
                stage_slots[leaf] = leaf_slots;
                offsets[leaf] += count;
            }
            layers.push(stage_layers);
            slots.push(stage_slots);
        }
        Ok(Self {
            digest,
            model,
            leaves: (0..num_leaves).collect(),
            layers,
            slots,
            draft_leaf: None,
            row_leaves: (0..num_leaves)
                .map(|leaf| leaf + rows >= num_leaves)
                .collect(),
        })
    }

    /// Binds physical KV compatibility to the checkpoint and pipeline artifact contract.
    #[must_use]
    pub fn handoff_digest(&self, physical: &[u8]) -> Vec<u8> {
        let mut hash = Sha256::new();
        hash.update(b"mach-pp-handoff-v3");
        hash.update(physical);
        hash.update(&self.digest);
        hash.finalize().to_vec()
    }

    /// Each stage's layer slots of each leaf it holds, which a hand-off
    /// carries beside [`Self::split`] when a stage's slots outnumber its
    /// layers.
    #[must_use]
    pub fn split_slots(&self) -> Vec<Vec<usize>> {
        (0..self.slots.len())
            .map(|stage| self.slots[stage][..self.stage_leaves(stage)].to_vec())
            .collect()
    }

    /// The number of the pipeline's last leaves that are per-request rows.
    #[must_use]
    pub fn trailing_rows(&self) -> usize {
        self.row_leaves.iter().rev().take_while(|&&row| row).count()
    }

    /// Each stage's layer count of each leaf it holds: the split every
    /// hand-off carries, from which [`Self::from_stage_leaves`] rebuilds a
    /// pipeline artifact's contract.
    #[must_use]
    pub fn split(&self) -> Vec<Vec<usize>> {
        (0..self.layers.len())
            .map(|stage| {
                self.layers[stage][..self.stage_leaves(stage)]
                    .iter()
                    .map(Vec::len)
                    .collect()
            })
            .collect()
    }

    pub fn from_manifest(manifest: &PipelineManifest) -> Result<Self, String> {
        manifest.validate()?;
        let architecture = manifest.stage_architecture()?;
        let mut leaves = manifest.leaf_classes()?;
        let paged = leaves.len();
        leaves.extend(manifest.row_leaf_classes()?);
        let mut row_leaves: Vec<bool> = (0..leaves.len()).map(|leaf| leaf >= paged).collect();
        let stage_layers = (0..manifest.stages.len())
            .map(|stage_id| manifest.stage_cache_layers(stage_id))
            .collect::<Result<Vec<_>, _>>()?;
        let mut layers = decoder_layers(manifest, &stage_layers, &leaves)?;
        let mut slots = leaf_slots(manifest, &leaves)?;
        let mut draft_leaf = None;
        let mut hash = Sha256::new();
        draft_in_target_layers(manifest, architecture, &leaves, &mut layers, &mut hash);
        for identity in [
            &manifest.checkpoint_revision,
            &manifest.config_sha256,
            &manifest.max_build,
        ] {
            hash.update((identity.len() as u64).to_le_bytes());
            hash.update(identity.as_bytes());
        }
        if let (Some(draft), Some(draft_stage)) =
            (&manifest.dspark_draft, manifest.dspark_draft_stage())
        {
            draft_leaf = Some(leaves.len());
            leaves.push(architecture.num_cache_classes());
            row_leaves.push(false);
            for (stage, (stage_layers, stage_slots)) in
                layers.iter_mut().zip(&mut slots).enumerate()
            {
                let held = if stage == draft_stage {
                    draft.num_layers
                } else {
                    0
                };
                stage_layers.push((0..held).collect());
                stage_slots.push(held);
            }
            hash.update(b"dspark-draft");
            hash.update((draft_stage as u64).to_le_bytes());
            hash.update(draft.config_sha256.as_bytes());
            for (name, digest) in &draft.checkpoint_weights_sha256 {
                hash.update((name.len() as u64).to_le_bytes());
                hash.update(name.as_bytes());
                hash.update(digest.as_bytes());
            }
            for value in draft.target_layer_ids.iter().chain([
                &draft.num_layers,
                &draft.num_kv_heads,
                &draft.head_dim,
                &draft.window,
            ]) {
                hash.update((*value as u64).to_le_bytes());
            }
        }
        let last_stage = manifest.stages.len() - 1;
        for class in manifest.nextn_draft_leaf_classes()? {
            leaves.push(class);
            row_leaves.push(false);
            for (stage, (stage_layers, stage_slots)) in
                layers.iter_mut().zip(&mut slots).enumerate()
            {
                if stage == last_stage {
                    stage_layers.push(vec![0]);
                    stage_slots.push(1);
                } else {
                    stage_layers.push(Vec::new());
                    stage_slots.push(0);
                }
            }
            hash.update(b"nextn-draft");
            hash.update((class as u64).to_le_bytes());
        }
        for (name, digest) in &manifest.checkpoint_weights_sha256 {
            hash.update((name.len() as u64).to_le_bytes());
            hash.update(name.as_bytes());
            hash.update(digest.as_bytes());
        }
        for ((stage, layers), stage_slots) in manifest.stages.iter().zip(&stage_layers).zip(&slots)
        {
            hash.update((stage.stage_id as u64).to_le_bytes());
            for layer in layers {
                hash.update((layer.global_layer_id as u64).to_le_bytes());
                hash.update((layer.cache_class as u64).to_le_bytes());
                hash.update((layer.local_layer_index as u64).to_le_bytes());
            }
            for &leaf_slots in stage_slots {
                hash.update((leaf_slots as u64).to_le_bytes());
            }
        }
        Ok(Self {
            digest: hash.finalize().to_vec(),
            model: format!("pipeline/{}", manifest.architecture),
            leaves,
            layers,
            slots,
            draft_leaf,
            row_leaves,
        })
    }

    /// Whether leaf `leaf` is a per-request row rather than pages over
    /// positions.
    #[must_use]
    pub fn is_row_leaf(&self, leaf: usize) -> bool {
        self.row_leaves.get(leaf).copied().unwrap_or(false)
    }

    /// The leaves stage `stage` holds: a prefix of [`Self::leaves`]. A leaf
    /// counts when the stage reserves slots for it, with or without layers
    /// of it: a GLM stage of only `shared` layers keeps one spare indexer
    /// slot.
    #[must_use]
    pub fn stage_leaves(&self, stage: usize) -> usize {
        self.slots[stage]
            .iter()
            .take_while(|&&slots| slots > 0)
            .count()
    }

    /// Leaf `leaf`'s page on stage `stage` as a slice of the complete
    /// decoder's page of it, both `arity` planes of `layer_bytes` layers. The
    /// stage's planes hold its slots of the leaf, spare ones included.
    #[must_use]
    pub fn stage_slice(
        &self,
        stage: usize,
        leaf: usize,
        arity: usize,
        layer_bytes: usize,
    ) -> LayerSlice {
        LayerSlice {
            arity,
            layer_bytes,
            complete_layers: self.layers.iter().map(|layers| layers[leaf].len()).sum(),
            slots: self.slots[stage][leaf],
            layers: self.layers[stage][leaf].clone(),
        }
    }

    /// `layout` restricted to the exported leaves and named by
    /// [`Self::model`]: what both legs' physical digest covers. A decoder's
    /// trailing groups no stage exports, such as a drafter's without a
    /// manifest draft, are its own.
    #[must_use]
    pub fn physical_digest(&self, layout: &KVLayout, windows: &[Option<usize>]) -> [u8; 32] {
        let mut layout = layout.clone();
        layout.groups.truncate(self.leaves.len());
        compat_digest(
            &self.model,
            &layout,
            &windows[..self.leaves.len().min(windows.len())],
        )
    }
}

/// The digest that names a pipeline artifact's contract: [`split_digest`]
/// when every slot holds a layer and no leaf is a row, so such a pipeline's
/// digest is unchanged, else one that also binds each stage's `slots` and
/// the number of trailing `rows`.
fn artifact_split_digest(
    model: &str,
    layers: &[Vec<usize>],
    slots: &[Vec<usize>],
    rows: usize,
) -> Vec<u8> {
    let counts = |split: &[Vec<usize>]| -> Vec<Vec<u64>> {
        (split.iter())
            .map(|held| held.iter().map(|&n| n as u64).collect())
            .collect()
    };
    if layers == slots && rows == 0 {
        return split_digest(model, counts(layers).into_iter().map(Vec::into_iter));
    }
    let mut hash = Sha256::new();
    hash.update(b"mach-pp-artifact-split-v2");
    hash.update(split_digest(
        model,
        counts(layers).into_iter().map(Vec::into_iter),
    ));
    for held in counts(slots) {
        hash.update((held.len() as u64).to_le_bytes());
        for count in held {
            hash.update(count.to_le_bytes());
        }
    }
    hash.update((rows as u64).to_le_bytes());
    hash.finalize().to_vec()
}

/// The digest that names a pipeline artifact's contract: its `model` and its
/// `split`, each stage's layer count of each leaf it holds.
fn split_digest<S>(model: &str, split: impl Iterator<Item = S>) -> Vec<u8>
where
    S: ExactSizeIterator<Item = u64>,
{
    let mut hash = Sha256::new();
    hash.update(b"mach-pp-artifact-split-v1");
    hash.update((model.len() as u64).to_le_bytes());
    hash.update(model.as_bytes());
    for held in split {
        hash.update((held.len() as u64).to_le_bytes());
        for count in held {
            hash.update(count.to_le_bytes());
        }
    }
    hash.finalize().to_vec()
}

/// The hand-off digest of a pipeline whose split every hand-off carries: the
/// model and the complete TP1 layout alone (`physical`, as
/// [`PipelineContract::physical_digest`] computes it), which a decoder
/// computes from its own artifact without the split.
#[must_use]
pub fn carried_handoff_digest(physical: &[u8]) -> Vec<u8> {
    let mut hash = Sha256::new();
    hash.update(b"mach-pp-handoff-carried-v1");
    hash.update(physical);
    hash.finalize().to_vec()
}

/// `[stage][leaf][source layer]`: where each stage's layers of each leaf's
/// class land in the complete decoder's group of that leaf.
/// A draft layer in the target's own leaves (Flash's MTP layer) is the last
/// stage's one more layer of its class, landing past the model's layers of
/// that class in the decoder's groups.
fn draft_in_target_layers(
    manifest: &PipelineManifest,
    architecture: StageArchitecture,
    leaves: &[usize],
    layers: &mut [Vec<Vec<usize>>],
    hash: &mut Sha256,
) {
    let Some(class) = manifest.draft_layer_class() else {
        return;
    };
    let last_stage = manifest.stages.len() - 1;
    let model_layers = manifest
        .attention_types
        .iter()
        .filter(|attention| architecture.cache_classes(attention).contains(&class))
        .count();
    for (leaf, &leaf_class) in leaves.iter().enumerate() {
        if leaf_class == class {
            layers[last_stage][leaf].push(model_layers);
        }
    }
    hash.update(b"draft-in-target-leaves");
    hash.update((class as u64).to_le_bytes());
}

fn decoder_layers(
    manifest: &PipelineManifest,
    stage_layers: &[Vec<CacheLayer>],
    leaves: &[usize],
) -> Result<Vec<Vec<Vec<usize>>>, String> {
    let architecture = manifest.stage_architecture()?;
    let n_classes = architecture.num_cache_classes();
    // Index of each layer inside each class across the whole model. A
    // layer that is not in a class keeps a zero that no leaf reads.
    let mut global = vec![vec![0; manifest.num_layers]; n_classes];
    let mut counts = vec![0; n_classes];
    for (i, attention) in manifest.attention_types.iter().enumerate() {
        let classes = architecture.cache_classes(attention);
        if classes.is_empty() {
            return Err("unknown attention type".into());
        }
        for &class in classes {
            global[class][i] = counts[class];
            counts[class] += 1;
        }
    }
    Ok(stage_layers
        .iter()
        .map(|stage| {
            leaves
                .iter()
                .map(|&class| {
                    stage
                        .iter()
                        .filter(|layer| layer.cache_class == class)
                        .map(|layer| global[class][layer.global_layer_id])
                        .collect()
                })
                .collect()
        })
        .collect())
}

/// `[stage][leaf]` layer slots of each stage's page of each leaf, from its
/// class's slots ([`PipelineManifest::stage_class_slots`]).
fn leaf_slots(manifest: &PipelineManifest, leaves: &[usize]) -> Result<Vec<Vec<usize>>, String> {
    (0..manifest.stages.len())
        .map(|stage_id| {
            let class_slots = manifest.stage_class_slots(stage_id)?;
            Ok(leaves.iter().map(|&class| class_slots[class]).collect())
        })
        .collect()
}

/// The decoder KV group each pipeline leaf lands in, by kind: `leaves[i]`
/// and `groups[g]` say whether the leaf or group is a packed cache's scales.
/// A pipeline lists its packed scales leaves after every values leaf, while
/// an artifact decoder's groups put each cache's scales right after its
/// values. Both keep each kind's relative order, so leaf `i` takes the next
/// group of its kind. Groups past the leaves are the decoder's own.
///
/// # Errors
/// Groups whose kinds do not match the leaves'.
pub fn leaf_groups(leaves: &[bool], groups: &[bool]) -> Result<Vec<usize>, String> {
    let groups = groups
        .get(..leaves.len())
        .ok_or("decoder KV groups differ from the pipeline's")?;
    let mut next = [0, 0];
    leaves
        .iter()
        .map(|&scales| {
            let kind = usize::from(scales);
            let group = (next[kind]..groups.len())
                .find(|&g| groups[g] == scales)
                .ok_or("decoder KV groups differ from the pipeline's")?;
            next[kind] = group + 1;
            Ok(group)
        })
        .collect()
}

/// [`leaf_groups`] for an artifact decoder's KV `groups`. The artifact
/// derives each cache's scales group right after its values, so a packed
/// cache's scales group is the one after a packed values group; another
/// cache's scales, such as GLM's FP8 indexer scales, are a leaf of their own.
/// A recurrent decoder's state rows (GLM-5.3-Flash's) are no KV group: its
/// import layout holds them after its KV groups, one per row leaf, and none
/// is a packed cache's scales.
///
/// # Errors
/// As [`leaf_groups`], or a manifest the contract refuses.
pub fn artifact_leaf_groups(
    manifest: &PipelineManifest,
    groups: &[KVCacheConfig],
) -> Result<Vec<usize>, String> {
    let rows = manifest.row_leaf_classes()?.len();
    let packed_scales: Vec<bool> = groups
        .iter()
        .enumerate()
        .map(|(g, kv)| {
            kv.quant == KvQuant::Scales
                && g.checked_sub(1)
                    .is_some_and(|values| groups[values].is_packed_fp4())
        })
        .chain(std::iter::repeat_n(false, rows))
        .collect();
    leaf_groups(&manifest.packed_scales_leaves()?, &packed_scales)
}

#[derive(Clone, PartialEq, Message)]
pub struct PipelineKvHandle {
    #[prost(uint32, tag = "1")]
    pub schema_version: u32,
    #[prost(bytes = "vec", tag = "2")]
    pub contract_digest: Vec<u8>,
    #[prost(bytes = "vec", tag = "3")]
    pub compat_digest: Vec<u8>,
    #[prost(uint32, tag = "4")]
    pub num_tokens: u32,
    #[prost(uint64, tag = "5")]
    pub token_digest: u64,
    /// Ordered stage handles, each including its own incarnation and lease.
    #[prost(bytes = "vec", repeated, tag = "6")]
    pub stages: Vec<Vec<u8>>,
    #[prost(bytes = "vec", tag = "7")]
    pub reservation: Vec<u8>,
    /// The pipeline's split ([`PipelineContract::split`]), from which a
    /// decoder that imports from a pipeline artifact's stages builds the
    /// contract. A manifest's decoder holds its contract and ignores it.
    #[prost(message, repeated, tag = "8")]
    pub split: Vec<StageSplit>,
}

/// One stage's layer count of each leaf it holds, in a hand-off that carries
/// its pipeline's split.
#[derive(Clone, PartialEq, Message)]
pub struct StageSplit {
    #[prost(uint32, repeated, tag = "1")]
    pub leaf_layers: Vec<u32>,
    /// The layer slots the stage's page reserves for each of those leaves,
    /// when a stage padded to the widest stage's holds more slots than
    /// layers; empty when every slot holds a layer.
    #[prost(uint32, repeated, tag = "2")]
    pub leaf_slots: Vec<u32>,
}

impl PipelineKvHandle {
    #[must_use]
    pub fn encode_to_bytes(&self) -> Vec<u8> {
        let mut bytes = self.encode_to_vec();
        let checksum = xxhash_rust::xxh3::xxh3_64(&bytes);
        bytes.extend_from_slice(&checksum.to_le_bytes());
        bytes
    }

    pub fn decode_checked(bytes: &[u8]) -> Result<Self, KvTransferError> {
        let invalid = || KvTransferError::InvalidHandle("invalid pipeline KV envelope".into());
        if bytes.len() > MAX_HANDLE_BYTES {
            return Err(invalid());
        }
        let (message, checksum) = bytes.split_last_chunk::<8>().ok_or_else(invalid)?;
        if xxhash_rust::xxh3::xxh3_64(message) != u64::from_le_bytes(*checksum) {
            return Err(invalid());
        }
        let handle = Self::decode(message).map_err(|_| invalid())?;
        if handle.schema_version != PIPELINE_SCHEMA_VERSION {
            return Err(invalid());
        }
        Ok(handle)
    }

    pub fn join(
        contract: &PipelineContract,
        digest: Vec<u8>,
        stages: Vec<Vec<u8>>,
        tokens: &[i64],
    ) -> Result<Self, KvTransferError> {
        if stages.len() != contract.layers.len() {
            return Err(KvTransferError::LayoutMismatch);
        }
        let handle = Self {
            schema_version: PIPELINE_SCHEMA_VERSION,
            contract_digest: contract.digest.clone(),
            compat_digest: digest,
            num_tokens: u32::try_from(tokens.len()).map_err(|_| KvTransferError::NotResident)?,
            token_digest: token_digest(tokens),
            stages,
            reservation: Vec::new(),
            split: (contract.split().into_iter().zip(contract.split_slots()))
                .map(|(held, slots)| {
                    let narrow = |counts: Vec<usize>| -> Result<Vec<u32>, _> {
                        counts.into_iter().map(u32::try_from).collect()
                    };
                    let padded = held != slots;
                    Ok(StageSplit {
                        leaf_layers: narrow(held)?,
                        leaf_slots: if padded { narrow(slots)? } else { Vec::new() },
                    })
                })
                .collect::<Result<_, std::num::TryFromIntError>>()
                .map_err(|_| KvTransferError::LayoutMismatch)?,
        };
        let mut media_digest = None;
        for (index, bytes) in handle.stages.iter().enumerate() {
            let stage = KvHandle::decode_checked(bytes)?;
            if stage.pipeline_contract != contract.digest || stage.pipeline_stage as usize != index
            {
                return Err(KvTransferError::LayoutMismatch);
            }
            // Every stage's KV depends on the images stage 0 merged, so every
            // fragment binds the same ones.
            if stage.num_tokens != handle.num_tokens
                || stage.token_digest != handle.token_digest
                || *media_digest.get_or_insert_with(|| stage.media_digest.clone())
                    != stage.media_digest
            {
                return Err(KvTransferError::TokenMismatch);
            }
        }
        if handle.encode_to_bytes().len() > MAX_HANDLE_BYTES {
            return Err(KvTransferError::NoCapacity);
        }
        Ok(handle)
    }
}

struct Import {
    stages: Vec<DisaggConnector>,
    /// Per exported leaf, the first slot the hand-off writes: 0, a window's
    /// start, or the first page a draft leaf's exporter computed.
    first_slots: Vec<usize>,
    /// Each stage fragment's exporter instance.
    sources: Vec<Vec<u8>>,
    /// Targets of an import held back until its first-contact exporters warm
    /// up (see [`FirstContact`]); `None` once started.
    deferred: Option<ImportTargets>,
    landed: Vec<bool>,
    held: Vec<bool>,
    reported: bool,
    failed: Option<KvTransferError>,
    released: bool,
    leaked: bool,
}

/// How a pipeline decoder's devices hold the pages every stage hands off.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DecoderRanks {
    /// One device whose page is a stage's page, or a DP decoder of such
    /// one-device replicas.
    Tp1,
    /// Replicas of `size` decode context parallel ranks, each owning whole
    /// device pages of `interleave` tokens: a stage's page. Logical page `k` of rank `r`
    /// is the stage's page `k * size + r` ([`DisaggConnector::with_page_stride`]).
    Dcp { size: usize, interleave: usize },
}

/// A complete decoder accepts either an ordinary handle or a pipeline's
/// hand-off, under the contract of its manifest or the one each hand-off
/// carries. Each fragment reuses the ordinary lease, deadline and quarantine
/// machinery.
pub struct PipelineImportConnector {
    ordinary: DisaggConnector,
    /// The decoder's groups in leaf order, then the decoder's own.
    setup: ConnectorSetup,
    contracts: Contracts,
    /// The decoder group of each leaf ([`leaf_groups`]): the order the
    /// engine's targets, origins and slots name groups in.
    leaf_groups: Vec<usize>,
    transport: Arc<dyn KvTransport>,
    clock: Arc<dyn Clock>,
    /// The DCP degree a stage's pages stride across, if any.
    dcp: Option<usize>,
    imports: Mutex<HashMap<RequestId, Import>>,
    /// Hand-offs already imported, with their lease deadline and importer. An
    /// entry outlives its deadline while its importer is in `imports` or
    /// `draining`, since a read from it may still write.
    consumed: Mutex<HashMap<Vec<u8>, (u64, RequestId)>>,
    first_contact: Mutex<FirstContact>,
    /// Stage connectors of settled imports that still hold a leaked read, with
    /// the import's id, polled until it settles so its exporter is told to drop
    /// and the transfer and peer are freed.
    draining: Mutex<Vec<(RequestId, DisaggConnector)>>,
}

/// The contract a decoder imports hand-offs under.
enum Contracts {
    /// The decoder's own, fixed at startup, as a manifest's.
    Fixed(Arc<PipelineContract>),
    /// The one each hand-off carries, as a pipeline artifact's stages carry
    /// their split, for the model the decoder serves. Holds the contracts of
    /// the hand-offs whose fragments validated, by digest, each checked
    /// against the decoder's groups once, and how many of the decoder's last
    /// groups are per-request rows the stages hand off.
    Carried(Mutex<HashMap<Vec<u8>, Arc<PipelineContract>>>, usize),
}

/// The first read from an exporter this decoder never read from pays a
/// one-time setup (peer and registration bring-up) that, done by many imports
/// at once, outlasts the read deadline: a cold PP2 decoder timed out its whole
/// first batch of eight. So while an exporter is cold, one import reads from
/// it and the rest wait, unposted (their read deadline has not started),
/// until it settles.
#[derive(Default)]
struct FirstContact {
    /// Exporters an import from which landed.
    warm: std::collections::HashSet<Vec<u8>>,
    /// The started import reading from a cold exporter, if any.
    probe: Option<RequestId>,
}

impl PipelineImportConnector {
    /// The validated stage fragments of `handle`, and the first slot each
    /// exported leaf's fragment carries (every stage holding a leaf agrees).
    fn decode_fragments(
        &self,
        contract: &PipelineContract,
        handle: &PipelineKvHandle,
        n: usize,
    ) -> Result<(Vec<KvHandle>, Vec<usize>), KvTransferError> {
        let mut decoded = Vec::new();
        let mut first_slots: Vec<Option<usize>> = vec![None; contract.leaves.len()];
        // Validate every fragment before any peer attachment or read.
        for (i, bytes) in handle.stages.iter().enumerate() {
            let h = KvHandle::decode_checked(bytes)?;
            let (setup, _) = self.stage_setup(contract, i);
            if h.pipeline_contract != contract.digest
                || h.reservation != handle.reservation
                || h.pipeline_stage as usize != i
                || h.num_tokens != handle.num_tokens
                || h.token_digest != handle.token_digest
                || h.compat_digest != contract.physical_digest(&setup.kv_layout, &setup.windows)
                || h.backend != self.transport.backend()
                || h.devices.len() != 1
                || h.source_instance.len() != 16
                || h.groups.len() != setup.kv_layout.groups.len()
            {
                return Err(KvTransferError::LayoutMismatch);
            }
            if decoded
                .iter()
                .any(|previous: &KvHandle| previous.source_instance == h.source_instance)
            {
                return Err(KvTransferError::InvalidHandle(
                    "duplicated pipeline source".into(),
                ));
            }
            for (g, group) in h.groups.iter().enumerate() {
                let geometry = &setup.kv_layout.groups[g];
                // A row leaf has one page, the request's row, at slot 0.
                let (begin, end) = if contract.is_row_leaf(g) {
                    (0, 1)
                } else {
                    (
                        setup.windows[g].map_or(0, |w| {
                            n.saturating_sub(w.saturating_sub(1)) / geometry.page_size
                        }),
                        n.div_ceil(geometry.page_size),
                    )
                };
                // The draft leaf, outside the exporter's prefix cache, starts at
                // the first page the request computed, which may be past the
                // window's start. Any other leaf starting late would leave
                // target KV zeroed.
                let first = group.first_slot as usize;
                let latest = if contract.draft_leaf == Some(g) {
                    end
                } else {
                    begin
                };
                if *first_slots[g].get_or_insert(first) != first {
                    return Err(KvTransferError::LayoutMismatch);
                }
                if !group.checked_origins() {
                    return Err(KvTransferError::InvalidHandle(
                        "invalid KV origin routing metadata".into(),
                    ));
                }
                if !group.checked_geometry()
                    || group.group_index as usize != g
                    || group.page_bytes != geometry.bytes_per_page_per_device as u64
                    || group.base_addrs.len() != 1
                    || group.base_addrs[0] == 0
                    || first < begin
                    || first > latest
                    || group.page_ids.len() != end - first
                {
                    return Err(KvTransferError::LayoutMismatch);
                }
            }
            decoded.push(h);
        }
        let first_slots = first_slots
            .into_iter()
            .collect::<Option<Vec<usize>>>()
            .ok_or(KvTransferError::LayoutMismatch)?;
        Ok((decoded, first_slots))
    }

    /// `ordinary` is the decoder's own (leaf-view) setup, which serves
    /// complete engines' handles; `setup` is the same arena in the complete
    /// model's class geometry ([`PipelineContract::physical_digest`]), which
    /// the per-stage scatter splits by layer.
    ///
    /// # Errors
    /// A decoder whose KV groups do not cover the pipeline's layers.
    pub fn new(
        ordinary: ConnectorSetup,
        setup: ConnectorSetup,
        transport: Arc<dyn KvTransport>,
        contract: PipelineContract,
    ) -> Result<Self, String> {
        Self::with_clock(ordinary, setup, transport, contract, Arc::new(SystemClock))
    }

    /// [`Self::new`] on `clock`.
    ///
    /// # Errors
    /// As [`Self::new`].
    pub fn with_clock(
        ordinary: ConnectorSetup,
        setup: ConnectorSetup,
        transport: Arc<dyn KvTransport>,
        contract: PipelineContract,
        clock: Arc<dyn Clock>,
    ) -> Result<Self, String> {
        Self::with_ranks(
            ordinary,
            setup,
            transport,
            contract,
            clock,
            DecoderRanks::Tp1,
        )
    }

    /// [`Self::with_clock`] into a decoder whose replicas' devices are `ranks`.
    /// `setup` is one device's geometry either way, which is a stage's: a
    /// DCP decoder passes one rank's pages, and a transfer layout over all
    /// of its ranks.
    ///
    /// # Errors
    /// As [`Self::new`], and a decoder that is neither TP1 nor DCP with whole
    /// device pages per rank.
    pub fn with_ranks(
        ordinary: ConnectorSetup,
        setup: ConnectorSetup,
        transport: Arc<dyn KvTransport>,
        contract: PipelineContract,
        clock: Arc<dyn Clock>,
        ranks: DecoderRanks,
    ) -> Result<Self, String> {
        let leaf_groups = (0..contract.leaves.len()).collect();
        Self::with_layout(
            ordinary,
            setup,
            transport,
            contract,
            clock,
            leaf_groups,
            ranks,
        )
    }

    /// [`Self::with_clock`] for a decoder whose groups are in another order
    /// than the pipeline's leaves: leaf `i` lands in group `leaf_groups[i]`.
    ///
    /// # Errors
    /// As [`Self::new`], or `leaf_groups` that is not one distinct decoder
    /// group per leaf.
    pub fn with_leaf_groups(
        ordinary: ConnectorSetup,
        setup: ConnectorSetup,
        transport: Arc<dyn KvTransport>,
        contract: PipelineContract,
        clock: Arc<dyn Clock>,
        leaf_groups: Vec<usize>,
    ) -> Result<Self, String> {
        Self::with_layout(
            ordinary,
            setup,
            transport,
            contract,
            clock,
            leaf_groups,
            DecoderRanks::Tp1,
        )
    }

    /// [`Self::with_leaf_groups`] into a decoder whose devices are `ranks`.
    ///
    /// # Errors
    /// As [`Self::with_leaf_groups`] and [`Self::with_ranks`].
    pub fn with_layout(
        ordinary: ConnectorSetup,
        setup: ConnectorSetup,
        transport: Arc<dyn KvTransport>,
        contract: PipelineContract,
        clock: Arc<dyn Clock>,
        leaf_groups: Vec<usize>,
        ranks: DecoderRanks,
    ) -> Result<Self, String> {
        if leaf_groups.len() != contract.leaves.len() {
            return Err("pipeline leaves do not map onto distinct decoder groups".into());
        }
        let contract = Arc::new(contract);
        let connector = Self::build(
            ordinary,
            setup,
            transport,
            Contracts::Fixed(Arc::clone(&contract)),
            clock,
            leaf_groups,
            ranks,
        )?;
        connector.check_contract(&contract)?;
        Ok(connector)
    }

    /// [`Self::with_layout`] for a decoder that imports from a pipeline whose
    /// hand-offs carry its contract, as a pipeline artifact's stages carry
    /// their split ([`PipelineContract::from_stage_leaves`]) for the model
    /// `setup` names. Every group of the decoder is a leaf, in leaf order: its
    /// KV layout is the pipeline's complete layout, which the hand-off digest
    /// covers. Its last `rows` groups are per-request rows the stages hand
    /// off (a recurrent model's state).
    ///
    /// # Errors
    /// As [`Self::with_ranks`].
    pub fn with_carried_contract(
        ordinary: ConnectorSetup,
        setup: ConnectorSetup,
        transport: Arc<dyn KvTransport>,
        clock: Arc<dyn Clock>,
        ranks: DecoderRanks,
        rows: usize,
    ) -> Result<Self, String> {
        let leaf_groups = (0..setup.kv_layout.groups.len()).collect();
        let contracts = Contracts::Carried(Mutex::new(HashMap::new()), rows);
        Self::build(
            ordinary,
            setup,
            transport,
            contracts,
            clock,
            leaf_groups,
            ranks,
        )
    }

    fn build(
        ordinary: ConnectorSetup,
        mut setup: ConnectorSetup,
        transport: Arc<dyn KvTransport>,
        contracts: Contracts,
        clock: Arc<dyn Clock>,
        leaf_groups: Vec<usize>,
        ranks: DecoderRanks,
    ) -> Result<Self, String> {
        let n = setup.kv_layout.groups.len();
        let mut order = leaf_groups.clone();
        order.extend((0..n).filter(|g| !leaf_groups.contains(g)));
        if order.len() != n {
            return Err("pipeline leaves do not map onto distinct decoder groups".into());
        }
        if setup.transfer.groups.len() < n {
            return Err("decoder transfer groups differ from its KV groups".into());
        }
        let groups = std::mem::take(&mut setup.kv_layout.groups);
        setup.kv_layout.groups = order
            .iter()
            .enumerate()
            .map(|(position, &g)| {
                let mut group = groups[g].clone();
                group.group_index = position;
                group
            })
            .collect();
        let windows = std::mem::take(&mut setup.windows);
        setup.windows = order
            .iter()
            .map(|&g| windows.get(g).copied().flatten())
            .collect();
        let mut transfer = std::mem::take(&mut setup.transfer.groups);
        let rest = transfer.split_off(n);
        setup.transfer.groups = order.iter().map(|&g| transfer[g].clone()).collect();
        setup.transfer.groups.extend(rest);
        if setup.kv_layout.n_devices != 1 {
            return Err(
                "a pipeline import's KV geometry is one device's, as every stage is TP1; \
                 a DCP decoder passes one rank's"
                    .into(),
            );
        }
        let dcp = match ranks {
            // A DP decoder's transfer layout spans its one-device replicas.
            DecoderRanks::Tp1 => None,
            DecoderRanks::Dcp { size, interleave } => {
                Self::check_dcp(&setup, leaf_groups.len(), size, interleave)?;
                // The ordinary connector reads complete engines' handles into
                // the same ranks, so its replicas must be the DCP ranks too.
                if ordinary.kv_layout.n_devices != size {
                    return Err(format!(
                        "a DCP{size} pipeline decoder's ordinary layout spans {} devices \
                         per replica, not its {size} ranks",
                        ordinary.kv_layout.n_devices
                    ));
                }
                Some(size)
            }
        };
        let mut ordinary = DisaggConnector::with_clock(ordinary, transport.clone(), clock.clone());
        if let DecoderRanks::Dcp { size, interleave } = ranks {
            ordinary = ordinary.with_dcp(size, interleave);
        }
        Ok(Self {
            ordinary,
            setup,
            contracts,
            leaf_groups,
            transport,
            clock,
            dcp,
            imports: Mutex::new(HashMap::new()),
            consumed: Mutex::new(HashMap::new()),
            first_contact: Mutex::new(FirstContact::default()),
            draining: Mutex::new(Vec::new()),
        })
    }

    /// Checks that `contract`'s leaves are the decoder's leading groups (all
    /// of them under a carried contract), that every stage holds a prefix of
    /// them, and that the stages cover each group's layers once.
    fn check_contract(&self, contract: &PipelineContract) -> Result<(), String> {
        // Groups past the pipeline's are the decoder's own, such as a
        // drafter's: no stage exports them and the handoff leaves them unread.
        let exported = contract.leaves.len();
        let groups = self.setup.kv_layout.groups.len();
        let carried = matches!(self.contracts, Contracts::Carried(..));
        if contract.layers.is_empty()
            || groups < exported
            || (carried && groups != exported)
            || contract.layers.iter().any(|stage| stage.len() != exported)
        {
            return Err("decoder KV groups differ from the pipeline's".into());
        }
        for stage in 0..contract.layers.len() {
            let held = contract.stage_leaves(stage);
            if held == 0 || contract.layers[stage][held..].iter().any(|l| !l.is_empty()) {
                return Err("a stage must hold a prefix of the pipeline's leaves".into());
            }
        }
        for (group, geometry) in self.setup.kv_layout.groups[..exported].iter().enumerate() {
            let mut coverage = vec![false; geometry.num_layers];
            for stage in &contract.layers {
                let layers = stage.get(group).ok_or("stage cache group missing")?;
                for &layer in layers {
                    let covered = coverage
                        .get_mut(layer)
                        .ok_or("layer outside decoder cache")?;
                    if *covered {
                        return Err("pipeline cache layer covered twice".into());
                    }
                    *covered = true;
                }
            }
            if coverage.contains(&false) {
                return Err("pipeline cache layer missing".into());
            }
        }
        if self.dcp.is_some()
            && (contract.draft_leaf.is_some() || contract.row_leaves.iter().any(|&row| row))
        {
            return Err(
                "a DCP pipeline decoder takes only full-attention paged leaves; a DSpark draft \
                 and recurrent rows are TP1 only"
                    .into(),
            );
        }
        Ok(())
    }

    /// The contract `handle` was exported under: the decoder's own, or the
    /// one the handle carries, checked against the decoder's groups.
    fn contract(
        &self,
        handle: &PipelineKvHandle,
    ) -> Result<Arc<PipelineContract>, KvTransferError> {
        let (known, rows) = match &self.contracts {
            Contracts::Fixed(contract) => return Ok(Arc::clone(contract)),
            Contracts::Carried(known, rows) => (known, *rows),
        };
        let model = &self.setup.model_id;
        let split: Vec<Vec<usize>> = (handle.split.iter())
            .map(|stage| stage.leaf_layers.iter().map(|&n| n as usize).collect())
            .collect();
        // A stage that sends no slots holds a layer in every slot.
        let slots: Vec<Vec<usize>> = (handle.split.iter().zip(&split))
            .map(|(stage, held)| {
                if stage.leaf_slots.is_empty() {
                    held.clone()
                } else {
                    stage.leaf_slots.iter().map(|&n| n as usize).collect()
                }
            })
            .collect();
        let digest = artifact_split_digest(model, &split, &slots, rows);
        if let Some(contract) = known.lock().expect("pipeline contracts lock").get(&digest) {
            return Ok(Arc::clone(contract));
        }
        // A split this decoder has not seen must cover each of its groups'
        // layers once before it sizes anything: a stage holds a prefix of the
        // groups, and each group's counts sum to its layers.
        let groups = &self.setup.kv_layout.groups;
        let mut sums = vec![0_u64; groups.len()];
        for stage in &handle.split {
            if stage.leaf_layers.is_empty() || stage.leaf_layers.len() > groups.len() {
                return Err(KvTransferError::LayoutMismatch);
            }
            for (sum, &count) in sums.iter_mut().zip(&stage.leaf_layers) {
                *sum = sum.saturating_add(u64::from(count));
            }
        }
        if (sums.iter().zip(groups)).any(|(&sum, group)| sum != group.num_layers as u64) {
            return Err(KvTransferError::LayoutMismatch);
        }
        let contract =
            PipelineContract::from_stage_leaves(model.clone(), &split, Some(&slots), rows)
                .map_err(KvTransferError::InvalidHandle)?;
        self.check_contract(&contract)
            .map_err(|_| KvTransferError::LayoutMismatch)?;
        Ok(Arc::new(contract))
    }

    /// Keeps `contract`, carried by a hand-off whose fragments validated, so
    /// the next hand-off of the same split skips its checks.
    fn remember(&self, contract: &Arc<PipelineContract>) {
        if let Contracts::Carried(known, _) = &self.contracts {
            (known.lock().expect("pipeline contracts lock"))
                .entry(contract.digest.clone())
                .or_insert_with(|| Arc::clone(contract));
        }
    }

    /// A DCP decoder takes a pipeline's pages when each rank owns whole
    /// stage pages and every exported leaf, the first `exported` groups,
    /// starts at slot 0: the stride maps logical pages from token 0, so a
    /// window's or draft's later first slot, or a per-request row, has no rank
    /// page to land on. [`Self::check_contract`] refuses a contract with a
    /// draft or rows.
    fn check_dcp(
        setup: &ConnectorSetup,
        exported: usize,
        size: usize,
        interleave: usize,
    ) -> Result<(), String> {
        let exported = exported.min(setup.kv_layout.groups.len());
        let groups = &setup.kv_layout.groups[..exported];
        let devices = setup.transfer.devices();
        if size < 2 {
            return Err(format!(
                "a DCP pipeline decoder needs at least 2 ranks, not DCP{size}; \
                 a one-device decoder is Tp1"
            ));
        }
        if devices == 0 || !devices.is_multiple_of(size) {
            return Err(format!(
                "a DCP{size} pipeline decoder needs a transfer layout over replicas of {size} \
                 ranks, not {devices} devices"
            ));
        }
        if groups.iter().any(|group| group.page_size != interleave) {
            return Err(format!(
                "a DCP pipeline decoder's interleave ({interleave}) must be one device page, \
                 a stage's page"
            ));
        }
        if setup.windows[..exported.min(setup.windows.len())]
            .iter()
            .any(Option::is_some)
        {
            return Err(
                "a DCP pipeline decoder takes only full-attention paged leaves; windows are \
                 TP1 only"
                    .into(),
            );
        }
        Ok(())
    }

    /// The connector stage `index`'s fragment is read through: its layers
    /// scatter into the decoder's pages, and a DCP decoder's ranks stride
    /// over its pages.
    fn stage_connector(&self, contract: &PipelineContract, index: usize) -> DisaggConnector {
        let (setup, scatter) = self.stage_setup(contract, index);
        let page = setup.kv_layout.groups.first().map_or(0, |g| g.page_size);
        let stage = DisaggConnector::with_clock(setup, self.transport.clone(), self.clock.clone())
            .with_scatter(scatter);
        match self.dcp {
            Some(dcp) => stage.with_page_stride(dcp, page),
            None => stage,
        }
    }

    fn stage_setup(
        &self,
        contract: &PipelineContract,
        index: usize,
    ) -> (ConnectorSetup, Vec<ScatterGroup>) {
        let mut setup = self.setup.clone();
        setup.role = DisaggRole::Import;
        setup.model_id.clone_from(&contract.model);
        let exported = contract.stage_leaves(index);
        setup.kv_layout.groups.truncate(exported);
        setup.windows.truncate(exported);
        setup.transfer.groups.truncate(exported);
        let mut scatter = Vec::new();
        for (g, geometry) in setup.kv_layout.groups.iter_mut().enumerate() {
            // The class geometry holds a page's data bytes; the decoder's pages
            // sit a (possibly padded) stride apart.
            let slice = contract.stage_slice(
                index,
                g,
                geometry.arity,
                geometry.bytes_per_page_per_device / geometry.arity / geometry.num_layers,
            );
            let destination_page_bytes = setup.transfer.groups[g].page_bytes;
            // The stage's page as it exports it, spare slots included.
            geometry.num_layers = slice.slots;
            geometry.bytes_per_page_per_device = slice.page_bytes();
            setup.transfer.groups[g].page_bytes = slice.page_bytes();
            scatter.push(ScatterGroup {
                slice,
                destination_page_bytes,
            });
        }
        (setup, scatter)
    }
}

impl PipelineImportConnector {
    fn start_stages(id: RequestId, import: &mut Import, targets: &ImportTargets) {
        for stage in &import.stages {
            // Each stage reads only the leaves it holds, a prefix.
            let mut targets = targets.clone();
            targets.groups.truncate(stage.transfer_groups());
            if let Err(error) = stage.start_import(id, &targets) {
                import.failed = Some(error);
                for stage in &import.stages {
                    stage.abort_import(id);
                }
                // Earlier reads may already be posted. Reporting through poll preserves
                // start_import's guarantee that Err means no writes can follow.
                break;
            }
        }
    }

    /// Once the first-contact import settled, starts the imports it held back:
    /// every one whose exporters are now warm, and the next cold one as the
    /// new probe.
    fn start_deferred(&self, imports: &mut HashMap<RequestId, Import>) {
        let mut contact = self
            .first_contact
            .lock()
            .expect("pipeline first contact lock");
        if contact
            .probe
            .is_some_and(|id| imports.get(&id).is_none_or(|import| import.reported))
        {
            contact.probe = None;
        }
        let mut waiting: Vec<RequestId> = imports
            .iter()
            .filter(|(_, import)| import.deferred.is_some())
            .map(|(&id, _)| id)
            .collect();
        waiting.sort_unstable();
        for id in waiting {
            let import = imports.get_mut(&id).expect("deferred import");
            if import.sources.iter().any(|s| !contact.warm.contains(s)) {
                if contact.probe.is_some() {
                    continue;
                }
                contact.probe = Some(id);
            }
            let targets = import.deferred.take().expect("deferred targets");
            Self::start_stages(id, import, &targets);
        }
    }
}

impl KvTransferConnector for PipelineImportConnector {
    fn capabilities(&self) -> DisaggCapabilities {
        let mut caps = self.ordinary.capabilities();
        caps.schema_version = PIPELINE_SCHEMA_VERSION;
        caps.compat_digest = match &self.contracts {
            Contracts::Fixed(contract) => contract.handoff_digest(
                &contract.physical_digest(&self.setup.kv_layout, &self.setup.windows),
            ),
            Contracts::Carried(..) => carried_handoff_digest(&compat_digest(
                &self.setup.model_id,
                &self.setup.kv_layout,
                &self.setup.windows,
            )),
        };
        caps
    }
    fn export(
        &self,
        id: RequestId,
        snapshot: &ExportSnapshot,
        tokens: &[i64],
        lease: Option<Duration>,
        images: &[engine_core::request::RequestImage],
    ) -> Result<Arc<[u8]>, KvTransferError> {
        self.ordinary.export(id, snapshot, tokens, lease, images)
    }
    fn release_export(&self, handle: &[u8]) -> bool {
        self.ordinary.release_export(handle)
    }

    fn plan_import(
        &self,
        id: RequestId,
        bytes: &[u8],
        tokens: &[i64],
        images: &[engine_core::request::RequestImage],
    ) -> Result<usize, KvTransferError> {
        // Legacy handles remain strict about their original physical layout.
        if KvHandle::decode_checked(bytes).is_ok() {
            return self.ordinary.plan_import(id, bytes, tokens, images);
        }
        let handle = PipelineKvHandle::decode_checked(bytes)?;
        let contract = self.contract(&handle)?;
        if handle.contract_digest != contract.digest
            || handle.compat_digest != self.capabilities().compat_digest
            || handle.stages.len() != contract.layers.len()
        {
            return Err(KvTransferError::LayoutMismatch);
        }
        let n = handle.num_tokens as usize;
        if n.checked_add(1) != Some(tokens.len())
            || token_digest(&tokens[..n]) != handle.token_digest
        {
            return Err(KvTransferError::TokenMismatch);
        }
        // A malformed capability is not authority to drop its named leases:
        // it may be a corrupted replay of a still-reading handoff. Only fully
        // validated, unconsumed fragments reach the no-read cleanup below.
        let (decoded, first_slots) = self.decode_fragments(&contract, &handle, n)?;
        self.remember(&contract);
        // Images the prefill did not merge would leave every stage's KV wrong
        // for this request: refuse before consuming the handoff, as for its
        // tokens. Each stage's plan checks its fragment the same way.
        let media = crate::handle::media_digest(images);
        if decoded
            .iter()
            .any(|fragment| fragment.media_digest != media)
        {
            return Err(KvTransferError::TokenMismatch);
        }
        let mut imports = self.imports.lock().expect("pipeline import lock");
        if imports.contains_key(&id) {
            return Err(KvTransferError::InvalidHandle(
                "import already planned".into(),
            ));
        }
        let mut consumed = self.consumed.lock().expect("pipeline consumed lock");
        let draining = self.draining.lock().expect("pipeline draining lock");
        // A replay past its lease deadline fails at plan, so the entry can go
        // then, unless a read from its import may still be writing.
        consumed.retain(|_, (deadline, owner)| {
            *deadline >= self.clock.unix_ms()
                || imports.contains_key(owner)
                || draining.iter().any(|(id, _)| id == owner)
        });
        drop(draining);
        let key: Vec<_> = decoded
            .iter()
            .flat_map(|stage| {
                stage
                    .source_instance
                    .iter()
                    .copied()
                    .chain(stage.lease_id.to_le_bytes())
            })
            .collect();
        if consumed.contains_key(&key) {
            return Err(KvTransferError::InvalidHandle(
                "pipeline handoff already consumed".into(),
            ));
        }
        // TODO(Mach-DP): expose a configurable replay-ledger budget when fleet
        // traffic requires more than 100,000 handoffs within one lease window.
        if consumed.len() >= 100_000 {
            return Err(KvTransferError::NoCapacity);
        }
        let deadline = decoded
            .iter()
            .map(|stage| stage.lease_deadline_unix_ms)
            .max()
            .unwrap_or(0);
        consumed.insert(key, (deadline, id));
        let mut stages = Vec::new();
        for (i, fragment) in decoded.iter().enumerate() {
            let stage = self.stage_connector(&contract, i);
            // `decode_fragments` matched every fragment's token digest to the
            // handle's, verified against the prompt above.
            let planned =
                stage.plan_decoded(id, fragment.clone(), tokens, images, TokenDigest::Verified);
            if let Err(error) = planned {
                for planned in &stages {
                    DisaggConnector::abort_import(planned, id);
                }
                for unread in &decoded[i..] {
                    stage.drop_unread_handle(unread);
                }
                return Err(error);
            }
            stages.push(stage);
        }
        let count = stages.len();
        imports.insert(
            id,
            Import {
                stages,
                first_slots,
                sources: decoded.iter().map(|h| h.source_instance.clone()).collect(),
                deferred: None,
                landed: vec![false; count],
                held: vec![false; count],
                reported: false,
                failed: None,
                released: false,
                leaked: false,
            },
        );
        Ok(n)
    }

    fn import_origins(&self, id: RequestId) -> Vec<engine_kv::GroupPages> {
        let imports = self.imports.lock().expect("pipeline import lock");
        let Some(import) = imports.get(&id) else {
            return self.ordinary.import_origins(id);
        };
        let mut merged: Vec<engine_kv::GroupPages> = Vec::new();
        for stage in &import.stages {
            for mut group in stage.import_origins(id) {
                if let Some(existing) = merged
                    .iter_mut()
                    .find(|existing| existing.group_index == group.group_index)
                {
                    for (origin, incoming) in existing.origins.iter_mut().zip(group.origins) {
                        origin.loaded_from_dkv |= incoming.loaded_from_dkv;
                        origin.unknown |= incoming.unknown;
                        if origin.sources.is_empty() && !incoming.sources.is_empty() {
                            origin.sources.reserve(
                                incoming.sources.len() + import.stages.len().saturating_sub(1),
                            );
                        }
                        for source in incoming.sources {
                            if !origin.sources.contains(&source) {
                                origin.sources.push(source);
                            }
                        }
                    }
                } else {
                    for origin in &mut group.origins {
                        if !origin.sources.is_empty() {
                            origin
                                .sources
                                .reserve(import.stages.len().saturating_sub(1));
                        }
                    }
                    merged.push(group);
                }
            }
        }
        for group in &mut merged {
            group.group_index = self.leaf_groups[group.group_index];
        }
        merged
    }

    fn start_import(&self, id: RequestId, targets: &ImportTargets) -> Result<(), KvTransferError> {
        let mut imports = self.imports.lock().expect("pipeline import lock");
        let Some(import) = imports.get_mut(&id) else {
            return self.ordinary.start_import(id, targets);
        };
        let mut targets = ImportTargets {
            num_tokens: targets.num_tokens,
            replica: targets.replica,
            groups: self
                .leaf_groups
                .iter()
                .enumerate()
                .map(|(leaf, &g)| {
                    let mut group = targets.groups.get(g).cloned()?;
                    group.group_index = leaf;
                    Some(group)
                })
                .collect::<Option<_>>()
                .ok_or(KvTransferError::LayoutMismatch)?,
        };
        // A leaf the pipeline ships from a later slot (a draft's window, or
        // the part of it the exporter computed) may be a full leaf here: land
        // only what the stage exported. Targets past it read a suffix.
        for (g, group) in targets.groups.iter_mut().enumerate() {
            let begin = import.first_slots[g];
            if group.first_slot < begin {
                let skip = (begin - group.first_slot).min(group.pages.len());
                group.pages.drain(..skip);
                group.origins.drain(..skip.min(group.origins.len()));
                group.first_slot = begin;
            }
        }
        let mut contact = self
            .first_contact
            .lock()
            .expect("pipeline first contact lock");
        if import.sources.iter().any(|s| !contact.warm.contains(s)) {
            if contact.probe.is_some() {
                import.deferred = Some(targets);
                return Ok(());
            }
            contact.probe = Some(id);
        }
        drop(contact);
        Self::start_stages(id, import, &targets);
        Ok(())
    }

    // Every stage reads the suffix of each leaf it holds. The reuse cap keeps
    // the last imported page in every leaf's targets, so each stage still
    // posts a read and its exporter's lease settles.
    fn reads_suffix(&self) -> bool {
        true
    }

    // Slots below a fragment's first slot are zeroed unless they hold a
    // reused prefix, which `zero_leaf_pages` skips as published pages.
    fn first_written_slot(&self, id: RequestId, group: usize) -> Option<usize> {
        let imports = self.imports.lock().expect("pipeline import lock");
        match imports.get(&id) {
            Some(import) => {
                let leaf = self.leaf_groups.iter().position(|&g| g == group)?;
                import.first_slots.get(leaf).copied()
            }
            None => Some(0),
        }
    }

    fn abort_import(&self, id: RequestId) {
        let mut imports = self.imports.lock().expect("pipeline import lock");
        if let Some(import) = imports.get_mut(&id) {
            import.reported = true;
            import.deferred = None;
            for stage in &import.stages {
                stage.abort_import(id);
            }
        } else {
            self.ordinary.abort_import(id);
        }
    }

    fn on_release(&self, id: RequestId) -> bool {
        let mut imports = self.imports.lock().expect("pipeline import lock");
        let Some(import) = imports.get_mut(&id) else {
            return self.ordinary.on_release(id);
        };
        import.released = true;
        // A local prefill replacing a failed import reuses its id. Its release
        // holds nothing new, and must not clear what a stage still holds for
        // the import: only the stage's poll settles that.
        let mut holds = false;
        for (stage, held) in import.stages.iter().zip(&mut import.held) {
            let stage_holds = stage.on_release(id);
            *held |= stage_holds;
            holds |= stage_holds;
        }
        holds
    }

    fn poll(&self) -> TransferPoll {
        let mut poll = self.ordinary.poll();
        let mut imports = self.imports.lock().expect("pipeline import lock");
        let mut stuck = Vec::new();
        imports.retain(|&id, import| {
            for (i, stage) in import.stages.iter().enumerate() {
                let result = stage.poll();
                for (_, outcome) in result.imports {
                    match outcome {
                        ImportOutcome::Landed => import.landed[i] = true,
                        ImportOutcome::Failed(error) => {
                            import.failed.get_or_insert(error);
                        }
                    }
                }
                if result.released.contains(&id) {
                    import.held[i] = false;
                }
                if result.leaked.contains(&id) {
                    import.held[i] = false;
                    import.leaked = true;
                }
            }
            if !import.reported && import.deferred.is_none() {
                if let Some(error) = &import.failed {
                    for stage in &import.stages {
                        stage.abort_import(id);
                    }
                    poll.imports
                        .push((id, ImportOutcome::Failed(error.clone())));
                    import.reported = true;
                } else if import.landed.iter().all(|&landed| landed) {
                    poll.imports.push((id, ImportOutcome::Landed));
                    import.reported = true;
                    let mut contact = self
                        .first_contact
                        .lock()
                        .expect("pipeline first contact lock");
                    contact.warm.extend(import.sources.iter().cloned());
                }
            }
            let keep = if import.released && !import.held.contains(&true) {
                if import.leaked {
                    poll.leaked.push(id);
                } else {
                    poll.released.push(id);
                }
                false
            } else {
                !(import.reported && !import.released && import.failed.is_none())
            };
            if !keep {
                stuck.extend(
                    import
                        .stages
                        .drain(..)
                        .filter(DisaggConnector::has_stuck)
                        .map(|stage| (id, stage)),
                );
            }
            keep
        });
        self.start_deferred(&mut imports);
        // Hand stuck stages over before `imports` unlocks, so `plan_import`
        // finds a leaked import in one or the other.
        let mut draining = self.draining.lock().expect("pipeline draining lock");
        draining.extend(stuck);
        drop(imports);
        // The import was already reported leaked; a drained poll only settles
        // stuck reads, so its result carries nothing for the caller.
        draining.retain(|(_, stage)| {
            stage.poll();
            stage.has_stuck()
        });
        poll
    }
    fn imports_in_flight(&self) -> bool {
        self.ordinary.imports_in_flight()
            || self
                .imports
                .lock()
                .expect("pipeline import lock")
                .values()
                .any(|import| {
                    import
                        .stages
                        .iter()
                        .any(KvTransferConnector::imports_in_flight)
                })
    }
    fn pending(&self) -> bool {
        self.ordinary.pending()
            || !self
                .imports
                .lock()
                .expect("pipeline import lock")
                .is_empty()
    }
    fn settling(&self) -> bool {
        self.ordinary.settling()
            || !self
                .draining
                .lock()
                .expect("pipeline draining lock")
                .is_empty()
    }
}
