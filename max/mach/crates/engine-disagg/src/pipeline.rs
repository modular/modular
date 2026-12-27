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
//! Over the unified pool this is a PP-only path:
//! each stage exports its leaves' pages, and [`PipelineImportConnector`]
//! scatters every stage's layers into the decoder's pages in the complete
//! model's class geometry (a KV group's leaf page holds a class page's bytes).

use std::{
    collections::{HashMap, HashSet},
    sync::{Arc, Mutex},
    time::Duration,
};

use engine_core::{
    RequestId,
    disagg::{DisaggCapabilities, DisaggRole, ImportOutcome, KvTransferError},
};
use engine_kv::{
    ExportSnapshot, ImportTargets, KVLayout, KvTransferConnector, LayerSlice, TransferPoll,
};
use prost::Message;
use sha2::{Digest, Sha256};

use crate::{
    Clock, ConnectorSetup, DisaggConnector, DkvShare, KvHandle, KvTransport, MAX_HANDLE_BYTES,
    connector::{ScatterGroup, TokenDigest},
    handle::token_digest,
    layout::compat_digest,
};

/// The pipeline hand-off envelope's schema version. 3: the stage fragments
/// are per KV leaf of the unified pool, so a coordinator and a decoder of
/// another version refuse each other.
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
    /// The KV leaves the stages export, in leaf order (a leaf is a KV group:
    /// Gemma 4's window and full leaves, GLM's latent and indexer leaves).
    pub leaves: Vec<usize>,
    /// `[stage][leaf][source layer]` maps into the complete decoder's group.
    /// A stage holds the leaves it has slots of ([`Self::held_leaves`]);
    /// `NextN`'s source layer maps to decoder layer zero on the last stage
    /// and is empty on earlier stages.
    pub layers: Vec<Vec<Vec<usize>>>,
    /// `[stage][leaf]` layer slots of the stage's page, at least its layers:
    /// a stage padded to the widest stage's has spare slots past them, which
    /// no decoder reads.
    pub slots: Vec<Vec<usize>>,
    /// Per leaf, whether it is a per-request row (a recurrent model's state,
    /// such as Flash's KDA conv window, recurrent state and tail ring, or a KV
    /// group's ring) rather than pages over positions. A row's fragment is the request's one live row,
    /// and its layers scatter into the decoder's row the same way a page's do.
    pub row_leaves: Vec<bool>,
}

impl PipelineContract {
    /// The contract of a pipeline artifact's stages, whose split every
    /// hand-off carries. `model` is the model the artifact records.
    /// `stages[s]` is stage `s`'s layers of each of the pipeline's leaves, in
    /// the pipeline's leaf order, up to the last leaf the stage holds. Stages
    /// hold consecutive layers, so a stage's layers of a leaf follow the
    /// earlier stages' in the complete decoder's group. `slots[s]`, when
    /// given, is the layer slots stage `s`'s page reserves for each of those
    /// leaves: a stage padded to the widest stage's holds its layers in its
    /// first slots and leaves the rest spare. Without it every slot holds a
    /// layer. A stage holds the leaves it reserves slots for, so a leaf with
    /// no slots on a stage, such as a `DSpark` draft's leaf before the last
    /// stage, is not one of that stage's leaves. The last stage holds every
    /// leaf: the pipeline's leaves are its leaves. The pipeline's last `rows`
    /// leaves are per-request rows (a recurrent model's state or a KV group's
    /// ring), whose fragment is a request's one live row. The digest names the
    /// model and the split ([`artifact_split_digest`]).
    ///
    /// # Errors
    /// No stages, a stage that holds no leaf, a last stage that does not hold
    /// every leaf, slots that do not match the stage's leaves or hold fewer
    /// than its layers, or more rows than leaves.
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
        let stage_slots = slots.unwrap_or(stages);
        if stage_slots.len() != stages.len()
            || (stages.iter().zip(stage_slots)).any(|(held, slots)| {
                held.len() != slots.len() || held.iter().zip(slots).any(|(l, s)| l > s)
            })
        {
            return Err("a stage's slots must cover each leaf's layers it holds".into());
        }
        if stage_slots
            .iter()
            .any(|slots| slots.iter().all(|&s| s == 0))
        {
            return Err("every pipeline stage holds a leaf".into());
        }
        // The pipeline's leaves are the last stage's, so a leaf an earlier
        // stage holds has a place in the decoder's.
        let last = stage_slots.last().ok_or("a pipeline has stages")?;
        if last.len() != num_leaves || last.contains(&0) {
            return Err("the last pipeline stage holds every leaf".into());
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
            row_leaves: (0..num_leaves)
                .map(|leaf| leaf + rows >= num_leaves)
                .collect(),
        })
    }

    /// Each stage's layer slots of each leaf up to its last held one, which a
    /// hand-off carries beside [`Self::split`] when a stage's slots outnumber
    /// its layers.
    #[must_use]
    pub fn split_slots(&self) -> Vec<Vec<usize>> {
        (0..self.slots.len())
            .map(|stage| self.slots[stage][..self.stage_span(stage)].to_vec())
            .collect()
    }

    /// The number of the pipeline's last leaves that are per-request rows.
    #[must_use]
    pub fn trailing_rows(&self) -> usize {
        self.row_leaves.iter().rev().take_while(|&&row| row).count()
    }

    /// Each stage's layer count of each leaf up to its last held one, zero
    /// for a leaf it does not hold: the split every hand-off carries, from
    /// which [`Self::from_stage_leaves`] rebuilds a pipeline artifact's
    /// contract.
    #[must_use]
    pub fn split(&self) -> Vec<Vec<usize>> {
        (0..self.layers.len())
            .map(|stage| {
                self.layers[stage][..self.stage_span(stage)]
                    .iter()
                    .map(Vec::len)
                    .collect()
            })
            .collect()
    }

    /// Whether leaf `leaf` is a per-request row rather than pages over
    /// positions.
    #[must_use]
    pub fn is_row_leaf(&self, leaf: usize) -> bool {
        self.row_leaves.get(leaf).copied().unwrap_or(false)
    }

    /// The leaves stage `stage` holds, in leaf order: the ones it reserves
    /// slots for, with or without layers of them (a GLM stage of only
    /// `shared` layers keeps one spare indexer slot). The stage's own leaf
    /// `i` is the pipeline's leaf `held_leaves(stage)[i]`. A leaf only a later
    /// stage holds, such as a `DSpark` draft's, may sit between them.
    #[must_use]
    pub fn held_leaves(&self, stage: usize) -> Vec<usize> {
        (self.slots[stage].iter().enumerate())
            .filter(|&(_, &slots)| slots > 0)
            .map(|(leaf, _)| leaf)
            .collect()
    }

    /// How many leaves stage `stage` holds ([`Self::held_leaves`]).
    #[must_use]
    pub fn stage_leaves(&self, stage: usize) -> usize {
        self.slots[stage].iter().filter(|&&slots| slots > 0).count()
    }

    /// The leaves up to the last one stage `stage` holds: what its split
    /// lists.
    fn stage_span(&self, stage: usize) -> usize {
        self.slots[stage]
            .iter()
            .rposition(|&slots| slots > 0)
            .map_or(0, |leaf| leaf + 1)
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

    /// `layout` named by [`Self::model`]: what both legs' physical digest
    /// covers.
    #[must_use]
    pub fn physical_digest(&self, layout: &KVLayout, windows: &[Option<usize>]) -> [u8; 32] {
        compat_digest(&self.model, layout, windows)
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
    /// The pipeline's split ([`PipelineContract::split`]), from which the
    /// decoder builds the contract.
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
        // Include the xxh3 trailer without serializing the envelope twice.
        if handle.encoded_len() + size_of::<u64>() > MAX_HANDLE_BYTES {
            return Err(KvTransferError::NoCapacity);
        }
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
        Ok(handle)
    }
}

struct Import {
    stages: Vec<DisaggConnector>,
    /// Each stage's leaves ([`PipelineContract::held_leaves`]): the
    /// pipeline's leaf each of its own leaves is.
    leaves: Vec<Vec<usize>>,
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
/// hand-off, under the contract the hand-off carries. Each fragment reuses
/// the ordinary lease, deadline and quarantine machinery.
pub struct PipelineImportConnector {
    ordinary: DisaggConnector,
    /// The decoder's groups, which are the pipeline's leaves in leaf order.
    setup: ConnectorSetup,
    /// The contracts of the hand-offs whose fragments validated, by digest,
    /// each checked against the decoder's groups once.
    known: Mutex<HashMap<Vec<u8>, Arc<PipelineContract>>>,
    /// How many of the decoder's last groups are per-request rows the stages
    /// hand off.
    rows: usize,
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
    /// Each stage's dKV share and slices in the set the listener was last
    /// told, and the shares this decoder has logged.
    stage_shares: Mutex<StageShareBook>,
    /// Told each new set of stage shares, on the thread that plans imports.
    share_listener: Mutex<Option<ShareListener>>,
}

/// The stage shares a decoder's hand-offs named, and the set its listener
/// was last told.
///
/// Several pipelines feeding one decoder name their sets in turn, so telling
/// the listener every change would replace its readers on every hand-off
/// and none would ever come up. The first set is told at once; it stays
/// while a hand-off names it at least once in every [`Self::STALE_AFTER`],
/// and any other set replaces it only after a longer run of other hand-offs:
/// its pipeline gone, its stages restarted onto new shares, a burst from
/// another pipeline, or more pipelines in turn than that. A told set the
/// decoder cannot read, one that names no share for a stage holding layers,
/// is the exception: any other set the decoder can read replaces it at once.
/// Only the told set is copied, so other pipelines' hand-offs cost no
/// allocation.
#[derive(Default)]
struct StageShareBook {
    /// The set the listener was last told.
    told: Option<StageShares>,
    /// Hand-offs since one named the told set.
    told_unnamed: u32,
    /// Fingerprints of the other sets hand-offs named. Cleared when full, so
    /// a decoder fed by many pipelines remembers at most
    /// [`Self::MAX_OTHERS`].
    others: HashSet<u64>,
    /// The other set the latest hand-off named, if it named no told set. A
    /// single pipeline whose stages restarted names its new set in a row, so
    /// only a set named again after a different one shows another pipeline.
    last_other: Option<u64>,
    /// Whether the book warned that another set was named again after a
    /// different one: more than one pipeline hands off to the decoder, which
    /// reads one of them.
    warned_others: bool,
    /// The shares already logged, by where they are and what they key on.
    /// Cleared when full, so a decoder fed by many pipelines logs again
    /// rather than growing without bound.
    logged: HashSet<(String, String, u64)>,
}

/// What [`StageShareBook::record`] makes of a hand-off's set.
#[derive(Debug, Default)]
struct Recorded {
    /// The set to tell the listener, if it changed what the listener holds.
    tell: Option<StageShares>,
    /// Each stage whose share the book had not logged, with that share.
    log: Vec<(usize, DkvShare)>,
}

/// Whether a reader can read `shares`: they name some share, and one for
/// every stage `holds` says holds layers of the decoder's pages.
fn readable<'a, I>(shares: I, holds: impl Fn(usize) -> bool) -> bool
where
    I: IntoIterator<Item = Option<&'a DkvShare>>,
    I::IntoIter: Clone,
{
    let shares = shares.into_iter();
    shares.clone().any(|share| share.is_some())
        && (shares.enumerate()).all(|(stage, share)| share.is_some() || !holds(stage))
}

/// A fingerprint of the set `shares` names under the contract whose digest is
/// `contract`, computed without copying either.
fn set_fingerprint(shares: &[Option<&DkvShare>], contract: &[u8]) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    contract.hash(&mut hasher);
    shares.len().hash(&mut hasher);
    for share in shares {
        let Some(share) = share else {
            0u8.hash(&mut hasher);
            continue;
        };
        1u8.hash(&mut hasher);
        share.endpoint.hash(&mut hasher);
        share.tenant_id.hash(&mut hasher);
        share.kv_config_hash.hash(&mut hasher);
        share.groups.len().hash(&mut hasher);
        for group in &share.groups {
            (group.id, group.block_bytes, group.recency).hash(&mut hasher);
        }
    }
    hasher.finish()
}

impl StageShareBook {
    /// Shares a decoder logs before it forgets which it has logged.
    const MAX_LOGGED: usize = 256;
    /// Other sets a decoder remembers before it forgets them all.
    const MAX_OTHERS: usize = 256;
    /// Hand-offs that may pass without naming the told set before the set
    /// they name instead is told.
    const STALE_AFTER: u32 = 16;

    /// Records `shares`, in stage order, named under the contract whose
    /// digest is `contract`, against the set the listener was last told. A
    /// set is keyed by the shares and the contract, so a new split is a new
    /// set even with the same shares. `holds` says which stages hold layers
    /// under the contract. Only a set the listener is told is copied, with
    /// where each stage's part of a page lands, which `slices` computes.
    fn record(
        &mut self,
        shares: &[Option<&DkvShare>],
        contract: &[u8],
        holds: impl Fn(usize) -> bool,
        slices: impl FnOnce() -> Vec<Vec<LayerSlice>>,
    ) -> Recorded {
        let log = shares
            .iter()
            .enumerate()
            .filter_map(|(stage, share)| {
                let share = (*share)?;
                self.first_logged(share).then(|| (stage, share.clone()))
            })
            .collect();
        if self.told.as_ref().is_some_and(|held| {
            held.contract == contract
                && held.shares.len() == shares.len()
                && (held.shares.iter().zip(shares)).all(|(held, s)| held.as_ref() == *s)
        }) {
            self.told_unnamed = 0;
            self.last_other = None;
            return Recorded { tell: None, log };
        }
        self.told_unnamed += 1;
        // A told set the decoder cannot read settles nothing, so a set it can
        // read replaces it at once. The new set's readability comes from its
        // contract's layers, so its slices are built only once it is told.
        let settled = (self.told.as_ref())
            .is_some_and(|told| told.readable() || !readable(shares.iter().copied(), &holds));
        if settled && self.told_unnamed < Self::STALE_AFTER {
            if self.others.len() >= Self::MAX_OTHERS {
                self.others.clear();
            }
            let fingerprint = set_fingerprint(shares, contract);
            let again = !self.others.insert(fingerprint) && self.last_other != Some(fingerprint);
            self.last_other = Some(fingerprint);
            if again && !std::mem::replace(&mut self.warned_others, true) {
                tracing::warn!(
                    "more than one pipeline hands off to this decoder: it reads one pipeline's \
                     stage shares and recomputes the pages the others' stages restored"
                );
            }
            return Recorded { tell: None, log };
        }
        self.told_unnamed = 0;
        self.last_other = None;
        let set = StageShares {
            shares: shares.iter().map(|s| s.cloned()).collect(),
            slices: Arc::new(slices()),
            contract: contract.to_vec(),
        };
        self.told = Some(set.clone());
        Recorded {
            tell: Some(set),
            log,
        }
    }

    /// Whether `share` is one this book has not logged, noting it.
    fn first_logged(&mut self, share: &DkvShare) -> bool {
        let key = (
            share.endpoint.clone(),
            share.tenant_id.clone(),
            share.kv_config_hash,
        );
        if self.logged.contains(&key) {
            return false;
        }
        if self.logged.len() >= Self::MAX_LOGGED {
            self.logged.clear();
        }
        self.logged.insert(key)
    }
}

/// A callback told each new set of stage shares a hand-off names. It runs
/// on the thread that plans imports, so it must not block.
pub type ShareListener = Arc<dyn Fn(&StageShares) + Send + Sync>;

/// The stages' dKV shares a hand-off names, with where each stage's part of
/// a page lands in the decoder's page, both in stage order. The slices come
/// from the contract the hand-off was exported under, so the decoder learns
/// them per split.
#[derive(Clone, Debug, PartialEq)]
pub struct StageShares {
    /// Each stage's share: `None` for a stage without a tier or on an older
    /// engine, or one no reader could attach to.
    pub shares: Vec<Option<DkvShare>>,
    /// Each stage's target leaves as slices of the decoder's pages: what a
    /// reader of the stage's share lands in them.
    pub slices: Arc<Vec<Vec<LayerSlice>>>,
    /// The digest of the contract the slices come from.
    contract: Vec<u8>,
}

impl StageShares {
    /// Whether a reader can read the set: it names some share, and one for
    /// every stage that holds layers of the decoder's pages.
    fn readable(&self) -> bool {
        readable(self.shares.iter().map(Option::as_ref), |stage| {
            (self.slices.get(stage))
                .is_some_and(|slices| slices.iter().any(|slice| !slice.layers.is_empty()))
        })
    }

    /// A set of `shares` whose stages land `slices` in the decoder's pages,
    /// as a listener is told one.
    #[must_use]
    pub fn new(shares: Vec<Option<DkvShare>>, slices: Vec<Vec<LayerSlice>>) -> Self {
        Self {
            shares,
            slices: Arc::new(slices),
            contract: Vec::new(),
        }
    }
}

/// The first read from an exporter this decoder never read from pays a
/// one-time setup (peer and registration bring-up) that, done by many imports
/// at once, outlasts the read deadline. So while an exporter is cold, one
/// import reads from it and the rest wait, unposted (their read deadline has
/// not started), until it settles.
#[derive(Default)]
struct FirstContact {
    /// Exporters an import from which landed.
    warm: std::collections::HashSet<Vec<u8>>,
    /// The started import reading from a cold exporter, if any.
    probe: Option<RequestId>,
}

impl PipelineImportConnector {
    /// Records the shares `fragments` name under `contract`, logging each
    /// share this decoder has not logged: the first hand-off's, another
    /// pipeline's, or a stage's that restarted onto a new share. A share no
    /// reader could attach to counts as absent. A listener hears a set the
    /// book tells it ([`StageShareBook::record`]).
    fn note_stage_shares(&self, contract: &PipelineContract, fragments: &[KvHandle]) {
        let shares: Vec<Option<&DkvShare>> = fragments
            .iter()
            .map(|f| f.dkv_share.as_ref().filter(|s| s.is_attachable()))
            .collect();
        let mut book = self
            .stage_shares
            .lock()
            .expect("pipeline stage shares lock");
        let holds = |stage: usize| {
            (contract.layers.get(stage))
                .is_some_and(|leaves| leaves.iter().any(|layers| !layers.is_empty()))
        };
        let Recorded { tell, log } = book.record(&shares, &contract.digest, holds, || {
            (0..contract.layers.len())
                .map(|stage| self.contract_slices(contract, stage))
                .collect()
        });
        for (stage, share) in log {
            tracing::info!(
                stage,
                stages = shares.len(),
                endpoint = %share.endpoint,
                tenant = %share.tenant_id,
                kv_config_hash = share.kv_config_hash,
                "pipeline hand-off names a stage's dKV share"
            );
        }
        // Told under the shares' lock, as `on_stage_shares` installs and
        // replays, so the listener hears each set once and in the order the
        // book told them.
        let listener = self
            .share_listener
            .lock()
            .expect("pipeline share listener lock")
            .clone();
        if let (Some(listener), Some(set)) = (listener, tell) {
            listener(&set);
        }
        drop(book);
    }

    /// Tells `listener` each set of stage shares the hand-offs settle on, a
    /// set being each stage's dKV share (`None` for a stage without a tier,
    /// on an older engine, or with a share no reader could attach to) and
    /// where each stage's part of a page lands; and at once the set it would
    /// hold now, if a hand-off already named one. This is how a decoder
    /// reloading the pages its stages loaded from their shares learns them.
    ///
    /// `listener` runs under the connector's shares lock, so it must be quick
    /// and must not call back into the connector.
    ///
    /// TODO(MXSERV-1189): one set per decoder is ambiguous once more than one
    /// pipeline feeds it, or a stage restarts onto a new share while pages
    /// from the old one are held: a reload may read another set than its own
    /// import's. Keep each import's shares with the import.
    pub fn on_stage_shares(&self, listener: ShareListener) {
        // Held across the install and the replay, so a hand-off noting a new
        // set meanwhile is told after the replay, never before it.
        let held = self
            .stage_shares
            .lock()
            .expect("pipeline stage shares lock");
        let mut slot = self
            .share_listener
            .lock()
            .expect("pipeline share listener lock");
        let listener = slot.insert(listener).clone();
        drop(slot);
        if let Some(shares) = &held.told {
            listener(shares);
        }
        drop(held);
    }

    /// Each target leaf stage `stage` of `contract` holds, in leaf order, as
    /// a slice of the decoder's page of it: what a reader of the stage's dKV
    /// share lands in the decoder's pages.
    fn contract_slices(&self, contract: &PipelineContract, stage: usize) -> Vec<LayerSlice> {
        let (_, scatter) = self.stage_setup(contract, stage);
        scatter.into_iter().map(|group| group.slice).collect()
    }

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
            let held = contract.held_leaves(i);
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
            for (g, (group, &leaf)) in h.groups.iter().zip(&held).enumerate() {
                let geometry = &setup.kv_layout.groups[g];
                // A row leaf has one page, the request's row, at slot 0.
                let (begin, end) = if contract.is_row_leaf(leaf) {
                    (0, 1)
                } else {
                    (
                        setup.windows[g].map_or(0, |w| {
                            n.saturating_sub(w.saturating_sub(1)) / geometry.page_size
                        }),
                        n.div_ceil(geometry.page_size),
                    )
                };
                // A leaf starting late would leave target KV zeroed.
                let first = group.first_slot as usize;
                if *first_slots[leaf].get_or_insert(first) != first {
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
                    || first != begin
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

    /// A decoder that imports from a pipeline artifact's stages, whose
    /// hand-offs carry their split ([`PipelineContract::from_stage_leaves`])
    /// for the model `setup` names. `ordinary` is the decoder's own
    /// (leaf-view) setup, which serves complete engines' handles; `setup` is
    /// the same arena in the complete model's class geometry
    /// ([`PipelineContract::physical_digest`]), which the per-stage scatter
    /// splits by layer. Every group of `setup` is a leaf, in leaf order: its
    /// KV layout is the pipeline's complete layout, which the hand-off digest
    /// covers. Its last `rows` groups are per-request rows the stages hand
    /// off (a recurrent model's state or a KV group's ring). `setup` is one
    /// device's geometry, which is a stage's, whatever `ranks` are: a DCP
    /// decoder passes one rank's pages, and a transfer layout over all of
    /// its ranks.
    ///
    /// # Errors
    /// Transfer groups that do not cover the KV groups, a KV geometry of more
    /// than one device, or a decoder that is neither TP1 nor DCP with whole
    /// device pages per rank.
    pub fn new(
        ordinary: ConnectorSetup,
        setup: ConnectorSetup,
        transport: Arc<dyn KvTransport>,
        clock: Arc<dyn Clock>,
        ranks: DecoderRanks,
        rows: usize,
    ) -> Result<Self, String> {
        if setup.transfer.groups.len() < setup.kv_layout.groups.len() {
            return Err("decoder transfer groups differ from its KV groups".into());
        }
        if setup.kv_layout.n_devices != 1 {
            return Err(
                "a pipeline hand-off uses one device's KV layout regardless of stage width; \
                 a DCP decoder passes one rank's"
                    .into(),
            );
        }
        let dcp = match ranks {
            // A DP decoder's transfer layout spans its one-device replicas.
            DecoderRanks::Tp1 => None,
            DecoderRanks::Dcp { size, interleave } => {
                Self::check_dcp(&setup, size, interleave)?;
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
            known: Mutex::new(HashMap::new()),
            rows,
            transport,
            clock,
            dcp,
            imports: Mutex::new(HashMap::new()),
            consumed: Mutex::new(HashMap::new()),
            first_contact: Mutex::new(FirstContact::default()),
            draining: Mutex::new(Vec::new()),
            stage_shares: Mutex::new(StageShareBook::default()),
            share_listener: Mutex::new(None),
        })
    }

    /// Checks that `contract`'s leaves are the decoder's groups, that every
    /// stage holds a leaf and has layers only of the leaves it holds, and
    /// that the stages cover each group's layers once. A pipeline artifact's
    /// last stage holds every leaf ([`PipelineContract::from_stage_leaves`]).
    fn check_contract(&self, contract: &PipelineContract) -> Result<(), String> {
        let exported = contract.leaves.len();
        if contract.layers.is_empty()
            || self.setup.kv_layout.groups.len() != exported
            || contract.layers.iter().any(|stage| stage.len() != exported)
        {
            return Err("decoder KV groups differ from the pipeline's".into());
        }
        for (stage, layers) in contract.layers.iter().enumerate() {
            let slots = &contract.slots[stage];
            let held = contract.held_leaves(stage);
            if held.is_empty()
                || (layers.iter().enumerate())
                    .any(|(leaf, l)| !l.is_empty() && slots.get(leaf).is_none_or(|&s| s == 0))
            {
                return Err("a stage holds layers only of the pipeline's leaves it holds".into());
            }
        }
        for (group, geometry) in self.setup.kv_layout.groups.iter().enumerate() {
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
        if self.dcp.is_some() && contract.row_leaves.iter().any(|&row| row) {
            return Err(
                "a DCP pipeline decoder takes only full-attention paged leaves; recurrent rows \
                 are TP1 only"
                    .into(),
            );
        }
        Ok(())
    }

    /// The contract `handle` carries, checked against the decoder's groups.
    fn contract(
        &self,
        handle: &PipelineKvHandle,
    ) -> Result<Arc<PipelineContract>, KvTransferError> {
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
        let digest = artifact_split_digest(model, &split, &slots, self.rows);
        if let Some(contract) = (self.known.lock().expect("pipeline contracts lock")).get(&digest) {
            return Ok(Arc::clone(contract));
        }
        // A split this decoder has not seen must cover each of its groups'
        // layers once before it sizes anything: a stage lists its counts of
        // the leading groups, and each group's counts sum to its layers.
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
            PipelineContract::from_stage_leaves(model.clone(), &split, Some(&slots), self.rows)
                .map_err(KvTransferError::InvalidHandle)?;
        self.check_contract(&contract)
            .map_err(|_| KvTransferError::LayoutMismatch)?;
        Ok(Arc::new(contract))
    }

    /// Keeps `contract`, carried by a hand-off whose fragments validated, so
    /// the next hand-off of the same split skips its checks.
    fn remember(&self, contract: &Arc<PipelineContract>) {
        (self.known.lock().expect("pipeline contracts lock"))
            .entry(contract.digest.clone())
            .or_insert_with(|| Arc::clone(contract));
    }

    /// A DCP decoder takes a pipeline's pages when each rank owns whole
    /// stage pages and every leaf starts at slot 0: the stride maps logical
    /// pages from token 0, so a window's or draft's later first slot, or a
    /// per-request row, has no rank page to land on.
    /// [`Self::check_contract`] refuses a contract with a draft or rows.
    fn check_dcp(setup: &ConnectorSetup, size: usize, interleave: usize) -> Result<(), String> {
        let groups = &setup.kv_layout.groups;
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
        if setup.windows.iter().any(Option::is_some) {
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
        let held = contract.held_leaves(index);
        setup.kv_layout.groups = (held.iter().enumerate())
            .map(|(g, &leaf)| {
                let mut group = self.setup.kv_layout.groups[leaf].clone();
                group.group_index = g;
                group
            })
            .collect();
        setup.windows = (held.iter())
            .map(|&leaf| self.setup.windows.get(leaf).copied().flatten())
            .collect();
        setup.transfer.groups = (held.iter())
            .map(|&leaf| self.setup.transfer.groups[leaf].clone())
            .collect();
        let mut scatter = Vec::new();
        for (g, (geometry, &leaf)) in setup.kv_layout.groups.iter_mut().zip(&held).enumerate() {
            // The class geometry holds a page's data bytes; the decoder's pages
            // sit a (possibly padded) stride apart.
            let slice = contract.stage_slice(
                index,
                leaf,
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
        for (stage, held) in import.stages.iter().zip(&import.leaves) {
            let targets = ImportTargets {
                num_tokens: targets.num_tokens,
                replica: targets.replica,
                groups: (held.iter().enumerate())
                    .map(|(g, &leaf)| engine_kv::GroupPages {
                        group_index: g,
                        ..targets.groups[leaf].clone()
                    })
                    .collect(),
            };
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
        caps.compat_digest = carried_handoff_digest(&compat_digest(
            &self.setup.model_id,
            &self.setup.kv_layout,
            &self.setup.windows,
        ));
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
        // Past every refusal: a refused hand-off names no shares.
        self.note_stage_shares(&contract, &decoded);
        imports.insert(
            id,
            Import {
                stages,
                leaves: (0..count).map(|i| contract.held_leaves(i)).collect(),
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
        for (stage, held) in import.stages.iter().zip(&import.leaves) {
            for mut group in stage.import_origins(id) {
                group.group_index = held[group.group_index];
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
            groups: (targets.groups.get(..import.first_slots.len()))
                .ok_or(KvTransferError::LayoutMismatch)?
                .to_vec(),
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
            Some(import) => import.first_slots.get(group).copied(),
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

#[cfg(test)]
mod share_book_tests {
    use super::*;
    use crate::ShareGroup;

    fn share(endpoint: &str) -> DkvShare {
        DkvShare {
            endpoint: endpoint.into(),
            tenant_id: "stages".into(),
            kv_config_hash: 7,
            groups: vec![ShareGroup {
                id: 1,
                block_bytes: 4096,
                recency: 1,
            }],
        }
    }

    /// The shares a book told, if any, and the stages it logged.
    type Told = (Option<Vec<Option<DkvShare>>>, Vec<(usize, DkvShare)>);

    /// Records `shares` under contract `c`.
    fn record(book: &mut StageShareBook, shares: &[Option<&DkvShare>], c: &[u8]) -> Told {
        let Recorded { tell, log } = book.record(shares, c, |_| false, Vec::new);
        (tell.map(|set| set.shares), log)
    }

    fn owned(set: &[Option<&DkvShare>]) -> Vec<Option<DkvShare>> {
        set.iter().map(|s| s.cloned()).collect()
    }

    #[test]
    fn a_book_logs_each_share_once_and_skips_an_unchanged_set() {
        let mut book = StageShareBook::default();
        let (sa, sb, sc) = (share("tcp://a:1"), share("tcp://b:1"), share("tcp://c:1"));
        let a = [Some(&sa), None, Some(&sb)];
        assert_eq!(
            record(&mut book, &a, b"x"),
            (Some(owned(&a)), vec![(0, sa.clone()), (2, sb.clone())]),
            "the first set is told at once"
        );
        assert_eq!(record(&mut book, &a, b"x"), (None, Vec::new()));
        // Another pipeline's set waits on the told one; its new share logs.
        let b = [Some(&sa), Some(&sc), None];
        assert_eq!(record(&mut book, &b, b"x"), (None, vec![(1, sc.clone())]));
        // The same shares under another split are another set.
        assert_eq!(record(&mut book, &b, b"y"), (None, Vec::new()));
        assert_eq!(book.others.len(), 2);
        assert!(!book.warned_others, "no set came back yet");
    }

    /// Pipelines handing off in turn leave the listener on the first set
    /// while a hand-off names it at least once in every
    /// [`StageShareBook::STALE_AFTER`], and the book warns once that others
    /// hand off too. Past that many pipelines the told set goes stale between
    /// its hand-offs, and the listener moves once per stale run.
    #[test]
    fn sets_named_in_turn_settle_rather_than_churn() {
        let stale = StageShareBook::STALE_AFTER as usize;
        for pipelines in [2, 5, 6, 8, 12, stale, 20] {
            let mut book = StageShareBook::default();
            let shares: Vec<DkvShare> = (0..pipelines)
                .map(|i| share(&format!("tcp://p{i}:1")))
                .collect();
            let told = (0..10 * pipelines)
                .filter(|i| {
                    record(&mut book, &[Some(&shares[i % pipelines])], b"x")
                        .0
                        .is_some()
                })
                .count();
            if pipelines <= stale {
                assert_eq!(told, 1, "{pipelines} pipelines");
            } else {
                assert!(
                    told <= 10 * pipelines / stale + 1,
                    "{pipelines} pipelines: told {told} times"
                );
            }
            assert!(book.warned_others, "{pipelines} pipelines");
        }
        // Sets each named once leave the told one in place, and warn of none.
        let mut book = StageShareBook::default();
        for i in 0..stale - 1 {
            record(
                &mut book,
                &[Some(&share(&format!("tcp://once{i}:1")))],
                b"x",
            );
        }
        assert!(!book.warned_others, "no other set came back");
    }

    /// A told set no hand-off names any more is replaced once it is stale.
    #[test]
    fn a_stale_set_is_replaced() {
        let mut book = StageShareBook::default();
        let (sa, sb) = (share("tcp://a:1"), share("tcp://b:1"));
        assert!(record(&mut book, &[Some(&sa)], b"x").0.is_some());
        let told: Vec<_> = (0..StageShareBook::STALE_AFTER)
            .filter_map(|_| record(&mut book, &[Some(&sb)], b"x").0)
            .collect();
        assert_eq!(told, [vec![Some(sb.clone())]]);
        assert_eq!(record(&mut book, &[Some(&sb)], b"x"), (None, Vec::new()));
        assert!(
            !book.warned_others,
            "one pipeline restarting onto new shares is not two pipelines"
        );
    }

    /// A first set that names no share, as from stages whose tier is not up
    /// yet, gives way at once to the next set that names one, which then
    /// settles as any other.
    #[test]
    fn a_set_naming_no_share_is_replaced_at_once() {
        let mut book = StageShareBook::default();
        let (sa, sb) = (share("tcp://a:1"), share("tcp://b:1"));
        assert_eq!(
            record(&mut book, &[None, None], b"x").0,
            Some(vec![None, None])
        );
        assert_eq!(
            record(&mut book, &[None, None], b"y").0,
            None,
            "a set naming no share reads no better, so it waits"
        );
        let a = [Some(&sa), None];
        assert_eq!(record(&mut book, &a, b"x").0, Some(owned(&a)));
        assert_eq!(record(&mut book, &[Some(&sb), None], b"x").0, None);
        assert_eq!(record(&mut book, &[None, None], b"x").0, None);
    }

    /// A told set missing the share of a stage that holds layers cannot be
    /// read either, and gives way at once to a set that can be read, judged
    /// under that set's own split: one where the stage holds no layers reads
    /// without its share.
    #[test]
    fn a_set_missing_a_holding_stage_s_share_is_replaced_at_once() {
        let slice = |layers: Vec<usize>| LayerSlice {
            arity: 1,
            layer_bytes: 1,
            complete_layers: 2,
            slots: 1,
            layers,
        };
        // Under `x` both stages hold a layer; under `y` stage 0 holds both.
        let holds = |contract: &[u8], stage: usize| contract == b"x" || stage == 0;
        let slices = |contract: &[u8]| {
            if contract == b"x" {
                vec![vec![slice(vec![0])], vec![slice(vec![1])]]
            } else {
                vec![vec![slice(vec![0, 1])], vec![slice(Vec::new())]]
            }
        };
        let tell = |book: &mut StageShareBook, shares: &[Option<&DkvShare>], contract: &[u8]| {
            let told = book.record(
                shares,
                contract,
                |stage| holds(contract, stage),
                || slices(contract),
            );
            (told.tell).map(|set| (set.shares, set.slices.as_ref().clone()))
        };
        let (sa, sb) = (share("tcp://a:1"), share("tcp://b:1"));
        let half = [Some(&sa), None];
        let other_half = [Some(&sb), None];

        let mut book = StageShareBook::default();
        assert!(tell(&mut book, &half, b"x").is_some());
        assert_eq!(
            tell(&mut book, &other_half, b"x"),
            None,
            "an unreadable set does not replace another"
        );
        assert_eq!(
            tell(&mut book, &[None, Some(&sb)], b"y"),
            None,
            "under `y` stage 0 holds layers and names no share"
        );
        assert_eq!(
            tell(&mut book, &other_half, b"y"),
            Some((owned(&other_half), slices(b"y"))),
            "under `y` stage 1 holds none, so the set reads and is told with its slices"
        );
        assert_eq!(tell(&mut book, &half, b"x"), None, "a readable set settles");
    }

    /// The book remembers a bounded number of other sets.
    #[test]
    fn a_book_remembers_a_bounded_number_of_other_sets() {
        let mut book = StageShareBook::default();
        let first = share("tcp://told:1");
        record(&mut book, &[Some(&first)], b"x");
        for i in 0..StageShareBook::MAX_OTHERS + 10 {
            record(&mut book, &[Some(&share(&format!("tcp://s:{i}")))], b"x");
            // Keep the told set named, so the others never replace it.
            record(&mut book, &[Some(&first)], b"x");
        }
        assert!(book.others.len() <= StageShareBook::MAX_OTHERS);
    }

    #[test]
    fn a_full_book_forgets_what_it_logged_rather_than_grow() {
        let mut book = StageShareBook::default();
        for i in 0..StageShareBook::MAX_LOGGED {
            assert!(book.first_logged(&share(&format!("tcp://s:{i}"))));
        }
        assert!(!book.first_logged(&share("tcp://s:0")));
        assert_eq!(book.logged.len(), StageShareBook::MAX_LOGGED);
        assert!(book.first_logged(&share("tcp://new:1")));
        assert_eq!(book.logged.len(), 1);
        assert!(book.first_logged(&share("tcp://s:0")));
    }
}
