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
//! Stage-local loading and exact physical KV allocation.

use std::{
    fs,
    path::{Path, PathBuf},
    sync::Arc,
    time::{Duration, Instant},
};

use engine_core::{
    Config, Dtype, ExtraInputKind, ExtraInputSpec, InputSlotMap, KVCacheConfig, KvStorage,
    ModelParams, PageCaching, RuntimeBridge as _, Sampler, TensorHandle, WeightAdaptation,
    config::{SpecAlgorithm, SpecDecodeConfig},
    kv_sizing::DeviceMemory,
    memory_ledger::{ClaimSource, Ledger, Measurement},
    pipeline_artifact::{CheckpointRole, GraphRole, PipelineArtifact, WeightTransform},
    vision_plan::VisionPlan,
};
use engine_pp::{
    manifest::{
        Artifact, DsparkDraft, PipelineManifest, Speculation, StageArchitecture, digest_hex,
    },
    worker::WorkerConfig,
};
use engine_proto::v1::PipelineIdentity;
use engine_rt::{
    BoundaryTensorShape, PipelineActivationTransport, PipelineMedia, PipelineNcclChannel,
    PipelineSpecStage, PipelineStageExecutor, PipelineStageKind, PipelineStageRunner,
    PipelineStageRunnerConfig, RuntimeBridge, StageCompute, StageGeometry, kv_leaves::UnifiedKv,
};
use engine_safetensors::weight_contract_path;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use super::{
    agreement::{AgreedPlan, StageProposal, check_agreed},
    export::{ExportFabric, Published},
    stage_tier::{DecoderRead, StageIdentity, StageTier, TieredStage, decoder_slices},
};
use crate::memory_probe;

/// The placement switch a stage's dKV tier takes from the coordinator's
/// `--dkv-sequence-major-striping`, so every stage's connectors advertise what
/// the complete engine's would.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DkvSwitches {
    pub sequence_major_striping: bool,
}

impl DkvSwitches {
    #[cfg(feature = "dkv")]
    pub(super) fn apply(self, control_plane: &mut engine_dkv::DkvControlPlane) {
        control_plane.sequence_major_striping = self.sequence_major_striping;
    }
}

/// What a stage loads its graph, weights and KV layout from.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum StageSource {
    /// `gen_mef_pp`'s pipeline manifest, beside each stage's MEF. A stage
    /// reads its input contract and weight adaptation from the model
    /// registry ([`load_stage`]).
    Manifest(PathBuf),
    /// A pipeline artifact that holds every stage. A stage reads every fact
    /// from its part of the artifact.
    Artifact(ArtifactSource),
}

/// The pipeline artifact a stage loads from, and the checkpoint its weight
/// entries name. A stage refuses an artifact whose export digest is not the
/// one the replica's identity digest was taken from ([`artifact_digest`]).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ArtifactSource {
    pub artifact: PathBuf,
    pub weights: PathBuf,
    /// The checkpoint the stages' draft weights load from, when the target's
    /// does not ship the draft: a speculating last stage's.
    pub draft_weights: Option<PathBuf>,
    /// Whether each stage captures its decode, as the operator asked.
    pub capture_decode: bool,
}

/// The identity digest of a pipeline that boots from the pipeline artifact
/// whose export digest is `digest`, which each stage's worker matches against
/// the coordinator's handshake.
#[must_use]
pub fn artifact_digest(digest: &str) -> [u8; 32] {
    Sha256::digest(digest.as_bytes()).into()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
#[allow(
    clippy::struct_excessive_bools,
    reason = "independent flags every stage agrees on"
)]
pub struct Bootstrap {
    /// The stage exports its leaves' pages for a complete decoder
    /// (`--disagg-export`, PP-only path over the unified pool).
    #[serde(default)]
    pub disagg_export: bool,
    pub source: StageSource,
    /// The digest every stage checks the replica's identity by: the
    /// manifest's, or the pipeline artifact's ([`artifact_digest`]).
    pub manifest_sha256: Vec<u8>,
    pub replica_id: String,
    pub epoch: u64,
    pub stage_id: usize,
    pub device_uuid: String,
    pub endpoint: String,
    pub nccl_id: Vec<u8>,
    /// One NCCL unique ID per stage boundary: edge `s` joins stages `s` and
    /// `s + 1`. Empty for a PP2 bootstrap, whose only edge uses `nccl_id`.
    #[serde(default)]
    pub nccl_edge_ids: Vec<Vec<u8>>,
    /// Overrides the checkpoint directory a stage reading the original
    /// checkpoint (MiniMax-M3) loads its weights from, and a `DSpark` draft
    /// checkpoint the export found inside that directory.
    #[serde(default)]
    pub weights_path: Option<PathBuf>,
    /// Fraction of the device's memory the stage's weights, activations and KV
    /// pool may use (`--device-memory-utilization`): the one knob that sizes
    /// the pool, as for a complete engine.
    #[serde(default = "default_device_memory_utilization")]
    pub device_memory_utilization: f64,
    /// `--kv-jenga-max-padding-fraction`: stages plan their strides from it.
    #[serde(default)]
    pub kv_jenga_max_padding_fraction: f64,
    pub window: usize,
    /// Keeps completed prompts' pages for later prompts that extend them
    /// (`--enable-prefix-caching`). Only the coordinator's pool acts on it;
    /// the stages carry it so every process agrees on the plan's shape.
    #[serde(default)]
    pub prefix_caching: bool,
    /// The dKV endpoint this stage's tier connects to (PP-only path, design
    /// 3.15): the coordinator's pool plans, the stage moves its layers' bytes.
    #[serde(default)]
    pub dkv_endpoint: Option<String>,
    /// A complete decoder's share the stage reads its layers of past what
    /// its own holds (`--dkv-decoder-share`), beside `dkv_endpoint`.
    #[serde(default)]
    pub dkv_decoder_share: Option<super::stage_tier::DecoderShare>,
    /// Whether the stage's tier lookups ask again a presence query dKV shed
    /// (`--dkv-retry-shed-presence`).
    #[serde(default)]
    pub dkv_retry_shed_presence: bool,
    /// The stage's dKV load bounds: the round budget and the load breaker's
    /// policy (`--dkv-load-timeout-ms` and the `--dkv-load-breaker-*` flags).
    #[serde(default)]
    pub dkv_load_bounds: engine_core::DkvLoadBounds,
    /// The vision term every stage's dKV share folds when the first stage
    /// encodes images: the encoder's identity, read once by the supervisor,
    /// since a later stage loads no encoder. `None` on a text pipeline,
    /// whose shares fold `no-vision`.
    #[serde(default)]
    pub vision_checkpoint: Option<String>,
    /// How each stage's dKV connectors behave, from the coordinator's flags.
    #[serde(default)]
    pub dkv_switches: DkvSwitches,
    /// The last stage takes the argmax on the host instead of its sampler
    /// (`--no-sampler`), so `MACH_ARGMAX_LOGITS_FILE` dumps its rows; the
    /// coordinator then serves greedy requests only.
    #[serde(default)]
    pub no_sampler: bool,
    /// The in-process host/disk KV tier every stage brings up over its own
    /// arena (`--host-offload-max-gb`), driven by the coordinator through the
    /// same calls as a dKV tier. Each stage pins its own share of host memory
    /// and keeps its own disk directory, for its layers of every page.
    #[serde(default)]
    pub host_tier: Option<engine_core::HostTierConfig>,
    /// The vision MEF the first stage encodes requests' images with
    /// (`--vision-mef-path`); every later stage's bootstrap carries none.
    #[serde(default)]
    pub vision_mef_path: Option<PathBuf>,
    /// Device-0 bytes the first stage's pool leaves free for its vision
    /// tower's activations; `None` takes the model family's figure.
    #[serde(default)]
    pub vision_encoder_reserve_bytes: Option<usize>,
    pub run_directory: PathBuf,
    pub startup_timeout_secs: u64,
    pub work_timeout_secs: u64,
}

/// Stages keep 0.9, as `pipeline_main`'s `--device-memory-utilization`
/// default does: a first stage's vision encoder runs in the utilization
/// headroom unless `--vision-encoder-reserve-bytes` holds room for it.
const fn default_device_memory_utilization() -> f64 {
    0.9
}

impl Bootstrap {
    #[must_use]
    pub fn identity(&self) -> PipelineIdentity {
        PipelineIdentity {
            replica_id: self.replica_id.clone(),
            epoch: self.epoch,
        }
    }

    /// The bounds every dKV control plane of this stage's tier takes.
    #[cfg(feature = "dkv")]
    #[must_use]
    pub(crate) fn dkv_load_guard(&self) -> engine_dkv::DkvLoadGuard {
        engine_dkv::DkvLoadGuard {
            retry_shed_presence: self.dkv_retry_shed_presence,
            ..crate::dkv_load_guard(self.dkv_load_bounds)
        }
    }
}

#[derive(Debug, Deserialize)]
pub struct Checkpoint {
    pub text_config: TextConfig,
    #[serde(default)]
    pub eos_token_id: Option<EosTokenIds>,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
pub enum EosTokenIds {
    One(i64),
    Many(Vec<i64>),
}

impl Checkpoint {
    pub fn eos_tokens(&self) -> Result<Vec<i64>, String> {
        let ids = match self
            .eos_token_id
            .as_ref()
            .or(self.text_config.eos_token_id.as_ref())
            .ok_or("checkpoint has no EOS token IDs")?
        {
            EosTokenIds::One(id) => vec![*id],
            EosTokenIds::Many(ids) => ids.clone(),
        };
        if ids.is_empty()
            || ids.iter().any(|&id| {
                id < 0 || usize::try_from(id).map_or(true, |id| id >= self.text_config.vocab_size)
            })
        {
            return Err("checkpoint EOS token IDs exceed vocabulary".into());
        }
        Ok(ids)
    }
}

#[derive(Debug, Deserialize)]
pub struct TextConfig {
    #[serde(default)]
    pub eos_token_id: Option<EosTokenIds>,
    pub hidden_size: usize,
    pub vocab_size: usize,
    pub num_hidden_layers: usize,
    pub num_key_value_heads: usize,
    pub num_global_key_value_heads: Option<usize>,
    pub head_dim: usize,
    pub global_head_dim: usize,
    pub sliding_window: usize,
    pub layer_types: Vec<String>,
    #[serde(default)]
    pub hidden_size_per_layer_input: usize,
    #[serde(default)]
    pub num_kv_shared_layers: usize,
    #[serde(default)]
    pub num_experts: Option<usize>,
}

/// What the coordinator needs from the unsliced checkpoint configuration.
pub struct CheckpointSummary {
    pub vocab_size: usize,
    pub eos: Vec<i64>,
    /// Sliding window in tokens of cache class 0, or 0 when every class is
    /// full attention.
    pub sliding_window: usize,
}

pub fn checkpoint_summary(
    manifest: &PipelineManifest,
    config_bytes: &[u8],
) -> Result<CheckpointSummary, String> {
    match manifest.stage_architecture()? {
        StageArchitecture::Gemma4 => {
            let checkpoint: Checkpoint =
                serde_json::from_slice(config_bytes).map_err(|e| e.to_string())?;
            Ok(CheckpointSummary {
                eos: checkpoint.eos_tokens()?,
                vocab_size: checkpoint.text_config.vocab_size,
                sliding_window: checkpoint.text_config.sliding_window,
            })
        }
        StageArchitecture::MiniMaxM3 => {
            let checkpoint = MiniMaxM3Checkpoint::parse(config_bytes)?;
            Ok(CheckpointSummary {
                eos: checkpoint.eos_tokens()?,
                vocab_size: checkpoint.text_config.vocab_size,
                sliding_window: 0,
            })
        }
        StageArchitecture::GlmMoeDsa | StageArchitecture::Glm5Next => {
            let checkpoint = GlmCheckpoint::parse(config_bytes)?;
            Ok(CheckpointSummary {
                eos: checkpoint.eos_tokens()?,
                vocab_size: checkpoint.vocab_size,
                sliding_window: 0,
            })
        }
    }
}

#[derive(Debug, Deserialize)]
struct MiniMaxM3Checkpoint {
    text_config: MiniMaxM3TextConfig,
    /// The exporter copies `generation_config.json`'s stop tokens here.
    eos_token_id: Option<EosTokenIds>,
}

#[derive(Debug, Deserialize)]
struct MiniMaxM3TextConfig {
    hidden_size: usize,
    vocab_size: usize,
    num_hidden_layers: usize,
    sparse_attention_config: MiniMaxM3SparseConfig,
}

#[derive(Debug, Deserialize)]
struct MiniMaxM3SparseConfig {
    sparse_attention_freq: Vec<u8>,
}

impl MiniMaxM3Checkpoint {
    fn parse(config_bytes: &[u8]) -> Result<Self, String> {
        let checkpoint: Self = serde_json::from_slice(config_bytes).map_err(|e| e.to_string())?;
        let text = &checkpoint.text_config;
        let freq = &text.sparse_attention_config.sparse_attention_freq;
        if freq.len() != text.num_hidden_layers || freq.iter().any(|&sparse| sparse != 1) {
            return Err("MiniMax-M3 pipeline stages require MSA on every layer (M3.1)".into());
        }
        Ok(checkpoint)
    }

    fn eos_tokens(&self) -> Result<Vec<i64>, String> {
        let ids = match self
            .eos_token_id
            .as_ref()
            .ok_or("checkpoint has no EOS token IDs")?
        {
            EosTokenIds::One(id) => vec![*id],
            EosTokenIds::Many(ids) => ids.clone(),
        };
        if ids.is_empty()
            || ids.iter().any(|&id| {
                id < 0 || usize::try_from(id).map_or(true, |id| id >= self.text_config.vocab_size)
            })
        {
            return Err("checkpoint EOS token IDs exceed vocabulary".into());
        }
        Ok(ids)
    }
}

/// The registry entry whose input contract every M3.1 TP1 stage graph keeps.
pub(crate) const MINIMAX_M3_1_REGISTRY_ID: &str = "modular/MiniMax-M3.1-preview-tp";

/// The registry entry whose vision tower a first M3.1 stage runs: M3.1's
/// encoder verified on one device, as a stage has.
const MINIMAX_M3_1_VISION_REGISTRY_ID: &str = "modular/MiniMax-M3.1-preview-6L";

/// The registry parameters whose vision tower, placeholder tokens and media
/// profile a first M3.1 stage serves images with.
///
/// # Errors
/// Returns an error when the vision registry entry is missing.
#[expect(
    clippy::disallowed_methods,
    reason = "the pipeline-stage boot still reads the model registry"
)]
pub fn stage_vision() -> Result<ModelParams, String> {
    engine_core::model_registry::params_for_id(MINIMAX_M3_1_VISION_REGISTRY_ID)
        .ok_or_else(|| "the MiniMax-M3.1 vision registry entry is missing".into())
}

/// The vision term every stage's dKV share folds for the encoder at
/// `vision_mef`, a bare MEF or an artifact's vision graph, whose tower loads
/// from `weights`: the identity the first stage's load captures, read here
/// without loading it. The shards are verified as that load verifies them on
/// a boot whose tier attaches.
///
/// Returns `Ok(None)` when the contract refuses the term. The stages then
/// serve without their tiers, as a complete engine skips its own.
///
/// # Errors
/// An unusable or stale sidecar, which the first stage's load refuses too.
pub fn stage_vision_checkpoint(
    vision_mef: &Path,
    weights: &Path,
) -> Result<Option<String>, String> {
    #[cfg(feature = "dkv")]
    {
        let path = vision_mef.to_str().ok_or("vision MEF path is not UTF8")?;
        let identity = engine_rt::vision_weights::vision_encoder_identity(path, weights, true)?;
        match crate::vision_term(&identity) {
            Ok(term) => Ok(Some(term)),
            Err(reason) => {
                tracing::warn!(
                    %reason,
                    "the vision encoder's identity is refused; every stage serves without its dKV \
                     tier"
                );
                Ok(None)
            }
        }
    }
    #[cfg(not(feature = "dkv"))]
    {
        let _ = (vision_mef, weights);
        Ok(None)
    }
}

/// What a pipeline's first stage encodes images with (`--vision-mef-path`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StageVisionSource<'a> {
    /// A bare `gen_mef --vision-only` MEF of M3.1's registry tower.
    Mef(&'a Path),
    /// A `max export` artifact of GLM-5.3-Flash, whose vision graph, plan
    /// and weight naming the stage loads ([`StageArtifactVision`]).
    Artifact(&'a Path),
}

/// What the first stage of `manifest`'s pipeline encodes images with when
/// `--vision-mef-path` names `path`: a bare MEF for M3.1, an artifact for
/// GLM-5.3-Flash.
///
/// # Errors
/// Another architecture, a GLM-5.3-Flash path that is not an artifact, or a
/// first stage that speculates.
pub fn stage_vision_source<'a>(
    manifest: &PipelineManifest,
    path: &'a Path,
) -> Result<StageVisionSource<'a>, String> {
    let source = match manifest.stage_architecture()? {
        StageArchitecture::MiniMaxM3 => StageVisionSource::Mef(path),
        StageArchitecture::Glm5Next if PipelineArtifact::is_artifact_path(path) => {
            StageVisionSource::Artifact(path)
        }
        StageArchitecture::Glm5Next => {
            return Err(format!(
                "--vision-mef-path {} is not a pipeline artifact: a GLM-5.3-Flash pipeline's \
                 first stage loads the vision graph of a `max export` artifact (.m) of its \
                 checkpoint",
                path.display()
            ));
        }
        StageArchitecture::Gemma4 | StageArchitecture::GlmMoeDsa => {
            return Err(
                "--vision-mef-path serves only MiniMax-M3.1 and GLM-5.3-Flash pipelines".into(),
            );
        }
    };
    if manifest.dspark_draft_stage() == Some(0) || manifest.stages[0].speculation.is_some() {
        return Err("a pipeline's first stage cannot both speculate and encode images".into());
    }
    Ok(source)
}

/// The vision source `bootstrap`'s stage encodes images with: only a first
/// stage, the one that embeds tokens, can.
fn stage_vision_mef<'a>(
    bootstrap: &'a Bootstrap,
    manifest: &PipelineManifest,
) -> Result<Option<StageVisionSource<'a>>, String> {
    let Some(path) = bootstrap.vision_mef_path.as_deref() else {
        return Ok(None);
    };
    if bootstrap.stage_id != 0 {
        return Err("only a pipeline's first stage loads the vision MEF".into());
    }
    stage_vision_source(manifest, path).map(Some)
}

/// A `max export` artifact's vision graph, as a GLM-5.3-Flash pipeline's
/// first stage serves it: the graph's MEF, its plan, and the artifact's
/// weight entry naming the checkpoint's weights in it. The artifact's other
/// graphs stay unread, so a DP8/EP8 decoder's export serves, its vision graph
/// built for one device.
pub struct StageArtifactVision {
    pub artifact: PipelineArtifact,
    /// The vision graph's MEF.
    pub mef: String,
    pub plan: Arc<VisionPlan>,
    pub naming: WeightTransform,
}

impl StageArtifactVision {
    /// Loads the artifact at `path`, whose vision graph must run on one device
    /// and emit rows of the stages' `hidden` width. Hashes every file the
    /// artifact lists, once per process, so call it off any async worker.
    ///
    /// # Errors
    /// An artifact that does not load, has no vision graph, a vision graph
    /// that names no inputs, runs on several devices or emits rows of another
    /// width, or no weight entry for it.
    pub fn load(path: &Path, hidden: usize) -> Result<Self, String> {
        let artifact = PipelineArtifact::load(path)?;
        let refuse = |e: &str| format!("{}: {e}", artifact.dir.display());
        let graph = artifact
            .graph(GraphRole::Vision)
            .ok_or_else(|| refuse("the artifact has no vision graph"))?;
        let mef = graph.path()?;
        let plan = VisionPlan::for_artifact(&artifact)?
            .ok_or_else(|| refuse("its vision graph names no inputs; re-export it"))?;
        // A plan holds one embeddings output per device the graph runs on.
        check_stage_vision(graph.outputs.len(), plan.embedding_width(), hidden)
            .map_err(|e| refuse(&e))?;
        let naming = artifact
            .weight_naming
            .transform(GraphRole::Vision, CheckpointRole::Target)
            .ok_or_else(|| {
                refuse("it records no weight entry naming the vision graph's checkpoint weights")
            })?
            .clone();
        Ok(Self {
            artifact,
            mef,
            plan: Arc::new(plan),
            naming,
        })
    }
}

/// Refuses a vision graph a first stage cannot run: one built for several
/// `devices`, as a tensor-parallel export builds it, since a stage has one,
/// or one whose rows are not `hidden` wide, the width stage 0 merges into its
/// embeddings.
fn check_stage_vision(devices: usize, width: Option<usize>, hidden: usize) -> Result<(), String> {
    if devices != 1 {
        return Err(format!(
            "its vision graph runs on {devices} devices, but a pipeline stage serves a \
             one-device vision graph, as a data-parallel export builds it"
        ));
    }
    if width != Some(hidden) {
        return Err(format!(
            "its vision graph emits rows of width {width:?}, but the pipeline's stages take \
             rows of width {hidden}"
        ));
    }
    Ok(())
}

/// Every stage keeps the unsplit TP1 graph's inputs. A later stage takes the
/// previous stage's BF16 hidden states after them.
pub fn stage_model(
    manifest: &PipelineManifest,
    stage_id: usize,
    config_bytes: &[u8],
) -> Result<ModelParams, String> {
    let mut model = match manifest.stage_architecture()? {
        StageArchitecture::Gemma4 => gemma4_stage_model(manifest, stage_id, config_bytes),
        StageArchitecture::MiniMaxM3 => minimax_m3_stage_model(manifest, stage_id, config_bytes),
        StageArchitecture::GlmMoeDsa => Err(
            "GLM-5.3 has no registry entry, so its manifest pipeline has no stage model; \
             serve the stages from their `max export` pipeline artifact with \
             `engine-cli pipeline --model` instead"
                .into(),
        ),
        StageArchitecture::Glm5Next => glm5_next_stage_model(manifest, stage_id, config_bytes),
    }?;
    let stage = manifest
        .stages
        .get(stage_id)
        .ok_or("stage ID outside manifest")?;
    model
        .input_slots
        .extra_inputs
        .extend(stage.boundary_inputs.iter().map(|_| ExtraInputSpec {
            name: "pipeline_stage_value",
            kind: ExtraInputKind::PipelineStageValue,
        }));
    Ok(model)
}

/// An M3.1 stage keeps both KV groups (MSA and index-K), sized to the
/// stage's layers in one allocation class.
#[expect(
    clippy::disallowed_methods,
    reason = "the pipeline-stage boot still reads the model registry"
)]
fn minimax_m3_stage_model(
    manifest: &PipelineManifest,
    stage_id: usize,
    config_bytes: &[u8],
) -> Result<ModelParams, String> {
    let checkpoint = MiniMaxM3Checkpoint::parse(config_bytes)?;
    let eos = checkpoint.eos_tokens()?;
    let text = &checkpoint.text_config;
    manifest.validate_checkpoint(
        config_bytes,
        &vec!["sparse_attention".to_string(); text.num_hidden_layers],
    )?;
    let stage = manifest
        .stages
        .get(stage_id)
        .ok_or("stage ID outside manifest")?;
    let mut model = engine_core::model_registry::params_for_id(MINIMAX_M3_1_REGISTRY_ID)
        .ok_or("MiniMax-M3.1 registry entry is missing")?;
    if text.hidden_size != manifest.hidden_size
        || text.hidden_size != model.hidden_size
        || text.num_hidden_layers != manifest.num_layers
        || text.vocab_size != model.vocab_size
        || model.kv_cache_configs.len() != 2
        || model.page_size != manifest.page_size
    {
        return Err("checkpoint is incompatible with the MiniMax-M3.1 PP contract".into());
    }
    let layers = stage.layer_end - stage.layer_start;
    for group in &mut model.kv_cache_configs {
        group.num_layers = layers;
        group.validate().map_err(|e| e.to_string())?;
    }
    super::artifacts::apply_manifest_kv_format(&mut model, manifest)?;
    if manifest.dspark_draft_stage() == Some(stage_id) {
        let draft = manifest
            .dspark_draft
            .as_ref()
            .expect("a draft stage implies a draft");
        append_dspark_draft_group(&mut model, draft)?;
    }
    model.name = "minimax-m3.1-pipeline-stage".into();
    model.vision = None;
    model.vision_device_policy = engine_core::VisionDevicePolicy::default();
    model.tp_servable = false;
    model.ep_servable = false;
    model.weight_adaptation = WeightAdaptation::MiniMaxM3 {
        num_hidden_layers: text.num_hidden_layers,
    };
    model.eos_token_ids = smallvec::SmallVec::from_vec(eos);
    Ok(model)
}

/// A GLM-5.3-Flash stage keeps the NVFP4 entry's three paged groups and its
/// state pool, each sized to the stage's padded slots
/// ([`PipelineManifest::stage_class_slots`]): the sparse class for the MLA
/// latent, the indexer keys and scales and the k-pool tail ring, the KDA
/// class for the conv window and recurrent state. A self-drafting last
/// stage's MTP layer is the sparse class's last slot, so no draft group is
/// appended. The input map is the entry's without the expert-parallel tail
/// a one-GPU stage does not run.
#[expect(
    clippy::disallowed_methods,
    reason = "the pipeline-stage boot still reads the model registry"
)]
fn glm5_next_stage_model(
    manifest: &PipelineManifest,
    stage_id: usize,
    config_bytes: &[u8],
) -> Result<ModelParams, String> {
    let checkpoint = GlmCheckpoint::parse(config_bytes)?;
    let eos = checkpoint.eos_tokens()?;
    // gen_mef_pp derived the manifest's layer families from this config with
    // MAX's `resolve_layer_types`, and the digest pins the config.
    manifest.validate_config(config_bytes)?;
    let mut model = engine_core::model_registry::params_for_id(
        engine_core::model_registry::GLM_5_3_FLASH_PIPELINE_STAGE_ENTRY,
    )
    .ok_or("GLM-5.3-Flash registry entry is missing")?;
    if checkpoint.hidden_size != manifest.hidden_size
        || checkpoint.hidden_size != model.hidden_size
        || checkpoint.num_hidden_layers != manifest.num_layers
        || checkpoint.vocab_size != model.vocab_size
        || model.page_size != manifest.page_size
        || model.kv_cache_configs.len() != manifest.leaf_classes()?.len()
    {
        return Err("checkpoint is incompatible with the GLM-5.3-Flash PP contract".into());
    }
    super::artifacts::apply_manifest_kv_format(&mut model, manifest)?;
    let slots = manifest.stage_class_slots(stage_id)?;
    let [kda, sparse] = slots[..] else {
        return Err("GLM-5.3-Flash stages hold two layer classes".into());
    };
    for group in &mut model.kv_cache_configs {
        group.num_layers = sparse;
        group.validate().map_err(|e| e.to_string())?;
    }
    let pool = model
        .state_pool
        .as_mut()
        .ok_or("the GLM-5.3-Flash entry declares no state pool")?;
    pool.num_layers = kda;
    if let Some(tail) = pool.tail.as_mut() {
        tail.num_layers = sparse;
    }
    // The export sizes the verify ring to the draft window, as the complete
    // engine's `--num-speculative-tokens` does; every stage's pool holds the
    // ring leaf, which only the self-drafting last stage's graph reads.
    if let Some(spec) = manifest.speculation() {
        pool.ring = pool
            .ring
            .map(|ring| ring.fitted_to_window(spec.draft_tokens + 1));
    }
    // The slot map carries the pools' layer counts, which the input map
    // checks against the leaves: rebuilt at the entry's base slot.
    let base = model
        .input_slots
        .state_pool
        .as_ref()
        .ok_or("the GLM-5.3-Flash entry declares no state pool slots")?
        .slot_idx;
    model.input_slots.state_pool = Some(
        engine_core::StatePoolSlots::pooled_with_tail_from_devices(base, kda, sparse, 1),
    );
    model.input_slots.extra_inputs.clear();
    model.input_slots.validate().map_err(|e| e.to_string())?;
    model.name = engine_core::model_registry::GLM_5_3_FLASH_PIPELINE_STAGE.into();
    model.tp_servable = false;
    model.ep_servable = false;
    model.eos_token_ids = smallvec::SmallVec::from_vec(eos);
    Ok(model)
}

#[derive(Debug, Deserialize)]
struct GlmCheckpoint {
    hidden_size: usize,
    vocab_size: usize,
    num_hidden_layers: usize,
    eos_token_id: Option<EosTokenIds>,
}

impl GlmCheckpoint {
    fn parse(config_bytes: &[u8]) -> Result<Self, String> {
        let value: serde_json::Value =
            serde_json::from_slice(config_bytes).map_err(|e| e.to_string())?;
        let text = value
            .get("text_config")
            .filter(|text| text.is_object())
            .cloned()
            .unwrap_or(value);
        serde_json::from_value(text).map_err(|e| e.to_string())
    }

    fn eos_tokens(&self) -> Result<Vec<i64>, String> {
        let ids = match self
            .eos_token_id
            .as_ref()
            .ok_or("checkpoint has no EOS token IDs")?
        {
            EosTokenIds::One(id) => vec![*id],
            EosTokenIds::Many(ids) => ids.clone(),
        };
        if ids.is_empty()
            || ids
                .iter()
                .any(|&id| id < 0 || usize::try_from(id).map_or(true, |id| id >= self.vocab_size))
        {
            return Err("checkpoint EOS token IDs exceed vocabulary".into());
        }
        Ok(ids)
    }
}

/// The last stage of a manifest with a `DSpark` draft writes the draft's
/// cache: one more KV group after the target's, whose record the stage graph
/// declares after theirs. It is a window leaf, since the draft attends over
/// its window alone, so the stage keeps and exports only that much of it.
fn append_dspark_draft_group(model: &mut ModelParams, draft: &DsparkDraft) -> Result<(), String> {
    if model
        .kv_cache_configs
        .iter()
        .any(|kv| kv.quant == engine_core::KvQuant::Scales)
    {
        return Err("a DSpark draft over a packed NVFP4 KV cache is not supported".into());
    }
    model.kv_cache_configs.push(dspark_draft_group(draft)?);
    let slots = &mut model.input_slots;
    let last = slots.kv_cache_group_start.len() - 1;
    let start = slots.kv_cache_group_start[last] + slots.group_width(last);
    slots.kv_cache_group_start.push(start);
    slots.validate().map_err(|e| e.to_string())
}

/// The `DSpark` draft's KV group as the pipeline holds and ships it: a window
/// leaf of the draft's geometry, pinned BF16, outside the prefix cache (a hit
/// must never wait on the draft's context, which matters only near the
/// prompt's end).
///
/// # Errors
/// A draft geometry the group refuses.
pub(crate) fn dspark_draft_group(draft: &DsparkDraft) -> Result<KVCacheConfig, String> {
    let group = KVCacheConfig {
        num_layers: draft.num_layers,
        num_kv_heads: draft.num_kv_heads,
        head_dim: draft.head_dim,
        dtype: engine_core::Dtype::Bfloat16,
        dtype_pinned: true,
        storage: KvStorage::window(draft.window).with_caching(PageCaching::Uncached),
        ..KVCacheConfig::default()
    };
    group.validate().map_err(|e| e.to_string())?;
    Ok(group)
}

fn gemma4_stage_model(
    manifest: &PipelineManifest,
    stage_id: usize,
    config_bytes: &[u8],
) -> Result<ModelParams, String> {
    let checkpoint: Checkpoint = serde_json::from_slice(config_bytes).map_err(|e| e.to_string())?;
    let eos = checkpoint.eos_tokens()?;
    let text = checkpoint.text_config;
    manifest.validate_checkpoint(config_bytes, &text.layer_types)?;
    if text.hidden_size != manifest.hidden_size
        || text.num_hidden_layers != manifest.num_layers
        || text.hidden_size_per_layer_input != 0
        || text.num_kv_shared_layers != 0
        || text.num_experts.unwrap_or(0) != 0
        || text.vocab_size == 0
        || text.sliding_window == 0
    {
        return Err("checkpoint is incompatible with the initial dense text PP contract".into());
    }
    let layers = manifest.stage_cache_layers(stage_id)?;
    let counts: Vec<_> = (0..2)
        .map(|class| layers.iter().filter(|m| m.cache_class == class).count())
        .collect();
    if counts.contains(&0) {
        return Err("initial Gemma stages must own both sliding and full layers".into());
    }
    let dtype = super::artifacts::manifest_kv_dtype(manifest)?;
    let groups = [
        KVCacheConfig {
            num_layers: counts[0],
            num_kv_heads: text.num_key_value_heads,
            head_dim: text.head_dim,
            dtype,
            storage: KvStorage::window(text.sliding_window),
            ..KVCacheConfig::default()
        },
        KVCacheConfig {
            num_layers: counts[1],
            num_kv_heads: text
                .num_global_key_value_heads
                .unwrap_or(text.num_key_value_heads),
            head_dim: text.global_head_dim,
            dtype,
            ..KVCacheConfig::default()
        },
    ];
    for group in &groups {
        group.validate().map_err(|e| e.to_string())?;
    }
    // A stage reads the checkpoint as the unsplit model does, but serves text
    // only, with its own cache classes: sliding in class 0, full in class 1.
    // gen_mef_pp's stage graphs keep the unsplit graph-API model's inputs and
    // weight names, for BF16 and NVFP4 weights alike.
    Ok(ModelParams {
        name: "gemma4-pipeline-stage".into(),
        hidden_size: text.hidden_size,
        vocab_size: text.vocab_size,
        page_size: manifest.page_size,
        kv_cache_configs: groups.into_iter().collect(),
        input_slots: InputSlotMap {
            tokens: 0,
            return_n_logits: 1,
            row_offsets: 2,
            image_embeddings: 3,
            image_token_indices: 4,
            signal_buffer: 5,
            kv_cache_group_start: smallvec::smallvec![6, 13],
            ..InputSlotMap::default()
        },
        weight_adaptation: WeightAdaptation::Standard,
        weight_name_prefixes: smallvec::smallvec![
            "model.language_model.".to_string(),
            "model.vision_tower.".to_string(),
            "model.".to_string(),
        ],
        weight_name_replacements: smallvec::smallvec![(".linear.".to_string(), ".".to_string())],
        eos_token_ids: smallvec::SmallVec::from_vec(eos),
        mtp_drafter: engine_core::model_registry::MtpDrafter::Generic,
        // Mixed verify across pipeline stages is not checked end to end.
        spec_mixed_verify: &[],
        ..ModelParams::default()
    })
}

/// A stage's own graph, with on the last stage the sampler its rows draw from.
#[allow(clippy::too_many_arguments)]
fn plain_stage_executor(
    sampler_mef: Option<&Path>,
    config: &Config,
    model: &ModelParams,
    manifest: &PipelineManifest,
    rt: &mut RuntimeBridge,
    kv: &UnifiedKv,
    kind: PipelineStageKind,
    tail: bool,
) -> Result<PipelineStageExecutor, String> {
    let sampler: Option<Box<dyn Sampler>> = match (sampler_mef, tail) {
        (_, false) => None,
        (None, true) => Some(Box::new(engine_rt::ArgmaxSampler::new(
            model.vocab_size,
            model.sampleable_vocab(),
        ))),
        (Some(path), true) => {
            let sampler = engine_rt::GPUSampler::new(
                model.vocab_size,
                model.sampleable_vocab(),
                manifest.max_rows,
                rt,
                path.to_str().ok_or("sampler MEF path is not UTF8")?,
                &engine_core::config::SamplerConfig::default(),
                engine_rt::sampler::SamplerPlacement::Device,
                None,
            );
            if let Some(refusal) = tail_sampler_refusal(model, sampler.bitmask_capable()) {
                return Err(format!("sampler MEF refused: {refusal}"));
            }
            Some(Box::new(sampler))
        }
    };
    let stage_model = rt.take_pipeline_stage_model()?;
    let boundary = boundary_shapes(manifest)?;
    PipelineStageExecutor::new(config, model, rt, kv, kind, stage_model, sampler, boundary)
}

/// The tensors every cut of `manifest` carries, in boundary order.
fn boundary_shapes(manifest: &PipelineManifest) -> Result<Vec<BoundaryTensorShape>, String> {
    manifest
        .boundary_tensors()
        .iter()
        .map(
            |tensor| match (Dtype::from_max_name(&tensor.dtype), tensor.shape.as_slice()) {
                (Some(dtype), &[_, width]) => Ok(BoundaryTensorShape { width, dtype }),
                _ => Err(format!(
                    "boundary tensor {} is not a [tokens, width] tensor",
                    tensor.name
                )),
            },
        )
        .collect()
}

/// Rejects a stage MEF whose input count differs from the slot map Mach wires
/// it with, as when a model's graph inputs change without the registry's.
fn check_stage_inputs(input_spec: &serde_json::Value, slots: &InputSlotMap) -> Result<(), String> {
    let exported = input_spec
        .get("inputs")
        .and_then(serde_json::Value::as_array)
        .map(Vec::len);
    let wired = slots.total_slots(1);
    if exported.is_none() || exported != wired {
        return Err(format!(
            "stage MEF takes {exported:?} inputs but Mach wires {wired:?}; re-export the stage"
        ));
    }
    Ok(())
}

/// Widens the slot map from the sidecar's record declaration, then checks the
/// count against it: a re-exported stage boots and an older one keeps its
/// layout.
fn wire_stage_inputs(input_spec: &[u8], slots: &InputSlotMap) -> Result<InputSlotMap, String> {
    let sidecar: serde_json::Value =
        serde_json::from_slice(input_spec).map_err(|e| e.to_string())?;
    let widened = engine_core::mixed_step_split::slot_map_for_sidecar(slots, &sidecar);
    check_stage_inputs(&sidecar, &widened)?;
    Ok(widened)
}

/// Writes only after the complete JSON has reached disk, so peers never read partial files.
pub fn write_json(path: &Path, value: &impl Serialize) -> Result<(), String> {
    let temporary = path.with_extension(format!("{}.tmp", std::process::id()));
    fs::write(
        &temporary,
        serde_json::to_vec(value).map_err(|e| e.to_string())?,
    )
    .map_err(|e| e.to_string())?;
    fs::rename(temporary, path).map_err(|e| e.to_string())
}

/// Loads `bootstrap`'s stage. `media` carries the coordinator's images to a
/// first stage loaded with a vision MEF, which runs in the coordinator's
/// process; every other stage takes `None`. A first stage that exports
/// publishes its export's NIXL fabric to `export_fabric`.
pub fn load_stage(
    bootstrap: &Bootstrap,
    media: Option<Arc<PipelineMedia>>,
    export_fabric: Option<&ExportFabric>,
) -> Result<(WorkerConfig, TieredStage<PipelineStageRunner>), String> {
    super::tier_and_export_refusal(
        bootstrap.disagg_export,
        bootstrap.dkv_endpoint.as_deref(),
        bootstrap.prefix_caching,
        bootstrap.host_tier.is_some(),
    )?;
    let StageSource::Manifest(manifest_path) = &bootstrap.source else {
        return Err("a stage of a pipeline artifact boots through the artifact path".into());
    };
    let (manifest, hash) = PipelineManifest::load_stage(manifest_path, bootstrap.stage_id)?;
    if bootstrap.manifest_sha256 != hash {
        return Err("bootstrap manifest digest mismatch".into());
    }
    let root = manifest_path.parent().ok_or("manifest parent missing")?;
    let mut model = stage_model(
        &manifest,
        bootstrap.stage_id,
        &fs::read(root.join(&manifest.checkpoint_config.path)).map_err(|e| e.to_string())?,
    )?;
    let vision_source = stage_vision_mef(bootstrap, &manifest)?;
    if vision_source.is_some() != media.is_some() {
        return Err(
            "a pipeline's first stage reads the coordinator's images exactly when it loads a \
             vision MEF"
                .into(),
        );
    }
    // M3.1 serves its registry's tower from a bare MEF. A GLM-5.3-Flash
    // stage serves the artifact's planned vision graph, which needs no
    // family encoder, so its model keeps no vision entry.
    let artifact_vision = match vision_source {
        Some(StageVisionSource::Artifact(path)) => {
            Some(StageArtifactVision::load(path, manifest.hidden_size)?)
        }
        _ => None,
    };
    let vision_mef = match (vision_source, &artifact_vision) {
        (Some(StageVisionSource::Mef(path)), _) => {
            let vision = stage_vision()?;
            model.vision_family = vision.vision_family;
            model.vision = vision.vision;
            model.vision_device_policy = vision.vision_device_policy;
            Some(path.to_str().ok_or("vision MEF path is not UTF8")?)
        }
        (_, Some(vision)) => Some(vision.mef.as_str()),
        _ => None,
    };
    let stage = &manifest.stages[bootstrap.stage_id];
    let mef = root.join(&stage.mef.path);
    if root.join(&stage.weight_contract.path)
        != weight_contract_path(mef.to_str().ok_or("MEF path is not UTF8")?)
    {
        return Err("manifest weight contract path must match the MEF sidecar".into());
    }
    if root.join(&stage.inputs.path) != mef.with_extension("input-spec.json") {
        return Err("manifest input spec path must match the MEF sidecar".into());
    }
    let speculation = stage.speculation.as_ref();
    if speculation.is_none() {
        // Later consumers wire `model.input_slots`, so they get the widened
        // layout; a speculating stage's own loader checks its fused graph.
        let stage_sidecar = fs::read(root.join(&stage.inputs.path)).map_err(|e| e.to_string())?;
        model.input_slots = wire_stage_inputs(&stage_sidecar, &model.input_slots)?;
    }
    let sampler_mef = stage
        .sampler_mef
        .as_ref()
        .filter(|_| !bootstrap.no_sampler)
        .map(|artifact| root.join(&artifact.path));
    let draft_weights = speculation
        .map(|spec| draft_checkpoint(&root.join(&spec.draft_weights.path), spec))
        .transpose()?;
    // The runtime checks the adapted weights against the MEF's contract.
    let (weights_path, draft_path) = checkpoint_weights(
        &manifest,
        bootstrap.stage_id,
        &root.join(&stage.weights.path),
        bootstrap.weights_path.as_deref(),
    )?;
    let pipeline_draft_weights = match (draft_path, &manifest.dspark_draft) {
        (Some(path), Some(draft)) => Some(engine_core::PipelineDraftWeights {
            path: path.to_str().ok_or("draft weight path is not UTF8")?.into(),
            num_layers: draft.num_layers,
        }),
        _ => None,
    };
    let config = Config {
        model_path: mef.to_str().ok_or("MEF path is not UTF8")?.into(),
        weights_path: weights_path
            .to_str()
            .ok_or("weight path is not UTF8")?
            .into(),
        pipeline_draft_weights,
        max_batch_size: manifest.max_rows,
        max_seq_len: manifest.max_context,
        ring_prefill_width: manifest.max_tokens,
        vision_mef_path: vision_mef.unwrap_or_default().into(),
        // Each image row is one of a ticket's tokens, so a ticket's rows are
        // bounded by its token budget.
        max_image_embedding_rows: if vision_mef.is_some() {
            manifest.max_tokens
        } else {
            0
        },
        // The stage agreement refuses an embedding leaf, so a stage never declares one.
        device_vision_cache: false,
        device_ordinals: vec![0],
        enable_graph_capture: false,
        enable_prefix_caching: false,
        device_memory_utilization: bootstrap.device_memory_utilization,
        kv_jenga_max_padding_fraction: bootstrap.kv_jenga_max_padding_fraction,
        vision_encoder_reserve_bytes: bootstrap.vision_encoder_reserve_bytes,
        // Spec-only, so the runtime loads no base graph: the stage loads its
        // fused graph below, before the pool is sized.
        spec: speculation.zip(draft_weights.as_ref()).map_or_else(
            SpecDecodeConfig::default,
            |(spec, draft)| SpecDecodeConfig {
                enabled: true,
                k: spec.draft_tokens,
                algorithm: SpecAlgorithm::Mtp,
                spec_mef_path: mef.to_string_lossy().into_owned(),
                spec_model_path: draft.to_string_lossy().into_owned(),
                // A stage drafts at one width: it never verifies, so it has
                // no acceptance to adapt to.
                adaptive_widths: None,
                // A fused graph over a state pool records its verify window
                // in the pool's ring, a scratch leaf only this stage holds:
                // the agreement lets the last stage append it.
                ring_rollback: model
                    .state_pool
                    .as_ref()
                    .is_some_and(|pool| pool.ring.is_some()),
            },
        ),
        ..Config::default()
    };
    engine_core::nvtx::set_enabled(true);
    let mut rt = RuntimeBridge::new();
    rt.initialize(&config, &model);
    // Before the pool is sized, so the free memory it reads already holds
    // the tower's weights; the budget then reserves its activations.
    let encoder = match &artifact_vision {
        Some(vision) => Some(engine_rt::load_artifact_vision_encoder(
            &mut rt,
            &config,
            &vision.plan,
            &vision.naming,
        )),
        None => vision_mef
            .is_some()
            .then(|| engine_rt::load_vision_encoder(&mut rt, &config, &model, None)),
    };
    let mut spec_stage = speculation
        .zip(draft_weights.as_ref())
        .map(|(spec, draft)| {
            PipelineSpecStage::load(
                &mut rt,
                &model,
                &config,
                draft.to_str().ok_or("draft weight path is not UTF8")?,
                spec.draft_tokens,
                boundary_shapes(&manifest)?,
            )
        })
        .transpose()?;
    // The boundary activation buffers (a receive slot per window slot, and the
    // send source, for every boundary tensor) come out of the budget before
    // the pool does.
    let row_bytes: usize = boundary_shapes(&manifest)?
        .iter()
        .map(|shape| shape.width * shape.dtype.size_bytes())
        .sum();
    let activation_bytes = manifest
        .max_tokens
        .checked_mul(row_bytes)
        .and_then(|n| n.checked_mul(2 * bootstrap.window))
        .ok_or("activation reservation overflow")?;
    let num_stages = manifest.stages.len();
    let kind = PipelineStageKind::of(bootstrap.stage_id, num_stages);
    // Every stage measures its forward on a stand-in cache, as a complete
    // engine does, and sizes its pool from the measurement; a runtime that
    // reports no allocation statistics cannot, and is refused.
    if let Some(why) = memory_probe::unmeasurable(&rt, 1) {
        return Err(format!("stage {}: {why}", bootstrap.stage_id));
    }
    let measured = measure_stage(
        &mut rt,
        &config,
        &model,
        &manifest,
        sampler_mef.as_deref(),
        kind,
        activation_bytes,
        spec_stage.as_mut(),
    )?;
    let pool_bytes = measured.pool_bytes;
    // The stage plans on its own bytes; the stages then agree on the ratios and
    // the smallest M (design 3.15) before anything is allocated.
    let own = engine_kv::UnifiedKvCache::new(&config, &model, pool_bytes, rt.gpu_sm_count())
        .map_err(|e| format!("stage {}: {e}", bootstrap.stage_id))?;
    let (proposal, agreed, huge_bytes) = agree_stage_plan(bootstrap, own.plan())?;
    drop(own);
    // The stage-mode cache: its own bytes at the agreed H and exactly the
    // agreed M, and no admission: the coordinator owns page ids.
    let cache = engine_kv::UnifiedKvCache::new_agreed(
        &config,
        &model,
        pool_bytes,
        Some(huge_bytes),
        agreed.huge_pages,
        rt.gpu_sm_count(),
    )
    .map_err(|e| format!("stage {}: {e}", bootstrap.stage_id))?;
    if cache.pads() {
        engine_core::config::require_page_stride_honored(
            mef.to_str().ok_or("MEF path is not UTF8")?,
        )?;
    }
    // The stage moves its executor's inputs from the stand-in to the agreed
    // arena, then frees the stand-in's. A speculating stage's adapter wires
    // its KV views afresh each step from the handle, which reads the agreed
    // cache from here on.
    rt.synchronize_devices();
    // The executor's `page_stride` inputs were written from the stand-in's
    // leaves and are not rewired, so the agreed cache, planned on its own
    // rather than sized from the stand-in, must pad every group's pages to
    // the same stride.
    let strides =
        |kv: &UnifiedKv| -> Vec<i64> { (0..kv.n_groups()).map(|g| kv.page_stride(g)).collect() };
    let kv = measured.kv;
    let stand_in_strides = strides(&kv);
    kv.size(&mut rt, cache.clone())?;
    check_agreed_strides(bootstrap.stage_id, &stand_in_strides, &strides(&kv))?;
    let mut executor = measured.executor;
    if let Some(executor) = executor.as_mut() {
        executor.rewire_kv(&mut rt);
    }
    // SAFETY: the device is idle, the executor rewired every input it wired
    // from a stand-in view, a speculating stage's adapter keeps none, nothing
    // was captured, and no other handle to the stand-in reads its arena again.
    unsafe { kv.release_stand_in() }?;
    // The stage holds only the ledger's margin for what comes up after its
    // pool was sized: the dKV tier, the export fabric and the NCCL channels
    // (NIXL, UCX and NCCL allocate outside MLRT).
    let before_bring_up = stage_device(&rt);
    tracing::info!(
        stage = bootstrap.stage_id,
        agreed_huge_pages = agreed.huge_pages,
        own_huge_pages = proposal.huge_pages,
        realized_huge_pages = cache.plan().huge_pages,
        realized_arena_bytes = cache.arena_layout().total_bytes,
        leaf_ratios = ?agreed.leaves.iter().map(|l| l.ratio).collect::<Vec<_>>(),
        pool_gib = pool_bytes as f64 / f64::from(1u32 << 30),
        "pipeline stage KV pool allocated at the agreed M"
    );
    let identity = StageIdentity::Manifest {
        manifest: &manifest,
        vision: bootstrap.vision_checkpoint.as_deref(),
    };
    let decoder = (bootstrap.dkv_decoder_share.as_ref()).map(|share| DecoderRead {
        share,
        slices: engine_disagg::pipeline::PipelineContract::from_manifest(&manifest).and_then(
            |contract| {
                let (layout, _) = super::export::class_layout(&model, 1, &[]);
                decoder_slices(&contract, bootstrap.stage_id, &layout, share)
            },
        ),
    });
    let tier = stage_tier(
        &mut rt,
        &cache,
        &identity,
        decoder,
        bootstrap,
        (stage.layer_start, stage.layer_end),
    )?;
    let export = if bootstrap.disagg_export {
        let contract = engine_disagg::pipeline::PipelineContract::from_manifest(&manifest)?;
        Some(stage_export(
            &rt,
            &cache,
            &contract,
            super::export::class_layout(&model, 1, &[]),
            model.page_size,
            bootstrap,
            export_fabric,
        )?)
    } else {
        None
    };
    drop(cache);
    let compute: StageCompute = match (executor, spec_stage) {
        (Some(executor), _) => match encoder {
            Some(encoder) => executor.with_vision(encoder, config.max_vision_cache_bytes)?,
            None => executor,
        }
        .into(),
        (None, Some(spec_stage)) => spec_stage.into(),
        (None, None) => unreachable!("a measured stage has an executor or a speculating stage"),
    };
    let (inbound, outbound) = stage_channels(&rt, bootstrap, num_stages)?;
    memory_probe::check_after_sizing(
        "the stage's dKV tier, export fabric and NCCL channels",
        &memory_probe::grown_bytes(&[before_bring_up], &[stage_device(&rt)]),
        engine_core::memory_ledger::margin_bytes(),
    );
    let runner = PipelineStageRunner::new(
        PipelineStageRunnerConfig {
            stage_id: bootstrap.stage_id,
            num_stages,
            window: bootstrap.window,
            max_rows: manifest.max_rows,
            max_tokens: manifest.max_tokens,
            max_context: manifest.max_context,
        },
        StageGeometry::of_model(&model),
        Box::new(rt),
        kv,
        compute,
        inbound,
        outbound,
    )?;
    let runner = match media {
        Some(media) => runner.with_media(media)?,
        None => runner,
    };
    let worker = worker_config(
        bootstrap,
        &agreed,
        num_stages,
        manifest.max_rows,
        manifest.max_tokens,
    )?;
    let stage = TieredStage::new(runner, tier);
    Ok((
        worker,
        match export {
            Some(export) => stage.with_export(export),
            None => stage,
        },
    ))
}

/// Proposes the KV plan the stage planned on its own bytes (`own`), waits
/// for the plan every stage agreed on (design 3.15), and checks it against
/// the proposal. Returns the proposal, the agreed plan, and the huge page the
/// stage plans at under it.
///
/// # Errors
/// A plan the stage cannot propose, no agreement before the startup
/// deadline, or an agreement this stage's leaves cannot honor.
pub fn agree_stage_plan(
    bootstrap: &Bootstrap,
    own: &engine_kv::pool::Plan,
) -> Result<(StageProposal, AgreedPlan, u64), String> {
    let proposal = StageProposal::from_plan(own)?;
    write_json(
        &bootstrap
            .run_directory
            .join(format!("capacity-{}.json", bootstrap.stage_id)),
        &proposal,
    )?;
    let deadline = Instant::now() + Duration::from_secs(bootstrap.startup_timeout_secs);
    let agreed_path = bootstrap.run_directory.join(AGREED_PLAN_FILE);
    while !agreed_path.exists() {
        if Instant::now() >= deadline {
            return Err("KV plan agreement deadline exceeded".into());
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    let agreed: AgreedPlan =
        serde_json::from_slice(&fs::read(agreed_path).map_err(|e| e.to_string())?)
            .map_err(|e| e.to_string())?;
    let huge_bytes = check_agreed(&proposal, &agreed, bootstrap.stage_id)?;
    Ok((proposal, agreed, huge_bytes))
}

/// One stage's activation channel to a neighbor stage.
pub type StageChannel = Box<dyn PipelineActivationTransport>;

/// The stage's NCCL channels to the stage before it and the stage after it,
/// `None` at either end of the pipeline.
///
/// # Errors
/// A bootstrap without one NCCL unique ID per boundary, or a channel that
/// does not come up within `--work-timeout-secs`.
pub fn stage_channels(
    rt: &RuntimeBridge,
    bootstrap: &Bootstrap,
    num_stages: usize,
) -> Result<(Option<StageChannel>, Option<StageChannel>), String> {
    let timeout = Duration::from_secs(bootstrap.work_timeout_secs);
    let edges = nccl_edge_ids(bootstrap, num_stages)?;
    // Each edge has its own communicator; the source and destination use
    // ranks 0 and 1. Every stage joins its inbound edge before its outbound
    // one, so the blocking initializations complete in order from the head.
    let channel = |edge: usize, source: bool| {
        rt.create_pipeline_nccl_channel(
            &edges[edge],
            i32::from(!source),
            2,
            0,
            i32::from(source),
            timeout,
        )
        .map(|c| Box::new(c) as StageChannel)
    };
    let inbound = if bootstrap.stage_id == 0 {
        None
    } else {
        Some(channel(bootstrap.stage_id - 1, false)?)
    };
    let outbound = if bootstrap.stage_id + 1 == num_stages {
        None
    } else {
        Some(channel(bootstrap.stage_id, true)?)
    };
    Ok((inbound, outbound))
}

/// What the stage's worker service checks the coordinator against: the
/// replica's identity and the agreed pool, and the stage's capacities.
///
/// # Errors
/// A stage ID or stage count past `u32`.
pub fn worker_config(
    bootstrap: &Bootstrap,
    agreed: &AgreedPlan,
    num_stages: usize,
    max_rows: usize,
    max_tokens: usize,
) -> Result<WorkerConfig, String> {
    Ok(WorkerConfig {
        identity: bootstrap.identity(),
        manifest_sha256: bootstrap.manifest_sha256.clone(),
        nccl_unique_id: bootstrap.nccl_id.clone(),
        stage_id: u32::try_from(bootstrap.stage_id).map_err(|e| e.to_string())?,
        num_stages: u32::try_from(num_stages).map_err(|e| e.to_string())?,
        device_uuids: vec![bootstrap.device_uuid.clone()],
        leaf_ratios: agreed.leaves.iter().map(|l| l.ratio).collect(),
        huge_pages: agreed.huge_pages,
        max_rows,
        max_tokens,
        window: bootstrap.window,
    })
}

/// The stage's KV export (`--disagg-export`) under the pipeline's `contract`,
/// which advertises `layout`, the stage's class layout with each leaf's
/// window, over its `page_size`-token pages. Stage 0 publishes its fabric to
/// `export_fabric`.
///
/// # Errors
/// A binary built without the `dkv` feature, or an export that cannot come
/// up.
pub fn stage_export(
    rt: &RuntimeBridge,
    cache: &engine_kv::UnifiedKvCache,
    contract: &engine_disagg::pipeline::PipelineContract,
    layout: (engine_kv::KVLayout, Vec<Option<usize>>),
    page_size: usize,
    bootstrap: &Bootstrap,
    export_fabric: Option<&ExportFabric>,
) -> Result<super::export::StageExport, String> {
    #[cfg(feature = "dkv")]
    {
        let stage = u32::try_from(bootstrap.stage_id).map_err(|e| e.to_string())?;
        let (export, fabric) =
            super::export::bring_up_stage_export(rt, cache, contract, layout, page_size, stage)
                .map_err(|e| format!("stage {} export: {e}", bootstrap.stage_id))?;
        publish_export_fabric(bootstrap.stage_id, export_fabric, fabric);
        Ok(export)
    }
    #[cfg(not(feature = "dkv"))]
    {
        let _ = (
            rt,
            cache,
            contract,
            layout,
            page_size,
            bootstrap,
            export_fabric,
        );
        Err("--disagg-export needs a binary built with the `dkv` feature".into())
    }
}

/// Publishes a stage's export `fabric` when it is stage 0: only stage 0 runs
/// in the process that pulls requests' images, and every later stage's
/// fabric stays its own.
#[cfg_attr(not(feature = "dkv"), allow(dead_code))]
fn publish_export_fabric<T>(stage_id: usize, slot: Option<&Published<T>>, fabric: T) {
    if stage_id == 0
        && let Some(slot) = slot
    {
        slot.publish(fabric);
    }
}

/// The stage's tier over its `layers`, or `None` (logged) when it cannot come
/// up: the stage then misses every lookup and fails every transfer, so the
/// coordinator recomputes rather than serve from a tier some stage lacks. A
/// dKV share keys on the pipeline's `identity` and reads `decoder`'s share
/// past its own. The host tier (`--host-offload-max-gb`) is not best effort:
/// a tier the operator asked for that cannot come up fails the stage's boot,
/// as on a complete engine.
///
/// # Errors
/// A host tier that cannot come up.
pub fn stage_tier(
    rt: &mut RuntimeBridge,
    cache: &engine_kv::UnifiedKvCache,
    identity: &StageIdentity<'_>,
    decoder: Option<DecoderRead<'_>>,
    bootstrap: &Bootstrap,
    layers: (usize, usize),
) -> Result<Option<StageTier>, String> {
    if let Some(config) = &bootstrap.host_tier {
        let tier = super::stage_tier::bring_up_host(rt, cache, config, bootstrap.stage_id)
            .map_err(|error| {
                format!(
                    "--host-offload-max-gb is set but stage {}'s host tier cannot be brought up: \
                     {error}",
                    bootstrap.stage_id
                )
            })?;
        tracing::info!(
            stage = bootstrap.stage_id,
            ?layers,
            "pipeline stage host/disk tier attached: one connector over the stage's leaves"
        );
        return Ok(Some(tier));
    }
    let Some(endpoint) = bootstrap.dkv_endpoint.as_deref() else {
        return Ok(None);
    };
    #[cfg(feature = "dkv")]
    {
        match super::stage_tier::bring_up(
            rt,
            cache,
            identity,
            endpoint,
            (bootstrap.stage_id, layers),
            bootstrap.dkv_switches,
            decoder,
            bootstrap.dkv_load_guard(),
        ) {
            Ok(tier) => {
                tracing::info!(
                    stage = bootstrap.stage_id,
                    ?layers,
                    "pipeline stage dKV tier attached: one connector per cacheable leaf"
                );
                engine_telemetry::metrics::record_dkv_tier_bring_up(
                    engine_telemetry::metrics::DkvTierOutcome::Attached,
                );
                Ok(Some(tier))
            }
            Err(error) => {
                tracing::warn!(
                    stage = bootstrap.stage_id,
                    %error,
                    "pipeline stage dKV bring-up failed; the stage misses every lookup"
                );
                engine_telemetry::metrics::record_dkv_tier_bring_up(
                    engine_telemetry::metrics::DkvTierOutcome::Failed(
                        engine_telemetry::metrics::DkvTierFailure::PipelineStage,
                    ),
                );
                Ok(None)
            }
        }
    }
    #[cfg(not(feature = "dkv"))]
    {
        let _ = (rt, cache, identity, decoder, endpoint, layers);
        Ok(None)
    }
}

/// The file the supervisor writes once it has agreed the stages' plans.
pub const AGREED_PLAN_FILE: &str = "agreed-plan.json";

/// A stage measured on a stand-in cache: its executor wired to the stand-in
/// (none on a speculating stage, whose adapter was bound to it), and the pool
/// its measurement leaves.
struct MeasuredStage {
    kv: UnifiedKv,
    executor: Option<PipelineStageExecutor>,
    pool_bytes: u64,
}

/// Measures a stage's forward before its pool is sized: builds its executor
/// on a stand-in cache (`UnifiedKvCache::stand_in`), or binds a speculating
/// stage's fused graph to it, runs the widest prefill at the tail of the
/// longest context and the widest decode (a verify step of every row's
/// drafts on a speculating stage), each reading zeroed boundary activations,
/// and sizes the pool from the memory ledger ([`stage_ledger`]). A first
/// stage that encodes images measures its text forward; its encoder runs in
/// what `--vision-encoder-reserve-bytes` holds free, else in the margin and
/// the utilization headroom.
#[allow(clippy::too_many_arguments)]
fn measure_stage(
    rt: &mut RuntimeBridge,
    config: &Config,
    model: &ModelParams,
    manifest: &PipelineManifest,
    sampler_mef: Option<&Path>,
    kind: PipelineStageKind,
    activation_bytes: usize,
    spec_stage: Option<&mut PipelineSpecStage>,
) -> Result<MeasuredStage, String> {
    let activation_bytes = u64::try_from(activation_bytes).map_err(|e| e.to_string())?;
    let encoder_reserve = config.unmeasured_vision_reserve_bytes() as u64;
    // The stand-in plans its geometry for the offer before any measured
    // claim; the agreed cache is planned again from the measured pool.
    let reference = stage_ledger(None, activation_bytes, encoder_reserve)
        .budget(&[stage_device(rt)], config.device_memory_utilization)
        .map_err(|e| e.to_string())?;
    let stand_in =
        engine_kv::UnifiedKvCache::stand_in(config, model, reference.pool_bytes, rt.gpu_sm_count())
            .map_err(|e| e.to_string())?;
    stand_in.allocate(rt).map_err(|e| e.to_string())?;
    let kv = UnifiedKv::new(stand_in);
    // Resident from here: the weights and the stand-in's pinned huge pages. The
    // zeroed activations are allocated after this read and before the mark,
    // so they are in neither the resident bytes nor the peak: the boundary
    // buffers' claim covers them.
    let at_arena = stage_device(rt);
    let width = manifest.max_tokens;
    let rows = manifest.max_rows.max(1);
    // A verify step's boundary covers each row's first token and its drafts.
    let boundary_rows = spec_stage
        .as_ref()
        .map_or(width, |spec| width.max(rows * (spec.draft_width() + 1)));
    // A speculating stage's fused graph always reads a boundary.
    let activations: Vec<TensorHandle> = if kind.consumes_activations() || spec_stage.is_some() {
        let rows = i64::try_from(boundary_rows).map_err(|e| e.to_string())?;
        boundary_shapes(manifest)?
            .iter()
            .enumerate()
            .map(|(i, tensor)| {
                rt.alloc_zeroed_gpu_tensor_on(
                    &format!("pp_warmup_activation_{i}"),
                    &[
                        rows,
                        i64::try_from(tensor.width).expect("boundary width fits in i64"),
                    ],
                    tensor.dtype,
                    0,
                )
            })
            .collect()
    } else {
        Vec::new()
    };
    let at_mark = memory_probe::mark(rt, 1);
    let tail_len = manifest.max_context.saturating_sub(width);
    let mut shapes = Vec::new();
    let executor = if let Some(spec) = spec_stage {
        spec.bind_kv(kv.clone())?;
        if spec.warmup_context(rt, &kv, width, tail_len, &activations) {
            shapes.push(memory_probe::measure(rt, &at_mark));
            memory_probe::log_shape("speculating stage context", shapes.last().expect("pushed"));
        }
        let _ = memory_probe::mark(rt, 1);
        let k = spec.draft_width();
        let verify_len = manifest.max_context.saturating_sub(k + 1).max(1);
        if spec.warmup_verify(rt, &kv, rows, verify_len, &activations) {
            shapes.push(memory_probe::measure(rt, &at_mark));
            memory_probe::log_shape("speculating stage verify", shapes.last().expect("pushed"));
        }
        None
    } else {
        let mut executor = plain_stage_executor(
            sampler_mef,
            config,
            model,
            manifest,
            rt,
            &kv,
            kind,
            kind == PipelineStageKind::Tail || kind == PipelineStageKind::Single,
        )?;
        if executor.warmup_prefill(rt, &kv, width, tail_len, &activations) {
            shapes.push(memory_probe::measure(rt, &at_mark));
            memory_probe::log_shape("pipeline stage prefill", shapes.last().expect("pushed"));
        }
        let _ = memory_probe::mark(rt, 1);
        let decode_len = manifest.max_context.saturating_sub(1).max(1);
        if executor.warmup_decode(rt, &kv, rows, decode_len, &activations) {
            shapes.push(memory_probe::measure(rt, &at_mark));
            memory_probe::log_shape("pipeline stage decode", shapes.last().expect("pushed"));
        }
        Some(executor)
    };
    if let Some(why) = memory_probe::unmeasured_forward(!shapes.is_empty()) {
        return Err(why);
    }
    drop(activations);
    let measurement = Measurement::new(&shapes, None);
    let ledger = stage_ledger(Some(&measurement), activation_bytes, encoder_reserve);
    let budget = ledger
        .budget(&[at_arena], config.device_memory_utilization)
        .map_err(|e| e.to_string())?;
    tracing::info!(
        target: "max.engine.memory",
        pool_gib = budget.pool_bytes as f64 / f64::from(1u32 << 30),
        "memory ledger: pipeline stage KV pool sized from its measured forward\n{}",
        ledger.table()
    );
    Ok(MeasuredStage {
        kv,
        executor,
        pool_bytes: budget.pool_bytes,
    })
}

/// Refuses an agreed cache whose groups pad their pages to other strides
/// than the stand-in the executor was built over: its `page_stride` inputs
/// are not rewired.
///
/// # Errors
/// Strides that differ.
pub fn check_agreed_strides(
    stage_id: usize,
    stand_in: &[i64],
    agreed: &[i64],
) -> Result<(), String> {
    if stand_in == agreed {
        return Ok(());
    }
    Err(format!(
        "stage {stage_id}: the agreed KV cache pads its pages to strides {agreed:?}, but the \
         executor was built over a stand-in padded to {stand_in:?}"
    ))
}

/// A stage's one device, its device 0, as the runtime reports it.
#[must_use]
pub fn stage_device(rt: &RuntimeBridge) -> DeviceMemory {
    DeviceMemory {
        free_bytes: rt.free_gpu_memory_bytes_on(0),
        total_bytes: rt.total_gpu_memory_bytes_on(0),
    }
}

/// The ledger a measured stage sizes its pool from: the measured peak (the
/// executor's persistent inputs and the forward's transients), the boundary
/// activation buffers, the encoder's reserve on a first stage that encodes
/// images (`encoder_reserve`), and the margin. Without a measurement, the
/// offer the stand-in is planned for: the activation buffers and the encoder
/// reserve alone.
#[must_use]
pub fn stage_ledger(
    measurement: Option<&Measurement>,
    activation_bytes: u64,
    encoder_reserve: u64,
) -> Ledger {
    let mut ledger = if let Some(m) = measurement {
        memory_probe::ledger(m, 1, encoder_reserve)
    } else {
        let mut ledger = Ledger::new(1);
        if encoder_reserve > 0 {
            ledger.claim(
                "vision encoder activations (--vision-encoder-reserve-bytes)",
                Some(0),
                encoder_reserve,
                ClaimSource::Engine,
            );
        }
        ledger
    };
    ledger.claim(
        "pipeline boundary activation buffers",
        None,
        activation_bytes,
        ClaimSource::Engine,
    );
    ledger
}

/// Why the tail cannot sample with a sampler MEF, if it cannot. Without the
/// grammar bitmask input the MEF leaves `lm_head` padding rows sampleable,
/// and the coordinator streams any id inside the full vocabulary: it has no
/// single engine's guard that ends a request on a padding id. So every padded
/// model needs the bitmask here, not only one that loads strictly.
fn tail_sampler_refusal(model: &ModelParams, bitmask_capable: bool) -> Option<String> {
    engine_core::config::padding_bound_refusal(model, true, bitmask_capable)
}

/// Each boundary's NCCL unique ID, indexed by its source stage.
fn nccl_edge_ids(bootstrap: &Bootstrap, num_stages: usize) -> Result<Vec<[u8; 128]>, String> {
    let edges = num_stages.saturating_sub(1);
    let ids = if bootstrap.nccl_edge_ids.is_empty() && edges <= 1 {
        &std::slice::from_ref(&bootstrap.nccl_id)[..edges]
    } else {
        bootstrap.nccl_edge_ids.as_slice()
    };
    if ids.len() != edges {
        return Err("bootstrap needs one NCCL unique ID per stage boundary".into());
    }
    ids.iter()
        .map(|id| {
            id.as_slice()
                .try_into()
                .map_err(|_| "NCCL unique ID must be 128 bytes".to_string())
        })
        .collect()
}

/// The stage's weight source: an original checkpoint directory, which the
/// runtime adapts and filters down to the names the stage MEF declares, and
/// for a manifest with a `DSpark` draft the draft's checkpoint, whose `draft.`
/// weights it binds beside them.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct CheckpointWeights {
    format: String,
    checkpoint: PathBuf,
    layer_start: usize,
    layer_end: usize,
    embedding: bool,
    head: bool,
    #[serde(default)]
    dspark_checkpoint: Option<PathBuf>,
}

/// The draft checkpoint a speculating stage's descriptor names, checked
/// against `spec`'s shard and config digests. It stays at its export-time
/// path: `--stage-weights` relocates only the target checkpoint.
fn draft_checkpoint(descriptor: &Path, spec: &Speculation) -> Result<PathBuf, String> {
    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct DraftWeights {
        format: String,
        checkpoint: PathBuf,
    }
    let weights: DraftWeights = serde_json::from_slice(
        &fs::read(descriptor).map_err(|e| format!("{}: {e}", descriptor.display()))?,
    )
    .map_err(|e| e.to_string())?;
    if weights.format != "checkpoint" {
        return Err("a draft weight descriptor names a checkpoint".into());
    }
    verify_shards(&weights.checkpoint, &spec.checkpoint_weights_sha256)?;
    Artifact {
        path: "config.json".into(),
        sha256: spec.config_sha256.clone(),
    }
    .verify(&weights.checkpoint)?;
    Ok(weights.checkpoint)
}

/// The checkpoint directory the first stage of the manifest at
/// `manifest_path` reads its weights from: where the media preprocessor finds
/// the checkpoint's `preprocessor_config.json`. Its shards are not checked
/// here: the stage checks them as it loads.
///
/// # Errors
/// Returns an unreadable weight descriptor.
pub fn first_stage_checkpoint(
    manifest_path: &Path,
    manifest: &PipelineManifest,
    override_path: Option<&Path>,
) -> Result<PathBuf, String> {
    if let Some(path) = override_path {
        return Ok(path.to_path_buf());
    }
    let root = manifest_path.parent().ok_or("manifest parent missing")?;
    let stage = manifest.stages.first().ok_or("manifest has no stages")?;
    let descriptor = root.join(&stage.weights.path);
    let weights: CheckpointWeights = serde_json::from_slice(
        &fs::read(&descriptor).map_err(|e| format!("{}: {e}", descriptor.display()))?,
    )
    .map_err(|e| e.to_string())?;
    Ok(weights.checkpoint)
}

/// The stage's checkpoint directory, and the `DSpark` draft's when the
/// manifest has one, each checked against the manifest's shard digests.
fn checkpoint_weights(
    manifest: &PipelineManifest,
    stage_id: usize,
    descriptor: &Path,
    override_path: Option<&Path>,
) -> Result<(PathBuf, Option<PathBuf>), String> {
    let stage = &manifest.stages[stage_id];
    let weights: CheckpointWeights = serde_json::from_slice(
        &fs::read(descriptor).map_err(|e| format!("{}: {e}", descriptor.display()))?,
    )
    .map_err(|e| e.to_string())?;
    if weights.format != "checkpoint"
        || weights.layer_start != stage.layer_start
        || weights.layer_end != stage.layer_end
        || weights.embedding != stage.embedding
        || weights.head != stage.head
    {
        return Err("stage weight descriptor disagrees with its manifest stage".into());
    }
    if weights.dspark_checkpoint.is_some() != manifest.dspark_draft.is_some() {
        return Err(
            "a stage weight descriptor names a DSpark draft exactly when its manifest has one"
                .into(),
        );
    }
    // A draft inside the target checkpoint (`<checkpoint>/dspark`) moves with
    // an override; one outside it stays where the export found it.
    let draft_path = weights.dspark_checkpoint.map(|draft| match override_path {
        Some(root) => draft
            .strip_prefix(&weights.checkpoint)
            .map_or_else(|_| draft.clone(), |relative| root.join(relative)),
        None => draft,
    });
    let path = override_path.map_or(weights.checkpoint, Path::to_path_buf);
    if !manifest.checkpoint_weights_sha256.is_empty() {
        verify_shards(&path, &manifest.checkpoint_weights_sha256)?;
    }
    if let (Some(draft_path), Some(draft)) = (&draft_path, &manifest.dspark_draft) {
        verify_shards(draft_path, &draft.checkpoint_weights_sha256)?;
    }
    Ok((path, draft_path))
}

/// Checks that `path` holds exactly `digests`' safetensors shards, each at
/// its digest, through the one rule every shard record shares.
fn verify_shards(
    path: &Path,
    digests: &std::collections::BTreeMap<String, String>,
) -> Result<(), String> {
    engine_safetensors::verify_shards(path, digests, "the pipeline manifest").map(|_| ())
}

pub fn new_nccl_id() -> Result<Vec<u8>, String> {
    PipelineNcclChannel::unique_id().map(|id| id.to_vec())
}

pub fn manifest_digest(path: &Path) -> Result<String, String> {
    fs::read(path)
        .map(|bytes| digest_hex(&bytes))
        .map_err(|e| e.to_string())
}

#[cfg(test)]
#[allow(clippy::disallowed_methods, reason = "registry fixtures")]
mod tests {
    use std::{collections::BTreeMap, fs, path::Path};

    use engine_core::{Config, ModelParams, kv_sizing::DeviceMemory};
    use engine_pp::manifest::{PipelineManifest, Speculation, digest_hex};

    use super::{
        Bootstrap, MINIMAX_M3_1_REGISTRY_ID, Published, StageArtifactVision, StageVisionSource,
        check_agreed_strides, check_stage_inputs, check_stage_vision, checkpoint_weights,
        draft_checkpoint, nccl_edge_ids, publish_export_fabric, stage_ledger, stage_vision_mef,
        stage_vision_source, tail_sampler_refusal, wire_stage_inputs,
    };

    /// M3.1's checkpoint config, or `None` where the tree does not have it.
    /// It is closed source, so the open-source tree skips the tests that read it.
    fn m3_1_checkpoint_config() -> Option<serde_json::Value> {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tools/minimax-m3-contract/testdata/minimax_m3_1_preview2_config.json");
        // A Bazel build that ships the config sets MACH_M3_1_CONFIG.
        if option_env!("MACH_M3_1_CONFIG").is_none() && !path.exists() {
            eprintln!("skipping: {} is not in this tree", path.display());
            return None;
        }
        Some(serde_json::from_slice(&fs::read(path).unwrap()).unwrap())
    }

    const GIB: u64 = 1 << 30;

    fn probe(peak: u64) -> Vec<engine_core::memory_ledger::DeviceProbe> {
        vec![engine_core::memory_ledger::DeviceProbe {
            after_arena_peak_bytes: peak,
            ..Default::default()
        }]
    }

    /// A measured stage's pool is the device's offer less its measured peak,
    /// its boundary activation buffers and the margin: a forward that peaks
    /// 1 GiB higher shrinks the pool by exactly 1 GiB.
    #[test]
    fn a_measured_stage_pool_shrinks_by_exactly_its_measured_transient() {
        use engine_core::memory_ledger::Measurement;
        let device = DeviceMemory {
            free_bytes: 60 << 30,
            total_bytes: 80 << 30,
        };
        let pool = |peak: u64| {
            let m = Measurement::new(&[probe(GIB / 2), probe(peak)], None);
            stage_ledger(Some(&m), GIB, 0)
                .budget(&[device], 0.75)
                .unwrap()
                .pool_bytes
        };
        let margin = engine_core::memory_ledger::margin_bytes();
        // 0.75 * 80 GiB offered, 20 GiB resident at the arena.
        let offered = 40 * GIB;
        assert_eq!(pool(3 * GIB), offered - 3 * GIB - GIB - margin);
        assert_eq!(pool(3 * GIB) - pool(4 * GIB), GIB);
        // The offer the stand-in plans for claims only the activation buffers.
        let reference = stage_ledger(None, GIB, 0).budget(&[device], 0.75).unwrap();
        assert_eq!(reference.pool_bytes, offered - GIB);
    }

    /// The agreed cache must pad every group's pages as the stand-in did.
    #[test]
    fn an_agreed_cache_with_other_strides_is_refused() {
        assert_eq!(check_agreed_strides(1, &[4096, 512], &[4096, 512]), Ok(()));
        let err = check_agreed_strides(1, &[4096, 512], &[4096, 1024]).unwrap_err();
        assert!(
            err.contains("stage 1") && err.contains("[4096, 1024]"),
            "{err}"
        );
    }

    #[test]
    fn checkpoint_shards_match_the_manifest_with_or_without_an_override() {
        let root = std::env::temp_dir().join(format!("mach-pp-checkpoint-{}", std::process::id()));
        let original = root.join("original");
        let relocated = root.join("relocated");
        fs::create_dir_all(&original).unwrap();
        fs::create_dir_all(&relocated).unwrap();
        let mut manifest: PipelineManifest = serde_json::from_value(serde_json::json!({
            "schema_version": 2, "architecture": "minimax_m3", "checkpoint_revision": "r",
            "config_sha256": digest_hex(b"config"), "checkpoint_config": {
                "path": "config.json", "sha256": digest_hex(b"config")
            },
            "max_build": "b", "num_layers": 1, "hidden_size": 64, "max_rows": 1,
            "max_tokens": 2, "max_context": 128, "page_size": 16,
            "attention_types": ["sparse_attention"], "kv_dtype": "bfloat16",
            "weight_dtype": "nvfp4", "stages": [{
                "stage_id": 0, "layer_start": 0, "layer_end": 1, "tp_width": 1,
                "embedding": true, "head": true, "sampler": true,
                "mef": {"path": "stage.mef", "sha256": digest_hex(b"mef")},
                "inputs": {"path": "inputs.json", "sha256": digest_hex(b"inputs")},
                "weights": {"path": "weights.json", "sha256": digest_hex(b"weights")},
                "weight_contract": {"path": "contract.json", "sha256": digest_hex(b"contract")},
                "boundary_inputs": [], "boundary_outputs": []
            }]
        }))
        .unwrap();
        manifest.checkpoint_weights_sha256 = BTreeMap::from([
            ("model-1.safetensors".into(), digest_hex(b"first shard")),
            ("model-2.safetensors".into(), digest_hex(b"second shard")),
        ]);
        for path in [&original, &relocated] {
            fs::write(path.join("model-1.safetensors"), b"first shard").unwrap();
            fs::write(path.join("model-2.safetensors"), b"second shard").unwrap();
        }
        let descriptor = root.join("weights.json");
        fs::write(
            &descriptor,
            serde_json::to_vec(&serde_json::json!({
                "format": "checkpoint", "checkpoint": original,
                "layer_start": 0, "layer_end": 1, "embedding": true, "head": true
            }))
            .unwrap(),
        )
        .unwrap();
        assert_eq!(
            checkpoint_weights(&manifest, 0, &descriptor, None).unwrap(),
            (original.clone(), None)
        );
        assert_eq!(
            checkpoint_weights(&manifest, 0, &descriptor, Some(&relocated)).unwrap(),
            (relocated.clone(), None)
        );
        for (path, override_path) in [(&original, None), (&relocated, Some(relocated.as_path()))] {
            fs::write(path.join("model-2.safetensors"), b"changed shard").unwrap();
            let error = checkpoint_weights(&manifest, 0, &descriptor, override_path).unwrap_err();
            assert!(error.contains("does not match the sha256"), "{error}");
            fs::write(path.join("model-2.safetensors"), b"second shard").unwrap();
        }
        fs::write(relocated.join("extra.safetensors"), b"extra shard").unwrap();
        assert!(checkpoint_weights(&manifest, 0, &descriptor, Some(&relocated)).is_err());
        fs::remove_file(relocated.join("extra.safetensors")).unwrap();
        fs::remove_file(relocated.join("model-2.safetensors")).unwrap();
        assert!(checkpoint_weights(&manifest, 0, &descriptor, Some(&relocated)).is_err());
        fs::remove_dir_all(root).unwrap();
    }

    /// A padded model the single engine boots without the bitmask still needs
    /// it on a pipeline tail, while an unpadded one samples with any MEF.
    #[test]
    fn a_tail_sampler_without_the_bitmask_is_refused_for_any_padded_model() {
        let padded = engine_core::model_registry::params_for_id(MINIMAX_M3_1_REGISTRY_ID).unwrap();
        assert!(padded.sampleable_vocab() < padded.vocab_size);
        assert!(!engine_core::model_registry::requires_strict_load(
            &padded.name
        ));
        let refusal = tail_sampler_refusal(&padded, false).expect("refused");
        assert!(refusal.contains("grammar bitmask"), "{refusal}");
        assert_eq!(tail_sampler_refusal(&padded, true), None);
        let unpadded = ModelParams::default();
        assert_eq!(tail_sampler_refusal(&unpadded, false), None);
    }

    /// An MTP draft loads only when its shards and `config.json` match the
    /// digests its manifest recorded at export.
    #[test]
    fn an_mtp_draft_checkpoint_is_verified() {
        let root = std::env::temp_dir().join(format!("mach-pp-mtp-draft-{}", std::process::id()));
        let draft = root.join("assistant");
        fs::create_dir_all(&draft).unwrap();
        fs::write(draft.join("model.safetensors"), b"draft").unwrap();
        fs::write(draft.join("config.json"), b"config").unwrap();
        let descriptor = root.join("stage-1.draft-weights.json");
        fs::write(
            &descriptor,
            serde_json::to_vec(&serde_json::json!({"format": "checkpoint", "checkpoint": draft}))
                .unwrap(),
        )
        .unwrap();
        let spec: Speculation = serde_json::from_value(serde_json::json!({
            "method": "mtp", "draft_tokens": 3, "acceptance": "greedy",
            "draft_weights": {"path": "stage-1.draft-weights.json", "sha256": digest_hex(b"d")},
            "checkpoint_weights_sha256": {"model.safetensors": digest_hex(b"draft")},
            "config_sha256": digest_hex(b"config")
        }))
        .unwrap();
        assert_eq!(draft_checkpoint(&descriptor, &spec).unwrap(), draft);
        fs::write(draft.join("model.safetensors"), b"changed draft").unwrap();
        let error = draft_checkpoint(&descriptor, &spec).unwrap_err();
        assert!(error.contains("does not match the sha256"), "{error}");
        fs::write(draft.join("model.safetensors"), b"draft").unwrap();
        fs::write(draft.join("config.json"), b"changed config").unwrap();
        let error = draft_checkpoint(&descriptor, &spec).unwrap_err();
        assert!(error.contains("digest mismatch"), "{error}");
        fs::write(draft.join("config.json"), b"config").unwrap();
        fs::write(draft.join("extra.safetensors"), b"extra").unwrap();
        assert!(draft_checkpoint(&descriptor, &spec).is_err());
        fs::remove_dir_all(root).unwrap();
    }

    /// A descriptor names a draft exactly when the manifest has one, the
    /// draft's shards are checked, and a draft inside the checkpoint moves
    /// with `--stage-weights` while one outside it stays.
    #[test]
    fn a_dspark_draft_checkpoint_is_verified_and_moves_with_the_override() {
        let root = std::env::temp_dir().join(format!("mach-pp-draft-{}", std::process::id()));
        let original = root.join("original");
        let relocated = root.join("relocated");
        let outside = root.join("outside-draft");
        for draft in [
            original.join("dspark"),
            relocated.join("dspark"),
            outside.clone(),
        ] {
            fs::create_dir_all(&draft).unwrap();
            fs::write(draft.join("model.safetensors"), b"draft").unwrap();
        }
        let mut manifest: PipelineManifest = serde_json::from_value(serde_json::json!({
            "schema_version": 2, "architecture": "minimax_m3", "checkpoint_revision": "r",
            "config_sha256": digest_hex(b"config"), "checkpoint_config": {
                "path": "config.json", "sha256": digest_hex(b"config")
            },
            "max_build": "b", "num_layers": 1, "hidden_size": 64, "max_rows": 1,
            "max_tokens": 2, "max_context": 128, "page_size": 16,
            "attention_types": ["sparse_attention"], "kv_dtype": "bfloat16",
            "weight_dtype": "nvfp4", "stages": [{
                "stage_id": 0, "layer_start": 0, "layer_end": 1, "tp_width": 1,
                "embedding": true, "head": true, "sampler": true,
                "mef": {"path": "stage.mef", "sha256": digest_hex(b"mef")},
                "inputs": {"path": "inputs.json", "sha256": digest_hex(b"inputs")},
                "weights": {"path": "weights.json", "sha256": digest_hex(b"weights")},
                "weight_contract": {"path": "contract.json", "sha256": digest_hex(b"contract")},
                "boundary_inputs": [], "boundary_outputs": []
            }]
        }))
        .unwrap();
        let descriptor = |name: &str, draft: Option<&std::path::Path>| {
            let path = root.join(name);
            let mut json = serde_json::json!({
                "format": "checkpoint", "checkpoint": original,
                "layer_start": 0, "layer_end": 1, "embedding": true, "head": true
            });
            if let Some(draft) = draft {
                json["dspark_checkpoint"] = serde_json::json!(draft);
            }
            fs::write(&path, serde_json::to_vec(&json).unwrap()).unwrap();
            path
        };
        let inside = descriptor("inside.json", Some(&original.join("dspark")));
        let without = descriptor("without.json", None);
        let apart = descriptor("apart.json", Some(&outside));

        let error = checkpoint_weights(&manifest, 0, &inside, None).unwrap_err();
        assert!(error.contains("DSpark draft"), "{error}");
        manifest.dspark_draft = engine_pp::testing::with_m31_dspark_draft(
            engine_pp::testing::minimax_m3_manifest(&engine_pp::testing::M31_STAGE_LAYERS, 128),
        )
        .dspark_draft;
        let error = checkpoint_weights(&manifest, 0, &without, None).unwrap_err();
        assert!(error.contains("DSpark draft"), "{error}");

        assert_eq!(
            checkpoint_weights(&manifest, 0, &inside, None).unwrap(),
            (original.clone(), Some(original.join("dspark")))
        );
        assert_eq!(
            checkpoint_weights(&manifest, 0, &inside, Some(&relocated)).unwrap(),
            (relocated.clone(), Some(relocated.join("dspark")))
        );
        assert_eq!(
            checkpoint_weights(&manifest, 0, &apart, Some(&relocated)).unwrap(),
            (relocated.clone(), Some(outside.clone()))
        );
        for (draft, override_path) in [
            (original.join("dspark"), None),
            (relocated.join("dspark"), Some(relocated.as_path())),
        ] {
            fs::write(draft.join("model.safetensors"), b"changed draft").unwrap();
            let error = checkpoint_weights(&manifest, 0, &inside, override_path).unwrap_err();
            assert!(error.contains("does not match the sha256"), "{error}");
            fs::write(draft.join("model.safetensors"), b"draft").unwrap();
        }
        fs::write(outside.join("extra.safetensors"), b"extra").unwrap();
        assert!(checkpoint_weights(&manifest, 0, &apart, None).is_err());
        fs::remove_dir_all(root).unwrap();
    }

    fn bootstrap(nccl_edge_ids: &[Vec<u8>]) -> Bootstrap {
        serde_json::from_value(serde_json::json!({
            "source": {"manifest": "pipeline.json"}, "manifest_sha256": [], "replica_id": "r",
            "epoch": 1, "stage_id": 0, "device_uuid": "GPU-0", "endpoint": "127.0.0.1:0",
            "nccl_id": vec![7u8; 128], "nccl_edge_ids": nccl_edge_ids, "window": 1,
            "run_directory": "/tmp", "startup_timeout_secs": 1,
            "work_timeout_secs": 1,
        }))
        .unwrap()
    }

    /// A first M3.1 stage serves M3.1's vision tower as the registry verifies
    /// it on one device, the device a stage has.
    #[test]
    fn a_first_stage_serves_the_m3_1_tower_verified_on_one_device() {
        let vision = super::stage_vision().unwrap();
        assert_eq!(vision.vision_family, engine_core::VisionFamily::MiniMaxM3);
        assert!(vision.vision.is_some());
        assert_eq!(vision.vision_device_policy.verified_counts, &[1]);
    }

    /// A GLM-5.3-Flash first stage serves a `max export` artifact's vision
    /// graph and an M3.1 one a bare MEF, any path as before. A Flash path that
    /// is not an artifact, a later stage, a speculating first stage and the
    /// architectures without a tower are refused.
    #[test]
    fn a_first_flash_stage_serves_an_artifact_and_an_m3_1_stage_a_bare_mef() {
        let artifact = Path::new("/exports/glm53flash-dp8ep8-mtp.m");
        let bare = Path::new("/mefs/vision.mef");
        let flash = |stage_layers: &[usize], self_draft: bool| {
            let mut manifest =
                engine_pp::testing::glm_split_manifest(stage_layers, 128, self_draft);
            manifest.architecture = "glm5_next".into();
            manifest
        };
        let m31 = engine_pp::testing::minimax_m3_manifest(&[8, 8], 128);
        let flash_pp2 = flash(&[10, 10], true);

        assert_eq!(
            stage_vision_source(&flash_pp2, artifact),
            Ok(StageVisionSource::Artifact(artifact))
        );
        let error = stage_vision_source(&flash_pp2, bare).unwrap_err();
        assert!(error.contains("not a pipeline artifact"), "{error}");
        assert_eq!(
            stage_vision_source(&m31, bare),
            Ok(StageVisionSource::Mef(bare))
        );
        assert_eq!(
            stage_vision_source(&m31, artifact),
            Ok(StageVisionSource::Mef(artifact))
        );
        let error = stage_vision_source(&flash(&[20], true), artifact).unwrap_err();
        assert!(error.contains("speculate"), "{error}");
        let error = stage_vision_source(&engine_pp::testing::glm_manifest(128, false), artifact)
            .unwrap_err();
        assert!(error.contains("GLM-5.3-Flash"), "{error}");

        let mut first = bootstrap(&[]);
        assert_eq!(stage_vision_mef(&first, &flash_pp2), Ok(None));
        first.vision_mef_path = Some(artifact.to_path_buf());
        assert_eq!(
            stage_vision_mef(&first, &flash_pp2),
            Ok(Some(StageVisionSource::Artifact(artifact)))
        );
        let second = Bootstrap {
            stage_id: 1,
            ..first.clone()
        };
        let error = stage_vision_mef(&second, &flash_pp2).unwrap_err();
        assert!(error.contains("first stage"), "{error}");
    }

    /// An artifact a Flash stage cannot serve images from is refused before
    /// its runtime loads anything: one without a vision graph, one whose
    /// vision graph names no inputs, and a graph built for several devices or
    /// whose rows are not the stages' width.
    #[test]
    fn an_artifact_without_a_servable_vision_graph_is_refused() {
        use engine_core::pipeline_artifact::test_support;

        let text = test_support::write_artifact(
            &test_support::temp_artifact("stage-vision-text"),
            &test_support::graphs(),
            &serde_json::json!({}),
        );
        let error = StageArtifactVision::load(&text, 4096).err().unwrap();
        assert!(error.contains("no vision graph"), "{error}");
        let positional = test_support::write_artifact(
            &test_support::temp_artifact("stage-vision-positional"),
            &[("decoder", b"decoder mef"), ("vision", b"vision mef")],
            &serde_json::json!({}),
        );
        let error = StageArtifactVision::load(&positional, 4096).err().unwrap();
        assert!(error.contains("names no inputs"), "{error}");
        for dir in [text, positional] {
            fs::remove_dir_all(dir).unwrap();
        }

        assert_eq!(check_stage_vision(1, Some(4096), 4096), Ok(()));
        for width in [Some(6144), None] {
            let error = check_stage_vision(1, width, 4096).unwrap_err();
            assert!(error.contains("width 4096"), "{error}");
        }
        let error = check_stage_vision(4, Some(4096), 4096).unwrap_err();
        assert!(error.contains("4 devices"), "{error}");
    }

    /// Only the stage that hosts the vision encoder holds its activation
    /// reserve free, on its device 0, beside its measured forward and its
    /// boundary buffers; the stand-in's offer leaves it out too.
    #[test]
    fn only_the_vision_stage_holds_the_encoder_reserve_on_its_device_0() {
        use engine_core::memory_ledger::Measurement;
        let reserve = 6 * GIB;
        let unset = Config {
            vision_mef_path: "/mefs/vision.mef".to_owned(),
            ..Config::default()
        };
        let vision = Config {
            vision_encoder_reserve_bytes: Some(6 << 30),
            ..unset.clone()
        };
        assert_eq!(unset.unmeasured_vision_reserve_bytes(), 0, "no default");
        let encoder = vision.unmeasured_vision_reserve_bytes() as u64;
        assert_eq!(encoder, reserve);
        let m = Measurement::new(&[probe(3 * GIB)], None);
        let device = DeviceMemory {
            free_bytes: 150 << 30,
            total_bytes: 180 << 30,
        };
        let pool = |encoder| {
            stage_ledger(Some(&m), GIB, encoder)
                .budget(&[device], 0.9)
                .unwrap()
                .pool_bytes
        };
        assert_eq!(pool(0) - pool(encoder), reserve);
        let offer = |encoder| {
            stage_ledger(None, GIB, encoder)
                .budget(&[device], 0.9)
                .unwrap()
                .pool_bytes
        };
        assert_eq!(offer(0) - offer(encoder), reserve);
        assert!(
            stage_ledger(Some(&m), GIB, encoder)
                .table()
                .contains("vision encoder activations")
        );
    }

    #[test]
    fn only_the_first_stage_publishes_its_export_fabric() {
        let slot = Published::default();
        publish_export_fabric(1, Some(&slot), 1);
        assert_eq!(slot.take(), None, "a later stage keeps its fabric");
        publish_export_fabric(0, Some(&slot), 0);
        assert_eq!(slot.take(), Some(0));
        assert_eq!(slot.take(), None, "taken once");
        publish_export_fabric(0, None, 0);
    }

    #[test]
    fn every_boundary_has_its_own_nccl_id() {
        // A PP2 bootstrap written before per-edge IDs uses its replica ID.
        assert_eq!(nccl_edge_ids(&bootstrap(&[]), 2).unwrap(), vec![[7; 128]]);
        assert!(nccl_edge_ids(&bootstrap(&[]), 1).unwrap().is_empty());
        let edges: Vec<_> = (1..8).map(|edge| vec![edge; 128]).collect();
        let ids = nccl_edge_ids(&bootstrap(&edges), 8).unwrap();
        assert_eq!(ids.len(), 7);
        assert_eq!(ids[6], [7; 128]);
        assert!(nccl_edge_ids(&bootstrap(&[]), 8).is_err());
        assert!(nccl_edge_ids(&bootstrap(&[vec![1; 4]]), 2).is_err());
    }

    #[test]
    fn a_stage_mef_must_take_the_inputs_mach_wires() {
        let slots = engine_core::model_registry::params_for_id(MINIMAX_M3_1_REGISTRY_ID)
            .expect("registry entry")
            .input_slots;
        let wired = slots.total_slots(1).expect("TP1 slot count");
        let spec = |n: usize, split: bool| {
            serde_json::to_vec(&serde_json::json!({
                "kv_mixed_step_split": split,
                "inputs": vec![serde_json::Value::Null; n],
            }))
            .unwrap()
        };
        let parsed = |raw: &[u8]| serde_json::from_slice::<serde_json::Value>(raw).unwrap();
        assert!(check_stage_inputs(&parsed(&spec(wired, false)), &slots).is_ok());
        assert!(check_stage_inputs(&parsed(&spec(wired - 1, false)), &slots).is_err());
        assert!(
            check_stage_inputs(
                &serde_json::from_slice::<serde_json::Value>(b"{}").unwrap(),
                &slots
            )
            .is_err()
        );

        // A re-exported stage's sidecar declares the record, so its input
        // count is the widened one and the boot wires the widened map.
        let n_groups = slots.kv_cache_group_start.len();
        let declared = wire_stage_inputs(&spec(wired + n_groups, true), &slots)
            .expect("a re-exported stage boots");
        assert_eq!(declared.total_slots(1), Some(wired + n_groups));
        assert!(declared.mixed_step_split(0, 0).is_some());
        // An older export keeps the unwidened layout and count.
        let plain = wire_stage_inputs(&spec(wired, false), &slots).expect("an old stage boots");
        assert_eq!(plain.total_slots(1), Some(wired));
        assert!(plain.mixed_step_split(0, 0).is_none());
    }

    /// The input counts of a real `gen_mef_pp --dspark-draft` export of
    /// M3.1 at eight stages: stage 0's 22, a middle stage's two boundary
    /// tensors, and the last stage's draft cache record.
    #[test]
    fn the_last_stage_of_a_dspark_manifest_takes_the_drafts_cache_record() {
        // An export's checkpoint config carries the effective EOS ids.
        let Some(mut config) = m3_1_checkpoint_config() else {
            return;
        };
        config["eos_token_id"] = serde_json::json!([200_020]);
        let config = &serde_json::to_vec(&config).unwrap()[..];
        let mut manifest = engine_pp::testing::with_m31_dspark_draft(
            engine_pp::testing::minimax_m3_manifest(&engine_pp::testing::M31_STAGE_LAYERS, 128),
        );
        manifest.config_sha256 = digest_hex(config);
        manifest
            .checkpoint_config
            .sha256
            .clone_from(&manifest.config_sha256);
        let model = |stage| super::stage_model(&manifest, stage, config).unwrap();
        let total = |stage| model(stage).input_slots.total_slots(1);
        assert_eq!(
            [total(0), total(1), total(7)],
            [Some(22), Some(24), Some(31)]
        );
        assert_eq!(model(6).kv_cache_configs.len(), 2);
        let last = model(7);
        assert_eq!(
            last.vision_device_policy,
            engine_core::VisionDevicePolicy::default()
        );
        assert!(!last.tp_servable && !last.ep_servable);
        assert_eq!(last.vision, None);
        let draft = last.kv_cache_configs.last().unwrap();
        assert_eq!(
            (draft.num_layers, draft.num_kv_heads, draft.head_dim),
            (5, 4, 128)
        );
        assert_eq!(draft.sliding_window(), Some(4096));
        assert_eq!(draft.dtype, engine_core::Dtype::Bfloat16);
        assert_eq!(last.input_slots.kv_cache_group_start.len(), 3);
    }

    /// A bootstrap that names no switches leaves striping off; named, it
    /// reaches the stage's control plane.
    #[test]
    fn the_dkv_switches_reach_a_stage_and_default_off() {
        assert_eq!(bootstrap(&[]).dkv_switches, super::DkvSwitches::default());
        let mut json = serde_json::to_value(bootstrap(&[])).unwrap();
        json["dkv_switches"] = serde_json::json!({
            "sequence_major_striping": true,
        });
        let switches = serde_json::from_value::<Bootstrap>(json)
            .unwrap()
            .dkv_switches;
        #[cfg(feature = "dkv")]
        {
            let mut control_plane = engine_dkv::DkvControlPlane::default();
            switches.apply(&mut control_plane);
            assert!(control_plane.sequence_major_striping);
        }
        #[cfg(not(feature = "dkv"))]
        assert!(switches.sequence_major_striping);
    }

    /// A bootstrap that names no load bounds keeps engine-dkv's defaults;
    /// named, they reach the guard the stage's tier takes, beside the shed
    /// retry.
    #[test]
    fn the_dkv_load_bounds_reach_a_stage_and_default_to_engine_dkvs() {
        assert_eq!(
            bootstrap(&[]).dkv_load_bounds,
            engine_core::DkvLoadBounds::default()
        );
        let mut json = serde_json::to_value(bootstrap(&[])).unwrap();
        json["dkv_load_bounds"] = serde_json::json!({
            "timeout_ms": 1000,
            "breaker_cooldown_ms": 1500,
            "breaker_failure_threshold": 5,
        });
        json["dkv_retry_shed_presence"] = serde_json::json!(true);
        let bootstrap = serde_json::from_value::<Bootstrap>(json).unwrap();
        assert_eq!(
            bootstrap.dkv_load_bounds,
            engine_core::DkvLoadBounds {
                timeout_ms: Some(1_000),
                breaker_cooldown_ms: Some(1_500),
                breaker_failure_threshold: Some(5),
            }
        );
        #[cfg(feature = "dkv")]
        assert_eq!(
            bootstrap.dkv_load_guard(),
            engine_dkv::DkvLoadGuard {
                timeout: std::time::Duration::from_millis(1_000),
                failure_threshold: 5,
                cooldown: std::time::Duration::from_millis(1_500),
                retry_shed_presence: true,
            }
        );
    }

    /// A bootstrap without the switches reads as all off, and a switch turned
    /// on reaches the stage.
    #[test]
    fn a_bootstrap_without_dkv_switches_reads_them_as_off() {
        let mut off = serde_json::to_value(bootstrap(&[])).unwrap();
        off.as_object_mut().unwrap().remove("dkv_switches");
        assert_eq!(
            serde_json::from_value::<Bootstrap>(off)
                .unwrap()
                .dkv_switches,
            super::DkvSwitches::default()
        );

        let mut on = bootstrap(&[]);
        on.dkv_switches.sequence_major_striping = true;
        let json = serde_json::to_value(&on).unwrap();
        assert_eq!(json["dkv_switches"]["sequence_major_striping"], true);
        assert_eq!(
            serde_json::from_value::<Bootstrap>(json)
                .unwrap()
                .dkv_switches,
            on.dkv_switches
        );
    }

    /// Every stage of an eight-stage M3.1 pipeline reads each target leaf's
    /// layers of the decoder's pages as one span per plane, and none reads
    /// the `DSpark` draft's leaf, which only the last stage holds.
    #[test]
    fn each_m3_1_stage_reads_one_span_per_plane_of_the_decoders_pages() {
        use crate::pipeline::stage_tier::{DecoderGroup, DecoderShare, decoder_slices};

        let Some(mut config) = m3_1_checkpoint_config() else {
            return;
        };
        config["eos_token_id"] = serde_json::json!([200_020]);
        let config = &serde_json::to_vec(&config).unwrap()[..];
        let mut manifest = engine_pp::testing::with_m31_dspark_draft(
            engine_pp::testing::minimax_m3_manifest(&engine_pp::testing::M31_STAGE_LAYERS, 128),
        );
        manifest.config_sha256 = digest_hex(config);
        manifest
            .checkpoint_config
            .sha256
            .clone_from(&manifest.config_sha256);
        let model = |stage| {
            let model = super::stage_model(&manifest, stage, config).unwrap();
            crate::pipeline::export::class_layout(&model, 1, &[]).0
        };
        let contract = engine_disagg::pipeline::PipelineContract::from_manifest(&manifest).unwrap();
        let share = |block_bytes: Vec<u64>| DecoderShare {
            endpoint: "tcp://decoder:5556".to_owned(),
            tenant: None,
            kv_config_hash: 7,
            groups: (block_bytes.into_iter().zip(1..))
                .map(|(block_bytes, id)| DecoderGroup {
                    id,
                    block_bytes,
                    recency: 1,
                })
                .collect(),
            handoff_digest: String::new(),
        };
        let roomy = share(vec![u64::MAX; 2]);

        for stage in 0..engine_pp::testing::M31_STAGE_LAYERS.len() {
            let slices = decoder_slices(&contract, stage, &model(stage), &roomy).unwrap();
            assert_eq!(slices.len(), 2, "stage {stage}: the target leaves only");
            for (leaf, slice) in slices.iter().enumerate() {
                let spans = slice.spans();
                assert_eq!(spans.len(), slice.arity, "stage {stage} leaf {leaf}");
                assert_eq!(
                    spans.iter().map(|span| span.len).sum::<usize>(),
                    slice.page_bytes()
                );
                assert_eq!(spans[0].complete, slice.layers[0] * slice.layer_bytes);
                assert_eq!(
                    slice.complete_layers,
                    contract
                        .layers
                        .iter()
                        .map(|layers| layers[leaf].len())
                        .sum::<usize>()
                );
            }
        }

        let slices = decoder_slices(&contract, 1, &model(1), &roomy).unwrap();
        let complete: Vec<u64> = (slices.iter())
            .map(|slice| (slice.arity * slice.complete_layers * slice.layer_bytes) as u64)
            .collect();
        assert!(decoder_slices(&contract, 1, &model(1), &share(complete.clone())).is_ok());
        let mut short = complete.clone();
        short[1] -= 1;
        assert!(
            decoder_slices(&contract, 1, &model(1), &share(short)).is_err(),
            "the decoder's page must fit its block"
        );
        assert!(
            decoder_slices(&contract, 1, &model(1), &share(complete[..1].to_vec())).is_err(),
            "every target leaf needs the decoder's group"
        );
    }

    /// The pipeline takes a decoder share only at the hand-off digest its own
    /// export advertises, which binds the checkpoint and the KV layout.
    #[test]
    fn a_decoder_share_pairs_only_at_the_pipelines_handoff_digest() {
        use crate::pipeline::{
            export,
            stage_tier::{DecoderShare, check_decoder, handoff_hex},
        };

        let manifest = engine_pp::testing::with_m31_dspark_draft(
            engine_pp::testing::minimax_m3_manifest(&engine_pp::testing::M31_STAGE_LAYERS, 128),
        );
        let model = export::complete_model(&manifest).unwrap();
        let (layout, windows) = export::class_layout(&model, 1, &[]);
        let (_, digest) = export::handoff_digest(&manifest, layout, &windows).unwrap();
        let mut share = DecoderShare {
            endpoint: "tcp://decoder:5556".to_owned(),
            tenant: None,
            kv_config_hash: 7,
            groups: Vec::new(),
            handoff_digest: handoff_hex(&digest).to_ascii_uppercase(),
        };
        check_decoder(&digest, &share).expect("the pipeline's own digest");

        share.handoff_digest = handoff_hex(&[0; 32]);
        assert!(
            check_decoder(&digest, &share).is_err(),
            "another checkpoint or layout"
        );
    }

    /// A build without the `dkv` feature brings no stage tier up even with
    /// an endpoint configured: the stage serves without one — missing every
    /// lookup, failing every transfer — rather than trusting a tier the
    /// build cannot mount. The share a `dkv` build keys is pinned by the
    /// identity tests in `stage_tier`.
    #[cfg(not(feature = "dkv"))]
    #[test]
    fn a_build_without_dkv_brings_no_stage_tier_up_even_with_an_endpoint() {
        let ts = engine_kv::pool::testing::TestSpec::new().full("msa", 2);
        let cache = engine_kv::UnifiedKvCache::for_test(ts.spec(), ts.pool_bytes(40));
        let mut rt = engine_rt::RuntimeBridge::new();
        let manifest =
            engine_pp::testing::minimax_m3_manifest(&engine_pp::testing::M31_STAGE_LAYERS, 128);
        let mut bootstrap = bootstrap(&[]);
        bootstrap.dkv_endpoint = Some("ipc:///tmp/dkv.sock".into());
        let identity = super::StageIdentity::Manifest {
            manifest: &manifest,
            vision: None,
        };
        assert!(
            super::stage_tier(&mut rt, &cache, &identity, None, &bootstrap, (0, 8))
                .expect("a dKV tier is best effort")
                .is_none(),
            "a no-dkv build must serve without a stage tier"
        );
    }
}
