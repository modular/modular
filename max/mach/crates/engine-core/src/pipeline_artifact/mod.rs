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
//! The pipeline artifact: a `.m` directory MAX Pipelines exports once and the
//! engine serves from, in place of separate MEF paths and sidecars.
//!
//! The directory holds `metadata.json` (provenance and a sha256 per file),
//! `artifact.json` (one section per pipeline component), and the files those
//! sections reference. Each section the engine reads has a module here, as it
//! has one in the Python writer, `max/python/max/_artifact/`; the loader skips
//! the other sections until the engine consumes them.

mod batch_processor;
mod block_diffusion;
mod engine_config;
mod format_spec;
mod kv_cache;
mod metadata;
mod model;
mod sampling_defaults;
#[cfg(any(test, feature = "test-util"))]
pub mod test_support;
mod tokenizer;
mod transfer_identity;
mod vision;
mod weight_census;
mod weight_loader;

use std::{
    collections::BTreeMap,
    ffi::OsStr,
    path::{Path, PathBuf},
};

pub use engine_batch::Layout;
pub use engine_config::{
    CaptureConfig, CapturedHostInput, DeviceSpec, DeviceType, DraftProposal, EngineConfig,
    EngineSamplingConfig, EngineSpeculativeConfig, EngineWatermarkConfig, HostInputMode,
    ParallelConfig, PipelineStage, PrefillContextParallel, Proposer, StepLimits,
};
use kv_cache::StageCaches;
pub use kv_cache::{
    CacheDispatch, ContextParallel, KVCache, KVCacheLayout, KVCacheQuantization, KVPoolGroup,
    KVPoolLeaf, MHAKVCache, MLAKVCache, RecurrentStateCache, RegionCheckpoint, SparseKvForm,
    StateRegion,
};
pub use metadata::{ARTIFACT_VERSION, ArtifactMetadata, ExportHost, HuggingFaceRef};
pub use model::{CompiledGraph, FixedKv, GraphRole};
pub use sampling_defaults::SamplingDefaults;
pub use tokenizer::TokenizerIds;
pub use transfer_identity::ARTIFACT_MODEL_PREFIX;
pub use vision::VisionMetadata;
pub use weight_census::{CensusDiff, CheckpointCensus, TensorRecord, WeightCensus, census_sha256};
pub use weight_loader::{Adapted, CheckpointRole, WeightEntry, WeightNaming, WeightTransform};

use crate::{diffusion::is_clean_relative_path, mef_hash::mef_sha256, ready_batch::LogitRows};

/// Provenance and file checksums, written last at export.
pub const METADATA_FILE: &str = "metadata.json";
/// The component sections.
pub const ARTIFACT_FILE: &str = "artifact.json";
/// The extension every artifact directory carries.
pub const ARTIFACT_EXTENSION: &str = "m";

/// A loaded, hash-verified pipeline artifact.
#[derive(Clone, Debug, PartialEq)]
pub struct PipelineArtifact {
    pub dir: PathBuf,
    pub metadata: ArtifactMetadata,
    /// The graph of every role `artifact.json` lists once, keyed by role:
    /// every graph of an artifact of the whole decoder.
    pub graphs: BTreeMap<String, CompiledGraph>,
    /// The maximum of each symbolic dim of a per-step input, keyed by dim
    /// name. Empty when the artifact has no `batch_processor` section.
    pub dims: BTreeMap<String, i64>,
    /// The rows the decoder's head gathers, as the export declared; `None`
    /// when the artifact records no kind, which only a graph that stages no
    /// rows needs.
    pub logit_row_kind: Option<LogitRows>,
    pub engine_config: EngineConfig,
    /// The whole decoder's KV caches. A pipeline artifact keeps only the
    /// page size here, and each stage's caches in [`Self::stage_kv_caches`].
    pub kv_cache: KVCacheLayout,
    /// A pipeline artifact's graphs of each role it lists per stage, in
    /// stage order, `None` where a stage runs none. Empty for an artifact of
    /// the whole decoder.
    pub stage_graphs: BTreeMap<String, Vec<Option<CompiledGraph>>>,
    /// A pipeline artifact's KV caches of each stage, in stage order. Empty
    /// for an artifact of the whole decoder.
    pub stage_kv_caches: Vec<KVCacheLayout>,
    pub sampling_defaults: SamplingDefaults,
    /// The checkpoint's `FormatSpec` document, or `None` when the export named
    /// none.
    pub format_spec: Option<PathBuf>,
    /// The entries that name each graph's weights. Empty when the export
    /// names none.
    pub weight_naming: WeightNaming,
    /// The census of each checkpoint the export built on, which the served
    /// checkpoints are checked against; `None` for an artifact exported
    /// before MAX recorded one.
    pub weight_census: Option<WeightCensus>,
    /// How the model's media is laid out and spliced into its prompt; `None`
    /// for an artifact that serves no media.
    pub vision: Option<VisionMetadata>,
    /// The canvas geometry and denoise schedule of the artifact's
    /// `block_diffusion` graph; `None` for an artifact that carries none.
    pub block_diffusion: Option<crate::block_diffusion::BlockDiffusionParams>,
    /// The tokenizer's vocabulary sizes and EOS ids; `None` for an artifact
    /// exported without a `tokenizer` section.
    pub tokenizer: Option<TokenizerIds>,
}

/// The decoder an engine runs from an artifact, the whole decoder or one
/// pipeline stage's part of it ([`PipelineArtifact::stage`]): its graphs,
/// its KV caches and the speculative decoding it runs.
#[derive(Clone, Copy, Debug)]
pub struct ArtifactDecoder<'a> {
    artifact: &'a PipelineArtifact,
    /// The pipeline stage, for a decoder cut into stages.
    stage: Option<usize>,
}

impl<'a> ArtifactDecoder<'a> {
    /// The artifact the decoder is read from.
    #[must_use]
    pub fn artifact(self) -> &'a PipelineArtifact {
        self.artifact
    }

    /// The decoder's graph of `role`: a stage's own, else the one the
    /// artifact lists once.
    #[must_use]
    pub fn graph(self, role: GraphRole) -> Option<&'a CompiledGraph> {
        let own = self.stage.and_then(|stage| {
            (self.artifact.stage_graphs.get(role.as_str()))?
                .get(stage)?
                .as_ref()
        });
        own.or_else(|| self.artifact.graph(role))
    }

    /// The role of the graph that runs every forward: the fused
    /// speculative-decoding graph when the decoder has one, else the decoder.
    #[must_use]
    pub fn role(self) -> GraphRole {
        if self.graph(GraphRole::SpecDecoder).is_some() {
            GraphRole::SpecDecoder
        } else {
            GraphRole::Decoder
        }
    }

    /// The transform that names `checkpoint`'s weights in the decoder's
    /// `role` graph: a stage's own, else the one the artifact lists once.
    /// `None` when the artifact names none.
    #[must_use]
    pub fn weight_transform(
        self,
        role: GraphRole,
        checkpoint: CheckpointRole,
    ) -> Option<&'a WeightTransform> {
        let naming = &self.artifact.weight_naming;
        match self.stage {
            Some(stage) => naming.stage_transform(role, stage, checkpoint),
            None => naming.transform(role, checkpoint),
        }
    }

    /// The decoder's KV caches.
    #[must_use]
    pub fn kv_cache(self) -> &'a KVCacheLayout {
        match self.stage {
            Some(stage) => &self.artifact.stage_kv_caches[stage],
            None => &self.artifact.kv_cache,
        }
    }

    /// The speculative decoding the decoder runs: the artifact's, when its
    /// forward is the fused speculative-decoding graph.
    #[must_use]
    pub fn speculative(self) -> Option<&'a EngineSpeculativeConfig> {
        (self.role() == GraphRole::SpecDecoder)
            .then_some(self.artifact.engine_config.speculative.as_ref())
            .flatten()
    }
}

/// What each artifact format version changed, as MAX's `FORMAT_CHANGES`
/// records it, so a refusal names every change since the artifact's version.
const FORMAT_CHANGES: &[(u32, &str)] = &[
    (
        2,
        "engine_config records the parallel layout, the capture limits and the speculative \
         facts, and the overlap helpers are model roles",
    ),
    (
        3,
        "each KV cache records the dispatch descriptor an engine boots with",
    ),
    (
        4,
        "the fast-tokenizer tables live in the artifact, beside the LICENSE and README.md \
         every artifact carries",
    ),
    (
        5,
        "engine_config's capture limits drop max_batch_size: graphs without step limits \
         capture every batch size",
    ),
    (
        6,
        "weight_loader can name a stage's graph's weights per stage, and stages that compile \
         to one program share its MEF",
    ),
    (
        7,
        "decoder heads name their output leaves logits and tap declarations, and a decoder \
         takes logit_rows or no row input where it took return_n_logits",
    ),
];

/// The file every artifact carries the MAX License in. The load refuses an
/// artifact whose `metadata.json` does not bind it.
pub const LICENSE_FILE: &str = "LICENSE";

/// Refuses an artifact of a format version other than [`ARTIFACT_VERSION`],
/// naming what changed since an older one.
fn check_version(dir: &Path, metadata: &ArtifactMetadata) -> Result<(), String> {
    let version = metadata.artifact_version;
    if version == ARTIFACT_VERSION {
        return Ok(());
    }
    let exported = format!(
        "{} was exported by MAX {} in artifact format {version}",
        dir.display(),
        metadata.max_version
    );
    if version > ARTIFACT_VERSION {
        return Err(format!(
            "{exported}, which this engine (format {ARTIFACT_VERSION}) cannot read. Upgrade \
             the engine, or export the artifact with the MAX it ships with."
        ));
    }
    let changes: Vec<&str> = FORMAT_CHANGES
        .iter()
        .filter(|(at, _)| *at > version)
        .map(|(_, change)| *change)
        .collect();
    Err(format!(
        "{exported}. The artifact format has changed significantly since, and this engine \
         (format {ARTIFACT_VERSION}) reads only the new one: {}. Regenerate the artifact with \
         `max export` from the matching version of MAX.",
        changes.join("; ")
    ))
}

impl PipelineArtifact {
    /// True when `path` names an artifact directory by its extension.
    #[must_use]
    pub fn is_artifact_path(path: &Path) -> bool {
        path.extension() == Some(OsStr::new(ARTIFACT_EXTENSION))
    }

    /// Whether the artifact directory at `path` says its decoder is cut into
    /// pipeline stages. Only a launcher choosing the pipeline supervisor over
    /// the regular boot reads it: nothing is hash-checked here, and the boot
    /// it picks loads and verifies the artifact before serving it. Anything
    /// unreadable reads as false, which leaves the regular boot to name the
    /// problem.
    #[must_use]
    pub fn declares_stages(path: &Path) -> bool {
        if !Self::is_artifact_path(path) {
            return false;
        }
        let Ok(sections) = read_json::<serde_json::Value>(&path.join(ARTIFACT_FILE)) else {
            return false;
        };
        sections["engine_config"]["pipeline_partition"]
            .as_array()
            .is_some_and(|sizes| !sizes.is_empty())
    }

    /// Load the artifact of a whole decoder in `dir`: every file listed in
    /// `metadata.json` must hash to its recorded sha256 before any section is
    /// read, so a file changed or replaced after export is refused rather
    /// than served.
    ///
    /// # Errors
    /// A human-readable message naming the first missing or modified file,
    /// parse failure, or malformed `model` section, or an artifact of a
    /// decoder cut into pipeline stages.
    pub fn load(dir: &Path) -> Result<Self, String> {
        let artifact = Self::read(dir)?;
        match artifact.num_stages() {
            0 => Ok(artifact),
            stages => Err(format!(
                "{}: it holds a decoder cut into {stages} pipeline stages; serve it with \
                 `engine-cli --model` naming it",
                dir.display()
            )),
        }
    }

    /// Load the artifact of a decoder cut into pipeline stages in `dir`,
    /// hash-checked as [`Self::load`] checks it.
    ///
    /// # Errors
    /// As [`Self::load`], or an artifact of the whole decoder.
    pub fn load_pipeline(dir: &Path) -> Result<Self, String> {
        let artifact = Self::read(dir)?;
        if artifact.num_stages() == 0 {
            return Err(format!(
                "{}: it holds the whole decoder, not pipeline stages",
                dir.display()
            ));
        }
        Ok(artifact)
    }

    fn read(dir: &Path) -> Result<Self, String> {
        let (metadata, mut sections, stale) = Self::verified_sections(dir)?;
        let graphs = model::read_graphs(dir, &metadata, sections.remove("model"))?;
        let engine_config: EngineConfig =
            take_section(&mut sections, dir, "engine_config", &stale)?;
        engine_config
            .validate()
            .map_err(|e| format!("{}: engine_config: {e}; {stale}", dir.display()))?;
        let (kv_cache, stage_kv_caches) = read_kv_caches(
            &mut sections,
            dir,
            engine_config.pipeline_stages().len(),
            &stale,
        )?;
        for layout in std::iter::once(&kv_cache).chain(&stage_kv_caches) {
            layout
                .check_context_parallel(&engine_config.parallel)
                .map_err(|e| format!("{}: kv_cache: {e}; {stale}", dir.display()))?;
        }
        let sampling_defaults: SamplingDefaults =
            take_section(&mut sections, dir, "sampling_defaults", &stale)?;

        let (dims, logit_row_kind) =
            batch_processor::read_dims(dir, sections.remove("batch_processor"))?;
        let format_spec =
            format_spec::read_document(dir, &metadata, sections.remove("format_spec"))?;
        let weight_naming = sections
            .remove("weight_loader")
            .map(serde_json::from_value::<WeightNaming>)
            .transpose()
            .map_err(|e| format!("{}: malformed weight_loader section: {e}", dir.display()))?
            .unwrap_or_default();
        let weight_census = weight_census::read(dir, &metadata, sections.remove("weight_census"))?;
        let vision = sections
            .remove("vision")
            .map(|section| vision::read_vision(dir, &metadata, section))
            .transpose()
            .map_err(|e| format!("{}: vision section: {e}", dir.display()))?;
        let block_diffusion = sections
            .remove("block_diffusion")
            .map(|section| block_diffusion::read_block_diffusion(dir, &metadata, section))
            .transpose()
            .map_err(|e| format!("{}: block_diffusion section: {e}", dir.display()))?;
        let tokenizer = sections
            .remove("tokenizer")
            .map(|section| tokenizer::read_tokenizer(&metadata, section))
            .transpose()
            .map_err(|e| format!("{}: tokenizer section: {e}", dir.display()))?;

        Ok(Self {
            dir: dir.to_path_buf(),
            metadata,
            graphs: graphs.roles,
            dims,
            logit_row_kind,
            engine_config,
            kv_cache,
            stage_graphs: graphs.stages,
            stage_kv_caches,
            sampling_defaults,
            format_spec,
            weight_naming,
            weight_census,
            vision,
            block_diffusion,
            tokenizer,
        })
    }

    /// The metadata and sections of the artifact in `dir`, once every file
    /// `metadata.json` lists hashes to its recorded sha256, and what to tell
    /// an operator whose artifact is stale.
    fn verified_sections(
        dir: &Path,
    ) -> Result<
        (
            ArtifactMetadata,
            serde_json::Map<String, serde_json::Value>,
            String,
        ),
        String,
    > {
        if !Self::is_artifact_path(dir) {
            return Err(format!(
                "{} is not a pipeline artifact: expected a .{ARTIFACT_EXTENSION} directory",
                dir.display()
            ));
        }
        if !dir.is_dir() {
            return Err(format!(
                "pipeline artifact {} does not exist",
                dir.display()
            ));
        }
        let metadata: ArtifactMetadata = read_json(&dir.join(METADATA_FILE))?;
        let stale = format!(
            "re-export the artifact (it was exported by MAX {})",
            metadata.max_version
        );
        check_version(dir, &metadata)?;
        for (name, expected) in &metadata.files {
            // `Path::join` honors absolute paths and `..`; an unchecked name
            // could hash-bind and then serve an arbitrary host file.
            if !is_clean_relative_path(name) {
                return Err(format!(
                    "{}: file {name:?} must be a relative path inside the artifact",
                    dir.display()
                ));
            }
            let path = dir.join(name);
            let path_str = path
                .to_str()
                .ok_or_else(|| format!("non-UTF-8 artifact path {}", path.display()))?;
            if !path.is_file() {
                return Err(format!("{}: missing file {name}; {stale}", dir.display()));
            }
            if mef_sha256(path_str)? != *expected {
                return Err(format!(
                    "{}: {name} does not match its recorded sha256; it was modified \
                     after export. {stale}",
                    dir.display()
                ));
            }
        }
        for required in [ARTIFACT_FILE, LICENSE_FILE] {
            if !metadata.files.contains_key(required) {
                return Err(format!(
                    "{}: {METADATA_FILE} does not list {required}; {stale}",
                    dir.display()
                ));
            }
        }

        let sections = read_json(&dir.join(ARTIFACT_FILE))?;
        Ok((metadata, sections, stale))
    }

    /// The graph serving `role`, if the artifact carries one.
    #[must_use]
    pub fn graph(&self, role: GraphRole) -> Option<&CompiledGraph> {
        self.graphs.get(role.as_str())
    }

    /// The decoder of an artifact of the whole decoder.
    #[must_use]
    pub fn decoder(&self) -> ArtifactDecoder<'_> {
        ArtifactDecoder {
            artifact: self,
            stage: None,
        }
    }

    /// How many pipeline stages the decoder is cut into: none for an
    /// artifact of the whole decoder.
    #[must_use]
    pub fn num_stages(&self) -> usize {
        self.stage_kv_caches.len()
    }

    /// Whether the artifact serves images: it records a vision graph, and is
    /// not a block-diffusion artifact, whose vision tower no request uses.
    #[must_use]
    pub fn serves_images(&self) -> bool {
        self.graph(GraphRole::Vision).is_some() && self.block_diffusion.is_none()
    }

    /// Pipeline stage `index`'s part of the decoder, or `None` past the last
    /// stage.
    #[must_use]
    pub fn stage(&self, index: usize) -> Option<ArtifactDecoder<'_>> {
        (index < self.num_stages()).then_some(ArtifactDecoder {
            artifact: self,
            stage: Some(index),
        })
    }

    /// Each pipeline stage's part of the decoder, in stage order.
    pub fn stages(&self) -> impl Iterator<Item = ArtifactDecoder<'_>> {
        (0..self.num_stages()).map(|index| ArtifactDecoder {
            artifact: self,
            stage: Some(index),
        })
    }

    /// A digest of the export: the MAX build, the checkpoint revisions it
    /// names and the sha256 `metadata.json` binds each file to, every graph
    /// among them. Any re-export whose files moved changes it; the export
    /// time does not.
    #[must_use]
    pub fn export_digest(&self) -> String {
        use std::fmt::Write as _;

        use sha2::{Digest as _, Sha256};
        let metadata = &self.metadata;
        let mut text = format!("artifact/v1\nmax={}\n", metadata.max_version);
        for source in &metadata.model_sources {
            let _ = writeln!(
                text,
                "source={}@{}:{}",
                source.repo_id,
                source.revision,
                source.path.as_deref().unwrap_or("-")
            );
        }
        for (name, sha256) in &metadata.files {
            let _ = writeln!(text, "file.{name}={sha256}");
        }
        format!("{:x}", Sha256::digest(text.as_bytes()))
    }

    /// A digest of what decides whether two engines' KV blocks are
    /// interchangeable: the engine build `engine_commit` names, the MAX
    /// build, the checkpoint revisions the export names, the settings it
    /// was exported with ([`ArtifactMetadata`]'s export inputs share key)
    /// and the whole decoder's KV cache records ([`KVCacheLayout`]'s share
    /// key). It names no file and no expert parallel node, so the exports of
    /// one model for different nodes, whose graphs hold different expert
    /// shards, agree.
    ///
    /// The engine build stands in for the commit that exported the artifact,
    /// which the export does not record: an artifact is served only by the
    /// build that exported it, and two builds of one MAX version can write
    /// different values under the same records.
    ///
    /// # Errors
    /// An export that names no checkpoint, which has only its files to key
    /// on ([`Self::export_digest`]).
    pub fn kv_share_digest(&self, engine_commit: &str) -> Result<String, String> {
        use sha2::{Digest as _, Sha256};
        let model = self.transfer_model_id()?;
        let text = format!(
            "artifact-kv-share/v1\n{model}\nengine={engine_commit}\n{}{}",
            self.metadata.export_inputs_share_key(),
            self.kv_cache.share_key()
        );
        Ok(format!("{:x}", Sha256::digest(text.as_bytes())))
    }
}

/// Removes the `name` section from `sections` and parses it. `missing` says
/// what to do about an artifact without it.
fn take_section<T: serde::de::DeserializeOwned>(
    sections: &mut serde_json::Map<String, serde_json::Value>,
    dir: &Path,
    name: &str,
    missing: &str,
) -> Result<T, String> {
    let section = sections.remove(name).ok_or_else(|| {
        format!(
            "{}: {ARTIFACT_FILE} has no {name} section; {missing}",
            dir.display()
        )
    })?;
    serde_json::from_value(section)
        .map_err(|e| format!("{}: malformed {name} section: {e}", dir.display()))
}

/// The decoder's KV caches in `dir`'s `kv_cache` section and, for a decoder
/// cut into `num_stages` pipeline stages, each stage's; the decoder's then
/// hold only the page size.
///
/// # Errors
/// A missing or malformed `kv_cache` section, or one whose stage caches are
/// not the partition's stage count.
fn read_kv_caches(
    sections: &mut serde_json::Map<String, serde_json::Value>,
    dir: &Path,
    num_stages: usize,
    stale: &str,
) -> Result<(KVCacheLayout, Vec<KVCacheLayout>), String> {
    if num_stages == 0 {
        return Ok((take_section(sections, dir, "kv_cache", stale)?, Vec::new()));
    }
    let StageCaches {
        page_size,
        stage_caches,
    } = take_section(sections, dir, "kv_cache", stale)?;
    if stage_caches.len() != num_stages {
        return Err(format!(
            "{}: engine_config.pipeline_partition names {num_stages} stages, but kv_cache \
             records {} stages' caches; {stale}",
            dir.display(),
            stage_caches.len()
        ));
    }
    let stages = (stage_caches.into_iter())
        .map(|caches| KVCacheLayout { page_size, caches })
        .collect();
    let decoder = KVCacheLayout {
        page_size,
        caches: Vec::new(),
    };
    Ok((decoder, stages))
}

fn read_json<T: serde::de::DeserializeOwned>(path: &Path) -> Result<T, String> {
    let raw = std::fs::read_to_string(path)
        .map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    serde_json::from_str(&raw).map_err(|e| format!("cannot parse {}: {e}", path.display()))
}

#[cfg(test)]
mod tests {
    use super::{
        test_support::{graphs, temp_artifact, write_artifact},
        *,
    };

    #[test]
    fn loads_graphs_and_resolves_paths() {
        let dir = write_artifact(
            &temp_artifact("load"),
            &graphs(),
            // Sections the engine does not read yet are skipped, not refused.
            &serde_json::json!({"pipeline": {"chat_template_override": null}}),
        );
        let artifact = PipelineArtifact::load(&dir).expect("load artifact");
        let decoder = artifact.graph(GraphRole::Decoder).expect("decoder graph");
        assert_eq!(decoder.mef_path, dir.join("decoder/model.mef"));
        assert_eq!(decoder.inputs[0].dtype, "int64");
        let inputs = decoder
            .input_tree()
            .expect("build the decoder's input tree")
            .expect("a named input tree");
        let leaves = engine_batch::tree::leaves(&inputs);
        assert_eq!(leaves.len(), 1);
        assert_eq!(leaves[0].0, "batch.tokens");
        assert_eq!(decoder.output_tree(), Ok(None));
        let sampler = artifact.graph(GraphRole::Sampler).expect("sampler graph");
        assert_eq!(sampler.inputs.len(), 9);
        assert!(sampler.inputs[0].buffer);
        assert_eq!(sampler.input_tree(), Ok(None));
        assert!(artifact.graph(GraphRole::Sampler).is_some());
        assert!(artifact.graph(GraphRole::Vision).is_none());
        assert_eq!(
            artifact.metadata.model_sources[0].repo_id,
            "google/gemma-4-31B-it"
        );
        assert!(artifact.dims.is_empty());
        assert!(artifact.weight_naming.is_empty());
        std::fs::remove_dir_all(&dir).expect("remove artifact");
    }

    /// A pipeline artifact lists each stage's decoder graph and caches, and
    /// the graphs every stage shares once. A stage reads its own graphs,
    /// then the shared ones, and runs the speculation only with the fused
    /// speculative graph.
    #[test]
    fn loads_each_stage_of_a_pipeline_artifact() {
        let mut engine_config = test_support::engine_config();
        engine_config["pipeline_partition"] = serde_json::json!([16, 16]);
        engine_config["speculative"] = test_support::speculative("greedy", "argmax");
        let mha = test_support::mha_cache;
        let dir = write_artifact(
            &temp_artifact("stages"),
            &[
                ("decoder", b"decoder mef"),
                ("sampler", b"sampler mef"),
                ("spec_decoder", b"spec mef"),
            ],
            &serde_json::json!({
                "engine_config": engine_config,
                "kv_cache": {"page_size": 128, "stage_caches": [[mha("", 16)], [mha("t", 16)]]},
            }),
        );
        let file = dir.join(ARTIFACT_FILE);
        let mut sections: serde_json::Value = read_json(&file).expect("read sections");
        let model = &mut sections["model"];
        model["decoder"] = serde_json::json!([model["decoder"].take(), null]);
        model["spec_decoder"] = serde_json::json!([null, model["spec_decoder"].take()]);
        std::fs::write(&file, sections.to_string()).expect("write sections");
        let mut names = vec![ARTIFACT_FILE.to_string()];
        names
            .extend(["decoder", "sampler", "spec_decoder"].map(|role| format!("{role}/model.mef")));
        test_support::write_metadata(&dir, &names);

        assert!(PipelineArtifact::declares_stages(&dir));
        let err = PipelineArtifact::load(&dir).expect_err("the whole decoder is not there");
        assert!(err.contains("2 pipeline stages"), "{err}");
        let artifact = PipelineArtifact::load_pipeline(&dir).expect("load stages");
        assert_eq!(artifact.graphs.keys().collect::<Vec<_>>(), ["sampler"]);
        assert!(artifact.kv_cache.caches.is_empty());
        let stages: Vec<_> = artifact.stages().collect();
        assert!(stages[0].graph(GraphRole::Sampler).is_some());
        assert_eq!(stages[0].role(), GraphRole::Decoder);
        assert_eq!(stages[1].role(), GraphRole::SpecDecoder);
        assert!(stages[0].speculative().is_none());
        assert!(stages[1].speculative().is_some());
        assert_ne!(stages[0].kv_cache().caches, stages[1].kv_cache().caches);
        std::fs::remove_dir_all(&dir).expect("remove artifact");
    }

    /// The digest follows the export's files, MAX build and checkpoint
    /// revisions, and not when it was exported.
    #[test]
    fn the_export_digest_follows_what_the_export_bound() {
        let dir = write_artifact(&temp_artifact("digest"), &graphs(), &serde_json::json!({}));
        let artifact = PipelineArtifact::load(&dir).expect("load artifact");
        std::fs::remove_dir_all(&dir).expect("remove artifact");
        let digest = artifact.export_digest();
        assert_eq!(digest.len(), 64);
        let changed = |edit: fn(&mut ArtifactMetadata)| {
            let mut artifact = artifact.clone();
            edit(&mut artifact.metadata);
            artifact.export_digest()
        };
        assert_eq!(
            changed(|m| m.export_time = "later".into()),
            digest,
            "the export time"
        );
        for (what, edit) in [
            (
                "a graph",
                (|m: &mut ArtifactMetadata| {
                    let sha = m.files.values_mut().next().expect("a file");
                    *sha = "0".repeat(64);
                }) as fn(&mut ArtifactMetadata),
            ),
            ("the MAX build", |m| m.max_version.push_str(".1")),
            ("the checkpoint revision", |m| {
                m.model_sources[0].revision = "another".into();
            }),
        ] {
            assert_ne!(changed(edit), digest, "{what}");
        }
    }

    /// Two expert parallel nodes' exports of one model differ only in the
    /// graphs that hold their expert shards and in the node they name, and
    /// share KV. A different engine build, MAX build, checkpoint revision,
    /// export setting or KV cache does not.
    #[test]
    #[allow(clippy::too_many_lines)]
    fn the_kv_share_digest_follows_the_checkpoint_and_the_caches_not_the_graphs() {
        const COMMIT: &str = "0123456789abcdef0123456789abcdef01234567";
        fn mha(artifact: &mut PipelineArtifact) -> &mut MHAKVCache {
            let KVCache::Mha(cache) = &mut artifact.kv_cache.caches[0] else {
                unreachable!("the fixture's cache is MHA")
            };
            cache
        }

        fn runtime(artifact: &mut PipelineArtifact) -> &mut serde_json::Value {
            let inputs = artifact.metadata.export_inputs.as_mut();
            &mut inputs.expect("the fixture's export inputs")["pipeline"]["runtime"]
        }

        let load = |test: &str, decoder: &'static [u8], ep_node_id: u32| {
            let dir = write_artifact(
                &temp_artifact(test),
                &[("decoder", decoder), ("sampler", b"sampler mef")],
                &serde_json::json!({}),
            );
            let mut artifact = PipelineArtifact::load(&dir).expect("load artifact");
            std::fs::remove_dir_all(&dir).expect("remove artifact");
            artifact.metadata.export_inputs = Some(serde_json::json!({
                "pipeline": {
                    "model": {
                        "model_path": "google/gemma-4-31B-it",
                        "quantization_encoding": "bfloat16",
                    },
                    "runtime": {"ep_node_id": ep_node_id, "ep_size": 16, "prefer_module_v3": true},
                },
            }));
            artifact
        };
        let node0 = load("kv-share-node0", b"decoder mef, experts 0-63", 0);
        let node1 = load("kv-share-node1", b"decoder mef, experts 64-127", 1);
        assert_ne!(node0.export_digest(), node1.export_digest());
        let digest = node0.kv_share_digest(COMMIT).expect("a named checkpoint");
        assert_eq!(digest.len(), 64);
        assert_eq!(
            node1.kv_share_digest(COMMIT).as_ref(),
            Ok(&digest),
            "another node's shard"
        );
        assert_ne!(digest, node0.export_digest());
        assert_ne!(
            node0.kv_share_digest(&"f".repeat(40)).as_ref(),
            Ok(&digest),
            "another engine build"
        );

        let changed = |edit: fn(&mut PipelineArtifact)| {
            let mut artifact = node0.clone();
            edit(&mut artifact);
            artifact
                .kv_share_digest(COMMIT)
                .expect("a named checkpoint")
        };
        for (what, edit) in [
            (
                "the MAX build",
                (|a: &mut PipelineArtifact| a.metadata.max_version.push_str(".1"))
                    as fn(&mut PipelineArtifact),
            ),
            ("the checkpoint revision", |a| {
                a.metadata.model_sources[0].revision = "b".repeat(40);
            }),
            ("another checkpoint", |a| {
                a.metadata.model_sources[0].repo_id = "google/gemma-4-12B-it".into();
            }),
            ("the KV dtype", |a| mha(a).dtype = "float8_e4m3fn".into()),
            ("the page bytes", |a| mha(a).leaves[0].bytes_per_page /= 2),
            ("the layer count", |a| mha(a).num_layers += 1),
            ("the page size", |a| a.kv_cache.page_size = 256),
            ("another quantization", |a| {
                let inputs = a.metadata.export_inputs.as_mut().expect("export inputs");
                inputs["pipeline"]["model"]["quantization_encoding"] = "float8_e4m3fn".into();
            }),
            ("the ModuleV2 export", |a| {
                runtime(a)["prefer_module_v3"] = false.into();
            }),
            ("an export without its settings", |a| {
                a.metadata.export_inputs = None;
            }),
        ] {
            assert_ne!(changed(edit), digest, "{what}");
        }
        for (what, edit) in [
            (
                "the export time",
                (|a: &mut PipelineArtifact| a.metadata.export_time = "later".into())
                    as fn(&mut PipelineArtifact),
            ),
            ("the cache's name", |a| mha(a).name = "renamed".into()),
            ("the dispatch record", |a| {
                mha(a).dispatch = Some(CacheDispatch {
                    kind: "mha".into(),
                    ..CacheDispatch::default()
                });
            }),
        ] {
            assert_eq!(changed(edit), digest, "{what}");
        }

        let mut unnamed = node0.clone();
        unnamed.metadata.model_sources.clear();
        let err = unnamed
            .kv_share_digest(COMMIT)
            .expect_err("an export that names no checkpoint has only its files");
        assert!(err.contains("records no model source"), "{err}");
    }

    /// The share key of a fixed export of every cache kind. Engines of two
    /// builds share blocks only when their keys agree, so a change here
    /// rekeys every share in production. Bump `artifact-kv-share/v1` with
    /// it, then update the literal.
    #[test]
    #[allow(clippy::too_many_lines)]
    fn the_kv_share_digest_of_a_fixed_export_does_not_move() {
        let leaf = |leaf_id: &str, group, bytes_per_page| KVPoolLeaf {
            leaf_id: leaf_id.into(),
            group,
            window_size: None,
            bytes_per_page,
            stride_alignment: None,
            request_private: false,
            replayed_window: false,
            sparse_offload: false,
        };
        let dir = write_artifact(
            &temp_artifact("kv-share-pin"),
            &graphs(),
            &serde_json::json!({}),
        );
        let mut artifact = PipelineArtifact::load(&dir).expect("load artifact");
        std::fs::remove_dir_all(&dir).expect("remove artifact");
        artifact.metadata.max_version = "26.1.0.dev0".into();
        artifact.metadata.export_inputs = Some(serde_json::json!({
            "pipeline": {
                "model": {"model_path": "org/model", "quantization_encoding": "float8_e4m3fn"},
                "runtime": {"ep_node_id": 1, "ep_size": 16, "prefer_module_v3": true},
            },
        }));
        artifact.metadata.model_sources = vec![HuggingFaceRef {
            repo_id: "org/model".into(),
            revision: "a".repeat(40),
            path: None,
        }];
        artifact.kv_cache = KVCacheLayout {
            page_size: 128,
            caches: vec![
                KVCache::Mha(MHAKVCache {
                    name: "attention".into(),
                    dtype: "float8_e4m3fn".into(),
                    num_layers: 4,
                    held_layers: None,
                    n_kv_heads: 8,
                    num_q_heads: Some(64),
                    attention_mask_window: None,
                    head_dim: 128,
                    v_head_dim: None,
                    window_size: Some(4096),
                    allow_kv_head_replication: false,
                    slots_per_page: 128,
                    stride_alignment: Some(256),
                    scratch: false,
                    kvcache_quant_config: Some(KVCacheQuantization {
                        scale_dtype: "float32".into(),
                        quantization_granularity: 128,
                        fp8_tail_dim: 0,
                    }),
                    speculative_method: Some("mtp".into()),
                    num_draft_tokens: 3,
                    leaves: vec![leaf("swa", KVPoolGroup::SlidingWindow, 1 << 20)],
                    context_parallel: Some(ContextParallel {
                        degree: 2,
                        interleave: 64,
                    }),
                    dispatch: None,
                }),
                KVCache::Mla(MLAKVCache {
                    name: "mla".into(),
                    dtype: "bfloat16".into(),
                    num_layers: 2,
                    held_layers: None,
                    num_q_heads: 128,
                    head_dim: 576,
                    v_head_dim: Some(512),
                    window_size: None,
                    slots_per_page: 64,
                    sparse_indices_stride: Some(2048),
                    sparse_kv_form: Some(SparseKvForm::ScaledFp8),
                    stride_alignment: None,
                    scratch: false,
                    kvcache_quant_config: None,
                    speculative_method: None,
                    num_draft_tokens: 0,
                    leaves: vec![leaf("full", KVPoolGroup::Full, 147_456)],
                    context_parallel: None,
                    dispatch: None,
                }),
                KVCache::Recurrent(RecurrentStateCache {
                    name: "ssm".into(),
                    regions: vec![StateRegion {
                        leaf_id: "conv".into(),
                        num_layers: 3,
                        held_layers: None,
                        row_shape: vec![4, 2048],
                        dtype: "bfloat16".into(),
                        scratch: false,
                        checkpoint: RegionCheckpoint::Written { granularity: 256 },
                    }],
                    leaves: vec![leaf("conv", KVPoolGroup::Recurrent, 49_152)],
                    checkpoint_slots: 4,
                }),
            ],
        };
        assert_eq!(
            artifact
                .kv_share_digest("0123456789abcdef0123456789abcdef01234567")
                .expect("a named checkpoint"),
            "f778661acaed77e6bb5a0415defc564c7f39a8e3a3f91d86be67751639244695"
        );
    }

    #[test]
    fn loads_each_graphs_weight_entries() {
        let strip = serde_json::json!(
            {"rule": "WeightRenaming", "pattern": "^model\\.", "replacement": ""}
        );
        let prefix = |to: &str| {
            serde_json::json!(
                {"rule": "WeightRenaming", "pattern": "^(.+)$", "replacement": format!("{to}.\\1")}
            )
        };
        let naming = serde_json::json!({"weight_loader": {
            "spec_decoder": [
                {"checkpoint": "target", "rules": [strip, prefix("target")]},
                {"checkpoint": "draft", "rules": [strip, prefix("draft")]},
            ],
            "vision": [{"checkpoint": "target", "rules": [strip]}],
        }});
        let dir = write_artifact(&temp_artifact("naming"), &graphs(), &naming);
        let artifact = PipelineArtifact::load(&dir).expect("load artifact");
        let naming = &artifact.weight_naming;
        assert_eq!(
            naming.roles().collect::<Vec<_>>(),
            ["spec_decoder", "vision"]
        );
        let draft = naming
            .transform(GraphRole::SpecDecoder, CheckpointRole::Draft)
            .expect("the draft's entry");
        assert_eq!(
            draft.adapt("model.norm.weight", "BF16"),
            Adapted::Weight {
                name: "draft.norm.weight".to_owned(),
                dtype: None
            }
        );
        assert_eq!(
            naming
                .transform(GraphRole::Vision, CheckpointRole::Target)
                .map(WeightTransform::len),
            Some(1)
        );
        assert!(
            naming
                .transform(GraphRole::Vision, CheckpointRole::Draft)
                .is_none()
        );
        assert!(
            naming
                .transform(GraphRole::Decoder, CheckpointRole::Target)
                .is_none()
        );
        std::fs::remove_dir_all(&dir).expect("remove artifact");

        for (name, malformed, error) in [
            (
                "bad-rule",
                serde_json::json!({"decoder": [{"checkpoint": "target", "rules": [{"rule": "Split"}]}]}),
                "unknown variant",
            ),
            (
                "bad-checkpoint",
                serde_json::json!({"decoder": [{"checkpoint": "base", "rules": []}]}),
                "unknown variant",
            ),
            (
                "two-entries",
                serde_json::json!({"decoder": [
                    {"checkpoint": "target", "rules": []},
                    {"checkpoint": "target", "rules": []},
                ]}),
                "two entries for the target checkpoint",
            ),
        ] {
            let sections = serde_json::json!({ "weight_loader": malformed });
            let dir = write_artifact(&temp_artifact(name), &graphs(), &sections);
            let err = PipelineArtifact::load(&dir).expect_err("a malformed section must refuse");
            assert!(err.contains("malformed weight_loader section"), "{err}");
            assert!(err.contains(error), "{err}");
            std::fs::remove_dir_all(&dir).expect("remove artifact");
        }
    }

    /// Only an artifact whose `engine_config` partitions the decoder declares
    /// stages. A whole decoder, a MEF file and a missing directory do not.
    #[test]
    fn declares_stages_only_for_a_partitioned_decoder() {
        let dir = write_artifact(&temp_artifact("whole"), &graphs(), &serde_json::json!({}));
        assert!(!PipelineArtifact::declares_stages(&dir));
        std::fs::remove_dir_all(&dir).expect("remove artifact");
        assert!(!PipelineArtifact::declares_stages(Path::new(
            "/models/gemma.mef"
        )));
        assert!(!PipelineArtifact::declares_stages(&temp_artifact("absent")));
    }

    #[test]
    fn rejects_a_path_without_the_m_extension() {
        let err = PipelineArtifact::load(Path::new("/models/gemma.mef")).expect_err("not .m");
        assert!(err.contains("not a pipeline artifact"), "{err}");
    }

    #[test]
    fn rejects_a_file_modified_after_export() {
        let dir = write_artifact(
            &temp_artifact("tampered"),
            &graphs(),
            &serde_json::json!({}),
        );
        std::fs::write(dir.join("sampler/model.mef"), b"different bytes").expect("tamper");
        let err = PipelineArtifact::load(&dir).expect_err("tampered file must refuse");
        assert!(err.contains("sampler/model.mef does not match"), "{err}");
        assert!(err.contains("re-export"), "{err}");
        std::fs::remove_dir_all(&dir).expect("remove artifact");
    }

    #[test]
    fn rejects_another_format_version() {
        let dir = write_artifact(&temp_artifact("version"), &graphs(), &serde_json::json!({}));
        let path = dir.join(METADATA_FILE);
        let mut metadata: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&path).expect("read metadata")).expect("json");
        for (version, expected) in [
            (3, "Regenerate the artifact with `max export`"),
            (ARTIFACT_VERSION + 1, "Upgrade the engine"),
        ] {
            metadata["artifact_version"] = version.into();
            std::fs::write(&path, serde_json::to_vec(&metadata).expect("json")).expect("write");
            let err = PipelineArtifact::load(&dir).expect_err("another version must refuse");
            assert!(
                err.contains(&format!("in artifact format {version}")),
                "{err}"
            );
            assert!(err.contains(expected), "{err}");
        }
        metadata["artifact_version"] = 1.into();
        std::fs::write(&path, serde_json::to_vec(&metadata).expect("json")).expect("write");
        let err = PipelineArtifact::load(&dir).expect_err("format 1 must refuse");
        for (_, change) in FORMAT_CHANGES {
            assert!(err.contains(change), "{err}");
        }
        std::fs::remove_dir_all(&dir).expect("remove artifact");
    }

    #[test]
    fn rejects_an_artifact_that_does_not_bind_its_license() {
        let dir = write_artifact(&temp_artifact("license"), &graphs(), &serde_json::json!({}));
        let path = dir.join(METADATA_FILE);
        let mut metadata: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&path).expect("read metadata")).expect("json");
        metadata["files"]
            .as_object_mut()
            .expect("files")
            .remove(LICENSE_FILE);
        std::fs::write(&path, serde_json::to_vec(&metadata).expect("json")).expect("write");
        let err = PipelineArtifact::load(&dir).expect_err("an unbound LICENSE must refuse");
        assert!(err.contains("does not list LICENSE"), "{err}");

        test_support::write_metadata(
            &dir,
            &[
                "decoder/model.mef".into(),
                "sampler/model.mef".into(),
                ARTIFACT_FILE.into(),
            ],
        );
        std::fs::write(dir.join(LICENSE_FILE), "altered").expect("alter LICENSE");
        let err = PipelineArtifact::load(&dir).expect_err("an altered LICENSE must refuse");
        assert!(err.contains("LICENSE does not match"), "{err}");
        std::fs::remove_dir_all(&dir).expect("remove artifact");
    }

    #[test]
    fn rejects_a_missing_file() {
        let dir = write_artifact(&temp_artifact("missing"), &graphs(), &serde_json::json!({}));
        std::fs::remove_file(dir.join("decoder/model.mef")).expect("remove mef");
        let err = PipelineArtifact::load(&dir).expect_err("missing file must refuse");
        assert!(err.contains("missing file decoder/model.mef"), "{err}");
        std::fs::remove_dir_all(&dir).expect("remove artifact");
    }

    #[test]
    fn rejects_file_names_outside_the_artifact() {
        let dir = write_artifact(&temp_artifact("escape"), &graphs(), &serde_json::json!({}));
        let path = dir.join(METADATA_FILE);
        let raw = std::fs::read_to_string(&path).expect("read metadata");
        let mut metadata: serde_json::Value = serde_json::from_str(&raw).expect("parse metadata");
        metadata["files"]["../outside.mef"] = serde_json::json!("0");
        std::fs::write(&path, metadata.to_string()).expect("write metadata");
        let err = PipelineArtifact::load(&dir).expect_err("escape must refuse");
        assert!(err.contains("relative path"), "{err}");
        std::fs::remove_dir_all(&dir).expect("remove artifact");
    }

    /// GLM-5.3 NVFP4's records at DCP4 with PCP over 8 GPUs: its latent and
    /// indexer caches split positions four ways, as `parallel` says, and
    /// the PCP record comes with the pcp ranks. A cache that splits other
    /// than `parallel`, or a PCP record without its ranks, is refused.
    #[test]
    fn loads_glm_context_parallel_records_that_agree_with_the_topology() {
        let leaf = |id: &str, bytes: usize| {
            serde_json::json!({"leaf_id": id, "group": "full", "window_size": null,
                "bytes_per_page": bytes, "stride_alignment": null})
        };
        let split = serde_json::json!({"degree": 4, "interleave": 1});
        let kv_cache = |indexer_split: serde_json::Value| {
            serde_json::json!({"page_size": 128, "caches": [
                {"kind": "mla", "name": "mla", "dtype": "uint8", "num_layers": 78,
                    "num_q_heads": 64, "head_dim": 576, "v_head_dim": null,
                    "window_size": null, "slots_per_page": 128,
                    "sparse_indices_stride": 2048, "sparse_kv_form": "nvfp4",
                    "stride_alignment": null, "scratch": false,
                    "kvcache_quant_config": {"scale_dtype": "float8_e4m3fn",
                        "quantization_granularity": 16, "fp8_tail_dim": 64},
                    "speculative_method": null, "num_draft_tokens": 0,
                    "leaves": [leaf("mla.full_group", 78 * 128 * 320),
                        leaf("mla.full_group/scales", 78 * 128 * 32)],
                    "context_parallel": {"degree": 4, "interleave": 1}},
                {"kind": "mla", "name": "indexer", "dtype": "float8_e4m3fn",
                    "num_layers": 78, "num_q_heads": 64, "head_dim": 128,
                    "v_head_dim": null, "window_size": null, "slots_per_page": 128,
                    "sparse_indices_stride": 2048, "sparse_kv_form": "nvfp4",
                    "stride_alignment": null, "scratch": false,
                    "kvcache_quant_config": {"scale_dtype": "float32",
                        "quantization_granularity": 128, "fp8_tail_dim": 0},
                    "speculative_method": null, "num_draft_tokens": 0,
                    "leaves": [leaf("indexer.full_group", 78 * 128 * 128),
                        leaf("indexer.full_group/scales", 78 * 128 * 4)],
                    "context_parallel": indexer_split},
            ]})
        };
        let mut engine_config = test_support::engine_config();
        engine_config["devices"] = test_support::gpus(8);
        engine_config["parallel"] = serde_json::json!(
            {"dp": 1, "tp": 8, "ep": 8, "dcp": 4, "pcp": 4, "dcp_interleave": 1}
        );
        engine_config["prefill_context_parallel"] = serde_json::json!({
            "min_step_tokens": 7168, "min_rows_per_request": 8, "max_batch_context": 262_144
        });
        let load = |test: &str, engine_config: &serde_json::Value, kv_cache: serde_json::Value| {
            let dir = write_artifact(
                &temp_artifact(test),
                &graphs(),
                &serde_json::json!({"engine_config": engine_config, "kv_cache": kv_cache}),
            );
            let loaded = PipelineArtifact::load(&dir);
            std::fs::remove_dir_all(&dir).expect("remove artifact");
            loaded
        };

        let artifact = load("glm-dcp4", &engine_config, kv_cache(split.clone()))
            .expect("GLM-5.3 DCP4 + PCP loads");
        assert_eq!(artifact.engine_config.parallel.dcp, 4);
        let pcp = artifact
            .engine_config
            .prefill_context_parallel
            .expect("PCP record");
        assert_eq!(pcp.min_rows_per_request, 8);
        for cache in &artifact.kv_cache.caches {
            assert_eq!(
                cache.context_parallel(),
                Some(Some(ContextParallel {
                    degree: 4,
                    interleave: 1
                }))
            );
        }

        // The indexer splits two ways under a DCP4 topology.
        let err = load(
            "glm-dcp-mismatch",
            &engine_config,
            kv_cache(serde_json::json!({"degree": 2, "interleave": 1})),
        )
        .expect_err("a split other than parallel.dcp");
        assert!(err.contains("kv_cache") && err.contains("indexer"), "{err}");
        // The indexer holds every position while parallel splits them.
        let err = load(
            "glm-dcp-unsplit",
            &engine_config,
            kv_cache(serde_json::Value::Null),
        )
        .expect_err("an unsplit cache under DCP4");
        assert!(err.contains("kv_cache"), "{err}");
        // A PCP record without pcp ranks.
        let mut no_pcp = engine_config.clone();
        no_pcp["parallel"]["pcp"] = 1.into();
        let err = load("glm-pcp-record", &no_pcp, kv_cache(split))
            .expect_err("a PCP record without its ranks");
        assert!(err.contains("prefill_context_parallel"), "{err}");
    }
}
