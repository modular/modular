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
//! Synthetic manifests that pass [`PipelineManifest::validate`], for tests.

use crate::manifest::{
    Artifact, BoundaryTensor, DsparkDraft, PipelineManifest, SCHEMA_VERSION, Speculation, Stage,
    digest_hex,
};

/// MiniMax-M3.1's 60 layers as `gen_mef_pp --stages 8` splits them.
pub const M31_STAGE_LAYERS: [usize; 8] = [8, 8, 8, 8, 7, 7, 7, 7];

const HIDDEN: usize = 6144;
const MAX_TOKENS: usize = 16384;

/// An all-MSA `minimax_m3` manifest with stages of `stage_layers` layers,
/// FP8 KV and pages of `page_size` tokens. Artifacts are never read.
#[must_use]
pub fn minimax_m3_manifest(stage_layers: &[usize], page_size: usize) -> PipelineManifest {
    let boundary = BoundaryTensor {
        name: "hidden_states".into(),
        dtype: "bfloat16".into(),
        shape: vec![MAX_TOKENS, HIDDEN],
        layout: "contiguous".into(),
        sharding: "replicated".into(),
    };
    let last = stage_layers.len() - 1;
    let mut start = 0;
    let stages = stage_layers
        .iter()
        .enumerate()
        .map(|(id, &layers)| {
            let artifact = |suffix| Artifact {
                path: format!("stage-{id}.{suffix}"),
                sha256: digest_hex(b"fixture"),
            };
            let stage = Stage {
                stage_id: id,
                layer_start: start,
                layer_end: start + layers,
                tp_width: 1,
                embedding: id == 0,
                head: id == last,
                sampler: id == last,
                mef: artifact("mef"),
                inputs: artifact("input-spec.json"),
                weights: artifact("weights.json"),
                weight_contract: artifact("weight-registry.json"),
                boundary_inputs: if id == 0 {
                    vec![]
                } else {
                    vec![boundary.clone()]
                },
                boundary_outputs: if id == last {
                    vec![]
                } else {
                    vec![boundary.clone()]
                },
                sampler_mef: None,
                speculation: None,
            };
            start += layers;
            stage
        })
        .collect();
    PipelineManifest {
        schema_version: 2,
        architecture: "minimax_m3".into(),
        checkpoint_revision: "preview2".into(),
        checkpoint_weights_sha256: std::collections::BTreeMap::default(),
        config_sha256: digest_hex(b"config"),
        checkpoint_config: Artifact {
            path: "config.json".into(),
            sha256: digest_hex(b"config"),
        },
        max_build: "fixture".into(),
        num_layers: start,
        hidden_size: HIDDEN,
        max_rows: 64,
        max_tokens: MAX_TOKENS,
        max_context: 192_000,
        page_size,
        attention_types: vec!["sparse_attention".into(); start],
        kv_dtype: "float8_e4m3fn".into(),
        weight_dtype: "nvfp4".into(),
        stages,
        dspark_draft: None,
        selection_width: None,
        boundary_hidden_size: None,
        vision: None,
    }
}

/// `manifest` with MiniMax-M3.1's `DSpark` draft: taps after layers 3, 17, 31,
/// 45 and 59, five layers of four BF16 KV heads of 128 and a 4096-token
/// window, and the draft's context sum on every boundary.
#[must_use]
pub fn with_m31_dspark_draft(mut manifest: PipelineManifest) -> PipelineManifest {
    manifest.schema_version = SCHEMA_VERSION;
    manifest.dspark_draft = Some(DsparkDraft {
        checkpoint_weights_sha256: [("model.safetensors".to_owned(), digest_hex(b"draft"))]
            .into_iter()
            .collect(),
        config_sha256: digest_hex(b"draft config"),
        target_layer_ids: vec![3, 17, 31, 45, 59],
        num_layers: 5,
        num_kv_heads: 4,
        head_dim: 128,
        kv_dtype: "bfloat16".into(),
        window: 4096,
    });
    with_cut_boundaries(manifest)
}

/// A GLM-5.3 manifest of two 10-layer stages with pages of `page_size`
/// tokens, whose cut carries an 8-wide top-k selection. The second stage
/// drafts with `NextN` when `self_draft` is set.
#[must_use]
pub fn glm_manifest(page_size: usize, self_draft: bool) -> PipelineManifest {
    glm_split_manifest(&[10, 10], page_size, self_draft)
}

/// A GLM-5.3 manifest split into stages of `stage_layers`, otherwise as
/// [`glm_manifest`]. Layers 0 and 1 are `full`, then every fourth layer from
/// 2 is `full` and leads three `shared` ones. The last stage drafts with
/// `NextN` when `self_draft` is set.
#[must_use]
pub fn glm_split_manifest(
    stage_layers: &[usize],
    page_size: usize,
    self_draft: bool,
) -> PipelineManifest {
    let mut manifest = minimax_m3_manifest(stage_layers, page_size);
    manifest.architecture = "glm_moe_dsa".into();
    manifest.attention_types = (0..manifest.num_layers)
        .map(|i| {
            if (i + 1).saturating_sub(3).is_multiple_of(4) {
                "full"
            } else {
                "shared"
            }
            .into()
        })
        .collect();
    let last = manifest.stages.len() - 1;
    manifest.stages[last].speculation = self_draft.then(|| Speculation {
        self_draft: true,
        method: "mtp".into(),
        draft_tokens: 5,
        acceptance: "greedy".into(),
        draft_weights: Artifact {
            path: format!("stage-{last}.draft-weights.json"),
            sha256: digest_hex(b"draft"),
        },
        checkpoint_weights_sha256: std::collections::BTreeMap::new(),
        config_sha256: digest_hex(b"draft config"),
    });
    with_glm_selection(manifest, 8)
}

/// `manifest` with every cut carrying GLM's top-k selection of `width`.
#[must_use]
pub fn with_glm_selection(mut manifest: PipelineManifest, width: usize) -> PipelineManifest {
    manifest.selection_width = Some(width);
    with_cut_boundaries(manifest)
}

fn with_cut_boundaries(mut manifest: PipelineManifest) -> PipelineManifest {
    let boundary = manifest.boundary_tensors();
    let last = manifest.stages.len() - 1;
    for (id, stage) in manifest.stages.iter_mut().enumerate() {
        stage.boundary_inputs = if id == 0 { vec![] } else { boundary.clone() };
        stage.boundary_outputs = if id == last { vec![] } else { boundary.clone() };
    }
    manifest
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_m31_manifest_validates() {
        let manifest = minimax_m3_manifest(&M31_STAGE_LAYERS, 128);
        manifest.validate().unwrap();
        assert_eq!(manifest.num_layers, 60);
    }

    fn m31_with_draft() -> PipelineManifest {
        with_m31_dspark_draft(minimax_m3_manifest(&M31_STAGE_LAYERS, 128))
    }

    #[test]
    fn a_dspark_draft_adds_a_context_boundary_written_by_the_last_stage() {
        let manifest = m31_with_draft();
        manifest.validate().unwrap();
        assert_eq!(manifest.schema_version, 3);
        let names: Vec<_> = manifest
            .boundary_tensors()
            .into_iter()
            .map(|t| t.name)
            .collect();
        assert_eq!(names, ["hidden_states", "dspark_context"]);
        assert_eq!(manifest.dspark_draft_stage(), Some(7));
        let plain = minimax_m3_manifest(&M31_STAGE_LAYERS, 128);
        plain.validate().unwrap();
        assert_eq!(plain.dspark_draft_stage(), None);
        assert_eq!(plain.boundary_tensors().len(), 1);
    }

    #[test]
    fn a_dspark_draft_needs_version_3_and_its_boundary_on_every_cut() {
        let mut manifest = m31_with_draft();
        manifest.schema_version = 2;
        assert!(manifest.validate().is_err());
        let mut manifest = m31_with_draft();
        manifest.stages[3].boundary_outputs.pop();
        assert!(manifest.validate().is_err());
        let mut plain = minimax_m3_manifest(&M31_STAGE_LAYERS, 128);
        plain.schema_version = 3;
        assert!(plain.validate().is_err());
    }

    #[test]
    fn a_dspark_draft_starts_its_sum_on_the_first_stage_inside_the_target() {
        let refused = |edit: fn(&mut crate::manifest::DsparkDraft)| {
            let mut manifest = m31_with_draft();
            edit(manifest.dspark_draft.as_mut().unwrap());
            manifest.validate().unwrap_err()
        };
        // Stage 0 holds layers 0..8.
        refused(|d| d.target_layer_ids = vec![8, 17]);
        refused(|d| d.target_layer_ids = vec![3, 60]);
        refused(|d| d.target_layer_ids = vec![17, 3]);
        refused(|d| d.target_layer_ids.clear());
        refused(|d| d.kv_dtype = "float8_e4m3fn".into());
        refused(|d| d.window = 0);
        refused(|d| d.checkpoint_weights_sha256.clear());
    }

    #[test]
    fn the_checkpoint_identity_digest_tracks_the_checkpoint_and_not_the_pipeline() {
        let manifest = minimax_m3_manifest(&M31_STAGE_LAYERS, 128);
        let digest = manifest.checkpoint_identity_digest();
        // A revised checkpoint: another revision, other shard bytes, another
        // config — each must rekey a stage's share.
        let mut revised = manifest.clone();
        revised.checkpoint_revision = "preview3".into();
        assert_ne!(digest, revised.checkpoint_identity_digest());
        let mut revised = manifest.clone();
        revised.checkpoint_weights_sha256.insert(
            "model-00001-of-00002.safetensors".into(),
            digest_hex(b"revised shard"),
        );
        assert_ne!(digest, revised.checkpoint_identity_digest());
        let mut revised = manifest.clone();
        revised.config_sha256 = digest_hex(b"revised config");
        assert_ne!(digest, revised.checkpoint_identity_digest());
        // The checkpoint term is composition-free: neither the stage split,
        // the page size nor the MEF digests are the checkpoint's identity.
        // The exclusion keeps a stage's share across a re-export of the same
        // checkpoint (same ranges); a repartition or page size change still
        // rekeys the share — through the layer range and the layout — never
        // through this term.
        assert_eq!(
            digest,
            minimax_m3_manifest(&[30, 30], 128).checkpoint_identity_digest(),
            "a PP2 repartition keeps the checkpoint term, not the share"
        );
        assert_eq!(
            digest,
            minimax_m3_manifest(&M31_STAGE_LAYERS, 256).checkpoint_identity_digest(),
            "another page size keeps the checkpoint term, not the share"
        );
        let mut reexported = manifest.clone();
        reexported.max_build = "another build".into();
        reexported.stages[0].mef = Artifact {
            path: "stage-0.recompiled.mef".into(),
            sha256: digest_hex(b"recompiled"),
        };
        assert_eq!(digest, reexported.checkpoint_identity_digest());
    }

    #[test]
    fn the_dspark_draft_identity_digest_tracks_the_draft_and_not_its_geometry() {
        let manifest = m31_with_draft();
        let digest = manifest
            .dspark_draft_identity_digest()
            .expect("the drafted manifest has a draft");
        assert!(
            minimax_m3_manifest(&M31_STAGE_LAYERS, 128)
                .dspark_draft_identity_digest()
                .is_none()
        );
        let revised = |edit: fn(&mut crate::manifest::DsparkDraft)| {
            let mut manifest = m31_with_draft();
            edit(manifest.dspark_draft.as_mut().unwrap());
            manifest
                .dspark_draft_identity_digest()
                .expect("the drafted manifest keeps its draft")
        };
        assert_ne!(
            digest,
            revised(|d| {
                d.checkpoint_weights_sha256
                    .insert("model.safetensors".into(), digest_hex(b"revised draft"));
            }),
            "revised draft bytes must rekey a stage's share"
        );
        assert_ne!(
            digest,
            revised(|d| d.config_sha256 = digest_hex(b"revised draft config")),
            "a revised draft config must rekey a stage's share"
        );
        assert_ne!(
            digest,
            revised(|d| d.target_layer_ids = vec![3, 17, 31, 45, 57]),
            "other taps feed the draft another context, so must rekey"
        );
        assert_eq!(
            digest,
            revised(|d| d.window = 8192),
            "the draft's window is its leaf's layout, already folded there"
        );
    }
}
