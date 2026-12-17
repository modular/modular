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
//! The pipeline hand-off contract and envelope: one leaf per exported KV
//! group, and a schema version that a coordinator and a decoder must share
//! (design 3.15, `PIPELINE_SCHEMA_VERSION` 3).

use std::num::NonZeroUsize;

use engine_core::KvQuant;
use engine_disagg::pipeline::{PIPELINE_SCHEMA_VERSION, PipelineContract, PipelineKvHandle};
use engine_pp::{
    manifest::FP4_KV_DTYPE,
    testing::{
        M31_STAGE_LAYERS, glm_manifest, glm_split_manifest, minimax_m3_manifest,
        with_m31_dspark_draft,
    },
};
use prost::Message;

const PAGE: usize = 4;

fn contract() -> PipelineContract {
    PipelineContract::from_manifest(&minimax_m3_manifest(&M31_STAGE_LAYERS, PAGE)).unwrap()
}

#[test]
fn glm_nextn_leaves_belong_only_to_the_last_stage() {
    let plain = PipelineContract::from_manifest(&glm_manifest(PAGE, false)).unwrap();
    let draft = PipelineContract::from_manifest(&glm_manifest(PAGE, true)).unwrap();
    assert_eq!(draft.leaves, [0, 1, 1, 0, 1, 1]);
    assert_eq!(draft.draft_leaf, None);
    assert_eq!(
        draft.layers[0][3..],
        [Vec::<usize>::new(), Vec::new(), Vec::new()]
    );
    assert_eq!(draft.slots[0][3..], [0, 0, 0]);
    assert_eq!(draft.layers[1][3..], [vec![0], vec![0], vec![0]]);
    assert_eq!(draft.slots[1][3..], [1, 1, 1]);
    assert_eq!(draft.stage_leaves(0), 3);
    assert_eq!(draft.stage_leaves(1), 6);
    assert_ne!(draft.digest, plain.digest);
}

/// A GLM stage of only `shared` layers holds no indexer layer, but keeps a
/// spare indexer slot, so it holds every target leaf, as its exporter and
/// the decoder's importer must agree.
#[test]
fn a_stage_of_only_shared_layers_holds_every_target_leaf() {
    // Stage 1 holds only `shared` layers: 4 and 5 in the middle, or 19 last.
    for split in [&[4, 2, 14][..], &[19, 1]] {
        for nvfp4 in [false, true] {
            for self_draft in [false, true] {
                let mut manifest = glm_split_manifest(split, PAGE, self_draft);
                if nvfp4 {
                    manifest.kv_dtype = FP4_KV_DTYPE.into();
                }
                let contract = PipelineContract::from_manifest(&manifest).unwrap();
                let case = format!("{split:?}, nvfp4 {nvfp4}, self-draft {self_draft}");
                let targets = if nvfp4 { 4 } else { 3 };
                assert_eq!(
                    contract.layers[1][1..3],
                    [Vec::<usize>::new(), Vec::new()],
                    "{case}"
                );
                assert_eq!(contract.slots[1][1..3], [1, 1], "{case}");
                for stage in 0..split.len() {
                    let last = stage + 1 == split.len();
                    let held = contract.stage_leaves(stage);
                    let expected = if last && self_draft {
                        contract.leaves.len()
                    } else {
                        targets
                    };
                    assert_eq!(held, expected, "{case}, stage {stage}");
                    // The importer's own check: the leaves past the held ones
                    // carry none of the stage's layers.
                    assert!(
                        contract.layers[stage][held..].iter().all(Vec::is_empty),
                        "{case}, stage {stage}"
                    );
                }
            }
        }
    }
}

#[test]
fn m31_contract_has_two_leaves_over_every_stages_layers() {
    let contract = contract();
    assert_eq!(contract.model, "pipeline/minimax_m3");
    // MSA and index-K: two leaves of the one layer class.
    assert_eq!(contract.leaves, [0, 0]);
    assert_eq!(contract.layers.len(), 8);
    let mut start = 0;
    for (stage, &count) in contract.layers.iter().zip(&M31_STAGE_LAYERS) {
        let expected: Vec<usize> = (start..start + count).collect();
        assert_eq!(stage, &[expected.clone(), expected]);
        start += count;
    }
    assert_eq!(start, 60);
}

#[test]
fn a_dspark_draft_is_one_more_leaf_only_the_last_stage_holds() {
    let plain = contract();
    let draft = PipelineContract::from_manifest(&with_m31_dspark_draft(minimax_m3_manifest(
        &M31_STAGE_LAYERS,
        PAGE,
    )))
    .unwrap();
    // The draft's class is one past the target's.
    assert_eq!(draft.leaves, [0, 0, 1]);
    assert_eq!(draft.draft_leaf, Some(2));
    assert_eq!(plain.draft_leaf, None);
    for (stage, layers) in draft.layers.iter().enumerate() {
        assert_eq!(layers[..2], plain.layers[stage][..]);
        let expected: Vec<usize> = if stage == 7 { (0..5).collect() } else { vec![] };
        assert_eq!(layers[2], expected);
        assert_eq!(draft.stage_leaves(stage), if stage == 7 { 3 } else { 2 });
    }
    assert_ne!(draft.digest, plain.digest);
}

#[test]
fn a_carried_split_lays_each_stages_layers_after_the_earlier_stages() {
    let stages = [vec![3, 2], vec![4, 1, 5]];
    let contract = PipelineContract::from_stage_leaves("model".into(), &stages, None, 0).unwrap();
    assert_eq!(contract.layers[0], [vec![0, 1, 2], vec![0, 1], vec![]]);
    assert_eq!(
        contract.layers[1],
        [vec![3, 4, 5, 6], vec![2], vec![0, 1, 2, 3, 4]]
    );
    assert_eq!((contract.stage_leaves(0), contract.stage_leaves(1)), (2, 3));
    // A hand-off carries the split, from which the decoder builds the same
    // contract; the digest names the split.
    assert_eq!(contract.split(), stages);
    let other =
        PipelineContract::from_stage_leaves("model".into(), &[vec![2, 2], vec![5, 1, 5]], None, 0)
            .unwrap();
    assert_ne!(contract.digest, other.digest);
}

#[test]
fn the_handoff_digest_is_v3_and_binds_the_artifact_contract() {
    let a = contract();
    let physical = [7u8; 32];
    assert_eq!(a.handoff_digest(&physical), a.handoff_digest(&physical));
    let other = PipelineContract::from_manifest(&minimax_m3_manifest(&[30, 30], PAGE)).unwrap();
    assert_ne!(a.handoff_digest(&physical), other.handoff_digest(&physical));
}

#[test]
fn the_schema_version_is_bumped_and_an_older_envelope_is_refused() {
    assert_eq!(PIPELINE_SCHEMA_VERSION, 3);
    let handle = PipelineKvHandle {
        schema_version: PIPELINE_SCHEMA_VERSION,
        contract_digest: vec![1; 32],
        compat_digest: vec![2; 32],
        num_tokens: 5,
        token_digest: 9,
        stages: vec![vec![3; 8]],
        reservation: Vec::new(),
        split: Vec::new(),
    };
    let decoded = PipelineKvHandle::decode_checked(&handle.encode_to_bytes()).unwrap();
    assert_eq!(decoded, handle);
    // The same envelope at the previous version (class-keyed fragments) is
    // refused, though its checksum is valid.
    let old = PipelineKvHandle {
        schema_version: 2,
        ..handle
    };
    let mut bytes = old.encode_to_vec();
    let checksum = xxhash_rust::xxh3::xxh3_64(&bytes);
    bytes.extend_from_slice(&checksum.to_le_bytes());
    assert!(PipelineKvHandle::decode_checked(&bytes).is_err());
}

/// An artifact decoder's groups put each cache's scales right after its
/// values; the pipeline's leaves list every values leaf first. M3.1's NVFP4
/// artifact (MSA values, MSA scales, index values, index scales, then the
/// `DSpark` drafter) maps leaf for leaf onto the manifest's order, and GLM's
/// FP8 indexer scales stay a leaf of their own.
#[test]
fn an_artifact_decoders_groups_map_onto_the_pipelines_leaves() {
    use engine_core::{Dtype, KVCacheConfig};
    use engine_disagg::pipeline::artifact_leaf_groups;

    let values = KVCacheConfig {
        dtype: Dtype::Uint8,
        quant: KvQuant::Fp4 {
            block: NonZeroUsize::new(16).expect("nonzero"),
            fp8_tail: 0,
            prefill_convert_top_k: None,
        },
        ..KVCacheConfig::default()
    };
    let scales = KVCacheConfig {
        dtype: Dtype::Float8E4M3fn,
        quant: KvQuant::Scales,
        ..KVCacheConfig::default()
    };
    let dense = KVCacheConfig::default();
    assert!(values.is_packed_fp4());

    let mut m31 = with_m31_dspark_draft(minimax_m3_manifest(&M31_STAGE_LAYERS, PAGE));
    m31.kv_dtype = FP4_KV_DTYPE.into();
    let artifact = [
        values.clone(),
        scales.clone(),
        values.clone(),
        scales.clone(),
        dense.clone(),
    ];
    assert_eq!(
        artifact_leaf_groups(&m31, &artifact),
        Ok(vec![0, 2, 1, 3, 4])
    );
    // A registry decoder already lists the scales after every values group.
    let registry = [
        values.clone(),
        values.clone(),
        scales.clone(),
        scales.clone(),
        dense.clone(),
    ];
    assert!(
        artifact_leaf_groups(&m31, &registry).is_err(),
        "the registry order is not an artifact's"
    );

    let mut glm = glm_manifest(PAGE, false);
    glm.kv_dtype = FP4_KV_DTYPE.into();
    // MLA latent values and scales, then the indexer's FP8 keys and scales.
    let artifact = [
        values.clone(),
        scales.clone(),
        dense.clone(),
        scales.clone(),
    ];
    assert_eq!(artifact_leaf_groups(&glm, &artifact), Ok(vec![0, 2, 3, 1]));

    let fp8 = minimax_m3_manifest(&M31_STAGE_LAYERS, PAGE);
    assert_eq!(
        artifact_leaf_groups(&fp8, &[dense.clone(), dense.clone(), dense.clone()]),
        Ok(vec![0, 1])
    );

    // GLM-5.3-Flash's KV groups are the latent, the indexer's FP8 keys and
    // their scales; its KDA conv and state rows and its tail ring are no KV
    // group but row leaves its import layout holds after them.
    let mut flash = glm_manifest(PAGE, true);
    flash.architecture = "glm5_next".into();
    assert_eq!(
        artifact_leaf_groups(&flash, &[dense.clone(), dense, scales]),
        Ok(vec![0, 1, 2, 3, 4, 5])
    );
}
