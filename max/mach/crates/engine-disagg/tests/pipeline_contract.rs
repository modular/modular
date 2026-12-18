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
//!.

use engine_disagg::pipeline::{PIPELINE_SCHEMA_VERSION, PipelineContract, PipelineKvHandle};
use prost::Message;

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

/// A carried split names each stage's leaves by place among the pipeline's,
/// a zero where it holds none: a `DSpark` draft's leaf, which only the last
/// stage holds, sits before the rings, as in the decoder's leaf order. The
/// earlier stages give it no layers, and the split rebuilds the same contract.
#[test]
fn a_carried_split_skips_a_leaf_only_the_last_stage_holds() {
    let stages = [
        vec![3, 3, 0, 3, 3],
        vec![3, 3, 0, 3, 3],
        vec![2, 2, 1, 2, 2],
    ];
    let contract = PipelineContract::from_stage_leaves("model".into(), &stages, None, 2).unwrap();
    assert_eq!(contract.held_leaves(0), [0, 1, 3, 4]);
    assert_eq!(contract.held_leaves(2), [0, 1, 2, 3, 4]);
    assert_eq!((contract.stage_leaves(0), contract.stage_leaves(2)), (4, 5));
    assert_eq!(contract.layers[1][2], Vec::<usize>::new());
    assert_eq!(contract.layers[2][2], [0]);
    assert_eq!(contract.layers[2][3], [6, 7]);
    assert_eq!(contract.row_leaves, [false, false, false, true, true]);
    assert_eq!(contract.split(), stages);
    let rebuilt =
        PipelineContract::from_stage_leaves("model".into(), &contract.split(), None, 2).unwrap();
    assert_eq!(rebuilt.digest, contract.digest);

    // A leaf with layers needs slots, and a stage holds at least one leaf.
    assert!(
        PipelineContract::from_stage_leaves(
            "model".into(),
            &stages,
            Some(&[
                vec![3, 3, 0, 3, 3],
                vec![3, 3, 0, 3, 3],
                vec![2, 2, 0, 2, 2]
            ]),
            2,
        )
        .is_err()
    );
    assert!(
        PipelineContract::from_stage_leaves("model".into(), &[vec![2], vec![0]], None, 0).is_err()
    );
    // The pipeline's leaves are the last stage's, so an earlier stage may not
    // hold a leaf the last one lacks.
    let error =
        PipelineContract::from_stage_leaves("model".into(), &[vec![2, 2], vec![2]], None, 0)
            .err()
            .expect("an earlier stage's own leaf");
    assert!(error.contains("last pipeline stage"), "{error}");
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
