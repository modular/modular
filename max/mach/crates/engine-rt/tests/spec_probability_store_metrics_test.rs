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
//! Each binary owns its metrics provider so other restores cannot affect counts.

use engine_core::{Dtype, RequestId, RuntimeBridge, SequenceInfo, test_util::FakeBridge};
use engine_rt::spec_probability_store::{ProposalStores, RestoreRow, SpecProbabilityStore};

#[tokio::test]
async fn mixed_restore_counts_prefill_padding_and_decode_separately() {
    let registry = engine_telemetry::prometheus::install_meter_provider().unwrap();
    let mut rt = FakeBridge::new();
    let mut store = ProposalStores::on_device0(3, 7, Dtype::Bfloat16);
    let output = rt.alloc_gpu_tensor("output", &[2, 3, 7], Dtype::Bfloat16);
    let high = RequestId(u64::MAX);
    store.save(&mut rt, &[high, RequestId(10)], &[], &[&output]);
    let rows = [
        SequenceInfo {
            id: high,
            ..Default::default()
        },
        SequenceInfo {
            id: RequestId(u64::MAX - 1),
            ..Default::default()
        },
        SequenceInfo {
            id: RequestId(10),
            is_prefilling: true,
            ..Default::default()
        },
        SequenceInfo {
            id: high,
            is_padding: true,
            ..Default::default()
        },
    ];
    let restore = SpecProbabilityStore::rows_to_restore(&rows);
    assert_eq!(
        restore,
        [
            RestoreRow::Decode(high),
            RestoreRow::Decode(RequestId(u64::MAX - 1)),
            RestoreRow::Prefill,
            RestoreRow::Padding,
        ]
    );
    let input = rt.alloc_gpu_tensor("probabilities", &[4, 3, 7], Dtype::Bfloat16);
    store.restore_store_rows(&mut rt, 0, &restore, &input, 3);
    let copies = rt.copy_tensor_range_calls();
    assert_eq!(copies.len(), 3, "two saves and one real decode hit");
    assert_eq!((copies[2].dst_offset, copies[2].byte_len), (0, 42));
    let zeros = rt.zero_tensor_range_calls();
    assert_eq!(zeros.len(), 1, "all three zero rows share a copy run");
    assert_eq!((zeros[0].byte_offset, zeros[0].byte_len), (42, 126));

    let sample = |name: &str, outcome: Option<&str>| {
        registry
            .gather()
            .iter()
            .find(|f| f.name() == name)
            .and_then(|f| {
                f.get_metric().iter().find(|m| {
                    outcome.is_none_or(|value| {
                        m.get_label()
                            .iter()
                            .any(|l| l.name() == "outcome" && l.value() == value)
                    })
                })
            })
            .map(|m| m.get_counter().value())
    };
    assert_eq!(
        sample("max_spec_decode_store_row_count_total", Some("hit")),
        Some(1.0)
    );
    assert_eq!(
        sample("max_spec_decode_store_row_count_total", Some("miss")),
        Some(1.0)
    );
    assert_eq!(
        sample("max_spec_decode_store_prefill_row_count_total", None),
        Some(1.0)
    );
    assert_eq!(
        sample("max_spec_decode_store_padding_row_count_total", None),
        Some(1.0)
    );
}
