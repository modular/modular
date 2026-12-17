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
//! Port of the `ReadyBatchTypeTest` cases from
//! `tests/SchedulerTest.cpp:898-968` — predicate invariants that the
//! C++ comments explicitly pin ("Batch type is derived from sequences,
//! no stored field can drift").

use engine_core::{BatchType, ReadyBatch, RequestId, SequenceInfo};
use smallvec::smallvec;

fn make_seq(id: u64, is_prefilling: bool) -> SequenceInfo {
    SequenceInfo {
        id: RequestId(id),
        active_tokens: smallvec![],
        cached_token_count: 0,
        page_ids: smallvec![],
        is_prefilling,
        token_mask: None,
        images: smallvec![],
        ..Default::default()
    }
}

#[test]
fn empty_batch_is_decode_only() {
    let batch = ReadyBatch::default();
    assert!(batch.is_decode());
    assert!(!batch.is_prefill());
    assert!(!batch.is_mixed());
    assert!(!batch.has_prefill());
    assert_eq!(batch.batch_type(), BatchType::DecodeOnly);
}

#[test]
fn all_prefill_sequences() {
    let mut batch = ReadyBatch::default();
    batch.sequences.push(make_seq(0, true));
    batch.sequences.push(make_seq(1, true));
    assert!(batch.is_prefill());
    assert!(!batch.is_decode());
    assert!(!batch.is_mixed());
    assert!(batch.has_prefill());
    assert_eq!(batch.batch_type(), BatchType::PrefillOnly);
}

#[test]
fn all_decode_sequences() {
    let mut batch = ReadyBatch::default();
    batch.sequences.push(make_seq(0, false));
    batch.sequences.push(make_seq(1, false));
    assert!(batch.is_decode());
    assert!(!batch.is_prefill());
    assert!(!batch.is_mixed());
    assert!(!batch.has_prefill());
    assert_eq!(batch.batch_type(), BatchType::DecodeOnly);
}

#[test]
fn mixed_sequences() {
    let mut batch = ReadyBatch::default();
    batch.sequences.push(make_seq(0, true));
    batch.sequences.push(make_seq(1, false));
    assert!(batch.is_mixed());
    assert!(!batch.is_prefill());
    assert!(!batch.is_decode());
    assert!(batch.has_prefill());
    assert_eq!(batch.batch_type(), BatchType::Mixed);
}

#[test]
fn type_tracks_sequence_changes() {
    let mut batch = ReadyBatch::default();
    // Start empty → DecodeOnly (fallback).
    assert!(batch.is_decode());

    // Add a prefill sequence → PrefillOnly.
    batch.sequences.push(make_seq(0, true));
    assert!(batch.is_prefill());

    // Add a decode sequence → Mixed.
    batch.sequences.push(make_seq(1, false));
    assert!(batch.is_mixed());

    // Remove the prefill sequence (first one) → DecodeOnly.
    batch.sequences.remove(0);
    assert!(batch.is_decode());
}
