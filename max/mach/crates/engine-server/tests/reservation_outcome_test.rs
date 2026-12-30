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
//! The decoder reservation RPC counts an ask its geometry check refuses as
//! `invalid`, leaves every other outcome to the scheduler that decides it, and
//! names the scheduler's refusal reason in the `RESOURCE_EXHAUSTED` message.

use std::{
    sync::{Arc, Mutex},
    time::Duration,
};

use engine_core::{
    AsyncTokenStream, EngineError, EngineHandle, RequestId, Submission,
    disagg::{DecodeOccupancy, DisaggCapabilities, ImportRefusal, ImportReservation},
    engine_handle::{DisaggRoles, KvImportHandle},
};
use engine_proto::{ReserveKvImportRequest, inference_engine_server::InferenceEngine as _};
use engine_server::service::{InferenceServiceImpl, ModelInfo};
use tonic::{Code, Request};

/// A decoder whose scheduler answers every reservation with `answer`.
struct Decoder {
    answer: Mutex<Result<ImportReservation, EngineError>>,
}

impl EngineHandle for Decoder {
    fn submit(&self, request: Submission<'_>) -> Result<Arc<AsyncTokenStream>, EngineError> {
        request.kind.text_only()?;
        unreachable!("the reservation RPC submits nothing")
    }

    fn cancel(&self, _id: RequestId) {}

    fn vocab_size(&self) -> usize {
        100
    }

    fn max_seq_len(&self) -> usize {
        10
    }

    fn is_serving(&self) -> bool {
        true
    }

    fn reset_prefix_cache(&self) -> Option<tokio::sync::oneshot::Receiver<usize>> {
        None
    }
}

impl KvImportHandle for Decoder {
    fn reserve_kv_import(
        &self,
        _tokens: Vec<i64>,
        _max_new_tokens: usize,
        _lease: Duration,
        _grammar: Option<String>,
    ) -> tokio::sync::oneshot::Receiver<Result<ImportReservation, EngineError>> {
        let (reply, receiver) = tokio::sync::oneshot::channel();
        let _ = reply.send(self.answer.lock().unwrap().clone());
        receiver
    }

    fn decode_occupancy(&self) -> Option<DecodeOccupancy> {
        None
    }

    fn refuse_kv_import_for_seats(&self) -> Option<DecodeOccupancy> {
        None
    }

    fn release_kv_import(&self, _: Vec<u8>) {}

    fn retire_kv_import(&self, _: Vec<u8>) -> tokio::sync::oneshot::Receiver<bool> {
        unreachable!("the reservation RPC retires nothing")
    }
}

fn invalid_count(registry: &prometheus::Registry) -> u64 {
    let mut buf = String::new();
    prometheus::TextEncoder::new()
        .encode_utf8(&registry.gather(), &mut buf)
        .unwrap();
    buf.lines()
        .filter(|line| !line.starts_with('#'))
        .filter(|line| {
            line.split(['{', ' ']).next() == Some("max_disagg_reservation_outcome_total")
                && line.contains("outcome=\"invalid\"")
        })
        .filter_map(|line| line.rsplit_once(' '))
        .filter_map(|(_, value)| value.parse::<f64>().ok())
        .map(|value| {
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let value = value as u64;
            value
        })
        .sum()
}

#[tokio::test]
async fn geometry_refusals_count_as_invalid_and_exhaustion_names_its_reason() {
    let telemetry = engine_telemetry::test_scope::TestTelemetry::install();
    let registry = telemetry.registry().clone();
    let decoder = Arc::new(Decoder {
        answer: Mutex::new(Ok(ImportReservation {
            token: vec![7; 24],
            expires_unix_ms: u64::MAX,
        })),
    });
    let svc = InferenceServiceImpl::new(decoder.clone(), 128, ModelInfo::default()).with_disagg(
        DisaggRoles {
            capabilities: DisaggCapabilities {
                kv_import: true,
                schema_version: 2,
                ..DisaggCapabilities::default()
            },
            export: None,
            import: Some(decoder.clone()),
        },
    );
    let reserve = |token_ids: Vec<i64>| {
        svc.reserve_kv_import(Request::new(ReserveKvImportRequest {
            token_ids,
            max_new_tokens: 4,
            lease_ms: 30_000,
            structured_output: None,
        }))
    };

    let before = invalid_count(&registry);
    let too_long = reserve((0..10).collect()).await.unwrap_err();
    let out_of_vocab = reserve(vec![1, 500]).await.unwrap_err();
    assert_eq!(too_long.code(), Code::InvalidArgument);
    assert_eq!(out_of_vocab.code(), Code::InvalidArgument);
    assert_eq!(invalid_count(&registry) - before, 2);

    // A grant and an exhausted decoder are the scheduler's to count.
    reserve(vec![1, 2, 3]).await.unwrap();
    *decoder.answer.lock().unwrap() = Err(EngineError::ImportCapacityExhausted(
        ImportRefusal::NoKvPages,
    ));
    let exhausted = reserve(vec![1, 2, 3]).await.unwrap_err();
    assert_eq!(exhausted.code(), Code::ResourceExhausted);
    assert!(
        exhausted.message().contains("no_kv_pages"),
        "{}",
        exhausted.message()
    );
    assert_eq!(invalid_count(&registry) - before, 2);
}
