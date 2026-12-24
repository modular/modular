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
//! Request-budget metrics recorded at admission.

use std::sync::Arc;

use engine_core::{AsyncTokenStream, EngineError, EngineHandle, FakeEngine, RequestId, Submission};
use engine_proto::{GenerateRequest, inference_engine_server::InferenceEngine as _};
use engine_server::service::{InferenceServiceImpl, ModelInfo};
use tokio_stream::StreamExt as _;
use tonic::Request;

/// [`FakeEngine`] with a 10-token context, so ingress clamps the output budget
/// of a 2-token prompt to 8.
struct ShortContextEngine(FakeEngine);

impl EngineHandle for ShortContextEngine {
    fn submit(&self, request: Submission<'_>) -> Result<Arc<AsyncTokenStream>, EngineError> {
        self.0.submit(request)
    }

    fn cancel(&self, _: RequestId) {}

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

fn histogram(registry: &prometheus::Registry, name: &str) -> (u64, f64) {
    let family = registry
        .gather()
        .into_iter()
        .find(|family| family.name() == name)
        .expect("budget histogram exported");
    let histogram = family.get_metric()[0].get_histogram();
    (histogram.get_sample_count(), histogram.get_sample_sum())
}

#[tokio::test]
async fn only_explicit_client_caps_count_as_clamped() {
    let telemetry = engine_telemetry::test_scope::TestTelemetry::install();
    let registry = telemetry.registry().clone();

    for (default_budget, client_cap) in [
        (usize::MAX, 0),
        (128, 0),
        (4, 0),
        (usize::MAX, 4),
        (usize::MAX, 8),
        (usize::MAX, 128),
    ] {
        let service = InferenceServiceImpl::new(
            Arc::new(ShortContextEngine(FakeEngine::new(vec![7]))),
            default_budget,
            ModelInfo::default(),
        );
        let mut responses = service
            .generate(Request::new(GenerateRequest {
                token_ids: vec![1, 2],
                max_new_tokens: client_cap,
                ..GenerateRequest::default()
            }))
            .await
            .unwrap()
            .into_inner();
        while let Some(response) = responses.next().await {
            response.unwrap();
        }
    }

    for (name, expected_sum) in [
        ("max_request_requested_output_tokens", 160.0),
        ("max_request_effective_output_tokens", 40.0),
        ("max_request_clamped_output_tokens", 120.0),
    ] {
        let (count, sum) = histogram(&registry, name);
        assert_eq!(count, 6, "{name}");
        assert!((sum - expected_sum).abs() < f64::EPSILON, "{name}: {sum}");
    }
    let family = registry
        .gather()
        .into_iter()
        .find(|family| family.name() == "max_request_max_new_tokens_clamped_count_total")
        .expect("explicit clamp counted");
    assert!((family.get_metric()[0].get_counter().value() - 1.0).abs() < f64::EPSILON);
}
