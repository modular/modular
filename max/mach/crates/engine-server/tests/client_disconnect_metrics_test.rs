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
//! One registry and real service streams pin the cancellation sites and phase
//! boundary.

use std::{
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
    time::Duration,
};

use engine_core::{
    AsyncTokenStream, EngineError, EngineHandle, GeneratedImage, RequestId, Submission,
    engine_handle::ImageGenerationHandle,
};
use engine_proto::{
    GenerateImageRequest, GenerateRequest, generate_image_response,
    inference_engine_server::InferenceEngine as _,
};
use engine_server::service::{DiffusionInfo, InferenceServiceImpl, ModelInfo};
use tokio_stream::StreamExt as _;
use tonic::Request;

struct ControlledEngine {
    stream: Arc<AsyncTokenStream>,
    cancelled: AtomicBool,
    image: Mutex<Option<GeneratedImage>>,
}

impl ControlledEngine {
    fn new(tokens: usize, done: bool) -> Arc<Self> {
        let stream = Arc::new(AsyncTokenStream::new(RequestId(0)));
        for _ in 0..tokens {
            stream.push_token(7).unwrap();
        }
        if done {
            stream.mark_done();
        }
        Arc::new(Self {
            stream,
            cancelled: AtomicBool::new(false),
            image: Mutex::new(Some(GeneratedImage {
                rgb8: vec![1; 12],
                width: 2,
                height: 2,
                seed: 1,
            })),
        })
    }

    fn service(self: &Arc<Self>, image: bool) -> InferenceServiceImpl {
        let service = InferenceServiceImpl::new(
            self.clone(),
            128,
            ModelInfo {
                supports_image_generation: image,
                diffusion: image.then_some(DiffusionInfo {
                    width: 2,
                    height: 2,
                    default_steps: 4,
                    min_steps: 1,
                    max_steps: 200,
                    max_prompt_tokens: 16,
                }),
                ..ModelInfo::default()
            },
        );
        if image {
            service.with_image_generation(self.clone())
        } else {
            service
        }
    }
}

impl EngineHandle for ControlledEngine {
    fn submit(&self, _: Submission<'_>) -> Result<Arc<AsyncTokenStream>, EngineError> {
        Ok(self.stream.clone())
    }
    fn cancel(&self, _: RequestId) {
        self.stream.mark_done();
        self.cancelled.store(true, Ordering::Release);
    }
    fn vocab_size(&self) -> usize {
        0
    }
    fn max_seq_len(&self) -> usize {
        0
    }
    fn is_serving(&self) -> bool {
        true
    }
    fn reset_prefix_cache(&self) -> Option<tokio::sync::oneshot::Receiver<usize>> {
        None
    }
}

impl ImageGenerationHandle for ControlledEngine {
    fn take_generated_image(&self, _: RequestId) -> Option<GeneratedImage> {
        self.image.lock().unwrap().take()
    }
}

fn counts(registry: &prometheus::Registry) -> (u64, u64, u64) {
    let mut text = String::new();
    prometheus::TextEncoder::new()
        .encode_utf8(&registry.gather(), &mut text)
        .unwrap();
    let mut values = (0, 0, 0);
    for line in text.lines().filter(|line| !line.starts_with('#')) {
        let name = line.split(['{', ' ']).next().unwrap();
        let slot = if name == "max_request_client_disconnect_cancellations_total"
            && line.contains("phase=\"before_response\"")
        {
            &mut values.0
        } else if name == "max_request_client_disconnect_cancellations_total"
            && line.contains("phase=\"during_response\"")
        {
            &mut values.1
        } else {
            continue;
        };
        *slot = line.rsplit_once(' ').unwrap().1.parse().unwrap();
    }
    values.2 = values.0 + values.1;
    values
}

fn output_sample(registry: &prometheus::Registry, name: &str, reason: &str) -> Option<u64> {
    let mut text = String::new();
    prometheus::TextEncoder::new()
        .encode_utf8(&registry.gather(), &mut text)
        .unwrap();
    let tag = format!("reason=\"{reason}\"");
    text.lines()
        .find(|line| line.split(['{', ' ']).next() == Some(name) && line.contains(&tag))
        .and_then(|line| line.rsplit_once(' '))
        .map(|(_, value)| value.parse().unwrap())
}

async fn wait_until(mut predicate: impl FnMut() -> bool) {
    tokio::time::timeout(Duration::from_secs(2), async {
        while !predicate() {
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("service task made progress");
}

fn text_request(budget: i64) -> Request<GenerateRequest> {
    Request::new(GenerateRequest {
        token_ids: vec![1],
        max_new_tokens: budget,
        ..GenerateRequest::default()
    })
}

fn image_request() -> Request<GenerateImageRequest> {
    Request::new(GenerateImageRequest {
        token_ids: vec![1],
        width: 2,
        height: 2,
        num_steps: 4,
        seed: None,
        guidance: None,
    })
}

#[tokio::test]
#[allow(clippy::too_many_lines)] // One binary, one provider, one test.
async fn service_disconnects_count_once_by_delivered_response_phase() {
    let telemetry = engine_telemetry::test_scope::TestTelemetry::install();
    let registry = telemetry.registry().clone();
    engine_telemetry::metrics::register_series_at_zero(1, 1, false);
    assert_eq!(counts(&registry), (0, 0, 0));

    let engine = ControlledEngine::new(0, false);
    drop(
        engine
            .service(false)
            .generate(text_request(8))
            .await
            .unwrap(),
    );
    wait_until(|| engine.cancelled.load(Ordering::Acquire)).await;
    assert_eq!(counts(&registry), (1, 0, 1));

    let engine = ControlledEngine::new(1, false);
    let mut responses = engine
        .service(false)
        .generate(text_request(8))
        .await
        .unwrap()
        .into_inner();
    assert!(!responses.next().await.unwrap().unwrap().done);
    drop(responses);
    wait_until(|| engine.cancelled.load(Ordering::Acquire)).await;
    assert_eq!(counts(&registry), (1, 1, 2));

    // No receiver polls this stream: the 129th token blocks in send behind
    // the 128 channel slots, so dropping it exercises send failure.
    let engine = ControlledEngine::new(200, false);
    let responses = engine
        .service(false)
        .generate(text_request(200))
        .await
        .unwrap();
    wait_until(|| engine.stream.remaining_capacity() == 256 - 200 + 129).await;
    drop(responses);
    wait_until(|| engine.cancelled.load(Ordering::Acquire)).await;
    assert_eq!(counts(&registry), (1, 2, 3));

    let engine = ControlledEngine::new(0, false);
    drop(
        engine
            .service(true)
            .generate_image(image_request())
            .await
            .unwrap(),
    );
    wait_until(|| engine.cancelled.load(Ordering::Acquire)).await;
    assert_eq!(counts(&registry), (2, 2, 4));

    let engine = ControlledEngine::new(1, false);
    let mut responses = engine
        .service(true)
        .generate_image(image_request())
        .await
        .unwrap()
        .into_inner();
    assert!(matches!(
        responses.next().await.unwrap().unwrap().msg,
        Some(generate_image_response::Msg::Progress(_))
    ));
    drop(responses);
    wait_until(|| engine.cancelled.load(Ordering::Acquire)).await;
    assert_eq!(counts(&registry), (2, 3, 5));

    // Engine cancellation at an output cap is a successful request finish.
    for (tokens, done, budget) in [(2, true, 8), (2, false, 1)] {
        let engine = ControlledEngine::new(tokens, done);
        let mut responses = engine
            .service(false)
            .generate(text_request(budget))
            .await
            .unwrap()
            .into_inner();
        while let Some(response) = responses.next().await {
            response.unwrap();
        }
        assert_eq!(engine.cancelled.load(Ordering::Acquire), !done);
        assert_eq!(counts(&registry), (2, 3, 5));
    }

    let engine = ControlledEngine::new(1, true);
    let mut responses = engine
        .service(true)
        .generate_image(image_request())
        .await
        .unwrap()
        .into_inner();
    let mut final_image = false;
    while let Some(response) = responses.next().await {
        final_image |= matches!(
            response.unwrap().msg,
            Some(generate_image_response::Msg::Image(_))
        );
    }
    assert!(final_image);
    assert!(!engine.cancelled.load(Ordering::Acquire));
    assert_eq!(counts(&registry), (2, 3, 5));

    // Deferred drains may outlive the response stream.
    wait_until(|| {
        output_sample(
            &registry,
            "max_request_output_sequence_length_count",
            "cancelled",
        ) == Some(5)
            && output_sample(
                &registry,
                "max_request_output_sequence_length_count",
                "length",
            ) == Some(1)
            && output_sample(
                &registry,
                "max_request_output_sequence_length_count",
                "stop",
            ) == Some(2)
    })
    .await;
    for (reason, requests, tokens) in [("cancelled", 5, 202), ("length", 1, 2), ("stop", 2, 3)] {
        assert_eq!(
            output_sample(
                &registry,
                "max_request_output_sequence_length_count",
                reason
            ),
            Some(requests),
            "{reason}"
        );
        for name in [
            "max_request_output_tokens_total",
            "max_request_output_sequence_length_sum",
        ] {
            assert_eq!(
                output_sample(&registry, name, reason),
                Some(tokens),
                "{name}: {reason}"
            );
        }
    }
}
