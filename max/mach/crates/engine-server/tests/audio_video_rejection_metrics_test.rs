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
//! `max.request.rejected_count` for refused `GenerateAudioVideo` keyframe
//! conditions, driven through the real service handler and scraped from a
//! real registry.

use std::sync::Arc;

use engine_core::Submission;
use engine_proto::{GenerateAudioVideoRequest, inference_engine_server::InferenceEngine as _};
use engine_server::service::{InferenceServiceImpl, ModelInfo};
use tonic::Request;

fn sample(registry: &prometheus::Registry, name: &str, tag: &str) -> Option<f64> {
    let mut buf = String::new();
    prometheus::TextEncoder::new()
        .encode_utf8(&registry.gather(), &mut buf)
        .unwrap();
    buf.lines()
        .filter(|line| !line.starts_with('#'))
        .find(|line| line.split(['{', ' ']).next() == Some(name) && line.contains(tag))
        .and_then(|line| line.rsplit_once(' '))
        .and_then(|(_, value)| value.parse::<f64>().ok())
}

/// An audio-video replica that never runs a request: every one in this test
/// is refused before submit.
struct RefusingAvEngine {
    presentation: Result<engine_core::ImagePresentation, engine_core::ConditionError>,
}

impl engine_core::EngineHandle for RefusingAvEngine {
    fn submit(
        &self,
        request: Submission<'_>,
    ) -> Result<Arc<engine_core::AsyncTokenStream>, engine_core::EngineError> {
        request.kind.text_only()?;
        unreachable!("no text requests")
    }

    fn cancel(&self, _: engine_core::RequestId) {}

    fn vocab_size(&self) -> usize {
        2000
    }

    fn max_seq_len(&self) -> usize {
        128
    }

    fn is_serving(&self) -> bool {
        true
    }

    fn reset_prefix_cache(&self) -> Option<tokio::sync::oneshot::Receiver<usize>> {
        None
    }
}

impl engine_core::engine_handle::AudioVideoHandle for RefusingAvEngine {
    fn audio_video_bounds(&self) -> Option<engine_core::diffusion::AudioVideoRequestBounds> {
        Some(engine_core::diffusion::AudioVideoRequestBounds {
            width: 16,
            height: 16,
            default_steps: 2,
            min_steps: 1,
            max_steps: 8,
            min_duration_s: 1.0,
            max_duration_s: 15.0,
            max_prompt_tokens: 16,
        })
    }

    fn keyframe_presentation(
        &self,
    ) -> Result<engine_core::ImagePresentation, engine_core::ConditionError> {
        self.presentation.clone()
    }

    fn take_generated_audio_video(
        &self,
        _: engine_core::RequestId,
    ) -> Option<engine_core::GeneratedAudioVideo> {
        unreachable!("no request runs")
    }
}

fn service(
    presentation: Result<engine_core::ImagePresentation, engine_core::ConditionError>,
) -> InferenceServiceImpl {
    let engine = Arc::new(RefusingAvEngine { presentation });
    InferenceServiceImpl::new(engine.clone(), 128, ModelInfo::default()).with_audio_video(engine)
}

fn request(frame_index: i32) -> Request<GenerateAudioVideoRequest> {
    Request::new(GenerateAudioVideoRequest {
        token_ids: vec![1, 2],
        width: 16,
        height: 16,
        duration_seconds: 4.0,
        num_steps: 2,
        seed: None,
        conditions: vec![engine_proto::Condition {
            kind: engine_proto::ConditionKind::Image as i32,
            media_type: "image/png".to_string(),
            role: engine_proto::ConditionRole::Keyframe as i32,
            frame_index: Some(frame_index),
            data: vec![0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a],
            params: std::collections::HashMap::new(),
        }],
    })
}

#[tokio::test]
async fn refused_keyframe_conditions_are_counted_by_reason() {
    let telemetry = engine_telemetry::test_scope::TestTelemetry::install();
    let registry = telemetry.registry().clone();
    let name = "max_request_rejected_count_total";

    let status = service(Err(engine_core::ConditionError::KeyframesUnsupported))
        .generate_audio_video(request(0))
        .await
        .expect_err("a replica without keyframes refuses them");
    assert_eq!(status.code(), tonic::Code::FailedPrecondition);
    assert_eq!(
        sample(&registry, name, r#"reason="keyframes_unsupported""#),
        Some(1.0)
    );

    let presentation = engine_core::ImagePresentation {
        block_start_id: 90,
        pad_id: 92,
        block_end_id: 91,
        labels: vec![vec![70], vec![72]],
        pads_per_image: 2,
    };
    let status = service(Ok(presentation))
        .generate_audio_video(request(5))
        .await
        .expect_err("frame_index 5 is not a keyframe position");
    assert_eq!(status.code(), tonic::Code::InvalidArgument);
    assert_eq!(
        sample(&registry, name, r#"reason="invalid_condition""#),
        Some(1.0)
    );
}
