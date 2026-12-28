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
//! Integration tests for the `engine-server` gRPC transport layer.
//!
//! These tests exercise the full tonic encode/decode wire path — something the
//! inline `#[cfg(test)]` unit tests cannot catch.  Each test binds on `:0`
//! (OS-assigned ephemeral port), spawns the server in a background task, and
//! connects a real tonic client.

use std::sync::Arc;

use engine_core::{FakeEngine, Submission, SubmitKind};
use engine_proto::{
    FinishReason, GenerateRequest, GetModelInfoRequest,
    inference_engine_client::InferenceEngineClient,
};
use engine_server::{
    admin::EngineAdminImpl,
    health::{ENGINE_WATCH_PERIOD, HealthHandle},
    server::InferenceServer,
    service::{InferenceServiceImpl, ModelInfo},
};
use tokio_stream::StreamExt as _;

/// Helper: start a server with the given service on an OS-assigned port.
///
/// Returns the bound address, a shutdown sender, the health handle (already
/// flipped to ready), and the server task, which finishes once the graceful
/// shutdown has.  Dropping the sender (or calling `send(())`) initiates a
/// graceful shutdown.
async fn start_server(
    svc: InferenceServiceImpl,
) -> (
    std::net::SocketAddr,
    tokio::sync::oneshot::Sender<()>,
    HealthHandle,
    tokio::task::JoinHandle<()>,
) {
    let admin = EngineAdminImpl::new(None, &engine_core::disagg::DisaggConfig::default());
    start_server_with_admin(svc, admin).await
}

/// [`start_server`] with `admin` serving `EngineAdmin`.
async fn start_server_with_admin(
    svc: InferenceServiceImpl,
    admin: EngineAdminImpl,
) -> (
    std::net::SocketAddr,
    tokio::sync::oneshot::Sender<()>,
    HealthHandle,
    tokio::task::JoinHandle<()>,
) {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind failed");
    let addr = listener.local_addr().expect("local_addr failed");
    let (shutdown_tx, shutdown_rx) = tokio::sync::oneshot::channel::<()>();

    let health = HealthHandle::new().await;
    // Always serving: these tests exercise the wire, not the engine watch.
    health
        .set_ready(Arc::new(FakeEngine::new(vec![])), ENGINE_WATCH_PERIOD)
        .await;
    let server = InferenceServer::new(svc, admin, health.clone());
    let server = tokio::spawn(async move {
        server
            .serve_with_incoming_and_shutdown(listener, async {
                shutdown_rx.await.ok();
            })
            .await
            .expect("server error");
    });

    (addr, shutdown_tx, health, server)
}

/// Helper: connect a client, retrying up to 20 times with 10 ms back-off.
async fn connect_client(
    addr: std::net::SocketAddr,
) -> InferenceEngineClient<tonic::transport::Channel> {
    for _ in 0..20 {
        match InferenceEngineClient::connect(format!("http://{addr}")).await {
            Ok(c) => return c,
            Err(_) => tokio::time::sleep(tokio::time::Duration::from_millis(10)).await,
        }
    }
    panic!("failed to connect to server at {addr} after retries");
}

/// How long a `Health/Watch` step may take before a test calls it stalled.
const WATCH_STALL: std::time::Duration = std::time::Duration::from_secs(5);

/// The next status on `watch`, or `None` once the stream has ended.
async fn next_status(
    watch: &mut tonic::Streaming<tonic_health::pb::HealthCheckResponse>,
) -> Option<tonic_health::pb::health_check_response::ServingStatus> {
    tokio::time::timeout(WATCH_STALL, watch.message())
        .await
        .expect("Watch stream stalled")
        .expect("Watch stream failed")
        .map(|response| {
            tonic_health::pb::health_check_response::ServingStatus::try_from(response.status)
                .expect("valid serving status")
        })
}

/// Full wire round-trip: 10 tokens, STOP finish reason.
#[tokio::test]
async fn integration_ten_token_happy_path() {
    let tokens: Vec<i64> = (10..20).collect(); // 10 distinct tokens
    let svc = InferenceServiceImpl::new(
        Arc::new(FakeEngine::new(tokens.clone())),
        128,
        ModelInfo::default(),
    );

    let (addr, shutdown_tx, _health, _server) = start_server(svc).await;
    let mut client = connect_client(addr).await;

    let req = GenerateRequest {
        token_ids: vec![1, 2, 3],
        max_new_tokens: 50,
        ignore_eos: false,
        structured_output: None,
        ..Default::default()
    };
    let mut stream = client
        .generate(tonic::Request::new(req))
        .await
        .unwrap()
        .into_inner();

    let mut token_resps = Vec::new();
    let mut terminal = None;
    while let Some(item) = stream.next().await {
        let resp = item.unwrap();
        if resp.done {
            terminal = Some(resp);
        } else {
            token_resps.push(resp);
        }
    }

    assert_eq!(token_resps.len(), 10, "expected 10 token responses");
    for (i, resp) in token_resps.iter().enumerate() {
        assert_eq!(resp.token, tokens[i], "token[{i}] mismatch");
        assert_eq!(
            resp.finish_reason,
            FinishReason::Unspecified as i32,
            "non-terminal response should have Unspecified finish reason"
        );
    }
    let term = terminal.expect("no terminal response received");
    assert!(term.done, "terminal response must have done=true");
    assert_eq!(
        term.finish_reason,
        FinishReason::Stop as i32,
        "finish reason should be Stop"
    );
    // The terminal message is a pure sentinel: it carries no token, which on
    // the wire means the zero value. Readers key on `done` to skip it, so a
    // real token here would be detokenized into the client's response.
    assert_eq!(
        term.token, 0,
        "terminal response must not carry a token (see GenerateResponse in inference.proto)"
    );

    let _ = shutdown_tx.send(());
}

/// Wire round-trip with a `max_new_tokens` limit shorter than the stream:
/// the service must honour the cap and return a LENGTH finish reason.
#[tokio::test]
async fn integration_length_limit_wire() {
    let tokens: Vec<i64> = (0..20).collect();
    let svc = InferenceServiceImpl::new(
        Arc::new(FakeEngine::new(tokens.clone())),
        128,
        ModelInfo::default(),
    );

    let (addr, shutdown_tx, _health, _server) = start_server(svc).await;
    let mut client = connect_client(addr).await;

    let req = GenerateRequest {
        token_ids: vec![1],
        max_new_tokens: 5,
        ignore_eos: false,
        structured_output: None,
        ..Default::default()
    };
    let mut stream = client
        .generate(tonic::Request::new(req))
        .await
        .unwrap()
        .into_inner();

    let mut token_resps = Vec::new();
    let mut terminal = None;
    while let Some(item) = stream.next().await {
        let resp = item.unwrap();
        if resp.done {
            terminal = Some(resp);
        } else {
            token_resps.push(resp);
        }
    }

    assert_eq!(token_resps.len(), 5, "expected exactly 5 token responses");
    for (i, resp) in token_resps.iter().enumerate() {
        assert_eq!(resp.token, tokens[i]);
    }
    let term = terminal.expect("no terminal response received");
    assert!(term.done, "terminal response must have done=true");
    assert_eq!(
        term.finish_reason,
        FinishReason::Length as i32,
        "finish reason should be Length"
    );
    assert_eq!(
        term.token, 0,
        "terminal response must not carry a token (see GenerateResponse in inference.proto)"
    );

    let _ = shutdown_tx.send(());
}

/// Wire round-trip for the `GetModelInfo` RPC: the response must carry the
/// model identity and grammar capability the server was configured with.
#[tokio::test]
async fn integration_get_model_info_wire() {
    let info = ModelInfo {
        model_id: "google/gemma-4-31B".to_string(),
        served_model_name: "google/gemma-4-31B".to_string(),
        vocab_fingerprint: vec![0xab; 32],
        supports_grammar: true,
        supports_multimodal: true,
        supports_image_generation: false,
        diffusion: None,
        vision_config: None,
        supports_label_scoring: false,
        watermark_profile: None,
    };
    let svc = InferenceServiceImpl::new(Arc::new(FakeEngine::new(vec![])), 128, info);

    let (addr, shutdown_tx, _health, _server) = start_server(svc).await;
    let mut client = connect_client(addr).await;

    let resp = client
        .get_model_info(tonic::Request::new(GetModelInfoRequest {}))
        .await
        .expect("GetModelInfo should succeed")
        .into_inner();

    assert_eq!(resp.model_id, "google/gemma-4-31B");
    assert_eq!(resp.vocab_fingerprint, vec![0xab; 32]);
    assert!(resp.supports_grammar);
    assert!(resp.supports_multimodal);

    let _ = shutdown_tx.send(());
}

/// Minimal image-serving engine for the wire test: streams one step index
/// per denoise step and hands back a fixed image. Text submits are
/// unreachable on an image replica (the service guard rejects them first).
struct WireImageEngine;

impl engine_core::EngineHandle for WireImageEngine {
    fn submit(
        &self,
        request: Submission<'_>,
    ) -> Result<Arc<engine_core::AsyncTokenStream>, engine_core::EngineError> {
        let SubmitKind::Image {
            num_denoise_steps, ..
        } = request.kind
        else {
            return Err(request.kind.unsupported());
        };
        let stream = Arc::new(engine_core::AsyncTokenStream::new(engine_core::RequestId(
            1,
        )));
        for step in 0..num_denoise_steps {
            stream
                .push_token(i64::from(step))
                .expect("wire fake: buffer full");
        }
        stream.mark_done();
        Ok(stream)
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

impl engine_core::engine_handle::ImageGenerationHandle for WireImageEngine {
    fn take_generated_image(
        &self,
        _id: engine_core::RequestId,
    ) -> Option<engine_core::GeneratedImage> {
        Some(engine_core::GeneratedImage {
            rgb8: vec![0x5A; 2 * 2 * 3],
            width: 2,
            height: 2,
            seed: 7,
        })
    }
}

/// Full tonic wire round-trip for `GenerateImage`: transport, codec, and
/// streaming semantics — N progress messages then exactly one terminal
/// image — plus the capability boolean over `GetModelInfo`. The inline unit
/// tests call `generate_image()` in-process; only this exercises the wire.
#[tokio::test]
async fn integration_generate_image_wire() {
    let engine = Arc::new(WireImageEngine);
    let svc = InferenceServiceImpl::new(
        engine.clone(),
        128,
        ModelInfo {
            supports_image_generation: true,
            diffusion: Some(engine_server::service::DiffusionInfo {
                width: 2,
                height: 2,
                default_steps: 3,
                min_steps: 1,
                max_steps: 8,
                max_prompt_tokens: 16,
            }),
            ..ModelInfo::default()
        },
    )
    .with_image_generation(engine);
    let (addr, shutdown_tx, _health, _server) = start_server(svc).await;
    let mut client = connect_client(addr).await;

    let info = client
        .get_model_info(GetModelInfoRequest {})
        .await
        .expect("get_model_info")
        .into_inner();
    assert!(info.supports_image_generation, "capability over the wire");

    let mut stream = client
        .generate_image(engine_proto::GenerateImageRequest {
            token_ids: vec![1, 2, 3],
            width: 2,
            height: 2,
            num_steps: 3,
            seed: Some(7),
            guidance: None,
        })
        .await
        .expect("generate_image")
        .into_inner();

    let mut progress = Vec::new();
    let mut image = None;
    while let Some(msg) = stream.next().await {
        match msg.expect("no wire error").msg {
            Some(engine_proto::generate_image_response::Msg::Progress(p)) => {
                assert_eq!(p.total_steps, 3);
                progress.push(p.steps_completed);
            }
            Some(engine_proto::generate_image_response::Msg::Image(img)) => {
                assert!(image.is_none(), "exactly one terminal image");
                image = Some(img);
            }
            None => panic!("empty oneof over the wire"),
        }
    }
    assert_eq!(progress, [1, 2, 3], "one progress per completed step");
    let image = image.expect("terminal image arrived");
    assert_eq!((image.width, image.height, image.seed), (2, 2, 7));
    assert_eq!(image.rgb8, vec![0x5A; 12], "pixel bytes survive the codec");

    drop(shutdown_tx);
}

/// Minimal audio-video engine for the wire test: accepts keyframes, records
/// the prompt and the conditions each submit carries, streams one step index
/// per denoise step and hands back a fixed clip.
#[derive(Default)]
struct WireAvEngine {
    tokens: std::sync::Mutex<Vec<Vec<i64>>>,
    conditions: std::sync::Mutex<Vec<Vec<engine_core::DiffusionCondition>>>,
}

impl engine_core::EngineHandle for WireAvEngine {
    fn submit(
        &self,
        request: Submission<'_>,
    ) -> Result<Arc<engine_core::AsyncTokenStream>, engine_core::EngineError> {
        let SubmitKind::AudioVideo {
            num_denoise_steps,
            conditions,
            ..
        } = request.kind
        else {
            return Err(request.kind.unsupported());
        };
        let tokens = request.tokens;
        self.tokens.lock().unwrap().push(tokens.to_vec());
        self.conditions.lock().unwrap().push(conditions);
        let stream = Arc::new(engine_core::AsyncTokenStream::new(engine_core::RequestId(
            1,
        )));
        for step in 0..num_denoise_steps {
            stream
                .push_token(i64::from(step))
                .expect("wire fake: buffer full");
        }
        stream.mark_done();
        Ok(stream)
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

impl engine_core::engine_handle::AudioVideoHandle for WireAvEngine {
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
        Ok(engine_core::ImagePresentation {
            block_start_id: 90,
            pad_id: 92,
            block_end_id: 91,
            labels: vec![vec![70], vec![72]],
            pads_per_image: 2,
        })
    }

    fn take_generated_audio_video(
        &self,
        _id: engine_core::RequestId,
    ) -> Option<engine_core::GeneratedAudioVideo> {
        Some(engine_core::GeneratedAudioVideo {
            container: Some(b"MP4".to_vec()),
            container_mime_type: "video/mp4",
            width: 16,
            height: 16,
            fps: 24,
            frames: 96,
            duration_seconds: 4.0,
            audio_sample_rate: 44_100,
            audio_channels: 2,
            pcm_planar: Vec::new(),
            seed: 7,
            phase_seconds: Vec::new(),
            stage_seconds: Vec::new(),
        })
    }
}

/// A `side` x `side` RGB PNG, distinct per `shade`.
fn wire_png(side: u32, shade: u8) -> Vec<u8> {
    use image::ImageEncoder as _;
    let pixels: Vec<u8> = (0..side * side)
        .flat_map(|i| [u8::try_from(i % 251).expect("< 251"), shade, 255 - shade])
        .collect();
    let mut bytes = Vec::new();
    image::codecs::png::PngEncoder::new(&mut bytes)
        .write_image(&pixels, side, side, image::ExtendedColorType::Rgb8)
        .expect("encode png");
    bytes
}

fn wire_keyframe(frame_index: i32, data: Vec<u8>) -> engine_proto::Condition {
    engine_proto::Condition {
        kind: engine_proto::ConditionKind::Image as i32,
        media_type: "image/png".to_string(),
        role: engine_proto::ConditionRole::Keyframe as i32,
        frame_index: Some(frame_index),
        data,
        params: std::collections::HashMap::new(),
    }
}

/// A request with a plain prompt and `conditions`.
fn wire_av_request(
    conditions: Vec<engine_proto::Condition>,
) -> engine_proto::GenerateAudioVideoRequest {
    engine_proto::GenerateAudioVideoRequest {
        token_ids: vec![1, 2],
        width: 16,
        height: 16,
        duration_seconds: 4.0,
        num_steps: 2,
        seed: Some(7),
        conditions,
    }
}

/// Full tonic wire round-trip for a keyframe `GenerateAudioVideo` request:
/// the conditions survive the codec and reach the engine byte-identical, in
/// keyframe order, and a request breaking the keyframe rules is refused over
/// the wire with the rule named and nothing submitted.
#[tokio::test]
async fn integration_generate_audio_video_keyframes_wire() {
    let engine = Arc::new(WireAvEngine::default());
    let svc = InferenceServiceImpl::new(engine.clone(), 128, ModelInfo::default())
        .with_audio_video(engine.clone());
    let (addr, shutdown_tx, _health, _server) = start_server(svc).await;
    let mut client = connect_client(addr).await;

    let (first, last) = (wire_png(8, 3), wire_png(8, 9));
    let mut stream = client
        .generate_audio_video(wire_av_request(vec![
            wire_keyframe(-1, last.clone()),
            wire_keyframe(0, first.clone()),
        ]))
        .await
        .expect("a first/last keyframe request is accepted")
        .into_inner();
    let mut progress = Vec::new();
    let mut clip = None;
    while let Some(msg) = stream.next().await {
        match msg.expect("no wire error").msg {
            Some(engine_proto::generate_audio_video_response::Msg::Progress(p)) => {
                progress.push(p.steps_completed);
            }
            Some(engine_proto::generate_audio_video_response::Msg::Media(m)) => clip = Some(m),
            None => panic!("empty oneof over the wire"),
        }
    }
    assert_eq!(progress, [1, 2]);
    assert_eq!(clip.expect("terminal clip").container, b"MP4");
    assert_eq!(
        *engine.tokens.lock().unwrap(),
        [vec![1, 2]],
        "the plain prompt reaches the engine"
    );
    {
        let submitted = engine.conditions.lock().unwrap();
        assert_eq!(submitted.len(), 1, "one submit");
        let got: Vec<(Option<i32>, engine_core::ConditionRole, &str, &[u8])> = submitted[0]
            .iter()
            .map(|c| (c.frame_index, c.role, c.media_type.as_str(), &*c.data))
            .collect();
        assert_eq!(
            got,
            [
                (
                    Some(0),
                    engine_core::ConditionRole::Keyframe,
                    "image/png",
                    &first[..]
                ),
                (
                    Some(-1),
                    engine_core::ConditionRole::Keyframe,
                    "image/png",
                    &last[..]
                ),
            ],
        );
    }

    let status = client
        .generate_audio_video(wire_av_request(vec![
            wire_keyframe(0, first.clone()),
            wire_keyframe(1, last.clone()),
        ]))
        .await
        .expect_err("frame_index 1 is not a keyframe position");
    assert_eq!(status.code(), tonic::Code::InvalidArgument);
    assert!(
        status
            .message()
            .contains("frame_index 1 is not 0 (first) or -1 (last)"),
        "{}",
        status.message()
    );
    assert_eq!(
        engine.conditions.lock().unwrap().len(),
        1,
        "the refused request was not submitted"
    );

    drop(shutdown_tx);
}

/// Wire round-trip for `Health/Check` on the same listener as the inference
/// service, across the drain transition. Says nothing about the accept loop:
/// `set_draining` does not stop the server.
#[tokio::test]
async fn integration_health_check_wire() {
    use engine_server::health::{INFERENCE_SERVICE, LIVENESS_SERVICE, OVERALL_SERVICE};
    use tonic_health::pb::{
        HealthCheckRequest, health_check_response::ServingStatus, health_client::HealthClient,
    };

    let svc = InferenceServiceImpl::new(
        Arc::new(FakeEngine::new(vec![7])),
        128,
        ModelInfo::default(),
    );
    let (addr, shutdown_tx, health, _server) = start_server(svc).await;
    // The inference client doubles as the accept-loop readiness gate.
    let _ = connect_client(addr).await;

    // `tonic-health`'s client has no transport feature, so dial a `Channel`.
    let channel = tonic::transport::Endpoint::from_shared(format!("http://{addr}"))
        .expect("valid endpoint")
        .connect()
        .await
        .expect("health channel connect failed");
    let mut hc = HealthClient::new(channel);

    let check = |hc: &mut HealthClient<tonic::transport::Channel>, service: &str| {
        let mut hc = hc.clone();
        let req = HealthCheckRequest {
            service: service.to_string(),
        };
        async move {
            let status = hc
                .check(tonic::Request::new(req))
                .await
                .expect("Check should succeed")
                .into_inner()
                .status;
            ServingStatus::try_from(status).expect("valid serving status")
        }
    };

    for name in [OVERALL_SERVICE, INFERENCE_SERVICE, LIVENESS_SERVICE] {
        assert_eq!(
            check(&mut hc, name).await,
            ServingStatus::Serving,
            "{name:?} should be SERVING on a ready server"
        );
    }

    health.set_draining().await;

    assert_eq!(
        check(&mut hc, OVERALL_SERVICE).await,
        ServingStatus::NotServing
    );
    assert_eq!(
        check(&mut hc, INFERENCE_SERVICE).await,
        ServingStatus::NotServing
    );
    assert_eq!(
        check(&mut hc, LIVENESS_SERVICE).await,
        ServingStatus::Serving,
        "drain must not flip liveness"
    );

    let _ = shutdown_tx.send(());
}

/// An open `Health/Watch` sees the drain's `NOT_SERVING` and then ends, so it
/// does not hold graceful shutdown open. A Watch that never ended would stretch
/// every drain to `--shutdown-timeout`.
#[tokio::test]
async fn integration_health_watch_ends_at_drain() {
    use engine_server::health::{LIVENESS_SERVICE, OVERALL_SERVICE};
    use tonic_health::pb::{
        HealthCheckRequest, health_check_response::ServingStatus, health_client::HealthClient,
    };

    let svc = InferenceServiceImpl::new(
        Arc::new(FakeEngine::new(vec![7])),
        128,
        ModelInfo::default(),
    );
    let (addr, shutdown_tx, health, server) = start_server(svc).await;
    let _ = connect_client(addr).await;

    let channel = tonic::transport::Endpoint::from_shared(format!("http://{addr}"))
        .expect("valid endpoint")
        .connect()
        .await
        .expect("health channel connect failed");
    let mut hc = HealthClient::new(channel);
    let mut readiness = hc
        .watch(HealthCheckRequest {
            service: OVERALL_SERVICE.to_string(),
        })
        .await
        .expect("Watch should succeed")
        .into_inner();
    let mut liveness = hc
        .watch(HealthCheckRequest {
            service: LIVENESS_SERVICE.to_string(),
        })
        .await
        .expect("Watch should succeed")
        .into_inner();
    assert_eq!(
        next_status(&mut readiness).await,
        Some(ServingStatus::Serving)
    );
    assert_eq!(
        next_status(&mut liveness).await,
        Some(ServingStatus::Serving)
    );

    // `engine-cli`'s `begin_drain` order: shed readiness, then stop accepting.
    // The server's own `set_draining` then repeats it and must send nothing.
    health.set_draining().await;
    let _ = shutdown_tx.send(());

    assert_eq!(
        next_status(&mut readiness).await,
        Some(ServingStatus::NotServing),
        "a Watch must deliver the drain's status before it ends"
    );
    assert_eq!(next_status(&mut readiness).await, None);
    assert_eq!(
        next_status(&mut liveness).await,
        None,
        "a key the drain leaves SERVING must end its Watch too"
    );
    tokio::time::timeout(WATCH_STALL, server)
        .await
        .expect("an open Watch held graceful shutdown open")
        .expect("server task failed");
}

/// The server drains health itself once its shutdown future resolves, so an
/// embedder that never calls `set_draining` still has an open `Watch` told
/// `NOT_SERVING` and ended, and its graceful shutdown completes.
#[tokio::test]
async fn integration_health_watch_ends_at_shutdown_alone() {
    use engine_server::health::OVERALL_SERVICE;
    use tonic_health::pb::{
        HealthCheckRequest, health_check_response::ServingStatus, health_client::HealthClient,
    };

    let svc = InferenceServiceImpl::new(
        Arc::new(FakeEngine::new(vec![7])),
        128,
        ModelInfo::default(),
    );
    let (addr, shutdown_tx, _health, server) = start_server(svc).await;
    let _ = connect_client(addr).await;

    let channel = tonic::transport::Endpoint::from_shared(format!("http://{addr}"))
        .expect("valid endpoint")
        .connect()
        .await
        .expect("health channel connect failed");
    let mut hc = HealthClient::new(channel);
    let mut readiness = hc
        .watch(HealthCheckRequest {
            service: OVERALL_SERVICE.to_string(),
        })
        .await
        .expect("Watch should succeed")
        .into_inner();
    assert_eq!(
        next_status(&mut readiness).await,
        Some(ServingStatus::Serving)
    );

    let _ = shutdown_tx.send(());

    assert_eq!(
        next_status(&mut readiness).await,
        Some(ServingStatus::NotServing),
        "shutdown must lower readiness before it ends the Watch"
    );
    assert_eq!(next_status(&mut readiness).await, None);
    tokio::time::timeout(WATCH_STALL, server)
        .await
        .expect("an open Watch held graceful shutdown open")
        .expect("server task failed");
}

/// A client with no local `.proto` can discover both services. Nothing else
/// would notice if the descriptor registration broke, since the kubelet does
/// not use reflection.
#[tokio::test]
async fn integration_reflection_lists_services() {
    use tonic_reflection::pb::v1::{
        ServerReflectionRequest, server_reflection_client::ServerReflectionClient,
        server_reflection_request::MessageRequest, server_reflection_response::MessageResponse,
    };

    let svc = InferenceServiceImpl::new(
        Arc::new(FakeEngine::new(vec![7])),
        128,
        ModelInfo::default(),
    );
    let (addr, shutdown_tx, _health, _server) = start_server(svc).await;
    let _ = connect_client(addr).await;

    let channel = tonic::transport::Endpoint::from_shared(format!("http://{addr}"))
        .expect("valid endpoint")
        .connect()
        .await
        .expect("reflection channel connect failed");
    let mut client = ServerReflectionClient::new(channel);

    let request = ServerReflectionRequest {
        host: String::new(),
        message_request: Some(MessageRequest::ListServices(String::new())),
    };
    let mut stream = client
        .server_reflection_info(tonic::Request::new(tokio_stream::iter(vec![request])))
        .await
        .expect("ListServices should succeed")
        .into_inner();

    let response = stream
        .next()
        .await
        .expect("reflection stream should yield a response")
        .expect("reflection response should not be an error");

    let services = match response.message_response {
        Some(MessageResponse::ListServicesResponse(list)) => {
            list.service.into_iter().map(|s| s.name).collect::<Vec<_>>()
        }
        other => panic!("expected ListServicesResponse, got {other:?}"),
    };

    for expected in [
        "modular.mach.v1.InferenceEngine",
        "modular.mach.v1.EngineAdmin",
        "grpc.health.v1.Health",
    ] {
        assert!(
            services.iter().any(|s| s == expected),
            "reflection should list {expected}, got {services:?}"
        );
    }

    let _ = shutdown_tx.send(());
}

/// The generated `EngineAdmin` client reaches the service on the engine's
/// own port, through the router the binary serves.
#[tokio::test]
async fn integration_engine_admin_downgrades_over_the_engine_port() {
    use engine_core::disagg::{
        DisaggConfig, DisaggRole, ImportOutputReserve, OutputReserveState,
        read_output_reserve_state,
    };
    use engine_proto::{
        ImportOutputReserveMode, SetImportOutputReserveRequest,
        engine_admin_client::EngineAdminClient,
    };

    let dir = std::env::temp_dir().join(format!("mach-engine-admin-it-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let downgrades = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let counter = Arc::clone(&downgrades);
    let admin = EngineAdminImpl::new(
        Some(Arc::new(move || {
            counter.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        })),
        &DisaggConfig {
            role: Some(DisaggRole::Import),
            output_reserve: ImportOutputReserve::Incremental,
            runtime_state_dir: Some(dir.clone()),
            ..DisaggConfig::default()
        },
    );
    let svc =
        InferenceServiceImpl::new(Arc::new(FakeEngine::new(vec![])), 128, ModelInfo::default());
    let (addr, shutdown_tx, _health, _server) = start_server_with_admin(svc, admin).await;

    let mut client = None;
    for _ in 0..20 {
        match EngineAdminClient::connect(format!("http://{addr}")).await {
            Ok(connected) => {
                client = Some(connected);
                break;
            }
            Err(_) => tokio::time::sleep(std::time::Duration::from_millis(10)).await,
        }
    }
    let mut client = client.expect("connect failed after retries");
    let resp = client
        .set_import_output_reserve(SetImportOutputReserveRequest {
            mode: ImportOutputReserveMode::Full.into(),
            dry_run: false,
        })
        .await
        .expect("a downgrade succeeds")
        .into_inner();
    assert_eq!(resp.startup_mode(), ImportOutputReserveMode::Incremental);
    assert_eq!(resp.previous_mode(), ImportOutputReserveMode::Incremental);
    assert_eq!(resp.current_mode(), ImportOutputReserveMode::Full);
    assert!(resp.persisted);
    assert_eq!(downgrades.load(std::sync::atomic::Ordering::Relaxed), 1);
    assert_eq!(read_output_reserve_state(&dir), OutputReserveState::Full);

    let upgrade = client
        .set_import_output_reserve(SetImportOutputReserveRequest {
            mode: ImportOutputReserveMode::Incremental.into(),
            dry_run: false,
        })
        .await
        .expect_err("an upgrade is refused");
    assert_eq!(upgrade.code(), tonic::Code::FailedPrecondition);

    let _ = shutdown_tx.send(());
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Refuses every request with `refusal`: at submission, or, with
/// `on_stream`, by failing the stream it returns.
struct PrefillRefusingEngine {
    refusal: engine_core::PrefillRefusal,
    on_stream: bool,
}

impl engine_core::EngineHandle for PrefillRefusingEngine {
    fn submit(
        &self,
        request: Submission<'_>,
    ) -> Result<Arc<engine_core::AsyncTokenStream>, engine_core::EngineError> {
        request.kind.text_only()?;
        if !self.on_stream {
            return Err(engine_core::EngineError::PrefillRefused(self.refusal));
        }
        let stream = Arc::new(engine_core::AsyncTokenStream::new(engine_core::RequestId(
            1,
        )));
        stream.fail(engine_core::StreamError::PrefillRefused(self.refusal));
        Ok(stream)
    }

    fn cancel(&self, _: engine_core::RequestId) {}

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

/// A pipeline prefill refusal's `mach-*` metadata reaches a tonic client
/// both ways: on the RPC's error before any stream (response headers), and
/// as the stream's terminal status after it opened (trailers), which is how
/// a refusal decided after the arrival-time lookup arrives.
#[tokio::test]
async fn integration_prefill_refusal_metadata_reaches_the_client_both_ways() {
    let refusal = engine_core::PrefillRefusal {
        reason: engine_core::PrefillRefusalReason::OverBudget,
        retry_after: std::time::Duration::from_millis(3500),
        capacity: engine_core::CapacitySnapshot {
            active: 7,
            cap: 128,
            queued: 2,
            queued_tokens: 300_000,
            queued_uncached: 200_000,
            drain_tps: 90_000,
        },
    };
    let capacity = "active=7 cap=128 queued=2 queued_tokens=300000 queued_uncached=200000 \
                    drain_tps=90000";
    for on_stream in [false, true] {
        let svc = InferenceServiceImpl::new(
            Arc::new(PrefillRefusingEngine { refusal, on_stream }),
            128,
            ModelInfo::default(),
        );
        let (addr, shutdown_tx, _health, _server) = start_server(svc).await;
        let mut client = connect_client(addr).await;
        let req = GenerateRequest {
            token_ids: vec![1, 2, 3],
            max_new_tokens: 1,
            ..Default::default()
        };
        let status = match client.generate(tonic::Request::new(req)).await {
            Err(status) => {
                assert!(!on_stream, "a refusal at submission opens no stream");
                status
            }
            Ok(response) => {
                assert!(on_stream, "a refusal on the stream opens it first");
                let mut stream = response.into_inner();
                let first = stream.next().await.expect("the terminal status");
                first.expect_err("the stream ends with the refusal")
            }
        };
        assert_eq!(status.code(), tonic::Code::ResourceExhausted);
        let value = |key| status.metadata().get(key).unwrap().to_str().unwrap();
        assert_eq!(value("mach-refusal"), "prefill_over_budget");
        assert_eq!(value("mach-retry-after-ms"), "3500");
        assert_eq!(value("mach-capacity"), capacity);
        let _ = shutdown_tx.send(());
    }
}
