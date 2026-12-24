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
//! Protocol buffer types and tonic service traits for the Mach Inference Engine.
//!
//! This crate centralizes the prost-generated types and tonic-generated service
//! traits from `proto/modular/mach/v1/*.proto` so that the server,
//! the Rust client, and any future binding can share a single source of truth
//! without re-running codegen.
//!
//! Codegen runs through `buf generate` (see `buf.gen.yaml`), against the same
//! schema published to the Buf Schema Registry for the orchestrator's Go
//! bindings. buf's Rust plugins split messages and service stubs into two
//! files; the messages file ends with an `include!` of the service one, so the
//! single include below picks up both.

/// Generated protobuf and tonic code for `modular.mach.v1`.
pub mod v1 {
    // Prost deserializes via Default+reflection, not struct literals, so rustc
    // incorrectly flags these as unused.
    #![allow(
        dead_code,
        reason = "prost-generated types are deserialized via reflection, not struct literals"
    )]
    #![allow(
        unreachable_pub,
        reason = "prost-generated pub items cannot be suppressed without modifying generated code"
    )]
    #![allow(clippy::pedantic)]
    #![allow(
        clippy::doc_lazy_continuation,
        reason = "buf's prost plugin reproduces proto comments verbatim, so a \
                  numbered list in the schema lands as a rustdoc list whose \
                  continuation lines are unindented. Formatting the shared \
                  wire contract around a Rust markdown lint is the wrong \
                  trade; the comment reads correctly in the .proto."
    )]
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/src/gen/modular.mach.v1.rs"
    ));

    // Keep domain names stable when the schema follows RPC naming conventions.
    pub use PipelineWorkerDrainRequest as PipelineDrainRequest;
    pub use PipelineWorkerDrainResponse as PipelineDrainResponse;
    pub use PipelineWorkerEventsRequest as PipelineEventsRequest;
    pub use PipelineWorkerEventsResponse as PipelineEvent;
    pub use PipelineWorkerInitializeRequest as PipelineInitializeRequest;
    pub use PipelineWorkerInitializeResponse as PipelineInitializeResponse;
    pub use PipelineWorkerPlansRequest as PipelinePlan;
    pub use PipelineWorkerPlansResponse as PipelinePlansResponse;
    pub use pipeline_worker_events_response as pipeline_event;
}

/// Serialized `FileDescriptorSet` for the mach protos, for `tonic-reflection`.
/// Emitted by buf's prost plugin (`file_descriptor_set` in `buf.gen.yaml`).
pub use v1::FILE_DESCRIPTOR_SET;
/// Re-export of the tonic-generated `EngineAdmin` client module.
///
/// Use `engine_admin_client::EngineAdminClient` to call an engine's operator
/// controls on its gRPC port.
pub use v1::engine_admin_client;
/// Re-export of the tonic-generated `EngineAdmin` server module.
pub use v1::engine_admin_server;
/// Re-export of the tonic-generated gRPC client module.
///
/// Use `inference_engine_client::InferenceEngineClient` to connect to a
/// running `InferenceEngine` gRPC service.
pub use v1::inference_engine_client;
/// Re-export of the tonic-generated gRPC server module.
///
/// Use `inference_engine_server::InferenceEngine` to implement the service
/// trait and `inference_engine_server::InferenceEngineServer` to wrap the
/// implementation for use with a tonic `Server`.
pub use v1::inference_engine_server;
pub use v1::*;

impl std::fmt::Debug for WatermarkRequest {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("WatermarkRequest(..)")
    }
}

#[cfg(test)]
mod tests {
    use prost::Message as _;

    use super::*;

    #[test]
    fn watermark_wire_fields_preserve_explicit_false_and_empty_parameters() {
        // Both tags must survive decoding so admission can reject a conflict.
        let request = GenerateRequest::decode(&[0xa8, 0x01, 0, 0xb2, 0x01, 0][..]).unwrap();
        assert_eq!(request.watermark_request_enabled, Some(false));
        assert_eq!(request.watermark, Some(WatermarkRequest::default()));
    }

    #[test]
    fn watermark_roundtrips_presence_without_printing_secrets() {
        let request = GenerateRequest {
            watermark: Some(WatermarkRequest {
                enabled: Some(false),
                key: Some("abcdef0123456789".into()),
                hash_key: Some(u64::MAX),
                message: Some("0001010111".into()),
                delta: Some(0.0),
                ..Default::default()
            }),
            ..Default::default()
        };
        let decoded = GenerateRequest::decode(request.encode_to_vec().as_slice()).unwrap();
        assert_eq!(decoded, request);
        let debug = format!("{decoded:?}");
        assert!(debug.contains("WatermarkRequest(..)"));
        for secret in ["abcdef0123456789", "0001010111", &u64::MAX.to_string()] {
            assert!(!debug.contains(secret));
        }
    }

    #[test]
    fn pipeline_domain_aliases_preserve_wire_encoding() {
        let plan = PipelinePlan {
            work_id: 7,
            slot_id: 2,
            slot_generation: 3,
            token_ids: vec![11],
            row_offsets: vec![0, 1],
            logical_tokens: 1,
            padded_tokens: 1,
            ..PipelinePlan::default()
        };
        let bytes = vec![
            0x10, 7, 0x18, 2, 0x20, 3, 0x32, 1, 11, 0x3a, 2, 0, 1, 0x40, 1, 0x48, 1,
        ];
        assert_eq!(plan.encode_to_vec(), bytes);
        assert_eq!(
            PipelineWorkerPlansRequest::decode(bytes.as_slice()).unwrap(),
            plan
        );
        let event = PipelineEvent {
            work_id: 7,
            slot_id: 2,
            slot_generation: 3,
            payload: Some(pipeline_event::Payload::Completion(PipelineCompletion {
                kind: 2,
            })),
            ..PipelineEvent::default()
        };
        let bytes = vec![0x10, 7, 0x20, 2, 0x28, 3, 0x32, 2, 0x08, 2];
        assert_eq!(event.encode_to_vec(), bytes);
        assert_eq!(
            PipelineWorkerEventsResponse::decode(bytes.as_slice()).unwrap(),
            event
        );
    }

    #[test]
    fn generate_request_roundtrips() {
        let req = GenerateRequest {
            token_ids: vec![1, 2, 3],
            max_new_tokens: 128,
            ignore_eos: false,
            structured_output: None,
            ..Default::default()
        };
        let bytes = req.encode_to_vec();
        let decoded = GenerateRequest::decode(bytes.as_slice()).unwrap();
        assert_eq!(req, decoded);
    }

    /// A hint survives the wire unread. Mach never parses these bytes, so the
    /// only property the engine owes is that what the orchestrator sent is what
    /// the dKV connector receives.
    #[test]
    fn generate_request_cache_hint_roundtrips() {
        let hint = br#"{"version":2,"instances":[],"groups":[]}"#.to_vec();
        let req = GenerateRequest {
            token_ids: vec![1, 2, 3],
            max_new_tokens: 8,
            dkv_cache_hint: hint.clone(),
            ..Default::default()
        };

        let decoded = GenerateRequest::decode(req.encode_to_vec().as_slice()).unwrap();

        assert_eq!(decoded.dkv_cache_hint, hint);
    }

    /// A request carrying no hint is byte-identical on the wire to one sent
    /// before the field existed, which is what lets the field ship ahead of the
    /// orchestrator that populates it.
    ///
    /// Pinned as literal bytes rather than as a length comparison, because a
    /// length assertion would pass for any encoding of the same size. What the
    /// literal catches is what the compiler does not: the field number
    /// changing, another field acquiring an encoding default, or a prost
    /// change to how an empty scalar is encoded. Giving the field presence is
    /// NOT among them and needs no test, since `optional bytes` makes this a
    /// `Option<Vec<u8>>` and the workspace stops compiling.
    #[test]
    fn a_request_without_a_cache_hint_adds_nothing_to_the_wire() {
        let req = GenerateRequest {
            token_ids: vec![1, 2, 3],
            max_new_tokens: 4,
            ..Default::default()
        };

        assert_eq!(
            req.encode_to_vec(),
            // token_ids: tag 1, length-delimited, three varints; then
            // max_new_tokens: tag 3, varint 4. Nothing else.
            vec![0x0A, 0x03, 0x01, 0x02, 0x03, 0x18, 0x04],
        );
    }

    #[test]
    fn generate_request_sampling_presence_roundtrips() {
        let req = GenerateRequest {
            token_ids: vec![1],
            max_new_tokens: 1,
            ignore_eos: false,
            temperature: Some(0.0),
            top_k: Some(17),
            top_p: Some(0.75),
            seed: Some(0),
            structured_output: None,
            ..Default::default()
        };
        let bytes = req.encode_to_vec();
        let decoded = GenerateRequest::decode(bytes.as_slice()).unwrap();
        assert_eq!(decoded.temperature, Some(0.0));
        assert_eq!(decoded.top_k, Some(17));
        assert_eq!(decoded.top_p, Some(0.75));
        assert_eq!(decoded.seed, Some(0));
    }

    #[test]
    fn generate_request_sampling_omission_roundtrips() {
        let req = GenerateRequest::default();
        let bytes = req.encode_to_vec();
        assert!(
            bytes.is_empty(),
            "an all-default request must not encode absent optional fields"
        );
        let decoded = GenerateRequest::decode(bytes.as_slice()).unwrap();
        assert!(decoded.temperature.is_none());
        assert!(decoded.top_k.is_none());
        assert!(decoded.top_p.is_none());
        assert!(decoded.seed.is_none());
    }

    #[test]
    fn generate_request_with_structured_output_roundtrips() {
        let frame = r#"{"xgrammar":{"schema_version":1,"tag":{},"gate":{"trigger":[48]}}}"#;
        let req = GenerateRequest {
            token_ids: vec![10, 20],
            max_new_tokens: 64,
            ignore_eos: false,
            structured_output: Some(StructuredOutput {
                grammar: frame.to_string(),
            }),
            ..Default::default()
        };
        let bytes = req.encode_to_vec();
        let decoded = GenerateRequest::decode(bytes.as_slice()).unwrap();
        assert_eq!(req, decoded);
        assert_eq!(decoded.structured_output.unwrap().grammar, frame);
    }

    /// Tag 2 carried the gating token ids before the frame did, so a peer still
    /// sending it must not break this one.
    #[test]
    fn a_peer_still_sending_the_old_gating_field_is_ignored() {
        // Field 2, wire type 2 (length-delimited), holding an empty message.
        let mut bytes = StructuredOutput {
            grammar: "{}".to_string(),
        }
        .encode_to_vec();
        bytes.extend_from_slice(&[0x12, 0x00]);

        let decoded = StructuredOutput::decode(bytes.as_slice()).expect("still decodes");
        assert_eq!(decoded.grammar, "{}");
    }

    #[test]
    fn get_model_info_response_roundtrips() {
        let resp = GetModelInfoResponse {
            model_id: "google/gemma-4-31B".to_string(),
            vocab_fingerprint: vec![0xde, 0xad, 0xbe, 0xef],
            supports_grammar: true,
            supports_multimodal: true,
            supports_image_generation: true,
            supports_audio_video_generation: false,
            disaggregation: Some(DisaggregationCapabilities {
                kv_export: true,
                kv_import: true,
                schema_version: 1,
                transport: "LIBFABRIC".to_string(),
                compat_digest: vec![7; 32],
                tp_degree: 2,
                page_size: 128,
                media: false,
                ..DisaggregationCapabilities::default()
            }),
            max_seq_len: 262_144,
            vision_config: br#"{"image": {}}"#.to_vec(),
            vision_config_sha256: "ab".repeat(32),
            encoder_import: "LIBFABRIC".to_string(),
            encoder_pulls: EncoderPulls::Required.into(),
            vision_compat_digest: vec![9; 32],
            supports_label_scoring: true,
            pulled_video_contract: 0,
            accepts_pulled_images: true,
            watermark_profile: "synthid_dual_key".to_string(),
        };
        let bytes = resp.encode_to_vec();
        let decoded = GetModelInfoResponse::decode(bytes.as_slice()).unwrap();
        assert_eq!(resp, decoded);
    }

    /// A generation request and its response carry no scoring fields, so an
    /// engine or client from before label scoring reads and writes the same
    /// bytes.
    #[test]
    fn label_scoring_fields_are_absent_unless_set() {
        let plain = GenerateRequest {
            token_ids: vec![1, 2, 3],
            ..Default::default()
        };
        assert!(plain.score_labels.is_none());
        let decoded = GenerateRequest::decode(plain.encode_to_vec().as_slice()).unwrap();
        assert!(decoded.score_labels.is_none());

        let scored = GenerateRequest {
            token_ids: vec![1, 2, 3],
            score_labels: Some(ScoreLabels {
                token_ids: vec![7, 9],
            }),
            ..Default::default()
        };
        let decoded = GenerateRequest::decode(scored.encode_to_vec().as_slice()).unwrap();
        assert_eq!(decoded.score_labels.unwrap().token_ids, [7, 9]);

        let done = GenerateResponse {
            done: true,
            label_scores: Some(LabelScores {
                log_probs: vec![-0.5, -2.0],
            }),
            ..Default::default()
        };
        let decoded = GenerateResponse::decode(done.encode_to_vec().as_slice()).unwrap();
        assert_eq!(decoded.label_scores.unwrap().log_probs, [-0.5, -2.0]);
    }

    /// `supports_image_generation` is a proto3 scalar: a response encoded by a
    /// pre-image-generation engine decodes to `false`, so old servers read as
    /// image-incapable rather than failing.
    #[test]
    fn supports_image_generation_absent_decodes_to_false() {
        let legacy = GetModelInfoResponse {
            model_id: "google/gemma-4-31B".to_string(),
            supports_grammar: true,
            ..Default::default()
        };
        let decoded = GetModelInfoResponse::decode(legacy.encode_to_vec().as_slice()).unwrap();
        assert!(!decoded.supports_image_generation);
        assert_eq!(decoded.max_seq_len, 0, "an older engine reports no limit");
        assert_eq!(
            decoded.encoder_pulls(),
            EncoderPulls::Unspecified,
            "an older engine says nothing about encoder pulls"
        );
    }

    #[test]
    fn generate_request_with_media_roundtrips() {
        let req = GenerateRequest {
            token_ids: vec![10, 20, 30],
            max_new_tokens: 64,
            ignore_eos: false,
            media: vec![
                MediaItem {
                    modality: MediaModality::Image as i32,
                    payload: Some(media_item::Payload::Data(vec![0xFF, 0xD8, 0xFF])),
                    token_count: 252,
                    content_key: -42,
                    frame_count: 1,
                    layout_hint: None,
                    encoder_endpoint: String::new(),
                    encoder_handle: Vec::new(),
                    encoder_parts: Vec::new(),
                    width: 0,
                    height: 0,
                },
                MediaItem {
                    modality: MediaModality::Image as i32,
                    payload: Some(media_item::Payload::Url("https://example.com/a.png".into())),
                    token_count: 280,
                    content_key: 7,
                    frame_count: 1,
                    layout_hint: Some(LayoutHint {
                        max_long_side: Some(672),
                        fps: None,
                    }),
                    encoder_endpoint: String::new(),
                    encoder_handle: Vec::new(),
                    encoder_parts: Vec::new(),
                    width: 0,
                    height: 0,
                },
            ],
            ..Default::default()
        };
        let bytes = req.encode_to_vec();
        let decoded = GenerateRequest::decode(bytes.as_slice()).unwrap();
        assert_eq!(req, decoded);
        assert_eq!(decoded.media.len(), 2);
        assert_eq!(
            decoded.media[0].payload,
            Some(media_item::Payload::Data(vec![0xFF, 0xD8, 0xFF]))
        );
    }

    /// One video item carries the whole container plus the number of frames it
    /// expands to, so a 32-frame clip is a single item rather than 32 — which
    /// is what keeps it under the router's per-request media-item cap. The
    /// per-frame token count rides `token_count`.
    #[test]
    fn video_media_item_roundtrips_with_frame_count() {
        let req = GenerateRequest {
            token_ids: vec![1, 2, 3],
            max_new_tokens: 8,
            ignore_eos: false,
            media: vec![MediaItem {
                modality: MediaModality::Video as i32,
                payload: Some(media_item::Payload::Data(vec![0x00, 0x00, 0x00, 0x18])),
                token_count: 70,
                content_key: 99,
                frame_count: 32,
                layout_hint: Some(LayoutHint {
                    max_long_side: Some(1288),
                    fps: Some(0.5),
                }),
                encoder_endpoint: String::new(),
                encoder_handle: Vec::new(),
                encoder_parts: Vec::new(),
                width: 0,
                height: 0,
            }],
            ..Default::default()
        };
        let decoded = GenerateRequest::decode(req.encode_to_vec().as_slice()).unwrap();
        assert_eq!(req, decoded);
        let item = &decoded.media[0];
        assert_eq!(item.modality, MediaModality::Video as i32);
        assert_eq!(item.frame_count, 32);
        assert_eq!(item.token_count, 70, "per-frame, not per-video");
    }

    /// An engine built before `encoder_handle` decodes an item that carries one
    /// as if it did not, keeping its endpoint, so a router may send handles to
    /// any engine.
    #[test]
    fn an_old_decoder_ignores_the_encoder_handle() {
        /// `MediaItem` as an engine without field 9 decodes it.
        #[derive(Clone, PartialEq, ::prost::Message)]
        struct OldMediaItem {
            #[prost(int32, tag = "1")]
            modality: i32,
            #[prost(uint32, tag = "4")]
            token_count: u32,
            #[prost(int64, tag = "5")]
            content_key: i64,
            #[prost(string, tag = "8")]
            encoder_endpoint: String,
        }
        let item = MediaItem {
            modality: MediaModality::Image as i32,
            token_count: 252,
            content_key: -9,
            encoder_endpoint: "10.0.0.1:8091".to_owned(),
            encoder_handle: vec![0xAB; 64],
            ..Default::default()
        };
        let old = OldMediaItem::decode(item.encode_to_vec().as_slice()).unwrap();
        assert_eq!(
            old,
            OldMediaItem {
                modality: MediaModality::Image as i32,
                token_count: 252,
                content_key: -9,
                encoder_endpoint: "10.0.0.1:8091".to_owned(),
            }
        );
        let new = MediaItem::decode(item.encode_to_vec().as_slice()).unwrap();
        assert_eq!(new.encoder_handle, vec![0xAB; 64]);
    }

    /// An item without dimensions encodes as one from before them, and a
    /// payload-less item keeps its dimensions and endpoint on the wire.
    #[test]
    fn dimensions_are_absent_unless_set_and_survive_without_a_payload() {
        let item = MediaItem {
            modality: MediaModality::Image as i32,
            payload: Some(media_item::Payload::Data(vec![0xFF])),
            token_count: 252,
            content_key: 1,
            frame_count: 1,
            ..MediaItem::default()
        };
        let plain = item.encode_to_vec();
        let sized = MediaItem {
            width: 640,
            height: 480,
            ..item.clone()
        };
        assert_eq!(&sized.encode_to_vec()[..plain.len()], plain.as_slice());
        let bare = MediaItem {
            payload: None,
            encoder_endpoint: "encoder:9000".to_owned(),
            ..sized
        };
        let decoded = MediaItem::decode(bare.encode_to_vec().as_slice()).unwrap();
        assert_eq!(decoded, bare);
        assert_eq!((decoded.width, decoded.height), (640, 480));
    }

    /// `frame_count` is a proto3 scalar, so an image item that leaves it unset
    /// decodes to 0 rather than failing. The ingest path treats 0 and 1 alike
    /// for an image, which keeps every already-built image request valid on the
    /// new schema.
    #[test]
    fn frame_count_absent_decodes_to_zero_for_images() {
        let legacy = MediaItem {
            modality: MediaModality::Image as i32,
            payload: Some(media_item::Payload::Data(vec![0xFF])),
            token_count: 252,
            content_key: 1,
            frame_count: 0,
            layout_hint: None,
            encoder_endpoint: String::new(),
            encoder_handle: Vec::new(),
            encoder_parts: Vec::new(),
            width: 0,
            height: 0,
        };
        let decoded = MediaItem::decode(legacy.encode_to_vec().as_slice()).unwrap();
        assert_eq!(decoded.frame_count, 0);
    }

    /// A hint-free item encodes no `layout_hint` bytes, so it stays
    /// byte-identical to what a pre-hint router sends, and a hint whose fields
    /// are unset survives as present-but-empty, which the engine reads as the
    /// default layout.
    #[test]
    fn layout_hint_is_absent_unless_sent_and_its_fields_keep_presence() {
        let item = MediaItem {
            modality: MediaModality::Image as i32,
            payload: Some(media_item::Payload::Data(vec![0xFF])),
            token_count: 252,
            content_key: 1,
            frame_count: 1,
            layout_hint: None,
            encoder_endpoint: String::new(),
            encoder_handle: Vec::new(),
            encoder_parts: Vec::new(),
            width: 0,
            height: 0,
        };
        let plain = item.encode_to_vec();
        let decoded = MediaItem::decode(plain.as_slice()).unwrap();
        assert_eq!(decoded.layout_hint, None);

        let hinted = MediaItem {
            layout_hint: Some(LayoutHint::default()),
            ..item
        };
        let bytes = hinted.encode_to_vec();
        assert_eq!(&bytes[..plain.len()], plain.as_slice());
        let decoded = MediaItem::decode(bytes.as_slice()).unwrap();
        assert_eq!(decoded.layout_hint, Some(LayoutHint::default()));
        let hint = LayoutHint {
            max_long_side: Some(0),
            fps: Some(0.0),
        };
        let decoded = LayoutHint::decode(hint.encode_to_vec().as_slice()).unwrap();
        assert_eq!(decoded, hint, "an explicit zero is not an absent field");
    }

    #[test]
    fn media_absent_for_text_only_requests() {
        // Text-only requests must stay byte-identical on the wire: an empty
        // repeated field encodes to nothing.
        let req = GenerateRequest {
            token_ids: vec![1],
            max_new_tokens: 1,
            ignore_eos: false,
            ..Default::default()
        };
        let bytes = req.encode_to_vec();
        let decoded = GenerateRequest::decode(bytes.as_slice()).unwrap();
        assert!(decoded.media.is_empty());
    }

    #[test]
    fn get_model_info_request_roundtrips_empty() {
        let req = GetModelInfoRequest {};
        let bytes = req.encode_to_vec();
        assert!(bytes.is_empty());
        let decoded = GetModelInfoRequest::decode(bytes.as_slice()).unwrap();
        assert_eq!(req, decoded);
    }

    #[test]
    fn structured_output_absent_when_not_set() {
        let req = GenerateRequest {
            token_ids: vec![1],
            max_new_tokens: 0,
            ignore_eos: false,
            structured_output: None,
            ..Default::default()
        };
        let bytes = req.encode_to_vec();
        let decoded = GenerateRequest::decode(bytes.as_slice()).unwrap();
        assert!(decoded.structured_output.is_none());
    }

    #[test]
    fn generate_image_request_roundtrips() {
        let req = GenerateImageRequest {
            token_ids: vec![1, 2, 3],
            width: 512,
            height: 512,
            num_steps: 4,
            seed: Some(42),
            guidance: Some(3.5),
        };
        let bytes = req.encode_to_vec();
        let decoded = GenerateImageRequest::decode(bytes.as_slice()).unwrap();
        assert_eq!(req, decoded);
    }

    #[test]
    fn generate_image_request_override_presence_roundtrips() {
        // An explicit 0 seed must stay distinct from omission.
        let req = GenerateImageRequest {
            token_ids: vec![1],
            width: 512,
            height: 512,
            num_steps: 0,
            seed: Some(0),
            guidance: Some(0.0),
        };
        let decoded = GenerateImageRequest::decode(req.encode_to_vec().as_slice()).unwrap();
        assert_eq!(decoded.seed, Some(0));
        assert_eq!(decoded.guidance, Some(0.0));
    }

    #[test]
    fn generate_image_request_override_omission_roundtrips() {
        let req = GenerateImageRequest::default();
        let bytes = req.encode_to_vec();
        assert!(
            bytes.is_empty(),
            "an all-default request must not encode absent optional fields"
        );
        let decoded = GenerateImageRequest::decode(bytes.as_slice()).unwrap();
        assert!(decoded.seed.is_none());
        assert!(decoded.guidance.is_none());
    }

    #[test]
    fn generate_image_response_progress_roundtrips() {
        let resp = GenerateImageResponse {
            msg: Some(generate_image_response::Msg::Progress(ImageProgress {
                steps_completed: 3,
                total_steps: 4,
            })),
        };
        let decoded = GenerateImageResponse::decode(resp.encode_to_vec().as_slice()).unwrap();
        assert_eq!(resp, decoded);
    }

    #[test]
    fn generate_image_response_image_roundtrips() {
        // 2x2 RGB8 image: 12 bytes, row-major.
        let resp = GenerateImageResponse {
            msg: Some(generate_image_response::Msg::Image(GeneratedImage {
                rgb8: (0u8..12).collect(),
                width: 2,
                height: 2,
                seed: 42,
            })),
        };
        let decoded = GenerateImageResponse::decode(resp.encode_to_vec().as_slice()).unwrap();
        assert_eq!(resp, decoded);
        let Some(generate_image_response::Msg::Image(image)) = decoded.msg else {
            panic!("expected the image arm");
        };
        assert_eq!(image.rgb8.len(), (image.width * image.height * 3) as usize);
    }

    #[test]
    fn generate_response_roundtrips() {
        let resp = GenerateResponse {
            token: 42,
            done: true,
            finish_reason: FinishReason::Stop as i32,
            cached_prompt_tokens: Some(13568),
            ..Default::default()
        };
        let bytes = resp.encode_to_vec();
        let decoded = GenerateResponse::decode(bytes.as_slice()).unwrap();
        assert_eq!(resp, decoded);
        assert_eq!(decoded.cached_prompt_tokens, Some(13568));
    }

    #[test]
    fn finish_reason_unspecified_is_zero() {
        assert_eq!(FinishReason::Unspecified as i32, 0);
    }

    #[test]
    fn finish_reason_stop_is_one() {
        assert_eq!(FinishReason::Stop as i32, 1);
    }

    #[test]
    fn finish_reason_length_is_two() {
        assert_eq!(FinishReason::Length as i32, 2);
    }

    #[test]
    fn finish_reason_from_i32() {
        assert_eq!(FinishReason::try_from(0), Ok(FinishReason::Unspecified));
        assert_eq!(FinishReason::try_from(1), Ok(FinishReason::Stop));
        assert_eq!(FinishReason::try_from(2), Ok(FinishReason::Length));
        assert!(FinishReason::try_from(99).is_err());
    }

    #[test]
    fn generate_request_empty_token_ids() {
        let req = GenerateRequest {
            token_ids: vec![],
            max_new_tokens: 0,
            ignore_eos: true,
            structured_output: None,
            ..Default::default()
        };
        let bytes = req.encode_to_vec();
        let decoded = GenerateRequest::decode(bytes.as_slice()).unwrap();
        assert_eq!(req, decoded);
    }

    #[test]
    fn generate_response_not_done_has_no_finish_reason() {
        let resp = GenerateResponse {
            token: 7,
            done: false,
            finish_reason: FinishReason::Unspecified as i32,
            cached_prompt_tokens: None,
            ..Default::default()
        };
        let bytes = resp.encode_to_vec();
        let decoded = GenerateResponse::decode(bytes.as_slice()).unwrap();
        assert!(!decoded.done);
        assert_eq!(decoded.finish_reason, FinishReason::Unspecified as i32);
        assert_eq!(
            decoded.cached_prompt_tokens, None,
            "an unset cached prefix must survive the wire as absent, not as 0"
        );
    }

    /// Both roles survive the wire, and the handle bytes arrive untouched: the
    /// engine owns their schema, so the transport must not interpret them.
    #[test]
    fn disaggregation_params_roundtrip() {
        for role in [
            disaggregation_params::Role::KvExport(KvExport {
                lease_ms: 30_000,
                reservation: Vec::new(),
            }),
            disaggregation_params::Role::KvImport(KvImport {
                kv_handle: vec![0, 1, 2, 255],
                reservation: Vec::new(),
            }),
        ] {
            let req = GenerateRequest {
                token_ids: vec![1, 2, 3],
                disaggregation: Some(DisaggregationParams { role: Some(role) }),
                ..Default::default()
            };
            let decoded = GenerateRequest::decode(req.encode_to_vec().as_slice()).unwrap();
            assert_eq!(req, decoded);
        }
    }

    /// A colocated request stays byte-identical to one sent before the
    /// disaggregation field existed.
    #[test]
    fn a_colocated_request_adds_nothing_to_the_wire() {
        let req = GenerateRequest {
            token_ids: vec![1, 2, 3],
            max_new_tokens: 4,
            disaggregation: None,
            ..Default::default()
        };
        assert_eq!(
            req.encode_to_vec(),
            vec![0x0A, 0x03, 0x01, 0x02, 0x03, 0x18, 0x04]
        );
    }

    /// An export's terminal message carries the handle; an import's carries the
    /// imported token count with presence, apart from the cached count.
    #[test]
    fn terminal_disaggregation_fields_roundtrip() {
        let export_done = GenerateResponse {
            done: true,
            finish_reason: FinishReason::Length as i32,
            cached_prompt_tokens: Some(0),
            kv_handle: vec![9, 9, 9],
            ..Default::default()
        };
        let decoded = GenerateResponse::decode(export_done.encode_to_vec().as_slice()).unwrap();
        assert_eq!(decoded.kv_handle, vec![9, 9, 9]);
        assert_eq!(decoded.imported_prompt_tokens, None);

        let import_done = GenerateResponse {
            done: true,
            finish_reason: FinishReason::Stop as i32,
            cached_prompt_tokens: Some(0),
            imported_prompt_tokens: Some(8191),
            ..Default::default()
        };
        let decoded = GenerateResponse::decode(import_done.encode_to_vec().as_slice()).unwrap();
        assert_eq!(decoded.imported_prompt_tokens, Some(8191));
        assert_eq!(decoded.cached_prompt_tokens, Some(0));
        assert!(decoded.kv_handle.is_empty());
    }

    /// The mode is an enum on the wire, so an unset one decodes to
    /// `Unspecified` and is refused rather than read as a downgrade.
    #[test]
    fn set_import_output_reserve_roundtrips() {
        let req = SetImportOutputReserveRequest {
            mode: ImportOutputReserveMode::Full as i32,
            dry_run: true,
        };
        let decoded =
            SetImportOutputReserveRequest::decode(req.encode_to_vec().as_slice()).unwrap();
        assert_eq!(decoded.mode(), ImportOutputReserveMode::Full);
        assert!(decoded.dry_run);
        assert_eq!(
            SetImportOutputReserveRequest::default().mode(),
            ImportOutputReserveMode::Unspecified
        );
        let resp = SetImportOutputReserveResponse {
            startup_mode: ImportOutputReserveMode::Incremental as i32,
            previous_mode: ImportOutputReserveMode::Incremental as i32,
            current_mode: ImportOutputReserveMode::Full as i32,
            persisted: true,
        };
        let decoded =
            SetImportOutputReserveResponse::decode(resp.encode_to_vec().as_slice()).unwrap();
        assert_eq!(resp, decoded);
    }

    #[test]
    fn release_kv_export_roundtrips() {
        let req = ReleaseKvExportRequest {
            reservation: Vec::new(),
            no_import_sent: false,
            kv_handle: vec![1, 2, 3],
        };
        let decoded = ReleaseKvExportRequest::decode(req.encode_to_vec().as_slice()).unwrap();
        assert_eq!(req, decoded);
        let resp = ReleaseKvExportResponse { released: true };
        let decoded = ReleaseKvExportResponse::decode(resp.encode_to_vec().as_slice()).unwrap();
        assert!(decoded.released);
    }
}
