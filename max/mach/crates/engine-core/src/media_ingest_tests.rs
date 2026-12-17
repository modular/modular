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

use std::io::Cursor;

use vision_preprocess::PreprocessConfig;

use super::*;

/// Gemma-4 multimodal token ids (the registry constant, restated so
/// these tests stay independent of the registry). Image and video share
/// the begin/end markers, as gemma-4 does.
const TOKENS: MultimodalTokens = MultimodalTokens {
    image: crate::ModalityTokens {
        soft_token_id: 258_880,
        begin_token_id: Some(255_999),
        end_token_id: Some(258_882),
    },
    video: Some(crate::ModalityTokens {
        soft_token_id: 258_884,
        begin_token_id: Some(255_999),
        end_token_id: Some(258_882),
    }),
    video_span: None,
};

/// Soft-token count gemma4's aspect-ratio-preserving layout computes for
/// any square image (448x448 golden case: grid 48x48 → 2304 patches / 9).
const SQUARE_SOFT_TOKENS: usize = 256;

fn gemma4_preprocessor() -> Preprocessor {
    let cfg: PreprocessConfig = serde_json::from_str("{}").unwrap();
    Preprocessor::new(multimodal::profile("gemma4").unwrap(), cfg)
}

fn gemma4_profile() -> &'static Profile {
    multimodal::profile("gemma4").unwrap()
}

/// Ingest against gemma4's image pipeline with no video one bound.
fn gemma4_ingest(prompt: &[i64], media: &[MediaInput]) -> Result<PreparedMedia, MediaIngestError> {
    prepare_request_media(
        prompt,
        media,
        &gemma4_preprocessor(),
        VideoPipeline::None,
        &TOKENS,
        gemma4_profile(),
    )
}

fn qwen_profile() -> &'static Profile {
    multimodal::profile("qwen3_5").unwrap()
}

fn m3_profile() -> &'static Profile {
    multimodal::profile(minimax_m3::PROFILE_NAME).unwrap()
}

/// Encodes a solid-color RGB image of the given size to PNG bytes.
fn png_bytes(width: u32, height: u32) -> Arc<[u8]> {
    let img = image::RgbImage::from_pixel(width, height, image::Rgb([40, 80, 120]));
    let mut buf = Cursor::new(Vec::new());
    image::DynamicImage::ImageRgb8(img)
        .write_to(&mut buf, image::ImageFormat::Png)
        .unwrap();
    buf.into_inner().into()
}

/// The key a well-behaved router computes for these bytes — what the
/// engine-side verification recomputes and expects.
fn wire_key(bytes: &[u8]) -> i64 {
    multimodal::content_key(bytes, 0)
}

fn image_input(bytes: Arc<[u8]>, declared: u32) -> MediaInput {
    let content_key = wire_key(&bytes);
    MediaInput {
        encoder_parts: Vec::new(),
        modality: MediaModality::Image,
        bytes,
        declared_token_count: declared,
        content_key,
        frame_count: 1,
        layout_hint: LayoutHint::NONE,
        dimensions: None,
    }
}

/// A video item: one payload owning `frames` placeholder runs, with
/// `declared` soft tokens PER frame.
fn video_input(bytes: Arc<[u8]>, declared: u32, frames: u32) -> MediaInput {
    let content_key = wire_key(&bytes);
    MediaInput {
        encoder_parts: Vec::new(),
        modality: MediaModality::Video,
        bytes,
        declared_token_count: declared,
        content_key,
        frame_count: frames,
        layout_hint: LayoutHint::NONE,
        dimensions: None,
    }
}

/// `prefix ++ boi ++ soft*n ++ eoi ++ suffix`, the shape the router
/// splices.
fn prompt_with_runs(run_lens: &[usize]) -> Vec<i64> {
    let mut prompt = vec![2, 106, 42];
    for &n in run_lens {
        prompt.push(TOKENS.image.begin_token_id.unwrap());
        prompt.extend(std::iter::repeat_n(TOKENS.image.soft_token_id, n));
        prompt.push(TOKENS.image.end_token_id.unwrap());
        prompt.push(7);
    }
    prompt
}

/// Every rejection maps onto exactly one `reason` series, and the four
/// run-accounting variants and the two hint refusals map onto none.
/// Exhaustive by construction: the match in `metric_reason` fails to
/// compile if a variant is added without a decision, and this pins which
/// decision each one got.
///
/// The `RunCountMismatch` / `FrameCountMismatch` pair is the point of the
/// split: the first is the router's prompt disagreeing with what the
/// request declared, the second is the engine's own decoder disagreeing
/// with the prompt, and only the second says anything about the media.
#[test]
fn video_contract_requires_eligible_profile_layout_and_pipeline() {
    let gemma = multimodal::profile("gemma4").unwrap();
    let m3 = multimodal::profile("minimax-m3").unwrap();
    let other = multimodal::profile("glm5_next").unwrap();
    let frames = Preprocessor::new_video(gemma, serde_json::from_str("{}").unwrap()).unwrap();
    let segments = MiniMaxM3Preprocessor::new(m3).unwrap();
    assert_eq!(video_contract(gemma, VideoPipeline::PerFrame(&frames)), 1);
    assert_eq!(
        video_contract(m3, VideoPipeline::PerSegmentedClip(&segments)),
        1
    );
    assert_eq!(
        video_contract(gemma, VideoPipeline::PerSegmentedClip(&segments)),
        0
    );
    assert_eq!(video_contract(m3, VideoPipeline::PerFrame(&frames)), 0);
    assert_eq!(video_contract(other, VideoPipeline::PerFrame(&frames)), 0);
    assert_eq!(
        video_contract(other, VideoPipeline::PerSegmentedClip(&segments)),
        0
    );
    assert_eq!(video_contract(gemma, VideoPipeline::None), 0);
}

#[test]
#[allow(
    clippy::too_many_lines,
    reason = "one row per variant, so the table grows with the enum"
)]
fn metric_reason_splits_payload_failures_from_run_accounting() {
    use MediaIngestErrorReason as R;

    let preprocess = |source| MediaIngestError::Preprocess { index: 0, source };
    let cases: &[(MediaIngestError, Option<R>)] = &[
        (
            MediaIngestError::RunCountMismatch {
                runs: 1,
                claimed: 2,
            },
            None,
        ),
        (
            MediaIngestError::RunKindMismatch {
                index: 0,
                expected: RunKind::Image,
                found: RunKind::Video,
            },
            None,
        ),
        (
            MediaIngestError::FrameCountMismatch {
                index: 0,
                runs: 3,
                produced: 2,
            },
            Some(R::FrameCountMismatch),
        ),
        (MediaIngestError::VideoFrameCountInvalid { index: 0 }, None),
        (MediaIngestError::VideoNotServed { index: 0 }, None),
        (MediaIngestError::LayoutHintNotServed { index: 0 }, None),
        (
            MediaIngestError::InvalidLayoutHint {
                index: 0,
                source: HintError::FpsOnImage,
            },
            None,
        ),
        (
            MediaIngestError::VideoUnsupported { index: 0 },
            Some(R::VideoUnsupported),
        ),
        (
            MediaIngestError::ContentKeyMismatch {
                index: 0,
                declared: 1,
                computed: 2,
            },
            Some(R::ContentKeyMismatch),
        ),
        (
            MediaIngestError::TokenCountMismatch {
                index: 0,
                declared: 1,
                computed: 2,
            },
            Some(R::TokenCountMismatch),
        ),
        (
            MediaIngestError::RunLengthMismatch {
                index: 0,
                run_len: 1,
                computed: 2,
            },
            Some(R::RunLengthMismatch),
        ),
        (
            MediaIngestError::GridSizeMismatch {
                index: 0,
                grid: (2, 2),
                num_soft_tokens: 5,
            },
            Some(R::GridMismatch),
        ),
        // A decompression bomb stays apart from a corrupt file; the rest
        // of the preprocessor's geometry refusals share one series.
        (
            preprocess(PreprocessError::TooLarge(String::new())),
            Some(R::PixelBudgetExceeded),
        ),
        (
            preprocess(PreprocessError::Decode(String::new())),
            Some(R::DecodeFailed),
        ),
        (
            preprocess(PreprocessError::UnsupportedFormat),
            Some(R::UnsupportedFormat),
        ),
        (
            preprocess(PreprocessError::UnsupportedVideoCodec(String::new())),
            Some(R::UnsupportedFormat),
        ),
        (
            preprocess(PreprocessError::Layout(String::new())),
            Some(R::LayoutFailed),
        ),
        (
            preprocess(PreprocessError::Resize(String::new())),
            Some(R::LayoutFailed),
        ),
        (
            preprocess(PreprocessError::Config(String::new())),
            Some(R::LayoutFailed),
        ),
        (preprocess(PreprocessError::Internal(String::new())), None),
        (preprocess(PreprocessError::Backend(String::new())), None),
    ];
    for (error, want) in cases {
        assert_eq!(error.metric_reason(), *want, "{error}");
    }
    assert!(preprocess(PreprocessError::Backend(String::new())).is_server_fault());
    assert!(!preprocess(PreprocessError::Decode(String::new())).is_server_fault());
}

#[test]
fn scan_finds_no_runs_in_a_text_only_prompt() {
    let runs = scan_placeholder_runs(&[1, 2, 3, 4], TOKENS.image.soft_token_id);
    assert!(runs.is_empty());
}

#[test]
fn scan_finds_runs_in_prompt_order_with_absolute_indices() {
    // Two runs: length 2 at [4,5], length 3 at [9,10,11]; markers and
    // text between them must split the runs.
    let s = TOKENS.image.soft_token_id;
    let b = TOKENS.image.begin_token_id.unwrap();
    let e = TOKENS.image.end_token_id.unwrap();
    let prompt = vec![2, 42, 43, b, s, s, e, 44, b, s, s, s, e];
    let runs = scan_placeholder_runs(&prompt, s);
    assert_eq!(runs.len(), 2);
    assert_eq!(runs[0].as_slice(), &[4, 5]);
    assert_eq!(runs[1].as_slice(), &[9, 10, 11]);
}

#[test]
fn scan_handles_runs_at_prompt_boundaries() {
    let s = TOKENS.image.soft_token_id;
    // A run starting at index 0 and one ending at the last index.
    let prompt = vec![s, s, 1, s];
    let runs = scan_placeholder_runs(&prompt, s);
    assert_eq!(runs.len(), 2);
    assert_eq!(runs[0].as_slice(), &[0, 1]);
    assert_eq!(runs[1].as_slice(), &[3]);
}

/// Gemma-4 minus the video path, for "video against an image-only model".
const IMAGE_ONLY_TOKENS: MultimodalTokens = MultimodalTokens {
    video: None,
    video_span: None,
    ..TOKENS
};

/// `boi ++ soft*n ++ eoi` per frame, using the VIDEO soft-token id — the
/// shape the router splices for a clip.
fn prompt_with_video_frames(frames: usize, per_frame: usize) -> Vec<i64> {
    let v = TOKENS.video.unwrap().soft_token_id;
    let mut prompt = vec![2, 106, 42];
    for _ in 0..frames {
        prompt.push(TOKENS.image.begin_token_id.unwrap());
        prompt.extend(std::iter::repeat_n(v, per_frame));
        prompt.push(TOKENS.image.end_token_id.unwrap());
        // The per-frame "MM:SS" timestamp text between frames.
        prompt.push(7);
    }
    prompt
}

#[test]
fn scan_media_runs_tags_each_run_with_its_modality_in_document_order() {
    let s = TOKENS.image.soft_token_id;
    let v = TOKENS.video.unwrap().soft_token_id;
    // image run, text, video run, text, image run.
    let prompt = vec![s, s, 1, v, v, v, 2, s];
    let runs = scan_media_runs(&prompt, &TOKENS);
    assert_eq!(runs.len(), 3);
    assert_eq!(runs[0].kind, RunKind::Image);
    assert_eq!(runs[0].indices.as_slice(), &[0, 1]);
    assert_eq!(runs[1].kind, RunKind::Video);
    assert_eq!(runs[1].indices.as_slice(), &[3, 4, 5]);
    assert_eq!(runs[2].kind, RunKind::Image);
    assert_eq!(runs[2].indices.as_slice(), &[7]);
}

/// Two runs of different modalities that abut with no separator must stay
/// separate runs, or a video frame would be absorbed into an image's run.
#[test]
fn scan_media_runs_splits_abutting_runs_of_different_modalities() {
    let s = TOKENS.image.soft_token_id;
    let v = TOKENS.video.unwrap().soft_token_id;
    let runs = scan_media_runs(&[s, s, v, v], &TOKENS);
    assert_eq!(runs.len(), 2);
    assert_eq!(runs[0].kind, RunKind::Image);
    assert_eq!(runs[0].indices.as_slice(), &[0, 1]);
    assert_eq!(runs[1].kind, RunKind::Video);
    assert_eq!(runs[1].indices.as_slice(), &[2, 3]);
}

/// With no video id declared, video placeholders are just ordinary tokens.
#[test]
fn scan_media_runs_ignores_video_tokens_when_family_serves_no_video() {
    let v = TOKENS.video.unwrap().soft_token_id;
    assert!(scan_media_runs(&[v, v, v], &IMAGE_ONLY_TOKENS).is_empty());
}

/// The mapping is what this slice adds: a 32-frame video is ONE item owning
/// 32 runs. Reaching `VideoUnsupported` (the decode step) rather than a
/// mapping error proves the 32 runs were claimed by the single item.
#[test]
fn video_item_claims_one_run_per_frame() {
    let prompt = prompt_with_video_frames(32, 70);
    let media = [video_input(png_bytes(8, 8), 70, 32)];
    let err = gemma4_ingest(&prompt, &media).unwrap_err();
    assert!(
        matches!(err, MediaIngestError::VideoUnsupported { index: 0 }),
        "{err:?}"
    );
}

#[test]
fn video_frame_count_must_match_the_prompt_runs() {
    // 32 runs spliced, but the item declares 31 frames.
    let prompt = prompt_with_video_frames(32, 70);
    let media = [video_input(png_bytes(8, 8), 70, 31)];
    let err = gemma4_ingest(&prompt, &media).unwrap_err();
    assert!(
        matches!(
            err,
            MediaIngestError::RunCountMismatch {
                runs: 32,
                claimed: 31
            }
        ),
        "{err:?}"
    );
}

#[test]
fn video_with_zero_frames_is_rejected() {
    let prompt = prompt_with_video_frames(1, 70);
    let media = [video_input(png_bytes(8, 8), 70, 0)];
    let err = gemma4_ingest(&prompt, &media).unwrap_err();
    assert!(
        matches!(err, MediaIngestError::VideoFrameCountInvalid { index: 0 }),
        "{err:?}"
    );
}

#[test]
fn video_against_an_image_only_model_is_rejected() {
    let prompt = prompt_with_runs(&[SQUARE_SOFT_TOKENS]);
    let media = [video_input(png_bytes(8, 8), 70, 1)];
    let err = prepare_request_media(
        &prompt,
        &media,
        &gemma4_preprocessor(),
        VideoPipeline::None,
        &IMAGE_ONLY_TOKENS,
        gemma4_profile(),
    )
    .unwrap_err();
    assert!(
        matches!(err, MediaIngestError::VideoNotServed { index: 0 }),
        "{err:?}"
    );
}

/// An image payload against a video-spliced prompt (and the reverse) must
/// be a typed rejection, not a silently mis-scattered embedding.
#[test]
fn modality_must_match_the_run_it_consumes() {
    let video_prompt = prompt_with_video_frames(1, 70);
    let err = prepare_request_media(
        &video_prompt,
        &[image_input(png_bytes(64, 64), SQUARE_SOFT_TOKENS as u32)],
        &gemma4_preprocessor(),
        VideoPipeline::None,
        &TOKENS,
        gemma4_profile(),
    )
    .unwrap_err();
    assert!(
        matches!(
            err,
            MediaIngestError::RunKindMismatch {
                index: 0,
                expected: RunKind::Image,
                found: RunKind::Video
            }
        ),
        "{err:?}"
    );

    let image_prompt = prompt_with_runs(&[SQUARE_SOFT_TOKENS]);
    let err = prepare_request_media(
        &image_prompt,
        &[video_input(png_bytes(8, 8), 70, 1)],
        &gemma4_preprocessor(),
        VideoPipeline::None,
        &TOKENS,
        gemma4_profile(),
    )
    .unwrap_err();
    assert!(
        matches!(
            err,
            MediaIngestError::RunKindMismatch {
                index: 0,
                expected: RunKind::Video,
                found: RunKind::Image
            }
        ),
        "{err:?}"
    );
}

/// An image before a video still maps to its own run: the image is claimed
/// first, then the video's frames, so the failure is the video's decode
/// step and not a mapping error.
#[test]
fn image_and_video_in_one_request_map_in_document_order() {
    let mut prompt = prompt_with_runs(&[SQUARE_SOFT_TOKENS]);
    prompt.extend(prompt_with_video_frames(4, 70));
    let media = [
        image_input(png_bytes(64, 64), SQUARE_SOFT_TOKENS as u32),
        video_input(png_bytes(8, 8), 70, 4),
    ];
    let err = gemma4_ingest(&prompt, &media).unwrap_err();
    assert!(
        matches!(err, MediaIngestError::VideoUnsupported { index: 1 }),
        "{err:?}"
    );
}

/// An image item from a router that predates `frame_count` leaves it 0;
/// that must still claim exactly one run.
#[test]
fn image_with_unset_frame_count_still_claims_one_run() {
    let prompt = prompt_with_runs(&[SQUARE_SOFT_TOKENS]);
    let mut item = image_input(png_bytes(64, 64), SQUARE_SOFT_TOKENS as u32);
    item.frame_count = 0;
    let prepared = prepare_request_media(
        &prompt,
        &[item],
        &gemma4_preprocessor(),
        VideoPipeline::None,
        &TOKENS,
        gemma4_profile(),
    )
    .unwrap();
    assert_eq!(prepared.images.len(), 1);
}

/// A B-frame-free 16-frame clip; ingest math is decode-path agnostic.
const VIDEO_CLIP: &[u8] =
    include_bytes!("../../vision-preprocess/testdata/tiny_16f_8fps_64x64_nobframes.mp4");

fn gemma4_video_preprocessor() -> Preprocessor {
    let cfg: PreprocessConfig = serde_json::from_str("{}").unwrap();
    Preprocessor::new_video(multimodal::profile("gemma4").unwrap(), cfg)
        .expect("gemma4 serves video")
}

/// The end of the mapping: one video item becomes N consecutive image-like
/// spans, one per frame, each pointing at its own placeholder run.
#[test]
fn video_item_becomes_one_span_per_frame() {
    // 64x64 frames cost 64 soft tokens under the video budget.
    const PER_FRAME: usize = 64;
    let prompt = prompt_with_video_frames(16, PER_FRAME);
    let media = [video_input(VIDEO_CLIP.into(), PER_FRAME as u32, 16)];
    let video = gemma4_video_preprocessor();
    let prepared = prepare_request_media(
        &prompt,
        &media,
        &gemma4_preprocessor(),
        VideoPipeline::PerFrame(&video),
        &TOKENS,
        gemma4_profile(),
    )
    .unwrap();

    assert_eq!(prepared.images.len(), 16, "one span per frame");
    assert_eq!(prepared.content_keys.len(), 16);
    for (i, img) in prepared.images.iter().enumerate() {
        assert_eq!(img.num_tokens as usize, PER_FRAME, "frame {i}");
        assert_eq!(img.image_token_indices.len(), PER_FRAME, "frame {i}");
        // Never MediaGrid::Image: an M-RoPE consumer must reject the
        // frame rather than lay it out as a still.
        assert_eq!(img.grid, MediaGrid::VideoFrame, "frame {i}");
    }
    // Spans must be in prompt order and not overlap.
    for pair in prepared.images.windows(2) {
        assert!(pair[0].image_token_indices[0] < pair[1].image_token_indices[0]);
    }
}

/// The demuxer-side half of `FrameCountMismatch`: a 16-frame container
/// asked for 32 frames yields 16, and that disagreement is the engine's
/// decoder contradicting the prompt rather than a router splice error.
/// It must therefore reach `max.media.ingest_error_count`, or a frame
/// sampler that changed behaviour would 400 every video request with the
/// whole media family flat.
#[test]
fn a_demuxed_frame_count_below_the_prompt_runs_is_a_media_error() {
    const PER_FRAME: usize = 64;
    let prompt = prompt_with_video_frames(32, PER_FRAME);
    let media = [video_input(VIDEO_CLIP.into(), PER_FRAME as u32, 32)];
    let video = gemma4_video_preprocessor();
    let err = prepare_request_media(
        &prompt,
        &media,
        &gemma4_preprocessor(),
        VideoPipeline::PerFrame(&video),
        &TOKENS,
        gemma4_profile(),
    )
    .unwrap_err();
    assert!(
        matches!(
            err,
            MediaIngestError::FrameCountMismatch {
                index: 0,
                runs: 32,
                produced: 16
            }
        ),
        "{err:?}"
    );
    assert_eq!(
        err.metric_reason(),
        Some(MediaIngestErrorReason::FrameCountMismatch)
    );
}

/// Every frame needs its OWN cache key. Sharing the clip's key across
/// frames would make the embedding cache return frame 0's rows for every
/// frame, so the model would see the first frame sixteen times.
#[test]
fn each_frame_gets_a_distinct_cache_key() {
    const PER_FRAME: usize = 64;
    let prompt = prompt_with_video_frames(16, PER_FRAME);
    let media = [video_input(VIDEO_CLIP.into(), PER_FRAME as u32, 16)];
    let video = gemma4_video_preprocessor();
    let prepared = prepare_request_media(
        &prompt,
        &media,
        &gemma4_preprocessor(),
        VideoPipeline::PerFrame(&video),
        &TOKENS,
        gemma4_profile(),
    )
    .unwrap();

    let unique: std::collections::HashSet<_> = prepared.content_keys.iter().copied().collect();
    assert_eq!(unique.len(), 16, "frame cache keys must not collide");
}

/// Frame cache keys bind the SOURCE frame, not the ordinal within the
/// sampled set. The embedding cache outlives a request, and `frame_count`
/// is wire-supplied: the same bytes sampled at 4 and at 8 frames pick
/// different source frames for the same ordinal (16 frames: [0,5,10,15]
/// vs [0,2,4,6,8,10,12,15]), so ordinal keys would silently serve one
/// request's frame content for another's. Where the two samplings pick
/// the SAME source frame the key must match (the embedding is identical:
/// one resize plan per clip), and where they differ it must not.
#[test]
fn frame_cache_keys_bind_the_source_frame_across_sampling_densities() {
    const PER_FRAME: usize = 64;
    let video = gemma4_video_preprocessor();
    let keys_at = |frames: usize| {
        let prompt = prompt_with_video_frames(frames, PER_FRAME);
        let media = [video_input(
            VIDEO_CLIP.into(),
            PER_FRAME as u32,
            frames as u32,
        )];
        prepare_request_media(
            &prompt,
            &media,
            &gemma4_preprocessor(),
            VideoPipeline::PerFrame(&video),
            &TOKENS,
            gemma4_profile(),
        )
        .unwrap()
        .content_keys
    };
    let four = keys_at(4); // source frames [0, 5, 10, 15]
    let eight = keys_at(8); // source frames [0, 2, 4, 6, 8, 10, 12, 15]

    assert_eq!(four[0], eight[0], "both sample source frame 0");
    assert_eq!(four[2], eight[5], "both sample source frame 10");
    assert_eq!(four[3], eight[7], "both sample source frame 15");
    // The poisoning scenario: ordinal 1 is source frame 5 in one request
    // and source frame 2 in the other. Same ordinal, different pixels,
    // and the keys must differ.
    assert_ne!(four[1], eight[1], "ordinal 1 names different source frames");
    let eight_set: std::collections::HashSet<_> = eight.iter().copied().collect();
    assert!(
        !eight_set.contains(&four[1]),
        "source frame 5 is not in the 8-frame sampling at all"
    );
}

/// Without a video preprocessor the request is rejected rather than
/// silently dropping the clip.
#[test]
fn video_without_a_video_preprocessor_is_rejected() {
    let prompt = prompt_with_video_frames(16, 64);
    let media = [video_input(VIDEO_CLIP.into(), 64, 16)];
    let err = gemma4_ingest(&prompt, &media).unwrap_err();
    assert!(
        matches!(err, MediaIngestError::VideoUnsupported { index: 0 }),
        "{err:?}"
    );
}

/// Qwen3.5 token ids, restated like `TOKENS` so these tests stay
/// independent of the registry.
const QWEN_TOKENS: MultimodalTokens = MultimodalTokens {
    image: crate::ModalityTokens {
        soft_token_id: 248_056,
        begin_token_id: Some(248_053),
        end_token_id: Some(248_054),
    },
    video: Some(crate::ModalityTokens {
        soft_token_id: 248_057,
        begin_token_id: Some(248_053),
        end_token_id: Some(248_054),
    }),
    video_span: None,
};

fn qwen_image_preprocessor() -> QwenImagePreprocessor {
    let cfg: PreprocessConfig = serde_json::from_str(
        r#"{"patch_size": 16, "pooling_kernel_size": 2,
                "image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5],
                "do_normalize": true}"#,
    )
    .unwrap();
    QwenImagePreprocessor::new(
        QwenPreprocessor::new(multimodal::profile("qwen3_5").unwrap(), cfg, 2304, 2).unwrap(),
        2,
    )
}

fn qwen_clip_preprocessor() -> QwenClipPreprocessor {
    let cfg: PreprocessConfig = serde_json::from_str(
        r#"{"patch_size": 16, "pooling_kernel_size": 2,
                "image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5],
                "do_normalize": true}"#,
    )
    .unwrap();
    QwenClipPreprocessor::new(
        QwenPreprocessor::new_video(multimodal::profile("qwen3_5").unwrap(), cfg, 2304, 2).unwrap(),
        2,
    )
}

/// `grid_t` runs of `per_run` `<|video_pad|>` tokens, each wrapped in
/// vision markers with the timestamp label's text between runs — the shape
/// `Qwen3VLProcessor.replace_video_token` builds.
fn qwen_prompt_with_clip_runs(grid_t: usize, per_run: usize) -> Vec<i64> {
    let v = QWEN_TOKENS.video.unwrap();
    let mut prompt = vec![2, 42];
    for _ in 0..grid_t {
        // The "<12.5 seconds>" label is ordinary text ahead of the run.
        prompt.push(9);
        prompt.push(v.begin_token_id.unwrap());
        prompt.extend(std::iter::repeat_n(v.soft_token_id, per_run));
        prompt.push(v.end_token_id.unwrap());
    }
    prompt
}

/// A real clip through the whole per-clip ingest path: ONE `RequestImage`
/// carrying every run's placeholder indices and a `VideoClip` grid, so the
/// scheduler can split the runs back apart for positions while the tower
/// still sees one attention window.
///
/// The fixture is 16 frames at 8 fps of 64x64, so the qwen rule samples 4
/// frames -> grid (2, 4, 4) -> merged (2, 2): 2 runs of 4 placeholders,
/// 8 soft tokens total.
#[test]
fn qwen_clip_ingest_produces_one_item_with_every_run() {
    let clip = qwen_clip_preprocessor();
    let prompt = qwen_prompt_with_clip_runs(2, 4);
    // `declared_token_count` is PER RUN and `frame_count` is the RUN count
    // (grid_t), not the sampled frame count.
    let media = [video_input(VIDEO_CLIP.into(), 4, 2)];
    let prepared = prepare_request_media(
        &prompt,
        &media,
        &qwen_image_preprocessor(),
        VideoPipeline::PerClip(&clip),
        &QWEN_TOKENS,
        qwen_profile(),
    )
    .unwrap();

    assert_eq!(
        prepared.images.len(),
        1,
        "a clip is one vision item, not one per temporal patch"
    );
    let img = &prepared.images[0];
    assert_eq!(
        img.grid,
        MediaGrid::VideoClip { t: 2, h: 2, w: 2 },
        "merged units, one temporal patch"
    );
    assert_eq!(img.num_tokens, 8, "grid_t * merged_h * merged_w");
    assert_eq!(
        img.image_token_indices.len(),
        8,
        "every run's placeholders, concatenated"
    );
    assert!(matches!(img.source, EmbeddingSource::QwenPatches(_)));
    // The two runs are NOT adjacent: an end marker, the timestamp label's
    // text and a begin marker sit between them, which is what makes the
    // regrouping in `mrope::image_runs` necessary rather than cosmetic.
    let idx = &img.image_token_indices;
    assert_eq!(
        idx[3] + 4,
        idx[4],
        "three intervening tokens between run 0's last and run 1's first"
    );
}

/// The clip pipeline takes priority over the per-frame one, and a family
/// with neither still rejects video rather than serving it wrongly.
#[test]
fn qwen_video_without_a_clip_pipeline_is_rejected() {
    let prompt = qwen_prompt_with_clip_runs(2, 4);
    let media = [video_input(VIDEO_CLIP.into(), 4, 2)];
    let err = prepare_request_media(
        &prompt,
        &media,
        &qwen_image_preprocessor(),
        VideoPipeline::None,
        &QWEN_TOKENS,
        qwen_profile(),
    )
    .unwrap_err();
    assert!(
        matches!(err, MediaIngestError::VideoUnsupported { index: 0 }),
        "{err:?}"
    );
}

/// A router that declared the wrong run count must be rejected, not
/// reconciled: the engine recomputes the geometry and a disagreement is
/// silent corruption of what the placeholders stand for.
///
/// The count on this side comes out of the preprocessor's own `grid_t`,
/// so it reports `frame_count_mismatch` rather than going unmetered as
/// the router-splice `RunCountMismatch` does: a frame sampler that
/// changed behaviour would fail every video request on this path, and
/// `invalid_media` alone cannot tell an operator which path broke.
#[test]
fn qwen_clip_rejects_a_router_run_count_disagreement() {
    let clip = qwen_clip_preprocessor();
    // The clip really has 2 temporal patches; claim 3.
    let prompt = qwen_prompt_with_clip_runs(3, 4);
    let media = [video_input(VIDEO_CLIP.into(), 4, 3)];
    let err = prepare_request_media(
        &prompt,
        &media,
        &qwen_image_preprocessor(),
        VideoPipeline::PerClip(&clip),
        &QWEN_TOKENS,
        qwen_profile(),
    )
    .unwrap_err();
    assert!(
        matches!(
            err,
            MediaIngestError::FrameCountMismatch {
                index: 0,
                runs: 3,
                produced: 2
            }
        ),
        "{err:?}"
    );
    assert_eq!(
        err.metric_reason(),
        Some(MediaIngestErrorReason::FrameCountMismatch)
    );
}

/// The Qwen ingest path must populate `RequestImage::grid` in MERGED
/// units: the scheduler computes M-RoPE positions from it at prefill
/// admission and requires `h * w == run_len`, so a raw-patch grid (16x16
/// here) would reject every Qwen image.
#[test]
fn qwen_prepare_populates_merged_grid_and_qwen_patches() {
    // 256x256 is an identity smart-resize under the qwen3_5 profile: raw
    // grid 16x16, merge 2 -> 64 soft tokens on an 8x8 merged grid.
    let t = QWEN_TOKENS.image;
    let mut prompt = vec![2, 42, t.begin_token_id.unwrap()];
    prompt.extend(std::iter::repeat_n(t.soft_token_id, 64));
    prompt.push(t.end_token_id.unwrap());
    let bytes = png_bytes(256, 256);
    let media = [MediaInput {
        encoder_parts: Vec::new(),
        modality: MediaModality::Image,
        bytes: Arc::clone(&bytes),
        declared_token_count: 64,
        content_key: wire_key(&bytes),
        frame_count: 1,
        layout_hint: LayoutHint::NONE,
        dimensions: None,
    }];
    let prepared = prepare_request_media(
        &prompt,
        &media,
        &qwen_image_preprocessor(),
        VideoPipeline::None,
        &QWEN_TOKENS,
        qwen_profile(),
    )
    .unwrap();

    assert_eq!(prepared.images.len(), 1);
    let img = &prepared.images[0];
    assert_eq!(img.num_tokens, 64);
    assert_eq!(img.image_token_indices.len(), 64);
    assert_eq!(img.grid, MediaGrid::Image { h: 8, w: 8 });
    match &img.source {
        EmbeddingSource::QwenPatches(inputs) => {
            assert_eq!(inputs.num_patches, 256);
            assert_eq!(inputs.num_soft_tokens, 64);
            assert_eq!(inputs.grid_thw, vec![1, 16, 16]);
            assert_eq!(inputs.cu_seqlens, vec![0, 256]);
            assert_eq!(inputs.max_seqlen, 256);
            assert_eq!(inputs.pixel_values.len(), 256 * 1536);
        }
        other => panic!("expected QwenPatches, got {other:?}"),
    }
}

/// The shared declared-vs-computed check runs on the Qwen path too.
#[test]
fn qwen_prepare_rejects_declared_count_mismatch() {
    let t = QWEN_TOKENS.image;
    let mut prompt = vec![2, 42, t.begin_token_id.unwrap()];
    prompt.extend(std::iter::repeat_n(t.soft_token_id, 9));
    prompt.push(t.end_token_id.unwrap());
    let bytes = png_bytes(256, 256);
    let media = [MediaInput {
        encoder_parts: Vec::new(),
        modality: MediaModality::Image,
        bytes: Arc::clone(&bytes),
        declared_token_count: 9,
        content_key: wire_key(&bytes),
        frame_count: 1,
        layout_hint: LayoutHint::NONE,
        dimensions: None,
    }];
    let err = prepare_request_media(
        &prompt,
        &media,
        &qwen_image_preprocessor(),
        VideoPipeline::None,
        &QWEN_TOKENS,
        qwen_profile(),
    )
    .unwrap_err();
    assert!(
        matches!(
            err,
            MediaIngestError::TokenCountMismatch {
                index: 0,
                declared: 9,
                computed: 64,
            }
        ),
        "{err:?}"
    );
}

#[test]
fn prepare_happy_path_builds_patches_images() {
    let prompt = prompt_with_runs(&[SQUARE_SOFT_TOKENS]);
    let bytes = png_bytes(64, 64);
    let key = wire_key(&bytes);
    let media = [image_input(bytes, SQUARE_SOFT_TOKENS as u32)];
    let prepared = gemma4_ingest(&prompt, &media).unwrap();

    assert_eq!(prepared.content_keys.as_slice(), &[key]);
    assert_eq!(prepared.images.len(), 1);
    let img = &prepared.images[0];
    assert_eq!(img.content_key, key);
    assert_eq!(img.num_tokens as usize, SQUARE_SOFT_TOKENS);
    assert_eq!(img.image_token_indices.len(), SQUARE_SOFT_TOKENS);
    // The run starts right after the 3 prefix tokens + boi marker.
    assert_eq!(img.image_token_indices[0], 4);
    // A still image carries its merged grid for M-RoPE positions: a
    // square image is 16x16 merged units (gemma4: raw 48x48 / pooling 3),
    // whose product is the run length.
    assert_eq!(img.grid, MediaGrid::Image { h: 16, w: 16 });
    match &img.source {
        EmbeddingSource::Patches(p) => {
            assert_eq!(p.num_soft_tokens, SQUARE_SOFT_TOKENS);
            assert_eq!(p.patches.len(), p.num_patches * p.patch_dim * 2);
        }
        other => panic!("expected Patches, got {other:?}"),
    }
}

#[test]
fn prepare_maps_kth_item_to_kth_run() {
    let prompt = prompt_with_runs(&[SQUARE_SOFT_TOKENS, SQUARE_SOFT_TOKENS]);
    let media = [
        image_input(png_bytes(64, 64), SQUARE_SOFT_TOKENS as u32),
        image_input(png_bytes(96, 96), SQUARE_SOFT_TOKENS as u32),
    ];
    let (key_a, key_b) = (media[0].content_key, media[1].content_key);
    assert_ne!(key_a, key_b, "different bytes must key differently");
    let prepared = gemma4_ingest(&prompt, &media).unwrap();
    assert_eq!(prepared.content_keys.as_slice(), &[key_a, key_b]);
    assert_eq!(prepared.images[0].content_key, key_a);
    assert_eq!(prepared.images[1].content_key, key_b);
    // The second image's run starts after the first full span.
    assert!(
        prepared.images[1].image_token_indices[0]
            > prepared.images[0].image_token_indices[SQUARE_SOFT_TOKENS - 1]
    );
}

#[test]
fn prepare_with_no_media_and_no_runs_is_empty() {
    let prepared = prepare_request_media(
        &[1, 2, 3],
        &[],
        &gemma4_preprocessor(),
        VideoPipeline::None,
        &TOKENS,
        gemma4_profile(),
    )
    .unwrap();
    assert_eq!(prepared, PreparedMedia::default());
}

#[test]
fn prepare_rejects_media_without_placeholders() {
    let media = [image_input(png_bytes(64, 64), SQUARE_SOFT_TOKENS as u32)];
    let err = prepare_request_media(
        &[1, 2, 3],
        &media,
        &gemma4_preprocessor(),
        VideoPipeline::None,
        &TOKENS,
        gemma4_profile(),
    )
    .unwrap_err();
    assert!(
        matches!(
            err,
            MediaIngestError::RunCountMismatch {
                runs: 0,
                claimed: 1
            }
        ),
        "{err:?}"
    );
}

#[test]
fn prepare_rejects_run_count_mismatch() {
    // Two media items, one run.
    let prompt = prompt_with_runs(&[SQUARE_SOFT_TOKENS]);
    let media = [
        image_input(png_bytes(64, 64), SQUARE_SOFT_TOKENS as u32),
        image_input(png_bytes(64, 64), SQUARE_SOFT_TOKENS as u32),
    ];
    let err = gemma4_ingest(&prompt, &media).unwrap_err();
    assert!(
        matches!(
            err,
            MediaIngestError::RunCountMismatch {
                runs: 1,
                claimed: 2
            }
        ),
        "{err:?}"
    );
}

/// A WELL-FORMED video request — video placeholders in the prompt, matching
/// `frame_count` — still stops at the decode step until in-engine demux
/// lands. The prompt must carry video placeholders: pairing a video item
/// with an image-spliced prompt is now the sharper `RunKindMismatch`
/// instead, covered by `modality_must_match_the_run_it_consumes`.
#[test]
fn prepare_rejects_video() {
    let prompt = prompt_with_video_frames(1, 70);
    let media = [video_input(png_bytes(64, 64), 70, 1)];
    let err = gemma4_ingest(&prompt, &media).unwrap_err();
    assert!(
        matches!(err, MediaIngestError::VideoUnsupported { index: 0 }),
        "{err:?}"
    );
}

#[test]
fn prepare_rejects_undecodable_bytes() {
    // Empty and truncated payloads both fail as per-item decode errors.
    let valid = png_bytes(64, 64);
    let truncated: Arc<[u8]> = valid[..valid.len() / 2].into();
    for (bytes, what) in [
        (Arc::from(Vec::new().into_boxed_slice()), "empty"),
        (truncated, "truncated"),
    ] {
        let prompt = prompt_with_runs(&[SQUARE_SOFT_TOKENS]);
        let media = [image_input(bytes, SQUARE_SOFT_TOKENS as u32)];
        let err = gemma4_ingest(&prompt, &media).unwrap_err();
        assert!(
            matches!(err, MediaIngestError::Preprocess { index: 0, .. }),
            "{what}: {err:?}"
        );
        // The wrapped preprocess failure is exposed as the error source.
        assert!(std::error::Error::source(&err).is_some(), "{what}");
    }
}

#[test]
fn prepare_rejects_declared_count_mismatch() {
    let prompt = prompt_with_runs(&[SQUARE_SOFT_TOKENS]);
    let media = [image_input(png_bytes(64, 64), 99)];
    let err = gemma4_ingest(&prompt, &media).unwrap_err();
    assert!(
        matches!(
            err,
            MediaIngestError::TokenCountMismatch {
                index: 0,
                declared: 99,
                computed: SQUARE_SOFT_TOKENS,
            }
        ),
        "{err:?}"
    );
}

/// The cache-poisoning scenario the row-count checks cannot catch: a key
/// forged (or reused) for DIFFERENT bytes of the same shape. The engine
/// recomputes the key from the payload it holds and rejects the mismatch
/// before any decode, so a forged key can never name another image's
/// cached embeddings.
#[test]
fn prepare_rejects_a_forged_image_content_key() {
    let prompt = prompt_with_runs(&[SQUARE_SOFT_TOKENS]);
    // The key of image A, sent with image B's bytes (same square shape,
    // so every downstream row-count check would pass).
    let key_a = wire_key(&png_bytes(64, 64));
    let bytes_b = {
        let img = image::RgbImage::from_pixel(64, 64, image::Rgb([200, 10, 10]));
        let mut buf = Cursor::new(Vec::new());
        image::DynamicImage::ImageRgb8(img)
            .write_to(&mut buf, image::ImageFormat::Png)
            .unwrap();
        Arc::from(buf.into_inner().into_boxed_slice())
    };
    let computed_b = wire_key(&bytes_b);
    assert_ne!(key_a, computed_b);
    let media = [MediaInput {
        encoder_parts: Vec::new(),
        modality: MediaModality::Image,
        bytes: bytes_b,
        declared_token_count: SQUARE_SOFT_TOKENS as u32,
        content_key: key_a,
        frame_count: 1,
        layout_hint: LayoutHint::NONE,
        dimensions: None,
    }];
    let err = gemma4_ingest(&prompt, &media).unwrap_err();
    assert!(
        matches!(
            err,
            MediaIngestError::ContentKeyMismatch {
                index: 0,
                declared,
                computed,
            } if declared == key_a && computed == computed_b
        ),
        "{err:?}"
    );
}

/// A video's wire key is verified against the CLIP bytes before any frame
/// key is derived from it, so a forged clip key fails before demux.
#[test]
fn prepare_rejects_a_forged_video_content_key() {
    const PER_FRAME: usize = 64;
    let prompt = prompt_with_video_frames(16, PER_FRAME);
    let mut item = video_input(VIDEO_CLIP.into(), PER_FRAME as u32, 16);
    item.content_key ^= 1;
    let video = gemma4_video_preprocessor();
    let err = prepare_request_media(
        &prompt,
        &[item],
        &gemma4_preprocessor(),
        VideoPipeline::PerFrame(&video),
        &TOKENS,
        gemma4_profile(),
    )
    .unwrap_err();
    assert!(
        matches!(err, MediaIngestError::ContentKeyMismatch { index: 0, .. }),
        "{err:?}"
    );
}

#[test]
fn prepare_rejects_run_length_mismatch() {
    // Declared count matches the pixels, but the prompt was spliced with
    // a 3-token run.
    let prompt = prompt_with_runs(&[3]);
    let media = [image_input(png_bytes(64, 64), SQUARE_SOFT_TOKENS as u32)];
    let err = gemma4_ingest(&prompt, &media).unwrap_err();
    assert!(
        matches!(
            err,
            MediaIngestError::RunLengthMismatch {
                index: 0,
                run_len: 3,
                computed: SQUARE_SOFT_TOKENS,
            }
        ),
        "{err:?}"
    );
}

/// MiniMax-M3's image ids alone, for the layout-only image tests: a video
/// item against them is `VideoNotServed`. `ingest_m3` uses the registry's
/// ids, video included.
const M3_TOKENS: MultimodalTokens = MultimodalTokens {
    image: crate::ModalityTokens {
        soft_token_id: minimax_m3::IMAGE_TOKEN_ID as i64,
        begin_token_id: Some(minimax_m3::BEGIN_OF_IMAGE_ID as i64),
        end_token_id: Some(minimax_m3::END_OF_IMAGE_ID as i64),
    },
    video: None,
    video_span: None,
};

/// An M3 image pipeline reduced to its layout call: the header's
/// dimensions through the profile's `image_layout` at the hint's long
/// side, with no pixel work. Enough to show the hint reaches the layout
/// that `token_count` is checked against; `ingest_m3` runs the real one.
struct M3LayoutOnly;

impl ImageItemPreprocessor for M3LayoutOnly {
    fn prepare_image(
        &self,
        bytes: &[u8],
        hint: LayoutHint,
    ) -> Result<PreparedImageItem, PreprocessError> {
        let (width, height) = multimodal::image_dimensions(bytes)
            .map_err(|e| PreprocessError::Decode(e.to_string()))?;
        let layout = m3_profile()
            .image_layout(width, height, hint.max_long_side_pixel())
            .map_err(|e| PreprocessError::Layout(e.to_string()))?;
        let merge = m3_profile().vision().merge_size;
        Ok(PreparedImageItem {
            source: EmbeddingSource::HostBytes(Arc::from(&[][..])),
            num_soft_tokens: layout.token_count as usize,
            merged_grid: (layout.grid_h / merge, layout.grid_w / merge),
            positions: None,
            decode_time: Duration::ZERO,
        })
    }
}

fn m3_prompt(run_len: usize) -> Vec<i64> {
    let t = M3_TOKENS.image;
    let mut prompt = vec![1, 2, t.begin_token_id.unwrap()];
    prompt.extend(std::iter::repeat_n(t.soft_token_id, run_len));
    prompt.extend([t.end_token_id.unwrap(), 3]);
    prompt
}

/// An M3 image item as a well-behaved router sends it: the key folds the
/// hint's tier.
fn m3_image(bytes: Arc<[u8]>, declared: u32, hint: LayoutHint) -> MediaInput {
    let content_key = multimodal::content_key(&bytes, hint.content_key_tier(MediaKind::Image));
    MediaInput {
        layout_hint: hint,
        content_key,
        ..image_input(bytes, declared)
    }
}

fn long_side(v: u32) -> LayoutHint {
    LayoutHint {
        max_long_side: Some(v),
        fps: None,
    }
}

fn prepare_m3(prompt: &[i64], media: &[MediaInput]) -> Result<PreparedMedia, MediaIngestError> {
    prepare_request_media(
        prompt,
        media,
        &M3LayoutOnly,
        VideoPipeline::None,
        &M3_TOKENS,
        m3_profile(),
    )
}

/// 1344x672 is within M3's default 2016 long side, so it keeps its size
/// (96x48 patches, 1152 tokens); the low tier's 672 long side halves it
/// exactly (48x24 patches, 288 tokens).
const M3_DEFAULT_TOKENS: usize = 1152;
const M3_LOW_TIER_TOKENS: usize = 288;

/// An image's positions from its preprocessing graph reach the request
/// as its one run's.
#[test]
fn an_images_graph_positions_reach_the_request() {
    struct Positioned;
    impl ImageItemPreprocessor for Positioned {
        fn prepare_image(
            &self,
            bytes: &[u8],
            hint: LayoutHint,
        ) -> Result<PreparedImageItem, PreprocessError> {
            Ok(PreparedImageItem {
                positions: Some(RunPositions::grid(1, 2)),
                ..M3LayoutOnly.prepare_image(bytes, hint)?
            })
        }
    }
    let bytes = png_bytes(1344, 672);
    let prepared = prepare_request_media(
        &m3_prompt(M3_DEFAULT_TOKENS),
        &[m3_image(bytes, M3_DEFAULT_TOKENS as u32, LayoutHint::NONE)],
        &Positioned,
        VideoPipeline::None,
        &M3_TOKENS,
        m3_profile(),
    )
    .unwrap();
    assert_eq!(
        prepared.images[0].positions.as_deref(),
        Some(&[RunPositions::grid(1, 2)][..])
    );
}

/// The hint reaches the layout the declared count is checked against: a
/// count for the hinted layout is accepted, and the default layout's
/// count for the same bytes is not.
#[test]
fn a_hinted_image_is_laid_out_and_checked_at_the_hinted_long_side() {
    let bytes = png_bytes(1344, 672);

    let prepared = prepare_m3(
        &m3_prompt(M3_LOW_TIER_TOKENS),
        &[m3_image(
            Arc::clone(&bytes),
            M3_LOW_TIER_TOKENS as u32,
            long_side(672),
        )],
    )
    .unwrap();
    assert_eq!(prepared.images[0].num_tokens as usize, M3_LOW_TIER_TOKENS);
    assert_eq!(prepared.images[0].grid, MediaGrid::Image { h: 12, w: 24 });

    let err = prepare_m3(
        &m3_prompt(M3_DEFAULT_TOKENS),
        &[m3_image(
            Arc::clone(&bytes),
            M3_DEFAULT_TOKENS as u32,
            long_side(672),
        )],
    )
    .unwrap_err();
    assert!(
        matches!(
            err,
            MediaIngestError::TokenCountMismatch {
                index: 0,
                declared,
                computed: M3_LOW_TIER_TOKENS,
            } if declared as usize == M3_DEFAULT_TOKENS
        ),
        "{err:?}"
    );

    // A hint equal to the default is the default layout.
    for hint in [LayoutHint::NONE, long_side(2016)] {
        let prepared = prepare_m3(
            &m3_prompt(M3_DEFAULT_TOKENS),
            &[m3_image(Arc::clone(&bytes), M3_DEFAULT_TOKENS as u32, hint)],
        )
        .unwrap();
        assert_eq!(prepared.images[0].num_tokens as usize, M3_DEFAULT_TOKENS);
    }
}

/// The key folds the hint's tier, so one image at two layouts keys
/// twice; a hint-free item, or one at the default, folds tier 0 as
/// every item did before hints existed.
#[test]
fn the_content_key_is_checked_against_the_hints_tier() {
    let bytes = png_bytes(1344, 672);
    let prompt = m3_prompt(M3_LOW_TIER_TOKENS);

    let item = m3_image(
        Arc::clone(&bytes),
        M3_LOW_TIER_TOKENS as u32,
        long_side(672),
    );
    assert_eq!(item.content_key, multimodal::content_key(&bytes, 672));
    let prepared = prepare_m3(&prompt, &[item]).unwrap();
    assert_eq!(
        prepared.content_keys.as_slice(),
        &[multimodal::content_key(&bytes, 672)]
    );

    let untiered = MediaInput {
        content_key: wire_key(&bytes),
        ..m3_image(
            Arc::clone(&bytes),
            M3_LOW_TIER_TOKENS as u32,
            long_side(672),
        )
    };
    let err = prepare_m3(&prompt, &[untiered]).unwrap_err();
    assert!(
        matches!(
            err,
            MediaIngestError::ContentKeyMismatch { index: 0, computed, .. }
                if computed == multimodal::content_key(&bytes, 672)
        ),
        "{err:?}"
    );

    // Unnormalized defaults key as the default, never on their value.
    let prompt = m3_prompt(M3_DEFAULT_TOKENS);
    let default_hint = long_side(2016);
    let item = m3_image(Arc::clone(&bytes), M3_DEFAULT_TOKENS as u32, default_hint);
    assert_eq!(item.content_key, wire_key(&bytes));
    prepare_m3(&prompt, &[item]).unwrap();
    let keyed_on_value = MediaInput {
        content_key: multimodal::content_key(&bytes, 2016),
        ..m3_image(Arc::clone(&bytes), M3_DEFAULT_TOKENS as u32, default_hint)
    };
    assert!(matches!(
        prepare_m3(&prompt, &[keyed_on_value]),
        Err(MediaIngestError::ContentKeyMismatch { index: 0, .. })
    ));
}

/// The served M3 pipeline: the real preprocessor, clips included, and
/// the checkpoint's ids.
fn ingest_m3(prompt: &[i64], media: &[MediaInput]) -> Result<PreparedMedia, MediaIngestError> {
    let tokens = crate::test_models::MINIMAX_M3_MULTIMODAL_TOKENS;
    let preproc = MiniMaxM3Preprocessor::new(m3_profile()).unwrap();
    prepare_request_media(
        prompt,
        media,
        &preproc,
        VideoPipeline::PerSegmentedClip(&preproc),
        &tokens,
        m3_profile(),
    )
}

fn ingest_m3_cached(
    prompt: &[i64],
    media: &[MediaInput],
    cache: &Mutex<VisionEmbeddingCache>,
    image: &dyn ImageItemPreprocessor,
) -> Result<PreparedMedia, MediaIngestError> {
    let tokens = crate::test_models::MINIMAX_M3_MULTIMODAL_TOKENS;
    let preproc = MiniMaxM3Preprocessor::new(m3_profile()).unwrap();
    prepare_request_media_with_cache(
        prompt,
        media,
        image,
        VideoPipeline::PerSegmentedClip(&preproc),
        &tokens,
        m3_profile(),
        Some(cache),
    )
}

fn gemma4_ingest_external(
    prompt: &[i64],
    media: &[MediaInput],
    preproc: &dyn ImageItemPreprocessor,
    external: &[Option<ExternalEmbedding>],
) -> Result<PreparedMedia, MediaIngestError> {
    prepare_request_media_with_external(
        prompt,
        media,
        preproc,
        VideoPipeline::None,
        &TOKENS,
        gemma4_profile(),
        None,
        external,
    )
}

#[test]
fn external_rows_replace_gemma4_preprocessing() {
    let prompt = prompt_with_runs(&[SQUARE_SOFT_TOKENS]);
    let item = image_input(png_bytes(64, 64), SQUARE_SOFT_TOKENS as u32);
    let rows: Arc<[u8]> = Arc::from(vec![3u8; 12]);
    let external = [Some(ExternalEmbedding {
        rows: SQUARE_SOFT_TOKENS as u32,
        bytes: Arc::clone(&rows),
        device: None,
    })];
    let prepared = gemma4_ingest_external(
        &prompt,
        std::slice::from_ref(&item),
        &NoImageDecode,
        &external,
    )
    .unwrap();
    let image = &prepared.images[0];
    assert_eq!(image.source, EmbeddingSource::HostBytes(rows));
    assert_eq!(image.num_tokens as usize, SQUARE_SOFT_TOKENS);
    assert_eq!(image.content_key, item.content_key);
    // The header-only layout must land on the grid local preprocessing
    // would have produced, or M-RoPE families would mis-position tokens.
    let local = gemma4_ingest(&prompt, &[item]).unwrap();
    assert_eq!(image.grid, local.images[0].grid);
    assert_eq!(
        image.image_token_indices,
        local.images[0].image_token_indices
    );
}

#[test]
fn external_rows_of_the_wrong_count_encode_locally() {
    let prompt = prompt_with_runs(&[SQUARE_SOFT_TOKENS]);
    let item = image_input(png_bytes(64, 64), SQUARE_SOFT_TOKENS as u32);
    let external = [Some(ExternalEmbedding {
        rows: SQUARE_SOFT_TOKENS as u32 - 1,
        bytes: Arc::from(vec![3u8; 12]),
        device: None,
    })];
    let prepared =
        gemma4_ingest_external(&prompt, &[item], &gemma4_preprocessor(), &external).unwrap();
    assert!(matches!(
        prepared.images[0].source,
        EmbeddingSource::Patches(_)
    ));
}

#[test]
fn external_rows_only_apply_to_their_own_item() {
    let prompt = prompt_with_runs(&[SQUARE_SOFT_TOKENS, SQUARE_SOFT_TOKENS]);
    let media = [
        image_input(png_bytes(64, 64), SQUARE_SOFT_TOKENS as u32),
        image_input(png_bytes(96, 96), SQUARE_SOFT_TOKENS as u32),
    ];
    let rows: Arc<[u8]> = Arc::from(vec![9u8; 4]);
    let external = [
        None,
        Some(ExternalEmbedding {
            rows: SQUARE_SOFT_TOKENS as u32,
            bytes: Arc::clone(&rows),
            device: None,
        }),
    ];
    let prepared =
        gemma4_ingest_external(&prompt, &media, &gemma4_preprocessor(), &external).unwrap();
    assert!(matches!(
        prepared.images[0].source,
        EmbeddingSource::Patches(_)
    ));
    assert_eq!(prepared.images[1].source, EmbeddingSource::HostBytes(rows));
}

#[test]
fn external_rows_get_the_qwen_merged_grid_local_preprocessing_would() {
    // A non-square image, so a swapped or unmerged grid would show.
    let t = QWEN_TOKENS.image;
    let bytes = png_bytes(320, 192);
    let declared = qwen_profile()
        .image_layout(320, 192, None)
        .unwrap()
        .token_count as usize;
    let mut prompt = vec![2, 42, t.begin_token_id.unwrap()];
    prompt.extend(std::iter::repeat_n(t.soft_token_id, declared));
    prompt.push(t.end_token_id.unwrap());
    let item = MediaInput {
        encoder_parts: Vec::new(),
        modality: MediaModality::Image,
        bytes: Arc::clone(&bytes),
        declared_token_count: declared as u32,
        content_key: wire_key(&bytes),
        frame_count: 1,
        layout_hint: LayoutHint::NONE,
        dimensions: None,
    };
    let ingest = |preproc: &dyn ImageItemPreprocessor, external: &[Option<ExternalEmbedding>]| {
        prepare_request_media_with_external(
            &prompt,
            std::slice::from_ref(&item),
            preproc,
            VideoPipeline::None,
            &QWEN_TOKENS,
            qwen_profile(),
            None,
            external,
        )
        .unwrap()
    };
    let local = ingest(&qwen_image_preprocessor(), &[]);
    let external = [Some(ExternalEmbedding {
        rows: declared as u32,
        bytes: Arc::from(vec![1u8; 8]),
        device: None,
    })];
    let pulled = ingest(&NoImageDecode, &external);
    assert_eq!(pulled.images[0].grid, local.images[0].grid);
    let MediaGrid::Image { h, w } = pulled.images[0].grid else {
        panic!("expected an image grid");
    };
    assert!(h < w, "landscape image must keep its orientation");
}

/// `item` as a router sends it to an engine that pulls: no bytes, its
/// header dimensions on the wire, and its key as the encoder computed it.
fn bare(item: &MediaInput, width: u32, height: u32) -> MediaInput {
    MediaInput {
        bytes: Arc::from([]),
        dimensions: Some((width, height)),
        ..item.clone()
    }
}

#[test]
fn a_bare_image_lays_its_pulled_rows_out_as_one_with_bytes_does() {
    // Non-square, so swapped wire dimensions would show in the grid.
    let t = QWEN_TOKENS.image;
    let bytes = png_bytes(320, 192);
    let declared = qwen_profile()
        .image_layout(320, 192, None)
        .unwrap()
        .token_count;
    let mut prompt = vec![2, 42, t.begin_token_id.unwrap()];
    prompt.extend(std::iter::repeat_n(t.soft_token_id, declared as usize));
    prompt.push(t.end_token_id.unwrap());
    let with_bytes = MediaInput {
        encoder_parts: Vec::new(),
        modality: MediaModality::Image,
        bytes: Arc::clone(&bytes),
        declared_token_count: declared,
        content_key: wire_key(&bytes),
        frame_count: 1,
        layout_hint: LayoutHint::NONE,
        dimensions: None,
    };
    let rows: Arc<[u8]> = Arc::from(vec![1u8; 8]);
    let external = [Some(ExternalEmbedding {
        rows: declared,
        bytes: Arc::clone(&rows),
        device: None,
    })];
    let ingest = |item: &MediaInput| {
        prepare_request_media_with_external(
            &prompt,
            std::slice::from_ref(item),
            &NoImageDecode,
            VideoPipeline::None,
            &QWEN_TOKENS,
            qwen_profile(),
            None,
            &external,
        )
    };
    let expected = ingest(&with_bytes).unwrap();
    let pulled = ingest(&bare(&with_bytes, 320, 192)).unwrap();
    assert_eq!(pulled.images, expected.images);
    assert_eq!(pulled.content_keys, expected.content_keys);
    assert_eq!(pulled.images[0].source, EmbeddingSource::HostBytes(rows));
}

/// The engine cannot hash bytes it was not sent, so a bare image's key is
/// the encoder's to vouch for, and is not recomputed here.
#[test]
fn a_bare_image_is_not_refused_for_a_key_it_cannot_recompute() {
    let prompt = prompt_with_runs(&[SQUARE_SOFT_TOKENS]);
    let mut item = bare(
        &image_input(png_bytes(64, 64), SQUARE_SOFT_TOKENS as u32),
        64,
        64,
    );
    item.content_key = 1234;
    let external = [Some(ExternalEmbedding {
        rows: SQUARE_SOFT_TOKENS as u32,
        bytes: Arc::from(vec![3u8; 12]),
        device: None,
    })];
    let prepared = gemma4_ingest_external(&prompt, &[item], &NoImageDecode, &external).unwrap();
    assert_eq!(prepared.content_keys.as_slice(), [1234]);
}

/// Without bytes there is no local encode to fall back to: an item with
/// no usable rows is refused, never decoded, and a count its own wire
/// dimensions contradict is the router's layout error.
#[test]
fn a_bare_image_without_usable_rows_is_refused() {
    let prompt = prompt_with_runs(&[SQUARE_SOFT_TOKENS]);
    let item = bare(
        &image_input(png_bytes(64, 64), SQUARE_SOFT_TOKENS as u32),
        64,
        64,
    );
    let wrong_count = [Some(ExternalEmbedding {
        rows: SQUARE_SOFT_TOKENS as u32 - 1,
        bytes: Arc::from(vec![3u8; 12]),
        device: None,
    })];
    for external in [&[][..], &[None][..], &wrong_count[..]] {
        let err = gemma4_ingest_external(
            &prompt,
            std::slice::from_ref(&item),
            &NoImageDecode,
            external,
        )
        .unwrap_err();
        assert!(
            matches!(
                err,
                MediaIngestError::RowsUnavailable { index: 0, content_key }
                    if content_key == item.content_key
            ),
            "{err}"
        );
        assert_eq!(err.metric_reason(), None);
    }
    let mut lying = item;
    lying.declared_token_count -= 1;
    let err = gemma4_ingest_external(&prompt, &[lying], &NoImageDecode, &[None]).unwrap_err();
    assert!(
        matches!(err, MediaIngestError::TokenCountMismatch { index: 0, .. }),
        "{err}"
    );
}

#[test]
fn external_rows_get_the_m3_layout_local_preprocessing_would() {
    // A non-square image, so a swapped or unmerged grid would show.
    let bytes = png_bytes(224, 112);
    let rows = m3_profile()
        .image_layout(224, 112, None)
        .unwrap()
        .token_count;
    let prompt = m3_prompt(rows as usize);
    let item = m3_image(bytes, rows, LayoutHint::NONE);
    let local = ingest_m3(&prompt, std::slice::from_ref(&item)).unwrap();
    let tokens = crate::test_models::MINIMAX_M3_MULTIMODAL_TOKENS;
    let pulled_rows: Arc<[u8]> = Arc::from(vec![2u8; 6]);
    let pulled = prepare_request_media_with_external(
        &prompt,
        std::slice::from_ref(&item),
        &NoImageDecode,
        VideoPipeline::None,
        &tokens,
        m3_profile(),
        None,
        &[Some(ExternalEmbedding {
            rows,
            bytes: Arc::clone(&pulled_rows),
            device: None,
        })],
    )
    .unwrap();
    assert_eq!(
        pulled.images[0].source,
        EmbeddingSource::HostBytes(pulled_rows)
    );
    assert_eq!(pulled.images[0].grid, local.images[0].grid);
    assert_eq!(
        pulled.images[0].image_token_indices,
        local.images[0].image_token_indices
    );
}

struct NoImageDecode;

impl ImageItemPreprocessor for NoImageDecode {
    fn prepare_image(&self, _: &[u8], _: LayoutHint) -> Result<PreparedImageItem, PreprocessError> {
        panic!("cached image must not decode or preprocess pixels")
    }
}

#[test]
fn m3_cached_image_skips_preprocessing_and_survives_eviction() {
    let item = m3_image(png_bytes(140, 140), 25, LayoutHint::NONE);
    let prompt = m3_prompt(25);
    let bytes: Arc<[u8]> = Arc::from(vec![7u8; 50]);
    let cache = Mutex::new(VisionEmbeddingCache::new(50));
    cache
        .lock()
        .unwrap()
        .insert(item.content_key, bytes.clone(), 25);
    let prepared =
        ingest_m3_cached(&prompt, std::slice::from_ref(&item), &cache, &NoImageDecode).unwrap();
    assert_eq!(prepared.images[0].grid, MediaGrid::Image { h: 5, w: 5 });
    assert_eq!(cache.lock().unwrap().ref_count(item.content_key), Some(0));
    cache.lock().unwrap().insert(
        item.content_key.wrapping_add(1),
        Arc::from(vec![0u8; 50]),
        25,
    );
    assert!(cache.lock().unwrap().lookup(item.content_key).is_none());
    let EmbeddingSource::HostBytes(retained) = &prepared.images[0].source else {
        panic!("expected cached bytes");
    };
    assert!(Arc::ptr_eq(retained, &bytes));

    let mut wrong = item.clone();
    wrong.declared_token_count = 3;
    cache.lock().unwrap().insert(item.content_key, bytes, 25);
    assert!(matches!(
        ingest_m3_cached(&prompt, &[wrong], &cache, &NoImageDecode),
        Err(MediaIngestError::TokenCountMismatch { .. })
    ));
    let mut forged = item;
    forged.content_key ^= 1;
    assert!(matches!(
        ingest_m3_cached(&prompt, &[forged], &cache, &NoImageDecode),
        Err(MediaIngestError::ContentKeyMismatch { .. })
    ));
}

#[test]
fn m3_cache_miss_and_mismatched_rows_keep_pixel_preprocessing() {
    let item = m3_image(png_bytes(140, 140), 25, LayoutHint::NONE);
    let prompt = m3_prompt(25);
    let preproc = MiniMaxM3Preprocessor::new(m3_profile()).unwrap();
    for (budget, rows) in [(0, None), (64, None), (64, Some(3))] {
        let cache = Mutex::new(VisionEmbeddingCache::new(budget));
        if let Some(rows) = rows {
            cache
                .lock()
                .unwrap()
                .insert(item.content_key, Arc::from(vec![0u8; 6]), rows);
        }
        let prepared =
            ingest_m3_cached(&prompt, std::slice::from_ref(&item), &cache, &preproc).unwrap();
        assert_eq!(prepared.images[0].num_tokens, 25);
        assert!(matches!(
            prepared.images[0].source,
            EmbeddingSource::MiniMaxPatches(_)
        ));
    }
}

#[test]
fn m3_fully_cached_clip_never_decodes_frames() {
    let mut bytes = M3_CLIP.to_vec();
    let mdat = bytes.windows(4).position(|w| w == b"mdat").unwrap();
    let size = u32::from_be_bytes(bytes[mdat - 4..mdat].try_into().unwrap()) as usize;
    bytes[mdat + 4..mdat - 4 + size].fill(0);
    let item = m3_clip(&bytes, M3_CLIP_HINT, M3_CLIP_RUNS, M3_CLIP_TOKENS);
    let mut prompt = vec![1];
    push_m3_clip(&mut prompt, M3_CLIP_RUNS, M3_CLIP_TOKENS);
    let cache = Mutex::new(VisionEmbeddingCache::new(1024));
    // The container still sizes, but its bitstream cannot decode.
    assert!(
        ingest_m3_cached(&prompt, std::slice::from_ref(&item), &cache, &NoImageDecode).is_err()
    );
    for (i, rows) in [64, 64, 16].into_iter().enumerate() {
        cache.lock().unwrap().insert(
            multimodal::frame_content_key(item.content_key, i as u32),
            Arc::from(vec![0u8; rows as usize * 2]),
            rows,
        );
        if i < 2 {
            assert!(
                ingest_m3_cached(&prompt, std::slice::from_ref(&item), &cache, &NoImageDecode)
                    .is_err()
            );
        }
    }
    let prepared = ingest_m3_cached(&prompt, &[item], &cache, &NoImageDecode).unwrap();
    assert_eq!(
        prepared
            .images
            .iter()
            .map(|img| img.num_tokens)
            .collect::<Vec<_>>(),
        [64, 64, 16]
    );
    assert!(
        prepared
            .images
            .iter()
            .all(|img| matches!(img.source, EmbeddingSource::HostBytes(_)))
    );
}

fn m3_patches(image: &RequestImage) -> &vision_preprocess::M3VisionInputs {
    match &image.source {
        EmbeddingSource::MiniMaxPatches(inputs) => inputs,
        other => panic!("expected MiniMaxPatches, got {other:?}"),
    }
}

/// An M3 image becomes one item of encoder rows at the hint's layout,
/// with its merged grid for the scheduler.
#[test]
fn m3_ingest_builds_minimax_patches_at_the_hinted_layout() {
    let bytes = png_bytes(1344, 672);
    for (hint, tokens, grid) in [
        (LayoutHint::NONE, M3_DEFAULT_TOKENS, [1, 48, 96]),
        (long_side(672), M3_LOW_TIER_TOKENS, [1, 24, 48]),
    ] {
        let prepared = ingest_m3(
            &m3_prompt(tokens),
            &[m3_image(Arc::clone(&bytes), tokens as u32, hint)],
        )
        .unwrap();
        let image = &prepared.images[0];
        let inputs = m3_patches(image);
        assert_eq!(inputs.grid_thw, grid);
        assert_eq!(inputs.num_soft_tokens, tokens);
        assert_eq!(image.num_tokens as usize, tokens);
        assert_eq!(
            image.grid,
            MediaGrid::Image {
                h: grid[1] / 2,
                w: grid[2] / 2
            }
        );
        assert_eq!(image.image_token_indices.len(), tokens);
        assert_eq!(image.image_token_indices[0], 3, "after the begin marker");
    }
}

/// Several images claim their runs in prompt order, each run framed by
/// its own markers so adjacent images stay separate runs.
#[test]
fn m3_images_map_to_their_runs_in_prompt_order() {
    let (wide, tall) = (png_bytes(224, 112), png_bytes(112, 168));
    let t = M3_TOKENS.image;
    let mut prompt = vec![1, t.begin_token_id.unwrap()];
    prompt.extend(std::iter::repeat_n(t.soft_token_id, 32));
    prompt.extend([t.end_token_id.unwrap(), t.begin_token_id.unwrap()]);
    prompt.extend(std::iter::repeat_n(t.soft_token_id, 24));
    prompt.extend([t.end_token_id.unwrap(), 2]);
    let prepared = ingest_m3(
        &prompt,
        &[
            m3_image(Arc::clone(&wide), 32, LayoutHint::NONE),
            m3_image(Arc::clone(&tall), 24, LayoutHint::NONE),
        ],
    )
    .unwrap();
    assert_eq!(prepared.images.len(), 2);
    assert_eq!(m3_patches(&prepared.images[0]).grid_thw, [1, 8, 16]);
    assert_eq!(m3_patches(&prepared.images[1]).grid_thw, [1, 12, 8]);
    assert_eq!(prepared.images[0].image_token_indices[0], 2);
    assert_eq!(prepared.images[1].image_token_indices[0], 2 + 32 + 2);
    assert_eq!(
        prepared.content_keys.as_slice(),
        &[wire_key(&wide), wire_key(&tall)]
    );

    // Swapped payloads disagree with the runs they would claim.
    let err = ingest_m3(
        &prompt,
        &[
            m3_image(Arc::clone(&tall), 24, LayoutHint::NONE),
            m3_image(wide, 32, LayoutHint::NONE),
        ],
    )
    .unwrap_err();
    assert!(
        matches!(
            err,
            MediaIngestError::RunLengthMismatch {
                index: 0,
                run_len: 32,
                computed: 24
            }
        ),
        "{err:?}"
    );
}

/// 32 frames of 64x64 at 8 fps, B-frame free. At the 5 fps hint it
/// samples 17 frames: nine groups of 16 tokens (the 112 floor gives an
/// 8x8 patch grid), so segments of 4, 4 and 1 groups.
const M3_CLIP: &[u8] =
    include_bytes!("../../vision-preprocess/testdata/tiny_32f_g4_8fps_64x64_nobframes.mp4");
const M3_CLIP_RUNS: usize = 9;
const M3_CLIP_TOKENS: usize = 16;
const M3_CLIP_HINT: LayoutHint = LayoutHint {
    max_long_side: None,
    fps: Some(5.0),
};

/// `runs` placeholder runs as MAX's tokenizer lays a clip out: a label in
/// plain text, then the markers around the run.
fn push_m3_clip(prompt: &mut Vec<i64>, runs: usize, run_len: usize) {
    let v = crate::test_models::MINIMAX_M3_MULTIMODAL_TOKENS
        .video
        .unwrap();
    for _ in 0..runs {
        prompt.extend([60, 61, 62]);
        prompt.push(v.begin_token_id.unwrap());
        prompt.extend(std::iter::repeat_n(v.soft_token_id, run_len));
        prompt.push(v.end_token_id.unwrap());
    }
}

/// An M3 clip as a well-behaved router sends it: `frame_count` runs of
/// `token_count`, keyed at the hint's tier.
fn m3_clip(bytes: &[u8], hint: LayoutHint, runs: usize, run_len: usize) -> MediaInput {
    MediaInput {
        encoder_parts: Vec::new(),
        modality: MediaModality::Video,
        content_key: multimodal::content_key(bytes, hint.content_key_tier(MediaKind::Video)),
        bytes: Arc::from(bytes),
        declared_token_count: run_len as u32,
        frame_count: runs as u32,
        layout_hint: hint,
        dimensions: None,
    }
}

/// One clip becomes one item per encoder segment: each claims its
/// groups' placeholders in order, keys on the clip key and its index
/// (the request's content keys too, so cache refs pin segments), and
/// carries its own encoder rows with `t` from 0.
#[test]
fn an_m3_clip_becomes_one_item_per_segment() {
    let mut prompt = vec![1, 2];
    push_m3_clip(&mut prompt, M3_CLIP_RUNS, M3_CLIP_TOKENS);
    prompt.push(3);
    let item = m3_clip(M3_CLIP, M3_CLIP_HINT, M3_CLIP_RUNS, M3_CLIP_TOKENS);
    let clip_key = item.content_key;
    assert_ne!(clip_key, wire_key(M3_CLIP), "the fps hint sets the tier");
    let prepared = ingest_m3(&prompt, &[item]).unwrap();

    let runs: Vec<_> = scan_media_runs(&prompt, &ingest_tokens())
        .into_iter()
        .map(|run| run.indices)
        .collect();
    assert_eq!(runs.len(), M3_CLIP_RUNS);
    assert_eq!(prepared.images.len(), 3);
    let keys: Vec<i64> = (0..3)
        .map(|i| multimodal::frame_content_key(clip_key, i))
        .collect();
    assert_eq!(prepared.content_keys.as_slice(), keys.as_slice());
    for (i, (image, groups)) in prepared.images.iter().zip([4u32, 4, 1]).enumerate() {
        let first = 4 * i;
        let want: Vec<i32> = runs[first..first + groups as usize]
            .iter()
            .flatten()
            .copied()
            .collect();
        assert_eq!(image.content_key, keys[i]);
        assert_eq!(image.image_token_indices.as_slice(), want.as_slice());
        assert_eq!(image.num_tokens as usize, groups as usize * M3_CLIP_TOKENS);
        assert_eq!(
            image.grid,
            MediaGrid::VideoClip {
                t: groups,
                h: 4,
                w: 4
            }
        );
        let inputs = m3_patches(image);
        assert_eq!(inputs.grid_thw, [groups, 8, 8]);
        assert_eq!(inputs.num_soft_tokens, image.num_tokens as usize);
        assert_eq!(inputs.segment_patches, [groups * 64]);
        assert_eq!(inputs.pos_ids[0], 0, "t restarts in every segment");
    }
}

fn ingest_tokens() -> MultimodalTokens {
    crate::test_models::MINIMAX_M3_MULTIMODAL_TOKENS
}

/// Images and a clip in one request claim their runs in prompt order;
/// the clip's segments sit between the two images.
#[test]
fn m3_images_and_a_clip_mix_in_prompt_order() {
    let t = ingest_tokens().image;
    let image = png_bytes(224, 112);
    let mut prompt = vec![1, t.begin_token_id.unwrap()];
    prompt.extend(std::iter::repeat_n(t.soft_token_id, 32));
    prompt.push(t.end_token_id.unwrap());
    push_m3_clip(&mut prompt, 3, M3_CLIP_TOKENS);
    prompt.push(t.begin_token_id.unwrap());
    prompt.extend(std::iter::repeat_n(t.soft_token_id, 32));
    prompt.extend([t.end_token_id.unwrap(), 2]);
    let prepared = ingest_m3(
        &prompt,
        &[
            m3_image(Arc::clone(&image), 32, LayoutHint::NONE),
            m3_clip(M3_CLIP, LayoutHint::NONE, 3, M3_CLIP_TOKENS),
            m3_image(image, 32, LayoutHint::NONE),
        ],
    )
    .unwrap();
    let grids: Vec<MediaGrid> = prepared.images.iter().map(|i| i.grid).collect();
    assert_eq!(
        grids,
        [
            MediaGrid::Image { h: 4, w: 8 },
            MediaGrid::VideoClip { t: 3, h: 4, w: 4 },
            MediaGrid::Image { h: 4, w: 8 },
        ]
    );
    let starts: Vec<i32> = prepared
        .images
        .iter()
        .map(|i| i.image_token_indices[0])
        .collect();
    // Each clip run is a 3-token label, a marker, 16 placeholders and a
    // marker.
    assert_eq!(starts, [2, 2 + 32 + 1 + 3 + 1, 2 + 32 + 1 + 3 * 21 + 1]);
    assert_eq!(
        prepared.content_keys[1],
        multimodal::frame_content_key(wire_key(M3_CLIP), 0)
    );
}

/// The router's wire layout is checked against the engine's own, from
/// the header, before any decode: run count, then per-run tokens, then
/// each run's length.
#[test]
fn an_m3_clip_disagreeing_with_the_router_is_refused() {
    let item = |runs, run_len| m3_clip(M3_CLIP, M3_CLIP_HINT, runs, run_len);
    let prompt = |runs, run_len| {
        let mut p = vec![1];
        push_m3_clip(&mut p, runs, run_len);
        p
    };
    let err = ingest_m3(&prompt(8, 16), &[item(8, 16)]).unwrap_err();
    assert!(
        matches!(
            err,
            MediaIngestError::FrameCountMismatch {
                index: 0,
                runs: 8,
                produced: M3_CLIP_RUNS
            }
        ),
        "{err:?}"
    );
    let err = ingest_m3(&prompt(9, 15), &[item(9, 15)]).unwrap_err();
    assert!(
        matches!(
            err,
            MediaIngestError::TokenCountMismatch {
                index: 0,
                declared: 15,
                computed: M3_CLIP_TOKENS
            }
        ),
        "{err:?}"
    );
    let err = ingest_m3(&prompt(9, 15), &[item(9, 16)]).unwrap_err();
    assert!(
        matches!(
            err,
            MediaIngestError::RunLengthMismatch {
                index: 0,
                run_len: 15,
                computed: M3_CLIP_TOKENS
            }
        ),
        "{err:?}"
    );
    // Keyed without the hint's tier.
    let untiered = MediaInput {
        content_key: wire_key(M3_CLIP),
        ..item(9, 16)
    };
    assert!(matches!(
        ingest_m3(&prompt(9, 16), &[untiered]),
        Err(MediaIngestError::ContentKeyMismatch { index: 0, .. })
    ));
}

/// Overwrites the big-endian `u32` `offset` bytes past the first `fourcc`.
fn patch_u32(bytes: &mut [u8], fourcc: [u8; 4], offset: usize, value: u32) {
    let at = bytes.windows(4).position(|w| w == fourcc).unwrap() + offset;
    bytes[at..at + 4].copy_from_slice(&value.to_be_bytes());
}

/// The clip with its sample entry declaring `width` x `height` frames
/// and, at `native_fps` 2, a 16 s duration (the media timescale and the
/// edit rescaled to match).
fn m3_clip_variant(width: u16, height: u16, native_fps_2: bool) -> Vec<u8> {
    let mut bytes = M3_CLIP.to_vec();
    let avc1 = bytes.windows(4).rposition(|w| w == b"avc1").unwrap();
    bytes[avc1 + 28..avc1 + 30].copy_from_slice(&width.to_be_bytes());
    bytes[avc1 + 30..avc1 + 32].copy_from_slice(&height.to_be_bytes());
    if native_fps_2 {
        patch_u32(&mut bytes, *b"mdhd", 16, 4096);
        patch_u32(&mut bytes, *b"elst", 12, 16_000);
    }
    bytes
}

/// Every refusal the layout makes from the header, typed and indexed,
/// before any decode (the variants' samples are never decoded).
#[test]
fn m3_clip_refusals_are_typed_and_indexed() {
    let refusal = |bytes: &[u8], hint: LayoutHint| {
        let item = m3_clip(bytes, hint, 1, 1);
        let mut prompt = vec![1];
        push_m3_clip(&mut prompt, 1, 1);
        match ingest_m3(&prompt, &[item]).unwrap_err() {
            MediaIngestError::Preprocess {
                index: 0,
                source: PreprocessError::Clip(clip),
            } => clip,
            other => panic!("{other:?}"),
        }
    };
    let fps = |fps| LayoutHint {
        max_long_side: None,
        fps: Some(fps),
    };

    // An edit starting past the first frame: index selection would not
    // pick MAX's frames.
    let mut shifted = M3_CLIP.to_vec();
    patch_u32(&mut shifted, *b"elst", 16, 512);
    assert!(matches!(
        refusal(&shifted, LayoutHint::NONE),
        ClipError::IrregularTiming(_)
    ));
    // 2 fps of source cannot be sampled at 5.
    let slow = m3_clip_variant(64, 64, true);
    assert!(matches!(
        refusal(&slow, fps(5.0)),
        ClipError::FpsExceedsNative { .. }
    ));
    // 32 frames of 3584 px squares at the high long side pass the
    // 301,056,000-pixel cap.
    let huge = m3_clip_variant(3584, 3584, true);
    let high = LayoutHint {
        max_long_side: Some(3584),
        fps: Some(2.0),
    };
    assert!(matches!(
        refusal(&huge, high),
        ClipError::TooManyPixels { .. }
    ));
    // Four 2016 px groups make a 20,736-row segment.
    let large = m3_clip_variant(2016, 2016, false);
    let at_2016 = LayoutHint {
        max_long_side: Some(2016),
        fps: Some(5.0),
    };
    assert!(matches!(
        refusal(&large, at_2016),
        ClipError::SegmentTooLarge {
            rows: 20_736,
            bound: 16_384
        }
    ));
    assert!(matches!(
        refusal(b"not an mp4", LayoutHint::NONE),
        ClipError::Container(_)
    ));
    for clip in [
        ClipError::IrregularTiming(multimodal::mp4_timing::IrregularTiming::NoTimeToSample),
        ClipError::FpsExceedsNative {
            fps: 1.0,
            native_fps: 0.5,
        },
        ClipError::SegmentTooLarge { rows: 1, bound: 0 },
    ] {
        let err = MediaIngestError::Preprocess {
            index: 3,
            source: PreprocessError::Clip(clip),
        };
        assert!(
            err.to_string()
                .starts_with("media item 3: video layout error: ")
        );
        assert!(err.metric_reason().is_some());
    }
}

/// A clip whose data ends before its sample table does lays out but is
/// refused at decode rather than filled.
#[test]
fn a_truncated_m3_clip_is_refused() {
    // Moov-first, its chunk offsets moved past the relocated moov, then
    // the mdat cut to 60%.
    let size = |b: &[u8], at: usize| u32::from_be_bytes(b[at..at + 4].try_into().unwrap()) as usize;
    let mut at = 0;
    let mut boxes = Vec::new();
    while at < M3_CLIP.len() {
        boxes.push(&M3_CLIP[at..at + size(M3_CLIP, at)]);
        at += size(M3_CLIP, at);
    }
    let find = |kind: &[u8]| *boxes.iter().find(|b| &b[4..8] == kind).unwrap();
    let (ftyp, mdat) = (find(b"ftyp"), find(b"mdat"));
    let mut moov = find(b"moov").to_vec();
    let old_mdat = M3_CLIP.windows(4).position(|w| w == b"mdat").unwrap() - 4;
    let new_mdat = ftyp.len() + moov.len();
    let stco = moov.windows(4).position(|w| w == b"stco").unwrap();
    for i in 0..size(&moov, stco + 8) {
        let at = stco + 12 + 4 * i;
        let moved = size(&moov, at) - old_mdat + new_mdat;
        moov[at..at + 4].copy_from_slice(&u32::try_from(moved).unwrap().to_be_bytes());
    }
    let truncated = [ftyp, &moov, &mdat[..mdat.len() * 3 / 5]].concat();
    let mut prompt = vec![1];
    push_m3_clip(&mut prompt, 3, M3_CLIP_TOKENS);
    let err = ingest_m3(
        &prompt,
        &[m3_clip(&truncated, LayoutHint::NONE, 3, M3_CLIP_TOKENS)],
    )
    .unwrap_err();
    assert!(
        matches!(
            err,
            MediaIngestError::Preprocess {
                index: 0,
                source: PreprocessError::Decode(_)
            }
        ),
        "{err:?}"
    );
}

/// The real pipeline's count is what the router's declaration is
/// checked against.
#[test]
fn an_m3_declared_count_disagreeing_with_the_pixels_is_refused() {
    let bytes = png_bytes(1344, 672);
    let err = ingest_m3(
        &m3_prompt(M3_DEFAULT_TOKENS),
        &[m3_image(bytes, M3_LOW_TIER_TOKENS as u32, LayoutHint::NONE)],
    )
    .unwrap_err();
    assert!(
        matches!(
            err,
            MediaIngestError::TokenCountMismatch {
                index: 0,
                computed: M3_DEFAULT_TOKENS,
                ..
            }
        ),
        "{err:?}"
    );
}

/// gemma4 and `qwen3_5` have one layout per item, so any set hint field is
/// refused, even one naming M3's default, and before any decode: the
/// bytes here do not decode at all.
#[test]
fn a_hint_is_refused_for_a_profile_that_takes_none() {
    let garbage: Arc<[u8]> = Arc::from(&b"not an image"[..]);
    let fps_only = LayoutHint {
        max_long_side: None,
        fps: Some(2.0),
    };
    for hint in [long_side(672), long_side(2016), fps_only] {
        let media = [
            image_input(png_bytes(64, 64), SQUARE_SOFT_TOKENS as u32),
            MediaInput {
                layout_hint: hint,
                ..video_input(Arc::clone(&garbage), 70, 1)
            },
        ];
        let mut prompt = prompt_with_runs(&[SQUARE_SOFT_TOKENS]);
        prompt.extend(prompt_with_video_frames(1, 70));
        let err = gemma4_ingest(&prompt, &media).unwrap_err();
        assert!(
            matches!(err, MediaIngestError::LayoutHintNotServed { index: 1 }),
            "{hint:?}: {err:?}"
        );
    }

    let media = [MediaInput {
        layout_hint: long_side(672),
        ..image_input(garbage, 64)
    }];
    let err = prepare_request_media(
        &[1, 2, 3],
        &media,
        &qwen_image_preprocessor(),
        VideoPipeline::None,
        &QWEN_TOKENS,
        qwen_profile(),
    )
    .unwrap_err();
    assert!(
        matches!(err, MediaIngestError::LayoutHintNotServed { index: 0 }),
        "{err:?}"
    );
}

/// The engine re-validates what the router resolved, before any decode
/// and before the prompt is consulted, so the refusal names the hint
/// rather than a downstream symptom.
#[test]
fn an_out_of_range_hint_or_an_image_fps_is_refused() {
    let image = |hint| MediaInput {
        layout_hint: hint,
        ..image_input(Arc::from(&b"not an image"[..]), 1)
    };
    let video = |hint| MediaInput {
        layout_hint: hint,
        ..video_input(Arc::from(&b"not a clip"[..]), 1, 1)
    };
    let cases = [
        (image(long_side(151)), HintError::LongSideOutOfRange(151)),
        (image(long_side(3612)), HintError::LongSideOutOfRange(3612)),
        (
            image(LayoutHint {
                max_long_side: None,
                fps: Some(1.0),
            }),
            HintError::FpsOnImage,
        ),
        (
            video(LayoutHint {
                max_long_side: None,
                fps: Some(9.0),
            }),
            HintError::FpsOutOfRange(9.0),
        ),
        (video(long_side(1000)), HintError::LongSideOutOfRange(1000)),
    ];
    for (item, want) in cases {
        let err = prepare_m3(&[1, 2, 3], &[item]).unwrap_err();
        assert!(
            matches!(
                &err,
                MediaIngestError::InvalidLayoutHint { index: 0, source } if *source == want
            ),
            "{want:?}: {err:?}"
        );
    }

    // A valid video hint passes the hint check and reaches the next
    // refusal: these ids declare no video.
    let err = prepare_m3(
        &m3_prompt(4),
        &[video(LayoutHint {
            max_long_side: Some(1288),
            fps: Some(2.0),
        })],
    )
    .unwrap_err();
    assert!(
        matches!(err, MediaIngestError::VideoNotServed { index: 0 }),
        "{err:?}"
    );
}

#[test]
fn errors_render_actionable_messages() {
    let cases: Vec<(MediaIngestError, &str)> = vec![
        (
            MediaIngestError::RunCountMismatch {
                runs: 0,
                claimed: 1,
            },
            "0 media placeholder run(s)",
        ),
        (
            MediaIngestError::VideoUnsupported { index: 2 },
            "media item 2: this model serves no video",
        ),
        (
            MediaIngestError::TokenCountMismatch {
                index: 0,
                declared: 9,
                computed: 256,
            },
            "declared token_count 9",
        ),
        (
            MediaIngestError::RunLengthMismatch {
                index: 1,
                run_len: 3,
                computed: 256,
            },
            "placeholder run has 3",
        ),
        (
            MediaIngestError::ContentKeyMismatch {
                index: 0,
                declared: 7,
                computed: 8,
            },
            "declared content_key 7",
        ),
        (
            MediaIngestError::LayoutHintNotServed { index: 1 },
            "media item 1: this model takes no layout_hint",
        ),
        (
            MediaIngestError::InvalidLayoutHint {
                index: 0,
                source: HintError::LongSideOutOfRange(151),
            },
            "invalid layout_hint: max_long_side_pixel must be a multiple of 28",
        ),
    ];
    for (err, needle) in cases {
        let msg = err.to_string();
        assert!(msg.contains(needle), "{msg:?} missing {needle:?}");
    }
}

/// GLM-5.3-Flash's multimodal ids (`config.json` and the chat template): a
/// video frame run is the image soft-token id inside a
/// `<|begin_of_video|>` span.
const GLM_TOKENS: MultimodalTokens = MultimodalTokens {
    image: crate::ModalityTokens {
        soft_token_id: 154_854,
        begin_token_id: Some(154_830),
        end_token_id: Some(154_831),
    },
    video: Some(crate::ModalityTokens {
        soft_token_id: 154_854,
        begin_token_id: Some(154_830),
        end_token_id: Some(154_831),
    }),
    video_span: Some(ClipSpanTokens {
        begin_token_id: 154_832,
        end_token_id: 154_833,
    }),
};

const GLM_IMAGE: i64 = 154_854;
const GLM_BOI: i64 = 154_830;
const GLM_EOI: i64 = 154_831;
const GLM_BOV: i64 = 154_832;
const GLM_EOV: i64 = 154_833;

/// `<|begin_of_image|> <|image|>*n <|end_of_image|>`.
fn glm_image_run(n: usize) -> Vec<i64> {
    let mut run = vec![GLM_BOI];
    run.extend(std::iter::repeat_n(GLM_IMAGE, n));
    run.push(GLM_EOI);
    run
}

/// `<|begin_of_video|>`, a frame run and its label tokens per temporal
/// patch, `<|end_of_video|>`: what the router splices for a clip.
fn glm_video_span(runs: usize, per_run: usize) -> Vec<i64> {
    let mut span = vec![GLM_BOV];
    for _ in 0..runs {
        span.extend(glm_image_run(per_run));
        span.extend([7, 8, 9]);
    }
    span.push(GLM_EOV);
    span
}

#[test]
fn glm_scan_tells_a_video_frame_from_an_image_by_its_span() {
    let mut prompt = vec![2, 42];
    prompt.extend(glm_image_run(4));
    prompt.push(5);
    prompt.extend(glm_video_span(2, 3));
    prompt.extend(glm_image_run(2));
    assert!(GLM_TOKENS.video_runs_share_image_token());
    assert!(GLM_TOKENS.video_scan_span().is_some());
    let runs = scan_media_runs(&prompt, &GLM_TOKENS);
    let kinds: Vec<RunKind> = runs.iter().map(|r| r.kind).collect();
    assert_eq!(
        kinds,
        [
            RunKind::Image,
            RunKind::Video,
            RunKind::Video,
            RunKind::Image
        ]
    );
    let lens: Vec<usize> = runs.iter().map(|r| r.indices.len()).collect();
    assert_eq!(lens, [4, 3, 3, 2]);
    for run in &runs {
        assert!(
            run.indices
                .iter()
                .all(|&i| prompt[usize::try_from(i).unwrap()] == GLM_IMAGE)
        );
    }
}

/// A span left open absorbs every later run, and a stray end marker closes
/// nothing: neither can turn a frame into an image silently.
#[test]
fn glm_scan_handles_unbalanced_video_spans() {
    let mut open = vec![GLM_BOV];
    open.extend(glm_image_run(2));
    open.extend(glm_image_run(2));
    let kinds: Vec<RunKind> = scan_media_runs(&open, &GLM_TOKENS)
        .iter()
        .map(|r| r.kind)
        .collect();
    assert_eq!(kinds, [RunKind::Video, RunKind::Video]);

    let mut stray = vec![GLM_EOV];
    stray.extend(glm_image_run(2));
    let kinds: Vec<RunKind> = scan_media_runs(&stray, &GLM_TOKENS)
        .iter()
        .map(|r| r.kind)
        .collect();
    assert_eq!(kinds, [RunKind::Image]);

    let mut closed = glm_video_span(1, 2);
    closed.extend(glm_image_run(2));
    let kinds: Vec<RunKind> = scan_media_runs(&closed, &GLM_TOKENS)
        .iter()
        .map(|r| r.kind)
        .collect();
    assert_eq!(kinds, [RunKind::Video, RunKind::Image]);
}

/// The span-aware scan is opt-in: a family with a video soft-token id of
/// its own never takes it, so a begin marker it shares with images cannot
/// change how its runs are read.
#[test]
fn the_span_scan_is_off_for_families_with_distinct_video_ids() {
    for tokens in [TOKENS, QWEN_TOKENS, IMAGE_ONLY_TOKENS, M3_TOKENS] {
        assert!(!tokens.video_runs_share_image_token());
    }
    // Gemma4 shares its begin/end markers between modalities; a video
    // span marker around image-id tokens must not reclassify them.
    let s = TOKENS.image.soft_token_id;
    let prompt = [TOKENS.video.unwrap().begin_token_id.unwrap(), s, s];
    let runs = scan_media_runs(&prompt, &TOKENS);
    assert_eq!(runs.len(), 1);
    assert_eq!(runs[0].kind, RunKind::Image);
}

/// DeepSeek-V4.1's image tokens: one id at every span position and no
/// marker.
const DSV41_TOKENS: MultimodalTokens = MultimodalTokens {
    image: crate::ModalityTokens {
        soft_token_id: 129_264,
        begin_token_id: None,
        end_token_id: None,
    },
    video: None,
    video_span: None,
};

/// Lays a DeepSeek-V4.1 image out as its flat span, the way the artifact's
/// preprocessing graph does, and stands in rows for the encoder payload.
struct FlatSpan;

impl ImageItemPreprocessor for FlatSpan {
    fn prepare_image(
        &self,
        bytes: &[u8],
        _hint: LayoutHint,
    ) -> Result<PreparedImageItem, PreprocessError> {
        let (width, height) = multimodal::image_dimensions(bytes).unwrap();
        let layout = (multimodal::profile("deepseek-v41").unwrap().vision())
            .layout(width, height, None)
            .unwrap();
        Ok(PreparedImageItem {
            num_soft_tokens: layout.token_count as usize,
            merged_grid: (1, layout.token_count),
            positions: None,
            decode_time: Duration::ZERO,
            source: EmbeddingSource::HostBytes(Arc::from(vec![0u8; 8])),
        })
    }
}

fn dsv41_preprocessor() -> FlatSpan {
    FlatSpan
}

/// One DeepSeek-V4.1 image: its run is its whole span, delimiters
/// included, and the merged grid is the flat span.
#[test]
fn deepseek_v41_image_takes_its_whole_span() {
    // 640x420 lays out as a 32x48 grid, a 189-position span.
    let mut prompt = vec![0, 5, 6];
    prompt.extend(std::iter::repeat_n(DSV41_TOKENS.image.soft_token_id, 189));
    prompt.push(7);
    let prepared = prepare_request_media(
        &prompt,
        &[image_input(png_bytes(640, 420), 189)],
        &dsv41_preprocessor(),
        VideoPipeline::None,
        &DSV41_TOKENS,
        multimodal::profile("deepseek-v41").unwrap(),
    )
    .unwrap();
    let [image] = prepared.images.as_slice() else {
        panic!("one image");
    };
    assert_eq!(image.image_token_indices.first(), Some(&3));
    assert_eq!(image.num_tokens, 189);
    assert_eq!(image.grid, MediaGrid::Image { h: 1, w: 189 });
}

/// Externally supplied rows for a DeepSeek-V4.1 image are used in place
/// of a local encode, with the flat span local preprocessing gives it.
/// `engine-encoder` resolves only registry models, so no disaggregated
/// encoder serves this model today; the test pins the span rule. The
/// 640x420 grid, 32x48, does not divide by the merge.
#[test]
fn external_rows_get_the_deepseek_v41_span_local_preprocessing_would() {
    let bytes = png_bytes(640, 420);
    let mut prompt = vec![0, 5, 6];
    prompt.extend(std::iter::repeat_n(DSV41_TOKENS.image.soft_token_id, 189));
    prompt.push(7);
    let item = image_input(Arc::clone(&bytes), 189);
    let ingest = |preproc: &dyn ImageItemPreprocessor, external: &[Option<ExternalEmbedding>]| {
        prepare_request_media_with_external(
            &prompt,
            std::slice::from_ref(&item),
            preproc,
            VideoPipeline::None,
            &DSV41_TOKENS,
            multimodal::profile("deepseek-v41").unwrap(),
            None,
            external,
        )
        .unwrap()
    };
    let local = ingest(&dsv41_preprocessor(), &[]);
    let rows: Arc<[u8]> = Arc::from(vec![1u8; 8]);
    let external = [Some(ExternalEmbedding {
        rows: 189,
        bytes: Arc::clone(&rows),
        device: None,
    })];
    let pulled = ingest(&NoImageDecode, &external);
    let [image] = pulled.images.as_slice() else {
        panic!("one image");
    };
    assert_eq!(image.grid, local.images[0].grid);
    assert_eq!(image.num_tokens, 189);
    assert_eq!(image.source, EmbeddingSource::HostBytes(rows));
}

/// `text`, then each span of `spans` at once with no token between
/// them, then text.
fn dsv41_prompt(spans: &[usize]) -> Vec<i64> {
    let mut prompt = vec![0, 5, 6];
    for &n in spans {
        prompt.extend(std::iter::repeat_n(DSV41_TOKENS.image.soft_token_id, n));
    }
    prompt.push(7);
    prompt
}

/// Two images whose spans abut form one run of the image id; each image
/// takes its declared count from the run, so both land where the router
/// placed them, and the span is the item's whole embedding run.
#[test]
fn deepseek_v41_adjacent_spans_split_by_declared_count() {
    // 640x420 lays out as a 32x48 grid, a 189-position span; 588x588 as
    // 42x42, a 212-position span.
    let (a, b) = (png_bytes(640, 420), png_bytes(588, 588));
    let prompt = dsv41_prompt(&[189, 212]);
    assert_eq!(scan_media_runs(&prompt, &DSV41_TOKENS).len(), 1);
    let prepared = prepare_request_media(
        &prompt,
        &[image_input(a, 189), image_input(b, 212)],
        &dsv41_preprocessor(),
        VideoPipeline::None,
        &DSV41_TOKENS,
        multimodal::profile("deepseek-v41").unwrap(),
    )
    .unwrap();
    let [first, second] = prepared.images.as_slice() else {
        panic!("two images");
    };
    assert_eq!(first.image_token_indices.first(), Some(&3));
    assert_eq!(first.image_token_indices.len(), 189);
    assert_eq!(second.image_token_indices.first(), Some(&(3 + 189)));
    assert_eq!(second.num_tokens, 212);
    assert_eq!(second.grid, MediaGrid::Image { h: 1, w: 212 });
}

/// A run the declared counts do not fill exactly is refused: a leftover
/// is a run no item claims.
#[test]
fn deepseek_v41_a_run_longer_than_the_declared_spans_is_refused() {
    let prompt = dsv41_prompt(&[189 + 5]);
    let err = prepare_request_media(
        &prompt,
        &[image_input(png_bytes(640, 420), 189)],
        &dsv41_preprocessor(),
        VideoPipeline::None,
        &DSV41_TOKENS,
        multimodal::profile("deepseek-v41").unwrap(),
    )
    .unwrap_err();
    assert!(
        matches!(
            err,
            MediaIngestError::RunCountMismatch {
                runs: 2,
                claimed: 1
            }
        ),
        "{err:?}"
    );
}

/// Spans with markers are never split: an item whose declared count is
/// short of its run fails on the run length.
#[test]
fn marked_spans_keep_one_run_per_span() {
    let runs = split_adjacent_image_runs(
        scan_media_runs(&prompt_with_runs(&[8]), &TOKENS),
        &[image_input(png_bytes(4, 4), 4)],
        &TOKENS,
    );
    assert_eq!(runs.len(), 1);
    assert_eq!(runs[0].indices.len(), 8);
}

#[test]
fn shared_video_plans_match_local_ingest() {
    let reordered: &[u8] =
        include_bytes!("../../vision-preprocess/testdata/tiny_32f_g4_bf2_8fps_64x64.mp4");
    for bytes in [VIDEO_CLIP, reordered] {
        let key = multimodal::content_key(bytes, 0);
        let pre = gemma4_video_preprocessor();
        let pipeline = VideoPipeline::PerFrame(&pre);
        let plan = video_plan::VideoPlan::new(pipeline, bytes, key, &LayoutHint::NONE).unwrap();
        let sources = plan.prepare(pipeline, bytes).unwrap();
        let prompt = prompt_with_video_frames(plan.labels.len(), plan.tokens as usize);
        let item = video_input(
            bytes.into(),
            plan.tokens,
            u32::try_from(plan.labels.len()).unwrap(),
        );
        let local = prepare_request_media(
            &prompt,
            &[item],
            &gemma4_preprocessor(),
            pipeline,
            &TOKENS,
            gemma4_profile(),
        )
        .unwrap();
        for ((part, source), image) in plan.parts.iter().zip(sources).zip(local.images) {
            assert_eq!(
                (part.key, part.rows, part.grid),
                (image.content_key, image.num_tokens, image.grid)
            );
            assert_eq!(source, image.source);
        }
    }
    for bytes in [M3_CLIP, reordered] {
        let pre = MiniMaxM3Preprocessor::new(m3_profile()).unwrap();
        let hint = M3_CLIP_HINT;
        let key = multimodal::content_key(bytes, hint.content_key_tier(MediaKind::Video));
        let pipeline = VideoPipeline::PerSegmentedClip(&pre);
        let plan = video_plan::VideoPlan::new(pipeline, bytes, key, &hint).unwrap();
        let sources = plan.prepare(pipeline, bytes).unwrap();
        let mut prompt = vec![1];
        push_m3_clip(&mut prompt, plan.labels.len(), plan.tokens as usize);
        let item = m3_clip(bytes, hint, plan.labels.len(), plan.tokens as usize);
        let local = ingest_m3(&prompt, &[item]).unwrap();
        assert_eq!(plan.parts.len(), local.images.len());
        for ((part, source), image) in plan.parts.iter().zip(sources).zip(local.images) {
            assert_eq!(
                (part.key, part.rows, part.grid),
                (image.content_key, image.num_tokens, image.grid)
            );
            assert_eq!(source, image.source);
        }
    }
}

#[test]
fn pulled_video_parts_validate_keys_rows_order_and_grid() {
    for profile in [gemma4_profile(), m3_profile()] {
        let segmented = profile.name() == "minimax-m3";
        let runs = if segmented { 5 } else { 2 };
        let tokens = if segmented { 16 } else { 64 };
        let count = 2;
        let mut item = video_input(Arc::from([]), tokens, runs);
        item.dimensions = Some((64, 64));
        item.encoder_parts = (0..count)
            .map(|part_id| PulledVideoPart {
                part_id,
                content_key: multimodal::frame_content_key(item.content_key, part_id),
                rows: if segmented && part_id == 0 {
                    4 * tokens
                } else {
                    tokens
                },
                handle: Vec::new(),
                embedding: None,
            })
            .collect();
        let parts = video_plan::pulled_parts(&item, profile).unwrap();
        assert_eq!(parts.len(), 2);
        assert_eq!(
            parts[0].grid,
            if segmented {
                MediaGrid::VideoClip { t: 4, h: 4, w: 4 }
            } else {
                MediaGrid::VideoFrame
            }
        );
        for mutation in 0..6 {
            let mut invalid = item.clone();
            match mutation {
                0 => invalid.encoder_parts[0].rows += 1,
                1 => invalid.encoder_parts[0].content_key += 1,
                2 => {
                    invalid.encoder_parts.pop();
                }
                3 => invalid.declared_token_count += 1,
                4 => invalid.encoder_parts[1].part_id = 0,
                _ => invalid.dimensions = Some((0, 64)),
            }
            assert!(video_plan::pulled_parts(&invalid, profile).is_none());
        }
        let prompt = if segmented {
            let mut prompt = vec![1];
            push_m3_clip(&mut prompt, runs as usize, tokens as usize);
            prompt
        } else {
            prompt_with_video_frames(runs as usize, tokens as usize)
        };
        for part in &mut item.encoder_parts {
            part.embedding = Some(ExternalEmbedding {
                rows: part.rows,
                bytes: vec![0; part.rows as usize * 8].into(),
                device: None,
            });
        }
        let result = if segmented {
            ingest_m3(&prompt, &[item.clone()])
        } else {
            prepare_request_media(
                &prompt,
                &[item.clone()],
                &gemma4_preprocessor(),
                VideoPipeline::PerFrame(&gemma4_video_preprocessor()),
                &TOKENS,
                profile,
            )
        }
        .unwrap();
        assert_eq!(result.images.len(), parts.len());
        item.encoder_parts[0].embedding = None;
        let error = if segmented {
            ingest_m3(&prompt, &[item])
        } else {
            prepare_request_media(
                &prompt,
                &[item],
                &gemma4_preprocessor(),
                VideoPipeline::PerFrame(&gemma4_video_preprocessor()),
                &TOKENS,
                profile,
            )
        }
        .unwrap_err();
        assert!(matches!(error, MediaIngestError::RowsUnavailable { .. }));
    }
}
