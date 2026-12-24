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
//! The media a diffusion request is conditioned on, and the keyframe rules a
//! request is admitted by.
//!
//! A condition carries its media encoded, exactly as the client sent it: the
//! executor decodes it. Admission reads only what needs no graph and no full
//! decode (kind, role, frame index, params, media type, the bytes' header and
//! dimensions), then builds the prompt the text encoder reads: one label and
//! image block per keyframe, from the bundle's `image_presentation`, ahead of
//! the client's plain prompt. Every refusal here happens before the request
//! is queued.

use std::{borrow::Cow, collections::BTreeMap, sync::Arc};

use multimodal::{DecodeError, ImageFormat, MAX_IMAGE_PIXELS};

use crate::diffusion::ImagePresentation;

/// The media type a condition carries.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConditionKind {
    Image,
    Video,
    VideoAudio,
    Audio,
}

impl ConditionKind {
    /// Stable lowercase name, for a refusal message.
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::Image => "image",
            Self::Video => "video",
            Self::VideoAudio => "video_audio",
            Self::Audio => "audio",
        }
    }
}

/// What a condition is used for in the output.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConditionRole {
    /// Pins the output frame at `frame_index`.
    Keyframe,
    /// Guides the content without pinning a frame.
    Reference,
}

impl ConditionRole {
    /// Stable lowercase name, for a refusal message.
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::Keyframe => "keyframe",
            Self::Reference => "reference",
        }
    }
}

/// One condition of a request.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DiffusionCondition {
    pub kind: ConditionKind,
    /// The container's MIME type, such as `image/png`.
    pub media_type: String,
    pub role: ConditionRole,
    /// For a keyframe, the output frame it pins: 0 first, -1 last.
    pub frame_index: Option<i32>,
    /// The encoded media bytes.
    pub data: Arc<[u8]>,
    pub params: BTreeMap<String, String>,
}

/// A request as admitted: its keyframes in keyframe order and the token ids
/// the text encoder reads.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AdmittedPrompt<'a> {
    pub conditions: Vec<DiffusionCondition>,
    /// The plain prompt unchanged without keyframes; with them, one image
    /// block per keyframe ahead of it.
    pub tokens: Cow<'a, [i64]>,
}

/// The keyframe positions a request may pin.
pub const FIRST_FRAME: i32 = 0;
pub const LAST_FRAME: i32 = -1;

/// The image MIME types the keyframe decode reads: PNG, JPEG and WebP, the
/// formats `multimodal::image_format` names that the keyframe canvas step
/// decodes.
const KEYFRAME_MEDIA_TYPES: [(&str, ImageFormat); 3] = [
    ("image/jpeg", ImageFormat::Jpeg),
    ("image/png", ImageFormat::Png),
    ("image/webp", ImageFormat::Webp),
];

/// Why a request's conditions were refused at admission. `index` is the
/// condition's position in the request.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ConditionError {
    /// The request carries conditions, but the served bundle has no keyframe
    /// path.
    KeyframesUnsupported,
    /// The request carries conditions, but the bundle manifest has no
    /// `image_presentation` and `image_preprocess` to build their image
    /// blocks and prepare their images with.
    KeyframesNeedImagePresentation,
    NotImage {
        index: usize,
        kind: String,
    },
    NotKeyframe {
        index: usize,
        role: String,
    },
    MissingFrameIndex {
        index: usize,
    },
    /// Only the first (0) and the last (-1) frame can be pinned.
    FrameIndexNotFirstOrLast {
        index: usize,
        frame_index: i32,
    },
    DuplicateFrameIndex {
        index: usize,
        frame_index: i32,
    },
    EmptyData {
        index: usize,
    },
    /// The served model defines no per-condition parameters.
    ParamsNotAccepted {
        index: usize,
        keys: Vec<String>,
    },
    UnsupportedMediaType {
        index: usize,
        media_type: String,
    },
    /// The bytes' header names another format than `media_type`, or none the
    /// decoder reads.
    MediaTypeMismatch {
        index: usize,
        media_type: String,
        detected: &'static str,
    },
    /// The image header's dimensions do not read.
    UnreadableImage {
        index: usize,
        reason: &'static str,
    },
    ImageTooLarge {
        index: usize,
        width: u32,
        height: u32,
    },
    /// More keyframes than the bundle has image labels for.
    TooManyImages {
        images: usize,
        labels: usize,
    },
    /// The plain prompt already holds an image block token: the engine builds
    /// the blocks, so a prompt must not carry them.
    PromptHoldsImageToken {
        row: usize,
        token: i64,
    },
}

impl std::fmt::Display for ConditionError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::KeyframesUnsupported => f.write_str(
                "this replica serves no keyframe conditions: the bundle declares no vision \
                 stage, no keyframe stage, or no step stage that reads video_img_rows; its \
                 canvas is not one the vision tower takes unresized at image_presentation's \
                 pads_per_image",
            ),
            Self::KeyframesNeedImagePresentation => f.write_str(
                "this replica serves no keyframe conditions: the bundle manifest has no \
                 image_presentation and image_preprocess to build the prompt's image blocks \
                 and prepare the images with; re-export the bundle from a checkpoint with its \
                 tokenizer and image processor",
            ),
            Self::NotImage { index, kind } => {
                write!(f, "conditions[{index}]: kind must be image, got {kind}")
            }
            Self::NotKeyframe { index, role } => {
                write!(f, "conditions[{index}]: role must be keyframe, got {role}")
            }
            Self::MissingFrameIndex { index } => {
                write!(f, "conditions[{index}]: a keyframe needs a frame_index")
            }
            Self::FrameIndexNotFirstOrLast { index, frame_index } => write!(
                f,
                "conditions[{index}]: frame_index {frame_index} is not 0 (first) or -1 (last); \
                 the keyframe frame_index set must be {{0}}, {{-1}} or {{0, -1}}",
            ),
            Self::DuplicateFrameIndex { index, frame_index } => write!(
                f,
                "conditions[{index}]: frame_index {frame_index} is pinned twice; the keyframe \
                 frame_index set must be {{0}}, {{-1}} or {{0, -1}}",
            ),
            Self::EmptyData { index } => write!(f, "conditions[{index}]: data is empty"),
            Self::ParamsNotAccepted { index, keys } => write!(
                f,
                "conditions[{index}]: params {keys:?} are not accepted; this model defines no \
                 per-condition params",
            ),
            Self::UnsupportedMediaType { index, media_type } => write!(
                f,
                "conditions[{index}]: media_type {media_type:?} is not one the keyframe decoder \
                 reads ({})",
                supported_media_types(),
            ),
            Self::MediaTypeMismatch {
                index,
                media_type,
                detected,
            } => write!(
                f,
                "conditions[{index}]: media_type is {media_type:?} but the data's header reads \
                 as {detected}",
            ),
            Self::UnreadableImage { index, reason } => {
                write!(
                    f,
                    "conditions[{index}]: the image header does not read: {reason}"
                )
            }
            Self::ImageTooLarge {
                index,
                width,
                height,
            } => write!(
                f,
                "conditions[{index}]: the image is {width}x{height}, over the \
                 {MAX_IMAGE_PIXELS}-pixel limit",
            ),
            Self::TooManyImages { images, labels } => write!(
                f,
                "the request has {images} keyframes, but the bundle presents at most {labels} {}",
                if *labels == 1 { "image" } else { "images" },
            ),
            Self::PromptHoldsImageToken { row, token } => write!(
                f,
                "token_ids[{row}] is {token}, an image block token; send the plain prompt, the \
                 engine adds one image block per keyframe",
            ),
        }
    }
}

impl std::error::Error for ConditionError {}

fn supported_media_types() -> String {
    KEYFRAME_MEDIA_TYPES
        .iter()
        .map(|(mime, _)| *mime)
        .collect::<Vec<_>>()
        .join(", ")
}

/// The image MIME type the bytes' header names, if the keyframe decoder reads
/// that format.
#[must_use]
pub fn sniff_keyframe_media_type(bytes: &[u8]) -> Option<&'static str> {
    let format = multimodal::image_format(bytes).ok()?;
    KEYFRAME_MEDIA_TYPES
        .iter()
        .find(|(_, f)| *f == format)
        .map(|(mime, _)| *mime)
}

/// Admits a request's conditions and builds the prompt the text encoder
/// reads.
///
/// The conditions are checked against the keyframe rules and returned in
/// keyframe order: frame 0, then frame -1. The executor relies on that order
/// (the first keyframe is stretched to the canvas, a later one cover-cropped),
/// and the prompt presents the images in it: a lone last frame is image 1.
///
/// `prompt` is the client's plain prompt. With keyframes, `presentation`
/// builds one label and image block per keyframe ahead of it; without, it is
/// returned unchanged. `presentation` is what the served executor reports
/// ([`ExecutorFacts::keyframe_presentation`](crate::traits::ExecutorFacts::keyframe_presentation)).
///
/// # Errors
/// `presentation`'s error when the request carries conditions the replica
/// cannot serve, else the first rule the conditions or the prompt break.
pub fn admit_keyframes<'a>(
    conditions: Vec<DiffusionCondition>,
    prompt: &'a [i64],
    presentation: Result<&ImagePresentation, &ConditionError>,
) -> Result<AdmittedPrompt<'a>, ConditionError> {
    if conditions.is_empty() {
        return Ok(AdmittedPrompt {
            conditions,
            tokens: Cow::Borrowed(prompt),
        });
    }
    let presentation = presentation.map_err(Clone::clone)?;
    let mut seen: Vec<i32> = Vec::with_capacity(conditions.len());
    for (index, c) in conditions.iter().enumerate() {
        if c.kind != ConditionKind::Image {
            return Err(ConditionError::NotImage {
                index,
                kind: c.kind.label().to_string(),
            });
        }
        if c.role != ConditionRole::Keyframe {
            return Err(ConditionError::NotKeyframe {
                index,
                role: c.role.label().to_string(),
            });
        }
        let frame_index = c
            .frame_index
            .ok_or(ConditionError::MissingFrameIndex { index })?;
        if frame_index != FIRST_FRAME && frame_index != LAST_FRAME {
            return Err(ConditionError::FrameIndexNotFirstOrLast { index, frame_index });
        }
        if seen.contains(&frame_index) {
            return Err(ConditionError::DuplicateFrameIndex { index, frame_index });
        }
        seen.push(frame_index);
        if c.data.is_empty() {
            return Err(ConditionError::EmptyData { index });
        }
        if !c.params.is_empty() {
            return Err(ConditionError::ParamsNotAccepted {
                index,
                keys: c.params.keys().cloned().collect(),
            });
        }
        let Some(&(declared, _)) = KEYFRAME_MEDIA_TYPES
            .iter()
            .find(|(mime, _)| mime.eq_ignore_ascii_case(&c.media_type))
        else {
            return Err(ConditionError::UnsupportedMediaType {
                index,
                media_type: c.media_type.clone(),
            });
        };
        let detected = sniff_keyframe_media_type(&c.data);
        if detected != Some(declared) {
            return Err(ConditionError::MediaTypeMismatch {
                index,
                media_type: c.media_type.clone(),
                detected: detected.unwrap_or("no image format the decoder reads"),
            });
        }
        let (width, height) =
            multimodal::image_dimensions(&c.data).map_err(|e| ConditionError::UnreadableImage {
                index,
                reason: match e {
                    DecodeError::Unreadable => "truncated or malformed header",
                    DecodeError::Unsupported => "unsupported format",
                    DecodeError::InvalidDimension => "zero or oversized dimension",
                },
            })?;
        if u64::from(width) * u64::from(height) > MAX_IMAGE_PIXELS {
            return Err(ConditionError::ImageTooLarge {
                index,
                width,
                height,
            });
        }
    }
    let tokens = presentation.build_prompt(prompt, conditions.len()).ok_or(
        ConditionError::TooManyImages {
            images: conditions.len(),
            labels: presentation.labels.len(),
        },
    )?;
    // The executor finds the blocks by their tokens, so one in the plain
    // prompt would be read as an image.
    let block_tokens = [
        presentation.block_start_id,
        presentation.pad_id,
        presentation.block_end_id,
    ];
    if let Some((row, &token)) = prompt
        .iter()
        .enumerate()
        .find(|(_, t)| block_tokens.contains(t))
    {
        return Err(ConditionError::PromptHoldsImageToken { row, token });
    }
    let mut ordered = conditions;
    ordered.sort_by_key(|c| c.frame_index != Some(FIRST_FRAME));
    Ok(AdmittedPrompt {
        conditions: ordered,
        tokens: Cow::Owned(tokens),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A PNG header declaring `w` x `h`; admission reads no further.
    fn png_header(w: u32, h: u32) -> Vec<u8> {
        let mut v = vec![0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a, 0, 0, 0, 13];
        v.extend_from_slice(b"IHDR");
        v.extend_from_slice(&w.to_be_bytes());
        v.extend_from_slice(&h.to_be_bytes());
        v.extend_from_slice(&[8, 2, 0, 0, 0, 0, 0, 0, 0]);
        v
    }

    /// Two images of three placeholders, labelled `[70]` and `[72, 73]`.
    fn presentation() -> ImagePresentation {
        ImagePresentation {
            block_start_id: 90,
            pad_id: 92,
            block_end_id: 91,
            labels: vec![vec![70], vec![72, 73]],
            pads_per_image: 3,
        }
    }

    const PROMPT: [i64; 3] = [1, 2, 3];

    fn keyframe(frame_index: i32, data: &[u8]) -> DiffusionCondition {
        DiffusionCondition {
            kind: ConditionKind::Image,
            media_type: "image/png".to_string(),
            role: ConditionRole::Keyframe,
            frame_index: Some(frame_index),
            data: Arc::from(data),
            params: BTreeMap::new(),
        }
    }

    fn admit(
        conditions: Vec<DiffusionCondition>,
    ) -> Result<AdmittedPrompt<'static>, ConditionError> {
        let p = presentation();
        admit_keyframes(conditions, &PROMPT, Ok(&p))
    }

    #[test]
    fn keyframes_come_back_first_then_last_with_their_blocks_ahead_of_the_prompt() {
        let (first, last) = (png_header(4, 4), png_header(8, 8));
        let admitted = admit(vec![keyframe(-1, &last), keyframe(0, &first)]).unwrap();
        let order: Vec<_> = admitted.conditions.iter().map(|c| c.frame_index).collect();
        assert_eq!(order, [Some(0), Some(-1)]);
        assert_eq!(
            &*admitted.conditions[1].data,
            &last[..],
            "bytes travel untouched"
        );
        assert_eq!(
            &*admitted.tokens,
            [70, 90, 92, 92, 92, 91, 72, 73, 90, 92, 92, 92, 91, 1, 2, 3]
        );
        for single in [0, -1] {
            let admitted = admit(vec![keyframe(single, &first)]).unwrap();
            assert_eq!(
                &*admitted.tokens,
                [70, 90, 92, 92, 92, 91, 1, 2, 3],
                "a lone keyframe is image 1, whichever frame it pins"
            );
        }
    }

    #[test]
    fn a_text_only_request_keeps_its_prompt() {
        let unsupported = ConditionError::KeyframesUnsupported;
        let admitted = admit_keyframes(Vec::new(), &PROMPT, Err(&unsupported)).unwrap();
        assert!(admitted.conditions.is_empty());
        assert!(matches!(admitted.tokens, Cow::Borrowed(t) if t == PROMPT));
        let p = presentation();
        let with_block_tokens = [90, 92, 91];
        let admitted = admit_keyframes(Vec::new(), &with_block_tokens, Ok(&p)).unwrap();
        assert_eq!(
            &*admitted.tokens, with_block_tokens,
            "no keyframes, no checks"
        );
    }

    #[test]
    fn each_rule_refuses_by_name() {
        let png = png_header(4, 4);
        let refuse = |c: Vec<DiffusionCondition>| admit(c).unwrap_err();
        for reason in [
            ConditionError::KeyframesUnsupported,
            ConditionError::KeyframesNeedImagePresentation,
        ] {
            assert_eq!(
                admit_keyframes(vec![keyframe(0, &png)], &PROMPT, Err(&reason)).unwrap_err(),
                reason
            );
        }
        assert!(
            ConditionError::KeyframesUnsupported
                .to_string()
                .contains("video_img_rows")
        );
        assert!(
            ConditionError::KeyframesNeedImagePresentation
                .to_string()
                .contains("no image_presentation")
        );
        let mut c = keyframe(0, &png);
        c.kind = ConditionKind::Video;
        assert!(refuse(vec![c]).to_string().contains("kind must be image"));
        let mut c = keyframe(0, &png);
        c.role = ConditionRole::Reference;
        assert!(
            refuse(vec![c])
                .to_string()
                .contains("role must be keyframe")
        );
        let mut c = keyframe(0, &png);
        c.frame_index = None;
        assert_eq!(
            refuse(vec![c]),
            ConditionError::MissingFrameIndex { index: 0 }
        );
        assert_eq!(
            refuse(vec![keyframe(3, &png)]),
            ConditionError::FrameIndexNotFirstOrLast {
                index: 0,
                frame_index: 3
            }
        );
        assert_eq!(
            refuse(vec![keyframe(-1, &png), keyframe(-1, &png)]),
            ConditionError::DuplicateFrameIndex {
                index: 1,
                frame_index: -1
            }
        );
        assert_eq!(
            refuse(vec![keyframe(0, &[])]),
            ConditionError::EmptyData { index: 0 }
        );
        let mut c = keyframe(0, &png);
        c.params.insert("strength".into(), "1".into());
        assert!(refuse(vec![c]).to_string().contains("params"));
        let mut c = keyframe(0, &png);
        c.media_type = "image/heic".into();
        assert!(matches!(
            refuse(vec![c]),
            ConditionError::UnsupportedMediaType { .. }
        ));
        let mut c = keyframe(0, &png);
        c.media_type = "image/gif".into();
        assert!(
            matches!(refuse(vec![c]), ConditionError::UnsupportedMediaType { .. }),
            "keyframe formats are png, jpeg and webp only"
        );
        let mut c = keyframe(0, &png);
        c.media_type = "image/jpeg".into();
        assert_eq!(
            refuse(vec![c]),
            ConditionError::MediaTypeMismatch {
                index: 0,
                media_type: "image/jpeg".into(),
                detected: "image/png",
            }
        );
        assert!(matches!(
            refuse(vec![keyframe(0, b"not an image")]),
            ConditionError::MediaTypeMismatch { .. }
        ));
        assert!(matches!(
            refuse(vec![keyframe(0, &png_header(0, 4))]),
            ConditionError::UnreadableImage { index: 0, .. }
        ));
        assert_eq!(
            refuse(vec![keyframe(0, &png_header(20_000, 20_000))]),
            ConditionError::ImageTooLarge {
                index: 0,
                width: 20_000,
                height: 20_000
            }
        );
    }

    #[test]
    fn more_keyframes_than_labels_are_refused() {
        let png = png_header(4, 4);
        let mut p = presentation();
        p.labels.truncate(1);
        let err = admit_keyframes(vec![keyframe(0, &png), keyframe(-1, &png)], &PROMPT, Ok(&p))
            .unwrap_err();
        assert_eq!(
            err,
            ConditionError::TooManyImages {
                images: 2,
                labels: 1
            }
        );
        assert!(err.to_string().ends_with("at most 1 image"), "{err}");
    }

    #[test]
    fn a_prompt_that_holds_image_block_tokens_is_refused() {
        let png = png_header(4, 4);
        let p = presentation();
        for (row, token) in [(1, 90), (2, 92), (0, 91)] {
            let mut prompt = PROMPT.to_vec();
            prompt[row] = token;
            assert_eq!(
                admit_keyframes(vec![keyframe(0, &png)], &prompt, Ok(&p)).unwrap_err(),
                ConditionError::PromptHoldsImageToken { row, token }
            );
        }
    }

    /// The released checkpoint's presentation, as the exporter writes it.
    fn released_presentation() -> ImagePresentation {
        ImagePresentation {
            block_start_id: 151_652,
            pad_id: 151_655,
            block_end_id: 151_653,
            labels: vec![
                vec![21604, 3826, 220, 16, 26818, 220],
                vec![21604, 3826, 220, 17, 26818, 220],
            ],
            pads_per_image: 1008,
        }
    }

    fn i64_le(bytes: &[u8]) -> Vec<i64> {
        bytes
            .as_chunks::<8>()
            .0
            .iter()
            .map(|b| i64::from_le_bytes(*b))
            .collect()
    }

    /// The golden request's plain prompt, and the encoder input ids the
    /// reference captured for it with both keyframes and with the first one
    /// alone (the last one alone captures the same ids).
    const PLAIN: &[u8] = include_bytes!("../testdata/image_presentation/plain_prompt_ids.i64");
    const BOTH: &[u8] = include_bytes!("../testdata/image_presentation/two_images_input_ids.i64");
    const ONE: &[u8] = include_bytes!("../testdata/image_presentation/one_image_input_ids.i64");

    #[test]
    fn the_built_prompt_equals_the_reference_capture() {
        let p = released_presentation();
        let plain = i64_le(PLAIN);
        let (both, one) = (i64_le(BOTH), i64_le(ONE));
        assert_eq!((plain.len(), both.len(), one.len()), (537, 2569, 1553));
        assert_eq!(p.build_prompt(&plain, 2), Some(both.clone()));
        assert_eq!(p.build_prompt(&plain, 1), Some(one.clone()));
        assert_eq!(p.build_prompt(&plain, 0), Some(plain.clone()));
        assert_eq!(p.build_prompt(&plain, 3), None);
        assert_eq!(p.rows(2), Some(both.len() - plain.len()));

        let png = png_header(1344, 768);
        let admitted =
            admit_keyframes(vec![keyframe(-1, &png), keyframe(0, &png)], &plain, Ok(&p)).unwrap();
        assert_eq!(*admitted.tokens, both[..]);
        for single in [0, -1] {
            let admitted = admit_keyframes(vec![keyframe(single, &png)], &plain, Ok(&p)).unwrap();
            assert_eq!(*admitted.tokens, one[..], "frame_index {single}");
        }
    }
}
