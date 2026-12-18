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
//! Media extraction: the media a request references, in prompt order,
//! normalized into a form the pipeline can route on without knowing the wire
//! schema or the modality's field name.
//!
//! Two axes are modeled separately rather than as their cross product: the
//! [`Modality`] (image / audio / video) and the [`MediaSource`] (a URL to
//! resolve, or inline bytes). Every modality can arrive either way, so a new
//! modality is a match arm here plus a registry entry, not a combinatorial set
//! of `image_url` / `image_data` / `audio_url` / … variants.
//!
//! Zero-copy and I/O-free: a [`MediaSource::Url`] holds a [`Cow`] borrowed from
//! the request buffer (cloning a borrowed `Cow` is O(1), so a 512 MB inline
//! payload is never copied here). Turning that URL into bytes — inline `data:`
//! decode or an SSRF-safe `http(s)` fetch — happens at the transport edge; the
//! k-th extracted item maps to the k-th placeholder in the token stream.

use std::borrow::Cow;

use crate::openai::{ChatCompletionRequest, Content};

/// A media modality. Downstream layout and vision/audio-tower dispatch key on
/// this, never on the wire field name. `Image` and `Video` are extracted today;
/// `Audio` is a seam so adding a modality is a registry row, not a refactor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Modality {
    /// A still image.
    Image,
    /// An audio clip.
    Audio,
    /// A video clip.
    Video,
}

/// Where a media item's bytes come from. Orthogonal to [`Modality`]. The
/// transport edge resolves a [`MediaSource::Url`] to bytes; the pipeline core
/// never performs I/O. Both variants borrow from the request buffer, so a
/// future internal orchestrator→encoder wire can construct one from raw bytes
/// without a copy at construction time.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MediaSource<'a> {
    /// A `data:` or `http(s)` URL, resolved to bytes at the edge.
    Url(Cow<'a, str>),
    /// Raw (already-decoded) encoded-image bytes plus the declared mime, if any.
    /// The JSON edge base64-decodes into this; the internal wire fills it
    /// directly, so the pipeline core never base64-decodes.
    Inline {
        /// The raw encoded-image bytes (PNG/JPEG/… as sent on the wire).
        data: Cow<'a, [u8]>,
        /// The declared mime/format, if the request supplied one.
        mime: Option<Cow<'a, str>>,
    },
}

/// The bytes that identity-key a media item: a [`MediaSource::Url`]'s URL text
/// (a stable pointer) or a [`MediaSource::Inline`]'s raw payload (the content
/// itself). The result borrows from the request buffer (`'a`) — not from the
/// `&source` reference — so a caller can hold the material past that borrow,
/// mirroring [`extract`]. It is zero-copy when the source borrows the buffer
/// (the wire case) and only clones when the source owns its bytes.
///
/// This is the future hook for keying an embedding-value cache on media
/// identity. It is intentionally UNUSED for now — wiring it into the routing
/// hash needs the paired mammoth-side change to land together — so it is added
/// and unit-tested here but is not yet a hash call site.
#[must_use]
pub fn content_key_material<'a>(source: &MediaSource<'a>) -> Cow<'a, [u8]> {
    match source {
        MediaSource::Url(Cow::Borrowed(s)) => Cow::Borrowed(s.as_bytes()),
        MediaSource::Url(Cow::Owned(s)) => Cow::Owned(s.as_bytes().to_vec()),
        MediaSource::Inline {
            data: Cow::Borrowed(d),
            ..
        } => Cow::Borrowed(d),
        MediaSource::Inline {
            data: Cow::Owned(d),
            ..
        } => Cow::Owned(d.clone()),
    }
}

/// Optional per-item hints carried verbatim from the request. How a hint maps to
/// preprocessing (e.g. `detail` to a resize) belongs to the model's vision
/// config, not here — the wire adapter carries hints, it does not interpret them.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct MediaHints<'a> {
    /// The `OpenAI` `detail` hint (`low` / `high` / `auto`), if given.
    pub detail: Option<Cow<'a, str>>,
}

/// One referenced media item, in prompt order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MediaRef<'a> {
    /// 0-based position across the whole request, matching the k-th placeholder.
    pub index: usize,
    /// The item's modality.
    pub modality: Modality,
    /// Where the item's bytes come from.
    pub source: MediaSource<'a>,
    /// Optional hints carried from the request.
    pub hints: MediaHints<'a>,
}

/// Extracts media refs in prompt order: messages top-to-bottom, parts
/// left-to-right. String-content messages contribute none. Non-routable refs
/// (an empty-URL image or video) are skipped, so `index` stays contiguous and
/// lines up with the k-th placeholder in the token stream.
///
/// `image_url` (→ [`Modality::Image`]) and `video_url` (→ [`Modality::Video`])
/// parts are recognized, both resolving to a [`MediaSource::Url`]. New carriers
/// (`input_audio`, …) plug in here, each mapping its payload to a [`Modality`]
/// and a [`MediaSource`].
#[must_use]
pub fn extract<'a>(req: &ChatCompletionRequest<'a>) -> Vec<MediaRef<'a>> {
    let mut refs = Vec::new();
    for m in &req.messages {
        let Content::Parts(parts) = &m.content else {
            continue;
        };
        for p in parts {
            match p.kind.as_ref() {
                "image_url" => {
                    if let Some(image_url) = &p.image_url
                        && image_url.is_routable()
                    {
                        refs.push(MediaRef {
                            index: refs.len(),
                            modality: Modality::Image,
                            source: MediaSource::Url(image_url.url.clone()),
                            hints: MediaHints {
                                detail: image_url.detail.clone(),
                            },
                        });
                    }
                }
                "video_url" => {
                    if let Some(video_url) = &p.video_url
                        && video_url.is_routable()
                    {
                        refs.push(MediaRef {
                            index: refs.len(),
                            modality: Modality::Video,
                            source: MediaSource::Url(video_url.url.clone()),
                            hints: MediaHints::default(),
                        });
                    }
                }
                _ => {}
            }
        }
    }
    refs
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::openai::{ImageUrl, Message, Part, VideoUrl};

    fn user_with_parts(parts: Vec<Part<'static>>) -> Message<'static> {
        Message {
            role: Cow::Borrowed("user"),
            content: Content::Parts(parts),
        }
    }

    fn text_part(text: &'static str) -> Part<'static> {
        Part {
            kind: Cow::Borrowed("text"),
            text: Some(Cow::Borrowed(text)),
            image_url: None,
            video_url: None,
        }
    }

    fn image_part(url: &'static str, detail: Option<&'static str>) -> Part<'static> {
        Part {
            kind: Cow::Borrowed("image_url"),
            text: None,
            image_url: Some(ImageUrl {
                url: Cow::Borrowed(url),
                detail: detail.map(Cow::Borrowed),
            }),
            video_url: None,
        }
    }

    fn video_part(url: &'static str) -> Part<'static> {
        Part {
            kind: Cow::Borrowed("video_url"),
            text: None,
            image_url: None,
            video_url: Some(VideoUrl {
                url: Cow::Borrowed(url),
            }),
        }
    }

    #[test]
    fn extract_is_prompt_ordered_and_indexed() {
        let req = ChatCompletionRequest {
            model: Cow::Borrowed("minimax-m3"),
            messages: vec![
                Message {
                    role: Cow::Borrowed("system"),
                    content: Content::Text(Cow::Borrowed("be brief")),
                },
                user_with_parts(vec![
                    text_part("look"),
                    image_part("data:a", Some("high")),
                    image_part("data:b", None),
                ]),
            ],
        };
        let refs = extract(&req);
        assert_eq!(refs.len(), 2);
        assert_eq!(refs[0].index, 0);
        assert_eq!(refs[0].modality, Modality::Image);
        assert_eq!(refs[0].source, MediaSource::Url(Cow::Borrowed("data:a")));
        assert_eq!(refs[0].hints.detail.as_deref(), Some("high"));
        assert_eq!(refs[1].index, 1);
        assert_eq!(refs[1].source, MediaSource::Url(Cow::Borrowed("data:b")));
        assert_eq!(refs[1].hints.detail, None);
    }

    #[test]
    fn string_content_contributes_no_media() {
        let req = ChatCompletionRequest {
            model: Cow::Borrowed("minimax-m3"),
            messages: vec![Message {
                role: Cow::Borrowed("user"),
                content: Content::Text(Cow::Borrowed("just text")),
            }],
        };
        assert!(extract(&req).is_empty());
    }

    #[test]
    fn empty_urls_are_skipped_and_index_stays_contiguous() {
        let req = ChatCompletionRequest {
            model: Cow::Borrowed("minimax-m3"),
            messages: vec![user_with_parts(vec![
                image_part("", None),
                image_part("data:real", None),
            ])],
        };
        let refs = extract(&req);
        assert_eq!(refs.len(), 1);
        assert_eq!(refs[0].index, 0);
        assert_eq!(refs[0].source, MediaSource::Url(Cow::Borrowed("data:real")));
    }

    #[test]
    fn extract_recognizes_video_and_orders_with_images() {
        // Image and video refs share one contiguous index space in prompt order,
        // so the k-th ref lines up with the k-th placeholder regardless of
        // modality; a text part between them contributes nothing.
        let req = ChatCompletionRequest {
            model: Cow::Borrowed("minimax-m3"),
            messages: vec![user_with_parts(vec![
                image_part("data:img", None),
                text_part("and"),
                video_part("data:vid"),
            ])],
        };
        let refs = extract(&req);
        assert_eq!(refs.len(), 2);
        assert_eq!(refs[0].index, 0);
        assert_eq!(refs[0].modality, Modality::Image);
        assert_eq!(refs[0].source, MediaSource::Url(Cow::Borrowed("data:img")));
        assert_eq!(refs[1].index, 1);
        assert_eq!(refs[1].modality, Modality::Video);
        assert_eq!(refs[1].source, MediaSource::Url(Cow::Borrowed("data:vid")));
        assert_eq!(refs[1].hints, MediaHints::default());
    }

    #[test]
    fn empty_video_urls_are_skipped() {
        let req = ChatCompletionRequest {
            model: Cow::Borrowed("minimax-m3"),
            messages: vec![user_with_parts(vec![
                video_part(""),
                video_part("data:real"),
            ])],
        };
        let refs = extract(&req);
        assert_eq!(refs.len(), 1);
        assert_eq!(refs[0].index, 0);
        assert_eq!(refs[0].modality, Modality::Video);
        assert_eq!(refs[0].source, MediaSource::Url(Cow::Borrowed("data:real")));
    }

    #[test]
    fn content_key_material_is_the_url_text_for_a_url() {
        let src = MediaSource::Url(Cow::Borrowed("data:image/png;base64,AAAA"));
        assert_eq!(
            content_key_material(&src).as_ref(),
            b"data:image/png;base64,AAAA"
        );
    }

    #[test]
    fn content_key_material_is_the_raw_bytes_for_inline() {
        let bytes = vec![0x89u8, b'P', b'N', b'G'];
        let src = MediaSource::Inline {
            data: Cow::Owned(bytes.clone()),
            mime: None,
        };
        assert_eq!(content_key_material(&src).as_ref(), bytes.as_slice());
    }

    #[test]
    fn content_key_material_borrows_when_the_source_borrows() {
        // When the source borrows the buffer (the wire case), the material
        // borrows too — zero-copy for both variants.
        let bytes = vec![1u8, 2, 3];
        let inline = MediaSource::Inline {
            data: Cow::Borrowed(&bytes),
            mime: None,
        };
        assert!(matches!(content_key_material(&inline), Cow::Borrowed(_)));
        let url = MediaSource::Url(Cow::Borrowed("http://example.com/x.png"));
        assert!(matches!(content_key_material(&url), Cow::Borrowed(_)));
    }

    #[test]
    fn content_key_material_clones_only_for_an_owned_source() {
        // An owned source has no buffer to borrow, so the material is cloned —
        // still the correct bytes, just an owned Cow.
        let url = MediaSource::Url(Cow::Owned("http://example.com/y.png".to_owned()));
        let mat = content_key_material(&url);
        assert!(matches!(mat, Cow::Owned(_)));
        assert_eq!(mat.as_ref(), b"http://example.com/y.png");
    }

    #[test]
    fn content_key_material_outlives_the_source_reference() {
        // The material is bound to the request buffer (`'a`), not to the &source
        // borrow, so a caller can extract it and hold it after the reference is
        // gone — the detached-cache-key property. This would not compile if the
        // return were tied to the &source borrow instead of the buffer.
        let buf = String::from("http://example.com/a.png");
        let material = {
            let src = MediaSource::Url(Cow::Borrowed(buf.as_str()));
            content_key_material(&src)
        };
        assert_eq!(material.as_ref(), buf.as_bytes());
    }
}
