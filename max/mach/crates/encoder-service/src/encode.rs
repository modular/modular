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
//! The media→substitution-tokens primitive: given media items, return the token
//! run to substitute in place of each.
//!
//! This is the encoder's core job in isolation — no chat template, no routing
//! hash. For each image it resolves the bytes (a `data:`/`http(s)` URL or inline
//! raw bytes), reads the header dimensions, applies the model's resize to get the
//! placeholder count, and emits the clean span the engine embeds for inference
//! (`[begin?, image_token * N, end?]`). The caller splices each run where the
//! media marker sat in its prompt.
//!
//! It renders no prompt, so it needs no chat template and supports both span
//! sources: a [`SpanTokens::Static`](multimodal::SpanTokens) model (MiniMax-M3)
//! and a [`SpanTokens::FromTokenizer`](multimodal::SpanTokens) one (gemma4).

use encoder_fetch::{Fetcher, resolve};
use encoder_request::MediaSource;
use multimodal::profile;
use tokenizer_models::dispatch::special_token_id;

/// The substitution tokens for one media item: the token run a caller splices in
/// place of the item, in prompt order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MediaTokens {
    /// The token ids to substitute for the item — for gemma4 an image is
    /// `[begin, image_token * N, end]`. Widened to `i64` to match the engine's
    /// token type.
    pub token_ids: Vec<i64>,
    /// The item's byte-hash media identity: `content_key(raw_bytes, tier)` as an
    /// `i64` (see [`multimodal::content_key`]). It identifies the media a
    /// downstream cache/router keys on — `token_ids` alone cannot, since two
    /// different images can produce byte-identical token runs.
    pub content_key: i64,
}

/// Why the substitution tokens could not be produced. Each variant names a media
/// item that could not be encoded rather than corrupting the run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EncodeError {
    /// The model is not in the [`multimodal`] registry.
    UnknownModel(String),
    /// The model's image span ids did not resolve from the loaded tokenizer.
    SpanResolve,
    /// A media item could not be acquired or laid out.
    Media {
        /// The item's 0-based position across the request.
        index: usize,
        /// Why it failed.
        reason: String,
    },
}

impl core::fmt::Display for EncodeError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            EncodeError::UnknownModel(m) => write!(f, "unknown model: {m}"),
            EncodeError::SpanResolve => {
                f.write_str("an image span marker did not resolve from the tokenizer")
            }
            EncodeError::Media { index, reason } => write!(f, "media[{index}]: {reason}"),
        }
    }
}

impl std::error::Error for EncodeError {}

/// Encodes each image in `images` (in prompt order) to its substitution token
/// run for `model`. `fetcher` resolves `http(s)` sources (a `data:` URL or
/// inline raw bytes need none); `max_bytes_override` (`0` = none) is an optional
/// server/caller byte cap tightening the model's own per-image cap — the
/// effective cap is the smaller of the two positive values.
///
/// # Errors
///
/// Returns [`EncodeError`] if the model is unregistered, its span ids do not
/// resolve, or any item cannot be acquired or laid out.
pub fn encode_media(
    model: &str,
    images: &[MediaSource<'_>],
    fetcher: Option<&dyn Fetcher>,
    max_bytes_override: u64,
) -> Result<Vec<MediaTokens>, EncodeError> {
    let profile = profile(model).ok_or_else(|| EncodeError::UnknownModel(model.to_owned()))?;
    // Resolve the span ids once for the whole batch: a Static model returns its
    // baked-in spec (lookup unused); a FromTokenizer model maps its marker
    // strings to ids via the loaded tokenizer.
    //
    // `resolve_image_span`, not `resolve_injected_image_span`: the two differ
    // only for a family whose chat template renders markers around the
    // placeholder (today only `qwen3_5`), and which one is right depends on
    // how the *caller* built the prompt this run is spliced into — an image
    // content part gets the markers from the template, a text-injected marker
    // does not. This primitive renders no prompt and has no in-repo consumer
    // to ask, so it keeps the answer it has always given rather than changing
    // MAX-side behaviour on an assumption about a caller we cannot see. A
    // consumer that injects its marker as text wants the other one; see
    // DISTINF-593.
    let spec = profile
        .resolve_image_span(|s| special_token_id(model, s).and_then(|id| i32::try_from(id).ok()))
        .map_err(|_| EncodeError::SpanResolve)?;
    let cap = effective_cap(profile.max_image_bytes(), max_bytes_override);
    images
        .iter()
        .enumerate()
        .map(|(index, source)| {
            let bytes = resolve_bytes(source, fetcher, cap).map_err(|e| EncodeError::Media {
                index,
                reason: e.to_string(),
            })?;
            let span = profile
                .image_placeholder_tokens_with_spec(&bytes, None, spec)
                .map_err(|e| EncodeError::Media {
                    index,
                    reason: e.to_string(),
                })?;
            // The media identity, computed from the same raw bytes the layout was
            // built from — no re-fetch, no re-decode. The primitive resolves every
            // image at the model's default resolution (`max_long_side_pixel =
            // None`), so it folds the base size tier (`0`), matching the layout
            // above; a per-request size hint would move both together.
            let content_key = multimodal::content_key(&bytes, 0);
            Ok(MediaTokens {
                token_ids: span.into_iter().map(i64::from).collect(),
                content_key,
            })
        })
        .collect()
}

/// Combines the model's own byte cap with an optional caller/server override,
/// mirroring MAX's `min(per-model ClassVar, Settings.max_bytes)`. `0` means
/// "unbounded" on either side, so the result is the smaller of the two positive
/// values (and `0` only when both are unbounded).
pub(crate) fn effective_cap(model_cap: u64, override_cap: u64) -> u64 {
    match (model_cap, override_cap) {
        (0, o) => o,
        (m, 0) => m,
        (m, o) => m.min(o),
    }
}

/// Resolves one media ref to its raw encoded bytes: a `data:`/`http(s)` URL via
/// [`resolve`]; inline bytes are already raw (base64 was decoded at the JSON
/// edge, or the internal wire supplied them directly), so they pass through
/// identity — only the byte cap is enforced.
fn resolve_bytes(
    source: &MediaSource<'_>,
    fetcher: Option<&dyn Fetcher>,
    max_bytes: u64,
) -> Result<Vec<u8>, encoder_fetch::FetchError> {
    match source {
        MediaSource::Url(url) => resolve(url, fetcher, max_bytes),
        MediaSource::Inline { data, .. } => {
            if max_bytes != 0 && data.len() as u64 > max_bytes {
                return Err(encoder_fetch::FetchError::ExceedsCap);
            }
            Ok(data.as_ref().to_vec())
        }
    }
}

#[cfg(test)]
mod tests {
    use std::borrow::Cow;

    use base64::{Engine, engine::general_purpose::STANDARD};

    use super::*;

    /// A minimal valid PNG header (signature + IHDR with width/height), enough
    /// for `image_dimensions`.
    fn png(w: u32, h: u32) -> Vec<u8> {
        let mut v = vec![0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a];
        v.extend_from_slice(&[0, 0, 0, 13]);
        v.extend_from_slice(b"IHDR");
        v.extend_from_slice(&w.to_be_bytes());
        v.extend_from_slice(&h.to_be_bytes());
        v.extend_from_slice(&[8, 2, 0, 0, 0]);
        v
    }

    fn data_url(w: u32, h: u32) -> MediaSource<'static> {
        MediaSource::Url(Cow::Owned(format!(
            "data:image/png;base64,{}",
            STANDARD.encode(png(w, h))
        )))
    }

    // gemma4 image span, verified against the checkpoint tokenizer.
    const GEMMA4_BOI: i64 = 255_999;
    const GEMMA4_IMAGE: i64 = 258_880;
    const GEMMA4_EOI: i64 = 258_882;
    const M3_IMAGE: i64 = 200_025;
    const M3_BEGIN: i64 = 200_029;
    const M3_END: i64 = 200_030;

    #[test]
    fn encodes_a_gemma4_image_to_the_clean_run() {
        let out = encode_media("gemma4", &[data_url(896, 896)], None, 20 << 20)
            .expect("gemma4 encodes an inline image offline");
        assert_eq!(out.len(), 1);
        let run = &out[0].token_ids;
        // Clean run: boi, then N image tokens (no content-key fold), then eoi.
        assert_eq!(run.first(), Some(&GEMMA4_BOI));
        assert_eq!(run.last(), Some(&GEMMA4_EOI));
        assert!(run[1..run.len() - 1].iter().all(|&t| t == GEMMA4_IMAGE));
        // The slot right after boi is the image token, NOT a folded content key
        // (that is the routing variant, not the inference substitution).
        assert_eq!(run[1], GEMMA4_IMAGE);
    }

    #[test]
    fn supports_a_static_span_model() {
        // MiniMax-M3 is a Static span: its ids are crate constants, so the
        // tokenizer lookup goes unused. 560x560 lays out as 400 tokens inside
        // the begin/end-of-image markers MAX's tokenizer inserts.
        let out = encode_media("minimax-m3", &[data_url(560, 560)], None, 0)
            .expect("m3 encodes an inline image offline");
        assert_eq!(out.len(), 1);
        let run = &out[0].token_ids;
        assert_eq!(run.len(), 402);
        assert_eq!((run[0], run[401]), (M3_BEGIN, M3_END));
        assert!(run[1..401].iter().all(|&t| t == M3_IMAGE));
    }

    /// The crate's M3 span constants must be the ids the checkpoint's
    /// vocabulary gives MAX's marker strings, which the tokenizer resolves
    /// independently of the crate.
    #[test]
    fn m3_span_ids_are_the_vocabulary_ids_of_maxs_markers() {
        let id = |s| special_token_id("MiniMaxAI/MiniMax-M3", s).map(i64::from);
        let image = multimodal::minimax_m3::IMAGE_SPAN;
        let video = multimodal::minimax_m3::VIDEO_SPAN;
        assert_eq!(id("]<]image[>["), Some(i64::from(image.image_token_id)));
        assert_eq!(id("]<]video[>["), Some(i64::from(video.image_token_id)));
        for span in [image, video] {
            assert_eq!(id("]<]start of image[>["), span.begin_marker.map(i64::from));
            assert_eq!(id("]<]end of image[>["), span.end_marker.map(i64::from));
        }
    }

    #[test]
    fn encodes_multiple_images_in_order() {
        // Two images → two runs, one per item in prompt order, each a valid
        // gemma4 clean run. (gemma4's resize fills a fixed patch budget, so two
        // squares can share a token count — this asserts count and structure,
        // not a length difference.)
        let out = encode_media(
            "gemma4",
            &[data_url(896, 896), data_url(448, 448)],
            None,
            20 << 20,
        )
        .unwrap();
        assert_eq!(out.len(), 2);
        for run in &out {
            assert_eq!(run.token_ids.first(), Some(&GEMMA4_BOI));
            assert_eq!(run.token_ids.last(), Some(&GEMMA4_EOI));
        }
    }

    #[test]
    fn content_key_is_the_stable_media_identity() {
        // The content_key is the byte-hash media identity: the same bytes at the
        // encode tier hash to the same key on every call, and it equals the
        // standalone content_key over the raw request bytes at the encode tier
        // (`0`, the model default — the primitive threads no per-request size
        // hint). token_ids alone are not an identity, so the key rides alongside.
        let bytes = png(896, 896);
        let src = MediaSource::Url(Cow::Owned(format!(
            "data:image/png;base64,{}",
            STANDARD.encode(&bytes)
        )));
        let a = encode_media("gemma4", std::slice::from_ref(&src), None, 20 << 20).unwrap();
        let b = encode_media("gemma4", std::slice::from_ref(&src), None, 20 << 20).unwrap();
        assert_eq!(a[0].content_key, b[0].content_key);
        assert_eq!(a[0].content_key, multimodal::content_key(&bytes, 0));
    }

    #[test]
    fn a_different_image_gets_a_different_content_key() {
        // Two distinct images (different header bytes) hash to distinct keys, so a
        // downstream cache/router never conflates them.
        let out = encode_media(
            "gemma4",
            &[data_url(896, 896), data_url(448, 448)],
            None,
            20 << 20,
        )
        .unwrap();
        assert_ne!(out[0].content_key, out[1].content_key);
    }

    #[test]
    fn unknown_model_is_rejected() {
        assert_eq!(
            encode_media("not-a-model", &[], None, 0),
            Err(EncodeError::UnknownModel("not-a-model".to_owned()))
        );
    }

    #[test]
    fn effective_cap_takes_the_smaller_nonzero() {
        assert_eq!(effective_cap(64 << 20, 0), 64 << 20); // no override
        assert_eq!(effective_cap(0, 20 << 20), 20 << 20); // model unbounded
        assert_eq!(effective_cap(64 << 20, 20 << 20), 20 << 20); // override tighter
        assert_eq!(effective_cap(10, 64 << 20), 10); // model tighter
        assert_eq!(effective_cap(0, 0), 0); // both unbounded
    }

    #[test]
    fn an_override_below_the_image_size_reports_the_item() {
        // A tiny caller cap rejects the image at the data: decode, proving the cap
        // threads through resolve_bytes and the failure names the item's index.
        let err = encode_media("gemma4", &[data_url(896, 896)], None, 8).unwrap_err();
        assert!(matches!(err, EncodeError::Media { index: 0, .. }));
    }

    #[test]
    fn inline_raw_bytes_encode_like_the_same_data_url() {
        // Inline raw bytes resolve by identity (no decode), so they yield the same
        // token run and content_key as the equivalent data: URL of those bytes —
        // the property the internal orchestrator→encoder wire relies on.
        let bytes = png(896, 896);
        let inline = MediaSource::Inline {
            data: Cow::Owned(bytes.clone()),
            mime: None,
        };
        let via_inline =
            encode_media("gemma4", std::slice::from_ref(&inline), None, 20 << 20).unwrap();
        let via_url = encode_media("gemma4", &[data_url(896, 896)], None, 20 << 20).unwrap();
        assert_eq!(via_inline, via_url);
    }

    #[test]
    fn an_override_below_an_inline_image_reports_the_item() {
        // The cap is enforced on the identity path too: an inline payload over the
        // cap is rejected and the failure names the item's index.
        let inline = MediaSource::Inline {
            data: Cow::Owned(png(896, 896)),
            mime: None,
        };
        let err = encode_media("gemma4", &[inline], None, 8).unwrap_err();
        assert!(matches!(err, EncodeError::Media { index: 0, .. }));
    }
}
