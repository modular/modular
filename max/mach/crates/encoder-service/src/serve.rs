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
//! The HTTP transport for the encoder: a single `POST /v1/encode` that turns
//! media into the tokens to substitute in its place.
//!
//! The server binds one model at startup (one model per deployment, like the
//! CLI). A request carries a list of images — each a `data:`/`http(s)` URL or
//! inline base64 — and the response returns, per image in order, the token run
//! the caller splices where the image sat in its prompt. The blocking work
//! (fetch + header decode + layout) runs off the async reactor via
//! [`spawn_blocking`](tokio::task::spawn_blocking); the [`Fetcher`] is a seam, so
//! the SSRF-guarded http(s) fetcher is injected by the binary.

use std::{borrow::Cow, sync::Arc};

use axum::{
    Router,
    extract::{Json, State},
    http::StatusCode,
    routing::post,
};
use encoder_fetch::{FetchError, Fetcher, decode_base64};
use encoder_request::MediaSource;
use serde::{Deserialize, Serialize};

use crate::encode::{EncodeError, encode_media};

/// The server's shared state: the bound model, the byte cap applied to every
/// item, and the optional http(s) fetcher. Cheap to clone (an `Arc` each).
#[derive(Clone)]
pub struct AppState {
    model: Arc<str>,
    max_bytes: u64,
    fetcher: Option<Arc<dyn Fetcher + Send + Sync>>,
}

impl AppState {
    /// Binds the server to `model`. `max_bytes` (`0` = unbounded) caps every
    /// item's decoded/fetched size; `fetcher` resolves `http(s)` URLs (a `data:`
    /// URL or inline base64 needs none).
    #[must_use]
    pub fn new(
        model: impl Into<Arc<str>>,
        max_bytes: u64,
        fetcher: Option<Arc<dyn Fetcher + Send + Sync>>,
    ) -> Self {
        Self {
            model: model.into(),
            max_bytes,
            fetcher,
        }
    }
}

/// One image to encode: a URL (`data:` or `http(s)`) or inline base64 `data`.
#[derive(Debug, Deserialize)]
pub struct ImageInput {
    /// A `data:` or `http(s)` URL.
    #[serde(default)]
    pub url: Option<String>,
    /// Inline base64-encoded image bytes, an alternative to `url`.
    #[serde(default)]
    pub data: Option<String>,
    /// The image format/mime for inline `data`, if known.
    #[serde(default)]
    pub format: Option<String>,
}

impl ImageInput {
    /// Maps the input to a [`MediaSource`]: a non-empty `url`, else base64-decodes
    /// non-empty inline `data` to raw bytes, else an error. This is the one place
    /// base64 is decoded on the request side — the JSON edge carries base64, the
    /// pipeline core sees only raw bytes. `max_bytes` is this call's own
    /// transport-level cap (`0` = unbounded) — it is *not* necessarily the same
    /// value `resolve_bytes` enforces downstream, which is the model's effective
    /// cap (the model's own cap tightened by any override, possibly smaller than
    /// this one). When nonzero, it is `decode_base64`'s pre-alloc guard: reject
    /// on *encoded* length before allocating the decoded buffer, exactly like
    /// the `data:` URL path (both go through `decode_base64`) — an oversized
    /// inline payload is rejected without first paying for a large allocation.
    /// This guard is a best-effort fast-reject layered in *front of*
    /// `resolve_bytes`'s check, not a replacement for it: a caller running with
    /// `max_bytes == 0` here (or a model whose effective cap is tighter than
    /// this value) still gets the decode-then-reject `resolve_bytes` already
    /// did before this guard existed — just without the early-out.
    ///
    /// Consumes `self` so the (possibly large) inline payload moves into the
    /// source instead of being cloned. An empty `data` string is a malformed
    /// request (a clear `400`), not a valid empty payload that would later fail
    /// decoding as a `422`.
    fn into_source(self, max_bytes: u64) -> Result<MediaSource<'static>, ToSourceError> {
        if let Some(url) = self.url
            && !url.is_empty()
        {
            return Ok(MediaSource::Url(Cow::Owned(url)));
        }
        if let Some(data) = self.data
            && !data.is_empty()
        {
            let bytes = decode_base64(&data, max_bytes).map_err(|e| match e {
                FetchError::ExceedsCap => ToSourceError::ExceedsCap,
                _ => ToSourceError::InvalidBase64,
            })?;
            return Ok(MediaSource::Inline {
                data: Cow::Owned(bytes),
                mime: self.format.map(Cow::Owned),
            });
        }
        Err(ToSourceError::Missing)
    }
}

/// Why an [`ImageInput`] could not be mapped to a [`MediaSource`].
#[derive(Debug)]
enum ToSourceError {
    /// Neither `url` nor inline `data` was provided.
    Missing,
    /// Inline `data` is not valid base64.
    InvalidBase64,
    /// Inline `data`'s encoded length alone exceeds `max_bytes`, rejected by
    /// `decode_base64`'s pre-alloc guard before decoding.
    ExceedsCap,
}

impl ToSourceError {
    /// The over-cap case is the same 422 an over-cap `data:` URL or an over-cap
    /// *decoded* inline payload gets downstream in `resolve_bytes` — it is a
    /// too-large-media error, not a malformed-request one.
    fn status(&self) -> StatusCode {
        match self {
            ToSourceError::ExceedsCap => StatusCode::UNPROCESSABLE_ENTITY,
            ToSourceError::Missing | ToSourceError::InvalidBase64 => StatusCode::BAD_REQUEST,
        }
    }
}

impl core::fmt::Display for ToSourceError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            ToSourceError::Missing => {
                f.write_str("provide `url` (data:/http(s)) or inline base64 `data`")
            }
            ToSourceError::InvalidBase64 => f.write_str("inline `data` is not valid base64"),
            ToSourceError::ExceedsCap => f.write_str("inline `data` exceeds the size cap"),
        }
    }
}

/// An encode request: the images to encode, in prompt order. `model` is
/// optional; if given it must match the server's bound model.
#[derive(Debug, Deserialize)]
pub struct EncodeRequest {
    /// The bound model name; may be omitted, but if present must match.
    #[serde(default)]
    pub model: Option<String>,
    /// The images to encode, in the order they appear in the prompt.
    pub images: Vec<ImageInput>,
}

/// The substitution tokens for one image.
#[derive(Debug, Serialize)]
pub struct MediaResult {
    /// The token run to splice in place of the image (`[begin, image*N, end]`
    /// for gemma4).
    pub token_ids: Vec<i64>,
    /// The run length (`token_ids.len()`), for convenience.
    pub count: usize,
    /// The image's byte-hash media identity (`content_key` as an `i64`). This is
    /// the stable key a downstream cache/router matches on; `token_ids` alone are
    /// not an identity, since two different images can share a token run.
    pub content_key: i64,
}

/// The encode response: one result per requested image, in order.
#[derive(Debug, Serialize)]
pub struct EncodeResponse {
    /// The model the tokens are for.
    pub model: String,
    /// The per-image substitution tokens, in prompt order.
    pub results: Vec<MediaResult>,
}

/// Builds the router: `POST /v1/encode` over the given [`AppState`].
pub fn router(state: AppState) -> Router {
    Router::new()
        .route("/v1/encode", post(encode_handler))
        .with_state(state)
}

/// Handles `POST /v1/encode`: validate the model, map each image to a media
/// source, then encode off the reactor.
async fn encode_handler(
    State(state): State<AppState>,
    Json(req): Json<EncodeRequest>,
) -> Result<Json<EncodeResponse>, (StatusCode, String)> {
    if let Some(m) = &req.model
        && m.as_str() != &*state.model
    {
        return Err((
            StatusCode::BAD_REQUEST,
            format!("this encoder serves `{}`, not `{m}`", state.model),
        ));
    }
    let mut sources = Vec::with_capacity(req.images.len());
    for (i, img) in req.images.into_iter().enumerate() {
        sources.push(
            img.into_source(state.max_bytes)
                .map_err(|e| (e.status(), format!("images[{i}]: {e}")))?,
        );
    }

    // encode_media does blocking work (http fetch + header decode + layout);
    // keep it off the async reactor. The state clone owns the fetcher for the
    // duration of the task.
    let task_state = state.clone();
    let out = tokio::task::spawn_blocking(move || {
        let fetcher = task_state.fetcher.as_deref().map(|f| f as &dyn Fetcher);
        encode_media(&task_state.model, &sources, fetcher, task_state.max_bytes)
    })
    .await
    .map_err(|e| {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("encode task failed: {e}"),
        )
    })?
    .map_err(|e| encode_error_response(&e))?;

    Ok(Json(EncodeResponse {
        model: state.model.to_string(),
        results: out
            .into_iter()
            .map(|m| MediaResult {
                content_key: m.content_key,
                count: m.token_ids.len(),
                token_ids: m.token_ids,
            })
            .collect(),
    }))
}

/// Maps an [`EncodeError`] to an HTTP status: a bad model or unprocessable item
/// is the caller's (4xx); an unresolved span is a server/model misconfig (5xx).
/// A failed item is reported against this endpoint's `images[i]` field name
/// rather than the primitive's model-agnostic `media[i]` wording.
fn encode_error_response(err: &EncodeError) -> (StatusCode, String) {
    match err {
        EncodeError::UnknownModel(_) => (StatusCode::BAD_REQUEST, err.to_string()),
        EncodeError::Media { index, reason } => (
            StatusCode::UNPROCESSABLE_ENTITY,
            format!("images[{index}]: {reason}"),
        ),
        EncodeError::SpanResolve => (StatusCode::INTERNAL_SERVER_ERROR, err.to_string()),
    }
}

#[cfg(test)]
mod tests {
    use base64::{Engine, engine::general_purpose::STANDARD};

    use super::*;

    fn png(w: u32, h: u32) -> Vec<u8> {
        let mut v = vec![0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a];
        v.extend_from_slice(&[0, 0, 0, 13]);
        v.extend_from_slice(b"IHDR");
        v.extend_from_slice(&w.to_be_bytes());
        v.extend_from_slice(&h.to_be_bytes());
        v.extend_from_slice(&[8, 2, 0, 0, 0]);
        v
    }

    fn data_url(w: u32, h: u32) -> String {
        format!("data:image/png;base64,{}", STANDARD.encode(png(w, h)))
    }

    fn gemma4_state() -> AppState {
        // No fetcher: data: URLs decode inline, so the handler runs offline.
        AppState::new("gemma4", 20 << 20, None)
    }

    fn image(url: String) -> ImageInput {
        ImageInput {
            url: Some(url),
            data: None,
            format: None,
        }
    }

    #[test]
    fn image_input_maps_url_data_and_neither() {
        assert_eq!(
            image("data:x".into()).into_source(0).unwrap(),
            MediaSource::Url(Cow::Owned("data:x".to_owned()))
        );
        let inline = ImageInput {
            url: Some(String::new()),  // empty url falls through to data
            data: Some("YWJj".into()), // base64 for b"abc"
            format: Some("png".into()),
        };
        // The JSON base64 is decoded to raw bytes at this edge; the external
        // `format` field maps to the internal `mime`.
        assert_eq!(
            inline.into_source(0).unwrap(),
            MediaSource::Inline {
                data: Cow::Owned(b"abc".to_vec()),
                mime: Some(Cow::Owned("png".to_owned())),
            }
        );
        let empty = ImageInput {
            url: None,
            data: None,
            format: None,
        };
        assert!(matches!(
            empty.into_source(0).unwrap_err(),
            ToSourceError::Missing
        ));
        // An empty inline `data` string is malformed (a 400), not a valid empty
        // payload that would later surface as a 422.
        let empty_data = ImageInput {
            url: None,
            data: Some(String::new()),
            format: None,
        };
        assert!(matches!(
            empty_data.into_source(0).unwrap_err(),
            ToSourceError::Missing
        ));
    }

    #[test]
    fn invalid_inline_base64_is_rejected_at_the_edge() {
        // Base64 is decoded at the JSON edge, so a malformed payload fails here
        // rather than corrupting raw bytes handed to the pipeline core.
        let bad = ImageInput {
            url: None,
            data: Some("not valid base64!!".into()),
            format: None,
        };
        assert!(matches!(
            bad.into_source(0).unwrap_err(),
            ToSourceError::InvalidBase64
        ));
    }

    #[test]
    fn an_oversized_inline_payload_is_rejected_before_decoding() {
        // The encoded length alone exceeds the cap, so decode_base64's
        // pre-alloc guard must reject it before allocating the decoded
        // buffer — mirroring the data: URL path (both share decode_base64)
        // instead of fully decoding a large payload just to discover
        // downstream that it was over cap all along.
        let huge = STANDARD.encode(vec![0u8; 1_000_000]);
        let img = ImageInput {
            url: None,
            data: Some(huge),
            format: None,
        };
        assert!(matches!(
            img.into_source(8).unwrap_err(),
            ToSourceError::ExceedsCap
        ));
    }

    #[tokio::test]
    async fn encodes_a_gemma4_image_over_the_handler() {
        let req = EncodeRequest {
            model: Some("gemma4".into()),
            images: vec![image(data_url(896, 896))],
        };
        let Json(resp) = encode_handler(State(gemma4_state()), Json(req))
            .await
            .expect("gemma4 encodes an inline image");
        assert_eq!(resp.model, "gemma4");
        assert_eq!(resp.results.len(), 1);
        let run = &resp.results[0].token_ids;
        assert_eq!(resp.results[0].count, run.len());
        // gemma4 clean run: boi .. eoi.
        assert_eq!(run.first(), Some(&255_999));
        assert_eq!(run.last(), Some(&258_882));
    }

    #[tokio::test]
    async fn the_response_carries_a_stable_content_key() {
        // Each result carries the image's content_key (its byte-hash media
        // identity): the same image yields the same key across requests, and a
        // different image yields a different one — the property a downstream
        // cache/router keys on, which token_ids alone cannot provide.
        let url = data_url(896, 896);
        let one = |u: String| EncodeRequest {
            model: Some("gemma4".into()),
            images: vec![image(u)],
        };
        let Json(a) = encode_handler(State(gemma4_state()), Json(one(url.clone())))
            .await
            .unwrap();
        let Json(b) = encode_handler(State(gemma4_state()), Json(one(url)))
            .await
            .unwrap();
        assert_eq!(a.results[0].content_key, b.results[0].content_key);

        let Json(c) = encode_handler(State(gemma4_state()), Json(one(data_url(448, 448))))
            .await
            .unwrap();
        assert_ne!(a.results[0].content_key, c.results[0].content_key);
    }

    #[tokio::test]
    async fn a_model_mismatch_is_a_400() {
        let req = EncodeRequest {
            model: Some("llama".into()),
            images: vec![],
        };
        let err = encode_handler(State(gemma4_state()), Json(req))
            .await
            .unwrap_err();
        assert_eq!(err.0, StatusCode::BAD_REQUEST);
    }

    #[tokio::test]
    async fn an_image_with_no_url_or_data_is_a_400() {
        let req = EncodeRequest {
            model: None,
            images: vec![ImageInput {
                url: None,
                data: None,
                format: None,
            }],
        };
        let err = encode_handler(State(gemma4_state()), Json(req))
            .await
            .unwrap_err();
        assert_eq!(err.0, StatusCode::BAD_REQUEST);
    }

    #[tokio::test]
    async fn an_unreadable_image_is_a_422() {
        // Valid base64, but not an image → layout/decode fails → per-item 422.
        let req = EncodeRequest {
            model: None,
            images: vec![image(format!(
                "data:image/png;base64,{}",
                STANDARD.encode(b"not an image")
            ))],
        };
        let err = encode_handler(State(gemma4_state()), Json(req))
            .await
            .unwrap_err();
        assert_eq!(err.0, StatusCode::UNPROCESSABLE_ENTITY);
    }

    #[tokio::test]
    async fn a_malformed_inline_base64_is_a_400() {
        // Base64 is decoded at the JSON edge, so a malformed inline payload is a
        // client syntax error (400) — an intentional split from the 422 of a
        // valid-but-unreadable image.
        let req = EncodeRequest {
            model: None,
            images: vec![ImageInput {
                url: None,
                data: Some("not valid base64!!".into()),
                format: None,
            }],
        };
        let err = encode_handler(State(gemma4_state()), Json(req))
            .await
            .unwrap_err();
        assert_eq!(err.0, StatusCode::BAD_REQUEST);
    }

    #[tokio::test]
    async fn an_over_cap_inline_image_is_a_422() {
        // The byte cap is enforced both at the edge (into_source's pre-alloc
        // guard, on encoded length) and downstream in resolve_bytes (on decoded
        // length) — either layer gives the same 422 an over-cap data: URL gets,
        // not the 400 of malformed base64.
        let state = AppState::new("gemma4", 8, None); // 8-byte cap
        let req = EncodeRequest {
            model: None,
            images: vec![ImageInput {
                url: None,
                data: Some(STANDARD.encode(png(896, 896))),
                format: None,
            }],
        };
        let err = encode_handler(State(state), Json(req)).await.unwrap_err();
        assert_eq!(err.0, StatusCode::UNPROCESSABLE_ENTITY);
    }
}
