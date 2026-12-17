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
//! The slice of the `OpenAI` chat completion schema the encoder reads, parsed
//! zero-copy: string fields borrow from the input buffer via [`Cow`], owning
//! only when a JSON string carries escapes. This matters because the
//! orchestrator can inline very large media as base64 (video is ~512 MB), and
//! owning that would be a full-payload copy on every request. Only routing-
//! relevant fields are modeled; unmodeled fields are ignored on deserialization.

use std::{borrow::Cow, fmt, marker::PhantomData};

use serde::{
    Deserialize,
    de::{Deserializer, SeqAccess, Visitor},
};

/// An `OpenAI` chat completion request, borrowing from the input buffer.
#[derive(Debug, Clone, Deserialize)]
pub struct ChatCompletionRequest<'a> {
    /// The model name. The caller resolves it to the placeholder id and vision
    /// config (via the `multimodal` registry); this crate treats it as opaque.
    #[serde(borrow)]
    pub model: Cow<'a, str>,
    /// The conversation, in order.
    #[serde(borrow, default)]
    pub messages: Vec<Message<'a>>,
}

/// One chat message.
#[derive(Debug, Clone, Deserialize)]
pub struct Message<'a> {
    /// `system`, `user`, `assistant`, etc.
    #[serde(borrow)]
    pub role: Cow<'a, str>,
    /// Either a plain string or an array of typed parts (text and `image_url`).
    #[serde(borrow, default)]
    pub content: Content<'a>,
}

/// Message content: a bare string, or an ordered list of parts.
///
/// The `Deserialize` impl is hand-written rather than `#[serde(untagged)]`:
/// untagged buffers the whole value into an owned intermediate before matching,
/// which would copy an inline 512 MB media payload before we ever reached it.
/// `deserialize_any` instead dispatches on the JSON token and borrows the string.
#[derive(Debug, Clone)]
pub enum Content<'a> {
    /// `"content": "some text"`.
    Text(Cow<'a, str>),
    /// `"content": [{...}, {...}]`.
    Parts(Vec<Part<'a>>),
}

impl Default for Content<'_> {
    fn default() -> Self {
        Content::Text(Cow::Borrowed(""))
    }
}

impl<'de: 'a, 'a> Deserialize<'de> for Content<'a> {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        struct ContentVisitor<'a>(PhantomData<&'a ()>);

        impl<'de: 'a, 'a> Visitor<'de> for ContentVisitor<'a> {
            type Value = Content<'a>;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a string or an array of content parts")
            }

            // `"content": null` is valid OpenAI — an assistant message that
            // carries `tool_calls` commonly has null content. `deserialize_any`
            // routes a JSON null here, so treat it as empty content rather than
            // failing the whole request.
            fn visit_unit<E>(self) -> Result<Content<'a>, E> {
                Ok(Content::default())
            }

            // A string with no escapes borrows straight from the input buffer.
            fn visit_borrowed_str<E>(self, v: &'de str) -> Result<Content<'a>, E> {
                Ok(Content::Text(Cow::Borrowed(v)))
            }

            // Escaped strings can't be borrowed; own only then.
            fn visit_str<E>(self, v: &str) -> Result<Content<'a>, E> {
                Ok(Content::Text(Cow::Owned(v.to_owned())))
            }

            fn visit_string<E>(self, v: String) -> Result<Content<'a>, E> {
                Ok(Content::Text(Cow::Owned(v)))
            }

            fn visit_seq<A>(self, mut seq: A) -> Result<Content<'a>, A::Error>
            where
                A: SeqAccess<'de>,
            {
                let mut parts = Vec::with_capacity(seq.size_hint().unwrap_or(0));
                while let Some(part) = seq.next_element::<Part<'a>>()? {
                    parts.push(part);
                }
                Ok(Content::Parts(parts))
            }
        }

        deserializer.deserialize_any(ContentVisitor(PhantomData))
    }
}

/// A single content part. A flat struct rather than an internally-tagged enum:
/// one streaming pass, no buffering. An unknown part type leaves every carrier
/// `None` and contributes nothing to routing; unknown fields are ignored.
#[derive(Debug, Clone, Deserialize)]
pub struct Part<'a> {
    /// The `type` discriminator (`"text"`, `"image_url"`, …), carried as-is.
    /// Which carrier field is populated is what decides how a part is treated.
    #[serde(rename = "type", borrow, default)]
    pub kind: Cow<'a, str>,
    /// The text fragment, present on text parts.
    #[serde(borrow, default)]
    pub text: Option<Cow<'a, str>>,
    /// The image reference, present on `image_url` parts.
    #[serde(borrow, default)]
    pub image_url: Option<ImageUrl<'a>>,
    /// The video reference, present on `video_url` parts (a vLLM/Qwen-style
    /// extension to the base `OpenAI` schema). New media carriers
    /// (`input_audio`, …) join as sibling fields here.
    #[serde(borrow, default)]
    pub video_url: Option<VideoUrl<'a>>,
}

/// An image reference inside an `image_url` part.
#[derive(Debug, Clone, Deserialize)]
pub struct ImageUrl<'a> {
    /// A `data:` or `http(s)` URL. Borrowed — an inline base64 media payload
    /// lives here, so it must never be copied on the way in.
    #[serde(borrow)]
    pub url: Cow<'a, str>,
    /// The `OpenAI` detail hint (`low` / `high` / `auto`), if given.
    #[serde(borrow, default)]
    pub detail: Option<Cow<'a, str>>,
}

impl ImageUrl<'_> {
    /// Whether this reference contributes an image: a non-empty URL. Media
    /// extraction and tokenization both gate on this single predicate, so the
    /// extracted-image count and the placeholder count agree by construction.
    #[must_use]
    pub fn is_routable(&self) -> bool {
        !self.url.is_empty()
    }
}

/// A video reference inside a `video_url` part. Same shape as [`ImageUrl`]
/// minus the image-only `detail` hint; the URL is borrowed for the same reason
/// — an inline base64 video (~512 MB) lives here and must never be copied in.
#[derive(Debug, Clone, Deserialize)]
pub struct VideoUrl<'a> {
    /// A `data:` or `http(s)` URL. Borrowed for the same zero-copy reason as
    /// [`ImageUrl::url`].
    #[serde(borrow)]
    pub url: Cow<'a, str>,
}

impl VideoUrl<'_> {
    /// Whether this reference contributes a video: a non-empty URL. Mirrors
    /// [`ImageUrl::is_routable`] so the extracted-media count and the
    /// placeholder count agree by construction.
    #[must_use]
    pub fn is_routable(&self) -> bool {
        !self.url.is_empty()
    }
}

impl Message<'_> {
    /// The message's text: the string content, or the text parts joined.
    #[must_use]
    pub fn text(&self) -> String {
        match &self.content {
            Content::Text(s) => s.to_string(),
            Content::Parts(parts) => {
                let mut out = String::new();
                for p in parts {
                    if p.kind.as_ref() == "text"
                        && let Some(t) = p.text.as_deref()
                    {
                        out.push_str(t);
                    }
                }
                out
            }
        }
    }
}

impl ChatCompletionRequest<'_> {
    /// The text of the first message with the given role, or empty if none.
    /// Mirrors the Go `HashKeyPreparer`, which keys on the first system and
    /// first user message.
    #[must_use]
    pub fn first_text(&self, role: &str) -> String {
        self.messages
            .iter()
            .find(|m| m.role.as_ref() == role)
            .map(Message::text)
            .unwrap_or_default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_string_content() {
        let json = r#"{"model":"minimax-m3","messages":[{"role":"user","content":"hi there"}]}"#;
        let req: ChatCompletionRequest = serde_json::from_str(json).unwrap();
        assert_eq!(req.model, "minimax-m3");
        assert_eq!(req.messages.len(), 1);
        assert_eq!(req.first_text("user"), "hi there");
        assert_eq!(req.first_text("system"), "");
    }

    #[test]
    fn borrows_string_content_without_copying() {
        // A string with no escapes must borrow from the input, not own a copy —
        // the whole point of the zero-copy parse for large inline payloads.
        let json = r#"{"model":"m","messages":[{"role":"user","content":"borrowed"}]}"#;
        let req: ChatCompletionRequest = serde_json::from_str(json).unwrap();
        match &req.messages[0].content {
            Content::Text(s) => assert!(matches!(s, Cow::Borrowed(_))),
            Content::Parts(_) => panic!("expected text content"),
        }
    }

    #[test]
    fn parses_typed_parts_and_tolerates_unknown_fields_and_part_types() {
        let json = r#"{
            "model": "minimax-m3",
            "temperature": 0.7,
            "messages": [
                {"role": "system", "content": "be brief"},
                {"role": "user", "content": [
                    {"type": "text", "text": "look at"},
                    {"type": "image_url", "image_url": {"url": "data:a", "detail": "high"}},
                    {"type": "input_audio", "input_audio": {"data": "..."}},
                    {"type": "text", "text": " this"}
                ]}
            ]
        }"#;
        let req: ChatCompletionRequest = serde_json::from_str(json).unwrap();
        assert_eq!(req.first_text("system"), "be brief");
        // An unknown part type (input_audio) leaves both carriers None and adds
        // no text, rather than failing the whole request; text parts still join.
        assert_eq!(req.first_text("user"), "look at this");
    }

    #[test]
    fn unknown_part_type_is_not_fatal() {
        let json = r#"{"model":"m","messages":[{"role":"user","content":[
            {"type":"file","file":{"file_id":"abc"}}
        ]}]}"#;
        let req: ChatCompletionRequest = serde_json::from_str(json).unwrap();
        // An unmodeled part type (file) leaves every carrier None but still
        // parses as one part rather than failing the whole request.
        match &req.messages[0].content {
            Content::Parts(p) => {
                assert_eq!(p.len(), 1);
                assert!(p[0].image_url.is_none() && p[0].video_url.is_none());
            }
            Content::Text(_) => panic!("expected parts"),
        }
    }

    #[test]
    fn parses_video_url_part() {
        // video_url is a recognized carrier, not dropped as unknown: the borrowed
        // URL is captured for the extract layer to route as a video.
        let json = r#"{"model":"m","messages":[{"role":"user","content":[
            {"type":"video_url","video_url":{"url":"data:video/mp4;base64,AAA"}}
        ]}]}"#;
        let req: ChatCompletionRequest = serde_json::from_str(json).unwrap();
        let Content::Parts(parts) = &req.messages[0].content else {
            panic!("expected parts");
        };
        let vurl = parts[0].video_url.as_ref().expect("video_url carrier");
        assert_eq!(vurl.url, "data:video/mp4;base64,AAA");
        assert!(vurl.is_routable());
        assert!(parts[0].image_url.is_none());
    }

    #[test]
    fn missing_content_defaults_to_empty_text() {
        let json = r#"{"model":"m","messages":[{"role":"user"}]}"#;
        let req: ChatCompletionRequest = serde_json::from_str(json).unwrap();
        assert_eq!(req.first_text("user"), "");
    }

    #[test]
    fn null_content_is_not_fatal() {
        // `"content": null` is valid OpenAI: an assistant message carrying
        // tool calls commonly has null content. It must parse as empty text
        // rather than failing the whole request.
        let json = r#"{"model":"m","messages":[
            {"role":"assistant","content":null,"tool_calls":[{"id":"c1"}]}
        ]}"#;
        let req: ChatCompletionRequest = serde_json::from_str(json).unwrap();
        assert_eq!(req.first_text("assistant"), "");
        match &req.messages[0].content {
            Content::Text(s) => assert!(s.is_empty()),
            Content::Parts(_) => panic!("expected empty text content"),
        }
    }

    #[test]
    fn part_text_key_on_non_text_part_is_ignored() {
        // A non-text part that happens to carry a `text` key must not leak into
        // the joined text — only `type == "text"` parts contribute.
        let json = r#"{"model":"m","messages":[{"role":"user","content":[
            {"type":"text","text":"keep"},
            {"type":"image_url","text":"drop","image_url":{"url":"data:a"}}
        ]}]}"#;
        let req: ChatCompletionRequest = serde_json::from_str(json).unwrap();
        assert_eq!(req.first_text("user"), "keep");
    }

    #[test]
    fn media_url_carriers_borrow_the_inline_payload() {
        // The guarantee that motivates this crate: the image_url/video_url URL —
        // where a ~512 MB inline base64 payload lives — must borrow from the
        // input buffer, never be copied. Those carriers are plain `Cow<str>`
        // precisely so serde's derive borrows them (`Content::Text` borrowing is
        // covered separately via the hand-written visitor).
        //
        // This is a footgun guard, not just documentation: serde's derive does
        // *not* borrow through `Option<Cow<str>>` (small fields like `part.text`
        // and `detail` are owned copies, which is fine — they're tiny and
        // `text()` copies anyway). If `url` were ever changed to an
        // `Option<Cow>`, serde would silently start copying the whole payload
        // and this test would fail.
        let json = r#"{"model":"m","messages":[{"role":"user","content":[
            {"type":"image_url","image_url":{"url":"data:image/png;base64,AAAA"}},
            {"type":"video_url","video_url":{"url":"data:video/mp4;base64,BBBB"}}
        ]}]}"#;
        let req: ChatCompletionRequest = serde_json::from_str(json).unwrap();
        let Content::Parts(parts) = &req.messages[0].content else {
            panic!("expected parts");
        };
        let image_url = &parts[0].image_url.as_ref().expect("image_url carrier").url;
        assert!(
            matches!(image_url, Cow::Borrowed(_)),
            "image_url.url must borrow the inline payload, not copy it"
        );
        let video_url = &parts[1].video_url.as_ref().expect("video_url carrier").url;
        assert!(
            matches!(video_url, Cow::Borrowed(_)),
            "video_url.url must borrow the inline payload, not copy it"
        );
    }
}
