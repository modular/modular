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
//! The owned chat message the wire view builds, before a family's own message type.
//!
//! Template families read `tool_calls` only through `message.get(...)` or a truthiness
//! guard, so the always-present key is unobservable to them. `universal::Message` stays
//! separate: it omits `tool_calls` when empty, which gpt-oss gates on, and requires `type`.
//!
//! The content is text by default; a [`Content`](crate::universal::Content) content keeps
//! the parts.

use std::{
    borrow::Cow,
    hash::{Hash, Hasher},
};

use serde::{Deserialize, Serialize};
use serde_json::Value as JsonValue;

use crate::{raw::RawMessage, whole_prompt::HashRequestMsg};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Message<C = String> {
    pub role: String,
    /// Absent reads as `None` without `#[serde(default)]`, which would bound `C: Default`.
    pub content: Option<C>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    pub tool_calls: Option<Vec<ToolCallInput>>,
}

impl<C> Default for Message<C> {
    fn default() -> Self {
        Self {
            role: String::new(),
            content: None,
            name: None,
            reasoning_content: None,
            tool_call_id: None,
            tool_calls: None,
        }
    }
}

impl<C: From<String>> Message<C> {
    pub fn new(role: impl Into<String>, content: impl Into<String>) -> Self {
        Self {
            role: role.into(),
            content: Some(C::from(content.into())),
            ..Self::default()
        }
    }
}

/// A [`Message`]'s content, keyed as the borrowed [`RawMessage`] keys it.
pub trait MessageContent: Sized {
    /// The content of `raw` as the family's template receives it.
    fn from_message(raw: &RawMessage<'_>) -> Option<Self>;

    /// The text the cache key hashes.
    fn text(&self) -> Option<Cow<'_, str>>;

    /// The part layout hashed after the other fields, which text has none of.
    fn hash_layout<H: Hasher>(&self, _h: &mut H) {}
}

/// A family that renders no parts sees a parts message as its text.
impl MessageContent for String {
    fn from_message(raw: &RawMessage<'_>) -> Option<Self> {
        raw.text().map(Cow::into_owned)
    }

    fn text(&self) -> Option<Cow<'_, str>> {
        Some(Cow::Borrowed(self))
    }
}

impl<C: MessageContent> HashRequestMsg for Message<C> {
    fn hash_fields<H: Hasher>(&self, h: &mut H) {
        self.role.hash(h);
        self.content.as_ref().and_then(C::text).hash(h);
        self.name.hash(h);
        self.reasoning_content.hash(h);
        self.tool_call_id.hash(h);
        hash_tool_calls(h, &self.tool_calls);
        if let Some(content) = &self.content {
            content.hash_layout(h);
        }
    }
}

pub(crate) fn hash_tool_calls<H: Hasher>(h: &mut H, tool_calls: &Option<Vec<ToolCallInput>>) {
    match tool_calls {
        None => 0u8.hash(h),
        Some(tcs) => {
            1u8.hash(h);
            tcs.len().hash(h);
            for tc in tcs {
                crate::raw::hash_tool_call(
                    h,
                    tc.id.as_deref(),
                    tc.function.name.as_deref(),
                    &tc.function.arguments,
                );
            }
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolCallInput {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    pub function: FunctionCallInput,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FunctionCallInput {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    /// A mapping, which both templates `raise_exception` without. OpenAI sends a JSON-encoded
    /// *string*, decoded by `crate::raw::deserialize_tool_arguments` so the serde paths
    /// match the borrowed API. An invalid string is kept verbatim, surfacing the client's error in the
    /// template.
    #[serde(
        default = "crate::raw::empty_tool_arguments",
        deserialize_with = "crate::raw::deserialize_tool_arguments",
        serialize_with = "crate::template_json::value"
    )]
    pub arguments: JsonValue,
}
