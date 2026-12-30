//===----------------------------------------------------------------------===//
// Copyright (c) 2026, Modular Inc. All rights reserved.
//
// Licensed under the Apache License v2.0 with LLVM Exceptions:
// https://llvm.org/LICENSE.txt
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//===----------------------------------------------------------------------===//
//! The metadata packet a model worker streams beside its token batches.

use crate::{CascadeValueType, Fields};

const TYPE: &str = "metadata";

/// Facts about a request that a model worker reports beside its tokens, as
/// the Python `GenAIStreamMetadata` it validates into. A field is `None`
/// when the worker did not measure it.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct StreamMetadata {
    pub(crate) cached_prompt_tokens: Option<usize>,
    pub(crate) finish_reason: Option<FinishReason>,
}

/// Why the model stopped generating, as OpenAI's `finish_reason` names it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum FinishReason {
    Stop,
    Length,
}

impl FinishReason {
    fn label(self) -> &'static str {
        match self {
            Self::Stop => "stop",
            Self::Length => "length",
        }
    }
}

impl StreamMetadata {
    /// The packet `value` holds, or `None` when `value` is something else,
    /// such as a token batch.
    pub(crate) fn from_value(value: &CascadeValueType) -> Option<Self> {
        let CascadeValueType::Dict(fields) = value else {
            return None;
        };
        if !matches!(fields.get("type"), Some(CascadeValueType::Str(kind)) if kind == TYPE) {
            return None;
        }
        let cached_prompt_tokens = match fields.get("cached_prompt_tokens") {
            Some(CascadeValueType::Int(count)) => usize::try_from(*count).ok(),
            _ => None,
        };
        let finish_reason = match fields.get("finish_reason") {
            Some(CascadeValueType::Str(label)) => [FinishReason::Stop, FinishReason::Length]
                .into_iter()
                .find(|reason| reason.label() == label),
            _ => None,
        };
        Some(Self {
            cached_prompt_tokens,
            finish_reason,
        })
    }
}

impl From<StreamMetadata> for CascadeValueType {
    fn from(metadata: StreamMetadata) -> Self {
        let count = metadata.cached_prompt_tokens.map_or(CascadeValueType::None, |count| {
            CascadeValueType::Int(i64::try_from(count).unwrap_or(i64::MAX))
        });
        let finish_reason = metadata
            .finish_reason
            .map_or(CascadeValueType::None, |reason| {
                CascadeValueType::Str(reason.label().to_owned())
            });
        CascadeValueType::Dict(Fields::from([
            ("type".to_owned(), CascadeValueType::Str(TYPE.to_owned())),
            ("cached_prompt_tokens".to_owned(), count),
            ("finish_reason".to_owned(), finish_reason),
        ]))
    }
}
