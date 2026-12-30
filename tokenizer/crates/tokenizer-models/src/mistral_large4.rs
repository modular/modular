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
//! Chat encoder for Mistral Large 4: the checkpoint chat template, rendered
//! with minijinja and encoded with the compiled tekken tables.
//!
//! The template is the framing: BOS, [SYSTEM_PROMPT] and [INST] turns, an
//! always-emitted [MODEL_SETTINGS] block, [THINK] reasoning, and
//! [TOOL_CALLS]/[TOOL_RESULTS]. Two things are the family contract rather than
//! the template, both following the mistral_common InstructTokenizerV15 the
//! reference engines serve with:
//!
//! * tool-call `arguments` are re-serialized the way mistral_common does: a
//!   valid JSON string is parsed and re-dumped, a malformed one becomes a JSON
//!   quoted string, and `null` or empty becomes `{}` (the wire layer already
//!   decodes arguments, so this is only the malformed-string re-quote, done at
//!   render time so the request hash stays the wire view). The template would
//!   render a malformed string verbatim instead.
//! * `response_format` reaches the template as-is, so a `json_schema`
//!   request spells the schema into [MODEL_SETTINGS] the way the template
//!   does; the reasoning_effort kwarg arrives already resolved by the
//!   family contract (default high).
//!
//! The template itself ignores `add_generation_prompt`, exactly as
//! mistral_common does: a conversation ends at the last [INST] or [TOOL_RESULTS]
//! close, and the model continues from there.

use minijinja::Environment;
use serde::Serialize;
use serde_json::{Map as JsonMap, Value as JsonValue};
use tokenizer_core::{
    DecodeResult, SegmentCache,
    families::mistral_large4::{MISTRAL_LARGE4, mistral_large4},
    reasoning::ReasoningSpec,
};

pub use crate::chat_message::Message;
use crate::{
    EncoderError,
    cache::Config,
    engine::TextDecode,
    raw::RawMessage,
    whole_prompt::{RenderBuf, WholePromptEncoder, WholePromptFraming},
};

/// The template label the family spec ships.
pub(crate) const LABEL: &str = "mistral-large4";

/// The bos/eos spellings the template reads; `tokenizer_config.json` fixes
/// them and the blob fixes their ids (1 and 2).
const BOS_TOKEN: &str = "<s>";
const EOS_TOKEN: &str = "</s>";

fn build_env() -> Environment<'static> {
    // The reference environment carries `raise_exception`, the transformers
    // `tojson` (`json.dumps(ensure_ascii=False)`, the spacing both HF and
    // mistral_common spell tools with) and the pycompat `.get` the template
    // reads `response_format` through. No `strftime_now`: this template never
    // prints a date.
    crate::universal::reference_environment()
}

#[derive(Serialize)]
struct RenderCtx<'a> {
    #[serde(flatten, serialize_with = "crate::template_json::map")]
    kwargs: &'a JsonMap<String, JsonValue>,
    // TemplateJson, so numbers survive the trip into minijinja (see its docs:
    // a raw Value prints as `$serde_json::private::Number` otherwise).
    #[serde(serialize_with = "crate::template_json::slice")]
    messages: &'a [JsonValue],
    #[serde(serialize_with = "crate::template_json::opt_slice")]
    tools: Option<&'a [JsonValue]>,
    add_generation_prompt: bool,
    bos_token: &'a str,
    eos_token: &'a str,
}

/// One message as the template reads it: the owned `Message` re-serialized,
/// with tool-call arguments re-quoted the way mistral_common would dump them.
fn render_message(message: &Message) -> JsonValue {
    let mut value = serde_json::to_value(message).expect("a Message serializes");
    let Some(tool_calls) = value
        .get_mut("tool_calls")
        .and_then(JsonValue::as_array_mut)
    else {
        return value;
    };
    for call in tool_calls {
        let Some(function) = call.get_mut("function") else {
            continue;
        };
        if let Some(arguments) = function.get_mut("arguments") {
            // The wire layer already decoded a valid JSON string to its value;
            // what is left is the string it could not parse, which
            // mistral_common would pass through `json.dumps` as a quoted
            // string rather than splice raw into the prompt.
            if let Some(text) = arguments.as_str().map(str::to_owned) {
                *arguments = JsonValue::String(serde_json::to_string(&text).expect("a str quotes"));
            }
        }
    }
    value
}

pub struct MistralLarge4Framing {
    env: Environment<'static>,
    segments: SegmentCache,
    render_buf: RenderBuf,
    caching: bool,
}

impl WholePromptFraming for MistralLarge4Framing {
    fn reasoning(&self) -> Option<ReasoningSpec> {
        Some(MISTRAL_LARGE4.reasoning_for(LABEL))
    }

    const FAMILY: &'static str = "mistral-large4";
    type Msg = Message;

    fn build_messages(&self, raw: &[RawMessage<'_>]) -> Vec<Message> {
        crate::raw::to_chat_messages(raw)
    }

    fn render_and_encode(
        &mut self,
        messages: &[Message],
        tools: Option<&[JsonValue]>,
        add_generation_prompt: bool,
        kwargs: Option<&JsonMap<String, JsonValue>>,
        out: &mut Vec<u32>,
    ) -> Result<(), i32> {
        let empty_kwargs = JsonMap::new();
        let rendered: Vec<JsonValue> = messages.iter().map(render_message).collect();
        let ctx = RenderCtx {
            kwargs: kwargs.unwrap_or(&empty_kwargs),
            messages: &rendered,
            tools: tools.filter(|t| !t.is_empty()),
            add_generation_prompt,
            bos_token: BOS_TOKEN,
            eos_token: EOS_TOKEN,
        };
        let tmpl = self
            .env
            .get_template("chat")
            .map_err(|_| EncoderError::EncodeFailed.to_code())?;
        self.render_buf
            .render(|buf| tmpl.render_captured_to(ctx, buf))
            .map_err(|e| EncoderError::from_render(&e).to_code())?;
        let rendered = self
            .render_buf
            .as_str()
            .map_err(|_| EncoderError::EncodeFailed.to_code())?;
        if self.caching {
            mistral_large4().encode_segments_cached(rendered, &mut self.segments, out);
        } else {
            out.extend_from_slice(&mistral_large4().encode(rendered, None));
        }
        Ok(())
    }

    fn decode_raw(&self, tokens: &[u32], skip_special_tokens: bool) -> Option<Vec<u8>> {
        mistral_large4().decode_raw(tokens, skip_special_tokens)
    }

    fn decode_result(&self, tokens: &[u32], skip_special_tokens: bool) -> DecodeResult {
        mistral_large4().decode_result(tokens, skip_special_tokens)
    }
}

/// Chat encoder for Mistral Large 4. Not thread-safe per instance; callers
/// pool.
pub type MistralLarge4 = WholePromptEncoder<MistralLarge4Framing>;

impl WholePromptEncoder<MistralLarge4Framing> {
    /// The encoder rendering `template`, the checkpoint's own.
    ///
    /// # Errors
    ///
    /// A template that does not compile.
    pub fn new(template: &str, config: Config) -> Result<Self, String> {
        let mut env = build_env();
        env.add_template_owned("chat", template.to_owned())
            .map_err(|error| format!("the Mistral Large 4 chat template: {error}"))?;
        Ok(WholePromptEncoder::from_framing(
            MistralLarge4Framing {
                env,
                segments: SegmentCache::new(mistral_large4()),
                render_buf: RenderBuf::new(),
                caching: config.enable_cache,
            },
            config,
        ))
    }
}

/// The encoder rendering the vendored template, for tests.
#[cfg(test)]
pub(crate) fn vendored(config: Config) -> MistralLarge4 {
    let template = crate::testing::vendored_template(&MISTRAL_LARGE4, LABEL);
    MistralLarge4::new(template, config).expect("the Mistral Large 4 template compiles")
}

#[cfg(test)]
#[path = "mistral_large4_chat_tests.rs"]
mod chat_template_tests;
