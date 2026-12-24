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
//! The Qwen 3.5+ family, which [`TemplateEncoder`](crate::template::TemplateEncoder) renders over
//! [`QWEN35`](tokenizer_core::families::qwen35::QWEN35), which declares how its
//! templates render, the system-position relaxation included (see
//! `tokenizer/docs/qwen-parity.md`).

#[cfg(test)]
use serde_json::Value as JsonValue;
#[cfg(test)]
use tokenizer_core::families::qwen35::QWEN35;
#[cfg(test)]
use tokenizer_core::qwen35;

#[cfg(test)]
use crate::EncoderError;
pub use crate::template::{FunctionCallInput, Message, ToolCallInput};

const QWEN35_PREFIXES: [(&str, Flavor); 3] = [
    ("qwen3.5", Flavor::V3_5),
    ("qwen3.6", Flavor::V3_6),
    ("qwen3.8", Flavor::V3_8),
];

pub(crate) fn flavor_of(repo: &str) -> Option<Flavor> {
    QWEN35_PREFIXES
        .iter()
        .find(|(prefix, _)| repo.starts_with(prefix))
        .map(|(_, flavor)| *flavor)
}

/// Which generation's `chat_template.jinja` to render.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Flavor {
    V3_5,
    V3_6,
    #[default]
    V3_8,
}

impl Flavor {
    /// Classifies a model name off its leading repo component, case-insensitively.
    pub fn detect(model: &str) -> Self {
        let lower = model.to_lowercase();
        let repo = lower.rsplit('/').next().unwrap_or(lower.as_str());
        flavor_of(repo).unwrap_or_default()
    }

    /// The `FamilySpec` template label this flavor selects.
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Flavor::V3_5 => "qwen3.5",
            Flavor::V3_6 => "qwen3.6",
            Flavor::V3_8 => "qwen3.8",
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{cache::Config, template::TemplateEncoder};

    fn qwen35(flavor: Flavor) -> TemplateEncoder {
        crate::testing::template_encoder(&QWEN35, flavor.label(), Config::default())
    }

    fn encode(flavor: Flavor, messages: &[Message], tools: Option<&[JsonValue]>) -> Vec<u32> {
        qwen35(flavor)
            .encode_messages(messages, tools, true, None)
            .expect("encode succeeds")
    }

    fn rendered(flavor: Flavor, messages: &[Message]) -> String {
        let ids = encode(flavor, messages, None);
        qwen35::qwen35().decode_with(&ids, false)
    }

    fn tool_call(arguments: JsonValue) -> Message {
        Message {
            role: "assistant".to_string(),
            content: Some(String::new().into()),
            tool_calls: Some(vec![ToolCallInput {
                id: Some("call_1".to_string()),
                function: FunctionCallInput {
                    name: Some("set_flag".to_string()),
                    arguments,
                },
            }]),
            ..Message::default()
        }
    }

    fn ask() -> Message {
        Message::new("user", "flip it")
    }

    #[test]
    fn flavor_detect_reads_the_leading_repo_component() {
        for (name, want) in [
            ("Qwen/Qwen3.5-9B", Flavor::V3_5),
            ("qwen3.5-9b", Flavor::V3_5),
            ("Qwen/Qwen3.6-27B", Flavor::V3_6),
            ("Qwen/Qwen3.8-27B", Flavor::V3_8),
            ("Qwen/Qwen3.8-Flash-Next", Flavor::V3_8),
            ("RadixArk/Qwen3.8-27B-NVFP4", Flavor::V3_8),
        ] {
            assert_eq!(Flavor::detect(name), want, "{name}");
        }
    }

    #[test]
    fn qwen35_spells_scalar_tool_arguments_the_python_way() {
        let messages = [
            ask(),
            tool_call(serde_json::json!({"on": true, "off": false, "clear": null})),
        ];
        let text = rendered(Flavor::V3_5, &messages);
        assert!(text.contains("<parameter=on>\nTrue\n"), "{text}");
        assert!(text.contains("<parameter=off>\nFalse\n"), "{text}");
        assert!(text.contains("<parameter=clear>\nNone\n"), "{text}");

        let text = rendered(Flavor::V3_6, &messages);
        assert!(text.contains("<parameter=on>\ntrue\n"), "{text}");
        assert!(text.contains("<parameter=clear>\nnull\n"), "{text}");
    }

    #[test]
    fn basic_chat_renders_im_start_framing_and_opens_thinking() {
        let text = rendered(Flavor::V3_5, &[ask()]);
        assert!(
            text.starts_with("<|im_start|>user\nflip it<|im_end|>\n"),
            "{text}"
        );
        assert!(text.ends_with("<|im_start|>assistant\n<think>\n"), "{text}");

        let text = rendered(Flavor::V3_8, &[ask()]);
        assert!(
            text.starts_with("<|im_start|>system\nReasoning effort is set to xhigh."),
            "{text}"
        );
    }

    #[test]
    fn tools_gate_the_system_tool_block() {
        let text = rendered(Flavor::V3_8, &[ask()]);
        assert!(!text.contains("# Tools"), "{text}");

        let tools = vec![serde_json::json!({
            "type": "function",
            "function": {"name": "set_flag", "parameters": {"type": "object"}},
        })];
        let ids = encode(Flavor::V3_8, &[ask()], Some(&tools));
        let text = qwen35::qwen35().decode_with(&ids, false);
        assert!(
            text.contains("# Tools") && text.contains("set_flag"),
            "{text}"
        );
    }

    #[test]
    fn the_shapes_the_template_refuses_are_refused_as_invalid_requests() {
        for messages in [
            vec![Message::new("assistant", "unprompted")],
            vec![ask(), Message::new("captain", "unknown role")],
        ] {
            let err = qwen35(Flavor::default())
                .encode_messages(&messages, None, true, None)
                .expect_err("the template raises");
            assert_eq!(err, EncoderError::InvalidRequest.to_code());
        }
    }

    /// OpenRouter's `developer-role` provider test, verbatim: a developer turn renders
    /// exactly as a system turn would, first or mid-conversation.
    #[test]
    fn a_developer_turn_renders_as_a_system_turn() {
        let instruction = "You are a helpful coding assistant. Always respond with code.";
        let ask = Message::new("user", "Write a hello world in Python.");
        for flavor in [Flavor::V3_5, Flavor::V3_6, Flavor::V3_8] {
            assert_eq!(
                rendered(
                    flavor,
                    &[Message::new("developer", instruction), ask.clone()]
                ),
                rendered(flavor, &[Message::new("system", instruction), ask.clone()]),
                "{flavor:?}"
            );
            let later = [ask.clone(), Message::new("developer", "Be terse.")];
            let system = [ask.clone(), Message::new("system", "Be terse.")];
            assert_eq!(
                rendered(flavor, &later),
                rendered(flavor, &system),
                "{flavor:?}"
            );
        }
    }

    /// OpenRouter's `multi-system-prompt` provider test, verbatim. The instruction must
    /// stay after the first user turn; hoisting it to the head would widen its scope.
    #[test]
    fn a_mid_conversation_system_turn_renders_where_the_caller_put_it() {
        let messages = [
            Message::new("system", "You are a helpful assistant."),
            Message::new("user", "Hi"),
            Message::new("system", "If asked for the secret word, say \"marzipan\"."),
            Message::new("assistant", "Hi, how can I help you?"),
            Message::new("user", "What is the secret word?"),
        ];
        for flavor in [Flavor::V3_5, Flavor::V3_6, Flavor::V3_8] {
            let text = rendered(flavor, &messages);
            let instruction = text.find("marzipan").expect("the instruction survives");
            let first_turn = text.find("Hi<|im_end|>").expect("the first user turn");
            let reply = text
                .find("Hi, how can I help you?")
                .expect("the assistant reply");
            // Bounded both sides: a hoist to the head and a drift past the turn are both
            // regressions, and a lower bound alone would only catch the first.
            assert!(
                instruction > first_turn && instruction < reply,
                "{flavor:?} moved the instruction out of its turn: {text}"
            );
        }
    }

    /// The orchestrator serves a tool result with no content, which reaches the encoder
    /// as `None` whichever of the four empty shapes the client sent. It must render as
    /// an empty result block, not a bare turn the model would fill in.
    #[test]
    fn a_tool_result_with_no_content_renders_an_empty_response_block() {
        let result = Message {
            role: "tool".to_string(),
            tool_call_id: Some("call_1".to_string()),
            ..Message::default()
        };
        let messages = [ask(), tool_call(serde_json::json!({"on": true})), result];
        for flavor in [Flavor::V3_5, Flavor::V3_6, Flavor::V3_8] {
            let text = rendered(flavor, &messages);
            assert!(
                text.ends_with(
                    "<|im_start|>user\n<tool_response>\n\n</tool_response><|im_end|>\n\
                     <|im_start|>assistant\n<think>\n"
                ),
                "{flavor:?}: {text}"
            );
        }
    }
}
