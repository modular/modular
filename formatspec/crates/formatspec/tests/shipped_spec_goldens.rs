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

//! Pins what every shipped spec plans and parses, so a change made for one
//! model cannot move another model's surface unnoticed.
//!
//! For each document in [`formatspec::specs::ALL`], `testdata/shipped_spec_goldens.json`
//! records the parser seed and what the plan drops, guards or relaxes for a
//! fixed set of requests, and the reasoning, content and calls the parser reads
//! from a small canned corpus. A change that alters a recorded row fails here
//! with the row that moved. Every planned grammar payload must also serialize to
//! the wire.
//!
//! The corpus is parsed twice, whole and one character at a time, and the two
//! readings must agree before anything is compared or blessed, so a streaming
//! divergence cannot be recorded as the expected answer.
//!
//! A deliberate change regenerates the file:
//!
//! ```bash
//! FORMATSPEC_BLESS_GOLDENS=1 cargo test -p formatspec --test shipped_spec_goldens
//! ```
//!
//! Each spec is a separate top-level entry and each request or case a single
//! line, so a review sees exactly which rows a change moved, and a new spec
//! shows up as added lines only.

use formatspec::{
    ConstraintRequest, Constraints, DroppedConstraint, GuardedParameter, PromptContext,
    PromptOrigin, ReasoningIntent, Relaxation, RelaxedSchema, ToolChoice,
    events::{Event, Piece, testing::run},
    marker_ids, parser_for, spec_from_json, specs,
    testing::plan_holding_schemas,
};
use formatspec_wire::TokenId;
use serde_json::{Map, Value, json};

const GOLDENS: &str = include_str!("../testdata/shipped_spec_goldens.json");
const BLESS: &str = "FORMATSPEC_BLESS_GOLDENS";

/// The tools every request with tools offers: a flat one with an enum and an
/// integer, and one with a nested object, an array of objects and a boolean.
const TOOLS: &str = r#"[
  {"type":"function","function":{"name":"get_weather","parameters":{"type":"object",
    "properties":{"city":{"type":"string"},"days":{"type":"integer"},
      "units":{"type":"string","enum":["c","f"]}},
    "required":["city"]}}},
  {"type":"function","function":{"name":"create_order","parameters":{"type":"object",
    "properties":{"user_id":{"type":"integer"},"urgent":{"type":"boolean"},
      "items":{"type":"array","items":{"type":"object",
        "properties":{"sku":{"type":"string"},"qty":{"type":"integer"}}}},
      "shipping":{"type":"object","properties":{"city":{"type":"string"},"zip":{"type":"integer"}}}},
    "required":["user_id"]}}}
]"#;

const ANSWER_SCHEMA: &str =
    r#"{"type":"object","properties":{"answer":{"type":"string"}},"required":["answer"]}"#;

/// A tool whose one string argument carries both length bounds, declared
/// `strict` so a drop is a constraint the request asked for. Which of the two
/// keywords a surface keeps is a property of that surface -- a bare value a
/// token closes keeps both, a bare value bytes close keeps only the maximum,
/// and a quoted JSON value that must admit escapes keeps neither -- and no
/// other request here carries a length bound at all, so without this one a
/// change to those rules moves no recorded row.
const BOUNDED_TOOL: &str = r#"[
  {"type":"function","function":{"name":"get_weather","strict":true,"parameters":{"type":"object",
    "properties":{"city":{"type":"string","minLength":2,"maxLength":40}},
    "required":["city"]}}}
]"#;

/// A strict tool with keys, which a surface holds to its schema.
const STRICT_KEYED_TOOL: &str = r#"[
  {"type":"function","function":{"name":"get_weather","strict":true,"parameters":{"type":"object",
    "properties":{"city":{"type":"string"},"days":{"type":"integer"}},
    "required":["city"]}}}
]"#;

/// A strict tool with no keys that takes no others: a call is its name alone.
const STRICT_CLOSED_KEYLESS_TOOL: &str = r#"[
  {"type":"function","function":{"name":"get_weather","strict":true,"parameters":{"type":"object",
    "additionalProperties":false}}}
]"#;

#[derive(Clone, Copy)]
enum Choice {
    Auto,
    Required,
    Named,
    None,
}

/// One planned request. A named choice names `get_weather`.
#[derive(Clone, Copy)]
struct Request {
    name: &'static str,
    tools: bool,
    /// The tools this request offers; [`TOOLS`] unless it is asking about a
    /// schema only one request needs.
    tools_json: &'static str,
    choice: Choice,
    response_schema: Option<&'static str>,
    parallel: bool,
    intent: ReasoningIntent,
    /// The one spec key this request is recorded for, when it asks about a
    /// surface only that spec has; `None` for every spec.
    only: Option<&'static str>,
}

/// An `auto` request over [`TOOLS`] with parallel calls allowed.
const fn auto(name: &'static str, intent: ReasoningIntent) -> Request {
    Request {
        name,
        tools: true,
        tools_json: TOOLS,
        choice: Choice::Auto,
        response_schema: None,
        parallel: true,
        intent,
        only: None,
    }
}

const fn no_tools(name: &'static str, intent: ReasoningIntent) -> Request {
    Request {
        tools: false,
        ..auto(name, intent)
    }
}

const fn choice(name: &'static str, choice: Choice, intent: ReasoningIntent) -> Request {
    Request {
        choice,
        ..auto(name, intent)
    }
}

const REQUESTS: &[Request] = &[
    no_tools("no_tools", ReasoningIntent::Unspecified),
    no_tools("no_tools_reasoning_on", ReasoningIntent::On),
    auto("auto", ReasoningIntent::Unspecified),
    auto("auto_reasoning_on", ReasoningIntent::On),
    auto("auto_reasoning_off", ReasoningIntent::Off),
    auto("auto_reasoning_adaptive", ReasoningIntent::Adaptive),
    Request {
        parallel: false,
        ..auto("auto_serial", ReasoningIntent::Unspecified)
    },
    choice("required", Choice::Required, ReasoningIntent::Unspecified),
    choice(
        "required_reasoning_on",
        Choice::Required,
        ReasoningIntent::On,
    ),
    choice("named", Choice::Named, ReasoningIntent::Unspecified),
    choice("choice_none", Choice::None, ReasoningIntent::Unspecified),
    Request {
        response_schema: Some(ANSWER_SCHEMA),
        ..no_tools("response_schema", ReasoningIntent::Unspecified)
    },
    Request {
        response_schema: Some(ANSWER_SCHEMA),
        ..auto("auto_and_response_schema", ReasoningIntent::Unspecified)
    },
    Request {
        tools_json: BOUNDED_TOOL,
        ..auto("bounded_value", ReasoningIntent::Unspecified)
    },
    // Hy4's `hy_v4_xml` style serves a strict tool with keys, and under a
    // forced choice any tool with keys; a closed keyless one takes its name
    // alone.
    Request {
        tools_json: STRICT_KEYED_TOOL,
        only: Some("hy_v4"),
        ..choice("strict_keyed", Choice::Required, ReasoningIntent::Off)
    },
    Request {
        tools_json: STRICT_CLOSED_KEYLESS_TOOL,
        only: Some("hy_v4"),
        ..choice(
            "strict_closed_keyless",
            Choice::Required,
            ReasoningIntent::Off,
        )
    },
];

/// One canned generation: `(name, reasoning intent, generated text)`. Marker
/// spellings in the text stand for their token where the spec delivers that
/// marker by id.
type Case = (&'static str, ReasoningIntent, &'static str);

const GEMMA4_CASES: &[Case] = &[
    ("content", ReasoningIntent::Off, "The answer is 4."),
    (
        "reasoning_then_content",
        ReasoningIntent::On,
        "Add them.<channel|>2 + 2 = 4.",
    ),
    (
        "model_opens_reasoning",
        ReasoningIntent::Off,
        "<|channel>thought\nAdd them.<channel|>2 + 2 = 4.",
    ),
    (
        "single_call",
        ReasoningIntent::Off,
        r#"<|tool_call>call:get_weather{city:<|"|>Paris<|"|>,days:3}<tool_call|>"#,
    ),
    (
        "parallel_calls",
        ReasoningIntent::Off,
        r#"<|tool_call>call:get_weather{city:<|"|>Paris<|"|>}<tool_call|><|tool_call>call:get_weather{city:<|"|>Rome<|"|>,units:<|"|>c<|"|>}<tool_call|>"#,
    ),
    (
        "content_then_call",
        ReasoningIntent::Off,
        r#"Checking.<|tool_call>call:get_weather{city:<|"|>Paris<|"|>}<tool_call|>"#,
    ),
    (
        "nested_values",
        ReasoningIntent::Off,
        r#"<|tool_call>call:create_order{user_id:7,urgent:true,items:[{sku:<|"|>a1<|"|>,qty:2}],shipping:{city:<|"|>Rome<|"|>,zip:100}}<tool_call|>"#,
    ),
    (
        "reasoning_then_call",
        ReasoningIntent::On,
        r#"Need the weather.<channel|><|tool_call>call:get_weather{city:<|"|>Paris<|"|>}<tool_call|>"#,
    ),
    (
        "truncated_call",
        ReasoningIntent::Off,
        r#"<|tool_call>call:get_weather{city:<|"|>Par"#,
    ),
    ("terminated", ReasoningIntent::Off, "Done.<turn|>"),
];

/// Nemotron-3.5-Lightning closes reasoning with `</think>\n` before a call,
/// one newline rather than Qwen's blank line, and with a bare `</think>` before
/// an answer. `reasoning_newlines_then_call` checks that extra newlines before
/// a call parse as content.
const NEMOTRON_3_5_CASES: &[Case] = &[
    ("content", ReasoningIntent::Off, "The answer is 4."),
    (
        "reasoning_then_content",
        ReasoningIntent::On,
        "Add them.</think>\n2 + 2 = 4.",
    ),
    (
        "reasoning_then_content_no_newline",
        ReasoningIntent::On,
        "Add them.</think>2 + 2 = 4.",
    ),
    (
        "single_call",
        ReasoningIntent::Off,
        "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n<parameter=days>\n3\n</parameter>\n</function>\n</tool_call>",
    ),
    (
        "parallel_calls",
        ReasoningIntent::Off,
        "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>\n<tool_call>\n<function=get_weather>\n<parameter=city>\nRome\n</parameter>\n<parameter=units>\nc\n</parameter>\n</function>\n</tool_call>",
    ),
    (
        "content_then_call",
        ReasoningIntent::Off,
        "Checking.\n\n<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>",
    ),
    (
        "nested_values",
        ReasoningIntent::Off,
        "<tool_call>\n<function=create_order>\n<parameter=user_id>\n7\n</parameter>\n<parameter=urgent>\ntrue\n</parameter>\n<parameter=items>\n[{\"sku\": \"a1\", \"qty\": 2}]\n</parameter>\n<parameter=shipping>\n{\"city\": \"Rome\", \"zip\": 100}\n</parameter>\n</function>\n</tool_call>",
    ),
    (
        "reasoning_then_call",
        ReasoningIntent::On,
        "Need the weather.</think>\n<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>",
    ),
    (
        "reasoning_then_call_no_newline",
        ReasoningIntent::On,
        "Need the weather.</think><tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>",
    ),
    (
        "reasoning_newlines_then_call",
        ReasoningIntent::On,
        "Need the weather.</think>\n\n\n<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>",
    ),
    (
        "truncated_call",
        ReasoningIntent::Off,
        "<tool_call>\n<function=get_weather>\n<parameter=city>\nPar",
    ),
    ("terminated", ReasoningIntent::Off, "Done.<|im_end|>"),
];

const QWEN3_5_CASES: &[Case] = &[
    ("content", ReasoningIntent::Off, "The answer is 4."),
    (
        "reasoning_then_content",
        ReasoningIntent::On,
        "Add them.\n</think>\n\n2 + 2 = 4.",
    ),
    (
        "single_call",
        ReasoningIntent::Off,
        "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n<parameter=days>\n3\n</parameter>\n</function>\n</tool_call>",
    ),
    (
        "parallel_calls",
        ReasoningIntent::Off,
        "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>\n<tool_call>\n<function=get_weather>\n<parameter=city>\nRome\n</parameter>\n<parameter=units>\nc\n</parameter>\n</function>\n</tool_call>",
    ),
    (
        "content_then_call",
        ReasoningIntent::Off,
        "Checking.\n\n<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>",
    ),
    (
        "nested_values",
        ReasoningIntent::Off,
        "<tool_call>\n<function=create_order>\n<parameter=user_id>\n7\n</parameter>\n<parameter=urgent>\ntrue\n</parameter>\n<parameter=items>\n[{\"sku\": \"a1\", \"qty\": 2}]\n</parameter>\n<parameter=shipping>\n{\"city\": \"Rome\", \"zip\": 100}\n</parameter>\n</function>\n</tool_call>",
    ),
    (
        "reasoning_then_call",
        ReasoningIntent::On,
        "Need the weather.\n</think>\n\n<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>",
    ),
    (
        "truncated_call",
        ReasoningIntent::Off,
        "<tool_call>\n<function=get_weather>\n<parameter=city>\nPar",
    ),
    // `<|im_end|>` has no output id here, so it reaches the parser only as
    // text, which passes through as content by design. Serving never sends it:
    // the host stops on the EOS id. The row pins that pass-through.
    ("terminated", ReasoningIntent::Off, "Done.<|im_end|>"),
];

const QWEN3_VL_CASES: &[Case] = &[
    ("content", ReasoningIntent::Off, "The answer is 4."),
    (
        "single_call",
        ReasoningIntent::Off,
        "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\", \"days\": 3}}\n</tool_call>",
    ),
    (
        "parallel_calls",
        ReasoningIntent::Off,
        "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}\n</tool_call>\n<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Rome\", \"units\": \"c\"}}\n</tool_call>",
    ),
    (
        "content_then_call",
        ReasoningIntent::Off,
        "Checking.\n\n<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}\n</tool_call>",
    ),
    (
        "nested_values",
        ReasoningIntent::Off,
        "<tool_call>\n{\"name\": \"create_order\", \"arguments\": {\"user_id\": 7, \"urgent\": true, \"items\": [{\"sku\": \"a1\", \"qty\": 2}], \"shipping\": {\"city\": \"Rome\", \"zip\": 100}}}\n</tool_call>",
    ),
    (
        "truncated_call",
        ReasoningIntent::Off,
        "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Par",
    ),
    // `<|im_end|>` has no output id here, so it reaches the parser only as
    // text, which passes through as content by design. Serving never sends it:
    // the host stops on the EOS id. The row pins that pass-through.
    ("terminated", ReasoningIntent::Off, "Done.<|im_end|>"),
];

const MIMO_V2_CASES: &[Case] = &[
    ("content", ReasoningIntent::Off, "The answer is 4."),
    (
        "reasoning_then_content",
        ReasoningIntent::On,
        "<think>Add them.</think>2 + 2 = 4.",
    ),
    ("no_block_reasoning_on", ReasoningIntent::On, "2 + 2 = 4."),
    (
        "single_call",
        ReasoningIntent::Off,
        "<tool_call><function=get_weather><parameter=city>Paris</parameter><parameter=days>3</parameter></function></tool_call>",
    ),
    (
        "parallel_calls",
        ReasoningIntent::Off,
        "<tool_call><function=get_weather><parameter=city>Paris</parameter></function></tool_call><tool_call><function=get_weather><parameter=city>Rome</parameter><parameter=units>c</parameter></function></tool_call>",
    ),
    (
        "content_then_call",
        ReasoningIntent::Off,
        "Checking.<tool_call><function=get_weather><parameter=city>Paris</parameter></function></tool_call>",
    ),
    (
        "nested_values",
        ReasoningIntent::Off,
        "<tool_call><function=create_order><parameter=user_id>7</parameter><parameter=urgent>true</parameter><parameter=items>[{\"sku\":\"a1\",\"qty\":2}]</parameter><parameter=shipping>{\"city\":\"Rome\",\"zip\":100}</parameter></function></tool_call>",
    ),
    (
        "reasoning_then_call",
        ReasoningIntent::On,
        "<think>Need the weather.</think><tool_call><function=get_weather><parameter=city>Paris</parameter></function></tool_call>",
    ),
    (
        "truncated_call",
        ReasoningIntent::Off,
        "<tool_call><function=get_weather><parameter=city>Par",
    ),
    // As in Qwen 3.5: a text `<|im_end|>` passes through as content.
    ("terminated", ReasoningIntent::Off, "Done.<|im_end|>"),
];

const LFM3_CASES: &[Case] = &[
    ("content", ReasoningIntent::Off, "The answer is 4."),
    (
        "reasoning_then_content",
        ReasoningIntent::On,
        "Add them.</think>2 + 2 = 4.",
    ),
    (
        "single_call",
        ReasoningIntent::Off,
        "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n<parameter=days>\n3\n</parameter>\n</function>\n</tool_call>",
    ),
    (
        "parallel_calls",
        ReasoningIntent::Off,
        "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>\n\n<tool_call>\n<function=get_weather>\n<parameter=city>\nRome\n</parameter>\n<parameter=units>\nc\n</parameter>\n</function>\n</tool_call>",
    ),
    (
        "content_then_call",
        ReasoningIntent::Off,
        "Checking.<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>",
    ),
    (
        "nested_values",
        ReasoningIntent::Off,
        "<tool_call>\n<function=create_order>\n<parameter=user_id>\n7\n</parameter>\n<parameter=urgent>\ntrue\n</parameter>\n<parameter=items>\n[{\"sku\": \"a1\", \"qty\": 2}]\n</parameter>\n<parameter=shipping>\n{\"city\": \"Rome\", \"zip\": 100}\n</parameter>\n</function>\n</tool_call>",
    ),
    (
        "reasoning_then_call",
        ReasoningIntent::On,
        "Need the weather.</think><tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>",
    ),
    (
        "truncated_call",
        ReasoningIntent::Off,
        "<tool_call>\n<function=get_weather>\n<parameter=city>\nPar",
    ),
    ("terminated", ReasoningIntent::Off, "Done.<|im_end|>"),
];

/// A Beam call message to `$name`, closing the message before it.
macro_rules! beam_call {
    ($name:literal, $($params:expr),*) => {
        concat!(
            "<|end|><|start|>assistant to=",
            $name,
            "<|channel|>analysis <|constrain|>xml<|message|>",
            $($params,)*
        )
    };
}

/// One `rfl:parameter`, as the chat template renders it.
macro_rules! beam_param {
    ($key:literal, $value:literal) => {
        concat!(
            "<rfl:parameter name=\"",
            $key,
            "\">\n",
            $value,
            "\n</rfl:parameter>"
        )
    };
}

const BEAM_CASES: &[Case] = &[
    (
        "reasoning_then_content",
        ReasoningIntent::Unspecified,
        "<|channel|>analysis<|message|>Add them.<|end|><|start|>assistant<|channel|>final<|message|>2 + 2 = 4.<|return|>",
    ),
    (
        "no_answer_message",
        ReasoningIntent::Unspecified,
        "<|channel|>analysis<|message|>Add them. The answer is 4.<|return|>",
    ),
    (
        "single_call",
        ReasoningIntent::Unspecified,
        concat!(
            "<|channel|>analysis<|message|>Need the weather.",
            beam_call!(
                "get_weather",
                beam_param!("city", "Paris"),
                "\n",
                beam_param!("days", "3")
            ),
            "<|call|>"
        ),
    ),
    (
        "parallel_calls",
        ReasoningIntent::Unspecified,
        concat!(
            "<|channel|>analysis<|message|>Two cities.",
            beam_call!("get_weather", beam_param!("city", "Paris")),
            beam_call!(
                "get_weather",
                beam_param!("city", "Rome"),
                "\n",
                beam_param!("units", "c")
            ),
            "<|call|>"
        ),
    ),
    (
        "content_then_call",
        ReasoningIntent::Unspecified,
        concat!(
            "<|channel|>analysis<|message|>Check.<|end|><|start|>assistant<|channel|>final<|message|>Checking.",
            beam_call!("get_weather", beam_param!("city", "Paris")),
            "<|call|>"
        ),
    ),
    (
        "nested_values",
        ReasoningIntent::Unspecified,
        concat!(
            "<|channel|>analysis<|message|>Order.",
            beam_call!(
                "create_order",
                beam_param!("items", "[{\"sku\": \"a1\", \"qty\": 2}]"),
                "\n",
                beam_param!("shipping", "{\"city\": \"Rome\", \"zip\": 100}"),
                "\n",
                beam_param!("urgent", "true"),
                "\n",
                beam_param!("user_id", "7")
            ),
            "<|call|>"
        ),
    ),
    (
        "truncated_call",
        ReasoningIntent::Unspecified,
        concat!(
            "<|channel|>analysis<|message|>Weather.",
            beam_call!("get_weather", "<rfl:parameter name=\"city\">\nPar")
        ),
    ),
    (
        "end_inside_reasoning",
        ReasoningIntent::Unspecified,
        "<|channel|>analysis<|message|>a<|end|>b<|end|><|start|>assistant<|channel|>final<|message|>c<|return|>",
    ),
];

/// MiniMax-M3's namespace token, which leads every tag in its call section.
macro_rules! ns {
    () => {
        "]<]minimax[>["
    };
}

/// A tag with `body` inside, as the chat template renders a parameter.
macro_rules! element {
    ($name:literal, $($body:expr),+) => {
        concat!(ns!(), "<", $name, ">", $($body,)+ ns!(), "</", $name, ">")
    };
}

macro_rules! invoke {
    ($name:literal, $($body:expr),*) => {
        concat!(ns!(), "<invoke name=\"", $name, "\">", $($body,)* ns!(), "</invoke>\n")
    };
}

macro_rules! section {
    ($($invoke:expr),+) => {
        concat!(ns!(), "<tool_call>\n", $($invoke,)+ ns!(), "</tool_call>")
    };
}

/// A section holding one `get_weather` invoke with `city`.
macro_rules! m3_weather {
    ($city:literal) => {
        section!(invoke!("get_weather", element!("city", $city)))
    };
}

const MINIMAX_M3_CASES: &[Case] = &[
    ("content", ReasoningIntent::Off, "2 + 2 = 4."),
    (
        "reasoning_then_content",
        ReasoningIntent::On,
        "Add them.</mm:think>2 + 2 = 4.",
    ),
    (
        "adaptive_block_then_content",
        ReasoningIntent::Adaptive,
        "<mm:think>Add them.</mm:think>4",
    ),
    (
        "adaptive_leading_close",
        ReasoningIntent::Adaptive,
        "</mm:think>4",
    ),
    ("single_call", ReasoningIntent::Off, m3_weather!("Paris")),
    (
        "parallel_calls",
        ReasoningIntent::Off,
        section!(
            invoke!("get_weather", element!("city", "Paris")),
            invoke!(
                "get_weather",
                element!("city", "Rome"),
                element!("days", "3")
            )
        ),
    ),
    (
        "content_then_call",
        ReasoningIntent::Off,
        concat!("Checking.", m3_weather!("Paris")),
    ),
    (
        "nested_values",
        ReasoningIntent::Off,
        section!(invoke!(
            "create_order",
            element!("user_id", "7"),
            element!("urgent", "true"),
            element!(
                "items",
                element!("item", element!("sku", "a1"), element!("qty", "2"))
            ),
            element!("shipping", element!("city", "Rome"), element!("zip", "100"))
        )),
    ),
    (
        "reasoning_then_call",
        ReasoningIntent::On,
        concat!("Need the weather.</mm:think>", m3_weather!("Paris")),
    ),
    (
        "truncated_call",
        ReasoningIntent::Off,
        concat!(
            ns!(),
            "<tool_call>\n",
            ns!(),
            "<invoke name=\"get_weather\">",
            ns!(),
            "<city>Par"
        ),
    ),
    ("terminated", ReasoningIntent::Off, "Done.[e~["),
    // M4's document reads this as a call; M3's reads it as text.
    (
        "bare_section_opener",
        ReasoningIntent::Off,
        concat!(
            "<tool_call>\n",
            ns!(),
            "<invoke name=\"get_weather\">",
            ns!(),
            "<city>Paris",
            ns!(),
            "</city>",
            ns!(),
            "</invoke>\n",
            ns!(),
            "</tool_call>"
        ),
    ),
];

/// GLM-5.3's markers, spelled as the template writes them.
macro_rules! glm_call {
    () => {
        "<tool_call>"
    };
}

macro_rules! glm_arg {
    ($name:literal, $value:expr) => {
        concat!(
            "<arg_key>",
            $name,
            "</arg_key><arg_value>",
            $value,
            "</arg_value>"
        )
    };
}

macro_rules! glm_weather {
    ($city:literal) => {
        concat!(glm_call!(), "get_weather", glm_arg!("city", $city))
    };
}

const GLM5_3_CASES: &[Case] = &[
    ("content", ReasoningIntent::Off, "The answer is 4."),
    (
        "reasoning_then_content",
        ReasoningIntent::On,
        concat!("Add them.", "</think>", "2 + 2 = 4."),
    ),
    (
        "single_call",
        ReasoningIntent::Off,
        concat!(
            glm_weather!(r#""Paris""#),
            glm_arg!("days", "3"),
            "\n",
            "</tool_call>"
        ),
    ),
    (
        "parallel_calls",
        ReasoningIntent::Off,
        concat!(
            glm_weather!(r#""Paris""#),
            "\n",
            "</tool_call>",
            glm_weather!(r#""Rome""#),
            glm_arg!("units", r#""c""#),
            "\n",
            "</tool_call>",
        ),
    ),
    (
        "content_then_call",
        ReasoningIntent::Off,
        concat!(
            "Checking.",
            glm_weather!(r#""Paris""#),
            "\n",
            "</tool_call>"
        ),
    ),
    (
        "nested_values",
        ReasoningIntent::Off,
        concat!(
            glm_call!(),
            "create_order",
            glm_arg!("user_id", "7"),
            glm_arg!("urgent", "true"),
            glm_arg!("items", r#"[{"sku": "a1", "qty": 2}]"#),
            glm_arg!("shipping", r#"{"city": "Rome", "zip": 100}"#),
            "\n",
            "</tool_call>",
        ),
    ),
    (
        "reasoning_then_call",
        ReasoningIntent::On,
        concat!(
            "Need the weather.",
            "</think>",
            glm_weather!(r#""Paris""#),
            "\n",
            "</tool_call>",
        ),
    ),
    (
        "truncated_call",
        ReasoningIntent::Off,
        concat!(glm_call!(), "get_weather", glm_arg!("city", r#""Par"#)),
    ),
    (
        "terminated",
        ReasoningIntent::Off,
        concat!("Done.", "<|endoftext|>"),
    ),
];

/// Hy4-preview's markers, spelled as the template writes them.
macro_rules! hy4_arg {
    ($name:literal, $value:expr) => {
        concat!(
            "<arg_key:opensource>",
            $name,
            "</arg_key:opensource><arg_value:opensource>",
            $value,
            "</arg_value:opensource>"
        )
    };
}

macro_rules! hy4_calls {
    ($($call:expr),+ $(,)?) => {
        concat!("<tool_calls:opensource>", $("<tool_call:opensource>", $call, "</tool_call:opensource>",)+ "</tool_calls:opensource>")
    };
}

const HY_V4_CASES: &[Case] = &[
    ("content", ReasoningIntent::Off, "The answer is 4."),
    (
        "reasoning_then_content",
        ReasoningIntent::On,
        "Add them.</think:opensource>2 + 2 = 4.",
    ),
    (
        "single_call",
        ReasoningIntent::Off,
        hy4_calls!(concat!(
            "get_weather",
            hy4_arg!("city", "Paris"),
            hy4_arg!("days", "3")
        )),
    ),
    (
        "parallel_calls",
        ReasoningIntent::Off,
        hy4_calls!(
            concat!("get_weather", hy4_arg!("city", "Paris")),
            concat!(
                "get_weather",
                hy4_arg!("city", "Rome"),
                hy4_arg!("units", "c")
            ),
        ),
    ),
    (
        "content_then_call",
        ReasoningIntent::Off,
        concat!(
            "Checking.",
            hy4_calls!(concat!("get_weather", hy4_arg!("city", "Paris")))
        ),
    ),
    (
        "nested_values",
        ReasoningIntent::Off,
        hy4_calls!(concat!(
            "create_order",
            hy4_arg!("user_id", "7"),
            hy4_arg!("urgent", "true"),
            hy4_arg!("items", r#"[{"sku": "a1", "qty": 2}]"#),
            hy4_arg!("shipping", r#"{"city": "Rome", "zip": 100}"#),
        )),
    ),
    (
        "reasoning_then_call",
        ReasoningIntent::On,
        concat!(
            "Need the weather.",
            "</think:opensource>",
            hy4_calls!(concat!("get_weather", hy4_arg!("city", "Paris")))
        ),
    ),
    (
        "call_inside_open_reasoning",
        ReasoningIntent::On,
        concat!(
            "Need the weather.",
            hy4_calls!(concat!("get_weather", hy4_arg!("city", "Paris")))
        ),
    ),
    (
        "later_opener_is_content",
        ReasoningIntent::On,
        "Think.</think:opensource>Use <think:opensource> here.",
    ),
    (
        "truncated_call",
        ReasoningIntent::Off,
        concat!(
            "<tool_calls:opensource><tool_call:opensource>get_weather",
            "<arg_key:opensource>city</arg_key:opensource><arg_value:opensource>Par"
        ),
    ),
    (
        "terminated",
        ReasoningIntent::Off,
        "Done.<｜hy_end:opensource｜>",
    ),
];

/// The id-delivered markers' spellings, written inline in the cases: the
/// reasoning pair and the terminator reach the parser as tokens, and
/// `pieces` splits the text there, so their text in a case stands for the
/// token rather than for bytes the model emits.
macro_rules! think {
    ($body:expr) => {
        concat!("\u{3c}think\u{3e}", $body, "\u{3c}/think\u{3e}")
    };
}
macro_rules! eos {
    () => {
        "<｜end▁of▁sentence｜>"
    };
}

/// One DSML parameter: `<｜DSML｜ parameter name="K" string="S">V</｜DSML｜ parameter>`.
macro_rules! param {
    ($k:expr, $s:expr, $v:expr) => {
        concat!(
            "<｜DSML｜ parameter name=\"",
            $k,
            "\" string=\"",
            $s,
            "\">",
            $v,
            "</｜DSML｜ parameter>"
        )
    };
}

macro_rules! insert_newlines {
    ($first:expr $(, $rest:expr)*) => {
        concat!($first $(, "\n", $rest)*)
    };
}

/// One DSML invoke: the prefix, the name, and its parameters joined by
/// `\n`, closed by `</｜DSML｜ invoke>`. Zero parameters renders the
/// reference's `>\n\n</` shape.
macro_rules! invoke_v41 {
    ($name:expr) => {
        concat!("<｜DSML｜ invoke name=\"", $name, "\">\n\n</｜DSML｜ invoke>")
    };
    ($name:expr, $($param:expr),+ $(,)?) => {
        concat!("<｜DSML｜ invoke name=\"", $name, "\">\n", insert_newlines!($($param),+), "\n</｜DSML｜ invoke>")
    };
}

/// The calls block: `begin \n invoke(s) joined by \n \n end`.
macro_rules! calls_v41 {
    ($($invoke:expr),+ $(,)?) => {
        concat!("\n\n<｜DSML｜ calls>\n", insert_newlines!($($invoke),+), "\n</｜DSML｜ calls>")
    };
}

/// One `get_weather` invoke with `city=Paris` and `days=3`, both plain
/// strings rendered raw per `string="true"`.
macro_rules! weather_v41 {
    () => {
        invoke_v41!(
            "get_weather",
            param!("city", "true", "Paris"),
            param!("days", "true", "3")
        )
    };
}

const DEEPSEEK_V41_CASES: &[Case] = &[
    ("content", ReasoningIntent::Off, "The answer is 4."),
    (
        "reasoning_then_content",
        ReasoningIntent::On,
        concat!(think!("Add them."), "2 + 2 = 4."),
    ),
    (
        "single_call",
        ReasoningIntent::Off,
        calls_v41!(weather_v41!()),
    ),
    (
        "parallel_calls",
        ReasoningIntent::Off,
        calls_v41!(
            weather_v41!(),
            invoke_v41!(
                "get_weather",
                param!("city", "true", "Rome"),
                param!("units", "true", "c")
            ),
        ),
    ),
    (
        "content_then_call",
        ReasoningIntent::Off,
        concat!("Checking.", calls_v41!(weather_v41!())),
    ),
    (
        "nested_values",
        ReasoningIntent::Off,
        calls_v41!(invoke_v41!(
            "create_order",
            param!("user_id", "false", "7"),
            param!("urgent", "false", "true"),
            param!("items", "false", "[{\"sku\": \"a1\", \"qty\": 2}]"),
            param!("shipping", "false", "{\"city\": \"Rome\", \"zip\": 100}"),
        )),
    ),
    (
        "reasoning_then_call",
        ReasoningIntent::On,
        concat!(think!("Need the weather."), calls_v41!(weather_v41!())),
    ),
    // Truncations: a cut name announces nothing (no ghost call); a cut
    // value closes the call partial with the earlier parameters.
    (
        "truncated_mid_name",
        ReasoningIntent::Off,
        "\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"get_wea",
    ),
    (
        "truncated_mid_value",
        ReasoningIntent::Off,
        concat!(
            "\n\n<｜DSML｜ calls>\n",
            "<｜DSML｜ invoke name=\"get_weather\">\n",
            "<｜DSML｜ parameter name=\"city\" string=\"true\">Par"
        ),
    ),
    (
        "eos_terminated",
        ReasoningIntent::Off,
        concat!("Done.", eos!()),
    ),
    // With `exit_on_call_markers: false`, only the close tag and the
    // terminators close the channel, so a DSML calls block the model
    // quotes inside its thinking stays reasoning — never a call (the
    // reference parser errors on it; V4.1 keeps it as thought text).
    (
        "dsml_quoted_in_reasoning",
        ReasoningIntent::On,
        concat!(
            think!(concat!("Check: ", calls_v41!(weather_v41!()))),
            " Done."
        ),
    ),
];

/// V4-Flash-0731's spelling of the V4.1 rows above: the same corpus with the
/// checkpoint's unspaced tags.
///
/// One DSML parameter: `<｜DSML｜parameter name="K" string="S">V</｜DSML｜parameter>`.
macro_rules! param_v4 {
    ($k:expr, $s:expr, $v:expr) => {
        concat!(
            "<｜DSML｜parameter name=\"",
            $k,
            "\" string=\"",
            $s,
            "\">",
            $v,
            "</｜DSML｜parameter>"
        )
    };
}

/// One DSML invoke: the prefix, the name, and its parameters joined by
/// `\n`, closed by `</｜DSML｜invoke>`. Zero parameters renders the
/// reference's `>\n\n</` shape.
macro_rules! invoke_v4 {
    ($name:expr) => {
        concat!("<｜DSML｜invoke name=\"", $name, "\">\n\n</｜DSML｜invoke>")
    };
    ($name:expr, $($param:expr),+ $(,)?) => {
        concat!("<｜DSML｜invoke name=\"", $name, "\">\n", insert_newlines!($($param),+), "\n</｜DSML｜invoke>")
    };
}

/// The calls block: `begin \n invoke(s) joined by \n \n end`.
macro_rules! calls_v4 {
    ($($invoke:expr),+ $(,)?) => {
        concat!("\n\n<｜DSML｜tool_calls>\n", insert_newlines!($($invoke),+), "\n</｜DSML｜tool_calls>")
    };
}

/// One `get_weather` invoke with `city=Paris` and `days=3`, both plain
/// strings rendered raw per `string="true"`.
macro_rules! weather_v4 {
    () => {
        invoke_v4!(
            "get_weather",
            param_v4!("city", "true", "Paris"),
            param_v4!("days", "true", "3")
        )
    };
}

const DEEPSEEK_V4_CASES: &[Case] = &[
    ("content", ReasoningIntent::Off, "The answer is 4."),
    (
        "reasoning_then_content",
        ReasoningIntent::On,
        concat!(think!("Add them."), "2 + 2 = 4."),
    ),
    (
        "single_call",
        ReasoningIntent::Off,
        calls_v4!(weather_v4!()),
    ),
    (
        "parallel_calls",
        ReasoningIntent::Off,
        calls_v4!(
            weather_v4!(),
            invoke_v4!(
                "get_weather",
                param_v4!("city", "true", "Rome"),
                param_v4!("units", "true", "c")
            ),
        ),
    ),
    (
        "content_then_call",
        ReasoningIntent::Off,
        concat!("Checking.", calls_v4!(weather_v4!())),
    ),
    (
        "nested_values",
        ReasoningIntent::Off,
        calls_v4!(invoke_v4!(
            "create_order",
            param_v4!("user_id", "false", "7"),
            param_v4!("urgent", "false", "true"),
            param_v4!("items", "false", "[{\"sku\": \"a1\", \"qty\": 2}]"),
            param_v4!("shipping", "false", "{\"city\": \"Rome\", \"zip\": 100}"),
        )),
    ),
    (
        "reasoning_then_call",
        ReasoningIntent::On,
        concat!(think!("Need the weather."), calls_v4!(weather_v4!())),
    ),
    // Truncations: a cut name announces nothing (no ghost call); a cut
    // value closes the call partial with the earlier parameters.
    (
        "truncated_mid_name",
        ReasoningIntent::Off,
        "\n\n<｜DSML｜tool_calls>\n<｜DSML｜invoke name=\"get_wea",
    ),
    (
        "truncated_mid_value",
        ReasoningIntent::Off,
        concat!(
            "\n\n<｜DSML｜tool_calls>\n",
            "<｜DSML｜invoke name=\"get_weather\">\n",
            "<｜DSML｜parameter name=\"city\" string=\"true\">Par"
        ),
    ),
    (
        "eos_terminated",
        ReasoningIntent::Off,
        concat!("Done.", eos!()),
    ),
    // With `exit_on_call_markers: false`, only the close tag and the
    // terminators close the channel, so a DSML calls block the model
    // quotes inside its thinking stays reasoning — never a call (the
    // reference parser errors on it; V4.1 keeps it as thought text).
    (
        "dsml_quoted_in_reasoning",
        ReasoningIntent::On,
        concat!(
            think!(concat!("Check: ", calls_v4!(weather_v4!()))),
            " Done."
        ),
    ),
];

/// Laguna writes GLM's frame, so its corpus reuses GLM's call macros. The two
/// differences the checkpoint's template makes are at the call sites: a bare
/// string value rather than a JSON-quoted one, and no whitespace at any seam.
const LAGUNA_CASES: &[Case] = &[
    ("content", ReasoningIntent::Off, "The answer is 4."),
    (
        "reasoning_then_content",
        ReasoningIntent::On,
        concat!("Add them.", "</think>", "2 + 2 = 4."),
    ),
    (
        "single_call",
        ReasoningIntent::Off,
        concat!(glm_weather!("Paris"), glm_arg!("days", "3"), "</tool_call>"),
    ),
    (
        "parallel_calls",
        ReasoningIntent::Off,
        concat!(
            glm_weather!("Paris"),
            "</tool_call>",
            glm_weather!("Rome"),
            glm_arg!("units", "c"),
            "</tool_call>",
        ),
    ),
    (
        "content_then_call",
        ReasoningIntent::Off,
        concat!("Checking.", glm_weather!("Paris"), "</tool_call>"),
    ),
    (
        "nested_values",
        ReasoningIntent::Off,
        concat!(
            glm_call!(),
            "create_order",
            glm_arg!("user_id", "7"),
            glm_arg!("urgent", "true"),
            glm_arg!("items", r#"[{"sku": "a1", "qty": 2}]"#),
            glm_arg!("shipping", r#"{"city": "Rome", "zip": 100}"#),
            "</tool_call>",
        ),
    ),
    (
        "reasoning_then_call",
        ReasoningIntent::On,
        concat!(
            "Need the weather.",
            "</think>",
            glm_weather!("Paris"),
            "</tool_call>",
        ),
    ),
    (
        "truncated_call",
        ReasoningIntent::Off,
        concat!(glm_call!(), "get_weather", glm_arg!("city", "Par")),
    ),
    (
        "terminated",
        ReasoningIntent::Off,
        concat!("Done.", "</assistant>"),
    ),
];

/// Muse's channel markers, spelled as the fixture's vocabulary renders them.
/// `<|start|>assistant` never appears: the token is special and decodes to
/// nothing, so a generation the model opens with it hands the parser only
/// the text that follows.
const MUSE_CASES: &[Case] = &[
    (
        "content",
        ReasoningIntent::Off,
        "to=user<|message|>2 + 2 = 4.<|eot|>",
    ),
    (
        "reasoning_then_content",
        ReasoningIntent::On,
        "to=self<|message|>Add them.<|eom|>to=user<|message|>2 + 2 = 4.<|eot|>",
    ),
    (
        "no_block_reasoning_on",
        ReasoningIntent::On,
        "to=user<|message|>2 + 2 = 4.<|eot|>",
    ),
    (
        "single_call",
        ReasoningIntent::Off,
        concat!(
            " to=weather.get_weather<|message|><atem:function_calls>\n",
            "<atem:invoke name=\"get_weather\">\n",
            "<atem:parameter name=\"city\">Paris</atem:parameter>\n",
            "</atem:invoke>\n",
            "</atem:function_calls><|eom|>"
        ),
    ),
    (
        "parallel_calls",
        ReasoningIntent::Off,
        concat!(
            " to=weather.get_weather<|message|><atem:function_calls>\n",
            "<atem:invoke name=\"get_weather\">\n",
            "<atem:parameter name=\"city\">Paris</atem:parameter>\n",
            "</atem:invoke>\n",
            "<atem:invoke name=\"get_weather\">\n",
            "<atem:parameter name=\"city\">Rome</atem:parameter>\n",
            "<atem:parameter name=\"days\">3</atem:parameter>\n",
            "</atem:invoke>\n",
            "</atem:function_calls><|eom|>"
        ),
    ),
    (
        "content_then_call",
        ReasoningIntent::Off,
        concat!(
            "Checking. to=weather.get_weather<|message|><atem:function_calls>\n",
            "<atem:invoke name=\"get_weather\">\n",
            "<atem:parameter name=\"city\">Paris</atem:parameter>\n",
            "</atem:invoke>\n",
            "</atem:function_calls><|eom|>"
        ),
    ),
    (
        "nested_values",
        ReasoningIntent::Off,
        concat!(
            " to=create_order<|message|><atem:function_calls>\n",
            "<atem:invoke name=\"create_order\">\n",
            "<atem:parameter name=\"user_id\">7</atem:parameter>\n",
            "<atem:parameter name=\"urgent\">true</atem:parameter>\n",
            "<atem:parameter name=\"items\">[{\"sku\": \"a1\", \"qty\": 2}, {\"sku\": \"b2\", \"qty\": 5}]</atem:parameter>\n",
            "<atem:parameter name=\"shipping\">{\"city\": \"Paris\", \"zip\": 75001}</atem:parameter>\n",
            "</atem:invoke>\n",
            "</atem:function_calls><|eom|>"
        ),
    ),
    (
        "reasoning_then_call",
        ReasoningIntent::On,
        concat!(
            "to=self<|message|>Need the weather.<|eom|>",
            " to=weather.get_weather<|message|><atem:function_calls>\n",
            "<atem:invoke name=\"get_weather\">\n",
            "<atem:parameter name=\"city\">Paris</atem:parameter>\n",
            "</atem:invoke>\n",
            "</atem:function_calls><|eom|>"
        ),
    ),
    (
        "truncated_call",
        ReasoningIntent::Off,
        concat!(
            " to=weather.get_weather<|message|><atem:function_calls>\n",
            "<atem:invoke name=\"get_weather\">\n",
            "<atem:parameter name=\"city\">Par"
        ),
    ),
    ("terminated", ReasoningIntent::Off, "Done.<|eot|>"),
];

/// An Inkling tool call is the bare name, the marker, the frame and the message
/// end. A text message opens with `<|content_text|>`, which routes to nothing.
macro_rules! ink_call {
    ($name:literal, $args:literal) => {
        concat!(
            $name,
            "<|content_invoke_tool_json|>{\"name\":\"",
            $name,
            "\",\"args\":",
            $args,
            "}<|end_message|>"
        )
    };
}

const INKLING_CASES: &[Case] = &[
    (
        "content",
        ReasoningIntent::Off,
        "<|content_text|>The answer is 4.<|end_message|>",
    ),
    (
        "reasoning_then_content",
        ReasoningIntent::On,
        "<|content_thinking|>Add them.<|end_message|><|message_model|><|content_text|>2 + 2 = 4.<|end_message|>",
    ),
    (
        "no_block_reasoning_on",
        ReasoningIntent::On,
        "<|content_text|>2 + 2 = 4.<|end_message|>",
    ),
    (
        "single_call",
        ReasoningIntent::Off,
        ink_call!("get_weather", r#"{"city":"Paris","days":3}"#),
    ),
    (
        "parallel_calls",
        ReasoningIntent::Off,
        concat!(
            ink_call!("get_weather", r#"{"city":"Paris"}"#),
            "<|message_model|>",
            ink_call!("get_weather", r#"{"city":"Rome","units":"c"}"#),
        ),
    ),
    (
        "adjacent_calls_without_a_message_opener",
        ReasoningIntent::Off,
        concat!(
            ink_call!("get_weather", r#"{"city":"Paris"}"#),
            ink_call!("create_order", r#"{"user_id":7}"#),
        ),
    ),
    (
        "content_then_call",
        ReasoningIntent::Off,
        concat!(
            "<|content_text|>Checking.<|end_message|><|message_model|>",
            ink_call!("get_weather", r#"{"city":"Paris"}"#),
        ),
    ),
    (
        "content_fused_to_the_name",
        ReasoningIntent::Off,
        concat!("Checking.", ink_call!("get_weather", r#"{"city":"Paris"}"#)),
    ),
    (
        "nested_values",
        ReasoningIntent::Off,
        ink_call!(
            "create_order",
            r#"{"items":[{"qty":2,"sku":"a1"}],"shipping":{"city":"Rome","zip":100},"urgent":true,"user_id":7}"#
        ),
    ),
    (
        "reasoning_then_call",
        ReasoningIntent::On,
        concat!(
            "<|content_thinking|>Need the weather.<|end_message|><|message_model|>",
            ink_call!("get_weather", r#"{"city":"Paris"}"#),
        ),
    ),
    (
        "reasoning_ended_by_the_call_opener",
        ReasoningIntent::On,
        concat!(
            "<|content_thinking|>Need the weather.",
            "<|content_invoke_tool_json|>{\"name\":\"get_weather\",\"args\":{\"city\":\"Paris\"}}<|end_message|>",
        ),
    ),
    (
        "truncated_call",
        ReasoningIntent::Off,
        "get_weather<|content_invoke_tool_json|>{\"name\":\"get_weather\",\"args\":{\"city\":\"Par",
    ),
    (
        "terminated",
        ReasoningIntent::Off,
        "Done.<|content_model_end_sampling|>",
    ),
];

/// An Ergo tool call: the frame between `<ctrl3>` and `<ctrl4>`, written
/// compact with the name first, as the chat template writes it.
macro_rules! ergo_call {
    ($name:literal, $args:literal) => {
        concat!(
            "<ctrl3>{\"name\":\"",
            $name,
            "\",\"arguments\":",
            $args,
            "}<ctrl4>"
        )
    };
}

const ERGO_CASES: &[Case] = &[
    ("content", ReasoningIntent::Off, "The answer is 4.<ctrl100>"),
    (
        "reasoning_then_content",
        ReasoningIntent::On,
        "Add them.<ctrl2>2 + 2 = 4.<ctrl100>",
    ),
    (
        "single_call",
        ReasoningIntent::Off,
        ergo_call!("get_weather", r#"{"city":"Paris","days":3}"#),
    ),
    (
        "reasoning_then_call",
        ReasoningIntent::On,
        concat!(
            "Need the weather.<ctrl2>",
            ergo_call!("get_weather", r#"{"city":"Paris"}"#),
        ),
    ),
    (
        "content_then_parallel_calls",
        ReasoningIntent::On,
        concat!(
            "Two cities.<ctrl2>Checking both.",
            ergo_call!("get_weather", r#"{"city":"Paris"}"#),
            ergo_call!("get_weather", r#"{"city":"Rome","units":"c"}"#),
            "<ctrl100>",
        ),
    ),
    (
        "nested_values",
        ReasoningIntent::Off,
        ergo_call!(
            "create_order",
            r#"{"user_id":7,"items":[{"sku":"a1","qty":2}],"shipping":{"city":"Zürich","zip":8001},"urgent":true}"#
        ),
    ),
    (
        "call_frame_inside_reasoning",
        ReasoningIntent::On,
        concat!(
            "Plan: ",
            ergo_call!("get_weather", r#"{"city":"Paris"}"#),
            "<ctrl2>Done.",
        ),
    ),
    (
        "reopened_reasoning",
        ReasoningIntent::On,
        "first<ctrl2>A<ctrl1>second<ctrl2>B",
    ),
    (
        "stray_closes",
        ReasoningIntent::Off,
        "one<ctrl2>two<ctrl4>three",
    ),
    (
        "truncated_call",
        ReasoningIntent::Off,
        "<ctrl3>{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Par",
    ),
    ("terminated", ReasoningIntent::Off, "Done.<eos>"),
];

const MISTRAL_LARGE4_CASES: &[Case] = &[
    ("content", ReasoningIntent::Off, "The answer is 4."),
    (
        "reasoning_then_content",
        ReasoningIntent::On,
        "[THINK]Add them.[/THINK]2 + 2 = 4.",
    ),
    ("no_block_reasoning_on", ReasoningIntent::On, "2 + 2 = 4."),
    (
        "single_call",
        ReasoningIntent::Off,
        "[TOOL_CALLS]get_weather[ARGS]{\"city\": \"Paris\", \"days\": 3}</s>",
    ),
    (
        "parallel_calls",
        ReasoningIntent::Off,
        "[TOOL_CALLS]get_weather[ARGS]{\"city\": \"Paris\"}[TOOL_CALLS]get_weather[ARGS]{\"city\": \"Rome\", \"units\": \"c\"}</s>",
    ),
    (
        "content_then_call",
        ReasoningIntent::Off,
        "Checking.[TOOL_CALLS]get_weather[ARGS]{\"city\": \"Paris\"}</s>",
    ),
    (
        "nested_values",
        ReasoningIntent::Off,
        "[TOOL_CALLS]create_order[ARGS]{\"user_id\": 7, \"urgent\": true, \"items\": [{\"sku\": \"a1\", \"qty\": 2}], \"shipping\": {\"city\": \"Rome\", \"zip\": 100}}</s>",
    ),
    (
        "reasoning_then_call",
        ReasoningIntent::On,
        "[THINK]Need the weather.[/THINK][TOOL_CALLS]get_weather[ARGS]{\"city\": \"Paris\"}</s>",
    ),
    (
        "truncated_call",
        ReasoningIntent::Off,
        "[TOOL_CALLS]get_weather[ARGS]{\"city\": \"Par",
    ),
    ("terminated", ReasoningIntent::Off, "Done.</s>"),
];

/// The corpus for a document in [`specs::ALL`], by its key. A document added
/// there without one here fails the suite rather than going unpinned.
fn cases(key: &str) -> &'static [Case] {
    match key {
        "gemma4" => GEMMA4_CASES,
        "glm5_3" => GLM5_3_CASES,
        "qwen3_5" => QWEN3_5_CASES,
        "qwen3_vl" => QWEN3_VL_CASES,
        "mimo_v2" => MIMO_V2_CASES,
        "nemotron_3_5" => NEMOTRON_3_5_CASES,
        "minimax_m3" | "minimax_m4" => MINIMAX_M3_CASES,
        "muse" => MUSE_CASES,
        "deepseek_v41" => DEEPSEEK_V41_CASES,
        "deepseek_v4" => DEEPSEEK_V4_CASES,
        "laguna" => LAGUNA_CASES,
        "lfm3" => LFM3_CASES,
        "mistral_large4" => MISTRAL_LARGE4_CASES,
        "inkling" => INKLING_CASES,
        "beam" => BEAM_CASES,
        "hy_v4" => HY_V4_CASES,
        "ergo" => ERGO_CASES,
        _ => panic!("{key} is in specs::ALL with no corpus here; add one"),
    }
}

fn plan(document: &str, request: &Request) -> Result<Constraints, String> {
    let spec = spec_from_json(document).expect("a shipped spec is valid");
    let tool_choice = match request.choice {
        Choice::Auto => ToolChoice::Auto,
        Choice::Required => ToolChoice::Required,
        Choice::Named => ToolChoice::Named("get_weather".into()),
        Choice::None => ToolChoice::None,
    };
    plan_holding_schemas(
        &spec,
        &ConstraintRequest {
            tools_json: if request.tools {
                request.tools_json
            } else {
                "[]"
            },
            tool_choice,
            response_schema: request.response_schema,
            parallel_tool_calls: request.parallel,
            reasoning_intent: request.intent,
        },
        &PromptContext {
            token_ids: &[],
            origin: PromptOrigin::CertifiedTemplate,
            explicit_initial_state: None,
        },
    )
    .map_err(|error| format!("{error:?}"))
}

/// A request's row: the seed plus whatever the plan reports dropping,
/// guarding or relaxing. The grammar payload must serialize to the wire.
fn plan_row(document: &str, request: &Request) -> Value {
    let constraints = match plan(document, request) {
        Ok(constraints) => constraints,
        Err(error) => return json!({ "error": error }),
    };
    let mut row = Map::new();
    row.insert(
        "seed".into(),
        serde_json::to_value(&constraints.seed).expect("a seed serializes"),
    );
    for (key, reported) in [
        ("dropped", constraints.dropped.iter().map(dropped).collect()),
        ("guarded", constraints.guarded.iter().map(guarded).collect()),
        ("relaxed", constraints.relaxed.iter().map(relaxed).collect()),
    ] {
        let reported: Vec<Value> = reported;
        if !reported.is_empty() {
            row.insert(key.into(), Value::Array(reported));
        }
    }
    if let Some(payload) = &constraints.payload {
        serde_json::from_str::<Value>(&payload.to_wire().expect("a shipped plan fits the wire"))
            .expect("a payload is JSON");
    }
    Value::Object(row)
}

fn dropped(report: &DroppedConstraint) -> Value {
    json!({
        "tool": report.tool,
        "parameter": report.parameter,
        "keyword": report.keyword,
        "reason": report.reason,
    })
}

fn guarded(report: &GuardedParameter) -> Value {
    json!({
        "tool": report.tool,
        "parameter": report.parameter,
        "undecided": report.undecided,
    })
}

fn relaxed(report: &RelaxedSchema) -> Value {
    let cause = match &report.relaxation {
        Relaxation::ArgumentsOpened(cause) => Some(cause.label()),
        _ => None,
    };
    json!({
        "tool": report.tool,
        "parameter": report.parameter,
        "relaxation": report.relaxation.label(),
        "cause": cause,
    })
}

/// The `(text, id)` of every marker a host classifies as a marker id, longest
/// spelling first so a marker that prefixes another cannot split it. A
/// namespace token is not one: a host hands it over as its decoded text.
fn id_markers(document: &str) -> Vec<(String, u32)> {
    fn walk(value: &Value, out: &mut Vec<(String, u32)>) {
        match value {
            Value::Object(map) => {
                if let (Some(id), Some(text)) = (
                    map.get("id").and_then(Value::as_u64),
                    map.get("text").and_then(Value::as_str),
                ) {
                    out.push((text.to_string(), u32::try_from(id).expect("u32 id")));
                }
                map.values().for_each(|v| walk(v, out));
            }
            Value::Array(list) => list.iter().for_each(|v| walk(v, out)),
            _ => {}
        }
    }
    let mut out = Vec::new();
    walk(
        &serde_json::from_str(document).expect("a shipped spec is JSON"),
        &mut out,
    );
    let classified = marker_ids(&spec_from_json(document).expect("a shipped spec is valid"));
    out.retain(|(_, id)| classified.contains(id));
    out.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then(a.cmp(b)));
    out.dedup();
    out
}

/// Splits a generation into the pieces a host commits: each id marker as its
/// token, and the text between as one piece (`streamed == false`) or one
/// piece per character.
fn pieces(text: &str, markers: &[(String, u32)], streamed: bool) -> Vec<Piece> {
    let mut out = Vec::new();
    let mut run = String::new();
    let flush = |run: &mut String, out: &mut Vec<Piece>| {
        if !run.is_empty() {
            out.push(Piece::Text {
                text: std::mem::take(run),
            });
        }
    };
    let mut rest = text;
    while let Some(c) = rest.chars().next() {
        if let Some((spelling, id)) = markers.iter().find(|(s, _)| rest.starts_with(s.as_str())) {
            flush(&mut run, &mut out);
            out.push(Piece::Special { id: TokenId(*id) });
            rest = &rest[spelling.len()..];
            continue;
        }
        run.push(c);
        if streamed {
            flush(&mut run, &mut out);
        }
        rest = &rest[c.len_utf8()..];
    }
    flush(&mut run, &mut out);
    out
}

/// What a client sees once the events are assembled.
fn outcome(events: &[Event]) -> Value {
    let (mut reasoning, mut content) = (String::new(), String::new());
    let mut calls: Vec<(String, String, bool)> = Vec::new();
    for event in events {
        match event {
            Event::ContentDelta { text } => content.push_str(text),
            Event::ReasoningDelta { text } => reasoning.push_str(text),
            Event::ToolCallStart { .. } => calls.push(Default::default()),
            Event::ToolCallName { name, .. } => calls.last_mut().expect("started").0 = name.clone(),
            Event::ToolCallArgsDelta { text, .. } => {
                calls.last_mut().expect("started").1.push_str(text);
            }
            Event::ToolCallEnd { partial, .. } => calls.last_mut().expect("started").2 = *partial,
            _ => {}
        }
    }
    let calls: Vec<Value> = calls
        .into_iter()
        .map(|(name, arguments, partial)| {
            json!({ "name": name, "arguments": arguments, "partial": partial })
        })
        .collect();
    json!({ "reasoning": reasoning, "content": content, "calls": calls })
}

/// What the parser reads from a case. The streamed reading must equal the
/// whole one: a streaming bug is a failure here, never a row to bless.
fn parse_row(key: &str, document: &str, (name, intent, text): &Case) -> Value {
    let spec = spec_from_json(document).expect("a shipped spec is valid");
    let constraints = match plan(document, &auto("parse", *intent)) {
        Ok(constraints) => constraints,
        Err(error) => return json!({ "plan_error": error }),
    };
    let markers = id_markers(document);
    let read = |streamed| {
        let parser = parser_for(&spec, &constraints.seed).expect("a shipped spec has a parser");
        outcome(&run(parser, &pieces(text, &markers, streamed)))
    };
    let whole = read(false);
    assert_eq!(
        read(true),
        whole,
        "{key}.parses.{name}: streamed one character at a time, the reading differs"
    );
    whole
}

/// A spec's rows.
fn spec_rows(key: &str, document: &str) -> Value {
    let mut plans = Map::new();
    for request in REQUESTS
        .iter()
        .filter(|r| r.only.is_none_or(|only| only == key))
    {
        plans.insert(request.name.to_string(), plan_row(document, request));
    }
    let parses: Map<String, Value> = cases(key)
        .iter()
        .map(|case| (case.0.to_string(), parse_row(key, document, case)))
        .collect();
    json!({ "plans": plans, "parses": parses })
}

/// The goldens' layout: indented down to each row, each row on one line.
fn dump(value: &Value, depth: usize) -> String {
    let compact = |v: &Value| serde_json::to_string(v).expect("serializes");
    let (pad, inner) = ("  ".repeat(depth), "  ".repeat(depth + 1));
    let items: Vec<String> = match value {
        _ if depth >= 3 => return compact(value),
        Value::Object(map) if !map.is_empty() => map
            .iter()
            .map(|(k, v)| format!("{inner}{}: {}", compact(&json!(k)), dump(v, depth + 1)))
            .collect(),
        _ => return compact(value),
    };
    format!("{{\n{}\n{pad}}}", items.join(",\n"))
}

#[test]
fn every_shipped_spec_plans_and_parses_as_recorded() {
    let mut rows = Map::new();
    for (key, document) in specs::ALL {
        rows.insert(key.to_string(), spec_rows(key, document));
    }
    let actual = Value::Object(rows);
    if std::env::var_os(BLESS).is_some() {
        let testdata = std::env::var("CARGO_MANIFEST_DIR")
            .expect("CARGO_MANIFEST_DIR not set; run via cargo/bazel, or export it")
            + "/testdata";
        std::fs::write(
            format!("{testdata}/shipped_spec_goldens.json"),
            dump(&actual, 0) + "\n",
        )
        .expect("goldens write");
        return;
    }
    let recorded: Value = serde_json::from_str(GOLDENS).expect("the goldens are JSON");
    let keys = |v: &Value| {
        v.as_object()
            .expect("object")
            .keys()
            .cloned()
            .collect::<Vec<_>>()
    };
    assert_eq!(keys(&actual), keys(&recorded), "the shipped specs changed");
    for (key, rows) in actual.as_object().expect("object") {
        for section in ["plans", "parses"] {
            let (now, then) = (&rows[section], &recorded[key][section]);
            assert_eq!(keys(now), keys(then), "{key}.{section}: the rows changed");
            for (row, value) in now.as_object().expect("object") {
                assert_eq!(
                    compact(value),
                    compact(&then[row]),
                    "{key}.{section}.{row} moved; rerun with {BLESS}=1 if intended"
                );
            }
        }
    }
    assert_eq!(
        dump(&recorded, 0) + "\n",
        GOLDENS,
        "the goldens' layout drifted"
    );
}

fn compact(value: &Value) -> String {
    serde_json::to_string(value).expect("serializes")
}

/// The ids this suite splits out are exactly the ones a host classifies, so a
/// spec that delivers a marker by id is fed that marker as its token and
/// everything else, M3's namespace included, as text.
#[test]
fn id_markers_come_from_the_document() {
    assert_eq!(
        id_markers(specs::GEMMA4),
        [
            ("<|tool_response>".to_string(), 50),
            ("<tool_call|>".to_string(), 49),
            ("<|tool_call>".to_string(), 48),
            ("<channel|>".to_string(), 101),
            ("<|channel>".to_string(), 100),
            ("<turn|>".to_string(), 106),
            ("<|\"|>".to_string(), 52),
        ]
    );
    assert_eq!(
        id_markers(specs::GLM5_3),
        [
            ("<|observation|>".to_string(), 154829),
            ("<|endoftext|>".to_string(), 154820),
            ("</tool_call>".to_string(), 154844),
            ("<tool_call>".to_string(), 154843),
            ("</think>".to_string(), 154842),
            ("<|user|>".to_string(), 154827),
            ("<think>".to_string(), 154841),
        ]
    );
    // Laguna: GLM's four frame markers over its own ids, plus both turn
    // terminators.
    assert_eq!(
        id_markers(specs::LAGUNA),
        [
            ("</assistant>".to_string(), 24),
            ("</tool_call>".to_string(), 26),
            ("<tool_call>".to_string(), 25),
            ("\u{3008}|EOS|\u{3009}".to_string(), 2),
            ("</think>".to_string(), 19),
            ("<think>".to_string(), 18),
        ]
    );
    assert!(id_markers(specs::QWEN3_5).is_empty());
    assert!(id_markers(specs::MIMO_V2).is_empty(), "prompt ids only");
    assert!(
        id_markers(specs::NEMOTRON_3_5).is_empty(),
        "prompt ids only"
    );
    assert_eq!(
        id_markers(specs::MINIMAX_M3),
        [
            ("]<]minimax[>[".to_string(), 200058),
            ("</tool_call>".to_string(), 200053),
            ("</mm:think>".to_string(), 200060),
            ("<tool_call>".to_string(), 200052),
            ("<mm:think>".to_string(), 200059),
            ("[e~[".to_string(), 200020),
        ]
    );
    // Muse: the channel markers, the message-start reset and the terminator,
    // sorted longest first. The `<atem:` namespace is plain text, so it is not
    // one.
    assert_eq!(
        id_markers(specs::MUSE),
        [
            ("<|message|>".to_string(), 200023),
            ("<|start|>".to_string(), 200022),
            ("<|eom|>".to_string(), 200007),
            ("<|eot|>".to_string(), 200008),
        ]
    );
}
