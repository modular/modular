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

//! The checked-in spec documents, as the bytes a model author wrote.
//!
//! A spec is data, so it ships as the document rather than as code that rebuilds
//! it: every host reads the same bytes, and [`SpecId`](crate::SpecId) addresses
//! them by content, so two hosts holding the same id hold the same surface.
//!
//! There is no lookup by model name here. A host already knows which model it is
//! serving — that dispatch belongs where the model is resolved, not in a second
//! table that can disagree with the first.

/// Every document in this module, by the key its golden rows sit under in
/// `tests/shipped_spec_goldens.rs`, which fails until each entry here has a
/// corpus there. A unit test below fails until every document this file embeds
/// is listed here. A host that selects a document by name, as the
/// orchestrator's `--format-spec` does, uses the key as that name; which
/// model a document serves is still the host's to decide.
pub const ALL: &[(&str, &str)] = &[
    ("glm5_3", GLM5_3),
    ("gemma4", GEMMA4),
    ("qwen3_5", QWEN3_5),
    ("qwen3_vl", QWEN3_VL),
    ("mimo_v2", MIMO_V2),
    ("nemotron_3_5", NEMOTRON_3_5),
    ("minimax_m3", MINIMAX_M3),
    ("minimax_m4", MINIMAX_M4),
    ("muse", MUSE),
    ("deepseek_v41", DEEPSEEK_V41),
    ("deepseek_v4", DEEPSEEK_V4),
    ("laguna", LAGUNA),
    ("lfm3", LFM3),
    ("mistral_large4", MISTRAL_LARGE4),
    ("inkling", INKLING),
    ("beam", BEAM),
    ("hy_v4", HY_V4),
    ("ergo", ERGO),
];

/// Mistral Large 4: the InstructTokenizerV15 tool-call surface -- a bare
/// function name between the id-delivered [TOOL_CALLS] and [ARGS] markers,
/// a balanced JSON body after [ARGS], and </s> closing the turn. The first
/// production id_then_sep document: a constrained request states the known
/// tool's name as a const string before the [ARGS] token and constrains the
/// JSON body after it. Reasoning is a [THINK]/[/THINK] channel the model
/// opens itself; the chat template never prefills it, and reasoning_effort
/// rides in the always-present [MODEL_SETTINGS] block rather than a switch.
pub const MISTRAL_LARGE4: &str = include_str!(
    "../../../../max/python/max/pipelines/architectures/mistral_large4_modulev3/formatspec.json"
);

/// DeepSeek-V4.1: a text calls block wrapping several attribute-typed
/// invokes, with an id-delivered `<think>` channel that stays open across the
/// calls block.
pub const DEEPSEEK_V41: &str =
    include_str!("../../../../max/python/max/pipelines/architectures/deepseekV41/formatspec.json");

/// DeepSeek-V4-Flash-0731: V4.1's DSML surface with the checkpoint's unspaced
/// tags (`<｜DSML｜tool_calls>`, `<｜DSML｜invoke`, `<｜DSML｜parameter`), so
/// neither document reads the other's calls.
pub const DEEPSEEK_V4: &str = include_str!(
    "../../../../max/python/max/pipelines/architectures/deepseekV4_modulev3/formatspec.json"
);

/// Gemma 4: an id-delimited call span carrying `call:name{key:value}`, with string
/// values wrapped in a delimiter token and a reasoning channel that is off unless
/// asked for.
pub const GEMMA4: &str = include_str!(
    "../../../../max/python/max/pipelines/architectures/gemma4_modulev3/formatspec.json"
);

/// Qwen 3.5: a text-delimited `<tool_call><function=NAME><parameter=K>V</parameter>
/// </function></tool_call>` call span, with a reasoning channel the chat template
/// prefills open by default.
///
/// Every marker here is decoded text, which
/// [`crate::resolve_reasoning`]'s reverse prompt-tail scan cannot see — it
/// matches token ids. Combined with `default: on` and
/// `prompt_start: prefilled_when_on`, that leaves a
/// [`crate::PromptOrigin::Pretokenized`] request with no evidence either way,
/// so it fails closed unless the caller supplies
/// [`crate::PromptContext::explicit_initial_state`]. A host serving this
/// document from raw token ids must set that field; the chat-template origins
/// resolve from the document's own contract and need nothing extra. Pinned by
/// `qwen3_5_pretokenized_reasoning_needs_an_explicit_initial_state`.
pub const QWEN3_5: &str = include_str!(
    "../../../../max/python/max/pipelines/architectures/qwen3_5_modulev3/formatspec.json"
);

/// Qwen3-VL: the JSON-in-tags tool-call surface the checkpoints' own chat
/// template writes. The call markers frame one JSON object per call,
/// `<tool_call>{"name": <function-name>, "arguments": <object>}</tool_call>`,
/// so the object's own members name the function and carry its arguments and
/// nothing else frames them. The markers arrive as decoded text: they have
/// token ids in the checkpoint's vocabulary, but declaring them here would
/// classify them as `special` pieces and the text scan would never see them.
/// No reasoning channel: the instruct checkpoints emit no think tags.
pub const QWEN3_VL: &str =
    include_str!("../../../../max/python/max/pipelines/architectures/qwen3vl_moe/formatspec.json");

/// MiMo-V2: Qwen 3.5's `<tool_call><function=NAME><parameter=K>V</parameter>
/// </function></tool_call>` call span written with no whitespace at any seam,
/// so every byte between a parameter's tags is its value, and a reasoning
/// channel that is on by default and opened by the model: the chat template's
/// generation prompt stops at `<|im_start|>assistant\n`, and its history writes
/// nothing between `</think>` and the answer. The markers stay text but name
/// the tokens a tokenized prompt spells them with, so a pretokenized prompt that
/// prefills `<think>` starts inside the block.
pub const MIMO_V2: &str = include_str!(
    "../../../../max/python/max/pipelines/architectures/mimo_v2_modulev3/formatspec.json"
);

/// Nemotron-3.5-Lightning: Qwen 3.5's `<tool_call>\n<function=NAME>\n<parameter=K>\nV\n</parameter>
/// \n</function>\n</tool_call>` calls and a prefilled `<think>` channel, with the
/// difference that matters to a grammar: Nemotron's template separates
/// reasoning from a call with one newline (`</think>\n<tool_call>`), not Qwen's
/// blank line. As a grammar constant, Qwen's `"\n\n"` masks everything but
/// newline tokens until a second newline the model does not want to write,
/// which pushes it into newline runs (MXSERV-884). Before an answer the
/// template writes `</think>` with no newline at all, so the document marks its
/// one-newline `close_suffix` optional rather than required. As
/// in MiMo's document the markers stay text but name the tokens a tokenized
/// prompt spells them with (`<think>` 12, `</think>` 13, `<tool_call>` 14,
/// `</tool_call>` 15, `<|im_end|>` 11).
pub const NEMOTRON_3_5: &str = include_str!(
    "../../../../max/python/max/pipelines/architectures/nemotron_h_modulev3/formatspec.json"
);

/// LFM3: Qwen 3.5's `<tool_call>\n<function=NAME>\n<parameter=K>\nV\n</parameter>
/// \n</function>\n</tool_call>` call span, with a reasoning channel that is on
/// by default and prefilled by the generation prompt, which ends at
/// `<|im_start|>assistant\n<think>`. Its history writes nothing between the
/// reasoning and `</think>`, or between `</think>` and the answer. Every
/// marker is a plain token of the LFM3 vocabulary and names it as its prompt
/// id, so a pretokenized prompt resolves its reasoning state from its tail.
pub const LFM3: &str =
    include_str!("../../../../max/python/max/pipelines/architectures/lfm3/formatspec.json");

/// GLM-5.3: a bare function name between the call markers, terminated by the
/// first argument key-open marker or the call close, with
/// `key-open K key-close value-open V value-close` pairs as arguments — string
/// values bare, every other type JSON, so a value decodes JSON-first and is
/// coerced back toward the schema the grammar enforced. The reasoning channel
/// is `<think>`/`</think>`, on by default and prefilled by the template's generation
/// prompt (`prompt_start: prefilled_when_on`), and the terminators are the
/// checkpoint's three turn-end tokens, every marker id-delivered as a single
/// token of the `glm5` vocabulary. The parser seed for this surface carries
/// per-tool parameter schemas through the shared `argument_schemas` field,
/// omitted when empty, so every other surface's seed keeps its bytes.
pub const GLM5_3: &str = include_str!(
    "../../../../max/python/max/pipelines/architectures/glm5_1_modulev3/formatspec.json"
);
/// MiniMax-M3: one id-delimited `<tool_call>` section per turn holding a run of
/// `<invoke name="NAME">` calls, every tag led by the `]<]minimax[>[`
/// namespace token and arguments expanded as XML at every depth, with an
/// id-delivered `<mm:think>` channel whose default is the template's own
/// `adaptive`.
///
/// The template prefills `<mm:think>` for `thinking_mode=enabled` and
/// `</mm:think>` for `disabled`, and prefills nothing for `adaptive`, so a
/// certified prompt's tail resolves the first two and the third is
/// [`crate::InitialReasoningState::ModelDecides`]. A forced tool call or
/// response schema admits an optional reasoning block before the answer.
///
/// A request that declares no tools still reads the calls the model writes,
/// as MAX Serve does for M3: the conversation history alone can name the
/// tools a turn calls. vLLM and SGLang read them as content. Their argument
/// values read untyped, as an undeclared tool's do: each the JSON its text
/// spells, as MAX Serve reads it, where vLLM and SGLang keep strings. Unlike
/// MAX Serve, a turn a `response_format` answers reads none, since a JSON
/// string can spell the `special: false` markers.
pub const MINIMAX_M3: &str = include_str!("../specs/minimax_m3.json");
/// MiniMax-M4: MiniMax-M3's surface, whose checkpoints can drop the namespace
/// from a section's opener alone, mostly on a call the conversation history
/// names but the request does not declare. The model vendor's API reads that
/// turn as a call, so this document [parses a section opener without its
/// namespace](crate::FormatSpec::parses_section_opener_without_namespace)
/// when a namespaced invoke head follows it. It is otherwise byte for byte
/// MiniMax-M3's, so a grammar built from either admits the same calls.
pub const MINIMAX_M4: &str = include_str!("../specs/minimax_m4.json");
/// Muse Glimmer: a channelled turn — `<|start|>assistant to=RECIPIENT
/// <|message|> BODY <|eom|>` — whose `to=self` channel is reasoning, whose
/// `to=user` (or recipient-less) channel is the answer, and whose other
/// recipients are tool calls. The recipient arrives as text the begin marker
/// resolves (a special token, so its own text never arrives); the body is the
/// ATEM `<atem:` XML the parser reads at the close id. The generation prompt
/// ends at `<|start|>assistant`, so every turn begins with the model writing
/// its own header: `prompt_start: model_decides` under the template's
/// `adaptive` default. `<|eot|>` ends the turn; `<|eom|>` only closes a
/// channel, and the reasoning close shares it.
pub const MUSE: &str =
    include_str!("../../../../max/python/max/pipelines/architectures/muse_glimmer/formatspec.json");
/// Laguna S-2.1: GLM-5.3's surface over Laguna's own vocabulary -- a bare
/// function name between id-delivered `<tool_call>`/`</tool_call>` markers
/// followed by `<arg_key>K</arg_key><arg_value>V</arg_value>` pairs, string
/// values bare and every other type JSON.
///
/// The checkpoint's chat template is a GLM fork (`laguna_glm_thinking_v8`), so
/// the call frame and the `<think>` channel are GLM's term for term, reasoning
/// included: `enable_thinking` defaults to true, and the generation prompt
/// prefills `<think>` when thinking is on and `</think>` when it is off. Only
/// the token ids and the turn terminators differ -- `</assistant>` ends a turn
/// beside the end-of-text token.
///
/// The vocabulary is the one place the two families part on the surface
/// itself: it spells `<tool_call>` and `<think>` as single tokens, as GLM's
/// does, but has no token for `<arg_key>` or `</arg_value>` at any id, so the
/// argument markers are ordinary bytes -- `argument_markers: text`. See
/// [`ArgumentMarkers`](crate::ArgumentMarkers) for what that does to a bare
/// value's length bounds.
///
/// Two values here are the checkpoint's rather than the family's, so another
/// Laguna checkpoint needs a document of its own rather than an alias, which
/// would select *these* bytes: `reasoning.default`, which S-2.1's
/// `chat_template.jinja` fixes `on` by reading `enable_thinking |
/// default(true)`, and whether `</assistant>` is marked special, which S-2.1's
/// vocabulary does so a detokenizer drops its text before the parser sees it.
pub const LAGUNA: &str = include_str!(
    "../../../../max/python/max/pipelines/architectures/laguna_modulev3/formatspec.json"
);
/// Inkling: a tool call is `NAME<|content_invoke_tool_json|>{"name":NAME,
/// "args":{...}}<|end_message|>`. The name occurs bare and in the payload.
/// `<|end_message|>` closes every message type, so it closes reasoning and ends
/// a call. The prompt has no content-type token at its end, so the model opens
/// reasoning itself (`model_emits_open`). `<|content_text|>` opens a text
/// message. A `response_format` answer uses a text message, and the parser
/// routes the id to nothing.
pub const INKLING: &str =
    include_str!("../../../../max/python/max/pipelines/architectures/inkling/formatspec.json");

/// Beam-1.0: a Harmony turn as the checkpoint's `response_template` declares
/// it. The `analysis` message is reasoning and the `final` message the answer;
/// a call is an `analysis` message of its own, `<|start|>assistant to=NAME
/// <|channel|>analysis <|constrain|>xml<|message|>`, whose body is
/// `<rfl:parameter name="K">\nV\n</rfl:parameter>` parameters, closed by
/// `<|end|>` before a parallel call and by `<|call|>` after the last. Text
/// between messages is dropped.
///
/// Every marker is an ordinary added token (`special: false`), so it arrives
/// as decoded text and the walker reads the decoded output as the reference
/// parser (vLLM's `beam`) does. `<|return|>` and `<|call|>` also end the
/// output, so the terminators name them by id: the reference never sees the
/// one that ends it. No id marks which message a prompt left open either,
/// so a host lets the parser decode the prompt's end
/// ([`parser_after`](crate::parser_after)), and the output continues a
/// prefilled message. The grammar holds the turn from the message start a
/// template's generation prompt ends at, reasoning included, so nothing gates
/// it. A request whose tools are too large to fold within the planner's
/// size limit is planned as a pretokenized one is. A pretokenized prompt,
/// whose end the planner cannot read, is read but not constrained: it plans
/// no grammar, and a request that needs a grammar's guarantee (a
/// `response_format`, a required or named tool choice, a strict tool the
/// policy does not serve best effort, or at most one call) is refused.
pub const BEAM: &str = include_str!(
    "../../../../max/python/max/pipelines/architectures/beam_modulev3/formatspec.json"
);

/// Hy4 and Hy4-preview: GLM-5.3's bare-name call with `glm_xml` pairs, every
/// marker suffixed `:opensource`, and its calls wrapped in one
/// `<tool_calls:opensource>` section per turn. A value is typed by its
/// parameter's schema and stays text without one (`glm_xml_dialect: hy_v4`).
/// The reference is vLLM's `hy_v4` parsers at 7bce843: a key is the exact
/// property name, whitespace included; a call marker without its section is a
/// call; once a section or call opens, text outside a call is not content.
///
/// The generation prompt prefills `<think:opensource>` for the default
/// `reasoning_effort` and `<think:opensource></think:opensource>` for
/// `no_think`, so a certified prompt's tail resolves the initial state. The
/// section open also ends reasoning, where a forced call starts inside it.
/// Every marker is an ordinary added token (`special: false`): once reasoning
/// has closed, a later `<think:opensource>` is the text it spells.
///
/// Some readings differ from vLLM's on output no grammar shaped. Every call
/// marker ends reasoning, where vLLM keeps an unclosed thought's calls in the
/// thought. Whitespace between a key and its value, or text left in a call
/// body, still reads as a call, where vLLM's strict reading returns the whole
/// turn as content. An opener inside open reasoning is dropped, as vLLM's
/// streamed reading does; its blocking reading drops the text before it too.
/// Values a schema types through `enum`, `const`, `additionalProperties`, or a
/// `$ref` beside a `type` follow MAX Serve's rules, which vLLM leaves as text.
pub const HY_V4: &str =
    include_str!("../../../../max/python/max/pipelines/architectures/hy_v4/formatspec.json");

/// Ergo: a tool call is `<ctrl3>{"name":NAME,"arguments":{...}}<ctrl4>`, with
/// several calls per turn. Every marker is a special token, so the parser reads
/// the frame at the close id. The chat template writes the frame with compact
/// separators and the keys in insertion order, name first.
///
/// Reasoning is `<ctrl1>`...`<ctrl2>`, on by default. The generation prompt
/// ends with `<ctrl1>`, and `enable_thinking=false` adds `<ctrl2>` after it, so
/// a certified prompt's tail resolves the initial state. A call frame inside
/// open reasoning stays reasoning (`exit_on_call_markers: false`): vLLM's
/// Python parser (`vllm/parser/ergo.py`) drops its marker ids and keeps its
/// text there, and vLLM's Rust parser keeps the markers as reasoning text too.
/// The terminators are `<ctrl100>` and `<eos>`.
pub const ERGO: &str = include_str!(
    "../../../../max/python/max/pipelines/architectures/ergo_modulev3/formatspec.json"
);

#[cfg(test)]
mod tests {
    use formatspec_wire::TokenId;

    use super::*;
    use crate::{
        ArgumentMarkers, ArgumentSyntax, Envelope, Marker, PromptStart, ReasoningDefault, SpecId,
        SpecStore, ValueSeam, envelope::TextCall, spec_from_json,
    };

    /// Documents a self-contained architecture package ships as a byte copy of
    /// one in [`ALL`], by the key of the original. A copy gets no golden rows
    /// of its own, so it must stay equal to the original.
    const COPIES: &[(&str, &str)] = &[(
        "glm5_3",
        include_str!(
            "../../../../max/python/max/pipelines/architectures/glm5_next/formatspec.json"
        ),
    )];

    #[test]
    fn every_copy_equals_its_original() {
        for (key, copy) in COPIES {
            let (_, original) = ALL
                .iter()
                .find(|(k, _)| k == key)
                .unwrap_or_else(|| panic!("{key} is not in ALL"));
            assert_eq!(copy, original, "a copy of {key} drifted from it");
        }
    }

    /// A document embedded here but missing from [`ALL`] would get no golden
    /// rows. This file's own source is the list of what it embeds.
    #[test]
    fn every_embedded_document_is_in_all() {
        // A long path makes rustfmt break the call after its paren, so the
        // path may start on the next line.
        let embed = concat!("include_str!", "(");
        let embedded = include_str!("specs.rs")
            .split(embed)
            .skip(1)
            .filter(|rest| rest.trim_start().starts_with("\"../"))
            .count();
        assert_eq!(
            embedded,
            ALL.len() + COPIES.len(),
            "list each embedded document in ALL, or in COPIES"
        );
        for (i, (key, document)) in ALL.iter().enumerate() {
            assert!(
                ALL[..i].iter().all(|(k, d)| k != key && d != document),
                "{key} is listed twice"
            );
        }
    }

    /// Every `glm_xml` document states how its checkpoint's vocabulary spells
    /// the argument markers, because that is what decides whether a lower
    /// length bound on a bare value is a keyword the backend ignores or a trap
    /// it springs. The backend resolves those markers by their spelling at
    /// compile time, and nothing else in a document implies the answer, so
    /// the document states it and a new `glm_xml` one fails this test until
    /// its spelling is named here as well — the default is GLM's, and a
    /// vocabulary it is not true of must say so.
    ///
    /// GLM-5.3's `glm5` vocabulary encodes all four as single tokens, ids
    /// 154847-154850, which `tokenizer-core`'s `families::glm5` pins. Laguna's
    /// vocabulary has a token for none of them at any id, so its grammar
    /// matches them byte by byte.
    #[test]
    fn every_glm_xml_document_states_how_its_markers_are_spelled() {
        let stated: Vec<(&str, ArgumentMarkers)> = ALL
            .iter()
            .map(|(key, document)| (*key, spec_from_json(document).expect("valid")))
            .filter(|(_, spec)| spec.argument_syntax() == ArgumentSyntax::GlmXml)
            .map(|(key, spec)| (key, spec.argument_markers()))
            .collect();
        assert_eq!(
            stated,
            [
                ("glm5_3", ArgumentMarkers::Tokens),
                ("laguna", ArgumentMarkers::Text),
                ("hy_v4", ArgumentMarkers::Tokens),
            ]
        );
    }

    /// A shipped document must load through the production path, or a host
    /// discovers it at first request instead of at bring-up.
    #[test]
    fn every_shipped_spec_loads() {
        for (key, document) in ALL {
            if let Err(error) = spec_from_json(document) {
                panic!("the shipped {key} spec does not load: {error}");
            }
        }
    }

    /// MAX Serve parses a request that declares no tools for MiniMax-M3 alone,
    /// so no shipped document but M3's and M4's may read calls without tools.
    #[test]
    fn only_minimax_reads_calls_without_tools() {
        for (key, document) in ALL {
            let spec = spec_from_json(document).expect("a shipped spec loads");
            assert_eq!(
                spec.parses_calls_without_tools(),
                ["minimax_m3", "minimax_m4"].contains(key),
                "{key}"
            );
        }
    }

    /// Only MiniMax-M4's checkpoints are known to drop a section opener's
    /// namespace, so no other shipped document may read a bare opener.
    #[test]
    fn only_minimax_m4_reads_a_section_opener_without_its_namespace() {
        for (key, document) in ALL {
            let spec = spec_from_json(document).expect("a shipped spec loads");
            assert_eq!(
                spec.parses_section_opener_without_namespace(),
                *key == "minimax_m4",
                "{key}"
            );
        }
    }

    /// M4's document is M3's with the bare-opener field set, and nothing else.
    #[test]
    fn minimax_m4_is_minimax_m3_reading_a_bare_section_opener() {
        let mut m4: serde_json::Value =
            serde_json::from_str(MINIMAX_M4).expect("the shipped MiniMax-M4 spec is JSON");
        let m3: serde_json::Value =
            serde_json::from_str(MINIMAX_M3).expect("the shipped MiniMax-M3 spec is JSON");
        let field = m4
            .as_object_mut()
            .expect("an object")
            .remove("parses_section_opener_without_namespace");
        assert_eq!(field, Some(serde_json::Value::Bool(true)));
        assert_eq!(m4, m3);
    }

    /// The replay rule (AGENT-923) is derived from the surface: every
    /// shipped reasoning model whose close can stray into the answer after a
    /// call has it, and a channel or Harmony turn (Muse, Beam), a close that
    /// also ends a call (Inkling), or a document with no reasoning channel at
    /// all (Qwen3-VL) does not.
    #[test]
    fn the_replay_rule_follows_the_surface() {
        let off = ["muse", "beam", "inkling", "qwen3_vl"];
        for (key, document) in ALL {
            let spec = spec_from_json(document).expect("a shipped spec loads");
            assert_eq!(spec.drops_replayed_calls(), !off.contains(key), "{key}");
        }
        let mut no_reasoning: serde_json::Value =
            serde_json::from_str(NEMOTRON_3_5).expect("a shipped spec is JSON");
        no_reasoning
            .as_object_mut()
            .expect("an object")
            .remove("reasoning");
        let spec = spec_from_json(&no_reasoning.to_string()).expect("valid without reasoning");
        assert!(!spec.drops_replayed_calls());
    }

    #[test]
    fn a_shipped_spec_registers_by_content() {
        let mut store = SpecStore::new();
        let id = store.register_json(GEMMA4).expect("registers");
        assert_eq!(store.register_json(GEMMA4).expect("idempotent"), id);
        assert!(store.get(id).is_some());
    }

    /// The surface facts a host's grammar and parser both read. Pinned here so a
    /// change to the document is a deliberate edit to this test, not a silent
    /// change to what Gemma 4 accepts.
    #[test]
    fn gemma4_describes_an_id_delimited_key_value_call() {
        let spec = spec_from_json(GEMMA4).expect("valid");
        assert_eq!(*spec.call_begin(), Marker::id(48, "<|tool_call>"));
        assert_eq!(*spec.call_end(), Marker::id(49, "<tool_call|>"));
        assert_eq!(spec.argument_syntax(), ArgumentSyntax::KeyValue);
        assert!(spec.uses_id_markers(), "markers arrive as token ids");
        let terminators: Vec<Option<TokenId>> =
            spec.terminators().iter().map(Marker::token_id).collect();
        assert_eq!(
            terminators,
            [Some(TokenId(106)), Some(TokenId(50))],
            "turn end, tool response"
        );
    }

    #[test]
    fn the_gemma4_document_still_addresses_the_same_spec_id() {
        let document: serde_json::Value =
            serde_json::from_str(GEMMA4).expect("the shipped Gemma 4 spec is JSON");
        assert_eq!(
            SpecId::of(&document).as_hex(),
            "0857bf5c7a7e32a11d4703cf36df37e66164bc6ba194703280a89d8f096b5f34"
        );
    }

    /// The surface facts a host's grammar and parser both read. Pinned here so a
    /// change to the document is a deliberate edit to this test, not a silent
    /// change to what Qwen 3.5 accepts. The call frame is `<function=NAME>`
    /// wrapped by `<tool_call>`/`</tool_call>`, which only a `FunctionTag` name
    /// layout expresses — and that layout is text-delivered only (see
    /// `envelope::text_frame`), so every marker here is a decoded-text marker
    /// even though this checkpoint's tokenizer happens to carry dedicated ids
    /// for some of them.
    #[test]
    fn qwen3_5_describes_a_text_delimited_function_tag_call() {
        let spec = spec_from_json(QWEN3_5).expect("valid");
        assert_eq!(*spec.call_begin(), Marker::text("<tool_call>"));
        assert_eq!(*spec.call_end(), Marker::text("</tool_call>"));
        assert_eq!(spec.argument_syntax(), ArgumentSyntax::ParameterTags);
        assert_eq!(
            spec.value_seam(),
            ValueSeam::OneWhitespace,
            "`\n` on each side"
        );
        assert!(!spec.uses_id_markers(), "markers arrive as decoded text");

        let reasoning = spec.reasoning().expect("qwen 3.5 reasons");
        assert_eq!(reasoning.open, Marker::text("<think>"));
        assert_eq!(reasoning.close, Marker::text("</think>"));
        assert_eq!(reasoning.default, ReasoningDefault::On);
        // The reasoning-leak fix (parse::tests::
        // qwen3_5_seeded_active_reasoning_starts_without_a_generated_opener)
        // depends on exactly these two fields together: prefilled_when_on is
        // what makes an unspecified request start Active, and an empty
        // strip_prefix is what lets the model's own generated text (which
        // never re-emits the prefilled opener) flow straight into
        // reasoning_content with nothing stripped. Pinned so an accidental
        // edit to either can't silently reintroduce the leak.
        assert_eq!(reasoning.prompt_start, PromptStart::PrefilledWhenOn);
        assert_eq!(reasoning.strip_prefix, "");

        let terminators: Vec<&str> = spec.terminators().iter().map(Marker::spelling).collect();
        assert_eq!(terminators, ["<|im_end|>"], "ChatML turn end");
    }

    #[test]
    fn qwen3_5_frame_reconstructs_the_chat_templates_own_bytes() {
        let spec = spec_from_json(QWEN3_5).expect("valid");
        let Envelope::TextIncremental(envelope) = spec.envelope() else {
            panic!("qwen 3.5 delivers its markers as text");
        };
        let TextCall::FunctionTag {
            begin,
            ws,
            open_prefix,
            open_suffix,
            close,
            end,
            name: _,
        } = &envelope.call
        else {
            panic!("qwen 3.5 frames its name with a function tag");
        };
        assert_eq!(*ws, 1);
        assert_eq!(open_prefix, "<function=");
        assert_eq!(open_suffix, ">");
        assert_eq!(close, "</function>");

        let frame = |name: &str, body: &str| {
            let seam = "\n".repeat(*ws as usize);
            format!(
                "{}{seam}{open_prefix}{name}{open_suffix}{seam}{body}{close}{seam}{}",
                begin.spelling(),
                end.spelling()
            )
        };
        assert_eq!(
            frame("ping", ""),
            "<tool_call>\n<function=ping>\n</function>\n</tool_call>"
        );
        assert_eq!(
            frame("get_weather", "<parameter=city>\nParis\n</parameter>\n"),
            "<tool_call>\n<function=get_weather>\n\
             <parameter=city>\nParis\n</parameter>\n\
             </function>\n</tool_call>"
        );
    }

    #[test]
    fn the_minimax_m3_document_still_addresses_the_same_spec_id() {
        let document: serde_json::Value =
            serde_json::from_str(MINIMAX_M3).expect("the shipped MiniMax-M3 spec is JSON");
        assert_eq!(
            SpecId::of(&document).as_hex(),
            "da1431bea378c57be377567a812b115a6cf4ba44bdf6f671194b580b62a3a788"
        );
    }

    /// The surface facts a host's grammar and parser both read, pinned against
    /// the checkpoint's own ids (`tokenizer.json` added tokens 200020, 200052,
    /// 200053 and 200058 to 200060). Every marker but `[e~[` is
    /// `special: false` there, so each is text where it is not structural.
    #[test]
    fn minimax_m3_describes_a_namespace_section_batch() {
        let spec = spec_from_json(MINIMAX_M3).expect("valid");
        assert_eq!(*spec.call_begin(), Marker::plain_id(200_052, "<tool_call>"));
        assert_eq!(*spec.call_end(), Marker::plain_id(200_053, "</tool_call>"));
        assert_eq!(spec.argument_syntax(), ArgumentSyntax::NamespaceXml);
        assert!(spec.uses_id_markers());
        let Envelope::SectionBatch(batch) = spec.envelope() else {
            panic!("MiniMax-M3 batches its invokes in one section");
        };
        assert_eq!(batch.ns_token, TokenId(200_058));
        assert_eq!(batch.ns_text, "]<]minimax[>[");

        let reasoning = spec.reasoning().expect("MiniMax-M3 reasons");
        assert_eq!(reasoning.open, Marker::plain_id(200_059, "<mm:think>"));
        assert_eq!(reasoning.close, Marker::plain_id(200_060, "</mm:think>"));
        assert_eq!(reasoning.default, ReasoningDefault::Adaptive);
        assert_eq!(reasoning.prompt_start, PromptStart::PrefilledWhenOn);
        assert!(
            reasoning.close_suffix.is_empty(),
            "content follows the close directly"
        );

        let terminators: Vec<Option<TokenId>> =
            spec.terminators().iter().map(Marker::token_id).collect();
        assert_eq!(
            terminators,
            [Some(TokenId(200_020))],
            "`[e~[` ends the turn"
        );
    }

    /// The frame spells exactly what the chat template writes for a call in
    /// history, so a grammar built from it admits what the model was trained on.
    #[test]
    fn minimax_m3_frame_reconstructs_the_chat_templates_own_bytes() {
        let spec = spec_from_json(MINIMAX_M3).expect("valid");
        let Envelope::SectionBatch(batch) = spec.envelope() else {
            panic!("a section batch");
        };
        let ns = &batch.ns_text;
        let invoke = |name: &str, body: &str| {
            format!(
                "{ns}{}{}{}{body}{ns}{}\n",
                batch.call.invoke_prefix,
                batch.call.name.render(name),
                batch.call.invoke_suffix,
                batch.call.invoke_close,
            )
        };
        let section = format!(
            "{ns}{}\n{}{ns}{}",
            batch.section.begin.spelling(),
            invoke("get_weather", &format!("{ns}<city>SF{ns}</city>")),
            batch.section.end.spelling()
        );
        assert_eq!(
            section,
            "]<]minimax[>[<tool_call>\n]<]minimax[>[<invoke name=\"get_weather\">\
             ]<]minimax[>[<city>SF]<]minimax[>[</city>]<]minimax[>[</invoke>\n\
             ]<]minimax[>[</tool_call>"
        );
    }

    /// Adaptive is `ModelDecides`; enabled and disabled are read off the
    /// template's own prefill at the prompt tail.
    #[test]
    fn minimax_m3_resolves_each_thinking_mode_from_its_prompt_tail() {
        let spec = spec_from_json(MINIMAX_M3).expect("valid");
        let resolve = |intent, tail: &[u32]| {
            crate::resolve_reasoning(
                &spec,
                intent,
                &crate::PromptContext {
                    token_ids: tail,
                    origin: crate::PromptOrigin::CertifiedTemplate,
                    explicit_initial_state: None,
                },
            )
            .expect("resolves")
            .initial_state
        };
        // `]~b]ai\n` then the mode's prefill.
        let ai = [200_019, 1361, 10];
        assert_eq!(
            resolve(crate::ReasoningIntent::On, &[&ai[..], &[200_059]].concat()),
            crate::InitialReasoningState::Active
        );
        assert_eq!(
            resolve(crate::ReasoningIntent::Off, &[&ai[..], &[200_060]].concat()),
            crate::InitialReasoningState::Inactive
        );
        assert_eq!(
            resolve(crate::ReasoningIntent::Unspecified, &ai),
            crate::InitialReasoningState::ModelDecides
        );
    }

    /// A text-delivered reasoning channel gives the reverse prompt-tail scan
    /// nothing to match (it compares token ids), so a pretokenized prompt
    /// cannot refine the `On` + prefilled-open contract and FormatSpec refuses
    /// to guess. Gemma 4 never reaches this because its reasoning default is
    /// `off`, making its contract `Inactive` with or without evidence. Pinned
    /// so the requirement on a raw-token-id host is a documented contract
    /// rather than a 400 discovered in production.
    #[test]
    fn qwen3_5_pretokenized_reasoning_needs_an_explicit_initial_state() {
        let spec = spec_from_json(QWEN3_5).expect("valid");
        let bare = crate::PromptContext {
            token_ids: &[1, 2, 3],
            origin: crate::PromptOrigin::Pretokenized,
            explicit_initial_state: None,
        };
        assert_eq!(
            crate::resolve_reasoning(&spec, crate::ReasoningIntent::Unspecified, &bare)
                .unwrap_err(),
            crate::ReasoningResolveError::AmbiguousPretokenizedState,
        );

        let resolved = crate::resolve_reasoning(
            &spec,
            crate::ReasoningIntent::Unspecified,
            &crate::PromptContext {
                explicit_initial_state: Some(crate::InitialReasoningState::Active),
                ..bare
            },
        )
        .expect("an explicit state is what a pretokenized caller must supply");
        assert_eq!(resolved.initial_state, crate::InitialReasoningState::Active);
    }

    /// The companion to the field pin above: proves the fields actually cause
    /// an unspecified request to resolve Active from the shipped document
    /// alone, not from a seed a test supplies by hand (parse::tests drives
    /// the walker with a manually-seeded state, which is the right level for
    /// walker-focused tests but doesn't exercise this derivation).
    #[test]
    fn qwen3_5_s_own_fields_resolve_an_unspecified_request_to_active() {
        let spec = spec_from_json(QWEN3_5).expect("valid");
        let resolved = crate::resolve_reasoning(
            &spec,
            crate::ReasoningIntent::Unspecified,
            &crate::PromptContext {
                token_ids: &[],
                origin: crate::PromptOrigin::CertifiedTemplate,
                explicit_initial_state: None,
            },
        )
        .expect("qwen 3.5 resolves reasoning for an unspecified request");
        assert_eq!(resolved.mode, crate::ReasoningMode::On);
        assert_eq!(resolved.initial_state, crate::InitialReasoningState::Active);
    }

    #[test]
    fn the_mimo_v2_document_still_addresses_the_same_spec_id() {
        let document: serde_json::Value =
            serde_json::from_str(MIMO_V2).expect("the shipped MiMo-V2 spec is JSON");
        assert_eq!(
            SpecId::of(&document).as_hex(),
            "63289c260eba29be4e708b9f3b376a7efdd89521e8a226ff3d7fe3e9ccf912e3"
        );
    }

    /// The call surface is Qwen 3.5's; only the three reasoning seams and the
    /// value seam differ, and all four follow MiMo's chat template: its
    /// generation prompt writes no `<think>`, it joins the reasoning to
    /// `</think>` and `</think>` to the answer with nothing between, and it
    /// writes each value raw. Its markers also name the tokens MiMo's
    /// tokenizer spells them with in a prompt. JSON whitespace also differs:
    /// Qwen's moved to spaced alone, since MiMo has not been measured under
    /// it.
    #[test]
    fn mimo_v2_is_qwen3_5_with_the_model_opening_its_reasoning() {
        let mut mimo: serde_json::Value = serde_json::from_str(MIMO_V2).expect("JSON");
        let qwen: serde_json::Value = serde_json::from_str(QWEN3_5).expect("JSON");
        assert_eq!(mimo["reasoning"]["prompt_start"], "model_emits_open");
        assert_eq!(mimo["reasoning"]["close_suffix"], "");
        assert!(mimo["reasoning"].get("strip_suffix").is_none());
        assert_eq!(mimo["value_seam"], "empty");
        assert!(qwen.get("value_seam").is_none());
        assert_eq!(mimo["json_whitespace"], "compact");
        assert_eq!(qwen["json_whitespace"], "spaced");
        // MiMo's template renders values with `tojson`, so it turns off the
        // Python literals Qwen's `| string` template takes by default.
        assert_eq!(mimo["python_literal_values"], false);
        assert!(qwen.get("python_literal_values").is_none());
        mimo["json_whitespace"] = qwen["json_whitespace"].clone();
        mimo["reasoning"]["prompt_start"] = qwen["reasoning"]["prompt_start"].clone();
        mimo["reasoning"]["close_suffix"] = qwen["reasoning"]["close_suffix"].clone();
        mimo["reasoning"]["strip_suffix"] = qwen["reasoning"]["strip_suffix"].clone();
        let mimo_fields = mimo.as_object_mut().expect("an object");
        mimo_fields.remove("value_seam");
        mimo_fields.remove("python_literal_values");
        for pointer in [
            "/call/begin",
            "/call/end",
            "/reasoning/open",
            "/reasoning/close",
            "/terminators/0",
        ] {
            let marker = mimo
                .pointer_mut(pointer)
                .and_then(serde_json::Value::as_object_mut)
                .expect("a marker");
            assert!(marker.remove("prompt_id").is_some(), "{pointer}");
        }
        assert_eq!(mimo, qwen);
    }

    /// MiMo's tokenizer spells the call and reasoning markers as dedicated
    /// plain tokens (151657, 151658, 151667, 151668), but they stay text
    /// markers: a `FunctionTag` frame is text-delivered only, and the reasoning
    /// gate scans a text channel for the call marker that ends it only when the
    /// channel is text-delivered too. Those ids, and the turn end's 151645, are
    /// the markers' prompt ids, which only the prompt-tail scan reads.
    #[test]
    fn mimo_v2_describes_a_text_delimited_call_and_a_model_opened_channel() {
        let spec = spec_from_json(MIMO_V2).expect("valid");
        assert_eq!(
            *spec.call_begin(),
            Marker::text_with_prompt_id("<tool_call>", 151_657)
        );
        assert_eq!(
            *spec.call_end(),
            Marker::text_with_prompt_id("</tool_call>", 151_658)
        );
        assert_eq!(spec.argument_syntax(), ArgumentSyntax::ParameterTags);
        assert_eq!(spec.value_seam(), ValueSeam::Empty);
        assert!(!spec.uses_id_markers(), "markers arrive as decoded text");

        let reasoning = spec.reasoning().expect("MiMo-V2 reasons");
        assert_eq!(
            reasoning.open,
            Marker::text_with_prompt_id("<think>", 151_667)
        );
        assert_eq!(
            reasoning.close,
            Marker::text_with_prompt_id("</think>", 151_668)
        );
        assert_eq!(reasoning.default, ReasoningDefault::On);
        assert_eq!(reasoning.prompt_start, PromptStart::ModelEmitsOpen);
        assert_eq!(reasoning.strip_prefix, "");
        assert_eq!(reasoning.close_suffix, "");

        assert_eq!(
            spec.terminators(),
            [Marker::text_with_prompt_id("<|im_end|>", 151_645)],
            "ChatML turn end"
        );
    }

    /// The template's own call, from `render_tool_calls`: every seam the
    /// version-1 frame allows one whitespace character at is empty.
    #[test]
    fn mimo_v2_frame_reconstructs_the_chat_templates_own_bytes() {
        let spec = spec_from_json(MIMO_V2).expect("valid");
        let Envelope::TextIncremental(envelope) = spec.envelope() else {
            panic!("MiMo-V2 delivers its markers as text");
        };
        let TextCall::FunctionTag {
            begin,
            ws,
            open_prefix,
            open_suffix,
            close,
            end,
            name: _,
        } = &envelope.call
        else {
            panic!("MiMo-V2 frames its name with a function tag");
        };
        assert_eq!(*ws, 1, "the frame admits the template's zero-width seams");
        let frame = |name: &str, body: &str| {
            format!(
                "{}{open_prefix}{name}{open_suffix}{body}{close}{}",
                begin.spelling(),
                end.spelling()
            )
        };
        assert_eq!(
            frame("get_weather", "<parameter=city>Paris</parameter>"),
            "<tool_call><function=get_weather><parameter=city>Paris</parameter>\
             </function></tool_call>"
        );
    }

    /// With the opener the model's to write, every request starts outside the
    /// block, from any prompt origin.
    #[test]
    fn mimo_v2_starts_every_turn_outside_the_reasoning_block() {
        let spec = spec_from_json(MIMO_V2).expect("valid");
        for (intent, mode) in [
            (
                crate::ReasoningIntent::Unspecified,
                crate::ReasoningMode::On,
            ),
            (crate::ReasoningIntent::On, crate::ReasoningMode::On),
            (crate::ReasoningIntent::Off, crate::ReasoningMode::Off),
        ] {
            for origin in [
                crate::PromptOrigin::CertifiedTemplate,
                crate::PromptOrigin::CustomTemplate,
                crate::PromptOrigin::Pretokenized,
            ] {
                let resolved = crate::resolve_reasoning(
                    &spec,
                    intent,
                    &crate::PromptContext {
                        token_ids: &[151_644, 77_091, 198],
                        origin,
                        explicit_initial_state: None,
                    },
                )
                .unwrap_or_else(|e| panic!("{intent:?} from {origin:?}: {e}"));
                assert_eq!(resolved.mode, mode, "{intent:?} from {origin:?}");
                assert_eq!(
                    resolved.initial_state,
                    crate::InitialReasoningState::Inactive,
                    "{intent:?} from {origin:?}"
                );
            }
        }
    }

    /// A pretokenized prompt that ends by prefilling `<think>` (151667) has
    /// opened the block, so the reasoning the model writes next is reasoning.
    /// The markers' prompt ids are what let the scan see it, and the turn end
    /// (151645) is what stops it at the last turn: a `<think>` typed into a user
    /// message sits behind one. Ids 1 to 9 stand for ordinary text.
    #[test]
    fn mimo_v2_sees_a_prefilled_opener_in_a_pretokenized_prompt() {
        use crate::InitialReasoningState::{Active, Inactive};

        const GENERATION_PROMPT: [u32; 3] = [151_644, 77_091, 198];
        const OPEN: u32 = 151_667;
        const CLOSE: u32 = 151_668;
        const TURN_END: u32 = 151_645;
        let spec = spec_from_json(MIMO_V2).expect("valid");
        let user_typed_open = [151_644, 1, 198, 2, OPEN, 3, TURN_END, 198];
        let closed_history = [151_644, 77_091, 198, OPEN, 4, CLOSE, 5, TURN_END, 198];
        for (tail, state) in [
            (vec![OPEN], Active),
            (vec![OPEN, 6, 7], Active),
            (vec![OPEN, 6, CLOSE, 8], Inactive),
            (vec![OPEN, CLOSE], Inactive),
            (vec![OPEN, 6, 151_657], Inactive),
            (Vec::new(), Inactive),
        ] {
            for history in [&user_typed_open[..], &closed_history[..]] {
                let token_ids: Vec<u32> = history
                    .iter()
                    .chain(&GENERATION_PROMPT)
                    .chain(&tail)
                    .copied()
                    .collect();
                for origin in [
                    crate::PromptOrigin::Pretokenized,
                    crate::PromptOrigin::CertifiedTemplate,
                ] {
                    let resolved = crate::resolve_reasoning(
                        &spec,
                        crate::ReasoningIntent::Unspecified,
                        &crate::PromptContext {
                            token_ids: &token_ids,
                            origin,
                            explicit_initial_state: None,
                        },
                    )
                    .expect("a MiMo prompt resolves");
                    assert_eq!(
                        resolved.initial_state, state,
                        "{token_ids:?} from {origin:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn the_lfm3_document_still_addresses_the_same_spec_id() {
        let document: serde_json::Value =
            serde_json::from_str(LFM3).expect("the shipped LFM3 spec is JSON");
        assert_eq!(
            SpecId::of(&document).as_hex(),
            "aeafbe88a520b132c0d8ffcb439ad0ce26739f3f941136b25c8a49b1bb35b841"
        );
    }

    /// The call surface, seams and JSON whitespace are Qwen 3.5's; only the
    /// reasoning trailers differ, since LFM3's template joins the reasoning to
    /// `</think>` and `</think>` to the answer with nothing between. Its
    /// markers also name the tokens LFM3's tokenizer spells them with.
    #[test]
    fn lfm3_is_qwen3_5_with_bare_reasoning_seams() {
        let mut lfm3: serde_json::Value = serde_json::from_str(LFM3).expect("JSON");
        let qwen: serde_json::Value = serde_json::from_str(QWEN3_5).expect("JSON");
        assert_eq!(lfm3["reasoning"]["close_suffix"], "");
        assert!(lfm3["reasoning"].get("strip_suffix").is_none());
        lfm3["reasoning"]["close_suffix"] = qwen["reasoning"]["close_suffix"].clone();
        lfm3["reasoning"]["strip_suffix"] = qwen["reasoning"]["strip_suffix"].clone();
        for pointer in [
            "/call/begin",
            "/call/end",
            "/reasoning/open",
            "/reasoning/close",
            "/terminators/0",
        ] {
            let marker = lfm3
                .pointer_mut(pointer)
                .and_then(serde_json::Value::as_object_mut)
                .expect("a marker");
            assert!(marker.remove("prompt_id").is_some(), "{pointer}");
        }
        assert_eq!(lfm3, qwen);
    }

    /// The call surface, seams and JSON whitespace are Qwen 3.5's; only the
    /// reasoning trailers differ. Nemotron's template writes `</think>\n`
    /// before a call and `</think>` straight before an answer, so the close
    /// suffix is one optional newline rather than Qwen's required blank line,
    /// and it replays reasoning as `<think>\nR</think>` with no trailer to
    /// strip. Its markers also name the tokens Nemotron's tokenizer spells
    /// them with.
    #[test]
    fn nemotron_3_5_is_qwen3_5_with_an_optional_single_newline_close() {
        let mut nemotron: serde_json::Value = serde_json::from_str(NEMOTRON_3_5).expect("JSON");
        let qwen: serde_json::Value = serde_json::from_str(QWEN3_5).expect("JSON");
        assert_eq!(nemotron["reasoning"]["close_suffix"], "\n");
        assert_eq!(qwen["reasoning"]["close_suffix"], "\n\n");
        assert_eq!(nemotron["reasoning"]["close_suffix_optional"], true);
        assert!(qwen["reasoning"].get("close_suffix_optional").is_none());
        assert!(nemotron["reasoning"].get("strip_suffix").is_none());
        nemotron["reasoning"]["close_suffix"] = qwen["reasoning"]["close_suffix"].clone();
        nemotron["reasoning"]["strip_suffix"] = qwen["reasoning"]["strip_suffix"].clone();
        nemotron["reasoning"]
            .as_object_mut()
            .expect("an object")
            .remove("close_suffix_optional");
        for (pointer, id) in [
            ("/call/begin", 14),
            ("/call/end", 15),
            ("/reasoning/open", 12),
            ("/reasoning/close", 13),
            ("/terminators/0", 11),
        ] {
            let marker = nemotron
                .pointer_mut(pointer)
                .and_then(serde_json::Value::as_object_mut)
                .expect("a marker");
            assert_eq!(marker.remove("prompt_id"), Some(id.into()), "{pointer}");
        }
        assert_eq!(nemotron, qwen);
    }

    /// The generation prompt prefills `<think>\n` to reason and
    /// `<think></think>` not to, and the markers' prompt ids are what let the
    /// prompt's tail say which. `<|im_start|>assistant\n` is 10, 1503, 19464,
    /// 1010; `<|im_end|>` (11) stops the scan at the last turn, so a `<think>`
    /// in an earlier turn decides nothing. Ids 2000 to 2009 stand for text.
    #[test]
    fn nemotron_3_5_reads_the_reasoning_state_from_its_prefill() {
        use crate::InitialReasoningState::{Active, Inactive};

        const GENERATION_PROMPT: [u32; 4] = [10, 1503, 19_464, 1010];
        const OPEN: u32 = 12;
        const CLOSE: u32 = 13;
        const TURN_END: u32 = 11;
        let spec = spec_from_json(NEMOTRON_3_5).expect("valid");
        let user_typed_open = [10, 2001, 1010, 2002, OPEN, 2003, TURN_END, 1010];
        let closed_history = [
            10, 1503, 19_464, 1010, OPEN, 2004, CLOSE, 2005, TURN_END, 1010,
        ];
        for (tail, state) in [(vec![OPEN, 1010], Active), (vec![OPEN, CLOSE], Inactive)] {
            for history in [&user_typed_open[..], &closed_history[..]] {
                let token_ids: Vec<u32> = history
                    .iter()
                    .chain(&GENERATION_PROMPT)
                    .chain(&tail)
                    .copied()
                    .collect();
                for origin in [
                    crate::PromptOrigin::Pretokenized,
                    crate::PromptOrigin::CertifiedTemplate,
                ] {
                    let resolved = crate::resolve_reasoning(
                        &spec,
                        crate::ReasoningIntent::Unspecified,
                        &crate::PromptContext {
                            token_ids: &token_ids,
                            origin,
                            explicit_initial_state: None,
                        },
                    )
                    .expect("a Nemotron prompt resolves");
                    assert_eq!(
                        resolved.initial_state, state,
                        "{token_ids:?} from {origin:?}"
                    );
                }
            }
        }
    }

    /// The generation prompt prefills `<think>` (124901) to reason and
    /// `<think></think>` not to, so a pretokenized prompt's tail says which.
    /// `<|im_start|>assistant\n` is 124899, 63514, 207.
    #[test]
    fn lfm3_resolves_a_pretokenized_prompt_from_its_prefill() {
        use crate::InitialReasoningState::{Active, Inactive};

        const GENERATION_PROMPT: [u32; 3] = [124_899, 63_514, 207];
        const OPEN: u32 = 124_901;
        const CLOSE: u32 = 124_902;
        let spec = spec_from_json(LFM3).expect("valid");
        for (tail, state) in [(vec![OPEN], Active), (vec![OPEN, CLOSE], Inactive)] {
            let token_ids: Vec<u32> = GENERATION_PROMPT.iter().chain(&tail).copied().collect();
            let resolved = crate::resolve_reasoning(
                &spec,
                crate::ReasoningIntent::Unspecified,
                &crate::PromptContext {
                    token_ids: &token_ids,
                    origin: crate::PromptOrigin::Pretokenized,
                    explicit_initial_state: None,
                },
            )
            .expect("an LFM3 prompt resolves");
            assert_eq!(resolved.initial_state, state, "{token_ids:?}");
        }
    }

    /// A shipped document must load through the production path, or a host
    /// discovers it at first request instead of at bring-up.
    #[test]
    fn the_glm5_3_spec_loads() {
        spec_from_json(GLM5_3).expect("the shipped GLM-5.3 spec is valid");
    }

    /// The surface facts a host's grammar and parser both read, read off the
    /// nvidia checkpoint's own tables: the call markers and the argument
    /// markers are single plain tokens (ids 154841-154850 — the vocabulary
    /// marks only 154820-154837 special), the reasoning pair are 154841/154842,
    /// and the terminators are the checkpoint's three `eos_token_id`s. Pinned
    /// here so a change to the document is a deliberate edit to this test,
    /// not a silent change to what GLM-5.3 accepts.
    #[test]
    fn glm5_3_describes_an_id_delivered_bare_then_args_call() {
        let spec = spec_from_json(GLM5_3).expect("valid");
        assert_eq!(*spec.call_begin(), Marker::plain_id(154_843, "<tool_call>"));
        assert_eq!(*spec.call_end(), Marker::plain_id(154_844, "</tool_call>"));
        assert_eq!(spec.argument_syntax(), ArgumentSyntax::GlmXml);
        assert!(spec.uses_id_markers(), "markers arrive as token ids");
        assert!(
            spec.sep().is_none(),
            "the name ends at the first argument marker"
        );

        let reasoning = spec.reasoning().expect("GLM-5.3 reasons");
        assert_eq!(reasoning.open, Marker::plain_id(154_841, "<think>"));
        assert_eq!(reasoning.close, Marker::plain_id(154_842, "</think>"));
        assert_eq!(reasoning.default, ReasoningDefault::On);
        assert_eq!(reasoning.prompt_start, PromptStart::PrefilledWhenOn);
        assert_eq!(reasoning.close_suffix, "");

        let terminators: Vec<Option<TokenId>> =
            spec.terminators().iter().map(Marker::token_id).collect();
        assert_eq!(
            terminators,
            [
                Some(TokenId(154_820)),
                Some(TokenId(154_827)),
                Some(TokenId(154_829))
            ],
            "the checkpoint's eos_token_ids"
        );
    }

    /// An unspecified request starts inside the reasoning block the template
    /// prefilled, so the first thing the model writes is reasoning until it
    /// closes the block or opens a call.
    #[test]
    fn glm5_3_starts_every_unspecified_turn_inside_the_reasoning_block() {
        let spec = spec_from_json(GLM5_3).expect("valid");
        let resolved = crate::resolve_reasoning(
            &spec,
            crate::ReasoningIntent::Unspecified,
            &crate::PromptContext {
                token_ids: &[],
                origin: crate::PromptOrigin::CertifiedTemplate,
                explicit_initial_state: None,
            },
        )
        .expect("GLM-5.3 resolves reasoning for an unspecified request");
        assert_eq!(resolved.mode, crate::ReasoningMode::On);
        assert_eq!(resolved.initial_state, crate::InitialReasoningState::Active);
    }

    /// The id is what says two hosts hold the same surface, so it has to be
    /// the digest `formatspec` publishes and not merely something stable
    /// within this build.
    #[test]
    fn the_glm5_3_document_still_addresses_the_same_spec_id() {
        let document: serde_json::Value =
            serde_json::from_str(GLM5_3).expect("the shipped GLM-5.3 spec is JSON");
        assert_eq!(
            SpecId::of(&document).as_hex(),
            "aee7321aa7f6921e01ca0058bc3f74a06d57547b697f655ca6ca3cba09743fe7"
        );
    }

    /// The surface facts a host's grammar and parser both read, read off the
    /// checkpoint's own tables: the channel markers are the special tokens
    /// 200023 (`<|message|>`, opens a channel) and 200007 (`<|eom|>`, closes
    /// it), the turn ends on `<|eot|>` (200008, also in the checkpoint's
    /// `eos_token_id` list), and the ATEM namespace `<atem:` is plain text
    /// the tokenizer splits across several tokens (40, 33255, 38) — no
    /// dedicated id, so it is a text marker and the fold triggers on the
    /// `<atem:function_calls>` string.
    #[test]
    fn muse_describes_a_channelled_tool_call_with_an_atem_body() {
        let spec = spec_from_json(MUSE).expect("valid");
        assert_eq!(
            *spec.call_begin(),
            Marker::id(200_023, "<|message|>"),
            "a channel opens on the begin-of-body token"
        );
        assert_eq!(
            *spec.call_end(),
            Marker::id(200_007, "<|eom|>"),
            "a channel closes on the end-of-message token"
        );
        assert_eq!(spec.argument_syntax(), ArgumentSyntax::NamespaceXml);
        assert!(spec.uses_id_markers());
        assert_eq!(spec.namespace().map(Marker::spelling), Some("<atem:"));

        let reasoning = spec.reasoning().expect("Muse reasons");
        // The prompt tail resolves a turn the template ended at
        // `<|start|>assistant`: the model writes the recipient itself.
        assert_eq!(reasoning.prompt_start, PromptStart::ModelDecides);
        assert_eq!(reasoning.default, ReasoningDefault::Adaptive);
        assert_eq!(reasoning.close, Marker::id(200_007, "<|eom|>"));
        assert_eq!(
            reasoning.open,
            Marker::text_with_prompt_id("to=self<|message|>", 200_023)
        );
        assert_eq!(reasoning.strip_prefix, "");

        let terminators: Vec<Option<TokenId>> =
            spec.terminators().iter().map(Marker::token_id).collect();
        assert_eq!(
            terminators,
            [Some(TokenId(200_008))],
            "`<|eot|>` ends the turn"
        );
    }

    /// Only a document whose calls open on text outside a channel can forbid
    /// strings in its tool turns' content; the others' grammars cannot hold
    /// them, so the field is refused rather than ignored.
    #[test]
    fn only_documents_opening_calls_on_text_take_content_excludes() {
        let mut takes = Vec::new();
        for (name, text) in ALL {
            let mut document: serde_json::Value =
                serde_json::from_str(text).expect("a shipped document is JSON");
            document["content_in_tool_turn_excludes"] = serde_json::json!(["<foreign_call>"]);
            match spec_from_json(&document.to_string()) {
                Ok(_) => takes.push(*name),
                Err(crate::SpecJsonError::Invalid(
                    crate::SpecError::ContentExcludesWithoutTextOpener,
                )) => {}
                Err(other) => panic!("{name}: {other}"),
            }
        }
        assert_eq!(
            takes,
            [
                "qwen3_5",
                "qwen3_vl",
                "mimo_v2",
                "nemotron_3_5",
                "minimax_m3",
                "minimax_m4",
                "deepseek_v41",
                "deepseek_v4",
                "lfm3",
            ]
        );
    }

    /// The id is what says two hosts hold the same surface, so it has to be
    /// the digest `formatspec` publishes and not merely something stable
    /// within this build.
    #[test]
    fn the_muse_document_still_addresses_the_same_spec_id() {
        let document: serde_json::Value =
            serde_json::from_str(MUSE).expect("the shipped Muse spec is JSON");
        assert_eq!(
            SpecId::of(&document).as_hex(),
            "937b5f189b265e0fc40f70925c13704899ffe85ba1f86ec93f8417eae495f19b"
        );
    }
}
