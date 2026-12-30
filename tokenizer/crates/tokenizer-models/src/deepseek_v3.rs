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
//! Per-model chat encoder for the DeepSeek V3-line family.
//!
//! Caches body-only tokens per message and emits the per-flavor structural
//! framing (BOS, joined system prompt, the user/assistant/tool-call/tool-output
//! state machine) around them via the shared per-message cache shell
//! (`PerMessageEncoder`). See [`Flavor`] for the V3 / V3-0324 / V3.1 / Terminus /
//! V3.2-Exp / V3.2 / R1 / R1-0528 variants.

use std::{
    fmt::{Display, Formatter},
    hash::{Hash, Hasher},
    sync::OnceLock,
};

use serde::{Deserialize, Serialize};
use serde_json::{Map as JsonMap, Value};
use tokenizer_core::{
    FamilySpec, Tokenizer,
    reasoning::{ReasoningSpec, keys},
};

use crate::{
    cache::{CacheEntry, Config, cache_hasher},
    engine::TextEncode,
    per_message::{Assembler, PerMessageEncoder, PerMessageFraming},
    python::python_truthy,
    raw::RawMessage,
};

// ---------------------------------------------------------------------------
// DeepSeek V3-line wire types (request messages and tool calls)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Message {
    pub role: String,
    pub content: Option<String>,
    pub tools: Option<Vec<ToolDefinition>>,
    pub response_format: Option<Value>,
    pub tool_calls: Option<Vec<ToolCallInput>>,
    pub reasoning_content: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct ToolDefinition {
    pub function: Value,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct ToolCallInput {
    pub function: FunctionCallInput,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct FunctionCallInput {
    pub name: Option<String>,
    pub arguments: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EncodeMessagesError {
    UnsupportedRole(String),
    MissingDeveloperContent,
    InvalidToolMessageOrder,
    MissingAssistantToolCalls,
    ToolCallOrderOutOfRange {
        order: usize,
        available: usize,
    },
    MissingAssistantReasoning {
        index: usize,
    },
    InvalidToolArgumentsJson {
        function_name: String,
        reason: String,
    },
    InvalidToolArgumentsObject {
        function_name: String,
    },
}

impl Display for EncodeMessagesError {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::UnsupportedRole(role) => write!(f, "unsupported role: {role}"),
            Self::MissingDeveloperContent => {
                write!(f, "developer message content must not be empty")
            }
            Self::InvalidToolMessageOrder => {
                write!(f, "tool message must follow an assistant message")
            }
            Self::MissingAssistantToolCalls => {
                write!(f, "assistant message before tool message has no tool_calls")
            }
            Self::ToolCallOrderOutOfRange { order, available } => write!(
                f,
                "tool message order out of range: order={order}, available={available}"
            ),
            Self::MissingAssistantReasoning { index } => write!(
                f,
                "assistant message at index {index} requires reasoning_content or tool_calls in thinking mode"
            ),
            Self::InvalidToolArgumentsJson {
                function_name,
                reason,
            } => write!(
                f,
                "invalid tool call arguments JSON for function '{function_name}': {reason}"
            ),
            Self::InvalidToolArgumentsObject { function_name } => write!(
                f,
                "tool call arguments for function '{function_name}' must decode to a JSON object"
            ),
        }
    }
}

impl std::error::Error for EncodeMessagesError {}

// Special token IDs (from deepseek_32_special.json)
const BOS_ID: u32 = 0;
const EOS_ID: u32 = 1;
const USER_ID: u32 = 128803;
const ASSISTANT_ID: u32 = 128804;
const TOOL_CALLS_BEGIN_ID: u32 = 128806;
const TOOL_CALLS_END_ID: u32 = 128807;
const TOOL_CALL_BEGIN_ID: u32 = 128808;
const TOOL_CALL_END_ID: u32 = 128809;
// Plural tool-output wrapper used by the V3 / V3-0324 templates only.
const TOOL_OUTPUTS_BEGIN_ID: u32 = 128810;
const TOOL_OUTPUTS_END_ID: u32 = 128811;
const TOOL_OUTPUT_BEGIN_ID: u32 = 128812;
const TOOL_OUTPUT_END_ID: u32 = 128813;
const TOOL_SEP_ID: u32 = 128814;
const THINK_BEGIN_ID: u32 = 128798;
const THINK_END_ID: u32 = 128799;

/// The marker the templates cut earlier assistant turns at, dropping the
/// reasoning a client echoed back in `content`.
const THINK_END: &str = "</think>";
/// What R1's generation prompt writes after `<think>`.
const R1_THINK_OPENER: &str = "\n";

/// DeepSeek V3-line chat-template flavor. The families share one BPE vocab and
/// the `<｜User｜>`/`<｜Assistant｜>`/`<｜end▁of▁sentence｜>` framing; they differ
/// in whether an empty `</think>` follows the assistant prefix and in a couple
/// of generation-prompt quirks. Verified bit-exact against transformers 5.2.0
/// `apply_chat_template` for V3, V3-0324, V3.1, V3.1-Terminus, R1, R1-0528 and
/// NVIDIA's R1-0528-FP4-V2.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Flavor {
    /// DeepSeek-V3 (original): no `</think>`; assistant prefix gated on
    /// `add_generation_prompt`.
    V3,
    /// DeepSeek-V3-0324: no `</think>`; assistant prefix appended even when
    /// `add_generation_prompt` is false (the template adds it unconditionally).
    V3_0324,
    /// DeepSeek-V3.1: emits `<｜Assistant｜></think>`. The default for an
    /// unversioned DeepSeek name.
    #[default]
    V3_1,
    /// DeepSeek-V3.1-Terminus: same framing as V3.1 for chat (differs only in
    /// tool-call formatting, which the template doesn't inject as definitions).
    Terminus,
    /// DeepSeek-V3.2-Exp: V3.1-style framing — `</think>` plus name-first tool
    /// calls — verified against transformers 5.2.0 (it loads V3.2-Exp's
    /// tokenizer.json + static chat template fine; only the `trust_remote_code`
    /// config carrying the newer DSML tool template raises on a renamed field,
    /// so 5.2.0 uses the static template, matching the pinned serving stack). If
    /// the serving transformers is upgraded to run the native DSML template, the
    /// tool-call format here would need updating.
    V32Exp,
    /// DeepSeek-V3.2, rendered with V3.2-Exp's framing minus its thinking switch
    /// and `</think>` cut. The checkpoint ships no chat template, only
    /// `encoding/encoding_dsv32.py`, whose DSML tool calls, `<function_results>`
    /// blocks and thinking-mode `reasoning_content` are not framed here. The two
    /// agree on tool-free chat-mode turns that end on a user message, and that
    /// is all this flavor claims.
    V32,
    /// DeepSeek-R1 and R1-Zero: V3's fenced tool format with the tool calls
    /// kept beside content, earlier turns cut at `</think>`, and a generation
    /// prompt that opens the reasoning block itself (`<｜Assistant｜><think>\n`).
    R1,
    /// DeepSeek-R1-0528: V3-0324's framing with every assistant turn cut at
    /// `</think>`. It never writes `<think>`; the model opens it unprompted.
    R1_0528,
    /// NVIDIA's `-V2` R1-0528 checkpoints, which ship R1's template with the
    /// generation prompt stopping at `<｜Assistant｜>`, rather than R1-0528's.
    R1_0528V2,
}

/// Where a flavor cuts an earlier assistant turn's `content` at `</think>`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ThinkCut {
    /// Never: V3 and V3-0324 render the content as sent.
    Never,
    /// After the first `</think>`, on a plain reply not following a tool output
    /// (the V3.1 line's `content.split('</think>', 1)[1]`).
    FirstOnReply,
    /// After the last `</think>`, on a plain reply not following a tool output
    /// (R1's `content.split('</think>')[-1]`).
    LastOnReply,
    /// After the last `</think>`, on every assistant turn (R1-0528).
    LastEverywhere,
}

impl Flavor {
    /// Classify a model name into a V3-line flavor (case-insensitive). Order
    /// matters: the more specific version tokens are checked first.
    pub fn detect(model: &str) -> Self {
        let m = model.to_lowercase();
        let has = |spellings: &[&str]| spellings.iter().any(|s| m.contains(s));
        if has(&["deepseek-r1", "deepseek_r1"]) {
            if !m.contains("0528") {
                Flavor::R1
            } else if m.contains("-v2") {
                Flavor::R1_0528V2
            } else {
                Flavor::R1_0528
            }
        } else if m.contains("math-v2") {
            // Math-V2 ships V3.2-Exp's template and tokenizer byte for byte.
            Flavor::V32Exp
        } else if m.contains("prover-v2") {
            // Prover-V2 ships V3-0324's.
            Flavor::V3_0324
        } else if has(&["v3.2", "v3-2", "v32", "v3p2"]) {
            if m.contains("exp") {
                Flavor::V32Exp
            } else {
                Flavor::V32
            }
        } else if m.contains("terminus") {
            Flavor::Terminus
        } else if has(&["v3.1", "v3-1", "v3p1"]) {
            Flavor::V3_1
        } else if m.contains("0324") {
            Flavor::V3_0324
        } else if m.contains("v3") {
            Flavor::V3
        } else {
            Flavor::V3_1
        }
    }

    /// The reasoning contract this flavor's reference implements.
    ///
    /// Only the templates that read `thinking` get the switch. R1 and R1-0528
    /// read no reasoning kwarg at all, and V3.2's thinking mode is not framed
    /// here, so for them a request cannot change the prompt.
    pub(crate) fn reasoning(self) -> ReasoningSpec {
        match self {
            Flavor::V3_1 | Flavor::Terminus | Flavor::V32Exp => {
                tokenizer_core::families::deepseek_v32::DEEPSEEK_V32.reasoning
            }
            Flavor::V3 | Flavor::V3_0324 => {
                tokenizer_core::families::deepseek_v3::DEEPSEEK_V3.reasoning
            }
            Flavor::V32 | Flavor::R1 | Flavor::R1_0528 | Flavor::R1_0528V2 => ReasoningSpec::NONE,
        }
    }

    /// True when the assistant prefix is followed by an empty `</think>`.
    fn emits_think(self) -> bool {
        matches!(
            self,
            Flavor::V3_1 | Flavor::Terminus | Flavor::V32Exp | Flavor::V32
        )
    }

    /// True for the V3 / V3-0324 / R1 line, whose tool calls use the type-first
    /// fenced-json form (`function<｜tool▁sep｜>{name}\n```json\n{args}\n````) and
    /// whose tool outputs are wrapped in a plural
    /// `<｜tool▁outputs▁begin｜>…<｜tool▁outputs▁end｜>` block. The V3.1 line and
    /// V3.2-Exp instead emit the bare name-first form with no output wrapper.
    fn uses_fenced_tools(self) -> bool {
        matches!(
            self,
            Flavor::V3 | Flavor::V3_0324 | Flavor::R1 | Flavor::R1_0528 | Flavor::R1_0528V2
        )
    }

    /// True for R1's template and NVIDIA's copy of it, which keep V3's
    /// never-reset `is_first` / `is_output_first` and so frame only the first
    /// tool round of a conversation in full.
    fn is_r1_template(self) -> bool {
        matches!(self, Flavor::R1 | Flavor::R1_0528V2)
    }

    /// True where the template appends `<｜Assistant｜>` to every user turn
    /// rather than before the reply.
    fn user_opens_assistant(self) -> bool {
        matches!(self, Flavor::V3_0324 | Flavor::R1_0528)
    }

    fn think_cut(self) -> ThinkCut {
        match self {
            Flavor::V3 | Flavor::V3_0324 | Flavor::V32 => ThinkCut::Never,
            Flavor::V3_1 | Flavor::Terminus | Flavor::V32Exp => ThinkCut::FirstOnReply,
            Flavor::R1 | Flavor::R1_0528V2 => ThinkCut::LastOnReply,
            Flavor::R1_0528 => ThinkCut::LastEverywhere,
        }
    }

    /// The family spec this flavor's checkpoint ships. The vocab and merges are
    /// identical across flavors -- every spec reads one blob -- and only ids
    /// 128796-128799 differ: V3 and V3-0324 keep reserved placeholders there,
    /// the R1 line names the think markers alone, and V3.1 onwards also names
    /// the search markers. They tokenize and detokenize those ids differently,
    /// so each needs its own raw tokenizer (see [`DeepSeekV3::raw_tokenizer`]).
    pub(crate) fn spec(self) -> &'static FamilySpec {
        use tokenizer_core::families::{deepseek_r1, deepseek_v3, deepseek_v32};
        match self {
            Flavor::V3 | Flavor::V3_0324 => &deepseek_v3::DEEPSEEK_V3,
            Flavor::R1 | Flavor::R1_0528 | Flavor::R1_0528V2 => &deepseek_r1::DEEPSEEK_R1,
            Flavor::V3_1 | Flavor::Terminus | Flavor::V32Exp | Flavor::V32 => {
                &deepseek_v32::DEEPSEEK_V32
            }
        }
    }
}

impl ThinkCut {
    /// The part of `content` the reference renders for an assistant turn, or
    /// `None` when it renders all of it. `fresh_reply` is a plain reply that
    /// does not follow a tool output, the one arm every cutting template cuts.
    fn apply(self, content: &str, fresh_reply: bool) -> Option<&str> {
        let cut = match self {
            ThinkCut::Never => None,
            ThinkCut::FirstOnReply | ThinkCut::LastOnReply if !fresh_reply => None,
            ThinkCut::FirstOnReply => content.split_once(THINK_END),
            ThinkCut::LastOnReply | ThinkCut::LastEverywhere => content.rsplit_once(THINK_END),
        };
        cut.map(|(_, rest)| rest)
    }
}

/// Per-message cache entry: the body-only tokens for one DeepSeek message
/// (no structural framing — that is emitted by the assemble state machine)
/// plus the fields needed to re-verify a hit. Public only because it is the
/// `Entry` associated type of [`DeepSeekV3Framing`] (named by the public
/// `DeepSeekV3` alias); the encoder shell it composes is crate-internal.
pub struct DeepSeekV3CachedMessage {
    pub(crate) role: String,
    pub(crate) content: String,
    pub(crate) reasoning_content: String,
    pub(crate) tool_calls_hash: u64,
    tokens: Vec<u32>,
}

/// Mix the tool_calls (length, then each call's name and arguments; a 0 byte
/// sentinel when absent) into `hasher`. Shared by the key and verify hashes so
/// the two cannot drift.
fn hash_tool_calls_into(hasher: &mut impl Hasher, tc: Option<&[ToolCallInput]>) {
    if let Some(tool_calls) = tc {
        tool_calls.len().hash(hasher);
        for call in tool_calls {
            call.function.name.hash(hasher);
            call.function.arguments.hash(hasher);
        }
    } else {
        0u8.hash(hasher);
    }
}

/// Hash only the tool_calls portion for cache verification.
fn hash_tool_calls_dsv3(tc: Option<&[ToolCallInput]>) -> u64 {
    let mut hasher = cache_hasher();
    hash_tool_calls_into(&mut hasher, tc);
    hasher.finish()
}

impl DeepSeekV3CachedMessage {
    fn matches(&self, role: &str, content: &str, rc: &str, tc_hash: u64) -> bool {
        self.role == role
            && self.content == content
            && self.reasoning_content == rc
            && self.tool_calls_hash == tc_hash
    }
}

impl CacheEntry for DeepSeekV3CachedMessage {
    fn memory_bytes(&self) -> usize {
        self.role.len() + self.content.len() + self.reasoning_content.len() + self.tokens.len() * 4
    }
    fn tokens(&self) -> &[u32] {
        &self.tokens
    }
}

#[cfg(test)]
fn hash_message_dsv3(msg: &Message) -> u64 {
    hash_from_parts_dsv3(
        &msg.role,
        msg.content.as_deref(),
        msg.tool_calls.as_deref(),
        msg.reasoning_content.as_deref(),
    )
}

/// Compute the same hash as `hash_message_dsv3` from borrowed references.
fn hash_from_parts_dsv3(
    role: &str,
    content: Option<&str>,
    tool_calls: Option<&[ToolCallInput]>,
    reasoning_content: Option<&str>,
) -> u64 {
    let mut hasher = cache_hasher();
    role.hash(&mut hasher);
    content.hash(&mut hasher);
    hash_tool_calls_into(&mut hasher, tool_calls);
    reasoning_content.hash(&mut hasher);
    hasher.finish()
}

/// Whether an assistant message renders its tool calls. Every template but
/// V3's renders content *and* tool calls (content first), so any non-empty
/// tool_calls turn counts. V3 gates on `content is none`: with content present
/// it renders the content and drops the tool_calls.
fn renders_tool_calls(
    flavor: Flavor,
    content: Option<&str>,
    tool_calls: Option<&[ToolCallInput]>,
) -> bool {
    tool_calls.is_some_and(|tc| !tc.is_empty()) && (flavor != Flavor::V3 || content.is_none())
}

/// Encode a single message's body tokens (the per-call/per-output payload, no
/// surrounding `<｜tool▁calls▁begin｜>`/`<｜tool▁outputs▁begin｜>` framing — that
/// is added flavor-aware in the main loop).
fn encode_message_body_vec(
    msg: &Message,
    tokenizer: &Tokenizer,
    flavor: Flavor,
) -> Result<Vec<u32>, EncodeMessagesError> {
    let mut tokens = Vec::with_capacity(32);
    encode_message_body_into(msg, tokenizer, flavor, &mut tokens)?;
    Ok(tokens)
}

fn encode_message_body_into(
    msg: &Message,
    tokenizer: &Tokenizer,
    flavor: Flavor,
    tokens: &mut Vec<u32>,
) -> Result<(), EncodeMessagesError> {
    let fenced = flavor.uses_fenced_tools();
    match msg.role.as_str() {
        "user" => {
            tokenizer.encode_content_into(msg.content.as_deref().unwrap_or(""), tokens);
        }
        "assistant"
            if renders_tool_calls(flavor, msg.content.as_deref(), msg.tool_calls.as_deref()) =>
        {
            if let Some(tool_calls) = &msg.tool_calls {
                for (i, tc) in tool_calls.iter().enumerate() {
                    let name = tc.function.name.as_deref().unwrap_or("unknown");
                    let args = tc.function.arguments.as_deref().unwrap_or("{}");
                    if fenced {
                        // V3 / V3-0324: `function<｜tool▁sep｜>{name}\n```json\n{args}\n````,
                        // with a newline separating successive calls.
                        if i > 0 {
                            tokenizer.encode_text_into("\n", tokens);
                        }
                        tokens.push(TOOL_CALL_BEGIN_ID);
                        tokenizer.encode_text_into("function", tokens);
                        tokens.push(TOOL_SEP_ID);
                        let body = format!("{name}\n```json\n{args}\n```");
                        tokenizer.encode_content_into(&body, tokens);
                        tokens.push(TOOL_CALL_END_ID);
                    } else {
                        // V3.1 / V3.2: bare `{name}<｜tool▁sep｜>{args}`.
                        tokens.push(TOOL_CALL_BEGIN_ID);
                        tokenizer.encode_content_into(name, tokens);
                        tokens.push(TOOL_SEP_ID);
                        tokenizer.encode_content_into(args, tokens);
                        tokens.push(TOOL_CALL_END_ID);
                    }
                }
            }
        }
        "assistant" => {
            tokenizer.encode_content_into(msg.content.as_deref().unwrap_or(""), tokens);
        }
        "tool" => {
            tokenizer.encode_content_into(msg.content.as_deref().unwrap_or(""), tokens);
        }
        other => return Err(EncodeMessagesError::UnsupportedRole(other.to_string())),
    }

    Ok(())
}

/// Borrowed view of a DeepSeek message for zero-copy hashing and cache lookup.
///
/// On cache hit, avoids owned `String` allocations for message fields.
/// Hashing tool-call arguments may still allocate via JSON serialization.
/// On cache miss, use [`MessageRef::to_owned_message`] to produce the
/// `Message` needed for encoding.
#[derive(Debug, Clone, Copy)]
pub struct MessageRef<'a> {
    pub role: &'a str,
    pub content: Option<&'a str>,
    pub tool_calls: Option<&'a [ToolCallInput]>,
    pub reasoning_content: Option<&'a str>,
}

impl<'a> MessageRef<'a> {
    /// Compute the same hash as `hash_message_dsv3(&Message{...})` without allocating.
    pub fn hash(&self) -> u64 {
        hash_from_parts_dsv3(
            self.role,
            self.content,
            self.tool_calls,
            self.reasoning_content,
        )
    }

    /// Convert to an owned `Message` (allocates). Only needed for cache misses.
    pub fn to_owned_message(&self) -> Message {
        Message {
            role: self.role.to_string(),
            content: self.content.map(|s| s.to_string()),
            tool_calls: self.tool_calls.map(|tc| tc.to_vec()),
            reasoning_content: self.reasoning_content.map(|s| s.to_string()),
            ..Default::default()
        }
    }

    /// Borrow from an owned `Message`.
    pub fn from_message(msg: &'a Message) -> Self {
        MessageRef {
            role: &msg.role,
            content: msg.content.as_deref(),
            tool_calls: msg.tool_calls.as_deref(),
            reasoning_content: msg.reasoning_content.as_deref(),
        }
    }
}

/// Request-wide derived state for a DeepSeek encode. `non_system` maps each
/// keyed index to its original `refs` position; system/developer messages are
/// joined into `system_prompt` and dropped from the keyed space.
pub struct DeepSeekV3Plan {
    flavor: Flavor,
    /// Whether the generation prompt opens `<think>` rather than closing it.
    /// Only the trailing prompt reads it, so it never reaches a cache key.
    thinking: bool,
    non_system: Vec<usize>,
    system_prompt: String,
    /// Per-keyed-message tool-call hash, computed once here and reused by verify
    /// and the entry store rather than recomputed at each site. Empty when
    /// no kept message carries tool calls; [`tc_hash`](Self::tc_hash) then yields
    /// the shared no-tool-calls hash without this allocation.
    tc_hashes: Vec<u64>,
}

/// The per-process-seeded value `hash_tool_calls_dsv3(None)` produces, cached so
/// the common no-tool-calls turn substitutes it (via [`DeepSeekV3Plan::tc_hash`])
/// instead of allocating and filling a per-keyed-message hash vector with it.
fn none_tool_calls_hash_dsv3() -> u64 {
    static H: OnceLock<u64> = OnceLock::new();
    *H.get_or_init(|| hash_tool_calls_dsv3(None))
}

impl DeepSeekV3Plan {
    /// Tool-call hash for keyed message `i`. An empty `tc_hashes` means no kept
    /// message carries tool calls, so the hash is the same no-tool-calls value
    /// `hash_tool_calls_dsv3(None)` would have stored in every slot.
    fn tc_hash(&self, i: usize) -> u64 {
        self.tc_hashes
            .get(i)
            .copied()
            .unwrap_or_else(none_tool_calls_hash_dsv3)
    }
}

/// DeepSeek per-message framing: caches body-only tokens and emits the
/// per-flavor structural framing (BOS, joined system prompt, the user /
/// assistant / tool-call / tool-output state machine) around them.
pub struct DeepSeekV3Framing {
    flavor: Flavor,
}

impl DeepSeekV3Framing {
    fn spec(&self) -> &'static FamilySpec {
        self.flavor.spec()
    }

    /// The BPE tokenizer for this flavor's raw text encode/decode.
    fn raw_tokenizer(&self) -> &'static Tokenizer {
        self.spec().load()
    }
}

/// The per-flavor framing decisions for a DeepSeek V3-line assembly walk: which
/// special tokens wrap each role. Derived once from the flavor; the per-message
/// token bodies come from the cache. Pulling this out of `assemble` names each
/// state transition and keeps the read-before-write ordering of [`DeepSeekV3Walk`]
/// explicit (it is what the golden vectors pin).
struct DeepSeekV3Assembler {
    flavor: Flavor,
    emits_think: bool,
    fenced: bool,
    r1_template: bool,
    user_opens_assistant: bool,
    think_cut: ThinkCut,
    thinking: bool,
}

/// Inter-message walk state the framing gates on. `is_output_first` starts
/// `true` — the first tool output in a run opens the plural wrapper.
struct DeepSeekV3Walk {
    is_last_user: bool,
    is_tool: bool,
    is_output_first: bool,
    seen_tool_call: bool,
}

impl DeepSeekV3Walk {
    fn new() -> Self {
        Self {
            is_last_user: false,
            is_tool: false,
            is_output_first: true,
            seen_tool_call: false,
        }
    }
}

impl DeepSeekV3Assembler {
    fn new(flavor: Flavor, thinking: bool) -> Self {
        Self {
            flavor,
            emits_think: flavor.emits_think(),
            fenced: flavor.uses_fenced_tools(),
            r1_template: flavor.is_r1_template(),
            user_opens_assistant: flavor.user_opens_assistant(),
            think_cut: flavor.think_cut(),
            thinking,
        }
    }

    /// Whether the next assistant turn gets the `<｜Assistant｜>` prefix. Read
    /// from the walk state BEFORE the current message's arm mutates it (V3-0324
    /// and R1-0528 emit their prefix in the user arm instead).
    fn wants_assistant_prefix(&self, w: &DeepSeekV3Walk) -> bool {
        if self.flavor == Flavor::V3 || self.r1_template {
            !w.is_tool
        } else {
            !self.user_opens_assistant && w.is_last_user
        }
    }

    /// `<｜Assistant｜>` plus the empty `</think>` for the think flavors.
    fn push_assistant_prefix(&self, a: &mut Assembler<'_, '_, DeepSeekV3Framing>) {
        a.push(ASSISTANT_ID);
        if self.emits_think {
            a.push(THINK_END_ID);
        }
    }

    fn emit_user(
        &self,
        a: &mut Assembler<'_, '_, DeepSeekV3Framing>,
        w: &mut DeepSeekV3Walk,
        i: usize,
    ) {
        w.is_tool = false;
        w.is_last_user = true;
        a.push(USER_ID);
        a.push_cached(i);
        if self.user_opens_assistant {
            a.push(ASSISTANT_ID);
        }
    }

    fn emit_assistant_tool_calls(
        &self,
        a: &mut Assembler<'_, '_, DeepSeekV3Framing>,
        w: &mut DeepSeekV3Walk,
        i: usize,
        content: Option<&str>,
        n_calls: usize,
        prefix: bool,
    ) {
        if self.r1_template {
            self.emit_r1_tool_calls(a, w, i, content);
            return;
        }
        // Close an open tool-output run before the tool calls.
        if self.fenced && w.is_tool {
            a.push(TOOL_OUTPUTS_END_ID);
        }
        if prefix {
            self.push_assistant_prefix(a);
        }
        w.is_last_user = false;
        w.is_tool = false;
        w.is_output_first = true;
        // Content renders before the tool-call block; V3, the one template
        // that drops it instead, never reaches here with content
        // (renders_tool_calls excludes it).
        if let Some(content) = content {
            a.encode_content(self.think_cut.apply(content, false).unwrap_or(content));
        }
        a.push(TOOL_CALLS_BEGIN_ID);
        a.push_cached(i);
        // V3 omits `<｜tool▁calls▁end｜><｜eos｜>` for the first (single) tool
        // call; V3-0324 and the V3.1 line always emit them. Reads seen_tool_call
        // before setting it.
        let omit_calls_end = self.flavor == Flavor::V3 && !w.seen_tool_call && n_calls <= 1;
        if !omit_calls_end {
            a.push(TOOL_CALLS_END_ID);
            a.push(EOS_ID);
        }
        w.seen_tool_call = true;
    }

    /// R1's tool-call arm. Its `is_first` is set by the first call of the
    /// conversation and never reset, so only that turn gets the assistant
    /// prefix, its content and `<｜tool▁calls▁begin｜>`; every later call,
    /// in any turn, is `\n` plus the bare call. It never closes a tool-output
    /// run either.
    fn emit_r1_tool_calls(
        &self,
        a: &mut Assembler<'_, '_, DeepSeekV3Framing>,
        w: &mut DeepSeekV3Walk,
        i: usize,
        content: Option<&str>,
    ) {
        if w.seen_tool_call {
            a.encode_raw("\n");
        } else {
            a.push(ASSISTANT_ID);
            if let Some(content) = content {
                a.encode_content(content);
            }
            a.push(TOOL_CALLS_BEGIN_ID);
        }
        a.push_cached(i);
        a.push(TOOL_CALLS_END_ID);
        a.push(EOS_ID);
        w.is_last_user = false;
        w.is_tool = false;
        w.seen_tool_call = true;
    }

    fn emit_assistant_content(
        &self,
        a: &mut Assembler<'_, '_, DeepSeekV3Framing>,
        w: &mut DeepSeekV3Walk,
        i: usize,
        content: Option<&str>,
        prefix: bool,
    ) {
        let after_tool = w.is_tool;
        // After a tool-output run, fenced flavors close it and emit the content
        // with no assistant prefix; otherwise the normal prefix gating applies.
        if self.fenced && after_tool {
            a.push(TOOL_OUTPUTS_END_ID);
        } else if prefix {
            self.push_assistant_prefix(a);
        }
        w.is_last_user = false;
        w.is_tool = false;
        // A cut turn is rare enough to encode in place; the cached body stays
        // the whole content, which is what every uncut turn renders.
        match content.and_then(|c| self.think_cut.apply(c, !after_tool)) {
            Some(rest) => a.encode_content(rest),
            None => a.push_cached(i),
        }
        a.push(EOS_ID);
    }

    fn emit_tool_output(
        &self,
        a: &mut Assembler<'_, '_, DeepSeekV3Framing>,
        w: &mut DeepSeekV3Walk,
        i: usize,
    ) {
        w.is_last_user = false;
        w.is_tool = true;
        if self.fenced {
            if w.is_output_first {
                a.push(TOOL_OUTPUTS_BEGIN_ID);
                w.is_output_first = false;
            } else if !self.r1_template {
                a.encode_raw("\n");
            }
        }
        a.push(TOOL_OUTPUT_BEGIN_ID);
        a.push_cached(i);
        a.push(TOOL_OUTPUT_END_ID);
    }

    /// A conversation ending mid tool-output run closes the plural wrapper.
    fn close_dangling_output_run(
        &self,
        a: &mut Assembler<'_, '_, DeepSeekV3Framing>,
        w: &DeepSeekV3Walk,
    ) {
        if self.fenced && w.is_tool {
            a.push(TOOL_OUTPUTS_END_ID);
        }
    }

    /// Whether the trailing generation prompt is appended for this flavor and
    /// final walk state: V3 / R1 / V3.2 always (when not mid-tool-output),
    /// V3-0324 and R1-0528 iff the last turn was NOT a user (they already
    /// emitted the prefix in the user arm), the V3.1 line iff the last turn WAS
    /// a user.
    fn wants_gen_prompt(&self, w: &DeepSeekV3Walk, add_generation_prompt: bool) -> bool {
        add_generation_prompt
            && !w.is_tool
            && match self.flavor {
                // V3.2-Exp gates on `is_last_user or is_only_sys or not is_prefix`;
                // the prefill `prefix` field is unmodeled so `not is_prefix` is
                // always true and the prompt is always appended (like V3).
                Flavor::V3 | Flavor::R1 | Flavor::R1_0528V2 | Flavor::V32Exp | Flavor::V32 => true,
                Flavor::V3_0324 | Flavor::R1_0528 => !w.is_last_user,
                Flavor::V3_1 | Flavor::Terminus => w.is_last_user,
            }
    }

    /// Append the trailing generation prompt when the flavor wants it. Runs
    /// after [`close_dangling_output_run`](Self::close_dangling_output_run), so
    /// it reads the final walk state.
    fn emit_gen_prompt(
        &self,
        a: &mut Assembler<'_, '_, DeepSeekV3Framing>,
        w: &DeepSeekV3Walk,
        add_generation_prompt: bool,
    ) {
        if !self.wants_gen_prompt(w, add_generation_prompt) {
            return;
        }
        a.push(ASSISTANT_ID);
        if self.emits_think {
            a.push(if self.thinking {
                THINK_BEGIN_ID
            } else {
                THINK_END_ID
            });
        } else if self.flavor == Flavor::R1 {
            a.push(THINK_BEGIN_ID);
            a.encode_raw(R1_THINK_OPENER);
        }
    }
}

impl PerMessageFraming for DeepSeekV3Framing {
    const FAMILY: &'static str = "deepseek-v3";

    fn reasoning(&self) -> Option<ReasoningSpec> {
        Some(self.flavor.reasoning())
    }
    type Entry = DeepSeekV3CachedMessage;
    type Ref<'a> = MessageRef<'a>;
    type Plan<'a> = DeepSeekV3Plan;
    type Error = EncodeMessagesError;
    type Engine = Tokenizer;
    type Tc = ToolCallInput;

    fn engine(&self) -> &Self::Engine {
        self.raw_tokenizer()
    }

    fn plan<'a>(
        &self,
        refs: &[MessageRef<'a>],
        _tools: Option<&'a [Value]>,
        kwargs: Option<&JsonMap<String, Value>>,
    ) -> Result<DeepSeekV3Plan, EncodeMessagesError> {
        let mut system_messages: Vec<&str> = Vec::new();
        let mut non_system: Vec<usize> = Vec::new();
        for (i, r) in refs.iter().enumerate() {
            if r.role == "system" || r.role == "developer" {
                if let Some(c) = r.content {
                    system_messages.push(c);
                }
            } else {
                non_system.push(i);
            }
        }
        // Skip the per-keyed-message vector unless some kept message carries
        // tool calls (`is_some`, not non-empty: an explicit empty list hashes
        // differently from absent). tc_hash() substitutes the shared value.
        let tc_hashes = if non_system.iter().any(|&idx| refs[idx].tool_calls.is_some()) {
            non_system
                .iter()
                .map(|&idx| hash_tool_calls_dsv3(refs[idx].tool_calls))
                .collect()
        } else {
            Vec::new()
        };
        // The reference reads `{% if not thinking %}`, Jinja's truthiness, with
        // an absent key defaulting to false; so a string "false" thinks and a
        // null does not. Read under the literal key rather than the declared
        // one, so a wrong declaration fails the contract sweeps instead of
        // agreeing with itself.
        let thinking = self.flavor.reasoning().toggle.can_switch()
            && kwargs
                .and_then(|m| m.get(keys::THINKING))
                .is_some_and(python_truthy);
        Ok(DeepSeekV3Plan {
            flavor: self.flavor,
            thinking,
            non_system,
            system_prompt: system_messages.join("\n\n"),
            tc_hashes,
        })
    }

    fn keyed_len(&self, _refs: &[MessageRef<'_>], plan: &DeepSeekV3Plan) -> usize {
        plan.non_system.len()
    }

    fn key(&self, i: usize, refs: &[MessageRef<'_>], plan: &DeepSeekV3Plan) -> u64 {
        refs[plan.non_system[i]].hash()
    }

    fn verify(
        &self,
        i: usize,
        refs: &[MessageRef<'_>],
        plan: &DeepSeekV3Plan,
        entry: &DeepSeekV3CachedMessage,
    ) -> bool {
        let r = refs[plan.non_system[i]];
        entry.matches(
            r.role,
            r.content.unwrap_or(""),
            r.reasoning_content.unwrap_or(""),
            plan.tc_hash(i),
        )
    }

    fn content_len(&self, i: usize, refs: &[MessageRef<'_>], plan: &DeepSeekV3Plan) -> usize {
        refs[plan.non_system[i]].content.map_or(0, str::len)
    }

    fn encode_entry(
        &self,
        i: usize,
        refs: &[MessageRef<'_>],
        plan: &DeepSeekV3Plan,
    ) -> Result<DeepSeekV3CachedMessage, EncodeMessagesError> {
        let msg = refs[plan.non_system[i]].to_owned_message();
        let tokens = encode_message_body_vec(&msg, self.raw_tokenizer(), plan.flavor)?;
        Ok(DeepSeekV3CachedMessage {
            role: msg.role,
            content: msg.content.unwrap_or_default(),
            reasoning_content: msg.reasoning_content.unwrap_or_default(),
            tool_calls_hash: plan.tc_hash(i),
            tokens,
        })
    }

    fn prefix(&self, a: &mut Assembler<'_, '_, DeepSeekV3Framing>, plan: &DeepSeekV3Plan) {
        a.push(BOS_ID);
        if !plan.system_prompt.is_empty() {
            let system_hash = {
                let mut h = cache_hasher();
                plan.system_prompt.hash(&mut h);
                h.finish()
            };
            a.push_prefix(system_hash, || {
                let mut t = Vec::new();
                self.raw_tokenizer()
                    .encode_content_into(&plan.system_prompt, &mut t);
                t
            });
        }
    }

    fn assemble(
        &self,
        a: &mut Assembler<'_, '_, DeepSeekV3Framing>,
        refs: &[MessageRef<'_>],
        plan: &DeepSeekV3Plan,
        add_generation_prompt: bool,
    ) {
        // Faithful to the per-flavor jinja templates. The assistant prefix
        // `<｜Assistant｜>` (+ empty `</think>` for the think flavors) is gated on
        // whether the previous rendered message was a user (`is_last_user`) and
        // is suppressed right after a tool output (`is_tool`):
        //   * V3.1/Terminus/V3.2: prefix before an assistant turn iff is_last_user;
        //     gen prompt iff add_generation_prompt && is_last_user.
        //   * V3-0324/R1-0528: prefix appended in the USER arm (no `</think>`);
        //     gen prompt iff add_generation_prompt && !is_last_user.
        //   * V3/R1: prefix before an assistant turn unless is_tool; gen prompt
        //     iff add_generation_prompt (no is_last_user gate).
        let asm = DeepSeekV3Assembler::new(plan.flavor, plan.thinking);
        let mut w = DeepSeekV3Walk::new();
        for i in 0..plan.non_system.len() {
            let r = refs[plan.non_system[i]];
            // Read before the arm mutates the walk state.
            let prefix = asm.wants_assistant_prefix(&w);
            match r.role {
                "user" => asm.emit_user(a, &mut w, i),
                "assistant" if renders_tool_calls(asm.flavor, r.content, r.tool_calls) => {
                    let n_calls = r.tool_calls.map_or(0, |tc| tc.len());
                    asm.emit_assistant_tool_calls(a, &mut w, i, r.content, n_calls, prefix);
                }
                "assistant" => asm.emit_assistant_content(a, &mut w, i, r.content, prefix),
                "tool" => asm.emit_tool_output(a, &mut w, i),
                _ => {}
            }
        }
        asm.close_dangling_output_run(a, &w);
        asm.emit_gen_prompt(a, &w, add_generation_prompt);
    }

    fn raw_tc_to_owned(raw: &RawMessage<'_>) -> Option<Vec<ToolCallInput>> {
        if raw.tool_calls.is_empty() {
            return None;
        }
        Some(
            raw.tool_calls
                .iter()
                .map(|tc| ToolCallInput {
                    function: FunctionCallInput {
                        name: tc.name.map(str::to_string),
                        arguments: tc.args.map(str::to_string),
                    },
                })
                .collect(),
        )
    }

    fn ref_from_raw<'a>(
        raw: &'a RawMessage<'a>,
        content: Option<&'a str>,
        tool_calls: Option<&'a [ToolCallInput]>,
    ) -> MessageRef<'a> {
        MessageRef {
            role: raw.role,
            content,
            tool_calls,
            reasoning_content: raw.reasoning_content,
        }
    }

    fn decode_raw_tokens(&self, tokens: &[u32]) -> Vec<u8> {
        // Decode through this flavor's own tokenizer (deepseek_base for
        // V3 / V3-0324, deepseek_r1 for R1, deepseek_32 for V3.1+), matching the encode side and the
        // StreamDecode seam rather than hardcoding deepseek_32.
        // skip_special_tokens=true matches HF's default and vLLM's Rust-frontend
        // DeepSeek parser. The two vocabs share every regular token and differ
        // only in the names of ids 128796-128799, which skip=true skips in both
        // — so the per-flavor choice is observable only at skip=false, where V3
        // must show reserved placeholders, not search/think.
        self.raw_tokenizer().decode_with(tokens, true).into_bytes()
    }

    fn decode_result(
        &self,
        tokens: &[u32],
        skip_special_tokens: bool,
    ) -> tokenizer_core::DecodeResult {
        self.raw_tokenizer()
            .decode_result(tokens, skip_special_tokens)
    }
}

/// DeepSeek V3-line chat encoder composing the shared per-message cache shell.
///
/// Caches body-only tokens (content without structural framing). Assembly wraps
/// cached body tokens with per-role structural special token IDs. Not thread-safe
/// per instance — callers pool instances and round-robin.
pub type DeepSeekV3 = PerMessageEncoder<DeepSeekV3Framing>;

impl PerMessageEncoder<DeepSeekV3Framing> {
    pub fn new() -> Self {
        Self::new_with_config(Config::default())
    }

    pub fn new_with_config(config: Config) -> Self {
        PerMessageEncoder::from_framing(
            DeepSeekV3Framing {
                flavor: Flavor::default(),
            },
            config,
        )
    }

    /// Set the V3-line flavor (which governs `</think>` emission and the
    /// generation-prompt quirks). The dispatch layer picks this from the model
    /// name; direct callers default to [`Flavor::V3_1`].
    ///
    /// Clears the cache: its turns and system prompt were encoded with the
    /// previous flavor's tokenizer, which names different special tokens.
    pub fn with_flavor(mut self, flavor: Flavor) -> Self {
        self.framing.flavor = flavor;
        self.clear_cache();
        self
    }

    /// The BPE tokenizer for this flavor's raw text encode/decode (the same
    /// per-flavor choice [`decode_raw`](crate::ChatTokenizer::decode_raw) and the
    /// StreamDecode seam use). V3.1+ use the search/think special set
    /// (`deepseek_32`), the R1 line the think markers alone (`deepseek_r1`), and
    /// V3 / V3-0324 the placeholder set (`deepseek_base`).
    pub fn raw_tokenizer(&self) -> &'static Tokenizer {
        self.framing.raw_tokenizer()
    }

    /// The family spec this flavor encodes with, which dispatch reads where the
    /// name alone cannot tell the two V3-line tokenizers apart.
    pub(crate) fn spec(&self) -> &'static FamilySpec {
        self.framing.spec()
    }

    pub fn encode_messages_ref(
        &mut self,
        messages: &[Message],
        add_generation_prompt: bool,
    ) -> Result<&[u32], EncodeMessagesError> {
        let refs: Vec<MessageRef<'_>> = messages.iter().map(MessageRef::from_message).collect();
        self.encode_from_parts(&refs, add_generation_prompt)
    }

    pub fn encode_messages(
        &mut self,
        messages: &[Message],
        add_generation_prompt: bool,
    ) -> Result<Vec<u32>, EncodeMessagesError> {
        self.encode_messages_ref(messages, add_generation_prompt)
            .map(|s| s.to_vec())
    }

    /// Encode from borrowed `MessageRef`s. Zero-allocation on the cache-hit path:
    /// hashes come from borrowed `&str` fields and only cache-miss messages are
    /// converted to owned `Message` for encoding.
    pub fn encode_from_parts(
        &mut self,
        refs: &[MessageRef<'_>],
        add_generation_prompt: bool,
    ) -> Result<&[u32], EncodeMessagesError> {
        self.encode_core(refs, None, add_generation_prompt, None)
    }
}

impl Default for PerMessageEncoder<DeepSeekV3Framing> {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;
    use tokenizer_core::deepseek_32;

    use super::*;
    use crate::raw::RawContent;

    fn basic_messages() -> Vec<Message> {
        vec![
            Message {
                role: "user".into(),
                content: Some("Hello".into()),
                ..Default::default()
            },
            Message {
                role: "assistant".into(),
                content: Some("Hi there!".into()),
                ..Default::default()
            },
            Message {
                role: "user".into(),
                content: Some("How are you?".into()),
                ..Default::default()
            },
        ]
    }

    fn system_messages() -> Vec<Message> {
        vec![
            Message {
                role: "system".into(),
                content: Some("You are a helpful assistant.".into()),
                ..Default::default()
            },
            Message {
                role: "user".into(),
                content: Some("Hello".into()),
                ..Default::default()
            },
        ]
    }

    #[test]
    fn test_no_gen_prompt_omits_trailing_assistant() {
        // HF (transformers 5.2.0) ends a user-final prompt at the user content
        // when add_generation_prompt=false; the gen-prompt form only appends
        // `<｜Assistant｜></think>`. (The old hand-ported encoder wrongly emitted
        // the trailing assistant prefix here regardless of add_generation_prompt.)
        let messages = basic_messages();
        let mut enc = DeepSeekV3::new(); // V3.1 default
        let no_gen = enc.encode_messages(&messages, false).unwrap();
        let r#gen = enc.encode_messages(&messages, true).unwrap();
        assert_eq!(
            r#gen,
            [no_gen.as_slice(), &[ASSISTANT_ID, THINK_END_ID]].concat()
        );
    }

    #[test]
    fn test_golden_parity_tool_calls() {
        let messages = vec![
            Message {
                role: "user".into(),
                content: Some("What's the weather?".into()),
                ..Default::default()
            },
            Message {
                role: "assistant".into(),
                content: None,
                tool_calls: Some(vec![ToolCallInput {
                    function: FunctionCallInput {
                        name: Some("get_weather".into()),
                        arguments: Some(r#"{"city":"SF"}"#.into()),
                    },
                }]),
                ..Default::default()
            },
            Message {
                role: "tool".into(),
                content: Some("72F and sunny".into()),
                ..Default::default()
            },
            Message {
                role: "assistant".into(),
                content: Some("It's 72F and sunny in SF!".into()),
                ..Default::default()
            },
        ];
        // Bit-exact to HF transformers 5.2.0 `apply_chat_template` for V3.1: the
        // tool-call assistant gets `<｜Assistant｜></think>` (is_last_user), but the
        // assistant *after* the tool output gets no prefix, and no trailing
        // gen-prompt is appended (is_last_user is false at the end).
        let mut enc = DeepSeekV3::new(); // V3.1 default
        let actual = enc.encode_messages(&messages, true).unwrap();
        let expected = vec![
            0, 128803, 3085, 734, 270, 9670, 33, 128804, 128799, 128806, 128808, 1133, 65, 50219,
            128814, 24313, 37399, 16562, 37493, 62773, 128809, 128807, 1, 128812, 4610, 40, 305,
            43905, 128813, 2107, 734, 223, 4610, 40, 305, 43905, 295, 32587, 3, 1,
        ];
        assert_eq!(actual, expected);
    }

    #[test]
    fn assistant_content_with_tool_calls_renders_content_not_tool_calls() {
        // The jinja template renders tool calls only when `content is none`. An
        // assistant message carrying both content and tool_calls renders the
        // content and drops the tool_calls, so no tool-call framing appears.
        let messages = vec![
            Message {
                role: "user".into(),
                content: Some("hi".into()),
                ..Default::default()
            },
            Message {
                role: "assistant".into(),
                content: Some("sure, let me check".into()),
                tool_calls: Some(vec![ToolCallInput {
                    function: FunctionCallInput {
                        name: Some("get_weather".into()),
                        arguments: Some(r#"{"city":"SF"}"#.into()),
                    },
                }]),
                ..Default::default()
            },
        ];
        let mut enc = DeepSeekV3::new().with_flavor(Flavor::V3);
        let got = enc.encode_messages(&messages, false).unwrap();
        assert!(
            !got.contains(&TOOL_CALLS_BEGIN_ID),
            "content-bearing assistant must not emit tool-call framing: {got:?}"
        );
        let content = deepseek_32().encode_text_only("sure, let me check");
        assert!(
            got.windows(content.len()).any(|w| w == content.as_slice()),
            "the assistant content should be rendered: {got:?}"
        );

        // Contrast: with content cleared, the same message renders tool calls.
        let mut none_content = messages.clone();
        none_content[1].content = None;
        let got_tc = DeepSeekV3::new()
            .with_flavor(Flavor::V3)
            .encode_messages(&none_content, false)
            .unwrap();
        assert!(
            got_tc.contains(&TOOL_CALLS_BEGIN_ID),
            "content-less assistant tool call must emit tool-call framing: {got_tc:?}"
        );
    }

    #[test]
    fn assistant_content_with_tool_calls_v3_1_renders_both() {
        // The V3.1 line renders the assistant content *and* the tool calls,
        // content first — unlike the V3 fenced template, which drops the calls.
        let messages = vec![
            Message {
                role: "user".into(),
                content: Some("hi".into()),
                ..Default::default()
            },
            Message {
                role: "assistant".into(),
                content: Some("sure, let me check".into()),
                tool_calls: Some(vec![ToolCallInput {
                    function: FunctionCallInput {
                        name: Some("get_weather".into()),
                        arguments: Some(r#"{"city":"SF"}"#.into()),
                    },
                }]),
                ..Default::default()
            },
        ];
        let got = DeepSeekV3::new()
            .with_flavor(Flavor::V3_1)
            .encode_messages(&messages, false)
            .unwrap();
        let content = deepseek_32().encode_text_only("sure, let me check");
        let content_at = got
            .windows(content.len())
            .position(|w| w == content.as_slice())
            .expect("content should be rendered");
        let calls_at = got
            .iter()
            .position(|&t| t == TOOL_CALLS_BEGIN_ID)
            .expect("tool-call framing should be emitted");
        assert!(
            content_at < calls_at,
            "content must precede the tool-call block: {got:?}"
        );
    }

    /// The full tool round-trip used by the HF parity harness `tool_call_flow`
    /// case: user → assistant tool call → tool output → assistant reply.
    fn weather_tool_flow() -> Vec<Message> {
        vec![
            Message {
                role: "user".into(),
                content: Some("Weather in SF?".into()),
                ..Default::default()
            },
            Message {
                role: "assistant".into(),
                content: None,
                tool_calls: Some(vec![ToolCallInput {
                    function: FunctionCallInput {
                        name: Some("get_weather".into()),
                        arguments: Some(r#"{"city":"SF"}"#.into()),
                    },
                }]),
                ..Default::default()
            },
            Message {
                role: "tool".into(),
                content: Some("72F and sunny".into()),
                ..Default::default()
            },
            Message {
                role: "assistant".into(),
                content: Some("It's 72F and sunny in SF!".into()),
                ..Default::default()
            },
        ]
    }

    #[test]
    fn test_v3_tool_call_flow_golden() {
        // Bit-exact to HF transformers 5.2.0 for DeepSeek-V3: type-first
        // fenced-json tool call (`function<｜tool▁sep｜>{name}\n```json\n…\n```),
        // a plural `<｜tool▁outputs▁begin｜>…<｜tool▁outputs▁end｜>` wrapper, and
        // NO `<｜tool▁calls▁end｜><｜eos｜>` after the single (first) tool call.
        let mut enc = DeepSeekV3::new().with_flavor(Flavor::V3);
        let actual = enc.encode_messages(&weather_tool_flow(), true).unwrap();
        let expected = vec![
            0, 128803, 58565, 295, 32587, 33, 128804, 128806, 128808, 8701, 128814, 1133, 65,
            50219, 201, 9854, 14479, 201, 24313, 37399, 16562, 37493, 60676, 9854, 128809, 128810,
            128812, 4610, 40, 305, 43905, 128813, 128811, 2107, 734, 223, 4610, 40, 305, 43905,
            295, 32587, 3, 1, 128804,
        ];
        assert_eq!(actual, expected);
    }

    #[test]
    fn test_v3_0324_tool_call_flow_golden() {
        // Same fenced format as V3 but V3-0324 always emits
        // `<｜tool▁calls▁end｜><｜eos｜>` (128807, 1) after the tool call.
        let mut enc = DeepSeekV3::new().with_flavor(Flavor::V3_0324);
        let actual = enc.encode_messages(&weather_tool_flow(), true).unwrap();
        let expected = vec![
            0, 128803, 58565, 295, 32587, 33, 128804, 128806, 128808, 8701, 128814, 1133, 65,
            50219, 201, 9854, 14479, 201, 24313, 37399, 16562, 37493, 60676, 9854, 128809, 128807,
            1, 128810, 128812, 4610, 40, 305, 43905, 128813, 128811, 2107, 734, 223, 4610, 40, 305,
            43905, 295, 32587, 3, 1, 128804,
        ];
        assert_eq!(actual, expected);
    }

    #[test]
    fn test_flavor_detect() {
        assert_eq!(Flavor::detect("deepseek-ai/DeepSeek-V3"), Flavor::V3);
        assert_eq!(
            Flavor::detect("deepseek-ai/DeepSeek-V3-0324"),
            Flavor::V3_0324
        );
        assert_eq!(Flavor::detect("deepseek-ai/DeepSeek-V3.1"), Flavor::V3_1);
        assert_eq!(
            Flavor::detect("deepseek-ai/DeepSeek-V3.1-Terminus"),
            Flavor::Terminus
        );
        assert_eq!(
            Flavor::detect("deepseek-ai/DeepSeek-V3.2-Exp"),
            Flavor::V32Exp
        );
        assert_eq!(Flavor::detect("nvidia/DeepSeek-V3.2-NVFP4"), Flavor::V32);
        // The R1 line ships three different templates behind names that share
        // most of their letters.
        for (model, flavor) in [
            ("deepseek-ai/DeepSeek-R1", Flavor::R1),
            ("deepseek-ai/DeepSeek-R1-Zero", Flavor::R1),
            ("nvidia/DeepSeek-R1-FP4", Flavor::R1),
            ("deepseek-r1", Flavor::R1),
            ("deepseek-ai/DeepSeek-R1-0528", Flavor::R1_0528),
            ("nvidia/DeepSeek-R1-0528-FP4", Flavor::R1_0528),
            ("nvidia/DeepSeek-R1-0528-NVFP4", Flavor::R1_0528),
            ("nvidia/DeepSeek-R1-0528-FP4-V2", Flavor::R1_0528V2),
            ("nvidia/DeepSeek-R1-0528-NVFP4-v2", Flavor::R1_0528V2),
        ] {
            assert_eq!(Flavor::detect(model), flavor, "{model}");
        }
        // Serving stacks' spellings, and the checkpoints fine-tuned from the
        // V3 line that ship its templates.
        for (model, flavor) in [
            ("deepseek-v32", Flavor::V32),
            ("dynamo-cache/deepseek-v32-nvfp4", Flavor::V32),
            ("accounts/fireworks/models/deepseek-v3p2", Flavor::V32),
            ("accounts/fireworks/models/deepseek-v3p1", Flavor::V3_1),
            ("deepseek/deepseek-v3-0324", Flavor::V3_0324),
            ("deepseek-ai/DeepSeek-Prover-V2-671B", Flavor::V3_0324),
            ("deepseek-ai/DeepSeek-Math-V2", Flavor::V32Exp),
        ] {
            assert_eq!(Flavor::detect(model), flavor, "{model}");
        }
        // A direct caller naming no version gets the V3.1 line; dispatch never
        // routes such a name here.
        assert_eq!(Flavor::detect("deepseek-chat"), Flavor::V3_1);
    }

    fn one_user_turn() -> Vec<Message> {
        vec![Message {
            role: "user".into(),
            content: Some("Hi".into()),
            ..Default::default()
        }]
    }

    #[test]
    fn r1_generation_prompts_follow_each_checkpoints_template() {
        let tail = |flavor| {
            let ids = DeepSeekV3::new()
                .with_flavor(flavor)
                .encode_messages(&one_user_turn(), true)
                .unwrap();
            ids[ids.len() - 3..].to_vec()
        };
        let newline = deepseek_32().encode_text_only(R1_THINK_OPENER);
        assert_eq!(newline.len(), 1);
        // R1 opens the reasoning block itself.
        assert_eq!(tail(Flavor::R1), [ASSISTANT_ID, THINK_BEGIN_ID, newline[0]]);
        // R1-0528 and NVIDIA's V2 copy stop at the assistant marker, and neither
        // closes the block the way the V3.1 line does.
        for flavor in [Flavor::R1_0528, Flavor::R1_0528V2] {
            let got = tail(flavor);
            assert_eq!(got.last(), Some(&ASSISTANT_ID), "{flavor:?}");
            assert!(!got.contains(&THINK_END_ID), "{flavor:?}");
        }
    }

    #[test]
    fn thinking_opens_the_v31_generation_prompt() {
        let tail = |flavor, thinking: Value| {
            let mut kwargs = JsonMap::new();
            kwargs.insert(keys::THINKING.into(), thinking);
            let msgs = one_user_turn();
            let refs: Vec<MessageRef<'_>> = msgs.iter().map(MessageRef::from_message).collect();
            let ids = DeepSeekV3::new()
                .with_flavor(flavor)
                .encode_core(&refs, None, true, Some(&kwargs))
                .unwrap()
                .to_vec();
            ids[ids.len() - 2..].to_vec()
        };
        for flavor in [Flavor::V3_1, Flavor::Terminus, Flavor::V32Exp] {
            assert_eq!(tail(flavor, json!(true)), [ASSISTANT_ID, THINK_BEGIN_ID]);
            // Jinja truthiness: a non-empty string thinks, a null does not.
            assert_eq!(tail(flavor, json!("false")), [ASSISTANT_ID, THINK_BEGIN_ID]);
            assert_eq!(tail(flavor, json!(false)), [ASSISTANT_ID, THINK_END_ID]);
            assert_eq!(tail(flavor, Value::Null), [ASSISTANT_ID, THINK_END_ID]);
        }
        // V3.2's encoder is not framed here, so its switch is not offered.
        assert_eq!(tail(Flavor::V32, json!(true)), [ASSISTANT_ID, THINK_END_ID]);
    }

    #[test]
    fn earlier_turns_are_cut_where_each_template_cuts_them() {
        let history = |content: &str| {
            vec![
                Message {
                    role: "user".into(),
                    content: Some("Hi".into()),
                    ..Default::default()
                },
                Message {
                    role: "assistant".into(),
                    content: Some(content.into()),
                    ..Default::default()
                },
            ]
        };
        let encode = |flavor, content: &str| {
            DeepSeekV3::new()
                .with_flavor(flavor)
                .encode_messages(&history(content), false)
                .unwrap()
        };
        let echoed = "first</think>second</think>answer";
        // V3.1 keeps everything after the first marker, R1 after the last.
        assert_eq!(
            encode(Flavor::V3_1, echoed),
            encode(Flavor::V3_1, "other</think>second</think>answer")
        );
        assert_ne!(encode(Flavor::V3_1, echoed), encode(Flavor::V3_1, "answer"));
        for flavor in [Flavor::R1, Flavor::R1_0528, Flavor::R1_0528V2] {
            assert_eq!(
                encode(flavor, echoed),
                encode(flavor, "answer"),
                "{flavor:?}"
            );
        }
        // V3-0324 and V3.2 render what was sent.
        for flavor in [Flavor::V3_0324, Flavor::V32] {
            assert_ne!(
                encode(flavor, echoed),
                encode(flavor, "answer"),
                "{flavor:?}"
            );
        }
        assert_eq!(ThinkCut::FirstOnReply.apply(echoed, false), None);
        assert_eq!(
            ThinkCut::LastEverywhere.apply(echoed, false),
            Some("answer")
        );
    }

    #[test]
    fn test_flavor_framing_quirks() {
        let msgs = vec![Message {
            role: "user".into(),
            content: Some("Hi".into()),
            ..Default::default()
        }];
        // V3: no </think>; no trailing assistant when add_generation_prompt=false.
        let v3 = DeepSeekV3::new()
            .with_flavor(Flavor::V3)
            .encode_messages(&msgs, false)
            .unwrap();
        assert!(!v3.contains(&THINK_END_ID));
        assert_ne!(v3.last(), Some(&ASSISTANT_ID));
        // V3-0324: no </think>, but the template appends <｜Assistant｜> even with
        // add_generation_prompt=false.
        let v3_0324 = DeepSeekV3::new()
            .with_flavor(Flavor::V3_0324)
            .encode_messages(&msgs, false)
            .unwrap();
        assert!(!v3_0324.contains(&THINK_END_ID));
        assert_eq!(v3_0324.last(), Some(&ASSISTANT_ID));
        // V3.1: emits </think>; the trailing prefix is gated on add_generation_prompt.
        let v31_nogen = DeepSeekV3::new()
            .with_flavor(Flavor::V3_1)
            .encode_messages(&msgs, false)
            .unwrap();
        assert_ne!(v31_nogen.last(), Some(&THINK_END_ID));
        let v31_gen = DeepSeekV3::new()
            .with_flavor(Flavor::V3_1)
            .encode_messages(&msgs, true)
            .unwrap();
        assert_eq!(&v31_gen[v31_gen.len() - 2..], &[ASSISTANT_ID, THINK_END_ID]);
    }

    #[test]
    fn test_v32_appends_gen_prompt_after_assistant() {
        // V3.2-Exp appends the gen prompt `<｜Assistant｜></think>` even when the
        // conversation ends on an assistant turn (its template gates on
        // `not is_prefix`, always true without a prefill field). V3.1 gates on
        // is_last_user and omits it. Verified against transformers 5.2.0.
        let msgs = vec![
            Message {
                role: "user".into(),
                content: Some("Write a haiku.".into()),
                ..Default::default()
            },
            Message {
                role: "assistant".into(),
                content: Some("Spring".into()),
                ..Default::default()
            },
        ];
        let v32 = DeepSeekV3::new()
            .with_flavor(Flavor::V32Exp)
            .encode_messages(&msgs, true)
            .unwrap();
        assert_eq!(&v32[v32.len() - 2..], &[ASSISTANT_ID, THINK_END_ID]);
        let v31 = DeepSeekV3::new()
            .with_flavor(Flavor::V3_1)
            .encode_messages(&msgs, true)
            .unwrap();
        assert_ne!(&v31[v31.len() - 2..], &[ASSISTANT_ID, THINK_END_ID]);
    }

    #[test]
    fn test_v32_no_gen_prompt_after_tool_output() {
        // V3.2 appends the gen prompt regardless of is_last_user (it gates on
        // `not is_prefix`, always true with no prefill field), but the want_gen
        // `!is_tool` guard still wins: a conversation ending on a tool output
        // gets NO gen prompt even with add_generation_prompt=true. Pins that the
        // !is_tool guard, not is_prefix modeling, governs the tool-final case.
        let msgs = vec![
            Message {
                role: "user".into(),
                content: Some("weather?".into()),
                ..Default::default()
            },
            Message {
                role: "assistant".into(),
                content: None,
                tool_calls: Some(vec![ToolCallInput {
                    function: FunctionCallInput {
                        name: Some("get_weather".into()),
                        arguments: Some(r#"{"city":"SF"}"#.into()),
                    },
                }]),
                ..Default::default()
            },
            Message {
                role: "tool".into(),
                content: Some("72F".into()),
                ..Default::default()
            },
        ];
        let v32 = DeepSeekV3::new()
            .with_flavor(Flavor::V32Exp)
            .encode_messages(&msgs, true)
            .unwrap();
        assert_ne!(
            &v32[v32.len() - 2..],
            &[ASSISTANT_ID, THINK_END_ID],
            "V3.2 must not append the gen prompt after a tool output (the !is_tool guard wins)"
        );
    }

    #[test]
    fn test_decode_raw_uses_per_flavor_vocab_consistent_with_stream() {
        use tokenizer_core::incremental::IncrementalDecoder;

        use crate::ChatTokenizer;

        // decode_raw routes through raw_tokenizer(), so V3 / V3-0324 decode with
        // the placeholder vocab and V3.1+ with the search/think vocab — the same
        // per-flavor choice the StreamDecode seam makes.
        assert!(std::ptr::eq(
            DeepSeekV3::new().with_flavor(Flavor::V3).raw_tokenizer(),
            tokenizer_core::deepseek_base(),
        ));
        assert!(std::ptr::eq(
            DeepSeekV3::new()
                .with_flavor(Flavor::V3_0324)
                .raw_tokenizer(),
            tokenizer_core::deepseek_base(),
        ));
        // No V3-line checkpoint names 128793-128795: V3.1, Terminus and V3.2-Exp all
        // ship placeholders there, verified against each cached tokenizer.json.
        for f in [Flavor::V3_1, Flavor::Terminus, Flavor::V32Exp] {
            assert!(std::ptr::eq(
                DeepSeekV3::new().with_flavor(f).raw_tokenizer(),
                deepseek_32(),
            ));
        }
        for f in [Flavor::R1, Flavor::R1_0528, Flavor::R1_0528V2] {
            assert!(std::ptr::eq(
                DeepSeekV3::new().with_flavor(f).raw_tokenizer(),
                tokenizer_core::deepseek_r1(),
            ));
        }
        let specials = deepseek_32().special_tokens().unwrap();
        for id in 128793..=128795 {
            assert_eq!(
                specials.get(&format!(
                    "<｜place▁holder▁no▁{id_no}｜>",
                    id_no = id - 128000
                )),
                Some(&id)
            );
        }

        // Whole-sequence decode_raw and the incremental StreamDecode seam must
        // agree over a sequence carrying a disputed special id (128798); at the
        // skip=true default both skip it, so they decode identically.
        let fam = crate::dispatch::for_model(
            "deepseek-ai/DeepSeek-V3",
            Config::default(),
            crate::dispatch::BuildMode::Auto,
        )
        .expect("V3 builds");
        let mut ids = tokenizer_core::deepseek_base().encode("the answer is 42", None);
        ids.insert(0, 128798);
        let whole = String::from_utf8(fam.decode_raw(&ids).unwrap()).unwrap();
        let mut dec = IncrementalDecoder::new(&[], true);
        let mut stream = String::new();
        for &id in &ids {
            stream.push_str(&dec.step(&fam, id));
        }
        stream.push_str(&dec.finish(&fam));
        assert_eq!(
            whole, stream,
            "whole-sequence and streaming decode must agree"
        );
    }

    #[test]
    fn test_deepseek_assembler_gating_predicates() {
        // The two gating predicates are the subtlest per-flavor transitions;
        // unit-test them in isolation (no Assembler harness) so an edit to one
        // flavor's rule is caught here, not only by the end-to-end golden vectors.
        let walk = |is_last_user, is_tool| DeepSeekV3Walk {
            is_last_user,
            is_tool,
            is_output_first: true,
            seen_tool_call: false,
        };
        let v3 = DeepSeekV3Assembler::new(Flavor::V3, false);
        let v3_0324 = DeepSeekV3Assembler::new(Flavor::V3_0324, false);
        let v31 = DeepSeekV3Assembler::new(Flavor::V3_1, false);
        let v32 = DeepSeekV3Assembler::new(Flavor::V32Exp, false);

        // wants_assistant_prefix: the V3.1 line gates on is_last_user; V3 gates
        // on !is_tool; V3-0324 never (it emits the prefix in the user arm).
        assert!(v31.wants_assistant_prefix(&walk(true, false)));
        assert!(!v31.wants_assistant_prefix(&walk(false, false)));
        assert!(!v31.wants_assistant_prefix(&walk(false, true)));
        assert!(v3.wants_assistant_prefix(&walk(false, false)));
        assert!(!v3.wants_assistant_prefix(&walk(true, true)));
        assert!(!v3_0324.wants_assistant_prefix(&walk(true, false)));

        // wants_gen_prompt: needs add_generation_prompt && !is_tool, then the
        // per-flavor gate (V3/V3.2 always; V3.1 iff is_last_user; V3-0324 iff
        // !is_last_user).
        assert!(!v31.wants_gen_prompt(&walk(true, false), false)); // agp off
        assert!(!v31.wants_gen_prompt(&walk(true, true), true)); // mid tool output
        assert!(v31.wants_gen_prompt(&walk(true, false), true));
        assert!(!v31.wants_gen_prompt(&walk(false, false), true));
        assert!(v3.wants_gen_prompt(&walk(false, false), true));
        assert!(v3_0324.wants_gen_prompt(&walk(false, false), true));
        assert!(!v3_0324.wants_gen_prompt(&walk(true, false), true));
        assert!(v32.wants_gen_prompt(&walk(false, false), true));
        assert!(!v32.wants_gen_prompt(&walk(false, true), true)); // mid tool output
    }

    #[test]
    fn test_cache_on_equals_cache_off() {
        let messages = basic_messages();
        let mut on = DeepSeekV3::new();
        let mut off = DeepSeekV3::new_with_config(Config {
            enable_cache: false,
            ..Default::default()
        });
        let result_on = on.encode_messages(&messages, true).unwrap();
        let result_off = off.encode_messages(&messages, true).unwrap();
        assert_eq!(result_on, result_off);
    }

    #[test]
    fn test_oversized_cache_entry_not_dropped() {
        let messages = basic_messages();
        let mut constrained = DeepSeekV3::new_with_config(Config {
            cache_memory_limit: 1,
            ..Default::default()
        });
        let mut off = DeepSeekV3::new_with_config(Config {
            enable_cache: false,
            ..Default::default()
        });

        let result_constrained = constrained.encode_messages(&messages, true).unwrap();
        let result_off = off.encode_messages(&messages, true).unwrap();
        assert_eq!(result_constrained, result_off);
    }

    #[test]
    fn test_growing_conversation_prefix_compatible() {
        let mut encoder = DeepSeekV3::new();

        let turn1 = vec![Message {
            role: "user".into(),
            content: Some("Hello".into()),
            ..Default::default()
        }];
        let tokens1 = encoder.encode_messages(&turn1, false).unwrap();

        let turn2 = vec![
            Message {
                role: "user".into(),
                content: Some("Hello".into()),
                ..Default::default()
            },
            Message {
                role: "assistant".into(),
                content: Some("Hi!".into()),
                ..Default::default()
            },
            Message {
                role: "user".into(),
                content: Some("How are you?".into()),
                ..Default::default()
            },
        ];
        let tokens2 = encoder.encode_messages(&turn2, false).unwrap();

        // turn1 tokens should be a prefix of turn2
        assert_eq!(&tokens1[..], &tokens2[..tokens1.len()]);
    }

    // --- MessageRef / encode_from_parts tests ---

    #[test]
    fn test_hash_from_parts_dsv3_matches_hash_message_dsv3() {
        let messages = basic_messages();
        for msg in &messages {
            let h_owned = hash_message_dsv3(msg);
            let h_ref = hash_from_parts_dsv3(
                &msg.role,
                msg.content.as_deref(),
                msg.tool_calls.as_deref(),
                msg.reasoning_content.as_deref(),
            );
            assert_eq!(h_owned, h_ref, "hash mismatch for role={}", msg.role);
        }
    }

    #[test]
    fn test_encode_from_parts_matches_encode_messages() {
        let messages = basic_messages();
        let refs: Vec<MessageRef<'_>> = messages.iter().map(MessageRef::from_message).collect();

        let mut enc_owned = DeepSeekV3::new();
        let expected = enc_owned.encode_messages(&messages, true).unwrap();

        let mut enc_ref = DeepSeekV3::new();
        let actual = enc_ref.encode_from_parts(&refs, true).unwrap().to_vec();

        assert_eq!(actual, expected);
    }

    #[test]
    fn test_encode_from_parts_system() {
        let messages = system_messages();
        let refs: Vec<MessageRef<'_>> = messages.iter().map(MessageRef::from_message).collect();

        let mut enc_owned = DeepSeekV3::new();
        let expected = enc_owned.encode_messages(&messages, true).unwrap();

        let mut enc_ref = DeepSeekV3::new();
        let actual = enc_ref.encode_from_parts(&refs, true).unwrap().to_vec();

        assert_eq!(actual, expected);
    }

    #[test]
    fn test_encode_from_parts_warm_cache_zero_alloc() {
        let refs: Vec<MessageRef<'_>> = vec![
            MessageRef {
                role: "user",
                content: Some("Hello"),
                tool_calls: None,
                reasoning_content: None,
            },
            MessageRef {
                role: "assistant",
                content: Some("Hi there!"),
                tool_calls: None,
                reasoning_content: None,
            },
            MessageRef {
                role: "user",
                content: Some("How are you?"),
                tool_calls: None,
                reasoning_content: None,
            },
        ];
        let mut encoder = DeepSeekV3::new();

        // Cold call populates cache
        let cold = encoder.encode_from_parts(&refs, true).unwrap().to_vec();
        encoder.reset_stats();

        // Warm call should be all cache hits
        let warm = encoder.encode_from_parts(&refs, true).unwrap().to_vec();
        assert_eq!(cold, warm);
        assert_eq!(encoder.stats().cache_hits, 3);
        assert_eq!(encoder.stats().cache_misses, 0);
    }

    #[test]
    fn test_message_ref_from_message_roundtrip() {
        let messages = basic_messages();
        for msg in &messages {
            let r = MessageRef::from_message(msg);
            assert_eq!(r.role, msg.role);
            assert_eq!(r.content, msg.content.as_deref());
        }
    }

    #[test]
    fn test_developer_role_maps_to_system() {
        let sys_msgs = system_messages();
        let dev_msgs = vec![
            Message {
                role: "developer".into(),
                content: Some("You are a helpful assistant.".into()),
                ..Default::default()
            },
            Message {
                role: "user".into(),
                content: Some("Hello".into()),
                ..Default::default()
            },
        ];
        let mut enc1 = DeepSeekV3::new();
        let mut enc2 = DeepSeekV3::new();
        let sys_tokens = enc1.encode_messages(&sys_msgs, true).unwrap();
        let dev_tokens = enc2.encode_messages(&dev_msgs, true).unwrap();
        assert_eq!(sys_tokens, dev_tokens);
    }

    #[test]
    fn test_developer_role_from_parts() {
        let sys_refs = vec![
            MessageRef {
                role: "system",
                content: Some("You are a helpful assistant."),
                tool_calls: None,
                reasoning_content: None,
            },
            MessageRef {
                role: "user",
                content: Some("Hello"),
                tool_calls: None,
                reasoning_content: None,
            },
        ];
        let dev_refs = vec![
            MessageRef {
                role: "developer",
                content: Some("You are a helpful assistant."),
                tool_calls: None,
                reasoning_content: None,
            },
            MessageRef {
                role: "user",
                content: Some("Hello"),
                tool_calls: None,
                reasoning_content: None,
            },
        ];
        let mut enc1 = DeepSeekV3::new();
        let mut enc2 = DeepSeekV3::new();
        let sys_tokens = enc1.encode_from_parts(&sys_refs, true).unwrap().to_vec();
        let dev_tokens = enc2.encode_from_parts(&dev_refs, true).unwrap().to_vec();
        assert_eq!(sys_tokens, dev_tokens);
    }

    #[test]
    fn test_tight_budget_eviction_does_not_drop_bodies() {
        // A cache_memory_limit small enough to evict every body-entry before
        // assembly must still reproduce the cache-disabled output (the state
        // machine emits framing around each cached body, so a dropped body would
        // corrupt the stream). Re-encode on miss prevents that.
        let messages = basic_messages();
        let mut off = DeepSeekV3::new_with_config(Config {
            enable_cache: false,
            ..Default::default()
        });
        let correct = off.encode_messages(&messages, true).unwrap();
        let mut tight = DeepSeekV3::new_with_config(Config {
            cache_memory_limit: 1,
            ..Default::default()
        });
        let got = tight.encode_messages(&messages, true).unwrap();
        assert_eq!(
            got, correct,
            "tight-budget eviction must not drop message bodies"
        );
    }

    #[test]
    fn test_cache_verify_distinguishes_different_tool_calls() {
        let msg_a = vec![
            Message {
                role: "user".into(),
                content: Some("Hello".into()),
                ..Default::default()
            },
            Message {
                role: "assistant".into(),
                content: None,
                tool_calls: Some(vec![ToolCallInput {
                    function: FunctionCallInput {
                        name: Some("foo".into()),
                        arguments: Some(r#"{"x":1}"#.into()),
                    },
                }]),
                ..Default::default()
            },
        ];
        let msg_b = vec![
            Message {
                role: "user".into(),
                content: Some("Hello".into()),
                ..Default::default()
            },
            Message {
                role: "assistant".into(),
                content: None,
                tool_calls: Some(vec![ToolCallInput {
                    function: FunctionCallInput {
                        name: Some("bar".into()),
                        arguments: Some(r#"{"y":2}"#.into()),
                    },
                }]),
                ..Default::default()
            },
        ];
        let mut encoder = DeepSeekV3::new();
        let tokens_a = encoder.encode_messages(&msg_a, true).unwrap();
        let tokens_b = encoder.encode_messages(&msg_b, true).unwrap();
        assert_ne!(tokens_a, tokens_b);
    }

    /// The system-prompt single-slot cache must re-encode when the system
    /// prompt changes (a stale hit would prepend the wrong system tokens) and
    /// reproduce identical tokens when it's unchanged. Exercised on one encoder
    /// instance so the cache persists across calls.
    #[test]
    fn test_system_prompt_cache_reuses_and_invalidates() {
        let with_sys = |sys: &str| {
            vec![
                Message {
                    role: "system".into(),
                    content: Some(sys.into()),
                    ..Default::default()
                },
                Message {
                    role: "user".into(),
                    content: Some("Hello".into()),
                    ..Default::default()
                },
            ]
        };

        let mut enc = DeepSeekV3::new();
        let a1 = enc
            .encode_messages(&with_sys("You are assistant A."), true)
            .unwrap();
        // A different system prompt on the same encoder must not serve A's
        // cached system tokens.
        let b = enc
            .encode_messages(
                &with_sys("You are a different assistant with more words."),
                true,
            )
            .unwrap();
        assert_ne!(a1, b, "changing the system prompt must re-encode it");
        // Re-encoding A's system prompt must reproduce A's output exactly.
        let a2 = enc
            .encode_messages(&with_sys("You are assistant A."), true)
            .unwrap();
        assert_eq!(
            a1, a2,
            "an unchanged system prompt must produce identical tokens"
        );
    }

    /// Cached turns and the cached system prompt are encoded with the flavor's
    /// tokenizer, so switching a warm encoder's flavor must not reuse them.
    #[test]
    fn switching_a_warm_encoders_flavor_reencodes_its_turns() {
        let turn = |role: &str, content: &str| Message {
            role: role.to_owned(),
            content: Some(content.to_owned()),
            ..Default::default()
        };
        // V3.1 names the search marker a special token; V3 has no such token.
        let messages = [
            turn("system", "sys <｜search▁begin｜> x"),
            turn("user", "hi <｜search▁begin｜> there"),
        ];
        let mut v31 = DeepSeekV3::new();
        let warm = v31.encode_messages(&messages, true).expect("encodes");
        let cold_v3 = DeepSeekV3::new()
            .with_flavor(Flavor::V3)
            .encode_messages(&messages, true)
            .expect("encodes");
        assert_ne!(
            warm, cold_v3,
            "the flavors must encode these turns differently"
        );
        let switched = v31
            .with_flavor(Flavor::V3)
            .encode_messages(&messages, true)
            .expect("encodes");
        assert_eq!(switched, cold_v3);
    }

    /// Prover-V2 and Math-V2 ship V3-0324's and V3.2-Exp's tokenizer and chat
    /// template byte for byte, so through their names they must encode exactly
    /// as those checkpoints do, reasoning kwargs included.
    #[test]
    fn fine_tunes_encode_as_the_checkpoint_they_ship_the_template_of() {
        use crate::{
            ChatTokenizer,
            dispatch::{BuildMode, for_model},
        };
        let conversations: [&[RawMessage<'_>]; 2] = [
            &[RawMessage {
                role: "user",
                content: Some(RawContent::Text("hello")),
                name: None,
                reasoning_content: None,
                tool_call_id: None,
                tool_calls: Vec::new(),
            }],
            &[
                RawMessage {
                    role: "user",
                    content: Some(RawContent::Text("q")),
                    name: None,
                    reasoning_content: None,
                    tool_call_id: None,
                    tool_calls: Vec::new(),
                },
                RawMessage {
                    role: "assistant",
                    content: Some(RawContent::Text("<think>r</think>a")),
                    name: None,
                    reasoning_content: None,
                    tool_call_id: None,
                    tool_calls: Vec::new(),
                },
            ],
        ];
        let kwargs: [Option<JsonMap<String, Value>>; 2] =
            [None, json!({"thinking": true}).as_object().cloned()];
        for (fine_tune, source) in [
            (
                "deepseek-ai/DeepSeek-Prover-V2-671B",
                "deepseek-ai/DeepSeek-V3-0324",
            ),
            (
                "deepseek-ai/DeepSeek-Math-V2",
                "deepseek-ai/DeepSeek-V3.2-Exp",
            ),
        ] {
            let build =
                |model| for_model(model, Config::default(), BuildMode::Auto).expect("builds");
            let (mut ours, mut theirs) = (build(fine_tune), build(source));
            for messages in conversations {
                for kwargs in &kwargs {
                    for agp in [true, false] {
                        let expected = theirs
                            .encode_chat(messages, None, agp, kwargs.as_ref())
                            .expect("encodes")
                            .to_vec();
                        assert_eq!(
                            ours.encode_chat(messages, None, agp, kwargs.as_ref())
                                .expect("encodes"),
                            expected.as_slice(),
                            "{fine_tune} vs {source}"
                        );
                    }
                }
            }
        }
    }

    /// Offline guard for DeepSeek content handling, per flavor and through the
    /// model name. Regenerated by `testdata/oracle/gen_deepseek_edge_goldens.py`.
    const GOLDENS: &str = include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/testdata/deepseek_edge_goldens.json"
    ));

    /// A golden conversation, owned so it can be lent out as `RawMessage`s.
    struct GoldenTurn {
        role: String,
        content: Option<String>,
        calls: Vec<(Option<String>, Option<String>)>,
    }

    fn golden_turns(case: &Value) -> Vec<GoldenTurn> {
        let text = |value: &Value| value.as_str().map(str::to_owned);
        case["messages"]
            .as_array()
            .expect("messages")
            .iter()
            .map(|m| GoldenTurn {
                role: m["role"].as_str().expect("role").to_owned(),
                content: text(&m["content"]),
                calls: m["tool_calls"]
                    .as_array()
                    .map(|calls| {
                        calls
                            .iter()
                            .map(|c| {
                                (
                                    text(&c["function"]["name"]),
                                    text(&c["function"]["arguments"]),
                                )
                            })
                            .collect()
                    })
                    .unwrap_or_default(),
            })
            .collect()
    }

    fn raw_turns(turns: &[GoldenTurn]) -> Vec<RawMessage<'_>> {
        turns
            .iter()
            .map(|t| RawMessage {
                role: &t.role,
                content: t.content.as_deref().map(RawContent::Text),
                name: None,
                reasoning_content: None,
                tool_call_id: None,
                tool_calls: t
                    .calls
                    .iter()
                    .map(|(name, args)| crate::raw::RawToolCall {
                        id: None,
                        name: name.as_deref(),
                        args: args.as_deref(),
                    })
                    .collect(),
            })
            .collect()
    }

    /// Special-token strings in content become their ids, as HF's tokenizer
    /// matches them in the rendered prompt, each flavor recognizing only the
    /// strings its checkpoint names. One warm encoder per checkpoint, so cached
    /// turns are replayed too.
    #[test]
    fn deepseek_edge_case_parity_vs_hf_goldens() {
        use crate::{
            ChatTokenizer,
            dispatch::{BuildMode, for_model},
        };
        let cases: Vec<Value> = serde_json::from_str(GOLDENS).expect("valid goldens json");
        assert!(
            cases.len() >= 400,
            "expected the full DeepSeek edge-case set"
        );
        let mut encoders = std::collections::HashMap::new();
        for case in &cases {
            let name = case["name"].as_str().expect("name");
            // R1-0528's template iterates a tool-call turn's null content, which
            // we render empty, as vLLM and SGLang do; those cases carry HF's ids
            // under that normalization.
            let expected = match case["hf_error"].as_str() {
                None => &case["hf_ids"],
                Some(err) => {
                    assert!(name.starts_with("r1-0528_"), "{name}: HF refused it: {err}");
                    &case["hf_ids_null_as_empty"]
                }
            };
            let hf: Vec<u32> = expected
                .as_array()
                .unwrap_or_else(|| panic!("golden {name:?} has no expected ids"))
                .iter()
                .map(|id| u32::try_from(id.as_u64().expect("id")).expect("u32 id"))
                .collect();
            let repo = case["repo"].as_str().expect("repo");
            let tok = encoders.entry(repo).or_insert_with(|| {
                for_model(repo, Config::default(), BuildMode::Auto).expect("DeepSeek builds")
            });
            let turns = golden_turns(case);
            let agp = case["add_generation_prompt"].as_bool().unwrap_or(true);
            let ours = tok
                .encode_chat(&raw_turns(&turns), None, agp, None)
                .unwrap_or_else(|code| panic!("{name}: encode failed with {code}"))
                .to_vec();
            assert_eq!(
                ours, hf,
                "DeepSeek edge case {name:?} diverged from HF golden"
            );
        }
    }
}
