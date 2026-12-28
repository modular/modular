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
//! Generated chat requests for the tokenizer differential tests.
//!
//! The text sweeps put every character class next to every other; this does the same for
//! the chat request space, which the fixtures only sample. Owned and family-neutral, so
//! this crate stays free of `tokenizer-models`.
//!
//! A shape a template refuses is still a case: both sides must refuse it the same way, so
//! callers compare whole `Result`s rather than skipping the error.

use serde_json::{Map, Value, json};

use crate::adversarial::Rng;

/// Owned counterpart of the native borrowed `RawMessage`.
#[derive(Clone, Debug, Default)]
pub struct Msg {
    pub role: String,
    pub content: Option<String>,
    pub name: Option<String>,
    pub reasoning_content: Option<String>,
    pub tool_call_id: Option<String>,
    pub tool_calls: Vec<ToolCall>,
}

#[derive(Clone, Debug, Default)]
pub struct ToolCall {
    pub id: Option<String>,
    pub name: Option<String>,
    pub args: Option<String>,
}

#[derive(Clone, Debug)]
pub struct ChatCase {
    pub label: String,
    pub messages: Vec<Msg>,
    pub tools: Vec<Value>,
    pub add_generation_prompt: bool,
    pub kwargs: Map<String, Value>,
    /// False when the case carries a spelling a family may normalize before rendering, so
    /// a raw template render predicts whether the request is accepted but not which ids
    /// come out. The caller compares acceptance only.
    pub template_is_id_oracle: bool,
}

fn msg(role: &str, content: &str) -> Msg {
    Msg {
        role: role.into(),
        content: Some(content.into()),
        ..Default::default()
    }
}

fn call(id: Option<&str>, name: Option<&str>, args: Option<&str>) -> ToolCall {
    ToolCall {
        id: id.map(Into::into),
        name: name.map(Into::into),
        args: args.map(Into::into),
    }
}

/// Every third schema gets a unicode name and a nested object, to exercise `tojson`.
pub fn tool_schemas(n: usize) -> Vec<Value> {
    (0..n)
        .map(|i| {
            let name = match i % 3 {
                1 => format!("tool_ünïcode_{i}"),
                2 => format!("tool.with.dots_{i}"),
                _ => format!("tool_{i}"),
            };
            let mut properties = json!({
                "path": {"type": "string", "description": "Repo-relative path."},
                "limit": {"type": "integer"},
            });
            if i % 3 == 2 {
                properties["nested"] = json!({
                    "type": "object",
                    "properties": {"a": {"type": "object", "properties": {"b": {"type": "string"}}}},
                });
            }
            json!({
                "type": "function",
                "function": {
                    "name": name,
                    "description": "Search, read or edit a file in the workspace.",
                    "parameters": {"type": "object", "properties": properties, "required": ["path"]},
                },
            })
        })
        .collect()
}

/// Spellings a raw template reads verbatim, so a render is a valid id oracle. The boolean
/// ones are in [`translated_kwarg_variants`] instead: a family may normalize those first
/// (see `_normalize_reasoning_options` in the per-model serving references), which a
/// render cannot predict.
fn kwarg_variants() -> Vec<(&'static str, Map<String, Value>)> {
    let of = |pairs: &[(&str, Value)]| {
        let mut m = Map::new();
        for (k, v) in pairs {
            m.insert((*k).to_string(), v.clone());
        }
        m
    };
    vec![
        ("none", Map::new()),
        (
            "thinking_mode=enabled",
            of(&[("thinking_mode", json!("enabled"))]),
        ),
        (
            "thinking_mode=disabled",
            of(&[("thinking_mode", json!("disabled"))]),
        ),
        (
            "thinking_mode=adaptive",
            of(&[("thinking_mode", json!("adaptive"))]),
        ),
    ]
}

/// Spellings a family may normalize before rendering, so a raw template render is not
/// their oracle. Swept for crashes and error parity, never for id equality.
pub fn translated_kwarg_variants() -> Vec<(&'static str, Map<String, Value>)> {
    let of = |pairs: &[(&str, Value)]| {
        let mut m = Map::new();
        for (k, v) in pairs {
            m.insert((*k).to_string(), v.clone());
        }
        m
    };
    vec![
        ("thinking=true", of(&[("thinking", json!(true))])),
        ("thinking=false", of(&[("thinking", json!(false))])),
        // Python truthiness: these disable reasoning exactly as `false` does.
        ("thinking=0", of(&[("thinking", json!(0))])),
        ("thinking=empty-str", of(&[("thinking", json!(""))])),
        ("thinking=empty-list", of(&[("thinking", json!([]))])),
        ("thinking=null", of(&[("thinking", Value::Null)])),
        (
            "enable_thinking=true",
            of(&[("enable_thinking", json!(true))]),
        ),
        (
            "enable_thinking=false",
            of(&[("enable_thinking", json!(false))]),
        ),
        // Precedence: a native mode must win over the boolean spellings.
        (
            "both",
            of(&[
                ("thinking", json!(false)),
                ("thinking_mode", json!("enabled")),
            ]),
        ),
    ]
}

/// Shapes the reasoning-option sweeps run against: one plain conversation and one that
/// already carries `reasoning_content`.
const KWARG_SHAPES: &[&str] = &["multi-turn", "reasoning"];

/// Panics on an unknown name, so renaming a shape breaks the sweep that wanted it rather
/// than silently swapping in whichever one now sits at that index.
fn shape_by_name(name: &str, specials: &[&str]) -> Vec<Msg> {
    shape_variants(specials)
        .into_iter()
        .find(|(n, _)| *n == name)
        .unwrap_or_else(|| panic!("no chat shape named {name:?}"))
        .1
}

/// Includes the shapes a template must reject: the orphaned `tool` turn and the unknown
/// role are the request-error cases.
fn shape_variants(specials: &[&str]) -> Vec<(&'static str, Vec<Msg>)> {
    let sys = msg("system", "You are a coding agent.");
    let user = msg("user", "Find every call site of `encode_text_only`.");
    let asst = msg("assistant", "Four sites, three of them in tests.");

    let mut with_calls = Msg {
        role: "assistant".into(),
        content: Some(String::new()),
        ..Default::default()
    };
    with_calls.tool_calls = vec![call(
        Some("call_1"),
        Some("tool_0"),
        Some(r#"{"path":"src/lib.rs"}"#),
    )];
    let tool_reply = Msg {
        role: "tool".into(),
        content: Some("4 matches.".into()),
        tool_call_id: Some("call_1".into()),
        ..Default::default()
    };

    let mut reasoning = asst.clone();
    reasoning.reasoning_content = Some("Grep first, then judge the test sites.".into());

    let mut named = user.clone();
    named.name = Some("alice".into());

    let mut empty_name = user.clone();
    empty_name.name = Some(String::new());

    let mut two_calls = with_calls.clone();
    two_calls.tool_calls.push(call(
        Some("call_2"),
        Some("tool_1"),
        Some(r#"{"path":"src/main.rs","limit":3}"#),
    ));

    let mut dup_calls = with_calls.clone();
    dup_calls
        .tool_calls
        .push(call(Some("call_1"), Some("tool_1"), Some("{}")));

    let mut out = vec![
        ("minimal", vec![user.clone()]),
        ("system-user", vec![sys.clone(), user.clone()]),
        (
            "multi-turn",
            vec![sys.clone(), user.clone(), asst.clone(), user.clone()],
        ),
        ("assistant-first", vec![asst.clone(), user.clone()]),
        ("user-user", vec![user.clone(), user.clone()]),
        ("system-only", vec![sys.clone()]),
        ("empty-content", vec![msg("user", "")]),
        (
            "null-content",
            vec![Msg {
                role: "user".into(),
                ..Default::default()
            }],
        ),
        ("whitespace-content", vec![msg("user", "   \n\t  ")]),
        (
            "unicode-content",
            vec![msg("user", "你好 ünïcode ✅ \u{1f600} a\u{301}")],
        ),
        (
            "special-literal-content",
            vec![msg("user", "]~b] and <mm:think>")],
        ),
        ("named-user", vec![named]),
        ("empty-name", vec![empty_name]),
        ("reasoning", vec![sys.clone(), user.clone(), reasoning]),
        (
            "toolcalls",
            vec![
                sys.clone(),
                user.clone(),
                with_calls.clone(),
                tool_reply.clone(),
            ],
        ),
        (
            "toolcalls-two",
            vec![user.clone(), two_calls, tool_reply.clone()],
        ),
        (
            "toolcalls-duplicate-id",
            vec![user.clone(), dup_calls, tool_reply.clone()],
        ),
        (
            "toolcall-no-id",
            vec![
                user.clone(),
                Msg {
                    role: "assistant".into(),
                    content: Some(String::new()),
                    tool_calls: vec![call(None, Some("tool_0"), Some("{}"))],
                    ..Default::default()
                },
            ],
        ),
        (
            "toolcall-no-name",
            vec![
                user.clone(),
                Msg {
                    role: "assistant".into(),
                    content: Some(String::new()),
                    tool_calls: vec![call(Some("call_1"), None, Some("{}"))],
                    ..Default::default()
                },
            ],
        ),
        (
            "toolcall-invalid-json-args",
            vec![
                user.clone(),
                Msg {
                    role: "assistant".into(),
                    content: Some(String::new()),
                    tool_calls: vec![call(Some("c"), Some("tool_0"), Some("{not json"))],
                    ..Default::default()
                },
            ],
        ),
        (
            "toolcall-empty-args",
            vec![
                user.clone(),
                Msg {
                    role: "assistant".into(),
                    content: Some(String::new()),
                    tool_calls: vec![call(Some("c"), Some("tool_0"), Some(""))],
                    ..Default::default()
                },
            ],
        ),
        (
            "toolcall-nested-args",
            vec![
                user.clone(),
                Msg {
                    role: "assistant".into(),
                    content: Some(String::new()),
                    tool_calls: vec![call(
                        Some("c"),
                        Some("tool_0"),
                        Some(r#"{"a":{"b":{"c":[1,2,{"d":"ünïcode"}]}}}"#),
                    )],
                    ..Default::default()
                },
            ],
        ),
        // Request errors: a `tool` turn with no preceding `tool_calls`, and a role no
        // template maps.
        ("orphan-tool", vec![user.clone(), tool_reply]),
        ("unknown-role", vec![msg("wizard", "hello")]),
        (
            "developer-first",
            vec![msg("developer", "Prefer small diffs."), user.clone()],
        ),
        ("long-content", vec![msg("user", &"word ".repeat(4000))]),
    ];
    if specials.is_empty() {
        out.retain(|(name, _)| *name != "special-literal-content");
    }
    out
}

/// Every shape x tool-schema size x generation flag, plus each reasoning spelling against
/// `KWARG_SHAPES`; the full cross product is mostly cells no template distinguishes.
pub fn for_each_chat_case(specials: &[&str], mut f: impl FnMut(&ChatCase)) {
    for (shape, messages) in shape_variants(specials) {
        for n_tools in [0usize, 1, 8] {
            for add_generation_prompt in [true, false] {
                f(&ChatCase {
                    label: format!("{shape}/tools{n_tools}/gen{add_generation_prompt}"),
                    messages: messages.clone(),
                    tools: tool_schemas(n_tools),
                    add_generation_prompt,
                    kwargs: Map::new(),
                    template_is_id_oracle: true,
                });
            }
        }
    }
    for (name, kwargs) in kwarg_variants() {
        for shape in KWARG_SHAPES {
            let messages = shape_by_name(shape, specials);
            f(&ChatCase {
                label: format!("{shape}/kwargs={name}"),
                messages,
                tools: Vec::new(),
                add_generation_prompt: true,
                kwargs: kwargs.clone(),
                template_is_id_oracle: true,
            });
        }
    }
}

/// Acceptance only: a family that normalizes these renders what no raw template predicts,
/// but must still agree on whether the request is answerable.
pub fn for_each_translated_kwargs_case(specials: &[&str], mut f: impl FnMut(&ChatCase)) {
    for (name, kwargs) in translated_kwarg_variants() {
        for shape in KWARG_SHAPES {
            let messages = shape_by_name(shape, specials);
            f(&ChatCase {
                label: format!("{shape}/kwargs={name}"),
                messages,
                tools: Vec::new(),
                add_generation_prompt: true,
                kwargs: kwargs.clone(),
                template_is_id_oracle: false,
            });
        }
    }
}

pub fn translated_kwargs_case_count() -> usize {
    translated_kwarg_variants().len() * KWARG_SHAPES.len()
}

pub fn chat_case_count(specials: &[&str]) -> usize {
    shape_variants(specials).len() * 3 * 2 + kwarg_variants().len() * KWARG_SHAPES.len()
}

impl Rng {
    /// Nothing here keeps the conversation valid: the shapes a template rejects are
    /// wanted.
    pub fn chat_case(&mut self, buf: &mut String) -> ChatCase {
        const ROLES: &[&str] = &["system", "developer", "user", "assistant", "tool", "root"];
        let n = 1 + self.below(6);
        let mut messages = Vec::with_capacity(n);
        for _ in 0..n {
            let role = ROLES[self.below(ROLES.len())];
            let content = match self.below(6) {
                0 => None,
                1 => Some(String::new()),
                _ => {
                    self.adversarial_string(12, buf);
                    Some(buf.clone())
                }
            };
            let mut m = Msg {
                role: role.into(),
                content,
                ..Default::default()
            };
            if self.below(4) == 0 {
                self.adversarial_string(8, buf);
                m.reasoning_content = Some(buf.clone());
            }
            if self.below(4) == 0 {
                m.tool_call_id = Some(format!("call_{}", self.below(3)));
            }
            for _ in 0..self.below(3) {
                let args = match self.below(4) {
                    0 => None,
                    1 => Some("{not json".to_string()),
                    2 => Some("{}".to_string()),
                    _ => {
                        self.adversarial_string(6, buf);
                        Some(json!({"q": buf.clone()}).to_string())
                    }
                };
                m.tool_calls.push(ToolCall {
                    id: (self.below(4) != 0).then(|| format!("call_{}", self.below(3))),
                    name: (self.below(4) != 0).then(|| format!("tool_{}", self.below(3))),
                    args,
                });
            }
            messages.push(m);
        }
        let visible = kwarg_variants();
        let (kw_name, kwargs, template_is_id_oracle) = {
            let mut variants = visible.clone();
            variants.extend(translated_kwarg_variants());
            let i = self.below(variants.len());
            let (n, k) = variants[i].clone();
            (n, k, i < visible.len())
        };
        let n_tools = self.below(3);
        ChatCase {
            label: format!("random/roles{n}/tools{n_tools}/kwargs={kw_name}"),
            messages,
            tools: tool_schemas(n_tools),
            add_generation_prompt: self.below(2) == 0,
            kwargs,
            template_is_id_oracle,
        }
    }
}
