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
//! Universal — drop-in encoder for any HuggingFace-style chat model.
//!
//! Pipeline: render the model's Jinja2 chat template via minijinja, then
//! tokenize the rendered prompt via the HF `tokenizers` crate. Loads
//! `tokenizer.json` and `tokenizer_config.json` (or `chat_template.jinja`)
//! from the HuggingFace Hub on construction.
//!
//! Unlike the model-specific encoders (KimiK2, KimiK25, DeepSeek), this
//! encoder is generic and works for Gemma, Llama, Mistral, Qwen, Phi, etc.
//! It is slower per-call than the baked-in encoders (string template
//! rendering + general-purpose BPE), but it covers every model the
//! orchestrator might serve without per-model code.
//!
//! Not thread-safe per instance — callers pool instances and round-robin.

use std::{
    borrow::Cow,
    hash::{Hash, Hasher},
    path::{Path, PathBuf},
    sync::{LazyLock, OnceLock},
};

use minijinja::{Environment, ErrorKind, value::Value as MJValue};
use serde::{Deserialize, Serialize};
use serde_json::{Map as JsonMap, Value as JsonValue};
use tokenizer_core::{
    DecodeResult, Vocabulary,
    byte_level::vocabulary_from_tokenizer_json,
    families::checkpoints::{self, Candidate, DefaultEffect, KwargDefault},
    reasoning::{EffortContract, ReasoningSpec, keys},
};
use tokenizers::{
    SplitDelimiterBehavior, Tokenizer,
    pre_tokenizers::{
        byte_level::ByteLevel as PreByteLevel,
        sequence::Sequence as PreTokenizerSequence,
        split::{Split, SplitPattern},
    },
};

use crate::{
    EncoderError,
    cache::Config,
    chat_message::MessageContent,
    control_tokens::{ControlTokens, Marker},
    engine::{HfEngine, TextDecode},
    glm5_tool_results::{linearize_tool_results, order_tool_results},
    raw::{RawContent, RawMessage, RawPart},
    reasoning_check::{self, Emit, Emitted},
    whole_prompt::{HashRequestMsg, WholePromptEncoder, WholePromptFraming},
};

/// serde_json [`Formatter`](serde_json::ser::Formatter) with configurable element/key separators (no
/// indentation), so `tojson` can reproduce Python `json.dumps` separators
/// exactly — default `(", ", ": ")`, or whatever a template passes.
struct SepFormatter<'a> {
    item: &'a [u8],
    key: &'a [u8],
}

impl serde_json::ser::Formatter for SepFormatter<'_> {
    fn begin_array_value<W: ?Sized + std::io::Write>(
        &mut self,
        w: &mut W,
        first: bool,
    ) -> std::io::Result<()> {
        if first {
            Ok(())
        } else {
            w.write_all(self.item)
        }
    }
    fn begin_object_key<W: ?Sized + std::io::Write>(
        &mut self,
        w: &mut W,
        first: bool,
    ) -> std::io::Result<()> {
        if first {
            Ok(())
        } else {
            w.write_all(self.item)
        }
    }
    fn begin_object_value<W: ?Sized + std::io::Write>(&mut self, w: &mut W) -> std::io::Result<()> {
        w.write_all(self.key)
    }
    /// `json.dumps` spells a float as `repr` does and serde_json does not; see
    /// [`crate::python`].
    fn write_f64<W: ?Sized + std::io::Write>(
        &mut self,
        w: &mut W,
        value: f64,
    ) -> std::io::Result<()> {
        w.write_all(crate::python::python_float_repr(value).as_bytes())
    }
    /// `arbitrary_precision` hands every number here as its literal, past
    /// `write_f64`, so a float would keep serde_json's spelling.
    fn write_number_str<W: ?Sized + std::io::Write>(
        &mut self,
        w: &mut W,
        value: &str,
    ) -> std::io::Result<()> {
        match value.parse::<f64>() {
            Ok(f) if value.contains(['.', 'e', 'E']) && f.is_finite() => self.write_f64(w, f),
            _ => w.write_all(value.as_bytes()),
        }
    }
}

/// Serialize as Python `json.dumps(value, ensure_ascii=False, separators=(item, key))`
/// does: its float spelling and separators change the prompt bytes and so the ids.
pub(crate) fn json_dumps(value: &JsonValue, item: &str, key: &str) -> String {
    let mut buf = Vec::new();
    let mut ser = serde_json::Serializer::with_formatter(
        &mut buf,
        SepFormatter {
            item: item.as_bytes(),
            key: key.as_bytes(),
        },
    );
    value.serialize(&mut ser).expect("json serialize");
    String::from_utf8(buf).expect("serde_json emits UTF-8")
}

/// A minijinja environment matching the reference, which renders every chat template
/// through `ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)` with the
/// `loopcontrols` extension, a pycompat shim, `raise_exception`, a `json.dumps`-spaced
/// `tojson`, and CPython float formatting. Properties of the reference, not of any family.
/// `loopcontrols` is a crate feature rather than a setting here.
pub(crate) fn reference_environment() -> Environment<'static> {
    let mut env = Environment::new();
    env.set_trim_blocks(true);
    env.set_lstrip_blocks(true);
    env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
    env.add_function(
        "raise_exception",
        |msg: String| -> Result<minijinja::value::Value, minijinja::Error> {
            Err(minijinja::Error::new(
                minijinja::ErrorKind::InvalidOperation,
                msg,
            ))
        },
    );
    env.add_filter("tojson", tojson_filter);
    crate::python::set_python_float_formatter(&mut env);
    env
}

/// The environment a checkpoint's own template renders in: the reference
/// environment plus `strftime_now`, which transformers also registers.
///
/// Llama-3.1/3.2 and several Mistral templates call it (e.g. "Today Date:
/// {{ strftime_now('%d %b %Y') }}") and fail to render without it. UTC rather
/// than local keeps output deterministic for caching; the timezone is not
/// tokenization-critical for a date in a system prompt.
pub(crate) fn universal_environment() -> Environment<'static> {
    let mut env = reference_environment();
    env.add_function("strftime_now", |fmt: String| strftime_now(&fmt));
    env
}

/// `tojson` filter matching HuggingFace transformers' Jinja `tojson`, which is
/// `json.dumps(x, ensure_ascii=False, indent=indent, separators=separators,
/// sort_keys=sort_keys)`. minijinja's built-in emits compact JSON (no spaces
/// after `:`/`,`), which re-tokenizes differently from the Python reference
/// (e.g. tool definitions).
pub(crate) fn tojson_filter(
    value: minijinja::Value,
    kwargs: minijinja::value::Kwargs,
) -> Result<String, minijinja::Error> {
    // `json.dumps` raises TypeError on jinja2's Undefined, where minijinja serializes it
    // to `null`. Silently rendering `null` turns malformed client input into a plausible
    // prompt: M3's `{{ tool.function | tojson }}` emits `<tool>null</tool>` for a tool
    // sent flat (`{"name": ...}`) instead of OpenAI-wrapped, so the model is told a tool
    // exists with no schema rather than the request being rejected.
    if value.is_undefined() {
        return Err(minijinja::Error::new(
            ErrorKind::InvalidOperation,
            "tojson: cannot serialize an undefined value",
        ));
    }
    let mut jv: JsonValue = serde_json::to_value(&value)
        .map_err(|e| minijinja::Error::new(ErrorKind::InvalidOperation, format!("tojson: {e}")))?;
    let indent: Option<usize> = kwargs.get("indent").unwrap_or(None);
    // Python's default separators are (", ", ": ") with no indent, or
    // (",", ": ") when indent is set. A template may override via separators.
    let seps: Option<Vec<String>> = kwargs.get("separators").unwrap_or(None);
    let _ = kwargs.get::<Option<minijinja::Value>>("ensure_ascii"); // always UTF-8 (=False)
    // `json.dumps` tests `if sort_keys:`, so any truthy value sorts.
    let sort_keys: bool = kwargs
        .get::<Option<minijinja::Value>>("sort_keys")
        .unwrap_or(None)
        .is_some_and(|v| v.is_true());
    kwargs.assert_all_used()?;
    if sort_keys {
        // Byte order of UTF-8 keys is code-point order, which Python sorts by.
        jv.sort_all_objects();
    }

    let Some(n) = indent else {
        let (item, key) = match &seps {
            Some(s) if s.len() == 2 => (s[0].as_str(), s[1].as_str()),
            _ => (", ", ": "),
        };
        return Ok(json_dumps(&jv, item, key));
    };
    let mut buf = Vec::new();
    let pad = vec![b' '; n];
    let mut ser = serde_json::Serializer::with_formatter(
        &mut buf,
        serde_json::ser::PrettyFormatter::with_indent(&pad),
    );
    jv.serialize(&mut ser).expect("json serialize");
    Ok(String::from_utf8(buf).expect("serde_json emits UTF-8"))
}
use crate::strftime::strftime_now;

/// OpenAI-shaped chat message for chat template rendering.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Message {
    pub role: String,
    #[serde(default)]
    pub content: Option<Content>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    /// Omitted when None so key-presence templates match Python jinja2, where
    /// a plain message simply has no `tool_calls` key. gpt-oss/harmony gates on
    /// `{%- if "tool_calls" in message %}`; an always-present `tool_calls: null`
    /// makes that test true on ordinary assistant turns and the template then
    /// indexes `message.tool_calls[0]` on null → UndefinedError. Truthiness- or
    /// `.get()`-guarded access (e.g. Gemma's `if message['tool_calls']`) still
    /// works: minijinja yields a falsy Undefined for a missing key.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ToolCallInput>>,
}

/// A message's content: a string, or the parts transformers hands a template (see
/// [`RawContent`](crate::raw::RawContent)). Deserializes from a string only. `Parts` is input
/// only for a family whose template renders parts (Universal, Gemma 4): Llama 3, which shares
/// this message, would render it unflattened.
#[derive(Debug, Clone, Serialize)]
#[serde(untagged)]
pub enum Content {
    Text(String),
    Parts(Vec<Part>),
}

#[derive(Debug, Clone, Serialize)]
#[serde(tag = "type", rename_all = "lowercase")]
pub enum Part {
    Text { text: String },
    Image,
}

impl From<String> for Content {
    fn from(text: String) -> Self {
        Self::Text(text)
    }
}

impl<'de> Deserialize<'de> for Content {
    fn deserialize<D: serde::Deserializer<'de>>(de: D) -> Result<Self, D::Error> {
        String::deserialize(de).map(Self::Text)
    }
}

impl Content {
    pub(crate) fn from_raw(raw: &RawContent<'_>) -> Self {
        match raw {
            RawContent::Text(text) => Self::Text((*text).to_owned()),
            RawContent::Parts(parts) => Self::Parts(
                parts
                    .iter()
                    .map(|part| match part {
                        RawPart::Text(text) => Part::Text {
                            text: (*text).to_owned(),
                        },
                        RawPart::Image => Part::Image,
                    })
                    .collect(),
            ),
        }
    }

    fn raw_parts(parts: &[Part]) -> impl ExactSizeIterator<Item = RawPart<'_>> {
        parts.iter().map(|part| match part {
            Part::Text { text } => RawPart::Text(text),
            Part::Image => RawPart::Image,
        })
    }
}

impl MessageContent for Content {
    fn from_message(raw: &RawMessage<'_>) -> Option<Self> {
        raw.content.as_ref().map(Self::from_raw)
    }

    fn text(&self) -> Option<Cow<'_, str>> {
        match self {
            Self::Text(text) => Some(Cow::Borrowed(text)),
            Self::Parts(parts) => crate::raw::joined_text(Self::raw_parts(parts)).map(Cow::Owned),
        }
    }

    fn hash_layout<H: Hasher>(&self, h: &mut H) {
        if let Self::Parts(parts) = self {
            crate::raw::hash_part_layout(h, Self::raw_parts(parts));
        }
    }
}

impl Message {
    /// This message with the control tokens in every string marked.
    fn marked(&self, marker: Marker<'_>) -> Self {
        let text = |text: &Option<String>| text.as_deref().map(|text| marker.text(text));
        Self {
            role: marker.text(&self.role),
            content: self.content.as_ref().map(|content| match content {
                Content::Text(text) => Content::Text(marker.text(text)),
                Content::Parts(parts) => Content::Parts(
                    parts
                        .iter()
                        .map(|part| match part {
                            Part::Text { text } => Part::Text {
                                text: marker.text(text),
                            },
                            Part::Image => Part::Image,
                        })
                        .collect(),
                ),
            }),
            name: text(&self.name),
            reasoning_content: text(&self.reasoning_content),
            tool_call_id: text(&self.tool_call_id),
            tool_calls: self.tool_calls.as_ref().map(|calls| {
                calls
                    .iter()
                    .map(|call| ToolCallInput {
                        id: text(&call.id),
                        kind: marker.text(&call.kind),
                        function: FunctionCallInput {
                            name: text(&call.function.name),
                            arguments: marker.json(&call.function.arguments),
                        },
                    })
                    .collect()
            }),
        }
    }

    pub fn new(role: impl Into<String>, content: impl Into<String>) -> Self {
        Self {
            role: role.into(),
            content: Some(Content::Text(content.into())),
            ..Self::default()
        }
    }
}

/// Keys as the borrowed [`RawMessage`] does, layout suffix included.
impl HashRequestMsg for Message {
    fn hash_fields<H: Hasher>(&self, h: &mut H) {
        self.role.hash(h);
        self.content.as_ref().and_then(Content::text).hash(h);
        self.name.hash(h);
        self.reasoning_content.hash(h);
        self.tool_call_id.hash(h);
        match &self.tool_calls {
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
        if let Some(content) = &self.content {
            content.hash_layout(h);
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolCallInput {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    /// OpenAI tool calls are always `"function"`, and several chat templates
    /// render it verbatim (e.g. DeepSeek-V3: `<｜tool▁call▁begin｜>' + tool['type']
    /// + '<｜tool▁sep｜>' + tool['function']\['name'\]`). Omitting the key left
    /// `tool['type']` undefined and aborted the render, so it is always emitted.
    #[serde(rename = "type")]
    pub kind: String,
    pub function: FunctionCallInput,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FunctionCallInput {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    /// Tool-call arguments, decoded to a mapping so templates can iterate
    /// (`.items()`, `| dictsort`) or re-serialize (`| tojson`) them, never a
    /// string. The borrowed→owned path decodes via
    /// `crate::raw::normalize_tool_arguments`; the serde path (e.g. the pyo3
    /// `UniversalEncoder`, which sends OpenAI's JSON-*string* `arguments`) decodes
    /// via `crate::raw::deserialize_tool_arguments`, so both agree.
    #[serde(
        default = "crate::raw::empty_tool_arguments",
        deserialize_with = "crate::raw::deserialize_tool_arguments",
        serialize_with = "crate::template_json::value"
    )]
    pub arguments: JsonValue,
}

/// Errors from Universal construction or encoding.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("hf-hub fetch failed for {file} of {model}: {source}")]
    HubFetch {
        model: String,
        file: &'static str,
        #[source]
        source: Box<dyn std::error::Error + Send + Sync>,
    },
    #[error("failed to parse tokenizer_config.json for {model}: {source}")]
    ParseConfig {
        model: String,
        #[source]
        source: serde_json::Error,
    },
    #[error("failed to read {path}: {source}")]
    ReadFile {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("failed to load tokenizer.json for {model}: {source}")]
    LoadTokenizer {
        model: String,
        #[source]
        source: tokenizers::Error,
    },
    #[error("failed to build the {class} pre-tokenizer for {model}: {source}")]
    BuildPreTokenizer {
        model: String,
        class: &'static str,
        #[source]
        source: tokenizers::Error,
    },
    #[error("failed to render chat template for {model}: {source}")]
    Render {
        model: String,
        #[source]
        source: minijinja::Error,
    },
    #[error("failed to encode prompt for {model}: {source}")]
    Encode {
        model: String,
        #[source]
        source: tokenizers::Error,
    },
    // Unreachable in practice; Err preferred over panic under `panic = "abort"`.
    #[error("template render produced non-UTF-8 bytes for {model}")]
    RenderNotUtf8 { model: String },
}

const CHAT_TEMPLATE: &str = "chat";
// HF stores a separate "tool_use" template variant in some repos;
// apply_chat_template selects it when `tools` are passed. Registered under
// this name and chosen per-request when the request carries tools.
const CHAT_TEMPLATE_TOOL_USE: &str = "chat.tool_use";
// Whole-prompt entries are client-controlled; clamp tighter than K2/K25's 2 GiB default.
// 1 GiB fits ~256 cached 4 MiB-prompts per slot — adequate for 1 M-context working sets.
const UNIVERSAL_CACHE_BUDGET_CEILING: usize = 1024 * 1024 * 1024;

#[derive(Serialize)]
struct RenderCtx<'a, M: Serialize = Message> {
    #[serde(flatten, serialize_with = "crate::template_json::map")]
    kwargs: &'a JsonMap<String, JsonValue>,
    messages: &'a [M],
    /// `None` (serialized as `null`) when the request carries no tools, so
    /// `tools is none` / `tools is not none` template branches match
    /// transformers (which passes `tools=None`). An empty `[]` here would read
    /// as "tools present" and leak tool-instruction blocks into every prompt
    /// (e.g. Llama-3's `{%- if tools is not none %}`).
    #[serde(serialize_with = "crate::template_json::opt_slice")]
    tools: Option<&'a [JsonValue]>,
    add_generation_prompt: bool,
    bos_token: &'a MJValue,
    eos_token: &'a MJValue,
}

static EMPTY_KWARGS: LazyLock<JsonMap<String, JsonValue>> = LazyLock::new(JsonMap::new);

/// Universal whole-prompt framing: the per-instance HF tokenizer plus the
/// minijinja environment (chat + optional tool_use templates) loaded from the
/// model's Hub repo, rendering through a reusable byte buffer and encoding +
/// decoding through the HF `tokenizers` engine.
pub struct UniversalFraming {
    model_id: String,
    tokenizer: Tokenizer,
    env: Environment<'static>,
    bos_value: MJValue,
    eos_value: MJValue,
    /// Whether a `tool_use` template variant was registered (selected at
    /// render time when the request carries tools).
    has_tool_use_template: bool,
    /// How the wire request's adjacent text parts join (see
    /// [`class_content_part_separator`]).
    content_part_separator: &'static str,
    /// The registered templates whose GLM-5.3 tool-result ordering was swapped
    /// for a linear one, so a request rendering through one must have its
    /// messages ordered first (see [`crate::glm5_tool_results`]).
    ordered_templates: Vec<&'static str>,
    render_buf: crate::whole_prompt::RenderBuf,
    /// Where [`Self::vocabulary`] reads from. Kept as a path, not text: the file
    /// runs to megabytes (12 MB for Qwen 3.8) and most callers never ask.
    tokenizer_json_path: PathBuf,
    /// [`Self::vocabulary`]'s answer, built at most once.
    vocab: OnceLock<Option<Vocabulary>>,
    /// The contract this checkpoint's own template verified against, declared
    /// or found by rendering, or `None` when neither did and its reasoning
    /// kwargs pass through.
    contract: Option<Candidate>,
    /// Set when the checkpoint turns on `sanitize_control_tokens`.
    control_tokens: Option<ControlTokens>,
}

/// The HF cache Universal loads a checkpoint through. Anything that inspects a
/// checkpoint before Universal loads it reads this one, so both see the same
/// files. `None` when no cache directory can be named at all.
pub(crate) fn hub_cache() -> Option<hf_hub::Cache> {
    hub_cache_dir(&env_var, std::env::home_dir().as_deref()).map(hf_hub::Cache::new)
}

/// A file inside a repo in [`hub_cache`], or `None` when it is not cached.
/// Tests and benches gate on it, so they look where Universal loads from. The
/// `refs` entry wins, being the revision the loader resolves; a repo fetched
/// by revision has no `refs/`, so it falls back to snapshots, lowest first.
// hf-hub's `Cache::from_env` ignores `HF_HOME` and the legacy cache variable,
// so tests resolve through this crate's own precedence instead.
#[doc(hidden)]
pub fn cached_file(repo: &str, filename: &str) -> Option<PathBuf> {
    let cache = hub_cache()?;
    let repo = hf_hub::Repo::model(repo.to_string());
    if let Some(path) = cache.repo(repo.clone()).get(filename) {
        return Some(path);
    }
    let snapshots = cache.path().join(repo.folder_name()).join("snapshots");
    let mut dirs: Vec<PathBuf> = std::fs::read_dir(snapshots)
        .ok()?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .collect();
    dirs.sort();
    dirs.into_iter()
        .map(|d| d.join(filename))
        .find(|p| p.exists())
}

/// A checkpoint file a pipeline artifact references: inside `repo` when it is a
/// local directory, else in [`hub_cache`] at the commit `revision`, downloaded
/// there on a miss as [`Universal::new`] downloads.
///
/// # Errors
///
/// A file the local directory lacks, no cache directory, or a failed download.
pub fn checkpoint_file(repo: &str, revision: &str, path: &str) -> Result<PathBuf, String> {
    let local = Path::new(repo);
    if local.is_dir() {
        let file = local.join(path);
        return if file.is_file() {
            Ok(file)
        } else {
            Err(format!("{repo} has no {path}"))
        };
    }
    let cache = hub_cache().ok_or("no HF cache directory: set HF_HUB_CACHE or HF_HOME")?;
    let hub_repo = hf_hub::Repo::with_revision(
        repo.to_string(),
        hf_hub::RepoType::Model,
        revision.to_string(),
    );
    // `CacheRepo::get` reads `refs/<revision>`, which a commit fetched by the
    // Python exporter has none of, so its snapshot is looked up directly.
    let snapshot = cache
        .path()
        .join(hub_repo.folder_name())
        .join("snapshots")
        .join(revision)
        .join(path);
    if snapshot.is_file() {
        return Ok(snapshot);
    }
    if hub_offline(&env_var) {
        return Err(format!(
            "{path} from {repo}@{revision} is not in the HF cache, and HF_HUB_OFFLINE is set"
        ));
    }
    hf_hub::api::sync::ApiBuilder::from_cache(cache)
        .with_token(hub_token())
        .build()
        .and_then(|api| api.repo(hub_repo).get(path))
        .map_err(|error| format!("{path} from {repo}@{revision}: {error}"))
}

/// Whether `HF_HUB_OFFLINE` holds a value `huggingface_hub` reads as true.
fn hub_offline(env: &dyn Fn(&str) -> Option<std::ffi::OsString>) -> bool {
    env("HF_HUB_OFFLINE").is_some_and(|value| {
        ["1", "ON", "YES", "TRUE"]
            .iter()
            .any(|truthy| value.eq_ignore_ascii_case(truthy))
    })
}

/// The Hub token, by `huggingface_hub`'s precedence: `HF_TOKEN`, else the
/// login token `huggingface-cli login` stores in `HF_HOME`. `hf_hub` looks for
/// the latter beside the cache directory instead, which is only `HF_HOME` when
/// `HF_HUB_CACHE` is unset.
fn hub_token() -> Option<String> {
    hub_token_from(&env_var, std::env::home_dir().as_deref())
}

fn hub_token_from(
    env: &dyn Fn(&str) -> Option<std::ffi::OsString>,
    home: Option<&std::path::Path>,
) -> Option<String> {
    let nonempty = |token: String| Some(token.trim().to_string()).filter(|t| !t.is_empty());
    // A blank `HF_TOKEN` counts as unset, as in `huggingface_hub`, so the login
    // token still applies.
    env("HF_TOKEN")
        .and_then(|token| token.into_string().ok())
        .and_then(nonempty)
        .or_else(|| nonempty(std::fs::read_to_string(hf_home(env, home)?.join("token")).ok()?))
}

/// An environment variable, with an empty one counting as unset.
fn env_var(key: &str) -> Option<std::ffi::OsString> {
    std::env::var_os(key).filter(|value| !value.is_empty())
}

/// `huggingface_hub`'s own directory: `HF_HOME`, else
/// `$XDG_CACHE_HOME/huggingface`, else `~/.cache/huggingface`.
fn hf_home(
    env: &dyn Fn(&str) -> Option<std::ffi::OsString>,
    home: Option<&std::path::Path>,
) -> Option<PathBuf> {
    env("HF_HOME")
        .map(PathBuf::from)
        .or_else(|| env("XDG_CACHE_HOME").map(|cache| PathBuf::from(cache).join("huggingface")))
        .or_else(|| home.map(|home| home.join(".cache/huggingface")))
}

/// The hub cache directory, by `huggingface_hub`'s precedence: `HF_HUB_CACHE`
/// (or its legacy `HUGGINGFACE_HUB_CACHE`), else [`hf_home`]`/hub`. MAX
/// downloads checkpoints there, so following it finds them where `hf_hub`'s
/// own default (always `~/.cache`) would not.
fn hub_cache_dir(
    env: &dyn Fn(&str) -> Option<std::ffi::OsString>,
    home: Option<&std::path::Path>,
) -> Option<PathBuf> {
    env("HF_HUB_CACHE")
        .or_else(|| env("HUGGINGFACE_HUB_CACHE"))
        .map(PathBuf::from)
        .or_else(|| hf_home(env, home).map(|hf_home| hf_home.join("hub")))
}

/// The chat template `model`'s checkpoint ships, read from the HF cache at the
/// revision Universal loads (its pin, or `refs/main` for a repo that tracks the
/// tip) by Universal's own rule, so what routing inspects is what the fallback
/// would render. No network I/O: a repo not cached at that revision has none.
pub(crate) fn cached_template(cache: &hf_hub::Cache, model: &str) -> Option<String> {
    let hub_repo = hf_hub::Repo::model(model.to_string());
    if let Some(revision) = tokenizer_core::families::checkpoints::artifact_revision(model) {
        // As `checkpoint_file`: a pinned commit has no `refs/`, so its
        // snapshot is read directly.
        let snapshot = cache
            .path()
            .join(hub_repo.folder_name())
            .join("snapshots")
            .join(revision);
        let file = |name: &str| Some(snapshot.join(name)).filter(|path| path.is_file());
        return template_from(file("tokenizer_config.json"), file("chat_template.jinja"));
    }
    let repo = cache.repo(hub_repo);
    template_from(
        repo.get("tokenizer_config.json"),
        repo.get("chat_template.jinja"),
    )
}

/// The chat template `model`'s checkpoint ships, by Universal's own rule: in
/// `model` when it is a local directory, else in the HF cache's copy of the
/// repo that holds its tokenizer files. No network I/O.
pub(crate) fn checkpoint_template(model: &str) -> Option<String> {
    let local = Path::new(model);
    if local.is_dir() {
        let file = |name: &str| Some(local.join(name)).filter(|path| path.is_file());
        return template_from(file("tokenizer_config.json"), file("chat_template.jinja"));
    }
    let repo = tokenizer_core::families::checkpoints::artifact_repo(model);
    cached_template(&hub_cache()?, repo)
}

/// The default chat template of a checkpoint whose `tokenizer_config.json`
/// and standalone `chat_template.jinja` are at `config` and `standalone`.
fn template_from(config: Option<PathBuf>, standalone: Option<PathBuf>) -> Option<String> {
    let cfg = config
        .and_then(|path| std::fs::read(path).ok())
        .and_then(|bytes| serde_json::from_slice(&bytes).ok())
        .unwrap_or(JsonValue::Null);
    chat_template_source(&cfg, read_standalone(standalone).ok()?)
}

/// The `tokenizer_config.json` at `path`, parsed.
fn read_config(model_id: &str, path: &Path) -> Result<JsonValue, Error> {
    let bytes = std::fs::read(path).map_err(|source| Error::ReadFile {
        path: path.to_path_buf(),
        source,
    })?;
    serde_json::from_slice(&bytes).map_err(|source| Error::ParseConfig {
        model: model_id.to_string(),
        source,
    })
}

/// The standalone `chat_template.jinja` at `path`, if the repo has one.
fn read_standalone(path: Option<PathBuf>) -> Result<Option<String>, Error> {
    path.map(|path| {
        std::fs::read_to_string(&path).map_err(|source| Error::ReadFile { path, source })
    })
    .transpose()
}

impl UniversalFraming {
    /// Construct from a HuggingFace model ID (e.g. `"google/gemma-2-2b-it"`).
    /// Downloads `tokenizer.json` and `tokenizer_config.json` (and the
    /// optional standalone `chat_template.jinja`) from the Hub, populating
    /// the HF cache. Subsequent calls for the same model are cache-hot.
    fn new(model_id: &str) -> Result<Self, Error> {
        let cache = hub_cache().ok_or_else(|| Error::HubFetch {
            model: model_id.to_string(),
            file: "<cache>",
            source: "no HF cache directory: set HF_HUB_CACHE or HF_HOME".into(),
        })?;
        let api = hf_hub::api::sync::ApiBuilder::from_cache(cache)
            .with_token(hub_token())
            .build()
            .map_err(|e| Error::HubFetch {
                model: model_id.to_string(),
                file: "<api>",
                source: Box::new(e),
            })?;
        // A weights-only release (Mistral Large 4 NVFP4) has no tokenizer files
        // of its own; its artifacts are a sibling repo's, byte-identical. The
        // resolved repo is what the pin is looked up by, so only the repo the
        // revision belongs to is fetched at it, and a requant in another org
        // keeps its own `main`.
        let repo_id = tokenizer_core::families::checkpoints::artifact_repo(model_id).to_string();
        let revision = tokenizer_core::families::checkpoints::artifact_revision(model_id);
        let tip = api.model(repo_id.clone());
        // A pinned commit is read from its snapshot, as an artifact's files are:
        // `CacheRepo::get` wants a `refs/<commit>` that Python never writes, so it
        // would download again, and a gated repo refuses that without a token.
        let fetch = |file: &'static str| {
            let path: Result<PathBuf, Box<dyn std::error::Error + Send + Sync>> = match revision {
                Some(revision) => checkpoint_file(&repo_id, revision, file).map_err(Into::into),
                None => tip.get(file).map_err(Into::into),
            };
            path.map_err(|source| Error::HubFetch {
                model: model_id.to_string(),
                file,
                source,
            })
        };

        let tok_path = fetch("tokenizer.json")?;
        // tokenizer_config.json — chat_template, bos_token, eos_token
        let cfg = read_config(model_id, &fetch("tokenizer_config.json")?)?;
        let standalone = read_standalone(fetch("chat_template.jinja").ok())?;
        let tool_use = match standalone {
            None => extract_named_chat_template(&cfg, "tool_use"),
            Some(_) => None,
        };
        let chat_template_src = chat_template_source(&cfg, standalone).unwrap_or_default();
        Self::from_files(model_id, tok_path, &cfg, chat_template_src, tool_use)
    }

    /// Construct from a checkpoint's `tokenizer.json` at `tok_path`, its parsed
    /// `tokenizer_config.json`, and its chat templates.
    fn from_files(
        model_id: &str,
        tok_path: PathBuf,
        cfg: &JsonValue,
        chat_template_src: String,
        tool_use: Option<String>,
    ) -> Result<Self, Error> {
        let mut tokenizer =
            Tokenizer::from_file(&tok_path).map_err(|source| Error::LoadTokenizer {
                model: model_id.to_string(),
                source,
            })?;

        // The shipped tokenizer.json is used verbatim: it already matches HF
        // AutoTokenizer (and therefore MAX/vLLM) for every fast-tokenizer model
        // we serve, verified by the live differential harness. Reproducing
        // transformers' per-class pre-tokenizer construction here was tried and
        // *diverged* from AutoTokenizer for GPT-2-class repos (OLMo 2,
        // StableLM 2), so we trust the shipped pre-tokenizer — except for the
        // enumerated classes below, where the shipped file and AutoTokenizer
        // provably disagree.
        apply_class_pre_tokenizer(model_id, &mut tokenizer, cfg)?;

        let mut sources = Vec::new();
        if !chat_template_src.is_empty() {
            sources.push((CHAT_TEMPLATE, chat_template_src.as_str()));
            if let Some(tool_use) = &tool_use {
                sources.push((CHAT_TEMPLATE_TOOL_USE, tool_use.as_str()));
            }
        }
        let control_tokens = ControlTokens::new(&tokenizer, cfg, &sources).map_err(|source| {
            Error::LoadTokenizer {
                model: model_id.to_string(),
                source,
            }
        })?;

        // A chat template is optional: base models (gpt2, opt, ...) ship none.
        // Text encode + decode work without it; only chat encode needs one, and
        // fails (unregistered template) when called on a template-less model.
        let has_chat_template = !chat_template_src.is_empty();

        let bos_token = extract_special_token(cfg, "bos_token");
        let eos_token = extract_special_token(cfg, "eos_token");

        let mut env = universal_environment();

        // Register the chat template(s) only when the model ships one. The
        // `tool_use` variant (array-form chat_template) is selected at render
        // time when the request carries tools; the default variant otherwise.
        let mut has_tool_use_template = false;
        let mut ordered_templates = Vec::new();
        if has_chat_template {
            add_chat_template(
                &mut env,
                &mut ordered_templates,
                CHAT_TEMPLATE,
                chat_template_src,
            )
            .map_err(|source| Error::Render {
                model: model_id.to_string(),
                source,
            })?;
            if let Some(tool_use_src) = tool_use {
                add_chat_template(
                    &mut env,
                    &mut ordered_templates,
                    CHAT_TEMPLATE_TOOL_USE,
                    tool_use_src,
                )
                .map_err(|source| Error::Render {
                    model: model_id.to_string(),
                    source,
                })?;
                has_tool_use_template = true;
            }
        }

        let mut framing = Self {
            model_id: model_id.to_string(),
            tokenizer,
            env,
            bos_value: MJValue::from(bos_token),
            eos_value: MJValue::from(eos_token),
            has_tool_use_template,
            content_part_separator: class_content_part_separator(cfg),
            ordered_templates,
            render_buf: crate::whole_prompt::RenderBuf::new(),
            tokenizer_json_path: tok_path,
            vocab: OnceLock::new(),
            contract: None,
            control_tokens,
        };
        framing.contract = framing.verified_contract();
        Ok(framing)
    }

    /// The contract, declared or detected, that every template a request can
    /// render through implements, so a tool request is never translated for by
    /// a contract verified only against the template without tools.
    ///
    /// Its kwarg defaults are kept only if every one does what it declares on
    /// every such template; otherwise the contract applies without them.
    fn verified_contract(&self) -> Option<Candidate> {
        let shapes = request_shapes(self.has_tool_use_template);
        let probes = shapes.map(|(template, tools)| {
            move |kwargs: &JsonMap<String, JsonValue>| self.probe(template, tools, kwargs)
        });
        let probes: Vec<&Emit<'_>> = probes.iter().map(|probe| probe as &Emit<'_>).collect();
        let contract = contract_for(&self.model_id, &probes)?;
        let honored = contract.defaults.iter().all(|default| {
            shapes
                .iter()
                .all(|&(template, tools)| self.honors(default, template, tools))
        });
        Some(if honored {
            contract
        } else {
            Candidate {
                defaults: &[],
                ..contract
            }
        })
    }

    /// Whether setting `default` does to `template` what it declares.
    fn honors(&self, default: &KwargDefault, template: &str, tools: Option<&[JsonValue]>) -> bool {
        let kwargs = reasoning_check::one(default.key, JsonValue::Bool(default.value));
        match default.effect {
            DefaultEffect::KeepsEarlierReasoning => {
                let mut answer = Message::new("assistant", "Hello");
                answer.reasoning_content = Some(PROBE_REASONING.to_owned());
                let messages = [
                    Message::new("user", "hi"),
                    answer,
                    Message::new("user", "again"),
                ];
                self.render(template, tools, &messages, &kwargs)
                    .is_ok_and(|prompt| prompt.contains(PROBE_REASONING))
            }
        }
    }

    /// A framing over `chat` and an optional `tool_use` variant, selecting its
    /// contract as a load from the Hub would. It encodes byte by byte (see
    /// [`byte_level_tokenizer`]), so a test can read its prompts back.
    pub(crate) fn from_templates(model_id: &str, chat: &str, tool_use: Option<&str>) -> Self {
        let mut env = universal_environment();
        let mut ordered_templates = Vec::new();
        add_chat_template(
            &mut env,
            &mut ordered_templates,
            CHAT_TEMPLATE,
            chat.to_string(),
        )
        .expect("chat template parses");
        if let Some(tool_use) = tool_use {
            add_chat_template(
                &mut env,
                &mut ordered_templates,
                CHAT_TEMPLATE_TOOL_USE,
                tool_use.to_string(),
            )
            .expect("tool_use template parses");
        }
        let mut framing = Self {
            model_id: model_id.to_string(),
            tokenizer: byte_level_tokenizer(),
            env,
            bos_value: MJValue::from(""),
            eos_value: MJValue::from(""),
            has_tool_use_template: tool_use.is_some(),
            content_part_separator: "\n",
            ordered_templates,
            render_buf: crate::whole_prompt::RenderBuf::new(),
            tokenizer_json_path: PathBuf::new(),
            vocab: OnceLock::new(),
            contract: None,
            control_tokens: None,
        };
        framing.contract = framing.verified_contract();
        framing
    }

    /// Renders `template` around one user turn, which is all the contract
    /// checks need to tell one setting from another.
    fn probe(
        &self,
        template: &str,
        tools: Option<&[JsonValue]>,
        kwargs: &JsonMap<String, JsonValue>,
    ) -> Emitted {
        self.render(template, tools, &[Message::new("user", "hi")], kwargs)
    }

    /// Renders a request through the template named `name` into `render_buf`.
    /// Generic so ordered `&Message` slices render without cloning.
    fn render_chat<M: Serialize>(
        &mut self,
        name: &str,
        messages: &[M],
        tools: Option<&[JsonValue]>,
        add_generation_prompt: bool,
        kwargs: Option<&JsonMap<String, JsonValue>>,
    ) -> Result<(), i32> {
        // kwargs first so explicit fields override on hostile/buggy callers
        // (minijinja's SerializeMap is last-write-wins for duplicate keys).
        let ctx = RenderCtx {
            kwargs: kwargs.unwrap_or(&EMPTY_KWARGS),
            messages,
            // Absent OR empty → None (null) to match transformers' tools=None.
            tools: tools.filter(|t| !t.is_empty()),
            add_generation_prompt,
            bos_token: &self.bos_value,
            eos_token: &self.eos_value,
        };
        let tmpl = self
            .env
            .get_template(name)
            .map_err(|_| EncoderError::EncodeFailed.to_code())?;
        self.render_buf
            .render(|buf| tmpl.render_captured_to(ctx, buf))
            .map_err(|e| EncoderError::from_render(&e).to_code())
    }

    /// Renders `template` around `messages` with a generation prompt.
    fn render(
        &self,
        template: &str,
        tools: Option<&[JsonValue]>,
        messages: &[Message],
        kwargs: &JsonMap<String, JsonValue>,
    ) -> Emitted {
        let template = self
            .env
            .get_template(template)
            .map_err(|err| err.to_string())?;
        template
            .render(RenderCtx {
                kwargs,
                messages,
                tools,
                add_generation_prompt: true,
                bos_token: &self.bos_value,
                eos_token: &self.eos_value,
            })
            .map_err(|err| err.to_string())
    }

    /// How a wire request's adjacent text parts join when the caller flattens
    /// multi-part content.
    #[must_use]
    pub fn content_part_separator(&self) -> &'static str {
        self.content_part_separator
    }

    /// This checkpoint's vocabulary as a flat byte table, or `None` when its
    /// `tokenizer.json` is neither a byte-level nor a byte-fallback BPE file of
    /// the shape [`tokenizer_core::byte_level`] reads (the reader refuses rather
    /// than guess a token's bytes).
    ///
    /// The reader is the one an engine points at the weights directory
    /// (`max/mach/crates/engine-sched/src/formatspec_vocab.rs`), and the file is the
    /// same file, so an orchestrator and an engine agree on the bytes a grammar
    /// masks over.
    pub fn vocabulary(&self) -> Option<&Vocabulary> {
        self.vocab
            .get_or_init(|| {
                let json = std::fs::read_to_string(&self.tokenizer_json_path).ok()?;
                vocabulary_from_tokenizer_json(&json).ok()
            })
            .as_ref()
    }

    /// Encode raw text to token ids — content BPE only, no chat framing and no
    /// BOS/EOS — matching transformers `tok.encode(text, add_special_tokens=False)`.
    /// The complement of the chat encode path for the legacy completions path
    /// and prompt-prefix routing. `&self` (no cache/render-buffer mutation),
    /// unlike chat encode.
    pub fn encode_text(&self, text: &str) -> Result<Vec<u32>, Error> {
        // `encode_fast` uses OffsetType::None: it produces the same token ids as
        // `encode` but skips building the per-token `String` table + char/byte
        // offsets we never read (we only take `get_ids()`).
        let enc = self
            .tokenizer
            .encode_fast(text, false)
            .map_err(|source| Error::Encode {
                model: self.model_id.clone(),
                source,
            })?;
        Ok(enc.get_ids().to_vec())
    }

    /// [`Self::encode_text`] within the special tokens the checkpoint's
    /// post-processor adds, matching transformers `tok.encode(text)`.
    /// Transformers drops `tokenizer_config.json`'s `add_bos_token` and
    /// `add_eos_token` once a `tokenizer.json` exists, which Universal always
    /// loads, so the shipped post-processor alone decides.
    pub fn encode_prompt(&self, text: &str) -> Result<Vec<u32>, Error> {
        let enc = self
            .tokenizer
            .encode_fast(text, true)
            .map_err(|source| Error::Encode {
                model: self.model_id.clone(),
                source,
            })?;
        Ok(enc.get_ids().to_vec())
    }
}

/// A byte-level BPE over the 256-byte alphabet with no merges: every string
/// encodes to one id per byte and decodes back to itself.
fn byte_level_tokenizer() -> Tokenizer {
    use tokenizers::{
        models::bpe::{BPE, Vocab},
        pre_tokenizers::byte_level::ByteLevel,
    };
    let vocab: Vocab = ByteLevel::alphabet()
        .into_iter()
        .enumerate()
        .map(|(id, c)| (c.to_string(), u32::try_from(id).expect("256 ids")))
        .collect();
    let bpe = BPE::builder()
        .vocab_and_merges(vocab, Vec::new())
        .build()
        .expect("a byte vocabulary builds");
    let mut tokenizer = Tokenizer::new(bpe);
    tokenizer.with_pre_tokenizer(Some(ByteLevel::default().add_prefix_space(false)));
    tokenizer.with_decoder(Some(ByteLevel::default()));
    tokenizer
}

impl WholePromptFraming for UniversalFraming {
    /// The template comes from the checkpoint rather than a family spec, so a
    /// contract is used only once that template has verified against it.
    fn reasoning(&self) -> Option<ReasoningSpec> {
        self.contract.map(|contract| contract.reasoning)
    }

    fn kwarg_defaults(&self) -> &'static [KwargDefault] {
        self.contract.map_or(&[], |contract| contract.defaults)
    }

    const FAMILY: &'static str = "universal";
    type Msg = Message;

    fn renders_parts(&self) -> bool {
        true
    }

    fn build_messages(&self, raw: &[RawMessage<'_>]) -> Vec<Message> {
        crate::raw::to_universal(raw)
    }

    fn render_and_encode(
        &mut self,
        messages: &[Message],
        tools: Option<&[JsonValue]>,
        add_generation_prompt: bool,
        kwargs: Option<&JsonMap<String, JsonValue>>,
        out: &mut Vec<u32>,
    ) -> Result<(), i32> {
        // Select the tool_use variant when the request carries tools and the
        // repo shipped one, matching HF's apply_chat_template variant choice.
        let has_tools = tools.is_some_and(|t| !t.is_empty());
        let tmpl_name = select_template_name(has_tools, self.has_tool_use_template);
        let ordered = if self.ordered_templates.contains(&tmpl_name) {
            order_tool_results(messages)
        } else {
            None
        };
        if let Some(control_tokens) = &self.control_tokens {
            let marker = control_tokens.marker(tmpl_name);
            let marked: Vec<Message> = match &ordered {
                Some(ordered) => ordered.iter().map(|m| m.marked(marker)).collect(),
                None => messages.iter().map(|m| m.marked(marker)).collect(),
            };
            let tools: Option<Vec<JsonValue>> =
                tools.map(|tools| tools.iter().map(|tool| marker.json(tool)).collect());
            let kwargs = kwargs.map(|kwargs| marker.map(kwargs));
            self.render_chat(
                tmpl_name,
                &marked,
                tools.as_deref(),
                add_generation_prompt,
                kwargs.as_ref(),
            )?;
        } else {
            match ordered {
                Some(ordered) => {
                    self.render_chat(tmpl_name, &ordered, tools, add_generation_prompt, kwargs)?;
                }
                None => {
                    self.render_chat(tmpl_name, messages, tools, add_generation_prompt, kwargs)?;
                }
            }
        }
        let rendered = self
            .render_buf
            .as_str()
            .map_err(|_| EncoderError::EncodeFailed.to_code())?;
        match &self.control_tokens {
            Some(control_tokens) => control_tokens
                .encode(&self.tokenizer, rendered, out)
                .map_err(|_| EncoderError::EncodeFailed.to_code())?,
            None => {
                // `encode_fast` (OffsetType::None): same ids as `encode`, without
                // the per-token `String` table + offsets we discard.
                let enc = self
                    .tokenizer
                    .encode_fast(rendered, false)
                    .map_err(|_| EncoderError::EncodeFailed.to_code())?;
                out.extend_from_slice(enc.get_ids());
            }
        }
        // A checkpoint whose template has no thinking switch gets its mode
        // delimiter appended by the renderer instead.
        if add_generation_prompt
            && let Some(suffix) =
                tokenizer_core::reasoning::resolved_suffix(self.reasoning(), kwargs)
        {
            let ids = self
                .tokenizer
                .encode_fast(suffix, false)
                .map_err(|_| EncoderError::EncodeFailed.to_code())?;
            out.extend_from_slice(ids.get_ids());
        }
        Ok(())
    }

    fn decode_raw(&self, tokens: &[u32], skip_special_tokens: bool) -> Option<Vec<u8>> {
        HfEngine(&self.tokenizer).decode_raw(tokens, skip_special_tokens)
    }

    fn decode_result(&self, tokens: &[u32], skip_special_tokens: bool) -> DecodeResult {
        HfEngine(&self.tokenizer).decode_result(tokens, skip_special_tokens)
    }
}

/// The first of `model`'s declared candidate contracts that every one of
/// `probes` verifies against.
///
/// A template that drifted from every declaration keeps passing reasoning
/// kwargs through, as an undeclared one does, rather than being translated for
/// by a contract it no longer implements.
///
/// The checks compare separate renders, so the clock is pinned for all of them:
/// a template that prints today's date (gpt-oss does) would otherwise fail
/// selection whenever a load straddled midnight UTC.
pub(crate) fn select_contract(model: &str, probes: &[&Emit<'_>]) -> Option<Candidate> {
    let candidates = checkpoints::candidates_for(model);
    if candidates.is_empty() {
        return None;
    }
    crate::strftime::with_clock_pinned(|| {
        candidates
            .iter()
            .find(|candidate| {
                probes
                    .iter()
                    .all(|probe| reasoning_check::check(&candidate.reasoning, *probe).is_ok())
            })
            .copied()
    })
}

/// Reasoning no template can plausibly contain, for telling whether an earlier
/// turn's reasoning reached the prompt.
const PROBE_REASONING: &str = "__tokenizer_probe_reasoning__";

/// A tool definition shaped like an OpenAI request's, for probing the render a
/// tool request takes.
static PROBE_TOOLS: LazyLock<[JsonValue; 1]> = LazyLock::new(|| {
    [serde_json::json!({
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the current weather for a city.",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        },
    })]
});

/// Every template and tool list a request can render through: the default
/// template without tools, and whichever template [`select_template_name`]
/// picks once tools are present.
fn request_shapes(
    has_tool_use_template: bool,
) -> [(&'static str, Option<&'static [JsonValue]>); 2] {
    [
        (CHAT_TEMPLATE, None),
        (
            select_template_name(true, has_tool_use_template),
            Some(PROBE_TOOLS.as_slice()),
        ),
    ]
}

/// The contract Universal uses for `model`: a declared candidate its template
/// verifies against, else a thinking switch found by rendering it, else none.
/// A detected switch comes with no kwarg defaults, since nothing declared the
/// template it was found in.
pub(crate) fn contract_for(model: &str, probes: &[&Emit<'_>]) -> Option<Candidate> {
    select_contract(model, probes).or_else(|| {
        detect_switch(probes).map(|reasoning| Candidate {
            label: "detected",
            reasoning,
            defaults: &[],
        })
    })
}

/// A boolean thinking switch found by rendering, for a template no contract is
/// declared for.
///
/// Only a switch. Rendering shows which of on and off silence means, but not
/// which words an effort ladder takes, so a template that reads
/// `reasoning_effort` fails the unscaled check here and keeps its kwargs
/// passing through. A silence that matches neither side, like K3's explicit
/// null, is not a plain switch either. The client's own value is read as a
/// strict bool, so anything else still reaches the template untouched.
///
/// The switch is read off the first of `probes` and kept only when every one
/// verifies it, with the clock pinned as [`select_contract`] pins it.
pub(crate) fn detect_switch(probes: &[&Emit<'_>]) -> Option<ReasoningSpec> {
    let probe = *probes.first()?;
    crate::strftime::with_clock_pinned(|| {
        [keys::ENABLE_THINKING, keys::THINKING]
            .into_iter()
            .find_map(|key| {
                let on = probe(&reasoning_check::one(key, JsonValue::Bool(true))).ok()?;
                let off = probe(&reasoning_check::one(key, JsonValue::Bool(false))).ok()?;
                if on == off {
                    return None;
                }
                let bare = probe(&JsonMap::new()).ok()?;
                let default = match (bare == on, bare == off) {
                    (true, false) => true,
                    (false, true) => false,
                    _ => return None,
                };
                let spec = ReasoningSpec::flag(key, default);
                probes
                    .iter()
                    .all(|probe| reasoning_check::check(&spec, *probe).is_ok())
                    .then_some(spec)
            })
    })
}

/// The first probe request `checkpoint` renders differently from `vendored`,
/// described for a log, or `None` when the two render every probe alike.
///
/// Comparing renders rather than source lets through edits that change no
/// prompt: whitespace, comments, or content-part branches, which no typed
/// request reaches. Both sides of `reasoning`'s switch are rendered, since
/// templates branch on it.
pub(crate) fn template_divergence(
    checkpoint: &str,
    vendored: &str,
    reasoning: &ReasoningSpec,
) -> Option<String> {
    if checkpoint == vendored {
        return None;
    }
    let mut env = universal_environment();
    for (name, source) in [("checkpoint", checkpoint), ("vendored", vendored)] {
        if let Err(err) = env.add_template_owned(name, unwrap_generation_blocks(source)) {
            return Some(format!("the {name} template does not parse: {err}"));
        }
    }
    let mut settings = vec![JsonMap::new()];
    if let Some(toggle) = reasoning.toggle.as_kwarg() {
        for value in [toggle.on, toggle.off, toggle.default] {
            settings.push(reasoning_check::one(toggle.key, value.to_json()));
        }
    }
    let effort = match reasoning.effort {
        EffortContract::None => None,
        EffortContract::Scale(scale) => Some((scale.key, scale.ladder)),
        EffortContract::Words(words) => Some((keys::REASONING_EFFORT, words)),
        EffortContract::Verbatim => Some((
            keys::REASONING_EFFORT,
            ["minimal", "low", "medium", "high", "xhigh", "max"].as_slice(),
        )),
    };
    if let Some((key, values)) = effort {
        for kwargs in settings.clone() {
            for value in values {
                let mut kwargs = kwargs.clone();
                kwargs.insert(key.to_owned(), (*value).into());
                settings.push(kwargs);
            }
        }
    }
    let unset = MJValue::from("");
    let render =
        |name: &str, messages: &[Message], tools, kwargs, add_generation_prompt| -> Emitted {
            let ctx = RenderCtx {
                kwargs,
                messages,
                tools,
                add_generation_prompt,
                bos_token: &unset,
                eos_token: &unset,
            };
            env.get_template(name)
                .and_then(|template| template.render(ctx))
                .map_err(|err| err.to_string())
        };
    crate::strftime::with_clock_pinned(|| {
        for (conversation, messages) in probe_conversations() {
            for tools in [None, Some(PROBE_TOOLS.as_slice())] {
                for kwargs in &settings {
                    for add_generation_prompt in [true, false] {
                        let theirs = render(
                            "checkpoint",
                            &messages,
                            tools,
                            kwargs,
                            add_generation_prompt,
                        );
                        let ours =
                            render("vendored", &messages, tools, kwargs, add_generation_prompt);
                        if theirs != ours {
                            let (theirs, ours) = first_difference(&theirs, &ours);
                            return Some(format!(
                                "{conversation} (tools: {}, kwargs: {}, add_generation_prompt: {add_generation_prompt}) renders {theirs:?} \
                             where the vendored template renders {ours:?}",
                                tools.is_some(),
                                JsonValue::Object(kwargs.clone()),
                            ));
                        }
                    }
                }
            }
        }
        None
    })
}

/// The text-only conversations [`template_divergence`] renders: the turns and
/// fields a chat template branches on.
fn probe_conversations() -> [(&'static str, Vec<Message>); 4] {
    let mut reasoned = Message::new("assistant", "Hello");
    reasoned.reasoning_content = Some(PROBE_REASONING.to_owned());
    let calling = Message {
        tool_calls: Some(vec![ToolCallInput {
            id: Some("call_0".to_owned()),
            kind: "function".to_owned(),
            function: FunctionCallInput {
                name: Some("get_weather".to_owned()),
                arguments: serde_json::json!({"city": "Paris"}),
            },
        }]),
        ..Message::new("assistant", "")
    };
    let mut result = Message::new("tool", "sunny");
    result.tool_call_id = Some("call_0".to_owned());
    [
        ("a user turn", vec![Message::new("user", "hi")]),
        (
            "a system prompt",
            vec![
                Message::new("system", "Answer briefly."),
                Message::new("user", "hi"),
            ],
        ),
        (
            "a second turn after reasoning",
            vec![
                Message::new("user", "hi"),
                reasoned,
                Message::new("user", "again"),
            ],
        ),
        (
            "a tool call and its result",
            vec![Message::new("user", "Weather in Paris?"), calling, result],
        ),
    ]
}

/// Each render around where the two first differ, from the start of that line
/// or a few characters before, cut short for a log line.
fn first_difference(theirs: &Emitted, ours: &Emitted) -> (String, String) {
    let text = |emitted: &Emitted| match emitted {
        Ok(prompt) => prompt.clone(),
        Err(err) => format!("an error: {err}"),
    };
    let (theirs, ours) = (text(theirs), text(ours));
    let at = theirs
        .char_indices()
        .zip(ours.chars())
        .find(|((_, a), b)| a != b)
        .map_or(theirs.len().min(ours.len()), |((at, _), _)| at);
    let start = theirs[..at]
        .char_indices()
        .rev()
        .take(20)
        .take_while(|&(_, c)| c != '\n')
        .last()
        .map_or(at, |(start, _)| start);
    let excerpt = |text: &str| text[start..].chars().take(80).collect();
    (excerpt(&theirs), excerpt(&ours))
}

/// Universal for any HF-style model.
///
/// Per-call cost is one minijinja render + one BPE encode (skipped on
/// whole-prompt cache hit). Not thread-safe per instance — callers pool
/// instances and round-robin.
pub type Universal = WholePromptEncoder<UniversalFraming>;

impl WholePromptEncoder<UniversalFraming> {
    /// Construct from a HuggingFace model ID (e.g. `"google/gemma-2-2b-it"`).
    ///
    /// `config` controls the whole-prompt token cache. `cache_memory_limit` is
    /// clamped to `UNIVERSAL_CACHE_BUDGET_CEILING` regardless of caller value.
    pub fn new(model_id: &str, config: Config) -> Result<Self, Error> {
        let framing = UniversalFraming::new(model_id)?;
        Ok(Self::within_budget(framing, config))
    }

    /// Construct from a checkpoint's own files and chat templates rather than the
    /// Hub, `tokenizer_config.json` being optional; `config` is clamped as in [`Self::new`].
    pub(crate) fn from_files(
        model_id: &str,
        tokenizer_json: &Path,
        tokenizer_config: Option<&Path>,
        chat_template: &str,
        tool_use: Option<&str>,
        config: Config,
    ) -> Result<Self, Error> {
        let cfg = tokenizer_config
            .map(|path| read_config(model_id, path))
            .transpose()?
            .unwrap_or_default();
        let framing = UniversalFraming::from_files(
            model_id,
            tokenizer_json.to_path_buf(),
            &cfg,
            chat_template.to_owned(),
            tool_use.map(str::to_owned),
        )?;
        Ok(Self::within_budget(framing, config))
    }

    fn within_budget(framing: UniversalFraming, mut config: Config) -> Self {
        config.cache_memory_limit = match config.cache_memory_limit {
            0 => UNIVERSAL_CACHE_BUDGET_CEILING,
            n => n.min(UNIVERSAL_CACHE_BUDGET_CEILING),
        };
        WholePromptEncoder::from_framing(framing, config)
    }

    /// Encode raw text to token ids — content BPE only, no chat framing and no
    /// BOS/EOS — matching transformers `tok.encode(text, add_special_tokens=False)`.
    pub fn encode_text(&self, text: &str) -> Result<Vec<u32>, Error> {
        self.framing.encode_text(text)
    }

    /// See [`UniversalFraming::encode_prompt`].
    pub fn encode_prompt(&self, text: &str) -> Result<Vec<u32>, Error> {
        self.framing.encode_prompt(text)
    }
}

/// A checkpoint's default chat template: standalone `chat_template.jinja`
/// takes precedence over `tokenizer_config.json`, including an empty file.
/// `None` means no template; an empty standalone remains `Some("")`.
fn chat_template_source(cfg: &JsonValue, standalone: Option<String>) -> Option<String> {
    standalone.or_else(|| {
        let inline = extract_chat_template(cfg);
        (!inline.is_empty()).then_some(inline)
    })
}

/// Extract chat_template from a parsed tokenizer_config.json. HF stores it
/// either as a plain string or as an array of `{name, template}` objects
/// (for models with multiple template variants). Returns empty string when
/// neither shape matches.
fn extract_chat_template(cfg: &JsonValue) -> String {
    let Some(raw) = cfg.get("chat_template") else {
        return String::new();
    };
    if let Some(s) = raw.as_str() {
        return s.to_string();
    }
    if let Some(arr) = raw.as_array() {
        // Prefer the "default" entry; fall back to the first.
        if let Some(t) = extract_named_chat_template(cfg, "default") {
            return t;
        }
        if let Some(t) = arr
            .first()
            .and_then(|e| e.get("template"))
            .and_then(|t| t.as_str())
        {
            return t.to_string();
        }
    }
    String::new()
}

/// Find a named chat-template variant in tokenizer_config.json's array form
/// (e.g. `"tool_use"`). Returns `None` for the plain-string form or when the
/// named variant is absent.
fn extract_named_chat_template(cfg: &JsonValue, name: &str) -> Option<String> {
    let arr = cfg.get("chat_template")?.as_array()?;
    arr.iter()
        .find(|e| e.get("name").and_then(|n| n.as_str()) == Some(name))
        .and_then(|e| e.get("template").and_then(|t| t.as_str()))
        .map(str::to_string)
}

/// Pick the registered template name for a request: the `tool_use` variant
/// when the request carries tools and one was registered, else the default.
/// A quadratic tool-result ordering is swapped for a linear one, or a
/// template already linearized is accepted, and `name` is recorded in
/// `ordered` when it did. Every family's guarded insertion patch applies
/// first (see [`crate::template::universal_patches`]), and transformers'
/// `generation` blocks are unwrapped (see [`unwrap_generation_blocks`]).
/// Any other template is registered as is.
fn add_chat_template(
    env: &mut Environment<'static>,
    ordered: &mut Vec<&'static str>,
    name: &'static str,
    source: String,
) -> Result<(), minijinja::Error> {
    let source = crate::template::universal_patches(source)?;
    let source = unwrap_generation_blocks(&source);
    let source = match linearize_tool_results(&source) {
        Some(linear) => {
            ordered.push(name);
            linear
        }
        None => source,
    };
    env.add_template_owned(name.to_string(), source)
}

/// transformers renders chat templates with its `AssistantTracker` extension,
/// whose `{% generation %}…{% endgeneration %}` block only marks the assistant
/// tokens for `return_assistant_tokens_mask` and renders its body unchanged.
/// minijinja has no such statement and refuses the template (Muse Spark's
/// wraps every assistant turn in one), so each tag becomes the `with` /
/// `endwith` pair that renders the same text, whitespace control kept, and
/// scopes a `set` to the block as transformers' `CallBlock` body does.
/// Unlike the families' template patches, which each edit one fixed passage, this
/// scans tags across every template. It reads `{% … %}` pairs only, not
/// comments or `raw` blocks: a template that puts a generation tag in one
/// needs a lexer here.
///
/// Every site that compiles a chat template string runs it first:
/// [`add_chat_template`], [`template_divergence`], and the families that render
/// a checkpoint's template directly ([`crate::qwen35`], whose upstream templates
/// wrap their turns in these blocks too).
pub(crate) fn unwrap_generation_blocks(source: &str) -> String {
    let mut out = String::with_capacity(source.len());
    let mut rest = source;
    while let Some(at) = rest.find("{%") {
        // The close is searched past the opener, so `{%}` is no tag.
        let Some(len) = rest[at + 2..].find("%}") else {
            break;
        };
        out.push_str(&rest[..at]);
        let tag = &rest[at..at + 2 + len + 2];
        let inner = &tag[2..2 + len];
        let open = if inner.starts_with(['-', '+']) {
            &inner[..1]
        } else {
            ""
        };
        let close = if inner[open.len()..].ends_with(['-', '+']) {
            &inner[inner.len() - 1..]
        } else {
            ""
        };
        match inner[open.len()..inner.len() - close.len()].trim() {
            "generation" => out.push_str(&format!("{{%{open} with {close}%}}")),
            "endgeneration" => out.push_str(&format!("{{%{open} endwith {close}%}}")),
            _ => out.push_str(tag),
        }
        rest = &rest[at + 2 + len + 2..];
    }
    out.push_str(rest);
    out
}

fn select_template_name(has_tools: bool, has_tool_use_template: bool) -> &'static str {
    if has_tools && has_tool_use_template {
        CHAT_TEMPLATE_TOOL_USE
    } else {
        CHAT_TEMPLATE
    }
}

/// `Qwen2Tokenizer.PRETOKENIZE_REGEX`, verbatim from transformers
/// `models/qwen2/tokenization_qwen2.py`. Letters are `\p{L}+`, so a combining mark
/// starts a new pre-token. Not installed by [`class_split_regex`] — kept only so the
/// offline reference tests can pin it and catch it drifting from what a genuine (no
/// model-type mismatch) `Qwen2Tokenizer` checkpoint's own tokenizer.json already ships.
#[cfg(test)]
const QWEN2_PRETOKENIZE_REGEX: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// `Qwen3_5Tokenizer.PRETOKENIZE_REGEX`, verbatim from transformers
/// `models/qwen3_5/tokenization_qwen3_5.py`. Letters are `[\p{L}\p{M}]+`, so a mark
/// stays attached to the letter it modifies.
const QWEN3_5_PRETOKENIZE_REGEX: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// The separator for a wire request's adjacent text parts: `""` for a
/// tokenizer class whose chat template writes a message's text parts with
/// nothing between them, as transformers renders the list and as the class's
/// own vLLM renderer joins it; `"\n"`, the shared default, for any other.
fn class_content_part_separator(cfg: &JsonValue) -> &'static str {
    match cfg.get("tokenizer_class").and_then(JsonValue::as_str) {
        Some("ErgoTokenizer") => "",
        _ => "\n",
    }
}

/// The split regex transformers rebuilds the pre-tokenizer with for `class`, or `None`
/// to keep whatever tokenizer.json shipped.
///
/// `AutoTokenizer` only instantiates the class named by a repo's `tokenizer_class` when
/// that name agrees with the class the checkpoint's `model_type` registers; on a
/// mismatch it falls back to `TokenizersBackend`, which loads tokenizer.json verbatim
/// (`tokenization_auto.py`'s hub-class-vs-model-type check). Qwen 3.5 and later ship a
/// tokenizer.json carrying [`QWEN3_5_PRETOKENIZE_REGEX`] while still declaring
/// `Qwen2Tokenizer` — a `model_type` of `qwen3_5` registers `Qwen3_5Tokenizer`, so this
/// is exactly the mismatch case, and `AutoTokenizer` never runs `Qwen2Tokenizer.__init__`
/// (which would otherwise install its own regex and split every combining mark).
/// Rebuilding from a bare `Qwen2Tokenizer` declaration therefore diverges from
/// `AutoTokenizer` rather than matching it; the fix is to leave the shipped file alone.
/// `Qwen3_5Tokenizer` stays in the allow-list as a no-op safety net for a checkpoint that
/// declares it correctly (no mismatch, class and file already agree).
///
/// Deliberately a short allow-list rather than a general per-class rebuild: the general
/// version was tried and diverged from AutoTokenizer for GPT-2-class repos. Only classes
/// measured against the reference belong here.
fn class_split_regex(class: &str) -> Option<(&'static str, &'static str)> {
    match class.strip_suffix("Fast").unwrap_or(class) {
        "Qwen3_5Tokenizer" => Some(("Qwen3_5Tokenizer", QWEN3_5_PRETOKENIZE_REGEX)),
        _ => None,
    }
}

/// Install the pre-tokenizer transformers would rebuild for this repo's declared
/// `tokenizer_class`; a no-op for every class not in [`class_split_regex`].
fn apply_class_pre_tokenizer(
    model_id: &str,
    tokenizer: &mut Tokenizer,
    cfg: &JsonValue,
) -> Result<(), Error> {
    let Some(class) = cfg.get("tokenizer_class").and_then(|v| v.as_str()) else {
        return Ok(());
    };
    let Some((class, regex)) = class_split_regex(class) else {
        return Ok(());
    };
    // Both Qwen classes read `add_prefix_space` from the config and default it to false.
    let add_prefix_space = cfg
        .get("add_prefix_space")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let split = Split::new(
        SplitPattern::Regex(regex.to_string()),
        SplitDelimiterBehavior::Isolated,
        false,
    )
    .map_err(|source| Error::BuildPreTokenizer {
        model: model_id.to_string(),
        class,
        source,
    })?;
    // `use_regex: false` because the Split above already did the splitting; trim_offsets
    // only moves offsets, which we never read.
    let byte_level = PreByteLevel::new(add_prefix_space, true, false);
    tokenizer.with_pre_tokenizer(Some(PreTokenizerSequence::new(vec![
        split.into(),
        byte_level.into(),
    ])));
    Ok(())
}

/// Extract bos_token/eos_token from a parsed tokenizer_config.json. HF stores
/// these as either a plain string or an AddedToken object
/// (`{"content": "...", "__type": "AddedToken", ...}`). Returns empty when
/// the key is absent.
fn extract_special_token(cfg: &JsonValue, key: &str) -> String {
    let Some(raw) = cfg.get(key) else {
        return String::new();
    };
    if let Some(s) = raw.as_str() {
        return s.to_string();
    }
    if let Some(c) = raw.get("content").and_then(|c| c.as_str()) {
        return c.to_string();
    }
    String::new()
}

#[cfg(test)]
mod tests {
    use serde_json::json;
    use tokenizers::models::bpe::BPE;

    use super::*;
    use crate::{
        ChatTokenizer as _,
        dispatch::{ArtifactTokenizer, FamilyTokenizer},
        whole_prompt::{KEY_SALT, VERIFY_SALT, hash_request},
    };

    /// An environment and the hub cache and `HF_HOME` it must resolve to.
    struct HubEnv {
        vars: &'static [(&'static str, &'static str)],
        home: Option<&'static str>,
        cache: Option<&'static str>,
        hf_home: Option<&'static str>,
    }

    /// A table rather than real variables: setting those would race every
    /// other test in this binary that resolves the cache.
    const HUB_ENVS: &[HubEnv] = &[
        HubEnv {
            vars: &[
                ("HF_HUB_CACHE", "/hub-cache"),
                ("HUGGINGFACE_HUB_CACHE", "/legacy"),
                ("HF_HOME", "/hf"),
            ],
            home: Some("/home/me"),
            cache: Some("/hub-cache"),
            hf_home: Some("/hf"),
        },
        HubEnv {
            vars: &[("HUGGINGFACE_HUB_CACHE", "/legacy"), ("HF_HOME", "/hf")],
            home: Some("/home/me"),
            cache: Some("/legacy"),
            hf_home: Some("/hf"),
        },
        HubEnv {
            vars: &[("HF_HOME", "/hf"), ("XDG_CACHE_HOME", "/xdg")],
            home: Some("/home/me"),
            cache: Some("/hf/hub"),
            hf_home: Some("/hf"),
        },
        HubEnv {
            vars: &[("XDG_CACHE_HOME", "/xdg")],
            home: Some("/home/me"),
            cache: Some("/xdg/huggingface/hub"),
            hf_home: Some("/xdg/huggingface"),
        },
        HubEnv {
            vars: &[],
            home: Some("/home/me"),
            cache: Some("/home/me/.cache/huggingface/hub"),
            hf_home: Some("/home/me/.cache/huggingface"),
        },
        // A cache named on its own leaves the login token in `HF_HOME`.
        HubEnv {
            vars: &[("HF_HUB_CACHE", "/hub-cache")],
            home: Some("/home/me"),
            cache: Some("/hub-cache"),
            hf_home: Some("/home/me/.cache/huggingface"),
        },
        HubEnv {
            vars: &[("HF_HUB_CACHE", "/hub-cache")],
            home: None,
            cache: Some("/hub-cache"),
            hf_home: None,
        },
        HubEnv {
            vars: &[],
            home: None,
            cache: None,
            hf_home: None,
        },
    ];

    fn lookup(env: &[(&str, &str)]) -> impl Fn(&str) -> Option<std::ffi::OsString> {
        move |key| env.iter().find(|(k, _)| *k == key).map(|(_, v)| v.into())
    }

    #[test]
    fn hf_hub_offline_reads_huggingface_hubs_true_values() {
        for (value, offline) in [
            ("1", true),
            ("true", true),
            ("On", true),
            ("0", false),
            ("", false),
        ] {
            let vars = [("HF_HUB_OFFLINE", value)];
            assert_eq!(hub_offline(&lookup(&vars)), offline, "{value:?}");
        }
        assert!(!hub_offline(&lookup(&[])));
    }

    #[test]
    fn hf_token_wins_over_the_login_token() {
        let home =
            std::env::temp_dir().join(format!("tokenizer-models-token-{}", std::process::id()));
        let hf_home = home.join(".cache/huggingface");
        std::fs::create_dir_all(&hf_home).unwrap();
        std::fs::write(hf_home.join("token"), "login\n").unwrap();
        let token = |vars: &[(&str, &str)]| hub_token_from(&lookup(vars), Some(&home));
        assert_eq!(token(&[("HF_TOKEN", "env")]).as_deref(), Some("env"));
        assert_eq!(token(&[]).as_deref(), Some("login"));
        for blank in ["", "  "] {
            assert_eq!(token(&[("HF_TOKEN", blank)]).as_deref(), Some("login"));
        }
        std::fs::remove_dir_all(&home).unwrap();
        assert_eq!(token(&[]), None);
    }

    #[test]
    fn the_hub_cache_and_hf_home_follow_huggingface_hubs_precedence() {
        for case in HUB_ENVS {
            let (env, home) = (lookup(case.vars), case.home.map(std::path::Path::new));
            let cache = case.cache.map(PathBuf::from);
            let label = format!("{:?} with home {home:?}", case.vars);
            assert_eq!(hub_cache_dir(&env, home), cache, "{label}");
            assert_eq!(
                hf_home(&env, home),
                case.hf_home.map(PathBuf::from),
                "{label}"
            );
        }
    }

    #[test]
    fn a_standalone_template_overrides_the_config_template() {
        let source = |cfg: JsonValue, standalone: Option<&str>| {
            chat_template_source(&cfg, standalone.map(str::to_owned))
        };
        assert_eq!(
            source(json!({"chat_template": "inline"}), Some("standalone")),
            Some("standalone".into())
        );
        assert_eq!(
            source(json!({}), Some("standalone")),
            Some("standalone".into())
        );
        assert_eq!(source(json!({}), None), None);
        assert_eq!(
            source(json!({"chat_template": "inline"}), None),
            Some("inline".into())
        );
        assert_eq!(
            source(json!({"chat_template": "inline"}), Some("")),
            Some(String::new())
        );
        assert!(matches!(
            read_standalone(Some(std::env::temp_dir())),
            Err(Error::ReadFile { .. })
        ));
    }

    fn vendored_with(edit: impl FnOnce(&str) -> String) -> (String, String) {
        let vendored = "{{- messages[0].content }}{% if enable_thinking %}<think>{% endif %}";
        (vendored.to_owned(), edit(vendored))
    }

    #[test]
    fn a_template_edit_that_changes_no_prompt_does_not_diverge() {
        let reasoning = ReasoningSpec::flag(keys::ENABLE_THINKING, false);
        let edits: [fn(&str) -> String; 2] = [
            |t| format!("{{# a note #}}{t}"),
            |t| format!("{t}{{% if messages[0].content is not string %}}[image]{{% endif %}}"),
        ];
        for edit in edits {
            let (vendored, edited) = vendored_with(edit);
            assert_ne!(vendored, edited);
            assert_eq!(
                template_divergence(&edited, &vendored, &reasoning),
                None,
                "{edited}"
            );
        }
    }

    #[test]
    fn a_template_edit_that_changes_a_prompt_diverges_and_says_where() {
        let reasoning = ReasoningSpec::flag(keys::ENABLE_THINKING, false);
        let (vendored, edited) = vendored_with(|t| t.replace("<think>", "<thinking>"));
        let divergence = template_divergence(&edited, &vendored, &reasoning)
            .expect("the thinking-on render differs");
        assert!(
            divergence.contains("\"enable_thinking\":true"),
            "{divergence}"
        );
        assert!(
            divergence.contains("renders \"hi<thinking>\" where"),
            "{divergence}"
        );
        let broken = template_divergence("{% if %}", &vendored, &reasoning).expect("unparsable");
        assert!(
            broken.starts_with("the checkpoint template does not parse"),
            "{broken}"
        );
    }

    #[test]
    fn template_checks_cover_effort_and_generation_prompt_settings() {
        let reasoning = ReasoningSpec::flag(keys::ENABLE_THINKING, false);
        let (vendored, edited) = vendored_with(|t| {
            format!("{t}{{% if not add_generation_prompt %}}changed{{% endif %}}")
        });
        assert!(template_divergence(&edited, &vendored, &reasoning).is_some());
    }

    #[test]
    fn test_extract_chat_template_string_form() {
        let cfg = json!({"chat_template": "hello {{ name }}"});
        assert_eq!(extract_chat_template(&cfg), "hello {{ name }}");
    }

    #[test]
    fn test_extract_chat_template_array_form_default() {
        let cfg = json!({"chat_template": [
            {"name": "tool_use", "template": "X"},
            {"name": "default",  "template": "Y"},
        ]});
        assert_eq!(extract_chat_template(&cfg), "Y");
    }

    #[test]
    fn test_extract_chat_template_array_form_first_when_no_default() {
        let cfg = json!({"chat_template": [
            {"name": "tool_use", "template": "X"},
        ]});
        assert_eq!(extract_chat_template(&cfg), "X");
    }

    #[test]
    fn test_extract_chat_template_missing() {
        assert_eq!(extract_chat_template(&json!({})), "");
    }

    #[test]
    fn test_extract_special_token_string_form() {
        let cfg = json!({"bos_token": "<bos>"});
        assert_eq!(extract_special_token(&cfg, "bos_token"), "<bos>");
    }

    #[test]
    fn test_extract_special_token_added_token_form() {
        let cfg = json!({"bos_token": {"content": "<bos>", "__type": "AddedToken"}});
        assert_eq!(extract_special_token(&cfg, "bos_token"), "<bos>");
    }

    #[test]
    fn test_extract_special_token_missing() {
        assert_eq!(extract_special_token(&json!({}), "bos_token"), "");
    }

    /// An artifact's Universal tokenizer is its `tokenizer.json`, its config's
    /// specials, and the artifact's templates in place of any the config carries.
    #[test]
    fn an_artifact_builds_universal_from_the_checkpoints_files() {
        let dir = std::env::temp_dir().join(format!(
            "tokenizer-models-universal-artifact-{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let tokenizer_json = dir.join("tokenizer.json");
        byte_level_tokenizer().save(&tokenizer_json, false).unwrap();
        let tokenizer_config = dir.join("tokenizer_config.json");
        std::fs::write(
            &tokenizer_config,
            json!({"bos_token": "<s>", "chat_template": "VENDORED"}).to_string(),
        )
        .unwrap();
        let artifact = ArtifactTokenizer::new(
            Some("universal"),
            None,
            Some("{{ bos_token }}ARTIFACT {{ messages[0]['content'] }}".to_owned()),
            Some("TOOLS {{ messages[0]['content'] }}".to_owned()),
            Some(tokenizer_json),
            Some(tokenizer_config),
        )
        .unwrap();
        let mut universal = artifact.build("any/model", Config::default()).unwrap();
        std::fs::remove_dir_all(&dir).unwrap();

        let user = [RawMessage {
            role: "user",
            content: Some(RawContent::Text("hi")),
            name: None,
            reasoning_content: None,
            tool_call_id: None,
            tool_calls: vec![],
        }];
        let tools = [json!({"type": "function", "function": {"name": "f"}})];
        for (tools, expected) in [(None, "<s>ARTIFACT hi"), (Some(&tools[..]), "TOOLS hi")] {
            let ids = universal
                .encode_chat(&user, tools, true, None)
                .unwrap()
                .to_vec();
            assert_eq!(universal.decode_raw(&ids).unwrap(), expected.as_bytes());
        }
    }

    /// A prompt gets what the shipped post-processor adds, and
    /// `tokenizer_config.json`'s `add_bos_token` changes nothing, as in
    /// transformers.
    #[test]
    fn a_prompt_gets_what_the_post_processor_adds() {
        use tokenizers::{AddedToken, processors::template::TemplateProcessing};

        let dir = std::env::temp_dir().join(format!(
            "tokenizer-models-universal-prompt-{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        // One alphabet for both: `ByteLevel::alphabet` comes in hash order.
        let mut base = byte_level_tokenizer();
        base.add_special_tokens(&[AddedToken::from("<s>", true)]);
        let bos_id = base.token_to_id("<s>").unwrap();
        let prompt = |post_processor: Option<TemplateProcessing>, add_bos: bool| {
            let mut tokenizer = base.clone();
            tokenizer.with_post_processor(post_processor);
            let tokenizer_json = dir.join("tokenizer.json");
            tokenizer.save(&tokenizer_json, false).unwrap();
            let tokenizer_config = dir.join("tokenizer_config.json");
            std::fs::write(
                &tokenizer_config,
                json!({"bos_token": "<s>", "add_bos_token": add_bos}).to_string(),
            )
            .unwrap();
            ArtifactTokenizer::new(
                Some("universal"),
                None,
                None,
                None,
                Some(tokenizer_json),
                Some(tokenizer_config),
            )
            .unwrap()
            .build("any/model", Config::default())
            .unwrap()
            .encode_prompt("hi")
            .unwrap()
        };
        let bos = TemplateProcessing::builder()
            .try_single("<s> $A")
            .unwrap()
            .special_tokens(vec![("<s>", bos_id)])
            .build()
            .unwrap();
        let with_bos = prompt(Some(bos), false);
        let without = prompt(None, true);
        std::fs::remove_dir_all(&dir).unwrap();

        assert_eq!(with_bos.first(), Some(&bos_id));
        assert_eq!(&with_bos[1..], &without[..]);
        assert!(!without.contains(&bos_id));
    }

    /// With `sanitize_control_tokens`, a control token a client writes encodes
    /// as text and the template's own encodes as the token; without the flag,
    /// both encode as the token.
    #[test]
    fn sanitize_control_tokens_encodes_a_clients_control_token_as_text() {
        let dir = std::env::temp_dir().join(format!(
            "tokenizer-models-universal-sanitize-{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let mut tokenizer = byte_level_tokenizer();
        tokenizer.add_special_tokens(&[tokenizers::AddedToken::from("<ctrl3>", true)]);
        let ctrl3 = tokenizer.token_to_id("<ctrl3>").unwrap();
        let tokenizer_json = dir.join("tokenizer.json");
        tokenizer.save(&tokenizer_json, false).unwrap();
        let user = [RawMessage {
            role: "user",
            content: Some(RawContent::Text("a<ctrl3>b")),
            name: None,
            reasoning_content: None,
            tool_call_id: None,
            tool_calls: vec![],
        }];
        // `decode_raw` skips special tokens, so only text survives it.
        for (sanitize, count, text) in [(true, 1, &b"a<ctrl3>b"[..]), (false, 2, b"ab")] {
            let tokenizer_config = dir.join(format!("tokenizer_config_{sanitize}.json"));
            std::fs::write(
                &tokenizer_config,
                json!({"sanitize_control_tokens": sanitize}).to_string(),
            )
            .unwrap();
            let artifact = ArtifactTokenizer::new(
                Some("universal"),
                None,
                Some("<ctrl3>{{ messages[0]['content'] }}".to_owned()),
                None,
                Some(tokenizer_json.clone()),
                Some(tokenizer_config),
            )
            .unwrap();
            let mut universal = artifact.build("any/model", Config::default()).unwrap();
            let ids = universal
                .encode_chat(&user, None, true, None)
                .unwrap()
                .to_vec();
            assert_eq!(
                ids.iter().filter(|&&id| id == ctrl3).count(),
                count,
                "sanitize {sanitize}: {ids:?}"
            );
            assert_eq!(universal.decode_raw(&ids).unwrap(), text);
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// The flag also covers the strings a template prints from the request's
    /// tools and kwargs.
    #[test]
    fn sanitize_control_tokens_covers_tools_and_kwargs() {
        let dir = std::env::temp_dir().join(format!(
            "tokenizer-models-universal-sanitize-tools-{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let mut tokenizer = byte_level_tokenizer();
        tokenizer.add_special_tokens(&[tokenizers::AddedToken::from("<ctrl3>", true)]);
        let ctrl3 = tokenizer.token_to_id("<ctrl3>").unwrap();
        let tokenizer_json = dir.join("tokenizer.json");
        tokenizer.save(&tokenizer_json, false).unwrap();
        let user = [RawMessage {
            role: "user",
            content: Some(RawContent::Text("hi")),
            name: None,
            reasoning_content: None,
            tool_call_id: None,
            tool_calls: vec![],
        }];
        let tools = [json!({"description": "a<ctrl3>b"})];
        let kwargs = json!({"note": "c<ctrl3>d"});
        let kwargs = kwargs.as_object().unwrap();
        for (sanitize, count, text) in
            [(true, 0, &b"a<ctrl3>b|c<ctrl3>d"[..]), (false, 2, b"ab|cd")]
        {
            let tokenizer_config = dir.join(format!("tokenizer_config_{sanitize}.json"));
            std::fs::write(
                &tokenizer_config,
                json!({"sanitize_control_tokens": sanitize}).to_string(),
            )
            .unwrap();
            let artifact = ArtifactTokenizer::new(
                Some("universal"),
                None,
                Some("{{ tools[0]['description'] }}|{{ note }}".to_owned()),
                None,
                Some(tokenizer_json.clone()),
                Some(tokenizer_config),
            )
            .unwrap();
            let mut universal = artifact.build("any/model", Config::default()).unwrap();
            let ids = universal
                .encode_chat(&user, Some(&tools), true, Some(kwargs))
                .unwrap()
                .to_vec();
            assert_eq!(
                ids.iter().filter(|&&id| id == ctrl3).count(),
                count,
                "sanitize {sanitize}: {ids:?}"
            );
            assert_eq!(universal.decode_raw(&ids).unwrap(), text);
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// A checkpoint that ships no chat template, such as a base model, still
    /// builds from an artifact, named universal or by a name no fast path takes.
    #[test]
    fn an_artifact_builds_universal_without_a_chat_template() {
        let dir = std::env::temp_dir().join(format!(
            "tokenizer-models-universal-base-{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let tokenizer_json = dir.join("tokenizer.json");
        byte_level_tokenizer().save(&tokenizer_json, false).unwrap();
        for family in [Some("universal"), None] {
            let artifact = ArtifactTokenizer::new(
                family,
                None,
                None,
                None,
                Some(tokenizer_json.clone()),
                None,
            )
            .expect("a base model needs no template");
            let built = artifact
                .build("openai-community/gpt2", Config::default())
                .unwrap();
            assert_eq!(built.family_name(), "universal", "{family:?}");
            let ids = built.encode_text("hi").unwrap();
            assert_eq!(built.decode_raw(&ids).unwrap(), b"hi", "{family:?}");
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// Ergo's template writes text parts with nothing between them; any other
    /// class keeps the shared `"\n"`.
    #[test]
    fn the_tokenizer_class_chooses_the_content_part_separator() {
        let dir = std::env::temp_dir().join(format!(
            "tokenizer-models-universal-parts-{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let tokenizer_json = dir.join("tokenizer.json");
        byte_level_tokenizer().save(&tokenizer_json, false).unwrap();
        for (config, separator) in [
            (json!({"tokenizer_class": "ErgoTokenizer"}), ""),
            (json!({"tokenizer_class": "GemmaTokenizer"}), "\n"),
            (json!({}), "\n"),
        ] {
            let tokenizer_config = dir.join("tokenizer_config.json");
            std::fs::write(&tokenizer_config, config.to_string()).unwrap();
            let artifact = ArtifactTokenizer::new(
                Some("universal"),
                None,
                Some("{{ messages[0]['content'] }}".to_owned()),
                None,
                Some(tokenizer_json.clone()),
                Some(tokenizer_config),
            )
            .unwrap();
            let built = artifact.build("any/model", Config::default()).unwrap();
            assert_eq!(built.content_part_separator(), separator, "{config}");
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn universal_instance_retains_and_caches_its_checkpoint_vocabulary() {
        let tokenizer_json_path = std::env::temp_dir().join(format!(
            "tokenizer-models-universal-vocab-{}.json",
            std::process::id()
        ));
        std::fs::write(
            &tokenizer_json_path,
            json!({
                "model": {
                    "type": "BPE",
                    "byte_fallback": false,
                    "vocab": {"!": 0, "Ġok": 1}
                },
                "decoder": {"type": "ByteLevel"},
                "added_tokens": [
                    {"id": 2, "content": "<|eos|>", "special": true}
                ]
            })
            .to_string(),
        )
        .unwrap();

        let framing = UniversalFraming {
            model_id: "synthetic/universal".to_string(),
            tokenizer: Tokenizer::new(BPE::default()),
            env: Environment::new(),
            bos_value: MJValue::from(""),
            eos_value: MJValue::from(""),
            has_tool_use_template: false,
            content_part_separator: "\n",
            ordered_templates: Vec::new(),
            render_buf: crate::whole_prompt::RenderBuf::new(),
            tokenizer_json_path: tokenizer_json_path.clone(),
            vocab: OnceLock::new(),
            contract: None,
            control_tokens: None,
        };
        let tokenizer = FamilyTokenizer::Universal(WholePromptEncoder::from_framing(
            framing,
            Config::default(),
        ));

        let first = tokenizer.vocabulary().expect("synthetic byte-level vocab");
        assert_eq!(
            first.rows().collect::<Vec<_>>(),
            vec![&b"!"[..], &b" ok"[..], &b"<|eos|>"[..]]
        );
        assert_eq!(first.special_ids(), &[2]);

        std::fs::remove_file(tokenizer_json_path).unwrap();
        let second = tokenizer
            .vocabulary()
            .expect("the first lookup caches the file");
        assert!(std::ptr::eq(first, second));
    }

    #[test]
    fn test_message_omits_tool_calls_key_when_none() {
        // A plain message must serialize WITHOUT a tool_calls key, matching the
        // dicts transformers passes to jinja2. gpt-oss/harmony tests key
        // presence (`"tool_calls" in message`); an always-present null key
        // makes that true and the template indexes null → UndefinedError.
        let plain = Message::new("user", "hi");
        let j = serde_json::to_string(&plain).unwrap();
        assert!(
            !j.contains("tool_calls"),
            "plain message must omit tool_calls key: {j}"
        );

        // When the assistant actually carries tool calls, the key is present
        // and each call carries `"type":"function"` — templates such as
        // DeepSeek-V3's render `tool['type']`, so omitting it leaves the value
        // undefined and aborts the chat-template render.
        let mut with_calls = Message::new("assistant", "");
        with_calls.tool_calls = Some(vec![ToolCallInput {
            id: Some("call_1".into()),
            kind: "function".into(),
            function: FunctionCallInput {
                name: Some("get_weather".into()),
                arguments: json!({"city": "SF"}),
            },
        }]);
        let j = serde_json::to_string(&with_calls).unwrap();
        assert!(
            j.contains(r#""tool_calls""#),
            "message with tool calls must include the key: {j}"
        );
        assert!(
            j.contains(r#""type":"function""#),
            "tool call must carry type=function for templates that render tool['type']: {j}"
        );
    }

    #[test]
    fn tool_call_arguments_render_as_mapping_for_items_templates() {
        // A template that iterates `tool_call.arguments.items()` needs a mapping;
        // a string would abort the render ("string has no method named items")
        // and collapse the encode to the encode failure code.
        let mut msg = Message::new("assistant", "");
        msg.tool_calls = Some(vec![ToolCallInput {
            id: None,
            kind: "function".into(),
            function: FunctionCallInput {
                name: Some("get_weather".into()),
                arguments: json!({"city": "SF", "units": "C"}),
            },
        }]);

        let mut env = Environment::new();
        env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
        env.add_template(
            "t",
            "{% for k, v in messages[0].tool_calls[0].function.arguments.items() %}{{ k }}={{ v }};{% endfor %}",
        )
        .unwrap();
        let out = env
            .get_template("t")
            .unwrap()
            .render(minijinja::context! { messages => vec![msg] })
            .unwrap();
        assert_eq!(out, "city=SF;units=C;");
    }

    #[test]
    fn tool_call_string_arguments_deserialize_to_mapping() {
        // The pyo3 `UniversalEncoder` deserializes messages straight from the
        // OpenAI shape, where `arguments` is a JSON-encoded *string*. The serde
        // deserializer must decode it to a mapping (mirroring the borrowed→owned
        // normalization) so `.items()` templates render instead of aborting.
        let msg: Message = serde_json::from_value(json!({
            "role": "assistant",
            "content": "",
            "tool_calls": [{
                "id": "call_1",
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "arguments": "{\"city\": \"SF\", \"units\": \"C\"}"
                }
            }]
        }))
        .expect("message must deserialize");
        let args = &msg.tool_calls.as_ref().unwrap()[0].function.arguments;
        assert!(
            args.is_object(),
            "string arguments must decode to a mapping, got {args:?}"
        );

        let mut env = Environment::new();
        env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
        env.add_template(
            "t",
            "{% for k, v in messages[0].tool_calls[0].function.arguments.items() %}{{ k }}={{ v }};{% endfor %}",
        )
        .unwrap();
        let out = env
            .get_template("t")
            .unwrap()
            .render(minijinja::context! { messages => vec![msg] })
            .unwrap();
        assert_eq!(
            out, "city=SF;units=C;",
            "deserialized string args must render as a mapping"
        );
    }

    #[test]
    fn test_reference_environment_has_loop_controls() {
        // transformers compiles every chat template with `jinja2.ext.loopcontrols`,
        // and GLM-5.3's uses `break`. Without the extension the template fails to
        // compile, so the checkpoint would not load at all. `13` is what Python's
        // `ImmutableSandboxedEnvironment` with the extension renders.
        let env = reference_environment();
        let rendered = env
            .render_str(
                "{% for x in [1, 2, 3, 4, 5] %}{% if x == 2 %}{% continue %}{% endif %}\
                 {% if x == 4 %}{% break %}{% endif %}{{ x }}{% endfor %}",
                (),
            )
            .expect("break and continue are part of the reference");
        assert_eq!(rendered, "13");
    }

    #[test]
    fn a_set_inside_a_for_loop_does_not_leak_into_the_next_iteration() {
        // jinja2 scopes a `set` in a loop body to one iteration. A template that sets a
        // variable only on some turns would otherwise render the previous turn's value on
        // the turns that skip the `set`. `[a][]` is what Python's
        // `ImmutableSandboxedEnvironment` renders; minijinja before 2.22 gave `[a][a]`.
        let env = reference_environment();
        let rendered = env
            .render_str(
                "{% for m in messages %}{% if m.reasoning %}{% set reasoning = m.reasoning %}\
                 {% endif %}[{{ reasoning }}]{% endfor %}",
                minijinja::context! { messages => [
                    minijinja::context! { reasoning => "a" },
                    minijinja::context! {},
                ] },
            )
            .expect("renders");
        assert_eq!(rendered, "[a][]");
    }

    /// Renders a checkpoint's template as [`UniversalFraming::render_and_encode`] does,
    /// without the encode.
    fn render_checkpoint_template(template: &str, messages: &[Message]) -> String {
        let mut env = universal_environment();
        env.add_template("chat", template)
            .expect("the template compiles");
        let (bos, eos) = (MJValue::from("<bos>"), MJValue::from("<eos>"));
        let ctx = RenderCtx {
            kwargs: &EMPTY_KWARGS,
            messages,
            tools: None,
            add_generation_prompt: false,
            bos_token: &bos,
            eos_token: &eos,
        };
        env.get_template("chat")
            .expect("registered")
            .render(ctx)
            .expect("renders")
    }

    /// A turn whose content reaches the encoder as `None`: sent as null, or as `""`,
    /// which the orchestrator's `raw_messages` and Go's `appendOptStr` both map to `None`.
    fn contentless(role: &str, tool_calls: Option<Vec<ToolCallInput>>) -> Message {
        Message {
            role: role.to_string(),
            content: None,
            tool_calls,
            ..Message::default()
        }
    }

    #[test]
    fn glm_tool_call_turn_without_content_renders_no_placeholder() {
        // HF renders `""` with nothing between `</think>` and the call, as this does, and a
        // true null as `None`. A `None` here is usually a `""`, so neither `none` (what a
        // jinja2-accurate `iterable` test renders) nor `None` belongs in the prompt.
        let call = ToolCallInput {
            id: Some("call_1".to_string()),
            kind: "function".to_string(),
            function: FunctionCallInput {
                name: Some("get_weather".to_string()),
                arguments: json!({"city": "Paris"}),
            },
        };
        let messages = [
            Message::new("user", "weather?"),
            contentless("assistant", Some(vec![call])),
        ];
        for (label, template) in [
            (
                "glm-5.1",
                include_str!("../testdata/checkpoint_templates/glm-5.1.jinja"),
            ),
            (
                "glm-5.2",
                include_str!("../testdata/checkpoint_templates/glm-5.2.jinja"),
            ),
        ] {
            let text = render_checkpoint_template(template, &messages);
            assert!(
                text.ends_with(
                    "<|user|>weather?<|assistant|><think></think><tool_call>get_weather\
                     <arg_key>city</arg_key><arg_value>Paris</arg_value></tool_call>"
                ),
                "{label}: {text:?}"
            );
        }
    }

    #[test]
    fn llama3_tool_turn_without_content_renders_null() {
        // HF renders a null as `None` and `""` as `""`. This pins `null`, which the
        // Universal path has always produced and a jinja2-accurate `iterable` test in
        // the shared environment would change to `none`.
        let messages = [Message::new("user", "weather?"), contentless("tool", None)];
        let text = render_checkpoint_template(
            crate::testing::vendored_template(
                &tokenizer_core::families::llama3::LLAMA3,
                "standard",
            ),
            &messages,
        );
        assert!(
            text.contains("<|start_header_id|>ipython<|end_header_id|>\n\nnull<|eot_id|>"),
            "{text:?}"
        );
    }

    #[test]
    fn test_tojson_filter_matches_python_json_dumps() {
        // transformers' `tojson` is `json.dumps(ensure_ascii=False)`: spaces
        // after `:` and `,` by default, and keys in insertion order (not
        // sorted). minijinja's built-in `tojson` is compact, so tool defs would
        // re-tokenize differently from the HF reference without this override.
        // Insertion order relies on the crate's `serde_json/preserve_order`.
        let mut env = Environment::new();
        env.add_filter("tojson", tojson_filter);
        env.add_template("default", "{{ x | tojson }}").unwrap();
        env.add_template("compact", r#"{{ x | tojson(separators=(",", ":")) }}"#)
            .unwrap();
        // Keys deliberately out of sorted order to prove order is preserved.
        let ctx = minijinja::context! { x => json!({"type": "function", "name": "get_weather"}) };

        let default = env.get_template("default").unwrap().render(&ctx).unwrap();
        assert_eq!(default, r#"{"type": "function", "name": "get_weather"}"#);

        let compact = env.get_template("compact").unwrap().render(&ctx).unwrap();
        assert_eq!(compact, r#"{"type":"function","name":"get_weather"}"#);
    }

    #[test]
    fn test_tojson_filter_sort_keys_matches_python_json_dumps() {
        // The expectation is `json.dumps(x, ensure_ascii=False, sort_keys=True,
        // separators=(",", ":"))`: every depth sorted, arrays kept in order,
        // keys compared by code point.
        let mut env = Environment::new();
        env.add_filter("tojson", tojson_filter);
        env.add_template(
            "sorted",
            r#"{{ x | tojson(sort_keys=true, separators=(",", ":")) }}"#,
        )
        .unwrap();
        env.add_template(
            "unsorted",
            r#"{{ x | tojson(sort_keys=false, separators=(",", ":")) }}"#,
        )
        .unwrap();
        env.add_template(
            "truthy",
            r#"{{ x | tojson(sort_keys=1, separators=(",", ":")) }}"#,
        )
        .unwrap();
        env.add_template(
            "falsy",
            r#"{{ x | tojson(sort_keys=0, separators=(",", ":")) }}"#,
        )
        .unwrap();
        let x = json!({"b": 1, "a": {"d": [{"z": 1, "y": 2}], "c": 3}, "é": null, "B": [2.5, "ü"]});
        let ctx = minijinja::context! {
            x => MJValue::from_serialize(crate::template_json::TemplateJson(&x))
        };
        let render = |name: &str| env.get_template(name).unwrap().render(&ctx).unwrap();

        assert_eq!(
            render("sorted"),
            r#"{"B":[2.5,"ü"],"a":{"c":3,"d":[{"y":2,"z":1}]},"b":1,"é":null}"#
        );
        assert_eq!(
            render("unsorted"),
            r#"{"b":1,"a":{"d":[{"z":1,"y":2}],"c":3},"é":null,"B":[2.5,"ü"]}"#
        );
        assert_eq!(render("truthy"), render("sorted"));
        assert_eq!(render("falsy"), render("unsorted"));
    }

    #[test]
    fn test_tojson_filter_rejects_undefined_like_python() {
        // `json.dumps(Undefined)` raises, so a template dereferencing a key the client
        // omitted must fail rather than render `null`. M3's tools block is the live
        // case: a tool sent flat (`{"name": ...}`) has no `.function`, and `null` there
        // reads to the model as a real tool with no schema.
        let mut env = Environment::new();
        env.add_filter("tojson", tojson_filter);
        env.add_template("t", "{{ x.function | tojson }}").unwrap();
        let tmpl = env.get_template("t").unwrap();

        let err = tmpl
            .render(minijinja::context! { x => json!({"name": "f"}) })
            .expect_err("an undefined value must not serialize");
        assert_eq!(err.kind(), ErrorKind::InvalidOperation);

        // An explicit null is a value, and `json.dumps(None)` is `null`.
        let rendered = tmpl
            .render(minijinja::context! { x => json!({"function": null}) })
            .expect("an explicit null still serializes");
        assert_eq!(rendered, "null");
    }

    #[test]
    fn test_extract_chat_template_returns_empty_when_no_template() {
        let cfg = json!({"bos_token": "<bos>"});
        assert_eq!(extract_chat_template(&cfg), "");
    }

    #[test]
    fn test_extract_named_chat_template_finds_tool_use() {
        let cfg = json!({"chat_template": [
            {"name": "default",  "template": "D"},
            {"name": "tool_use", "template": "T"},
        ]});
        assert_eq!(
            extract_named_chat_template(&cfg, "tool_use").as_deref(),
            Some("T")
        );
        assert_eq!(
            extract_named_chat_template(&cfg, "default").as_deref(),
            Some("D")
        );
        assert_eq!(extract_named_chat_template(&cfg, "missing"), None);
    }

    #[test]
    fn test_extract_named_chat_template_none_for_string_form() {
        // A plain-string chat_template has no named variants.
        let cfg = json!({"chat_template": "hello"});
        assert_eq!(extract_named_chat_template(&cfg, "tool_use"), None);
        assert_eq!(extract_named_chat_template(&json!({}), "tool_use"), None);
    }

    #[test]
    fn test_select_template_name() {
        // tool_use only when the request has tools AND a variant was registered.
        assert_eq!(select_template_name(true, true), CHAT_TEMPLATE_TOOL_USE);
        assert_eq!(select_template_name(true, false), CHAT_TEMPLATE);
        assert_eq!(select_template_name(false, true), CHAT_TEMPLATE);
        assert_eq!(select_template_name(false, false), CHAT_TEMPLATE);
    }

    #[test]
    fn test_render_ctx_tools_none_when_empty() {
        // `tools is none` must be true with no tools (transformers passes
        // tools=None) and false with tools — otherwise a template like Llama-3's
        // `{%- if tools is not none %}` leaks its tool-instructions block into
        // every prompt. Render RenderCtx through minijinja directly.
        let mut env = Environment::new();
        env.add_template(
            "t",
            "{% if tools is not none %}HAS{% else %}NONE{% endif %}",
        )
        .unwrap();
        let tmpl = env.get_template("t").unwrap();

        let bos = MJValue::from("");
        let eos = MJValue::from("");
        let render = |tools: Option<&[JsonValue]>| {
            let ctx = RenderCtx::<Message> {
                kwargs: &EMPTY_KWARGS,
                messages: &[],
                tools: tools.filter(|t| !t.is_empty()),
                add_generation_prompt: true,
                bos_token: &bos,
                eos_token: &eos,
            };
            tmpl.render(ctx).unwrap()
        };

        assert_eq!(render(None), "NONE");
        assert_eq!(render(Some(&[])), "NONE");
        assert_eq!(render(Some(&[json!({"type": "function"})])), "HAS");
    }
    // --- Input-keyed whole-prompt cache (hash_request) ---
    //
    // The cache now keys on inputs instead of rendered bytes, so a hit can skip
    // the minijinja render. Correctness then rests on hash_request changing
    // whenever any render-affecting input changes (else a stale hit would serve
    // the wrong tokens). These assert that invariant without needing the Hub;
    // end-to-end token parity is covered by the live differential.

    fn msgs() -> Vec<Message> {
        vec![
            Message::new("system", "You are helpful."),
            Message::new("user", "Hello"),
        ]
    }

    #[test]
    fn hash_request_is_stable_for_equal_inputs() {
        let m = msgs();
        let a = hash_request(KEY_SALT, &m, None, true, None);
        let b = hash_request(KEY_SALT, &m, None, true, None);
        assert_eq!(a, b, "equal inputs must hash equally (cache hit)");
    }

    #[test]
    fn hash_request_key_and_verify_are_independent() {
        let m = msgs();
        let key = hash_request(KEY_SALT, &m, None, true, None);
        let verify = hash_request(VERIFY_SALT, &m, None, true, None);
        assert_ne!(key, verify, "the two salts must yield independent hashes");
    }

    #[test]
    fn hash_request_busts_on_every_render_input() {
        let base = hash_request(KEY_SALT, &msgs(), None, true, None);

        // Changed message content.
        let mut m2 = msgs();
        m2[1] = Message::new("user", "Goodbye");
        assert_ne!(base, hash_request(KEY_SALT, &m2, None, true, None));

        // add_generation_prompt flip.
        assert_ne!(base, hash_request(KEY_SALT, &msgs(), None, false, None));

        // Tools present vs absent.
        let tools = [serde_json::json!({"type": "function", "name": "f"})];
        assert_ne!(
            base,
            hash_request(KEY_SALT, &msgs(), Some(&tools), true, None)
        );

        // kwargs present vs absent.
        let mut kw = JsonMap::new();
        kw.insert("enable_thinking".into(), JsonValue::Bool(true));
        assert_ne!(base, hash_request(KEY_SALT, &msgs(), None, true, Some(&kw)));
    }

    const GLM_5_3_TEMPLATE: &str = include_str!("../testdata/checkpoint_templates/glm-5.3.jinja");

    fn glm_tools() -> Vec<JsonValue> {
        ["read", "edit", "bash"]
            .iter()
            .map(|name| {
                json!({"type": "function", "function": {
                    "name": name,
                    "description": format!("Runs {name}."),
                    "parameters": {"type": "object",
                                   "properties": {"path": {"type": "string"}},
                                   "required": ["path"]},
                }})
            })
            .collect()
    }

    /// GLM-5.3's template as the Hub ships it, rendered without the linear patch.
    fn render_official_glm(
        messages: &[Message],
        tools: Option<&[JsonValue]>,
        kwargs: &JsonMap<String, JsonValue>,
    ) -> String {
        let mut env = universal_environment();
        env.add_template("chat", GLM_5_3_TEMPLATE)
            .expect("compiles");
        let empty = MJValue::from("");
        env.get_template("chat")
            .expect("chat")
            .render(RenderCtx {
                kwargs,
                messages,
                tools,
                add_generation_prompt: true,
                bos_token: &empty,
                eos_token: &empty,
            })
            .expect("renders")
    }

    fn glm_encoder() -> WholePromptEncoder<UniversalFraming> {
        let framing = UniversalFraming::from_templates(
            "zai-org/GLM-5.3",
            GLM_5_3_TEMPLATE,
            Some(GLM_5_3_TEMPLATE),
        );
        assert_eq!(
            framing.ordered_templates,
            [CHAT_TEMPLATE, CHAT_TEMPLATE_TOOL_USE],
            "GLM-5.3's template must be linearized on both variants"
        );
        WholePromptEncoder::from_framing(
            framing,
            Config {
                enable_cache: false,
                ..Config::default()
            },
        )
    }

    /// GLM-5.3 through Universal renders byte for byte what the checkpoint's own
    /// template renders, on both the plain and the `tool_use` variant.
    #[test]
    fn glm_5_3_tool_results_render_as_the_checkpoint_template_does() {
        let mut encoder = glm_encoder();
        let tools = glm_tools();
        let kwargs = json!({"clear_thinking": true});
        let kwargs = kwargs.as_object().expect("kwargs");
        for (name, case) in crate::glm5_tool_results::tool_result_cases() {
            let messages: Vec<Message> =
                serde_json::from_value(JsonValue::Array(case)).expect("messages");
            for tools in [None, Some(tools.as_slice())] {
                let ids = encoder
                    .encode_messages(&messages, tools, true, Some(kwargs))
                    .expect("encodes");
                assert_eq!(
                    encoder.decode_result(&ids, false).into_string(),
                    render_official_glm(&messages, tools, kwargs),
                    "{name}, tools: {}",
                    tools.is_some()
                );
            }
        }
    }

    /// A turn with thousands of calls encodes quickly through Universal too.
    #[test]
    fn glm_5_3_many_tool_calls_encode_quickly() {
        let n = 20_000;
        let mut messages = vec![Message::new("user", "Fix the bug.")];
        let mut assistant = Message::new("assistant", "Let me look.");
        assistant.tool_calls = Some(
            (0..n)
                .map(|i| ToolCallInput {
                    id: Some(format!("call_{i}")),
                    kind: "function".into(),
                    function: FunctionCallInput {
                        name: Some("read".into()),
                        arguments: json!({"path": "read.py"}),
                    },
                })
                .collect(),
        );
        messages.push(assistant);
        for i in (0..n).rev() {
            let mut result = Message::new("tool", format!("result of call_{i}."));
            result.tool_call_id = Some(format!("call_{i}"));
            messages.push(result);
        }
        let mut encoder = glm_encoder();
        let start = std::time::Instant::now();
        let ids = encoder
            .encode_messages(&messages, None, true, None)
            .expect("encodes");
        let elapsed = start.elapsed();
        let prompt = encoder.decode_result(&ids, false).into_string();
        assert_eq!(prompt.matches("<tool_response>").count(), n);
        assert!(prompt.find("call_0.").unwrap() < prompt.find("call_1.").unwrap());
        assert!(elapsed.as_secs() < 10, "{n} tool calls took {elapsed:?}");
    }

    /// Every other template registers as is.
    #[test]
    fn other_templates_are_not_linearized() {
        let framing = UniversalFraming::from_templates("m", "{{ messages | length }}", None);
        assert!(framing.ordered_templates.is_empty());
    }

    /// An already linearized template is tracked for ordering too.
    #[test]
    fn an_already_linear_template_is_ordered_too() {
        let linear = crate::glm5_tool_results::linearize_tool_results(GLM_5_3_TEMPLATE)
            .expect("the checkpoint template linearizes");
        let framing = UniversalFraming::from_templates("m", &linear, None);
        assert_eq!(framing.ordered_templates, [CHAT_TEMPLATE]);
    }

    fn rendered(template: &str, messages: &[Message]) -> String {
        let mut encoder = WholePromptEncoder::from_framing(
            UniversalFraming::from_templates("m", template, None),
            Config {
                enable_cache: false,
                ..Config::default()
            },
        );
        let ids = encoder
            .encode_messages(messages, None, false, None)
            .expect("the template renders");
        encoder.decode_result(&ids, false).into_string()
    }

    /// transformers' `{% generation %}` block renders its body as is, its tags'
    /// whitespace control included; Muse Spark wraps every assistant turn in one.
    #[test]
    fn a_generation_block_renders_its_body_unchanged() {
        let messages = [Message::new("user", "a"), Message::new("assistant", "b")];
        assert_eq!(
            rendered(
                "{% for m in messages %}{% generation %}<{{ m.content }}>{% endgeneration %}{% endfor %}",
                &messages,
            ),
            "<a><b>"
        );
        assert_eq!(
            rendered(
                "x \n{%- generation -%}\n y {%- endgeneration %}z",
                &messages
            ),
            "xyz"
        );
    }

    /// Muse Spark's template escapes `<|` in string content and writes `<|patch|>` only for an
    /// image part, so an image reaches it as a part, as transformers renders MAX's request.
    #[test]
    fn an_image_renders_as_a_part_through_a_template_that_escapes_text() {
        let template = include_str!("../testdata/checkpoint_templates/muse-spark.jinja");
        let mut encoder = WholePromptEncoder::from_framing(
            UniversalFraming::from_templates(
                "meta-models/Muse-Spark-Open-816B-A42B-NVFP4",
                template,
                None,
            ),
            Config {
                enable_cache: false,
                ..Config::default()
            },
        );
        let kwargs = json!({"reasoning_effort": "low", "current_date": "2026-01-01"});
        let mut user_turn = |content| {
            let raw = [RawMessage {
                role: "user",
                content: Some(content),
                name: None,
                reasoning_content: None,
                tool_call_id: None,
                tool_calls: Vec::new(),
            }];
            let ids = crate::ChatTokenizer::encode_chat(
                &mut encoder,
                &raw,
                None,
                true,
                kwargs.as_object(),
            )
            .expect("renders")
            .to_vec();
            let prompt = encoder.decode_result(&ids, false).into_string();
            let start = prompt
                .rfind("<|start|>user<|message|>")
                .expect("a user turn");
            let end = prompt[start..].find("<|eot|>").expect("closed") + start;
            prompt[start + "<|start|>user<|message|>".len()..end].to_owned()
        };
        let parts = |parts: &[RawPart<'static>]| RawContent::Parts(parts.to_vec());
        let (image, text) = (RawPart::Image, RawPart::Text);

        let question = "Describe this image in one sentence.";
        assert_eq!(
            user_turn(parts(&[image, text(question)])),
            format!("<|patch|>{question}")
        );
        assert_eq!(
            user_turn(parts(&[image, text("a"), image, image, text("b"), image])),
            "<|patch|>a<|patch|><|patch|>b<|patch|>"
        );
        assert_eq!(user_turn(parts(&[image])), "<|patch|>");
        // Text keeps the template's escape; only the parts become placeholders.
        assert_eq!(
            user_turn(parts(&[text("<|patch|>"), image])),
            "< |patch|><|patch|>"
        );
        assert_eq!(user_turn(RawContent::Text("<|patch|>")), "< |patch|>");
        assert_eq!(user_turn(RawContent::Text(question)), question);
    }

    /// Only the two generation tags are rewritten.
    #[test]
    fn other_statements_are_not_rewritten() {
        let source = "{%- if generation -%}{% set generation = 1 %}{%+ endgeneration -%}";
        assert_eq!(
            unwrap_generation_blocks(source),
            "{%- if generation -%}{% set generation = 1 %}{%+ endwith -%}"
        );
        // An opener with no close is left to the template parser, text and all.
        assert_eq!(unwrap_generation_blocks("ab {% x"), "ab {% x");
        assert_eq!(unwrap_generation_blocks("a{%}b"), "a{%}b");
        assert_eq!(
            unwrap_generation_blocks("{%-%}é{%+generation+%}"),
            "{%-%}é{%+ with +%}"
        );
    }

    /// A `set` inside the block stays inside it, as in transformers' `CallBlock`.
    #[test]
    fn a_set_inside_a_generation_block_stays_local() {
        assert_eq!(
            rendered(
                "{% set x = 'out' %}{% generation %}{% set x = 'in' %}{{ x }}{% endgeneration %}{{ x }}",
                &[Message::new("user", "a")],
            ),
            "inout"
        );
    }

    /// Muse Spark's template as the Hub ships it (rev 4239e4db), and the
    /// prompts transformers 5.21.0's `apply_chat_template` renders from it.
    const MUSE_SPARK_TEMPLATE: &str =
        include_str!("../testdata/checkpoint_templates/muse-spark.jinja");
    const MUSE_SPARK_RENDERS: &str = include_str!("../testdata/muse_spark_chat_renders.json");

    #[derive(serde::Deserialize)]
    struct RenderCase {
        name: String,
        messages: Vec<Message>,
        tools: Option<Vec<JsonValue>>,
        kwargs: JsonMap<String, JsonValue>,
        rendered: String,
    }

    #[test]
    fn muse_spark_prompts_render_as_transformers_does() {
        let cases: Vec<RenderCase> = serde_json::from_str(MUSE_SPARK_RENDERS).expect("goldens");
        let mut framing = UniversalFraming::from_templates(
            "meta-models/Muse-Spark-Open-816B-A42B-NVFP4",
            MUSE_SPARK_TEMPLATE,
            None,
        );
        // The template prints `bos_token`, which the checkpoint sets to this.
        framing.bos_value = MJValue::from("<|begin_of_text|>");
        let mut encoder = WholePromptEncoder::from_framing(
            framing,
            Config {
                enable_cache: false,
                ..Config::default()
            },
        );
        for case in cases {
            let ids = encoder
                .encode_messages(
                    &case.messages,
                    case.tools.as_deref(),
                    true,
                    Some(&case.kwargs),
                )
                .expect("encodes");
            assert_eq!(
                encoder.decode_result(&ids, false).into_string(),
                case.rendered,
                "{}",
                case.name
            );
        }
    }

    /// Pins the render context's `tools` and `kwargs` adapters: under
    /// `arbitrary_precision`, dropping either renders serde_json's private map.
    #[test]
    fn tool_and_kwarg_numbers_render_as_numbers() {
        let mut encoder = WholePromptEncoder::from_framing(
            UniversalFraming::from_templates("m", "{{ tools | tojson }}|{{ budget }}", None),
            Config::default(),
        );
        let tools: Vec<JsonValue> =
            serde_json::from_str(r#"[{"minimum": 1, "maximum": 0.5, "default": 1e3}]"#).unwrap();
        let kwargs: JsonValue = serde_json::from_str(r#"{"budget": 512}"#).unwrap();
        let ids = encoder
            .encode_messages(
                &[Message::new("user", "hi")],
                Some(&tools),
                true,
                kwargs.as_object(),
            )
            .unwrap();
        assert_eq!(
            encoder.decode_result(&ids, false).into_string(),
            r#"[{"minimum": 1, "maximum": 0.5, "default": 1000.0}]|512"#
        );
    }
}

/// Qwen 3.8 goldens: the offline half. `reference` records what transformers builds for
/// each `tokenizer_class` and what the checkpoint's tokenizer.json ships, so presubmit
/// pins [`apply_class_pre_tokenizer`] with no vocab and no network. The `cases` half —
/// real token ids — is replayed by `tests/qwen38_goldens.rs`, which needs the checkpoint.
/// Regenerate both with `testdata/oracle/gen_qwen38_edge_goldens.py`.
#[cfg(test)]
const QWEN38_GOLDENS: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/testdata/qwen38_edge_goldens.json"
));

#[cfg(test)]
mod qwen38_pre_tokenizer_tests {
    use serde_json::json;
    use tokenizers::{
        OffsetReferential, OffsetType, PreTokenizedString, PreTokenizer, models::bpe::BPE,
    };

    use super::*;

    fn reference() -> JsonValue {
        let g: JsonValue = serde_json::from_str(QWEN38_GOLDENS).expect("valid goldens json");
        g["reference"].clone()
    }

    /// A vocab-free tokenizer carrying the checkpoint's shipped pre-tokenizer, which is
    /// what `Tokenizer::from_file` would have produced.
    fn shipped_tokenizer(reference: &JsonValue) -> Tokenizer {
        let shipped = reference["shipped_pretokenize_regex"].as_str().unwrap();
        let mut tok = Tokenizer::new(BPE::default());
        tok.with_pre_tokenizer(Some(PreTokenizerSequence::new(vec![
            Split::new(
                SplitPattern::Regex(shipped.to_string()),
                SplitDelimiterBehavior::Isolated,
                false,
            )
            .unwrap()
            .into(),
            PreByteLevel::new(false, true, false).into(),
        ])));
        tok
    }

    fn split_count(tok: &Tokenizer, text: &str) -> usize {
        let mut pre = PreTokenizedString::from(text);
        tok.get_pre_tokenizer()
            .expect("pre-tokenizer installed")
            .pre_tokenize(&mut pre)
            .expect("pre-tokenize");
        pre.get_splits(OffsetReferential::Original, OffsetType::Char)
            .len()
    }

    /// The two regexes are copied from transformers, so drift in either direction — ours
    /// edited, or the reference moving under a `transformers` bump — has to show up here
    /// rather than as a silent retokenization.
    #[test]
    fn class_regexes_match_the_recorded_reference() {
        let r = reference();
        let by_class = &r["class_pretokenize_regex"];
        assert_eq!(
            by_class["Qwen2Tokenizer"].as_str(),
            Some(QWEN2_PRETOKENIZE_REGEX)
        );
        assert_eq!(
            by_class["Qwen3_5Tokenizer"].as_str(),
            Some(QWEN3_5_PRETOKENIZE_REGEX)
        );
        assert_ne!(
            QWEN2_PRETOKENIZE_REGEX, QWEN3_5_PRETOKENIZE_REGEX,
            "the whole override exists because these differ"
        );
    }

    /// The premise behind leaving `Qwen2Tokenizer` out of the allow-list: this
    /// checkpoint's tokenizer.json ships the Qwen 3.5 regex while declaring
    /// `Qwen2Tokenizer`. If a re-upload ever fixes that, this fails and the fix should
    /// be re-derived rather than quietly kept.
    #[test]
    fn the_checkpoint_ships_a_regex_its_declared_class_does_not_use() {
        let r = reference();
        assert_eq!(
            r["declared_tokenizer_class"].as_str(),
            Some("Qwen2Tokenizer")
        );
        assert_eq!(
            r["shipped_pretokenize_regex"].as_str(),
            Some(QWEN3_5_PRETOKENIZE_REGEX)
        );
        assert_eq!(r["normalizer"], json!({"type": "NFC"}));
    }

    #[test]
    fn class_split_regex_covers_the_verified_classes_only() {
        // `Qwen2Tokenizer` is declared by Qwen 3.5+ checkpoints whose `model_type`
        // registers a different class, and under the transformers range this crate's
        // live-parity oracle pins (`>=5.0.0,<5.3.0`) AutoTokenizer resolves that
        // hub-class-vs-model-type mismatch by falling back to `TokenizersBackend`
        // (verbatim tokenizer.json), never running `Qwen2Tokenizer.__init__`. So it is
        // NOT in the allow-list — see `qwen2_declared_class_keeps_the_shipped_regex`.
        // Measured caveat: from 5.3 on, that same mismatch resolves in favour of the
        // *hub* class and `Qwen2Tokenizer.__init__` does run, so MAX Serve's pinned
        // 5.12.x disagrees with us on combining-mark text. The count and the reasoning
        // are in `max/mach/docs/qwen38_flash/tokenizer.md`; do not "fix" this arm without
        // reading it.
        assert_eq!(class_split_regex("Qwen2Tokenizer"), None);
        assert_eq!(class_split_regex("Qwen2TokenizerFast"), None);
        assert_eq!(
            class_split_regex("Qwen3_5Tokenizer"),
            Some(("Qwen3_5Tokenizer", QWEN3_5_PRETOKENIZE_REGEX))
        );
        // Everything else keeps the shipped pre-tokenizer: a general per-class rebuild
        // was tried and diverged from AutoTokenizer for GPT-2-class repos.
        assert_eq!(class_split_regex("GPT2Tokenizer"), None);
        assert_eq!(class_split_regex("LlamaTokenizer"), None);
        assert_eq!(class_split_regex("PreTrainedTokenizerFast"), None);
    }

    /// The behavioral half of the fix: declaring `Qwen2Tokenizer` on a checkpoint whose
    /// tokenizer.json ships the Qwen 3.5 regex must NOT split the Devanagari conjunct —
    /// AutoTokenizer never runs `Qwen2Tokenizer.__init__` for this mismatch, so
    /// rebuilding the pre-tokenizer here would be the divergence, not the fix.
    #[test]
    fn qwen2_declared_class_keeps_the_shipped_regex() {
        const CONJUNCT: &str = "क्ष";
        let r = reference();

        let shipped = shipped_tokenizer(&r);
        assert_eq!(split_count(&shipped, CONJUNCT), 1);

        let mut ours = shipped_tokenizer(&r);
        apply_class_pre_tokenizer(
            "test",
            &mut ours,
            &json!({"tokenizer_class": "Qwen2Tokenizer"}),
        )
        .unwrap();
        assert_eq!(
            split_count(&ours, CONJUNCT),
            1,
            "declaring Qwen2Tokenizer on a Qwen 3.5+ checkpoint must not split the \
             virama away from the letter it modifies"
        );
    }

    #[test]
    fn an_unlisted_class_keeps_the_shipped_pre_tokenizer() {
        const CONJUNCT: &str = "क्ष";
        let r = reference();
        let mut tok = shipped_tokenizer(&r);
        apply_class_pre_tokenizer(
            "test",
            &mut tok,
            &json!({"tokenizer_class": "GPT2Tokenizer"}),
        )
        .unwrap();
        assert_eq!(split_count(&tok, CONJUNCT), 1);
        // A config with no tokenizer_class at all is the same no-op.
        apply_class_pre_tokenizer("test", &mut tok, &json!({})).unwrap();
        assert_eq!(split_count(&tok, CONJUNCT), 1);
    }

    /// Declaring `Qwen3_5Tokenizer` must reinstate the shipped spelling, so a corrected
    /// re-upload needs no code change here.
    #[test]
    fn qwen3_5_class_reinstates_the_shipped_regex() {
        const CONJUNCT: &str = "क्ष";
        let r = reference();
        let mut tok = shipped_tokenizer(&r);
        apply_class_pre_tokenizer(
            "test",
            &mut tok,
            &json!({"tokenizer_class": "Qwen3_5Tokenizer"}),
        )
        .unwrap();
        assert_eq!(split_count(&tok, CONJUNCT), 1);
    }

    /// `<|im_end|>` is the chat stop token and `<|endoftext|>` the generation-config
    /// extra; the serving layer needs both, and neither is the `text_config.eos_token_id`
    /// the checkpoint's config.json advertises.
    #[test]
    fn chat_stop_ids_are_im_end_and_endoftext() {
        let g: JsonValue = serde_json::from_str(QWEN38_GOLDENS).expect("valid goldens json");
        let added = &g["added_tokens"];
        assert_eq!(added["<|im_end|>"].as_u64(), Some(248046));
        assert_eq!(added["<|endoftext|>"].as_u64(), Some(248044));
        assert_eq!(g["chat_stop_token_ids"], json!([248044, 248046]));
        assert_eq!(added.as_object().unwrap().len(), 33);
        // 248077 addressable ids against a 248320-row embedding: the tail 243 rows are
        // alignment padding no token maps to, and the sampler must mask them.
        assert_eq!(g["addressable_ids"].as_u64(), Some(248_077));
    }
}

/// Qwen 3.8-Flash-Next goldens: the offline half. The checkpoint's tokenizer bundle is
/// byte-identical to Qwen 3.8-27B's, so what this pins is not a second regex table but
/// *which side of the declared-class conflict we serve*, and the recorded ids for the
/// other side. `tests/qwen38_flash_goldens.rs` replays the cases against a real
/// `Universal`. Regenerate with `testdata/oracle/gen_qwen38_flash_edge_goldens.py`.
#[cfg(test)]
const QWEN38_FLASH_GOLDENS: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/testdata/qwen38_flash_edge_goldens.json"
));

#[cfg(test)]
mod qwen38_flash_reference_tests {
    use serde_json::json;

    use super::*;

    fn goldens() -> JsonValue {
        serde_json::from_str(QWEN38_FLASH_GOLDENS).expect("valid goldens json")
    }

    /// The checkpoint states its pre-tokenizer regex twice — in tokenizer.json's `Split`
    /// stage and again in tokenizer_config.json's `pretokenize_regex` — and both say
    /// Qwen 3.5, while `tokenizer_class` says `Qwen2Tokenizer`. The `pretokenize_regex`
    /// key is read by no transformers release; it is recorded so nobody mistakes it for
    /// the deciding vote, and so a re-upload that drops it is visible.
    #[test]
    fn the_checkpoint_states_qwen3_5_twice_and_declares_qwen2() {
        let r = goldens()["reference"].clone();
        assert_eq!(r["model_type"].as_str(), Some("qwen4_exp"));
        assert_eq!(
            r["declared_tokenizer_class"].as_str(),
            Some("Qwen2Tokenizer")
        );
        assert_eq!(
            r["shipped_pretokenize_regex"].as_str(),
            Some(QWEN3_5_PRETOKENIZE_REGEX)
        );
        assert_eq!(
            r["config_pretokenize_regex"].as_str(),
            Some(QWEN3_5_PRETOKENIZE_REGEX)
        );
        assert_eq!(r["normalizer"], json!({"type": "NFC"}));
    }

    /// Which side we serve, recorded next to the side we do not, with the size of the
    /// gap. `AutoTokenizer` picks between them by transformers version, so a fixture that
    /// carried only one reading would make the next regeneration look like a regression.
    #[test]
    fn the_side_we_serve_is_recorded_beside_the_side_we_do_not() {
        let g = goldens();
        let r = &g["reference"];
        // The reading we serve: tokenizer.json verbatim.
        assert_eq!(
            r["installed_pretokenize_regex"].as_str(),
            r["shipped_pretokenize_regex"].as_str(),
        );
        // The reading we do not: the declared class's own regex.
        let alt = &g["reference_alt"];
        assert_eq!(
            alt["installed_pretokenize_regex"].as_str(),
            Some(QWEN2_PRETOKENIZE_REGEX)
        );
        assert_eq!(
            alt["resolved_tokenizer_class"].as_str(),
            Some("Qwen2Tokenizer")
        );
        let recorded = alt["differing_cases"].as_u64().expect("differing_cases");
        let carried = g["cases"]
            .as_array()
            .expect("cases")
            .iter()
            .filter(|c| c["ref_ids_alt"].is_array())
            .count() as u64;
        assert_eq!(
            recorded, carried,
            "every case the two readings disagree on must carry the other reading's ids"
        );
        assert!(carried >= 20, "found only {carried} divergent cases");
    }

    /// The bundle is byte-identical to the 27B's, so the two fixtures must agree on every
    /// tokenizer-shaping fact. If they ever disagree, one repo was re-uploaded and both
    /// fixtures need regenerating before anything else is believed.
    #[test]
    fn the_bundle_matches_the_27b_it_was_copied_from() {
        let flash = goldens();
        let older: JsonValue =
            serde_json::from_str(QWEN38_GOLDENS).expect("valid 27B goldens json");
        for key in [
            "declared_tokenizer_class",
            "shipped_pretokenize_regex",
            "add_prefix_space",
        ] {
            assert_eq!(
                flash["reference"][key], older["reference"][key],
                "the two Qwen 3.8 bundles disagree on {key}"
            );
        }
        assert_eq!(
            flash["reference"]["normalizer"],
            older["reference"]["normalizer"]
        );
        assert_eq!(flash["added_tokens"], older["added_tokens"]);
        assert_eq!(flash["chat_stop_token_ids"], older["chat_stop_token_ids"]);
        assert_eq!(flash["addressable_ids"], older["addressable_ids"]);
    }

    /// The stop set, the added-token count and the two vocab bounds the serving layer
    /// needs. `generation_config.json` is the authority on the stops; `config.json`'s
    /// `text_config.eos_token_id` is the base-LM value and is wrong for chat.
    #[test]
    fn stop_ids_added_tokens_and_the_two_vocab_bounds() {
        let g = goldens();
        let added = &g["added_tokens"];
        assert_eq!(added["<|im_end|>"].as_u64(), Some(248_046));
        assert_eq!(added["<|endoftext|>"].as_u64(), Some(248_044));
        assert_eq!(g["chat_stop_token_ids"], json!([248_044, 248_046]));
        assert_eq!(added.as_object().unwrap().len(), 33);
        // The four vision marker ids the orchestrator splices, from model-facts.
        assert_eq!(added["<|vision_start|>"].as_u64(), Some(248_053));
        assert_eq!(added["<|vision_end|>"].as_u64(), Some(248_054));
        assert_eq!(added["<|image_pad|>"].as_u64(), Some(248_056));
        assert_eq!(added["<|video_pad|>"].as_u64(), Some(248_057));
        // 248077 addressable ids against a 248320-row lm_head: the tail 243 rows are
        // alignment padding no token maps to, and the sampler must mask them.
        assert_eq!(g["addressable_ids"].as_u64(), Some(248_077));
        assert_eq!(g["logits_rows"].as_u64(), Some(248_320));
    }
}
