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
//! Family dispatch for chat tokenizers.
//!
//! [`for_model`] is the single entry point that turns a model name into a
//! backing tokenizer. Which family a name selects is `tokenizer`'s
//! [`FamilySpec::detect`], over the registry's own match rules; anything that
//! matches none falls back to the Universal HuggingFace path.
//!
//! What is left here is the *framing* half: each [`Family`] names a chat
//! encoder, and the encoder holds the spec whose tokenizer it encodes with. So
//! the tokenizer questions below -- the vocabulary, the special ids, the id
//! space, what a decode keeps -- are one field access rather than a match arm
//! per family.

use std::{
    borrow::Cow,
    path::{Path, PathBuf},
};

use sha2::{Digest, Sha256};
/// The variables naming directories of compiled tables and of chat templates,
/// read by a family that has none installed or whose checkpoint ships none;
/// tests set them.
pub use tokenizer_core::families::{
    TABLES_DIR_ENV, TEMPLATES_DIR_ENV, descriptor::FAMILIES_DIR_ENV,
};
use tokenizer_core::{
    FamilySpec,
    tables::{self, CheckpointFiles},
};

use crate::{
    ChatTokenizer, EncoderError,
    cache::Config,
    deepseek_v3::{DeepSeekV3, Flavor as DeepSeekFlavor},
    deepseek_v4::DeepSeekV4,
    deepseek_v41::DeepSeekV41,
    kimi_k2::KimiK2,
    kimi_k3::KimiK3,
    kimi_k25::{Flavor as KimiK25Flavor, KimiK25, KimiK27},
    llama3::{Flavor as Llama3Flavor, Llama3},
    mimo_v2::MimoV2,
    mistral_large4::MistralLarge4,
    muse_spark::MuseSpark,
    nemotron_35_lightning::Nemotron35Lightning,
    raw::RawMessage,
    template::TemplateEncoder,
    universal::Universal,
};

/// Unified tokenizer holding one of the per-family encoders. The
/// variant decides which fast path (or HuggingFace fallback) runs.
#[allow(clippy::large_enum_variant)]
pub enum FamilyTokenizer {
    KimiK2(KimiK2),
    KimiK25(KimiK25),
    KimiK27(KimiK27),
    KimiK3(KimiK3),
    DeepSeekV3(DeepSeekV3),
    DeepSeekV4(DeepSeekV4),
    DeepSeekV41(DeepSeekV41),
    /// Every family framed by its own chat template, built in or registered
    /// from a descriptor: the [`ChatSpec`](tokenizer_core::families::chat::ChatSpec)
    /// its spec declares says how.
    Template(TemplateEncoder),
    Nemotron35Lightning(Nemotron35Lightning),
    MistralLarge4(MistralLarge4),
    Llama3(Llama3),
    MimoV2(MimoV2),
    MuseSpark(MuseSpark),
    Universal(Universal),
}

/// Match over every [`FamilyTokenizer`] variant, binding the inner encoder to
/// `$enc` and running `$body`. The variant list lives here once, so the uniform
/// forwarding methods (encode_chat, decode_raw, decode_result) each reduce to a
/// single line and a new family is added in exactly one place.
macro_rules! dispatch_family {
    ($self:expr_2021, $enc:ident => $body:expr_2021) => {
        match $self {
            FamilyTokenizer::KimiK2($enc) => $body,
            FamilyTokenizer::KimiK25($enc) => $body,
            FamilyTokenizer::KimiK27($enc) => $body,
            FamilyTokenizer::KimiK3($enc) => $body,
            FamilyTokenizer::DeepSeekV3($enc) => $body,
            FamilyTokenizer::DeepSeekV4($enc) => $body,
            FamilyTokenizer::DeepSeekV41($enc) => $body,
            FamilyTokenizer::Template($enc) => $body,
            FamilyTokenizer::Nemotron35Lightning($enc) => $body,
            FamilyTokenizer::MistralLarge4($enc) => $body,
            FamilyTokenizer::Llama3($enc) => $body,
            FamilyTokenizer::MimoV2($enc) => $body,
            FamilyTokenizer::MuseSpark($enc) => $body,
            FamilyTokenizer::Universal($enc) => $body,
        }
    };
}

impl ChatTokenizer for FamilyTokenizer {
    fn encode_chat(
        &mut self,
        raw: &[RawMessage<'_>],
        tools: Option<&[serde_json::Value]>,
        add_generation_prompt: bool,
        kwargs: Option<&serde_json::Map<String, serde_json::Value>>,
    ) -> Result<&[u32], i32> {
        dispatch_family!(self, enc => enc.encode_chat(raw, tools, add_generation_prompt, kwargs))
    }

    fn decode_raw(&self, tokens: &[u32]) -> Result<Vec<u8>, i32> {
        dispatch_family!(self, enc => enc.decode_raw(tokens))
    }
}

impl FamilyTokenizer {
    /// Encode raw text to token ids — content BPE, no chat framing and no added
    /// BOS/EOS — matching transformers `tok.encode(text, add_special_tokens=False)`.
    /// The complement of the chat [`ChatTokenizer::encode_chat`] for
    /// prompt-prefix routing; [`Self::encode_prompt`] adds what a completion
    /// prompt needs. Fast paths route to the same shared per-model BPE
    /// tokenizer their `decode_raw` uses (so encode/decode round-trip on one
    /// vocab).
    ///
    /// Special-token strings that appear in the text ARE recognized — HF's
    /// `add_special_tokens=False` still extracts added tokens — so `encode(text,
    /// None)` scans all of them (Gemma 4's `Tokenizer` scans for specials by
    /// construction). Chat-message content does the same on every family but
    /// Kimi K3, whose reference encodes message bodies with specials disallowed.
    pub fn encode_text(&self, text: &str) -> Result<Vec<u32>, i32> {
        let Some(spec) = self.spec() else {
            let FamilyTokenizer::Universal(enc) = self else {
                unreachable!("every family but Universal has a spec");
            };
            return enc
                .encode_text(text)
                .map_err(|_| EncoderError::EncodeFailed.to_code());
        };
        // `tokenization_kimi.py` BPE-encodes an oversized run in pieces, so a
        // Kimi text has to split at the same places or the ids diverge.
        Ok(match self {
            FamilyTokenizer::KimiK2(_)
            | FamilyTokenizer::KimiK25(_)
            | FamilyTokenizer::KimiK27(_)
            | FamilyTokenizer::KimiK3(_) => {
                crate::kimi_common::encode_text_chunked(spec.load(), text)
            }
            _ => spec.load().encode(text, None),
        })
    }

    /// Encode an OpenAI-shaped chat request, `messages` as the Chat
    /// Completions API sends them (see [`crate::raw::openai_messages`]).
    /// DeepSeek V4.1 reads each message whole, as its reference encoder does,
    /// with `developer` built as `system` as on its [`RawMessage`] path; every
    /// other family reads the borrowed [`RawMessage`] view.
    ///
    /// # Errors
    ///
    /// [`ChatEncodeError::Malformed`] for a message neither reads, and
    /// otherwise the encode's error code.
    pub fn encode_openai_chat(
        &mut self,
        messages: &[serde_json::Value],
        tools: Option<&[serde_json::Value]>,
        add_generation_prompt: bool,
        kwargs: Option<&serde_json::Map<String, serde_json::Value>>,
    ) -> Result<Vec<u32>, ChatEncodeError> {
        if let FamilyTokenizer::DeepSeekV41(encoder) = self {
            let messages = messages
                .iter()
                .map(|m| {
                    <crate::deepseek_v41::Message as serde::Deserialize>::deserialize(m).map(
                        |mut m| {
                            m.role = crate::raw::role_as_system(&m.role).to_owned();
                            m
                        },
                    )
                })
                .collect::<Result<Vec<_>, _>>()
                .map_err(|e| ChatEncodeError::Malformed(format!("invalid message: {e}")))?;
            return encoder
                .encode_messages(&messages, tools, add_generation_prompt, kwargs)
                .map_err(ChatEncodeError::Code);
        }
        let messages = crate::raw::openai_messages(messages).map_err(ChatEncodeError::Malformed)?;
        self.encode_chat(&messages, tools, add_generation_prompt, kwargs)
            .map(<[u32]>::to_vec)
            .map_err(ChatEncodeError::Code)
    }

    /// Encode a raw completion prompt as transformers `tok.encode(text)` does,
    /// with `add_special_tokens=True`: [`Self::encode_text`]'s ids after the
    /// BOS the checkpoint's post-processor adds, if any. Llama 3, for one,
    /// starts every prompt with `<|begin_of_text|>`.
    pub fn encode_prompt(&self, text: &str) -> Result<Vec<u32>, i32> {
        let Some(spec) = self.spec() else {
            let FamilyTokenizer::Universal(enc) = self else {
                unreachable!("every family but Universal has a spec");
            };
            return enc
                .encode_prompt(text)
                .map_err(|_| EncoderError::EncodeFailed.to_code());
        };
        let bos = spec.prompt_bos.map(|bos| {
            spec.load()
                .special_tokens()
                .and_then(|specials| specials.get(bos).copied())
                .unwrap_or_else(|| panic!("{}'s prompt BOS {bos} is not a special", spec.name))
        });
        Ok(bos.into_iter().chain(self.encode_text(text)?).collect())
    }

    /// The family spec whose tokenizer this encoder encodes with, or `None` for
    /// Universal, which loads the checkpoint's own.
    ///
    /// One list, in [`Family::spec`]. DeepSeek is the exception: its two
    /// tokenizers differ in the names of four ids, and which of them a request
    /// gets is a flavor decision the name alone cannot make.
    #[must_use]
    pub fn spec(&self) -> Option<&'static FamilySpec> {
        match self {
            FamilyTokenizer::DeepSeekV3(enc) => Some(enc.spec()),
            other => other.family().spec(),
        }
    }

    /// The reasoning contract this model's renderer resolves requests against,
    /// read off the built encoder because it follows the checkpoint's flavor.
    #[must_use]
    pub fn reasoning(&self) -> Option<tokenizer_core::reasoning::ReasoningSpec> {
        dispatch_family!(self, enc => enc.reasoning())
    }

    /// Whether the renderer turns reasoning on for `kwargs`, for a family whose
    /// rule [`Self::reasoning`] cannot state: `None` for every other family,
    /// and `Some(None)` for a request left to the template's default.
    #[must_use]
    pub fn renders_reasoning(
        &self,
        kwargs: Option<&serde_json::Map<String, serde_json::Value>>,
    ) -> Option<Option<bool>> {
        match self {
            FamilyTokenizer::Template(enc) => enc
                .kwargs_transform()
                .map(|transform| crate::template::renders_reasoning(transform, kwargs)),
            _ => None,
        }
    }

    /// The [`Family`] this encoder is an instance of.
    pub fn family(&self) -> Family {
        match self {
            FamilyTokenizer::KimiK2(_) => Family::KimiK2,
            FamilyTokenizer::KimiK25(_) => Family::KimiK25,
            FamilyTokenizer::KimiK27(_) => Family::KimiK27,
            FamilyTokenizer::KimiK3(_) => Family::KimiK3,
            FamilyTokenizer::DeepSeekV3(_) => Family::DeepSeekV3,
            FamilyTokenizer::DeepSeekV4(_) => Family::DeepSeekV4,
            FamilyTokenizer::DeepSeekV41(_) => Family::DeepSeekV41,
            FamilyTokenizer::Template(enc) => Family::of_spec(enc.spec()),
            FamilyTokenizer::Nemotron35Lightning(_) => Family::Nemotron35Lightning,
            FamilyTokenizer::MistralLarge4(_) => Family::MistralLarge4,
            FamilyTokenizer::Llama3(_) => Family::Llama3,
            FamilyTokenizer::MimoV2(_) => Family::MimoV2,
            FamilyTokenizer::MuseSpark(_) => Family::MuseSpark,
            FamilyTokenizer::Universal(_) => Family::Universal,
        }
    }

    /// This family's added tokens and their ids. Every backing tokenizer is `&'static`,
    /// so this borrows rather than cloning a map of hundreds of entries.
    pub fn special_token_ids(&self) -> Option<&'static std::collections::HashMap<String, u32>> {
        self.spec()?.load().special_tokens()
    }

    /// One past the highest id this family can produce, for a sweep that must cover
    /// every id rather than a count borrowed from another family's vocab.
    pub fn id_upper_bound(&self) -> u32 {
        self.spec().map_or(0, FamilySpec::id_upper_bound)
    }

    pub fn preserves_special_id(&self, id: u32) -> bool {
        self.spec()
            .is_some_and(|spec| spec.load().preserves_special_id(id))
    }

    /// Stable identifier declared by the backing family.
    pub fn family_name(&self) -> &'static str {
        dispatch_family!(self, enc => enc.family_name())
    }

    /// Whether the backing encoder decodes tool-call `arguments` to a mapping.
    /// Each encoder shell declares its own answer; this just dispatches, so a
    /// new family inherits it from its shell.
    pub fn decodes_tool_arguments(&self) -> bool {
        dispatch_family!(self, enc => enc.decodes_tool_arguments())
    }

    /// How a wire request's adjacent text parts join when the caller flattens
    /// multi-part content — the separator that makes the flat string render
    /// the prompt the family's own list path does. Go's routing key joins
    /// with `"\n"`; V4.1's renderer and MAX's `_flatten_message` join with
    /// `"\n\n"`, and Hy4 VL's and Muse Spark's templates write their parts with
    /// nothing between. Universal answers per checkpoint.
    #[must_use]
    pub fn content_part_separator(&self) -> &'static str {
        if let FamilyTokenizer::Universal(enc) = self {
            return enc.framing.content_part_separator();
        }
        match self.family() {
            Family::DeepSeekV41 => "\n\n",
            Family::Hy4Vl | Family::MuseSpark => "",
            _ => "\n",
        }
    }

    /// This tokenizer's vocabulary as a flat byte table, or `None` when its
    /// tokens' bytes cannot be recovered.
    ///
    /// A family with a compiled-in table answers from it, via
    /// [`Family::vocabulary`]. Universal has no such table and never will, but
    /// the instance loaded the checkpoint's own `tokenizer.json` and answers
    /// from that — which is why the borrow is tied to `&self` rather than
    /// `'static`. Use [`vocabulary_for`] where only the name is known.
    pub fn vocabulary(&self) -> Option<&tokenizer_core::Vocabulary> {
        match self {
            FamilyTokenizer::Universal(enc) => enc.framing.vocabulary(),
            _ => self.spec()?.vocabulary(),
        }
    }
}

/// Why [`FamilyTokenizer::encode_openai_chat`] produced no ids.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ChatEncodeError {
    /// A message the encoder cannot read: the request's fault.
    Malformed(String),
    /// An encode error code: 5 when the request was refused (see
    /// [`crate::take_request_rejection`]), 3 for a failure of ours.
    Code(i32),
}

/// Per-family classification of a model name. Used by [`for_model`] to
/// select the fast path; also usable for logging or routing without
/// constructing a tokenizer.
///
/// Detection is case-insensitive and word-boundary aware: a token
/// matches only when it sits between non-alphanumeric characters (or
/// at the string edge). This prevents `kimi-fork-k2500` from matching
/// the K2.5 pattern on the spurious `k25` substring.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Family {
    KimiK2,
    KimiK25,
    KimiK27,
    KimiK3,
    DeepSeekV3,
    DeepSeekV4,
    DeepSeekV41,
    Gemma4,
    Nemotron35Lightning,
    MistralLarge4,
    Llama3,
    Qwen35,
    MimoV2,
    Glm5,
    Hy4,
    Hy4Vl,
    MuseSpark,
    /// A template-framed family registered at run time from a descriptor
    /// (see [`tokenizer_core::families::descriptor`]).
    Registered(Registered),
    Universal,
}

/// A family registered from a descriptor. Registered specs live for the
/// process and are never replaced, so their address identifies them.
#[derive(Clone, Copy)]
pub struct Registered(pub &'static FamilySpec);

impl PartialEq for Registered {
    fn eq(&self, other: &Self) -> bool {
        std::ptr::eq(self.0, other.0)
    }
}

impl Eq for Registered {}

impl std::fmt::Debug for Registered {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("Registered").field(&self.0.name).finish()
    }
}

/// The template-framed family named `name`, built in or registered.
#[must_use]
pub fn template_family_named(name: &str) -> Option<&'static FamilySpec> {
    tokenizer_core::families::FAMILIES
        .iter()
        .copied()
        .find(|spec| spec.name == name)
        .or_else(|| tokenizer_core::families::descriptor::registered_named(name))
        .filter(|spec| spec.chat.is_some())
}

impl Family {
    /// The family a model name selects.
    ///
    /// The match rules are data on the specs, and the registry's order is their
    /// precedence, so this is a lookup: what is left here is the framing each
    /// spelling names. The DeepSeek pair share one id, since the two tokenizers
    /// share one framing and a flavor picks between them.
    pub fn detect(model: &str) -> Self {
        let detected = FamilySpec::detect(model);
        match detected.map(|(_, name)| name) {
            Some("kimi-k2") => Family::KimiK2,
            Some("kimi-k2.5" | "kimi-k2.6") => Family::KimiK25,
            Some("kimi-k2.7") => Family::KimiK27,
            Some("kimi-k3") => Family::KimiK3,
            Some("deepseek-v3") => Family::DeepSeekV3,
            Some("deepseek-v4") => Family::DeepSeekV4,
            Some("deepseek-v4.1") => Family::DeepSeekV41,
            Some("gemma4") => Family::Gemma4,
            Some("nemotron-3.5-lightning") => Family::Nemotron35Lightning,
            Some("mistral-large4") => Family::MistralLarge4,
            Some("llama3") => Family::Llama3,
            Some("qwen3.5") => Family::Qwen35,
            Some("mimo-v2") => Family::MimoV2,
            Some("glm5") => Family::Glm5,
            Some("hy4") => Family::Hy4,
            Some("hy4-vl") => Family::Hy4Vl,
            Some("muse-spark") => Family::MuseSpark,
            _ => match detected {
                Some((spec, _))
                    if spec.chat.is_some()
                        && tokenizer_core::families::descriptor::is_registered(spec) =>
                {
                    Family::Registered(Registered(spec))
                }
                _ => Family::Universal,
            },
        }
    }

    /// The family a template-framed `spec` is.
    #[must_use]
    pub fn of_spec(spec: &'static FamilySpec) -> Self {
        use tokenizer_core::families::{gemma4::GEMMA4, glm5::GLM5, hy4, qwen35::QWEN35};
        [
            (&GEMMA4, Family::Gemma4),
            (&QWEN35, Family::Qwen35),
            (&GLM5, Family::Glm5),
            (&hy4::HY4, Family::Hy4),
            (&hy4::HY4_VL, Family::Hy4Vl),
        ]
        .into_iter()
        .find_map(|(built_in, family)| std::ptr::eq(spec, built_in).then_some(family))
        .unwrap_or(Family::Registered(Registered(spec)))
    }

    /// The spec this framing encodes with, or `None` for Universal, which loads
    /// the checkpoint's own tokenizer.
    ///
    /// DeepSeek answers with the V3 tokenizer here; a loaded encoder knows its
    /// flavor and overrides it (see [`FamilyTokenizer::spec`]).
    #[must_use]
    pub fn spec(self) -> Option<&'static FamilySpec> {
        Some(match self {
            Family::KimiK2 => &tokenizer_core::families::kimi_k2::KIMI_K2,
            Family::KimiK25 | Family::KimiK27 => &tokenizer_core::families::kimi_k25::KIMI_K25,
            Family::KimiK3 => &tokenizer_core::families::kimi_k3::KIMI_K3,
            Family::DeepSeekV3 => &tokenizer_core::families::deepseek_v3::DEEPSEEK_V3,
            Family::DeepSeekV4 => &tokenizer_core::families::deepseek_v4::DEEPSEEK_V4,
            Family::DeepSeekV41 => &tokenizer_core::families::deepseek_v41::DEEPSEEK_V41,
            Family::Gemma4 => &tokenizer_core::families::gemma4::GEMMA4,
            Family::Nemotron35Lightning => {
                &tokenizer_core::families::nemotron_35_lightning::NEMOTRON_35_LIGHTNING
            }
            Family::MistralLarge4 => &tokenizer_core::families::mistral_large4::MISTRAL_LARGE4,
            Family::Llama3 => &tokenizer_core::families::llama3::LLAMA3,
            Family::Qwen35 => &tokenizer_core::families::qwen35::QWEN35,
            Family::MimoV2 => &tokenizer_core::families::mimo_v2::MIMO_V2,
            Family::Glm5 => &tokenizer_core::families::glm5::GLM5,
            Family::Hy4 => &tokenizer_core::families::hy4::HY4,
            Family::Hy4Vl => &tokenizer_core::families::hy4::HY4_VL,
            Family::MuseSpark => &tokenizer_core::families::muse_spark::MUSE_SPARK,
            Family::Registered(Registered(spec)) => spec,
            Family::Universal => return None,
        })
    }

    /// This family's vocabulary as a flat byte table, or `None` when the family
    /// has no byte recovery. The match is exhaustive so adding a family forces
    /// a decision rather than inheriting a wrong table.
    pub fn vocabulary(self) -> Option<&'static tokenizer_core::Vocabulary> {
        self.spec().filter(|spec| spec.has_tables())?.vocabulary()
    }
}

/// True when `needle` appears in `haystack` bounded by non-alphanumeric
/// characters (or string ends). Both inputs must already be lowercased. The
/// dispatch rules run on it, so it lives with them; the flavors re-use it to
/// classify a name the same way it was routed.
pub(crate) use tokenizer_core::families::contains_token;

/// Registers the template-framed family `json` describes (see
/// [`tokenizer_core::families::descriptor`]), so names it matches route to it,
/// and returns its name. Registering the same descriptor again is a no-op.
///
/// # Errors
///
/// A malformed descriptor, or one that redefines a family already known.
pub fn register_family(json: &str) -> Result<&'static str, String> {
    tokenizer_core::families::descriptor::register_json(json, None).map(|spec| spec.name)
}

/// As [`register_family`], for the descriptor at `path`, whose templates may
/// name files beside it.
///
/// # Errors
///
/// As [`register_family`], or a file that cannot be read.
pub fn register_family_file(path: &std::path::Path) -> Result<&'static str, String> {
    tokenizer_core::families::descriptor::register_file(path).map(|spec| spec.name)
}

/// The self-contained descriptor of the registered family `family` names (or
/// `model`'s name, when `family` is `None`), for an export to write beside the
/// tables, so a reader serves the family without the package that registered
/// it. `None` for a built-in family, which every build knows.
///
/// # Errors
///
/// A family or flavor no tokenizer here builds.
pub fn family_descriptor(
    model: &str,
    family: Option<&str>,
    flavor: Option<&str>,
) -> Result<Option<&'static str>, String> {
    Ok(tables_spec(model, family, flavor)?
        .and_then(tokenizer_core::families::descriptor::descriptor_of))
}

/// `template` with the patches of the template family `family` names at
/// `flavor` (or `model`'s name picks, when `family` is `None`), as an export
/// writes it; unchanged for every other family. The patches are idempotent,
/// so a reader patching the template again changes nothing.
///
/// # Errors
///
/// A family or flavor no tokenizer here builds, or a template the family's
/// patches refuse.
pub fn patch_chat_template(
    model: &str,
    family: Option<&str>,
    flavor: Option<&str>,
    template: &str,
) -> Result<String, String> {
    let flavored = match family {
        Some(family) => Flavored::parse(family, flavor)?,
        None if flavor.is_some() => {
            return Err(format!("tokenizer flavor {flavor:?} names no family"));
        }
        None => Flavored::detect(model),
    };
    match flavored {
        Flavored::Template(Registered(spec), _) if flavored.renders() => {
            let chat = spec.chat.expect("a template family has a chat spec");
            crate::template::patch_template(spec.name, chat, template)
        }
        _ => Ok(template.to_owned()),
    }
}

/// How [`for_model`] selects a backing tokenizer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BuildMode {
    /// Use the model-specific fast path when the name matches a known family
    /// with tables to load and the checkpoint's chat template to render,
    /// otherwise fall back to the Universal HuggingFace path. A family may also
    /// defer to Universal when the checkpoint's own chat template is not the
    /// one the fast path was written against.
    Auto,
    /// Require a fast-path family; error if the name matches none, or its
    /// family has no tables or no template it can render (never falls back to
    /// Universal).
    RequireOptimized,
    /// Always use the Universal HuggingFace path, regardless of the name.
    ForceUniversal,
}

/// The family a model builds as, and what its checkpoint said about it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Route {
    pub family: Family,
    /// How the checkpoint's own chat template differs from the one the fast
    /// path was written against, for a family that defers to Universal on it
    /// or cannot render another template, or why the fast path's encoder does
    /// not build with it: a patch it refuses, or a compile error. Under
    /// [`BuildMode::Auto`] it is why `family` is Universal;
    /// [`BuildMode::RequireOptimized`] keeps a fast path that can render the
    /// checkpoint's template, and refuses one that cannot.
    pub template_divergence: Option<String>,
    /// Why the fast-path family the name matched has no tables to load: no
    /// artifact installed them, and the checkpoint's tokenizer files did not
    /// compile them. Under [`BuildMode::Auto`] it is why `family` is Universal.
    pub without_tables: Option<String>,
    /// Why the fast-path family the name matched has no chat template to
    /// render: the library ships none, and the checkpoint's is neither in
    /// `model` as a local directory nor in the HF cache. Under
    /// [`BuildMode::Auto`] it is why `family` is Universal.
    pub without_template: Option<String>,
}

/// Decides how `model` builds under `mode`, reading the HF cache but never the
/// network; `Err` when [`BuildMode::RequireOptimized`] meets a name no fast
/// path matches. A pool decides once and builds every instance with
/// [`for_family`], so its instances agree even if the cache changes mid-build.
///
/// A fast-path family with no tables installed compiles them from the
/// checkpoint's tokenizer files, in `model` when it is a local directory or
/// else in the HF cache, through the tables cache (see [`resolve_tables`]).
/// When that fails it has no tables, and routes as `without_tables` says. Its
/// chat template is read from the same checkpoint (see [`found_template`]).
pub fn route(model: &str, mode: BuildMode) -> Result<Route, String> {
    route_with(
        model,
        mode,
        &|model| {
            let (spec, label) = Flavored::detect(model).template()?;
            found_template(model, spec, label)
        },
        &checkpoint_dir,
    )
}

/// The chat template `model`'s checkpoint ships, read as Universal reads it
/// (see [`crate::universal::checkpoint_template`]), else the copy of `spec`'s
/// template `label` in [`TEMPLATES_DIR_ENV`]'s directories, which tests stage
/// for a checkpoint they do not have.
fn found_template(model: &str, spec: &'static FamilySpec, label: &str) -> Option<String> {
    crate::universal::checkpoint_template(model).or_else(|| {
        spec.template_spec(label)
            .in_templates_dir()
            .map(str::to_owned)
    })
}

/// Where `model`'s tokenizer files for `spec` sit: `model` itself when it is
/// a local directory, else the HF cache snapshot holding every file the
/// family's recipe reads.
fn checkpoint_dir(model: &str, spec: &'static FamilySpec) -> Option<PathBuf> {
    let local = Path::new(model);
    if local.is_dir() {
        return Some(local.to_path_buf());
    }
    let files = spec.artifact.recipe.files();
    let dir = crate::universal::cached_file(model, files.first()?)?
        .parent()?
        .to_path_buf();
    files
        .iter()
        .all(|name| dir.join(name).is_file())
        .then_some(dir)
}

/// [`route`], with the checkpoint's chat template for a model read through
/// `checkpoint_template`, so a test can hand a family any template.
#[doc(hidden)]
pub fn route_with_template(
    model: &str,
    mode: BuildMode,
    checkpoint_template: &dyn Fn(&str) -> Option<String>,
) -> Result<Route, String> {
    route_with(model, mode, checkpoint_template, &|_, _| None)
}

fn route_with(
    model: &str,
    mode: BuildMode,
    checkpoint_template: &dyn Fn(&str) -> Option<String>,
    checkpoint_dir: &dyn Fn(&str, &'static FamilySpec) -> Option<PathBuf>,
) -> Result<Route, String> {
    let mut family = match mode {
        BuildMode::ForceUniversal => Family::Universal,
        _ => Family::detect(model),
    };
    let without_tables = (Flavored::detect(model).spec())
        .filter(|spec| family != Family::Universal && !spec.has_tables())
        .and_then(|spec| {
            let compiled = match checkpoint_dir(model, spec) {
                Some(dir) => resolve_spec_tables(model, spec, &dir)
                    .and_then(|path| spec.install_file(&path, false).map_err(|e| e.to_string())),
                None => Err("its tokenizer files are not local or in the HF cache".to_owned()),
            };
            compiled
                .err()
                .map(|why| format!("the {} fast path has no tables: {why}", spec.name))
        });
    if let Some(why) = &without_tables {
        if mode == BuildMode::RequireOptimized {
            return Err(format!(
                "optimized tokenizer requested for {model}, but {why}; serve a pipeline artifact"
            ));
        }
        family = Family::Universal;
    }
    if family == Family::Universal && mode == BuildMode::RequireOptimized {
        return Err(format!(
            "optimized tokenizer requested but {model} matches no fast-path family (Kimi K2/K2.5/K2.7/K3, DeepSeek V3/V4-Flash/V4.1, Gemma 4, Nemotron-3.5-Lightning, Mistral Large 4, Llama 3.1/3.2/3.3, Qwen 3.5/3.6/3.8, MiMo-V2.6-Flash/Pro, GLM-5.3, Hy4-preview, Hy4 VL, Muse Spark)"
        ));
    }
    let flavored = Flavored::of(family, model);
    let (template_divergence, without_template, served) = match flavored.template() {
        Some((spec, label)) => {
            let theirs = checkpoint_template(model);
            let divergence =
                (theirs.as_deref()).and_then(|theirs| flavored.template_divergence(model, theirs));
            let missing = theirs.is_none().then(|| {
                format!(
                    "the {} fast path has no chat template: {}",
                    spec.name,
                    no_template(spec, label)
                )
            });
            let served = served_template(flavored, theirs);
            // Patches and compiles are pinned for the template a family was
            // written against; any other one is built here, so a template that
            // fails to build routes rather than failing in `for_family`.
            let unbuildable = match &served {
                Ok(Some(template)) if !spec.template_spec(label).matches(template) => {
                    build(flavored, Some(template), Config::default())
                        .err()
                        .map(|why| {
                            format!(
                                "the {} fast path cannot render the checkpoint's chat template: \
                                 {why}",
                                spec.name
                            )
                        })
                }
                _ => None,
            };
            let served = served.is_ok() && unbuildable.is_none();
            (
                divergence.or(unbuildable),
                missing.filter(|_| !served),
                served,
            )
        }
        None => (None, None, true),
    };
    if !served && mode == BuildMode::RequireOptimized {
        let why = without_template
            .as_deref()
            .or(template_divergence.as_deref());
        return Err(format!(
            "optimized tokenizer requested for {model}, but {}; serve a pipeline artifact",
            why.unwrap_or("its fast path has no chat template it can render")
        ));
    }
    let family = match mode {
        BuildMode::Auto if template_divergence.is_some() || without_template.is_some() => {
            Family::Universal
        }
        _ => family,
    };
    Ok(Route {
        family,
        template_divergence,
        without_tables,
        without_template,
    })
}

/// Why a fast path has no template to render: the library ships none.
fn no_template(spec: &FamilySpec, label: &str) -> String {
    format!(
        "this library ships no vendor's template and knows {}'s {label:?} only by its sha256 {}, \
         and the checkpoint's is neither in a local directory nor in the HF cache",
        spec.name,
        spec.template_spec(label).sha256
    )
}

/// What `flavored`'s fast path renders, given `checkpoint`, the template the
/// checkpoint ships: that template when it is the one the family was written
/// against, byte for byte, or when the family renders whatever the checkpoint
/// ships; a registered family's own template when its descriptor carries one.
/// `Ok(None)` for a family that builds its prompts in code, and `Err` with
/// the checkpoint's template's sha256, if any, when there is nothing it can
/// render.
fn served_template(
    flavored: Flavored,
    checkpoint: Option<String>,
) -> Result<Option<Cow<'static, str>>, Option<String>> {
    let Some((spec, label)) = flavored.template() else {
        return Ok(None);
    };
    let known = spec.template_spec(label);
    match (checkpoint, known.source) {
        (Some(theirs), _) if known.matches(&theirs) => Ok(Some(Cow::Owned(theirs))),
        // A registered family serves the template it carries, as it always has.
        (_, Some(source)) => Ok(Some(Cow::Borrowed(source))),
        (Some(theirs), None) if flavored.renders() => Ok(Some(Cow::Owned(theirs))),
        (Some(theirs), None) => Err(Some(tokenizer_core::families::spec::sha256_hex(
            theirs.as_bytes(),
        ))),
        (None, None) => Err(None),
    }
}

/// Whether `model` routes to a native fast path rather than Universal, as
/// [`for_model`] would build it under [`BuildMode::Auto`].
#[must_use]
pub fn has_fast_path(model: &str) -> bool {
    route(model, BuildMode::Auto).is_ok_and(|route| route.family != Family::Universal)
}

/// Checkpoints whose Universal tokenizer the live Hugging Face parity harness
/// has matched for text, completion prompts, chats and tool calls, so a
/// server may tokenize them with Universal in place of Hugging Face. Add a
/// checkpoint only with a clean `live_hf_parity` run for it in mode 2.
pub const VERIFIED_UNIVERSAL: &[&str] = &["LiquidAI/LFM3-1.7B"];

/// Whether `model` is one of the [`VERIFIED_UNIVERSAL`] checkpoints, which
/// [`for_model`] builds as Universal.
#[must_use]
pub fn universal_verified(model: &str) -> bool {
    VERIFIED_UNIVERSAL
        .iter()
        .any(|verified| verified.eq_ignore_ascii_case(model))
        && Family::detect(model) == Family::Universal
}

/// Construct a tokenizer for `model` under `mode`. Returns the reason as `Err`
/// when construction is impossible: a missing fast path under
/// [`BuildMode::RequireOptimized`], or a Universal failure (HF Hub fetch error,
/// missing chat template, malformed config).
pub fn for_model(model: &str, cfg: Config, mode: BuildMode) -> Result<FamilyTokenizer, String> {
    for_family(model, route(model, mode)?.family, cfg)
}

/// Construct `model`'s tokenizer as the `family` [`route`] chose, rendering
/// the chat template its checkpoint ships. Returns as `Err` a template the
/// family cannot render (see [`Route::template_divergence`] and
/// [`Route::without_template`]), or a Universal failure.
pub fn for_family(model: &str, family: Family, cfg: Config) -> Result<FamilyTokenizer, String> {
    let flavored = Flavored::of(family, model);
    if flavored == Flavored::Universal {
        return Universal::new(model, cfg)
            .map(FamilyTokenizer::Universal)
            .map_err(|e| e.to_string());
    }
    let theirs = flavored
        .template()
        .and_then(|(spec, label)| found_template(model, spec, label));
    let template = served_template(flavored, theirs).map_err(|theirs| {
        let (spec, label) = flavored.template().expect("only a template is refused");
        match theirs {
            Some(sha256) => format!(
                "{model}: the checkpoint's chat template (sha256 {sha256}) is not the one the {} \
                 fast path renders (sha256 {})",
                spec.name,
                spec.template_spec(label).sha256
            ),
            None => format!("{model}: {}", no_template(spec, label)),
        }
    })?;
    build(flavored, template.as_deref(), cfg)
}

/// `flavored`'s fast path, rendering `template`. Universal is built by its
/// callers, from the files they hold.
fn build(
    flavored: Flavored,
    template: Option<&str>,
    cfg: Config,
) -> Result<FamilyTokenizer, String> {
    let template = || template.ok_or_else(|| "the fast path has no chat template".to_owned());
    Ok(match flavored {
        Flavored::KimiK2 => FamilyTokenizer::KimiK2(KimiK2::new_with_config(cfg)),
        Flavored::KimiK25(flavor) => {
            FamilyTokenizer::KimiK25(KimiK25::new_with_config(cfg).with_flavor(flavor))
        }
        Flavored::KimiK27 => FamilyTokenizer::KimiK27(KimiK27::new_with_config(cfg)),
        Flavored::KimiK3 => FamilyTokenizer::KimiK3(KimiK3::new_with_config(cfg)),
        Flavored::DeepSeekV3(flavor) => {
            FamilyTokenizer::DeepSeekV3(DeepSeekV3::new_with_config(cfg).with_flavor(flavor))
        }
        Flavored::DeepSeekV4 => FamilyTokenizer::DeepSeekV4(DeepSeekV4::new_with_config(cfg)),
        Flavored::DeepSeekV41 => FamilyTokenizer::DeepSeekV41(DeepSeekV41::new_with_config(cfg)),
        Flavored::Template(Registered(spec), label) => {
            FamilyTokenizer::Template(TemplateEncoder::for_flavor(spec, label, template()?, cfg)?)
        }
        Flavored::Nemotron35Lightning => {
            FamilyTokenizer::Nemotron35Lightning(Nemotron35Lightning::new(template()?, cfg)?)
        }
        Flavored::MistralLarge4 => {
            FamilyTokenizer::MistralLarge4(MistralLarge4::new(template()?, cfg)?)
        }
        Flavored::Llama3(flavor) => FamilyTokenizer::Llama3(Llama3::new(flavor, template()?, cfg)?),
        Flavored::MimoV2 => FamilyTokenizer::MimoV2(MimoV2::new(template()?, cfg)?),
        Flavored::MuseSpark => FamilyTokenizer::MuseSpark(MuseSpark::new(template()?, cfg)?),
        Flavored::Universal => unreachable!("Universal is built from its caller's files"),
    })
}

/// A family at one of its flavors, as a pipeline artifact selects it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Flavored {
    KimiK2,
    KimiK25(KimiK25Flavor),
    KimiK27,
    KimiK3,
    DeepSeekV3(DeepSeekFlavor),
    DeepSeekV4,
    DeepSeekV41,
    /// A template-framed family at the flavor labelled so.
    Template(Registered, &'static str),
    Nemotron35Lightning,
    MistralLarge4,
    Llama3(Llama3Flavor),
    MimoV2,
    MuseSpark,
    Universal,
}

impl Flavored {
    /// Whether this family renders the checkpoint's own chat template, however
    /// it differs from the one the family was written against.
    fn renders(self) -> bool {
        // Kimi and DeepSeek build prompts in code, and Muse Spark and a template
        // family that says so render only the template they were written
        // against; none renders another.
        match self {
            Flavored::KimiK2
            | Flavored::KimiK25(_)
            | Flavored::KimiK27
            | Flavored::KimiK3
            | Flavored::DeepSeekV3(_)
            | Flavored::DeepSeekV4
            | Flavored::DeepSeekV41
            | Flavored::MuseSpark => false,
            Flavored::Template(Registered(spec), _) => {
                spec.chat.is_some_and(|chat| chat.takes_checkpoint_template)
            }
            _ => true,
        }
    }

    /// The flavor an artifact's `family` and `flavor` name.
    fn parse(family: &str, flavor: Option<&str>) -> Result<Self, String> {
        fn labelled<F: Copy>(
            flavor: Option<&str>,
            flavors: &[F],
            label: fn(F) -> &'static str,
        ) -> Option<F> {
            flavors
                .iter()
                .copied()
                .find(|&each| flavor == Some(label(each)))
        }
        match family {
            "kimi-k2" => flavor.is_none().then_some(Flavored::KimiK2),
            "kimi-k2.5" => match flavor {
                Some("kimi-k2.5") => Some(KimiK25Flavor::K25),
                Some("kimi-k2.6") => Some(KimiK25Flavor::K26),
                _ => None,
            }
            .map(Flavored::KimiK25),
            "kimi-k2.7" => flavor.is_none().then_some(Flavored::KimiK27),
            "kimi-k3" => flavor.is_none().then_some(Flavored::KimiK3),
            "deepseek-v3" => match flavor {
                Some("deepseek-v3") => Some(DeepSeekFlavor::V3),
                Some("deepseek-v3-0324") => Some(DeepSeekFlavor::V3_0324),
                Some("deepseek-v3.1") => Some(DeepSeekFlavor::V3_1),
                Some("deepseek-v3.1-terminus") => Some(DeepSeekFlavor::Terminus),
                Some("deepseek-v3.2-exp") => Some(DeepSeekFlavor::V32Exp),
                Some("deepseek-v3.2") => Some(DeepSeekFlavor::V32),
                Some("deepseek-r1") => Some(DeepSeekFlavor::R1),
                Some("deepseek-r1-0528") => Some(DeepSeekFlavor::R1_0528),
                Some("deepseek-r1-0528-v2") => Some(DeepSeekFlavor::R1_0528V2),
                _ => None,
            }
            .map(Flavored::DeepSeekV3),
            "deepseek-v4" => flavor.is_none().then_some(Flavored::DeepSeekV4),
            "deepseek-v4.1" => flavor.is_none().then_some(Flavored::DeepSeekV41),
            "nemotron-3.5-lightning" => flavor.is_none().then_some(Flavored::Nemotron35Lightning),
            "mistral-large4" => flavor.is_none().then_some(Flavored::MistralLarge4),
            "llama3" => labelled(
                flavor,
                &[Llama3Flavor::Standard, Llama3Flavor::Lite],
                Llama3Flavor::label,
            )
            .map(Flavored::Llama3),
            "mimo-v2" => flavor.is_none().then_some(Flavored::MimoV2),
            "muse-spark" => flavor.is_none().then_some(Flavored::MuseSpark),
            "universal" => flavor.is_none().then_some(Flavored::Universal),
            other => {
                let spec = template_family_named(other)
                    .ok_or_else(|| format!("unknown tokenizer family {family:?}"))?;
                let chat = spec.chat.expect("a template family has a chat spec");
                // A family with one flavor needs no label to name it.
                match flavor {
                    Some(label) => chat.flavor_labelled(label),
                    None => (chat.flavors.len() == 1).then(|| chat.default_flavor()),
                }
                .map(|chosen| Flavored::Template(Registered(spec), chosen.label))
            }
        }
        .ok_or_else(|| format!("tokenizer family {family:?} has no flavor {flavor:?}"))
    }

    /// The flavor `model`'s name picks.
    fn detect(model: &str) -> Self {
        Self::of(Family::detect(model), model)
    }

    /// `family` at the flavor `model`'s name picks.
    fn of(family: Family, model: &str) -> Self {
        match family {
            Family::KimiK2 => Flavored::KimiK2,
            Family::KimiK25 => Flavored::KimiK25(KimiK25Flavor::detect(model)),
            Family::KimiK27 => Flavored::KimiK27,
            Family::KimiK3 => Flavored::KimiK3,
            Family::DeepSeekV3 => Flavored::DeepSeekV3(DeepSeekFlavor::detect(model)),
            Family::DeepSeekV4 => Flavored::DeepSeekV4,
            Family::DeepSeekV41 => Flavored::DeepSeekV41,
            family @ (Family::Gemma4
            | Family::Qwen35
            | Family::Glm5
            | Family::Hy4
            | Family::Hy4Vl
            | Family::Registered(_)) => {
                let spec = family.spec().expect("a template-framed family has a spec");
                let chat = spec.chat.expect("a template family has a chat spec");
                Flavored::Template(Registered(spec), chat.flavor(model).label)
            }
            Family::Nemotron35Lightning => Flavored::Nemotron35Lightning,
            Family::MistralLarge4 => Flavored::MistralLarge4,
            Family::Llama3 => Flavored::Llama3(Llama3Flavor::detect(model)),
            Family::MimoV2 => Flavored::MimoV2,
            Family::MuseSpark => Flavored::MuseSpark,
            Family::Universal => Flavored::Universal,
        }
    }

    fn family(self) -> Family {
        match self {
            Flavored::KimiK2 => Family::KimiK2,
            Flavored::KimiK25(_) => Family::KimiK25,
            Flavored::KimiK27 => Family::KimiK27,
            Flavored::KimiK3 => Family::KimiK3,
            Flavored::DeepSeekV3(_) => Family::DeepSeekV3,
            Flavored::DeepSeekV4 => Family::DeepSeekV4,
            Flavored::DeepSeekV41 => Family::DeepSeekV41,
            Flavored::Template(Registered(spec), _) => Family::of_spec(spec),
            Flavored::Nemotron35Lightning => Family::Nemotron35Lightning,
            Flavored::MistralLarge4 => Family::MistralLarge4,
            Flavored::Llama3(_) => Family::Llama3,
            Flavored::MimoV2 => Family::MimoV2,
            Flavored::MuseSpark => Family::MuseSpark,
            Flavored::Universal => Family::Universal,
        }
    }

    /// The spec whose tables this flavor encodes with: for DeepSeek, its
    /// flavor's, where [`Family::spec`] answers V3's.
    fn spec(self) -> Option<&'static FamilySpec> {
        match self {
            Flavored::DeepSeekV3(flavor) => Some(flavor.spec()),
            other => other.family().spec(),
        }
    }

    /// The spec and label of the chat template this flavor renders, for every
    /// family framed by one; `None` for one that builds its prompts in code,
    /// and for Universal, which renders whatever the checkpoint ships.
    fn template(self) -> Option<(&'static FamilySpec, &'static str)> {
        use tokenizer_core::families::{
            llama3::LLAMA3, mimo_v2::MIMO_V2, mistral_large4::MISTRAL_LARGE4,
            muse_spark::MUSE_SPARK, nemotron_35_lightning::NEMOTRON_35_LIGHTNING,
        };
        Some(match self {
            Flavored::Template(Registered(spec), label) => (spec, label),
            Flavored::Nemotron35Lightning => {
                (&NEMOTRON_35_LIGHTNING, crate::nemotron_35_lightning::LABEL)
            }
            Flavored::MistralLarge4 => (&MISTRAL_LARGE4, crate::mistral_large4::LABEL),
            Flavored::Llama3(flavor) => (&LLAMA3, flavor.label()),
            Flavored::MimoV2 => (&MIMO_V2, crate::mimo_v2::LABEL),
            Flavored::MuseSpark => (&MUSE_SPARK, crate::muse_spark::LABEL),
            _ => return None,
        })
    }

    /// How `theirs`, the checkpoint's chat template, differs from the one this
    /// flavor was written against, when the family defers to Universal on a
    /// difference or cannot render another template. A registered family
    /// whose descriptor carries its template compares the prompts the two
    /// render; a built-in one knows its template only by its sha256.
    fn template_divergence(self, model: &str, theirs: &str) -> Option<String> {
        let (spec, label) = self.template()?;
        let known = spec.template_spec(label);
        if known.matches(theirs) {
            return None;
        }
        let defers = spec.chat.is_some_and(|chat| chat.defers_on_divergence);
        if known.source.is_some() {
            return defers
                .then(|| crate::template::template_divergence(spec, theirs, model))
                .flatten();
        }
        (defers || !self.renders()).then(|| {
            format!(
                "the checkpoint's chat template (sha256 {}) is not the one the {} fast path was \
                 written against (sha256 {})",
                tokenizer_core::families::spec::sha256_hex(theirs.as_bytes()),
                spec.name,
                known.sha256
            )
        })
    }

    /// Whether this family refuses to build without the artifact's default
    /// template: every one that renders the checkpoint's, and every built-in
    /// one framed by a template at all, since the library carries none.
    fn needs_template(self) -> bool {
        self.template().is_some_and(|(spec, label)| {
            self.renders() || spec.template_spec(label).source.is_none()
        })
    }
}

/// A tokenizer as a pipeline artifact names it: a family at one of its flavors,
/// the checkpoint's chat templates, and for Universal its tokenizer files.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ArtifactTokenizer {
    /// `None` when the artifact names no family, so the model's name picks it.
    flavored: Option<Flavored>,
    template: Option<String>,
    tool_use: Option<String>,
    tokenizer_json: Option<PathBuf>,
    tokenizer_config: Option<PathBuf>,
    tables: Option<PathBuf>,
    tables_hashed: bool,
    /// The checkpoint's repo id, which names the tokenizer where the request's
    /// model name otherwise would: a missing family's pick, and Universal's
    /// reasoning contract. `None` leaves those to the request's name.
    checkpoint: Option<String>,
}

impl ArtifactTokenizer {
    /// `family` at `flavor`, or the one a model's name picks when `family` is `None`,
    /// rendering `template`; Universal also takes its `tool_use` template and files.
    ///
    /// # Errors
    ///
    /// A family or flavor no tokenizer here builds, or a template or file the
    /// family needs and was not given.
    pub fn new(
        family: Option<&str>,
        flavor: Option<&str>,
        template: Option<String>,
        tool_use: Option<String>,
        tokenizer_json: Option<PathBuf>,
        tokenizer_config: Option<PathBuf>,
    ) -> Result<Self, String> {
        let Some(family) = family else {
            if flavor.is_some() {
                return Err(format!("tokenizer flavor {flavor:?} names no family"));
            }
            return Ok(ArtifactTokenizer {
                flavored: None,
                template,
                tool_use,
                tokenizer_json,
                tokenizer_config,
                tables: None,
                tables_hashed: false,
                checkpoint: None,
            });
        };
        let flavored = Flavored::parse(family, flavor)?;
        if flavored.needs_template() && template.is_none() {
            return Err(format!(
                "tokenizer family {family:?} renders a chat template, and the artifact has no default one"
            ));
        }
        if flavored == Flavored::Universal && tokenizer_json.is_none() {
            return Err("the universal tokenizer needs the checkpoint's tokenizer.json".to_owned());
        }
        Ok(ArtifactTokenizer {
            flavored: Some(flavored),
            template,
            tool_use,
            tokenizer_json,
            tokenizer_config,
            tables: None,
            tables_hashed: false,
            checkpoint: None,
        })
    }

    /// The same tokenizer, named by the checkpoint's repo id where the
    /// request's model name would otherwise pick: a missing family's, and
    /// Universal's reasoning contract. `None` keeps the request's name.
    #[must_use]
    pub fn with_checkpoint(mut self, checkpoint: Option<String>) -> Self {
        self.checkpoint = checkpoint;
        self
    }

    /// The checkpoint's repo id this tokenizer is named by, or `None` when
    /// the request's model name picks.
    #[must_use]
    pub fn checkpoint(&self) -> Option<&str> {
        self.checkpoint.as_deref()
    }

    /// The same tokenizer, reading its family's tables from the blob file at
    /// `tables`, as `max export` compiles it from the checkpoint.
    #[must_use]
    pub fn with_tables(mut self, tables: Option<PathBuf>) -> Self {
        self.tables = tables;
        self.tables_hashed = false;
        self
    }

    /// [`with_tables`](Self::with_tables), for a tables file whose sha256 the
    /// caller already checked against the artifact's `metadata.json`, so the
    /// install skips its own check of every byte.
    #[must_use]
    pub fn with_hashed_tables(mut self, tables: Option<PathBuf>) -> Self {
        self.tables = tables;
        self.tables_hashed = true;
        self
    }

    /// Whether [`Self::build`] reads its `model`: a missing family is picked by
    /// it, and Universal reads the reasoning contract a checkpoint name
    /// declares. A recorded checkpoint name answers both, so the request's
    /// name is free to be anything.
    #[must_use]
    pub fn reads_model(&self) -> bool {
        self.checkpoint.is_none()
            && self
                .flavored
                .is_none_or(|flavored| flavored == Flavored::Universal)
    }

    /// The roles beyond the standard set the named family renders, or `None`
    /// when a missing family leaves a name to pick them: the checkpoint's
    /// where it records one, the request's model name otherwise.
    #[must_use]
    pub fn extra_roles(&self) -> Option<&'static [&'static str]> {
        let family = self
            .flavored
            .or_else(|| self.checkpoint.as_deref().map(Flavored::detect))?
            .family();
        Some(family.spec().map_or(&[], |spec| spec.extra_roles))
    }

    /// One instance of this tokenizer for `model`; see [`Self::reads_model`].
    ///
    /// Where a name picks anything — a missing family, and Universal's
    /// reasoning contract — the recorded checkpoint name picks, so the
    /// request's name changes nothing about the build.
    ///
    /// # Errors
    ///
    /// A template or file the family needs and the artifact lacks, a template the
    /// family's own processing refuses, or a Universal failure.
    pub fn build(&self, model: &str, cfg: Config) -> Result<FamilyTokenizer, String> {
        let named = self.checkpoint.as_deref().unwrap_or(model);
        let flavored = self.flavored.unwrap_or_else(|| Flavored::detect(named));
        let template = self.template_for(named, flavored)?;
        if let Some(tables) = &self.tables {
            let spec = flavored
                .spec()
                .ok_or_else(|| format!("{named} reads its checkpoint's tokenizer, not tables"))?;
            spec.install_file(tables, self.tables_hashed)
                .map_err(|e| format!("{named}: {e}"))?;
        }
        let flavored = match flavored.spec() {
            Some(spec) if !spec.has_tables() => self.without_tables(named, spec)?,
            _ => flavored,
        };
        if flavored != Flavored::Universal {
            return build(flavored, template.as_deref(), cfg);
        }
        match &self.tokenizer_json {
            Some(tokenizer_json) => Universal::from_files(
                named,
                tokenizer_json,
                self.tokenizer_config.as_deref(),
                self.template.as_deref().unwrap_or_default(),
                self.tool_use.as_deref(),
                cfg,
            ),
            None => Universal::new(named, cfg),
        }
        .map(FamilyTokenizer::Universal)
        .map_err(|e| e.to_string())
    }

    /// The template `flavored` renders from this artifact: the artifact's own
    /// for a family that renders the checkpoint's, else the artifact's only
    /// when it is the template the family was written against, byte for byte.
    /// Export writes such a family's template unpatched, so the artifact holds
    /// the checkpoint's bytes.
    fn template_for(
        &self,
        model: &str,
        flavored: Flavored,
    ) -> Result<Option<Cow<'_, str>>, String> {
        let artifact = self.template.as_deref();
        if flavored.renders() || flavored.template().is_none() {
            return match artifact {
                None if flavored.needs_template() => Err(format!(
                    "{model} renders a chat template, and the artifact has no default one"
                )),
                artifact => Ok(artifact.map(Cow::Borrowed)),
            };
        }
        served_template(flavored, artifact.map(str::to_owned)).map_err(|theirs| {
            let (spec, label) = flavored.template().expect("only a template is refused");
            let expected = spec.template_spec(label).sha256;
            match theirs {
                Some(sha256) => format!(
                    "{model}: the artifact's chat template (sha256 {sha256}) is not the one the \
                     {} fast path renders (sha256 {expected}); export the checkpoint whose \
                     template it is, or serve it through the universal tokenizer",
                    spec.name
                ),
                None => {
                    format!("{model} renders a chat template, and the artifact has no default one")
                }
            }
        })
    }
}

impl ArtifactTokenizer {
    /// The family to build when `spec` has no tables: the same one, with
    /// tables compiled from the directory of the artifact's `tokenizer.json`,
    /// else Universal over the checkpoint's own files.
    fn without_tables(&self, named: &str, spec: &'static FamilySpec) -> Result<Flavored, String> {
        let flavored = self.flavored.unwrap_or_else(|| Flavored::detect(named));
        let Some(dir) = (self.tokenizer_json.as_deref()).and_then(Path::parent) else {
            return Err(format!(
                "{named}: the {} tokenizer has no tables, and the artifact names no checkpoint \
                 files to compile them from; export it again with a MAX that ships the fast \
                 tokenizer",
                spec.name
            ));
        };
        match resolve_spec_tables(named, spec, dir)
            .and_then(|path| spec.install_file(&path, false).map_err(|e| e.to_string()))
        {
            Ok(()) => Ok(flavored),
            Err(_) => Ok(Flavored::Universal),
        }
    }
}

/// The tables for the tokenizer an artifact's `family` and `flavor` name (or
/// `model`'s name, when `family` is `None`), compiled from the checkpoint's
/// tokenizer `files`, each named as in the checkpoint. `None` for Universal,
/// which reads the checkpoint's own files at load.
///
/// # Errors
///
/// A family or flavor no tokenizer here builds, a file the family's recipe
/// needs and `files` lacks, or tables that do not fit the family.
pub fn compile_tables(
    model: &str,
    family: Option<&str>,
    flavor: Option<&str>,
    files: impl IntoIterator<Item = (String, PathBuf)>,
) -> Result<Option<Vec<u8>>, String> {
    let Some(spec) = tables_spec(model, family, flavor)? else {
        return Ok(None);
    };
    let files = files
        .into_iter()
        .fold(CheckpointFiles::default(), |files, (name, path)| {
            files.with(name, path)
        });
    tables::compile(spec, &files)
        .map(Some)
        .map_err(|e| e.to_string())
}

/// Install the tables file at `path` for the tokenizer `family` and `flavor`
/// name (or `model`'s name, when `family` is `None`), so every tokenizer this
/// process builds for it reads them. `false` for Universal, which has none.
/// `hashed` says the caller already checked the file's sha256 against an
/// artifact's `metadata.json`, so the install skips its check of every byte.
///
/// # Errors
///
/// A family or flavor no tokenizer here builds, or tables that do not fit the
/// family or differ from tables it already serves.
pub fn install_tables(
    model: &str,
    family: Option<&str>,
    flavor: Option<&str>,
    path: &Path,
    hashed: bool,
) -> Result<bool, String> {
    let Some(spec) = tables_spec(model, family, flavor)? else {
        return Ok(false);
    };
    spec.install_file(path, hashed)
        .map(|()| true)
        .map_err(|e| format!("{model}: {e}"))
}

/// Whether the tokenizer `model`'s name picks already serves tables installed
/// from a file. `true` for Universal, which needs none.
#[must_use]
pub fn has_installed_tables(model: &str) -> bool {
    Flavored::detect(model)
        .spec()
        .is_none_or(FamilySpec::has_installed_tables)
}

/// The environment variable naming the directory `max serve` caches exported
/// artifacts in, under which compiled tables are cached too.
pub const ARTIFACT_CACHE_ENV: &str = "MAX_SERVE_ARTIFACT_CACHE_DIR";

/// The tables for the tokenizer `family` and `flavor` name (or `model`'s
/// name, when `family` is `None`), compiled from the tokenizer files in
/// `checkpoint_dir` and cached, for a caller with no artifact. `None` for
/// Universal.
///
/// The cache is `$MAX_SERVE_ARTIFACT_CACHE_DIR/tokenizer`, else
/// `~/.cache/modular/artifacts/tokenizer`. A file is named by its family, the
/// sha256 of the files it was compiled from and the blob format version, so a
/// changed checkpoint or format compiles anew. It is written once and renamed
/// into place, so concurrent callers never read a partial file.
///
/// # Errors
///
/// A family or flavor no tokenizer here builds, a file the recipe needs and
/// `checkpoint_dir` lacks, tables that do not fit the family, or no cache
/// directory that can be written.
pub fn resolve_tables(
    model: &str,
    family: Option<&str>,
    flavor: Option<&str>,
    checkpoint_dir: &Path,
) -> Result<Option<PathBuf>, String> {
    let Some(spec) = tables_spec(model, family, flavor)? else {
        return Ok(None);
    };
    resolve_spec_tables(model, spec, checkpoint_dir).map(Some)
}

/// Install the tables compiled from `checkpoint_dir`'s tokenizer files, from
/// the cache when an earlier process compiled them, for the family `model`'s
/// name picks, when it has none yet. `true` when the family has tables after
/// the call; `false` for Universal. A caller that knows a model only by name
/// calls this before [`for_model`], which otherwise routes a family without
/// tables to Universal.
///
/// # Errors
///
/// As [`resolve_tables`], and tables that differ from ones already installed.
pub fn install_checkpoint_tables(model: &str, checkpoint_dir: &Path) -> Result<bool, String> {
    let Some(spec) = Flavored::detect(model).spec() else {
        return Ok(false);
    };
    install_spec_tables(model, spec, checkpoint_dir)?;
    Ok(true)
}

/// Install `spec`'s tables compiled from `checkpoint_dir`'s tokenizer files,
/// as [`install_checkpoint_tables`] does, for a caller that knows the family
/// rather than the model. `model` only names the model in errors.
///
/// # Errors
///
/// As [`install_checkpoint_tables`].
pub fn install_spec_tables(
    model: &str,
    spec: &'static FamilySpec,
    checkpoint_dir: &Path,
) -> Result<(), String> {
    if !spec.has_tables() {
        let path = resolve_spec_tables(model, spec, checkpoint_dir)?;
        spec.install_file(&path, false)
            .map_err(|e| format!("{model}: {e}"))?;
    }
    Ok(())
}

fn resolve_spec_tables(
    model: &str,
    spec: &'static FamilySpec,
    checkpoint_dir: &Path,
) -> Result<PathBuf, String> {
    let mut names = spec.artifact.recipe.files();
    names.sort_unstable();
    names.dedup();
    let mut source = Sha256::new();
    for name in &names {
        let path = checkpoint_dir.join(name);
        let bytes = std::fs::read(&path).map_err(|e| {
            format!(
                "{}: the tables for {model} need {name}: {e}",
                checkpoint_dir.display()
            )
        })?;
        source.update(name.as_bytes());
        source.update((bytes.len() as u64).to_le_bytes());
        source.update(&bytes);
    }
    let digest: String = source
        .finalize()
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect();
    let dir = tables_cache_dir()
        .ok_or_else(|| format!("no tables cache directory: set {ARTIFACT_CACHE_ENV} or HOME"))?;
    let cached = dir.join(format!(
        "{}-{digest}-v{}.blob",
        spec.name,
        tables::FORMAT_VERSION
    ));
    if cached.is_file() {
        return Ok(cached);
    }
    let tables = tables::compile(spec, &CheckpointFiles::in_dir(checkpoint_dir))
        .map_err(|e| e.to_string())?;
    std::fs::create_dir_all(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let partial = dir.join(format!(
        ".{}.{}.tmp",
        cached
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("tables"),
        std::process::id()
    ));
    std::fs::write(&partial, &tables)
        .and_then(|()| std::fs::rename(&partial, &cached))
        .map_err(|e| {
            let _ = std::fs::remove_file(&partial);
            format!("{}: {e}", cached.display())
        })?;
    Ok(cached)
}

fn tables_cache_dir() -> Option<PathBuf> {
    let root = std::env::var_os(ARTIFACT_CACHE_ENV)
        .filter(|root| !root.is_empty())
        .map(PathBuf::from)
        .or_else(|| std::env::home_dir().map(|home| home.join(".cache/modular/artifacts")))?;
    Some(root.join("tokenizer"))
}

fn tables_spec(
    model: &str,
    family: Option<&str>,
    flavor: Option<&str>,
) -> Result<Option<&'static FamilySpec>, String> {
    let flavored = match family {
        Some(family) => Flavored::parse(family, flavor)?,
        None if flavor.is_some() => {
            return Err(format!("tokenizer flavor {flavor:?} names no family"));
        }
        None => Flavored::detect(model),
    };
    Ok(flavored.spec())
}

/// Resolves a special-token *string* to its id for `model`, or `None` if the
/// family has no such token. This lets a caller read the ids (e.g. gemma4's
/// image / begin- / end-of-image markers) from the family's special-token
/// table rather than duplicating them as literals at the call site. `model`
/// selects the family only. A family with no such token, a family without
/// tables (see [`install_checkpoint_tables`]), and a name with no family all
/// answer `None`.
#[must_use]
pub fn special_token_id(model: &str, token: &str) -> Option<u32> {
    Family::detect(model)
        .spec()
        .filter(|spec| spec.has_tables())?
        .load()
        .special_tokens()
        .and_then(|specials| specials.get(token).copied())
}

/// A model's vocabulary as a flat byte table, without building its tokenizer.
/// Only a family with tables installed can answer from a name alone; a
/// checkpoint's own vocabulary needs its files, so a loaded tokenizer answers
/// for more models than this does (see [`FamilyTokenizer::vocabulary`]).
#[must_use]
pub fn vocabulary_for(model: &str) -> Option<&'static tokenizer_core::Vocabulary> {
    Family::detect(model).vocabulary()
}

/// Drive the streaming [`IncrementalDecoder`](tokenizer_core::incremental::IncrementalDecoder)
/// over any family. Each variant delegates to the same underlying tokenizer
/// its `decode_raw` uses (K2 and K2.5 share the Kimi BPE). `skip_special_tokens`
/// is caller-controlled here — the orchestrator decides per stream — rather
/// than fixed to the per-family whole-sequence default.
impl tokenizer_core::incremental::StreamDecode for FamilyTokenizer {
    fn decode_result(
        &self,
        tokens: &[u32],
        skip_special_tokens: bool,
    ) -> tokenizer_core::DecodeResult {
        dispatch_family!(self, enc => enc.decode_result(tokens, skip_special_tokens))
    }
}

#[cfg(test)]
mod tests {

    use super::*;

    #[test]
    fn special_token_id_resolves_gemma4_image_markers() {
        // The gemma4 image span markers, read from the family's built-in tokenizer.
        // Pins the ids the multimodal router folds into its routing span:
        // begin `<|image>`, placeholder `<|image|>`, end `<image|>`.
        assert_eq!(special_token_id("gemma-4", "<|image|>"), Some(258880));
        assert_eq!(special_token_id("gemma-4", "<|image>"), Some(255999));
        assert_eq!(special_token_id("gemma-4", "<image|>"), Some(258882));
        // Unknown token, and a family with no image-marker scheme, both None.
        assert_eq!(special_token_id("gemma-4", "<|nope|>"), None);
        assert_eq!(special_token_id("kimi-k2", "<|image|>"), None);
    }

    /// Pinned to transformers 5.2's `encode(text)`: only Llama 3's post-processor
    /// adds a BOS, and none adds an EOS. Muse Spark shares Llama 4's specials but
    /// adds nothing.
    #[test]
    fn a_prompt_gets_the_bos_its_post_processor_adds() {
        let prompt = |model: &str, text: &str| {
            let tokenizer = for_model(model, Config::default(), BuildMode::RequireOptimized)
                .expect("fast path builds");
            (
                tokenizer.encode_prompt(text).expect("encodes"),
                tokenizer.encode_text(text).expect("encodes"),
            )
        };
        assert_eq!(
            prompt("meta-llama/Llama-3.1-8B-Instruct", "hello world").0,
            [128_000, 15_339, 1_917]
        );
        assert_eq!(prompt("meta-llama/Llama-3.1-8B-Instruct", "").0, [128_000]);
        for model in [
            "meta-models/Muse-Spark-Open-816B-A42B-NVFP4",
            "kimi-k2",
            "deepseek-ai/DeepSeek-V3",
            "google/gemma-4-31B-it",
            "Qwen/Qwen3.8-27B",
            "zai-org/GLM-5.3",
            "deepseek-ai/DeepSeek-V4.1-Flash",
            "mistral-large4",
        ] {
            let (prompt, text) = prompt(model, "hello world");
            assert_eq!(prompt, text, "{model}");
        }
    }

    /// OpenAI's nested tool-call shape reaches the borrowed view, and a
    /// message without a role is the request's fault.
    #[test]
    fn an_openai_chat_encodes_as_its_raw_messages() {
        let messages = serde_json::json!([
            {"role": "user", "content": "weather?"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "call_0",
             "type": "function", "function": {"name": "lookup", "arguments": "{\"q\": 1}"}}]},
            {"role": "tool", "content": "sunny", "tool_call_id": "call_0"},
        ]);
        let messages = messages.as_array().unwrap();
        let raw = crate::raw::openai_messages(messages).unwrap();
        assert_eq!(raw[1].tool_calls[0].name, Some("lookup"));
        assert_eq!(raw[1].tool_calls[0].args, Some("{\"q\": 1}"));
        assert_eq!(raw[2].tool_call_id, Some("call_0"));
        let mut tokenizer =
            for_model("kimi-k2", Config::default(), BuildMode::RequireOptimized).unwrap();
        let want = tokenizer
            .encode_chat(&raw, None, true, None)
            .unwrap()
            .to_vec();
        assert_eq!(
            tokenizer.encode_openai_chat(messages, None, true, None),
            Ok(want)
        );
        assert_eq!(
            tokenizer.encode_openai_chat(&[serde_json::json!({"content": "hi"})], None, true, None),
            Err(ChatEncodeError::Malformed(
                "a message needs a string 'role'".to_owned()
            ))
        );
    }

    /// A verified checkpoint is one no fast path takes, named exactly.
    #[test]
    fn verified_universal_checkpoints_route_to_universal() {
        for model in VERIFIED_UNIVERSAL {
            assert_eq!(Family::detect(model), Family::Universal, "{model}");
            assert!(universal_verified(model), "{model}");
        }
        assert!(universal_verified("liquidai/lfm3-1.7b"));
        assert!(!universal_verified("LiquidAI/LFM3-1.7B-Instruct"));
        assert!(!universal_verified("HuggingFaceTB/SmolLM2-135M-Instruct"));
    }

    #[test]
    fn family_name_reports_the_backing_fast_path() {
        let name = |m: &str| {
            for_model(m, Config::default(), BuildMode::Auto)
                .expect("fast path builds")
                .family_name()
        };
        assert_eq!(name("kimi-k2"), "kimi-k2");
        assert_eq!(name("kimi-k2.5"), "kimi-k2.5");
        // K2.6 shares K2.5's tokenizer and framing, so it reports the K2.5 fast
        // path; only its template flavor differs.
        assert_eq!(name("kimi-k2.6"), "kimi-k2.5");
        // K2.7-Code has its own framing and family id.
        assert_eq!(name("kimi-k2.7-code"), "kimi-k2.7");
        assert_eq!(name("deepseek-ai/DeepSeek-V3"), "deepseek-v3");
        assert_eq!(name("gemma-4"), "gemma4");
        assert_eq!(name("meta-llama/Llama-3.1-8B-Instruct"), "llama3");
    }

    #[test]
    fn detect_kimi_k25_canonical_spellings() {
        assert_eq!(Family::detect("kimi-k25"), Family::KimiK25);
        assert_eq!(Family::detect("kimi-k2.5"), Family::KimiK25);
        assert_eq!(Family::detect("kimi-k2-5"), Family::KimiK25);
        assert_eq!(Family::detect("Kimi-K25-Instruct"), Family::KimiK25);
        assert_eq!(
            Family::detect("moonshotai/Kimi-K2.5-Thinking"),
            Family::KimiK25
        );
    }

    #[test]
    fn detect_kimi_k26_routes_to_k25() {
        // K2.6 reuses K2.5's tokenizer, so it must not fall to plain K2 on the
        // bare `k2` token (DISTINF-150).
        assert_eq!(Family::detect("kimi-k26"), Family::KimiK25);
        assert_eq!(Family::detect("kimi-k2.6"), Family::KimiK25);
        assert_eq!(Family::detect("kimi-k2-6"), Family::KimiK25);
        assert_eq!(Family::detect("Kimi-K26-Instruct"), Family::KimiK25);
        assert_eq!(Family::detect("moonshotai/Kimi-K2.6"), Family::KimiK25);
        assert_eq!(Family::detect("nvidia/Kimi-K2.6-NVFP4"), Family::KimiK25);
        assert_ne!(Family::detect("kimi-k2.6"), Family::KimiK2);
    }

    #[test]
    fn detect_kimi_k27_routes_to_own_family() {
        // K2.7-Code shares K2.5's vocab but has its own framing, so it is its own
        // family — not K2.5, and not plain K2 via the bare `k2` token.
        assert_eq!(Family::detect("kimi-k27"), Family::KimiK27);
        assert_eq!(Family::detect("kimi-k2.7"), Family::KimiK27);
        assert_eq!(Family::detect("kimi-k2-7"), Family::KimiK27);
        assert_eq!(Family::detect("moonshotai/Kimi-K2.7-Code"), Family::KimiK27);
        assert_eq!(Family::detect("moonshotai/kimi-k2.7-code"), Family::KimiK27);
        assert_ne!(Family::detect("kimi-k2.7-code"), Family::KimiK2);
        assert_ne!(Family::detect("kimi-k2.7-code"), Family::KimiK25);
    }

    #[test]
    fn detect_kimi_k2_requires_k2_token() {
        assert_eq!(Family::detect("kimi-k2"), Family::KimiK2);
        assert_eq!(
            Family::detect("moonshotai/Kimi-K2-Instruct"),
            Family::KimiK2
        );
        // Bare "kimi" with no version token falls back to Universal.
        assert_eq!(Family::detect("kimi-foundation"), Family::Universal);
    }

    #[test]
    fn detect_k25_substring_does_not_leak_into_longer_names() {
        assert_eq!(Family::detect("kimi-experimental-k2500"), Family::Universal);
        assert_eq!(Family::detect("kimi-fork-k25abc"), Family::Universal);
        assert_eq!(Family::detect("kimi-experimental-k2600"), Family::Universal);
        assert_eq!(Family::detect("kimi-fork-k26abc"), Family::Universal);
        assert_eq!(Family::detect("kimi-experimental-k2700"), Family::Universal);
        assert_eq!(Family::detect("kimi-fork-k27abc"), Family::Universal);
    }

    #[test]
    fn detect_gemma_variants() {
        assert_eq!(Family::detect("gemma-4"), Family::Gemma4);
        assert_eq!(Family::detect("gemma4"), Family::Gemma4);
        assert_eq!(Family::detect("google/gemma-4-27b-it"), Family::Gemma4);
        assert_eq!(Family::detect("gemma-3-27b-it"), Family::Universal);
        assert_eq!(Family::detect("gemma4xyz"), Family::Universal);
    }

    #[test]
    fn detect_deepseek() {
        assert_eq!(Family::detect("deepseek-r1"), Family::DeepSeekV3);
        assert_eq!(Family::detect("DeepSeek-V3"), Family::DeepSeekV3);
        assert_eq!(
            Family::detect("deepseek-ai/DeepSeek-V3.1"),
            Family::DeepSeekV3
        );
        assert_eq!(
            Family::detect("deepseek-ai/DeepSeek-V3.2-Exp"),
            Family::DeepSeekV3
        );
        assert_eq!(Family::detect("deepseekoid-fork"), Family::Universal);
    }

    #[test]
    fn detect_kimi_k3_spellings_including_the_fixtures() {
        for name in [
            "kimi-k3",
            "kimi_k3",
            "moonshotai/Kimi-K3",
            "Kimi-K3-Instruct",
            "nvidia/Kimi-K3-NVFP4",
            "Kimi-K3-mini",
            "Kimi-K3-mini-128e",
            "Kimi_K3_mini",
            "moonshotai/Kimi-K3-mini",
            "kimi-k3-mini/snapshot-abc",
            // Glued spellings, which the `kimi` token gate alone would miss.
            "kimi3-tiny-0.4b",
            "moonshotai/Kimi3-0.40B",
            "KimiK3-mini",
            "kimik3",
        ] {
            assert_eq!(Family::detect(name), Family::KimiK3, "{name}");
        }
        // A glued suffix stays unmatched: catching `k3mini` means prefix-matching
        // `k3`, which is also how `k300` starts. These fail loudly in Universal
        // rather than risk a misroute, so a rename must keep `k3` delimited.
        for name in ["Kimi-K3mini", "kimi-k3mini"] {
            assert_eq!(Family::detect(name), Family::Universal, "{name}");
        }
        // A bare `k3` with no `kimi` token stays Universal rather than inherit
        // XTML framing.
        for name in ["K3-mini", "K3-tiny-0.4B", "k3"] {
            assert_eq!(Family::detect(name), Family::Universal, "{name}");
        }
        // A longer token that merely starts with `k3` must not leak in.
        assert_eq!(Family::detect("kimi-experimental-k300"), Family::Universal);
        assert_eq!(Family::detect("kimi3000-fork"), Family::Universal);
        assert_eq!(Family::detect("kimi-k2.5"), Family::KimiK25);
        assert_eq!(
            for_model("moonshotai/Kimi-K3", Config::default(), BuildMode::Auto)
                .expect("K3 builds")
                .family_name(),
            "kimi-k3"
        );
    }

    /// A family that builds its prompts in code never reads the checkpoint's
    /// template; every other one serves the checkpoint's own.
    #[test]
    fn only_a_template_framed_family_consults_the_checkpoint_template() {
        let names = [
            "kimi-k2",
            "kimi-k2.5",
            "kimi-k2.7-code",
            "kimik3",
            "deepseek-ai/DeepSeek-V3",
        ];
        for name in names {
            for mode in [BuildMode::Auto, BuildMode::RequireOptimized] {
                let lookup = |_: &str| -> Option<String> {
                    panic!("{name} asked for a template under {mode:?}");
                };
                let decided = route_with(name, mode, &lookup, &|_, _| None).expect("routes");
                assert_eq!(decided.family, Family::detect(name), "{name}");
                let built = for_model(name, Config::default(), mode).expect("builds");
                assert_ne!(built.family_name(), "universal", "{name}");
            }
        }
    }

    /// The checkpoint's template that hashes to the one a family was written
    /// against keeps the fast path. Another one keeps it only for a family that
    /// renders whatever its checkpoint ships, and none sends every family to
    /// Universal, or is refused when the fast path is required.
    #[test]
    fn the_checkpoint_template_decides_the_route() {
        use BuildMode::{Auto, RequireOptimized};
        let names = [
            "google/gemma-4-27b-it",
            "meta-llama/Llama-3.1-8B-Instruct",
            "meta-llama/Llama-3.2-3B-Instruct",
            "Qwen/Qwen3.5-9B",
            "XiaomiMiMo/MiMo-V2.6-Flash-RL",
            "zai-org/GLM-5.3",
            "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16",
            "mistralai/Mistral-Large-4-1T-A52B",
            "tencent/Hy4-preview",
            "tencent/Hy4-FP8",
            "meta-models/Muse-Spark-Open-816B-A42B-NVFP4",
        ];
        for name in names {
            let flavored = Flavored::detect(name);
            let (spec, label) = flavored.template().expect("a template family");
            let vendored = crate::testing::vendored_template(spec, label);
            let other = format!("{vendored}\n");
            let fast = Family::detect(name);
            for (template, mode, family) in [
                (Some(vendored), Auto, Some(fast)),
                (Some(vendored), RequireOptimized, Some(fast)),
                (None, Auto, Some(Family::Universal)),
                (None, RequireOptimized, None),
                (
                    Some(other.as_str()),
                    Auto,
                    Some(if flavored.renders() {
                        fast
                    } else {
                        Family::Universal
                    }),
                ),
                (
                    Some(other.as_str()),
                    RequireOptimized,
                    flavored.renders().then_some(fast),
                ),
            ] {
                let case = format!("{name} {mode:?} {:?}", template.map(str::len));
                let decided = route_with_template(name, mode, &|_| template.map(str::to_owned));
                assert_eq!(
                    decided.as_ref().ok().map(|route| route.family),
                    family,
                    "{case}"
                );
                let Ok(route) = decided else { continue };
                assert_eq!(
                    route.without_template.is_some(),
                    template.is_none(),
                    "{case}"
                );
                assert_eq!(
                    route.template_divergence.is_some(),
                    template == Some(other.as_str()) && !flavored.renders(),
                    "{case}"
                );
            }
        }
    }

    /// A checkpoint's template that a family renders but whose encoder does
    /// not build with it, from a patch anchor gone or a template that does
    /// not compile, sends `Auto` to Universal and is refused when the fast
    /// path is required.
    #[test]
    fn a_checkpoint_template_that_does_not_build_routes_to_universal() {
        let qwen = "Qwen/Qwen3.5-9B";
        let (spec, label) = Flavored::detect(qwen)
            .template()
            .expect("a template family");
        let unanchored = crate::testing::vendored_template(spec, label).replace(
            "{{- raise_exception('System message must be at the beginning.') }}",
            "",
        );
        for (name, template) in [
            (qwen, unanchored.as_str()),
            ("meta-llama/Llama-3.1-8B-Instruct", "{% if %}"),
        ] {
            let lookup = |_: &str| Some(template.to_owned());
            let route = route_with_template(name, BuildMode::Auto, &lookup).expect("routes");
            assert_eq!(route.family, Family::Universal, "{name}");
            let why = route.template_divergence.expect("a reason");
            assert!(why.contains("cannot render"), "{name}: {why}");
            let error = route_with_template(name, BuildMode::RequireOptimized, &lookup)
                .expect_err("the fast path cannot render it");
            assert!(error.contains("cannot render"), "{name}: {error}");
        }
    }

    /// Only the V3 line shares DeepSeek's vocabulary. Every other checkpoint
    /// under the name ships its own and loads it through Universal, or is a
    /// draft that borrows its target's.
    #[test]
    fn detect_routes_only_the_v3_line_to_deepseek() {
        for name in [
            "deepseek-ai/DeepSeek-V3",
            "deepseek-ai/DeepSeek-V3-0324",
            "modularai/DeepSeek-V3-0324-FP4",
            "deepseek/deepseek-v3-0324",
            "deepseek-chat-v3",
            "deepseek-ai/DeepSeek-V3.1-Terminus",
            "nvidia/deepseek-v3.2-nvfp4",
            "deepseek-v32",
            "accounts/fireworks/models/deepseek-v3p1",
            "deepseek-r1",
            "deepseek-ai/DeepSeek-R1-Zero",
            "modular-s3/nvidia-deepseek-r1-0528-fp4-v2",
            "deepseek-ai/DeepSeek-Prover-V2-671B",
            "deepseek-ai/DeepSeek-Math-V2",
        ] {
            assert_eq!(Family::detect(name), Family::DeepSeekV3, "{name}");
        }
        for name in [
            "deepseek-ai/DeepSeek-R1-0528-Qwen3-8B",
            "deepseek-ai/DeepSeek-V2-Chat",
            "deepseek-ai/DeepSeek-V2-Lite-Chat",
            "deepseek-ai/DeepSeek-V2.5-1210",
            "deepseek-ai/DeepSeek-Coder-V2-Instruct",
            "deepseek-ai/deepseek-coder-6.7b-instruct",
            "deepseek-ai/deepseek-llm-7b-chat",
            "deepseek-ai/DeepSeek-Prover-V1.5-RL",
            "deepseek-ai/DeepSeek-V4-Pro",
            "deepseek-chat",
        ] {
            assert_eq!(Family::detect(name), Family::Universal, "{name}");
        }
        // A speculative-decoding draft for Gemma 4 12B: it ships no tokenizer
        // and has Gemma 4's vocabulary.
        assert_eq!(
            Family::detect("deepseek-ai/dspark_gemma4_12b_block7"),
            Family::Gemma4
        );
    }

    #[test]
    fn detect_deepseek_distill_routes_to_universal() {
        // R1-Distill-* use the Qwen / Llama vocab (152064 / 128256), not the
        // DeepSeek 129280 vocab — the fast path would mis-tokenize them, so
        // they must fall through to the real-tokenizer Universal path.
        assert_eq!(
            Family::detect("deepseek-ai/DeepSeek-R1-Distill-Qwen-32B"),
            Family::Universal
        );
        assert_eq!(
            Family::detect("deepseek-ai/DeepSeek-R1-Distill-Llama-8B"),
            Family::Universal
        );
        assert_eq!(
            Family::detect("DeepSeek-R1-Distill-Qwen-1.5B"),
            Family::Universal
        );
    }

    #[test]
    fn detect_qwen_3_5_plus_and_their_quants() {
        for name in [
            "Qwen/Qwen3.5-9B",
            "Qwen3.6-27B",
            "Qwen3.8-27B",
            "Qwen/Qwen3.8-Flash-Next",
            "Qwen3.8-Flash-Next",
            "RadixArk/Qwen3.8-27B-NVFP4",
            "RadixArk/Qwen3.8-Flash-Next-NVFP4",
            "qwen3.5-9b",
        ] {
            assert_eq!(Family::detect(name), Family::Qwen35, "{name}");
        }
        assert_eq!(
            for_model("Qwen/Qwen3.5-9B", Config::default(), BuildMode::Auto)
                .expect("fast path builds")
                .family_name(),
            "qwen3.5"
        );
    }

    #[test]
    fn the_qwen35_vocabulary_covers_every_id_the_family_can_emit() {
        let vocab = vocabulary_for("Qwen/Qwen3.5-9B").expect("the fast path has a table");
        let tok = for_model("Qwen/Qwen3.5-9B", Config::default(), BuildMode::Auto)
            .expect("fast path builds");
        assert_eq!(vocab.len() as u32, tok.id_upper_bound());
        assert_eq!(vocab.len(), 248_077);

        for name in ["Qwen3.6-27B", "Qwen3.8-27B", "RadixArk/Qwen3.8-27B-NVFP4"] {
            let other = vocabulary_for(name).expect("the fast path has a table");
            assert!(std::ptr::eq(vocab, other), "{name}");
        }

        assert!(vocabulary_for("Qwen/Qwen3-8B").is_none());
    }

    /// Qwen 3 and Qwen 2.5 ship different vocabs, and the R1 distill ships Qwen 2.5's.
    #[test]
    fn detect_qwen_excludes_the_earlier_generations_and_the_deepseek_distill() {
        for name in [
            "deepseek-ai/DeepSeek-R1-Distill-Qwen-32B",
            "Qwen/Qwen3-8B",
            "Qwen/Qwen2.5-7B-Instruct",
            "NousResearch/Hermes-4-Qwen3.5-9B",
        ] {
            assert_eq!(Family::detect(name), Family::Universal, "{name}");
        }
    }

    /// Flash and Pro, whose tokenizers and renders are the same; V2-Flash ships Qwen 3's
    /// added tokens, and the distill is a Qwen 3.5 vocab.
    #[test]
    fn detect_mimo_v26_flash_and_pro_and_their_quants_only() {
        for name in [
            "XiaomiMiMo/MiMo-V2.6-Flash-RL",
            "ProCreations/MiMo-V2.6-Flash-RL-NVFP4",
            "mimo-v2.6-flash",
            "XiaomiMiMo/MiMo-V2.6-Pro-RL",
            "XiaomiMiMo/MiMo-V2.6-Pro-MOPD",
        ] {
            assert_eq!(Family::detect(name), Family::MimoV2, "{name}");
        }
        for name in [
            "XiaomiMiMo/MiMo-V2.6-Pro-Ultraspeed",
            "XiaomiMiMo/MiMo-V2-Flash",
            "XiaomiMiMo/MiMo-V2.6-Distill-Qwen-9B",
            "XiaomiMiMo/MiMo-7B-RL",
        ] {
            assert_eq!(Family::detect(name), Family::Universal, "{name}");
        }
        let tok = for_model(
            "ProCreations/MiMo-V2.6-Flash-RL-NVFP4",
            Config::default(),
            BuildMode::RequireOptimized,
        )
        .expect("fast path builds");
        assert_eq!(tok.family_name(), "mimo-v2");
        assert_eq!(tok.id_upper_bound(), 151_675);
        let vocab = tok.vocabulary().expect("mimo publishes its table");
        assert_eq!(vocab.len(), 151_675);
    }

    /// MiMo-V2.6-Pro's chat template is not Flash's byte for byte, so the fast path renders
    /// Pro's own, built unpinned, and no divergence flags a change to it. Pro's differs from
    /// Flash's by one blank line between `{%- endmacro -%}` and `{%- if tools ... -%}`, which
    /// both trim; this pins that it renders every kind of turn to Flash's ids.
    ///
    /// `testdata/checkpoint_templates/mimo-v2.6-pro.jinja` is `chat_template.jinja` of
    /// `XiaomiMiMo/MiMo-V2.6-Pro-MOPD` at e94b6b4e3b4fb80f7093c87a4c4e26b093dfc66a, which
    /// `XiaomiMiMo/MiMo-V2.6-Pro-RL` at c8cea722e6b03e0358b9e0ae3684b6d9c6fa01e8 ships byte
    /// for byte (sha256 11ea52e156de38a458e6b7720ad45915d65b97d4ec979a09f55e3c9bd1b4d059).
    #[test]
    fn mimo_v26_pro_renders_its_own_template_as_flash_renders_the_vendored_one() {
        use serde_json::{Map as JsonMap, Value as JsonValue, json};

        use crate::chat_message::{FunctionCallInput, Message, ToolCallInput};

        const PRO: &str = include_str!("../testdata/checkpoint_templates/mimo-v2.6-pro.jinja");
        let (spec, label) = Flavored::MimoV2.template().expect("mimo has a template");
        let flash_template = crate::testing::vendored_template(spec, label);
        assert_ne!(
            PRO, flash_template,
            "Pro's template is not Flash's byte for byte"
        );
        assert!(!spec.template_spec(label).matches(PRO));

        let encoder =
            |template: &str| match build(Flavored::MimoV2, Some(template), Config::default()) {
                Ok(FamilyTokenizer::MimoV2(encoder)) => encoder,
                Ok(_) => panic!("built another family"),
                Err(why) => panic!("the MiMo encoder does not build: {why}"),
            };
        let mut flash = encoder(flash_template);
        let mut pro = None;
        for name in [
            "XiaomiMiMo/MiMo-V2.6-Pro-RL",
            "XiaomiMiMo/MiMo-V2.6-Pro-MOPD",
        ] {
            let lookup = |_: &str| Some(PRO.to_owned());
            for mode in [BuildMode::Auto, BuildMode::RequireOptimized] {
                let route = route_with_template(name, mode, &lookup).expect("routes");
                assert_eq!(route.family, Family::MimoV2, "{name} {mode:?}");
                assert_eq!(route.template_divergence, None, "{name} {mode:?}");
                assert_eq!(route.without_template, None, "{name} {mode:?}");
            }
            let served = served_template(Flavored::of(Family::MimoV2, name), Some(PRO.to_owned()))
                .expect("the fast path serves Pro's template")
                .expect("mimo renders a template");
            assert_eq!(served, PRO, "{name} serves the checkpoint's own template");
            pro = Some(encoder(&served));
        }
        let mut pro = pro.expect("built Pro's encoder");

        let weather = json!({
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Current weather for a city.",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}, "days": {"type": "integer"}},
                    "required": ["city"],
                },
            },
        });
        let tools = [weather];
        let call = |city: &str| ToolCallInput {
            id: Some(format!("call_{city}")),
            function: FunctionCallInput {
                name: Some("get_weather".to_owned()),
                arguments: json!({"city": city, "days": 3}),
            },
        };
        let mut calling = Message::new("assistant", "Checking both.");
        calling.reasoning_content = Some("Two cities, two calls.".to_owned());
        calling.tool_calls = Some(vec![call("Paris"), call("Oslo")]);
        let result = |city: &str, text: &str| Message {
            tool_call_id: Some(format!("call_{city}")),
            ..Message::new("tool", text)
        };
        let mut reasoned = Message::new("assistant", "4.");
        reasoned.reasoning_content = Some("2 + 2 = 4".to_owned());
        let mut later = Message::new("assistant", "6.");
        later.reasoning_content = Some("3 + 3 = 6".to_owned());

        let system_turn = vec![
            Message::new("system", "Be brief."),
            Message::new("user", "hi"),
        ];
        let tool_calls = vec![
            Message::new("system", "You forecast weather."),
            Message::new("user", "Weather in Paris and Oslo?"),
            calling,
            result("Paris", "sunny, 21C"),
            result("Oslo", "rain, 9C"),
        ];
        let multi_turn = vec![
            Message::new("user", "2 + 2?"),
            reasoned,
            Message::new("user", "3 + 3?"),
            later,
            Message::new("user", "And 4 + 4?"),
        ];
        let no_thinking = json!({"enable_thinking": false});
        let no_thinking = no_thinking.as_object();
        let mut check = |case: &str,
                         messages: &[Message],
                         tools: Option<&[JsonValue]>,
                         kwargs: Option<&JsonMap<String, JsonValue>>,
                         prompt: bool| {
            let expected = flash
                .encode_messages(messages, tools, prompt, kwargs)
                .expect("Flash's template renders");
            let got = pro
                .encode_messages(messages, tools, prompt, kwargs)
                .expect("Pro's template renders");
            let text = |ids: &[u32]| tokenizer_core::mimo_v2::mimo_v2().decode_with(ids, false);
            assert_eq!(text(&got), text(&expected), "{case}");
            assert_eq!(got, expected, "{case}");
        };
        check("system", &system_turn, None, None, true);
        check("tools", &system_turn[1..], Some(&tools), None, true);
        check("tool calls", &tool_calls, Some(&tools), None, true);
        check(
            "tool calls, no prompt",
            &tool_calls,
            Some(&tools),
            None,
            false,
        );
        check("thinking off", &system_turn, None, no_thinking, true);
        check(
            "tools, thinking off",
            &tool_calls,
            Some(&tools),
            no_thinking,
            true,
        );
        check("multi-turn reasoning", &multi_turn, None, None, true);
    }

    /// Hy4-preview, its FP8 checkpoint and fixtures cut from it; a later Hy4 release
    /// and a model that only mentions Hy4 stay on Universal.
    #[test]
    fn detect_hy4_preview_and_its_fixtures_only() {
        for name in [
            "tencent/Hy4-preview",
            "tencent/Hy4-preview-FP8",
            "hy4-preview",
            "/home/me/hy4/fixtures/hy4-8L-256E-fp8",
        ] {
            assert_eq!(Family::detect(name), Family::Hy4, "{name}");
        }
        for name in [
            "tencent/Hy4.1-preview",
            "tencent/Hy4",
            "someone/my-hy4-finetune",
            "tencent/Hunyuan-A13B-Instruct",
        ] {
            assert_eq!(Family::detect(name), Family::Universal, "{name}");
        }
    }

    /// Hy4-FP8, Hy4-flash and the fixtures cut from them. `tencent/Hy4` ships the same
    /// files but no rule can name a repo exactly; Hy4-base and Hy4-flash-base ship another
    /// template.
    #[test]
    fn detect_hy4_vl_and_its_fixtures_only() {
        for name in [
            "tencent/Hy4-FP8",
            "hy4-fp8",
            "/home/me/fixtures/hy4vl-18L-256E-fp8",
            "hy4vl-4L-64E-fp8",
            "tencent/Hy4-flash",
            "tencent/Hy4-flash-FP8",
        ] {
            assert_eq!(Family::detect(name), Family::Hy4Vl, "{name}");
        }
        for name in [
            "tencent/Hy4",
            "tencent/Hy4-base",
            "tencent/Hy4-flash-base",
            "someone/my-hy4vl",
        ] {
            assert_ne!(Family::detect(name), Family::Hy4Vl, "{name}");
        }
    }

    /// Muse Spark, its quants and fixtures cut from it. Muse Glimmer shares the rows and
    /// merges but not the added tokens or the template.
    #[test]
    fn detect_muse_spark_and_its_fixtures_only() {
        for name in [
            "meta-models/Muse-Spark-Open-816B-A42B-NVFP4",
            "meta-models/Muse-Spark-Open-816B-A42B",
            "modular/Muse-Spark-Open-8L-nvfp4",
            "/home/me/fixtures/muse-spark-open-8L-nvfp4-ep",
        ] {
            assert_eq!(Family::detect(name), Family::MuseSpark, "{name}");
        }
        for name in [
            "meta-models/Muse-Glimmer-30B",
            "modular/Muse-Glimmer-30B-8L",
            "someone/my-muse-spark-finetune",
        ] {
            assert_eq!(Family::detect(name), Family::Universal, "{name}");
        }
        let tok = for_model(
            "meta-models/Muse-Spark-Open-816B-A42B-NVFP4",
            Config::default(),
            BuildMode::RequireOptimized,
        )
        .expect("fast path builds");
        assert_eq!(tok.family_name(), "muse-spark");
        assert_eq!(tok.content_part_separator(), "");
        assert_eq!(tok.id_upper_bound(), 201_818);
        let vocab = tok.vocabulary().expect("muse-spark publishes its table");
        assert_eq!(vocab.len(), 201_818);
    }

    /// 5.3 alone: every other GLM ships this vocab under its own template, and Flash is
    /// another model.
    #[test]
    fn detect_glm53_and_its_quants_only() {
        for name in [
            "zai-org/GLM-5.3",
            "nvidia/GLM-5.3-NVFP4",
            "RadixArk/GLM-5.3-NVFP4",
            "zai-org/GLM-5.3-FP8",
            "glm-5.3",
        ] {
            assert_eq!(Family::detect(name), Family::Glm5, "{name}");
        }
        for name in [
            "zai-org/GLM-5.3-Flash",
            "zai-org/GLM-5.2",
            "nvidia/GLM-5.2-NVFP4",
            "zai-org/GLM-5.1-FP8",
            "zai-org/GLM-4.7",
            "someone/my-glm-5.3-finetune",
        ] {
            assert_eq!(Family::detect(name), Family::Universal, "{name}");
        }
        let tok = for_model(
            "nvidia/GLM-5.3-NVFP4",
            Config::default(),
            BuildMode::RequireOptimized,
        )
        .expect("fast path builds");
        assert_eq!(tok.family_name(), "glm5");
        assert_eq!(tok.id_upper_bound(), 154_856);
        let vocab = tok.vocabulary().expect("glm5 publishes its table");
        assert_eq!(vocab.len(), 154_856);
    }

    #[test]
    fn detect_llama3_official_names() {
        assert_eq!(
            Family::detect("meta-llama/Llama-3.1-8B-Instruct"),
            Family::Llama3
        );
        assert_eq!(
            Family::detect("NousResearch/Meta-Llama-3.1-8B-Instruct"),
            Family::Llama3
        );
        assert_eq!(
            Family::detect("meta-llama/Llama-3.2-1B-Instruct"),
            Family::Llama3
        );
        assert_eq!(
            Family::detect("meta-llama/Llama-3.2-3B-Instruct"),
            Family::Llama3
        );
        assert_eq!(
            Family::detect("unsloth/Llama-3.3-70B-Instruct"),
            Family::Llama3
        );
        assert_eq!(Family::detect("llama-3.1-8b"), Family::Llama3);
    }

    #[test]
    fn detect_llama3_excludes_finetunes_that_reuse_the_name() {
        // Hermes ships its OWN ChatML template on top of the Llama-3.1 vocab; llama
        // is not the leading component, so this must stay on Universal (which
        // already renders it correctly) rather than get Meta's header framing.
        assert_eq!(
            Family::detect("NousResearch/Hermes-3-Llama-3.1-8B"),
            Family::Universal
        );
        assert_eq!(
            Family::detect("cognitivecomputations/dolphin-2.9-llama3-8b"),
            Family::Universal
        );
    }

    #[test]
    fn detect_llama3_excludes_out_of_scope_versions() {
        // 3.0 has a different, tool-less template; Vision/mllama variants are
        // multimodal. Neither has a vendored template here, so both stay Universal.
        assert_eq!(
            Family::detect("meta-llama/Meta-Llama-3-8B-Instruct"),
            Family::Universal
        );
        assert_eq!(
            Family::detect("meta-llama/Llama-3.2-11B-Vision-Instruct"),
            Family::Universal
        );
        assert_eq!(
            Family::detect("meta-llama/Llama-3.2-90B-Vision-Instruct"),
            Family::Universal
        );
    }

    #[test]
    fn stream_decode_over_dispatch_matches_whole() {
        use tokenizer_core::incremental::{IncrementalDecoder, StreamDecode};

        // Drive the incremental decoder over a real family (constructed via
        // dispatch) and assert it reconstructs the whole-sequence decode,
        // including a multi-byte rune spanning token boundaries.
        let tok = for_model("kimi-k2", Config::default(), BuildMode::Auto).expect("kimi-k2 builds");
        let ids = tokenizer_core::kimi_k2().encode("Hello 你好 world", None);

        let whole = tok.decode_result(&ids, true).into_string();
        let mut dec = IncrementalDecoder::new(&[], true);
        let mut out = String::new();
        for &id in &ids {
            out.push_str(&dec.step(&tok, id));
        }
        out.push_str(&dec.finish(&tok));

        assert_eq!(out, whole);
        assert_eq!(out, "Hello 你好 world");
    }

    #[test]
    fn stream_decode_kimi_k25_preserves_think_like_hf() {
        use tokenizer_core::incremental::StreamDecode;

        let tok = for_model("kimi-k2.5", Config::default(), BuildMode::Auto).expect("K2.5 builds");
        let text = StreamDecode::decode_result(&tok, &[163606, 163607], true).into_string();

        // HF (transformers 5.x, MAX Serve's pin) keeps the think markers under
        // skip_special_tokens=true and decodes them as bare literals with no
        // surrounding spaces — verified against the live oracle.
        assert_eq!(text, "<think></think>");
    }

    #[test]
    fn stream_decode_deepseek_preserves_chat_markers_like_hf() {
        use tokenizer_core::incremental::StreamDecode;

        let tok =
            for_model("deepseek-v3", Config::default(), BuildMode::Auto).expect("DeepSeek builds");
        let text = StreamDecode::decode_result(&tok, &[128803, 128804], true).into_string();

        assert_eq!(text, "<｜User｜><｜Assistant｜>");
    }

    #[test]
    fn stream_decode_gemma4_strips_specials_like_hf() {
        use tokenizer_core::incremental::IncrementalDecoder;

        // The Gemma4 streaming arm goes through the shared applicative-engine
        // `Tokenizer`; under skip_special_tokens=true it strips every special
        // (the <|think|> structured-output delimiter and control tokens like
        // <bos>/<eos> alike), matching HF/vLLM, while content survives.
        let tok = for_model("gemma-4", Config::default(), BuildMode::Auto).expect("gemma-4 builds");
        let g = crate::gemma4_tokenizer();
        let bos = g.special_token_id("<bos>").expect("bos");
        let think = g.special_token_id("<|think|>").expect("think");
        let eos = g.special_token_id("<eos>").expect("eos");
        let mut ids = vec![bos, think];
        ids.extend(g.encode("hi", None));
        ids.push(eos);

        let mut dec = IncrementalDecoder::new(&[], true);
        let mut out = String::new();
        for &id in &ids {
            out.push_str(&dec.step(&tok, id));
        }
        out.push_str(&dec.finish(&tok));

        assert!(out.contains("hi"), "content survives: {out:?}");
        assert!(
            !out.contains("<|think|>") && !out.contains("<bos>") && !out.contains("<eos>"),
            "all specials stripped (HF parity): {out:?}"
        );
    }

    #[test]
    fn stream_decode_gemma4_matches_whole() {
        use tokenizer_core::incremental::{IncrementalDecoder, StreamDecode};

        let tok = for_model("gemma-4", Config::default(), BuildMode::Auto).expect("gemma-4 builds");
        let ids = crate::gemma4_tokenizer().encode("Hello  world 你好 café — fin", None);

        let whole = StreamDecode::decode_result(&tok, &ids, true).into_string();
        let mut dec = IncrementalDecoder::new(&[], true);
        let mut out = String::new();
        for &id in &ids {
            out.push_str(&dec.step(&tok, id));
        }
        out.push_str(&dec.finish(&tok));

        assert_eq!(out, whole, "gemma4 incremental decode must match whole");
        assert!(out.contains("你好") && out.contains("café"));
    }

    fn from_artifact(
        family: &str,
        flavor: Option<&str>,
        template: &str,
    ) -> Result<FamilyTokenizer, String> {
        ArtifactTokenizer::new(
            Some(family),
            flavor,
            Some(template.to_owned()),
            None,
            None,
            None,
        )?
        .build("Qwen/Qwen3.8-27B", Config::default())
    }

    fn rendered(tokenizer: &mut FamilyTokenizer) -> String {
        let user = RawMessage {
            role: "user",
            content: Some(crate::raw::RawContent::Text("hi")),
            name: None,
            reasoning_content: None,
            tool_call_id: None,
            tool_calls: vec![],
        };
        let ids = tokenizer
            .encode_chat(&[user], None, true, None)
            .expect("one turn encodes")
            .to_vec();
        String::from_utf8(tokenizer.decode_raw(&ids).expect("decodes")).expect("UTF-8")
    }

    /// Every fast-path `family` and `flavor` a pipeline artifact may name.
    const ARTIFACT_NAMES: [(&str, Option<&str>); 30] = [
        ("kimi-k2", None),
        ("kimi-k2.5", Some("kimi-k2.5")),
        ("kimi-k2.5", Some("kimi-k2.6")),
        ("kimi-k2.7", None),
        ("kimi-k3", None),
        ("deepseek-v3", Some("deepseek-v3")),
        ("deepseek-v3", Some("deepseek-v3-0324")),
        ("deepseek-v3", Some("deepseek-v3.1")),
        ("deepseek-v3", Some("deepseek-v3.1-terminus")),
        ("deepseek-v3", Some("deepseek-v3.2-exp")),
        ("deepseek-v3", Some("deepseek-v3.2")),
        ("deepseek-v3", Some("deepseek-r1")),
        ("deepseek-v3", Some("deepseek-r1-0528")),
        ("deepseek-v3", Some("deepseek-r1-0528-v2")),
        ("deepseek-v4", None),
        ("deepseek-v4.1", None),
        ("gemma4", Some("thinking")),
        ("gemma4", Some("nonthinking")),
        ("nemotron-3.5-lightning", None),
        ("mistral-large4", None),
        ("llama3", Some("standard")),
        ("llama3", Some("lite")),
        ("qwen3.5", Some("qwen3.5")),
        ("qwen3.5", Some("qwen3.6")),
        ("qwen3.5", Some("qwen3.8")),
        ("mimo-v2", None),
        ("glm5", Some("glm-5.3")),
        ("hy4", None),
        ("hy4-vl", None),
        ("muse-spark", None),
    ];

    /// Every fast-path family an artifact names builds as that family, whatever
    /// the model is called, through its own processing of the checkpoint's template.
    #[test]
    fn an_artifact_builds_the_family_it_names_on_its_checkpoint_template() {
        for (family, flavor) in ARTIFACT_NAMES {
            let template = Flavored::parse(family, flavor)
                .expect("a family an artifact names")
                .template()
                .map_or("", |(spec, label)| {
                    crate::testing::vendored_template(spec, label)
                });
            let mut built = from_artifact(family, flavor, template)
                .unwrap_or_else(|error| panic!("{family} {flavor:?}: {error}"));
            assert_eq!(built.family_name(), family, "{flavor:?}");
            assert!(!rendered(&mut built).is_empty(), "{family} {flavor:?}");
        }
    }

    /// The artifact's template renders, not the vendored one, and a template the
    /// family's own patching cannot apply to is refused rather than served unpatched.
    #[test]
    fn an_artifact_renders_its_own_template() {
        let template = "ARTIFACT {{ messages[0]['content'] }}";
        let gemma = format!(
            "ARTIFACT {}",
            crate::testing::vendored_template(
                &tokenizer_core::families::gemma4::GEMMA4,
                "thinking"
            )
        );
        let mut gemma = from_artifact("gemma4", Some("thinking"), &gemma).expect("builds");
        assert!(rendered(&mut gemma).starts_with("ARTIFACT "));

        let glm = format!(
            "ARTIFACT {}",
            crate::testing::vendored_template(&tokenizer_core::families::glm5::GLM5, "glm-5.3")
        );
        let mut glm = from_artifact("glm5", Some("glm-5.3"), &glm).expect("builds");
        assert!(rendered(&mut glm).starts_with("ARTIFACT "));
        let error = from_artifact("glm5", Some("glm-5.3"), template).err();
        assert!(
            error.is_some_and(|error| error.contains("no tool-result block")),
            "GLM's linear tool-result ordering needs the block it replaces"
        );
    }

    /// A family that renders only the template it was written against takes
    /// the artifact's when it is that template, byte for byte, and refuses any
    /// other, or none, rather than render a template it does not know.
    #[test]
    fn an_artifact_template_a_family_does_not_render_is_refused() {
        for (family, label) in [("hy4", "hy4-preview"), ("muse-spark", "muse-spark")] {
            let (spec, _) = Flavored::parse(family, None)
                .expect("a family")
                .template()
                .expect("a template family");
            let vendored = crate::testing::vendored_template(spec, label);
            let mut built = from_artifact(family, None, vendored).expect("its own template builds");
            assert!(!rendered(&mut built).is_empty(), "{family}");
            let error = from_artifact(family, None, &format!("{vendored} "))
                .err()
                .expect("another template is refused");
            assert!(error.contains(spec.template_spec(label).sha256), "{error}");
            let error = ArtifactTokenizer::new(Some(family), None, None, None, None, None)
                .expect_err("no template is refused");
            assert!(error.contains("no default one"), "{error}");
        }
    }

    /// The flavor comes from the artifact even where the model name reads as another.
    #[test]
    fn an_artifact_flavor_wins_over_the_model_name() {
        let mut named = for_model(
            "deepseek-ai/DeepSeek-V3.1",
            Config::default(),
            BuildMode::RequireOptimized,
        )
        .expect("V3.1 builds");
        let mut r1 = ArtifactTokenizer::new(
            Some("deepseek-v3"),
            Some("deepseek-r1"),
            None,
            None,
            None,
            None,
        )
        .and_then(|artifact| artifact.build("deepseek-ai/DeepSeek-V3.1", Config::default()))
        .expect("R1 builds");
        let mut expected =
            FamilyTokenizer::DeepSeekV3(DeepSeekV3::new().with_flavor(DeepSeekFlavor::R1));
        assert_eq!(rendered(&mut r1), rendered(&mut expected));
        assert_ne!(rendered(&mut r1), rendered(&mut named));
    }

    #[test]
    fn an_artifact_naming_what_no_tokenizer_builds_is_refused() {
        let refused = |family: Option<&str>, flavor: Option<&str>, template: Option<&str>| {
            ArtifactTokenizer::new(
                family,
                flavor,
                template.map(str::to_owned),
                None,
                None,
                None,
            )
            .expect_err("refused")
        };
        assert_eq!(
            refused(Some("gemma9"), None, Some("t")),
            "unknown tokenizer family \"gemma9\""
        );
        assert_eq!(
            refused(Some("gemma4"), Some("lite"), Some("t")),
            "tokenizer family \"gemma4\" has no flavor Some(\"lite\")"
        );
        assert!(refused(Some("gemma4"), None, Some("t")).ends_with("has no flavor None"));
        assert!(
            refused(Some("kimi-k2"), Some("kimi-k2"), None)
                .ends_with("has no flavor Some(\"kimi-k2\")")
        );
        assert_eq!(
            refused(None, Some("thinking"), Some("t")),
            "tokenizer flavor Some(\"thinking\") names no family"
        );
        assert_eq!(
            refused(Some("llama3"), Some("lite"), None),
            "tokenizer family \"llama3\" renders a chat template, and the artifact has no default one"
        );
        assert!(refused(Some("universal"), None, Some("t")).contains("tokenizer.json"));
    }

    /// With no family, the model's name picks the family and its flavor as it does
    /// without an artifact, and what it picks still renders the artifact's template.
    #[test]
    fn a_missing_family_is_picked_by_the_model_name() {
        let template = "ARTIFACT {{ messages[0]['content'] }}";
        let by_name =
            ArtifactTokenizer::new(None, None, Some(template.to_owned()), None, None, None)
                .expect("a missing family is valid");
        assert!(by_name.reads_model());

        let mut llama = by_name
            .build("meta-llama/Llama-3.1-8B-Instruct", Config::default())
            .expect("Llama 3 builds");
        assert_eq!(llama.family_name(), "llama3");
        assert_eq!(rendered(&mut llama), "ARTIFACT hi");

        let r1 = "deepseek-ai/DeepSeek-R1";
        let mut built = by_name.build(r1, Config::default()).expect("R1 builds");
        let mut named = for_model(r1, Config::default(), BuildMode::RequireOptimized).expect("R1");
        assert_eq!(rendered(&mut built), rendered(&mut named));

        let untemplated = ArtifactTokenizer::new(None, None, None, None, None, None)
            .expect("a missing family is valid");
        let error = untemplated
            .build("google/gemma-4-31B-it", Config::default())
            .err();
        assert!(error.is_some_and(|error| error.contains("has no default one")));
    }

    /// A recorded checkpoint name picks the family where the request's model
    /// name otherwise would, so the build reads no request name at all.
    #[test]
    fn a_recorded_checkpoint_name_picks_the_family_not_the_requests() {
        let template = "ARTIFACT {{ messages[0]['content'] }}";
        let checkpoint =
            ArtifactTokenizer::new(None, None, Some(template.to_owned()), None, None, None)
                .expect("a missing family is valid")
                .with_checkpoint(Some("meta-llama/Llama-3.1-8B-Instruct".to_owned()));
        assert!(!checkpoint.reads_model(), "the checkpoint name answers");

        for model in ["gpt-4o", "a typo", "moonshotai/Kimi-K2-Instruct"] {
            let mut built = checkpoint
                .build(model, Config::default())
                .unwrap_or_else(|error| panic!("{model} builds as the checkpoint: {error}"));
            assert_eq!(built.family_name(), "llama3", "{model}");
            assert_eq!(rendered(&mut built), "ARTIFACT hi", "{model}");
        }
    }

    /// Universal's reasoning contract is picked by the checkpoint's name, so a
    /// request for an alias keeps the one its checkpoint declares.
    #[test]
    fn a_recorded_checkpoint_name_picks_universals_reasoning_contract() {
        let dir = std::env::temp_dir().join(format!(
            "tokenizer-models-checkpoint-contract-{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let tokenizer_json = dir.join("tokenizer.json");
        let vocab: tokenizers::models::bpe::Vocab =
            tokenizers::pre_tokenizers::byte_level::ByteLevel::alphabet()
                .into_iter()
                .enumerate()
                .map(|(id, c)| (c.to_string(), u32::try_from(id).expect("256 ids")))
                .collect();
        let bpe = tokenizers::models::bpe::BPE::builder()
            .vocab_and_merges(vocab, Vec::new())
            .build()
            .expect("a byte vocabulary builds");
        let mut tokenizer = tokenizers::Tokenizer::new(bpe);
        tokenizer.with_pre_tokenizer(Some(
            tokenizers::pre_tokenizers::byte_level::ByteLevel::default().add_prefix_space(false),
        ));
        tokenizer.save(&tokenizer_json, false).unwrap();
        let checkpoint = ArtifactTokenizer::new(
            Some("universal"),
            None,
            Some(include_str!("../testdata/checkpoint_templates/gpt-oss.jinja").to_owned()),
            None,
            Some(tokenizer_json),
            None,
        )
        .expect("a universal artifact is valid")
        .with_checkpoint(Some("openai/gpt-oss-120b".to_owned()));
        assert!(!checkpoint.reads_model());

        let by_alias = checkpoint
            .build("my-internal-alias", Config::default())
            .expect("the alias builds as the checkpoint");
        let by_name = checkpoint
            .build("openai/gpt-oss-120b", Config::default())
            .expect("the checkpoint builds");
        let ladder = |tokenizer: &FamilyTokenizer| match tokenizer.reasoning() {
            Some(tokenizer_core::reasoning::ReasoningSpec {
                effort: tokenizer_core::reasoning::EffortContract::Scale(scale),
                ..
            }) => scale.key,
            other => panic!("gpt-oss scales an effort ladder: {other:?}"),
        };
        assert_eq!(ladder(&by_alias), ladder(&by_name));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// A family that renders no Jinja template ignores the artifact's.
    #[test]
    fn a_family_without_a_template_ignores_the_artifacts() {
        let mut ignored = from_artifact("kimi-k2", None, "ARTIFACT").expect("builds");
        let mut plain = for_model("kimi-k2", Config::default(), BuildMode::RequireOptimized)
            .expect("K2 builds");
        assert_eq!(rendered(&mut ignored), rendered(&mut plain));
    }
}

#[cfg(test)]
mod v41_tests {
    use super::*;
    #[test]
    fn v41_checkpoints_select_the_new_family_and_v4_selects_its_own() {
        for model in [
            "nvidia/DeepSeek-V4.1-Flash-NVFP4",
            "deepseek-ai/DeepSeek-V4.1-Flash",
        ] {
            assert_eq!(Family::detect(model), Family::DeepSeekV41);
            let encoder = for_model(model, Config::default(), BuildMode::RequireOptimized).unwrap();
            assert_eq!(encoder.family_name(), "deepseek-v4.1");
            assert_eq!(encoder.id_upper_bound(), 129280);
            assert_eq!(
                special_token_id(model, "<｜deepseek_image｜>"),
                Some(129264)
            );
        }
        {
            let model = "deepseek-ai/DeepSeek-V4-Flash-0731";
            assert_eq!(Family::detect(model), Family::DeepSeekV4);
            let encoder = for_model(model, Config::default(), BuildMode::RequireOptimized).unwrap();
            assert_eq!(encoder.family_name(), "deepseek-v4");
            assert_eq!(encoder.id_upper_bound(), 129280);
            assert_eq!(encoder.content_part_separator(), "\n");
            assert_eq!(special_token_id(model, "<｜image｜>"), Some(129279));
            assert_eq!(special_token_id(model, "<｜deepseek_image｜>"), None);
        }
        assert_eq!(
            Family::detect("deepseek-ai/DeepSeek-V4-Pro"),
            Family::Universal
        );
    }

    /// The OpenAI-chat entry reads V4.1 messages whole, not through
    /// `build_messages`, so it maps `developer` itself: a developer request
    /// encodes as the same request with `system`. Unmapped, thinking drops the
    /// turn from history and chat refuses it.
    #[test]
    fn an_openai_chat_developer_turn_encodes_as_system() {
        let tools = [serde_json::json!(
            {"type": "function", "function": {"name": "weather", "parameters": {}}}
        )];
        let chat = |role: &str, tools: Option<&[serde_json::Value]>, thinking: bool| {
            let messages = [
                serde_json::json!({"role": role, "content": "Answer in French."}),
                serde_json::json!({"role": "user", "content": "hi"}),
            ];
            let kwargs = serde_json::json!({"thinking": thinking});
            // A fresh encoder per role, so a cache hit cannot hide a difference.
            for_model(
                "deepseek-ai/DeepSeek-V4.1-Flash",
                Config::default(),
                BuildMode::RequireOptimized,
            )
            .expect("V4.1 builds")
            .encode_openai_chat(&messages, tools, true, kwargs.as_object())
        };
        for tools in [None, Some(&tools[..])] {
            for thinking in [true, false] {
                let case = format!("tools={} thinking={thinking}", tools.is_some());
                let system = chat("system", tools, thinking).expect(&case);
                assert_eq!(chat("developer", tools, thinking), Ok(system), "{case}");
            }
        }
    }

    /// The separator is the family's own, so a flattened wire message renders
    /// what the family's list path does; only V4.1 and Hy4 VL differ from Go's.
    #[test]
    fn the_text_part_separator_is_the_families_own() {
        let v41 = for_model(
            "nvidia/DeepSeek-V4.1-Flash-NVFP4",
            Config::default(),
            BuildMode::RequireOptimized,
        )
        .expect("V4.1 builds");
        assert_eq!(v41.content_part_separator(), "\n\n");
        let gemma = for_model(
            "google/gemma-4-31B-it",
            Config::default(),
            BuildMode::RequireOptimized,
        )
        .expect("Gemma 4 builds");
        assert_eq!(gemma.content_part_separator(), "\n");
        let hy4_vl = for_model(
            "tencent/Hy4-FP8",
            Config::default(),
            BuildMode::RequireOptimized,
        )
        .expect("Hy4 VL builds");
        assert_eq!(hy4_vl.content_part_separator(), "");
    }
}
