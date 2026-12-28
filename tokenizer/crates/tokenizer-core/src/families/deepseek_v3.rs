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
//! DeepSeek V3 and V3-0324: one vocabulary, a two-stage pre-tokenizer, and the
//! reserved placeholders V3.1 later renamed.

use crate::{
    Artifact, Decoder, EngineSpec, FamilySpec, Match, Normalizer, Preserve, SegmenterSpec,
    SpecialsSource, SpecialsSpec, Tokenizer,
    families::spec::Lazy,
    reasoning::ReasoningSpec,
    scheme::Scheme,
    tables::{AddedRecipe, Recipe, VocabRecipe},
};

/// The compiled artifact. The V3-line vocabulary and merges are byte-identical
/// across flavors (V3.1+ loads the same serialized dict), and so is the
/// special-token table up to the four ids V3.1 renames -- which
/// [`DEEPSEEK_V32`](super::deepseek_v32::DEEPSEEK_V32) layers on -- so one blob
/// serves both.
pub(super) const BLOB: &str = "deepseek_base";

/// Where the tables come from in a checkpoint being served.
pub(super) const RECIPE: Recipe = Recipe {
    vocab: VocabRecipe::Ranks,
    added: AddedRecipe::TokenizerJsonSpecialWithPlaceholders {
        first: 128_000,
        count: 800,
    },
};

/// The checkpoint's `pre_tokenizer`, whose first two alternatives HuggingFace
/// runs as a `Sequence` stage of their own over the whole text before the rest.
/// That is not cosmetic: an arm anchored to end-of-input then fires at the end of
/// each gap, so two spaces before a CJK run are one piece with the pre-pass and
/// two without it.
pub(super) const PATTERN: &str = r##"\p{N}{1,3}|[一-龥぀-ゟ゠-ヿ]+|[!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+|[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+| ?[\p{P}\p{S}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"##;

/// The role, fim and tool-call markers HF's `added_vocab` carries and the shipped
/// rank file does not. Added so raw-text encode recognizes them, matching HF
/// V3/V3-0324 (the chat encoder emits these ids structurally, so it never needed
/// them in the recognized-special set). V3.1+ carries them too.
pub(super) const FIM_AND_TOOL_SPECIALS: &[(&str, u32)] = &[
    ("<｜fim▁hole｜>", 128800),
    ("<｜fim▁begin｜>", 128801),
    ("<｜fim▁end｜>", 128802),
    ("<｜User｜>", 128803),
    ("<｜Assistant｜>", 128804),
    ("<｜tool▁calls▁begin｜>", 128806),
    ("<｜tool▁calls▁end｜>", 128807),
    ("<｜tool▁call▁begin｜>", 128808),
    ("<｜tool▁call▁end｜>", 128809),
    ("<｜tool▁outputs▁begin｜>", 128810),
    ("<｜tool▁outputs▁end｜>", 128811),
    ("<｜tool▁output▁begin｜>", 128812),
    ("<｜tool▁output▁end｜>", 128813),
    ("<｜tool▁sep｜>", 128814),
];

/// `special: false` in the V3-line checkpoints, so HF keeps them in decoded
/// output. Named rather than substring-matched: a `contains("tool")` test dropped
/// search and fim. A flavor whose vocabulary lacks one -- V3 and V3-0324 have no
/// `<think>` -- contributes nothing, which is how one list serves both specs.
pub(super) const NON_SPECIAL_NAMES: &[&str] = &[
    "<｜search▁begin｜>",
    "<｜search▁end｜>",
    "<think>",
    "</think>",
    "<｜fim▁hole｜>",
    "<｜fim▁begin｜>",
    "<｜fim▁end｜>",
    "<｜User｜>",
    "<｜Assistant｜>",
    "<｜tool▁calls▁begin｜>",
    "<｜tool▁calls▁end｜>",
    "<｜tool▁call▁begin｜>",
    "<｜tool▁call▁end｜>",
    "<｜tool▁outputs▁begin｜>",
    "<｜tool▁outputs▁end｜>",
    "<｜tool▁output▁begin｜>",
    "<｜tool▁output▁end｜>",
    "<｜tool▁sep｜>",
];

/// DeepSeek V3 and V3-0324, whose ids 128796-128799 are still reserved
/// placeholders.
///
/// Every V3-line name dispatches here; which of the V3-line tokenizers a
/// request gets is the framing's flavor decision, since the same name may name
/// either.
pub static DEEPSEEK_V3: FamilySpec = FamilySpec {
    name: "deepseek-v3",
    // R1-Distill-* are distilled ONTO Qwen / Llama bases and ship those
    // tokenizers (vocab 152064 / 128256), NOT DeepSeek's 129280 -- only a few
    // token strings are relabeled. This fast path would mis-tokenize them, so
    // they fall through to Universal, where the model's real tokenizer.json is
    // loaded. (Verified against the HF config.json bos/eos ids and vocab_size.)
    //
    // Only a V3-line version reaches it: V3, V3.1, V3.2 and the R1 line, the
    // spellings serving stacks give them (`v32`, `v3p1`), and the checkpoints
    // fine-tuned from them that ship their tokenizer (Prover-V2, Math-V2).
    // V4 and V4.1 have families of their own. Every other name under
    // `deepseek` -- V2, the coder and llm models, a draft built on Gemma 4 --
    // ships another vocabulary or format and loads its own tokenizer through
    // Universal. `qwen` does not bound `qwen3`, so the
    // Qwen generations are spelled out.
    matches: &[Match {
        name: "deepseek-v3",
        all: &["deepseek"],
        any: &["v3", "v32", "v3p1", "v3p2", "r1", "prover-v2", "math-v2"],
        none: &["distill", "qwen", "qwen2", "qwen3", "llama"],
        ..Match::ANY
    }],
    artifact: Artifact {
        name: BLOB,
        recipe: RECIPE,
    },
    normalizer: Normalizer::None,
    segmenter: SegmenterSpec::Scheme {
        scheme: Scheme::DEEPSEEK_V3,
        pattern: PATTERN,
    },
    engine: EngineSpec::Backtracking,
    decoder: Decoder::RAW,
    specials: SpecialsSpec {
        source: SpecialsSource::All,
        overrides: &[FIM_AND_TOOL_SPECIALS],
    },
    preserved: Preserve {
        named: NON_SPECIAL_NAMES,
        ..Preserve::NOTHING
    },
    templates: &[],
    reasoning: ReasoningSpec::NONE,
    publishes_vocabulary: false,
    extra_roles: &[],
    prompt_bos: None,
    chat: None,
    lazy: Lazy::new(),
};

/// The DeepSeek V3 / V3-0324 tokenizer.
#[must_use]
pub fn deepseek_base() -> &'static Tokenizer {
    DEEPSEEK_V3.load()
}
