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
//! Mistral Large 4: the tekken tokenizer as HuggingFace writes it, over the
//! chat template the checkpoint ships.
//!
//! The vocabulary is a tiktoken rank table whose 1,000 special tokens occupy
//! ids 0..=999 of the 204,800 model rows; the "tokenizer.json" in the repo is
//! that table run through the transformers tiktoken converter, with
//! "ignore_merges: true" and 423,969 merges, 63,233 of which have an operand
//! that outranks the result. It runs on the rank-priority engine over the
//! re-derived merge list (see `tables::compile`, which drops the two splits of
//! special-token literals the converter never emits), so the compiled table is
//! the one the checkpoint carries.
//!
//! The pre-tokenizer is "o200k_base" without the contractions but with the
//! o200k *grouped* digit arms, which no other family here carries:
//! [Scheme::TEKKEN] is the one new [Digits] shape.
//!
//! The chat template renders [SYSTEM_PROMPT]/[INST] turns, an always-on
//! [MODEL_SETTINGS] block whose reasoning_effort defaults to high, and
//! [THINK]/[/THINK] reasoning; the framing in tokenizer-models follows the
//! mistral_common InstructTokenizerV15 for tool calls and results.

use bpe::applicative::PiecePath;

use crate::{
    Artifact, Decoder, EngineSpec, FamilySpec, Match, Normalizer, Preserve, SegmenterSpec,
    SpecialsSource, SpecialsSpec, Tokenizer, Vocabulary,
    families::spec::{Lazy, TemplateSpec},
    reasoning::{EffortContract, EffortMap, EffortScale, ReasoningSpec, Toggle, keys},
    scheme::Scheme,
    tables::{AddedRecipe, Recipe, VocabRecipe},
};

/// The rank table of mistralai/Mistral-Large-4-1T-A52B (tekken.json and
/// tokenizer.json agree on it), compiled with the merges the converter
/// derives from it.
const BLOB: &str = "mistral_large4";

/// Where the tables come from in a checkpoint being served.
const RECIPE: Recipe = Recipe {
    vocab: VocabRecipe::ConvertedRanks,
    added: AddedRecipe::TokenizerJson,
};

/// The Split pattern of the tokenizer.json in the repo, verbatim. The digit
/// arms are the o200k grouping, which [Scheme::TEKKEN] emits back.
const PATTERN: &str = concat!(
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+",
    "|",
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*",
    "|",
    r"\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))",
    "|",
    r"\p{N}{1,2}",
    "|",
    r" ?[^\s\p{L}\p{N}]+[\r\n/]*",
    "|",
    r"\s*[\r\n]+",
    "|",
    r"\s+(?!\S)",
    "|",
    r"\s+"
);

/// 204,800 model rows; the 1,000 added tokens re-list ids 0..=999 of them.
pub const MISTRAL_LARGE4_VOCAB_SIZE: u32 = 204_800;

/// The words the template reads for reasoning_effort, and what each client
/// level means on them.
const LOW: &str = "low";
const MEDIUM: &str = "medium";
const HIGH: &str = "high";

/// There is no thinking switch: the template always emits [MODEL_SETTINGS]
/// carrying a reasoning_effort, defaulting to high, and raises on any other
/// word. The builder declared in tekken.json carries the same ladder (enum,
/// accepts_none, default high), so a none is refused rather than folded onto
/// a level.
pub(crate) const MISTRAL_REASONING: ReasoningSpec = ReasoningSpec {
    toggle: Toggle::None,
    accepts: &[],
    effort: EffortContract::Scale(EffortScale {
        key: keys::REASONING_EFFORT,
        ladder: &[LOW, MEDIUM, HIGH],
        default: HIGH,
        rejects_unknown: true,
        refuses_none: true,
        // Five client rungs onto three model rungs: minimal and low are the
        // same ask, and xhigh has no rung of its own to land on but high.
        map: EffortMap {
            minimal: LOW,
            low: LOW,
            medium: MEDIUM,
            high: HIGH,
            xhigh: HIGH,
        },
    }),
};

/// What the dispatcher matches against: the two Large 4 checkpoints and their
/// quants. Mistral Small 4 carries a 131,072-row vocabulary of its own and
/// must not land here; mistral-large-4 is a word-boundary token away from
/// every earlier Mistral name.
pub(crate) const MISTRAL_LARGE4_MATCH: Match = Match {
    name: "mistral-large4",
    // The hyphenated repo spelling and the compact one the matrix and the
    // engine registry use; Mistral Small 4 and Large 3 match neither.
    repo_any: &["mistral-large-4", "mistral-large4"],
    ..Match::ANY
};

/// mistralai/Mistral-Large-4-1T-A52B and -NVFP4: one vocabulary, one
/// template, byte-identical across the two repos.
pub static MISTRAL_LARGE4: FamilySpec = FamilySpec {
    name: "mistral-large4",
    matches: &[MISTRAL_LARGE4_MATCH],
    artifact: Artifact {
        name: BLOB,
        recipe: RECIPE,
    },
    // The declared normalizer is null: NFD text encodes as NFD bytes.
    normalizer: Normalizer::None,
    segmenter: SegmenterSpec::Scheme {
        scheme: Scheme::TEKKEN,
        pattern: PATTERN,
    },
    // 63,233 merges outrank their own result, so the backtracking engine
    // cannot represent the vocabulary; ignore_merges is set the way the
    // converter writes it.
    engine: EngineSpec::Applicative(PiecePath::Bytes),
    decoder: Decoder::RAW,
    specials: SpecialsSpec {
        source: SpecialsSource::All,
        overrides: &[],
    },
    // All 1,000 added tokens are special: true, so a skip-special decode
    // keeps none of them; the reasoning and tool-call parsers read ids.
    preserved: Preserve::NON_SPECIAL,
    templates: &[TemplateSpec {
        label: "mistral-large4",
        sha256: "d98cb33c51a88da63c7929592fb6348b1f4c2efb1b936c18ab93bb4520e1c8fc",
        source: None,
        reasoning: Some(MISTRAL_REASONING),
    }],
    reasoning: MISTRAL_REASONING,
    publishes_vocabulary: true,
    extra_roles: &[],
    prompt_bos: None,
    chat: None,
    lazy: Lazy::new(),
};

/// The shared Mistral Large 4 tokenizer. Thread-safe; later calls are O(1).
#[must_use]
pub fn mistral_large4() -> &'static Tokenizer {
    MISTRAL_LARGE4.load()
}

/// Built from the rows the encoder emits, so a grammar mask agrees with it.
#[must_use]
pub fn mistral_large4_vocabulary() -> &'static Vocabulary {
    MISTRAL_LARGE4
        .vocabulary()
        .expect("mistral-large4 publishes a vocabulary table")
}

#[cfg(test)]
mod tests {
    use bpe::blob::Section;

    use super::*;

    #[test]
    fn the_embedded_artifact_is_the_tekken_bpe_on_the_applicative_engine() {
        let tok = mistral_large4();
        let bpe = tok
            .applicative()
            .expect("tekken is not id-topological, so the applicative engine runs");
        assert_eq!(bpe.piece_path(), PiecePath::Bytes);
        assert_eq!(bpe.num_merges(), 423_969, "the converter merges");
        assert_eq!(tok.num_tokens(), 204_800, "model rows");

        let added = MISTRAL_LARGE4.added_tokens();
        assert_eq!(added.len(), 1_000, "added tokens");
        assert_eq!(
            added.iter().map(|(_, id, _)| *id).collect::<Vec<u32>>(),
            (0..1_000).collect::<Vec<u32>>(),
            "the 1,000 specials re-list model rows 0..=999"
        );
        assert!(added.iter().all(|(_, _, special)| *special));
        assert_eq!(MISTRAL_LARGE4.id_upper_bound(), MISTRAL_LARGE4_VOCAB_SIZE);
    }

    /// The block markers the chat template and the FormatSpec name, at the
    /// ids tekken.json fixes them at.
    #[test]
    fn the_special_tokens_are_at_their_fixed_ids() {
        let tok = mistral_large4();
        for (content, id) in [
            ("<unk>", 0u32),
            ("<s>", 1),
            ("</s>", 2),
            ("[INST]", 3),
            ("[/INST]", 4),
            ("[AVAILABLE_TOOLS]", 5),
            ("[/AVAILABLE_TOOLS]", 6),
            ("[TOOL_RESULTS]", 7),
            ("[/TOOL_RESULTS]", 8),
            ("[TOOL_CALLS]", 9),
            ("<pad>", 11),
            ("[SYSTEM_PROMPT]", 17),
            ("[/SYSTEM_PROMPT]", 18),
            ("[TOOL_CONTENT]", 19),
            ("[ARGS]", 32),
            ("[CALL_ID]", 33),
            ("[THINK]", 34),
            ("[/THINK]", 35),
            ("[MODEL_SETTINGS]", 36),
            ("[/MODEL_SETTINGS]", 37),
            ("<SPECIAL_999>", 999),
        ] {
            assert_eq!(tok.encode(content, None), vec![id], "{content}");
        }
    }

    /// Expected ids from HF tokenizers over the tokenizer.json in the repo.
    #[test]
    fn digits_group_in_threes_from_the_left_and_text_is_not_normalized() {
        let tok = mistral_large4();
        // The o200k grouping, not a plain cap: 1234 is 1 + 234.
        assert_eq!(tok.encode("1234", None), vec![1049, 16_557]);
        assert_eq!(tok.encode("2024", None), vec![1050, 3813]);
        assert_eq!(tok.encode("123", None), vec![9768]);
        assert_eq!(
            tok.encode("1,234,567,890", None),
            vec![1049, 1044, 16_557, 1044, 28_299, 1044, 22_756]
        );
        assert_eq!(
            tok.encode("99887766554433221100", None),
            vec![1967, 34_590, 40_384, 34_495, 24_869, 19_632, 2270]
        );
        // No contraction arm: the pieces are don, then the apostrophe-prefixed t.
        assert_eq!(tok.encode("don't", None), vec![24_576, 3218]);
        // A combining mark joins the letter run, and NFC is not applied.
        assert_eq!(
            tok.encode(&format!("cafe{MARK}"), None),
            vec![2352, 2975, 6872],
            "NFD stays NFD"
        );
        assert_eq!(tok.encode("hello world", None), vec![35_909, 7451]);
        assert_eq!(tok.encode(&format!(" {NI}{HAO}"), None), vec![48_125, 6344]);
    }

    /// The scheme emits the pattern arm for arm, and the rank file carries no
    /// pattern of its own for the blob to pin.
    #[test]
    fn the_split_arms_reassemble_the_checkpoint_s_regex() {
        assert_eq!(PATTERN, Scheme::TEKKEN.to_regex());
        assert_eq!(
            MISTRAL_LARGE4.blob().text(Section::PretokenizerPattern),
            None
        );
    }

    /// A combining acute accent, spelled apart so the source needs no escape.
    const MARK: &str = "\u{301}";
    const NI: &str = "\u{4F60}";
    const HAO: &str = "\u{597D}";
}
