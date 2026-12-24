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
//! Nemotron-3.5-Lightning: a HuggingFace byte-level BPE checkpoint with
//! 131,072 model rows and 1,000 added tokens, plus the `Qwen3_5`-derived
//! chat template the Lightning checkpoints ship verbatim.
//!
//! Its vocabulary and added tokens are the `XiaomiMiMo/MiMo-V2.6-Flash`
//! family cousins, but the pre-tokenizer is its own: `o200k_base` minus
//! the contractions, with a single-digit cap. [`Scheme::LIGHTNING`]
//! reproduces it arm-for-arm, and the `pretokenizer` section of the
//! compiled blob stores the checkpoint's regex verbatim, so a
//! `Tokenizer::encode` calls the same fast path and the differential
//! checks against the blob directly.
//!
//! The 6 `special: false` markers (`<think>`, `</think>`, `<tool_call>`,
//! `</tool_call>`, `<tool_response>`, `</tool_response>`) are kept on
//! decode, the way the reasoning and tool-call parsers read them out of
//! a decoded completion. The other 994 added tokens are `special: true`
//! and stay hidden from decoded text under `skip_special_tokens=True`.
use crate::{
    Artifact, Decoder, EngineSpec, FamilySpec, Match, Normalizer, PiecePath, Preserve,
    SegmenterSpec, SpecialsSource, SpecialsSpec, Tokenizer,
    families::spec::{Lazy, TemplateSpec},
    scheme::Scheme,
    tables::{AddedRecipe, Recipe, VocabRecipe},
};
/// Lightning's compiled artifact, written by [`crate::build`].
const BLOB: &str = "nemotron_35_lightning";

/// Where the tables come from in a checkpoint being served.
const RECIPE: Recipe = Recipe {
    vocab: VocabRecipe::TokenizerJson(PiecePath::Bytes),
    added: AddedRecipe::TokenizerJson,
};
/// `Nemotron-3.5-Lightning`'s pretokenizer regex. The scheme's
/// [`Scheme::LIGHTNING`] agrees on every arm, so the scanner and the
/// reference regex split text the same way.
const PATTERN: &str = concat!(
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+",
    "|",
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*",
    "|",
    r"\p{N}",
    "|",
    r" ?[^\s\p{L}\p{N}]+[\r\n/]*",
    "|",
    r"\s*[\r\n]+",
    "|",
    r"\s+(?!\S)",
    "|",
    r"\s+"
);
/// 131,072 model rows cover the byte-level encoded marker spellings
/// (`<|im_start|>` is row 10). The 1,000-entry `added_tokens` table
/// re-lists them as ids 0..=999 for the decoder; `id_upper_bound()` is
/// `131_072`, the model-row count.
pub const NEMOTRON_35_LIGHTNING_VOCAB_SIZE: u32 = 131_072;
/// What the dispatcher matches against. The repo prefix matches every
/// Lightning checkpoint without listing every quant name:
/// `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` and the NVFP4
/// quant both start with `nemotron-3.5-lightning` after the lowercase
/// normalization the dispatcher applies.
pub(crate) const LIGHTNING_MATCH: Match = Match {
    name: "nemotron-3.5-lightning",
    // The repo part of `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`
    // starts with the org, so a `repo_prefix` rule would bake nvidia in.
    // `repo_any` matches the `nemotron-3.5-lightning` token at a word
    // boundary, so every quant under any org reaches the fast path.
    repo_any: &["nemotron-3.5-lightning"],
    ..Match::ANY
};
/// `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-{BF16,NVFP4}` and
/// their quants. The NVFP4 quant shares this vocab and template.
pub static NEMOTRON_35_LIGHTNING: FamilySpec = FamilySpec {
    name: "nemotron-3.5-lightning",
    matches: &[LIGHTNING_MATCH],
    artifact: Artifact {
        name: BLOB,
        recipe: RECIPE,
    },
    // The Lightning `tokenizer.json` declares `normalizer: null`: HF encodes
    // NFD text as NFD bytes, so the fast path must agree and skip NFC.
    normalizer: Normalizer::None,
    segmenter: SegmenterSpec::Scheme {
        scheme: Scheme::LIGHTNING,
        pattern: PATTERN,
    },
    // 27 of Lightning's merges outrank their result, so the backtracking
    // engine would encode pieces its own merges never produce. The applicative
    // engine walks byte-by-byte instead and rebuilds the byte sequence HF does.
    engine: EngineSpec::Applicative(PiecePath::Bytes),
    decoder: Decoder::RAW,
    specials: SpecialsSpec {
        source: SpecialsSource::All,
        overrides: &[],
    },
    preserved: Preserve::NON_SPECIAL,
    templates: &[TemplateSpec {
        label: "nemotron-3.5-lightning",
        sha256: "58933db77d3099b4f78c55a38347a72e1ea05b97d6bd8f38775303dc0194e0a9",
        source: None,
        reasoning: None,
    }],
    reasoning: crate::reasoning::ReasoningSpec::flag(crate::reasoning::keys::ENABLE_THINKING, true),
    publishes_vocabulary: true,
    extra_roles: &[],
    prompt_bos: None,
    chat: None,
    lazy: Lazy::new(),
};
/// The shared Nemotron-3.5-Lightning tokenizer. Thread-safe; later calls
/// are O(1).
#[must_use]
pub fn nemotron_35_lightning() -> &'static Tokenizer {
    NEMOTRON_35_LIGHTNING.load()
}
#[cfg(test)]
mod tests {
    use bpe::blob::Section;

    use super::*;
    /// The compiled artifact and the dispatcher agree on what a Lightning
    /// checkpoint contains. Lightning's `model.vocab` already carries the
    /// byte-level encoded marker spellings (`<|im_start|>` is row 10), and the
    /// 1,000-entry `added_tokens` table re-lists them as ids 0..=999 for the
    /// decoder, so the encoder reads each marker off the model rows.
    #[test]
    fn the_embedded_artifact_runs_the_applicative_engine_over_lightning() {
        let tok = nemotron_35_lightning();
        assert!(
            tok.applicative().is_some(),
            "lightning has outranking merges, so the applicative engine runs"
        );
        assert_eq!(tok.num_tokens(), 131_072, "model rows");
        let added = NEMOTRON_35_LIGHTNING.added_tokens();
        assert_eq!(added.len(), 1_000, "added tokens");
        assert_eq!(
            added.iter().map(|(_, id, _)| id).max(),
            Some(&999),
            "added tokens are at ids 0..=999 (model rows already carry the markers)"
        );
        assert_eq!(NEMOTRON_35_LIGHTNING.id_upper_bound(), 131_072);
        for (content, id) in [
            ("<|im_start|>", 10u32),
            ("<|im_end|>", 11),
            ("<think>", 12),
            ("</think>", 13),
            ("<tool_call>", 14),
            ("</tool_call>", 15),
            ("<tool_response>", 16),
            ("</tool_response>", 17),
        ] {
            assert_eq!(tok.encode(content, None), vec![id], "{content}");
        }
    }
    /// The 6 `special: false` markers are kept on decode, the way the parsers
    /// read them. The other 994 added tokens are `special: true` and stay
    /// hidden from decoded text under `skip_special_tokens=True`.
    #[test]
    fn the_non_special_added_tokens_are_the_parser_markers() {
        let mut preserved: Vec<u32> = NEMOTRON_35_LIGHTNING
            .added_tokens()
            .into_iter()
            .filter(|(_, _, special)| !special)
            .map(|(_, id, _)| id)
            .collect();
        preserved.sort_unstable();
        assert_eq!(preserved, vec![12, 13, 14, 15, 16, 17]);
    }

    /// The pattern matches the scheme on every arm, and the blob stores the
    /// checkpoint's regex verbatim.

    #[test]
    fn the_split_arms_reassemble_the_checkpoint_s_regex() {
        assert_eq!(PATTERN, Scheme::LIGHTNING.to_regex());
        assert_eq!(
            NEMOTRON_35_LIGHTNING
                .blob()
                .text(Section::PretokenizerPattern),
            Some(PATTERN)
        );
    }
    /// Single-digit cap: every digit is its own piece, where o200k caps
    /// at three. HF's tokenizer with the Lightning artifact agrees.
    #[test]
    fn digits_split_singly() {
        let tok = nemotron_35_lightning();
        // HF Lightning encodes 2024 as `[1050, 1048, 1050, 1052]` (one digit
        // per token); our compiled artifact must agree exactly.
        assert_eq!(tok.encode("2024", None), vec![1050, 1048, 1050, 1052]);
        // `don't` is two pieces on the applicative engine: `don` (the lower
        // letter arm) and `'t` (the punct arm claims the apostrophe-t).
        assert_eq!(tok.encode("don't", None), vec![21797, 2405]);
    }
}
