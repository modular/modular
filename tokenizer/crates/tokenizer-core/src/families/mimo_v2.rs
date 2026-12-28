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
//! MiMo-V2.6-Flash and -Pro: Qwen 2's byte-level BPE and pattern, with six MiMo media markers
//! appended to Qwen 3's 26 added tokens.
//!
//! Its merge list is in rank order and every merge's operands precede its result, so the
//! `tokenizer.json` vocab is a tiktoken rank table as it stands and runs on the
//! backtracking engine.

use crate::{
    Artifact, Decoder, EngineSpec, FamilySpec, Match, Normalizer, Preserve, SegmenterSpec,
    SpecialsSource, SpecialsSpec, Tokenizer, Vocabulary,
    families::spec::{Lazy, TemplateSpec},
    reasoning::{ReasoningSpec, keys},
    scheme::Scheme,
    tables::{AddedRecipe, Recipe, VocabRecipe},
};

/// `XiaomiMiMo/MiMo-V2.6-Flash-RL`'s `tokenizer.json` vocab as a rank table, compiled.
const BLOB: &str = "mimo_v2";

/// Where the tables come from in a checkpoint being served.
const RECIPE: Recipe = Recipe {
    vocab: VocabRecipe::Ranks,
    added: AddedRecipe::TokenizerJson,
};

/// `Qwen2Tokenizer.PRETOKENIZE_REGEX`, which the checkpoint ships verbatim. Unlike Qwen
/// 3.5+, a combining mark starts a piece of its own.
const PATTERN: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// 151,643 model rows plus 32 added tokens at 151,643-151,674.
pub const MIMO_V2_VOCAB_SIZE: u32 = 151_675;

/// MiMo-V2.6-Flash, MiMo-V2.6-Pro and their quants.
pub static MIMO_V2: FamilySpec = FamilySpec {
    name: "mimo-v2",
    // Pro ships Flash's tokenizer files byte for byte, and its chat template differs
    // only by a blank line between two whitespace-trimming tags, so both render alike.
    // MiMo-V2-Flash ships Qwen 3's 26 added tokens, and the V2.6 distill is a Qwen 3.5
    // vocab; each stays on Universal until it has a template or a blob of its own here.
    matches: &[Match {
        name: "mimo-v2",
        repo_prefix: &["mimo-v2.6-flash", "mimo-v2.6-pro-rl", "mimo-v2.6-pro-mopd"],
        ..Match::ANY
    }],
    artifact: Artifact {
        name: BLOB,
        recipe: RECIPE,
    },
    normalizer: Normalizer::Nfc,
    segmenter: SegmenterSpec::Scheme {
        scheme: Scheme::QWEN2,
        pattern: PATTERN,
    },
    engine: EngineSpec::Backtracking,
    decoder: Decoder::RAW,
    specials: SpecialsSpec {
        source: SpecialsSource::All,
        overrides: &[],
    },
    // The tool-call, fim and think markers are `special: false`; HF keeps exactly those.
    preserved: Preserve::NON_SPECIAL,
    templates: &[TemplateSpec {
        label: "mimo-v2.6-flash",
        sha256: "853650bee57bf95020373e4c928bd5a4b41b9915adf964a77711d2b49a291887",
        source: None,
        reasoning: None,
    }],
    // The generation prompt leaves `<think>` for the model to open, and closes an
    // empty block only for `enable_thinking=false`.
    reasoning: ReasoningSpec::flag(keys::ENABLE_THINKING, true),
    publishes_vocabulary: true,
    extra_roles: &[],
    prompt_bos: None,
    chat: None,
    lazy: Lazy::new(),
};

/// The shared MiMo-V2 tokenizer. Thread-safe; later calls are O(1).
#[must_use]
pub fn mimo_v2() -> &'static Tokenizer {
    MIMO_V2.load()
}

/// Built from the rows the encoder emits, so a grammar mask agrees with it.
#[must_use]
pub fn mimo_v2_vocabulary() -> &'static Vocabulary {
    MIMO_V2
        .vocabulary()
        .expect("mimo publishes a vocabulary table")
}

#[cfg(test)]
mod tests {
    use bpe::blob::Section;

    use super::*;

    #[test]
    fn the_embedded_artifact_is_the_mimo_bpe_on_the_backtracking_engine() {
        let tok = mimo_v2();
        assert!(tok.backtracking().is_some(), "mimo is id-topological");
        assert_eq!(tok.num_tokens(), 151_643, "model rows");

        let added = MIMO_V2.added_tokens();
        assert_eq!(added.len(), 32, "added tokens");
        assert_eq!(
            added.iter().map(|(_, id, _)| *id).collect::<Vec<u32>>(),
            (151_643..MIMO_V2_VOCAB_SIZE).collect::<Vec<u32>>(),
            "added tokens sit contiguously past the model rows"
        );
        let preserved: Vec<u32> = (0..MIMO_V2_VOCAB_SIZE)
            .filter(|&id| tok.preserves_special_id(id))
            .collect();
        assert_eq!(
            preserved,
            (151_657..=151_668).collect::<Vec<u32>>(),
            "the tool-call, fim and think markers a decode must keep"
        );
        for (content, id) in [
            ("<|im_start|>", 151_644u32),
            ("<|im_end|>", 151_645),
            ("<think>", 151_667),
            ("</think>", 151_668),
            ("<|audio_pad|>", 151_669),
            ("<|mimo_audio_eod|>", 151_672),
            ("<|mimo_audio_end|>", 151_674),
        ] {
            assert_eq!(tok.encode(content, None), vec![id], "{content}");
        }
    }

    #[test]
    fn the_vocabulary_is_the_encoder_s_rows_plus_the_added_tokens() {
        let vocab = mimo_v2_vocabulary();
        let tok = mimo_v2();
        assert_eq!(vocab.len(), MIMO_V2_VOCAB_SIZE as usize, "rows");
        assert_eq!(MIMO_V2.id_upper_bound(), MIMO_V2_VOCAB_SIZE);

        let rows: Vec<&[u8]> = vocab.rows().collect();
        for id in 0..tok.num_tokens() as u32 {
            assert_eq!(rows[id as usize], tok.token_bytes(id), "model row {id}");
        }
        for (content, id, _) in MIMO_V2.added_tokens() {
            assert_eq!(
                rows[id as usize],
                content.as_bytes(),
                "added token {content}"
            );
        }
        assert_eq!(
            vocab.special_ids(),
            (151_643..=151_656)
                .chain(151_669..MIMO_V2_VOCAB_SIZE)
                .collect::<Vec<u32>>()
                .as_slice(),
            "the 20 `special: true` ids no byte-level grammar may match"
        );

        let mut digest = xxhash_rust::xxh3::Xxh3::new();
        digest.update(vocab.bytes());
        for len in vocab.lens() {
            digest.update(&len.to_le_bytes());
        }
        assert_eq!(
            digest.digest(),
            0x786b_dd85_17a4_086e,
            "mimo vocabulary digest"
        );
    }

    #[test]
    fn the_pattern_is_qwen2_s_and_a_tiktoken_blob_carries_none() {
        // `Qwen2Tokenizer.PRETOKENIZE_REGEX`, verbatim from transformers.
        const REFERENCE: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
        assert_eq!(PATTERN, REFERENCE);
        assert_eq!(MIMO_V2.blob().text(Section::PretokenizerPattern), None);
    }

    /// The one field separating this scheme from Llama 3's and the one separating it from
    /// Qwen 3.5's, each on the input only it moves.
    #[test]
    fn digits_split_singly_and_marks_start_their_own_piece() {
        let tok = mimo_v2();
        assert_eq!(tok.encode("2024", None), vec![17, 15, 17, 19]);
        assert_eq!(tok.encode("hello world", None), vec![14990, 1879]);
        // `क` + `्ष`: the virama leads the next letter run as its one-character prefix.
        assert_eq!(tok.encode("क्ष", None), vec![64704, 30484, 115]);
    }
}
