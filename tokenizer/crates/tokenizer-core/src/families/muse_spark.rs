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
//! Muse Spark: `o200k_base`'s pattern over Meta's own byte-level BPE, with no
//! normalizer and 1,818 added tokens.
//!
//! The checkpoint's `tokenizer.json` is a tiktoken rank table converted by transformers,
//! with `ignore_merges: true`. It is not id-topological: 72,243 merges have an operand
//! that outranks the result, so it runs on the rank-priority engine over the converter's
//! merge list.

use bpe::applicative::PiecePath;

use crate::{
    Artifact, Decoder, EngineSpec, FamilySpec, Match, Normalizer, Preserve, SegmenterSpec,
    SpecialsSource, SpecialsSpec, Tokenizer, Vocabulary,
    families::spec::{Lazy, TemplateSpec},
    reasoning::{EffortContract, EffortMap, EffortScale, ReasoningSpec, Toggle, keys},
    scheme::Scheme,
    tables::{AddedRecipe, Recipe, VocabRecipe},
};

/// `meta-models/Muse-Spark-Open-816B-A42B-NVFP4`'s `tokenizer.json` vocab (rev 4239e4db) as
/// a rank table, compiled with the merges the converter derives from it.
const BLOB: &str = "muse_spark";

/// `o200k_base`'s pattern: no CJK isolation, unlike DeepSeek, and a `/` in the
/// punctuation run's tail.
pub const PATTERN: &str = r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// Where the tables come from in a checkpoint being served.
const RECIPE: Recipe = Recipe {
    vocab: VocabRecipe::ConvertedRanks,
    added: AddedRecipe::TokenizerJson,
};

/// 200,000 model rows plus 1,818 added tokens at 200,000-201,817. The model's
/// `vocab_size` pads this to 202,048.
pub const MUSE_SPARK_VOCAB_SIZE: u32 = 201_818;

const LOW: &str = "low";
const MEDIUM: &str = "medium";
const HIGH: &str = "high";
const XHIGH: &str = "xhigh";

/// The template's own contract: four efforts, `xhigh` by default, and a raise on any
/// other word, `none` included. The Muse Spark framing passes `reasoning_effort` through
/// as Universal does, so it does not resolve through this; it describes the template
/// for the shared checks.
const MUSE_SPARK_REASONING: ReasoningSpec = ReasoningSpec {
    toggle: Toggle::None,
    accepts: &[],
    effort: EffortContract::Scale(EffortScale {
        key: keys::REASONING_EFFORT,
        ladder: &[LOW, MEDIUM, HIGH, XHIGH],
        default: XHIGH,
        rejects_unknown: true,
        refuses_none: true,
        // For the shared checks only. Served, `minimal` reaches the template as sent
        // and is refused.
        map: EffortMap {
            minimal: LOW,
            low: LOW,
            medium: MEDIUM,
            high: HIGH,
            xhigh: XHIGH,
        },
    }),
};

/// Muse Spark Open, its quants and fixtures cut from it, all named `muse-spark-*`.
pub static MUSE_SPARK: FamilySpec = FamilySpec {
    name: "muse-spark",
    // The repo component alone: Muse Glimmer shares the rows and merges but not the
    // added tokens or the template, and stays on Universal.
    matches: &[Match {
        name: "muse-spark",
        repo_prefix: &["muse-spark-"],
        ..Match::ANY
    }],
    artifact: Artifact {
        name: BLOB,
        recipe: RECIPE,
    },
    normalizer: Normalizer::None,
    segmenter: SegmenterSpec::Scheme {
        scheme: Scheme::O200K,
        // The checkpoint's `Split` regex, byte-identical to `o200k_base`'s.
        pattern: PATTERN,
    },
    engine: EngineSpec::Applicative(PiecePath::Bytes),
    decoder: Decoder::RAW,
    specials: SpecialsSpec {
        source: SpecialsSource::All,
        overrides: &[],
    },
    // Every added token is `special: true`, so a skip keeps none of them.
    preserved: Preserve::NON_SPECIAL,
    templates: &[TemplateSpec {
        label: "muse-spark",
        sha256: "2341a2d3b1f1b0ac92b6237d46e2fff495109bd3305cacdea54726f5e98411db",
        source: None,
        reasoning: Some(MUSE_SPARK_REASONING),
    }],
    reasoning: ReasoningSpec::NONE,
    publishes_vocabulary: true,
    extra_roles: &[],
    prompt_bos: None,
    chat: None,
    lazy: Lazy::new(),
};

/// The shared Muse Spark tokenizer. Thread-safe; later calls are O(1).
#[must_use]
pub fn muse_spark() -> &'static Tokenizer {
    MUSE_SPARK.load()
}

/// Built from the rows the encoder emits, so a grammar mask agrees with it.
#[must_use]
pub fn muse_spark_vocabulary() -> &'static Vocabulary {
    MUSE_SPARK
        .vocabulary()
        .expect("muse-spark publishes a vocabulary table")
}

#[cfg(test)]
mod tests {
    use bpe::blob::Section;

    use super::*;

    #[test]
    fn the_embedded_artifact_is_the_muse_bpe_on_the_applicative_engine() {
        let tok = muse_spark();
        let bpe = tok.applicative().expect("muse is not id-topological");
        assert_eq!(bpe.piece_path(), PiecePath::Bytes);
        assert_eq!(bpe.num_merges(), 439_802, "the converter's merges");
        assert_eq!(tok.num_tokens(), 200_000, "model rows");
        assert_eq!(MUSE_SPARK.blob().text(Section::PretokenizerPattern), None);
    }

    #[test]
    fn the_added_tokens_sit_past_the_rows_and_none_survive_a_skip() {
        let tok = muse_spark();
        let added = MUSE_SPARK.added_tokens();
        assert_eq!(added.len(), 1_818);
        assert_eq!(
            added.iter().map(|(_, id, _)| *id).collect::<Vec<u32>>(),
            (200_000..MUSE_SPARK_VOCAB_SIZE).collect::<Vec<u32>>()
        );
        assert!((0..MUSE_SPARK_VOCAB_SIZE).all(|id| !tok.preserves_special_id(id)));
        for (content, id) in [
            ("<|begin_of_text|>", 200_000u32),
            ("<|end_of_text|>", 200_001),
            ("<|eom|>", 200_007),
            ("<|eot|>", 200_008),
            ("<|finetune_right_pad|>", 200_018),
            ("<|start|>", 200_022),
            ("<|message|>", 200_023),
            ("<|audio|>", 200_038),
            ("<|image_start|>", 200_080),
            ("<|image_end|>", 200_081),
            ("<|video|>", 200_091),
            ("<|patch|>", 200_092),
            ("<|reserved_special_token_201817|>", 201_817),
        ] {
            assert_eq!(tok.encode(content, None), vec![id], "{content}");
        }
        assert_eq!(MUSE_SPARK.id_upper_bound(), MUSE_SPARK_VOCAB_SIZE);
        let vocab = muse_spark_vocabulary();
        assert_eq!(vocab.len(), MUSE_SPARK_VOCAB_SIZE as usize);
        assert_eq!(vocab.special_ids().len(), 1_818);
    }
}
