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
//! Qwen 3.5+: one BPE core for 3.5, 3.6, 3.8 and 3.8-Flash-Next, differing only in
//! `chat_template.jinja`. On [`ApplicativeBpe`]: 27 merges outrank their own result.

use bpe::applicative::PiecePath;

use crate::{
    Artifact, Decoder, EngineSpec, FamilySpec, Match, Normalizer, Preserve, SegmenterSpec,
    SpecialsSource, SpecialsSpec, Tokenizer, Vocabulary,
    families::{
        chat::{BuiltinPatch, ChatFlavor, ChatSpec, Filter, FlavorRule, TemplatePatch, ToolsArg},
        spec::{Lazy, TemplateSpec},
    },
    reasoning::{EffortMap, EffortScale, ReasoningSpec, keys},
    scheme::Scheme,
    tables::{AddedRecipe, Recipe, VocabRecipe},
};

/// Qwen's own words for how hard to think, from 3.8's template. Its vocabulary,
/// not OpenAI's: there is no `high` here, and `xhigh` is the top.
const LOW: &str = "low";
const MEDIUM: &str = "medium";
const XHIGH: &str = "xhigh";

/// Every Qwen 3.5+ template gates reasoning on `enable_thinking` and reads no
/// other spelling. 3.8's bare `thinking` is prose inside a reasoning
/// instruction, not a kwarg.
/// Every Qwen 3.x template thinks unless told not to.
const QWEN_THINKING: ReasoningSpec = ReasoningSpec::flag(keys::ENABLE_THINKING, true);

/// Compiled from an externally hosted `tokenizer.json`.
const BLOB: &str = "qwen35";

/// Where the tables come from in a checkpoint being served.
const RECIPE: Recipe = Recipe {
    vocab: VocabRecipe::TokenizerJson(PiecePath::Bytes),
    added: AddedRecipe::TokenizerConfig,
};

/// `Qwen3_5Tokenizer.PRETOKENIZE_REGEX`, and the artifact's own `pre_tokenizer`
/// pattern. Two arms add `\p{M}`, joining a combining mark to the letter run.
const PATTERN: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// 248,044 model rows plus 33 disjoint added tokens.
pub const QWEN35_VOCAB_SIZE: u32 = 248_077;

/// Qwen 3.5, 3.6, 3.8, 3.8-Flash-Next and their quants.
/// A generation's template by its repo prefix, 3.8 by default. A system turn
/// past the first renders in place where the template raises (see
/// `tokenizer/docs/qwen-parity.md`), a `developer` turn renders as the system
/// turn it is, and 3.5's `| string` is CPython's `str()`.
pub static QWEN35_CHAT: ChatSpec = ChatSpec {
    encoder: "qwen3.5",
    flavors: &[
        ChatFlavor {
            rule: FlavorRule {
                repo_prefix: &["qwen3.5"],
                ..FlavorRule::ANY
            },
            filters: &[Filter::PythonString],
            ..ChatFlavor::only("qwen3.5")
        },
        ChatFlavor {
            rule: FlavorRule {
                repo_prefix: &["qwen3.6"],
                ..FlavorRule::ANY
            },
            ..ChatFlavor::only("qwen3.6")
        },
        ChatFlavor::only("qwen3.8"),
    ],
    patches: &[
        TemplatePatch::ReplaceAll {
            find: "{{- raise_exception('System message must be at the beginning.') }}",
            with: "{{- '<|im_start|>system\\n' + content + '<|im_end|>' + '\\n' }}",
            required: true,
        },
        TemplatePatch::Builtin(BuiltinPatch::UnwrapGenerationBlocks),
    ],
    role_aliases: &[("developer", "system")],
    tools: ToolsArg::AsGiven,
    ..ChatSpec::PLAIN
};

pub static QWEN35: FamilySpec = FamilySpec {
    name: "qwen3.5",
    // The version sits against an alphanumeric (`qwen3.5-9b`), where a delimited
    // token test fails, so match the repo component by prefix -- which also
    // excludes `Hermes-4-Qwen3.5-9B`.
    matches: &[Match {
        name: "qwen3.5",
        repo_prefix: &["qwen3.5", "qwen3.6", "qwen3.8"],
        ..Match::ANY
    }],
    artifact: Artifact {
        name: BLOB,
        recipe: RECIPE,
    },
    normalizer: Normalizer::Nfc,
    segmenter: SegmenterSpec::Scheme {
        scheme: Scheme::QWEN35,
        pattern: PATTERN,
    },
    // All 256 bytes have rows; on characters a multi-byte row emits whole, unmerged.
    engine: EngineSpec::Applicative(PiecePath::Bytes),
    decoder: Decoder::RAW,
    specials: SpecialsSpec {
        source: SpecialsSource::All,
        overrides: &[],
    },
    // 12 of the 33 added tokens are `special: false`; HF keeps exactly those.
    preserved: Preserve::NON_SPECIAL,
    templates: &[
        // 3.5 spells a scalar tool-call argument `| string`, CPython's `str()`.
        TemplateSpec {
            label: "qwen3.5",
            sha256: "a4aee8afcf2e0711942cf848899be66016f8d14a889ff9ede07bca099c28f715",
            source: None,
            reasoning: None,
        },
        // 3.5's, plus `preserve_thinking` and `| tojson` for that argument.
        TemplateSpec {
            label: "qwen3.6",
            sha256: "1b8361565cc35d47551d342214cff341c0f1a9685ce529c7ce31de0ed3616248",
            source: None,
            reasoning: None,
        },
        // Adds `reasoning_effort`, drops 3.6's inline `<think>` split.
        TemplateSpec {
            label: "qwen3.8",
            sha256: "af16f654968d47d09a6c604e00370b12dbc21f76456f59c9e98b82e84d9f6375",
            source: None,
            // The one template in this family with an effort setting, and it
            // raises rather than ignoring a word it does not know, so nothing
            // outside `ladder` may ever be sent.
            reasoning: Some(QWEN_THINKING.with_scale(EffortScale {
                key: keys::REASONING_EFFORT,
                ladder: &[LOW, MEDIUM, XHIGH],
                default: XHIGH,
                rejects_unknown: true,
                refuses_none: false,
                // `high` lands on `xhigh` rather than `medium` because `xhigh`
                // is what this template already does when asked for nothing, so
                // the commonest OpenAI value keeps the everyday setting rather
                // than quietly buying less thinking than an unspecified
                // request. The cost is that `high` and `xhigh` are one prompt;
                // the rung below stays reachable as `medium`.
                map: EffortMap {
                    minimal: LOW,
                    low: LOW,
                    medium: MEDIUM,
                    high: XHIGH,
                    xhigh: XHIGH,
                },
            })),
        },
    ],
    reasoning: QWEN_THINKING,
    publishes_vocabulary: true,
    extra_roles: &[],
    prompt_bos: None,
    chat: Some(&QWEN35_CHAT),
    lazy: Lazy::new(),
};

/// The shared Qwen 3.5+ tokenizer. Thread-safe; later calls are O(1).
#[must_use]
pub fn qwen35() -> &'static Tokenizer {
    QWEN35.load()
}

/// Built from the rows the encoder emits, so a grammar mask agrees with it.
#[must_use]
pub fn qwen35_vocabulary() -> &'static Vocabulary {
    QWEN35
        .vocabulary()
        .expect("qwen publishes a vocabulary table")
}

#[cfg(test)]
mod tests {
    use std::{collections::HashSet, io::Read};

    use bpe::blob::Section;

    use super::*;

    /// The vendored `tokenizer.json`, from the runfiles tree under Bazel or
    /// the crate directory under cargo (`make data` fetches it). Cargo sets
    /// `CARGO_MANIFEST_DIR` when it runs a test; Bazel forbids compiling it in.
    fn artifact_json_gz() -> Vec<u8> {
        let name = "data/qwen35_tokenizer.json.gz";
        let candidates =
            std::iter::once(std::path::PathBuf::from("tokenizer/crates/tokenizer-core"))
                .chain(std::env::var_os("CARGO_MANIFEST_DIR").map(std::path::PathBuf::from))
                .map(|dir| dir.join(name));
        candidates
            .into_iter()
            .find_map(|path| std::fs::read(path).ok())
            .unwrap_or_else(|| panic!("{name} is staged: run `make -C tokenizer data`"))
    }

    fn artifact_json_str() -> String {
        let mut raw = String::new();
        flate2::read::GzDecoder::new(artifact_json_gz().as_slice())
            .read_to_string(&mut raw)
            .expect("qwen tokenizer.json.gz must decompress to UTF-8");
        raw
    }

    /// `added_tokens` says 26 on 3.5 and 3.6, `added_tokens_decoder` 33; HF takes 33.
    fn added_tokens() -> Vec<(&'static str, u32, bool)> {
        QWEN35.added_tokens()
    }

    #[test]
    fn the_embedded_artifact_is_the_qwen_3_5_bpe() {
        let bpe = qwen35()
            .applicative()
            .expect("qwen is on the applicative engine");
        assert_eq!(bpe.vocab_size(), 248_044, "vocab rows");
        assert_eq!(bpe.num_merges(), 247_587, "merges");

        let mut byte_ids: Vec<u32> = (0..=255u8).filter_map(|b| bpe.token(&[b])).collect();
        assert_eq!(
            byte_ids.len(),
            256,
            "single-byte rows — keying the vocab on `str::as_bytes` finds 94 of these, \
             which costs the engine `is_byte_level` and makes `encode_bytes_into` dead code"
        );
        assert_eq!(
            (bpe.token(&[0]), bpe.token(b" ")),
            (Some(188), Some(220)),
            "the byte rows are spelled in GPT-2's alphabet order, not the identity"
        );
        byte_ids.sort_unstable();
        assert_eq!(byte_ids, (0..256).collect::<Vec<u32>>(), "byte-row ids");

        let mut merges: Vec<_> = bpe.merges().collect();
        merges.sort_unstable_by_key(|(_, _, m)| m.rank);
        // A pair listed twice costs a rank rather than making a duplicate.
        assert!(
            merges
                .iter()
                .enumerate()
                .all(|(i, (_, _, m))| m.rank as usize == i),
            "the merge ranks are not 0..{} — a pair was listed twice",
            merges.len()
        );

        let mut results = HashSet::with_capacity(merges.len());
        let (mut descents, mut violations) = (0usize, 0usize);
        let mut previous = 0;
        for (a_id, b_id, merge) in &merges {
            let id = merge.result;
            // Crosschecks that rows and merges describe one vocabulary.
            let mut merged = bpe.token_bytes(*a_id).to_vec();
            merged.extend_from_slice(bpe.token_bytes(*b_id));
            assert_eq!(bpe.token(&merged), Some(id), "merge {a_id}+{b_id}");
            assert!(results.insert(id), "two merges produce token {id}");
            descents += usize::from(id < previous);
            previous = id;
            violations += usize::from((*a_id).max(*b_id) >= id);
        }
        assert_eq!(descents, 0, "Property A: result ids rise with merge rank");
        assert_eq!(
            violations, 27,
            "Property B violations — why this family is on `ApplicativeBpe`, whose merges \
             carry an explicit rank, and not on the backtracking encoder, which stands ids \
             in for ranks and cannot represent one of these at all"
        );

        let unreachable = (256..bpe.vocab_size() as u32)
            .filter(|id| !results.contains(id))
            .count();
        assert_eq!(
            unreachable,
            201,
            "merge-unreachable rows: 256 + {} + 201 == {}",
            merges.len(),
            bpe.vocab_size()
        );
    }

    /// `Qwen/Qwen3.5-9B`'s own `added_tokens` stops at 26.
    fn synthetic_tokenizer_config() -> String {
        let decoder: serde_json::Map<String, serde_json::Value> = added_tokens()
            .into_iter()
            .map(|(content, id, special)| {
                (
                    id.to_string(),
                    serde_json::json!({"content": content, "special": special}),
                )
            })
            .collect();
        serde_json::json!({"added_tokens_decoder": decoder}).to_string()
    }

    #[test]
    fn the_vocabulary_is_the_encoder_s_rows_plus_the_union_s_added_tokens() {
        let vocab = qwen35_vocabulary();
        let tok = qwen35();
        let added = added_tokens();

        assert_eq!(vocab.len(), QWEN35_VOCAB_SIZE as usize, "rows");
        assert_eq!(
            tok.num_tokens() + added.len(),
            QWEN35_VOCAB_SIZE as usize,
            "the constant is the sum of two independently-counted ranges"
        );

        let empty: Vec<usize> = vocab
            .rows()
            .enumerate()
            .filter_map(|(id, row)| row.is_empty().then_some(id))
            .collect();
        assert!(empty.is_empty(), "ids with no recovered bytes: {empty:?}");

        let rows: Vec<&[u8]> = vocab.rows().collect();
        for id in 0..tok.num_tokens() as u32 {
            assert_eq!(rows[id as usize], tok.token_bytes(id), "model row {id}");
        }
        for (content, id, _) in &added {
            assert_eq!(
                rows[*id as usize],
                content.as_bytes(),
                "added token {content} at {id}"
            );
        }

        let specials: Vec<u32> = vocab.special_ids().to_vec();
        let preserved: Vec<u32> = (0..QWEN35_VOCAB_SIZE)
            .filter(|&id| tok.preserves_special_id(id))
            .collect();
        assert_eq!(specials.len(), 21, "special added tokens");
        assert_eq!(preserved, (248_058..=248_069).collect::<Vec<u32>>());
        assert!(
            specials.iter().all(|id| !preserved.contains(id)),
            "an id cannot be both beyond a grammar's reach and kept in decoded output"
        );
        let mut union: Vec<u32> = specials.iter().chain(&preserved).copied().collect();
        union.sort_unstable();
        let mut declared: Vec<u32> = added.iter().map(|(_, id, _)| *id).collect();
        declared.sort_unstable();
        assert_eq!(union, declared, "the two sets cover all 33 added tokens");

        let mut digest = xxhash_rust::xxh3::Xxh3::new();
        digest.update(vocab.bytes());
        for len in vocab.lens() {
            digest.update(&len.to_le_bytes());
        }
        assert_eq!(
            digest.digest(),
            0xc910_5281_2128_9629,
            "qwen vocabulary digest"
        );
    }

    #[test]
    fn an_independent_reader_of_the_artifact_agrees_row_for_row() {
        let vocab = qwen35_vocabulary();
        let artifact = artifact_json_str();

        let short = crate::byte_level::vocabulary_from_tokenizer_json(&artifact)
            .expect("the artifact is a byte-level BPE tokenizer.json");
        assert_eq!(short.len(), 248_070, "tokenizer.json alone");
        let (short_rows, rows): (Vec<&[u8]>, Vec<&[u8]>) =
            (short.rows().collect(), vocab.rows().collect());
        assert_eq!(short_rows, rows[..short.len()], "the ids both can address");

        let full = crate::byte_level::vocabulary_from_checkpoint(
            &artifact,
            Some(&synthetic_tokenizer_config()),
        )
        .expect("the artifact and its config are a byte-level checkpoint");
        assert_eq!(full.len(), QWEN35_VOCAB_SIZE as usize);
        assert_eq!(full.bytes(), vocab.bytes(), "row bytes");
        assert_eq!(full.lens(), vocab.lens(), "row boundaries");
        assert_eq!(full.special_ids(), vocab.special_ids(), "special ids");

        for (id, content) in [
            (248_070u32, "<|audio_start|>"),
            (248_071, "<|audio_end|>"),
            (248_072, "<tts_pad>"),
            (248_073, "<tts_text_bos>"),
            (248_074, "<tts_text_eod>"),
            (248_075, "<tts_text_bos_single>"),
            (248_076, "<|audio_pad|>"),
        ] {
            assert_eq!(rows[id as usize], content.as_bytes(), "{content}");
        }
    }

    #[test]
    fn the_dispatch_prefixes_are_the_template_labels() {
        let labels: Vec<&str> = QWEN35.templates.iter().map(|spec| spec.label).collect();
        assert_eq!(QWEN35.matches[0].repo_prefix, labels.as_slice());
    }

    #[test]
    fn the_split_arms_reassemble_the_checkpoint_s_regex() {
        // `Qwen3_5Tokenizer.PRETOKENIZE_REGEX`, verbatim from transformers.
        const REFERENCE: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
        assert_eq!(PATTERN, REFERENCE);
        assert_eq!(
            QWEN35.blob().text(Section::PretokenizerPattern),
            Some(REFERENCE)
        );
    }

    #[test]
    fn qwen35_is_on_the_applicative_engine_over_the_whole_id_space() {
        let tok = qwen35();
        assert!(
            tok.backtracking().is_none(),
            "qwen cannot use the backtracking engine"
        );

        let added = added_tokens();
        assert_eq!(added.len(), 33, "added tokens");
        assert_eq!(added.iter().map(|(_, id, _)| *id).max(), Some(248_076));
        assert_eq!(
            tok.num_tokens() + added.len(),
            248_077,
            "added tokens are disjoint from the model rows, so the id space is their sum"
        );

        let mut preserved: Vec<u32> = added
            .iter()
            .filter(|(_, _, special)| !special)
            .map(|(_, id, _)| *id)
            .collect();
        preserved.sort_unstable();
        assert_eq!(
            preserved,
            (248_058..=248_069).collect::<Vec<u32>>(),
            "the tool-call, fim and think markers a decode must keep"
        );

        for (content, id) in [("<|audio_start|>", 248_070u32), ("<|audio_pad|>", 248_076)] {
            assert_eq!(tok.encode(content, None), vec![id], "{content}");
        }
    }
}
