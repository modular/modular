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
//! The Gemma 4 family.
//!
//! Gemma 4 is the first model in this workspace whose vocabulary was trained
//! with SentencePiece-style BPE rather than tiktoken-style BPE. That
//! distinction matters: the merge ordering used by HF Tokenizers' BPE
//! diverges from the length-optimal backtracking encoder used by
//! [`crate::Tokenizer`] on roughly 40% of natural-language inputs. So this is
//! the one family whose four axes are all different: a metaspace normalizer, a
//! word-start segmenter, the applicative engine on its character path, and a
//! decoder that undoes both the marker and the `<0xHH>` rows.
//!
//! The vocab and merges are compiled from HF's `tokenizer.json` into tables
//! that [`gemma4()`] borrows in place; nothing is parsed at run time.

use bpe::applicative::PiecePath;

use crate::{
    Artifact, Decoder, EngineSpec, FamilySpec, Match, Normalizer, Preserve, SegmenterSpec,
    SpecialsSource, SpecialsSpec, Tokenizer, Vocabulary,
    families::{
        chat::{BuiltinPatch, ChatFlavor, ChatSpec, FlavorRule, TemplatePatch, ToolsArg},
        spec::{Lazy, TemplateSpec},
    },
    reasoning::{ReasoningSpec, keys},
    tables::{AddedRecipe, Recipe, VocabRecipe},
};

/// The tables' file name. Their test source, `gemma4_tokenizer.json.gz`, is
/// externally hosted (5.4 MB; too large to track in git): `make data` stages
/// it under cargo, and an `http_archive` under Bazel.
const BLOB: &str = "gemma4";

/// Where the tables come from in a checkpoint being served.
const RECIPE: Recipe = Recipe {
    vocab: VocabRecipe::TokenizerJson(PiecePath::Chars),
    added: AddedRecipe::TokenizerJson,
};

/// The number of ids Gemma 4's vocabulary spans, specials included.
pub const GEMMA4_VOCAB_SIZE: u32 = 262_144;

/// Gemma 4 (`google/gemma-4-*` and its quants).
/// The E2B/E4B checkpoints ship the non-thinking template; every other one
/// the thinking template. Text after tool responses reopens the model turn
/// (MXSERV-531), and the template reads `tools|length` and its own
/// `bos_token`/`eos_token`.
pub static GEMMA4_CHAT: ChatSpec = ChatSpec {
    encoder: "gemma4",
    flavors: &[
        ChatFlavor {
            rule: FlavorRule {
                contains: &["e2b", "e4b"],
                ..FlavorRule::ANY
            },
            ..ChatFlavor::only("nonthinking")
        },
        ChatFlavor::only("thinking"),
    ],
    patches: &[TemplatePatch::Builtin(
        BuiltinPatch::ReopenTurnAfterToolText,
    )],
    tools: ToolsArg::EmptyList,
    context: &[("bos_token", "<bos>"), ("eos_token", "<eos>")],
    caches_segments: false,
    // The template writes the image placeholder for an image part itself.
    renders_parts: true,
    ..ChatSpec::PLAIN
};

pub static GEMMA4: FamilySpec = FamilySpec {
    name: "gemma4",
    matches: &[Match {
        name: "gemma4",
        any: &["gemma-4", "gemma4", "gemma_4"],
        ..Match::ANY
    }],
    artifact: Artifact {
        name: BLOB,
        recipe: RECIPE,
    },
    // The artifact writes it as a `Replace` of the space with U+2581, which is
    // what a metaspace normalizer is.
    normalizer: Normalizer::Metaspace,
    // The checkpoint's declared pre-tokenizer splits on a space its own
    // normalizer has already replaced, so the boundaries have to be recovered
    // from the vocabulary instead.
    segmenter: SegmenterSpec::Words,
    // A vocabulary with rows for whole multi-byte characters needs an engine
    // that decomposes into characters.
    engine: EngineSpec::Applicative(PiecePath::Chars),
    decoder: Decoder::SENTENCEPIECE,
    // Gemma's 24 added tokens are also rows of `model.vocab` at the same ids, so
    // the engine's table already spells them; what the added-token section adds
    // is the `special` flag, which is what a special-token scan and a
    // skip-specials decode run on.
    specials: SpecialsSpec {
        source: SpecialsSource::MarkedSpecial,
        overrides: &[],
    },
    // HF/vLLM drops every `special: true` token under skip_special_tokens=true
    // — including structured-output delimiters — so nothing is preserved.
    preserved: Preserve::NOTHING,
    templates: &[
        // The thinking variants (`gemma-4-31B`, `gemma-4-26B-A4B`): the
        // generation prompt appends a `<|channel>thought\n<channel|>` scaffold
        // unless `enable_thinking` is set.
        TemplateSpec {
            label: "thinking",
            sha256: "ae53464bf3be25802b3a5b37def7fd89667067d7577049b3b2d74c4d8de4c6d4",
            source: None,
            reasoning: None,
        },
        // The non-thinking variants (`gemma-4-E2B`, `gemma-4-E4B`): identical
        // except the generation prompt never appends the thought scaffold.
        TemplateSpec {
            label: "nonthinking",
            sha256: "0a2c8073c878ab1da004bee933a998606537bbb62016310352c7285c3f01c5b5",
            source: None,
            reasoning: None,
        },
    ],
    // Gemma renders the no-thinking prompt unless asked.
    reasoning: ReasoningSpec::flag(keys::ENABLE_THINKING, false),
    publishes_vocabulary: true,
    extra_roles: &[],
    prompt_bos: None,
    chat: Some(&GEMMA4_CHAT),
    lazy: Lazy::new(),
};

/// Shared Gemma 4 tokenizer. Thread-safe; the first call borrows the compiled
/// tables and derives the word-split guard from them, subsequent calls are
/// O(1).
#[must_use]
pub fn gemma4() -> &'static Tokenizer {
    GEMMA4.load()
}

/// Gemma 4's vocabulary as a flat table, built once.
#[must_use]
pub fn gemma4_vocabulary() -> &'static Vocabulary {
    GEMMA4
        .vocabulary()
        .expect("gemma publishes a vocabulary table")
}

#[cfg(test)]
mod tests {
    use std::io::Read;

    use super::*;

    /// The metaspace marker U+2581, as the bytes a decoded token carries it in.
    const METASPACE: &[u8] = "\u{2581}".as_bytes();

    /// The vendored `tokenizer.json` the tables are compiled from, from the
    /// runfiles tree under Bazel or the crate directory under cargo.
    fn artifact_json_gz() -> Vec<u8> {
        let name = "data/gemma4_tokenizer.json.gz";
        let candidates =
            std::iter::once(std::path::PathBuf::from("tokenizer/crates/tokenizer-core"))
                .chain(std::env::var_os("CARGO_MANIFEST_DIR").map(std::path::PathBuf::from))
                .map(|dir| dir.join(name));
        candidates
            .into_iter()
            .find_map(|path| std::fs::read(path).ok())
            .unwrap_or_else(|| panic!("{name} is staged: run `make -C tokenizer data`"))
    }

    /// The checkpoint reader refuses Gemma 4's file only for its pre-tokenizer,
    /// which does not enter a row's bytes. Without it, the reader's
    /// byte-fallback spelling must give this family's table row for row.
    #[test]
    fn the_checkpoint_reader_agrees_row_for_row_without_the_pre_tokenizer() {
        let mut raw = String::new();
        flate2::read::GzDecoder::new(artifact_json_gz().as_slice())
            .read_to_string(&mut raw)
            .expect("gemma tokenizer.json.gz must decompress to UTF-8");
        assert_eq!(
            crate::byte_level::vocabulary_from_tokenizer_json(&raw).err(),
            Some(crate::byte_level::ByteLevelVocabError::NotByteLevel(
                "a byte-fallback model's pre_tokenizer is not null"
            ))
        );

        let mut artifact: serde_json::Value =
            serde_json::from_str(&raw).expect("the artifact is JSON");
        artifact["pre_tokenizer"] = serde_json::Value::Null;
        let read = crate::byte_level::vocabulary_from_tokenizer_json(&artifact.to_string())
            .expect("the rest of the file is the byte-fallback shape");
        let vocab = gemma4_vocabulary();
        assert_eq!(read.lens(), vocab.lens(), "row boundaries");
        assert_eq!(read.bytes(), vocab.bytes(), "row bytes");
        assert_eq!(read.special_ids(), vocab.special_ids(), "special ids");
    }

    /// The table a grammar backend masks over must be the tokenizer's own bytes.
    /// A table that passed the U+2581 marker through would make a grammar match
    /// bytes the model never emits.
    #[test]
    fn the_vocabulary_carries_the_tokenizer_s_own_bytes() {
        let vocab = gemma4_vocabulary();
        let tok = gemma4();

        // The constant drives nothing here, so the tokenizer's own id count is
        // the independent witness.
        assert_eq!(tok.num_tokens(), GEMMA4_VOCAB_SIZE as usize);
        assert_eq!(vocab.len(), tok.num_tokens());

        // Gemma 4's ids are dense, so an empty row is an id whose bytes were not
        // recovered.
        let empty: Vec<usize> = vocab
            .rows()
            .enumerate()
            .filter_map(|(id, row)| row.is_empty().then_some(id))
            .collect();
        assert!(empty.is_empty(), "ids with no recovered bytes: {empty:?}");

        assert!(
            vocab
                .rows()
                .all(|row| !row.windows(METASPACE.len()).any(|w| w == METASPACE)),
            "no row may carry the metaspace marker"
        );

        for (id, bytes) in vocab.specials() {
            let content = tok
                .special_token_str(id)
                .expect("a marked id is a special token");
            assert_eq!(
                bytes,
                content.as_bytes(),
                "special {id} carries its content"
            );
        }
        assert!(!vocab.special_ids().is_empty(), "gemma4 has special tokens");
    }

    /// Word splitting must not move a single id.
    ///
    /// The argument is that a merge joins two symbols exactly when their
    /// concatenation is a vocabulary row, so a cut only changes the result if a
    /// row spans it -- and the rows that can span a word start are read out of
    /// the vocabulary. This is that argument checked rather than trusted, over
    /// the corpus, the adversarial strings, and the two shapes the guard exists
    /// for.
    #[test]
    fn word_splitting_encodes_exactly_as_one_merge_pass() {
        let tok = gemma4();

        let mut checked = 0usize;
        let mut check = |text: &str| {
            assert_eq!(
                tok.encode(text, None),
                tok.encode_whole_segment(text),
                "word split changed the ids for {text:?}"
            );
            checked += 1;
        };

        // The rows the guard is derived from, and their neighbourhoods.
        for text in [
            "a b",
            "a  b",
            "a   b",
            "  ",
            " ",
            "",
            "a",
            " a",
            "a ",
            // The one non-run row with an interior marker: `>_</`.
            "> </",
            "x> </y",
            "a> </b c",
            "> </ > </",
            " > </ ",
            // Runs at every position a cut could land in.
            "a  b  c",
            "  a",
            "a  ",
            "\u{2581}\u{2581}a",
            "a\u{2581}\u{2581}b",
            // Mixed scripts and marks, where the marker is not the only concern.
            "héllo wörld",
            "你好 世界",
            "a\u{0301} b",
            "🎓 x",
            "tab\there",
        ] {
            check(text);
        }

        // The shared corpus, whole and in slices, so a cut lands in every
        // offset of a real document rather than only at its start.
        let corpus =
            std::fs::read_to_string(tokenizer_testdata::agentic_dir().join("agentic_15k.txt"))
                .expect("the agentic corpus is checked in");
        check(&corpus);
        for start in (0..corpus.len().min(20_000)).step_by(311) {
            let mut end = (start + 997).min(corpus.len());
            while !corpus.is_char_boundary(end) {
                end -= 1;
            }
            let mut begin = start;
            while !corpus.is_char_boundary(begin) {
                begin -= 1;
            }
            check(&corpus[begin..end]);
        }

        // Adversarial strings, which reach codepoints the corpus never does.
        let mut rng = tokenizer_testdata::adversarial::Rng::new(0x9E37_79B9_7F4A_7C15);
        let mut buf = String::with_capacity(256);
        for _ in 0..20_000 * tokenizer_testdata::adversarial::scale() {
            rng.adversarial_string(40, &mut buf);
            check(&buf);
        }

        assert!(checked > 20_000, "only {checked} cases");
    }

    #[test]
    fn gemma4_constructs_lazily() {
        let tok = gemma4();
        let bpe = tok
            .applicative()
            .expect("gemma4 is on the applicative engine");
        assert!(bpe.vocab_size() >= 262_000);
        assert!(bpe.num_merges() >= 500_000);
    }

    #[test]
    fn gemma4_encodes_basic_hello_world() {
        // HF Tokenizers Python reference: "hello world" → [23391, 1902]
        assert_eq!(gemma4().encode("hello world", None), vec![23391, 1902]);
    }

    #[test]
    fn gemma4_encodes_empty_string() {
        assert!(gemma4().encode("", None).is_empty());
    }

    #[test]
    fn gemma4_emits_bos_for_literal_bos_special() {
        assert_eq!(gemma4().encode("<bos>", None), vec![2]);
    }

    #[test]
    fn gemma4_emits_special_inside_text() {
        // "the <bos> is here" → [1437, 236743, 2, 563, 1590] (HF reference)
        assert_eq!(
            gemma4().encode("the <bos> is here", None),
            vec![1437, 236743, 2, 563, 1590],
        );
    }

    #[test]
    fn public_split_apis_preserve_gemma4_text_and_ids() {
        let tok = gemma4();
        let text = "alpha beta  gamma <bos> delta> </epsilon zeta";
        let direct = tok.encode(text, None);

        let pieces: Vec<&str> = tok.split(text).collect();
        assert_eq!(pieces.concat(), text);
        let piece_ids: Vec<u32> = pieces
            .iter()
            .flat_map(|piece| tok.encode(piece, None))
            .collect();
        assert_eq!(piece_ids, direct);

        let special_pieces = tok.split_with_special(text, None);
        assert_eq!(special_pieces.concat(), text);
        let special_piece_ids: Vec<u32> = special_pieces
            .iter()
            .flat_map(|piece| tok.encode(piece, None))
            .collect();
        assert_eq!(special_piece_ids, direct);

        let chunks = tok.split_chunks(text, 12, None);
        assert_eq!(chunks.concat(), text);
        let chunk_ids: Vec<u32> = chunks
            .iter()
            .flat_map(|chunk| tok.encode(chunk, None))
            .collect();
        assert_eq!(chunk_ids, direct);

        let options = crate::ParallelOptions {
            min_batch_size: 1,
            max_threads: 2,
            ..Default::default()
        };
        let parallel_ids: Vec<u32> = tok
            .encode_split_chunks_parallel(text, 12, Some(options), None)
            .into_iter()
            .flatten()
            .collect();
        assert_eq!(parallel_ids, direct);
    }

    #[test]
    fn count_methods_match_gemma4_encode() {
        let tok = gemma4();
        for text in [
            " ",
            "two words",
            " leading",
            "trailing ",
            "two  spaces",
            "mixed 你好 text",
            "before <bos> after",
        ] {
            let encoded_len = tok.encode(text, None).len();
            assert_eq!(tok.count(text), encoded_len, "count diverged for {text:?}");
            assert_eq!(
                tok.count_till_limit(text, usize::MAX),
                Some(encoded_len),
                "unbounded limited count diverged for {text:?}"
            );
            assert_eq!(
                tok.count_till_limit(text, encoded_len),
                Some(encoded_len),
                "exact limit diverged for {text:?}"
            );
            assert_eq!(
                tok.count_till_limit(text, encoded_len - 1),
                None,
                "lower limit accepted {text:?}"
            );
        }
    }

    #[test]
    fn gemma4_decode_skip_strips_all_specials() {
        // Under skip_special_tokens=true every special is stripped — including
        // the structured-output delimiter <|think|>, matching HF/vLLM — while
        // the content text survives.
        let tok = gemma4();
        let think = tok.special_token_id("<|think|>").expect("think id");
        let bos = tok.special_token_id("<bos>").expect("bos id");
        let eos = tok.special_token_id("<eos>").expect("eos id");

        let mut ids = vec![bos, think];
        ids.extend(tok.encode("hello", None));
        ids.push(eos);

        let out = tok.decode_with(&ids, true);
        assert!(out.contains("hello"), "content survives: {out:?}");
        assert!(
            !out.contains("<|think|>"),
            "think stripped (HF parity): {out:?}"
        );
        assert!(!out.contains("<bos>"), "bos stripped: {out:?}");
        assert!(!out.contains("<eos>"), "eos stripped: {out:?}");

        // skip=false still emits everything.
        let full = tok.decode_with(&ids, false);
        assert!(full.contains("<bos>") && full.contains("<|think|>") && full.contains("<eos>"));
    }

    #[test]
    fn gemma4_specials_stripped_under_skip_kept_under_no_skip() {
        // HF/vLLM parity: every registered special — structured-output
        // delimiters (think/tool/channel) and control/multimodal tokens alike —
        // is stripped under skip_special_tokens=true, and emitted verbatim under
        // skip=false. (Validated end-to-end by the live HF parity harness.)
        let tok = gemma4();
        let specials = [
            "<|think|>",
            "<|tool>",
            "<tool|>",
            "<|tool_call>",
            "<tool_call|>",
            "<|tool_response>",
            "<tool_response|>",
            "<|channel>",
            "<channel|>",
            "<bos>",
            "<eos>",
            "<pad>",
            "<unk>",
            "<|turn>",
            "<turn|>",
            "<|image|>",
            "<|audio|>",
            "<|video|>",
        ];
        for name in specials {
            let id = tok
                .special_token_id(name)
                .unwrap_or_else(|| panic!("{name} should be a special token"));
            assert_eq!(
                tok.decode_with(&[id], true),
                "",
                "{name} must be stripped under skip_special_tokens (HF parity)"
            );
            assert_eq!(
                tok.decode_with(&[id], false),
                name,
                "{name} must decode to its literal under skip=false"
            );
        }
    }
}
