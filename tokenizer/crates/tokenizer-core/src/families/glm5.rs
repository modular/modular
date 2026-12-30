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
//! GLM-5: Llama 3's pattern over GLM's own byte-level BPE, with 36 added tokens.
//!
//! The checkpoint's `tokenizer.json` is a tiktoken rank table converted by transformers,
//! with `ignore_merges: true`. It is not id-topological: 56,373 merges have an operand
//! that outranks the result, so it runs on the rank-priority engine over the converter's
//! merge list. A whole pre-token that is a row is that row, and 893 rows are reachable
//! only that way; backtracking would also emit them inside longer pieces.

use bpe::applicative::PiecePath;

use crate::{
    Artifact, Decoder, EngineSpec, FamilySpec, Match, Normalizer, Preserve, SegmenterSpec,
    SpecialsSource, SpecialsSpec, Tokenizer, Vocabulary,
    families::{
        chat::{BuiltinPatch, ChatFlavor, ChatSpec, Environment, TemplatePatch},
        checkpoints::GLM_5_3,
        spec::{Lazy, TemplateSpec},
    },
    reasoning::ReasoningSpec,
    scheme::Scheme,
    tables::{AddedRecipe, Recipe, VocabRecipe},
};

/// `zai-org/GLM-5.3`'s `tokenizer.json` vocab as a rank table, compiled with the merges
/// the converter derives from it.
const BLOB: &str = "glm5";

/// Where the tables come from in a checkpoint being served.
const RECIPE: Recipe = Recipe {
    vocab: VocabRecipe::ConvertedRanks,
    added: AddedRecipe::TokenizerJson,
};

/// The checkpoint's `Split` regex, byte-identical to Llama 3's.
const PATTERN: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// 154,820 model rows plus 36 added tokens at 154,820-154,855. The model's
/// `vocab_size` pads this to 154,880; HF drops those ids on decode.
pub const GLM5_VOCAB_SIZE: u32 = 154_856;

/// GLM-5.3 and its quants. One `tokenizer.json` serves 5.1 through 5.3-Flash.
/// GLM-5.3's template, its tool-result ordering made linear, rendered with
/// Python's `strip`, and keeping earlier reasoning by default.
pub static GLM5_CHAT: ChatSpec = ChatSpec {
    encoder: "glm5",
    flavors: &[ChatFlavor {
        kwarg_defaults: GLM_5_3.defaults,
        ..ChatFlavor::only("glm-5.3")
    }],
    environment: Environment::ReferenceWithPythonStrip,
    patches: &[TemplatePatch::Builtin(BuiltinPatch::LinearToolResults)],
    orders_tool_results: true,
    ..ChatSpec::PLAIN
};

pub static GLM5: FamilySpec = FamilySpec {
    name: "glm5",
    // 5.3 alone: every other GLM ships this vocab under a template of its own, and
    // stays on Universal until that template is vendored here. Flash is a different
    // model with its own template.
    matches: &[Match {
        name: "glm5",
        repo_prefix: &["glm-5.3"],
        repo_none: &["flash"],
        ..Match::ANY
    }],
    artifact: Artifact {
        name: BLOB,
        recipe: RECIPE,
    },
    normalizer: Normalizer::None,
    segmenter: SegmenterSpec::Scheme {
        scheme: Scheme::LLAMA3,
        pattern: PATTERN,
    },
    engine: EngineSpec::Applicative(PiecePath::Bytes),
    decoder: Decoder::RAW,
    specials: SpecialsSpec {
        source: SpecialsSource::All,
        overrides: &[],
    },
    // The think, tool-call, argument, fim and box markers are `special: false`; HF
    // keeps exactly those.
    preserved: Preserve::NON_SPECIAL,
    templates: &[TemplateSpec {
        label: "glm-5.3",
        sha256: "0e2b6268ac54f04d2bc1157e8cfb896cb66f25c0b5e319ea12e56014c3914f24",
        source: None,
        reasoning: Some(GLM_5_3.reasoning),
    }],
    reasoning: ReasoningSpec::NONE,
    publishes_vocabulary: true,
    extra_roles: &[],
    prompt_bos: None,
    chat: Some(&GLM5_CHAT),
    lazy: Lazy::new(),
};

/// The shared GLM-5 tokenizer. Thread-safe; later calls are O(1).
#[must_use]
pub fn glm5() -> &'static Tokenizer {
    GLM5.load()
}

/// Built from the rows the encoder emits, so a grammar mask agrees with it.
#[must_use]
pub fn glm5_vocabulary() -> &'static Vocabulary {
    GLM5.vocabulary()
        .expect("glm5 publishes a vocabulary table")
}

#[cfg(test)]
mod tests {
    use bpe::blob::Section;

    use super::*;

    #[test]
    fn the_embedded_artifact_is_the_glm_bpe_on_the_applicative_engine() {
        let tok = glm5();
        let bpe = tok.applicative().expect("glm is not id-topological");
        assert_eq!(bpe.piece_path(), PiecePath::Bytes);
        assert_eq!(bpe.num_merges(), 321_649, "the converter's merges");
        assert_eq!(tok.num_tokens(), 154_820, "model rows");

        let added = GLM5.added_tokens();
        assert_eq!(added.len(), 36, "added tokens");
        assert_eq!(
            added.iter().map(|(_, id, _)| *id).collect::<Vec<u32>>(),
            (154_820..GLM5_VOCAB_SIZE).collect::<Vec<u32>>(),
            "added tokens sit contiguously past the model rows"
        );
        let preserved: Vec<u32> = (0..GLM5_VOCAB_SIZE)
            .filter(|&id| tok.preserves_special_id(id))
            .collect();
        assert_eq!(
            preserved,
            (154_838..GLM5_VOCAB_SIZE).collect::<Vec<u32>>(),
            "the 18 `special: false` markers a decode must keep"
        );
        for (content, id) in [
            ("<|endoftext|>", 154_820u32),
            ("[gMASK]", 154_822),
            ("<sop>", 154_824),
            ("<|system|>", 154_826),
            ("<|user|>", 154_827),
            ("<|assistant|>", 154_828),
            ("<|observation|>", 154_829),
            ("<think>", 154_841),
            ("</think>", 154_842),
            ("<tool_call>", 154_843),
            ("</tool_call>", 154_844),
            ("<tool_response>", 154_845),
            ("</tool_response>", 154_846),
            ("<arg_key>", 154_847),
            ("</arg_key>", 154_848),
            ("<arg_value>", 154_849),
            ("</arg_value>", 154_850),
            ("/nothink", 154_851),
            ("<|video|>", 154_855),
        ] {
            assert_eq!(tok.encode(content, None), vec![id], "{content}");
        }
    }

    #[test]
    fn the_vocabulary_is_the_encoder_s_rows_plus_the_added_tokens() {
        let vocab = glm5_vocabulary();
        let tok = glm5();
        assert_eq!(vocab.len(), GLM5_VOCAB_SIZE as usize, "rows");
        assert_eq!(GLM5.id_upper_bound(), GLM5_VOCAB_SIZE);

        let rows: Vec<&[u8]> = vocab.rows().collect();
        for id in 0..tok.num_tokens() as u32 {
            assert_eq!(rows[id as usize], tok.token_bytes(id), "model row {id}");
        }
        for (content, id, _) in GLM5.added_tokens() {
            assert_eq!(
                rows[id as usize],
                content.as_bytes(),
                "added token {content}"
            );
        }
        assert_eq!(
            vocab.special_ids(),
            (154_820..154_838).collect::<Vec<u32>>().as_slice(),
            "the 18 `special: true` ids no byte-level grammar may match"
        );

        let mut digest = xxhash_rust::xxh3::Xxh3::new();
        digest.update(vocab.bytes());
        for len in vocab.lens() {
            digest.update(&len.to_le_bytes());
        }
        assert_eq!(
            digest.digest(),
            0x7e93_e6ec_3891_b56a,
            "glm5 vocabulary digest"
        );
    }

    #[test]
    fn the_pattern_is_the_checkpoint_s_and_llama3_s() {
        // `pre_tokenizer.pretokenizers[0].pattern.Regex`, verbatim from `tokenizer.json`.
        const REFERENCE: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
        assert_eq!(PATTERN, REFERENCE);
        let SegmenterSpec::Scheme { pattern, .. } = crate::families::llama3::LLAMA3.segmenter
        else {
            unreachable!("llama3 carries a scheme");
        };
        assert_eq!(PATTERN, pattern);
        assert_eq!(GLM5.blob().text(Section::PretokenizerPattern), None);
    }

    /// Expected ids from HF `tokenizers` over the checkpoint's `tokenizer.json`.
    #[test]
    fn digits_split_in_threes_and_text_is_not_normalized() {
        let tok = glm5();
        assert_eq!(tok.encode("hi", None), vec![6023], "no BOS");
        assert_eq!(tok.encode("1234567", None), vec![108_714, 100_461, 21, 22]);
        assert_eq!(tok.encode("cafe\u{301}", None), vec![924, 1859, 53_481]);
        assert_eq!(tok.encode("caf\u{e9}", None), vec![924, 58_451]);
    }

    /// 19 bytes, past the piece length the encoder may cut at, and its merges spell it
    /// as three rows: only the whole-piece hit reaches it.
    #[test]
    fn a_row_only_ignore_merges_reaches_encodes_whole() {
        assert_eq!(glm5().encode(" качестве", None), vec![129_517]);
        assert_eq!(
            glm5().encode("use /nothinking now", None),
            vec![810, 220, 154_851, 287, 1431]
        );
    }
}
