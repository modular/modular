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
//! Kimi K3: K2's vocabulary under eighteen new names.
//!
//! K3's `tiktoken.model` is byte-for-byte K2's, so the two share one merge table
//! (pinned by `vocab_fingerprints_distinguish_every_rank_table`). On top of it K3
//! re-spells eighteen of the 256 reserved ids, replacing K2's role and tool-call
//! markers with XTML tag delimiters, a message terminator and media markers.

use crate::{
    Artifact, Decoder, EngineSpec, FamilySpec, Match, Normalizer, Preserve, SegmenterSpec,
    SpecialsSource, SpecialsSpec, Tokenizer,
    families::{
        kimi_k2::{BLOB, PATTERN, PRESERVE_TOOL_CALL_FRAME, RECIPE},
        spec::Lazy,
    },
    reasoning::{EffortContract, EffortMap, EffortScale, ReasoningSpec, Toggle},
    scheme::Scheme,
};

/// `tokenizer_config.json`'s `bos_token`; the chat format never emits it.
pub const BOS_ID: u32 = 163584;
/// `tokenizer_config.json`'s `eos_token`. The chat format never emits it, and
/// generation stops on [`END_OF_MSG_ID`] instead.
pub const EOS_TOKEN_ID: u32 = 163585;

/// Terminates a rendered message and stops generation. This is `config.json`'s
/// `eos_token_id`, not `tokenizer_config.json`'s `eos_token` ([`EOS_TOKEN_ID`]): a
/// stop condition read from the tokenizer alone waits for a token that never comes.
pub const END_OF_MSG_ID: u32 = 163586;
/// Opens a tag: `<|open|>` NAME (` key="value"`)* `<|sep|>`.
pub const OPEN_ID: u32 = 163587;
/// Opens a closing tag: `<|close|>` NAME `<|sep|>`.
pub const CLOSE_ID: u32 = 163588;
/// Terminates a tag, opening or closing.
pub const SEP_ID: u32 = 163589;
/// Opens an image block: `<|media_begin|>image {w}x{h}<|media_content|>`.
pub const MEDIA_BEGIN_ID: u32 = 163602;
/// Ends an image block's dimension header.
pub const MEDIA_CONTENT_ID: u32 = 163603;
/// Closes an image block after its pad run.
pub const MEDIA_END_ID: u32 = 163604;
/// One image embedding row inside an image block.
pub const MEDIA_PAD_ID: u32 = 163605;

/// Special tokens Kimi-K3 (`moonshotai/Kimi-K3`) spells differently from K2 over the
/// same 163 840-entry vocab: same ids, different names, with some of K2's names
/// reverting to reserved placeholders. Read off the checkpoint's
/// `tokenizer_config.json` `added_tokens_decoder`, which `tokenization_kimi.py` layers
/// over `<|reserved_token_{id}|>` defaults.
const EXTRA_SPECIALS: &[(&str, u32)] = &[
    ("<|end_of_msg|>", END_OF_MSG_ID),
    ("<|open|>", OPEN_ID),
    ("<|close|>", CLOSE_ID),
    ("<|sep|>", SEP_ID),
    ("[start_header_id]", 163590),
    ("[end_header_id]", 163591),
    ("<|reserved_token_163594|>", 163594),
    ("<|reserved_token_163595|>", 163595),
    ("<|reserved_token_163596|>", 163596),
    ("<|reserved_token_163597|>", 163597),
    ("<|reserved_token_163598|>", 163598),
    ("<|reserved_token_163599|>", 163599),
    ("<|reserved_token_163601|>", 163601),
    ("<|media_begin|>", MEDIA_BEGIN_ID),
    ("<|media_content|>", MEDIA_CONTENT_ID),
    ("<|media_end|>", MEDIA_END_ID),
    ("<|media_pad|>", MEDIA_PAD_ID),
    ("<osagent_mode>", 163649),
];

/// The [`EXTRA_SPECIALS`] kept in decoded text under `skip_special_tokens=true`, so a
/// tool-call parser still sees the XTML delimiters. Slots K3 renamed back to reserved
/// are left out: nothing emits them, and preserving them would leak a placeholder name
/// into user-visible text. That is a deliberate deviation from HF, which renders all
/// eighteen and drops only `[BOS]`, `[EOS]`, `[EOT]`, `[UNK]` and `[PAD]`; K2 and K2.5
/// drop the placeholders the same way.
const PRESERVED_IDS: &[u32] = &[
    END_OF_MSG_ID,
    OPEN_ID,
    CLOSE_ID,
    SEP_ID,
    163590,
    163591,
    MEDIA_BEGIN_ID,
    MEDIA_CONTENT_ID,
    MEDIA_END_ID,
    MEDIA_PAD_ID,
    163649,
];

/// Kimi K3.
///
/// First in the registry, and its glued spellings are a rule of their own: a
/// released fixture names itself `kimi3`, which never clears the `kimi` token
/// gate the other Kimi rules use.
pub static KIMI_K3: FamilySpec = FamilySpec {
    name: "kimi-k3",
    matches: &[
        Match {
            name: "kimi-k3",
            any: &["kimi3", "kimi-3", "kimi_3", "kimik3"],
            ..Match::ANY
        },
        // A bare `k3` stays gated on `kimi`: widening it the way `gemma-4`
        // widens would let an unrelated `...-k3-...` name inherit XTML framing
        // and render a plausible but wrong prompt, where a misnamed checkpoint
        // instead fails loudly in Universal.
        Match {
            name: "kimi-k3",
            all: &["kimi"],
            any: &["k3", "k-3"],
            ..Match::ANY
        },
    ],
    artifact: Artifact {
        name: BLOB,
        recipe: RECIPE,
    },
    normalizer: Normalizer::None,
    segmenter: SegmenterSpec::Scheme {
        scheme: Scheme::KIMI,
        pattern: PATTERN,
    },
    engine: EngineSpec::Backtracking,
    decoder: Decoder::RAW,
    specials: SpecialsSpec {
        source: SpecialsSource::All,
        overrides: &[EXTRA_SPECIALS],
    },
    // K2's tool-call names are reserved again here, so the name rule finds
    // nothing and the XTML delimiters are named outright.
    preserved: Preserve {
        ids: PRESERVED_IDS,
        ..PRESERVE_TOOL_CALL_FRAME
    },
    templates: &[],
    reasoning: K3_REASONING,
    publishes_vocabulary: true,
    extra_roles: &[],
    prompt_bos: None,
    chat: None,
    lazy: Lazy::new(),
};

const K3_LOW: &str = "low";
const K3_HIGH: &str = "high";
const K3_MAX: &str = "max";

/// K3's reasoning contract, as `encoding_k3.py` implements it.
///
/// `accepts` is empty deliberately: the reference ignores `enable_thinking`
/// and the `enable_thinking_alias_*` goldens pin that, so listing it would
/// translate it onto `thinking` and change two prompts.
///
/// The ladder is the reference's validation, which refuses the `medium` its
/// own effort prose advertises. The client's `medium` rounds up to `high`
/// because K3's default is the top rung; rounding down would answer "a little
/// less than usual" with "much less".
pub const K3_REASONING: ReasoningSpec = ReasoningSpec {
    toggle: Toggle::Truthy {
        key: "thinking",
        // The reference gate is `is_none_or(python_truthy)`: absent means think.
        default: true,
    },
    accepts: &[],
    effort: EffortContract::Scale(EffortScale {
        key: "thinking_effort",
        ladder: &[K3_LOW, K3_HIGH, K3_MAX],
        default: K3_MAX,
        rejects_unknown: true,
        refuses_none: false,
        map: EffortMap {
            minimal: K3_LOW,
            low: K3_LOW,
            medium: K3_HIGH,
            high: K3_HIGH,
            xhigh: K3_MAX,
        },
    }),
};

/// The Kimi K3 tokenizer: K2's vocabulary and BPE with K3's names for the
/// eighteen ids it re-spells. Use it for K3 rather than
/// [`kimi_k2`](super::kimi_k2::kimi_k2) or [`kimi_k25`](super::kimi_k25::kimi_k25),
/// whose names decode a K3 stream as `<|im_user|>` where the model wrote
/// `<|open|>`.
#[must_use]
pub fn kimi_k3() -> &'static Tokenizer {
    KIMI_K3.load()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn published_vocabulary_covers_every_native_id() {
        let vocab = KIMI_K3
            .vocabulary()
            .expect("K3 publishes its complete table");
        let tokenizer = kimi_k3();
        assert_eq!(vocab.len(), 163_840);
        for (id, bytes) in vocab.rows().enumerate() {
            assert!(!bytes.is_empty(), "missing vocabulary row {id}");
            assert_eq!(
                bytes,
                tokenizer.decode_to_bytes(&[id as u32], false),
                "{id}"
            );
        }
        for &(_, id) in EXTRA_SPECIALS {
            assert!(vocab.special_ids().contains(&id), "{id}");
        }
    }

    #[test]
    fn extra_specials_match_ids() {
        // A rename that touched the emitted constants but not the registered table
        // would emit a tag delimiter the model never saw.
        for (name, id) in [
            ("<|end_of_msg|>", END_OF_MSG_ID),
            ("<|open|>", OPEN_ID),
            ("<|close|>", CLOSE_ID),
            ("<|sep|>", SEP_ID),
        ] {
            assert_eq!(
                EXTRA_SPECIALS
                    .iter()
                    .find_map(|&(n, v)| (n == name).then_some(v)),
                Some(id),
                "{name} id drifted from the vocab table"
            );
        }
        for id in PRESERVED_IDS {
            assert!(
                EXTRA_SPECIALS.iter().any(|(_, i)| i == id),
                "preserved id {id} is not one of K3's own specials"
            );
        }
    }

    #[test]
    fn bos_eos_resolve_the_way_the_checkpoint_tokenizer_does() {
        // Cross-checked against what a K3 checkpoint's remote code prints on load:
        // "#words: 163840 - BOS ID: 163584 - EOS ID: 163585".
        let k3 = kimi_k3();
        let specials = k3.special_tokens().expect("K3 exposes special tokens");
        assert_eq!(specials.get("[BOS]").copied(), Some(BOS_ID));
        assert_eq!(specials.get("[EOS]").copied(), Some(EOS_TOKEN_ID));
        // 163584 BPE ranks + 256 reserved slots is `#words` and `text_config.vocab_size`.
        assert_eq!(k3.num_tokens() as u32 + 256, 163_840);

        // Generation stops on `<|end_of_msg|>`, never on the tokenizer's `[EOS]`.
        assert_ne!(EOS_TOKEN_ID, END_OF_MSG_ID);
        assert_eq!(specials.get("<|end_of_msg|>").copied(), Some(END_OF_MSG_ID));
    }

    #[test]
    fn k3_respells_the_ids_k2_names_differently() {
        let k2 = crate::kimi_k2();
        let k3 = kimi_k3();
        // Why K3 needs its own tokenizer: K2's names render `<|im_user|>` where the
        // model wrote `<|open|>`.
        assert_eq!(k3.decode_with(&[OPEN_ID], false), "<|open|>");
        assert_eq!(k2.decode_with(&[OPEN_ID], false), "<|im_user|>");
        // K2's tool-call frame markers are reserved again in K3, so their strings
        // must byte-split rather than resolve to K2's ids.
        assert!(!k3.encode("<|tool_call_begin|>", None).contains(&163597));
        assert!(k2.encode("<|tool_call_begin|>", None).contains(&163597));
    }

    #[test]
    fn xtml_delimiters_survive_skip_special_tokens() {
        // HF's decode keeps the delimiters under `skip_special_tokens=true` and drops
        // `[EOS]`.
        let k3 = kimi_k3();
        assert_eq!(
            k3.decode_with(&[OPEN_ID, CLOSE_ID, SEP_ID, END_OF_MSG_ID], true),
            "<|open|><|close|><|sep|><|end_of_msg|>"
        );
        assert_eq!(k3.decode_with(&[EOS_TOKEN_ID], true), "");
    }
    #[test]
    fn published_vocabulary_preserves_native_media_ids_and_excludes_placeholder() {
        let vocab = KIMI_K3
            .vocabulary()
            .expect("K3 media requires its native vocabulary");
        assert_eq!(vocab.len(), 163_840);
        assert_eq!(vocab.len() as u32, KIMI_K3.id_upper_bound());
        assert!(std::ptr::eq(vocab, KIMI_K3.vocabulary().unwrap()));
        let mut offset = 0;
        for (id, &len) in vocab.lens().iter().enumerate() {
            let bytes = &vocab.bytes()[offset..offset + len as usize];
            assert_ne!(bytes, b"<|kimi_image_placeholder|>");
            if (MEDIA_BEGIN_ID..=MEDIA_PAD_ID).contains(&(id as u32)) {
                let text = match id as u32 {
                    MEDIA_BEGIN_ID => "<|media_begin|>",
                    MEDIA_CONTENT_ID => "<|media_content|>",
                    MEDIA_END_ID => "<|media_end|>",
                    _ => "<|media_pad|>",
                };
                assert_eq!(bytes, text.as_bytes());
                assert_eq!(kimi_k3().special_token_id(text), Some(id as u32));
                assert!(vocab.special_ids().contains(&(id as u32)));
            }
            offset += len as usize;
        }
    }
}
