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
//! Generic [`Vocabulary`] reader for BPE `tokenizer.json` files whose vocab
//! strings spell their own bytes.
//!
//! Two shapes qualify, and byte recovery is a property of the file's shape,
//! checked here:
//!
//! - Byte-level BPE (GPT-2, Qwen, Llama 3, ...): a `BPE` model without byte
//!   fallback whose decoder is `ByteLevel`. Each byte of a token is one
//!   character of a fixed 256-character alphabet.
//! - SentencePiece-style BPE with byte fallback: a `BPE` model with
//!   `byte_fallback`, a normalizer that writes each space as U+2581, no
//!   pre-tokenizer, and the decoder `Replace(U+2581, " ")`, `ByteFallback`,
//!   `Fuse`. A token's bytes are what that decoder makes of it alone: each
//!   U+2581 becomes a space, and a `<0xHH>` row becomes the byte it names.
//!
//! Neither needs a per-model table or the merges. Anything else is refused
//! rather than guessed, because a vocabulary built from guessed bytes lets a
//! grammar mask allow tokens it should forbid. Gemma 4 declares a
//! pre-tokenizer, so its file is refused here and its family publishes a
//! compiled table instead ([`crate::gemma4`]).

use std::{
    collections::{BTreeMap, HashMap},
    fmt::Display,
    sync::LazyLock,
};

use serde_json::{Value, json};

// Re-exported so a consumer of this reader can name what it returns without
// also depending on the crate root.
pub use crate::{Vocabulary, VocabularyError};

/// GPT-2's byte-to-unicode table inverted: the character a byte-level vocab
/// string spells a byte as, back to the byte. Bytes that are printable and not
/// whitespace map to themselves; the remaining 68 map, ascending, to
/// `U+0100 + n` (so `Ġ` is the space and `Ċ` the newline).
static CHAR_TO_BYTE: LazyLock<HashMap<char, u8>> = LazyLock::new(|| {
    let mut map = HashMap::with_capacity(256);
    let mut escapes = 0;
    for b in 0..=255u8 {
        let c = match b {
            b'!'..=b'~' | 0xA1..=0xAC | 0xAE..=0xFF => char::from(b),
            _ => {
                let c = char::from_u32(0x100 + escapes).expect("below the surrogate range");
                escapes += 1;
                c
            }
        };
        map.insert(c, b);
    }
    map
});

/// The bytes a byte-level vocab string spells, or `None` outside the alphabet.
/// Keying on `str::as_bytes` instead finds 94 of Qwen 3.5's 256 single-byte rows.
pub(crate) fn decode_byte_level_str(s: &str) -> Option<Vec<u8>> {
    let mut bytes = Vec::with_capacity(s.len());
    for ch in s.chars() {
        bytes.push(*CHAR_TO_BYTE.get(&ch)?);
    }
    Some(bytes)
}

/// Why a `tokenizer.json` yields no vocabulary.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ByteLevelVocabError {
    /// The file is not JSON in the `tokenizer.json` shape.
    Json(String),
    /// The file describes a tokenizer of neither shape this reader recovers
    /// bytes from, so decoding its vocab strings here would be a guess.
    NotByteLevel(&'static str),
    /// A vocab string carries a character outside the byte-level alphabet,
    /// which contradicts the declared `ByteLevel` decoder.
    UnmappableChar { id: u32, ch: char },
    /// Two entries of the same source claim one id.
    DuplicateId { id: u32 },
    /// Two `added_tokens` entries claim one id. Unlike `DuplicateId`, an added token
    /// legitimately overrides a base vocab row with the same id — this is two entries
    /// within `added_tokens` itself disagreeing on which bytes that id spells.
    DuplicateAddedTokenId { id: u32 },
    /// The ids do not cover `0..len` — a row boundary a mask consumer indexes
    /// by would be ambiguous.
    SparseIds { missing: u32, len: usize },
    /// The assembled parts disagree (unreachable when the checks above pass).
    Inconsistent(VocabularyError),
}

impl Display for ByteLevelVocabError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Json(e) => write!(f, "tokenizer.json does not parse: {e}"),
            Self::NotByteLevel(what) => {
                write!(f, "no exact byte spelling for this tokenizer: {what}")
            }
            Self::UnmappableChar { id, ch } => write!(
                f,
                "token {id} carries {ch:?}, outside the byte-level alphabet"
            ),
            Self::DuplicateId { id } => write!(f, "two entries claim token id {id}"),
            Self::DuplicateAddedTokenId { id } => {
                write!(f, "two added_tokens entries claim id {id}")
            }
            Self::SparseIds { missing, len } => {
                write!(f, "no token claims id {missing} of {len}")
            }
            Self::Inconsistent(e) => write!(f, "assembled vocabulary is inconsistent: {e}"),
        }
    }
}

impl std::error::Error for ByteLevelVocabError {}

/// Read a [`Vocabulary`] out of a `tokenizer.json` alone. Reads short when
/// `tokenizer_config.json` declares added tokens this file omits (Qwen 3.5 and
/// 3.6 lose 7 rows); prefer [`vocabulary_from_checkpoint`].
///
/// # Errors
///
/// As [`vocabulary_from_checkpoint`].
pub fn vocabulary_from_tokenizer_json(json: &str) -> Result<Vocabulary, ByteLevelVocabError> {
    vocabulary_from_checkpoint(json, None)
}

/// Read a [`Vocabulary`] out of a checkpoint's `tokenizer.json`, taking added tokens
/// from its `added_tokens` and `tokenizer_config.json`'s `added_tokens_decoder`.
///
/// Ordinary rows are the vocab strings decoded through the file's
/// [`Spelling`]. HF's decode runs added tokens through the same decoder, so
/// they are decoded the same way, except that a byte-level added token whose
/// content leaves the alphabet keeps its literal UTF-8 bytes, as HF's
/// `ByteLevel` decoder does. An added token overrides a vocab entry with the
/// same id; ids marked `special` become the table's special ids.
///
/// Neither file is authoritative alone: Qwen 3.5 lists 26 added tokens in
/// `tokenizer.json` and 33 in the config, `RadixArk/Qwen3.8-27B-NVFP4` the reverse.
/// The config is read second, so it wins a disagreement.
///
/// # Errors
///
/// [`ByteLevelVocabError`] when the file has neither shape the module names,
/// or when its entries contradict its shape. A byte-level vocab row outside the
/// alphabet is tolerated only when an added token overrides its id, and such a
/// row is skipped before the duplicate-id check, so it is not counted there.
pub fn vocabulary_from_checkpoint(
    tokenizer_json: &str,
    tokenizer_config_json: Option<&str>,
) -> Result<Vocabulary, ByteLevelVocabError> {
    let parsed: Value = serde_json::from_str(tokenizer_json)
        .map_err(|e| ByteLevelVocabError::Json(e.to_string()))?;

    let spelling = Spelling::of(&parsed)?;
    let vocab = parsed["model"]["vocab"]
        .as_object()
        .ok_or(ByteLevelVocabError::NotByteLevel(
            "model.vocab is not an object",
        ))?;

    let mut rows: HashMap<u32, Vec<u8>> = HashMap::with_capacity(vocab.len());
    // DeepSeek V4.1 repeats its special tokens as vocab strings (`<｜begin▁of▁sentence｜>`
    // is row 0), which are no byte-level spelling. An added token overrides its row, so
    // the refusal waits until we know no added token does. Only one that spells the row
    // exactly counts: any other content puts a different string at that id.
    let mut unmappable: Vec<(u32, char, &str)> = Vec::new();
    for (token, id) in vocab {
        let id = id
            .as_u64()
            .and_then(|id| u32::try_from(id).ok())
            .ok_or(ByteLevelVocabError::NotByteLevel("a vocab id is not a u32"))?;
        let Some(bytes) = spelling.row(token) else {
            let ch = token
                .chars()
                .find(|ch| !CHAR_TO_BYTE.contains_key(ch))
                .expect("a refused decode names the character that refused it");
            unmappable.push((id, ch, token));
            continue;
        };
        if rows.insert(id, bytes).is_some() {
            return Err(ByteLevelVocabError::DuplicateId { id });
        }
    }

    let mut added: BTreeMap<u32, AddedToken> = BTreeMap::new();
    for entry in parsed["added_tokens"].as_array().into_iter().flatten() {
        let id = entry["id"]
            .as_u64()
            .and_then(|id| u32::try_from(id).ok())
            .ok_or(ByteLevelVocabError::NotByteLevel(
                "an added_tokens id is not a u32",
            ))?;
        // Two entries within `added_tokens` disagreeing, not the config overriding.
        if added
            .insert(id, added_token_row(entry, spelling)?)
            .is_some()
        {
            return Err(ByteLevelVocabError::DuplicateAddedTokenId { id });
        }
    }
    if let Some(config) = tokenizer_config_json {
        let config: Value =
            serde_json::from_str(config).map_err(|e| ByteLevelVocabError::Json(e.to_string()))?;
        if let Some(decoder) = config["added_tokens_decoder"].as_object() {
            for (id, entry) in decoder {
                let id = id.parse::<u32>().map_err(|_| {
                    ByteLevelVocabError::NotByteLevel("an added_tokens_decoder key is not a u32 id")
                })?;
                added.insert(id, added_token_row(entry, spelling)?);
            }
        }
    }

    if let Some(&(id, ch, _)) = unmappable
        .iter()
        .find(|(id, _, token)| added.get(id).is_none_or(|added| added.content != *token))
    {
        return Err(ByteLevelVocabError::UnmappableChar { id, ch });
    }

    // The map is ordered, so `special_ids` ascends.
    let mut special_ids = Vec::new();
    for (id, AddedToken { bytes, special, .. }) in added {
        rows.insert(id, bytes);
        if special {
            special_ids.push(id);
        }
    }

    let len = rows.len();
    let count = u32::try_from(len)
        .map_err(|_| ByteLevelVocabError::NotByteLevel("more tokens than a u32 id can address"))?;
    let mut bytes = Vec::new();
    let mut lens = Vec::with_capacity(len);
    for id in 0..count {
        let row = rows
            .get(&id)
            .ok_or(ByteLevelVocabError::SparseIds { missing: id, len })?;
        bytes.extend_from_slice(row);
        lens.push(u32::try_from(row.len()).expect("a token is far shorter than 4 GiB"));
    }

    Vocabulary::new(bytes, lens, special_ids).map_err(ByteLevelVocabError::Inconsistent)
}

/// How the file's vocab strings spell their tokens' bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Spelling {
    /// One character of GPT-2's 256-character alphabet per byte.
    ByteLevel,
    /// Text with U+2581 for each space, and `<0xHH>` for a byte no row holds.
    ByteFallback,
}

/// The `Replace` steps that write and undo the metaspace marker, as HF
/// serializes them.
fn metaspace_replace(from: &str, to: &str) -> Value {
    json!({"type": "Replace", "pattern": {"String": from}, "content": to})
}

impl Spelling {
    /// The spelling `parsed` declares. Values are compared whole, so an extra
    /// field or another pattern kind refuses rather than being ignored.
    fn of(parsed: &Value) -> Result<Self, ByteLevelVocabError> {
        let refuse = |what| Err(ByteLevelVocabError::NotByteLevel(what));
        if parsed["model"]["type"].as_str() != Some("BPE") {
            return refuse("model.type is not BPE");
        }
        if parsed["model"]["byte_fallback"].as_bool() != Some(true) {
            if parsed["decoder"]["type"].as_str() != Some("ByteLevel") {
                return refuse("decoder.type is not ByteLevel");
            }
            return Ok(Self::ByteLevel);
        }
        // The normalizer and pre-tokenizer do not enter a row's bytes. They
        // are checked so that the reader admits only the shape it was proven
        // on against HF.
        if parsed["normalizer"] != metaspace_replace(" ", "\u{2581}") {
            return refuse(
                "a byte-fallback model's normalizer is not Replace(\" \", \"\u{2581}\")",
            );
        }
        if !parsed["pre_tokenizer"].is_null() {
            return refuse("a byte-fallback model's pre_tokenizer is not null");
        }
        let decoder = json!({
            "type": "Sequence",
            "decoders": [
                metaspace_replace("\u{2581}", " "),
                {"type": "ByteFallback"},
                {"type": "Fuse"},
            ],
        });
        if parsed["decoder"] != decoder {
            return refuse(
                "a byte-fallback model's decoder is not Replace(\"\u{2581}\", \" \"), ByteFallback, \
                 Fuse",
            );
        }
        Ok(Self::ByteFallback)
    }

    /// A vocab row's bytes, or `None` when a byte-level string leaves the alphabet.
    fn row(self, token: &str) -> Option<Vec<u8>> {
        match self {
            Self::ByteLevel => decode_byte_level_str(token),
            Self::ByteFallback => Some(byte_fallback_bytes(token)),
        }
    }

    fn added_token(self, content: &str) -> Vec<u8> {
        match self {
            Self::ByteLevel => added_token_bytes(content),
            Self::ByteFallback => byte_fallback_bytes(content),
        }
    }
}

/// What the decoder `Replace(U+2581, " ")`, `ByteFallback`, `Fuse` makes of one
/// token: the marker becomes a space, and then a `<0xHH>` token becomes its
/// byte. `Fuse` joins tokens and changes none.
fn byte_fallback_bytes(token: &str) -> Vec<u8> {
    let text = token.replace('\u{2581}', " ");
    match fallback_byte(text.as_bytes()) {
        Some(byte) => vec![byte],
        None => text.into_bytes(),
    }
}

/// The byte a `<0xHH>` token names, by HF's `ByteFallback` test: six bytes with
/// that prefix and suffix whose middle two parse as a hexadecimal `u8`. HF's
/// parse is `u8::from_str_radix` too, so lower-case digits and a leading `+`
/// pass here as they do there.
fn fallback_byte(token: &[u8]) -> Option<u8> {
    let digits = token.strip_prefix(b"<0x")?.strip_suffix(b">")?;
    if digits.len() != 2 {
        return None;
    }
    u8::from_str_radix(std::str::from_utf8(digits).ok()?, 16).ok()
}

struct AddedToken {
    content: String,
    bytes: Vec<u8>,
    special: bool,
}

/// One added token as declared; the declarations differ only in id placement.
fn added_token_row(entry: &Value, spelling: Spelling) -> Result<AddedToken, ByteLevelVocabError> {
    let content = entry["content"]
        .as_str()
        .ok_or(ByteLevelVocabError::NotByteLevel(
            "an added_tokens content is not a string",
        ))?;
    let special = entry["special"]
        .as_bool()
        .ok_or(ByteLevelVocabError::NotByteLevel(
            "an added_tokens special is not a boolean",
        ))?;
    Ok(AddedToken {
        content: content.to_owned(),
        bytes: spelling.added_token(content),
        special,
    })
}

/// An added token's bytes, matching HF's `ByteLevel::decode_chain`: map every character
/// through the alphabet if all of them fit, otherwise keep the content's own UTF-8 bytes.
/// Most added tokens (`<|im_start|>`, ...) are plain ASCII, where both spellings agree; this
/// only changes the answer for content built entirely from the alphabet's non-ASCII range,
/// e.g. a single `"¥"`.
pub(crate) fn added_token_bytes(content: &str) -> Vec<u8> {
    decode_byte_level_str(content).unwrap_or_else(|| content.as_bytes().to_vec())
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    fn tokenizer_json(model: Value, decoder: Value, added: Value) -> String {
        json!({
            "model": model,
            "decoder": decoder,
            "added_tokens": added,
        })
        .to_string()
    }

    fn byte_level(vocab: Value, added: Value) -> String {
        tokenizer_json(
            json!({"type": "BPE", "byte_fallback": false, "vocab": vocab}),
            json!({"type": "ByteLevel"}),
            added,
        )
    }

    #[test]
    fn recovers_bytes_through_the_byte_level_alphabet() {
        // "Ġhello" is " hello", "ä½ł" is 你's three UTF-8 bytes, "Ċ" is a
        // newline — the three spellings the alphabet exists for.
        let vocab = vocabulary_from_tokenizer_json(&byte_level(
            json!({"!": 0, "Ġhello": 1, "ä½ł": 2, "Ċ": 3}),
            json!([
                {"id": 4, "content": "<|eos|>", "special": true},
                {"id": 5, "content": "<tool_call>", "special": false},
            ]),
        ))
        .expect("a well-formed byte-level tokenizer");

        assert_eq!(
            vocab.rows().collect::<Vec<_>>(),
            vec![
                &b"!"[..],
                b" hello",
                "\u{4f60}".as_bytes(),
                b"\n",
                b"<|eos|>",
                b"<tool_call>",
            ]
        );
        // Only the `special: true` added token is beyond a grammar's reach;
        // `<tool_call>` stays matchable content.
        assert_eq!(vocab.special_ids(), &[4]);
    }

    fn config(decoder: Value) -> String {
        json!({"added_tokens_decoder": decoder}).to_string()
    }

    #[test]
    fn the_config_s_decoder_supplies_the_rows_tokenizer_json_omits() {
        let tokenizer = byte_level(
            json!({"a": 0}),
            json!([{"id": 1, "content": "<|im_start|>", "special": true}]),
        );
        let short = vocabulary_from_tokenizer_json(&tokenizer).expect("byte-level");
        assert_eq!(
            short.len(),
            2,
            "tokenizer.json alone stops at its own last id"
        );

        let full = vocabulary_from_checkpoint(
            &tokenizer,
            Some(&config(json!({
                "1": {"content": "<|im_start|>", "special": true},
                "2": {"content": "<|audio_pad|>", "special": true},
            }))),
        )
        .expect("byte-level");
        assert_eq!(
            full.rows().collect::<Vec<_>>(),
            vec![&b"a"[..], b"<|im_start|>", b"<|audio_pad|>"]
        );
        assert_eq!(full.special_ids(), &[1, 2]);
    }

    #[test]
    fn the_config_s_decoder_settles_a_disagreement_with_tokenizer_json() {
        let vocab = vocabulary_from_checkpoint(
            &byte_level(
                json!({"a": 0}),
                json!([{"id": 1, "content": "<tool_call>", "special": true}]),
            ),
            Some(&config(json!({
                "1": {"content": "<tool_call>", "special": false},
            }))),
        )
        .expect("byte-level");
        assert_eq!(vocab.len(), 2);
        assert!(
            vocab.special_ids().is_empty(),
            "the config demoted the id, so no grammar-forbidden id remains"
        );
    }

    #[test]
    fn refuses_a_decoder_key_that_does_not_name_an_id() {
        assert!(matches!(
            vocabulary_from_checkpoint(
                &byte_level(json!({"a": 0}), json!([])),
                Some(&config(
                    json!({"<pad>": {"content": "<pad>", "special": true}})
                )),
            ),
            Err(ByteLevelVocabError::NotByteLevel(
                "an added_tokens_decoder key is not a u32 id"
            ))
        ));
    }

    #[test]
    fn a_config_without_a_decoder_leaves_tokenizer_json_alone() {
        let tokenizer = byte_level(
            json!({"a": 0}),
            json!([{"id": 1, "content": "<|eos|>", "special": true}]),
        );
        let with_config = vocabulary_from_checkpoint(&tokenizer, Some("{}")).expect("byte-level");
        let without = vocabulary_from_tokenizer_json(&tokenizer).expect("byte-level");
        assert_eq!(with_config.bytes(), without.bytes());
        assert_eq!(with_config.special_ids(), without.special_ids());
    }

    #[test]
    fn an_added_token_overrides_the_vocab_row_with_its_id() {
        let vocab = vocabulary_from_tokenizer_json(&byte_level(
            json!({"A": 0}),
            json!([{"id": 0, "content": "<pad>", "special": true}]),
        ))
        .expect("added tokens take precedence");
        assert_eq!(vocab.rows().collect::<Vec<_>>(), vec![&b"<pad>"[..]]);
        assert_eq!(vocab.special_ids(), &[0]);
    }

    #[test]
    fn an_added_token_maps_through_the_byte_level_alphabet_when_every_char_fits() {
        // "¥" (U+00A5) and "°" (U+00B0) both sit in the alphabet's self-mapped
        // Latin-1-supplement range, so the real decoder emits their single
        // mapped bytes, not their two-byte UTF-8 spellings.
        let vocab = vocabulary_from_tokenizer_json(&byte_level(
            json!({"A": 0}),
            json!([
                {"id": 1, "content": "¥", "special": false},
                {"id": 2, "content": "°C", "special": false},
            ]),
        ))
        .expect("added token content is byte-level mappable");
        assert_eq!(
            vocab.rows().collect::<Vec<_>>(),
            vec![&b"A"[..], &[0xA5][..], &[0xB0, b'C'][..]]
        );
    }

    #[test]
    fn an_added_token_falls_back_to_utf8_bytes_when_a_char_is_unmappable() {
        // 你 sits outside the 256-entry alphabet entirely, so this added token
        // keeps its literal UTF-8 bytes, same as before this file mapped
        // added tokens at all.
        let vocab = vocabulary_from_tokenizer_json(&byte_level(
            json!({"A": 0}),
            json!([{"id": 1, "content": "<你>", "special": false}]),
        ))
        .expect("added token falls back to literal bytes");
        assert_eq!(
            vocab.rows().collect::<Vec<_>>(),
            vec![&b"A"[..], "<你>".as_bytes()]
        );
    }

    #[test]
    fn refuses_every_shape_whose_bytes_would_be_a_guess() {
        // SentencePiece-style byte fallback: vocab strings are text, not
        // byte-level spellings.
        let with_fallback = tokenizer_json(
            json!({"type": "BPE", "byte_fallback": true, "vocab": {"a": 0}}),
            json!({"type": "ByteLevel"}),
            json!([]),
        );
        assert!(matches!(
            vocabulary_from_tokenizer_json(&with_fallback),
            Err(ByteLevelVocabError::NotByteLevel(_))
        ));

        // A metaspace decoder means U+2581 stands for space; the byte-level
        // alphabet does not apply.
        let metaspace = tokenizer_json(
            json!({"type": "BPE", "vocab": {"a": 0}}),
            json!({"type": "Metaspace"}),
            json!([]),
        );
        assert!(matches!(
            vocabulary_from_tokenizer_json(&metaspace),
            Err(ByteLevelVocabError::NotByteLevel(_))
        ));

        // Not BPE at all.
        let unigram = tokenizer_json(
            json!({"type": "Unigram", "vocab": {"a": 0}}),
            json!({"type": "ByteLevel"}),
            json!([]),
        );
        assert!(matches!(
            vocabulary_from_tokenizer_json(&unigram),
            Err(ByteLevelVocabError::NotByteLevel(_))
        ));
    }

    #[test]
    fn refuses_a_vocab_string_outside_the_alphabet() {
        // U+2581 is SentencePiece's metaspace marker; a truly byte-level vocab
        // cannot contain it, so its presence means the declared decoder lies.
        let err = vocabulary_from_tokenizer_json(&byte_level(json!({"\u{2581}x": 0}), json!([])))
            .err()
            .expect("metaspace marker is outside the alphabet");
        assert_eq!(
            err,
            ByteLevelVocabError::UnmappableChar {
                id: 0,
                ch: '\u{2581}'
            }
        );
    }

    #[test]
    fn an_added_token_may_override_a_vocab_string_outside_the_alphabet() {
        // V4.1 lists `<｜bos｜>` as a vocab row too; the added token supplies its bytes.
        let vocab = vocabulary_from_tokenizer_json(&byte_level(
            json!({"<｜bos｜>": 0, "A": 1}),
            json!([{"id": 0, "content": "<｜bos｜>", "special": true}]),
        ))
        .expect("the added token replaces the unreadable row");
        assert_eq!(
            vocab.rows().collect::<Vec<_>>(),
            vec!["<｜bos｜>".as_bytes(), &b"A"[..]]
        );
        let err = vocabulary_from_tokenizer_json(&byte_level(
            json!({"<｜bos｜>": 0, "\u{2581}x": 1}),
            json!([{"id": 0, "content": "<｜bos｜>", "special": true}]),
        ))
        .err()
        .expect("an unoverridden row still refuses");
        assert_eq!(
            err,
            ByteLevelVocabError::UnmappableChar {
                id: 1,
                ch: '\u{2581}'
            }
        );

        // An added token that spells something else does not stand in for the
        // row: HF resolves "A" to id 1 and still decodes id 0 as the row.
        let err = vocabulary_from_tokenizer_json(&byte_level(
            json!({"\u{2581}": 0, "A": 1}),
            json!([{"id": 0, "content": "A", "special": false}]),
        ))
        .err()
        .expect("an override spelling different content still refuses");
        assert_eq!(
            err,
            ByteLevelVocabError::UnmappableChar {
                id: 0,
                ch: '\u{2581}'
            }
        );
    }

    /// Ergo's shape: the normalizer writes U+2581 for a space and the decoder
    /// undoes it before resolving `<0xHH>` rows.
    fn byte_fallback(vocab: Value, added: Value) -> Value {
        json!({
            "normalizer": {"type": "Replace", "pattern": {"String": " "}, "content": "\u{2581}"},
            "pre_tokenizer": null,
            "model": {"type": "BPE", "byte_fallback": true, "vocab": vocab},
            "decoder": {"type": "Sequence", "decoders": [
                {"type": "Replace", "pattern": {"String": "\u{2581}"}, "content": " "},
                {"type": "ByteFallback"},
                {"type": "Fuse"},
            ]},
            "added_tokens": added,
        })
    }

    #[test]
    fn recovers_bytes_through_the_byte_fallback_decoder() {
        // Every expected row is what HF tokenizers decodes the id to alone;
        // ids 4 and 8 decode to "é" with id 5, which the high bytes cannot
        // show alone. Ids 8 and 9 are the spellings `fallback_byte` describes.
        let vocab = vocabulary_from_tokenizer_json(
            &byte_fallback(
                json!({
                    "\u{2581}": 0, "\u{2581}hello": 1, "a\u{2581}b": 2, "<0x41>": 3,
                    "<0xC3>": 4, "<0xA9>": 5, "<0x0A>": 6, "\u{e9}": 7, "<0xc3>": 8,
                    "<0x+F>": 9,
                }),
                json!([
                    {"id": 10, "content": "<ctrl3>", "special": true},
                    {"id": 11, "content": "\u{2581}\u{2581}", "special": false},
                    {"id": 12, "content": "<0x42>", "special": false},
                ]),
            )
            .to_string(),
        )
        .expect("Ergo's shape reads");

        assert_eq!(
            vocab.rows().collect::<Vec<_>>(),
            vec![
                &b" "[..],
                b" hello",
                b"a b",
                b"A",
                &[0xC3],
                &[0xA9],
                b"\n",
                "\u{e9}".as_bytes(),
                &[0xC3],
                &[0x0F],
                b"<ctrl3>",
                // HF runs added tokens through the decoder too.
                b"  ",
                b"B",
            ]
        );
        assert_eq!(vocab.special_ids(), &[10]);
    }

    #[test]
    fn the_byte_fallback_spelling_reads_the_config_s_added_tokens() {
        let vocab = vocabulary_from_checkpoint(
            &byte_fallback(
                json!({"a": 0}),
                json!([{"id": 1, "content": "<ctrl1>", "special": true}]),
            )
            .to_string(),
            Some(&config(json!({
                "2": {"content": "<ctrl2>", "special": true},
                "3": {"content": "\u{2581}\u{2581}\u{2581}", "special": false},
            }))),
        )
        .expect("Ergo's shape reads");
        assert_eq!(
            vocab.rows().collect::<Vec<_>>(),
            vec![&b"a"[..], b"<ctrl1>", b"<ctrl2>", b"   "]
        );
        assert_eq!(vocab.special_ids(), &[1, 2]);
    }

    #[test]
    fn refuses_every_byte_fallback_shape_it_has_not_proven() {
        let refusal = |field: &str, value: Value| {
            let mut file = byte_fallback(json!({"a": 0}), json!([]));
            file[field] = value;
            match vocabulary_from_tokenizer_json(&file.to_string()) {
                Err(ByteLevelVocabError::NotByteLevel(what)) => what,
                Err(other) => panic!("{field} = {}: refused for {other}", file[field]),
                Ok(_) => panic!("{field} = {}: read, expected a refusal", file[field]),
            }
        };
        let replace = |from: &str, to: &str| json!({"type": "Replace", "pattern": {"String": from}, "content": to});
        let unmark = replace("\u{2581}", " ");
        let strip = json!({"type": "Strip", "content": " ", "start": 1, "stop": 0});
        let decoders = |steps: Value| json!({"type": "Sequence", "decoders": steps});

        for decoder in [
            json!({"type": "ByteLevel"}),
            json!({"type": "Metaspace", "replacement": "\u{2581}", "prepend_scheme": "always"}),
            // Llama 2's: the strip drops the first token's leading space only.
            decoders(json!([unmark.clone(), {"type": "ByteFallback"}, {"type": "Fuse"}, strip])),
            decoders(json!([
                {"type": "Replace", "pattern": {"Regex": "\u{2581}"}, "content": " "},
                {"type": "ByteFallback"},
                {"type": "Fuse"},
            ])),
            decoders(json!([{"type": "ByteFallback"}, unmark.clone(), {"type": "Fuse"}])),
            decoders(json!([unmark.clone(), {"type": "ByteFallback"}])),
            decoders(json!([
                {"type": "Replace", "pattern": {"String": "\u{2581}"}, "content": " ", "x": 1},
                {"type": "ByteFallback"},
                {"type": "Fuse"},
            ])),
            Value::Null,
        ] {
            assert!(refusal("decoder", decoder).contains("decoder"));
        }

        for normalizer in [
            Value::Null,
            json!({"type": "Sequence", "normalizers": [
                {"type": "Prepend", "prepend": "\u{2581}"},
                replace(" ", "\u{2581}"),
            ]}),
            json!({"type": "NFKC"}),
            replace(" ", "_"),
        ] {
            assert!(refusal("normalizer", normalizer).contains("normalizer"));
        }

        // Gemma 4's: its family publishes a compiled table instead.
        let split = json!({"type": "Split", "pattern": {"String": " "},
                           "behavior": "MergedWithPrevious", "invert": false});
        assert!(refusal("pre_tokenizer", split).contains("pre_tokenizer"));

        let mut unigram = byte_fallback(json!({"a": 0}), json!([]));
        unigram["model"]["type"] = json!("Unigram");
        assert_eq!(
            vocabulary_from_tokenizer_json(&unigram.to_string()).err(),
            Some(ByteLevelVocabError::NotByteLevel("model.type is not BPE"))
        );
    }

    #[test]
    fn refuses_sparse_and_colliding_ids() {
        let sparse = byte_level(json!({"a": 0, "b": 2}), json!([]));
        assert_eq!(
            vocabulary_from_tokenizer_json(&sparse).err(),
            Some(ByteLevelVocabError::SparseIds { missing: 1, len: 2 })
        );

        let colliding = byte_level(json!({"a": 0, "b": 0}), json!([]));
        assert_eq!(
            vocabulary_from_tokenizer_json(&colliding).err(),
            Some(ByteLevelVocabError::DuplicateId { id: 0 })
        );
    }

    #[test]
    fn refuses_two_added_tokens_sharing_an_id() {
        // Both claim id 1, so which bytes it spells is ambiguous — unlike an added token
        // overriding a base vocab row, there is no precedence rule to fall back on here.
        let colliding = byte_level(
            json!({"a": 0}),
            json!([
                {"id": 1, "content": "<one>", "special": false},
                {"id": 1, "content": "<other>", "special": false},
            ]),
        );
        assert_eq!(
            vocabulary_from_tokenizer_json(&colliding).err(),
            Some(ByteLevelVocabError::DuplicateAddedTokenId { id: 1 })
        );
    }

    #[test]
    fn refuses_a_special_field_that_is_missing_or_not_a_boolean() {
        let missing = byte_level(json!({"a": 0}), json!([{"id": 1, "content": "<x>"}]));
        assert!(matches!(
            vocabulary_from_tokenizer_json(&missing),
            Err(ByteLevelVocabError::NotByteLevel(
                "an added_tokens special is not a boolean"
            ))
        ));

        let non_bool = byte_level(
            json!({"a": 0}),
            json!([{"id": 1, "content": "<x>", "special": "true"}]),
        );
        assert!(matches!(
            vocabulary_from_tokenizer_json(&non_bool),
            Err(ByteLevelVocabError::NotByteLevel(
                "an added_tokens special is not a boolean"
            ))
        ));
    }

    #[test]
    fn refuses_malformed_json_and_mistyped_fields() {
        assert!(matches!(
            vocabulary_from_tokenizer_json("not json"),
            Err(ByteLevelVocabError::Json(_))
        ));

        let no_vocab = tokenizer_json(
            json!({"type": "BPE", "byte_fallback": false}),
            json!({"type": "ByteLevel"}),
            json!([]),
        );
        assert!(matches!(
            vocabulary_from_tokenizer_json(&no_vocab),
            Err(ByteLevelVocabError::NotByteLevel(
                "model.vocab is not an object"
            ))
        ));

        let bad_vocab_id = byte_level(json!({"a": "not a number"}), json!([]));
        assert!(matches!(
            vocabulary_from_tokenizer_json(&bad_vocab_id),
            Err(ByteLevelVocabError::NotByteLevel("a vocab id is not a u32"))
        ));

        let bad_added_content = byte_level(
            json!({"a": 0}),
            json!([{"id": 1, "content": 5, "special": false}]),
        );
        assert!(matches!(
            vocabulary_from_tokenizer_json(&bad_added_content),
            Err(ByteLevelVocabError::NotByteLevel(
                "an added_tokens content is not a string"
            ))
        ));
    }
}
