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
//! Reading a checkpoint's tokenizer file into the one form the compiler takes.
//!
//! Formats differ only in the reading. A format is an [`ArtifactReader`]
//! producing a [`Source`], and [`crate::blob::compile`] consumes only
//! [`Source`]. A flag no engine here implements is a build-time error naming
//! it: each changes which ids the reference emits, and a tokenizer wrong on 2%
//! of rows still passes an English corpus.

use crate::applicative::PiecePath;

/// One entry of the added-token table. `special` is carried because HF keeps
/// exactly the non-special ones under `skip_special_tokens`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AddedToken {
    pub content: String,
    pub id: u32,
    pub special: bool,
}

/// The model a source describes, in the terms its engine is built from.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub enum Model {
    /// A `.tiktoken` file: rows in rank order, ids standing in for ranks.
    Tiktoken { rows: Vec<Vec<u8>> },
    /// A vocabulary with an explicit, ordered merge list.
    HfBpe {
        vocab: Vec<(Vec<u8>, u32)>,
        /// Merge operands in true bytes, lowest rank first.
        merges: Vec<(Vec<u8>, Vec<u8>)>,
        byte_fallback: bool,
        piece_path: PiecePath,
        /// A whole pre-token that is a row encodes to that row before any merge runs.
        ignore_merges: bool,
    },
}

/// A checkpoint, read.
#[derive(Clone, Debug)]
pub struct Source {
    pub model: Model,
    /// In ascending id order.
    pub added: Vec<AddedToken>,
    pub normalizer: Option<String>,
    /// The declared pattern, when it is a regex, so a family that replaced it
    /// with a hand-written scanner can be checked against the artifact.
    pub pretokenizer: Option<String>,
    /// [`crate::blob::digest`] of the artifact's own bytes.
    pub digest: u64,
}

/// Turns one artifact format into a [`Source`].
pub trait ArtifactReader {
    /// Errors when the artifact is malformed or declares an unsupported flag.
    fn read(&self) -> Result<Source, ReadError>;
}

/// Why an artifact cannot be compiled.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ReadError {
    Malformed(String),
    Shape(&'static str),
    /// Declares something no engine here implements.
    Unsupported {
        flag: &'static str,
        value: String,
    },
    /// A key carries a character outside the byte-level alphabet.
    Undecodable {
        spelling: String,
    },
    /// Two rows decode alike, so a merge operand naming them is ambiguous.
    DuplicateRow {
        first: u32,
        second: u32,
    },
}

impl std::fmt::Display for ReadError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Malformed(e) => write!(f, "artifact does not parse: {e}"),
            Self::Shape(what) => write!(f, "artifact is not the expected shape: {what}"),
            Self::Unsupported { flag, value } => write!(
                f,
                "artifact sets {flag} = {value}, which no engine here implements"
            ),
            Self::Undecodable { spelling } => write!(
                f,
                "vocabulary key {spelling:?} is outside the byte-level alphabet"
            ),
            Self::DuplicateRow { first, second } => {
                write!(f, "vocabulary rows {first} and {second} decode alike")
            }
        }
    }
}

impl std::error::Error for ReadError {}

/// A tiktoken rank file: one base64 row per line, lowest rank first. Ids are
/// ranks, and the merge list is re-derived from the rows.
#[cfg(feature = "artifact")]
#[derive(Clone, Copy, Debug)]
pub struct Tiktoken<'a> {
    pub text: &'a str,
}

#[cfg(feature = "artifact")]
impl ArtifactReader for Tiktoken<'_> {
    fn read(&self) -> Result<Source, ReadError> {
        let rows = crate::byte_pair_encoding::read_tiktoken(self.text)
            .map_err(|e| ReadError::Malformed(e.to_string()))?;
        Ok(Source {
            model: Model::Tiktoken { rows },
            added: Vec::new(),
            normalizer: None,
            pretokenizer: None,
            digest: crate::blob::digest(self.text.as_bytes()),
        })
    }
}

/// A tiktoken rank file read as transformers' `TikTokenConverter` writes it into a
/// `tokenizer.json`: every split of a row into two rows is a merge, ordered by the row it
/// makes and then by its operands, and `ignore_merges` is set.
///
/// A converted checkpoint's 1 MB rank table then stands in for its 20 MB
/// `tokenizer.json`. Unlike [`Tiktoken`], this keeps the merge order: a converted
/// vocabulary can merge a row from operands that outrank it, which the backtracking
/// engine cannot express.
#[cfg(feature = "artifact")]
#[derive(Clone, Copy, Debug)]
pub struct ConvertedTiktoken<'a> {
    pub text: &'a str,
}

#[cfg(feature = "artifact")]
impl ArtifactReader for ConvertedTiktoken<'_> {
    fn read(&self) -> Result<Source, ReadError> {
        let rows = crate::byte_pair_encoding::read_tiktoken(self.text)
            .map_err(|e| ReadError::Malformed(e.to_string()))?;
        converted_source(rows, crate::blob::digest(self.text.as_bytes()))
    }
}

/// The rows as the converter writes them: every split of a row into two rows is
/// a merge, ordered by the row it makes and then by its operands' ranks.
#[cfg(feature = "artifact")]
fn converted_source(rows: Vec<Vec<u8>>, digest: u64) -> Result<Source, ReadError> {
    let mut ids: std::collections::HashMap<&[u8], u32> =
        std::collections::HashMap::with_capacity(rows.len());
    for (id, row) in (0u32..).zip(&rows) {
        if let Some(first) = ids.insert(row.as_slice(), id) {
            return Err(ReadError::DuplicateRow { first, second: id });
        }
    }
    let mut merges = Vec::new();
    let mut splits = Vec::new();
    for row in rows.iter().filter(|row| row.len() > 1) {
        splits.clear();
        splits.extend(
            (1..row.len()).filter_map(|at| Some((*ids.get(&row[..at])?, *ids.get(&row[at..])?))),
        );
        // Ids are ranks, so this is the converter's sort by operand rank.
        splits.sort_unstable();
        merges.extend(
            splits
                .iter()
                .map(|&(a, b)| (rows[a as usize].clone(), rows[b as usize].clone())),
        );
    }
    Ok(Source {
        model: Model::HfBpe {
            vocab: rows.into_iter().zip(0u32..).collect(),
            merges,
            byte_fallback: false,
            piece_path: PiecePath::Bytes,
            ignore_merges: true,
        },
        added: Vec::new(),
        normalizer: None,
        pretokenizer: None,
        digest,
    })
}

/// Set a converted source's added tokens, and drop the merges into them.
///
/// The converter's derivation walks every row of the rank table, so a
/// checkpoint whose added tokens sit *inside* those rows -- Mistral's 1,000
/// specials occupy ids 0..=999 of a 204,800-row table -- picks up splits of
/// their literals (`<s>` into `<s` + `>`) that the checkpoint's own merge list
/// does not carry. HF's converter never emits a merge into an added token: the
/// added-token scan intercepts those bytes before any merge could see them.
/// Dropping the same splits keeps the compiled table the checkpoint's merges
/// exactly. A source with no merge list only takes the tokens.
#[cfg(feature = "artifact")]
pub fn set_added_dropping_their_splits(source: &mut Source, added: Vec<AddedToken>) {
    if let Model::HfBpe { merges, .. } = &mut source.model {
        let mut added_splits: std::collections::HashSet<(&[u8], &[u8])> =
            std::collections::HashSet::new();
        for token in &added {
            let bytes = token.content.as_bytes();
            for at in 0..bytes.len() {
                added_splits.insert((&bytes[..at], &bytes[at..]));
            }
        }
        merges.retain(|(a, b)| !added_splits.contains(&(a.as_slice(), b.as_slice())));
    }
    source.added = added;
}

/// A `tokenizer.json` whose `model.vocab` is a rank table: ids dense from 0 and
/// each id its row's rank, as a checkpoint converted from tiktoken writes it.
/// The rows are read in id order, so the result is the rank file the checkpoint
/// was converted from, and the file's merge list is not read.
///
/// A key outside the byte-level alphabet is a special token the checkpoint
/// lists among its rows (DeepSeek's first three), whose row is its UTF-8.
#[cfg(feature = "artifact")]
#[derive(Clone, Copy, Debug)]
pub struct HfVocabRanks<'a> {
    pub json: &'a str,
    /// Read the rows as [`ConvertedTiktoken`] does, keeping the converter's
    /// merge order, rather than as [`Tiktoken`] does.
    pub converted: bool,
}

#[cfg(feature = "artifact")]
impl ArtifactReader for HfVocabRanks<'_> {
    fn read(&self) -> Result<Source, ReadError> {
        let parsed: serde_json::Value =
            serde_json::from_str(self.json).map_err(|e| ReadError::Malformed(e.to_string()))?;
        let vocab = parsed["model"]["vocab"]
            .as_object()
            .ok_or(ReadError::Shape("model.vocab is not an object"))?;
        let mut rows: Vec<Option<Vec<u8>>> = vec![None; vocab.len()];
        for (spelling, id) in vocab {
            let id = id
                .as_u64()
                .and_then(|id| usize::try_from(id).ok())
                .ok_or(ReadError::Shape("a model.vocab id is not a u32"))?;
            let row = rows
                .get_mut(id)
                .ok_or(ReadError::Shape("model.vocab ids are not dense from 0"))?;
            if row.is_some() {
                return Err(ReadError::Shape("model.vocab names an id twice"));
            }
            *row = Some(
                crate::byte_level::decode(spelling).unwrap_or_else(|| spelling.as_bytes().to_vec()),
            );
        }
        let rows: Vec<Vec<u8>> = rows
            .into_iter()
            .collect::<Option<_>>()
            .ok_or(ReadError::Shape("model.vocab ids are not dense from 0"))?;
        let digest = crate::blob::digest(self.json.as_bytes());
        if self.converted {
            return converted_source(rows, digest);
        }
        Ok(Source {
            model: Model::Tiktoken { rows },
            added: Vec::new(),
            normalizer: None,
            pretokenizer: None,
            digest,
        })
    }
}

/// The `added_tokens` a `tokenizer.json` declares, by id ascending; with
/// `special_only`, only those flagged special.
///
/// # Errors
///
/// [`ReadError`] when the file does not parse or an entry is malformed.
#[cfg(feature = "artifact")]
pub fn added_tokens_of_tokenizer_json(
    json: &str,
    special_only: bool,
) -> Result<Vec<AddedToken>, ReadError> {
    let parsed: serde_json::Value =
        serde_json::from_str(json).map_err(|e| ReadError::Malformed(e.to_string()))?;
    let mut added = Vec::new();
    for entry in parsed["added_tokens"].as_array().into_iter().flatten() {
        let token = AddedToken {
            content: entry["content"]
                .as_str()
                .ok_or(ReadError::Shape("an added_tokens content is not a string"))?
                .to_string(),
            id: entry["id"]
                .as_u64()
                .and_then(|id| u32::try_from(id).ok())
                .ok_or(ReadError::Shape("an added_tokens id is not a u32"))?,
            special: entry["special"].as_bool().unwrap_or(false),
        };
        if token.special || !special_only {
            added.push(token);
        }
    }
    added.sort_by_key(|t| t.id);
    Ok(added)
}

/// The `added_tokens_decoder` a `tokenizer_config.json` declares, by id
/// ascending, or `None` when it declares none. HF layers it over
/// `tokenizer.json`'s table, so it can name tokens that file does not (Qwen
/// 3.5's audio tokens). Configs that transformers v5 saves can omit it, and
/// then `tokenizer.json`'s table is the whole of it.
///
/// # Errors
///
/// [`ReadError`] when the file does not parse, or the table or an entry is
/// malformed.
#[cfg(feature = "artifact")]
pub fn added_tokens_of_tokenizer_config(json: &str) -> Result<Option<Vec<AddedToken>>, ReadError> {
    let parsed: serde_json::Value =
        serde_json::from_str(json).map_err(|e| ReadError::Malformed(e.to_string()))?;
    let decoder = match &parsed["added_tokens_decoder"] {
        serde_json::Value::Null => return Ok(None),
        decoder => decoder
            .as_object()
            .ok_or(ReadError::Shape("added_tokens_decoder is not an object"))?,
    };
    let mut added = Vec::with_capacity(decoder.len());
    for (id, entry) in decoder {
        added.push(AddedToken {
            content: entry["content"]
                .as_str()
                .ok_or(ReadError::Shape(
                    "an added_tokens_decoder content is not a string",
                ))?
                .to_string(),
            id: id
                .parse()
                .map_err(|_| ReadError::Shape("an added_tokens_decoder key is not a u32"))?,
            special: entry["special"].as_bool().unwrap_or(false),
        });
    }
    added.sort_by_key(|t| t.id);
    Ok(Some(added))
}

/// A HuggingFace `tokenizer.json` carrying a BPE model.
#[cfg(feature = "artifact")]
#[derive(Clone, Debug)]
pub struct HfTokenizerJson<'a> {
    json: &'a str,
    added: Vec<AddedToken>,
}

#[cfg(feature = "artifact")]
impl<'a> HfTokenizerJson<'a> {
    #[must_use]
    pub fn new(json: &'a str) -> Self {
        Self {
            json,
            added: Vec::new(),
        }
    }

    /// Override the file's `added_tokens` by id. Qwen 3.5 declares 26 in
    /// `tokenizer.json` and 33 in `tokenizer_config.json`; HF reads both.
    #[must_use]
    pub fn with_added_tokens(mut self, added: impl IntoIterator<Item = AddedToken>) -> Self {
        self.added = added.into_iter().collect();
        self
    }
}

#[cfg(feature = "artifact")]
impl ArtifactReader for HfTokenizerJson<'_> {
    fn read(&self) -> Result<Source, ReadError> {
        use serde_json::Value;

        let parsed: Value =
            serde_json::from_str(self.json).map_err(|e| ReadError::Malformed(e.to_string()))?;
        let model = &parsed["model"];

        if model["type"].as_str() != Some("BPE") {
            return Err(ReadError::Shape("model.type is not BPE"));
        }
        for (flag, set) in [
            ("model.dropout", !model["dropout"].is_null()),
            (
                "model.continuing_subword_prefix",
                !matches!(model["continuing_subword_prefix"].as_str(), None | Some("")),
            ),
            (
                "model.end_of_word_suffix",
                !matches!(model["end_of_word_suffix"].as_str(), None | Some("")),
            ),
        ] {
            if set {
                return Err(ReadError::Unsupported {
                    flag,
                    value: model[flag.trim_start_matches("model.")].to_string(),
                });
            }
        }
        let byte_fallback = model["byte_fallback"].as_bool() == Some(true);
        let ignore_merges = model["ignore_merges"].as_bool() == Some(true);
        // With byte fallback every byte has a row, so the unknown token is
        // unreachable; without it, one expects ids this engine never emits.
        if !byte_fallback && !model["unk_token"].is_null() {
            return Err(ReadError::Unsupported {
                flag: "model.unk_token",
                value: model["unk_token"].to_string(),
            });
        }

        // A byte-level decoder says the keys are alphabet spellings rather
        // than bytes, and so whether a piece starts from bytes or characters.
        let byte_level = decoder_is_byte_level(&parsed["decoder"]);
        let piece_path = if byte_level {
            PiecePath::Bytes
        } else {
            PiecePath::Chars
        };
        let decode = |key: &str| -> Result<Vec<u8>, ReadError> {
            if byte_level {
                crate::byte_level::decode(key).ok_or_else(|| ReadError::Undecodable {
                    spelling: key.to_string(),
                })
            } else {
                Ok(key.as_bytes().to_vec())
            }
        };

        let vocab_obj = model["vocab"]
            .as_object()
            .ok_or(ReadError::Shape("model.vocab is not an object"))?;
        let mut vocab = Vec::with_capacity(vocab_obj.len());
        let mut seen: std::collections::HashMap<Vec<u8>, u32> =
            std::collections::HashMap::with_capacity(vocab_obj.len());
        for (spelling, id) in vocab_obj {
            let id = id
                .as_u64()
                .and_then(|id| u32::try_from(id).ok())
                .ok_or(ReadError::Shape("a model.vocab id is not a u32"))?;
            let bytes = decode(spelling)?;
            // Last write would win inside the engine, resolving every merge
            // operand naming these bytes to the other id.
            if let Some(first) = seen.insert(bytes.clone(), id) {
                return Err(ReadError::DuplicateRow { first, second: id });
            }
            vocab.push((bytes, id));
        }

        let merges_arr = model["merges"]
            .as_array()
            .ok_or(ReadError::Shape("model.merges is not an array"))?;
        let mut merges = Vec::with_capacity(merges_arr.len());
        for entry in merges_arr {
            // Older files write a merge as `"a b"`, newer ones as `["a", "b"]`.
            // Split before decoding: U+0020 is spelled `Ġ` in the byte-level
            // alphabet, so a wrong split fails the decode instead of passing.
            let (a, b) = if let Some(s) = entry.as_str() {
                s.split_once(' ')
                    .ok_or(ReadError::Shape("a model.merges string has no separator"))?
            } else if let Some(pair) = entry.as_array().filter(|p| p.len() == 2) {
                (
                    pair[0]
                        .as_str()
                        .ok_or(ReadError::Shape("a model.merges operand is not a string"))?,
                    pair[1]
                        .as_str()
                        .ok_or(ReadError::Shape("a model.merges operand is not a string"))?,
                )
            } else {
                return Err(ReadError::Shape(
                    "a model.merges entry is neither a string nor a pair",
                ));
            };
            merges.push((decode(a)?, decode(b)?));
        }

        let mut added = if self.added.is_empty() {
            let mut declared = Vec::new();
            for entry in parsed["added_tokens"].as_array().into_iter().flatten() {
                declared.push(AddedToken {
                    content: entry["content"]
                        .as_str()
                        .ok_or(ReadError::Shape("an added_tokens content is not a string"))?
                        .to_string(),
                    id: entry["id"]
                        .as_u64()
                        .and_then(|id| u32::try_from(id).ok())
                        .ok_or(ReadError::Shape("an added_tokens id is not a u32"))?,
                    special: entry["special"].as_bool().unwrap_or(false),
                });
            }
            declared
        } else {
            self.added.clone()
        };
        added.sort_by_key(|t| t.id);

        Ok(Source {
            model: Model::HfBpe {
                vocab,
                merges,
                byte_fallback,
                piece_path,
                ignore_merges,
            },
            added,
            normalizer: normalizer_name(&parsed["normalizer"]),
            pretokenizer: regex_pattern(&parsed["pre_tokenizer"])?,
            digest: crate::blob::digest(self.json.as_bytes()),
        })
    }
}

/// Whether the decoder maps output bytes through the byte-level alphabet.
#[cfg(feature = "artifact")]
fn decoder_is_byte_level(decoder: &serde_json::Value) -> bool {
    decoder["type"].as_str() == Some("ByteLevel")
}

/// The normalizer's type, or `None` for the identity, which HF writes as `null`
/// or as an empty `Sequence`.
#[cfg(feature = "artifact")]
fn normalizer_name(normalizer: &serde_json::Value) -> Option<String> {
    let empty_sequence = normalizer["type"].as_str() == Some("Sequence")
        && normalizer["normalizers"]
            .as_array()
            .is_some_and(Vec::is_empty);
    (!empty_sequence)
        .then(|| normalizer["type"].as_str().map(ToString::to_string))
        .flatten()
}

/// The regex of a pre-tokenizer's `Split` steps. Several stages are joined
/// with `|`, the spelling a scheme with a hoisted pre-pass emits; that is the
/// same cut only when each stage isolates its matches, so any other is refused.
#[cfg(feature = "artifact")]
fn regex_pattern(pre: &serde_json::Value) -> Result<Option<String>, ReadError> {
    let steps = pre["pretokenizers"]
        .as_array()
        .map_or_else(|| std::slice::from_ref(pre), Vec::as_slice);
    let splits: Vec<&serde_json::Value> = steps
        .iter()
        .filter(|step| {
            step["type"].as_str() == Some("Split") && step["pattern"]["Regex"].is_string()
        })
        .collect();
    let pattern = |step: &serde_json::Value| step["pattern"]["Regex"].as_str().map(str::to_string);
    match splits.as_slice() {
        [] => Ok(None),
        [one] => Ok(pattern(one)),
        many => {
            if let Some(step) = many.iter().find(|step| {
                step["behavior"].as_str() != Some("Isolated")
                    || step["invert"].as_bool() == Some(true)
            }) {
                return Err(ReadError::Unsupported {
                    flag: "pre_tokenizer",
                    value: format!("a sequence of splits with a non-isolating stage {step}"),
                });
            }
            Ok(Some(
                many.iter()
                    .filter_map(|s| pattern(s))
                    .collect::<Vec<_>>()
                    .join("|"),
            ))
        }
    }
}

#[cfg(all(test, feature = "artifact"))]
mod tests {
    use super::*;

    /// `a b c ab bc abc`, one row per line in rank order.
    const RANKS: &str = "YQ== 0\nYg== 1\nYw== 2\nYWI= 3\nYmM= 4\nYWJj 5\n";

    fn merges(source: &Source) -> Vec<(&[u8], &[u8])> {
        let Model::HfBpe { merges, .. } = &source.model else {
            panic!("a converted rank table has a merge list");
        };
        merges
            .iter()
            .map(|(a, b)| (a.as_slice(), b.as_slice()))
            .collect()
    }

    /// `abc` has two splits, and the one with the better-ranked left operand comes first.
    #[test]
    fn a_converted_rank_table_lists_every_split_as_the_converter_does() {
        let source = ConvertedTiktoken { text: RANKS }.read().expect("reads");
        assert_eq!(
            merges(&source),
            [
                (&b"a"[..], &b"b"[..]),
                (b"b", b"c"),
                (b"a", b"bc"),
                (b"ab", b"c"),
            ]
        );
        let Model::HfBpe {
            vocab,
            ignore_merges,
            piece_path,
            byte_fallback,
            ..
        } = &source.model
        else {
            unreachable!("checked above");
        };
        assert!(*ignore_merges && !*byte_fallback);
        assert_eq!(*piece_path, PiecePath::Bytes);
        assert_eq!(vocab[5], (b"abc".to_vec(), 5));
    }

    /// Transformers v5 can omit the table, which leaves `tokenizer.json`'s as
    /// the whole of it; a table of the wrong shape is still refused.
    #[test]
    fn a_tokenizer_config_without_an_added_tokens_table_declares_none() {
        for json in ["{}", r#"{"added_tokens_decoder": null}"#] {
            assert_eq!(added_tokens_of_tokenizer_config(json), Ok(None), "{json}");
        }
        assert_eq!(
            added_tokens_of_tokenizer_config(r#"{"added_tokens_decoder": []}"#),
            Err(ReadError::Shape("added_tokens_decoder is not an object"))
        );
    }

    #[test]
    fn a_rank_table_with_a_repeated_row_is_refused() {
        let error = ConvertedTiktoken {
            text: "YQ== 0\nYQ== 1\n",
        }
        .read()
        .expect_err("two ranks for one row");
        assert_eq!(
            error,
            ReadError::DuplicateRow {
                first: 0,
                second: 1
            }
        );
    }

    #[test]
    fn a_tokenizer_json_carries_its_ignore_merges_flag() {
        let json = |flag: bool| {
            format!(
                r#"{{"model": {{"type": "BPE", "ignore_merges": {flag}, "vocab": {{"a": 0, "b": 1, "ab": 2}},
                   "merges": [["a", "b"]]}}, "added_tokens": []}}"#
            )
        };
        for flag in [false, true] {
            let source = HfTokenizerJson::new(&json(flag)).read().expect("reads");
            let Model::HfBpe { ignore_merges, .. } = source.model else {
                panic!("a tokenizer.json is a merge list");
            };
            assert_eq!(ignore_merges, flag);
        }
    }

    fn with_pre_tokenizer(pre: &str) -> String {
        format!(
            r#"{{"model": {{"type": "BPE", "vocab": {{"a": 0}}, "merges": []}},
               "added_tokens": [], "pre_tokenizer": {pre}}}"#
        )
    }

    fn split(pattern: &str, behavior: &str) -> String {
        format!(
            r#"{{"type": "Split", "pattern": {{"Regex": "{pattern}"}}, "behavior": "{behavior}", "invert": false}}"#
        )
    }

    /// DeepSeek V3 and Hy4 cut digits, then CJK, then the rest, each stage over
    /// the previous one's pieces. Recording only the first stage would hide the
    /// other two from the spec check.
    #[test]
    fn a_sequence_of_isolated_splits_is_recorded_whole() {
        let pre = format!(
            r#"{{"type": "Sequence", "pretokenizers": [{}, {}, {},
               {{"type": "ByteLevel", "add_prefix_space": false, "use_regex": false}}]}}"#,
            split(r"\\p{N}{1,3}", "Isolated"),
            split("[一-龥]+", "Isolated"),
            split(r"\\s+|\\S+", "Isolated"),
        );
        let source = HfTokenizerJson::new(&with_pre_tokenizer(&pre))
            .read()
            .expect("reads");
        assert_eq!(
            source.pretokenizer.as_deref(),
            Some(r"\p{N}{1,3}|[一-龥]+|\s+|\S+")
        );
    }

    #[test]
    fn a_single_split_is_recorded_as_written() {
        for pre in [
            split(r"\\s+", "Removed"),
            format!(
                r#"{{"type": "Sequence", "pretokenizers": [{}]}}"#,
                split(r"\\s+", "Removed")
            ),
        ] {
            let source = HfTokenizerJson::new(&with_pre_tokenizer(&pre))
                .read()
                .expect("reads");
            assert_eq!(source.pretokenizer.as_deref(), Some(r"\s+"));
        }
    }

    /// HF writes the identity normalizer as `null` or as an empty `Sequence`.
    #[test]
    fn an_empty_normalizer_sequence_is_no_normalizer() {
        for (normalizer, want) in [
            ("null", None),
            (r#"{"type": "Sequence", "normalizers": []}"#, None),
            (r#"{"type": "NFC"}"#, Some("NFC")),
            (
                r#"{"type": "Sequence", "normalizers": [{"type": "NFC"}]}"#,
                Some("Sequence"),
            ),
        ] {
            let json = format!(
                r#"{{"model": {{"type": "BPE", "vocab": {{"a": 0}}, "merges": []}},
                   "added_tokens": [], "normalizer": {normalizer}}}"#
            );
            let source = HfTokenizerJson::new(&json).read().expect("reads");
            assert_eq!(source.normalizer.as_deref(), want, "{normalizer}");
        }
    }

    /// Joining stages is only the same cut when every stage keeps its matches as
    /// pieces of their own.
    #[test]
    fn a_sequence_with_a_non_isolated_split_is_refused() {
        let pre = format!(
            r#"{{"type": "Sequence", "pretokenizers": [{}, {}]}}"#,
            split(r"\\p{N}", "Isolated"),
            split(r"\\s+", "Removed"),
        );
        let error = HfTokenizerJson::new(&with_pre_tokenizer(&pre))
            .read()
            .expect_err("a removing stage cannot be joined");
        assert!(
            matches!(
                error,
                ReadError::Unsupported {
                    flag: "pre_tokenizer",
                    ..
                }
            ),
            "{error}"
        );
    }
}
