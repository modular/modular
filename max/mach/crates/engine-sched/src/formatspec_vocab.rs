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

//! The vocabulary a grammar backend masks over, asked of the tokenizer.
//!
//! Masking is byte-level, and resolving a token's true bytes (byte fallback, the
//! metaspace marker, a special token's literal content) is the tokenizer's job.
//! Rebuilding the table from `tokenizer.json` here is how the two come to
//! disagree, and a token whose bytes are a guess is one a mask may allow when the
//! grammar forbids it.
//!
//! Two sources answer, in order: a family whose tokenizer publishes a
//! table (`vocabulary_for`), else `tokenizer.json` in the weights
//! directory when the generic reader (`tokenizer_models::byte_level`) can
//! recover its bytes exactly: a byte-level BPE file, or a byte-fallback BPE file
//! of the one shape that reader names.
//! `tokenizer_config.json` is read alongside it, since neither file alone
//! declares the added tokens. A model neither source covers has no vocabulary,
//! and no grammar support.
//!
//! A family reads the tables an artifact carries, which boot installs through
//! [`install_artifact_tables`] before anything loads the family. With no
//! artifact, [`load_vocab`] compiles the tables from the weights directory's
//! tokenizer files once and caches them, so a bare checkpoint serves the same
//! vocabulary an export of it would.

use std::path::{Path, PathBuf};

use formatspec_engine::{TokenId, VocabInfo, VocabSize};
use thiserror::Error;
use tokenizer_models::{
    byte_level,
    dispatch::{
        has_installed_tables, install_tables, register_family_file, resolve_tables, vocabulary_for,
    },
};

/// Why a model has no vocabulary to mask over.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum VocabReadError {
    /// No family has installed tables for the model name, and no readable
    /// `tokenizer.json` sits in the weights directory to recover bytes from.
    #[error("the tokenizer for model {0:?} cannot recover a token's bytes")]
    NoByteRecovery(String),
    /// The weights directory has a `tokenizer.json`, but not one whose bytes
    /// can be recovered exactly — enforcement over a guess is refused.
    #[error("tokenizer.json beside model {model:?} yields no exact vocabulary: {reason}")]
    NotByteLevel {
        /// The model that was asked for.
        model: String,
        /// The reader's refusal.
        reason: byte_level::ByteLevelVocabError,
    },
    /// More tokens than a `u32` id can address, so a mask could not index them.
    #[error("model {model:?} declares {tokens} tokens, more than an id can address")]
    VocabTooLarge {
        /// The model that was asked for.
        model: String,
        /// How many tokens its table declares.
        tokens: usize,
    },
}

/// The directory a model's tokenizer files sit in, from the engine's
/// `weights_path` — the path itself when it is a directory (a sharded
/// checkpoint), else its parent (a single weights file).
#[must_use]
pub fn weights_dir(weights_path: &str) -> Option<PathBuf> {
    if weights_path.is_empty() {
        return None;
    }
    let path = Path::new(weights_path);
    if path.is_dir() {
        Some(path.to_path_buf())
    } else {
        path.parent()
            .filter(|p| !p.as_os_str().is_empty())
            .map(Path::to_path_buf)
    }
}

/// Registers the tokenizer family an artifact describes at `descriptor`, so
/// the family it names resolves before its tables install.
///
/// # Errors
///
/// A descriptor that cannot be read or does not describe a family.
pub fn register_artifact_family(descriptor: &Path) -> Result<&'static str, String> {
    register_family_file(descriptor)
}

/// Installs the fast-tokenizer tables an artifact carries at `tables`, for
/// the `family` and `flavor` export named (or `model`'s name, when `family`
/// is `None`). The artifact load already checked the file's sha256, so the
/// install does not check it again. `false` for a model no family serves.
///
/// # Errors
///
/// A family no tokenizer here builds, or tables that do not fit it or differ
/// from tables it already serves.
pub fn install_artifact_tables(
    model: &str,
    family: Option<&str>,
    flavor: Option<&str>,
    tables: &Path,
) -> Result<bool, String> {
    install_tables(model, family, flavor, tables, true)
}

/// Installs the tables compiled from `weights_dir`'s tokenizer files, from the
/// cache when an earlier run compiled them, when no artifact installed any. A
/// failure is logged, and a family left without tables publishes no
/// vocabulary, so [`load_vocab`] reads the weights directory's `tokenizer.json`.
fn install_cached_tables(model: &str, weights_dir: Option<&Path>) {
    let Some(dir) = weights_dir else { return };
    if has_installed_tables(model) {
        return;
    }
    let installed = resolve_tables(model, None, None, dir).and_then(|tables| {
        tables.map_or(Ok(false), |path| {
            install_tables(model, None, None, &path, false)
        })
    });
    if let Err(reason) = installed {
        tracing::warn!(
            model,
            dir = %dir.display(),
            %reason,
            "cannot compile tokenizer tables from the checkpoint; without tables the grammar \
             reads the checkpoint's tokenizer.json"
        );
    }
}

/// The vocabulary for `model`, in the shape a grammar backend indexes.
///
/// `eos_tokens` comes from the engine's own model parameters, not the tokenizer:
/// which ids end a sequence is a serving decision.
///
/// # Errors
///
/// [`VocabReadError`] when no family and no weights-directory `tokenizer.json`
/// can say what `model`'s tokens are, or when it declares more than a `u32` can
/// address.
pub fn load_vocab(
    model: &str,
    weights_dir: Option<&Path>,
    eos_tokens: &[u32],
) -> Result<VocabInfo, VocabReadError> {
    install_cached_tables(model, weights_dir);
    let read;
    let vocab = if let Some(vocab) = vocabulary_for(model) {
        vocab
    } else {
        read = weights_dir_vocab(model, weights_dir)?;
        &read
    };
    let vocab_size = u32::try_from(vocab.len()).map_err(|_| VocabReadError::VocabTooLarge {
        model: model.to_string(),
        tokens: vocab.len(),
    })?;
    Ok(VocabInfo {
        encoded_vocab: vocab.rows().map(<[u8]>::to_vec).collect(),
        vocab_size: VocabSize(vocab_size),
        eos_token_ids: eos_tokens.iter().copied().map(TokenId).collect(),
        specials: vocab
            .specials()
            .map(|(id, bytes)| (TokenId(id), bytes.to_vec()))
            .collect(),
    })
}

/// Read `<weights_dir>/tokenizer.json` through the generic reader.
/// A missing directory or file is [`VocabReadError::NoByteRecovery`] (nothing
/// to read); a file the reader refuses is [`VocabReadError::NotByteLevel`]
/// (there was something to read, and the refusal names why it cannot be used).
fn weights_dir_vocab(
    model: &str,
    weights_dir: Option<&Path>,
) -> Result<byte_level::Vocabulary, VocabReadError> {
    let no_byte_recovery = || VocabReadError::NoByteRecovery(model.to_string());
    let dir = weights_dir.ok_or_else(no_byte_recovery)?;
    let json =
        std::fs::read_to_string(dir.join("tokenizer.json")).map_err(|_| no_byte_recovery())?;
    let config = std::fs::read_to_string(dir.join("tokenizer_config.json")).ok();
    byte_level::vocabulary_from_checkpoint(&json, config.as_deref()).map_err(|reason| {
        VocabReadError::NotByteLevel {
            model: model.to_string(),
            reason,
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A directory holding one synthetic `tokenizer.json`, removed on drop.
    struct TokenizerDir(PathBuf);

    impl TokenizerDir {
        fn new(name: &str, tokenizer_json: &str) -> Self {
            let dir = std::env::temp_dir()
                .join(format!("formatspec-vocab-{name}-{}", std::process::id()));
            std::fs::create_dir_all(&dir).expect("temp dir");
            std::fs::write(dir.join("tokenizer.json"), tokenizer_json).expect("write");
            Self(dir)
        }

        fn with_config(self, tokenizer_config_json: &str) -> Self {
            std::fs::write(self.0.join("tokenizer_config.json"), tokenizer_config_json)
                .expect("write");
            self
        }
    }

    impl Drop for TokenizerDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    const BYTE_LEVEL_JSON: &str = r#"{
        "model": {"type": "BPE", "vocab": {"a": 0, "Ġb": 1}},
        "decoder": {"type": "ByteLevel"},
        "added_tokens": [{"id": 2, "content": "<|eos|>", "special": true}]
    }"#;

    #[test]
    fn a_family_less_model_reads_the_weights_directory() {
        let dir = TokenizerDir::new("byte-level", BYTE_LEVEL_JSON);
        let vocab = load_vocab("no-family/model", Some(&dir.0), &[2]).expect("byte-level reads");
        assert_eq!(
            vocab.encoded_vocab,
            vec![b"a".to_vec(), b" b".to_vec(), b"<|eos|>".to_vec()]
        );
        assert_eq!(vocab.vocab_size.get(), 3);
        assert_eq!(vocab.eos_token_ids, vec![TokenId(2)]);
        assert_eq!(vocab.specials, vec![(TokenId(2), b"<|eos|>".to_vec())]);
    }

    /// The byte-fallback shape the reader accepts: `▁` is a space, a `<0xHH>`
    /// row is the byte it names, and an added token runs through the decoder.
    #[test]
    fn a_family_less_byte_fallback_model_reads_the_weights_directory() {
        let dir = TokenizerDir::new(
            "byte-fallback",
            r#"{
                "normalizer": {"type": "Replace", "pattern": {"String": " "}, "content": "▁"},
                "pre_tokenizer": null,
                "model": {"type": "BPE", "byte_fallback": true,
                          "vocab": {"<0xC3>": 0, "▁b": 1, "<ctrl3>": 2}},
                "decoder": {"type": "Sequence", "decoders": [
                    {"type": "Replace", "pattern": {"String": "▁"}, "content": " "},
                    {"type": "ByteFallback"}, {"type": "Fuse"}]},
                "added_tokens": [{"id": 2, "content": "<ctrl3>", "special": true}]
            }"#,
        );
        let vocab = load_vocab("no-family/model", Some(&dir.0), &[2]).expect("byte fallback reads");
        assert_eq!(
            vocab.encoded_vocab,
            vec![vec![0xC3], b" b".to_vec(), b"<ctrl3>".to_vec()]
        );
        assert_eq!(vocab.specials, vec![(TokenId(2), b"<ctrl3>".to_vec())]);
    }

    #[test]
    fn the_config_s_decoder_supplies_added_tokens_tokenizer_json_omits() {
        let dir = TokenizerDir::new("decoder-only", BYTE_LEVEL_JSON).with_config(
            r#"{"added_tokens_decoder": {"3": {"content": "<|audio_pad|>", "special": true}}}"#,
        );
        let vocab = load_vocab("no-family/model", Some(&dir.0), &[2]).expect("byte-level reads");
        assert_eq!(vocab.vocab_size.get(), 4);
        assert_eq!(vocab.encoded_vocab[3], b"<|audio_pad|>".to_vec());
    }

    #[test]
    fn no_directory_and_no_family_is_no_byte_recovery() {
        assert!(matches!(
            load_vocab("no-family/model", None, &[0]),
            Err(VocabReadError::NoByteRecovery(_))
        ));
        let empty = std::env::temp_dir();
        assert!(matches!(
            load_vocab("no-family/model-without-tokenizer-json", Some(&empty), &[0]),
            Err(VocabReadError::NoByteRecovery(_))
        ));
    }

    #[test]
    fn a_tokenizer_json_the_reader_refuses_names_why() {
        // A Metaspace decoder without byte fallback: a token's bytes would be a
        // guess, so enforcement refuses.
        let dir = TokenizerDir::new(
            "metaspace",
            r#"{"model": {"type": "BPE", "vocab": {"a": 0}}, "decoder": {"type": "Metaspace"}}"#,
        );
        assert!(matches!(
            load_vocab("no-family/model", Some(&dir.0), &[0]),
            Err(VocabReadError::NotByteLevel { .. })
        ));
    }

    #[test]
    fn a_compiled_in_family_wins_without_touching_the_directory() {
        // Gemma 4's table answers even when the directory would refuse.
        let dir = TokenizerDir::new("ignored", "{not json");
        let vocab = load_vocab("gemma-4", Some(&dir.0), &[1]).expect("gemma4 has a vocabulary");
        assert_eq!(vocab.vocab_size.get(), 262_144);
    }

    #[test]
    fn weights_dir_resolves_a_file_to_its_parent_and_keeps_a_directory() {
        assert_eq!(weights_dir(""), None);
        let dir = TokenizerDir::new("dir-shape", BYTE_LEVEL_JSON);
        let as_dir = dir.0.to_str().expect("utf-8 temp path");
        assert_eq!(weights_dir(as_dir).as_deref(), Some(dir.0.as_path()));
        let as_file = dir.0.join("model.safetensors");
        assert_eq!(
            weights_dir(as_file.to_str().expect("utf-8 temp path")).as_deref(),
            Some(dir.0.as_path())
        );
    }
}
