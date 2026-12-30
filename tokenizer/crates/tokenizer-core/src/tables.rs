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
//! A family's tables, compiled from the checkpoint being served.
//!
//! Each [`FamilySpec`] names a [`Recipe`]: which of the checkpoint's own files
//! hold its vocabulary and added tokens, and how to read them. [`compile`] runs
//! it and returns the blob the engines borrow, which `max export` writes into
//! an artifact and the runtimes map with [`FamilySpec::install_file`].

use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
};

use bpe::{
    applicative::PiecePath,
    artifact::{
        AddedToken, ArtifactReader, HfTokenizerJson, HfVocabRanks, ReadError, Source, Tiktoken,
        added_tokens_of_tokenizer_config, added_tokens_of_tokenizer_json,
        set_added_dropping_their_splits,
    },
    blob::{BlobError, CompileError},
};

use crate::{FamilySpec, SpecError};

/// Where a family's tables come from in its checkpoint.
#[derive(Clone, Copy, Debug)]
pub struct Recipe {
    pub vocab: VocabRecipe,
    pub added: AddedRecipe,
}

/// How the vocabulary is read.
#[derive(Clone, Copy, Debug)]
pub enum VocabRecipe {
    /// A tiktoken rank file the checkpoint ships, by its path in the repo.
    RankFile(&'static str),
    /// `tokenizer.json`'s `model.vocab` read as a rank table, in id order.
    Ranks,
    /// As [`VocabRecipe::Ranks`], with the merges transformers' tiktoken
    /// converter derives from the rows.
    ConvertedRanks,
    /// `tokenizer.json` read whole, merge list and all, and the piece path its
    /// decoder must imply: a checkpoint refresh that changed it would
    /// otherwise surface only as new ids.
    TokenizerJson(PiecePath),
}

/// Where the added-token table is read from.
#[derive(Clone, Copy, Debug)]
pub enum AddedRecipe {
    /// `tokenizer.json`'s `added_tokens`.
    TokenizerJson,
    /// `tokenizer.json`'s `added_tokens` flagged special. The family's
    /// [`SpecialsSpec::overrides`](crate::SpecialsSpec::overrides) layers the
    /// rest back on.
    TokenizerJsonSpecial,
    /// As [`TokenizerJsonSpecial`](Self::TokenizerJsonSpecial), then
    /// `<｜place▁holder▁no▁{n}｜>` at id `first + n` for every `n < count` left
    /// unnamed. Later checkpoints of a line rename some placeholders to
    /// non-special markers; restoring them keeps one table for every flavor,
    /// whose overrides name the markers.
    TokenizerJsonSpecialWithPlaceholders { first: u32, count: u32 },
    /// `tokenizer_config.json`'s `added_tokens_decoder`, which HF layers over
    /// `tokenizer.json`'s table and which can name more.
    TokenizerConfig,
    /// `tokenizer_config.json`'s `added_tokens_decoder`, then
    /// `<|reserved_token_{id}|>` for every unnamed id of the `count` after the
    /// rank table, as a checkpoint's custom tokenizer code generates them.
    /// Every token is special: which ones decode visibly is the family's
    /// [`Preserve`](crate::Preserve), not the checkpoint's flag.
    TokenizerConfigWithReserved { count: u32 },
}

impl Recipe {
    /// The checkpoint files this recipe reads, by their path in the repo.
    #[must_use]
    pub fn files(&self) -> Vec<&'static str> {
        let mut files = Vec::new();
        match self.vocab {
            VocabRecipe::RankFile(path) => files.push(path),
            VocabRecipe::Ranks | VocabRecipe::ConvertedRanks | VocabRecipe::TokenizerJson(_) => {
                files.push(TOKENIZER_JSON);
            }
        }
        match self.added {
            AddedRecipe::TokenizerJson
            | AddedRecipe::TokenizerJsonSpecial
            | AddedRecipe::TokenizerJsonSpecialWithPlaceholders { .. } => {
                files.push(TOKENIZER_JSON);
            }
            AddedRecipe::TokenizerConfig | AddedRecipe::TokenizerConfigWithReserved { .. } => {
                files.push(TOKENIZER_CONFIG);
            }
        }
        files.dedup();
        files
    }
}

/// The format version of the tables [`compile`] writes.
pub const FORMAT_VERSION: u32 = bpe::blob::VERSION;

pub const TOKENIZER_JSON: &str = "tokenizer.json";
pub const TOKENIZER_CONFIG: &str = "tokenizer_config.json";

/// A checkpoint's tokenizer files on disk, keyed by their path in the repo.
#[derive(Clone, Debug, Default)]
pub struct CheckpointFiles {
    files: BTreeMap<String, PathBuf>,
}

impl CheckpointFiles {
    /// Every file a recipe may read that `dir` holds.
    #[must_use]
    pub fn in_dir(dir: &Path) -> Self {
        let mut files = BTreeMap::new();
        for name in [TOKENIZER_JSON, TOKENIZER_CONFIG, "tiktoken.model"] {
            let path = dir.join(name);
            if path.is_file() {
                files.insert(name.to_string(), path);
            }
        }
        Self { files }
    }

    /// Name the local path of one repo file.
    #[must_use]
    pub fn with(mut self, name: impl Into<String>, path: impl Into<PathBuf>) -> Self {
        self.files.insert(name.into(), path.into());
        self
    }

    fn read(&self, family: &'static str, name: &'static str) -> Result<String, TablesError> {
        let path = self
            .files
            .get(name)
            .ok_or(TablesError::MissingFile { family, file: name })?;
        std::fs::read_to_string(path).map_err(|source| TablesError::Io {
            family,
            path: path.clone(),
            source,
        })
    }
}

/// Why a family's tables cannot be compiled or installed.
#[derive(Debug)]
#[non_exhaustive]
pub enum TablesError {
    /// The checkpoint lacks a file the family's recipe reads.
    MissingFile {
        family: &'static str,
        file: &'static str,
    },
    Io {
        family: &'static str,
        path: PathBuf,
        source: std::io::Error,
    },
    Read {
        family: &'static str,
        file: &'static str,
        source: ReadError,
    },
    Compile {
        family: &'static str,
        source: CompileError,
    },
    /// The bytes are not a blob this build reads, or fail their digest.
    Blob {
        family: &'static str,
        source: BlobError,
    },
    /// The blob's tables disagree with what the family declares, so its ids
    /// would be wrong: a fine-tune with another vocabulary or pre-tokenizer.
    Spec(SpecError),
    /// A process holds one table per family, and this one already has another.
    Conflict {
        family: &'static str,
        installed: u64,
        offered: u64,
    },
}

impl std::fmt::Display for TablesError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::MissingFile { family, file } => {
                write!(
                    f,
                    "{family}: the checkpoint has no {file} to compile the tables from"
                )
            }
            Self::Io {
                family,
                path,
                source,
            } => write!(f, "{family}: cannot read {}: {source}", path.display()),
            Self::Read {
                family,
                file,
                source,
            } => write!(f, "{family}: {file}: {source}"),
            Self::Compile { family, source } => {
                write!(f, "{family}: the tables do not compile: {source}")
            }
            Self::Blob { family, source } => {
                write!(f, "{family}: the tables are unreadable: {source}")
            }
            Self::Spec(e) => write!(f, "the tables do not fit their family: {e}"),
            Self::Conflict {
                family,
                installed,
                offered,
            } => write!(
                f,
                "{family}: this process already holds tables for vocabulary {installed:#018x}, \
                 and one process serves one vocabulary per family (offered {offered:#018x})"
            ),
        }
    }
}

impl std::error::Error for TablesError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io { source, .. } => Some(source),
            Self::Read { source, .. } => Some(source),
            Self::Compile { source, .. } => Some(source),
            Self::Blob { source, .. } => Some(source),
            Self::Spec(e) => Some(e),
            Self::MissingFile { .. } | Self::Conflict { .. } => None,
        }
    }
}

/// Compile `spec`'s tables from a checkpoint's own files.
///
/// # Errors
///
/// [`TablesError`] when a file the recipe reads is missing or malformed, the
/// tables do not compile, or the result disagrees with the family's spec.
pub fn compile(spec: &'static FamilySpec, files: &CheckpointFiles) -> Result<Vec<u8>, TablesError> {
    let family = spec.name;
    let recipe = spec.artifact.recipe;
    let read_err = |file: &'static str| {
        move |source| TablesError::Read {
            family,
            file,
            source,
        }
    };

    let added = match recipe.added {
        AddedRecipe::TokenizerJson => None,
        AddedRecipe::TokenizerJsonSpecial
        | AddedRecipe::TokenizerJsonSpecialWithPlaceholders { .. } => Some(
            added_tokens_of_tokenizer_json(&files.read(family, TOKENIZER_JSON)?, true)
                .map_err(read_err(TOKENIZER_JSON))?,
        ),
        AddedRecipe::TokenizerConfig | AddedRecipe::TokenizerConfigWithReserved { .. } => Some(
            match added_tokens_of_tokenizer_config(&files.read(family, TOKENIZER_CONFIG)?)
                .map_err(read_err(TOKENIZER_CONFIG))?
            {
                Some(added) => added,
                None => added_tokens_of_tokenizer_json(&files.read(family, TOKENIZER_JSON)?, false)
                    .map_err(read_err(TOKENIZER_JSON))?,
            },
        ),
    };

    let mut source: Source = match recipe.vocab {
        VocabRecipe::RankFile(path) => Tiktoken {
            text: &files.read(family, path)?,
        }
        .read()
        .map_err(read_err(path))?,
        VocabRecipe::Ranks | VocabRecipe::ConvertedRanks => HfVocabRanks {
            json: &files.read(family, TOKENIZER_JSON)?,
            converted: matches!(recipe.vocab, VocabRecipe::ConvertedRanks),
        }
        .read()
        .map_err(read_err(TOKENIZER_JSON))?,
        VocabRecipe::TokenizerJson(expected) => {
            let json = files.read(family, TOKENIZER_JSON)?;
            let mut reader = HfTokenizerJson::new(&json);
            if let Some(added) = &added {
                reader = reader.with_added_tokens(added.iter().cloned());
            }
            let source = reader.read().map_err(read_err(TOKENIZER_JSON))?;
            if let bpe::artifact::Model::HfBpe { piece_path, .. } = &source.model
                && *piece_path != expected
            {
                return Err(TablesError::Read {
                    family,
                    file: TOKENIZER_JSON,
                    source: ReadError::Unsupported {
                        flag: "decoder",
                        value: format!("implies the {piece_path:?} piece path, not {expected:?}"),
                    },
                });
            }
            source
        }
    };

    if !matches!(recipe.vocab, VocabRecipe::TokenizerJson(_)) {
        let mut added = match added {
            Some(added) => added,
            None => added_tokens_of_tokenizer_json(&files.read(family, TOKENIZER_JSON)?, false)
                .map_err(read_err(TOKENIZER_JSON))?,
        };
        match recipe.added {
            AddedRecipe::TokenizerConfigWithReserved { count } => {
                for token in &mut added {
                    token.special = true;
                }
                let first = rows(&source);
                name_unnamed(&mut added, first..first + count, |id| {
                    format!("<|reserved_token_{id}|>")
                });
            }
            AddedRecipe::TokenizerJsonSpecialWithPlaceholders { first, count } => {
                name_unnamed(&mut added, first..first + count, |id| {
                    format!("<｜place▁holder▁no▁{}｜>", id - first)
                });
            }
            _ => {}
        }
        set_added_dropping_their_splits(&mut source, added);
    }

    let blob =
        bpe::blob::compile(&source).map_err(|source| TablesError::Compile { family, source })?;
    spec.check_tables(&blob)?;
    Ok(blob)
}

fn rows(source: &Source) -> u32 {
    let n = match &source.model {
        bpe::artifact::Model::Tiktoken { rows } => rows.len(),
        bpe::artifact::Model::HfBpe { vocab, .. } => vocab.len(),
        _ => 0,
    };
    u32::try_from(n).expect("a vocabulary has fewer than 2^32 rows")
}

/// Name, as special, every id of `ids` that `added` leaves unnamed.
fn name_unnamed(
    added: &mut Vec<AddedToken>,
    ids: std::ops::Range<u32>,
    name: impl Fn(u32) -> String,
) {
    let named: std::collections::HashSet<u32> = added.iter().map(|t| t.id).collect();
    for id in ids.filter(|id| !named.contains(id)) {
        added.push(AddedToken {
            content: name(id),
            id,
            special: true,
        });
    }
    added.sort_by_key(|t| t.id);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::families::descriptor::register_json;

    /// A config that transformers v5 saved without `added_tokens_decoder`
    /// leaves `tokenizer.json`'s `added_tokens` as the whole table.
    #[test]
    fn a_config_without_an_added_tokens_table_falls_back_to_tokenizer_json() {
        let crate::SegmenterSpec::Scheme { pattern, .. } =
            crate::families::qwen35::QWEN35.segmenter
        else {
            unreachable!("Qwen 3.5 splits with a scheme");
        };
        let spec = register_json(
            &serde_json::json!({
                "name": "tables-test-config-fallback",
                "matches": [],
                "tables": {"name": "tables-test-config-fallback", "vocab": "ranks",
                           "added": "tokenizer_config"},
                "segmenter": {"scheme": "qwen35", "pattern": pattern},
            })
            .to_string(),
            None,
        )
        .expect("registers");
        let dir = std::env::temp_dir().join(format!("tables-fallback-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("a temp dir");
        std::fs::write(
            dir.join(TOKENIZER_JSON),
            r#"{"model": {"vocab": {"a": 0, "b": 1, "ab": 2}},
                "added_tokens": [{"content": "<s>", "id": 3, "special": true}]}"#,
        )
        .expect("writes");
        let with_config = |config: &str| {
            std::fs::write(dir.join(TOKENIZER_CONFIG), config).expect("writes");
            compile(spec, &CheckpointFiles::in_dir(&dir)).expect("compiles")
        };
        let declared =
            with_config(r#"{"added_tokens_decoder": {"3": {"content": "<s>", "special": true}}}"#);
        assert_eq!(with_config("{}"), declared);
        assert_ne!(with_config(r#"{"added_tokens_decoder": {}}"#), declared);
    }
}
