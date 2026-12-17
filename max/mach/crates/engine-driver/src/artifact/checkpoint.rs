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
//! What the engine reads from the checkpoint beside its weights, resolved as
//! MAX Serve's tokenizer resolves it (`resolve_eos_token_ids` and
//! `resolve_token_id_bound` in `max/python/max/pipelines/lib/tokenizer.py`).

use std::path::{Path, PathBuf};

use serde_json::Value;
use smallvec::SmallVec;

pub(crate) struct Checkpoint {
    /// The tokenizer's EOS token, then the ids `config.json` and
    /// `generation_config.json` name in `eos_token_id`, each id once.
    pub eos_token_ids: SmallVec<[i64; 4]>,
    /// One past the largest token id a prompt may hold: the text config's
    /// `vocab_size`.
    pub vocab_size: usize,
    /// How many leading logit entries are real token ids.
    pub sampleable_vocab: usize,
}

/// The checkpoint directory `weights_path` names: the path itself, or the
/// directory holding the weights file it names.
pub(crate) fn dir(weights_path: &str) -> PathBuf {
    let path = Path::new(weights_path);
    if path.is_file() {
        path.parent().unwrap_or(Path::new(".")).to_path_buf()
    } else {
        path.to_path_buf()
    }
}

/// Reads `dir`'s configs.
///
/// # Errors
/// A `config.json` that is missing, unreadable or names no text `vocab_size`,
/// or a tokenizer EOS token `tokenizer.json` has no id for.
pub(crate) fn read(dir: &Path) -> Result<Checkpoint, String> {
    let config = read_json(&dir.join("config.json"))?
        .ok_or_else(|| format!("{} has no config.json", dir.display()))?;
    let vocab_size = ["text_config", "llm_config"]
        .into_iter()
        .find_map(|key| config.get(key)?.get("vocab_size"))
        .or_else(|| config.get("vocab_size"))
        .and_then(Value::as_u64)
        .and_then(|n| usize::try_from(n).ok())
        .ok_or_else(|| format!("{}/config.json names no vocab_size", dir.display()))?;
    let mut eos_token_ids = SmallVec::new();
    let mut add = |ids: &[i64]| {
        for &id in ids {
            if !eos_token_ids.contains(&id) {
                eos_token_ids.push(id);
            }
        }
    };
    add(&tokenizer_eos(dir)?);
    add(&token_ids(config.get("eos_token_id")));
    if let Some(generation) = read_json(&dir.join("generation_config.json"))? {
        add(&token_ids(generation.get("eos_token_id")));
    }
    Ok(Checkpoint {
        eos_token_ids,
        vocab_size,
        sampleable_vocab: vocab_size,
    })
}

/// The id of the EOS token `tokenizer_config.json` names, which
/// `tokenizer.json` lists among its added tokens or its vocabulary; none
/// when the checkpoint names no EOS token.
fn tokenizer_eos(dir: &Path) -> Result<Vec<i64>, String> {
    let Some(config) = read_json(&dir.join("tokenizer_config.json"))? else {
        return Ok(Vec::new());
    };
    let Some(token) = config.get("eos_token").and_then(|token| {
        token
            .as_str()
            .or_else(|| token.get("content").and_then(Value::as_str))
    }) else {
        return Ok(Vec::new());
    };
    let tokenizer = read_json(&dir.join("tokenizer.json"))?.ok_or_else(|| {
        format!(
            "{} names EOS token {token:?} but has no tokenizer.json",
            dir.display()
        )
    })?;
    let added = tokenizer
        .get("added_tokens")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .find(|added| added.get("content").and_then(Value::as_str) == Some(token))
        .and_then(|added| added.get("id"));
    let id = added
        .or_else(|| tokenizer.get("model")?.get("vocab")?.get(token))
        .and_then(Value::as_i64)
        .ok_or_else(|| {
            format!(
                "{}/tokenizer.json has no id for its EOS token {token:?}",
                dir.display()
            )
        })?;
    Ok(vec![id])
}

/// An `eos_token_id`: one id, a list of them, or unset.
fn token_ids(value: Option<&Value>) -> Vec<i64> {
    match value {
        Some(Value::Array(ids)) => ids.iter().filter_map(Value::as_i64).collect(),
        Some(id) => id.as_i64().into_iter().collect(),
        None => Vec::new(),
    }
}

/// `path` parsed, or `None` when there is no such file.
fn read_json(path: &Path) -> Result<Option<Value>, String> {
    match std::fs::read_to_string(path) {
        Ok(text) => serde_json::from_str(&text)
            .map(Some)
            .map_err(|e| format!("cannot parse {}: {e}", path.display())),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(format!("cannot read {}: {e}", path.display())),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn checkpoint(files: &[(&str, &str)]) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "engine-executor-checkpoint-{}-{}",
            std::process::id(),
            files.len()
        ));
        std::fs::create_dir_all(&dir).expect("create checkpoint dir");
        for (name, text) in files {
            std::fs::write(dir.join(name), text).expect("write checkpoint file");
        }
        dir
    }

    #[test]
    fn eos_is_the_tokenizers_then_each_configs_once() {
        let dir = checkpoint(&[
            (
                "config.json",
                r#"{"eos_token_id": [1, 106], "text_config": {"vocab_size": 262144}}"#,
            ),
            (
                "generation_config.json",
                r#"{"eos_token_id": [1, 106, 50]}"#,
            ),
            (
                "tokenizer_config.json",
                r#"{"eos_token": {"content": "<eos>"}}"#,
            ),
            (
                "tokenizer.json",
                r#"{"added_tokens": [{"id": 1, "content": "<eos>"}], "model": {"vocab": {}}}"#,
            ),
        ]);
        let read = read(&dir).expect("read the checkpoint");
        assert_eq!(read.eos_token_ids.as_slice(), &[1, 106, 50]);
        assert_eq!(read.vocab_size, 262_144);
        std::fs::remove_dir_all(dir).expect("remove checkpoint dir");
    }
}
