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
//! Shared test fixtures for the tokenizer crates: the live-HF-parity corpus
//! (`corpus.jsonl`, `models.json`, the Python oracle) and the workload fixtures
//! the benches replay (`agentic/*.txt`, `chat/*.json`). The benches and the
//! `tokenizer-models` parity harness both read through here, so a fixture added
//! once broadens both.

pub mod adversarial;
pub mod benchmark_units;
pub mod chat_shapes;
pub mod differential;
pub mod models;
pub mod oracle;

use std::path::{Path, PathBuf};

use serde_json::{Value, json};

/// The shared `tokenizer/testdata` directory. Under `bazel test` the
/// compile-time `CARGO_MANIFEST_DIR` sandbox is gone by run time and the data
/// arrives as runfiles instead, so try those first.
fn data_dir() -> PathBuf {
    runfiles_rlocation(RUNFILES_TESTDATA_MARKER)
        .and_then(|p| p.parent().map(Path::to_path_buf))
        .unwrap_or_else(|| {
            // <workspace>/crates/tokenizer-testdata -> <workspace>/testdata
            Path::new(
                &std::env::var("CARGO_MANIFEST_DIR")
                    .expect("CARGO_MANIFEST_DIR not set; run via cargo/bazel, or export it"),
            )
            .join("../../testdata")
        })
}

/// Locates `testdata/` through the runfiles tree; any file there would do.
const RUNFILES_TESTDATA_MARKER: &str = "tokenizer/testdata/models.json";

/// Where `bazel test` staged a repo-relative runfiles path: a real directory
/// tree, else a manifest (macOS local execution builds no symlink forest).
fn runfiles_rlocation(relative: &str) -> Option<PathBuf> {
    ["RUNFILES_DIR", "TEST_SRCDIR"]
        .into_iter()
        .find_map(|var| {
            std::env::var_os(var).and_then(|root| directory_rlocation(Path::new(&root), relative))
        })
        .or_else(|| {
            let manifest = std::env::var_os("RUNFILES_MANIFEST_FILE")?;
            manifest_rlocation(Path::new(&manifest), relative)
        })
}

/// A runfiles directory nests each repo's files one level down under its own
/// name, so check the direct join first and then every entry.
fn directory_rlocation(root: &Path, relative: &str) -> Option<PathBuf> {
    let direct = root.join(relative);
    if direct.exists() {
        return Some(direct);
    }
    std::fs::read_dir(root).ok()?.find_map(|entry| {
        let path = entry.ok()?.path().join(relative);
        path.exists().then_some(path)
    })
}

/// A manifest is `<runfiles-path> <real-path>` per line, under any repo name.
fn manifest_rlocation(manifest: &Path, relative: &str) -> Option<PathBuf> {
    let contents = std::fs::read_to_string(manifest).ok()?;
    let suffix = format!("/{relative}");
    contents.lines().find_map(|line| {
        let (runfiles_path, real_path) = line.split_once(' ')?;
        runfiles_path
            .ends_with(&suffix)
            .then(|| PathBuf::from(real_path))
    })
}

fn corpus_path() -> PathBuf {
    data_dir().join("corpus.jsonl")
}

pub fn models_json_path() -> PathBuf {
    data_dir().join("models.json")
}

/// Directory holding the Python HF oracle and corpus generator.
pub fn oracle_dir() -> PathBuf {
    data_dir().join("oracle")
}

/// A goldens file generated into `crates/tokenizer-models/testdata/` so that
/// crate can `include_str!` it. The one place crates above it look at runtime.
pub fn model_goldens_path(file: &str) -> PathBuf {
    Path::new(
        &std::env::var("CARGO_MANIFEST_DIR")
            .expect("CARGO_MANIFEST_DIR not set; run via cargo/bazel, or export it"),
    )
    .join("../tokenizer-models/testdata")
    .join(file)
}

pub fn agentic_dir() -> PathBuf {
    data_dir().join("agentic")
}

/// Advances a fixed generator and returns a zero-based rank with Zipf-like
/// density over `0..len`.
pub fn deterministic_zipf_index(state: &mut u64, len: usize) -> usize {
    assert!(len > 0, "Zipf population must not be empty");
    *state = state
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    let unit = (*state >> 11) as f64 / (1u64 << 53) as f64;
    // n^u is a one-based rank. Subtract one before indexing the row array.
    let one_based_rank = (len as f64).powf(unit) as usize;
    one_based_rank.saturating_sub(1).min(len - 1)
}

/// Directory of `*.json` chat/tool conversation fixtures.
pub fn chat_dir() -> PathBuf {
    data_dir().join("chat")
}

struct AgenticText {
    label: String,
    text: String,
}

fn agentic_texts() -> Vec<AgenticText> {
    read_dir_sorted(&agentic_dir(), "txt")
        .into_iter()
        .map(|path| AgenticText {
            label: file_stem(&path),
            text: read_to_string(&path),
        })
        .collect()
}

fn corpus_entries() -> Vec<Value> {
    read_to_string(&corpus_path())
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str(l).unwrap_or_else(|e| panic!("parse corpus line: {e}\n{l}")))
        .collect()
}

fn agentic_text_entries() -> Vec<Value> {
    agentic_texts()
        .into_iter()
        .map(|a| json!({"kind": "text", "category": "agentic", "text": a.text, "source": a.label}))
        .collect()
}

/// Each chat fixture file is an array of `{conversations, tools?}` objects;
/// `conversations` becomes the parity entry's `messages`.
fn chat_fixture_entries() -> Vec<Value> {
    let mut out = Vec::new();
    for path in read_dir_sorted(&chat_dir(), "json") {
        let category = file_stem(&path);
        let parsed: Value = serde_json::from_str(&read_to_string(&path))
            .unwrap_or_else(|e| panic!("parse chat fixture {}: {e}", path.display()));
        let items = parsed
            .as_array()
            .unwrap_or_else(|| panic!("chat fixture {} is not a JSON array", path.display()));
        for (i, item) in items.iter().enumerate() {
            let messages = item.get("conversations").unwrap_or_else(|| {
                panic!(
                    "chat fixture {} item {i} missing conversations",
                    path.display()
                )
            });
            let mut entry = json!({
                "kind": "chat",
                "category": format!("{category}#{i}"),
                "messages": messages,
                "add_generation_prompt": true,
            });
            if let Some(tools) = item.get("tools").filter(|v| !v.is_null()) {
                entry["tools"] = tools.clone();
            }
            out.push(entry);
        }
    }
    out
}

/// The full live-parity corpus. Agentic texts come first so the harness text
/// cap always reaches them, then `corpus.jsonl`, then the chat fixtures.
pub fn parity_corpus() -> Vec<Value> {
    let mut out = agentic_text_entries();
    out.extend(corpus_entries());
    out.extend(chat_fixture_entries());
    out
}

fn read_to_string(path: &Path) -> String {
    std::fs::read_to_string(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()))
}

fn read_dir_sorted(dir: &Path, ext: &str) -> Vec<PathBuf> {
    let mut paths: Vec<PathBuf> = std::fs::read_dir(dir)
        .unwrap_or_else(|e| panic!("read dir {}: {e}", dir.display()))
        .map(|e| {
            e.unwrap_or_else(|e| panic!("read dir entry {}: {e}", dir.display()))
                .path()
        })
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some(ext))
        .collect();
    paths.sort();
    paths
}

fn file_stem(path: &Path) -> String {
    path.file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or_default()
        .to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fixture_files_resolve() {
        assert!(data_dir().is_dir(), "missing {}", data_dir().display());
        assert!(corpus_path().is_file());
        assert!(models_json_path().is_file());
        assert!(oracle_dir().join("hf_oracle.py").is_file());
    }

    #[test]
    fn agentic_texts_load() {
        let texts = agentic_texts();
        assert_eq!(texts.len(), 5, "expected 5 agentic_*.txt files");
        for a in &texts {
            assert!(
                a.label.starts_with("agentic_"),
                "unexpected label {}",
                a.label
            );
            assert!(!a.text.is_empty(), "{} is empty", a.label);
        }
    }

    #[test]
    fn corpus_has_text_and_chat() {
        let entries = corpus_entries();
        assert!(
            entries.len() > 1000,
            "corpus unexpectedly small: {}",
            entries.len()
        );
        let kinds: std::collections::HashSet<_> = entries
            .iter()
            .filter_map(|e| e.get("kind").and_then(Value::as_str))
            .collect();
        assert!(kinds.contains("text"));
        assert!(kinds.contains("chat"));
    }

    #[test]
    fn chat_fixtures_adapt_to_chat_entries() {
        let entries = chat_fixture_entries();
        assert!(
            entries.len() >= 90,
            "expected ~95 conversations, got {}",
            entries.len()
        );
        for e in &entries {
            assert_eq!(e.get("kind").and_then(Value::as_str), Some("chat"));
            assert!(
                e.get("messages").and_then(Value::as_array).is_some(),
                "chat entry missing messages array"
            );
        }
        assert!(
            entries.iter().any(|e| {
                e.get("category")
                    .and_then(Value::as_str)
                    .is_some_and(|c| c.starts_with("tool_calls_k2vv"))
                    && e.get("tools").is_some()
            }),
            "tool_calls_k2vv fixtures should carry a tools array"
        );
    }

    #[test]
    fn special_token_injection_fixture_survives() {
        // The fixture embeds literal control strings in user content.
        let kept = chat_fixture_entries().iter().any(|e| {
            e.get("category")
                .and_then(Value::as_str)
                .is_some_and(|c| c.starts_with("special_tokens_inject"))
                && serde_json::to_string(e).unwrap().contains("<|")
        });
        assert!(
            kept,
            "special_tokens_inject fixture missing or stripped of control strings"
        );
    }

    #[test]
    fn parity_corpus_puts_agentic_first() {
        let corpus = parity_corpus();
        for e in corpus.iter().take(agentic_texts().len()) {
            assert_eq!(e.get("kind").and_then(Value::as_str), Some("text"));
            assert_eq!(e.get("category").and_then(Value::as_str), Some("agentic"));
        }
    }

    #[test]
    fn deterministic_zipf_indices_are_bounded_reproducible_and_skewed() {
        const POPULATION: usize = 128;
        const SAMPLES: usize = 10_000;
        const SEED: u64 = 0x2545_f491_4f6c_dd1d;

        let mut first_state = SEED;
        let first: Vec<_> = (0..SAMPLES)
            .map(|_| deterministic_zipf_index(&mut first_state, POPULATION))
            .collect();
        let mut second_state = SEED;
        let second: Vec<_> = (0..SAMPLES)
            .map(|_| deterministic_zipf_index(&mut second_state, POPULATION))
            .collect();
        assert_eq!(first, second);
        assert!(first.iter().all(|&index| index < POPULATION));
        assert!(
            first.contains(&0),
            "the most frequent row was never sampled"
        );

        let top_ten = first.iter().filter(|&&index| index < 10).count();
        let bottom_ten = first
            .iter()
            .filter(|&&index| index >= POPULATION - 10)
            .count();
        assert!(
            top_ten > bottom_ten * 4,
            "distribution is not rank-skewed: top={top_ten}, bottom={bottom_ten}"
        );
    }
}
