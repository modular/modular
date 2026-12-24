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
//! Compiles every family's tables from the vendored vocabularies, for tests.
//!
//! `compile_test_tables <out dir> <data dir>...` writes one `<name>.blob` per
//! family's `Artifact::name` into `<out dir>`, the directory tests name in
//! `FAST_TOKENIZER_TABLES_DIR`. Each input is read from the first data dir that
//! has it: under Bazel the checked-in and the downloaded vocabularies are in
//! different trees.
//!
//! `compile_test_tables --tiktoken <name> <ranks> <added> <out dir>` compiles
//! one tiktoken vocabulary named on the command line, for a family registered
//! from a descriptor whose vocabulary is vendored outside this tree. No shipped
//! library carries these tables: a served model reads them from its artifact or
//! the compile cache.
//!
//! The vendored inputs are conversions of each checkpoint's files (a tiktoken
//! rank file with its added-token table beside it, or `tokenizer.json`), so
//! this compiles them with `bpe`'s readers directly rather than through
//! `tokenizer_core::tables`, which reads a checkpoint's own files.

use std::{
    collections::HashSet,
    fs,
    io::Read,
    path::{Path, PathBuf},
};

use bpe::{
    applicative::PiecePath,
    artifact::{
        AddedToken, ArtifactReader, ConvertedTiktoken, HfTokenizerJson, Model, Source, Tiktoken,
    },
    blob::compile,
};

/// How a vendored vocabulary is read.
enum Input {
    /// A tiktoken rank file and its added-token table.
    Tiktoken {
        ranks: &'static str,
        added: &'static str,
    },
    /// As `Tiktoken`, with the merges transformers' converter derives.
    Converted {
        ranks: &'static str,
        added: &'static str,
    },
    /// `tokenizer.json`, with an optional added-token table over its own, and
    /// the piece path its decoder must imply.
    Hf {
        json: &'static str,
        added: Option<&'static str>,
        piece_path: PiecePath,
    },
}

const TABLES: &[(&str, Input)] = &[
    // DeepSeek V3/V3-0324 and V3.1+ share the ranks, up to the ids later
    // flavors respell.
    (
        "deepseek_base",
        Input::Tiktoken {
            ranks: "deepseek_base.tiktoken.gz",
            added: "deepseek_base_special.json",
        },
    ),
    (
        "deepseek_v41",
        Input::Tiktoken {
            ranks: "deepseek_base.tiktoken.gz",
            added: "deepseek_v41_special.json",
        },
    ),
    (
        "deepseek_v4",
        Input::Tiktoken {
            ranks: "deepseek_base.tiktoken.gz",
            added: "deepseek_v4_special.json",
        },
    ),
    (
        "kimi_k2",
        Input::Tiktoken {
            ranks: "kimi_k2.tiktoken.gz",
            added: "kimi_k2_special.json",
        },
    ),
    (
        "llama3",
        Input::Tiktoken {
            ranks: "llama3.tiktoken.gz",
            added: "llama3_special.json",
        },
    ),
    (
        "mimo_v2",
        Input::Tiktoken {
            ranks: "mimo_v2.tiktoken.gz",
            added: "mimo_v2_special.json",
        },
    ),
    (
        "glm5",
        Input::Converted {
            ranks: "glm5.tiktoken.gz",
            added: "glm5_special.json",
        },
    ),
    (
        "mistral_large4",
        Input::Converted {
            ranks: "mistral_large4.tiktoken.gz",
            added: "mistral_large4_special.json",
        },
    ),
    (
        "muse_spark",
        Input::Converted {
            ranks: "muse_spark.tiktoken.gz",
            added: "muse_spark_special.json",
        },
    ),
    (
        "qwen35",
        Input::Hf {
            json: "qwen35_tokenizer.json.gz",
            added: Some("qwen35_special.json"),
            piece_path: PiecePath::Bytes,
        },
    ),
    (
        "gemma4",
        Input::Hf {
            json: "gemma4_tokenizer.json.gz",
            added: None,
            piece_path: PiecePath::Chars,
        },
    ),
    (
        "nemotron_35_lightning",
        Input::Hf {
            json: "nemotron_35_lightning_tokenizer.json.gz",
            added: None,
            piece_path: PiecePath::Bytes,
        },
    ),
    (
        "hy4",
        Input::Hf {
            json: "hy4_tokenizer.json.gz",
            added: None,
            piece_path: PiecePath::Bytes,
        },
    ),
];

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if let [_, flag, name, ranks, added, out] = args.as_slice()
        && flag == "--tiktoken"
    {
        let (ranks, added) = (Path::new(ranks), Path::new(added));
        let dir = |path: &Path| path.parent().unwrap_or(Path::new(".")).to_path_buf();
        let file = |path: &Path| {
            path.file_name()
                .and_then(|f| f.to_str())
                .unwrap_or_else(|| panic!("{} names no file", path.display()))
                .to_owned()
        };
        let source = tiktoken(
            name,
            &[dir(ranks), dir(added)],
            &file(ranks),
            &file(added),
            false,
        );
        write(Path::new(out), name, &source);
        return;
    }
    let [_, out, data @ ..] = args.as_slice() else {
        panic!("usage: compile_test_tables <out dir> <data dir>...");
    };
    assert!(
        !data.is_empty(),
        "usage: compile_test_tables <out dir> <data dir>..."
    );
    let out = Path::new(out);
    let data: Vec<PathBuf> = data.iter().map(PathBuf::from).collect();
    let data = data.as_slice();
    fs::create_dir_all(out).unwrap_or_else(|e| panic!("cannot create {}: {e}", out.display()));
    for (name, input) in TABLES {
        let source = match input {
            Input::Tiktoken { ranks, added } => tiktoken(name, data, ranks, added, false),
            Input::Converted { ranks, added } => tiktoken(name, data, ranks, added, true),
            Input::Hf {
                json,
                added,
                piece_path,
            } => hf(name, data, json, *added, *piece_path),
        };
        write(out, name, &source);
    }
}

fn write(out: &Path, name: &str, source: &Source) {
    fs::create_dir_all(out).unwrap_or_else(|e| panic!("cannot create {}: {e}", out.display()));
    let blob = compile(source).unwrap_or_else(|e| panic!("{name} does not compile: {e}"));
    let path = out.join(format!("{name}.blob"));
    fs::write(&path, blob).unwrap_or_else(|e| panic!("cannot write {}: {e}", path.display()));
}

fn read(data: &[PathBuf], file: &str) -> String {
    let path = data
        .iter()
        .map(|dir| dir.join(file))
        .find(|path| path.exists())
        .unwrap_or_else(|| panic!("no data dir has {file}"));
    let bytes = fs::read(&path).unwrap_or_else(|e| panic!("cannot read {}: {e}", path.display()));
    if !file.ends_with(".gz") {
        return String::from_utf8(bytes).unwrap_or_else(|e| panic!("{file} is not UTF-8: {e}"));
    }
    let mut text = String::new();
    flate2::read::GzDecoder::new(bytes.as_slice())
        .read_to_string(&mut text)
        .unwrap_or_else(|e| panic!("{file} does not decompress to UTF-8: {e}"));
    text
}

fn tiktoken(name: &str, data: &[PathBuf], ranks: &str, added: &str, converted: bool) -> Source {
    let text = read(data, ranks);
    let mut source = if converted {
        ConvertedTiktoken { text: &text }.read()
    } else {
        Tiktoken { text: &text }.read()
    }
    .unwrap_or_else(|e| panic!("{name} is not a tiktoken rank file: {e}"));
    let added = added_tokens(name, &read(data, added));
    if let Model::HfBpe { merges, .. } = &mut source.model {
        // The converter's derivation walks every row of the rank table, so a
        // checkpoint whose added tokens sit inside those rows picks up splits
        // of their literals that its own merge list does not carry: HF's
        // added-token scan intercepts those bytes before any merge sees them.
        let mut splits: HashSet<(&[u8], &[u8])> = HashSet::new();
        for token in &added {
            let bytes = token.content.as_bytes();
            for at in 0..bytes.len() {
                splits.insert((&bytes[..at], &bytes[at..]));
            }
        }
        merges.retain(|(a, b)| !splits.contains(&(a.as_slice(), b.as_slice())));
    }
    source.added = added;
    source
}

fn hf(
    name: &str,
    data: &[PathBuf],
    json: &str,
    added: Option<&str>,
    expected: PiecePath,
) -> Source {
    let json = read(data, json);
    let mut reader = HfTokenizerJson::new(&json);
    if let Some(added) = added {
        reader = reader.with_added_tokens(added_tokens(name, &read(data, added)));
    }
    let source = reader
        .read()
        .unwrap_or_else(|e| panic!("{name} is not a BPE tokenizer.json: {e}"));
    if let Model::HfBpe { piece_path, .. } = &source.model {
        assert_eq!(
            *piece_path, expected,
            "{name}'s decoder implies the {piece_path:?} piece path, not {expected:?}"
        );
    }
    source
}

/// A vendored added-token table, sorted by id. Both checkpoint spellings stay
/// as fetched: `{"<token>": id}`, all special, and
/// `{"<token>": {"id", "special"}}`.
fn added_tokens(name: &str, json: &str) -> Vec<AddedToken> {
    let parsed: serde_json::Value = serde_json::from_str(json)
        .unwrap_or_else(|e| panic!("{name}'s special-token json does not parse: {e}"));
    let mut added: Vec<AddedToken> = parsed
        .as_object()
        .unwrap_or_else(|| panic!("{name}'s special-token json is not an object"))
        .iter()
        .map(|(content, entry)| {
            let (id, special) = match entry.as_u64() {
                Some(id) => (Some(id), true),
                None => (
                    entry["id"].as_u64(),
                    entry["special"]
                        .as_bool()
                        .unwrap_or_else(|| panic!("{name}'s {content} has no special flag")),
                ),
            };
            AddedToken {
                content: content.clone(),
                id: id
                    .and_then(|id| u32::try_from(id).ok())
                    .unwrap_or_else(|| panic!("{name}'s {content} has no u32 id")),
                special,
            }
        })
        .collect();
    added.sort_by_key(|t| t.id);
    added
}
