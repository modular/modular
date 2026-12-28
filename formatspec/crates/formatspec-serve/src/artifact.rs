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
//! A pipeline artifact `max export` wrote, each file read only once it matches
//! its sha256 in `metadata.json`. The checkpoint files it references are
//! resolved in the Hugging Face cache at the commit the export recorded.
//!
//! Opening refuses an artifact of another format version, and one whose
//! `LICENSE` was altered, removed or moved: every artifact carries the MAX
//! License there, bound by its sha256 like any other file.

use std::path::{Component, Path, PathBuf};

use serde_json::Value;
use sha2::{Digest, Sha256};
use tokenizer_models::{dispatch::ArtifactTokenizer, universal};

/// The artifact format version this orchestrator reads, MAX's
/// `ARTIFACT_VERSION`.
pub const ARTIFACT_VERSION: u64 = 7;

/// What each artifact format version changed, as MAX's `FORMAT_CHANGES`
/// records it, so a refusal names every change since the artifact's version.
const FORMAT_CHANGES: &[(u64, &str)] = &[
    (
        2,
        "engine_config records the parallel layout, the capture limits and the speculative \
         facts, and the overlap helpers are model roles",
    ),
    (
        3,
        "each KV cache records the dispatch descriptor an engine boots with",
    ),
    (
        4,
        "the fast-tokenizer tables live in the artifact, beside the LICENSE and README.md \
         every artifact carries",
    ),
    (
        5,
        "engine_config's capture limits drop max_batch_size: graphs without step limits \
         capture every batch size",
    ),
    (
        6,
        "weight_loader can name a stage's graph's weights per stage, and stages that compile \
         to one program share its MEF",
    ),
    (
        7,
        "decoder heads name their output leaves logits and tap declarations, and a decoder \
         takes logit_rows or no row input where it took return_n_logits",
    ),
];

/// The file every artifact carries the MAX License in.
pub const LICENSE_FILE: &str = "LICENSE";

/// An opened pipeline artifact.
#[derive(Debug)]
pub struct Artifact {
    dir: PathBuf,
    metadata: Value,
    sections: Value,
}

impl Artifact {
    /// The artifact at `dir`: its `metadata.json`, and its `artifact.json`
    /// checked against it.
    ///
    /// # Errors
    ///
    /// Why either file could not be read, parsed or matched to its sha256, an
    /// artifact of another format version, or a `LICENSE` that does not match
    /// its sha256.
    pub fn open(dir: &Path) -> Result<Self, String> {
        let metadata = std::fs::read(dir.join("metadata.json"))
            .map_err(|error| format!("metadata.json: {error}"))?;
        let mut artifact = Artifact {
            dir: dir.to_owned(),
            metadata: serde_json::from_slice(&metadata)
                .map_err(|error| format!("metadata.json: {error}"))?,
            sections: Value::Null,
        };
        check_version(dir, &artifact.metadata)?;
        artifact.read(LICENSE_FILE)?;
        artifact.sections = serde_json::from_slice(&artifact.read("artifact.json")?)
            .map_err(|error| format!("artifact.json: {error}"))?;
        Ok(artifact)
    }

    /// The section `name` of `artifact.json`, or `None` when the export wrote none.
    #[must_use]
    pub fn section(&self, name: &str) -> Option<&Value> {
        self.sections.get(name)
    }

    /// The bytes of `name`, a path inside the artifact, once they match the
    /// sha256 `metadata.json` records for it.
    ///
    /// # Errors
    ///
    /// A path outside the artifact, a file that cannot be read, or one whose
    /// sha256 is unrecorded or differs.
    pub fn read(&self, name: &str) -> Result<Vec<u8>, String> {
        let clean = Path::new(name)
            .components()
            .all(|component| matches!(component, Component::Normal(_)));
        if !clean {
            return Err(format!("{name:?} is not a path inside the artifact"));
        }
        let bytes =
            std::fs::read(self.dir.join(name)).map_err(|error| format!("{name}: {error}"))?;
        let expected = self
            .metadata
            .get("files")
            .and_then(|files| files.get(name))
            .and_then(Value::as_str)
            .ok_or_else(|| format!("metadata.json lists no sha256 for {name}"))?;
        let actual: String = Sha256::digest(&bytes)
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect();
        if actual != expected {
            return Err(format!(
                "{name} does not match its recorded sha256; re-export the artifact"
            ));
        }
        Ok(bytes)
    }

    /// The tokenizer the `tokenizer` section names, or `None` when there is none.
    /// A fast-path family reads the artifact's compiled tables, when it has
    /// them; only a missing or universal family reads the checkpoint's files.
    ///
    /// # Errors
    ///
    /// A malformed section, a file that fails [`Artifact::read`], a referenced
    /// checkpoint file that cannot be resolved, a family descriptor that does
    /// not register, a family,
    /// flavor or template [`ArtifactTokenizer::new`] refuses, or a template the
    /// named family's patch or compile refuses.
    pub fn tokenizer(&self) -> Result<Option<ArtifactTokenizer>, String> {
        let Some(section) = self.section("tokenizer") else {
            return Ok(None);
        };
        let string = |key: &str| match section.get(key) {
            None | Some(Value::Null) => Ok(None),
            Some(value) => value
                .as_str()
                .map(Some)
                .ok_or_else(|| format!("tokenizer.{key} is not a string")),
        };
        let reference = |group: &str, name: &str| {
            section
                .get(group)
                .and_then(|entries| entries.get(name))
                .map(|entry| {
                    entry
                        .get("$file")
                        .and_then(Value::as_str)
                        .ok_or_else(|| format!("tokenizer.{group}.{name} is not a file"))
                })
                .transpose()
        };
        let text = |name: &str| {
            reference("chat_templates", name)?
                .map(|path| {
                    String::from_utf8(self.read(path)?).map_err(|error| format!("{path}: {error}"))
                })
                .transpose()
        };
        let checkpoint_file = |name: &str| {
            section
                .get("files")
                .and_then(|files| files.get(name))
                .map(|entry| {
                    let field = |key: &str| {
                        entry
                            .get("$hf")
                            .and_then(|reference| reference.get(key))
                            .and_then(Value::as_str)
                            .ok_or_else(|| {
                                format!("tokenizer.files.{name} is not a Hugging Face reference")
                            })
                    };
                    let path = field("path")?;
                    if !Path::new(path)
                        .components()
                        .all(|component| matches!(component, Component::Normal(_)))
                    {
                        return Err(format!("{path:?} is not a path inside a checkpoint"));
                    }
                    universal::checkpoint_file(field("repo_id")?, field("revision")?, path)
                })
                .transpose()
        };
        let family = string("family")?;
        let (tool_use, tokenizer_json, tokenizer_config) =
            if family.is_none_or(|family| family == "universal") {
                (
                    text("tool_use")?,
                    checkpoint_file("tokenizer.json")?,
                    checkpoint_file("tokenizer_config.json")?,
                )
            } else {
                (None, None, None)
            };
        // The checkpoint's repo id, which names the tokenizer where the
        // request's model name otherwise would. A local directory is not a
        // checkpoint name, so it records none and the request's name keeps
        // picking, as it does without an artifact.
        let checkpoint = section
            .get("files")
            .and_then(|files| files.get("tokenizer.json"))
            .and_then(|entry| entry.get("$hf"))
            .and_then(|reference| reference.get("repo_id"))
            .and_then(Value::as_str)
            .filter(|repo_id| !Path::new(repo_id).is_dir())
            .map(str::to_owned);
        let tables = match section.get("tables") {
            None | Some(Value::Null) => None,
            Some(entry) => {
                let path = entry
                    .get("$file")
                    .and_then(Value::as_str)
                    .ok_or("tokenizer.tables is not a file")?;
                // Hashed here, so the install skips its own check of every byte.
                self.read(path)?;
                Some(self.dir.join(path))
            }
        };
        // A family registered at run time travels with the artifact, so the
        // reader serves it without the package that registered it.
        if let Some(entry) = section.get("descriptor").filter(|v| !v.is_null()) {
            let path = entry
                .get("$file")
                .and_then(Value::as_str)
                .ok_or("tokenizer.descriptor is not a file")?;
            let json =
                String::from_utf8(self.read(path)?).map_err(|error| format!("{path}: {error}"))?;
            tokenizer_models::dispatch::register_family(&json)
                .map_err(|error| format!("{path}: {error}"))?;
        }
        let tokenizer = ArtifactTokenizer::new(
            family,
            string("flavor")?,
            text("default")?,
            tool_use,
            tokenizer_json,
            tokenizer_config,
        )?
        .with_hashed_tables(tables)
        .with_checkpoint(checkpoint);
        if !tokenizer.reads_model() {
            tokenizer.build("", tokenizer_models::cache::Config::default())?;
        }
        Ok(Some(tokenizer))
    }
}

/// Refuses an artifact of a format version other than [`ARTIFACT_VERSION`],
/// saying what changed since it, or that it is newer than this build reads.
fn check_version(dir: &Path, metadata: &Value) -> Result<(), String> {
    let version = metadata
        .get("artifact_version")
        .and_then(Value::as_u64)
        .ok_or("metadata.json records no artifact_version")?;
    if version == ARTIFACT_VERSION {
        return Ok(());
    }
    let exported = format!(
        "{} was exported by MAX {} in artifact format {version}",
        dir.display(),
        metadata
            .get("max_version")
            .and_then(Value::as_str)
            .unwrap_or("of an unknown version")
    );
    if version > ARTIFACT_VERSION {
        return Err(format!(
            "{exported}, which this orchestrator (format {ARTIFACT_VERSION}) cannot read. \
             Upgrade it, or export the artifact with the MAX it ships with."
        ));
    }
    let changes: Vec<&str> = FORMAT_CHANGES
        .iter()
        .filter(|(at, _)| *at > version)
        .map(|(_, change)| *change)
        .collect();
    Err(format!(
        "{exported}. The artifact format has changed significantly since, and this \
         orchestrator (format {ARTIFACT_VERSION}) reads only the new one: {}. Regenerate the \
         artifact with `max export` from the matching version of MAX.",
        changes.join("; ")
    ))
}

#[cfg(test)]
mod tests {
    use serde_json::json;
    use tokenizer_models::{
        ChatTokenizer,
        cache::Config,
        raw::{RawContent, RawMessage},
    };

    use super::*;

    const TEMPLATE: &str = "tokenizer/chat_templates/default.jinja";

    /// Writes an artifact as `max export` does: `tokenizer` as its section, and
    /// `files` beside it, each listed with its sha256 in `metadata.json`.
    fn write(dir: &Path, tokenizer: &Value, files: &[(&str, &str)]) {
        let sections = json!({ "tokenizer": tokenizer }).to_string();
        let mut listed = json!({});
        for (name, contents) in files.iter().chain([
            &("artifact.json", sections.as_str()),
            &(LICENSE_FILE, "MAX License"),
        ]) {
            let path = dir.join(name);
            std::fs::create_dir_all(path.parent().expect("a parent")).expect("creates");
            std::fs::write(&path, contents).expect("writes");
            listed[*name] = format!("{:x}", Sha256::digest(contents)).into();
        }
        std::fs::write(
            dir.join("metadata.json"),
            json!({
                "artifact_version": ARTIFACT_VERSION,
                "max_version": "26.8.0",
                "files": listed,
            })
            .to_string(),
        )
        .expect("writes");
    }

    fn llama3() -> Value {
        json!({
            "family": "llama3",
            "flavor": "standard",
            "files": {"tokenizer.json": {"$hf": {"repo_id": "meta-llama/Llama-3.1-8B-Instruct", "revision": "0".repeat(40), "path": "tokenizer.json"}}},
            "chat_templates": {"default": {"$file": TEMPLATE}},
        })
    }

    /// A reference to `name` in the local checkpoint `write` puts under `checkpoint/`.
    fn checkpoint(dir: &Path, name: &str) -> Value {
        let repo = dir.join("checkpoint");
        json!({"$hf": {"repo_id": repo.to_str().expect("a UTF-8 path"), "revision": "main", "path": name}})
    }

    fn tokenizer(dir: &Path) -> Result<Option<ArtifactTokenizer>, String> {
        Artifact::open(dir)?.tokenizer()
    }

    /// Rewrites `metadata.json`'s `artifact_version`.
    fn set_version(dir: &Path, version: u64) {
        let path = dir.join("metadata.json");
        let mut metadata: Value =
            serde_json::from_slice(&std::fs::read(&path).expect("reads")).expect("parses");
        metadata["artifact_version"] = version.into();
        std::fs::write(&path, metadata.to_string()).expect("writes");
    }

    /// An artifact of an older format says what changed and asks for a
    /// re-export; a newer one asks for an upgrade.
    #[test]
    fn another_format_version_is_refused_saying_why() {
        let dir = tempfile::tempdir().expect("a temp dir");
        write(dir.path(), &llama3(), &[(TEMPLATE, "T")]);
        Artifact::open(dir.path()).expect("the current format opens");

        // Format 6 predates entry 7, so the refusal names that entry.
        set_version(dir.path(), 6);
        let older = Artifact::open(dir.path()).expect_err("an older format is refused");
        let exported_in = "in artifact format 6";
        assert!(older.contains(exported_in), "{older}");
        assert!(
            older.contains("takes logit_rows or no row input"),
            "{older}"
        );
        assert!(
            older.contains("Regenerate the artifact with `max export`"),
            "{older}"
        );

        set_version(dir.path(), ARTIFACT_VERSION + 1);
        let newer = Artifact::open(dir.path()).expect_err("a newer format is refused");
        assert!(newer.contains("cannot read. Upgrade it"), "{newer}");
    }

    /// `LICENSE` is bound by its sha256: altered, removed or moved, the
    /// artifact does not open.
    #[test]
    fn an_artifact_whose_license_changed_is_refused() {
        type Tamper = fn(&Path);
        let tampers: [(&str, Tamper); 3] = [
            ("altered", |dir| {
                std::fs::write(dir.join(LICENSE_FILE), "other terms").expect("writes");
            }),
            ("removed", |dir| {
                std::fs::remove_file(dir.join(LICENSE_FILE)).expect("removes");
            }),
            ("moved", |dir| {
                std::fs::create_dir(dir.join("legal")).expect("creates");
                std::fs::rename(dir.join(LICENSE_FILE), dir.join("legal/LICENSE")).expect("moves");
            }),
        ];
        for (how, tamper) in tampers {
            let dir = tempfile::tempdir().expect("a temp dir");
            write(dir.path(), &llama3(), &[(TEMPLATE, "T")]);
            tamper(dir.path());
            let error = Artifact::open(dir.path()).expect_err(how);
            assert!(error.contains("LICENSE"), "{how}: {error}");
        }
    }

    /// The `tables` file is read only once it matches its sha256, and then
    /// installed for the family the section names.
    #[test]
    fn the_tables_file_is_hashed_and_installed() {
        let tables = std::fs::read(
            tokenizer_core::families::mimo_v2::MIMO_V2
                .tables_dir_file()
                .expect("FAST_TOKENIZER_TABLES_DIR names the compiled tables"),
        )
        .expect("reads the compiled tables");
        let section = json!({
            "family": "mimo-v2",
            "flavor": null,
            "files": {},
            "chat_templates": {"default": {"$file": TEMPLATE}},
            "tables": {"$file": "tokenizer/tables.blob"},
        });
        let dir = tempfile::tempdir().expect("a temp dir");
        write(
            dir.path(),
            &section,
            &[(TEMPLATE, "{{ messages[0]['content'] }}")],
        );
        std::fs::write(dir.path().join("tokenizer/tables.blob"), &tables).expect("writes");
        let unbound = tokenizer(dir.path()).expect_err("an unlisted tables file is refused");
        assert!(
            unbound.contains("lists no sha256 for tokenizer/tables.blob"),
            "{unbound}"
        );

        let path = dir.path().join("metadata.json");
        let mut metadata: Value =
            serde_json::from_slice(&std::fs::read(&path).expect("reads")).expect("parses");
        metadata["files"]["tokenizer/tables.blob"] = format!("{:x}", Sha256::digest(tables)).into();
        std::fs::write(&path, metadata.to_string()).expect("writes");
        tokenizer(dir.path())
            .expect("the tables install")
            .expect("a tokenizer section");
    }

    /// The artifact's tokenizer at `dir`, which the section must name.
    fn named(dir: &Path) -> ArtifactTokenizer {
        tokenizer(dir)
            .expect("the section reads")
            .expect("the artifact names a tokenizer")
    }

    /// The family `tokenizer` builds as for `model`, and the prompt it renders
    /// for one user turn.
    fn rendered(tokenizer: &ArtifactTokenizer, model: &str) -> (&'static str, String) {
        let mut built = tokenizer
            .build(model, Config::default())
            .expect("the tokenizer builds");
        let turn = RawMessage {
            role: "user",
            content: Some(RawContent::Text("hi")),
            name: None,
            reasoning_content: None,
            tool_call_id: None,
            tool_calls: Vec::new(),
        };
        let ids = built
            .encode_chat(&[turn], None, true, None)
            .expect("the turn renders")
            .to_vec();
        let prompt = built.decode_raw(&ids).expect("the ids decode");
        (
            built.family_name(),
            String::from_utf8(prompt).expect("UTF-8"),
        )
    }

    /// Every model name builds as the artifact's family on its template; a
    /// fast-path family's listed `tokenizer.json` is never read.
    #[test]
    fn the_artifact_names_the_family_and_the_template_it_renders() {
        let dir = tempfile::tempdir().expect("a temp dir");
        write(
            dir.path(),
            &llama3(),
            &[(TEMPLATE, "ARTIFACT {{ messages[0]['content'] }}")],
        );
        let tokenizer = named(dir.path());

        for model in ["Qwen/Qwen3.8-27B", "gpt-4o"] {
            let (family, prompt) = rendered(&tokenizer, model);
            assert_eq!(family, "llama3", "{model}");
            assert_eq!(prompt, "ARTIFACT hi", "{model}");
        }
    }

    /// Universal builds from the checkpoint files the artifact references, not
    /// the ones the model's name finds in the Hub cache.
    #[test]
    fn a_universal_artifact_builds_from_its_own_files() {
        let dir = tempfile::tempdir().expect("a temp dir");
        let words = json!({
            "model": {
                "type": "WordLevel",
                "vocab": {"[UNK]": 0, "ARTIFACT": 1, "hi": 2},
                "unk_token": "[UNK]",
            },
            "pre_tokenizer": {"type": "Whitespace"},
        })
        .to_string();
        let section = json!({
            "family": "universal",
            "flavor": null,
            "files": {
                "tokenizer.json": checkpoint(dir.path(), "tokenizer.json"),
                "tokenizer_config.json": checkpoint(dir.path(), "tokenizer_config.json"),
            },
            "chat_templates": {"default": {"$file": TEMPLATE}},
        });
        write(
            dir.path(),
            &section,
            &[
                ("checkpoint/tokenizer.json", &words),
                (
                    "checkpoint/tokenizer_config.json",
                    r#"{"bos_token": "ARTIFACT"}"#,
                ),
                (TEMPLATE, "{{ bos_token }} {{ messages[0]['content'] }}"),
            ],
        );
        let (family, prompt) = rendered(&named(dir.path()), "nobody/ships-this-one");
        assert_eq!(family, "universal");
        assert_eq!(prompt, "ARTIFACT hi");
    }

    /// With no family, each model name picks its own: a fast path when the name
    /// matches one, and otherwise Universal on the artifact's files.
    #[test]
    fn a_missing_family_is_picked_per_model_name() {
        let dir = tempfile::tempdir().expect("a temp dir");
        let words = json!({
            "model": {
                "type": "WordLevel",
                "vocab": {"[UNK]": 0, "ARTIFACT": 1, "hi": 2},
                "unk_token": "[UNK]",
            },
            "pre_tokenizer": {"type": "Whitespace"},
        })
        .to_string();
        let section = json!({
            "family": null,
            "flavor": null,
            "files": {"tokenizer.json": checkpoint(dir.path(), "tokenizer.json")},
            "chat_templates": {"default": {"$file": TEMPLATE}},
        });
        write(
            dir.path(),
            &section,
            &[
                ("checkpoint/tokenizer.json", &words),
                (TEMPLATE, "ARTIFACT {{ messages[0]['content'] }}"),
            ],
        );
        let tokenizer = named(dir.path());

        for (model, expected) in [
            ("meta-llama/Llama-3.1-8B-Instruct", "llama3"),
            ("nobody/ships-this-one", "universal"),
        ] {
            let (family, prompt) = rendered(&tokenizer, model);
            assert_eq!(family, expected, "{model}");
            assert_eq!(prompt, "ARTIFACT hi", "{model}");
        }
    }

    /// A Hub repo id in the section's file references names the tokenizer, so
    /// the request's model name reads nothing: every name builds the one the
    /// checkpoint declares. A local directory records no name, and the
    /// request's name keeps picking as it does without an artifact.
    #[test]
    fn a_hub_repo_id_names_the_tokenizer_a_local_path_does_not() {
        let words = json!({
            "model": {
                "type": "WordLevel",
                "vocab": {"[UNK]": 0, "ARTIFACT": 1, "hi": 2},
                "unk_token": "[UNK]",
            },
            "pre_tokenizer": {"type": "Whitespace"},
        })
        .to_string();
        let hub = json!({"$hf": {
            "repo_id": "meta-llama/Llama-3.1-8B-Instruct",
            "revision": "0".repeat(40),
            "path": "tokenizer.json",
        }});
        let section = |files: Value| {
            json!({
                "family": null,
                "flavor": null,
                "files": files,
                "chat_templates": {"default": {"$file": TEMPLATE}},
            })
        };

        // A Hub repo id is recorded as the checkpoint name. The reference
        // itself cannot resolve in a unit test — the HF cache is not
        // populated and the network is not reached — so the read fails
        // naming the repo id, which proves the reference was read. The
        // recording it drives is pinned in tokenizer-models, where
        // `with_checkpoint` is set directly and the build is exercised.
        let dir = tempfile::tempdir().expect("a temp dir");
        write(
            dir.path(),
            &section(json!({"tokenizer.json": hub})),
            &[(TEMPLATE, "ARTIFACT {{ messages[0]['content'] }}")],
        );
        let error = tokenizer(dir.path()).expect_err("the Hub file does not resolve offline");
        assert!(
            error.contains("meta-llama/Llama-3.1-8B-Instruct"),
            "{error}"
        );

        let dir = tempfile::tempdir().expect("a temp dir");
        write(
            dir.path(),
            &section(json!({"tokenizer.json": checkpoint(dir.path(), "tokenizer.json")})),
            &[
                ("checkpoint/tokenizer.json", &words),
                (TEMPLATE, "ARTIFACT {{ messages[0]['content'] }}"),
            ],
        );
        let local = named(dir.path());
        assert_eq!(local.checkpoint(), None, "a local path records no name");
        assert!(
            local.reads_model(),
            "a local path records no checkpoint name"
        );
        let (family, prompt) = rendered(&local, "meta-llama/Llama-3.1-8B-Instruct");
        assert_eq!(family, "llama3");
        assert_eq!(prompt, "ARTIFACT hi");
    }

    /// With no family and no `tokenizer.json`, a name no fast path takes builds
    /// Universal from the Hub cache, as it does without an artifact.
    #[test]
    #[allow(
        unsafe_code,
        reason = "cargo-nextest runs each test in its own process, so mutating the process environment cannot race another test"
    )]
    fn a_missing_family_without_files_falls_back_to_the_hub_cache() {
        let hub = tempfile::tempdir().expect("a temp dir");
        let repo = hub.path().join("models--nobody--base");
        let snapshot = repo.join("snapshots").join("0123abcd");
        std::fs::create_dir_all(repo.join("refs")).expect("creates");
        std::fs::create_dir_all(&snapshot).expect("creates");
        std::fs::write(repo.join("refs").join("main"), "0123abcd").expect("writes");
        let words = json!({
            "model": {
                "type": "WordLevel",
                "vocab": {"[UNK]": 0, "HUB": 1, "hi": 2},
                "unk_token": "[UNK]",
            },
            "pre_tokenizer": {"type": "Whitespace"},
        });
        for (name, contents) in [
            ("tokenizer.json", words.to_string()),
            ("tokenizer_config.json", "{}".to_owned()),
            (
                "chat_template.jinja",
                "HUB {{ messages[0]['content'] }}".to_owned(),
            ),
        ] {
            std::fs::write(snapshot.join(name), contents).expect("writes");
        }
        // SAFETY: nextest gives every test its own process, and no thread that
        // reads the environment has started yet.
        unsafe { std::env::set_var("HF_HUB_CACHE", hub.path()) };
        let dir = tempfile::tempdir().expect("a temp dir");
        let section = json!({
            "family": null,
            "flavor": null,
            "chat_templates": {"default": {"$file": TEMPLATE}},
        });
        write(
            dir.path(),
            &section,
            &[(TEMPLATE, "ARTIFACT {{ messages[0]['content'] }}")],
        );

        let (family, prompt) = rendered(&named(dir.path()), "nobody/base");
        assert_eq!(family, "universal");
        assert_eq!(prompt, "HUB hi");
    }

    /// The roles beyond the standard set follow the family the artifact names,
    /// whatever the model is called; with none, the model's name picks them.
    #[test]
    fn extra_roles_follow_the_artifacts_family() {
        let dir = tempfile::tempdir().expect("a temp dir");
        let minimax = json!({
            "family": "minimax-m3",
            "flavor": "m3",
            "chat_templates": {"default": {"$file": TEMPLATE}},
        });
        write(dir.path(), &minimax, &[(TEMPLATE, "ARTIFACT")]);
        assert_eq!(named(dir.path()).extra_roles(), Some(&["root"][..]));
        write(dir.path(), &llama3(), &[(TEMPLATE, "ARTIFACT")]);
        assert_eq!(named(dir.path()).extra_roles(), Some(&[][..]));
        write(dir.path(), &json!({"family": null, "flavor": null}), &[]);
        assert_eq!(named(dir.path()).extra_roles(), None);
    }

    /// An edited template, a family or flavor nothing builds, a missing default
    /// template, one the family cannot patch, and a checkpoint file that cannot be
    /// resolved are refused; no section names none.
    #[test]
    fn a_tokenizer_the_export_did_not_write_is_refused() {
        let refused = |section: &Value| {
            let dir = tempfile::tempdir().expect("a temp dir");
            write(dir.path(), section, &[]);
            tokenizer(dir.path()).expect_err("refused")
        };

        let dir = tempfile::tempdir().expect("a temp dir");
        write(dir.path(), &llama3(), &[(TEMPLATE, "ARTIFACT")]);
        std::fs::write(dir.path().join(TEMPLATE), "EDITED").expect("edits the template");
        assert_eq!(
            tokenizer(dir.path()).expect_err("an edited template"),
            format!("{TEMPLATE} does not match its recorded sha256; re-export the artifact")
        );

        let unknown = json!({"family": "gemma9", "chat_templates": {}});
        assert!(refused(&unknown).starts_with("unknown tokenizer family \"gemma9\""));
        let flavor = json!({"family": "gemma4", "flavor": "lite", "chat_templates": {}});
        assert!(refused(&flavor).contains("has no flavor"));
        let untemplated = json!({"family": "gemma4", "flavor": "thinking", "chat_templates": {}});
        assert!(refused(&untemplated).ends_with("the artifact has no default one"));

        let unpatchable = json!({
            "family": "glm5",
            "flavor": "glm-5.3",
            "chat_templates": {"default": {"$file": TEMPLATE}},
        });
        let dir = tempfile::tempdir().expect("a temp dir");
        write(dir.path(), &unpatchable, &[(TEMPLATE, "ARTIFACT")]);
        let error = tokenizer(dir.path()).expect_err("GLM's patch cannot apply");
        assert!(error.contains("no tool-result block"), "{error}");

        let dir = tempfile::tempdir().expect("a temp dir");
        let unresolved = json!({
            "family": "universal",
            "files": {"tokenizer.json": checkpoint(dir.path(), "tokenizer.json")},
        });
        write(dir.path(), &unresolved, &[("checkpoint/config.json", "{}")]);
        let error = tokenizer(dir.path()).expect_err("the checkpoint lacks the file");
        assert!(error.ends_with("has no tokenizer.json"), "{error}");
        let outside = json!({
            "family": "universal",
            "files": {"tokenizer.json": checkpoint(dir.path(), "../tokenizer.json")},
        });
        write(dir.path(), &outside, &[]);
        let error = tokenizer(dir.path()).expect_err("a path outside the checkpoint");
        assert!(
            error.contains("is not a path inside a checkpoint"),
            "{error}"
        );

        let dir = tempfile::tempdir().expect("a temp dir");
        std::fs::write(dir.path().join("artifact.json"), "{}").expect("writes");
        std::fs::write(dir.path().join(LICENSE_FILE), "MAX License").expect("writes");
        let listed = json!({
            "artifact_version": ARTIFACT_VERSION,
            "files": {
                "artifact.json": format!("{:x}", Sha256::digest(b"{}")),
                LICENSE_FILE: format!("{:x}", Sha256::digest(b"MAX License")),
            },
        });
        std::fs::write(dir.path().join("metadata.json"), listed.to_string()).expect("writes");
        assert_eq!(tokenizer(dir.path()), Ok(None));
    }
}
