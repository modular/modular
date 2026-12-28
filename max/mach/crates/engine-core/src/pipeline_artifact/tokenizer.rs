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
//! The `tokenizer` section: references to the checkpoint's tokenizer files,
//! its chat templates, and the token ids the engine bounds sampling and stops
//! by, and the fast-tokenizer tables export compiled from the checkpoint.

use std::collections::BTreeMap;

use serde::Deserialize;

use super::{ArtifactMetadata, METADATA_FILE, model::FileRef};

/// The token ids of the `tokenizer` section.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TokenizerIds {
    /// The logit width.
    pub vocab_size: usize,
    /// How many leading logit entries are real token ids.
    pub sampleable_vocab_size: usize,
    pub eos_token_ids: Vec<i64>,
    /// The fast-tokenizer family export named, absent when it detects none.
    pub family: Option<String>,
    pub flavor: Option<String>,
    /// The tables file, relative to the artifact directory, absent when
    /// export had no fast tokenizer to compile them with.
    pub tables: Option<String>,
    /// The family descriptor file, relative to the artifact directory, for a
    /// family registered at run time rather than built into the tokenizer.
    pub descriptor: Option<String>,
    /// The tokens that open and close a reasoning span, on a reasoning model.
    pub reasoning_token_ids: Option<[i64; 2]>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct TokenizerSection {
    family: Option<String>,
    flavor: Option<String>,
    #[serde(default)]
    tables: Option<FileRef>,
    /// The descriptor of a tokenizer family registered at run time.
    #[serde(default)]
    descriptor: Option<FileRef>,
    /// Hugging Face references the orchestrator resolves; the engine reads none.
    #[serde(rename = "files")]
    _files: BTreeMap<String, serde_json::Value>,
    chat_templates: BTreeMap<String, FileRef>,
    vocab_size: usize,
    sampleable_vocab_size: usize,
    eos_token_ids: Vec<i64>,
    /// Absent when the model names no reasoning tokens.
    #[serde(default)]
    reasoning_token_ids: Option<[i64; 2]>,
}

/// Reads the `tokenizer` section, whose files `load` already hashed.
pub(super) fn read_tokenizer(
    metadata: &ArtifactMetadata,
    section: serde_json::Value,
) -> Result<TokenizerIds, String> {
    let section: TokenizerSection = serde_json::from_value(section).map_err(|e| e.to_string())?;
    if let Some(name) = (section.chat_templates.values())
        .chain(&section.tables)
        .chain(&section.descriptor)
        .map(|file| &file.file)
        .find(|name| !metadata.files.contains_key(*name))
    {
        return Err(format!(
            "{name} is not listed in {METADATA_FILE}, so its hash is not bound"
        ));
    }
    let sampleable = section.sampleable_vocab_size;
    if sampleable == 0 || sampleable > section.vocab_size {
        return Err(format!(
            "sampleable_vocab_size {sampleable} is outside 1..={}",
            section.vocab_size
        ));
    }
    if let Some(eos) =
        (section.eos_token_ids.iter()).find(|&&id| !crate::token::in_vocab(id, sampleable))
    {
        return Err(format!(
            "EOS token {eos} is outside the sampleable range 0..{sampleable}, so no sampler \
             could ever emit it"
        ));
    }
    if let Some(id) = (section.reasoning_token_ids.iter().flatten())
        .find(|&&id| !crate::token::in_vocab(id, sampleable))
    {
        return Err(format!(
            "reasoning token {id} is outside the sampleable range 0..{sampleable}"
        ));
    }
    Ok(TokenizerIds {
        vocab_size: section.vocab_size,
        sampleable_vocab_size: sampleable,
        eos_token_ids: section.eos_token_ids,
        family: section.family,
        flavor: section.flavor,
        tables: section.tables.map(|file| file.file),
        descriptor: section.descriptor.map(|file| file.file),
        reasoning_token_ids: section.reasoning_token_ids,
    })
}

#[cfg(test)]
mod tests {
    use super::super::{
        ARTIFACT_FILE, PipelineArtifact,
        test_support::{graphs, temp_artifact, write_artifact, write_metadata},
    };

    fn section() -> serde_json::Value {
        serde_json::json!({"tokenizer": {
            "family": "gemma4",
            "flavor": "thinking",
            "files": {"tokenizer.json": {"$hf": {
                "repo_id": "google/gemma-4-31B-it",
                "revision": "842da3794eaa0b77d5f08bae87a17459d91ff475",
                "path": "tokenizer.json",
            }}},
            "chat_templates": {"default": {"$file": "tokenizer/chat_template.jinja"}},
            "vocab_size": 262_144,
            "sampleable_vocab_size": 262_144,
            "eos_token_ids": [1, 106],
            "reasoning_token_ids": [100, 101],
        }})
    }

    #[test]
    fn loads_the_tokenizer_ids() {
        let dir = write_artifact(&temp_artifact("tokenizer"), &graphs(), &section());
        std::fs::create_dir_all(dir.join("tokenizer")).expect("create tokenizer dir");
        let mut names = vec![
            "decoder/model.mef".to_string(),
            "sampler/model.mef".to_string(),
            ARTIFACT_FILE.to_string(),
        ];
        std::fs::write(dir.join("tokenizer/chat_template.jinja"), "{}").expect("write template");
        names.push("tokenizer/chat_template.jinja".to_string());
        write_metadata(&dir, &names[..3]);
        let err = PipelineArtifact::load(&dir).expect_err("an unbound chat template must refuse");
        assert!(
            err.contains("tokenizer/chat_template.jinja is not listed"),
            "{err}"
        );

        write_metadata(&dir, &names);
        let tokenizer = PipelineArtifact::load(&dir)
            .expect("load artifact")
            .tokenizer
            .expect("a tokenizer section");
        assert_eq!(tokenizer.vocab_size, 262_144);
        assert_eq!(tokenizer.sampleable_vocab_size, 262_144);
        assert_eq!(tokenizer.eos_token_ids, [1, 106]);
        assert_eq!(tokenizer.family.as_deref(), Some("gemma4"));
        assert_eq!(tokenizer.flavor.as_deref(), Some("thinking"));
        assert_eq!(tokenizer.tables, None);
        assert_eq!(tokenizer.reasoning_token_ids, Some([100, 101]));
        std::fs::remove_dir_all(&dir).expect("remove artifact");

        let mut unnamed = section();
        unnamed["tokenizer"]["family"] = serde_json::Value::Null;
        unnamed["tokenizer"]["flavor"] = serde_json::Value::Null;
        unnamed["tokenizer"]["files"] = serde_json::json!({});
        unnamed["tokenizer"]["chat_templates"] = serde_json::json!({});
        unnamed["tokenizer"]
            .as_object_mut()
            .expect("an object")
            .remove("reasoning_token_ids");
        let dir = write_artifact(&temp_artifact("tokenizer-unnamed"), &graphs(), &unnamed);
        let loaded = PipelineArtifact::load(&dir).expect("a null family loads");
        let tokenizer = loaded.tokenizer.expect("a tokenizer section");
        assert_eq!(tokenizer.vocab_size, 262_144);
        assert_eq!(tokenizer.reasoning_token_ids, None);
        std::fs::remove_dir_all(&dir).expect("remove artifact");

        let dir = write_artifact(
            &temp_artifact("no-tokenizer"),
            &graphs(),
            &serde_json::json!({}),
        );
        assert_eq!(PipelineArtifact::load(&dir).expect("load").tokenizer, None);
        std::fs::remove_dir_all(&dir).expect("remove artifact");
    }

    #[test]
    fn reads_the_tables_only_when_bound() {
        let mut tables = section();
        tables["tokenizer"]["tables"] = serde_json::json!({"$file": "tokenizer/tables.blob"});
        let dir = write_artifact(&temp_artifact("tokenizer-tables"), &graphs(), &tables);
        std::fs::create_dir_all(dir.join("tokenizer")).expect("create tokenizer dir");
        std::fs::write(dir.join("tokenizer/chat_template.jinja"), "{}").expect("write template");
        std::fs::write(dir.join("tokenizer/tables.blob"), b"tables").expect("write tables");
        let mut names = vec![
            "decoder/model.mef".to_string(),
            "sampler/model.mef".to_string(),
            ARTIFACT_FILE.to_string(),
            "tokenizer/chat_template.jinja".to_string(),
        ];
        write_metadata(&dir, &names);
        let err = PipelineArtifact::load(&dir).expect_err("unbound tables must refuse");
        assert!(err.contains("tokenizer/tables.blob is not listed"), "{err}");

        names.push("tokenizer/tables.blob".to_string());
        write_metadata(&dir, &names);
        let tokenizer = PipelineArtifact::load(&dir)
            .expect("load artifact")
            .tokenizer
            .expect("a tokenizer section");
        assert_eq!(tokenizer.tables.as_deref(), Some("tokenizer/tables.blob"));
        std::fs::remove_dir_all(&dir).expect("remove artifact");
    }

    #[test]
    fn a_family_descriptor_loads_only_when_bound() {
        let mut described = section();
        described["tokenizer"]["descriptor"] =
            serde_json::json!({"$file": "tokenizer/family.json"});
        let dir = write_artifact(
            &temp_artifact("tokenizer-descriptor"),
            &graphs(),
            &described,
        );
        std::fs::create_dir_all(dir.join("tokenizer")).expect("create tokenizer dir");
        std::fs::write(dir.join("tokenizer/chat_template.jinja"), "{}").expect("write template");
        std::fs::write(dir.join("tokenizer/family.json"), "{}").expect("write descriptor");
        let mut names = vec![
            "decoder/model.mef".to_string(),
            "sampler/model.mef".to_string(),
            ARTIFACT_FILE.to_string(),
            "tokenizer/chat_template.jinja".to_string(),
        ];
        write_metadata(&dir, &names);
        let err = PipelineArtifact::load(&dir).expect_err("an unbound descriptor must refuse");
        assert!(err.contains("tokenizer/family.json is not listed"), "{err}");

        names.push("tokenizer/family.json".to_string());
        write_metadata(&dir, &names);
        let tokenizer = (PipelineArtifact::load(&dir)
            .expect("load artifact")
            .tokenizer)
            .expect("a tokenizer section");
        assert_eq!(
            tokenizer.descriptor.as_deref(),
            Some("tokenizer/family.json")
        );
        std::fs::remove_dir_all(&dir).expect("remove artifact");
    }

    #[test]
    fn a_malformed_tokenizer_section_is_refused() {
        for (name, key, value) in [
            (
                "tokenizer-extra",
                "chat_template_override",
                serde_json::json!(null),
            ),
            ("tokenizer-eos", "eos_token_ids", serde_json::json!("1")),
            (
                "tokenizer-unsampleable-eos",
                "eos_token_ids",
                serde_json::json!([262_144]),
            ),
            (
                "tokenizer-unsampleable-reasoning",
                "reasoning_token_ids",
                serde_json::json!([100, 262_144]),
            ),
            (
                "tokenizer-zero",
                "sampleable_vocab_size",
                serde_json::json!(0),
            ),
            (
                "tokenizer-wide",
                "sampleable_vocab_size",
                serde_json::json!(262_145),
            ),
        ] {
            let mut section = section();
            section["tokenizer"]["files"] = serde_json::json!({});
            section["tokenizer"]["chat_templates"] = serde_json::json!({});
            section["tokenizer"][key] = value;
            let dir = write_artifact(&temp_artifact(name), &graphs(), &section);
            let err = PipelineArtifact::load(&dir).expect_err("a malformed section must refuse");
            assert!(err.contains("tokenizer section"), "{err}");
            std::fs::remove_dir_all(&dir).expect("remove artifact");
        }
    }
}
