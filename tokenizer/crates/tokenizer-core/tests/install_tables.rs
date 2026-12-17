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
//! Installing tables from a file into a family's set-once registry.
//!
//! Every test uses families no other test here touches: the registry is
//! process-wide and set once. The tables come from the directory
//! `FAST_TOKENIZER_TABLES_DIR` names.

use std::path::PathBuf;

use tokenizer_core::{
    Artifact, FamilySpec,
    families::{
        Lazy, deepseek_r1::DEEPSEEK_R1, deepseek_v3::DEEPSEEK_V3, deepseek_v4::DEEPSEEK_V4,
        deepseek_v41::DEEPSEEK_V41, gemma4::GEMMA4, glm5::GLM5, kimi_k2::KIMI_K2, llama3::LLAMA3,
        mimo_v2::MIMO_V2, qwen35::QWEN35,
    },
    tables::TablesError,
};

fn tables_file(name: &str, spec: &FamilySpec) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("install_tables-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("can create a temp dir");
    let path = dir.join(format!("{name}.blob"));
    let vendored = spec
        .tables_dir_file()
        .expect("FAST_TOKENIZER_TABLES_DIR names the compiled tables");
    std::fs::copy(&vendored, &path).expect("can copy the tables");
    path
}

/// Whether this process still maps `path`, where `/proc` says; `None` off
/// Linux.
fn is_mapped(path: &std::path::Path) -> Option<bool> {
    let maps = std::fs::read_to_string("/proc/self/maps").ok()?;
    let path = path.to_str().expect("a UTF-8 temp path");
    Some(maps.lines().any(|line| line.ends_with(path)))
}

#[test]
fn installed_tables_serve_the_family() {
    let path = tables_file("r1", &DEEPSEEK_R1);
    DEEPSEEK_R1
        .install_file(&path, false)
        .expect("its own tables install");

    let served = DEEPSEEK_R1.blob().descriptor().map(|d| d.vocab_digest);
    let embedded = DEEPSEEK_V3.blob().descriptor().map(|d| d.vocab_digest);
    assert_eq!(served.ok(), embedded.ok());
    let section = |spec: &'static FamilySpec| {
        spec.blob()
            .bytes_of(bpe::blob::Section::TokenBytes)
            .expect("token bytes")
            .as_ptr()
    };
    assert!(!std::ptr::eq(section(&DEEPSEEK_R1), section(&DEEPSEEK_V3)));

    let text = "Tokenizers split text, 東京 included, into 1234 ids.";
    assert_eq!(
        DEEPSEEK_R1.load().encode(text, None),
        DEEPSEEK_V3.load().encode(text, None)
    );
}

#[test]
fn installing_the_same_tables_twice_is_accepted() {
    let first = tables_file("mimo-a", &MIMO_V2);
    let second = tables_file("mimo-b", &MIMO_V2);
    MIMO_V2
        .install_file(&first, false)
        .expect("the first install");
    MIMO_V2
        .install_file(&second, false)
        .expect("a second install of equal tables");
    if let (Some(kept), Some(repeat)) = (is_mapped(&first), is_mapped(&second)) {
        assert!(kept, "the installed tables stay mapped");
        assert!(!repeat, "a repeat install unmaps its file");
    }
}

#[test]
fn installing_other_tables_after_an_install_is_refused() {
    DEEPSEEK_V41
        .install_file(&tables_file("v41", &DEEPSEEK_V41), false)
        .expect("its own tables install");
    let refused = tables_file("v4-into-v41", &DEEPSEEK_V4);
    let err = DEEPSEEK_V41
        .install_file(&refused, false)
        .expect_err("another flavor's tables differ");
    assert!(
        matches!(err, TablesError::Conflict { .. } | TablesError::Spec(_)),
        "{err}"
    );
    assert_ne!(
        is_mapped(&refused),
        Some(true),
        "a refused install unmaps its file"
    );
}

#[test]
fn installing_after_a_load_must_match_the_loaded_tables() {
    let _ = KIMI_K2.load();
    KIMI_K2
        .install_file(&tables_file("kimi", &KIMI_K2), false)
        .expect("equal tables install over the loaded ones");

    let _ = GLM5.load();
    let err = GLM5
        .install_file(&tables_file("mimo-into-glm", &MIMO_V2), false)
        .expect_err("different tables cannot replace loaded ones");
    assert!(
        matches!(err, TablesError::Conflict { .. } | TablesError::Spec(_)),
        "{err}"
    );
}

#[test]
fn tables_for_another_engine_are_refused() {
    let err = QWEN35
        .install_file(&tables_file("gemma-into-qwen", &GEMMA4), false)
        .expect_err("gemma's tables run on another piece path");
    assert!(matches!(err, TablesError::Spec(_)), "{err}");
}

#[test]
fn a_family_without_tables_says_so() {
    let unnamed: &'static FamilySpec = Box::leak(Box::new(FamilySpec {
        name: LLAMA3.name,
        matches: &[],
        artifact: Artifact {
            name: "no-such-tables",
            recipe: LLAMA3.artifact.recipe,
        },
        normalizer: LLAMA3.normalizer,
        segmenter: LLAMA3.segmenter,
        engine: LLAMA3.engine,
        decoder: LLAMA3.decoder,
        specials: LLAMA3.specials,
        preserved: LLAMA3.preserved,
        templates: &[],
        reasoning: LLAMA3.reasoning,
        publishes_vocabulary: false,
        extra_roles: &[],
        prompt_bos: None,
        chat: None,
        lazy: Lazy::new(),
    }));
    assert!(!unnamed.has_tables());
    assert!(matches!(unnamed.tables(), Ok(None)));
    let panic = std::panic::catch_unwind(|| unnamed.blob()).expect_err("no tables to parse");
    let message = panic.downcast_ref::<String>().expect("a formatted message");
    assert!(
        message.contains("llama3 has no tokenizer tables"),
        "{message}"
    );
}

#[test]
fn a_missing_file_is_an_io_error() {
    let err = GEMMA4
        .install_file(std::path::Path::new("/nonexistent/tables.blob"), false)
        .expect_err("no such file");
    assert!(matches!(err, TablesError::Io { .. }), "{err}");
}
