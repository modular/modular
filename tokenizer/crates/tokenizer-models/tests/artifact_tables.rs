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
//! An artifact's tokenizer reading its tables from a file.
//!
//! The tables registry is process-wide and set once, so each test installs
//! into a family no other test here touches.

use std::path::PathBuf;

use tokenizer_core::{
    FamilySpec,
    families::{deepseek_v3::DEEPSEEK_V3, gemma4::GEMMA4, hy4::HY4, mimo_v2::MIMO_V2},
};
use tokenizer_models::{
    cache::Config,
    dispatch::{
        ArtifactTokenizer, BuildMode, compile_tables, for_model, install_tables, resolve_tables,
    },
};

/// A copy of `spec`'s tables from the directory `FAST_TOKENIZER_TABLES_DIR`
/// names, as an artifact would carry them.
fn tables_file(name: &str, spec: &FamilySpec) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("artifact_tables-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("can create a temp dir");
    let path = dir.join(format!("{name}.blob"));
    let vendored = spec
        .tables_dir_file()
        .expect("FAST_TOKENIZER_TABLES_DIR names the compiled tables");
    std::fs::copy(vendored, &path).expect("can copy the tables");
    path
}

#[test]
fn an_artifact_with_tables_encodes_as_the_vendored_ones_do() {
    let text = "Tables, 東京 and 1234: the same ids either way.";
    let expected = for_model(
        "deepseek-ai/DeepSeek-V3",
        Config::default(),
        BuildMode::RequireOptimized,
    )
    .expect("V3 builds")
    .encode_text(text)
    .expect("encodes");

    let tables = tables_file("r1", &DEEPSEEK_V3);
    let r1 = ArtifactTokenizer::new(
        Some("deepseek-v3"),
        Some("deepseek-r1"),
        None,
        None,
        None,
        None,
    )
    .expect("R1 is a flavor")
    .with_tables(Some(tables))
    .build("deepseek-ai/DeepSeek-R1", Config::default())
    .expect("R1 builds from the tables file");
    assert_eq!(r1.encode_text(text).expect("encodes"), expected);
}

#[test]
fn tables_that_do_not_fit_the_family_are_refused() {
    let tables = tables_file("gemma-into-mimo", &GEMMA4);
    let err = ArtifactTokenizer::new(Some("mimo-v2"), None, Some(String::new()), None, None, None)
        .expect("MiMo is a family")
        .with_tables(Some(tables))
        .build("XiaomiMiMo/MiMo-V2.6-Flash-RL", Config::default())
        .err()
        .expect("gemma's tables are not MiMo's");
    assert!(err.contains("mimo"), "{err}");
    assert!(MIMO_V2.blob().descriptor().is_ok());
}

#[test]
fn universal_compiles_no_tables() {
    assert_eq!(
        compile_tables("org/some-base-model", Some("universal"), None, []),
        Ok(None)
    );
}

#[test]
fn compiling_without_the_recipes_files_names_the_missing_one() {
    let err = compile_tables("Qwen/Qwen3.5-9B", None, None, []).expect_err("no files");
    assert!(err.contains("has no tokenizer_config.json"), "{err}");
}

#[test]
fn an_unknown_flavor_compiles_nothing() {
    compile_tables("x", Some("gemma4"), Some("no-such-flavor"), []).expect_err("refused");
    compile_tables("x", None, Some("thinking"), []).expect_err("a flavor needs a family");
}

#[test]
fn install_tables_installs_for_the_named_family() {
    let tables = tables_file("hy4", &HY4);
    assert_eq!(
        install_tables("tencent/Hy4-FP8", Some("hy4"), None, &tables, false),
        Ok(true)
    );
    assert_eq!(
        install_tables("org/base", Some("universal"), None, &tables, false),
        Ok(false)
    );
}

#[test]
fn resolving_tables_needs_the_recipes_files() {
    let empty = std::env::temp_dir().join(format!("artifact_tables-empty-{}", std::process::id()));
    std::fs::create_dir_all(&empty).expect("can create a temp dir");
    let err = resolve_tables("Qwen/Qwen3.5-9B", None, None, &empty).expect_err("no files");
    assert!(err.contains("need tokenizer"), "{err}");
    assert_eq!(
        resolve_tables("org/base", Some("universal"), None, &empty),
        Ok(None)
    );
}
