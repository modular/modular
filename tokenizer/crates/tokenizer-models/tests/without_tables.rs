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
//! A process with no tables: nothing installed, no tables directory, and a
//! model whose tokenizer files are not on disk.
//!
//! Its own binary with one test, because it clears the process environment.

use tokenizer_models::dispatch::{
    BuildMode, Family, install_checkpoint_tables, route, special_token_id, vocabulary_for,
};

#[test]
fn a_family_without_tables_routes_to_universal_until_a_checkpoint_compiles_them() {
    let empty = std::env::temp_dir().join(format!("without-tables-{}", std::process::id()));
    std::fs::create_dir_all(&empty).expect("can create a temp dir");
    // SAFETY: the only test in this binary, run before anything reads the
    // environment on another thread.
    unsafe {
        std::env::remove_var(tokenizer_core::families::TABLES_DIR_ENV);
        std::env::set_var("HF_HUB_CACHE", &empty);
        std::env::set_var("HF_HUB_OFFLINE", "1");
    }
    let model = "meta-llama/Llama-3.1-8B-Instruct";

    let auto = route(model, BuildMode::Auto).expect("auto always routes");
    assert_eq!(auto.family, Family::Universal);
    let why = auto.without_tables.expect("auto says why it is universal");
    assert!(why.contains("llama3 fast path has no tables"), "{why}");
    let err = route(model, BuildMode::RequireOptimized).expect_err("no fast path to require");
    assert!(err.contains("llama3 fast path has no tables"), "{err}");
    assert_eq!(special_token_id(model, "<|eot_id|>"), None);
    assert!(vocabulary_for(model).is_none());

    let err = install_checkpoint_tables(model, &empty).expect_err("no tokenizer files to compile");
    assert!(err.contains("need"), "{err}");
    assert!(!install_checkpoint_tables("some-org/unknown-model", &empty).expect("universal"));
}
