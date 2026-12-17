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
//! The model matrix, from the shared `testdata/models.json`: one loader for every harness
//! that sweeps models, so adding a checkpoint is a data edit that reaches all of them.

use serde::Deserialize;

#[derive(Deserialize)]
pub struct ModelCase {
    /// Drives native dispatch routing, so `Family::detect` sees what production sees.
    pub name: String,
    pub repo: String,
    /// Build modes to exercise: 0 native dispatch, 2 forced Universal fallback.
    pub modes: Vec<i32>,
    /// Declares that this model's native chat framing agrees with its checkpoint's, which is
    /// what makes a generated chat request comparable. Read by whichever sweep can reach the
    /// model: `hf_differential` with a `tokenizer.json`, `kimi_differential` without. Off by
    /// default, because a framing that disagrees with its template is a gap to fix rather
    /// than a reason to weaken a sweep; both sweeps print who is still opted out.
    #[serde(default)]
    pub chat_differential: bool,
    /// Whether the live template oracle is this framing's chat reference.
    /// Python-encoder families use their own committed prompt goldens instead.
    #[serde(default = "enabled")]
    pub live_chat_parity: bool,
}

fn enabled() -> bool {
    true
}

#[derive(Deserialize)]
struct Matrix {
    models: Vec<ModelCase>,
}

pub fn all() -> Vec<ModelCase> {
    let path = crate::models_json_path();
    let bytes = std::fs::read(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    let matrix: Matrix =
        serde_json::from_slice(&bytes).unwrap_or_else(|e| panic!("parse {}: {e}", path.display()));
    matrix.models
}
