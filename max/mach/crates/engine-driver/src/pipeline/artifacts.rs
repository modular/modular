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
//! Artifact helpers shared by the pipeline stages and supervisor.

use engine_core::{Dtype, config::ModelParams};
use engine_pp::manifest::PipelineManifest;

/// The dense storage dtype every PP stage computes its KV in. A packed NVFP4
/// manifest is not one dtype: use [`apply_manifest_kv_format`].
pub fn manifest_kv_dtype(manifest: &PipelineManifest) -> Result<Dtype, String> {
    Dtype::parse_kv_cache_format(&manifest.kv_dtype)
        .ok_or_else(|| format!("unsupported PP KV dtype {}", manifest.kv_dtype))
}

/// Stores `model`'s KV in the format every PP stage computes in: a dense
/// dtype, or packed NVFP4 with its scales groups.
///
/// # Errors
/// A format the model cannot store.
pub fn apply_manifest_kv_format(
    model: &mut ModelParams,
    manifest: &PipelineManifest,
) -> Result<(), String> {
    model
        .apply_kv_cache_format(&manifest.kv_dtype)
        .map_err(|e| format!("PP KV dtype {}: {e}", manifest.kv_dtype))
}
