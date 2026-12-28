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
//! The `block_diffusion` section: the canvas geometry and denoise schedule
//! a `block_diffusion` graph was exported under, recorded beside it because
//! the engine cannot recover them from the MEF.

use std::path::Path;

use serde::Deserialize;

use super::{METADATA_FILE, metadata::ArtifactMetadata, model::FileRef};
use crate::block_diffusion::BlockDiffusionParams;

/// The section as `artifact.json` records it: one file reference.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct BlockDiffusionSection {
    config: FileRef,
}

/// Reads the `block_diffusion` section, hash-bound like every other
/// artifact file.
///
/// # Errors
/// A section whose file is not listed in `metadata.json`, cannot be read,
/// or holds a degenerate contract.
pub(super) fn read_block_diffusion(
    dir: &Path,
    metadata: &ArtifactMetadata,
    section: serde_json::Value,
) -> Result<BlockDiffusionParams, String> {
    let section: BlockDiffusionSection =
        serde_json::from_value(section).map_err(|e| e.to_string())?;
    let name = section.config.file;
    let sha256 = metadata.files.get(&name).cloned().ok_or_else(|| {
        format!("{name} is not listed in {METADATA_FILE}, so its hash is not bound")
    })?;
    let path = dir.join(&name);
    let path_str = path
        .to_str()
        .ok_or_else(|| format!("{}: non-UTF-8 artifact path", dir.display()))?;
    if crate::mef_hash::mef_sha256(path_str)? != sha256 {
        return Err(format!(
            "{name} does not match its recorded sha256; it was modified after export"
        ));
    }
    let bytes = std::fs::read(&path).map_err(|e| format!("cannot read {name}: {e}"))?;
    let json: serde_json::Value =
        serde_json::from_slice(&bytes).map_err(|e| format!("{name} is not JSON: {e}"))?;
    BlockDiffusionParams::parse(json).map_err(|e| format!("{name}: {e}"))
}
