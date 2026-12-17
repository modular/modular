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
//! The identity a disaggregated vision encoder and the engine must share before
//! the engine uses the encoder's rows: rows of the right shape from another
//! checkpoint, tower or preprocessing are wrong without looking wrong.

use std::{fmt::Write as _, path::Path};

use sha2::{Digest, Sha256};

use crate::mef_hash::mef_sha256;

/// Bumped when the digest's inputs change, so old and new builds disagree
/// loudly instead of matching by accident.
const DIGEST_VERSION: u32 = 2;

/// Checkpoint files whose contents decide what the tower computes and how an
/// image is preprocessed; each one present is folded into the digest.
const CHECKPOINT_FILES: &[&str] = &[
    "config.json",
    "processor_config.json",
    "preprocessor_config.json",
    "model.safetensors.index.json",
];

/// The checkpoint directory a `--weights` path names: the path itself, or the
/// directory of a file inside it.
#[must_use]
pub fn checkpoint_dir(weights_path: &Path) -> &Path {
    if weights_path.is_dir() {
        weights_path
    } else {
        weights_path.parent().unwrap_or_else(|| Path::new("."))
    }
}

/// SHA-256 over the layout (a registry profile's name, or an artifact's
/// `vision_config.json` hash), the hidden size, the vision MEF's bytes,
/// the `vision_preprocess` MEF's bytes when images are preprocessed by one
/// rather than by the Rust preprocessor, and the checkpoint files above. The
/// engine and `mach-encoder` compute it from their own flags; equal digests
/// mean the rows mean the same thing.
///
/// # Errors
/// Returns an explanation when the MEF or a present checkpoint file cannot be
/// read.
pub fn vision_compat_digest(
    profile: &str,
    hidden: usize,
    vision_mef_path: &str,
    preprocess_mef_path: Option<&str>,
    checkpoint: &Path,
) -> Result<[u8; 32], String> {
    let preprocess = match preprocess_mef_path {
        Some(path) => mef_sha256(path)?,
        None => "rust".to_owned(),
    };
    let mut canonical = format!(
        "v={DIGEST_VERSION}\nprofile={profile}\nhidden={hidden}\nmef={}\npreprocess={preprocess}\n",
        mef_sha256(vision_mef_path)?
    );
    for name in CHECKPOINT_FILES {
        let path = checkpoint.join(name);
        if path.is_file() {
            let bytes =
                std::fs::read(&path).map_err(|e| format!("cannot read {}: {e}", path.display()))?;
            let _ = writeln!(canonical, "{name}={:x}", Sha256::digest(&bytes));
        }
    }
    Ok(Sha256::digest(canonical.as_bytes()).into())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scratch(name: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("vision-compat-{}-{name}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn fixture(dir: &Path, config: &str) -> String {
        std::fs::write(dir.join("config.json"), config).unwrap();
        let mef = dir.join("vision.mef");
        std::fs::write(&mef, b"tower").unwrap();
        mef.to_string_lossy().into_owned()
    }

    #[test]
    fn the_digest_changes_with_every_input_and_only_then() {
        let (a, b) = (scratch("a"), scratch("b"));
        let mef_a = fixture(&a, "{\"hidden\":8}");
        let mef_b = fixture(&b, "{\"hidden\":8}");
        let base = vision_compat_digest("gemma4", 8, &mef_a, None, &a).unwrap();
        // Same contents in another directory: same identity.
        assert_eq!(
            vision_compat_digest("gemma4", 8, &mef_b, None, &b).unwrap(),
            base
        );
        assert_ne!(
            vision_compat_digest("qwen3_5", 8, &mef_a, None, &a).unwrap(),
            base
        );
        assert_ne!(
            vision_compat_digest("gemma4", 9, &mef_a, None, &a).unwrap(),
            base
        );
        std::fs::write(b.join("config.json"), "{\"hidden\":9}").unwrap();
        assert_ne!(
            vision_compat_digest("gemma4", 8, &mef_b, None, &b).unwrap(),
            base
        );
        // Preprocessing by a graph, or by another graph, is another identity.
        let preprocess = a.join("vision_preprocess.mef");
        std::fs::write(&preprocess, b"graph").unwrap();
        let preprocess = preprocess.to_string_lossy().into_owned();
        let by_graph = vision_compat_digest("gemma4", 8, &mef_a, Some(&preprocess), &a).unwrap();
        assert_ne!(by_graph, base);
        std::fs::write(&preprocess, b"other graph").unwrap();
        assert_ne!(
            vision_compat_digest("gemma4", 8, &mef_a, Some(&preprocess), &a).unwrap(),
            by_graph
        );
        std::fs::write(a.join("vision.mef"), b"other tower").unwrap();
        assert_ne!(
            vision_compat_digest("gemma4", 8, &mef_a, None, &a).unwrap(),
            base
        );
    }

    #[test]
    fn a_weights_file_names_its_directory() {
        let dir = scratch("file");
        let file = dir.join("model.safetensors");
        std::fs::write(&file, b"").unwrap();
        assert_eq!(checkpoint_dir(&file), dir.as_path());
        assert_eq!(checkpoint_dir(&dir), dir.as_path());
    }
}
