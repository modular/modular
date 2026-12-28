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
//! The host tier's disk offload directory: deleted on drop, and, when
//! auto-created, held under an `flock` so a later run can reclaim it if this
//! process is killed. The prefix and lock file name match MAX Serve's, so each
//! reclaims the other's abandoned directories.

use std::{
    fs::{File, OpenOptions, TryLockError},
    path::{Path, PathBuf},
};

use tracing::{debug, info, warn};

/// Prefix for auto-created offload directories.
pub const KV_OFFLOAD_DIR_PREFIX: &str = "max_kv_tiered_";

/// Lock file naming the live owner of an auto-created offload directory.
const OWNER_LOCK_NAME: &str = ".max_kv_owner.lock";

/// The disk offload directory, deleted when dropped.
#[derive(Debug)]
pub struct OffloadDir {
    path: PathBuf,
    /// Held to keep the ownership lock; `None` for a configured directory.
    owner_lock: Option<File>,
}

impl OffloadDir {
    /// The directory the disk level reads and writes.
    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// `configured`, created if missing, or a new directory under the system
    /// temp dir. Reclaims abandoned auto-created siblings either way.
    ///
    /// # Errors
    /// The configured directory cannot be created, or no directory can be
    /// created under the system temp dir.
    pub fn acquire(configured: Option<&Path>) -> Result<Self, String> {
        if let Some(dir) = configured {
            std::fs::create_dir_all(dir)
                .map_err(|e| format!("create the disk offload dir {}: {e}", dir.display()))?;
            reap_abandoned_offload_dirs(dir);
            return Ok(Self {
                path: dir.to_path_buf(),
                owner_lock: None,
            });
        }
        let path = make_temp_dir(&std::env::temp_dir())?;
        info!(dir = %path.display(), "host tier: auto-created disk offload dir");
        let owner_lock = claim(&path);
        reap_abandoned_offload_dirs(&path);
        Ok(Self { path, owner_lock })
    }
}

impl Drop for OffloadDir {
    fn drop(&mut self) {
        match std::fs::remove_dir_all(&self.path) {
            Ok(()) => {}
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => warn!(
                dir = %self.path.display(),
                error = %e,
                "failed to remove the KV cache offload directory"
            ),
        }
        drop(self.owner_lock.take());
    }
}

/// A fresh `{KV_OFFLOAD_DIR_PREFIX}*` directory under `parent`.
fn make_temp_dir(parent: &Path) -> Result<PathBuf, String> {
    let pid = std::process::id();
    for attempt in 0..100_u32 {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.subsec_nanos());
        let path = parent.join(format!(
            "{KV_OFFLOAD_DIR_PREFIX}{pid}_{nanos:08x}_{attempt}"
        ));
        match std::fs::create_dir(&path) {
            Ok(()) => return Ok(path),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {}
            Err(e) => {
                return Err(format!(
                    "create a disk offload dir under {}: {e}",
                    parent.display()
                ));
            }
        }
    }
    Err(format!(
        "could not create a unique disk offload dir under {}",
        parent.display()
    ))
}

/// Takes the ownership lock on `dir`; a failure only warns.
fn claim(dir: &Path) -> Option<File> {
    let lock = OpenOptions::new()
        .create(true)
        .append(true)
        .read(true)
        .open(dir.join(OWNER_LOCK_NAME))
        .and_then(|f| match f.try_lock() {
            Ok(()) => Ok(f),
            Err(TryLockError::WouldBlock) => Err(std::io::Error::new(
                std::io::ErrorKind::WouldBlock,
                "already locked",
            )),
            Err(TryLockError::Error(e)) => Err(e),
        });
    match lock {
        Ok(f) => Some(f),
        Err(e) => {
            warn!(
                dir = %dir.display(),
                error = %e,
                "could not claim the KV cache offload directory; a forceful \
                 shutdown will leave it behind for an operator to delete"
            );
            None
        }
    }
}

/// Deletes auto-created offload directories next to `active` that no live
/// process still owns.
fn reap_abandoned_offload_dirs(active: &Path) {
    let Some(parent) = active.parent() else {
        return;
    };
    let entries = match std::fs::read_dir(parent) {
        Ok(entries) => entries,
        Err(e) => {
            warn!(
                dir = %parent.display(),
                error = %e,
                "could not scan for abandoned KV cache offload directories"
            );
            return;
        }
    };
    let mut candidates: Vec<PathBuf> = entries
        .filter_map(Result::ok)
        .map(|e| e.path())
        .filter(|p| {
            p.is_dir()
                && p != active
                && p.file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.starts_with(KV_OFFLOAD_DIR_PREFIX))
        })
        .collect();
    candidates.sort();

    let mut reaped = Vec::new();
    let mut unclaimed = Vec::new();
    for candidate in candidates {
        if !candidate.join(OWNER_LOCK_NAME).is_file() {
            unclaimed.push(candidate);
        } else if delete_if_unowned(&candidate) {
            reaped.push(candidate);
        }
    }
    if !reaped.is_empty() {
        info!(
            dir = %parent.display(),
            reclaimed = ?reaped,
            "reclaimed abandoned KV cache offload directories"
        );
    }
    if !unclaimed.is_empty() {
        warn!(
            dir = %parent.display(),
            unclaimed = ?unclaimed,
            "found KV cache offload directories with no ownership lock; they \
             predate automatic cleanup or were not made by MAX Serve or Mach. \
             If no process is using them, delete them to reclaim disk space"
        );
    }
}

/// Deletes `dir` unless a live process holds its ownership lock.
fn delete_if_unowned(dir: &Path) -> bool {
    let lock = match OpenOptions::new()
        .read(true)
        .write(true)
        .open(dir.join(OWNER_LOCK_NAME))
    {
        Ok(f) => f,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            // Seen a moment ago, so another reaper got here first.
            debug!(dir = %dir.display(), "already reclaimed by another process");
            return false;
        }
        Err(e) => {
            warn!(
                dir = %dir.display(),
                error = %e,
                "cannot check ownership of a KV cache offload directory"
            );
            return false;
        }
    };
    if lock.try_lock().is_err() {
        return false;
    }
    match std::fs::remove_dir_all(dir) {
        Ok(()) => true,
        Err(e) => {
            warn!(
                dir = %dir.display(),
                error = %e,
                "failed to reclaim an abandoned KV cache offload directory"
            );
            false
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scratch(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "mach-offload-dir-test-{name}-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("scratch dir");
        dir
    }

    /// Both kinds are created and deleted on drop; only the auto one is locked.
    #[test]
    fn an_offload_dir_is_created_claimed_and_deleted() {
        let auto = OffloadDir::acquire(None).expect("auto dir");
        let path = auto.path().to_path_buf();
        assert!(path.is_dir());
        assert!(
            path.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.starts_with(KV_OFFLOAD_DIR_PREFIX))
        );
        assert!(path.join(OWNER_LOCK_NAME).is_file());
        assert!(!delete_if_unowned(&path), "a live owner keeps it");
        drop(auto);
        assert!(!path.exists());

        let root = scratch("configured");
        let configured = root.join("not-yet/disk");
        let dir = OffloadDir::acquire(Some(&configured)).expect("configured dir");
        assert!(configured.is_dir());
        drop(dir);
        assert!(!configured.exists());
        let _ = std::fs::remove_dir_all(root);
    }

    /// A sibling whose owner is gone is reclaimed; one with no lock file is
    /// left for an operator; one still owned is left alone.
    #[test]
    fn abandoned_siblings_are_reclaimed_and_others_left() {
        let root = scratch("reap");
        let abandoned = root.join(format!("{KV_OFFLOAD_DIR_PREFIX}abandoned"));
        std::fs::create_dir(&abandoned).expect("abandoned");
        File::create(abandoned.join(OWNER_LOCK_NAME)).expect("lock file");
        let unclaimed = root.join(format!("{KV_OFFLOAD_DIR_PREFIX}unclaimed"));
        std::fs::create_dir(&unclaimed).expect("unclaimed");
        let owned = root.join(format!("{KV_OFFLOAD_DIR_PREFIX}owned"));
        std::fs::create_dir(&owned).expect("owned");
        let held = claim(&owned).expect("claimed");
        let other = root.join("not-ours");
        std::fs::create_dir(&other).expect("other");

        let active = root.join(format!("{KV_OFFLOAD_DIR_PREFIX}active"));
        std::fs::create_dir(&active).expect("active");
        reap_abandoned_offload_dirs(&active);

        assert!(!abandoned.exists(), "its owner is gone");
        assert!(unclaimed.exists(), "no lock file: an operator's call");
        assert!(owned.exists(), "a live owner keeps it");
        assert!(other.exists(), "not an offload dir");
        assert!(active.exists());
        drop(held);
        let _ = std::fs::remove_dir_all(root);
    }
}
