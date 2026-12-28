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

//! Content hashing of compiled model artifacts, for the sidecar checks that bind
//! a MEF to the manifest that describes it.

use std::{
    collections::HashMap,
    path::Path,
    sync::{Mutex, OnceLock},
    time::{Duration, SystemTime},
};

use sha2::{Digest, Sha256};

/// Hashes a MEF's contents, once per artifact per process.
///
/// One boot asks for the same artifact's digest from every manifest reader —
/// the runtime shapes, the weight contract, the drafter record — and hashing
/// a spec MEF streams tens to hundreds of gigabytes. The digest is cached
/// against [`ArtifactKey`], so the readers share one pass.
///
/// # Errors
/// Returns an explanation when the artifact cannot be read.
pub fn mef_sha256(mef_path: &str) -> Result<String, String> {
    let key = ArtifactKey::of(Path::new(mef_path));
    if let Some(digest) = cached_digest(&key) {
        tracing::debug!(mef_path, "hashed MEF artifact (cached)");
        return Ok(digest);
    }
    let digest = hash_file(mef_path)?;
    cache_digest(key, digest.clone());
    Ok(digest)
}

fn hash_file(mef_path: &str) -> Result<String, String> {
    let mut file =
        std::fs::File::open(mef_path).map_err(|e| format!("cannot read {mef_path}: {e}"))?;
    let mut hasher = Sha256::new();
    std::io::copy(&mut file, &mut hasher).map_err(|e| format!("cannot hash {mef_path}: {e}"))?;
    #[cfg(test)]
    HASH_PASSES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    Ok(format!("{:x}", hasher.finalize()))
}

/// How many artifacts this process has streamed, so a test can prove a reader
/// was answered from the cache. Test builds only.
#[cfg(test)]
static HASH_PASSES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// [`HASH_PASSES`], for tests that assert a read did not reach the bytes.
#[cfg(test)]
pub(crate) fn hash_passes() -> u64 {
    HASH_PASSES.load(std::sync::atomic::Ordering::Relaxed)
}

/// The margin a cached digest needs between now and the newest stamp it was
/// keyed on.
///
/// Filesystem timestamps tick coarser than a process does, so a file can be
/// written, hashed and rewritten inside one tick without any stamp moving —
/// git calls such an entry racy-clean. A hit is therefore trusted only once
/// every stamp in the key is comfortably older than now; until then the artifact
/// is re-hashed, and a key still that fresh when its hash returns is not cached
/// at all. That costs one extra pass on a file exported seconds before its
/// first reader, and it closes the window in which a same-tick rewrite could be
/// served a stale digest.
pub(crate) const RACY_MARGIN: Duration = Duration::from_secs(1);

/// The identity of one hashed artifact, so a hit is a file that has not been
/// touched since it was hashed.
///
/// Length and modification time are what a re-export at the same path moves.
/// They are not enough on their own: a rewritten file of the same length within
/// the filesystem's timestamp granularity, or one whose mtime was restored,
/// would be served the old digest. So the key also carries the inode and the
/// change time, which no in-place rewrite preserves — `cp` followed by `mv`
/// replaces the inode, and every write to the file moves its ctime, which cannot
/// be set from userspace. [`RACY_MARGIN`] covers what is left: two writes inside
/// one timestamp tick. A host without those fields falls back to length and
/// mtime alone, with the same margin.
#[derive(Clone, PartialEq, Eq, Hash)]
struct ArtifactKey {
    path: String,
    len: u64,
    modified: Option<SystemTime>,
    inode: u64,
    /// The file's change time, `None` where the platform does not expose one.
    changed: Option<SystemTime>,
}

impl ArtifactKey {
    fn of(path: &Path) -> Self {
        let metadata = std::fs::metadata(path).ok();
        let len = metadata.as_ref().map_or(0, std::fs::Metadata::len);
        let modified = metadata.as_ref().and_then(|m| m.modified().ok());
        #[cfg(unix)]
        let (inode, changed) = {
            use std::os::unix::fs::MetadataExt as _;
            metadata.as_ref().map_or((0, None), |m| {
                let seconds = u64::try_from(m.ctime()).unwrap_or(0);
                let nanos = u32::try_from(m.ctime_nsec()).unwrap_or(0);
                (
                    m.ino(),
                    Some(SystemTime::UNIX_EPOCH + Duration::new(seconds, nanos)),
                )
            })
        };
        #[cfg(not(unix))]
        let (inode, changed) = (0, None);
        Self {
            path: path.to_string_lossy().into_owned(),
            len,
            modified,
            inode,
            changed,
        }
    }

    /// Whether a digest keyed on this artifact is too fresh to trust: a stamp
    /// within [`RACY_MARGIN`] of now could still move inside its own tick
    /// without the key noticing, so the artifact has to be re-hashed.
    fn is_racy(&self) -> bool {
        let racy = |stamp: Option<SystemTime>| {
            stamp.is_some_and(|stamp| {
                SystemTime::now()
                    .duration_since(stamp)
                    .map_or(true, |age| age < RACY_MARGIN)
            })
        };
        racy(self.modified) || racy(self.changed)
    }
}

fn digest_cache() -> &'static Mutex<HashMap<ArtifactKey, String>> {
    static CACHE: OnceLock<Mutex<HashMap<ArtifactKey, String>>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(HashMap::new()))
}

/// The digest already computed for `key`, if this process has hashed that
/// artifact and the entry is old enough to trust. A lost race or a poisoned lock
/// only costs the caller a re-hash.
fn cached_digest(key: &ArtifactKey) -> Option<String> {
    if key.is_racy() {
        return None;
    }
    digest_cache()
        .lock()
        .ok()
        .and_then(|cache| cache.get(key).cloned())
}

fn cache_digest(key: ArtifactKey, digest: String) {
    // A key built before the hash is only safe to publish if it has settled:
    // while it is racy, a same-tick rewrite leaves every stamp where it was, so
    // a later lookup would build this same key, find it old enough to trust, and
    // be served a digest of bytes that are gone. Skipping the insert costs a
    // re-hash of an artifact written moments ago, and nothing for the large
    // artifacts the cache exists for: their hash outlasts the margin, so their
    // key is settled by the time the digest is ready.
    if key.is_racy() {
        return;
    }
    if let Ok(mut cache) = digest_cache().lock() {
        cache.insert(key, digest);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn artifact(tag: &str, bytes: &[u8]) -> String {
        let dir = std::env::temp_dir().join(format!("mach-mef-{tag}"));
        std::fs::create_dir_all(&dir).expect("temp dir");
        let mef = dir.join("model.mef");
        std::fs::write(&mef, bytes).expect("write mef");
        mef.to_str().expect("utf8 temp path").to_owned()
    }

    fn digest_of(bytes: &[u8]) -> String {
        format!("{:x}", Sha256::digest(bytes))
    }

    #[test]
    fn a_hashed_artifact_is_cached_until_it_moves() {
        let bytes = b"MEF-CACHED";
        let mef = artifact("digest-cache", bytes);
        let path = Path::new(&mef);
        assert_eq!(mef_sha256(&mef), Ok(digest_of(bytes)));

        // A digest whose key is younger than the racy margin is neither trusted
        // on a hit nor cached on the way out, so the first read leaves the cache
        // empty. Wait past the margin: the next read hashes once, caches the now
        // settled key, and the read after it is answered from the cache instead
        // of streaming the artifact again.
        std::thread::sleep(RACY_MARGIN + Duration::from_millis(200));
        let passes = hash_passes();
        assert_eq!(mef_sha256(&mef), Ok(digest_of(bytes)));
        assert_eq!(
            hash_passes(),
            passes + 1,
            "a fresh artifact's digest was not cached, so this read hashes it"
        );
        assert_eq!(mef_sha256(&mef), Ok(digest_of(bytes)));
        assert_eq!(
            hash_passes(),
            passes + 1,
            "a settled artifact is not hashed twice"
        );

        // Rewriting the artifact in place keeps its length, and the mtime can
        // be put back, but the write moves the change time — which userspace
        // cannot set — so the next reader re-hashes the new bytes.
        let stamp = std::fs::metadata(path).expect("metadata").modified();
        std::fs::write(path, b"MEF-OTHER!").expect("same-length bytes");
        let file = std::fs::OpenOptions::new()
            .write(true)
            .open(path)
            .expect("open");
        file.set_modified(stamp.expect("mtime"))
            .expect("restore mtime");
        assert_eq!(mef_sha256(&mef), Ok(digest_of(b"MEF-OTHER!")));
    }
}
