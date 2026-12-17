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
//! Reads a checkpoint into the page cache with large parallel reads.
//!
//! From a cold page cache, adaptation and host registration fill the mapping
//! one fault at a time, which read GLM-5.3-Flash's checkpoint at 0.16 GB/s on
//! an MI355X host where 64 MiB reads from 32 threads reach 39-54 GB/s.

use std::{
    fs::File,
    io,
    os::unix::fs::FileExt as _,
    path::Path,
    sync::atomic::{AtomicU64, AtomicUsize, Ordering},
    thread,
};

const CHUNK_BYTES: u64 = 64 << 20;
const THREADS: usize = 32;

/// Reads every byte of `paths` once, leaving them in the page cache. Returns
/// the bytes read.
///
/// # Errors
/// A file that cannot be opened or read.
pub fn prefetch_files<P: AsRef<Path>>(paths: &[P]) -> io::Result<u64> {
    read_in_chunks(paths, CHUNK_BYTES)
}

fn read_in_chunks<P: AsRef<Path>>(paths: &[P], chunk: u64) -> io::Result<u64> {
    let files = paths
        .iter()
        .map(File::open)
        .collect::<io::Result<Vec<_>>>()?;
    let mut jobs: Vec<(&File, u64, u64)> = Vec::new();
    for file in &files {
        let len = file.metadata()?.len();
        let mut offset = 0;
        while offset < len {
            jobs.push((file, offset, chunk.min(len - offset)));
            offset += chunk;
        }
    }
    let buffer_len = usize::try_from(chunk).expect("a chunk fits in memory");
    let next = AtomicUsize::new(0);
    let read = AtomicU64::new(0);
    thread::scope(|scope| {
        let workers: Vec<_> = (0..THREADS.min(jobs.len()))
            .map(|_| {
                scope.spawn(|| -> io::Result<()> {
                    let mut buffer = vec![0u8; buffer_len];
                    while let Some(&(file, offset, len)) =
                        jobs.get(next.fetch_add(1, Ordering::Relaxed))
                    {
                        let len_usize = usize::try_from(len).expect("len <= chunk");
                        file.read_exact_at(&mut buffer[..len_usize], offset)?;
                        read.fetch_add(len, Ordering::Relaxed);
                    }
                    Ok(())
                })
            })
            .collect();
        workers
            .into_iter()
            .try_for_each(|worker| worker.join().expect("prefetch worker panicked"))
    })?;
    Ok(read.into_inner())
}

#[cfg(test)]
mod tests {
    use super::*;

    struct TempDir(std::path::PathBuf);

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn reads_every_byte_of_every_file_through_symlinks() {
        let dir =
            TempDir(std::env::temp_dir().join(format!("prefetch-test-{}", std::process::id())));
        std::fs::create_dir_all(&dir.0).unwrap();
        let sizes = [
            ("a.safetensors", 2500),
            ("blob", 1000),
            ("empty.safetensors", 0),
        ];
        for (name, size) in sizes {
            std::fs::write(dir.0.join(name), vec![7u8; size]).unwrap();
        }
        std::os::unix::fs::symlink(dir.0.join("blob"), dir.0.join("b.safetensors")).unwrap();
        let paths = ["a.safetensors", "b.safetensors", "empty.safetensors"].map(|n| dir.0.join(n));

        assert_eq!(read_in_chunks(&paths, 1000).unwrap(), 3500);
        assert_eq!(prefetch_files(&paths).unwrap(), 3500);
    }
}
