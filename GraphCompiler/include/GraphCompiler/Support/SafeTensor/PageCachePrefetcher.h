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
//
// Page-cache prefetch for a checkpoint a SafeTensor mapping faults in.
//
//===----------------------------------------------------------------------===//

#ifndef GRAPHCOMPILER_SUPPORT_SAFETENSOR_PAGECACHEPREFETCHER_H
#define GRAPHCOMPILER_SUPPORT_SAFETENSOR_PAGECACHEPREFETCHER_H

#include "Support/LLVMForwardDecls.h"

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <filesystem>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

namespace M {

/// Reads a checkpoint into the page cache a bounded distance ahead of a reader
/// that faults the same file in through a mapping.
///
/// The copy pass of a load reads a checkpoint through a `SafeTensor` mapping,
/// which faults one page in at a time; reading ahead from worker threads keeps
/// the device queue deep without changing what the consumer reads. The page
/// cache is the staging buffer, so nothing is pinned, and reads stop
/// `windowBytes` past the bytes the consumer has released.
class PageCachePrefetcher {
public:
  /// Returns a running prefetcher, or nullptr when prefetching is disabled.
  static std::shared_ptr<PageCachePrefetcher>
  create(ArrayRef<std::filesystem::path> paths);

  ~PageCachePrefetcher();

  /// Reports `byteSize` bytes the consumer has taken, which lets the reads
  /// advance past the window.
  void release(size_t byteSize);

  /// Stops reading. A read already in flight finishes first. Idempotent.
  void stop();

  /// Bytes read into the page cache so far.
  size_t bytesRead() const;

  /// Bytes the consumer has released.
  size_t bytesReleased() const;

  /// Whether `MODULAR_SAFETENSOR_PREFETCH`, read once per process, asks for
  /// prefetching. Off when unset.
  static bool enabled();

  /// The read-ahead distance in bytes, from
  /// `MODULAR_SAFETENSOR_PREFETCH_WINDOW_MB` and defaulting to 8 GiB.
  static size_t windowBytes();

  /// Threads and request size used per shard. 64 MiB keeps a device queue deep
  /// without pinning a large working set; 32 readers keep one NVMe device busy.
  static constexpr size_t kChunkBytes = 64ULL << 20;
  static constexpr size_t kWorkers = 32;

private:
  PageCachePrefetcher(ArrayRef<std::filesystem::path> paths);

  PageCachePrefetcher(const PageCachePrefetcher &) = delete;
  PageCachePrefetcher &operator=(const PageCachePrefetcher &) = delete;

  void start();
  void run();
  void readFile(std::filesystem::path &path);
  /// Blocks until `byteSize` more bytes fit inside the window, then admits
  /// them.
  bool waitForWindow(size_t byteSize);

  std::vector<std::filesystem::path> paths;
  size_t window = 0;

  std::mutex mutex;
  std::condition_variable windowChanged;
  std::atomic<size_t> bytesReadSoFar = 0;
  /// Admitted to the window, whether or not its read has completed: a second
  /// reader must not slip past the window while the first read is in flight.
  std::atomic<size_t> bytesAdmittedSoFar = 0;
  std::atomic<size_t> bytesReleasedSoFar = 0;
  std::atomic<bool> stopping = false;

  std::thread worker;
};

} // namespace M

#endif // GRAPHCOMPILER_SUPPORT_SAFETENSOR_PAGECACHEPREFETCHER_H
