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
// Reads a checkpoint into the page cache ahead of the copy pass that faults
// it in. Private to the SafeTensor reader.
//
//===----------------------------------------------------------------------===//
#ifndef RUNTIME_PAGE_CACHE_PREFETCHER_H
#define RUNTIME_PAGE_CACHE_PREFETCHER_H
#include "Support/LLVMForwardDecls.h"
#include <cstddef>
#include <filesystem>
#include <memory>

namespace M::AsyncRT {
class CPUDevice;
} // namespace M::AsyncRT
#include "AsyncRT/Runtime/CPUDevice.h"

namespace M {

/// Reads checkpoint files into the page cache on AsyncRT's work queue while
/// the caller copies the tensors it has already been handed.
///
/// A read is issued only while it fits the window the caller has not yet
/// released, so a checkpoint larger than memory is read at the pace it is
/// consumed, and no work item ever waits: the next chunk is issued by the
/// caller's own release.
class PageCachePrefetcher {
public:
  /// One request per chunk. 64 MiB keeps the device queue deep without
  /// pinning a large working set.
  static constexpr size_t kChunkBytes = 64ULL << 20;

  /// Returns a running prefetcher, or nullptr when prefetching is disabled.
  ///
  /// Reads are issued on `cpuDevice`'s work queue. The prefetcher does not
  /// create the process's CPU device: a caller without one gets a prefetcher
  /// that reads nothing, because a load that runs before the engine's context
  /// reads synchronously through its mapping.
  static std::shared_ptr<PageCachePrefetcher>
  create(ArrayRef<std::filesystem::path> paths,
         AsyncRT::CPUDeviceRef cpuDevice);
  ~PageCachePrefetcher();

  /// Stops issuing reads. Queued reads stop before they touch the file.
  void stop();

  /// Lets the reads proceed past the bytes the caller has consumed.
  void release(size_t byteSize);

  size_t bytesRead() const;
  size_t bytesReleased() const;

private:
  struct State;

  PageCachePrefetcher(std::shared_ptr<State> state) : state(std::move(state)) {}

  /// Issues the next reads the window admits.
  void issue();

  /// `issue` for a caller that already holds the state's lock.
  void issueLocked();

  static bool enabled();
  static size_t windowBytes();

  std::shared_ptr<State> state;
};
} // namespace M
#endif // RUNTIME_PAGE_CACHE_PREFETCHER_H
