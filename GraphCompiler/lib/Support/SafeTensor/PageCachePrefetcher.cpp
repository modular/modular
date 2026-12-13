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

#include "GraphCompiler/lib/Support/SafeTensor/PageCachePrefetcher.h"
#include "AsyncRT/Runtime/Algorithms.h"
#include "AsyncRT/Runtime/CPUDevice.h"
#include "AsyncRT/Runtime/WorkQueue.h"
#include "Support/PlatformUtils.h"
#include "Support/StringExtras.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/MathExtras.h"
#include "llvm/Support/Process.h"

#include <algorithm>
#include <atomic>
#include <deque>
#include <memory>
#include <mutex>
#include <vector>

#if MODULAR_LINUX
#include <linux/magic.h>
#include <sys/stat.h>
#include <sys/vfs.h>
#endif

namespace M {

static constexpr char kPrefetchEnvVar[] = "MODULAR_SAFETENSOR_PREFETCH";
static constexpr char kWindowEnvVar[] = "MODULAR_SAFETENSOR_PREFETCH_WINDOW_MB";
static constexpr size_t kDefaultWindowBytes = 8ULL << 30;

// A file on these is already anonymous memory, so filling the page cache ahead
// of it only duplicates the write.
#if MODULAR_LINUX
static bool isMemoryBacked(const std::filesystem::path &path) {
  struct statfs status;
  if (::statfs(path.c_str(), &status) != 0)
    return false;
  return status.f_type == TMPFS_MAGIC || status.f_type == RAMFS_MAGIC;
}
#else
static bool isMemoryBacked(const std::filesystem::path &path) {
  (void)path;
  return false;
}
#endif

namespace {

/// One checkpoint file whose chunks are read by the work queue. The file
/// closes when the last queued chunk that holds it returns.
struct CheckpointFile {
  CheckpointFile(llvm::sys::fs::file_t fileDescriptor, size_t fileSize,
                 size_t chunkBytes)
      : fileDescriptor(fileDescriptor), fileSize(fileSize),
        chunkBytes(chunkBytes) {}

  ~CheckpointFile() { llvm::sys::fs::closeFile(fileDescriptor); }

  llvm::sys::fs::file_t fileDescriptor;
  size_t fileSize;
  size_t chunkBytes;

  size_t numChunks() const { return llvm::divideCeil(fileSize, chunkBytes); }
};

} // namespace

/// The chunks still to issue and the state a queued read needs to complete
/// after its owner is gone. Reads share this, so a read never touches the
/// owner.
struct PageCachePrefetcher::State {
  /// One checkpoint whose next read is issued by `issue`.
  struct PendingFile {
    std::filesystem::path path;
    size_t chunkBytes = 0;
    size_t numChunks = 0;
    size_t nextChunk = 0;
    /// Opened when the file's first read is issued, so a load holds only the
    /// descriptors of the shards it is reading.
    std::shared_ptr<CheckpointFile> file;
  };

  std::mutex mutex;
  /// The device the reads ride. Holding the reference keeps it alive while
  /// any chunk remains to issue, whichever context created it.
  AsyncRT::CPUDeviceRef cpuDevice;
  size_t window = kDefaultWindowBytes;
  /// Bytes in issued reads, and bytes the caller has released. Under `mutex`.
  size_t bytesAdmitted = 0;
  size_t bytesReleased = 0;
  /// Read without the lock by a queued task, and under it by `issueLocked`.
  std::atomic<bool> stopping{false};
  /// Under `mutex`.
  std::deque<PendingFile> pending;
  /// Read buffers a finished read returned, so a chunk reads into pages that
  /// are already faulted in. Under `mutex`.
  std::deque<std::unique_ptr<char[]>> spareBuffers;

  std::atomic<size_t> bytesRead{0};

  /// The window counts a read from the moment it is issued, so a read that
  /// cannot be admitted is not issued yet and never holds a work item.
  bool admit(size_t byteSize) {
    return bytesAdmitted - bytesReleased + byteSize <= window;
  }

  /// Opens `pendingFile` on its first read, or drops it when it cannot be
  /// read.
  bool open(PendingFile &pendingFile) {
    if (pendingFile.file)
      return true;
    auto fileOr =
        llvm::sys::fs::openNativeFileForRead(pendingFile.path.string());
    if (!fileOr)
      return false;
    llvm::sys::fs::file_t fileDescriptor = *fileOr;
    uint64_t fileSize = 0;
    if (llvm::sys::fs::file_size(pendingFile.path.string(), fileSize) ||
        fileSize == 0) {
      llvm::sys::fs::closeFile(fileDescriptor);
      return false;
    }
    pendingFile.chunkBytes = std::min<size_t>(PageCachePrefetcher::kChunkBytes,
                                              static_cast<size_t>(fileSize));
    pendingFile.file = std::make_shared<CheckpointFile>(
        fileDescriptor, static_cast<size_t>(fileSize), pendingFile.chunkBytes);
    pendingFile.numChunks = pendingFile.file->numChunks();
    return true;
  }

  void stop() {
    std::lock_guard<std::mutex> lock(mutex);
    stopping = true;
    pending.clear();
  }
};

bool PageCachePrefetcher::enabled() {
  auto value = llvm::sys::Process::GetEnv(kPrefetchEnvVar);
  if (!value)
    return true;
  return M::isTrueLike(*value);
}

size_t PageCachePrefetcher::windowBytes() {
  auto value = llvm::sys::Process::GetEnv(kWindowEnvVar);
  if (!value)
    return kDefaultWindowBytes;
  unsigned long long megabytes = 0;
  if (llvm::StringRef(*value).getAsInteger(10, megabytes))
    return kDefaultWindowBytes;
  return megabytes << 20;
}

std::shared_ptr<PageCachePrefetcher>
PageCachePrefetcher::create(ArrayRef<std::filesystem::path> paths,
                            AsyncRT::CPUDeviceRef cpuDevice) {
  if (!enabled())
    return nullptr;

  auto state = std::make_shared<State>();
  state->window = windowBytes();
  state->cpuDevice = std::move(cpuDevice);
  // The constructor is private, so `make_shared` cannot call it.
  auto prefetcher =
      std::shared_ptr<PageCachePrefetcher>(new PageCachePrefetcher(state));
  if (!state->cpuDevice)
    return prefetcher;

  for (const std::filesystem::path &path : paths) {
    if (!isMemoryBacked(path)) {
      std::lock_guard<std::mutex> lock(state->mutex);
      state->pending.push_back(State::PendingFile{path, 0, 0, 0, nullptr});
    }
  }
  prefetcher->issue();
  return prefetcher;
}

PageCachePrefetcher::~PageCachePrefetcher() { stop(); }

void PageCachePrefetcher::stop() { state->stop(); }

void PageCachePrefetcher::release(size_t byteSize) {
  std::lock_guard<std::mutex> lock(state->mutex);
  state->bytesReleased += byteSize;
  issueLocked();
}

size_t PageCachePrefetcher::bytesRead() const { return state->bytesRead; }

size_t PageCachePrefetcher::bytesReleased() const {
  std::lock_guard<std::mutex> lock(state->mutex);
  return state->bytesReleased;
}

void PageCachePrefetcher::issue() {
  std::lock_guard<std::mutex> lock(state->mutex);
  issueLocked();
}

void PageCachePrefetcher::issueLocked() {
  if (!state->cpuDevice)
    return;
  std::deque<State::PendingFile> &pending = state->pending;
  while (!state->stopping && !pending.empty()) {
    State::PendingFile &pendingFile = pending.front();
    if (!state->open(pendingFile)) {
      pending.pop_front();
      continue;
    }

    // The file is split into `kChunkBytes` chunks, and the chunks the window
    // admits now become the chain's elements, so the queue decides how many
    // run at once.
    const size_t first = pendingFile.nextChunk;
    size_t last = first;
    while (last < pendingFile.numChunks) {
      // The last chunk is short, and the window must count exactly what the
      // caller will release, or every shard would keep a tail unaccounted for.
      const size_t byteSize = std::min<size_t>(
          pendingFile.chunkBytes,
          pendingFile.file->fileSize - last * pendingFile.chunkBytes);
      if (!state->admit(byteSize))
        break;
      state->bytesAdmitted += byteSize;
      ++last;
    }
    pendingFile.nextChunk = last;
    if (last == first) {
      if (first < pendingFile.numChunks)
        return;
      // This shard is fully issued; the window may still admit the next one.
      pending.pop_front();
      continue;
    }

    // A buffer per element, reused as elements finish, so a chunk reads into
    // pages that are already faulted in.
    auto buffers = std::make_shared<std::vector<std::unique_ptr<char[]>>>();
    buffers->reserve(last - first);
    for (size_t i = first; i < last; ++i) {
      if (!state->spareBuffers.empty()) {
        buffers->push_back(std::move(state->spareBuffers.front()));
        state->spareBuffers.pop_front();
      } else
        buffers->emplace_back(new char[PageCachePrefetcher::kChunkBytes]);
    }
    AsyncRT::parallelForEachNChain(
        *state->cpuDevice, last - first,
        [state = state, file = pendingFile.file, first, buffers](size_t index) {
          if (state->stopping)
            return;
          const size_t chunk = first + index;
          const size_t offset = chunk * file->chunkBytes;
          const size_t byteSize =
              std::min<size_t>(file->chunkBytes, file->fileSize - offset);
          std::unique_ptr<char[]> scratch = std::move(buffers->at(index));
          auto read = llvm::sys::fs::readNativeFileSlice(
              file->fileDescriptor,
              llvm::MutableArrayRef<char>(scratch.get(), byteSize), offset);
          {
            std::lock_guard<std::mutex> lock(state->mutex);
            state->spareBuffers.push_back(std::move(scratch));
          }
          if (!read || *read != byteSize) {
            state->stop();
            return;
          }
          state->bytesRead += byteSize;
        });
  }
}

} // namespace M
