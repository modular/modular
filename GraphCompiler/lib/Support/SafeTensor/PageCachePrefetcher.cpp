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

#include "GraphCompiler/Support/SafeTensor/PageCachePrefetcher.h"
#include "Support/PlatformUtils.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/ADT/StringSwitch.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/MathExtras.h"
#include "llvm/Support/Process.h"

#include <algorithm>
#include <atomic>
#include <memory>
#include <thread>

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

bool PageCachePrefetcher::enabled() {
  auto value = llvm::sys::Process::GetEnv(kPrefetchEnvVar);
  if (!value)
    return true;
  const bool disabled = llvm::StringSwitch<bool>(*value)
                            .Case("0", true)
                            .Case("false", true)
                            .Case("no", true)
                            .Case("off", true)
                            .Default(false);
  return !disabled;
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
PageCachePrefetcher::create(ArrayRef<std::filesystem::path> paths) {
  if (!enabled())
    return nullptr;
  // The constructor is private, so `make_shared` cannot call it.
  auto prefetcher =
      std::shared_ptr<PageCachePrefetcher>(new PageCachePrefetcher(paths));
  prefetcher->start();
  return prefetcher;
}

PageCachePrefetcher::PageCachePrefetcher(
    ArrayRef<std::filesystem::path> pathsOr)
    : paths(pathsOr.begin(), pathsOr.end()), window(windowBytes()) {}

PageCachePrefetcher::~PageCachePrefetcher() { stop(); }

void PageCachePrefetcher::start() {
  worker = std::thread([this]() { run(); });
}

void PageCachePrefetcher::stop() {
  stopping = true;
  windowChanged.notify_all();
  if (worker.joinable())
    worker.join();
}

void PageCachePrefetcher::release(size_t byteSize) {
  bytesReleasedSoFar += byteSize;
  windowChanged.notify_all();
}

size_t PageCachePrefetcher::bytesRead() const { return bytesReadSoFar; }

size_t PageCachePrefetcher::bytesReleased() const { return bytesReleasedSoFar; }

void PageCachePrefetcher::run() {
  for (auto &path : paths)
    readFile(path);
}

bool PageCachePrefetcher::waitForWindow(size_t byteSize) {
  std::unique_lock<std::mutex> lock(mutex);
  while (!stopping) {
    if (bytesAdmittedSoFar - bytesReleasedSoFar + byteSize <= window) {
      bytesAdmittedSoFar += byteSize;
      return true;
    }
    windowChanged.wait(lock);
  }
  return false;
}

void PageCachePrefetcher::readFile(std::filesystem::path &path) {
  if (isMemoryBacked(path))
    return;

  auto fileOr = llvm::sys::fs::openNativeFileForRead(path.string());
  if (!fileOr)
    return;
  llvm::sys::fs::file_t fileDescriptor = *fileOr;

  uint64_t fileSize = 0;
  if (llvm::sys::fs::file_size(path.string(), fileSize) || fileSize == 0) {
    llvm::sys::fs::closeFile(fileDescriptor);
    return;
  }

  const size_t chunkBytes =
      std::min<size_t>(kChunkBytes, static_cast<size_t>(fileSize));
  const size_t numChunks = llvm::divideCeil(fileSize, uint64_t{chunkBytes});
  const size_t numWorkers = std::min(kWorkers, numChunks);

  // Readers claim chunks through `nextChunk` so one shard saturates the device
  // whatever its size, and each keeps one scratch request buffer.
  std::atomic<size_t> nextChunk{0};
  SmallVector<std::thread> readers;
  readers.reserve(numWorkers);
  for (size_t i = 0; i < numWorkers; ++i) {
    readers.emplace_back([this, fileDescriptor, fileSize, chunkBytes, numChunks,
                          &nextChunk]() {
      std::unique_ptr<char[]> scratch(new char[chunkBytes]);
      while (!stopping) {
        const size_t chunk = nextChunk.fetch_add(1, std::memory_order_relaxed);
        if (chunk >= numChunks)
          return;
        const size_t offset = chunk * chunkBytes;
        const size_t byteSize = std::min<size_t>(
            chunkBytes, static_cast<size_t>(fileSize) - offset);
        if (!waitForWindow(byteSize))
          return;
        auto read = llvm::sys::fs::readNativeFileSlice(
            fileDescriptor,
            llvm::MutableArrayRef<char>(scratch.get(), byteSize), offset);
        if (!read || *read != byteSize)
          return;
        bytesReadSoFar += byteSize;
      }
    });
  }
  for (auto &reader : readers)
    reader.join();
  llvm::sys::fs::closeFile(fileDescriptor);
}

} // namespace M
