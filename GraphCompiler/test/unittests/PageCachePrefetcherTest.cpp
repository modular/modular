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
#include "AsyncRT/Runtime/CPUDevice.h"
#include "AsyncRT/Runtime/HostSystem.h"
#include "Support/PlatformUtils.h"

#include "llvm/ADT/ArrayRef.h"
#include "gtest/gtest.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <string>
#include <sys/mman.h>
#include <thread>
#include <unistd.h>
#include <vector>

using namespace M;

static constexpr size_t kMiB = 1ULL << 20;

namespace {

/// The device the reads ride, created the way the engine's context creates it.
/// It is created once and outlives every test.
AsyncRT::CPUDeviceRef cpuDevice() {
  static AsyncRT::CPUDeviceRef device = AsyncRT::getOrCreateCPUDevice(
      AsyncRT::CPUDeviceSource::Test, AsyncRT::CPUDeviceOptions(),
      /*allowUsingExistingOptions=*/true);
  return device.copy();
}

/// A scratch file, cold in the page cache, whose lifetime is one test.
struct ScratchFile {
  std::filesystem::path path;
  size_t byteSize;

  ScratchFile(const char *name, size_t byteSizeOr) : byteSize(byteSizeOr) {
    path = std::filesystem::temp_directory_path() / name;
    std::ofstream file(path, std::ios::binary | std::ios::trunc);
    std::vector<char> zeros(kMiB, 0);
    for (size_t written = 0; written < byteSizeOr; written += zeros.size())
      file.write(zeros.data(), zeros.size());
    file.close();
    dropFromPageCache();
  }

  ~ScratchFile() { std::filesystem::remove(path); }

  /// Evicts the file, so a read starts where the first load of a checkpoint
  /// starts. Linux-only: macOS has neither `posix_fadvise` nor a way to evict
  /// a file's pages, so its numbers below are warm.
  void dropFromPageCache() const {
#if MODULAR_LINUX
    int fileDescriptor = ::open(path.c_str(), O_RDONLY);
    EXPECT_GE(fileDescriptor, 0);
    ::posix_fadvise(fileDescriptor, 0, 0, POSIX_FADV_DONTNEED);
    ::close(fileDescriptor);
#endif
  }
};

double gigabytesPerSecond(size_t byteSize,
                          std::chrono::steady_clock::duration elapsed) {
  const double seconds = std::chrono::duration<double>(elapsed).count();
  return static_cast<double>(byteSize) / seconds / 1e9;
}

void waitUntilRead(const PageCachePrefetcher &prefetcher, size_t byteSize) {
  // A checkpoint shard on a slow volume takes minutes; a hung read must not
  // hang the test.
  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::minutes(15);
  while (prefetcher.bytesRead() < byteSize &&
         std::chrono::steady_clock::now() < deadline)
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  EXPECT_EQ(prefetcher.bytesRead(), byteSize);
}

} // namespace

TEST(PageCachePrefetcher, ReadsAFile) {
  ScratchFile file("prefetcher-reads-a-file.safetensors", 64 * kMiB);
  ::unsetenv("MODULAR_SAFETENSOR_PREFETCH");
  auto prefetcher = PageCachePrefetcher::create(
      ArrayRef<std::filesystem::path>(file.path), cpuDevice());
  ASSERT_NE(prefetcher, nullptr);
  waitUntilRead(*prefetcher, file.byteSize);
  EXPECT_EQ(prefetcher->bytesReleased(), 0);
  prefetcher->stop();
}

TEST(PageCachePrefetcher, StopsAtTheWindow) {
  // One window is one request, so the file must be at least two of them.
  const size_t window = PageCachePrefetcher::PageCachePrefetcher::kChunkBytes;
  ScratchFile file("prefetcher-stops-at-window.safetensors", 2 * window);
  ::unsetenv("MODULAR_SAFETENSOR_PREFETCH");
  ::setenv("MODULAR_SAFETENSOR_PREFETCH_WINDOW_MB", "64", 1);
  auto prefetcher = PageCachePrefetcher::create(
      ArrayRef<std::filesystem::path>(file.path), cpuDevice());
  ::unsetenv("MODULAR_SAFETENSOR_PREFETCH_WINDOW_MB");
  ASSERT_NE(prefetcher, nullptr);

  waitUntilRead(*prefetcher, window);
  // Nothing has been released, so the second chunk cannot start.
  std::this_thread::sleep_for(std::chrono::milliseconds(100));
  EXPECT_EQ(prefetcher->bytesRead(), window);

  prefetcher->release(window);
  waitUntilRead(*prefetcher, 2 * window);
  prefetcher->stop();
}

TEST(PageCachePrefetcher, ZeroWindowIssuesNoReads) {
  ScratchFile file("prefetcher-consumer-gone.safetensors", 2 * kMiB);
  ::unsetenv("MODULAR_SAFETENSOR_PREFETCH");
  ::setenv("MODULAR_SAFETENSOR_PREFETCH_WINDOW_MB", "0", 1);
  auto prefetcher = PageCachePrefetcher::create(
      ArrayRef<std::filesystem::path>(file.path), cpuDevice());
  ::unsetenv("MODULAR_SAFETENSOR_PREFETCH_WINDOW_MB");
  ASSERT_NE(prefetcher, nullptr);
  // A zero window admits no read, and no read is queued to wait for it.
  std::this_thread::sleep_for(std::chrono::milliseconds(100));
  EXPECT_EQ(prefetcher->bytesRead(), 0);
  prefetcher->stop();
}

TEST(PageCachePrefetcher, StopDropsQueuedReads) {
  ScratchFile file("prefetcher-owner-gone.safetensors",
                   3 * PageCachePrefetcher::kChunkBytes);
  ::unsetenv("MODULAR_SAFETENSOR_PREFETCH");
  ::setenv("MODULAR_SAFETENSOR_PREFETCH_WINDOW_MB", "64", 1);
  auto prefetcher = PageCachePrefetcher::create(
      ArrayRef<std::filesystem::path>(file.path), cpuDevice());
  ::unsetenv("MODULAR_SAFETENSOR_PREFETCH_WINDOW_MB");
  ASSERT_NE(prefetcher, nullptr);
  waitUntilRead(*prefetcher, PageCachePrefetcher::kChunkBytes);
  // Only the first chunk fits the window; the rest stay queued. Stopping
  // before the release keeps them from ever reaching the file.
  const auto start = std::chrono::steady_clock::now();
  prefetcher.reset();
  EXPECT_LT(std::chrono::steady_clock::now() - start,
            std::chrono::milliseconds(100));
}

TEST(PageCachePrefetcher, ShortReadStopsTheRest) {
  ScratchFile file("prefetcher-short-read.safetensors",
                   2 * PageCachePrefetcher::kChunkBytes);
  ::unsetenv("MODULAR_SAFETENSOR_PREFETCH");
  ::setenv("MODULAR_SAFETENSOR_PREFETCH_WINDOW_MB", "64", 1);
  auto prefetcher = PageCachePrefetcher::create(
      ArrayRef<std::filesystem::path>(file.path), cpuDevice());
  ::unsetenv("MODULAR_SAFETENSOR_PREFETCH_WINDOW_MB");
  ASSERT_NE(prefetcher, nullptr);
  waitUntilRead(*prefetcher, PageCachePrefetcher::kChunkBytes);

  // The descriptor is open, so truncating the file makes the second chunk's
  // read come back short. A read that fails must stop the rest.
  std::error_code resizeError;
  std::filesystem::resize_file(
      file.path, PageCachePrefetcher::kChunkBytes * 3 / 2, resizeError);
  ASSERT_FALSE(resizeError);
  prefetcher->release(PageCachePrefetcher::kChunkBytes);
  std::this_thread::sleep_for(std::chrono::milliseconds(200));
  EXPECT_EQ(prefetcher->bytesRead(), PageCachePrefetcher::kChunkBytes);
  prefetcher->stop();
}

TEST(PageCachePrefetcher, DisabledByTheEnvironment) {
  ScratchFile file("prefetcher-disabled.safetensors", kMiB);
  ::setenv("MODULAR_SAFETENSOR_PREFETCH", "0", 1);
  EXPECT_EQ(PageCachePrefetcher::create(
                ArrayRef<std::filesystem::path>(file.path), cpuDevice()),
            nullptr);
  ::setenv("MODULAR_SAFETENSOR_PREFETCH", "1", 1);
  EXPECT_NE(PageCachePrefetcher::create(
                ArrayRef<std::filesystem::path>(file.path), cpuDevice()),
            nullptr);
  ::unsetenv("MODULAR_SAFETENSOR_PREFETCH");
}

TEST(PageCachePrefetcher, IgnoresAMissingFile) {
  ::unsetenv("MODULAR_SAFETENSOR_PREFETCH");
  auto prefetcher = PageCachePrefetcher::create(
      ArrayRef<std::filesystem::path>(std::filesystem::temp_directory_path() /
                                      "prefetcher-absent.safetensors"),
      cpuDevice());
  ASSERT_NE(prefetcher, nullptr);
  std::this_thread::sleep_for(std::chrono::milliseconds(100));
  EXPECT_EQ(prefetcher->bytesRead(), 0);
  prefetcher->stop();
}

#if MODULAR_LINUX
TEST(PageCachePrefetcher, SkipsAMemoryFilesystem) {
  if (!std::filesystem::is_directory("/dev/shm"))
    GTEST_SKIP() << "/dev/shm is not mounted";
  ScratchFile file("prefetcher-tmpfs.safetensors", kMiB);
  std::filesystem::path tmpfsPath =
      std::filesystem::path("/dev/shm") / "prefetcher-tmpfs.safetensors";
  std::filesystem::copy_file(file.path, tmpfsPath);
  ::unsetenv("MODULAR_SAFETENSOR_PREFETCH");
  auto prefetcher = PageCachePrefetcher::create(
      ArrayRef<std::filesystem::path>(tmpfsPath), cpuDevice());
  ASSERT_NE(prefetcher, nullptr);
  std::this_thread::sleep_for(std::chrono::milliseconds(100));
  EXPECT_EQ(prefetcher->bytesRead(), 0);
  prefetcher->stop();
  std::filesystem::remove(tmpfsPath);
}
#endif

/// Evicts a file, so an arm reads where a first load of that checkpoint
/// reads. Linux-only: macOS has no way to evict a file's pages.
static void dropFromPageCache(const std::filesystem::path &path) {
#if MODULAR_LINUX
  int fileDescriptor = ::open(path.c_str(), O_RDONLY);
  if (fileDescriptor < 0)
    return;
  ::posix_fadvise(fileDescriptor, 0, 0, POSIX_FADV_DONTNEED);
  ::close(fileDescriptor);
#endif
}

/// Benchmarks the checkpoint files in `SAFETENSOR_BENCH_PATHS`, a
/// comma-separated list, in place of the synthetic file above.
static std::vector<std::filesystem::path> benchmarkPaths() {
  std::vector<std::filesystem::path> paths;
  const char *list = ::getenv("SAFETENSOR_BENCH_PATHS");
  if (!list)
    return paths;
  std::string remaining(list);
  while (!remaining.empty()) {
    const size_t comma = remaining.find(',');
    paths.emplace_back(remaining.substr(0, comma));
    remaining = comma == std::string::npos ? "" : remaining.substr(comma + 1);
  }
  return paths;
}

TEST(PageCachePrefetcher, BenchmarkRealCheckpoint) {
  const std::vector<std::filesystem::path> paths = benchmarkPaths();
  if (paths.empty())
    GTEST_SKIP() << "set SAFETENSOR_BENCH_PATHS to benchmark a checkpoint";

  ::unsetenv("MODULAR_SAFETENSOR_PREFETCH");
  ::unsetenv("MODULAR_SAFETENSOR_PREFETCH_WINDOW_MB");
  // The fill below is bounded by these, so a comparison across arms needs
  // them.
  std::printf("readers: %zu\n",
              cpuDevice()->getWorkQueue()->getParallelismLevel());
  for (const auto &path : paths) {
    const size_t fileSize = std::filesystem::file_size(path);
    dropFromPageCache(path);
    {
      int fileDescriptor = ::open(path.c_str(), O_RDONLY);
      ASSERT_GE(fileDescriptor, 0);
      void *mapping =
          ::mmap(nullptr, fileSize, PROT_READ, MAP_PRIVATE, fileDescriptor, 0);
      ASSERT_NE(mapping, MAP_FAILED);
      std::vector<char> destination(8 * kMiB);
      const auto start = std::chrono::steady_clock::now();
      for (size_t offset = 0; offset < fileSize; offset += destination.size())
        std::memcpy(destination.data(),
                    static_cast<const char *>(mapping) + offset,
                    std::min(destination.size(), fileSize - offset));
      std::printf("%s, fault-driven mapping pass (%zu bytes): %.2f GB/s\n",
                  path.filename().c_str(), fileSize,
                  gigabytesPerSecond(fileSize,
                                     std::chrono::steady_clock::now() - start));
      ::munmap(mapping, fileSize);
      ::close(fileDescriptor);
    }

    dropFromPageCache(path);
    auto prefetcher = PageCachePrefetcher::create(
        ArrayRef<std::filesystem::path>(path), cpuDevice());
    ASSERT_NE(prefetcher, nullptr);
    const auto start = std::chrono::steady_clock::now();
    waitUntilRead(*prefetcher, fileSize);
    std::printf(
        "%s, parallel page-cache fill: %.2f GB/s\n", path.filename().c_str(),
        gigabytesPerSecond(fileSize, std::chrono::steady_clock::now() - start));
    prefetcher->stop();
  }
}

/// The measurement this prefetcher rests on: what the fault-driven pass over a
/// `SafeTensor` mapping reads, and what parallel reads into the page cache do
/// on the same cold file.
TEST(PageCachePrefetcher, Benchmark) {
  constexpr size_t fileSize = 512 * kMiB;
  ScratchFile file("prefetcher-benchmark.safetensors", fileSize);
  ::unsetenv("MODULAR_SAFETENSOR_PREFETCH");
  ::unsetenv("MODULAR_SAFETENSOR_PREFETCH_WINDOW_MB");

#if MODULAR_LINUX
  file.dropFromPageCache();
  {
    int fileDescriptor = ::open(file.path.c_str(), O_RDONLY);
    ASSERT_GE(fileDescriptor, 0);
    void *mapping =
        ::mmap(nullptr, fileSize, PROT_READ, MAP_PRIVATE, fileDescriptor, 0);
    ASSERT_NE(mapping, MAP_FAILED);
    std::vector<char> destination(8 * kMiB);
    const auto start = std::chrono::steady_clock::now();
    for (size_t offset = 0; offset < fileSize; offset += destination.size())
      std::memcpy(destination.data(),
                  static_cast<const char *>(mapping) + offset,
                  destination.size());
    std::printf(
        "fault-driven mapping pass: %.2f GB/s\n",
        gigabytesPerSecond(fileSize, std::chrono::steady_clock::now() - start));
    ::munmap(mapping, fileSize);
    ::close(fileDescriptor);
  }
#else
  // macOS has no way to evict a file, so there is no cold pass to compare
  // against and the fill below reads from the page cache it measures.
  std::printf("no cold cache on macOS: the fill below is warm\n");
#endif

  file.dropFromPageCache();
  auto prefetcher = PageCachePrefetcher::create(
      ArrayRef<std::filesystem::path>(file.path), cpuDevice());
  ASSERT_NE(prefetcher, nullptr);
  const auto start = std::chrono::steady_clock::now();
  waitUntilRead(*prefetcher, fileSize);
  std::printf(
      "parallel page-cache fill: %.2f GB/s\n",
      gigabytesPerSecond(fileSize, std::chrono::steady_clock::now() - start));
  prefetcher->stop();
}
