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

#include "GraphCompiler/Support/SafeTensor/SafeTensor.h"
#include "MLRT/Driver/DeviceContext/DeviceContext.h"

#include "gtest/gtest.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <string>
#include <unistd.h>
#include <utility>
#include <vector>

using namespace M;

namespace {

constexpr size_t kMiB = 1ULL << 20;

/// A safetensors file whose every tensor repeats one byte pattern, so a load
/// that mixes bytes between tensors is visible in the comparison.
struct ScratchCheckpoint {
  std::filesystem::path path;
  std::vector<std::pair<std::string, size_t>> tensors;

  ScratchCheckpoint(const char *name,
                    std::vector<std::pair<std::string, size_t>> tensorsOr)
      : path(std::filesystem::temp_directory_path() / name),
        tensors(std::move(tensorsOr)) {
    std::string header = "{";
    size_t offset = 0;
    for (const auto &[tensorName, byteSize] : tensors) {
      if (offset != 0)
        header += ",";
      header += "\"" + tensorName + "\":{\"dtype\":\"U8\",\"shape\":[" +
                std::to_string(byteSize) + "],\"data_offsets\":[" +
                std::to_string(offset) + "," +
                std::to_string(offset + byteSize) + "]}";
      offset += byteSize;
    }
    header += "}";

    std::ofstream file(path, std::ios::binary | std::ios::trunc);
    const uint64_t headerLength = header.size();
    for (size_t i = 0; i < 8; ++i)
      file.put(static_cast<char>((headerLength >> (8 * i)) & 0xff));
    file.write(header.data(), header.size());

    // Each tensor starts at its own byte of the repeating pattern, so an
    // offset error inside one tensor shows up as a mismatch.
    std::vector<char> data(kMiB);
    size_t written = 0;
    for (const auto &[_name, byteSize] : tensors) {
      for (size_t done = 0; done < byteSize; done += data.size()) {
        const size_t count = std::min(data.size(), byteSize - done);
        for (size_t i = 0; i < count; ++i)
          data[i] = static_cast<char>((written + i) % 251);
        file.write(data.data(), count);
        written += count;
      }
    }
    file.close();
  }

  ~ScratchCheckpoint() { std::filesystem::remove(path); }

  /// The byte the pattern puts at `index` of the file's data region.
  static char expectedByte(size_t index) {
    return static_cast<char>(index % 251);
  }
};

double gigabytesPerSecond(size_t byteSize,
                          std::chrono::steady_clock::duration elapsed) {
  const double seconds = std::chrono::duration<double>(elapsed).count();
  return static_cast<double>(byteSize) / seconds / 1e9;
}

M::Driver::DeviceContextRef cudaContext() {
  auto contextOr = M::Driver::DeviceContext::create(M::Driver::Device::cudaAPI);
  if (contextOr.isError())
    return M::Driver::DeviceContextRef();
  return contextOr.takeValue();
}

M::Driver::DeviceContextRef cpuContext() {
  auto contextOr = M::Driver::DeviceContext::create(M::Driver::Device::cpuAPI);
  EXPECT_FALSE(contextOr.isError());
  if (contextOr.isError())
    return M::Driver::DeviceContextRef();
  return contextOr.takeValue();
}

/// Copies `buffer` back to the host and returns it.
std::vector<char> readBack(const M::Driver::DeviceContextRef &context,
                           const M::Driver::DeviceBuffer &buffer) {
  auto hostOr = context->createHostBuffer(buffer.byteSize());
  EXPECT_FALSE(hostOr.isError());
  M::Driver::DeviceBufferRef host = hostOr.takeValue();
  EXPECT_FALSE(context->enqueueCopyFromDevice(host->ptr(), buffer.ptr(),
                                              buffer.byteSize()));
  EXPECT_FALSE(context->synchronize());
  const char *bytes = static_cast<const char *>(host->ptr());
  return std::vector<char>(bytes, bytes + buffer.byteSize());
}

} // namespace

/// Includes offsets and lengths that are not block-aligned, so the direct read
/// has to widen each request to the enclosing blocks and the copy to the device
/// has to take back only the tensor's slice of the bounce buffer.
TEST(SafeTensorDeviceLoad, ReadsEveryTensorOntoTheDevice) {
  auto context = cudaContext();
  if (!context)
    GTEST_SKIP() << "no CUDA device";

  ScratchCheckpoint checkpoint("safe-tensor-device-load.safetensors",
                               {{"small", kMiB},
                                {"odd", 4097},
                                {"tiny", 13},
                                {"medium", 4 * kMiB + 3},
                                {"large", 24 * kMiB},
                                {"tail", 1}});
  auto fileOr = SafeTensor::get(checkpoint.path, context);
  ASSERT_FALSE(fileOr.isError());
  SafeTensor file = fileOr.takeValue();
  EXPECT_TRUE(file.isDeviceResident());

  for (const auto &[name, byteSize] : checkpoint.tensors) {
    auto infoOr = file.getTensorInfo(name);
    ASSERT_FALSE(infoOr.isError());
    M::Driver::DeviceBufferRef buffer = file.getTensorMemory(*infoOr);
    EXPECT_FALSE(buffer->isHost());
    EXPECT_EQ(buffer->byteSize(), byteSize);

    std::vector<char> bytes = readBack(context, *buffer);
    ASSERT_EQ(bytes.size(), byteSize);
    for (size_t i = 0; i < bytes.size(); ++i) {
      EXPECT_EQ(bytes[i],
                ScratchCheckpoint::expectedByte(infoOr->offsets.first + i))
          << name << " byte " << i;
    }
  }
}

/// Two tensors at the same file offset become two segments, but
/// `deviceTensors` keys views by that offset, so only one segment's view is
/// stored. The segment left without a view must still stay allocated through
/// the copies.
TEST(SafeTensorDeviceLoad, RetainsSegmentsWithDuplicateOffsets) {
  auto context = cudaContext();
  if (!context)
    GTEST_SKIP() << "no CUDA device";

  constexpr size_t kBytes = 4096;
  const std::filesystem::path path =
      std::filesystem::temp_directory_path() / "safe-tensor-duplicate-offset";
  {
    const std::string header =
        R"({"a":{"dtype":"U8","shape":[4096],"data_offsets":[0,4096]},)"
        R"("b":{"dtype":"U8","shape":[4096],"data_offsets":[0,4096]}})";
    std::ofstream file(path, std::ios::binary | std::ios::trunc);
    const uint64_t headerLength = header.size();
    for (size_t i = 0; i < 8; ++i)
      file.put(static_cast<char>((headerLength >> (8 * i)) & 0xff));
    file.write(header.data(), header.size());
    std::vector<char> data(kBytes);
    for (size_t i = 0; i < kBytes; ++i)
      data[i] = ScratchCheckpoint::expectedByte(i);
    file.write(data.data(), data.size());
  }

  auto fileOr = SafeTensor::get(path, context);
  ASSERT_FALSE(fileOr.isError());
  SafeTensor file = fileOr.takeValue();
  EXPECT_TRUE(file.isDeviceResident());
  auto infoOr = file.getTensorInfo("a");
  ASSERT_FALSE(infoOr.isError());
  M::Driver::DeviceBufferRef buffer = file.getTensorMemory(*infoOr);
  EXPECT_EQ(buffer->byteSize(), kBytes);
  std::vector<char> bytes = readBack(context, *buffer);
  for (size_t i = 0; i < kBytes; ++i)
    EXPECT_EQ(bytes[i], ScratchCheckpoint::expectedByte(i)) << "byte " << i;
  std::filesystem::remove(path);
}

TEST(SafeTensorDeviceLoad, RejectsAFileThatIsNotASafeTensor) {
  auto context = cudaContext();
  if (!context)
    GTEST_SKIP() << "no CUDA device";
  std::filesystem::path path =
      std::filesystem::temp_directory_path() / "safe-tensor-device-load-bad";
  std::ofstream file(path, std::ios::binary | std::ios::trunc);
  file.write("not a safetensor", 16);
  file.close();
  EXPECT_TRUE(SafeTensor::get(path, context).isError());
  std::filesystem::remove(path);
}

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

/// Benchmarks the checkpoint named by `SAFETENSOR_BENCH_PATHS`, a single
/// `.safetensors` file, in place of the synthetic checkpoints below.
TEST(SafeTensorDeviceLoad, BenchmarkRealCheckpoint) {
  const char *pathOr = ::getenv("SAFETENSOR_BENCH_PATHS");
  if (!pathOr)
    GTEST_SKIP() << "set SAFETENSOR_BENCH_PATHS to benchmark a checkpoint";
  auto context = cudaContext();
  if (!context)
    GTEST_SKIP() << "no CUDA device";
  auto host = cpuContext();
  const std::filesystem::path path(pathOr);
  const size_t byteSize = std::filesystem::file_size(path);

  // The first device allocation in the process brings up the CUDA driver and
  // context, and neither arm should be measured paying for that.
  {
    auto warmHostOr = context->createHostBuffer(1);
    ASSERT_FALSE(warmHostOr.isError());
    auto warmDeviceOr = context->enqueueCreateBuffer(1);
    ASSERT_FALSE(warmDeviceOr.isError());
    ASSERT_FALSE(context->synchronize());
  }

  dropFromPageCache(path);
  {
    const auto start = std::chrono::steady_clock::now();
    auto fileOr = SafeTensor::get(path, context);
    ASSERT_FALSE(fileOr.isError());
    SafeTensor file = fileOr.takeValue();
    ASSERT_TRUE(file.isDeviceResident());
    std::printf(
        "%s, read onto the device (%zu bytes): %.2f GB/s\n",
        path.filename().c_str(), byteSize,
        gigabytesPerSecond(byteSize, std::chrono::steady_clock::now() - start));
  }

  dropFromPageCache(path);
  {
    const auto start = std::chrono::steady_clock::now();
    auto fileOr = SafeTensor::get(path, host);
    ASSERT_FALSE(fileOr.isError());
    SafeTensor file = fileOr.takeValue();
    for (const auto &[_name, info] : file.getTensorInfo()) {
      auto deviceOr = context->enqueueCreateBuffer(info.getSizeInBytes());
      ASSERT_FALSE(deviceOr.isError());
      M::Driver::DeviceBufferRef staging = file.getTensorMemory(info);
      ASSERT_FALSE(
          context->enqueueCopyToDevice(*deviceOr.takeValue(), staging->ptr()));
    }
    ASSERT_FALSE(context->synchronize());
    std::printf(
        "%s, mapping then copying each tensor: %.2f GB/s\n",
        path.filename().c_str(),
        gigabytesPerSecond(byteSize, std::chrono::steady_clock::now() - start));
  }
}

/// The measurement this load rests on: reading a checkpoint onto the device
/// while the reads run, against mapping it and copying each tensor after.
TEST(SafeTensorDeviceLoad, Benchmark) {
  auto context = cudaContext();
  if (!context)
    GTEST_SKIP() << "no CUDA device";
  auto host = cpuContext();

  auto measure = [&](const char *name,
                     std::vector<std::pair<std::string, size_t>> tensors) {
    ScratchCheckpoint checkpoint("safe-tensor-device-load-bench.safetensors",
                                 tensors);
    size_t byteSize = 0;
    for (const auto &[_name, tensorByteSize] : tensors)
      byteSize += tensorByteSize;

    {
      const auto start = std::chrono::steady_clock::now();
      auto fileOr = SafeTensor::get(checkpoint.path, context);
      ASSERT_FALSE(fileOr.isError());
      SafeTensor file = fileOr.takeValue();
      ASSERT_TRUE(file.isDeviceResident());
      std::printf("%s, read onto the device: %.2f GB/s\n", name,
                  gigabytesPerSecond(byteSize,
                                     std::chrono::steady_clock::now() - start));
    }

    {
      const auto start = std::chrono::steady_clock::now();
      auto fileOr = SafeTensor::get(checkpoint.path, host);
      ASSERT_FALSE(fileOr.isError());
      SafeTensor file = fileOr.takeValue();
      for (const auto &[_name, info] : file.getTensorInfo()) {
        auto deviceOr = context->enqueueCreateBuffer(info.getSizeInBytes());
        ASSERT_FALSE(deviceOr.isError());
        M::Driver::DeviceBufferRef staging = file.getTensorMemory(info);
        ASSERT_FALSE(context->enqueueCopyToDevice(*deviceOr.takeValue(),
                                                  staging->ptr()));
      }
      ASSERT_FALSE(context->synchronize());
      std::printf("%s, mapping then copying each tensor: %.2f GB/s\n", name,
                  gigabytesPerSecond(byteSize,
                                     std::chrono::steady_clock::now() - start));
    }
  };

  // Small enough for a shared executor's device memory pool, and split to
  // separate the many-small-tensors regime from the few-large ones.
  constexpr size_t kMiBytes = 1ULL << 20;
  std::vector<std::pair<std::string, size_t>> manySmall;
  for (size_t i = 0; i < 16; ++i)
    manySmall.emplace_back("tensor." + std::to_string(i), 4 * kMiBytes);
  measure("16 x 4 MiB", manySmall);
  measure("1 x 64 MiB", {{"tensor.0", 64 * kMiBytes}});
}
