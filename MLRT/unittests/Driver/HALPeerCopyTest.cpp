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
// A device-to-device copy through the HAL DeviceContext takes the plugin's
// inter-device copy when the buffers are on two devices, and its intra-device
// copy when they share one. The mock plugin blocks the entry point that
// MOCK_STALL_CALL names on an armed thread, so a copy that took the stall
// reached that entry.
//
//===----------------------------------------------------------------------===//

#include "MLRT/Driver/DeviceContext/HALDeviceContext.h"

#include "ScopedEnvVar.h"
#include "Support/ErrorOr.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/StringRef.h"

#include "gtest/gtest.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <dlfcn.h>
#include <numeric>
#include <string>
#include <vector>

using M::ErrorOr;
using M::ErrorOrSuccess;
using M::Driver::Device;
using M::Driver::DeviceBuffer;
using M::Driver::DeviceBufferRef;
using M::Driver::DeviceContext;
using M::Driver::DeviceContextRef;

namespace {

constexpr size_t kSize = 64;
constexpr size_t kOffset = 16;
constexpr size_t kLength = 32;
constexpr int64_t kStallMs = 100;

DeviceContextRef createContext(int id) {
  ErrorOr<DeviceContextRef> ctx = DeviceContext::create(Device::gpuAPI, id);
  EXPECT_FALSE(ctx.isError()) << ctx.getError();
  return ctx.takeValue();
}

/// The bytes 0, 1, ..., kSize - 1.
std::vector<uint8_t> pattern() {
  std::vector<uint8_t> bytes(kSize);
  std::iota(bytes.begin(), bytes.end(), 0);
  return bytes;
}

/// A buffer on `ctx` holding `bytes`.
DeviceBufferRef createBuffer(DeviceContext &ctx,
                             const std::vector<uint8_t> &bytes) {
  ErrorOr<DeviceBufferRef> buf = ctx.enqueueCreateBuffer(bytes.size());
  EXPECT_FALSE(buf.isError()) << buf.getError();
  ErrorOrSuccess copied = ctx.enqueueCopyToDevice(**buf, bytes.data());
  EXPECT_FALSE(copied.isError()) << copied.getError();
  return buf.takeValue();
}

std::vector<uint8_t> readBack(DeviceBuffer &buf) {
  std::vector<uint8_t> bytes(buf.byteSize());
  DeviceContext &ctx = buf.context();
  ErrorOrSuccess copied = ctx.enqueueCopyFromDevice(bytes.data(), buf);
  EXPECT_FALSE(copied.isError()) << copied.getError();
  ErrorOrSuccess synced = ctx.synchronize();
  EXPECT_FALSE(synced.isError()) << synced.getError();
  return bytes;
}

/// Makes this thread's next call to MOCK_STALL_CALL block.
void armStall() {
  // MODULAR_DRIVER_PLUGINS is "Mock@<path>".
  const char *spec = std::getenv("MODULAR_DRIVER_PLUGINS");
  ASSERT_NE(spec, nullptr);
  std::string path = llvm::StringRef(spec).split('@').second.str();
  void *plugin = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
  ASSERT_NE(plugin, nullptr) << dlerror();
  auto arm =
      reinterpret_cast<void (*)()>(dlsym(plugin, "M_driver_mock_arm_stall"));
  ASSERT_NE(arm, nullptr) << dlerror();
  arm();
}

/// Expects `copy` to succeed through the plugin's `entryPoint`.
void expectCopyReaches(const char *entryPoint,
                       llvm::function_ref<ErrorOrSuccess()> copy) {
  ScopedEnvVar call("MOCK_STALL_CALL", entryPoint);
  ScopedEnvVar stall("MOCK_STALL_MS", std::to_string(kStallMs));
  ASSERT_NO_FATAL_FAILURE(armStall());
  auto start = std::chrono::steady_clock::now();
  ErrorOrSuccess copied = copy();
  auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
      std::chrono::steady_clock::now() - start);
  ASSERT_FALSE(copied.isError()) << copied.getError();
  EXPECT_GE(elapsed.count(), kStallMs)
      << "the copy never reached " << entryPoint;
}

} // namespace

TEST(HALPeerCopyTest, PeerCopyTakesTheInterDeviceCopy) {
  DeviceContextRef ctx0 = createContext(0);
  DeviceContextRef ctx1 = createContext(1);
  DeviceBufferRef src = createBuffer(*ctx0, pattern());
  DeviceBufferRef dst = createBuffer(*ctx1, std::vector<uint8_t>(kSize));

  ASSERT_NO_FATAL_FAILURE(expectCopyReaches("M_driver_queue_copy_inter_device",
                                            [&] { return src->copyTo(*dst); }));
  EXPECT_EQ(readBack(*dst), pattern());
}

TEST(HALPeerCopyTest, PeerCopyFromASourceOffset) {
  DeviceContextRef ctx0 = createContext(0);
  DeviceContextRef ctx1 = createContext(1);
  DeviceBufferRef src = createBuffer(*ctx0, pattern());
  DeviceBufferRef dst = createBuffer(*ctx1, std::vector<uint8_t>(kLength));

  ASSERT_NO_FATAL_FAILURE(
      expectCopyReaches("M_driver_queue_copy_inter_device",
                        [&] { return src->copyTo(*dst, kOffset, kLength); }));
  std::vector<uint8_t> expected = pattern();
  EXPECT_EQ(readBack(*dst),
            std::vector<uint8_t>(expected.begin() + kOffset,
                                 expected.begin() + kOffset + kLength));
}

// A batch of sub-buffer pairs.
TEST(HALPeerCopyTest, PeerBatchCopyBetweenSubBuffers) {
  DeviceContextRef ctx0 = createContext(0);
  DeviceContextRef ctx1 = createContext(1);
  DeviceBufferRef src = createBuffer(*ctx0, pattern());
  DeviceBufferRef dst = createBuffer(*ctx1, std::vector<uint8_t>(kSize));
  ErrorOr<DeviceBufferRef> srcView = src->createSubBuffer(kOffset, kLength);
  ASSERT_FALSE(srcView.isError()) << srcView.getError();
  ErrorOr<DeviceBufferRef> dstView =
      dst->createSubBuffer(kSize - kLength, kLength);
  ASSERT_FALSE(dstView.isError()) << dstView.getError();

  DeviceBuffer *dsts[] = {dstView->getPointer()};
  DeviceBuffer *srcs[] = {srcView->getPointer()};
  ASSERT_NO_FATAL_FAILURE(
      expectCopyReaches("M_driver_queue_copy_inter_device",
                        [&] { return ctx1->enqueueBatchCopy(dsts, srcs); }));
  std::vector<uint8_t> source = pattern();
  std::vector<uint8_t> expected(kSize);
  std::copy_n(source.begin() + kOffset, kLength,
              expected.begin() + (kSize - kLength));
  EXPECT_EQ(readBack(*dst), expected);
}

TEST(HALPeerCopyTest, SameDeviceCopyTakesTheIntraDeviceCopy) {
  DeviceContextRef ctx = createContext(0);
  DeviceBufferRef src = createBuffer(*ctx, pattern());
  DeviceBufferRef dst = createBuffer(*ctx, std::vector<uint8_t>(kLength));

  ASSERT_NO_FATAL_FAILURE(
      expectCopyReaches("M_driver_queue_copy_intra_device",
                        [&] { return src->copyTo(*dst, kOffset, kLength); }));
  std::vector<uint8_t> expected = pattern();
  EXPECT_EQ(readBack(*dst),
            std::vector<uint8_t>(expected.begin() + kOffset,
                                 expected.begin() + kOffset + kLength));
}
