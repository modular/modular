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
// A device-to-device batch through the driver C API, from a device that the
// stream's device cannot access, takes the plugin's inter-device copy for each
// such piece, and its other pieces stay in the batch. The mock plugin reports
// no device pair as accessible and counts the calls to the entry point a test
// names.
//
//===----------------------------------------------------------------------===//

#include "CAPITestHelpers.h"
#include "MLRT/Driver/CAPI/DriverCAPI.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/StringRef.h"

#include "gtest/gtest.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <dlfcn.h>
#include <string>
#include <vector>

using namespace capi_test;

namespace {

constexpr uint64_t kSize = 64;

/// Resolves the test-only export `name` out of the mock plugin, which
/// MODULAR_DRIVER_PLUGINS names as "Mock@<path>".
void *mockExport(const char *name) {
  const char *spec = std::getenv("MODULAR_DRIVER_PLUGINS");
  EXPECT_NE(spec, nullptr);
  if (spec == nullptr)
    return nullptr;
  std::string path = llvm::StringRef(spec).split('@').second.str();
  void *plugin = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
  EXPECT_NE(plugin, nullptr) << dlerror();
  if (plugin == nullptr)
    return nullptr;
  void *symbol = dlsym(plugin, name);
  EXPECT_NE(symbol, nullptr) << dlerror();
  return symbol;
}

/// A batch piece. The stream runs on device 1, so a source on device 0 is a
/// peer the mock reports as inaccessible.
struct Piece {
  int srcDevice;
  uint64_t from, to, size;
};

/// Each device's source buffer holds its own pattern.
std::vector<uint8_t> pattern(int device) {
  std::vector<uint8_t> bytes(kSize);
  for (uint64_t i = 0; i < kSize; ++i)
    bytes[i] = static_cast<uint8_t>(i + 100 * device);
  return bytes;
}

/// Copies `pieces` with one `M_DriverCopyBufferBatch` on a stream of device 1
/// into a zeroed buffer on device 1, and expects `interDeviceCopies` calls to
/// the plugin's inter-device copy and every piece's bytes in place.
void expectBatch(llvm::ArrayRef<Piece> pieces, int64_t interDeviceCopies) {
  auto countCalls = reinterpret_cast<void (*)(const char *)>(
      mockExport("M_driver_mock_count_calls"));
  auto callCount =
      reinterpret_cast<int64_t (*)()>(mockExport("M_driver_mock_call_count"));
  ASSERT_NE(countCalls, nullptr);
  ASSERT_NE(callCount, nullptr);

  DeviceHandle devices[2];
  for (int d = 0; d < 2; ++d)
    ASSERT_EQ(M_DriverAcceleratorDeviceCreate(d, devices[d].receive()),
              M_DRIVER_OK)
        << lastError();
  bool canAccess = true;
  ASSERT_EQ(
      M_DriverDeviceCanAccess(devices[1].get(), devices[0].get(), &canAccess),
      M_DRIVER_OK)
      << lastError();
  ASSERT_FALSE(canAccess);

  BufferHandle sources[2];
  for (int d = 0; d < 2; ++d) {
    ASSERT_EQ(M_DriverBufferAllocate(devices[d].get(), kSize,
                                     /*pinned_host=*/false,
                                     sources[d].receive()),
              M_DRIVER_OK)
        << lastError();
    StreamHandle filler;
    ASSERT_EQ(M_DriverStreamCreate(devices[d].get(), filler.receive()),
              M_DRIVER_OK)
        << lastError();
    std::vector<uint8_t> bytes = pattern(d);
    ASSERT_EQ(M_DriverCopyHostToBuffer(filler.get(), view(sources[d], 0, kSize),
                                       bytes.data()),
              M_DRIVER_OK)
        << lastError();
    ASSERT_EQ(M_DriverStreamSynchronize(filler.get()), M_DRIVER_OK)
        << lastError();
  }

  BufferHandle destination;
  ASSERT_EQ(M_DriverBufferAllocate(devices[1].get(), kSize,
                                   /*pinned_host=*/false,
                                   destination.receive()),
            M_DRIVER_OK)
      << lastError();
  StreamHandle copier;
  ASSERT_EQ(M_DriverStreamCreate(devices[1].get(), copier.receive()),
            M_DRIVER_OK)
      << lastError();
  ASSERT_EQ(M_DriverFillBuffer(copier.get(), view(destination, 0, kSize), 0),
            M_DRIVER_OK)
      << lastError();

  std::vector<M_DriverBufferView> dsts;
  std::vector<M_DriverBufferView> srcs;
  std::vector<uint8_t> expected(kSize, 0);
  for (const Piece &piece : pieces) {
    dsts.push_back(view(destination, piece.to, piece.size));
    srcs.push_back(view(sources[piece.srcDevice], piece.from, piece.size));
    std::vector<uint8_t> bytes = pattern(piece.srcDevice);
    std::copy_n(bytes.begin() + piece.from, piece.size,
                expected.begin() + piece.to);
  }
  countCalls("M_driver_queue_copy_inter_device");
  ASSERT_EQ(M_DriverCopyBufferBatch(copier.get(), dsts.data(), srcs.data(),
                                    pieces.size()),
            M_DRIVER_OK)
      << lastError();
  EXPECT_EQ(callCount(), interDeviceCopies)
      << "each piece from device 0, and only those, must take the "
         "inter-device copy";
  countCalls(nullptr);

  std::vector<uint8_t> landed(kSize);
  ASSERT_EQ(M_DriverCopyBufferToHost(copier.get(), landed.data(),
                                     view(destination, 0, kSize)),
            M_DRIVER_OK)
      << lastError();
  ASSERT_EQ(M_DriverStreamSynchronize(copier.get()), M_DRIVER_OK)
      << lastError();
  EXPECT_EQ(landed, expected);
}

} // namespace

TEST(HALCAPIPeerBatchTest, BatchFromAnInaccessiblePeerTakesThePeerCopy) {
  expectBatch({{0, 8, 40, 16}, {0, 32, 0, 24}}, /*interDeviceCopies=*/2);
}

TEST(HALCAPIPeerBatchTest, MixedBatchKeepsTheSameDevicePieceInTheBatch) {
  expectBatch({{1, 0, 0, 16}, {0, 16, 32, 24}}, /*interDeviceCopies=*/1);
}

TEST(HALCAPIPeerBatchTest, MixedBatchWithThePeerPieceFirst) {
  expectBatch({{0, 16, 32, 24}, {1, 0, 0, 16}}, /*interDeviceCopies=*/1);
}
