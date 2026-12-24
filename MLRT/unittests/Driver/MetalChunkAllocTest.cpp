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
// Checks of the legacy Metal driver that compare addresses and launch no
// kernels, so they run in CI unlike MetalDeviceContextTest (GEX-3391).
//
//===----------------------------------------------------------------------===//

#include "MLRT/Driver/DeviceContext/DeviceContext.h"
#include "MLRT/lib/Driver/DeviceContext/Metal/MetalDeviceContext.h"

// Suppress warnings from metal-cpp headers
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wglobal-constructors"
#pragma clang diagnostic ignored "-Wdtor-name"
#pragma clang diagnostic ignored "-Wgnu-anonymous-struct"
#pragma clang diagnostic ignored "-Wnested-anon-types"
#pragma clang diagnostic ignored "-Wundef"

#include "Metal/Metal.hpp"

#pragma clang diagnostic pop

#include "TestUtils.h"
#include "gtest/gtest.h"

#include <cstdint>

namespace M::Driver {
namespace {

// Device chunks hand out the GPU address that kernels dereference, and host
// chunks the CPU address. The two differ on Apple GPUs.
TEST(MetalChunkAllocTest, ReturnsAddressForMode) {
  ErrorOr<DeviceRef> device = Device::create(Device::metalAPI);
  if (device.isError())
    GTEST_SKIP() << "Failed to create Metal device: " << device.getError();
  MetalDevice &metalDev = MetalDevice::cast(**device);

  void *devicePtr = nullptr;
  EXPECT_NO_ERR(
      metalDev.chunkAlloc(&devicePtr, /*byteSize=*/4096, /*isHost=*/false));
  MTL::Buffer *deviceBuf = metalDev.getTrackedBuffer(devicePtr);
  ASSERT_NE(deviceBuf, nullptr);
  EXPECT_EQ(reinterpret_cast<uint64_t>(devicePtr), deviceBuf->gpuAddress());
  EXPECT_NO_ERR(metalDev.chunkFree(devicePtr, /*isHost=*/false));

  void *hostPtr = nullptr;
  EXPECT_NO_ERR(
      metalDev.chunkAlloc(&hostPtr, /*byteSize=*/4096, /*isHost=*/true));
  MTL::Buffer *hostBuf = metalDev.getTrackedBuffer(hostPtr);
  ASSERT_NE(hostBuf, nullptr);
  EXPECT_EQ(hostPtr, hostBuf->contents());
  EXPECT_NO_ERR(metalDev.chunkFree(hostPtr, /*isHost=*/true));
}

} // namespace
} // namespace M::Driver
