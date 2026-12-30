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
// A plugin refusal reaches the driver C API's caller as a status, not as a
// process abort. The mock plugin refuses the entry point that MOCK_FAIL_CALL
// names.
//
//===----------------------------------------------------------------------===//

#include "CAPITestHelpers.h"
#include "MLRT/Driver/CAPI/DriverCAPI.h"
#include "ScopedEnvVar.h"

#include "gtest/gtest.h"

#include <cstdint>

using namespace capi_test;

TEST(HALCAPIBridgeErrorTest, RefusedWrapFailsACopyBetweenBuffers) {
  constexpr uint64_t kSize = 64;
  DeviceHandle device;
  ASSERT_EQ(M_DriverAcceleratorDeviceCreate(0, device.receive()), M_DRIVER_OK)
      << lastError();
  BufferHandle dst;
  BufferHandle src;
  for (BufferHandle *buffer : {&dst, &src})
    ASSERT_EQ(M_DriverBufferAllocate(device.get(), kSize,
                                     /*pinned_host=*/false, buffer->receive()),
              M_DRIVER_OK)
        << lastError();
  StreamHandle stream;
  ASSERT_EQ(M_DriverStreamCreate(device.get(), stream.receive()), M_DRIVER_OK)
      << lastError();

  ScopedEnvVar refusal("MOCK_FAIL_CALL", "M_driver_memory_wrap");
  EXPECT_EQ(M_DriverCopyBufferToBuffer(stream.get(), view(dst, 0, kSize),
                                       view(src, 0, kSize)),
            M_DRIVER_RUNTIME_ERROR)
      << lastError();
}
