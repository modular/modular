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

#include "TestUtils.h"
#include "runtime/lib/qaic/QAICDeviceContext.h"

#include "gtest/gtest.h"

#include <chrono>
#include <cstdlib>
#include <thread>

namespace M::Driver {
namespace {

TEST(QAICExitTest, ExitsCleanlyAfterDeviceUse) {
  // Registered before the runtime loads, so it runs after runtime teardown.
  // Stalling there turns a rare race with runtime threads into a crash.
  std::atexit([] { std::this_thread::sleep_for(std::chrono::seconds(2)); });

  ErrorOr<int> numDevices = QAICDevice::numberOfGPUs();
  if (numDevices.isError() || numDevices.get() == 0)
    GTEST_SKIP() << "No QAIC devices available";

  auto deviceErr = QAICDevice::get(0);
  ASSERT_FALSE(deviceErr.isError()) << deviceErr.getError();
  QAICDevice &device = deviceErr.get();
  void *ptr = nullptr;
  EXPECT_NO_ERR(device.chunkAlloc(&ptr, 1024, /*isHost=*/false));
  EXPECT_NO_ERR(device.chunkFree(ptr, /*isHost=*/false));
}

} // namespace
} // namespace M::Driver
