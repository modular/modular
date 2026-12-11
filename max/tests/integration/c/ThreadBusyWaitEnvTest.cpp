//===----------------------------------------------------------------------===//
// Copyright (c) 2026, Modular Inc. All rights reserved.
//
// Licensed under the Apache License v2.0 with LLVM Exceptions:
// https://llvm.org/LICENSE.txt
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//===----------------------------------------------------------------------===//
//
// MODULAR_THREAD_BUSY_WAIT_US must reach every creator of the global CPU
// device; the BUILD target sets it to a non-default value.
//
//===----------------------------------------------------------------------===//

#include "AsyncRT/Runtime/CPUDevice.h"
#include "Utils.h"
#include "gtest/gtest.h"

using namespace M;

TEST(ThreadBusyWaitEnvTest, EnvVarReachesDefaultOptions) {
  EXPECT_EQ(AsyncRT::getDefaultThreadBusyWaitTime(), 777u);
  EXPECT_EQ(AsyncRT::CPUDeviceOptions().threadBusyWaitTime, 777u);
}

// The host device creates the global CPU device before the engine requests
// its options, so a busy-wait mismatch aborts in SetUp.
TEST_F(APITest, EngineAgreesWithHostDeviceOptions) {}
