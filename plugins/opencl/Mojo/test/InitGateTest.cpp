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

#include "InitGate.h"

#include "gtest/gtest.h"

namespace {

TEST(InitGateTest, FailedPinIsPermanentAndNeverRegisters) {
  M::KGEN::InitGate gate;
  int registrations = 0;
  auto reg = [&] { ++registrations; };
  EXPECT_FALSE(gate.initializeOnce([] { return false; }, reg));
  // A later call with a pin that would succeed still sees the first failure.
  EXPECT_FALSE(gate.initializeOnce([] { return true; }, reg));
  EXPECT_FALSE(gate.initializeOnce([] { return true; }, reg));
  EXPECT_EQ(registrations, 0);
}

TEST(InitGateTest, SuccessfulPinRegistersExactlyOnce) {
  M::KGEN::InitGate gate;
  int pins = 0;
  int registrations = 0;
  auto pin = [&] {
    ++pins;
    return true;
  };
  auto reg = [&] { ++registrations; };
  EXPECT_TRUE(gate.initializeOnce(pin, reg));
  EXPECT_TRUE(gate.initializeOnce(pin, reg));
  EXPECT_TRUE(gate.initializeOnce(pin, reg));
  EXPECT_EQ(pins, 1);
  EXPECT_EQ(registrations, 1);
}

} // namespace
