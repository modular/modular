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

#include "Fixture.h"

#include <utility>

TEST_F(DriverPluginDeviceTest, CanAccessPeerMatchesPeerProperties) {
  if (devices.size() < 2)
    GTEST_SKIP() << "peer properties require at least two devices";
  ASSERT_TRUE(peer_access_group.present());

  for (auto [from, to] : {std::pair{0, 1}, std::pair{1, 0}}) {
    int64_t access = -1, atomics = -1;
    ASSERT_SUCCESS(device_peer_property(
        devices[from], devices[to], M_DRIVER_PEER_PROPERTY_ACCESS, &access));
    ASSERT_SUCCESS(device_peer_property(devices[from], devices[to],
                                        M_DRIVER_PEER_PROPERTY_NATIVE_ATOMICS,
                                        &atomics));
    bool canAccess = false;
    ASSERT_SUCCESS(
        device_can_access_peer(devices[from], devices[to], &canAccess));
    EXPECT_EQ(canAccess, access == 1 && atomics == 1)
        << "access=" << access << " native_atomics=" << atomics;
  }
}
