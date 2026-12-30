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
// Unit cases for the compile-time device filter. A host with the B580 and
// the Intel CPU runtimes installed reports both devices; a build targets one
// arch, so it must expose that device and never the other. The entries are
// fake: no case calls the OpenCL runtime.
//
//===----------------------------------------------------------------------===//

#include "plugins/opencl/Target/lib/OpenCLDriver/DeviceFilter.h"

#include <gtest/gtest.h>

#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace {

SupportedDevice fakeDevice(std::string arch, std::string name) {
  SupportedDevice device;
  device.device = nullptr;
  device.platform = nullptr;
  device.arch = std::move(arch);
  device.name = std::move(name);
  return device;
}

// The order the ICD loader reports on the development host: the GPU platform
// first, then the CPU platform. PoCL is the third arch the plugin names.
std::vector<SupportedDevice> hostDevices() {
  std::vector<SupportedDevice> devices;
  devices.push_back(fakeDevice("bmg-g21", "Intel(R) Arc(TM) B580 Graphics"));
  devices.push_back(fakeDevice("cfl", "Intel(R) UHD Graphics 630"));
  devices.push_back(fakeDevice("intel-cpu", "Intel(R) Core(TM) i9-14900KS"));
  devices.push_back(fakeDevice("pocl-cpu", "cpu-haswell"));
  return devices;
}

std::vector<std::string> archs(const std::vector<SupportedDevice> &devices) {
  std::vector<std::string> result;
  for (const SupportedDevice &device : devices)
    result.push_back(device.arch);
  return result;
}

bool hasArch(const std::vector<SupportedDevice> &devices,
             std::string_view arch) {
  for (const SupportedDevice &device : devices)
    if (device.arch == arch)
      return true;
  return false;
}

TEST(DeviceFilterTest, GpuBuildSelectsOnlyTheGpu) {
  std::vector<SupportedDevice> kept = filterByArch(hostDevices(), "bmg-g21");
  ASSERT_EQ(kept.size(), 1u);
  EXPECT_EQ(kept[0].arch, "bmg-g21");
  EXPECT_EQ(kept[0].name, "Intel(R) Arc(TM) B580 Graphics");
}

TEST(DeviceFilterTest, CpuBuildSelectsOnlyTheCpu) {
  std::vector<SupportedDevice> kept = filterByArch(hostDevices(), "intel-cpu");
  ASSERT_EQ(kept.size(), 1u);
  EXPECT_EQ(kept[0].arch, "intel-cpu");
  EXPECT_EQ(kept[0].name, "Intel(R) Core(TM) i9-14900KS");
}

// The property the build configs rely on: whichever Intel device a build
// selects, the other one is not exposed.
TEST(DeviceFilterTest, GpuAndCpuAreNeverSelectedTogether) {
  for (std::string_view arch : {"bmg-g21", "cfl", "intel-cpu", "pocl-cpu"}) {
    std::vector<SupportedDevice> kept = filterByArch(hostDevices(), arch);
    EXPECT_FALSE(hasArch(kept, "bmg-g21") && hasArch(kept, "intel-cpu"))
        << "arch " << arch;
    for (const SupportedDevice &device : kept)
      EXPECT_EQ(device.arch, arch);
  }
}

TEST(DeviceFilterTest, EveryMatchingDeviceIsKeptInOrder) {
  std::vector<SupportedDevice> devices = hostDevices();
  devices.push_back(fakeDevice("intel-cpu", "second CPU"));
  std::vector<SupportedDevice> kept =
      filterByArch(std::move(devices), "intel-cpu");
  ASSERT_EQ(kept.size(), 2u);
  EXPECT_EQ(kept[0].name, "Intel(R) Core(TM) i9-14900KS");
  EXPECT_EQ(kept[1].name, "second CPU");
}

TEST(DeviceFilterTest, UnknownArchSelectsNothing) {
  EXPECT_TRUE(filterByArch(hostDevices(), "no-such-arch").empty());
}

TEST(DeviceFilterTest, NoArchKeepsEveryDevice) {
  std::vector<SupportedDevice> kept = filterByArch(hostDevices(), std::nullopt);
  EXPECT_EQ(archs(kept), (std::vector<std::string>{"bmg-g21", "cfl",
                                                   "intel-cpu", "pocl-cpu"}));
}

} // namespace
