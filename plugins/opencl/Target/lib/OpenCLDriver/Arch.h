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
// The devices this plugin can name. The device count, `M_driver_device_get`
// and the `arch` and `name` properties all read the one list here, so they
// cannot disagree.
//
//===----------------------------------------------------------------------===//

#ifndef PLUGINS_OPENCL_TARGET_LIB_OPENCLDRIVER_ARCH_H
#define PLUGINS_OPENCL_TARGET_LIB_OPENCLDRIVER_ARCH_H

#include "Usm.h"

#include <CL/cl.h>

#include <atomic>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

struct SupportedDevice {
  cl_device_id device;
  cl_platform_id platform;
  /// A Mojo target arch from `max/mojo/max/_plugin/opencl/targets.mojo`.
  std::string arch;
  /// `CL_DEVICE_NAME`.
  std::string name;
  /// Device bytes this plugin holds live on the device, summed over every
  /// driver instance in the process. On the heap so the entry stays movable
  /// while the list is built.
  std::unique_ptr<std::atomic<uint64_t>> liveBytes =
      std::make_unique<std::atomic<uint64_t>>(0);
  /// Empty when the device cannot allocate USM, which makes every
  /// allocation return M_DRIVER_STATUS_UNSUPPORTED.
  std::optional<UsmApi> usm;
};

/// Returns the process-wide list, enumerated on the first call. Empty when no
/// OpenCL runtime loaded or it reports no device this plugin can name.
const std::vector<SupportedDevice> &supportedDevices();

#endif // PLUGINS_OPENCL_TARGET_LIB_OPENCLDRIVER_ARCH_H
