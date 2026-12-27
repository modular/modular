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

#include "HAL/M_driver_device.h"

#include "Device.h"

#include "QAICHardware.h"

#include <cstdint>
#include <cstring>
#include <string>

DriverResult<M_driver_device_t> M_driver_device::create(M_driver_driver &drv,
                                                        int64_t deviceId) {
  auto qidOr = drv.qidAt(deviceId);
  if (!qidOr)
    return tl::unexpected(qidOr.error());

  QDevInfo devInfo = {};
  if (drv.qaic().qaicGetDeviceInfo(*qidOr, &devInfo) != QS_SUCCESS)
    return tl::unexpected(M_DRIVER_STATUS_BAD_DEVICE);

  uint8_t nspTotal = devInfo.devData.resourceInfo.nspTotal;
  uint32_t hwVersion = devInfo.devData.hwVersion;
  return new M_driver_device(drv, static_cast<int>(deviceId), *qidOr, nspTotal,
                             qaicArchName(hwVersion, nspTotal),
                             qaicSupportsHsv39(hwVersion));
}

M_driver_status_t M_driver_device::property(const char *propertyName,
                                            void *value) {
  if (propertyName == nullptr || value == nullptr)
    return M_DRIVER_STATUS_INVALID_ARG;

  if (std::strcmp(propertyName, M_DRIVER_DEVICE_PROPERTY_NAME) == 0) {
    std::string name = "dragonfly" + std::to_string(static_cast<int>(qaicId()));
    auto *buf = static_cast<char *>(value);
    std::strncpy(buf, name.c_str(), M_DRIVER_DEVICE_PROPERTY_MAX_LEN - 1);
    // if overflowed, make sure to safely nul term
    buf[M_DRIVER_DEVICE_PROPERTY_MAX_LEN - 1] = '\0';
    return M_DRIVER_STATUS_SUCCESS;
  }

  if (std::strcmp(propertyName, M_DRIVER_DEVICE_PROPERTY_ARCH) == 0) {
    // `arch` is null because `qaicArchName` didn't recognize this part's
    // hardware version and NSP count, not because the plugin lacks `arch`. The
    // status can't carry the values it saw, so the caller sees "Unsupported".
    if (arch == nullptr)
      return M_DRIVER_STATUS_UNSUPPORTED;
    auto *buf = static_cast<char *>(value);
    std::strncpy(buf, arch, M_DRIVER_DEVICE_PROPERTY_MAX_LEN - 1);
    buf[M_DRIVER_DEVICE_PROPERTY_MAX_LEN - 1] = '\0';
    return M_DRIVER_STATUS_SUCCESS;
  }

  if (std::strcmp(propertyName, M_DRIVER_DEVICE_PROPERTY_MAX_ALLOCATION_SIZE) ==
      0) {
    uint64_t free = 0;
    uint64_t total = 0;
    if (M_driver_status_t status = memoryInfo(&free, &total);
        status != M_DRIVER_STATUS_SUCCESS)
      return status;
    *static_cast<uint64_t *>(value) = qaicMaxSingleAllocationSize(total);
    return M_DRIVER_STATUS_SUCCESS;
  }

  if (std::strcmp(propertyName, M_DRIVER_DEVICE_PROPERTY_HOST_UNIFIED) == 0) {
    *static_cast<int64_t *>(value) = 0;
    return M_DRIVER_STATUS_SUCCESS;
  }

  // Loading leaves a model's weights and programs in DDR, so what is free
  // afterwards is what a KV cache can share. The runtime allocates each buffer
  // from this plugin, with no memory manager for warmups to measure.
  if (std::strcmp(propertyName,
                  M_DRIVER_DEVICE_PROPERTY_BUDGETS_FROM_FREE_MEMORY) == 0) {
    *static_cast<int64_t *>(value) = 1;
    return M_DRIVER_STATUS_SUCCESS;
  }

  // The SDK runs only one stream per device, so each queue would need its own
  // and a second one would never execute.
  if (std::strcmp(propertyName,
                  M_DRIVER_DEVICE_PROPERTY_MAX_QUEUES_PER_CONTEXT) == 0) {
    *static_cast<int64_t *>(value) = 1;
    return M_DRIVER_STATUS_SUCCESS;
  }

  // A device runs one context at a time.
  if (std::strcmp(propertyName,
                  M_DRIVER_DEVICE_PROPERTY_MAX_CONTEXTS_PER_DEVICE) == 0) {
    *static_cast<int64_t *>(value) = 1;
    return M_DRIVER_STATUS_SUCCESS;
  }

  return M_DRIVER_STATUS_UNKNOWN_PROPERTY_NAME;
}

M_driver_status_t M_driver_device::memoryInfo(uint64_t *free,
                                              uint64_t *total) const {
  QResourceInfo info = {};
  if (driver.qaic().qaicGetResourceInfo(qid, &info) != QS_SUCCESS)
    return M_DRIVER_STATUS_BAD_DEVICE;
  // QAIC reports DDR in KiB.
  *free = static_cast<uint64_t>(info.dramFree) * 1024;
  *total = static_cast<uint64_t>(info.dramTotal) * 1024;
  return M_DRIVER_STATUS_SUCCESS;
}

M_driver_status_t M_driver_device::destroy(M_driver_device_t device) {
  delete device;
  return M_DRIVER_STATUS_SUCCESS;
}
