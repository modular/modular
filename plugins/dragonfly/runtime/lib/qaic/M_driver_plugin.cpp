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

// Minimal M_driver_* plugin registration symbols.
// Implements only the 9 functions required by
// Target/lib/DriverPlugin/setup_driver_functions.inc so that the
// monorepo plugin loader can dlopen this .so and register "qaic" as a known
// API.

#include "qaic/QAICCompilationDevice.h"
#include "qaic/QAICDeviceContext.h"

#include "llvm/ADT/StringRef.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>

// Minimal ABI types/constants from SDK/include/HAL/M_driver_common.h.
// Avoids a dep on @@//SDK:HAL from runtime_impl.
#define M_DRIVER_API_EXPORT __attribute__((visibility("default")))
using M_driver_status_t = int64_t;
#define M_DRIVER_STATUS_SUCCESS ((M_driver_status_t)(0))
#define M_DRIVER_STATUS_INCOMPATIBLE_VERSION ((M_driver_status_t)(-1))
#define M_DRIVER_STATUS_UNKNOWN_ERROR ((M_driver_status_t)(-2))
#define M_DRIVER_STATUS_ARGUMENT_OUT_OF_RANGE ((M_driver_status_t)(-3))
#define M_DRIVER_STATUS_UNKNOWN_PROPERTY_NAME ((M_driver_status_t)(-4))
#define M_DRIVER_STATUS_NO_DEVICES ((M_driver_status_t)(-5))
#define M_DRIVER_STATUS_BAD_DEVICE ((M_driver_status_t)(-6))
#define M_DRIVER_STATUS_OUT_OF_MEMORY ((M_driver_status_t)(-12))
#define M_DRIVER_STATUS_INVALID_ARG ((M_driver_status_t)(-13))
#define M_DRIVER_STATUS_UNIMPLEMENTED ((M_driver_status_t)(-20))
static constexpr uint32_t M_DRIVER_INTERFACE_VERSION_MAJOR = 0u;
static constexpr uint32_t M_DRIVER_INTERFACE_VERSION_MINOR = 1u;
static constexpr uint32_t M_DRIVER_INTERFACE_VERSION_PATCH = 0u;
struct M_driver_version {
  uint32_t major, minor, patch;
};

// ---------------------------------------------------------------------------
// Internal driver struct (opaque to callers)
// ---------------------------------------------------------------------------

struct M_driver_driver {
  uint32_t num_devices;
  int32_t device_ids[256];
};
using M_driver_driver_t = M_driver_driver *;

// ---------------------------------------------------------------------------
// M_driver_status_message
// ---------------------------------------------------------------------------

static const char *kStatusMessages[] = {
    /*0*/ "Success",
    /*1*/ "Incompatible version",
    /*2*/ "Unknown error",
    /*3*/ "Argument out of range",
    /*4*/ "Unknown property name",
    /*5*/ "No devices",
    /*6*/ "Bad device",
    /*7*/ "Bad context",
    /*8*/ "Bad memory",
    /*9*/ "Out of memory",
    /*10*/ "Invalid argument",
};
static constexpr int kNumErrors = 11;

extern "C" M_DRIVER_API_EXPORT M_driver_status_t
M_driver_status_message(M_driver_status_t status, char *message_buffer,
                        int64_t message_buffer_size) {
  if (message_buffer_size <= 0)
    return M_DRIVER_STATUS_ARGUMENT_OUT_OF_RANGE;
  int64_t idx = -status;
  if (idx < 0 || idx >= kNumErrors)
    return M_DRIVER_STATUS_ARGUMENT_OUT_OF_RANGE;
  snprintf(message_buffer, (size_t)message_buffer_size, "%s",
           kStatusMessages[idx]);
  return M_DRIVER_STATUS_SUCCESS;
}

// ---------------------------------------------------------------------------
// M_driver_create / destroy / property
// ---------------------------------------------------------------------------

extern "C" M_DRIVER_API_EXPORT M_driver_status_t
M_driver_create(M_driver_version *version, M_driver_driver_t *driver) {
  if (!version || !driver)
    return M_DRIVER_STATUS_INVALID_ARG;
  uint32_t const hostMajor = version->major;
  version->major = M_DRIVER_INTERFACE_VERSION_MAJOR;
  version->minor = M_DRIVER_INTERFACE_VERSION_MINOR;
  version->patch = M_DRIVER_INTERFACE_VERSION_PATCH;
  if (hostMajor != M_DRIVER_INTERFACE_VERSION_MAJOR)
    return M_DRIVER_STATUS_INCOMPATIBLE_VERSION;

  auto *d = static_cast<M_driver_driver *>(calloc(1, sizeof(M_driver_driver)));
  if (!d)
    return M_DRIVER_STATUS_OUT_OF_MEMORY;

  // Enumerate visible devices (QAIC_VISIBLE_DEVICES honored by the SDK).
  // NO_DEVICES is non-fatal (plugin still valid for AOT).
  auto idsOr = M::Driver::QAICDevice::getVisibleDeviceIds();
  if (!idsOr.isError()) {
    auto &ids = idsOr.get();
    uint32_t numDevices =
        static_cast<uint32_t>(std::min(ids.size(), static_cast<size_t>(256)));
    d->num_devices = numDevices;
    for (uint32_t i = 0; i < numDevices; ++i)
      d->device_ids[i] = ids[i];
  }

  *driver = d;
  return M_DRIVER_STATUS_SUCCESS;
}

extern "C" M_DRIVER_API_EXPORT M_driver_status_t
M_driver_destroy(M_driver_driver_t driver) {
  free(driver);
  return M_DRIVER_STATUS_SUCCESS;
}

extern "C" M_DRIVER_API_EXPORT M_driver_status_t M_driver_property(
    M_driver_driver_t /*handle*/, const char *property_name, void *value) {
  if (!property_name || !value)
    return M_DRIVER_STATUS_INVALID_ARG;
  if (strcmp(property_name, "api") == 0)
    *(const char **)value = "qaic";
  else if (strcmp(property_name, "name") == 0)
    *(const char **)value = "QAIC";
  else if (strcmp(property_name, "family") == 0)
    *(const char **)value = "Dragonfly";
  else if (strcmp(property_name, "version") == 0)
    *(const char **)value = "0.0.0";
  else if (strcmp(property_name, "mojo_target") == 0)
    *(const char **)value =
        "qaic_max._qaic_target_info.default_qaic_accelerator";
  else
    return M_DRIVER_STATUS_UNKNOWN_PROPERTY_NAME;
  return M_DRIVER_STATUS_SUCCESS;
}

// ---------------------------------------------------------------------------
// M_driver_device_count
// ---------------------------------------------------------------------------

extern "C" M_DRIVER_API_EXPORT M_driver_status_t
M_driver_device_count(M_driver_driver_t driver, int64_t *count) {
  if (!driver || !count)
    return M_DRIVER_STATUS_INVALID_ARG;
  *count = driver->num_devices;
  return M_DRIVER_STATUS_SUCCESS;
}

// ---------------------------------------------------------------------------
// M_driver_device_get_native / arch / compilation device
// ---------------------------------------------------------------------------

extern "C" M_DRIVER_API_EXPORT M_driver_status_t M_driver_device_get_native(
    int64_t device_id, void **native_device, int64_t /*device_memory_limit*/) {
  auto deviceOr = M::Driver::QAICDevice::get(device_id);
  if (deviceOr.isError())
    return M_DRIVER_STATUS_BAD_DEVICE;
  *native_device =
      const_cast<void *>(static_cast<const void *>(&deviceOr.get()));
  return M_DRIVER_STATUS_SUCCESS;
}

extern "C" M_DRIVER_API_EXPORT M_driver_status_t
M_driver_device_arch_name_primary(const char **arch_name) {
  auto archOr = M::Driver::QAICDevice::getArchNamePrimary();
  if (archOr.isError())
    return M_DRIVER_STATUS_UNKNOWN_ERROR;
  static std::string archStr;
  archStr = archOr.takeValue();
  *arch_name = archStr.c_str();
  return M_DRIVER_STATUS_SUCCESS;
}

extern "C" M_DRIVER_API_EXPORT M_driver_status_t
M_driver_create_compilation_device(const char *arch, void **device_ptr) {
  if (!device_ptr)
    return M_DRIVER_STATUS_INVALID_ARG;
  auto deviceOr = M::Driver::QAICCompilationDevice::create(
      arch ? llvm::StringRef(arch) : llvm::StringRef());
  if (deviceOr.isError())
    return M_DRIVER_STATUS_UNKNOWN_ERROR;
  // Ownership passes to the caller, which hands it to a `unique_ptr` and
  // returns it here through `destroy_compilation_device`.
  *device_ptr = deviceOr.takeValue().release();
  return M_DRIVER_STATUS_SUCCESS;
}

extern "C" M_DRIVER_API_EXPORT M_driver_status_t
M_driver_destroy_compilation_device(void *device_ptr) {
  delete static_cast<M::Driver::QAICCompilationDevice *>(device_ptr);
  return M_DRIVER_STATUS_SUCCESS;
}
