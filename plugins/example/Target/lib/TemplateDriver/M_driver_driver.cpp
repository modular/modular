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
// Driver lifecycle entry points, mirroring `HAL/M_driver_driver.h`. Each
// `M_driver_*.h` header in the HAL gets one implementation file, so a
// contributor can find an entry point by the header that declares it.
//
//===----------------------------------------------------------------------===//

#include "HAL/M_driver_driver.h"

#include "Driver.h"

#include <cstring>

M_driver_status_t M_driver_create(M_driver_version *version,
                                  M_driver_driver_t *driver) {
  if (version == nullptr || driver == nullptr)
    return M_DRIVER_STATUS_INVALID_ARG;

  // The overwrite is unconditional, and must happen before the compatibility
  // check returns: reporting the version actually implemented is how the
  // Modular stack learns *which* version it failed to match.
  const uint32_t requestedMajor = version->major;
  version->major = M_DRIVER_INTERFACE_VERSION_MAJOR;
  version->minor = M_DRIVER_INTERFACE_VERSION_MINOR;
  version->patch = M_DRIVER_INTERFACE_VERSION_PATCH;

  // Only a major-version mismatch is incompatible. A differing minor version
  // must still succeed.
  if (requestedMajor != M_DRIVER_INTERFACE_VERSION_MAJOR)
    return M_DRIVER_STATUS_INCOMPATIBLE_VERSION;

  return M_driver_driver::create(driver);
}

M_driver_status_t M_driver_destroy(M_driver_driver_t driver) {
  if (driver == nullptr)
    return M_DRIVER_STATUS_BAD_DRIVER;
  return M_driver_driver::destroy(driver);
}

M_driver_status_t M_driver_property([[maybe_unused]] M_driver_driver_t driver,
                                    const char *property_name, void *value) {
  if (property_name == nullptr || value == nullptr)
    return M_DRIVER_STATUS_INVALID_ARG;

  if (std::strcmp(property_name, M_DRIVER_PROPERTY_API) == 0) {
    // The HAL never reads this. It matches the `name@` prefix of the
    // `MODULAR_DRIVER_PLUGINS` entry instead (`_driver_satisfies_api` in
    // `max/mojo/max/_driver/max_license/device_context_hal/device_context_hal.mojo`).
    // By convention the two agree, and the shared conformance suite reads this
    // one. That name must equal `GPUInfo.api` in
    // `max/mojo/max/_plugin/template_accel/targets.mojo`, and must not be
    // `"cpu"` or the `"gpu"` wildcard.
    *static_cast<const char **>(value) = "template";
    return M_DRIVER_STATUS_SUCCESS;
  }

  if (std::strcmp(property_name, M_DRIVER_PROPERTY_VERSION) == 0) {
    auto *version = static_cast<M_driver_version *>(value);
    version->major = M_DRIVER_INTERFACE_VERSION_MAJOR;
    version->minor = M_DRIVER_INTERFACE_VERSION_MINOR;
    version->patch = M_DRIVER_INTERFACE_VERSION_PATCH;
    return M_DRIVER_STATUS_SUCCESS;
  }

  return M_DRIVER_STATUS_UNKNOWN_PROPERTY_NAME;
}
