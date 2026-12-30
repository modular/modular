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

#include "Arch.h"

#include "DeviceFilter.h"
#include "OpenCLApi.h"

#include <CL/cl_ext.h>

#include <optional>
#include <sstream>
#include <string_view>

static constexpr cl_uint kIntelVendorId = 0x8086;
/// PoCL's Khronos-assigned vendor id.
static constexpr cl_uint kPoCLVendorId = 0x10006;

static std::optional<std::string>
deviceString(const OpenCLApi &api, cl_device_id device, cl_device_info param) {
  size_t size = 0;
  if (api.clGetDeviceInfo(device, param, 0, nullptr, &size) != CL_SUCCESS ||
      size == 0)
    return std::nullopt;
  std::string value(size, '\0');
  if (api.clGetDeviceInfo(device, param, size, value.data(), nullptr) !=
      CL_SUCCESS)
    return std::nullopt;
  // The runtime counts the terminator in `size`, but a runtime that omits it
  // must not turn the trim into resize(npos).
  size_t end = value.find('\0');
  if (end != std::string::npos)
    value.resize(end);
  return value;
}

template <typename T>
static std::optional<T> deviceScalar(const OpenCLApi &api, cl_device_id device,
                                     cl_device_info param) {
  T value{};
  if (api.clGetDeviceInfo(device, param, sizeof(value), &value, nullptr) !=
      CL_SUCCESS)
    return std::nullopt;
  return value;
}

static bool hasExtension(const std::string &extensions, const char *name) {
  std::istringstream tokens(extensions);
  std::string token;
  while (tokens >> token)
    if (token == name)
      return true;
  return false;
}

/// The arch for a device, or nothing when the plugin cannot name it. There is
/// no family fallback: an arch picks a compile target, and a near miss
/// compiles kernels for the wrong device.
static std::optional<std::string> classify(const OpenCLApi &api,
                                           cl_device_id device) {
  std::optional<cl_uint> vendorId =
      deviceScalar<cl_uint>(api, device, CL_DEVICE_VENDOR_ID);
  if (!vendorId)
    return std::nullopt;

  if (*vendorId == kPoCLVendorId)
    return "pocl-cpu";

  if (*vendorId == kIntelVendorId) {
    // The CPU runtime reports no IP version, so the device type names it.
    std::optional<cl_device_type> type =
        deviceScalar<cl_device_type>(api, device, CL_DEVICE_TYPE);
    if (type && (*type & CL_DEVICE_TYPE_CPU))
      return "intel-cpu";
    std::optional<std::string> extensions =
        deviceString(api, device, CL_DEVICE_EXTENSIONS);
    // Without the extension, CL_DEVICE_IP_VERSION_INTEL is not a valid query.
    if (!extensions ||
        !hasExtension(*extensions, "cl_intel_device_attribute_query"))
      return std::nullopt;
    std::optional<cl_version> ipVersion =
        deviceScalar<cl_version>(api, device, CL_DEVICE_IP_VERSION_INTEL);
    if (ipVersion && CL_VERSION_MAJOR(*ipVersion) == 20 &&
        CL_VERSION_MINOR(*ipVersion) == 4)
      return "bmg-g21";
    // Gen9 packs the raw value differently, so this isn't Intel's own 9.2.9.
    if (ipVersion && CL_VERSION_MAJOR(*ipVersion) == 9 &&
        CL_VERSION_MINOR(*ipVersion) == 8 && CL_VERSION_PATCH(*ipVersion) == 9)
      return "cfl";
  }

  return std::nullopt;
}

static std::vector<SupportedDevice> enumerateSupportedDevices() {
  std::vector<SupportedDevice> supported;
  const OpenCLApi *api = openCLApi();
  if (api == nullptr)
    return supported;

  // An ICD loader with no platforms returns CL_PLATFORM_NOT_FOUND_KHR, which
  // means no devices, not an error.
  cl_uint numPlatforms = 0;
  if (api->clGetPlatformIDs(0, nullptr, &numPlatforms) != CL_SUCCESS ||
      numPlatforms == 0)
    return supported;
  std::vector<cl_platform_id> platforms(numPlatforms);
  if (api->clGetPlatformIDs(numPlatforms, platforms.data(), nullptr) !=
      CL_SUCCESS)
    return supported;

  for (cl_platform_id platform : platforms) {
    // CL_DEVICE_TYPE_ALL because PoCL and the Intel CPU report
    // CL_DEVICE_TYPE_CPU.
    cl_uint numDevices = 0;
    if (api->clGetDeviceIDs(platform, CL_DEVICE_TYPE_ALL, 0, nullptr,
                            &numDevices) != CL_SUCCESS ||
        numDevices == 0)
      continue;
    std::vector<cl_device_id> devices(numDevices);
    if (api->clGetDeviceIDs(platform, CL_DEVICE_TYPE_ALL, numDevices,
                            devices.data(), nullptr) != CL_SUCCESS)
      continue;

    for (cl_device_id device : devices) {
      std::optional<std::string> arch = classify(*api, device);
      if (!arch)
        continue;
      std::optional<std::string> name =
          deviceString(*api, device, CL_DEVICE_NAME);
      SupportedDevice &entry = supported.emplace_back();
      entry.device = device;
      entry.platform = platform;
      entry.arch = std::move(*arch);
      entry.name = name.value_or(std::string());
      entry.usm = resolveUsm(*api, platform, device);
    }
  }
  return supported;
}

/// The arch the build targets. `Target/BUILD.bazel` sets it from the
/// platform's `opencl_device` value; a build with no OpenCL platform has none
/// and exposes every device.
static std::optional<std::string_view> buildDeviceArch() {
#if MODULAR_OPENCL_DEVICE_FILTER == 2
#error "an OpenCL device has no arm in Target/BUILD.bazel local_defines"
#elif MODULAR_OPENCL_DEVICE_FILTER == 1
  return MODULAR_OPENCL_DEVICE_ARCH;
#else
  return std::nullopt;
#endif
}

const std::vector<SupportedDevice> &supportedDevices() {
  // Leaked on purpose: an exit-time destructor could run after the runtime's
  // own atexit handlers have torn down the devices it refers to.
  static const auto *devices = new std::vector<SupportedDevice>(
      filterByArch(enumerateSupportedDevices(), buildDeviceArch()));
  return *devices;
}
