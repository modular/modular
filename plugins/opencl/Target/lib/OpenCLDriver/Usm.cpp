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

#include "Usm.h"

#include <sstream>
#include <string>
#include <type_traits>

static bool listsUsmExtension(const OpenCLApi &api, cl_device_id device) {
  size_t size = 0;
  if (api.clGetDeviceInfo(device, CL_DEVICE_EXTENSIONS, 0, nullptr, &size) !=
          CL_SUCCESS ||
      size == 0)
    return false;
  std::string extensions(size, '\0');
  if (api.clGetDeviceInfo(device, CL_DEVICE_EXTENSIONS, size, extensions.data(),
                          nullptr) != CL_SUCCESS)
    return false;
  // A substring match would also accept a longer extension name that merely
  // starts with this one.
  std::istringstream tokens(extensions.c_str());
  std::string token;
  while (tokens >> token)
    if (token == "cl_intel_unified_shared_memory")
      return true;
  return false;
}

std::optional<UsmApi> resolveUsm(const OpenCLApi &api, cl_platform_id platform,
                                 cl_device_id device) {
  if (!listsUsmExtension(api, device))
    return std::nullopt;

  // A runtime may list the extension yet support only host or shared
  // allocations; device memory is what the HAL allocates.
  cl_device_unified_shared_memory_capabilities_intel caps = 0;
  if (api.clGetDeviceInfo(device, CL_DEVICE_DEVICE_MEM_CAPABILITIES_INTEL,
                          sizeof(caps), &caps, nullptr) != CL_SUCCESS ||
      caps == 0)
    return std::nullopt;

  UsmApi usm;
  auto resolve = [&](const char *name, auto &slot) {
    slot = reinterpret_cast<std::remove_reference_t<decltype(slot)>>(
        api.clGetExtensionFunctionAddressForPlatform(platform, name));
    return slot != nullptr;
  };
#define RESOLVE(name) resolve(#name, usm.name)
  bool resolved =
      RESOLVE(clHostMemAllocINTEL) && RESOLVE(clDeviceMemAllocINTEL) &&
      RESOLVE(clMemBlockingFreeINTEL) && RESOLVE(clEnqueueMemcpyINTEL) &&
      RESOLVE(clEnqueueMemFillINTEL) && RESOLVE(clSetKernelArgMemPointerINTEL);
#undef RESOLVE
  if (!resolved)
    return std::nullopt;
  return usm;
}
