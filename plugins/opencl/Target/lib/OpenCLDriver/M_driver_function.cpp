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
// Function entry points, mirroring `HAL/M_driver_function.h`. A function is a
// `cl_kernel`. Attributes are a stub, see `M_driver_context.cpp`; the header
// allows a backend to refuse them. OpenCL has no occupancy query, so the
// driver does not export the optional `occupancy` group.
//
//===----------------------------------------------------------------------===//

#include "HAL/M_driver_function.h"

#include "Context.h"
#include "Status.h"

#include <CL/cl_ext.h>

#include <algorithm>
#include <cstring>
#include <new>
#include <string>

M_driver_status_t M_driver_function_load(M_driver_context_t context,
                                         M_driver_runtime_bundle_t bundle,
                                         const char *function_name,
                                         uint64_t function_name_len,
                                         M_driver_function_t *function) {
  if (context == nullptr)
    return M_DRIVER_STATUS_BAD_CONTEXT;
  if (bundle == nullptr)
    return M_DRIVER_STATUS_BAD_BUNDLE;
  if (function_name == nullptr || function == nullptr)
    return M_DRIVER_STATUS_INVALID_ARG;

  // The HAL passes a length and the bytes need not be NUL-terminated. Kernel
  // names are Mojo linkage names, sanitized by the core compiler, so the bytes
  // are compared and passed on exactly.
  std::string name(function_name, function_name_len);
  const SpirvEntryPoint *entryPoint = bundle->module.findEntryPoint(name);
  // BAD_FUNCTION means an invalid function handle in this header, so a name
  // the module does not define is an unknown symbol instead.
  if (entryPoint == nullptr)
    return M_DRIVER_STATUS_UNKNOWN_SYMBOL;

  const OpenCLApi &api = *context->api;
  cl_int err = CL_SUCCESS;
  cl_kernel kernel = api.clCreateKernel(bundle->program, name.c_str(), &err);
  if (err != CL_SUCCESS)
    return toDriverStatus(err);

  // A pointer inside a by-value struct reaches memory without passing through
  // clSetKernelArgMemPointerINTEL, so the runtime must be told the kernel may
  // access USM allocations indirectly; the Intel runtime does not make them
  // resident otherwise. The driver allocates device memory only, so only the
  // device flag is required. The host and shared flags cover pointers a
  // caller wraps from other USM kinds; a runtime that refuses them still runs
  // kernels whose structs hold device pointers, so their failure is ignored.
  const bool holdsPointer =
      std::any_of(entryPoint->params.begin(), entryPoint->params.end(),
                  [](const SpirvParam &param) { return param.holdsPointer; });
  if (holdsPointer) {
    if (api.clSetKernelExecInfo == nullptr) {
      api.clReleaseKernel(kernel);
      return M_DRIVER_STATUS_UNSUPPORTED;
    }
    const cl_bool enable = CL_TRUE;
    auto setFlag = [&](cl_kernel_exec_info flag) {
      return api.clSetKernelExecInfo(kernel, flag, sizeof(enable), &enable);
    };
    err = setFlag(CL_KERNEL_EXEC_INFO_INDIRECT_DEVICE_ACCESS_INTEL);
    if (err != CL_SUCCESS) {
      api.clReleaseKernel(kernel);
      return toDriverStatus(err);
    }
    (void)setFlag(CL_KERNEL_EXEC_INFO_INDIRECT_HOST_ACCESS_INTEL);
    (void)setFlag(CL_KERNEL_EXEC_INFO_INDIRECT_SHARED_ACCESS_INTEL);
  }

  auto *created = new (std::nothrow) M_driver_function{
      context, bundle->program, kernel, entryPoint->params, {}};
  if (created == nullptr) {
    api.clReleaseKernel(kernel);
    return M_DRIVER_STATUS_OUT_OF_MEMORY;
  }
  *function = created;
  return M_DRIVER_STATUS_SUCCESS;
}

M_driver_status_t M_driver_function_unload(M_driver_context_t context,
                                           M_driver_function_t function) {
  if (context == nullptr)
    return M_DRIVER_STATUS_BAD_CONTEXT;
  if (function == nullptr)
    return M_DRIVER_STATUS_BAD_FUNCTION;
  cl_int err = context->api->clReleaseKernel(function->kernel);
  delete function;
  return toDriverStatus(err);
}

M_driver_status_t M_driver_function_property(M_driver_context_t context,
                                             M_driver_function_t function,
                                             const char *property_name,
                                             void *value) {
  if (context == nullptr)
    return M_DRIVER_STATUS_BAD_CONTEXT;
  if (function == nullptr)
    return M_DRIVER_STATUS_BAD_FUNCTION;
  if (property_name == nullptr || value == nullptr)
    return M_DRIVER_STATUS_INVALID_ARG;
  // A module-level handle per the HAL contract: the `cl_program`, not the
  // kernel.
  if (std::strcmp(property_name, M_DRIVER_FUNCTION_PROPERTY_NATIVE_HANDLE) ==
      0) {
    *static_cast<uint64_t *>(value) =
        reinterpret_cast<uint64_t>(function->program);
    return M_DRIVER_STATUS_SUCCESS;
  }
  return M_DRIVER_STATUS_UNKNOWN_PROPERTY_NAME;
}

M_driver_status_t M_driver_function_set_attribute(
    M_driver_context_t context, M_driver_function_t function,
    [[maybe_unused]] int32_t attribute, [[maybe_unused]] int32_t value) {
  if (context == nullptr)
    return M_DRIVER_STATUS_BAD_CONTEXT;
  if (function == nullptr)
    return M_DRIVER_STATUS_BAD_FUNCTION;
  return M_DRIVER_STATUS_UNIMPLEMENTED;
}
