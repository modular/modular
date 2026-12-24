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
// Code-bundle entry points, mirroring `HAL/M_driver_bundle.h`. A bundle is a
// SPIR-V module built into a `cl_program`.
//
//===----------------------------------------------------------------------===//

#include "HAL/M_driver_bundle.h"

#include "Context.h"
#include "SpirvReflect.h"
#include "Status.h"

#include <cstdio>
#include <new>
#include <string>

static void printBuildLog(const OpenCLApi &api, cl_program program,
                          cl_device_id device, cl_int buildError) {
  std::string log;
  size_t size = 0;
  if (api.clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, 0,
                                nullptr, &size) == CL_SUCCESS &&
      size != 0) {
    log.assign(size, '\0');
    if (api.clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, size,
                                  log.data(), nullptr) != CL_SUCCESS)
      log.clear();
    // The runtime counts the terminator in `size`.
    log.resize(std::char_traits<char>::length(log.c_str()));
  }
  std::fprintf(stderr,
               "OpenCLDriverPlugin: error: clBuildProgram failed (%d); build "
               "log:\n%s\n",
               buildError, log.empty() ? "<unavailable>" : log.c_str());
}

/// OpenCL 3.0 makes the generic address space optional. A runtime that
/// cannot answer the query predates 3.0, where generic is mandatory.
static bool deviceSupportsGeneric(const OpenCLApi &api, cl_device_id device) {
  cl_bool supported = CL_TRUE;
  if (api.clGetDeviceInfo(device, CL_DEVICE_GENERIC_ADDRESS_SPACE_SUPPORT,
                          sizeof(supported), &supported, nullptr) != CL_SUCCESS)
    return true;
  return supported != CL_FALSE;
}

// `opts` may be null; the header gives no default, so a backend picks its own.
// The HAL sends `file_type = "object"` for every plugin, so the SPIR-V magic,
// not the type string, identifies the format.
M_driver_status_t M_driver_bundle_load(
    M_driver_context_t context, M_driver_static_bundle_t bundle,
    [[maybe_unused]] M_driver_bundle_compilation_options_t opts,
    M_driver_runtime_bundle_t *runtime_bundle) {
  if (context == nullptr)
    return M_DRIVER_STATUS_BAD_CONTEXT;
  if (bundle == nullptr)
    return M_DRIVER_STATUS_BAD_BUNDLE;
  if (runtime_bundle == nullptr)
    return M_DRIVER_STATUS_INVALID_ARG;
  const M_driver_slice &bytes = bundle->mapped_data;
  if (bytes.data == nullptr && bytes.size != 0)
    return M_DRIVER_STATUS_BAD_BUNDLE;

  SpirvModule module;
  if (M_driver_status_t status = parseSpirv(bytes.data, bytes.size, module))
    return status;

  // Kernel pointer arguments are 64-bit USM addresses.
  if (module.addressingModel != kSpirvAddressingModelPhysical64) {
    std::fprintf(stderr,
                 "OpenCLDriverPlugin: error: the SPIR-V module uses addressing "
                 "model %u; only Physical64 is supported\n",
                 module.addressingModel);
    return M_DRIVER_STATUS_INCOMPATIBLE;
  }

  const OpenCLApi &api = *context->api;
  cl_device_id device = context->device->supported().device;
  if (module.usesGenericPointer && !deviceSupportsGeneric(api, device)) {
    std::fprintf(stderr,
                 "OpenCLDriverPlugin: error: the SPIR-V module declares the "
                 "GenericPointer capability, but %s has no generic address "
                 "space\n",
                 context->device->supported().name.c_str());
    return M_DRIVER_STATUS_INCOMPATIBLE;
  }

  cl_int err = CL_SUCCESS;
  cl_program program =
      api.clCreateProgramWithIL(context->context, bytes.data, bytes.size, &err);
  if (err != CL_SUCCESS)
    return toDriverStatus(err);
  err = api.clBuildProgram(program, 1, &device, "", nullptr, nullptr);
  if (err != CL_SUCCESS) {
    printBuildLog(api, program, device, err);
    api.clReleaseProgram(program);
    return toDriverStatus(err);
  }

  auto *created = new (std::nothrow)
      M_driver_runtime_bundle{context, program, std::move(module)};
  if (created == nullptr) {
    api.clReleaseProgram(program);
    return M_DRIVER_STATUS_OUT_OF_MEMORY;
  }
  *runtime_bundle = created;
  return M_DRIVER_STATUS_SUCCESS;
}

M_driver_status_t M_driver_bundle_unload(M_driver_context_t context,
                                         M_driver_runtime_bundle_t bundle) {
  if (context == nullptr)
    return M_DRIVER_STATUS_BAD_CONTEXT;
  if (bundle == nullptr)
    return M_DRIVER_STATUS_BAD_BUNDLE;
  // A kernel still loaded from the bundle keeps the program alive.
  cl_int err = context->api->clReleaseProgram(bundle->program);
  delete bundle;
  return toDriverStatus(err);
}
