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
// Context entry points, mirroring `HAL/M_driver_context.h`. The copies and
// fills block on the context's internal queue; `Transfer.h` does the work.
// The inter-device copy is a stub: it rejects bad handles and null
// out-pointers, then returns `M_DRIVER_STATUS_UNIMPLEMENTED`. The same holds
// for the function attribute query.
// Replace a stub when the backend can do the work; the checks stay.
//
//===----------------------------------------------------------------------===//

#include "HAL/M_driver_context.h"

#include "Context.h"
#include "Status.h"
#include "Transfer.h"
#include "Validate.h"

#include <new>

/// OpenCL has no current context, so this only remembers what the HAL last
/// installed on the calling thread, which lets it save and restore its state.
static thread_local M_driver_native_handle_t currentDriverContext = 0;

static TransferQueue syncTransfer(M_driver_context_t context) {
  return {context, context->syncQueue, /*blocking=*/true};
}

M_driver_status_t M_driver_context_create(M_driver_device_t device,
                                          M_driver_context_t *context) {
  if (device == nullptr)
    return M_DRIVER_STATUS_BAD_DEVICE;
  if (context == nullptr)
    return M_DRIVER_STATUS_INVALID_ARG;

  // A device handle exists only after the runtime loaded and enumerated it.
  const OpenCLApi *api = openCLApi();
  if (api == nullptr)
    return M_DRIVER_STATUS_BAD_DEVICE;
  const SupportedDevice &supported = device->supported();

  const cl_context_properties properties[] = {
      CL_CONTEXT_PLATFORM,
      reinterpret_cast<cl_context_properties>(supported.platform), 0};
  cl_int err = CL_SUCCESS;
  cl_context clContext = api->clCreateContext(properties, 1, &supported.device,
                                              nullptr, nullptr, &err);
  if (err != CL_SUCCESS)
    return toDriverStatus(err);

  // No properties: in order, no profiling.
  cl_command_queue syncQueue = api->clCreateCommandQueueWithProperties(
      clContext, supported.device, nullptr, &err);
  if (err != CL_SUCCESS) {
    api->clReleaseContext(clContext);
    return toDriverStatus(err);
  }

  auto *created =
      new (std::nothrow) M_driver_context{device, api, clContext, syncQueue};
  if (created == nullptr) {
    api->clReleaseCommandQueue(syncQueue);
    api->clReleaseContext(clContext);
    return M_DRIVER_STATUS_OUT_OF_MEMORY;
  }
  *context = created;
  return M_DRIVER_STATUS_SUCCESS;
}

// A context destroyed earlier is not detected: the handle is the object, and
// nothing tracks freed ones.
M_driver_status_t M_driver_context_destroy(M_driver_context_t context) {
  if (context == nullptr)
    return M_DRIVER_STATUS_BAD_CONTEXT;
  // The queue holds a reference to the context, so it goes first.
  cl_int queueStatus = context->api->clReleaseCommandQueue(context->syncQueue);
  cl_int contextStatus = context->api->clReleaseContext(context->context);
  delete context;
  if (queueStatus != CL_SUCCESS)
    return toDriverStatus(queueStatus);
  return toDriverStatus(contextStatus);
}

M_driver_status_t M_driver_context_set_current(M_driver_context_t context) {
  if (context == nullptr)
    return M_DRIVER_STATUS_BAD_CONTEXT;
  currentDriverContext = reinterpret_cast<M_driver_native_handle_t>(context);
  return M_DRIVER_STATUS_SUCCESS;
}

M_driver_status_t M_driver_context_get_current_driver_context(
    M_driver_context_t context, M_driver_native_handle_t *driver_context) {
  if (context == nullptr)
    return M_DRIVER_STATUS_BAD_CONTEXT;
  if (driver_context == nullptr)
    return M_DRIVER_STATUS_INVALID_ARG;
  *driver_context = currentDriverContext;
  return M_DRIVER_STATUS_SUCCESS;
}

// A zero `driver_context` is legal: it restores "nothing was current".
M_driver_status_t M_driver_context_set_current_driver_context(
    M_driver_context_t context, M_driver_native_handle_t driver_context) {
  if (context == nullptr)
    return M_DRIVER_STATUS_BAD_CONTEXT;
  currentDriverContext = driver_context;
  return M_DRIVER_STATUS_SUCCESS;
}

M_driver_status_t M_driver_context_memory_info(M_driver_context_t context,
                                               uint64_t *free,
                                               uint64_t *total) {
  if (context == nullptr)
    return M_DRIVER_STATUS_BAD_CONTEXT;
  if (free == nullptr || total == nullptr)
    return M_DRIVER_STATUS_INVALID_ARG;

  const SupportedDevice &supported = context->device->supported();
  cl_ulong globalMemSize = 0;
  if (cl_int err = context->api->clGetDeviceInfo(
          supported.device, CL_DEVICE_GLOBAL_MEM_SIZE, sizeof(globalMemSize),
          &globalMemSize, nullptr))
    return toDriverStatus(err);

  // Core OpenCL cannot report free memory, and other processes or other
  // runtimes in this one also allocate, so this is an upper bound. It is
  // still better than M_DRIVER_MEMORY_UNKNOWN, which
  // `DeviceContext.get_memory_info()` raises on.
  uint64_t live = supported.liveBytes->load(std::memory_order_relaxed);
  *total = globalMemSize;
  *free = live >= globalMemSize ? 0 : globalMemSize - live;
  return M_DRIVER_STATUS_SUCCESS;
}

M_driver_status_t M_driver_copy_to_device_sync(M_driver_context_t context,
                                               M_driver_memory_view_t dst,
                                               const void *src) {
  if (context == nullptr)
    return M_DRIVER_STATUS_BAD_CONTEXT;
  if (M_driver_status_t status = checkMemoryView(dst))
    return status;
  if (src == nullptr)
    return M_DRIVER_STATUS_INVALID_ARG;
  return copyToDevice(syncTransfer(context), dst, src);
}

M_driver_status_t M_driver_copy_from_device_sync(M_driver_context_t context,
                                                 void *dst,
                                                 M_driver_memory_view_t src) {
  if (context == nullptr)
    return M_DRIVER_STATUS_BAD_CONTEXT;
  if (dst == nullptr)
    return M_DRIVER_STATUS_INVALID_ARG;
  if (M_driver_status_t status = checkMemoryView(src))
    return status;
  return copyFromDevice(syncTransfer(context), dst, src);
}

M_driver_status_t M_driver_copy_intra_device_sync(M_driver_context_t context,
                                                  M_driver_memory_view_t dst,
                                                  M_driver_memory_view_t src) {
  if (context == nullptr)
    return M_DRIVER_STATUS_BAD_CONTEXT;
  if (M_driver_status_t status = checkMemoryView(dst))
    return status;
  if (M_driver_status_t status = checkMemoryView(src))
    return status;
  return copyIntraDevice(syncTransfer(context), dst, src);
}

M_driver_status_t M_driver_copy_inter_device_sync(
    M_driver_context_t context, M_driver_memory_view_t dst,
    M_driver_memory_view_t src, M_driver_context_t src_context) {
  if (context == nullptr || src_context == nullptr)
    return M_DRIVER_STATUS_BAD_CONTEXT;
  if (M_driver_status_t status = checkMemoryView(dst))
    return status;
  if (M_driver_status_t status = checkMemoryView(src))
    return status;
  return M_DRIVER_STATUS_UNIMPLEMENTED;
}

M_driver_status_t M_driver_set_memory_sync(M_driver_context_t context,
                                           M_driver_memory_view_t dst,
                                           uint8_t value) {
  if (context == nullptr)
    return M_DRIVER_STATUS_BAD_CONTEXT;
  if (M_driver_status_t status = checkMemoryView(dst))
    return status;
  return fill(syncTransfer(context), dst, value, 1);
}

M_driver_status_t M_driver_fill_sync(M_driver_context_t context,
                                     M_driver_memory_view_t dst, uint64_t value,
                                     uint64_t value_size) {
  if (context == nullptr)
    return M_DRIVER_STATUS_BAD_CONTEXT;
  if (M_driver_status_t status = checkFill(dst, value_size))
    return status;
  return fill(syncTransfer(context), dst, value, value_size);
}
