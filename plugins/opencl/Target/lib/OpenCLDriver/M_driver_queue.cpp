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
// Queue entry points, mirroring `HAL/M_driver_queue.h`. Creation, events,
// synchronization, same-device copies, fills and kernel execution work;
// inter-device copies, properties, host functions and value waits are stubs,
// see `M_driver_context.cpp`.
//
//===----------------------------------------------------------------------===//

#include "HAL/M_driver_queue.h"

#include "Context.h"
#include "Status.h"
#include "Transfer.h"
#include "Validate.h"

#include <cstdio>
#include <cstring>
#include <mutex>
#include <new>
#include <optional>
#include <type_traits>
#include <vector>

static TransferQueue queueTransfer(M_driver_queue_t queue) {
  return {queue->context, queue->queue, /*blocking=*/false};
}

M_driver_status_t M_driver_queue_create(M_driver_context_t context,
                                        M_driver_queue_t *queue) {
  if (context == nullptr)
    return M_DRIVER_STATUS_BAD_CONTEXT;
  if (queue == nullptr)
    return M_DRIVER_STATUS_INVALID_ARG;

  const OpenCLApi &api = *context->api;
  // No properties: in order. An out-of-order queue would make
  // `M_driver_queue_is_stream` a lie.
  cl_int err = CL_SUCCESS;
  cl_command_queue clQueue = api.clCreateCommandQueueWithProperties(
      context->context, context->device->supported().device, nullptr, &err);
  if (err != CL_SUCCESS)
    return toDriverStatus(err);

  auto *created = new (std::nothrow) M_driver_queue{context, clQueue};
  if (created == nullptr) {
    api.clReleaseCommandQueue(clQueue);
    return M_DRIVER_STATUS_OUT_OF_MEMORY;
  }
  *queue = created;
  return M_DRIVER_STATUS_SUCCESS;
}

M_driver_status_t M_driver_queue_destroy(M_driver_context_t context,
                                         M_driver_queue_t queue) {
  if (context == nullptr)
    return M_DRIVER_STATUS_BAD_CONTEXT;
  if (queue == nullptr)
    return M_DRIVER_STATUS_BAD_QUEUE;
  // The release flushes; commands already enqueued still run.
  cl_int err = context->api->clReleaseCommandQueue(queue->queue);
  delete queue;
  return toDriverStatus(err);
}

M_driver_status_t M_driver_queue_copy_to_device(M_driver_queue_t queue,
                                                M_driver_memory_view_t dst,
                                                const void *src) {
  if (queue == nullptr)
    return M_DRIVER_STATUS_BAD_QUEUE;
  if (M_driver_status_t status = checkMemoryView(dst))
    return status;
  if (src == nullptr)
    return M_DRIVER_STATUS_INVALID_ARG;
  return copyToDevice(queueTransfer(queue), dst, src);
}

M_driver_status_t M_driver_queue_copy_from_device(M_driver_queue_t queue,
                                                  void *dst,
                                                  M_driver_memory_view_t src) {
  if (queue == nullptr)
    return M_DRIVER_STATUS_BAD_QUEUE;
  if (dst == nullptr)
    return M_DRIVER_STATUS_INVALID_ARG;
  if (M_driver_status_t status = checkMemoryView(src))
    return status;
  return copyFromDevice(queueTransfer(queue), dst, src);
}

M_driver_status_t M_driver_queue_copy_intra_device(M_driver_queue_t queue,
                                                   M_driver_memory_view_t dst,
                                                   M_driver_memory_view_t src) {
  if (queue == nullptr)
    return M_DRIVER_STATUS_BAD_QUEUE;
  if (M_driver_status_t status = checkMemoryView(dst))
    return status;
  if (M_driver_status_t status = checkMemoryView(src))
    return status;
  return copyIntraDevice(queueTransfer(queue), dst, src);
}

M_driver_status_t M_driver_queue_copy_inter_device(
    M_driver_queue_t queue, M_driver_memory_view_t dst,
    M_driver_memory_view_t src, M_driver_context_t src_context) {
  if (queue == nullptr)
    return M_DRIVER_STATUS_BAD_QUEUE;
  if (src_context == nullptr)
    return M_DRIVER_STATUS_BAD_CONTEXT;
  if (M_driver_status_t status = checkMemoryView(dst))
    return status;
  if (M_driver_status_t status = checkMemoryView(src))
    return status;
  return M_DRIVER_STATUS_UNIMPLEMENTED;
}

M_driver_status_t M_driver_queue_set_memory(M_driver_queue_t queue,
                                            M_driver_memory_view_t dst,
                                            uint8_t value) {
  if (queue == nullptr)
    return M_DRIVER_STATUS_BAD_QUEUE;
  if (M_driver_status_t status = checkMemoryView(dst))
    return status;
  return fill(queueTransfer(queue), dst, value, 1);
}

M_driver_status_t M_driver_queue_fill(M_driver_queue_t queue,
                                      M_driver_memory_view_t dst,
                                      uint64_t value, uint64_t value_size) {
  if (queue == nullptr)
    return M_DRIVER_STATUS_BAD_QUEUE;
  if (M_driver_status_t status = checkFill(dst, value_size))
    return status;
  return fill(queueTransfer(queue), dst, value, value_size);
}

/// The launch checks that need the function's parameter list. Reads only
/// caller memory and the function's own copy of that list.
static M_driver_status_t checkKernelArgs(M_driver_function_t function,
                                         const uint64_t *argSizes,
                                         uint32_t numArgs) {
  if (numArgs != function->params.size())
    return M_DRIVER_STATUS_INVALID_ARG;
  for (uint32_t i = 0; i < numArgs; i++) {
    const SpirvParam &param = function->params[i];
    switch (param.kind) {
    case SpirvParamKind::Pointer:
      if (param.storageClass != kSpirvStorageClassCrossWorkgroup &&
          param.storageClass != kSpirvStorageClassGeneric)
        return M_DRIVER_STATUS_INVALID_ARG;
      // bundle_load accepts only Physical64 modules.
      if (argSizes[i] != sizeof(uint64_t))
        return M_DRIVER_STATUS_INVALID_ARG;
      break;
    case SpirvParamKind::Value:
      if (argSizes[i] != param.byteSize)
        return M_DRIVER_STATUS_INVALID_ARG;
      break;
    case SpirvParamKind::Other:
      return M_DRIVER_STATUS_INVALID_ARG;
    }
  }
  return M_DRIVER_STATUS_SUCCESS;
}

M_driver_status_t
M_driver_queue_execute(M_driver_queue_t queue, M_driver_function_t function,
                       M_driver_queue_execute_config_t *config, void **args,
                       uint64_t *arg_sizes, uint32_t num_args) {
  if (queue == nullptr)
    return M_DRIVER_STATUS_BAD_QUEUE;
  if (function == nullptr)
    return M_DRIVER_STATUS_BAD_FUNCTION;
  if (config == nullptr)
    return M_DRIVER_STATUS_INVALID_ARG;
  // `args[i]` points at the argument's storage; the value stored there may
  // be a null pointer, but the storage itself must exist.
  if (num_args > 0 && (args == nullptr || arg_sizes == nullptr))
    return M_DRIVER_STATUS_INVALID_ARG;
  for (uint32_t i = 0; i < num_args; i++)
    if (args[i] == nullptr)
      return M_DRIVER_STATUS_INVALID_ARG;
  // A mode outside the enum is malformed; a defined mode this device cannot
  // run is not supported. The caller is C, so read the raw bits: an
  // out-of-range enum is UB in C++.
  std::underlying_type_t<M_driver_queue_execute_mode_t> mode;
  std::memcpy(&mode, &config->mode, sizeof(mode));
  if (mode == M_DRIVER_QUEUE_EXECUTE_MODE_NPU)
    return M_DRIVER_STATUS_EXECUTE_MODE_NOT_SUPPORTED;
  if (mode != M_DRIVER_QUEUE_EXECUTE_MODE_GPU)
    return M_DRIVER_STATUS_INVALID_ARG;
  const M_driver_queue_execute_config_gpu_t &gpu = config->config.gpu;
  // Launch attributes are CUDA's. Dynamic local memory would be a sized
  // `__local` pointer argument in OpenCL, which this kernel ABI does not
  // have yet.
  if (gpu.num_attributes > 0 || gpu.shared_mem_bytes > 0)
    return M_DRIVER_STATUS_UNSUPPORTED;
  if (M_driver_status_t status = checkKernelArgs(function, arg_sizes, num_args))
    return status;

  const std::optional<UsmApi> &usm = queue->context->device->supported().usm;
  if (!usm)
    return M_DRIVER_STATUS_UNSUPPORTED;
  const OpenCLApi &api = *queue->context->api;

  std::lock_guard<std::mutex> lock(function->launchMutex);
  for (uint32_t i = 0; i < num_args; i++) {
    cl_int err;
    if (function->params[i].kind == SpirvParamKind::Pointer) {
      // A plain clSetKernelArg would take the USM address as an opaque
      // value; only this call tells the runtime it is a pointer to migrate
      // or map.
      void *pointer;
      std::memcpy(&pointer, args[i], sizeof(pointer));
      err = usm->clSetKernelArgMemPointerINTEL(function->kernel, i, pointer);
    } else {
      // A scalar or a by-value aggregate: the HAL's bytes already have the
      // layout the kernel reads, checked by size above (SpirvReflect.h).
      err = api.clSetKernelArg(function->kernel, i, arg_sizes[i], args[i]);
    }
    if (err != CL_SUCCESS)
      return toDriverStatus(err);
  }

  const size_t global[3] = {
      static_cast<size_t>(gpu.grid.x) * gpu.block.x,
      static_cast<size_t>(gpu.grid.y) * gpu.block.y,
      static_cast<size_t>(gpu.grid.z) * gpu.block.z,
  };
  const size_t local[3] = {gpu.block.x, gpu.block.y, gpu.block.z};
  const cl_int err =
      api.clEnqueueNDRangeKernel(queue->queue, function->kernel, 3, nullptr,
                                 global, local, 0, nullptr, nullptr);
  // The HAL has no device-fault status, so a kernel that faults (the Intel
  // runtime returns CL_OUT_OF_RESOURCES) reads as out of memory; the raw
  // code keeps the cause visible.
  if (err != CL_SUCCESS)
    std::fprintf(stderr,
                 "OpenCLDriverPlugin: error: clEnqueueNDRangeKernel failed "
                 "(%d)\n",
                 static_cast<int>(err));
  return toDriverStatus(err);
}

M_driver_status_t M_driver_queue_record_event(M_driver_queue_t queue,
                                              M_driver_event_t event) {
  if (queue == nullptr)
    return M_DRIVER_STATUS_BAD_QUEUE;
  if (event == nullptr)
    return M_DRIVER_STATUS_BAD_EVENT;

  const OpenCLApi &api = *queue->context->api;
  // An empty wait list makes the marker wait for every command enqueued
  // before it, which is the HAL's record contract.
  cl_event marker = nullptr;
  if (cl_int err =
          api.clEnqueueMarkerWithWaitList(queue->queue, 0, nullptr, &marker))
    return toDriverStatus(err);
  // Without a flush, a host waiting on the event could wait on a command the
  // runtime never submits.
  if (cl_int err = api.clFlush(queue->queue)) {
    api.clReleaseEvent(marker);
    return toDriverStatus(err);
  }

  // The enqueue returned the one reference the event keeps; the replaced
  // marker's reference is dropped here so neither leaks.
  cl_event previous = event->marker;
  event->marker = marker;
  if (previous != nullptr)
    return toDriverStatus(api.clReleaseEvent(previous));
  return M_DRIVER_STATUS_SUCCESS;
}

M_driver_status_t M_driver_queue_wait_for_events(M_driver_queue_t queue,
                                                 M_driver_event_t *events,
                                                 uint32_t num_events) {
  if (queue == nullptr)
    return M_DRIVER_STATUS_BAD_QUEUE;
  // The argument contract rejects a null list even when the count is zero.
  if (events == nullptr)
    return M_DRIVER_STATUS_BAD_EVENT;
  for (uint32_t i = 0; i < num_events; i++)
    if (events[i] == nullptr)
      return M_DRIVER_STATUS_BAD_EVENT;

  // An unrecorded event is complete, so it adds nothing to wait for.
  std::vector<cl_event> markers;
  markers.reserve(num_events);
  for (uint32_t i = 0; i < num_events; i++)
    if (events[i]->marker != nullptr)
      markers.push_back(events[i]->marker);
  if (markers.empty())
    return M_DRIVER_STATUS_SUCCESS;

  // A wait list may only name events of this queue's cl_context. A marker
  // recorded in another context fails with CL_INVALID_CONTEXT, so a
  // cross-device wait will need a host-side wait instead.
  return toDriverStatus(queue->context->api->clEnqueueBarrierWithWaitList(
      queue->queue, static_cast<cl_uint>(markers.size()), markers.data(),
      nullptr));
}

M_driver_status_t M_driver_queue_synchronize(M_driver_queue_t queue) {
  if (queue == nullptr)
    return M_DRIVER_STATUS_BAD_QUEUE;
  return toDriverStatus(queue->context->api->clFinish(queue->queue));
}

M_driver_status_t M_driver_queue_is_stream(M_driver_queue_t queue,
                                           bool *is_stream) {
  if (queue == nullptr)
    return M_DRIVER_STATUS_BAD_QUEUE;
  if (is_stream == nullptr)
    return M_DRIVER_STATUS_INVALID_ARG;
  *is_stream = true;
  return M_DRIVER_STATUS_SUCCESS;
}

M_driver_status_t M_driver_queue_property(M_driver_queue_t queue,
                                          const char *property_name,
                                          void *value) {
  if (queue == nullptr)
    return M_DRIVER_STATUS_BAD_QUEUE;
  if (property_name == nullptr || value == nullptr)
    return M_DRIVER_STATUS_INVALID_ARG;
  if (std::strcmp(property_name, M_DRIVER_QUEUE_PROPERTY_NATIVE_HANDLE) == 0) {
    *static_cast<uint64_t *>(value) = reinterpret_cast<uint64_t>(queue->queue);
    return M_DRIVER_STATUS_SUCCESS;
  }
  return M_DRIVER_STATUS_UNKNOWN_PROPERTY_NAME;
}
