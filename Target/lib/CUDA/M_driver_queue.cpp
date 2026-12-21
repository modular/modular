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

#include "Context.h"
#include "Device.h"
#include "Error.h"
#include "Function.h"
#include "HAL/M_driver_api.h"
#include "Queue.h"

#include "Target/lib/Support/Validate.h"
#include "llvm/Support/FormatVariadic.h"

using M::Target::checkArgs;
using M::Target::checkFill;

using M::Target::CUDA::cudaErrorStatus;

M_driver_status_t M_driver_queue_create(M_driver_context_t context,
                                        M_driver_queue_t *queue) {
  if (M_driver_status_t status = checkArgs(context, queue))
    return status;

  DriverResult<M_driver_queue_t> result = M_driver_queue::create(*context);
  if (!result)
    return result.error();
  *queue = *result;
  return M_DRIVER_STATUS_SUCCESS;
}

M_driver_status_t M_driver_queue_destroy(M_driver_context_t context,
                                         M_driver_queue_t queue) {
  if (M_driver_status_t status = checkArgs(context, queue))
    return status;
  return M_driver_queue::destroy(queue);
}

M_driver_status_t M_driver_queue_copy_to_device(M_driver_queue_t queue,
                                                M_driver_memory_view_t dst,
                                                const void *src) {
  if (M_driver_status_t status = checkArgs(queue, dst, src))
    return status;
  if (dst->size == 0)
    return M_DRIVER_STATUS_SUCCESS;
  return queue->copyToDevice(dst->memory, dst->offset, src, dst->size);
}

M_driver_status_t M_driver_queue_copy_from_device(M_driver_queue_t queue,
                                                  void *dst,
                                                  M_driver_memory_view_t src) {
  if (M_driver_status_t status = checkArgs(queue, dst, src))
    return status;
  if (src->size == 0)
    return M_DRIVER_STATUS_SUCCESS;
  return queue->copyFromDevice(dst, src->memory, src->offset, src->size);
}

M_driver_status_t M_driver_queue_copy_intra_device(M_driver_queue_t queue,
                                                   M_driver_memory_view_t dst,
                                                   M_driver_memory_view_t src) {
  if (M_driver_status_t status = checkArgs(queue, dst, src))
    return status;
  if (dst->size == 0)
    return M_DRIVER_STATUS_SUCCESS;
  return queue->copyIntraDevice(dst->memory, dst->offset, src->memory,
                                src->offset, dst->size);
}

M_driver_status_t M_driver_queue_copy_inter_device(
    M_driver_queue_t queue, M_driver_memory_view_t dst,
    M_driver_memory_view_t src, M_driver_context_t src_context) {
  if (M_driver_status_t status = checkArgs(queue, dst, src, src_context))
    return status;
  if (dst->size == 0)
    return M_DRIVER_STATUS_SUCCESS;
  return queue->copyInterDevice(dst->memory, dst->offset, src->memory,
                                src->offset, dst->size, src_context);
}

M_driver_status_t M_driver_queue_set_memory(M_driver_queue_t queue,
                                            M_driver_memory_view_t dst,
                                            uint8_t value) {
  if (M_driver_status_t status = checkArgs(queue, dst))
    return status;
  if (dst->size == 0)
    return M_DRIVER_STATUS_SUCCESS;
  return queue->setMemory(dst->memory, dst->offset, dst->size, value);
}

M_driver_status_t M_driver_queue_fill(M_driver_queue_t queue,
                                      M_driver_memory_view_t dst,
                                      uint64_t value, uint64_t value_size) {
  if (M_driver_status_t status = checkArgs(queue))
    return status;
  if (M_driver_status_t status = checkFill(dst, value_size))
    return status;
  if (dst->size == 0)
    return M_DRIVER_STATUS_SUCCESS;
  return queue->fillMemory(dst->memory, dst->offset, dst->size, value,
                           value_size);
}

M_driver_status_t M_driver_queue_record_event(M_driver_queue_t queue,
                                              M_driver_event_t event) {
  if (M_driver_status_t status = checkArgs(queue, event))
    return status;
  return queue->recordEvent(event);
}

M_driver_status_t M_driver_queue_wait_for_events(M_driver_queue_t queue,
                                                 M_driver_event_t *events,
                                                 uint32_t num_events) {
  if (M_driver_status_t status = checkArgs(queue))
    return status;
  if (events == nullptr)
    return M_DRIVER_STATUS_BAD_EVENT;
  return queue->waitForEvents(events, num_events);
}

M_driver_status_t M_driver_queue_synchronize(M_driver_queue_t queue) {
  if (M_driver_status_t status = checkArgs(queue))
    return status;
  return queue->synchronize();
}

M_driver_status_t M_driver_queue_property(M_driver_queue_t queue,
                                          const char *property_name,
                                          void *value) {
  if (M_driver_status_t status = checkArgs(queue, property_name, value))
    return status;
  if (llvm::StringRef(property_name) == M_DRIVER_QUEUE_PROPERTY_NATIVE_HANDLE) {
    *static_cast<uint64_t *>(value) = reinterpret_cast<uint64_t>(queue->stream);
    return M_DRIVER_STATUS_SUCCESS;
  }
  return M_DRIVER_STATUS_UNKNOWN_PROPERTY_NAME;
}

M_driver_status_t M_driver_queue_is_stream(M_driver_queue_t queue,
                                           bool *is_stream) {
  if (M_driver_status_t status = checkArgs(queue, is_stream))
    return status;
  *is_stream = true;
  return M_DRIVER_STATUS_SUCCESS;
}

M_driver_status_t
M_driver_queue_execute(M_driver_queue_t queue, M_driver_function_t function,
                       M_driver_queue_execute_config_t *config, void **args,
                       uint64_t *arg_sizes, uint32_t num_args) {
  if (M_driver_status_t status = checkArgs(queue, function, config))
    return status;

  ScopedContext scope(queue->context.primaryCtx,
                      queue->context.device.driver.rawCuda);
  QUICK_RETURN_IF_ERROR(scope.status);
  auto &cuda = queue->context.device.driver.rawCuda;

  auto &gpu = config->config.gpu;
  CUlaunchConfig launchConfig{
      .gridDimX = gpu.grid.x,
      .gridDimY = gpu.grid.y,
      .gridDimZ = gpu.grid.z,
      .blockDimX = gpu.block.x,
      .blockDimY = gpu.block.y,
      .blockDimZ = gpu.block.z,
      .sharedMemBytes = gpu.shared_mem_bytes,
      .hStream = queue->stream,
      .attrs = static_cast<CUlaunchAttribute *>(gpu.attributes),
      .numAttrs = gpu.num_attributes,
  };

  if (CUresult r = cuda.cuLaunchKernelEx(&launchConfig, function->function,
                                         args, /*extra=*/nullptr);
      r != CUDA_SUCCESS)
    return cudaErrorStatus(
        &queue->context.device.driver, r,
        llvm::formatv("cuLaunchKernelEx grid=({0},{1},{2}) block=({3},{4},{5}) "
                      "smem={6}",
                      gpu.grid.x, gpu.grid.y, gpu.grid.z, gpu.block.x,
                      gpu.block.y, gpu.block.z, gpu.shared_mem_bytes)
            .str());

  return M_DRIVER_STATUS_SUCCESS;
}

M_driver_status_t M_driver_queue_launch_host_func(M_driver_queue_t queue,
                                                  void (*fn)(void *),
                                                  void *user_data) {
  if (M_driver_status_t status = checkArgs(queue, fn))
    return status;
  return queue->launchHostFunc(fn, user_data);
}

M_driver_status_t
M_driver_context_queue_priority_range(M_driver_context_t context,
                                      int32_t *least_priority,
                                      int32_t *greatest_priority) {
  if (context == nullptr)
    return M_DRIVER_STATUS_BAD_CONTEXT;
  if (least_priority == nullptr || greatest_priority == nullptr)
    return M_DRIVER_STATUS_INVALID_ARG;

  ScopedContext scope(context->primaryCtx, context->device.driver.rawCuda);
  QUICK_RETURN_IF_ERROR(scope.status);
  auto &cuda = context->device.driver.rawCuda;

  int least = 0;
  int greatest = 0;
  if (CUresult r = cuda.cuCtxGetStreamPriorityRange(&least, &greatest);
      r != CUDA_SUCCESS)
    return cudaErrorStatus(&context->device.driver, r,
                           "cuCtxGetStreamPriorityRange");
  *least_priority = static_cast<int32_t>(least);
  *greatest_priority = static_cast<int32_t>(greatest);
  return M_DRIVER_STATUS_SUCCESS;
}

M_driver_status_t
M_driver_queue_create_with_priority(M_driver_context_t context,
                                    int32_t priority, M_driver_queue_t *queue) {
  if (context == nullptr)
    return M_DRIVER_STATUS_BAD_CONTEXT;
  if (queue == nullptr)
    return M_DRIVER_STATUS_INVALID_ARG;

  DriverResult<M_driver_queue_t> result =
      M_driver_queue::create(*context, static_cast<int>(priority));
  if (!result)
    return result.error();
  *queue = *result;
  return M_DRIVER_STATUS_SUCCESS;
}
