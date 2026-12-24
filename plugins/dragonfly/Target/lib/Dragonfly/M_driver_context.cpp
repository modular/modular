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

#include "HAL/M_driver_context.h"
#include "Context.h"
#include "Device.h"
#include "Error.h"
#include "Memory.h"
#include "Queue.h"

namespace {

// The context-level copies and fills are blocking host calls, so they wait for
// the dispatches on the context's one queue.
M_driver_status_t waitForDispatches(M_driver_context_t context) {
  M_driver_queue *queue = context->liveQueue();
  return queue == nullptr ? M_DRIVER_STATUS_SUCCESS : queue->waitIdle();
}

} // namespace

M_driver_status_t M_driver_context_create(M_driver_device_t device,
                                          M_driver_context_t *context) {
  if (device == nullptr)
    return M_DRIVER_STATUS_BAD_DEVICE;
  if (context == nullptr)
    return M_DRIVER_STATUS_INVALID_ARG;
  DriverResult<M_driver_context_t> result = M_driver_context::create(*device);
  if (!result)
    return result.error();
  *context = *result;
  return M_DRIVER_STATUS_SUCCESS;
}

M_driver_status_t M_driver_context_destroy(M_driver_context_t context) {
  if (context == nullptr)
    return M_DRIVER_STATUS_BAD_CONTEXT;
  return M_driver_context::destroy(context);
}

M_driver_status_t M_driver_copy_to_device_sync(M_driver_context_t context,
                                               M_driver_memory_view_t dst,
                                               const void *src) {
  if (context == nullptr)
    return M_DRIVER_STATUS_BAD_CONTEXT;
  if (dst == nullptr)
    return M_DRIVER_STATUS_BAD_MEMORY;
  if (dst->size == 0)
    return M_DRIVER_STATUS_SUCCESS;
  if (dst->memory == nullptr)
    return M_DRIVER_STATUS_BAD_MEMORY;
  if (src == nullptr)
    return M_DRIVER_STATUS_INVALID_ARG;
  if (M_driver_status_t status = waitForDispatches(context);
      status != M_DRIVER_STATUS_SUCCESS)
    return status;
  return dst->memory->copyFromHost(dst->memory, dst->offset, src, dst->size);
}

M_driver_status_t M_driver_copy_from_device_sync(M_driver_context_t context,
                                                 void *dst,
                                                 M_driver_memory_view_t src) {
  if (context == nullptr)
    return M_DRIVER_STATUS_BAD_CONTEXT;
  if (src == nullptr)
    return M_DRIVER_STATUS_BAD_MEMORY;
  if (src->size == 0)
    return M_DRIVER_STATUS_SUCCESS;
  if (src->memory == nullptr)
    return M_DRIVER_STATUS_BAD_MEMORY;
  if (dst == nullptr)
    return M_DRIVER_STATUS_INVALID_ARG;
  if (M_driver_status_t status = waitForDispatches(context);
      status != M_DRIVER_STATUS_SUCCESS)
    return status;
  return src->memory->copyToHost(src->memory, src->offset, dst, src->size);
}

M_driver_status_t M_driver_copy_intra_device_sync(M_driver_context_t context,
                                                  M_driver_memory_view_t dst,
                                                  M_driver_memory_view_t src) {
  if (context == nullptr)
    return M_DRIVER_STATUS_BAD_CONTEXT;
  if (dst == nullptr || src == nullptr)
    return M_DRIVER_STATUS_BAD_MEMORY;
  if (dst->size == 0)
    return M_DRIVER_STATUS_SUCCESS;
  if (M_driver_status_t status = waitForDispatches(context);
      status != M_DRIVER_STATUS_SUCCESS)
    return status;
  return M_driver_memory::stagedCopy(dst, src);
}

// QAIC has no peer access between cards, so the copy stages through host
// memory.
M_driver_status_t M_driver_copy_inter_device_sync(
    M_driver_context_t context, M_driver_memory_view_t dst,
    M_driver_memory_view_t src, M_driver_context_t src_context) {
  if (context == nullptr || src_context == nullptr)
    return M_DRIVER_STATUS_BAD_CONTEXT;
  if (dst == nullptr || src == nullptr)
    return M_DRIVER_STATUS_BAD_MEMORY;
  if (dst->size == 0)
    return M_DRIVER_STATUS_SUCCESS;
  // Each side's queue may still be writing `src` or reading `dst`.
  if (M_driver_status_t status = waitForDispatches(src_context);
      status != M_DRIVER_STATUS_SUCCESS)
    return status;
  if (M_driver_status_t status = waitForDispatches(context);
      status != M_DRIVER_STATUS_SUCCESS)
    return status;
  return M_driver_memory::stagedCopy(dst, src);
}

M_driver_status_t M_driver_context_memory_info(M_driver_context_t context,
                                               uint64_t *free,
                                               uint64_t *total) {
  if (context == nullptr)
    return M_DRIVER_STATUS_BAD_CONTEXT;
  if (free == nullptr || total == nullptr)
    return M_DRIVER_STATUS_INVALID_ARG;
  // Once a JIT device exists the runtime owns the DDR, and the device-level
  // query reports none of it free.
  if (context->jitDevice == nullptr)
    return context->device.memoryInfo(free, total);
  const QAICDriver &qaic = context->device.driver.qaic();
  int64_t freeKB = 0;
  int64_t totalKB = 0;
  if (qaic.qaicJitDeviceGetAttribute(context->jitDevice, DEV_ATTR_FREE_DDR_KB,
                                     &freeKB) != QS_SUCCESS ||
      qaic.qaicJitDeviceGetAttribute(context->jitDevice, DEV_ATTR_TOTAL_DDR_KB,
                                     &totalKB) != QS_SUCCESS)
    return M_DRIVER_STATUS_BAD_DEVICE;
  *free = static_cast<uint64_t>(freeKB) * 1024;
  *total = static_cast<uint64_t>(totalKB) * 1024;
  return M_DRIVER_STATUS_SUCCESS;
}

M_driver_status_t M_driver_set_memory_sync(M_driver_context_t context,
                                           M_driver_memory_view_t dst,
                                           uint8_t value) {
  if (context == nullptr)
    return M_DRIVER_STATUS_BAD_CONTEXT;
  if (M_driver_status_t status = waitForDispatches(context);
      status != M_DRIVER_STATUS_SUCCESS)
    return status;
  return M_driver_memory::stagedFill(dst, value, 1);
}

M_driver_status_t M_driver_fill_sync(M_driver_context_t context,
                                     M_driver_memory_view_t dst, uint64_t value,
                                     uint64_t value_size) {
  if (context == nullptr)
    return M_DRIVER_STATUS_BAD_CONTEXT;
  if (value_size != 1 && value_size != 2 && value_size != 4 && value_size != 8)
    return M_DRIVER_STATUS_INVALID_ARG;
  if (dst == nullptr)
    return M_DRIVER_STATUS_BAD_MEMORY;
  if (dst->size == 0)
    return M_DRIVER_STATUS_SUCCESS;
  if (dst->memory == nullptr)
    return M_DRIVER_STATUS_BAD_MEMORY;
  if (dst->size % value_size != 0)
    return M_DRIVER_STATUS_INVALID_ARG;
  if (M_driver_status_t status = waitForDispatches(context);
      status != M_DRIVER_STATUS_SUCCESS)
    return status;
  return M_driver_memory::stagedFill(dst, value, value_size);
}
