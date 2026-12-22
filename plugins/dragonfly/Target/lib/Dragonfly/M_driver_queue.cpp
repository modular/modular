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

#include "Error.h"
#include "Event.h"
#include "HAL/M_driver_api.h"
#include "Queue.h"

#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

M_driver_status_t M_driver_queue_create(M_driver_context_t context,
                                        M_driver_queue_t *queue) {
  if (queue == nullptr)
    return M_DRIVER_STATUS_INVALID_ARG;
  DriverResult<M_driver_queue_t> result = M_driver_queue::create(context);
  if (!result)
    return result.error();
  *queue = *result;
  return M_DRIVER_STATUS_SUCCESS;
}

M_driver_status_t M_driver_queue_destroy(M_driver_context_t context,
                                         M_driver_queue_t queue) {
  return M_driver_queue::destroy(context, queue);
}

namespace {

// The vendor copies are blocking host calls, so a copy that must follow the
// queue's dispatches drains them first.
M_driver_status_t drainDispatches(M_driver_queue_t queue) {
  if (queue == nullptr)
    return M_DRIVER_STATUS_BAD_QUEUE;
  return queue->synchronize();
}

bool viewInBounds(M_driver_memory_view_t view) {
  return view->offset <= view->memory->byteSize &&
         view->size <= view->memory->byteSize - view->offset;
}

bool isPinned(M_driver_memory_view_t view) {
  return view->memory->hostPtr != nullptr;
}

uint8_t *hostBytes(M_driver_memory_view_t view) {
  return static_cast<uint8_t *>(view->memory->hostPtr) + view->offset;
}

uint64_t bufOffset(M_driver_memory_view_t view) {
  return view->memory->bufOffset + view->offset;
}

// Whether a copy between pinned host memory and `dev` runs as a copy command
// on `queue`'s stream. Only the SoC's own plain device buffers take one.
bool takesInBandCopy(M_driver_queue_t queue, M_driver_memory_view_t dev) {
  const M_driver_memory *mem = dev->memory;
  return queue->inBandHostCopies() && mem->buf != nullptr && !mem->qshmem &&
         mem->ctx == queue->ctx;
}

// Enqueues a copy of the pinned memory at `src` into `dst`, after the
// deferred copies that write the source or read the destination.
M_driver_status_t copyToDeviceInBand(M_driver_queue_t queue,
                                     M_driver_memory_view_t dst,
                                     const void *src) {
  QAicBuf *buf = dst->memory->buf;
  if (M_driver_status_t status =
          queue->flushHostCopiesTouching({buf}, src, dst->size);
      status != M_DRIVER_STATUS_SUCCESS)
    return status;
  return queue->submitHostCopy(buf, bufOffset(dst), const_cast<void *>(src),
                               dst->size, Q_DIR_TO_DEV);
}

// Enqueues a copy of `src` into the pinned memory at `dst`, after the deferred
// copies into `dst`, so an earlier one lands before this one overwrites it.
M_driver_status_t copyToHostInBand(M_driver_queue_t queue, void *dst,
                                   M_driver_memory_view_t src) {
  if (M_driver_status_t status =
          queue->flushHostCopiesTouching({}, dst, src->size);
      status != M_DRIVER_STATUS_SUCCESS)
    return status;
  return queue->submitHostCopy(src->memory->buf, bufOffset(src), dst, src->size,
                               Q_DIR_FROM_DEV);
}

// A copy command that fails falls back to the out-of-band copy, which still
// moves the data. The debug log is what shows a queue whose copies stopped
// going in band.
bool inBandCopySucceeded(M_driver_queue_t queue, M_driver_status_t status) {
  if (status == M_DRIVER_STATUS_SUCCESS)
    return true;
  QAICLogHandle *log = queue->ctx->logHandle.get();
  if (log != nullptr && log->enabled(QL_DEBUG))
    log->write(QL_DEBUG, "in-band host copy failed with status " +
                             std::to_string(static_cast<int>(status)) +
                             "; using the out-of-band copy");
  return false;
}

// A host write lands immediately. It waits for the submissions that map its
// destination, the deferred copies that read the destination or write the
// source, and the in-band copies when either side is pinned.
M_driver_status_t orderHostWrite(M_driver_queue_t queue,
                                 M_driver_memory_view_t dst,
                                 const void *src = nullptr,
                                 uint64_t srcSize = 0) {
  if (queue == nullptr)
    return M_DRIVER_STATUS_BAD_QUEUE;
  if (!M_driver_queue::asyncHostCopies())
    return queue->synchronize();
  if (queue->inBandHostCopies() &&
      (isPinned(dst) ||
       (src != nullptr && M_driver_memory::isPinnedHostRange(src, srcSize)))) {
    if (M_driver_status_t status = queue->waitForInBandCopies();
        status != M_DRIVER_STATUS_SUCCESS)
      return status;
  }
  if (isPinned(dst)) {
    if (M_driver_status_t status =
            queue->flushHostCopiesTouching({}, hostBytes(dst), dst->size);
        status != M_DRIVER_STATUS_SUCCESS)
      return status;
    return queue->flushHostCopiesTouching({}, src, srcSize);
  }
  QAicBuf *buf = dst->memory->buf;
  if (buf == nullptr)
    return M_DRIVER_STATUS_SUCCESS;
  if (M_driver_status_t status =
          queue->flushHostCopiesTouching({buf}, src, srcSize);
      status != M_DRIVER_STATUS_SUCCESS)
    return status;
  return queue->waitForBufferIdle(buf);
}

// The host may read pinned memory only after an event or synchronize, so a
// copy into it is a copy command on the queue's stream, or deferred where the
// buffer takes none. Pageable memory is read on return.
M_driver_status_t copyToHost(M_driver_queue_t queue, void *dst,
                             M_driver_memory_view_t src) {
  if (!viewInBounds(src))
    return M_DRIVER_STATUS_INVALID_ARG;
  if (src->size == 0)
    return M_DRIVER_STATUS_SUCCESS;
  if (M_driver_queue::asyncHostCopies() && !isPinned(src) &&
      src->memory->buf != nullptr &&
      M_driver_memory::isPinnedHostRange(dst, src->size)) {
    if (takesInBandCopy(queue, src) &&
        inBandCopySucceeded(queue, copyToHostInBand(queue, dst, src)))
      return M_DRIVER_STATUS_SUCCESS;
    return queue->deferCopyToHost(src->memory->buf, bufOffset(src), dst,
                                  src->size);
  }
  if (M_driver_status_t status = drainDispatches(queue);
      status != M_DRIVER_STATUS_SUCCESS)
    return status;
  return src->memory->copyToHost(src->memory, src->offset, dst, src->size);
}

} // namespace

M_driver_status_t M_driver_queue_copy_to_device(M_driver_queue_t queue,
                                                M_driver_memory_view_t dst,
                                                const void *src) {
  if (queue == nullptr)
    return M_DRIVER_STATUS_BAD_QUEUE;
  if (dst == nullptr)
    return M_DRIVER_STATUS_BAD_MEMORY;
  if (dst->size == 0)
    return M_DRIVER_STATUS_SUCCESS;
  if (dst->memory == nullptr)
    return M_DRIVER_STATUS_BAD_MEMORY;
  if (!viewInBounds(dst))
    return M_DRIVER_STATUS_INVALID_ARG;
  // Pinned memory stays unchanged until an event or synchronize, so the
  // device can read it after this returns. Pageable memory is copied now.
  if (takesInBandCopy(queue, dst) &&
      M_driver_memory::isPinnedHostRange(src, dst->size) &&
      inBandCopySucceeded(queue, copyToDeviceInBand(queue, dst, src)))
    return M_DRIVER_STATUS_SUCCESS;
  if (M_driver_status_t status = orderHostWrite(queue, dst, src, dst->size);
      status != M_DRIVER_STATUS_SUCCESS)
    return status;
  return dst->memory->copyFromHost(dst->memory, dst->offset, src, dst->size);
}

M_driver_status_t M_driver_queue_copy_from_device(M_driver_queue_t queue,
                                                  void *dst,
                                                  M_driver_memory_view_t src) {
  if (queue == nullptr)
    return M_DRIVER_STATUS_BAD_QUEUE;
  if (src == nullptr)
    return M_DRIVER_STATUS_BAD_MEMORY;
  if (src->size == 0)
    return M_DRIVER_STATUS_SUCCESS;
  if (src->memory == nullptr)
    return M_DRIVER_STATUS_BAD_MEMORY;
  if (!viewInBounds(src))
    return M_DRIVER_STATUS_INVALID_ARG;
  if (isPinned(src)) {
    // Host to host: only host copies into either side order it.
    if (M_driver_status_t status = queue->waitForInBandCopies();
        status != M_DRIVER_STATUS_SUCCESS)
      return status;
    if (M_driver_status_t status =
            queue->flushHostCopiesTouching({}, hostBytes(src), src->size);
        status != M_DRIVER_STATUS_SUCCESS)
      return status;
    if (M_driver_status_t status =
            queue->flushHostCopiesTouching({}, dst, src->size);
        status != M_DRIVER_STATUS_SUCCESS)
      return status;
    return src->memory->copyToHost(src->memory, src->offset, dst, src->size);
  }
  return copyToHost(queue, dst, src);
}

M_driver_status_t M_driver_queue_copy_intra_device(M_driver_queue_t queue,
                                                   M_driver_memory_view_t dst,
                                                   M_driver_memory_view_t src) {
  if (queue == nullptr)
    return M_DRIVER_STATUS_BAD_QUEUE;
  if (dst == nullptr || src == nullptr)
    return M_DRIVER_STATUS_BAD_MEMORY;
  if (dst->size == 0)
    return M_DRIVER_STATUS_SUCCESS;
  if (dst->memory == nullptr || src->memory == nullptr)
    return M_DRIVER_STATUS_BAD_MEMORY;
  if (!viewInBounds(dst) || !viewInBounds(src))
    return M_DRIVER_STATUS_INVALID_ARG;
  if (M_driver_queue::asyncHostCopies()) {
    // A pinned side is host memory: device to pinned is a copy to the host,
    // pinned to device a host write.
    if (isPinned(dst) && !isPinned(src)) {
      if (dst->size != src->size)
        return M_DRIVER_STATUS_INVALID_ARG;
      return copyToHost(queue, hostBytes(dst), src);
    }
    if (isPinned(src)) {
      if (dst->size == src->size && !isPinned(dst) &&
          takesInBandCopy(queue, dst) &&
          inBandCopySucceeded(queue,
                              copyToDeviceInBand(queue, dst, hostBytes(src))))
        return M_DRIVER_STATUS_SUCCESS;
      if (M_driver_status_t status =
              orderHostWrite(queue, dst, hostBytes(src), src->size);
          status != M_DRIVER_STATUS_SUCCESS)
        return status;
      return M_driver_memory::stagedCopy(dst, src);
    }
  }
  if (M_driver_status_t status = drainDispatches(queue);
      status != M_DRIVER_STATUS_SUCCESS)
    return status;
  return M_driver_memory::stagedCopy(dst, src);
}

M_driver_status_t M_driver_queue_copy_inter_device(
    M_driver_queue_t queue, M_driver_memory_view_t dst,
    M_driver_memory_view_t src, M_driver_context_t src_context) {
  if (queue == nullptr)
    return M_DRIVER_STATUS_BAD_QUEUE;
  if (src_context == nullptr)
    return M_DRIVER_STATUS_BAD_CONTEXT;
  if (dst == nullptr || src == nullptr)
    return M_DRIVER_STATUS_BAD_MEMORY;
  if (dst->size == 0)
    return M_DRIVER_STATUS_SUCCESS;
  // A copy between two SoCs' device buffers runs on both streams.
  M_driver_queue *srcQueue = src_context->liveQueue();
  if (M_driver_queue::asyncHostCopies() && srcQueue != nullptr &&
      srcQueue != queue &&
      src_context->device.qaicId() != queue->ctx->device.qaicId() &&
      dst->memory != nullptr && src->memory != nullptr && !isPinned(dst) &&
      !isPinned(src) && dst->memory->buf != nullptr &&
      src->memory->buf != nullptr) {
    if (dst->size != src->size || !viewInBounds(dst) || !viewInBounds(src))
      return M_DRIVER_STATUS_INVALID_ARG;
    return queue->copyFromQueue(srcQueue, src->memory->buf, bufOffset(src),
                                dst->memory->buf, bufOffset(dst), dst->size);
  }
  // The host-staged copy below is immediate, so it must wait for this queue's
  // earlier dispatches, which may still read `dst`. As on the other plugins,
  // ordering against the producer of `src` is the caller's job.
  if (M_driver_status_t status = queue->synchronize();
      status != M_DRIVER_STATUS_SUCCESS)
    return status;
  return M_driver_memory::stagedCopy(dst, src);
}

M_driver_status_t M_driver_queue_set_memory(M_driver_queue_t queue,
                                            M_driver_memory_view_t dst,
                                            uint8_t value) {
  if (dst == nullptr)
    return M_DRIVER_STATUS_BAD_MEMORY;
  if (dst->size == 0)
    return M_DRIVER_STATUS_SUCCESS;
  if (dst->memory == nullptr)
    return M_DRIVER_STATUS_BAD_MEMORY;
  if (M_driver_status_t status = orderHostWrite(queue, dst);
      status != M_DRIVER_STATUS_SUCCESS)
    return status;
  return M_driver_memory::stagedFill(dst, value, 1);
}

M_driver_status_t M_driver_queue_fill(M_driver_queue_t queue,
                                      M_driver_memory_view_t dst,
                                      uint64_t value, uint64_t value_size) {
  // Contract: `value_size` must be one of {1, 2, 4, 8} and `dst->size` must be
  // a whole multiple of it.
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
  if (M_driver_status_t status = orderHostWrite(queue, dst);
      status != M_DRIVER_STATUS_SUCCESS)
    return status;
  return M_driver_memory::stagedFill(dst, value, value_size);
}

M_driver_status_t
M_driver_queue_execute(M_driver_queue_t queue, M_driver_function_t function,
                       M_driver_queue_execute_config_t *config, void **args,
                       uint64_t *arg_sizes, uint32_t num_args) {
  if (queue == nullptr)
    return M_DRIVER_STATUS_BAD_QUEUE;
  if (config == nullptr)
    return M_DRIVER_STATUS_INVALID_ARG;
  if (config->mode != M_DRIVER_QUEUE_EXECUTE_MODE_NPU)
    return M_DRIVER_STATUS_EXECUTE_MODE_NOT_SUPPORTED;
  M_driver_dragonfly_launch_t launch = {.core_mask =
                                            config->config.npu.cuBitmask,
                                        .thread_mask = 0,
                                        .core_thread_masks = nullptr,
                                        .arg_kinds = nullptr};
  return queue->execute(function, launch, args, arg_sizes, num_args);
}

M_driver_status_t M_driver_queue_record_event(M_driver_queue_t queue,
                                              M_driver_event_t event) {
  if (queue == nullptr)
    return M_DRIVER_STATUS_BAD_QUEUE;
  if (event == nullptr)
    return M_DRIVER_STATUS_BAD_EVENT;
  return event->record(queue);
}

M_driver_status_t M_driver_queue_wait_for_events(M_driver_queue_t queue,
                                                 M_driver_event_t *events,
                                                 uint32_t num_events) {
  if (queue == nullptr)
    return M_DRIVER_STATUS_BAD_QUEUE;
  if (events == nullptr && num_events > 0)
    return M_DRIVER_STATUS_BAD_EVENT;

  for (uint32_t i = 0; i < num_events; ++i) {
    if (events[i] == nullptr)
      return M_DRIVER_STATUS_BAD_EVENT;
    bool ordered = false;
    M_driver_status_t status =
        events[i]->withRecordedQueue([&](M_driver_queue *recordedOn) {
          // The queue's own stream already follows its own events.
          if (recordedOn == queue) {
            ordered = true;
            return M_DRIVER_STATUS_SUCCESS;
          }
          if (!M_driver_queue::asyncHostCopies() || recordedOn == nullptr)
            return M_DRIVER_STATUS_SUCCESS;
          // An event from another SoC's live queue orders this queue on the
          // device.
          ordered = true;
          return queue->fenceAfter(recordedOn);
        });
    if (status == M_DRIVER_STATUS_SUCCESS && !ordered)
      status = events[i]->synchronize();
    if (status != M_DRIVER_STATUS_SUCCESS)
      return status;
  }
  return M_DRIVER_STATUS_SUCCESS;
}

M_driver_status_t M_driver_queue_synchronize(M_driver_queue_t queue) {
  if (queue == nullptr)
    return M_DRIVER_STATUS_BAD_QUEUE;
  return queue->synchronize();
}

M_driver_status_t M_driver_queue_property(M_driver_queue_t queue,
                                          const char *property_name,
                                          void *value) {
  if (queue == nullptr)
    return M_DRIVER_STATUS_BAD_QUEUE;
  if (property_name == nullptr || value == nullptr)
    return M_DRIVER_STATUS_INVALID_ARG;

  if (std::strcmp(property_name,
                  M_DRIVER_DRAGONFLY_QUEUE_PROPERTY_IN_BAND_COPIES) == 0) {
    *static_cast<bool *>(value) = queue->inBandHostCopies();
    return M_DRIVER_STATUS_SUCCESS;
  }
  return M_DRIVER_STATUS_UNKNOWN_PROPERTY_NAME;
}

M_driver_status_t M_driver_queue_is_stream(M_driver_queue_t queue,
                                           bool *is_stream) {
  if (queue == nullptr)
    return M_DRIVER_STATUS_BAD_QUEUE;
  if (is_stream == nullptr)
    return M_DRIVER_STATUS_INVALID_ARG;

  // The queue's dispatches and its copies of pinned memory go on its own
  // stream in submission order, and its other host-side copies and fills
  // drain them first. Reporting it as a stream lets the HAL rely on that
  // ordering instead of inserting per-op event waits.
  *is_stream = true;
  return M_DRIVER_STATUS_SUCCESS;
}
