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

#include "Event.h"
#include "Queue.h"

#include "HAL/M_driver_api.h"

#include <new>

DriverResult<M_driver_event_t> M_driver_event::create(M_driver_context_t ctx) {
  if (ctx == nullptr)
    return tl::unexpected(M_DRIVER_STATUS_BAD_CONTEXT);
  auto *event = new (std::nothrow) M_driver_event();
  if (event == nullptr)
    return tl::unexpected(M_DRIVER_STATUS_OUT_OF_MEMORY);
  return event;
}

M_driver_status_t M_driver_event::destroy(M_driver_event_t event) {
  if (event == nullptr)
    return M_DRIVER_STATUS_BAD_EVENT;
  delete event;
  return M_DRIVER_STATUS_SUCCESS;
}

M_driver_status_t M_driver_event::record(M_driver_queue_t queue) {
  if (queue == nullptr)
    return M_DRIVER_STATUS_BAD_QUEUE;
  std::shared_ptr<const DragonflyCompletion> latest = queue->latestPending();
  uint64_t seq = queue->hostCopyPosition();
  std::lock_guard<std::mutex> lock(mutex);
  completion = std::move(latest);
  queueLink = queue->link;
  hostCopySeq = seq;
  return M_DRIVER_STATUS_SUCCESS;
}

M_driver_status_t M_driver_event::withRecordedQueue(
    const std::function<M_driver_status_t(M_driver_queue *)> &fn) {
  std::shared_ptr<DragonflyQueueLink> link;
  {
    std::lock_guard<std::mutex> lock(mutex);
    link = queueLink;
  }
  if (link == nullptr)
    return fn(nullptr);
  std::lock_guard<std::mutex> lock(link->mutex);
  return fn(link->queue);
}

M_driver_status_t M_driver_event::landHostCopies() {
  uint64_t seq = 0;
  {
    std::lock_guard<std::mutex> lock(mutex);
    seq = hostCopySeq;
  }
  if (seq == 0)
    return M_DRIVER_STATUS_SUCCESS;
  // A destroyed queue has already landed its copies.
  return withRecordedQueue([&](M_driver_queue *recordedOn) {
    return recordedOn == nullptr ? M_DRIVER_STATUS_SUCCESS
                                 : recordedOn->flushHostCopies(seq);
  });
}

std::shared_ptr<const DragonflyCompletion> M_driver_event::recorded() {
  std::lock_guard<std::mutex> lock(mutex);
  return completion;
}

M_driver_status_t M_driver_event::synchronize() {
  std::shared_ptr<const DragonflyCompletion> recordedCompletion = recorded();
  if (recordedCompletion != nullptr) {
    if (M_driver_status_t status = recordedCompletion->wait();
        status != M_DRIVER_STATUS_SUCCESS)
      return status;
  }
  return landHostCopies();
}

M_driver_status_t M_driver_event::query(bool *isReady) {
  if (isReady == nullptr)
    return M_DRIVER_STATUS_INVALID_ARG;
  std::shared_ptr<const DragonflyCompletion> recordedCompletion = recorded();
  if (recordedCompletion == nullptr) {
    *isReady = true;
    return landHostCopies();
  }
  DriverResult<bool> done = recordedCompletion->isDone();
  if (!done)
    return done.error();
  *isReady = *done;
  // The work the copies follow is done, so landing them doesn't wait.
  return *done ? landHostCopies() : M_DRIVER_STATUS_SUCCESS;
}

// ----- C ABI ---------------------------------------------------------------

M_driver_status_t M_driver_event_create(M_driver_context_t context,
                                        M_driver_event_flags_t flags,
                                        M_driver_event_t *event) {
  if (event == nullptr)
    return M_DRIVER_STATUS_INVALID_ARG;
  if (flags & ~M_DRIVER_EVENT_FLAGS_ALL)
    return M_DRIVER_STATUS_INVALID_ARG;
  // No flag changes the representation: a JIT semaphore is queryable from the
  // host, so CPU_VISIBLE is always satisfied.
  DriverResult<M_driver_event_t> result = M_driver_event::create(context);
  if (!result)
    return result.error();
  *event = *result;
  return M_DRIVER_STATUS_SUCCESS;
}

M_driver_status_t M_driver_event_destroy(M_driver_context_t context,
                                         M_driver_event_t event) {
  if (context == nullptr)
    return M_DRIVER_STATUS_BAD_CONTEXT;
  return M_driver_event::destroy(event);
}

M_driver_status_t M_driver_event_synchronize(M_driver_context_t context,
                                             M_driver_event_t event) {
  if (context == nullptr)
    return M_DRIVER_STATUS_BAD_CONTEXT;
  if (event == nullptr)
    return M_DRIVER_STATUS_BAD_EVENT;
  return event->synchronize();
}

M_driver_status_t M_driver_is_event_ready(M_driver_context_t context,
                                          M_driver_event_t event,
                                          bool *is_ready) {
  if (context == nullptr)
    return M_DRIVER_STATUS_BAD_CONTEXT;
  if (event == nullptr)
    return M_DRIVER_STATUS_BAD_EVENT;
  return event->query(is_ready);
}
