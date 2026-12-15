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

#ifndef TARGET_LIB_DRAGONFLY_EVENT_H
#define TARGET_LIB_DRAGONFLY_EVENT_H

#include "Context.h"
#include "Error.h"
#include "HAL/M_driver_event.h"

#include <functional>
#include <memory>
#include <mutex>

// A HAL event is the completion of the last dispatch its queue had submitted
// when it was recorded. An event that was never recorded, or recorded on a
// queue with no dispatch outstanding, is already complete, matching the other
// plugins.
struct M_driver_event {
  [[nodiscard]] static DriverResult<M_driver_event_t>
  create(M_driver_context_t ctx);

  static M_driver_status_t destroy(M_driver_event_t event);

  // Doesn't block. The chip's one stream finishes the queue's dispatches in
  // order, so the last one outstanding covers all of them. The deferred host
  // copies made so far land when the event is waited on.
  M_driver_status_t record(M_driver_queue_t queue);

  M_driver_status_t synchronize();

  M_driver_status_t query(bool *isReady);

  // Calls `fn` with the queue the event was last recorded on, which can't be
  // destroyed during the call. Passes null if the event was never recorded or
  // that queue is gone.
  M_driver_status_t withRecordedQueue(
      const std::function<M_driver_status_t(M_driver_queue *)> &fn);

private:
  std::shared_ptr<const DragonflyCompletion> recorded();
  // Lands the deferred host copies made before the record.
  M_driver_status_t landHostCopies();

  std::mutex mutex;
  // Guarded by `mutex`; null means there is nothing to wait for.
  std::shared_ptr<const DragonflyCompletion> completion;
  // Guarded by `mutex`.
  std::shared_ptr<DragonflyQueueLink> queueLink;
  uint64_t hostCopySeq = 0;
};

#endif // TARGET_LIB_DRAGONFLY_EVENT_H
