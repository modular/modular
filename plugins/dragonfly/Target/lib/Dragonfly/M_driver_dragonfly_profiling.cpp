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

#include "M_driver_dragonfly_profiling.h"

#include "Context.h"
#include "Error.h"
#include "Queue.h"

#include <mutex>

namespace {

// Calls `fn` once the work already submitted has finished, holding later
// submits until it returns. The SDK attributes a session's dump to the work the
// device runs while the session is open.
M_driver_status_t
afterSubmitted(M_driver_context_t context,
               llvm::function_ref<M_driver_status_t(M_driver_status_t)> fn) {
  M_driver_queue *queue = context->liveQueue();
  return queue == nullptr ? fn(M_DRIVER_STATUS_SUCCESS)
                          : queue->whileDrained(fn);
}

} // namespace

DriverResult<QAicProfilingHandle *>
M_driver_context::startProfiling(uint32_t level,
                                 const QAicJitProfilingProperties_t &props) {
  DriverResult<QAicDevice *> dev = ensureJitDevice();
  if (!dev)
    return tl::unexpected(dev.error());
  std::lock_guard<std::mutex> lock(profilingMutex);
  if (profiling != nullptr)
    return tl::unexpected(M_DRIVER_STATUS_INVALID_ARG);
  QAicProfilingHandle *session = nullptr;
  M_driver_status_t status =
      afterSubmitted(this, [&](M_driver_status_t waited) -> M_driver_status_t {
        if (waited != M_DRIVER_STATUS_SUCCESS)
          return waited;
        if (QStatus started = device.driver.qaic().qaicJitProfilingStart(
                &session, *dev, level, props);
            started != QS_SUCCESS)
          return qStatusToMDriverStatus(started);
        profiling.store(session);
        return M_DRIVER_STATUS_SUCCESS;
      });
  if (status != M_DRIVER_STATUS_SUCCESS)
    return tl::unexpected(status);
  return session;
}

M_driver_status_t
M_driver_context::stopProfiling(QAicProfilingHandle *session) {
  // Held until the SDK has stopped the session, in order to keep a start from
  // opening another one meanwhile.
  std::lock_guard<std::mutex> lock(profilingMutex);
  QAicProfilingHandle *running = profiling.load();
  if (running == nullptr || (session != nullptr && running != session))
    return M_DRIVER_STATUS_INVALID_ARG;
  QAicProfilingHandle *stopping = profiling.exchange(nullptr);
  return afterSubmitted(
      this, [&](M_driver_status_t waited) -> M_driver_status_t {
        QStatus status = device.driver.qaic().qaicJitProfilingStop(stopping);
        if (status != QS_SUCCESS)
          return qStatusToMDriverStatus(status);
        return waited;
      });
}

M_driver_status_t
M_driver_dragonfly_profiling_start(M_driver_context_t context, uint32_t level,
                                   uint32_t type, const char *file_name_prefix,
                                   const char *profiling_dir) {
  if (context == nullptr)
    return M_DRIVER_STATUS_BAD_CONTEXT;
  QAicJitProfilingProperties_t props = {};
  props.type = static_cast<QAicProfilingTypeEnum>(type);
  props.fileNamePrefix = file_name_prefix;
  props.profilingDir = profiling_dir;
  DriverResult<QAicProfilingHandle *> session =
      context->startProfiling(level, props);
  return session ? M_DRIVER_STATUS_SUCCESS : session.error();
}

M_driver_status_t
M_driver_dragonfly_profiling_stop(M_driver_context_t context) {
  if (context == nullptr)
    return M_DRIVER_STATUS_BAD_CONTEXT;
  return context->stopProfiling();
}

M_driver_status_t
M_driver_dragonfly_profiling_active(M_driver_context_t context, bool *active) {
  if (context == nullptr)
    return M_DRIVER_STATUS_BAD_CONTEXT;
  if (active == nullptr)
    return M_DRIVER_STATUS_INVALID_ARG;
  // Reads without `profilingMutex`, which a stop holds across a device wait
  // that never returns once the device faults.
  *active = context->profiling.load() != nullptr;
  return M_DRIVER_STATUS_SUCCESS;
}
