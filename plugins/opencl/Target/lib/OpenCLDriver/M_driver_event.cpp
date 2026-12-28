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
// Event entry points, mirroring `HAL/M_driver_event.h`. `M_driver_event` in
// `Context.h` describes how a re-recordable HAL event maps onto single-shot
// OpenCL markers.
//
//===----------------------------------------------------------------------===//

#include "HAL/M_driver_event.h"

#include "Context.h"
#include "Status.h"

#include <new>

M_driver_status_t M_driver_event_create(M_driver_context_t context,
                                        M_driver_event_flags_t flags,
                                        M_driver_event_t *event) {
  if (context == nullptr)
    return M_DRIVER_STATUS_BAD_CONTEXT;
  if (flags & ~M_DRIVER_EVENT_FLAGS_ALL)
    return M_DRIVER_STATUS_INVALID_ARG;
  if (event == nullptr)
    return M_DRIVER_STATUS_INVALID_ARG;

  // Every OpenCL event can be waited on from the host, so
  // M_DRIVER_EVENT_FLAG_CPU_VISIBLE needs nothing extra.
  auto *created = new (std::nothrow) M_driver_event{context->api};
  if (created == nullptr)
    return M_DRIVER_STATUS_OUT_OF_MEMORY;
  *event = created;
  return M_DRIVER_STATUS_SUCCESS;
}

M_driver_status_t M_driver_event_destroy(M_driver_context_t context,
                                         M_driver_event_t event) {
  if (context == nullptr)
    return M_DRIVER_STATUS_BAD_CONTEXT;
  if (event == nullptr)
    return M_DRIVER_STATUS_BAD_EVENT;
  cl_int err = CL_SUCCESS;
  if (event->marker != nullptr)
    err = event->api->clReleaseEvent(event->marker);
  delete event;
  return toDriverStatus(err);
}

M_driver_status_t M_driver_event_synchronize(M_driver_context_t context,
                                             M_driver_event_t event) {
  if (context == nullptr)
    return M_DRIVER_STATUS_BAD_CONTEXT;
  if (event == nullptr)
    return M_DRIVER_STATUS_BAD_EVENT;
  if (event->marker == nullptr)
    return M_DRIVER_STATUS_SUCCESS;
  return toDriverStatus(event->api->clWaitForEvents(1, &event->marker));
}

M_driver_status_t M_driver_is_event_ready(M_driver_context_t context,
                                          M_driver_event_t event,
                                          bool *is_ready) {
  if (context == nullptr)
    return M_DRIVER_STATUS_BAD_CONTEXT;
  if (event == nullptr)
    return M_DRIVER_STATUS_BAD_EVENT;
  if (is_ready == nullptr)
    return M_DRIVER_STATUS_INVALID_ARG;
  if (event->marker == nullptr) {
    *is_ready = true;
    return M_DRIVER_STATUS_SUCCESS;
  }

  cl_int executionStatus = CL_QUEUED;
  if (cl_int err = event->api->clGetEventInfo(
          event->marker, CL_EVENT_COMMAND_EXECUTION_STATUS,
          sizeof(executionStatus), &executionStatus, nullptr))
    return toDriverStatus(err);
  // A negative status is the error code the command terminated with.
  if (executionStatus < 0)
    return toDriverStatus(executionStatus);
  *is_ready = executionStatus == CL_COMPLETE;
  return M_DRIVER_STATUS_SUCCESS;
}
