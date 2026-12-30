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
// Dragonfly device profiling, an extension of the dragonfly HAL plugin.
//
// A context runs at most one profiling session on its device. The session
// covers the work submitted between its start and stop, and stopping it writes
// the SDK's dump.
//
//===----------------------------------------------------------------------===//

#ifndef TARGET_LIB_DRAGONFLY_M_DRIVER_DRAGONFLY_PROFILING_H
#define TARGET_LIB_DRAGONFLY_M_DRIVER_DRAGONFLY_PROFILING_H

#include "HAL/M_driver_api.h"

#include <cstdint>

#ifdef __cplusplus
extern "C" {
#endif

/// Starts a session on `context`'s device at `level`, collecting `type` (the
/// SDK's `QAicProfilingTypeEnum`). Work submitted before the start stays out
/// of the session.
/// `file_name_prefix` and `profiling_dir` may be null for the SDK's defaults.
/// Fails with M_DRIVER_STATUS_INVALID_ARG while a session is running.
M_DRIVER_API_EXPORT
M_driver_status_t
M_driver_dragonfly_profiling_start(M_driver_context_t context, uint32_t level,
                                   uint32_t type, const char *file_name_prefix,
                                   const char *profiling_dir);

/// Stops `context`'s session once the work submitted so far has finished, and
/// writes its dump. Fails with M_DRIVER_STATUS_INVALID_ARG without one.
/// Destroying a context also stops its session.
M_DRIVER_API_EXPORT
M_driver_status_t M_driver_dragonfly_profiling_stop(M_driver_context_t context);

/// Sets `*active` to whether `context` has a session running.
M_DRIVER_API_EXPORT
M_driver_status_t
M_driver_dragonfly_profiling_active(M_driver_context_t context, bool *active);

#ifdef __cplusplus
}
#endif

#endif // TARGET_LIB_DRAGONFLY_M_DRIVER_DRAGONFLY_PROFILING_H
