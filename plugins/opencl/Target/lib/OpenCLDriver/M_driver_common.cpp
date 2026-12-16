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
// `M_driver_status_message`, mirroring `HAL/M_driver_common.h`. This plugin
// returns only standard codes. A backend that adds custom ones counts down
// from `M_DRIVER_STATUS_CUSTOM_CODES_BASE` and maps them here too, or uses
// `M::Target::CustomStatus` from `Target/lib/Support/Utils.h`.
//
//===----------------------------------------------------------------------===//

#include "HAL/M_driver_api.h"
#include "Target/lib/Support/StandardStatus.h"
#include "Target/lib/Support/Utils.h"

M_driver_status_t
M_driver_status_message([[maybe_unused]] M_driver_driver_t driver,
                        M_driver_status_t status, char *message_buffer,
                        int64_t message_buffer_size) {
  if (message_buffer == nullptr || message_buffer_size <= 0)
    return M_DRIVER_STATUS_ARGUMENT_OUT_OF_RANGE;

  // Positive codes are reserved for warnings and information, none of which
  // this plugin produces.
  if (status > 0)
    return M_DRIVER_STATUS_ARGUMENT_OUT_OF_RANGE;

  // `standardStatusMessages` is indexed by the negated code and covers every
  // standard code through `M_DRIVER_STATUS_UNIMPLEMENTED`.
  if (status > -M_DRIVER_NUM_STANDARD_STATUS_CODES) {
    M::Target::copyStatusMessage(message_buffer, message_buffer_size,
                                 standardStatusMessages[-status]);
    return M_DRIVER_STATUS_SUCCESS;
  }

  return M_DRIVER_STATUS_ARGUMENT_OUT_OF_RANGE;
}
