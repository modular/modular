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
#include "HAL/M_driver_api.h"
#include "Target/lib/Support/StandardStatus.h"
#include "Target/lib/Support/Utils.h"

M_driver_status_t
M_driver_status_message([[maybe_unused]] M_driver_driver_t driver,
                        M_driver_status_t status, char *message_buffer,
                        int64_t message_buffer_size) {
  if (message_buffer_size <= 0) {
    return M_DRIVER_STATUS_ARGUMENT_OUT_OF_RANGE;
  }
  if (status > 0) {
    return M_DRIVER_STATUS_ARGUMENT_OUT_OF_RANGE;

  } else if (status > -M_DRIVER_NUM_STANDARD_STATUS_CODES) {
    M::Target::copyStatusMessage(message_buffer, message_buffer_size,
                                 standardStatusMessages[-status]);
    return M_DRIVER_STATUS_SUCCESS;

  } else if (status > M_DRIVER_STATUS_CUSTOM_CODES_BASE) {
    return M_DRIVER_STATUS_ARGUMENT_OUT_OF_RANGE;

  } else if (status > (M_DRIVER_STATUS_CUSTOM_CODES_BASE -
                       M_DRIVER_NUM_CUSTOM_STATUS_CODES)) {
    M::Target::copyStatusMessage(
        message_buffer, message_buffer_size,
        customStatusMessages[-status + M_DRIVER_STATUS_CUSTOM_CODES_BASE]);
    return M_DRIVER_STATUS_SUCCESS;

  } else {
    return M_DRIVER_STATUS_ARGUMENT_OUT_OF_RANGE;
  }
}
