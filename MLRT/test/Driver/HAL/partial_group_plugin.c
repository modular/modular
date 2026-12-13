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

/// Exports one of the two symbols of the optional `peer_access` group, so a
/// test can check that the host refuses part of a group. It is not a working
/// plugin.

#include "HAL/M_driver_api.h"

M_driver_status_t M_driver_device_can_access_peer(M_driver_device_t device,
                                                  M_driver_device_t peer,
                                                  bool *out_can_access) {
  (void)device;
  (void)peer;
  (void)out_can_access;
  return M_DRIVER_STATUS_UNIMPLEMENTED;
}
