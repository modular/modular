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

#include "M_driver_dragonfly_queue.h"

#include "Queue.h"

M_driver_status_t M_driver_dragonfly_queue_execute(
    M_driver_queue_t queue, M_driver_function_t function,
    const M_driver_dragonfly_launch_t *launch, void **args,
    const uint64_t *arg_sizes, uint32_t num_args) {
  if (queue == nullptr)
    return M_DRIVER_STATUS_BAD_QUEUE;
  if (launch == nullptr)
    return M_DRIVER_STATUS_INVALID_ARG;
  return queue->execute(function, *launch, args, arg_sizes, num_args);
}

uint64_t M_driver_dragonfly_kernel_launch_count(void) {
  return M_driver_queue::kernelLaunchCount();
}

uint64_t M_driver_dragonfly_in_band_copy_count(void) {
  return M_driver_queue::inBandCopyCount();
}
