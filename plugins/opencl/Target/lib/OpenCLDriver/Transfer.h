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
// Copies and fills on USM pointers, shared by the queue entry points, which
// enqueue on the HAL queue's `cl_command_queue` without blocking, and the
// `*_sync` entry points, which block on the context's internal queue.
//
//===----------------------------------------------------------------------===//

#ifndef PLUGINS_OPENCL_TARGET_LIB_OPENCLDRIVER_TRANSFER_H
#define PLUGINS_OPENCL_TARGET_LIB_OPENCLDRIVER_TRANSFER_H

#include "Context.h"
#include "HAL/M_driver_common.h"

#include <CL/cl.h>

#include <cstdint>

/// Where a transfer runs: the command queue and whether the call returns only
/// after the transfer completed.
struct TransferQueue {
  M_driver_context_t context;
  cl_command_queue queue;
  bool blocking;
};

/// Copies host memory into `dst`.
M_driver_status_t copyToDevice(const TransferQueue &queue,
                               M_driver_memory_view_t dst, const void *src);

/// Copies `src` into host memory.
M_driver_status_t copyFromDevice(const TransferQueue &queue, void *dst,
                                 M_driver_memory_view_t src);

/// Copies `dst->size` bytes from `src` into `dst`.
M_driver_status_t copyIntraDevice(const TransferQueue &queue,
                                  M_driver_memory_view_t dst,
                                  M_driver_memory_view_t src);

/// Fills `dst` with the low `valueSize` bytes of `value`. The caller has
/// already checked the HAL's fill contract.
M_driver_status_t fill(const TransferQueue &queue, M_driver_memory_view_t dst,
                       uint64_t value, uint64_t valueSize);

#endif // PLUGINS_OPENCL_TARGET_LIB_OPENCLDRIVER_TRANSFER_H
