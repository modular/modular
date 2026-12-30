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
// Maps OpenCL error codes to standard HAL statuses. Only standard statuses are
// used, so `M_driver_status_message` can describe every code this plugin
// returns without keeping custom messages.
//
//===----------------------------------------------------------------------===//

#ifndef PLUGINS_OPENCL_TARGET_LIB_OPENCLDRIVER_STATUS_H
#define PLUGINS_OPENCL_TARGET_LIB_OPENCLDRIVER_STATUS_H

#include "HAL/M_driver_common.h"

#include <CL/cl.h>

inline M_driver_status_t toDriverStatus(cl_int status) {
  if (status == CL_SUCCESS)
    return M_DRIVER_STATUS_SUCCESS;
  if (status == CL_OUT_OF_HOST_MEMORY || status == CL_OUT_OF_RESOURCES ||
      status == CL_MEM_OBJECT_ALLOCATION_FAILURE)
    return M_DRIVER_STATUS_OUT_OF_MEMORY;
  // The core CL_INVALID_* codes are contiguous; CL_INVALID_SPEC_ID is the
  // last one OpenCL 3.0 defines.
  if (status <= CL_INVALID_VALUE && status >= CL_INVALID_SPEC_ID)
    return M_DRIVER_STATUS_INVALID_ARG;
  // Vendor extension codes have no standard meaning to map.
  return M_DRIVER_STATUS_UNKNOWN_ERROR;
}

#endif // PLUGINS_OPENCL_TARGET_LIB_OPENCLDRIVER_STATUS_H
