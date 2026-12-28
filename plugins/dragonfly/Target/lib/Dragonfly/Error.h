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

#ifndef TARGET_LIB_DRAGONFLY_ERROR_H
#define TARGET_LIB_DRAGONFLY_ERROR_H

#include "HAL/M_driver_common.h"

// #include <optional>
#include "tl/expected.hpp"

#define M_DRIVER_STATUS_TIMEOUT (M_DRIVER_STATUS_CUSTOM_CODES_BASE - 0)
// A SoC runs one hardware context at a time, and a context one stream.
#define M_DRIVER_STATUS_DEVICE_HAS_CONTEXT                                     \
  (M_DRIVER_STATUS_CUSTOM_CODES_BASE - 1)
#define M_DRIVER_STATUS_CONTEXT_HAS_QUEUE                                      \
  (M_DRIVER_STATUS_CUSTOM_CODES_BASE - 2)
#define M_DRIVER_STATUS_MAPPING_BUDGET_EXCEEDED                                \
  (M_DRIVER_STATUS_CUSTOM_CODES_BASE - 3)
// Distinct from `M_DRIVER_STATUS_OUT_OF_MEMORY`, which the SDK also returns
// for an allocation that does not fit. This one is a refusal to load: a buffer
// the size of the remaining free DDR still allocates after it, so the DDR the
// device reports free is not DDR a kernel can be loaded into. Give the model
// more devices, or lower what each one carries.
//
// The message names no figure for what a load costs, because the SDK's charge
// is expected to change.
#define M_DRIVER_STATUS_EXECUTABLE_CAPACITY                                    \
  (M_DRIVER_STATUS_CUSTOM_CODES_BASE - 4)
#define M_DRIVER_NUM_CUSTOM_STATUS_CODES 5

extern const char *customStatusMessages[M_DRIVER_NUM_CUSTOM_STATUS_CODES];

template <typename T>
using DriverResult = tl::expected<T, M_driver_status_t>;

#if 0
template <typename T>
class DriverResult {
public:
  DriverResult(const T &value) : value_(value),
                                 error_(M_DRIVER_STATUS_SUCCESS)
  {}
  DriverResult(T &&value) : value_(std::move(value)),
                            error_(M_DRIVER_STATUS_SUCCESS)
  {}
  DriverResult(std::nullptr_t)
      : value_(T{}), error_(M_DRIVER_STATUS_SUCCESS) {}

  static DriverResult failure(M_driver_status_t error) {
    DriverResult result(nullptr);
    result.value_.reset();
    result.error_ = error;
    return result;
  }

  explicit operator bool() const { return value_.has_value(); }
  M_driver_status_t error() const { return error_; }
  T &operator*() { return *value_; }
  const T &operator*() const { return *value_; }

private:
  std::optional<T> value_;
  M_driver_status_t error_;
};
#endif // 0

#endif // TARGET_LIB_DRAGONFLY_ERROR_H
