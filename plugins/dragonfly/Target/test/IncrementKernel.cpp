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

// Device kernels for the dragonfly plugin tests, built by the
// `:increment_kernel` genrule.

#include "QAicHexagonUtils.h"

#include <stdint.h>

// out[core] = in[core] + 1. Every thread on a core stores the same value.
extern "C" CACHE_ALIGN uint32_t increment(const AicJitEntryPointConfig *config,
                                          const AicJitPointerArray *args) {
  auto *out =
      reinterpret_cast<uint32_t *>(static_cast<uintptr_t>(args->pointers[0]));
  const auto *in = reinterpret_cast<const uint32_t *>(
      static_cast<uintptr_t>(args->pointers[1]));
  out[config->coreID] = in[config->coreID] + 1;
  return JIT_DEV_STATUS_SUCCESS;
}

// Does what `increment` does, and out[8 + core] = the number of arguments.
extern "C" CACHE_ALIGN uint32_t increment_and_count(
    const AicJitEntryPointConfig *config, const AicJitPointerArray *args) {
  auto *out =
      reinterpret_cast<uint32_t *>(static_cast<uintptr_t>(args->pointers[0]));
  const auto *in = reinterpret_cast<const uint32_t *>(
      static_cast<uintptr_t>(args->pointers[1]));
  out[config->coreID] = in[config->coreID] + 1;
  out[8 + config->coreID] = args->numPointers;
  return JIT_DEV_STATUS_SUCCESS;
}

// out[core] = in[core] + *step, with `step` passed inline.
extern "C" CACHE_ALIGN uint32_t increment_by(
    const AicJitEntryPointConfig *config, const AicJitPointerArray *args) {
  auto *out =
      reinterpret_cast<uint32_t *>(static_cast<uintptr_t>(args->pointers[0]));
  const auto *in = reinterpret_cast<const uint32_t *>(
      static_cast<uintptr_t>(args->pointers[1]));
  const auto *step = reinterpret_cast<const uint32_t *>(
      static_cast<uintptr_t>(args->pointers[2]));
  out[config->coreID] = in[config->coreID] + *step;
  return JIT_DEV_STATUS_SUCCESS;
}

// Reads and writes none of its arguments, so all of them may be empty buffers.
extern "C" CACHE_ALIGN uint32_t ignore_args(const AicJitEntryPointConfig *,
                                            const AicJitPointerArray *) {
  return JIT_DEV_STATUS_SUCCESS;
}

// Busy-loops for `*trips` iterations, passed inline, then does what
// `increment` does.
extern "C" CACHE_ALIGN uint32_t spin_increment(
    const AicJitEntryPointConfig *config, const AicJitPointerArray *args) {
  auto *out =
      reinterpret_cast<uint32_t *>(static_cast<uintptr_t>(args->pointers[0]));
  const auto *in = reinterpret_cast<const uint32_t *>(
      static_cast<uintptr_t>(args->pointers[1]));
  const auto *trips = reinterpret_cast<const uint32_t *>(
      static_cast<uintptr_t>(args->pointers[2]));
  for (volatile uint32_t i = 0; i < *trips; i = i + 1) {
  }
  out[config->coreID] = in[config->coreID] + 1;
  return JIT_DEV_STATUS_SUCCESS;
}

// out[core] = in[core] + KERNEL_STEP. `:increment_kernel` and
// `:increment_kernel_step2` define it with different steps, as two graphs can
// compile two kernels of one closure-wrapper name. The name is long enough that
// the plugin shortens it, as it does every Mojo kernel's.
extern "C" CACHE_ALIGN uint32_t add_kernel_step_under_a_shared_long_name(
    const AicJitEntryPointConfig *config, const AicJitPointerArray *args) {
  auto *out =
      reinterpret_cast<uint32_t *>(static_cast<uintptr_t>(args->pointers[0]));
  const auto *in = reinterpret_cast<const uint32_t *>(
      static_cast<uintptr_t>(args->pointers[1]));
  out[config->coreID] = in[config->coreID] + KERNEL_STEP;
  return JIT_DEV_STATUS_SUCCESS;
}
