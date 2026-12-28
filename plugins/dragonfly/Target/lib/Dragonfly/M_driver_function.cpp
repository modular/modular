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

#include "HAL/M_driver_api.h"

#include "Error.h"
#include "Function.h"
#include "Queue.h"

#include <cstdio>
#include <cstring>
#include <new>
#include <string_view>

// Renames `oldName` to a short hash in `elf`'s string table, since QAIC only
// copes with short plain dispatch names. Mirrors `shortFunctionName` and
// `patchElfSymbolName` in `runtime/lib/qaic/QAICDeviceContext.cpp`.
//
// The short name is also the executable's name, and QAIC rejects an
// executable while another of that name is loaded on the device. That
// namespace spans the device, but a mangled name is unique only within the
// compilation that produced it, so two graphs in one process can compile
// different kernels under one name. The hash therefore covers the ELF as well
// as the name, as the CUDA and HIP function caches key on the code. A name too
// short to rename keeps itself, so two of those can still collide.
static std::string shortenSymbol(std::vector<uint8_t> &elf,
                                 std::string_view oldName) {
  uint64_t hash = 14695981039346656037ULL; // FNV-1a
  auto mix = [&hash](const unsigned char *data, size_t len) {
    for (size_t i = 0; i < len; ++i) {
      hash ^= data[i];
      hash *= 1099511628211ULL;
    }
  };
  mix(reinterpret_cast<const unsigned char *>(oldName.data()), oldName.size());
  mix(elf.data(), elf.size());
  char newName[32];
  std::snprintf(newName, sizeof(newName), "_mojo_fn_%016llx",
                static_cast<unsigned long long>(hash));
  size_t newLen = std::strlen(newName);

  // Match the NUL-terminated name so a prefix of a longer symbol is skipped.
  std::string pattern(oldName);
  pattern += '\0';
  if (newLen >= pattern.size() || pattern.size() > elf.size())
    return std::string(oldName);
  for (size_t i = 0; i + pattern.size() <= elf.size(); ++i) {
    if (std::memcmp(&elf[i], pattern.data(), pattern.size()) == 0) {
      std::memset(&elf[i], 0, pattern.size());
      std::memcpy(&elf[i], newName, newLen);
      return newName;
    }
  }
  return std::string(oldName);
}

M_driver_status_t
M_driver_function_load(M_driver_context_t context,
                       M_driver_runtime_bundle_t runtimeBundle,
                       const char *functionName, uint64_t functionNameLen,
                       M_driver_function_t *functionPtr) {
  if (context == nullptr)
    return M_DRIVER_STATUS_BAD_CONTEXT;
  if (runtimeBundle == nullptr)
    return M_DRIVER_STATUS_BAD_BUNDLE;
  if (functionName == nullptr)
    return M_DRIVER_STATUS_INVALID_ARG;
  if (functionNameLen == 0)
    return M_DRIVER_STATUS_INVALID_ARG;
  if (functionPtr == nullptr)
    return M_DRIVER_STATUS_INVALID_ARG;

  std::vector<uint8_t> elf = runtimeBundle->elf;
  std::string name =
      shortenSymbol(elf, std::string_view(functionName, functionNameLen));
  DriverResult<QAicDeviceExecutable *> executable =
      context->acquireExecutable(name, std::move(elf));
  if (!executable)
    return executable.error();

  auto *function = new (std::nothrow) M_driver_function{
      .name = std::move(name),
      .runtimeBundle = runtimeBundle,
      .executable = *executable,
  };
  if (function == nullptr)
    return M_DRIVER_STATUS_OUT_OF_MEMORY;
  *functionPtr = function;
  return M_DRIVER_STATUS_SUCCESS;
}

M_driver_status_t M_driver_function_unload(M_driver_context_t context,
                                           M_driver_function_t function) {
  if (context == nullptr)
    return M_DRIVER_STATUS_BAD_CONTEXT;
  if (function == nullptr)
    return M_DRIVER_STATUS_BAD_FUNCTION;
  // Drop the recordings that launch this function. Its executable stays
  // loaded on the SoC.
  if (M_driver_queue *queue = context->liveQueue()) {
    queue->waitIdle();
    queue->retireRecordingsFor(function);
  }
  delete function;
  return M_DRIVER_STATUS_SUCCESS;
}

M_driver_status_t
M_driver_function_property([[maybe_unused]] M_driver_context_t context,
                           [[maybe_unused]] M_driver_function_t function,
                           const char *property_name, void *value) {
  if (property_name == nullptr || value == nullptr)
    return M_DRIVER_STATUS_INVALID_ARG;
  return M_DRIVER_STATUS_UNKNOWN_PROPERTY_NAME;
}

M_driver_status_t
M_driver_function_set_attribute([[maybe_unused]] M_driver_context_t context,
                                [[maybe_unused]] M_driver_function_t function,
                                [[maybe_unused]] int32_t attribute,
                                [[maybe_unused]] int32_t value) {
  // NSP functions have no launch attributes.
  return M_DRIVER_STATUS_UNSUPPORTED;
}
