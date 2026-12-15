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

#include "HAL/M_driver_bundle.h"

#include "Bundle.h"
#include "Context.h"
#include "QAICDriver.h"
#include "llvm/ADT/StringRef.h"

#include <new>

using llvm::StringRef;

// The HAL DeviceContext names compiled kernels "object" (`_bundle_file_type`
// in `_hal/context.mojo`); "elf" is the same format by its own name.
static bool isSupportedFileType(StringRef fileType) {
  return fileType == "object" || fileType == "elf";
}

// Helper function to check if data is an ELF binary
static bool isElfBinary(StringRef data) {
  // ELF magic bytes: 0x7F 'E' 'L' 'F'
  return data.size() >= 4 && data[0] == 0x7F && data[1] == 'E' &&
         data[2] == 'L' && data[3] == 'F';
}

M_driver_status_t
M_driver_bundle_load(M_driver_context_t context,
                     M_driver_static_bundle_t staticBundle,
                     M_driver_bundle_compilation_options_t /*opts*/,
                     M_driver_runtime_bundle_t *runtimeBundlePtr) {
  if (context == nullptr)
    return M_DRIVER_STATUS_BAD_CONTEXT;
  if (staticBundle == nullptr)
    return M_DRIVER_STATUS_BAD_BUNDLE;
  if (runtimeBundlePtr == nullptr)
    return M_DRIVER_STATUS_INVALID_ARG;
  if (!isSupportedFileType(
          StringRef(staticBundle->file_type, staticBundle->file_type_len)))
    return M_DRIVER_STATUS_INCOMPATIBLE;

  // QAIC only supports ELF binaries (compiled Hexagon kernels from Mojo).
  if (!isElfBinary(StringRef(staticBundle->mapped_data.data,
                             staticBundle->mapped_data.size)))
    return M_DRIVER_STATUS_INVALID_ARG;

  const auto *data =
      reinterpret_cast<const uint8_t *>(staticBundle->mapped_data.data);
  auto *runtimeBundle = new (std::nothrow) M_driver_runtime_bundle{
      .elf = std::vector<uint8_t>(data, data + staticBundle->mapped_data.size),
      .context = context,
  };
  if (!runtimeBundle)
    return M_DRIVER_STATUS_OUT_OF_MEMORY;
  *runtimeBundlePtr = runtimeBundle;
  return M_DRIVER_STATUS_SUCCESS;
}

M_driver_status_t M_driver_bundle_unload(M_driver_context_t context,
                                         M_driver_runtime_bundle_t bundle) {
  if (context == nullptr)
    return M_DRIVER_STATUS_BAD_CONTEXT;
  if (bundle == nullptr)
    return M_DRIVER_STATUS_BAD_BUNDLE;
  delete bundle;
  return M_DRIVER_STATUS_SUCCESS;
}
