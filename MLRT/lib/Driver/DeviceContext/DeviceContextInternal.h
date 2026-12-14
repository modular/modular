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
// MLRT-internal access to the memory managers behind Device and DeviceContext.
// Code outside MLRT allocates and frees through the DeviceContext buffer API.
//
//===----------------------------------------------------------------------===//

#ifndef MLRT_LIB_DRIVER_DEVICECONTEXT_DEVICECONTEXTINTERNAL_H
#define MLRT_LIB_DRIVER_DEVICECONTEXT_DEVICECONTEXTINTERNAL_H

#include "Support/SymbolExport.h"

namespace M::Driver {

class Device;
class DeviceContext;
class MemoryManager;
class MemoryManagerFreeList;

struct MODULAR_CXX_EXPORT DeviceContextInternal {
  static MemoryManager &memoryManager(const Device &device);

  // Hands `ctx`'s own cached frees to the device memory pool once its stream
  // work completes. Returns whether anything was queued. Only the ordinary
  // list: graph-capture pools keep their blocks for replay. The caller must
  // not hold the memory manager lock.
  static bool releaseCachedFrees(DeviceContext &ctx);

  // For tests that drive a context's free lists directly.
  static MemoryManagerFreeList &freeList(const DeviceContext &ctx);
  static MemoryManagerFreeList &hostFreeList(const DeviceContext &ctx);
};

} // namespace M::Driver

#endif // MLRT_LIB_DRIVER_DEVICECONTEXT_DEVICECONTEXTINTERNAL_H
