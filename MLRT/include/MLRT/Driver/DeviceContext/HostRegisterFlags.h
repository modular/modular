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

#ifndef MLRT_DRIVER_DEVICECONTEXT_HOSTREGISTERFLAGS_H
#define MLRT_DRIVER_DEVICECONTEXT_HOSTREGISTERFLAGS_H

#include <cstdint>

namespace M::Driver {

/// Properties of the host range that the registering device must honor.
enum class HostRegisterFlags : uint32_t {
  None = 0,
  /// Peer device MMIO (a PCIe BAR). Only kernel loads and stores are supported.
  IoMemory = 1u << 0,
};

} // namespace M::Driver

#endif // MLRT_DRIVER_DEVICECONTEXT_HOSTREGISTERFLAGS_H
