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
// Compilation device for the dragonfly target, used by virtual devices so a
// graph can be compiled on a host with no accelerator attached.
//
//===----------------------------------------------------------------------===//

#ifndef DRAGONFLY_RUNTIME_QAIC_QAICCOMPILATIONDEVICE_H
#define DRAGONFLY_RUNTIME_QAIC_QAICCOMPILATIONDEVICE_H

#include "MLRT/Driver/DeviceContext/CompilationDevice.h"
#include "Support/Buffer.h"
#include "Support/ErrorOr.h"
#include "Support/LLVMForwardDecls.h"

#include <memory>
#include <string>

namespace M::Driver {

/// Carries the target architecture for a compile with no device attached.
///
/// Like the HIP compilation device, and unlike CUDA's, this performs no
/// compilation of its own: the Hexagon object is produced by the KGEN
/// compiler plugin, which already cross-compiles on a host with no
/// accelerator. What a compile-only run still needs from the driver is the
/// architecture string, and this supplies it without opening a device.
class QAICCompilationDevice : public CompilationDevice {
public:
  /// \param targetArch The dragonfly architecture to compile for, e.g.
  /// "aic100".
  ///        Empty selects `kDefaultArch`.
  static ErrorOr<std::unique_ptr<QAICCompilationDevice>>
  create(StringRef targetArch);

  ~QAICCompilationDevice() override;

  ErrorOr<int> getApiVersion() const override;
  ErrorOr<DriverVersion &> getDriverVersion() const override;
  ErrorOr<const char *> getArchName() const override;

  ErrorOr<M::BufferRef>
  compileFunction(StringRef ir, StringRef debugLevel, int32_t optimizationLevel,
                  StringRef targetAccelerator) const override;

private:
  explicit QAICCompilationDevice(std::string targetArch);
};

} // namespace M::Driver

#endif // DRAGONFLY_RUNTIME_QAIC_QAICCOMPILATIONDEVICE_H
