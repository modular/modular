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

#include "QAICCompilationDevice.h"

#include "MLRT/Driver/DeviceContext/DeviceContext.h"
#include "Support/Buffer.h"
#include "Support/ErrorOr.h"
#include "llvm/ADT/StringRef.h"

#include <memory>
#include <string>
#include <utility>

using namespace llvm;

namespace M::Driver {

namespace {
// The loader dispatches on this; it must match `M_driver_property("api")`.
constexpr CompilationDevice::API kAPI = "qaic";
constexpr StringRef kDefaultArch = "aic100";
} // namespace

QAICCompilationDevice::QAICCompilationDevice(std::string targetArch)
    : CompilationDevice(kAPI, std::move(targetArch)) {}

QAICCompilationDevice::~QAICCompilationDevice() = default;

ErrorOr<std::unique_ptr<QAICCompilationDevice>>
QAICCompilationDevice::create(StringRef targetArch) {
  StringRef arch = targetArch.empty() ? kDefaultArch : targetArch;
  return std::unique_ptr<QAICCompilationDevice>(
      new QAICCompilationDevice(arch.str()));
}

ErrorOr<int> QAICCompilationDevice::getApiVersion() const {
  return DeviceContext::formatError(
      __FILE__, __LINE__, __FUNCTION__,
      "QAICCompilationDevice has no runtime in compile-only mode");
}

ErrorOr<DriverVersion &> QAICCompilationDevice::getDriverVersion() const {
  return DeviceContext::formatError(
      __FILE__, __LINE__, __FUNCTION__,
      "QAICCompilationDevice has no driver in compile-only mode");
}

ErrorOr<const char *> QAICCompilationDevice::getArchName() const {
  return targetArch().c_str();
}

ErrorOr<M::BufferRef>
QAICCompilationDevice::compileFunction(StringRef ir, StringRef debugLevel,
                                       int32_t optimizationLevel,
                                       StringRef targetAccelerator) const {
  // The KGEN compiler plugin lowers to Hexagon and links the shared object;
  // nothing asks the driver to compile. Reaching this means a caller took the
  // CUDA-style runtime-compilation path, which dragonfly does not have.
  return DeviceContext::formatError(
      __FILE__, __LINE__, __FUNCTION__,
      "QAICCompilationDevice performs no runtime compilation; the KGEN "
      "compiler plugin emits the Hexagon object");
}

} // namespace M::Driver
