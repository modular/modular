//===----------------------------------------------------------------------===//
// Copyright (c) 2026, Modular Inc. All rights reserved.
//
// Licensed under the Apache License v2.0 with LLVM Exceptions:
// https://llvm.org/LICENSE.txt
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//===----------------------------------------------------------------------===//

#ifndef SUPPORT_TELEMETRY_LOGS_H
#define SUPPORT_TELEMETRY_LOGS_H

#include "Support/LLVMForwardDecls.h"
#include "Support/SymbolExport.h"
#include "Support/Telemetry/Common.h"
#include "Support/Telemetry/ForwardDecls.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/StringRef.h"
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <variant>

namespace M::Telemetry::Logs {

/// Severity levels for logs.
/// See
/// https://github.com/open-telemetry/opentelemetry-specification/blob/main/specification/logs/data-model.md#field-severitynumber
enum class Severity : uint8_t {
  kInvalid = 0,
  kTrace = 1,
  kTrace2 = 2,
  kTrace3 = 3,
  kTrace4 = 4,
  kDebug = 5,
  kDebug2 = 6,
  kDebug3 = 7,
  kDebug4 = 8,
  kInfo = 9,
  kInfo2 = 10,
  kInfo3 = 11,
  kInfo4 = 12,
  kWarn = 13,
  kWarn2 = 14,
  kWarn3 = 15,
  kWarn4 = 16,
  kError = 17,
  kError2 = 18,
  kError3 = 19,
  kError4 = 20,
  kFatal = 21,
  kFatal2 = 22,
  kFatal3 = 23,
  kFatal4 = 24,
};

using AttributeValue =
    std::variant<bool, int32_t, int64_t, uint32_t, double, const char *,
                 std::string_view, std::span<const bool>,
                 std::span<const int32_t>, std::span<const int64_t>,
                 std::span<const uint32_t>, std::span<const double>,
                 std::span<const std::string_view>, uint64_t,
                 std::span<const uint64_t>, std::span<const uint8_t>>;

/// A Logger to emit logs. Logger's methods are thread-safe.
/// Usage examples:
/// - logger->getError("my-event") << "my log error message";
/// - logger->emitEvent("my-event", Severity::kError, "my log error message");
/// - logger->emitEvent("billing", Severity::kInfo);
class MODULAR_CXX_EXPORT Logger : public std::enable_shared_from_this<Logger> {
public:
  virtual ~Logger();

  virtual void
  emitL0Event(StringRef eventName,
              const llvm::StringMap<AttributeValue> &attributes = {}) {
    return emitEvent(eventName, Severity::kInfo, M::Telemetry::Level::L0,
                     attributes);
  }
  virtual void
  emitL1Event(StringRef eventName,
              const llvm::StringMap<AttributeValue> &attributes = {}) {
    return emitEvent(eventName, Severity::kInfo, M::Telemetry::Level::L1,
                     attributes);
  }
  virtual void
  emitL2Event(StringRef eventName,
              const llvm::StringMap<AttributeValue> &attributes = {}) {
    return emitEvent(eventName, Severity::kInfo, M::Telemetry::Level::L2,
                     attributes);
  }

  /// Returns true if an event will be emitted based on its level and the
  /// configured telemetry level.
  bool eventEnabled(Level eventLevel) const {
    return eventLevel <= telemetryLevel;
  }

protected:
  struct Impl;

  Logger(std::unique_ptr<Impl> impl, M::Telemetry::Level level);

  std::unique_ptr<Impl> impl;

private:
  friend class M::Telemetry::TelemetryContext;

  /// Emit event with given name, severity, body and attributes.
  void emitEvent(StringRef eventName, Severity severity,
                 M::Telemetry::Level level,
                 const llvm::StringMap<AttributeValue> &attributes);

  // Configured level for Telemetry.
  M::Telemetry::Level telemetryLevel;
};

} // namespace M::Telemetry::Logs

#endif // SUPPORT_TELEMETRY_LOGS_H
