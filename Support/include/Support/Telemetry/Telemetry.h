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

#ifndef SUPPORT_TELEMETRY_H
#define SUPPORT_TELEMETRY_H

#include "Support/Configuration.h"
#include "Support/ErrorOr.h"
#include "Support/LLVMForwardDecls.h"
#include "Support/SymbolExport.h"
#include "Support/Telemetry/Common.h"
#include "Support/Telemetry/Instruments.h"
#include "Support/Telemetry/Logs.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/StringRef.h"

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

namespace M::Telemetry {

// TODO: Support some of these in config file.
/// When the TelemetryContext is destroyed, it does a synchronous flush to
/// ensure that any telemetry that hasn't yet been exported is exported. This
/// timeout is how long it waits for the export to complete before the
/// destructor returns.
constexpr auto kShutdownFlushTimeout = std::chrono::milliseconds(500);
/// Periodically export metrics every kExportInterval duration.
constexpr auto kExportInterval = std::chrono::seconds(600);
/// Timeout for periodic metric exports. Note that periodic exports happen
/// asynchronously and this timeout is for the worker thread that does them
/// (OTel-managed thread). NOTE: this value must be smaller than the export
/// interval.
constexpr auto kExportTimeout = std::chrono::milliseconds(1000);

/// Timeout for OTLP HTTP export requests. Without this, when the telemetry
/// endpoint is unreachable (e.g. firewall silently drops packets), TCP SYN
/// retries can block for ~20s per attempt. This sets CURLOPT_TIMEOUT_MS on the
/// underlying libcurl handle, providing a hard deadline on the entire HTTP
/// request (including connection establishment).
constexpr auto kOtlpRequestTimeout = std::chrono::milliseconds(3000);

/// Whether `endpoint` is Modular's collector, whose exports must not carry
/// the operator's OTEL_EXPORTER_OTLP_*HEADERS.
MODULAR_CXX_EXPORT bool isModularEndpoint(StringRef endpoint);

// TODO: Add ways to organize instruments (e.g. Meters/instrumentation scope)
// later if needed.

/// `machineid.source` values; the warehouse and the crash forwarder pin them.
inline constexpr llvm::StringLiteral kMachineSourceInstallId = "install-id";
inline constexpr llvm::StringLiteral kMachineSourceNone = "none";
inline constexpr llvm::StringLiteral kMachineSourceCorrupted = "corrupted";

/// The machineid or sessionid sent when there is none; motel inserts the same
/// sentinel for a missing attribute.
inline constexpr llvm::StringLiteral kUnknownId = "unknown";

/// Local identifiers reported alongside telemetry events.
struct LocalIDs {
  /// The persisted install id, or `kUnknownId` when there is none.
  std::string machine;
  /// Invariant within a given process.
  std::string session;
  /// One of the `kMachineSource*` values.
  std::string machineSource;
};

/// createLocalIDs creates the local machine, session and source identifiers.
///
/// The result is computed once and memoized (it may be quite expensive), so
/// every caller in the process observes identical values. The crash reporting
/// and usage telemetry lanes rely on this to carry the same IDs.
MODULAR_CXX_EXPORT const LocalIDs &createLocalIDs();

/// The folder holding `installId`: `$TEST_TMPDIR/.modular`, else the XDG state
/// directory (`$XDG_STATE_HOME/modular`, default `~/.local/state/modular`).
MODULAR_CXX_EXPORT ErrorOr<std::filesystem::path> getInstallIdFolder();

/// Reads `dataFolder/installId`, creating it with a fresh random id when it is
/// missing, and returns the id with its `machineid.source`. An existing file
/// that holds no valid id is left alone and reported as
/// `kMachineSourceCorrupted`; any other failure is `kMachineSourceNone`. Both
/// failures return `kUnknownId`.
MODULAR_CXX_EXPORT std::pair<std::string, llvm::StringRef>
readOrCreateInstallId(const std::filesystem::path &dataFolder);

/// Reports whether the usage telemetry lane is enabled,
/// Users opt out, so this defaults to enabled for production builds.
MODULAR_CXX_EXPORT bool isTelemetryEnabled(Config &settings);

/// The OTLP/HTTP base URL that usage telemetry logs are exported to.
MODULAR_CXX_EXPORT StringRef getLogsEndpoint(Config &settings);

/// The HTTP headers that a usage telemetry log export to `endpoint` carries:
/// the operator's OTEL_EXPORTER_OTLP_*HEADERS, or none for Modular's collector.
MODULAR_CXX_EXPORT std::vector<std::pair<std::string, std::string>>
getLogsHeaders(StringRef endpoint);

/// The environment variable a launcher sets so that the processes of one run
/// carry the same `telemetry.run_id` resource attribute.
inline constexpr llvm::StringLiteral kRunIdEnvVar = "MODULAR_TELEMETRY_RUN_ID";

/// Reports whether the crash reporting lane is enabled,
/// Users opt out, so this defaults to isTelemetryEnabled.
MODULAR_CXX_EXPORT bool isCrashReportingEnabled(Config &settings);

/// A TelemetryContext provides access to instruments (e.g. Counter, Histogram)
/// to instrument the code and generate metrics. These metrics will be exported
/// by the TelemetryContext based on the options passed to it during creation.
///
/// Right now we are assuming that the TelemetryContext will collect Resource
/// attributes (e.g. CPU info, OS info, version of software components) without
/// this information being passed to it explicitly through its API, but this is
/// subject to change.
class MODULAR_CXX_EXPORT TelemetryContext {
public:
  /// This is just a copy of the OTel MetricAttributeValue - we can use this to
  /// provide resources to the telemetry context. We don't support the lists
  /// yet, we can add those as necessary.
  using AttributeValue =
      std::variant<bool, int32_t, int64_t, uint32_t, double, StringRef,
                   ArrayRef<bool>, ArrayRef<int32_t>, ArrayRef<int64_t>,
                   ArrayRef<uint32_t>, ArrayRef<double>, uint64_t,
                   ArrayRef<uint64_t>, ArrayRef<uint8_t>>;

  /// Set up a TelemetryContext from a Config object. If programName is
  /// non-empty, it is recorded as the "program.name" resource attribute. When
  /// crash reporting is also enabled (its default follows the
  /// telemetry.enabled setting), a "program.initialized" event is emitted at
  /// L0 once per process.
  /// If subCommand is non-empty (e.g. "run", "build", "debug"), it is
  /// included as the "program.sub_command" attribute on that event.
  TelemetryContext(Config &settings, StringRef programName = "",
                   StringRef subCommand = "");

  TelemetryContext(TelemetryContext &&other) noexcept;

  virtual ~TelemetryContext();

  // XXX: not sure if it's better to allocate Counter and Histogram on the heap
  // or not. For OTel, the Counter struct will basically just contain a pointer
  // to the OTel counter, and so returning the struct seems appropriate.

  /// Returns true if an instrument will be enabled based on its level and the
  /// configured telemetry level.
  bool isInstrumentEnabled(Level instrumentLevel) const {
    return instrumentLevel <= telemetryLevel;
  }

  bool isUserMetric(Level instrumentLevel) const {
    return instrumentLevel == Level::USER;
  }

  Counter<uint64_t> createUInt64Counter(
      StringRef name, Level instrumentLevel,
      const llvm::StringMap<MetricAttributeValue> &attributes = {},
      StringRef description = "", StringRef unit = "");

  /// Create a Histogram<uint64_t>.
  Histogram<uint64_t> createUInt64Histogram(
      StringRef name, Level instrumentLevel,
      const llvm::StringMap<MetricAttributeValue> &attributes = {},
      StringRef description = "", StringRef unit = "");

  /// Create a Timer. If unit is omitted, the method will implicitly set
  /// it to one of {"ns", "us", "ms", "s"} based on the DurationT template
  /// parameter (e.g. std::chrono::microseconds).
  template <typename DurationT>
  Timer<uint64_t, DurationT> createUInt64Timer(
      StringRef name, Level instrumentLevel,
      const llvm::StringMap<MetricAttributeValue> &attributes = {},
      StringRef description = "", StringRef unit = "") {
    if (unit.empty()) {
      if constexpr (std::is_same_v<DurationT, std::chrono::nanoseconds>)
        unit = "ns";
      else if constexpr (std::is_same_v<DurationT, std::chrono::microseconds>)
        unit = "us";
      else if constexpr (std::is_same_v<DurationT, std::chrono::milliseconds>)
        unit = "ms";
      else if constexpr (std::is_same_v<DurationT, std::chrono::seconds>)
        unit = "s";
    }
    return Timer<uint64_t, DurationT>(createUInt64Histogram(
        name, instrumentLevel, attributes, description, unit));
  }

  /// Create a Logger with given domain (see
  /// https://opentelemetry.io/docs/specs/otel/logs/semantic_conventions/events/).
  virtual std::shared_ptr<Logs::Logger> getLogger(StringRef eventDomain);

  /// Flush all the collected metrics. Blocks until the flush completes
  /// or the timeout elapses, whichever comes first.
  /// NOTE: TelemetryContext flushes periodically asynchronously. Manual
  /// flushing is not recommended except where needed (for example the
  /// TelemetryContext flushes itself at shutdown).
  void
  flush(std::chrono::microseconds timeout = std::chrono::microseconds::max());

private:
  struct Impl;

  /// Configured telemetry level for this telemetry context.
  Level telemetryLevel;
  std::unique_ptr<Impl> impl;
};

} // namespace M::Telemetry

#endif // SUPPORT_TELEMETRY_H
