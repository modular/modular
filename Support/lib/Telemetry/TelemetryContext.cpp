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

#include "Support/LLVMForwardDecls.h"
#include "Support/Telemetry/Common.h"
#include "Support/Telemetry/Telemetry.h"

#include "Config/Version.h"
#include "FileLogExporter.h"
#include "FileMetricExporter.h"
#include "OtelExporters.h"
#include "Support/Configuration.h"
#include "Support/FileSystemExtras.h"
#include "Support/MArchTarget/Host.h"
#include "Support/Random.h"
#include "Support/Threading/HWInfo.h"
#include "opentelemetry/common/attribute_value.h"
#include "opentelemetry/context/context.h"
#include "opentelemetry/logs/event_logger.h"
#include "opentelemetry/logs/event_logger_provider.h"
#include "opentelemetry/logs/logger_provider.h"
#include "opentelemetry/logs/severity.h"
#include "opentelemetry/metrics/meter.h"
#include "opentelemetry/metrics/meter_provider.h"
#include "opentelemetry/metrics/noop.h"
#include "opentelemetry/metrics/sync_instruments.h"
#include "opentelemetry/nostd/span.h"
#include "opentelemetry/nostd/string_view.h"
#include "opentelemetry/sdk/metrics/aggregation/aggregation_config.h"
#include "opentelemetry/sdk/metrics/export/periodic_exporting_metric_reader_options.h"
#include "opentelemetry/sdk/metrics/instruments.h"
#include "opentelemetry/sdk/metrics/view/instrument_selector.h"
#include "opentelemetry/sdk/metrics/view/meter_selector.h"
#include "opentelemetry/sdk/metrics/view/view.h"
#include "opentelemetry/sdk/metrics/view/view_registry.h"
#include "llvm/ADT/SmallString.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/DebugLog.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/Process.h"
#include "llvm/Support/Threading.h"
#include "llvm/TargetParser/Host.h"
#include <array>
#include <cassert>
#include <cstdint>
#include <filesystem>
#include <iterator>
#include <memory>
#include <string>
#include <string_view>
#include <system_error>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

#include "opentelemetry/exporters/otlp/otlp_http_log_record_exporter_factory.h"
#include "opentelemetry/exporters/otlp/otlp_http_log_record_exporter_options.h"
#include "opentelemetry/exporters/otlp/otlp_http_metric_exporter_factory.h"
#include "opentelemetry/exporters/otlp/otlp_http_metric_exporter_options.h"
#include "opentelemetry/metrics/provider.h"
#include "opentelemetry/sdk/common/global_log_handler.h"
#include "opentelemetry/sdk/logs/event_logger_provider_factory.h"
#include "opentelemetry/sdk/logs/logger_provider.h"
#include "opentelemetry/sdk/logs/logger_provider_factory.h"
#include "opentelemetry/sdk/metrics/meter_provider.h"

#include "opentelemetry/sdk/logs/processor.h"
#include "opentelemetry/sdk/logs/simple_log_record_processor_factory.h"
#include "opentelemetry/sdk/metrics/export/periodic_exporting_metric_reader.h"
#include "opentelemetry/sdk/metrics/meter_provider.h"
#include "opentelemetry/sdk/resource/resource.h"

// enable TEST_UDS to use unix domain sockets for log/metrics. Do set the config
// value for `telemetry.exporters.metrics.uds_name` to the right socket from the
// server
#define TEST_UDS 0

#include <cstdlib> // For std::getenv

#define DEBUG_TYPE "telemetry-context"

using namespace M;
using namespace Telemetry;
using namespace Exporter;

static opentelemetry::nostd::string_view toOtelStringView(StringRef s) {
  return {s.data(), s.size()};
}

static std::unordered_map<std::string, opentelemetry::common::AttributeValue>
buildMetricAttributes(
    const MetricAttributeMap &owned,
    std::initializer_list<std::pair<llvm::StringRef, MetricAttributeValue>>
        additional) {
  std::unordered_map<std::string, opentelemetry::common::AttributeValue> attrs;
  for (const auto &attr : owned)
    std::visit([&](const auto &v) { attrs[attr.first] = v; }, attr.second);
  for (const auto &attr : additional)
    std::visit([&](const auto &v) { attrs[attr.first.str()] = v; },
               attr.second);
  return attrs;
}

static void
populateOwnedAttributes(MetricAttributeMap &owned,
                        const llvm::StringMap<MetricAttributeValue> &attrs) {
  for (const auto &attr : attrs)
    owned[attr.first().str()] = attr.second;
}

template <typename T>
struct M::Telemetry::Counter<T>::Impl {
  std::unique_ptr<opentelemetry::metrics::Counter<T>> counter;
};

template <typename T>
Counter<T>::Counter(
    std::unique_ptr<Impl> impl,
    const llvm::StringMap<MetricAttributeValue> &additionalAttributes)
    : impl(std::move(impl)) {
  populateOwnedAttributes(owned_attributes, additionalAttributes);
}

template <typename T>
Counter<T>::~Counter() = default;

template <typename T>
Counter<T>::Counter(Counter &&) noexcept = default;

template <typename T>
Counter<T> &Counter<T>::operator=(Counter &&) noexcept = default;

template <typename T>
void Counter<T>::add(
    T value,
    std::initializer_list<std::pair<llvm::StringRef, MetricAttributeValue>>
        additionalAttributes) {
  impl->counter->Add(
      value, buildMetricAttributes(owned_attributes, additionalAttributes));
}

template <typename T>
struct M::Telemetry::Gauge<T>::Impl {
  std::unique_ptr<opentelemetry::metrics::UpDownCounter<T>> gauge;
};

template <typename T>
Gauge<T>::Gauge(
    std::unique_ptr<Impl> impl,
    const llvm::StringMap<MetricAttributeValue> &additionalAttributes)
    : impl(std::move(impl)) {
  populateOwnedAttributes(owned_attributes, additionalAttributes);
}

template <typename T>
Gauge<T>::~Gauge() = default;

template <typename T>
Gauge<T>::Gauge(Gauge &&) noexcept = default;

template <typename T>
Gauge<T> &Gauge<T>::operator=(Gauge &&) noexcept = default;

template <typename T>
void Gauge<T>::add(
    T value,
    std::initializer_list<std::pair<llvm::StringRef, MetricAttributeValue>>
        additionalAttributes) {
  impl->gauge->Add(
      value, buildMetricAttributes(owned_attributes, additionalAttributes));
}

template <typename T>
struct M::Telemetry::Histogram<T>::Impl {
  std::unique_ptr<opentelemetry::metrics::Histogram<T>> histogram;
  opentelemetry::context::Context context{};
};

template <typename T>
Histogram<T>::Histogram(
    std::unique_ptr<Impl> impl,
    const llvm::StringMap<MetricAttributeValue> &additionalAttributes)
    : impl(std::move(impl)) {
  populateOwnedAttributes(owned_attributes, additionalAttributes);
}

template <typename T>
Histogram<T>::~Histogram() = default;

template <typename T>
Histogram<T>::Histogram(Histogram &&) noexcept = default;

template <typename T>
Histogram<T> &Histogram<T>::operator=(Histogram &&) noexcept = default;

template <typename T>
void Histogram<T>::record(
    T value,
    std::initializer_list<std::pair<llvm::StringRef, MetricAttributeValue>>
        additionalAttributes) {
  impl->histogram->Record(
      value, buildMetricAttributes(owned_attributes, additionalAttributes),
      impl->context);
}

namespace M::Telemetry {
template class Counter<uint64_t>;
template class Counter<double>;
template class Gauge<int64_t>;
template class Gauge<double>;
template class Histogram<uint64_t>;
template class Histogram<double>;
} // namespace M::Telemetry

static_assert(static_cast<uint8_t>(Logs::Severity::kInvalid) ==
              static_cast<uint8_t>(opentelemetry::logs::Severity::kInvalid));
static_assert(static_cast<uint8_t>(Logs::Severity::kInfo) ==
              static_cast<uint8_t>(opentelemetry::logs::Severity::kInfo));
static_assert(static_cast<uint8_t>(Logs::Severity::kFatal4) ==
              static_cast<uint8_t>(opentelemetry::logs::Severity::kFatal4));

struct M::Telemetry::Logs::Logger::Impl {
  std::shared_ptr<opentelemetry::logs::EventLogger> logger;
};

Logs::Logger::Logger(std::unique_ptr<Impl> impl, M::Telemetry::Level level)
    : impl(std::move(impl)), telemetryLevel(level) {}

Logs::Logger::~Logger() = default;

void Logs::Logger::emitEvent(
    StringRef eventName, Severity severity, M::Telemetry::Level level,
    const llvm::StringMap<AttributeValue> &attributes) {
  if (!eventEnabled(level))
    return;
  // Convert the attributes to unordered_map to pass to OTel.
  std::unordered_map<std::string, opentelemetry::common::AttributeValue> attrs;
  for (const auto &attr : attributes) {
    std::visit(
        [&](const auto &v) {
          using V = std::decay_t<decltype(v)>;
          if constexpr (std::is_same_v<V, std::string_view>) {
            attrs[attr.first().str()] =
                opentelemetry::nostd::string_view(v.data(), v.size());
          } else {
            attrs[attr.first().str()] = v;
          }
        },
        attr.second);
  }
  // Use structured attributes rather than unstructured body
  impl->logger->EmitEvent(toOtelStringView(eventName),
                          static_cast<opentelemetry::logs::Severity>(severity),
                          "", attrs);
}

struct M::Telemetry::TelemetryContext::Impl {
  // Metrics.
  std::unique_ptr<opentelemetry::metrics::MeterProvider> userMetricsProvider;
  std::shared_ptr<opentelemetry::metrics::Meter> userMeter;
  std::unique_ptr<opentelemetry::metrics::MeterProvider> metricsProvider;
  std::shared_ptr<opentelemetry::metrics::Meter> meter;
  std::unique_ptr<opentelemetry::metrics::MeterProvider> noopMetricsProvider;
  std::shared_ptr<opentelemetry::metrics::Meter> noopMeter;
  // Logs.
  std::shared_ptr<opentelemetry::logs::LoggerProvider> loggerProvider;
  std::shared_ptr<opentelemetry::logs::EventLoggerProvider> eventLoggerProvider;
};

static bool isModularEmployee() {
  const char *home = std::getenv("HOME");
  if (home == nullptr)
    return false;

  // Never throws; any error reads as "no file".
  return llvm::sys::fs::exists(
      (std::filesystem::path(home) / ".modular-internal").string());
}

static Level levelFromString(StringRef levelStr) {
  if (levelStr.empty())
    return Level::L1;

  int level = 0;
  if (levelStr.getAsInteger(10, level))
    assert(false && "Non-integer telemetry level specified");
  assert((level >= 0 && level < 3) && "Telemetry level outside [0,2] range");
  if (level == 0)
    return Level::L0;
  if (level == 1)
    return Level::L1;
  if (level == 2)
    return Level::L2;
  llvm_unreachable("unknown telemetry level");
}

static void configureInternalLogging(StringRef internalLogConfig) {
  // OTel internal logging (e.g. warnings and errors related to OTel's
  // operation) is off by default and controlled with `telemetry.internal_log`
  // config key (or equivalently with `TELEMETRY_INTERNAL_LOG` env var).
  bool internalLogsOff = false;
  opentelemetry::sdk::common::internal_log::LogLevel logLevel;
  if (internalLogConfig.empty() || internalLogConfig == "off") {
    internalLogsOff = true;
  } else {
    if (internalLogConfig == "error") {
      logLevel = opentelemetry::sdk::common::internal_log::LogLevel::Error;
    } else if (internalLogConfig.starts_with("warn")) {
      logLevel = opentelemetry::sdk::common::internal_log::LogLevel::Warning;
    } else if (internalLogConfig == "info") {
      logLevel = opentelemetry::sdk::common::internal_log::LogLevel::Info;
    } else if (internalLogConfig == "debug") {
      logLevel = opentelemetry::sdk::common::internal_log::LogLevel::Debug;
    } else {
      LDBG() << "Unrecognized log level for telemetry.internal_log: "
             << internalLogConfig;
      internalLogsOff = true;
    }
  }
  if (internalLogsOff) {
    // Use NOOP log handler to disable all OTel internal logs.
    auto noopHandler = std::make_shared<
        opentelemetry::sdk::common::internal_log::NoopLogHandler>();
    opentelemetry::sdk::common::internal_log::GlobalLogHandler::SetLogHandler(
        noopHandler);
  } else {
    opentelemetry::sdk::common::internal_log::GlobalLogHandler::SetLogLevel(
        logLevel);
  }
}

// An install id is 16 random bytes written as 32 lowercase hex characters.
static constexpr size_t kInstallIdBytes = 16;
static constexpr llvm::StringLiteral kLowerHexDigits = "0123456789abcdef";
// A valid file holds 33 bytes; the cap keeps a large file out of memory.
static constexpr uint64_t kMaxInstallIdFileSize = 4096;

static bool isValidInstallId(StringRef id) {
  return id.size() == 2 * kInstallIdBytes &&
         id.find_first_not_of(kLowerHexDigits) == StringRef::npos;
}

static ErrorOr<std::string> readInstallId(const std::filesystem::path &path) {
  // A FIFO or device node at this path would stall every launch.
  llvm::sys::fs::file_status status;
  if (std::error_code ec = llvm::sys::fs::status(path.string(), status))
    return Error("Can't stat " + llvm::Twine(path.string()) + ": " +
                 ec.message());
  if (!llvm::sys::fs::is_regular_file(status) ||
      status.getSize() > kMaxInstallIdFileSize)
    return Error(llvm::Twine(path.string()) + " is not a small regular file");
  auto bufOr = llvm::MemoryBuffer::getFile(path.string(), /*IsText=*/true);
  if (std::error_code ec = bufOr.getError())
    return Error("Can't read " + llvm::Twine(path.string()) + ": " +
                 ec.message());
  StringRef id = (*bufOr)->getBuffer().trim();
  if (!isValidInstallId(id))
    return Error(llvm::Twine(path.string()) + " holds no valid install id");
  return id.str();
}

static ErrorOr<std::string> createInstallId(const std::filesystem::path &path) {
  std::string folder = path.parent_path().string();
  if (std::error_code ec = llvm::sys::fs::create_directories(folder))
    return Error("Can't create " + llvm::Twine(folder) + ": " + ec.message());

  SecureRandomBytesGenerator rng;
  std::array<uint8_t, kInstallIdBytes> bytes = {};
  if (auto err = rng.getRandomBytes(bytes))
    return err.takeError();
  std::string id = llvm::toHex(bytes, /*LowerCase=*/true);

  // Renamed into place so no reader sees a partial file.
  int fd = -1;
  llvm::SmallString<256> tmpPath;
  std::error_code ec = llvm::sys::fs::createUniqueFile(
      path.string() + "-%%%%%%%%", fd, tmpPath, llvm::sys::fs::OF_None,
      llvm::sys::fs::all_read | llvm::sys::fs::owner_write);
  if (ec)
    return Error("Can't create " + llvm::Twine(path.string()) + ": " +
                 ec.message());
  llvm::raw_fd_ostream os(fd, /*shouldClose=*/true);
  os << id << '\n';
  os.close();
  ec = os.error();
  // The destructor treats a pending error as fatal.
  os.clear_error();
  if (!ec)
    ec = llvm::sys::fs::rename(tmpPath, path.string());
  if (ec) {
    llvm::sys::fs::remove(tmpPath);
    return Error("Can't write " + llvm::Twine(path.string()) + ": " +
                 ec.message());
  }
  return id;
}

M::ErrorOr<std::filesystem::path> M::Telemetry::getInstallIdFolder() {
  // XDG_STATE_HOME is the per-user state directory of the XDG Base Directory
  // spec (https://specifications.freedesktop.org/basedir-spec), defaulting to
  // ~/.local/state. MODULAR_HOME (set per conda environment) and ~/.modular
  // are ignored so the id never moves when another installer creates them.
  std::filesystem::path folder;
  if (auto testTmpdir = llvm::sys::Process::GetEnv("TEST_TMPDIR"))
    folder = std::filesystem::path(*testTmpdir) / ".modular";
  else if (auto stateHome = llvm::sys::Process::GetEnv("XDG_STATE_HOME"))
    folder = std::filesystem::path(*stateHome) / "modular";
  else if (llvm::SmallString<128> home; llvm::sys::path::home_directory(home))
    folder = std::filesystem::path(home.str().str()) / ".local" / "state" /
             "modular";
  else
    return Error("No home directory to keep the install id in");
  return folder;
}

std::pair<std::string, StringRef>
M::Telemetry::readOrCreateInstallId(const std::filesystem::path &dataFolder) {
  // A relative folder (an empty HOME) would land in the working directory.
  if (!dataFolder.is_absolute()) {
    LDBG() << "The install id folder is not absolute: " << dataFolder.string();
    return {kUnknownId.str(), kMachineSourceNone};
  }
  std::filesystem::path path = dataFolder / "installId";
  auto readOr = readInstallId(path);
  if (!readOr.isError())
    return {*readOr, kMachineSourceInstallId};
  if (llvm::sys::fs::exists(path.string())) {
    LDBG() << readOr.getError();
    return {kUnknownId.str(), kMachineSourceCorrupted};
  }
  auto createOr = createInstallId(path);
  if (createOr.isError()) {
    LDBG() << createOr.getError();
    return {kUnknownId.str(), kMachineSourceNone};
  }
  return {*createOr, kMachineSourceInstallId};
}

/// creates local identifiers; see Telemetry.h.
const M::Telemetry::LocalIDs &M::Telemetry::createLocalIDs() {
  // Memoized so every caller in the process observes identical values: the
  // crash reporting and usage telemetry lanes must share machineid/sessionid
  // for their events to be joinable.
  static const LocalIDs ids = [] {
    std::string machineID = kUnknownId.str();
    StringRef machineSource = kMachineSourceNone;
    if (auto folderOr = getInstallIdFolder(); folderOr.isError())
      LDBG() << folderOr.getError();
    else
      std::tie(machineID, machineSource) = readOrCreateInstallId(*folderOr);

    SecureRandomBytesGenerator rng;
    std::array<uint8_t, 16> bytes = {};
    std::string sessionID = rng.getRandomBytes(bytes).isError()
                                ? kUnknownId.str()
                                : llvm::toHex(bytes, /*LowerCase=*/true);

    return LocalIDs{machineID, sessionID, machineSource.str()};
  }();
  return ids;
}

bool M::Telemetry::isModularEndpoint(StringRef endpoint) {
  // Find the host the export goes to. opentelemetry-cpp's UrlParser skips
  // userinfo whose '@' precedes the first '/', and the exporter rebuilds the
  // URL from the host it finds; curl then ends that authority at "/?#" and
  // splits off userinfo at its first '@'.
  StringRef host = endpoint;
  if (size_t pos = host.find("://"); pos != StringRef::npos)
    host = host.drop_front(pos + 3);
  if (size_t at = host.find('@'); at < host.find('/'))
    host = host.drop_front(at + 1);
  host = host.take_front(host.find_first_of("/?#"));
  if (size_t at = host.find('@'); at != StringRef::npos)
    host = host.drop_front(at + 1);
  host = host.take_until([](char c) { return c == ':'; });
  host.consume_back(".");
  return host.equals_insensitive("modular.com") ||
         host.ends_with_insensitive(".modular.com");
}

bool M::Telemetry::isTelemetryEnabled(Config &settings) {
  return settings.getValueAsBool("telemetry.enabled",
#ifdef MODULAR_PRODUCTION
                                 true
#else
                                 false
#endif // MODULAR_PRODUCTION
  );
}

StringRef M::Telemetry::getLogsEndpoint(Config &settings) {
  return settings.getValueOr("telemetry.exporters.logs.http_endpoint",
                             MODULAR_TELEMETRY_URL);
}

std::vector<std::pair<std::string, std::string>>
M::Telemetry::getLogsHeaders(StringRef endpoint) {
  opentelemetry::exporter::otlp::OtlpHttpLogRecordExporterOptions options;
  dropHeadersForModular(options, endpoint);
  return {options.http_headers.begin(), options.http_headers.end()};
}

bool M::Telemetry::isCrashReportingEnabled(Config &settings) {
  return settings.getValueAsBool("crash_reporting.enabled",
                                 isTelemetryEnabled(settings));
}

static size_t getMaxProcessors(const HostMachineInfo &hostInfo) {
  auto limitsOr = CPULimits::get();
  if (!limitsOr.isError()) {
    auto millicores = limitsOr->millicores;
    if (millicores)
      return *millicores / 1000;
  }
  return hostInfo.numPhysicalCores;
}

TelemetryContext::TelemetryContext(TelemetryContext &&other) noexcept = default;

TelemetryContext::~TelemetryContext() {
  if (!impl)
    return;
  flush(kShutdownFlushTimeout);
  // Flush metrics.
  auto metricsProviderImpl =
      static_cast<opentelemetry::sdk::metrics::MeterProvider *>(
          impl->metricsProvider.get());
  metricsProviderImpl->Shutdown();
  if (impl->userMetricsProvider) {
    auto userMetricsProviderImpl =
        static_cast<opentelemetry::sdk::metrics::MeterProvider *>(
            impl->userMetricsProvider.get());
    userMetricsProviderImpl->Shutdown();
  }

  // Flush logs.
  auto loggerProviderImpl =
      std::static_pointer_cast<opentelemetry::sdk::logs::LoggerProvider>(
          impl->loggerProvider);
  loggerProviderImpl->Shutdown();
}

void TelemetryContext::flush(std::chrono::microseconds timeout) {
  if (!impl)
    return;
  // Flush metrics.
  auto metricsProviderImpl =
      static_cast<opentelemetry::sdk::metrics::MeterProvider *>(
          impl->metricsProvider.get());
  metricsProviderImpl->ForceFlush(timeout);
  if (impl->userMetricsProvider) {
    auto userMetricsProviderImpl =
        static_cast<opentelemetry::sdk::metrics::MeterProvider *>(
            impl->userMetricsProvider.get());
    userMetricsProviderImpl->ForceFlush(timeout);
  }

  // Flush logs.
  auto loggerProviderImpl =
      std::static_pointer_cast<opentelemetry::sdk::logs::LoggerProvider>(
          impl->loggerProvider);
  loggerProviderImpl->ForceFlush(timeout);
}

Counter<uint64_t> TelemetryContext::createUInt64Counter(
    StringRef name, Level instrumentLevel,
    const llvm::StringMap<MetricAttributeValue> &attributes,
    StringRef description, StringRef unit) {
  assert(!name.empty() && "instrument name is invalid");
  const auto &m =
      (isUserMetric(instrumentLevel) && impl->userMeter)
          ? impl->userMeter
          : (isInstrumentEnabled(instrumentLevel) ? impl->meter
                                                  : impl->noopMeter);
  auto counterImpl = std::make_unique<Counter<uint64_t>::Impl>(
      Counter<uint64_t>::Impl{m->CreateUInt64Counter(
          toOtelStringView(name), toOtelStringView(description),
          toOtelStringView(unit))});
  return Counter<uint64_t>(std::move(counterImpl), attributes);
}

Histogram<uint64_t> TelemetryContext::createUInt64Histogram(
    StringRef name, Level instrumentLevel,
    const llvm::StringMap<MetricAttributeValue> &attributes,
    StringRef description, StringRef unit) {
  assert(!name.empty() && "instrument name is invalid");
  const auto &m =
      isUserMetric(instrumentLevel)
          ? (impl->userMeter ? impl->userMeter : impl->noopMeter)
          : (isInstrumentEnabled(instrumentLevel) ? impl->meter
                                                  : impl->noopMeter);
  auto histImpl = std::make_unique<Histogram<uint64_t>::Impl>(
      Histogram<uint64_t>::Impl{m->CreateUInt64Histogram(
          toOtelStringView(name), toOtelStringView(description),
          toOtelStringView(unit))});
  return Histogram<uint64_t>(std::move(histImpl), attributes);
}

std::shared_ptr<Logs::Logger>
TelemetryContext::getLogger(StringRef eventDomain) {
  auto otelLogger = impl->loggerProvider->GetLogger("modular_logger");
  auto otelEventLogger = impl->eventLoggerProvider->CreateEventLogger(
      otelLogger, toOtelStringView(eventDomain));
  auto loggerImpl =
      std::make_unique<Logs::Logger::Impl>(Logs::Logger::Impl{otelEventLogger});
  return std::shared_ptr<Logs::Logger>(
      new Logs::Logger(std::move(loggerImpl), telemetryLevel));
}

TelemetryContext::TelemetryContext(Config &settings, StringRef programName,
                                   StringRef subCommand)
    : impl(std::make_unique<Impl>()) {
  using namespace opentelemetry::sdk::resource;
  // -------- Resources --------
  // Get the map of resources for the full host info.
  ResourceAttributes attrs;
  std::string programNameStr = programName.str();
  std::string subCommandStr = subCommand.str();
  auto hostInfoOr = getHostMachineInfo();
  // May fail in sandboxed or containerized environments, but do not print a
  // warning as some Telemetry data not initializing does not help the user.
  if (!hostInfoOr.isError()) {
    // Set the CPU and architecture.
    attrs.SetAttribute("cpu.description", hostInfoOr->cpuModelName);
    // WARNING: Metering & billing depends on cpu.arch. Do not remove!
    attrs.SetAttribute("cpu.arch", hostInfoOr->cpuArch);
    // Set the CPU features.
    std::vector<std::string_view> featuresView;
    for (auto &f : hostInfoOr->cpuFeatures)
      featuresView.emplace_back(f);
    attrs.SetAttribute("cpu.features", featuresView);
    // Set some of the other useful features, like number of cores and operating
    // system.
    attrs.SetAttribute("cpu.cores", hostInfoOr->numPhysicalCores);
    attrs.SetAttribute("cpu.max_cores", getMaxProcessors(*hostInfoOr));
    attrs.SetAttribute("cpu.model_name", hostInfoOr->cpuModelName);
    attrs.SetAttribute("os.type", hostInfoOr->osName);
    attrs.SetAttribute("os.version", hostInfoOr->osVersion);
  } else {
    LDBG() << "getHostMachineInfo() failed: " << hostInfoOr.getError()
           << "; falling back to getHostCPUName() for cpu.arch";
    // WARNING: Metering & billing depends on cpu.arch. Do not remove!
    // getHostCPUName() always succeeds, though it may return "generic"
    // on unrecognized CPUs.
    attrs.SetAttribute("cpu.arch", llvm::sys::getHostCPUName().str());
  }

  // Get total memory.
  auto memoryOr = getHostTotalMemoryKB();
  if (!memoryOr.isError()) {
    attrs.SetAttribute("memory", memoryOr.takeValue());
  }

  // Check if we are running in a container
  auto isInContainer = getHostIsInContainer();
  if (!isInContainer.isError())
    attrs.SetAttribute("system.in.container", isInContainer.takeValue());

  // Set the underlying Modular version.
  auto version = getModularVersion();
  attrs.SetAttribute("modular.version.major", version.major);
  attrs.SetAttribute("modular.version.minor", version.minor);
  attrs.SetAttribute("modular.version.patch", version.patch);
  attrs.SetAttribute("modular.version.label", version.label);
  attrs.SetAttribute("modular.version.revision", version.revision);
  attrs.SetAttribute("modular.version.buildtype", version.buildType);

  // Set the local machineid; an opted-out machine gets no install id minted.
  bool enabled = isTelemetryEnabled(settings);
  if (enabled) {
    const auto &localIDs = createLocalIDs();
    attrs.SetAttribute("machineid", localIDs.machine);
    attrs.SetAttribute("sessionid", localIDs.session);
    attrs.SetAttribute("machineid.source", localIDs.machineSource);
    // A run id has the install id's format; anything else is dropped so a
    // free-form value can't leave the machine.
    if (auto runId = llvm::sys::Process::GetEnv(kRunIdEnvVar);
        runId && isValidInstallId(*runId))
      attrs.SetAttribute("telemetry.run_id", *runId);
  }

  auto webId = settings.getValue("web.id");
  if (webId.empty()) {
    auto homeDir = llvm::sys::Process::GetEnv("HOME");
    if (homeDir) {
      auto webIdFile =
          std::filesystem::path(*homeDir) / ".modular" / "webUserId";
      // Never throws; any error reads as "no file".
      if (llvm::sys::fs::exists(webIdFile.string())) {
        auto mBufOr = llvm::MemoryBuffer::getFile(webIdFile.string(),
                                                  /*IsText=*/true);
        if (mBufOr) {
          std::unique_ptr<llvm::MemoryBuffer> mbuf = std::move(*mBufOr);
          auto buffer = mbuf->getBuffer();
          size_t newlineLoc = buffer.find_first_of("\n\r\f\v");
          webId = buffer.take_front(newlineLoc);
          if (!webId.empty())
            attrs.SetAttribute("web.user.id", webId);
        }
      }
    }
  } else {
    attrs.SetAttribute("web.user.id", webId);
  }

  attrs.SetAttribute("modular.employee", isModularEmployee());

  // Get telemetry level.
  auto level = settings.getValue("telemetry.level");
  telemetryLevel = levelFromString(level);

  // Configure OTel internal logging.
  static llvm::once_flag flag;
  llvm::call_once(flag, [&]() {
    configureInternalLogging(settings.getValue("telemetry.internal_log"));
  });

  // Get the user ID if we have one.
  attrs.SetAttribute("enduser.id", settings.getValue("user.id"));

  // Set the program name if provided.
  if (!programNameStr.empty())
    attrs.SetAttribute("program.name", programNameStr);

  // Get the resource object we can give to OTel.
  auto otelResources = Resource::Create(attrs).Merge(Resource::GetDefault());

  // -------- Metrics --------
  // Initialize the MeterProvider.
  auto provider = std::make_unique<opentelemetry::sdk::metrics::MeterProvider>(
      std::make_unique<opentelemetry::sdk::metrics::ViewRegistry>(),
      otelResources);

  opentelemetry::sdk::metrics::PeriodicExportingMetricReaderOptions options;
  options.export_interval_millis = kExportInterval;
  options.export_timeout_millis = kExportTimeout;

  // Extend the histogram buckets for our timers. The default's max bucket is
  // 10000 ms.
  auto instrumentSelector =
      std::make_unique<opentelemetry::sdk::metrics::InstrumentSelector>(
          opentelemetry::sdk::metrics::InstrumentType::kHistogram, ".*\\.time$",
          "ms");
  auto meterSelector =
      std::make_unique<opentelemetry::sdk::metrics::MeterSelector>("", "", "");
  auto histConfig = std::make_shared<
      opentelemetry::sdk::metrics::HistogramAggregationConfig>();
  histConfig->boundaries_ = {0,     50,    100,   250,   500,   750,   1000,
                             2500,  5000,  7500,  10000, 12500, 15000, 17500,
                             20000, 25000, 30000, 40000, 50000};
  auto view = std::make_unique<opentelemetry::sdk::metrics::View>(
      "", "", "", opentelemetry::sdk::metrics::AggregationType::kHistogram,
      histConfig);

  provider->AddView(std::move(instrumentSelector), std::move(meterSelector),
                    std::move(view));

  // Shared one-time warning flag for all HTTP exporters in this context.
  auto exportWarned = std::make_shared<std::atomic<bool>>(false);

  // Get metrics exporter config.
  auto httpEndpoint =
      settings.getValue("telemetry.exporters.metrics.http_endpoint");
  std::filesystem::path filePath =
      settings.getValue("telemetry.exporters.metrics.file_path").str();

  // Create metric readers, one for each exporter.

  if (enabled && !filePath.empty()) {
    // File exporter.
    auto exporter = std::make_unique<FileMetricExporter>(filePath);
    auto reader = std::make_shared<
        opentelemetry::sdk::metrics::PeriodicExportingMetricReader>(
        std::move(exporter), options);
    provider->AddMetricReader(reader);
  }

  if (enabled && !httpEndpoint.empty()) {
#if TEST_UDS
    std::filesystem::path udsName =
        settings.getValue("telemetry.exporters.metrics.uds_name").str();
    auto exporter = std::make_unique<UDSMetricExporter>(udsName);
#else

    // HTTP OTLP exporter.
    opentelemetry::exporter::otlp::OtlpHttpMetricExporterOptions otlpOptions;

    otlpOptions.url = (httpEndpoint + "/v1/metrics").str();
    otlpOptions.timeout = kOtlpRequestTimeout;
    dropHeadersForModular(otlpOptions, httpEndpoint);
    auto exporter =
        opentelemetry::exporter::otlp::OtlpHttpMetricExporterFactory::Create(
            otlpOptions);
#endif
    // Wrap to detect and report export failures.
    auto warningExporter = std::make_unique<WarningMetricExporter>(
        std::move(exporter), httpEndpoint.str(), exportWarned);
    auto reader = std::make_shared<
        opentelemetry::sdk::metrics::PeriodicExportingMetricReader>(
        std::move(warningExporter), options);
    provider->AddMetricReader(reader);
  }

  impl->metricsProvider =
      std::unique_ptr<opentelemetry::metrics::MeterProvider>(
          provider.release());
  impl->meter = impl->metricsProvider->GetMeter("modular");

  impl->noopMetricsProvider =
      std::make_unique<opentelemetry::metrics::NoopMeterProvider>();
  impl->noopMeter = impl->noopMetricsProvider->GetMeter("modular");

  // -------- Logs --------
  // Get logs exporter config.
  httpEndpoint = getLogsEndpoint(settings);
  filePath = settings.getValue("telemetry.exporters.logs.file_path").str();

  // Create log processors for each exporter.
  std::vector<std::unique_ptr<opentelemetry::sdk::logs::LogRecordProcessor>>
      processors;

  if (enabled && !filePath.empty()) {

    auto logExporter = std::make_unique<FileLogExporter>(filePath);
    processors.emplace_back(
        opentelemetry::sdk::logs::SimpleLogRecordProcessorFactory::Create(
            std::move(logExporter)));
  }

  if (enabled && !httpEndpoint.empty()) {
#if TEST_UDS
    auto logExporter = std::make_unique<UDSLogExporter>(udsName, "/v1/logs");
#else

    // HTTP OTLP exporter.
    opentelemetry::exporter::otlp::OtlpHttpLogRecordExporterOptions
        otlpLogOptions;

    otlpLogOptions.url = (httpEndpoint + "/v1/logs").str();
    otlpLogOptions.timeout = kOtlpRequestTimeout;
    dropHeadersForModular(otlpLogOptions, httpEndpoint);
    auto logExporter =
        opentelemetry::exporter::otlp::OtlpHttpLogRecordExporterFactory::Create(
            otlpLogOptions);
#endif
    // Wrap to detect and report export failures.
    auto warningExporter = std::make_unique<WarningLogRecordExporter>(
        std::move(logExporter), httpEndpoint.str(), exportWarned);
    // Run the HTTP export on a detached thread so emit is not blocked by
    // the delegate's network I/O. OTel's curl HTTP exporter relies on the
    // system's synchronous name resolver, so its 3s CURLOPT_TIMEOUT_MS does
    // not cap DNS resolution or TCP SYN retries, and synchronous emit can
    // stall for tens of seconds when the endpoint is unreachable — see
    // SDLC-3618.
    auto asyncExporter = std::make_unique<FireAndForgetLogRecordExporter>(
        std::move(warningExporter));
    processors.emplace_back(
        opentelemetry::sdk::logs::SimpleLogRecordProcessorFactory::Create(
            std::move(asyncExporter)));
  }

  impl->loggerProvider =
      opentelemetry::sdk::logs::LoggerProviderFactory::Create(
          std::move(processors), otelResources);
  impl->eventLoggerProvider =
      opentelemetry::sdk::logs::EventLoggerProviderFactory::Create();

  // Emit the once-per-process program.initialized event: the usage-lane record
  // of this session, used for adoption counts and as the failure-rate
  // denominator. It reports whether the crash lane was on rather than being
  // gated on it, so a session that opted out of crash reporting still counts
  // toward adoption while the failure-rate mart excludes it — a session that
  // could not have reported a crash must never read as a crash-free one.
  if (!programNameStr.empty() && enabled) {
    auto logger = getLogger("program");
    llvm::StringMap<Logs::AttributeValue> eventAttrs;
    eventAttrs["crash_reporting.enabled"] = isCrashReportingEnabled(settings);
    if (!subCommandStr.empty())
      eventAttrs["program.sub_command"] = subCommandStr;
    logger->emitL0Event("program.initialized", eventAttrs);
  }
}
