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

#ifndef SUPPORT_LIB_TELEMETRY_OTELEXPORTERS_H
#define SUPPORT_LIB_TELEMETRY_OTELEXPORTERS_H

#include "Support/LLVMForwardDecls.h"
#include "Support/Telemetry/Telemetry.h"
#include "opentelemetry/nostd/span.h"
#include "opentelemetry/sdk/common/exporter_utils.h"
#include "opentelemetry/sdk/logs/exporter.h"
#include "opentelemetry/sdk/logs/recordable.h"
#include "opentelemetry/sdk/metrics/export/metric_producer.h"
#include "opentelemetry/sdk/metrics/instruments.h"
#include "opentelemetry/sdk/metrics/push_metric_exporter.h"
#include "llvm/Support/raw_ostream.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace M::Telemetry {

/// Drops the headers that OTLP HTTP exporter `options` read from the
/// environment when `endpoint` is Modular's collector.
template <typename OtlpHttpOptions>
void dropHeadersForModular(OtlpHttpOptions &options, StringRef endpoint) {
  if (isModularEndpoint(endpoint))
    options.http_headers.clear();
}

/// Emit a one-time warning to stderr when a telemetry export fails. The warned
/// flag is injectable so that tests can create isolated instances. Production
/// code shares a single flag across all exporters in TelemetryContext.
inline void warnOnExportFailure(std::shared_ptr<std::atomic<bool>> warned,
                                const std::string &endpoint) {
  if (warned && !warned->exchange(true)) {
    llvm::errs() << "Warning: telemetry export to "
                 << (endpoint.empty() ? "<unknown>" : endpoint)
                 << " failed (endpoint may be unreachable). "
                    "Set MODULAR_TELEMETRY_ENABLED=0 to disable telemetry "
                    "if you are in a restricted network environment.\n";
  }
}

/// Metric exporter wrapper that emits a one-time warning on export failure.
/// Delegates all calls to the underlying exporter.
class WarningMetricExporter
    : public opentelemetry::sdk::metrics::PushMetricExporter {
public:
  WarningMetricExporter(
      std::unique_ptr<opentelemetry::sdk::metrics::PushMetricExporter> delegate,
      std::string endpoint, std::shared_ptr<std::atomic<bool>> warned)
      : delegate_(std::move(delegate)), endpoint_(std::move(endpoint)),
        warned_(std::move(warned)) {}

  opentelemetry::sdk::common::ExportResult
  Export(const opentelemetry::sdk::metrics::ResourceMetrics &data) noexcept
      override {
    auto result = delegate_->Export(data);
    if (result != opentelemetry::sdk::common::ExportResult::kSuccess)
      warnOnExportFailure(warned_, endpoint_);
    return result;
  }

  opentelemetry::sdk::metrics::AggregationTemporality GetAggregationTemporality(
      opentelemetry::sdk::metrics::InstrumentType instrumentType)
      const noexcept override {
    return delegate_->GetAggregationTemporality(instrumentType);
  }

  bool ForceFlush(std::chrono::microseconds timeout) noexcept override {
    return delegate_->ForceFlush(timeout);
  }

  bool Shutdown(std::chrono::microseconds timeout) noexcept override {
    return delegate_->Shutdown(timeout);
  }

private:
  std::unique_ptr<opentelemetry::sdk::metrics::PushMetricExporter> delegate_;
  std::string endpoint_;
  std::shared_ptr<std::atomic<bool>> warned_;
};

/// Log record exporter wrapper that emits a one-time warning on export failure.
/// Delegates all calls to the underlying exporter.
class WarningLogRecordExporter
    : public opentelemetry::sdk::logs::LogRecordExporter {
public:
  WarningLogRecordExporter(
      std::unique_ptr<opentelemetry::sdk::logs::LogRecordExporter> delegate,
      std::string endpoint, std::shared_ptr<std::atomic<bool>> warned)
      : delegate_(std::move(delegate)), endpoint_(std::move(endpoint)),
        warned_(std::move(warned)) {}

  std::unique_ptr<opentelemetry::sdk::logs::Recordable>
  MakeRecordable() noexcept override {
    return delegate_->MakeRecordable();
  }

  opentelemetry::sdk::common::ExportResult
  Export(const opentelemetry::nostd::span<
         std::unique_ptr<opentelemetry::sdk::logs::Recordable>>
             &records) noexcept override {
    auto result = delegate_->Export(records);
    if (result != opentelemetry::sdk::common::ExportResult::kSuccess)
      warnOnExportFailure(warned_, endpoint_);
    return result;
  }

  bool ForceFlush(std::chrono::microseconds timeout) noexcept override {
    return delegate_->ForceFlush(timeout);
  }

  bool Shutdown(std::chrono::microseconds timeout) noexcept override {
    return delegate_->Shutdown(timeout);
  }

private:
  std::unique_ptr<opentelemetry::sdk::logs::LogRecordExporter> delegate_;
  std::string endpoint_;
  std::shared_ptr<std::atomic<bool>> warned_;
};

/// Fire-and-forget log record exporter wrapper: dispatches the delegate's
/// Export call on a detached thread so emit never blocks on the delegate's
/// HTTP/network I/O, at the cost of losing visibility into whether the
/// export eventually succeeded. Intended for low-volume diagnostic events
/// (e.g. `program.initialized`) where emit-time
/// latency is the primary concern and per-record delivery guarantees are
/// not; do NOT route high-volume or delivery-critical telemetry through
/// this wrapper — pair the synchronous delegate with a
/// `BatchLogRecordProcessor` instead.
///
/// Background: OTel's curl HTTP exporter uses the synchronous system name
/// resolver, so its nominal 3s `CURLOPT_TIMEOUT_MS` does not cap DNS
/// resolution or TCP SYN retries. In environments where the OTel endpoint
/// is unreachable, every synchronous `Export` can stall for tens of
/// seconds, blocking `emitL0Event` on the emit path. See SDLC-3618.
///
/// `emit` stays non-blocking — `Export` only spawns the worker and returns —
/// but the wrapper now *tracks* in-flight workers so it can drain them at
/// well-defined points. This matters for correctness, not just delivery:
/// each record carries a raw pointer to the LoggerProvider's `Resource`, so a
/// worker that outlives the provider would read freed Resource strings and
/// crash (observed as `std::length_error` in `basic_string::_M_create`).
/// Draining in `ForceFlush` (and the destructor backstop) — driven from
/// `TelemetryContext::flush()` / `~TelemetryContext()` while the Resource is
/// still alive — closes that use-after-free window.
///
/// Semantic notes on the base `LogRecordExporter` contract:
///
///   - `Export` always returns `kSuccess` and never blocks; the caller has no
///     signal about whether the off-thread export eventually succeeded.
///   - `ForceFlush` waits up to the supplied `timeout` for in-flight workers to
///     finish and returns whether the drain completed. `flush()` is always
///     called before teardown, so this is the primary UAF guard.
///   - `Shutdown` stays non-blocking (returns immediately) by design: awaiting
///     it could stall process exit on the delegate's unreachable-endpoint curl
///     retries (SDLC-3618). It does not forward to the delegate.
///   - If a drain times out (e.g. endpoint unreachable at process exit) the
///     worker is left running. It can never touch freed *wrapper* memory — it
///     only races the `SharedState`, kept alive by its own `shared_ptr`. The
///     records it still holds, however, point at the provider's `Resource`,
///     which teardown can then free out from under it. So a drain timeout
///     *narrows* the use-after-free window to that case rather than
///     eliminating it. Fully closing it would require making each record
///     self-contained (deep-copying the Resource) before dispatch.
class FireAndForgetLogRecordExporter
    : public opentelemetry::sdk::logs::LogRecordExporter {
public:
  explicit FireAndForgetLogRecordExporter(
      std::unique_ptr<opentelemetry::sdk::logs::LogRecordExporter> delegate)
      : state_(std::make_shared<SharedState>()) {
    state_->delegate = std::move(delegate);
  }

  // Backstop: drain any export still in flight before this wrapper goes away.
  // In the normal teardown path TelemetryContext::~TelemetryContext() already
  // calls flush() (-> ForceFlush) then Shutdown() before the LoggerProvider —
  // and the Resource the records point into — is destroyed, so by here the
  // count is usually already zero and this returns immediately. Reuses the
  // budget from the most recent ForceFlush so teardown doesn't pile an
  // independent timeout on top of the flush() that just ran.
  ~FireAndForgetLogRecordExporter() override {
    std::chrono::microseconds budget;
    {
      std::lock_guard<std::mutex> lock(state_->mutex);
      budget = state_->drainBudget;
    }
    drain(budget);
  }

  std::unique_ptr<opentelemetry::sdk::logs::Recordable>
  MakeRecordable() noexcept override {
    return state_->delegate->MakeRecordable();
  }

  opentelemetry::sdk::common::ExportResult
  Export(const opentelemetry::nostd::span<
         std::unique_ptr<opentelemetry::sdk::logs::Recordable>>
             &records) noexcept override {
    // Take ownership of the records so the worker thread can own them.
    // Our only caller, `SimpleLogRecordProcessor::OnEmit`, does not touch
    // the span after `Export` returns — it destroys the local `unique_ptr`
    // at scope exit — so moving out is safe. Do NOT use this wrapper
    // behind a processor that reuses records post-Export.
    std::vector<std::unique_ptr<opentelemetry::sdk::logs::Recordable>> owned;
    owned.reserve(records.size());
    for (auto &record : records)
      owned.push_back(std::move(record));

    // Mark one export in flight, then run the (potentially slow / blocking)
    // delegate export off-thread so `emit` never blocks on network I/O.
    {
      std::lock_guard<std::mutex> lock(state_->mutex);
      ++state_->inFlight;
    }
    // The worker co-owns `state_` via the shared_ptr capture, so the mutex /
    // condition variable / delegate it touches stay alive even if this
    // wrapper is destroyed first — the worker only ever races the SharedState,
    // never freed exporter memory.
    std::thread([state = state_, owned = std::move(owned)]() mutable {
      opentelemetry::nostd::span<
          std::unique_ptr<opentelemetry::sdk::logs::Recordable>>
          span{owned.data(), owned.size()};
      (void)state->delegate->Export(span);
      std::lock_guard<std::mutex> lock(state->mutex);
      if (--state->inFlight == 0)
        state->done.notify_all();
    }).detach();
    return opentelemetry::sdk::common::ExportResult::kSuccess;
  }

  // ForceFlush now honestly waits (up to `timeout`) for in-flight exports to
  // finish. This is what keeps a detached export from reading the
  // LoggerProvider's Resource after the provider is torn down:
  // TelemetryContext::flush() -> ForceFlush runs from both the explicit flush
  // path and ~TelemetryContext while the Resource is still alive. Returns false
  // if the drain timed out with work still pending.
  bool ForceFlush(std::chrono::microseconds timeout) noexcept override {
    {
      // Remember the budget so the destructor backstop reuses it rather than
      // adding an independent one.
      std::lock_guard<std::mutex> lock(state_->mutex);
      state_->drainBudget = timeout;
    }
    return drain(timeout);
  }

  // Shutdown stays non-blocking by design (SDLC-3618): forwarding/awaiting here
  // could stall process exit on the delegate's unreachable-endpoint curl
  // retries. The UAF window is already closed by ForceFlush (always called
  // first in teardown) and the destructor backstop, so Shutdown need not wait.
  bool Shutdown(std::chrono::microseconds /*timeout*/) noexcept override {
    return true;
  }

private:
  // Shared between this wrapper and every in-flight worker so the
  // synchronization primitives and delegate outlive the wrapper if needed.
  struct SharedState {
    std::shared_ptr<opentelemetry::sdk::logs::LogRecordExporter> delegate;
    std::mutex mutex;
    std::condition_variable done;
    std::size_t inFlight = 0;
    // Budget the destructor backstop drains with, set to the most recent
    // ForceFlush timeout. The default is the fallback for standalone use that
    // never routes through TelemetryContext::flush() (e.g. unit tests); guarded
    // by `mutex`.
    std::chrono::microseconds drainBudget =
        std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::seconds(5));
  };

  bool drain(std::chrono::microseconds timeout) noexcept {
    // Cap the wait so a sentinel like `microseconds::max()` can't overflow the
    // steady_clock time_point inside wait_for (which would make it return
    // immediately instead of waiting). A day is far past any real flush budget.
    constexpr auto kMaxWait =
        std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::hours(24));
    const auto waitFor = timeout < kMaxWait ? timeout : kMaxWait;
    std::unique_lock<std::mutex> lock(state_->mutex);
    return state_->done.wait_for(lock, waitFor,
                                 [&] { return state_->inFlight == 0; });
  }

  std::shared_ptr<SharedState> state_;
};

} // namespace M::Telemetry

#endif // SUPPORT_LIB_TELEMETRY_OTELEXPORTERS_H
