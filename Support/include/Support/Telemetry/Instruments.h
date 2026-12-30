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

#ifndef SUPPORT_TELEMETRY_INSTRUMENTS_H
#define SUPPORT_TELEMETRY_INSTRUMENTS_H

#include "Support/SymbolExport.h"
#include "Support/Telemetry/ForwardDecls.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/StringRef.h"
#include <chrono>
#include <cstdint>
#include <initializer_list>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <variant>

namespace M::Telemetry {

template <typename T, typename DurationT>
class Timer;

// -------- Counter --------

using MetricAttributeValue = std::variant<bool, int32_t, uint32_t, int64_t,
                                          double, std::string, uint64_t>;

using MetricAttributeMap =
    std::unordered_map<std::string, MetricAttributeValue>;

template <typename T>
class MODULAR_CXX_EXPORT Counter {
public:
  void
  add(T value,
      std::initializer_list<std::pair<llvm::StringRef, MetricAttributeValue>>
          additionalAttributes = {});

  ~Counter();
  Counter(Counter &&) noexcept;
  Counter &operator=(Counter &&) noexcept;

private:
  friend class TelemetryContext;
  struct Impl;

  Counter(std::unique_ptr<Impl> impl,
          const llvm::StringMap<MetricAttributeValue> &additionalAttributes);

  std::unique_ptr<Impl> impl;
  MetricAttributeMap owned_attributes;
};

extern template class Counter<uint64_t>;
extern template class Counter<double>;

// -------- Gauges ---------

template <typename T>
class MODULAR_CXX_EXPORT Gauge {
public:
  void
  add(T value,
      std::initializer_list<std::pair<llvm::StringRef, MetricAttributeValue>>
          additionalAttributes = {});

  ~Gauge();
  Gauge(Gauge &&) noexcept;
  Gauge &operator=(Gauge &&) noexcept;

private:
  friend class TelemetryContext;
  struct Impl;

  Gauge(std::unique_ptr<Impl> impl,
        const llvm::StringMap<MetricAttributeValue> &additionalAttributes);

  std::unique_ptr<Impl> impl;
  MetricAttributeMap owned_attributes;
};

extern template class Gauge<int64_t>;
extern template class Gauge<double>;

// -------- Histogram and Timer --------

template <typename T>
class MODULAR_CXX_EXPORT Histogram {
public:
  void
  record(T value,
         std::initializer_list<std::pair<llvm::StringRef, MetricAttributeValue>>
             additionalAttributes = {});

  ~Histogram();
  Histogram(Histogram &&) noexcept;
  Histogram &operator=(Histogram &&) noexcept;

private:
  friend class TelemetryContext;
  template <typename, typename>
  friend class Timer;
  struct Impl;

  Histogram(std::unique_ptr<Impl> impl,
            const llvm::StringMap<MetricAttributeValue> &additionalAttributes);

  explicit operator bool() const { return impl != nullptr; }

  void setAttribute(const std::string &key, const MetricAttributeValue &value) {
    owned_attributes[key] = value;
  }

  std::unique_ptr<Impl> impl;
  MetricAttributeMap owned_attributes;
};

extern template class Histogram<uint64_t>;
extern template class Histogram<double>;

template <typename T, typename DurationT>
class Timer {
  using ClockType = std::chrono::high_resolution_clock;
  using TimePointType = std::chrono::time_point<ClockType>;

public:
  void setAttribute(const std::string &key, const MetricAttributeValue &value) {
    histogram.setAttribute(key, value);
  }

  ~Timer() {
    // The histogram's impl pointer in the destructor may be null if the Timer
    // was moved.
    if (histogram) {
      auto end = ClockType::now();
      auto duration = std::chrono::duration_cast<DurationT>(end - start);
      histogram.record(duration.count());
    }
  }

  Timer(Timer &&) = default;
  Timer &operator=(Timer &&) = default;

private:
  friend class TelemetryContext;

  explicit Timer(Histogram<T> histogram)
      : histogram(std::move(histogram)), start(ClockType::now()) {}

  Histogram<T> histogram;
  /// The start time.
  TimePointType start;
};

} // namespace M::Telemetry

#endif // SUPPORT_TELEMETRY_INSTRUMENTS_H
