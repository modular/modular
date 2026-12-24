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
// This file declares the QAIC driver interface.
//
//===----------------------------------------------------------------------===//

#ifndef ASYNCRT_LIB_DEVICECONTEXT_QAIC_QAICDRIVER_H
#define ASYNCRT_LIB_DEVICECONTEXT_QAIC_QAICDRIVER_H

#include "Support/ErrorOr.h"
#include "Support/Preprocessor.h"
#include "Support/max_license/Profiling/ProfileRange.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/raw_ostream.h"

#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <sstream>
#include <stddef.h>
#include <thread>

namespace M::Driver {

// Declarations that match the ABI of libQAic.so. They have no namespace of
// their own, so they are included here to place them in M::Driver.
#include "qaic_sdk/QAicSdkTypes.h"

#define QAIC_DRIVER_CALL_LOG_IMPL(class_name)                                  \
  if (do_call_log) {                                                           \
    /* Make sure we emit a single entry per log call. */                       \
    std::ostringstream buffer;                                                 \
    buffer << "THR-" << std::this_thread::get_id() << ": " << class_name       \
           << "::" << __FUNCTION__ << "\n";                                    \
    llvm::errs() << buffer.str();                                              \
  }

#define QAIC_DRIVER_CALL_LOG() QAIC_DRIVER_CALL_LOG_IMPL("QAICDriver")

// String conversion helper functions
const char *QStatusToString(QStatus status);
const char *QDevStatusToString(QDevStatus status);
const char *QLogLevelToString(QLogLevel level);

/// \brief Routes native QAIC messages to a per-device log sink.
///
/// Must outlive the native context that borrows it as callback userdata.
class QAICLogHandle {
public:
  /// Creates a handle with an optional minimum log level.
  QAICLogHandle(QID qid, std::optional<QLogLevel> logLevel);

  /// Closes the per-device log file, if one was opened.
  ~QAICLogHandle();

  /// Adapts the native callback ABI to write().
  static void callback(QLogLevel level, const char *message, void *userData);

  /// Writes a message when the configured log level permits it.
  void write(QLogLevel level, llvm::StringRef message);

  /// Returns whether this handle has an active sink for the given level.
  bool enabled(QLogLevel level) const {
    return (logToStderr_ || output_) && shouldLog(level);
  }

private:
  /// Applies the configured minimum level to a native QAIC message.
  bool shouldLog(QLogLevel level) const;

  bool logToStderr_;
  std::optional<QLogLevel> logLevel_;
  std::mutex mutex_;
  std::unique_ptr<llvm::raw_fd_ostream> output_;
};

class QAICDriver {

public:
  // Define wrapper member functions using macro
#define QAIC_FUNC(name, ret, ...)                                              \
  ret name(EXPAND_PARAMS(__VA_ARGS__)) const {                                 \
    QAIC_DRIVER_CALL_LOG();                                                    \
    M_PROFILE_TRACY_ZONE(#name, M_PROFILE_COLOR_GREEN);                        \
    return name##_(EXPAND_ARGS(__VA_ARGS__));                                  \
  }
#include "QAICDriver.inc"
#undef QAIC_FUNC

  // Whether the loaded library carries the qshmem overlay's entry points.
  // The stock SDK exports none of them, so this is the process-wide "is
  // qshmem available" answer; the optional wrappers above must not be
  // called when it returns false.
  bool hasQshmem() const { return qaicJitQshmemGetUniqueId_ != nullptr; }

  static ErrorOr<const QAICDriver &> get();

  // QAICDriver object lifetime is tied to a static unique_ptr.
  QAICDriver() = default;
  ~QAICDriver() = default;

private:
  // Enable in-depth logging at build time.
  static constexpr bool do_call_log = false;

  // Shared library name for the QAIC driver.
  static const char lib_name[];

  // Define function pointer typedefs and members using macro
#define QAIC_FUNC(name, ret, ...)                                              \
  using t##name = ret(__VA_ARGS__);                                            \
  t##name *name##_;

#include "QAICDriver.inc"

#undef QAIC_FUNC

  static ErrorOr<std::unique_ptr<QAICDriver>> allocAndInitDriver();
};

#undef QAIC_DRIVER_CALL_LOG

} // namespace M::Driver

#endif // ASYNCRT_LIB_DEVICECONTEXT_QAIC_QAICDRIVER_H
