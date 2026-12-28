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
// This file implements the QAIC driver.
//
//===----------------------------------------------------------------------===//

#include "QAICDriver.h"

#include "Support/ErrorOr.h"
#include "Support/PlatformUtils.h"
#include "llvm/ADT/SmallString.h"
#include "llvm/ADT/Twine.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/Process.h"

#include <dlfcn.h>
#include <stdlib.h>
#include <string.h>

namespace M::Driver {

QAICLogHandle::QAICLogHandle(QID qid, std::optional<QLogLevel> logLevel)
    : logToStderr_(true), logLevel_(logLevel) {
  // A missing level keeps the stderr fallback without creating a dump sink.
  if (!logLevel_)
    return;

  // Use a separate directory for each device so multi-device runs are easy to
  // inspect without interleaving messages from different contexts.
  auto dumpDir = llvm::sys::Process::GetEnv("QAIC_DUMP_DIR");
  llvm::SmallString<128> path(dumpDir && !dumpDir->empty()
                                  ? llvm::StringRef(*dumpDir)
                                  : llvm::StringRef("./qaic-dumps"));
  std::string deviceName = "device_" + std::to_string(qid);
  llvm::sys::path::append(path, deviceName);
  if (auto ec = llvm::sys::fs::create_directories(path)) {
    llvm::errs() << "warning: unable to create QAIC_DUMP_DIR '" << path
                 << "': " << ec.message() << "\n";
    return;
  }

  // Separate handles and processes must not overwrite each other's logs.
  llvm::sys::path::append(path, "_%%%%%%.log");
  int fd = -1;
  llvm::SmallString<128> logPath;
  if (auto ec = llvm::sys::fs::createUniqueFile(
          path, fd, logPath, llvm::sys::fs::OF_None,
          llvm::sys::fs::owner_read | llvm::sys::fs::owner_write)) {
    llvm::errs() << "warning: unable to open Dragonfly log '" << path
                 << "': " << ec.message() << "\n";
    return;
  }
  output_ = std::make_unique<llvm::raw_fd_ostream>(fd, /*shouldClose=*/true);
  logToStderr_ = false;
}

QAICLogHandle::~QAICLogHandle() {
  // Close explicitly so file errors are reported before the handle is gone.
  if (!output_)
    return;
  // Flush buffered records while the file descriptor is still valid.
  output_->flush();
  output_->close();
  if (auto ec = output_->error()) {
    llvm::errs() << "warning: unable to close Dragonfly log: " << ec.message()
                 << "\n";
    output_->clear_error();
  }
}

void QAICLogHandle::callback(QLogLevel level, const char *message,
                             void *userData) {
  // The native context supplies this handle as callback user data.
  if (auto *handle = static_cast<QAICLogHandle *>(userData))
    handle->write(level, message ? message : "");
}

void QAICLogHandle::write(QLogLevel level, llvm::StringRef message) {
  // Filter before formatting or taking the lock because callbacks can be
  // frequent during command-buffer execution.
  if (!enabled(level))
    return;

  llvm::SmallString<256> entry;
  llvm::raw_svector_ostream os(entry);
  os << "[qaic][" << QLogLevelToString(level) << "] " << message;
  if (message.empty() || message.back() != '\n')
    os << '\n';

  // Serialize writes so each callback produces one complete log entry.
  std::lock_guard<std::mutex> lock(mutex_);
  if (logToStderr_)
    llvm::errs() << entry;
  if (output_) {
    *output_ << entry;
    output_->flush();
    if (auto ec = output_->error()) {
      llvm::errs() << "warning: unable to write Dragonfly log: " << ec.message()
                   << "\n";
      output_->clear_error();
    }
  }
}

bool QAICLogHandle::shouldLog(QLogLevel level) const {
  // QLogLevel values are ordered from most verbose to most severe.
  return !logLevel_.has_value() || level >= *logLevel_;
}

#if MODULAR_LINUX
const char QAICDriver::lib_name[] = "libQAic.so";
#else
const char QAICDriver::lib_name[] = "";
#endif

ErrorOr<std::unique_ptr<QAICDriver>> QAICDriver::allocAndInitDriver() {
  if (strcmp("", lib_name) == 0) {
    return Error(
        llvm::Twine("Failed to open QAIC library: "
                    "qaic is not supported on this operating system."));
  }

  // Use QAIC_LIB_PATH when it has a value; otherwise let the loader find the
  // default library name.
  const char *envPath = getenv("QAIC_LIB_PATH");
  const char *libPath = envPath && *envPath ? envPath : lib_name;

  // The library's threads outlive static teardown, so keep it mapped until
  // exit. RTLD_GLOBAL lets the JIT resolve the QAIC symbols.
  void *dlLib = dlopen(libPath, RTLD_NOW | RTLD_GLOBAL | RTLD_NODELETE);
  if (dlLib == nullptr)
    return Error(llvm::Twine("Failed to open library \"") + libPath +
                 "\": " + dlerror());

  // Allocate a driver and register all of the used shared library entry points.
  auto driver = std::make_unique<QAICDriver>();

#define QAIC_FUNC(name, ...)                                                   \
  driver->name##_ = reinterpret_cast<t##name *>(dlsym(dlLib, #name));          \
  if (driver->name##_ == nullptr)                                              \
    return Error(llvm::Twine("Failed to find symbol \"") + #name +             \
                 "\" in \"" + libPath + "\"");

// Optional symbols (the qshmem overlay set) resolve to null on a stock SDK
// instead of failing driver init; hasQshmem() gates every use.
#define QAIC_FUNC_OPTIONAL(name, ...)                                          \
  driver->name##_ = reinterpret_cast<t##name *>(dlsym(dlLib, #name));

#include "QAICDriver.inc"
#undef QAIC_FUNC
#undef QAIC_FUNC_OPTIONAL

  return driver;
}

ErrorOr<const QAICDriver &> QAICDriver::get() {
  static ErrorOr<std::unique_ptr<QAICDriver>> errOrDriver =
      allocAndInitDriver();

  if (errOrDriver) {
    return Error(errOrDriver.getError());
  }

  return *errOrDriver.get();
}

// String conversion helper functions
const char *QStatusToString(QStatus status) {
  switch (status) {
  case QS_SUCCESS:
    return "QS_SUCCESS";
  case QS_PERM:
    return "QS_PERM";
  case QS_AGAIN:
    return "QS_AGAIN";
  case QS_NOMEM:
    return "QS_NOMEM";
  case QS_BUSY:
    return "QS_BUSY";
  case QS_NODEV:
    return "QS_NODEV";
  case QS_INVAL:
    return "QS_INVAL";
  case QS_NOSPC:
    return "QS_NOSPC";
  case QS_BADFD:
    return "QS_BADFD";
  case QS_TIMEDOUT:
    return "QS_TIMEDOUT";
  case QS_PROTOCOL:
    return "QS_PROTOCOL";
  case QS_UNSUPPORTED:
    return "QS_UNSUPPORTED";
  case QS_DATA_CRC_ERROR:
    return "QS_DATA_CRC_ERROR";
  case QS_NSP_ALLOC_ERROR:
    return "QS_NSP_ALLOC_ERROR";
  case QS_DEV_ERROR:
    return "QS_DEV_ERROR";
  case QS_ERROR:
    return "QS_ERROR";
  }
  return "QS_UNKNOWN";
}

const char *QDevStatusToString(QDevStatus status) {
  switch (status) {
  case QDS_INITIALIZING:
    return "QDS_INITIALIZING";
  case QDS_READY:
    return "QDS_READY";
  case QDS_SAFE:
    return "QDS_SAFE";
  case QDS_ERROR:
    return "QDS_ERROR";
  }
  return "QDS_UNKNOWN";
}

const char *QLogLevelToString(QLogLevel level) {
  switch (level) {
  case QL_DEBUG:
    return "QL_DEBUG";
  case QL_INFO:
    return "QL_INFO";
  case QL_WARN:
    return "QL_WARN";
  case QL_ERROR:
    return "QL_ERROR";
  }
  return "QL_UNKNOWN";
}

} // namespace M::Driver
