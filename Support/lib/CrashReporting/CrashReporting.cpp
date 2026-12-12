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

#include "Support/CrashReporting/CrashReporting.h"

#include "Config/Version.h"
#include "Support/Configuration.h"
#include "Support/Error.h"
#include "Support/ErrorOr.h"

#include "llvm/ADT/SmallString.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/ADT/Twine.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/Program.h"
#include "llvm/Support/raw_ostream.h"
#include <cassert>
#include <cstdio>
#include <filesystem>
#include <map>
#include <mutex>
#include <string>
#include <string_view>
#include <utility>

#include "Support/LLVMForwardDecls.h"
#include "Support/LogicalResult.h"
#include "client/annotation.h"
#include "client/crash_report_database.h"
#include "client/crashpad_client.h"
#include "client/settings.h"
#include "client/simulate_crash.h" // IWYU pragma: keep (CRASHPAD_SIMULATE_CRASH)

#ifdef __APPLE__
#include <mach/exception_types.h>
#include <mach/mach_init.h>
#include <mach/mach_port.h>
#include <mach/port.h>
#include <mach/task.h>
#include <mach/thread_status.h>
#endif

#ifdef __linux__
#include <csignal>
#include <iterator>
#endif

using namespace M;

static constexpr llvm::StringLiteral kHandlerProgramName =
    "modular-crashpad-handler";
static constexpr llvm::StringLiteral kDefaultURL =
    "https://crash-reporting.modular.com";

static bool crashpadStarted = false;

#ifdef __APPLE__
namespace {
struct ExceptionPorts {
  exception_mask_t masks[EXC_TYPES_COUNT];
  mach_port_t ports[EXC_TYPES_COUNT];
  exception_behavior_t behaviors[EXC_TYPES_COUNT];
  thread_state_flavor_t flavors[EXC_TYPES_COUNT];
  mach_msg_type_number_t count;
};
} // namespace

static ExceptionPorts suspendedExceptionPorts;
#endif

#ifdef __linux__
// The signals Crashpad handles on Linux (`kCrashSignals` in Crashpad's
// `util/posix/signals.cc`).
static constexpr int kCrashSignals[] = {SIGABRT, SIGBUS,  SIGFPE, SIGILL,
                                        SIGQUIT, SIGSEGV, SIGSYS, SIGTRAP,
                                        SIGXCPU, SIGXFSZ};
using CrashSignalActions = struct sigaction[std::size(kCrashSignals)];
static CrashSignalActions actionsBeforeCrashpad;
static CrashSignalActions crashpadActions;

static void getCrashSignalActions(CrashSignalActions &actions) {
  for (size_t i = 0; i < std::size(kCrashSignals); ++i)
    sigaction(kCrashSignals[i], nullptr, &actions[i]);
}

static void setCrashSignalActions(const CrashSignalActions &actions) {
  for (size_t i = 0; i < std::size(kCrashSignals); ++i)
    sigaction(kCrashSignals[i], &actions[i], nullptr);
}
#endif

std::filesystem::path
M::getCrashDatabasePath(const std::filesystem::path &dataFolder) {
  return dataFolder / "crashdb";
}

ErrorOr<std::filesystem::path> M::getCrashpadHandlerPath(Config *settings) {
  StringRef program("");
  if (settings) {
    program = settings->getValue("crash_reporting.handler_path");
  }
  std::string foundProgram;
  if (program.empty()) {
    // N.B.: Errors from findProgramByName are intentionally ignored for the
    // same reason as above.
    if (auto programOr = llvm::sys::findProgramByName(kHandlerProgramName)) {
      foundProgram = std::move(*programOr);
      program = foundProgram;
    }
  }
  // No luck.
  if (program.empty())
    return Error("unable to locate crashpad handler executable");
  return std::string_view(program);
}

static ErrorOrSuccess tryInitCrashpad(StringRef program, StringRef machineID,
                                      StringRef machineIDSource,
                                      StringRef sessionID, Config *settings) {
  // Crashpad needs a few paths and other configuration bits:
  //   - Path of the handler executable (This runs alongside the Mojo driver;
  //     in case the driver crashes, the handler inspects the driver in its
  //     crashed state and generates a crash report)
  //   - Crash database, to put the crashes in before they are sent off
  //   - URL to upload crash reports to
  auto dataFolderOr = Config::getModularDataFolderPath();
  if (dataFolderOr.isError())
    return dataFolderOr.takeError();
  std::filesystem::path databasePath = getCrashDatabasePath(*dataFolderOr);

  auto handlerPathOr = getCrashpadHandlerPath(settings);
  if (handlerPathOr)
    return Error(llvm::Twine("while locating crashpad handler: ") +
                 handlerPathOr.getError());
  std::filesystem::path handlerPath = std::move(*handlerPathOr);
  std::string url("");
  if (settings)
    url = settings->getValue("crash_reporting.url");
  if (url.empty())
    url = kDefaultURL.str();
  assert(!url.empty() && "Crashpad URL must not be empty.");
  url = llvm::Twine(url + "/" + program).str();

  // Update the database if reporting is not enabled. In most
  // cases this will just read the existing database settings and not change.
  auto database =
      crashpad::CrashReportDatabase::Initialize(base::FilePath(databasePath));
  bool uploadsEnabled = false;
  if (database != nullptr && database->GetSettings() != nullptr &&
      (!database->GetSettings()->GetUploadsEnabled(&uploadsEnabled) ||
       !uploadsEnabled))
    database->GetSettings()->SetUploadsEnabled(true);

  // Setup all the annotations.
  std::map<std::string, std::string> annotations;
  annotations["program"] = std::string(program);
  annotations["version"] = getModularVersionString();
  // Must match the usage telemetry lane's machineid/sessionid resource
  // attributes so crash reports can be joined with usage events.
  annotations["machineid"] = std::string(machineID);
  annotations["machineid.source"] = std::string(machineIDSource);
  annotations["sessionid"] = std::string(sessionID);

  // Launch Crashpad handler.
#ifdef __linux__
  getCrashSignalActions(actionsBeforeCrashpad);
#endif
  crashpad::CrashpadClient client;
  if (!client.StartHandler(
          base::FilePath(handlerPath), base::FilePath(databasePath),
          /*metrics_dir=*/base::FilePath(databasePath), std::string(url),
          /*annotations=*/annotations,
          /*arguments=*/{"--no-rate-limit"}, /*restartable=*/true,
          /*asynchronous_start=*/false))
    return Error("crashpad failed to start handler");
#ifdef __linux__
  getCrashSignalActions(crashpadActions);
#endif
  crashpadStarted = true;
  return success();
}

void M::suspendCrashReporting() {
  if (!crashpadStarted)
    return;
#ifdef __APPLE__
  // A swap, not a set: the old ports come back as send rights, kept until
  // resumeCrashReporting(). Crashpad's handler exits when it loses its last
  // sender, and Crashpad's restart thread in this process would then start a
  // new handler.
  ExceptionPorts &saved = suspendedExceptionPorts;
  saved.count = EXC_TYPES_COUNT;
  if (task_swap_exception_ports(
          mach_task_self(), EXC_MASK_CRASH | EXC_MASK_RESOURCE | EXC_MASK_GUARD,
          MACH_PORT_NULL, EXCEPTION_STATE_IDENTITY | MACH_EXCEPTION_CODES,
          THREAD_STATE_NONE, saved.masks, &saved.count, saved.ports,
          saved.behaviors, saved.flavors) != KERN_SUCCESS)
    saved.count = 0;
#elif defined(__linux__)
  setCrashSignalActions(actionsBeforeCrashpad);
#endif
}

void M::resumeCrashReporting() {
  if (!crashpadStarted)
    return;
#ifdef __APPLE__
  ExceptionPorts &saved = suspendedExceptionPorts;
  for (mach_msg_type_number_t i = 0; i < saved.count; ++i) {
    task_set_exception_ports(mach_task_self(), saved.masks[i], saved.ports[i],
                             saved.behaviors[i], saved.flavors[i]);
    if (MACH_PORT_VALID(saved.ports[i]))
      mach_port_deallocate(mach_task_self(), saved.ports[i]);
  }
  saved.count = 0;
#elif defined(__linux__)
  setCrashSignalActions(crashpadActions);
#endif
}

void M::initCrashpadForProgram(StringRef program, StringRef machineID,
                               StringRef machineIDSource, StringRef sessionID,
                               Config *settings) {
  if (auto error = tryInitCrashpad(program, machineID, machineIDSource,
                                   sessionID, settings))
    llvm::errs() << "Failed to initialize Crashpad.  "
                    "Crash reporting will not be available.  "
                    "Cause: "
                 << error.getError() << "\n";
}

namespace {
// Crashpad reads annotations out of the crashed process, so the storage has to
// outlive every thread that can reach report_fatal_error.
crashpad::StringAnnotation<4096> llvmFatalAnnotation{"llvm_fatal_message"};
} // namespace

// Parallel compilation threads can race here; the last writer wins.
static void llvmFatalErrorHandler(void *, const char *reason, bool) {
  {
    static std::mutex llvmFatalMutex;
    std::lock_guard<std::mutex> lock(llvmFatalMutex);
    llvmFatalAnnotation.Set(reason);
  }

  // LLVM prints nothing itself once a handler is installed. One write, so a
  // concurrent thread cannot split the line, and not through llvm::errs(),
  // whose failure path calls report_fatal_error.
  llvm::SmallString<512> message;
  llvm::raw_svector_ostream(message) << "LLVM ERROR: " << reason << "\n";
  std::fwrite(message.data(), 1, message.size(), stderr);

  // report_fatal_error runs the interrupt handlers and aborts once this
  // returns.
}

void M::installLLVMFatalErrorHandler() {
  static std::once_flag installed;
  std::call_once(installed, [] {
    llvm::install_fatal_error_handler(llvmFatalErrorHandler);
  });
}

void M::generateNonFatalDump() { CRASHPAD_SIMULATE_CRASH(); }
