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
//
// Facade in front of Crashpad for crash reporting.  This is not a part of the
// MSupport CMake target, instead you need to explicitly link against
// MCrashReporting.
//
//===----------------------------------------------------------------------===//

#ifndef SUPPORT_CRASHREPORTING_H
#define SUPPORT_CRASHREPORTING_H

#include "Support/Configuration.h"
#include "Support/ForwardDecls.h"
#include "Support/LLVMForwardDecls.h"
#include "Support/SymbolExport.h"
#include <filesystem>

namespace M {

class Config;

/// Attempt to locate the Crashpad handler executable.
///
/// If specified in the configuration, that takes precedence.  Otherwise, we
/// look alongside the running executable, or failing that, anywhere on the
/// PATH.
MODULAR_CXX_EXPORT ErrorOr<std::filesystem::path>
getCrashpadHandlerPath(Config *settings);

/// Pick a location to store crash data in.
///
/// Returns the "crashdb" directory inside of the modular passed dataPath
MODULAR_CXX_EXPORT std::filesystem::path
getCrashDatabasePath(const std::filesystem::path &dataPath);

/// Initialize crash reporting for currently running executable.
///
/// Note that this makes fairly invasive changes to the process environment
/// (removing existing signal handlers and adding new ones, spawning a
/// subprocess (potentially interfering with SIGCHLD handling), modifying the
/// process-global exception port on Darwin, etc) so it should only be called
/// from code that reasonably "owns" the process, not from a library where we
/// don't know what the rest of the code in the process is doing.
///
/// The program parameter is used for metadata when posting to the crashpad
/// API, which allows for clustering crashes server-side for analysis; this
/// should be simple and fixed (e.g. "mojo" is a good name). The machineID,
/// machineIDSource and sessionID parameters are the values from
/// Telemetry::createLocalIDs(), attached as annotations so crash reports can
/// be joined with usage events. The optional settings supply
/// crash_reporting.handler_path and crash_reporting.url.
void initCrashpadForProgram(StringRef program, StringRef machineID,
                            StringRef machineIDSource, StringRef sessionID,
                            Config *settings = nullptr);

/// Stops Crashpad from reporting a crash of this process, or of a process it
/// forks, until resumeCrashReporting(). On macOS this clears the `EXC_CRASH`,
/// `EXC_RESOURCE` and `EXC_GUARD` exception ports; on Linux the crash signals
/// get back the actions they had before Crashpad started. Does nothing if
/// Crashpad did not start. Not thread-safe. Calls must alternate, starting with
/// suspendCrashReporting().
void suspendCrashReporting();

/// Undoes the last suspendCrashReporting().
void resumeCrashReporting();

/// Record the llvm::report_fatal_error diagnostic in a Crashpad annotation.
///
/// LLVM writes it to stderr only, so what the report needs to be actionable -
/// the failing node, the function - never reaches the crash database.
/// Idempotent, and independent of whether Crashpad started.
void installLLVMFatalErrorHandler();

/// Generate a crash dump with the current state of the process, without
/// actually causing the current process to crash and terminate.
/// initCrashpadForProgram must have been previously called.
MODULAR_CXX_EXPORT void generateNonFatalDump();

} // namespace M

#endif // SUPPORT_CRASHREPORTING_H
