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

#include "Mojo/Support/Configuration.h"
#include "Support/Configuration.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/Twine.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/Process.h"
#include <optional>
#include <system_error>
#include <variant> // IWYU pragma: keep (std::visit)

using namespace M;
using namespace M::KGEN;

#define _STRINGIFY(str) #str
#define _X_STRINGIFY(str) _STRINGIFY(str)
#define STRINGIFY_MOJO_CONFIG(path) _X_STRINGIFY(MOJO_CONFIG_SECTION) path

#ifndef MOJO_CONFIG_SECTION // NOLINT(ifdef), Wundef doesn't handle the define
#error "Expected MOJO_CONFIG_SECTION to be set"
#endif

ErrorOr<std::filesystem::path> MojoConfig::getConfigFilePath() const {
  if (const Config *val = std::get_if<Config>(&configSource))
    return val->getConfigFilePath();
  return Error("Configuration file path unavailable from settings");
}

static Config &getConfigFrom(Config &config) { return config; }

static Config &getConfigFrom(Config *config) { return *config; }

Config &MojoConfig::getConfig() {
  return std::visit([](auto &src) -> Config & { return getConfigFrom(src); },
                    configSource);
}

StringRef MojoConfig::getValue(StringLiteral key) {
  return getConfig().getValue(key);
}

StringRef MojoConfig::getPath(StringLiteral key, StringRef relativePath) {
  return getConfig().getPath(key, relativePath);
}

//===----------------------------------------------------------------------===//
// MojoConfig
//===----------------------------------------------------------------------===//

ErrorOr<MojoConfig> MojoConfig::open() {
  ErrorOr<Config> config = Config::open();
  if (config.isError())
    return config.takeError();
  return MojoConfig(std::move(*config));
}

MojoConfig MojoConfig::fromContext(ContextRef ctx) {
  return MojoConfig(ctx->get<Config>());
}

//===----------------------------------------------------------------------===//
// Parser Configurations
//===----------------------------------------------------------------------===//

void MojoConfig::getParserImportPaths(SmallVectorImpl<StringRef> &paths) {
  StringRef importPaths = getValue(STRINGIFY_MOJO_CONFIG(".import_path"));
  importPaths.split(paths, ',', /*MaxSplit=*/-1, /*KeepEmpty=*/false);
}

static constexpr StringLiteral getLibExtension() {
#ifdef __APPLE__
  return ".dylib";
#else
  return ".so";
#endif
}

//===----------------------------------------------------------------------===//
// Plugin Configurations
//===----------------------------------------------------------------------===//

SmallVector<std::string> MojoConfig::getPluginPaths(StringRef defaultPaths) {
  // MODULAR_COMPILER_PLUGINS overrides `mojo_plugin_paths`, so a run can try
  // other plugins without editing modular.cfg. An empty value counts as unset.
  // A launcher that always sets the variable then keeps modular.cfg in effect.
  std::optional<std::string> envPaths =
      llvm::sys::Process::GetEnv("MODULAR_COMPILER_PLUGINS");
  StringRef selectedPaths =
      envPaths && !envPaths->empty()
          ? StringRef(*envPaths)
          : getConfig().getValueOr(STRINGIFY_MOJO_CONFIG(".mojo_plugin_paths"),
                                   defaultPaths);
  SmallVector<StringRef> selected;
  selectedPaths.split(selected, ';', /*MaxSplit=*/-1, /*KeepEmpty=*/false);
  SmallVector<std::string> paths(selected.begin(), selected.end());

  // The plugin directory holds targets that ship with the compiler, so they
  // load even when nothing names them. They load after the named plugins
  // because the first plugin to claim a target handles it. A locally built
  // plugin therefore overrides its shipped copy. Directory order varies by
  // file system, so sort for a stable load order.
  size_t numSelected = paths.size();
  StringRef pluginDir = getPath(STRINGIFY_MOJO_CONFIG(".compiler_plugin_dir"),
                                "lib/mojo-compiler-plugins");
  std::error_code ec;
  for (llvm::sys::fs::directory_iterator it(pluginDir, ec), end;
       !ec && it != end; it.increment(ec)) {
    if (llvm::sys::path::extension(it->path()) == getLibExtension())
      paths.push_back(it->path());
  }
  llvm::sort(paths.begin() + numSelected, paths.end());
  return paths;
}

//===----------------------------------------------------------------------===//
// LLDB Configurations
//===----------------------------------------------------------------------===//

StringRef MojoConfig::getLLDBPluginPath() {
  return getPath(STRINGIFY_MOJO_CONFIG(".lldb_plugin_path"),
                 ("lib/libMojoLLDB" + getLibExtension()).str());
}

StringRef MojoConfig::getLLDBPath() {
  return getPath(STRINGIFY_MOJO_CONFIG(".lldb_path"), "bin/mojo-lldb");
}

//===----------------------------------------------------------------------===//
// JIT Configurations
//===----------------------------------------------------------------------===//

StringRef MojoConfig::getCompilerRTPath() {
  return getPath(STRINGIFY_MOJO_CONFIG(".compilerrt_path"),
                 ("lib/libKGENCompilerRTShared" + getLibExtension()).str());
}

StringRef MojoConfig::getCompilerRTTSanPath() {
  return getPath(
      STRINGIFY_MOJO_CONFIG(".compilerrt_tsan_path"),
      ("lib/tsan/libKGENCompilerRTShared" + getLibExtension()).str());
}

StringRef MojoConfig::getMDriverTSanPath() {
  return getPath(STRINGIFY_MOJO_CONFIG(".mdriver_tsan_path"),
                 ("lib/tsan/libMDriver" + getLibExtension()).str());
}

StringRef MojoConfig::getRuntimeGlobalsTSanPath() {
  return getPath(
      STRINGIFY_MOJO_CONFIG(".runtime_globals_tsan_path"),
      ("lib/tsan/libAsyncRTRuntimeGlobals" + getLibExtension()).str());
}

StringRef MojoConfig::getMGPRTPath() {
  return getPath(STRINGIFY_MOJO_CONFIG(".mgprt_path"),
                 ("lib/libMGPRT" + getLibExtension()).str());
}

//===----------------------------------------------------------------------===//
// Driver Configurations
//===----------------------------------------------------------------------===//

StringRef MojoConfig::getDriverPath() {
  return getPath(STRINGIFY_MOJO_CONFIG(".driver_path"), "bin/mojo");
}

StringRef MojoConfig::getLSPServerPath() {
  return getPath(STRINGIFY_MOJO_CONFIG(".lsp_server_path"),
                 "bin/mojo-lsp-server");
}

StringRef MojoConfig::getMBlackPath() {
  return getPath(STRINGIFY_MOJO_CONFIG(".mblack_path"), "bin/mblack");
}

StringRef MojoConfig::getREPLEntryPoint() {
  return getPath(STRINGIFY_MOJO_CONFIG(".repl_entry_point"),
                 "lib/mojo-repl-entry-point");
}

StringRef MojoConfig::getLinkerDriver() {
  return getValue(STRINGIFY_MOJO_CONFIG(".linker_driver"));
}

StringRef MojoConfig::getLLDPath() {
  return getPath(STRINGIFY_MOJO_CONFIG(".lld_path"), "bin/lld");
}

void MojoConfig::setLLDPathOverride(StringRef path) {
  Config::setGlobalValue(STRINGIFY_MOJO_CONFIG(".lld_path"), path);
}

void MojoConfig::appendSystemLibraryLinkArgs(SmallVectorImpl<StringRef> &libs) {
  if (auto maybeSystemLibsArg =
          getConfig().maybeGetValue(STRINGIFY_MOJO_CONFIG(".system_libs"))) {
    maybeSystemLibsArg.value().split(libs, ',', /*MaxSplit=*/-1,
                                     /*KeepEmpty=*/false);
  }
}

void MojoConfig::appendSharedLibraryLinkArgs(SmallVectorImpl<StringRef> &args) {
  StringRef sharedLibsArg = getValue(STRINGIFY_MOJO_CONFIG(".shared_libs"));
  if (!sharedLibsArg.empty()) {
    sharedLibsArg.split(args, ',', /*MaxSplit=*/-1, /*KeepEmpty=*/false);
  } else {
    // Mini-hack: We make up some imaginary config sections so that the config
    // will intern some strings for us. Otherwise, we'd have to intern the whole
    // string and then parse it back out.
    args.push_back("-Xlinker");
    args.push_back("-rpath");
    args.push_back("-Xlinker");
    args.push_back(getPath(STRINGIFY_MOJO_CONFIG(".shared_libs_lib"), "lib"));
  }

  // The AsyncRT Mojo bindings ship in max-core, not in the mojo compiler
  // package, so a base Mojo install simply does not have them. Link them
  // whenever they are installed: a `.mojoc` records no cc dependencies, so
  // this is the only way `mojo build` can learn that an imported package
  // (`max`) needs them. Bazel builds resolve the same library through the
  // dependency graph instead and never reach this.
  StringRef bindings =
      getPath(STRINGIFY_MOJO_CONFIG(".shared_libs_artmb"),
              ("lib/libAsyncRTMojoBindings" + getLibExtension()).str());
  if (llvm::sys::fs::exists(bindings))
    args.push_back(bindings);
}

StringRef MojoConfig::getMojoConfigSection() {
  return _X_STRINGIFY(MOJO_CONFIG_SECTION);
}
