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

#ifndef KGEN_SUPPORT_INTERNAL_PLUGINUTILS_H
#define KGEN_SUPPORT_INTERNAL_PLUGINUTILS_H

#include "Support/SymbolExport.h"

#include "Support/ErrorOr.h"

#include "llvm/ADT/StringRef.h"
#include "llvm/ADT/Twine.h"

#include <dlfcn.h>
#include <memory>
#include <string>
#include <vector>

namespace M::KGEN {

/// Resolves `symbolName` in the loaded plugin `hdl` as a `FnType`.
template <typename FnType>
ErrorOr<FnType> getFunction(void *hdl, llvm::StringRef symbolName) {
  auto fnPtr = reinterpret_cast<FnType>(dlsym(hdl, symbolName.str().c_str()));
  if (!fnPtr) {
    return Error(llvm::StringRef("failed to resolve ") + symbolName +
                 dlerror());
  }
  return fnPtr;
}

/// Compiler plugin which can be loaded at runtime to extend the compiler's
/// functionality.
class Plugin {
public:
  Plugin(const std::string &path);
  MODULAR_CXX_EXPORT ~Plugin();

  void *getHandle() const { return handle; }

  /// Check if the plugin was successfully loaded.
  bool isLoaded() const;

  const std::string &getSoPath() const { return soPath; }

private:
  void *handle = nullptr;

  /// Plugin path.
  std::string soPath;
};

/// Loads the compiler plugins named by `modular.cfg` /
/// `MODULAR_COMPILER_PLUGINS` and owns them for callers to enumerate.
class PluginManager {
public:
  /// Returns the plugins, loaded on the first call and kept until exit.
  /// Pointers a plugin hands back therefore stay valid for every caller.
  MODULAR_CXX_EXPORT static const PluginManager &get();

  ~PluginManager() = default;

  /// The loaded plugins.
  const std::vector<std::unique_ptr<Plugin>> &getPlugins() const {
    return plugins;
  }

  /// Calls the `const T *()` entry point `symbolName` of each loaded plugin and
  /// returns the non-null results in plugin order. Skips a plugin that does not
  /// export `symbolName`.
  template <typename T>
  std::vector<const T *> collect(llvm::StringRef symbolName) const {
    using EntryPointFn = const T *(*)();
    std::vector<const T *> results;
    for (const std::unique_ptr<Plugin> &plugin : plugins) {
      ErrorOr<EntryPointFn> fnOr =
          getFunction<EntryPointFn>(plugin->getHandle(), symbolName);
      if (fnOr.isError())
        continue;
      if (const T *result = (*fnOr)())
        results.push_back(result);
    }
    return results;
  }

private:
  PluginManager();

  std::vector<std::unique_ptr<Plugin>> plugins;
};

} // namespace M::KGEN

#endif // KGEN_SUPPORT_INTERNAL_PLUGINUTILS_H
