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
// Per-target metadata for targets serviced by a dynamically-loaded compiler
// plugin: a registered dispatcher that resolves a triple to the `TargetTraits`
// each loaded plugin hands back through its `M_KGEN_getTargetTraits` entry
// point. A dlopen'd plugin cannot reach this process's registry from its own
// static-init, so the host registers what the plugin hands back.
//
//===----------------------------------------------------------------------===//

#include "Target/TargetTraits.h"

#include "Mojo/Support/max_license/PluginUtils.h"

#include "llvm/ADT/StringMap.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/WithColor.h"
#include "llvm/TargetParser/Triple.h"

#include <memory>
#include <string>
#include <vector>

namespace M::KGEN {
namespace {

/// Signature of a plugin's `M_KGEN_getTargetTraits` entry point.
using GetTargetTraitsFn = const TargetTraits *(*)();

/// Calls each loaded plugin's `M_KGEN_getTargetTraits` and warns when two
/// plugins provide one target.
std::vector<const TargetTraits *> collectPluginTraits() {
  std::vector<const TargetTraits *> traits;
  // Two plugins can provide one target. The traits, lowering and backend
  // dispatchers each pick the first plugin that matches a triple. The
  // warning names that plugin as the one in use.
  llvm::StringMap<const Plugin *> providers;
  for (const std::unique_ptr<Plugin> &plugin :
       PluginManager::get().getPlugins()) {
    ErrorOr<GetTargetTraitsFn> fnOr = getFunction<GetTargetTraitsFn>(
        plugin->getHandle(), "M_KGEN_getTargetTraits");
    if (fnOr.isError())
      continue;
    const TargetTraits *traitsForPlugin = (*fnOr)();
    if (!traitsForPlugin)
      continue;
    auto [it, inserted] =
        providers.try_emplace(traitsForPlugin->name(), plugin.get());
    if (!inserted) {
      const std::string &used = it->second->getSoPath();
      llvm::WithColor::warning()
          << "compiler plugins '" << used << "' and '" << plugin->getSoPath()
          << "' both provide target '" << traitsForPlugin->name()
          << "'; using '" << used << "'\n";
    }
    traits.push_back(traitsForPlugin);
  }
  return traits;
}

/// The `TargetTraits` each loaded plugin hands back.
llvm::ArrayRef<const TargetTraits *> pluginTraits() {
  static const std::vector<const TargetTraits *> traits = collectPluginTraits();
  return traits;
}

/// Dispatcher for plugin-contributed traits: never describes a target itself
/// (`matches()` is false); `resolve()` hands off to a plugin's traits, which
/// the registry prefers over a direct match.
class PluginTraits final : public TargetTraits {
public:
  llvm::StringRef name() const override { return "plugin"; }

  bool matches(const llvm::Triple &) const override { return false; }

  const TargetTraits *resolve(const llvm::Triple &triple) const override {
    for (const TargetTraits *traits : pluginTraits()) {
      if (traits->matches(triple))
        return traits;
    }
    return nullptr;
  }

  // Never queried on the dispatcher itself; callers resolve first.
  llvm::StringRef getAsmExtension() const override {
    llvm_unreachable(
        "PluginTraits dispatcher has no extensions; resolve first");
  }
  llvm::StringRef getLLVMExtension() const override {
    llvm_unreachable(
        "PluginTraits dispatcher has no extensions; resolve first");
  }
  llvm::StringRef getObjectExtension() const override {
    llvm_unreachable(
        "PluginTraits dispatcher has no extensions; resolve first");
  }
  llvm::StringRef getBitcodeExtension() const override {
    llvm_unreachable(
        "PluginTraits dispatcher has no extensions; resolve first");
  }

  // Queried when rendering the `--help` emission-kind table, which iterates
  // every registered traits object; empty omits the dispatcher from it.
  llvm::ArrayRef<EmissionKind> supportedEmissionKinds() const override {
    return {};
  }

  // This is max only target
  bool isBaseTarget() const override { return false; }
};

/// A query that walks the registry would miss a plugin's target, because the
/// dispatcher above answers only `resolve()`. This hands the registry the
/// loader. The registry calls it on its first query.
struct RegisterPluginLoader {
  RegisterPluginLoader() {
    TargetTraitsRegistry::get().setPluginLoader(pluginTraits);
  }
};

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wglobal-constructors"
RegisterTargetTraits<PluginTraits> registerPluginTraits;
RegisterPluginLoader registerPluginLoader;
#pragma GCC diagnostic pop

} // namespace
} // namespace M::KGEN
