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
// The smallest complete Mojo compiler plugin: it announces itself and does
// nothing else. A real plugin adds `M_KGEN_*` entry points here to contribute
// target detection, lowering patterns, and passes.
//
//===----------------------------------------------------------------------===//

#include <cstdio>

namespace {

/// The plugin's whole payload. `dlopen` runs a shared object's static
/// constructors, and the loader in
/// `Mojo/lib/Support/max_license/PluginUtils.cpp` needs no exported symbol
/// beyond that to consider the plugin loaded -- so a static object is the least
/// machinery that proves the plugin was picked up. LLVM style otherwise forbids
/// static constructors; this is the deliberate exception, which is why the
/// target compiles with `-Wno-global-constructors`.
struct PluginAnnouncer {
  PluginAnnouncer() { std::fputs("Plugin enabled\n", stderr); }
};

[[maybe_unused]] const PluginAnnouncer announcer;

} // namespace
