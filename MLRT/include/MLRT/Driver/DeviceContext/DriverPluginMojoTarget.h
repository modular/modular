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
// Lets the graph compiler ask a driver plugin which Mojo function names its
// default accelerator `CompilationTarget`.
//
//===----------------------------------------------------------------------===//

#ifndef MLRT_DRIVER_DEVICECONTEXT_DRIVERPLUGINMOJOTARGET_H
#define MLRT_DRIVER_DEVICECONTEXT_DRIVERPLUGINMOJOTARGET_H

#include "Support/SymbolExport.h"

#include "llvm/ADT/StringRef.h"

#include <string>

namespace M::Driver {

/// The `M_DRIVER_PROPERTY_MOJO_TARGET` of the plugin for `api` in
/// `MODULAR_DRIVER_PLUGINS`, for example "my_plugin.target.default_target".
/// Empty when the variable names no plugin for `api` or the plugin does not
/// implement the property, so the caller falls back to `default_accelerator()`.
MODULAR_CXX_EXPORT std::string getDriverPluginMojoTarget(llvm::StringRef api);

} // namespace M::Driver

#endif // MLRT_DRIVER_DEVICECONTEXT_DRIVERPLUGINMOJOTARGET_H
