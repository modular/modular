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
// Restricts the supported devices to the one arch the build targets. A host
// can carry runtimes for several devices this plugin names, such as the B580
// and the Intel CPU, and a build compiles kernels for exactly one of them.
//
//===----------------------------------------------------------------------===//

#ifndef PLUGINS_OPENCL_TARGET_LIB_OPENCLDRIVER_DEVICEFILTER_H
#define PLUGINS_OPENCL_TARGET_LIB_OPENCLDRIVER_DEVICEFILTER_H

#include "Arch.h"

#include <optional>
#include <string_view>
#include <vector>

/// Returns the devices whose arch equals `arch`, in their enumeration order.
/// With no arch, returns every device: a build that targets no device has no
/// compile-time arch to match.
std::vector<SupportedDevice> filterByArch(std::vector<SupportedDevice> devices,
                                          std::optional<std::string_view> arch);

#endif // PLUGINS_OPENCL_TARGET_LIB_OPENCLDRIVER_DEVICEFILTER_H
