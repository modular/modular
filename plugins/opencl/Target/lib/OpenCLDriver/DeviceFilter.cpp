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

#include "DeviceFilter.h"

#include <utility>

std::vector<SupportedDevice>
filterByArch(std::vector<SupportedDevice> devices,
             std::optional<std::string_view> arch) {
  if (!arch)
    return devices;
  std::vector<SupportedDevice> kept;
  for (SupportedDevice &device : devices)
    if (device.arch == *arch)
      kept.push_back(std::move(device));
  return kept;
}
