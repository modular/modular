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

#ifndef KGEN_TARGET_VULKAN_VULKANTRAITS_H
#define KGEN_TARGET_VULKAN_VULKANTRAITS_H

namespace M::KGEN {

class TargetTraits;

/// Returns the plugin's target traits, initializing the SPIR-V target once.
/// Returns null if pinning or registration failed.
const TargetTraits *getVulkanTraits();

} // namespace M::KGEN

#endif // KGEN_TARGET_VULKAN_VULKANTRAITS_H
