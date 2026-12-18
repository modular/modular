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

#ifndef KGEN_TARGET_OPENCL_SPIRVINIT_H
#define KGEN_TARGET_OPENCL_SPIRVINIT_H

namespace M::KGEN {

/// Pins the plugin in memory and registers LLVM's SPIR-V targets, once.
/// Returns false if pinning failed; the plugin then registers nothing and its
/// entry points return null, so the host treats it as absent.
bool ensureSPIRVInitialized();

} // namespace M::KGEN

#endif // KGEN_TARGET_OPENCL_SPIRVINIT_H
