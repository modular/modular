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
// Entry points of the Dragonfly compiler plugin. The host's PluginTraits,
// PluginBackend and PluginLowering dispatchers look them up by name.
//
//===----------------------------------------------------------------------===//

#include "KGENToLLVM/Target/Hexagon/HexagonLowering.h"
#include "Target/Hexagon/HexagonBackend.h"
#include "Target/Hexagon/HexagonTraits.h"

#include "Mojo/Compiler/Compiler.h"

const M::KGEN::TargetBackend *M_KGEN_getTargetBackend() {
  return &M::KGEN::getHexagonBackend();
}

const M::KGEN::TargetTraits *M_KGEN_getTargetTraits() {
  return &M::KGEN::getHexagonTraits();
}

const M::KGEN::TargetLowering *M_KGEN_getTargetLowering() {
  return &M::KGEN::getHexagonLowering();
}
