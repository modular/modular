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

#ifndef TARGET_LIB_DRAGONFLY_BUNDLE_H
#define TARGET_LIB_DRAGONFLY_BUNDLE_H

#include "Context.h"
#include "HAL/M_driver_bundle.h"
#include "QAICDriver.h"

#include <cstdint>
#include <vector>

using namespace M::Driver;

// Executables are created per function at load time, not per bundle: QAIC
// only copes with short plain symbol names, so each function load renames its
// symbol in a copy of `elf` first.
struct M_driver_runtime_bundle {
  std::vector<uint8_t> elf;
  M_driver_context_t context;
};

#endif // TARGET_LIB_DRAGONFLY_BUNDLE_H
