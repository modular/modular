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

#ifndef TARGET_LIB_DRAGONFLY_FUNCTION_H
#define TARGET_LIB_DRAGONFLY_FUNCTION_H

#include "Bundle.h"
#include <string>

struct M_driver_function {
  // The shortened symbol name the executable exports.
  std::string name;
  M_driver_runtime_bundle_t runtimeBundle;
  QAicDeviceExecutable *executable;
};

#endif // TARGET_LIB_DRAGONFLY_FUNCTION_H
