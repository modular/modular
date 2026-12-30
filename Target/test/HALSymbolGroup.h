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
// The group bookkeeping shared by every driver plugin test fixture that
// resolves `HAL/M_driver_hal_symbols.inc`. The fixture links its own gtest,
// so this header uses gtest without depending on one.
//
//===----------------------------------------------------------------------===//

#ifndef TARGET_TEST_HALSYMBOLGROUP_H
#define TARGET_TEST_HALSYMBOLGROUP_H

#include <gtest/gtest.h>

#include <string>
#include <vector>

/// The symbols of one `M_DRIVER_HAL_GROUP` that the loaded plugin exports.
struct HALSymbolGroup {
  HALSymbolGroup(const char *name, bool required)
      : name(name), required(required) {}

  const char *name;
  bool required;
  int exported = 0;
  std::vector<std::string> missing;

  void add(bool found, const char *symbol) {
    if (found)
      ++exported;
    else
      missing.push_back(symbol);
  }

  /// Whether the plugin exports the whole group. Tests of an optional group
  /// skip when it is absent.
  bool present() const { return missing.empty(); }

  /// Fails unless the group is complete, or optional and absent. The HAL
  /// refuses to load a plugin that breaks this rule.
  void check() const {
    if (!required && exported == 0)
      return;
    for (const std::string &symbol : missing)
      ADD_FAILURE() << "plugin does not export " << symbol << " of the '"
                    << name << "' group";
    ASSERT_TRUE(missing.empty());
  }
};

#endif // TARGET_TEST_HALSYMBOLGROUP_H
