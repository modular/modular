# ===----------------------------------------------------------------------=== #
# Copyright (c) 2026, Modular Inc. All rights reserved.
#
# Licensed under the MAX License:
# https://modular.com/legal/max-license
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ===----------------------------------------------------------------------=== #
"""Tests that template targets select the template stdlib plugin."""

from std.sys.info import stdlib_plugin
from std.testing import TestSuite, assert_equal

from max._plugin.template_accel import (
    TemplateStdPlugin,
    TemplateStdPluginHooks,
)
from max._plugin.template_accel.targets import _templateisa_target


def test_templateisa_names_template_std_plugin() raises:
    assert_equal(
        stdlib_plugin[_templateisa_target._mlir_value](),
        StringLiteral[TemplateStdPlugin.name]().as_string_slice(),
    )


def test_templateisa_selects_template_std_plugin_hooks() raises:
    comptime target = _templateisa_target
    comptime assert target.stdlib_plugin == TemplateStdPluginHooks[target]


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
