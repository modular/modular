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
"""Tests that template targets select the template MAX plugin."""

from std.testing import TestSuite

from max._plugin import MaxPluginForTarget
from max._plugin.template_accel import TemplateMaxPluginHooks
from max._plugin.template_accel.targets import _templateisa_target


def test_templateisa_selects_template_max_plugin() raises:
    comptime target = _templateisa_target
    comptime assert MaxPluginForTarget[target] == TemplateMaxPluginHooks


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
