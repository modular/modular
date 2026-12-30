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
"""Defines the stdlib plugin for the template accelerator."""

from std._plugin._trait import PluginHooks, StdPlugin, TargetDeviceKind
from std.collections.string.string_span import _get_kgen_string
from std.sys.info import CompilationTarget


struct TemplateStdPlugin(StdPlugin):
    """Identifies template accelerator targets to the plugin selectors.

    Every hook of `TemplateStdPluginHooks` keeps its `PluginHooks` default. The
    template target carries this plugin in its `opaque_plugin` payload, which
    `CompilationTarget.stdlib_plugin` reads. The target's `stdlib_plugin`
    string equals `name` by convention.
    """

    comptime name: __mlir_type.`!kgen.string` = _get_kgen_string["template"]()
    comptime HookFor[target: CompilationTarget] = TemplateStdPluginHooks[target]


struct TemplateStdPluginHooks[target: CompilationTarget](PluginHooks):
    comptime device_kind = TargetDeviceKind.other("template", True)
