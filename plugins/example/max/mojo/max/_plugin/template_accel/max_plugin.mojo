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
"""Defines the MAX plugin for the template accelerator.

Every hook keeps its `MaxPluginHooks` default; only the members the traits
leave undefined are set.
"""

from std.sys.info import CompilationTarget

from .._trait import DefaultMaxPluginHooks, MaxPlugin, MaxPluginHooks
from .std_plugin import TemplateStdPlugin
from .targets import TemplateAccelFamily


struct TemplateMaxPlugin(MaxPlugin):
    """Provides template-accelerator MAX behavior.

    The template target carries this plugin in its `opaque_plugin` payload,
    so MAX selects it from the payload, not by name.
    """

    comptime name: __mlir_type.`!kgen.string` = TemplateStdPlugin.name
    comptime HookFor[target: CompilationTarget] = TemplateMaxPluginHooks


struct TemplateMaxPluginHooks(MaxPluginHooks):
    # The fictional part declares its own warp width, so this uses it rather
    # than `_accelerator_warp_size()`, which is for targets with no warps.
    comptime warp_size = TemplateAccelFamily.warp_size

    comptime ExecutionConfigType = DefaultMaxPluginHooks.ExecutionConfigType
