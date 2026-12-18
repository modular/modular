# ===----------------------------------------------------------------------=== #
# Copyright (c) 2026, Modular Inc. All rights reserved.
#
# Licensed under the Apache License v2.0 with LLVM Exceptions:
# https://llvm.org/LICENSE.txt
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ===----------------------------------------------------------------------=== #
"""Registers the backends that customize `layout`.

A backend that ships its own target table names its `LayoutPluginHooks`
implementation in the targets' `opaque_plugin` payload instead, so it needs no
entry here. This list serves a target whose payload names no layout plugin,
matched by the `name` of its stdlib plugin. A backend matched by neither takes
`DefaultLayoutPlugin`, so `DefaultLayoutPlugin` must stay first.
"""

from std._plugin.selector import PluginSelector

from ._trait import DefaultLayoutPlugin, LayoutPluginHooks

comptime LAYOUT_PLUGINS = PluginSelector[DefaultLayoutPlugin]
