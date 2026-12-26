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
"""Checks the Mojo bindings of the dragonfly extension groups against
`M_driver_dragonfly_symbols.inc`. Loads no plugin."""

from std.builtin.rebind import downcast
from std.collections import Set
from std.os import getenv
from std.reflection import reflect
from std.testing import TestSuite

from qaic_max.hal.extensions import (
    DragonflyCollectives,
    DragonflyDevice,
    DragonflyHALExtensions,
    DragonflyLauncher,
    DragonflyProfiling,
    DragonflyQshmem,
)
from max._driver.max_license.hal.plugins import HALSymbol, HALSymbolGroup


def _add_bindings[G: HALSymbolGroup](mut entries: Set[String]):
    comptime assert not G.manifest_required, "every dragonfly group is optional"
    entries.add(String(G.manifest_group, ": optional"))
    comptime r = reflect[G]
    comptime for i in range(r.field_count()):
        entries.add(
            String(
                G.manifest_group,
                ": ",
                downcast[r.FieldAt[i].T, HALSymbol].symbol,
            )
        )


def _manifest_entries() raises -> Set[String]:
    """Returns `group: symbol` for every symbol the manifest lists, and
    `group: optional` for every group."""
    var path = getenv("DRAGONFLY_SYMBOL_MANIFEST")
    if not path:
        raise Error("DRAGONFLY_SYMBOL_MANIFEST is not set")
    var text: String
    with open(path, "r") as f:
        text = f.read()
    var entries = Set[String]()
    for raw_line in text.split_lines():
        var line = raw_line.strip()
        for macro in ["M_DRIVER_HAL_GROUP(", "M_DRIVER_HAL_SYMBOL("]:
            if not line.startswith(macro):
                continue
            var args = List(
                line.removeprefix(macro).removesuffix(")").split(",")
            )
            var group = args[0].strip()
            var value = args[1].strip()
            if macro == "M_DRIVER_HAL_GROUP(":
                if value != "0":
                    raise Error(t"dragonfly group {group} is not optional")
                entries.add(String(group, ": optional"))
            else:
                entries.add(String(group, ": M_driver_", value))
    if not entries:
        raise Error(t"no symbols parsed from {path}")
    return entries^


def test_bindings_match_manifest() raises:
    var bound = Set[String]()
    _add_bindings[DragonflyCollectives](bound)
    _add_bindings[DragonflyDevice](bound)
    _add_bindings[DragonflyLauncher](bound)
    _add_bindings[DragonflyProfiling](bound)
    _add_bindings[DragonflyQshmem](bound)
    var manifest = _manifest_entries()
    var message = String()
    for entry in manifest:
        if entry not in bound:
            message += String(t"\n  only in the manifest: {entry}")
    for entry in bound:
        if entry not in manifest:
            message += String(t"\n  only in the Mojo bindings: {entry}")
    if message:
        raise Error(
            "the Mojo bindings and M_driver_dragonfly_symbols.inc disagree:",
            message,
        )


def test_extension_set_lists_every_group() raises:
    comptime assert DragonflyHALExtensions.has[DragonflyCollectives]()
    comptime assert DragonflyHALExtensions.has[DragonflyDevice]()
    comptime assert DragonflyHALExtensions.has[DragonflyLauncher]()
    comptime assert DragonflyHALExtensions.has[DragonflyProfiling]()
    comptime assert DragonflyHALExtensions.has[DragonflyQshmem]()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
