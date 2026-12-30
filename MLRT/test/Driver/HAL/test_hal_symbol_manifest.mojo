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
"""Holds the Mojo plugin bindings to `M_driver_hal_symbols.inc`.

Every symbol group the Mojo HAL binds must list the same symbols as its group
in the manifest and agree with it on whether the group is required, so a change
made on one side and not the other fails here. The manifest must also list every
function the HAL headers export.
"""

from std.builtin.rebind import downcast
from std.collections import Set
from std.os import getenv
from std.reflection import reflect
from std.testing import TestSuite, assert_equal

from max._driver.max_license.hal.extensions.allocation_range import (
    RawPluginAllocationRange,
)
from max._driver.max_license.hal.extensions.completion_flag import (
    RawPluginCompletionFlag,
    RawPluginCompletionFlagAddress,
    RawPluginCompletionFlagReset,
)
from max._driver.max_license.hal.extensions.cpu import CPUHALExtensions
from max._driver.max_license.hal.extensions.cuda import CUDAHALExtensions
from max._driver.max_license.hal.extensions.device_print import (
    RawPluginDevicePrint,
)
from max._driver.max_license.hal.extensions.dmabuf_export import (
    RawPluginDmabufExport,
)
from max._driver.max_license.hal.extensions.hip import HIPHALExtensions
from max._driver.max_license.hal.extensions.host_register import (
    RawPluginHostRegister,
)
from max._driver.max_license.hal.extensions.memory_async import (
    RawPluginMemoryAsync,
)
from max._driver.max_license.hal.extensions.metal import MetalHALExtensions
from max._driver.max_license.hal.extensions.occupancy import RawPluginOccupancy
from max._driver.max_license.hal.extensions.peer_access import (
    RawPluginPeerAccess,
)
from max._driver.max_license.hal.extensions.tensor_map import RawPluginTensorMap
from max._driver.max_license.hal.extensions.trace_capture import (
    RawPluginTraceCapture,
)
from max._driver.max_license.hal.extensions.vmm import RawPluginVmm
from max._driver.max_license.hal.plugins import (
    M_DRIVER_INTERFACE_VERSION_MAJOR,
    M_DRIVER_INTERFACE_VERSION_MINOR,
    M_DRIVER_INTERFACE_VERSION_PATCH,
    HALSymbol,
    HALSymbolGroup,
)
from max._driver.max_license.hal.plugins.base import (
    RawPluginBase,
    RawPluginCurrentContext,
    RawPluginHostFunc,
    RawPluginQueuePriority,
)


def _requirement(required: Bool) -> StaticString:
    return "required" if required else "optional"


def _add_bindings[G: HALSymbolGroup](mut entries: Set[String]):
    entries.add(
        String(G.manifest_group, ": ", _requirement(G.manifest_required))
    )
    comptime r = reflect[G]
    comptime for i in range(r.field_count()):
        comptime T = r.FieldAt[i].T
        comptime assert conforms_to(
            T, HALSymbol
        ), "every field of a symbol group binds one symbol"
        entries.add(
            String(G.manifest_group, ": ", downcast[T, HALSymbol].symbol)
        )


def _bound_entries() -> Set[String]:
    """Returns the entries of `_manifest_entries` for the Mojo bindings."""
    var entries = Set[String]()
    _add_bindings[RawPluginBase](entries)
    _add_bindings[RawPluginCurrentContext](entries)
    _add_bindings[RawPluginHostFunc](entries)
    _add_bindings[RawPluginQueuePriority](entries)
    _add_bindings[RawPluginMemoryAsync](entries)
    _add_bindings[RawPluginOccupancy](entries)
    _add_bindings[RawPluginTensorMap](entries)
    _add_bindings[RawPluginPeerAccess](entries)
    _add_bindings[RawPluginCompletionFlag](entries)
    _add_bindings[RawPluginCompletionFlagReset](entries)
    _add_bindings[RawPluginCompletionFlagAddress](entries)
    _add_bindings[RawPluginTraceCapture](entries)
    _add_bindings[RawPluginHostRegister](entries)
    _add_bindings[RawPluginDevicePrint](entries)
    _add_bindings[RawPluginVmm](entries)
    _add_bindings[RawPluginAllocationRange](entries)
    _add_bindings[RawPluginDmabufExport](entries)
    return entries^


def _macro_args(line: StringSpan, macro: StringSpan) -> List[String]:
    var args = List[String]()
    var inner = line.removeprefix(macro).removeprefix("(").removesuffix(")")
    for arg in inner.split(","):
        args.append(String(arg.strip()))
    return args^


def _manifest_entries() raises -> Set[String]:
    """Returns `group: symbol` for every symbol the manifest lists, and
    `group: required` or `group: optional` for every group."""
    var path = getenv("HAL_SYMBOL_MANIFEST")
    if not path:
        raise Error("HAL_SYMBOL_MANIFEST is not set")
    var text: String
    with open(path, "r") as f:
        text = f.read()

    var groups = Set[String]()
    var entries = Set[String]()
    for raw_line in text.split_lines():
        var line = raw_line.strip()
        if line.startswith("M_DRIVER_HAL_GROUP("):
            var args = _macro_args(line, "M_DRIVER_HAL_GROUP")
            if args[1] != "0" and args[1] != "1":
                raise Error(t"group {args[0]} is neither required nor optional")
            groups.add(args[0])
            entries.add(String(args[0], ": ", _requirement(args[1] == "1")))
        elif line.startswith("M_DRIVER_HAL_SYMBOL("):
            var args = _macro_args(line, "M_DRIVER_HAL_SYMBOL")
            if args[0] not in groups:
                raise Error(
                    t"manifest lists M_driver_{args[1]} before its group"
                    t" {args[0]}"
                )
            entries.add(String(args[0], ": M_driver_", args[1]))
    if not entries:
        raise Error(t"no symbols parsed from {path}")
    return entries^


def _header_symbols() raises -> Set[String]:
    """Returns every `M_driver_*` function the HAL headers export."""
    var paths = getenv("HAL_HEADERS")
    if not paths:
        raise Error("HAL_HEADERS is not set")
    var symbols = Set[String]()
    for path in paths.split(" "):
        var text: String
        with open(String(path), "r") as f:
            text = f.read()
        # A declaration follows `M_DRIVER_API_EXPORT` on its own line, and its
        # return type may sit on a line of its own before the name.
        var exported = False
        var declarator = String()
        for raw_line in text.split_lines():
            var line = raw_line.strip()
            if line == "M_DRIVER_API_EXPORT":
                exported = True
                declarator = String()
            elif (
                "M_DRIVER_API_EXPORT" in line
                and not line.startswith("#")
                and not line.startswith("*")
                and not line.startswith("/")
            ):
                # This parser would skip such an export, and the manifest
                # could then omit it without a failure.
                raise Error(
                    t"{path}: put M_DRIVER_API_EXPORT on its own line: {line}"
                )
            elif exported:
                declarator += String(" ", line.split("(").nth(0).or_else(line))
                if "(" not in line:
                    continue
                var name = StringSpan(declarator)
                for word in declarator.split():
                    name = word
                if not name.startswith("M_driver_"):
                    raise Error(t"{path}: cannot parse export {declarator}")
                symbols.add(String(name))
                exported = False
    if not symbols:
        raise Error(t"no exports parsed from {paths}")
    return symbols^


def test_headers_match_manifest() raises:
    var manifest = _manifest_entries()
    var listed = Set[String]()
    for entry in manifest:
        guard case .some(symbol) = entry.split(": ").nth(1) else:
            raise Error(t"malformed manifest entry: {entry}")
        if symbol.startswith("M_driver_"):
            listed.add(String(symbol))
    var declared = _header_symbols()
    var message = String()
    for symbol in declared:
        if symbol not in listed:
            message += String(t"\n  exported by a header, not listed: {symbol}")
    for symbol in listed:
        if symbol not in declared:
            message += String(t"\n  listed, exported by no header: {symbol}")
    if message:
        raise Error(
            "M_driver_hal_symbols.inc and the HAL headers disagree:", message
        )


def test_bindings_match_manifest() raises:
    var manifest = _manifest_entries()
    var bound = _bound_entries()
    var message = String()
    for entry in manifest:
        if entry not in bound:
            message += String(t"\n  only in the manifest: {entry}")
    for entry in bound:
        if entry not in manifest:
            message += String(t"\n  only in the Mojo bindings: {entry}")
    if message:
        raise Error(
            "the Mojo HAL bindings and M_driver_hal_symbols.inc disagree:",
            message,
        )


def _header_version(name: StringSpan) raises -> UInt32:
    """Returns the value of the `M_driver_common.h` version constant `name`."""
    var paths = getenv("HAL_HEADERS")
    if not paths:
        raise Error("HAL_HEADERS is not set")
    var declaration = String(" ", name, " = ")
    for path in paths.split(" "):
        var text: String
        with open(String(path), "r") as f:
            text = f.read()
        for raw_line in text.split_lines():
            var line = raw_line.strip()
            if line.startswith("static") and declaration in line:
                guard case .some(value) = line.split(" = ").nth(1) else:
                    raise Error(t"{name} has no value: {line}")
                return UInt32(atol(value.removesuffix(";").removesuffix("u")))
    raise Error(t"no HAL header defines {name}")


def test_mojo_interface_version_matches_header() raises:
    # The Mojo host offers its own copy of the version in `M_driver_create`,
    # and every C++ plugin answers with the header's.
    assert_equal(
        M_DRIVER_INTERFACE_VERSION_MAJOR,
        _header_version("M_DRIVER_INTERFACE_VERSION_MAJOR"),
    )
    assert_equal(
        M_DRIVER_INTERFACE_VERSION_MINOR,
        _header_version("M_DRIVER_INTERFACE_VERSION_MINOR"),
    )
    assert_equal(
        M_DRIVER_INTERFACE_VERSION_PATCH,
        _header_version("M_DRIVER_INTERFACE_VERSION_PATCH"),
    )


def test_extension_sets_load_their_plugins_optional_groups() raises:
    # Each extension set must load the capability its plugin's optional group
    # provides, and only that one; the C++ `OptionalGroups` tests pin which
    # groups each plugin exports.
    comptime assert CUDAHALExtensions.has[RawPluginTensorMap]()
    comptime assert CUDAHALExtensions.has[RawPluginOccupancy]()
    comptime assert not HIPHALExtensions.has[RawPluginTensorMap]()
    comptime assert HIPHALExtensions.has[RawPluginOccupancy]()
    comptime assert not MetalHALExtensions.has[RawPluginTensorMap]()
    comptime assert not MetalHALExtensions.has[RawPluginOccupancy]()
    comptime assert MetalHALExtensions.has[RawPluginDevicePrint]()
    comptime assert not CPUHALExtensions.has[RawPluginTensorMap]()
    comptime assert not CPUHALExtensions.has[RawPluginOccupancy]()
    comptime assert CUDAHALExtensions.has[RawPluginDmabufExport]()
    comptime assert HIPHALExtensions.has[RawPluginDmabufExport]()
    comptime assert not MetalHALExtensions.has[RawPluginDmabufExport]()
    comptime assert not CPUHALExtensions.has[RawPluginDmabufExport]()
    comptime IO = RawPluginHostRegister.IO_MEMORY
    comptime assert CUDAHALExtensions.HostRegisterFlags == IO
    comptime assert HIPHALExtensions.HostRegisterFlags == IO
    comptime assert MetalHALExtensions.HostRegisterFlags == 0


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
