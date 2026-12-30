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
"""Dynamic loading of the QAIC bindings from MODULAR_DRIVER_PLUGINS.
"""

from std.ffi import OwnedDLHandle, _Global, _get_dylib_function
from std.os import abort, getenv


comptime QAIC_PLUGIN_LIBRARY = _Global["QAIC_PLUGIN_LIBRARY", _init_qaic_plugin]


# Any QAIC binding identifies the legacy dragonfly plugin.
comptime _QAIC_BINDINGS_PROBE = "AsyncRT_DeviceContext_qaic_asyncHostCopies"


def _init_qaic_plugin() -> OwnedDLHandle:
    """Opens the listed driver plugin that exports the QAIC bindings."""
    var spec = getenv("MODULAR_DRIVER_PLUGINS")
    if not spec:
        abort(
            "MODULAR_DRIVER_PLUGINS environment variable is not set. "
            "Set it to the path of the QAIC plugin shared library."
        )
    # `[name@]path;...`, split as `parseDriverPluginSpec` does. `qaic_max`
    # cannot import `max`, which depends on it, so this repeats that grammar.
    # The HAL dragonfly plugin exports none of the bindings.
    var load_errors = String()
    for entry in spec.split(";"):
        var path_start = entry.find("@").map(lambda (at: Int) -> Int: at + 1)
        var path = entry[byte = path_start.or_else(0) :].strip()
        if not path:
            continue
        try:
            var lib = OwnedDLHandle(path=String(path))
            if lib.check_symbol(_QAIC_BINDINGS_PROBE):
                return lib^
        except e:
            load_errors.write(t"\n  {path}: {e}")
    if load_errors:
        abort(
            t"Failed to load the QAIC plugin from MODULAR_DRIVER_PLUGINS"
            t" ({spec}):{load_errors}"
        )
    abort(
        t"No plugin in MODULAR_DRIVER_PLUGINS ({spec}) exports the QAIC host"
        t" bindings; this API needs the legacy dragonfly plugin and has no HAL"
        t" equivalent yet."
    )


@inline(.always)
def _get_qaic_function[
    func_name: StaticString, result_type: TrivialRegisterPassable
]() -> result_type:
    """Looks up `func_name` in the QAIC plugin and returns it as `result_type`.

    `result_type` should be a Mojo `def(...)` type matching the C symbol's
    ABI.  Aborts if the library or symbol cannot be found.
    """
    try:
        return _get_dylib_function[
            QAIC_PLUGIN_LIBRARY(),
            func_name,
            result_type,
        ]()
    except e:
        abort(String(e))
