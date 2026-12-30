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
"""The optional groups a deployment requires of its driver plugins.

A plugin loads without an optional group, and the capability is then absent.
A deployment that depends on a capability names its group in
`MODULAR_DRIVER_REQUIRED_GROUPS`, so that a plugin built without it fails when
a device opens instead of at the first call that needs it.

The variable is a `;`-separated list of `plugin:group,group` entries, such as
`"CUDA:peer_access,occupancy"`. `plugin` is the name the plugin has in
`MODULAR_DRIVER_PLUGINS`, compared without case; a plugin given there as a bare
path is named by its path. Every entry must name a plugin in
`MODULAR_DRIVER_PLUGINS`, so that a misspelled name fails instead of requiring
nothing. Whitespace around a name is dropped, and so are empty entries.

Setting `MODULAR_DRIVER_REPORT_GROUPS` to a non-empty value prints the groups
each plugin exports to stderr.

Both apply when the first device of a plugin opens. Every device of a plugin
loads the same groups, so the result holds for the others.
"""

from std.os import getenv
from std.sys import stderr

from ..plugin_spec import parse_driver_plugins
from ..status import STATUS_INCOMPATIBLE, STATUS_INVALID_ARG, HALError
from .traits import GroupState, HALExtensions

comptime REQUIRED_GROUPS_ENV = "MODULAR_DRIVER_REQUIRED_GROUPS"
comptime REPORT_GROUPS_ENV = "MODULAR_DRIVER_REPORT_GROUPS"


def parse_required_groups(
    spec: StringSpan, plugin: StringSpan, plugins: List[String]
) raises HALError -> List[String]:
    """Returns the groups a `MODULAR_DRIVER_REQUIRED_GROUPS` value requires of
    one plugin.

    Args:
        spec: The value to parse.
        plugin: The plugin's name in `MODULAR_DRIVER_PLUGINS`.
        plugins: The names of every plugin the process may load.

    Returns:
        The group names `spec` lists for `plugin`, in order.

    Raises:
        `HALError` with `STATUS_INVALID_ARG` if an entry has no `plugin:`
        prefix, or names a plugin not in `plugins`.
    """
    var known = List[String]()
    for name in plugins:
        known.append(name.lower())
    var groups = List[String]()
    var wanted = String(plugin).lower()
    for raw_entry in spec.split(";"):
        var entry = raw_entry.strip()
        if not entry:
            continue
        # A missing colon leaves an empty plugin name, which is also invalid.
        var colon = entry.find(":").or_else(0)
        var plugin_name = entry[byte=:colon].strip()
        if not plugin_name:
            raise HALError(
                STATUS_INVALID_ARG,
                message=String(
                    t"{REQUIRED_GROUPS_ENV} entry '{entry}' is not"
                    t" 'plugin:group,group'"
                ),
            )
        var name = String(plugin_name).lower()
        if name not in known:
            raise HALError(
                STATUS_INVALID_ARG,
                message=String(
                    t"{REQUIRED_GROUPS_ENV} entry '{entry}' names no plugin in"
                    t" MODULAR_DRIVER_PLUGINS, whose plugins are: "
                )
                + ", ".join(plugins),
            )
        if name != wanted:
            continue
        for group in entry[byte = colon + 1 :].split(","):
            if group.strip():
                groups.append(String(group.strip()))
    return groups^


def require_groups[
    Ext: HALExtensions
](
    ext: Ext, required: List[String], plugin: StringSpan, so_path: StringSpan
) raises HALError:
    """Raises unless the loaded plugin exports every group in `required`.

    Parameters:
        Ext: The extension set of the device's target.

    Args:
        ext: The extension set, loaded from the plugin.
        required: The manifest names of the groups to require.
        plugin: The plugin's name, for the error message.
        so_path: The plugin's path, for the error message.

    Raises:
        `HALError` with `STATUS_INCOMPATIBLE` if the plugin does not export a
        required group, or if this target's extension set does not list it.
    """
    for group in required:
        var state = ext.group_state(group)
        if state == GroupState.loaded:
            continue
        var reason = "which the plugin does not export"
        if state == GroupState.unlisted:
            reason = "which this target's extension set does not list"
        raise HALError(
            STATUS_INCOMPATIBLE,
            message=String(
                t"plugin '{plugin}' ({so_path}): {REQUIRED_GROUPS_ENV}"
                t" requires the '{group}' group, {reason}; the plugin's"
                t" optional groups are: {ext.describe_groups()}"
            ),
        )


def check_plugin_groups[
    Ext: HALExtensions
](ext: Ext, plugin: StringSpan, so_path: StringSpan) raises HALError:
    """Applies `MODULAR_DRIVER_REQUIRED_GROUPS` and
    `MODULAR_DRIVER_REPORT_GROUPS` to a plugin's loaded extension set.

    Parameters:
        Ext: The extension set of the device's target.

    Args:
        ext: The extension set, loaded from the plugin.
        plugin: The plugin's name in `MODULAR_DRIVER_PLUGINS`.
        so_path: The plugin's path.

    Raises:
        `HALError` if the plugin lacks a group the deployment requires, or
        `MODULAR_DRIVER_REQUIRED_GROUPS` is malformed or names a plugin not in
        `MODULAR_DRIVER_PLUGINS`.
    """
    if getenv(REPORT_GROUPS_ENV):
        var groups = ext.describe_groups()
        print(
            t"driver plugin '{plugin}' ({so_path}) optional groups: {groups}",
            file=stderr,
        )
    var spec = getenv(REQUIRED_GROUPS_ENV)
    if spec:
        var required = parse_required_groups(
            spec, plugin, _plugin_names(plugin)
        )
        require_groups(ext, required, plugin, so_path)


def _plugin_names(plugin: StringSpan) -> List[String]:
    """Returns the name of each plugin in `MODULAR_DRIVER_PLUGINS`, and of
    `plugin`, which a caller can load from a spec of its own."""
    var names: List[String] = [String(plugin)]
    for entry in parse_driver_plugins(getenv("MODULAR_DRIVER_PLUGINS")):
        var name = entry.name if entry.name else entry.path
        if name != plugin:
            names.append(name^)
    return names^
