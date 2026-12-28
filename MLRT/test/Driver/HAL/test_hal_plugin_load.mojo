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
"""Tests for loading a HAL plugin: version negotiation, a failed
`M_driver_create`, and optional symbol groups.

The mock plugin reads its knobs from the environment at each call, so one
process covers every case.
"""

from std.ffi import OwnedDLHandle
from std.os import getenv, setenv, unsetenv
from std.sys import CompilationTarget
from max._driver import Driver
from max._driver.max_license.hal.extensions.completion_flag import (
    RawPluginCompletionFlag,
)
from max._driver.max_license.hal.extensions.peer_access import (
    RawPluginPeerAccess,
)
from max._driver.max_license.hal.extensions.occupancy import RawPluginOccupancy
from max._driver.max_license.hal.extensions.required_groups import (
    parse_required_groups,
    require_groups,
)
from max._driver.max_license.hal.extensions.traits import (
    GroupState,
    HALExtensions,
    extension,
    try_extension,
)
from max._driver.max_license.hal.plugins import (
    HOST_DRIVER_VERSION,
    OptionalGroup,
    load_optional,
)
from max._driver.max_license.hal.status import (
    STATUS_INCOMPATIBLE,
    STATUS_INCOMPATIBLE_VERSION,
    STATUS_INVALID_ARG,
    STATUS_UNKNOWN_SYMBOL,
    HALError,
)
from std.testing import assert_equal, assert_false, assert_true, TestSuite

# The mock's `MOCK_STATUS_CREATE_FAILED`.
comptime _MOCK_STATUS_CREATE_FAILED: Int64 = -65536


def _mock_path() -> String:
    return getenv("MOCK_PLUGIN")


def _mock_spec() -> String:
    return "Mock@" + _mock_path()


def _reset_mock() raises:
    for name in [
        "MOCK_VERSION_MAJOR",
        "MOCK_VERSION_MINOR",
        "MOCK_VERSION_UNREPORTED",
        "MOCK_CREATE_FAIL",
    ]:
        _ = unsetenv(name)


def _load_error(spec: String) raises -> Optional[Int64]:
    """Loads `spec` and returns the status it failed with, if any."""
    try:
        _ = Driver.create(spec)
    except e:
        return e.status
    return None


def _load_message(spec: String) raises -> String:
    try:
        _ = Driver.create(spec)
    except e:
        return e.message
    raise Error(String(t"loading '{spec}' succeeded"))


def test_compatible_version_loads() raises:
    _reset_mock()
    var driver = Driver.create(_mock_spec())
    assert_equal(driver[].device_count(), 2)


def test_newer_minor_version_loads() raises:
    _reset_mock()
    _ = setenv("MOCK_VERSION_MINOR", String(HOST_DRIVER_VERSION.minor + 1))
    assert_false(_load_error(_mock_spec()))


def test_older_minor_version_is_rejected() raises:
    _reset_mock()
    assert_true(HOST_DRIVER_VERSION.minor > 0, "no older minor version exists")
    var minor = HOST_DRIVER_VERSION.minor - 1
    _ = setenv("MOCK_VERSION_MINOR", String(minor))
    var status = _load_error(_mock_spec())
    assert_equal(status.value(), STATUS_INCOMPATIBLE_VERSION)
    var message = _load_message(_mock_spec())
    assert_true(_mock_path() in message, message)
    assert_true(String(t"{HOST_DRIVER_VERSION}") in message, message)
    assert_true(
        String(t"{HOST_DRIVER_VERSION.major}.{minor}.") in message, message
    )


def test_wrong_major_version_is_rejected() raises:
    _reset_mock()
    var major = HOST_DRIVER_VERSION.major + 1
    _ = setenv("MOCK_VERSION_MAJOR", String(major))
    var status = _load_error(_mock_spec())
    assert_equal(status.value(), STATUS_INCOMPATIBLE_VERSION)
    var message = _load_message(_mock_spec())
    assert_true(_mock_path() in message, message)
    assert_true(
        String(t"implements driver interface {major}.") in message, message
    )


def test_unreported_version_is_named_as_such() raises:
    _reset_mock()
    _ = setenv("MOCK_VERSION_UNREPORTED", "1")
    var status = _load_error(_mock_spec())
    assert_equal(status.value(), STATUS_INCOMPATIBLE_VERSION)
    var message = _load_message(_mock_spec())
    assert_true(_mock_path() in message, message)
    assert_true(
        "without reporting the version it implements" in message, message
    )


def test_create_failure_reports_plugin_message_and_destroys_handle() raises:
    _reset_mock()
    # Keeps the mock resident so its counter survives the loader's dlclose.
    var lib = OwnedDLHandle(_mock_path())
    _ = setenv("MOCK_CREATE_FAIL", "1")
    var status = _load_error(_mock_spec())
    assert_equal(status.value(), _MOCK_STATUS_CREATE_FAILED)
    var message = _load_message(_mock_spec())
    assert_true("mock create failed on request" in message, message)
    assert_true(_mock_path() in message, message)
    var live = lib.get_function[Int64]("M_driver_mock_live_failed_drivers")()
    assert_equal(live, 0)


def test_absent_optional_group_loads_as_none() raises:
    var lib = OwnedDLHandle(_mock_path())
    var group = load_optional[RawPluginCompletionFlag](lib, _mock_path())
    assert_false(Bool(group))
    _ = lib^


def test_complete_optional_group_loads() raises:
    var lib = OwnedDLHandle(_mock_path())
    var group = load_optional[RawPluginPeerAccess](lib, _mock_path())
    assert_true(Bool(group))
    _ = lib^


struct _MockExtensions(HALExtensions):
    """Lists one group the mock plugin exports and one it does not."""

    var peer: OptionalGroup[RawPluginPeerAccess]
    var flag: OptionalGroup[RawPluginCompletionFlag]


def test_extension_set_reports_the_groups_it_lists() raises:
    comptime assert _MockExtensions.has[RawPluginPeerAccess]()
    comptime assert _MockExtensions.has[RawPluginCompletionFlag]()
    comptime assert not _MockExtensions.has[RawPluginOccupancy]()


def test_extension_set_gets_a_group_the_plugin_exports() raises:
    var lib = OwnedDLHandle(_mock_path())
    var ext = _MockExtensions(lib, _mock_path())
    comptime assert _MockExtensions.has[RawPluginPeerAccess]()
    assert_true(Bool(try_extension[RawPluginPeerAccess](ext)))
    _ = extension[RawPluginPeerAccess](ext)


def test_extension_set_raises_for_a_group_the_plugin_lacks() raises:
    var lib = OwnedDLHandle(_mock_path())
    var ext = _MockExtensions(lib, _mock_path())
    comptime assert _MockExtensions.has[RawPluginCompletionFlag]()
    assert_false(Bool(try_extension[RawPluginCompletionFlag](ext)))
    try:
        _ = extension[RawPluginCompletionFlag](ext)
    except e:
        assert_equal(e.status, STATUS_UNKNOWN_SYMBOL)
        assert_true("'completion_flag'" in e.message, e.message)
        return
    raise Error("getting a group the plugin lacks succeeded")


def test_extension_set_reports_group_state_by_name() raises:
    var lib = OwnedDLHandle(_mock_path())
    var ext = _MockExtensions(lib, _mock_path())
    assert_true(ext.group_state("peer_access") == GroupState.loaded)
    assert_true(ext.group_state("completion_flag") == GroupState.absent)
    assert_true(ext.group_state("occupancy") == GroupState.unlisted)
    assert_equal(ext.describe_groups(), "peer_access, completion_flag (absent)")


def test_required_groups_parse_per_plugin() raises:
    var plugins: List[String] = ["CUDA", "HIP", "Metal"]
    var spec = " CUDA : peer_access , occupancy ;; hip:occupancy;"
    var cuda = parse_required_groups(spec, "cuda", plugins)
    assert_equal(len(cuda), 2)
    assert_equal(cuda[0], "peer_access")
    assert_equal(cuda[1], "occupancy")
    assert_equal(len(parse_required_groups(spec, "HIP", plugins)), 1)
    assert_equal(len(parse_required_groups(spec, "Metal", plugins)), 0)
    try:
        _ = parse_required_groups("peer_access", "CUDA", plugins)
    except e:
        assert_equal(e.status, STATUS_INVALID_ARG)
        assert_true("'peer_access'" in e.message, e.message)
        return
    raise Error("an entry with no plugin name parsed")


def test_required_groups_refuse_an_unknown_plugin() raises:
    try:
        _ = parse_required_groups(
            "CUAD:peer_access", "CUDA", ["CUDA", "/b/CPUPlugin.so"]
        )
    except e:
        assert_equal(e.status, STATUS_INVALID_ARG)
        assert_true("'CUAD:peer_access'" in e.message, e.message)
        assert_true("CUDA, /b/CPUPlugin.so" in e.message, e.message)
        return
    raise Error("an entry naming no plugin parsed")


def _require_error(group: String) raises -> String:
    var lib = OwnedDLHandle(_mock_path())
    var ext = _MockExtensions(lib, _mock_path())
    try:
        require_groups(ext, [group], "Mock", _mock_path())
    except e:
        assert_equal(e.status, STATUS_INCOMPATIBLE)
        return e.message
    return String()


def test_required_group_the_plugin_exports_passes() raises:
    assert_equal(_require_error("peer_access"), "")


def test_required_group_the_plugin_lacks_is_refused() raises:
    var message = _require_error("completion_flag")
    assert_true("'completion_flag'" in message, message)
    assert_true("does not export" in message, message)
    assert_true("plugin 'Mock'" in message, message)
    assert_true("peer_access, completion_flag (absent)" in message, message)


def test_required_group_the_set_does_not_list_is_refused() raises:
    var message = _require_error("occupancy")
    assert_true("'occupancy'" in message, message)
    assert_true("does not list" in message, message)


def _open_with_required_groups(
    driver: Driver, spec: String
) raises -> Optional[HALError]:
    """Opens the mock's device under `spec`, and returns the error, if any.

    `MODULAR_DRIVER_PLUGINS` lists the mock and a plugin named `Other`. Both
    variables are restored before it returns, so a failure here cannot leak
    into the other tests of this process.
    """
    var plugins = getenv("MODULAR_DRIVER_PLUGINS")
    _ = setenv(
        "MODULAR_DRIVER_PLUGINS", _mock_spec() + ";Other@/no/OtherPlugin.so"
    )
    _ = setenv("MODULAR_DRIVER_REQUIRED_GROUPS", spec)
    var error: Optional[HALError] = None
    try:
        _ = driver.get_device[Int64(0), CompilationTarget._unknown()]()
    except e:
        error = e^
    _ = unsetenv("MODULAR_DRIVER_REQUIRED_GROUPS")
    if plugins:
        _ = setenv("MODULAR_DRIVER_PLUGINS", plugins)
    else:
        _ = unsetenv("MODULAR_DRIVER_PLUGINS")
    return error^


def _open_new_with_required_groups(spec: String) raises -> Optional[HALError]:
    """Loads the mock afresh and opens its device under `spec`."""
    _reset_mock()
    var driver = Driver.create(_mock_spec())
    return _open_with_required_groups(driver[], spec)


def test_device_open_applies_required_groups() raises:
    var error = _open_new_with_required_groups("mock:no_such_group")
    assert_true(Bool(error), "a device opened without its required group")
    assert_equal(error.value().status, STATUS_INCOMPATIBLE)
    assert_true(
        "'no_such_group'" in error.value().message, error.value().message
    )


def test_device_open_ignores_another_plugins_groups() raises:
    var error = _open_new_with_required_groups("other:no_such_group")
    assert_false(Bool(error), "another plugin's requirement applied")


def test_device_open_refuses_an_unknown_plugin_name() raises:
    var error = _open_new_with_required_groups("Mokc:peer_access")
    assert_true(Bool(error), "a misspelled plugin name required nothing")
    assert_equal(error.value().status, STATUS_INVALID_ARG)
    assert_true("'Mokc:peer_access'" in error.value().message)


def test_required_groups_apply_once_per_plugin() raises:
    _reset_mock()
    var driver = Driver.create(_mock_spec())
    var bad = "mock:no_such_group"
    # A failed check does not count, so each open repeats it.
    assert_true(Bool(_open_with_required_groups(driver[], bad)))
    assert_true(Bool(_open_with_required_groups(driver[], bad)))
    assert_false(Bool(_open_with_required_groups(driver[], "")))
    assert_false(
        Bool(_open_with_required_groups(driver[], bad)),
        "a passed check ran again for the plugin's next device",
    )


def test_part_of_an_optional_group_is_refused() raises:
    var path = getenv("PARTIAL_GROUP_PLUGIN")
    var lib = OwnedDLHandle(path)
    var refused = False
    try:
        _ = load_optional[RawPluginPeerAccess](lib, path)
    except e:
        refused = True
        assert_equal(e.status, STATUS_INCOMPATIBLE)
        assert_true("'peer_access'" in e.message, e.message)
        assert_true("M_driver_device_can_access_peer" in e.message, e.message)
        assert_true(
            "M_driver_context_enable_peer_access" in e.message, e.message
        )
        assert_true("M_driver_device_peer_property" in e.message, e.message)
        assert_true(path in e.message, e.message)
    # `borrow()` does not keep the library loaded, and macOS unmaps it at
    # `dlclose`, after which every lookup finds nothing.
    _ = lib^
    assert_true(refused, "loading part of the 'peer_access' group succeeded")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
