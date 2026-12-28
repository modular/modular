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
"""Basic smoke test for the Mojo HAL driver.

Requires MODULAR_DRIVER_PLUGINS env var set to a plugin spec, e.g.:
    CUDA@/path/to/cuda_plugin.so
"""

from std.os import getenv
from std.sys import CompilationTarget

from max._driver import Host
from max._driver import Driver
from max._driver.max_license.hal.extensions.completion_flag import (
    FlagCondition,
    RawPluginCompletionFlag,
    RawPluginCompletionFlagAddress,
    RawPluginCompletionFlagReset,
)
from max._driver.max_license.hal.extensions.cuda import CUDAHALExtensions
from max._driver.max_license.hal.extensions.hip import HIPHALExtensions
from max._driver.max_license.hal.extensions.host_register import (
    RawPluginHostRegister,
)
from max._driver.max_license.hal.extensions.metal import MetalHALExtensions
from max._driver.max_license.hal.extensions.peer_access import (
    RawPluginPeerAccess,
)
from max._driver.max_license.hal.extensions.traits import (
    extension,
    try_extension,
)
from max._driver.max_license.hal.status import HALError, STATUS_INVALID_ARG
from std.testing import assert_equal, assert_false, assert_true


def test_driver_create() raises HALError:
    var host = Host()
    print("Driver count:", host.driver_count())
    print("Driver0 name:", host.driver(0)[].name())
    print("Accelerator count:", host.accelerator_count())
    print("----------------------")


def test_device_get[target: CompilationTarget]() raises:
    var host = Host()
    var driver = host.driver(0)
    var device_count = driver[].device_count()
    for i in range(device_count):
        var device = driver[].get_device_dynamic[0, target](Int64(i))
        var name = device[].name()
        assert_true(name.byte_length() > 0, "device has an empty name")
        print("Device", i, name)
    print("----------------------")

    var rejected = False
    try:
        _ = driver[].get_device_dynamic[0, target](device_count)
    except e:
        assert_equal(e.status, STATUS_INVALID_ARG)
        rejected = True
    assert_true(rejected, "a device ID past the count was accepted")


def test_peer_access[target: CompilationTarget]() raises:
    var host = Host()
    if host.accelerator_count() < 2:
        print("single device; skipping")
        return
    var driver = host.driver(0)
    var dev0 = driver[].get_device[0, target]()
    var dev1 = driver[].get_device[1, target]()
    comptime Ext = type_of(dev0[].extensions())
    comptime if Ext.has[RawPluginPeerAccess]():
        var ext = extension[RawPluginPeerAccess](dev0[].extensions())
        var raw = dev0[].raw_driver()
        assert_false(
            ext.can_access_peer(raw[], dev0[].handle(), dev0[].handle())
        )
        var forward = ext.can_access_peer(
            raw[], dev0[].handle(), dev1[].handle()
        )
        assert_equal(
            forward,
            ext.can_access_peer(raw[], dev1[].handle(), dev0[].handle()),
        )
        if not forward:
            print("pair has no peer access; skipping enable")
            return
        var ctx0 = dev0[].get_context()
        var ctx1 = dev1[].get_context()
        ext.enable_peer_access(raw[], ctx0[].handle(), ctx1[].handle())
        ext.enable_peer_access(raw[], ctx0[].handle(), ctx1[].handle())
    else:
        print("extension set has no peer access; skipping")


def test_completion_flag_tiers() raises:
    # Fails if an in-tree vendor set stops listing one of its flag groups.
    comptime assert CUDAHALExtensions.has[RawPluginCompletionFlag]()
    comptime assert HIPHALExtensions.has[RawPluginCompletionFlag]()
    comptime assert MetalHALExtensions.has[RawPluginCompletionFlag]()
    comptime assert CUDAHALExtensions.has[RawPluginCompletionFlagReset]()
    comptime assert HIPHALExtensions.has[RawPluginCompletionFlagReset]()
    comptime assert MetalHALExtensions.has[RawPluginCompletionFlagReset]()
    comptime assert CUDAHALExtensions.has[RawPluginCompletionFlagAddress]()
    comptime assert HIPHALExtensions.has[RawPluginCompletionFlagAddress]()
    comptime assert not MetalHALExtensions.has[RawPluginCompletionFlagAddress]()
    comptime assert FlagCondition.eq in CUDAHALExtensions.FlagConditions
    comptime assert FlagCondition.eq in HIPHALExtensions.FlagConditions
    comptime assert FlagCondition.eq not in MetalHALExtensions.FlagConditions


def test_host_register_flags[target: CompilationTarget]() raises:
    comptime IO = RawPluginHostRegister.IO_MEMORY
    comptime assert CUDAHALExtensions.HostRegisterFlags & IO != 0
    comptime assert HIPHALExtensions.HostRegisterFlags & IO != 0
    comptime assert MetalHALExtensions.HostRegisterFlags & IO == 0
    var host = Host()
    var dev = host.driver(0)[].get_device[0, target]()
    comptime Ext = type_of(dev[].extensions())
    comptime if Ext.has[RawPluginHostRegister]():
        guard case .some(group) = try_extension[RawPluginHostRegister](
            dev[].extensions()
        ) else:
            raise Error("in-tree plugin lacks host registration")
        # The loaded plugin reports the flags its vendor set promises.
        assert_equal(
            group.supported_flags(dev[].raw_driver()[], dev[].handle()),
            Ext.HostRegisterFlags,
        )
    else:
        print("extension set has no host registration; skipping")


def test_completion_flag_round_trip[target: CompilationTarget]() raises:
    var host = Host()
    var dev = host.driver(0)[].get_device[0, target]()
    comptime Ext = type_of(dev[].extensions())
    comptime if Ext.has[RawPluginCompletionFlag]():
        ref ext = dev[].extensions()
        guard case .some(flags) = try_extension[RawPluginCompletionFlag](
            ext
        ) else:
            raise Error("in-tree plugin lacks completion flags")
        var raw = dev[].raw_driver()
        var ctx = dev[].get_context()
        var queue = ctx[].create_queue()

        # The loaded plugin reports the conditions its vendor set promises.
        var conds = flags.conditions(raw[], dev[].handle())
        assert_true(FlagCondition.geq in conds)
        assert_equal(
            FlagCondition.eq in conds,
            FlagCondition.eq in Ext.FlagConditions,
        )

        var flag = flags.create(raw[], ctx[].handle())
        assert_equal(flags.load(raw[], flag), 0)
        flags.signal(raw[], flag, 5)
        flags.wait(raw[], queue._handle, flag, 3, FlagCondition.geq)
        queue.synchronize()
        assert_equal(flags.load(raw[], flag), 5)

        comptime if Ext.has[RawPluginCompletionFlagReset]():
            extension[RawPluginCompletionFlagReset](ext).reset(raw[], flag)
            assert_equal(flags.load(raw[], flag), 0)
        comptime if Ext.has[RawPluginCompletionFlagAddress]():
            var address = extension[RawPluginCompletionFlagAddress](ext)
            assert_true(address.device_address(raw[], flag) != 0)

        flags.destroy(raw[], ctx[].handle(), flag)
    else:
        print("extension set has no completion flags; skipping")


def test_stream_signal_flag[target: CompilationTarget]() raises:
    """Stream A's flag signal releases stream B's wait on the device, and
    publishes A's earlier writes to B. A host-signaled gate holds A back, so
    the signal must also wait for the work before it."""
    var host = Host()
    var dev = host.driver(0)[].get_device[0, target]()
    comptime Ext = type_of(dev[].extensions())
    comptime if Ext.has[RawPluginCompletionFlag]():
        guard case .some(flags) = try_extension[RawPluginCompletionFlag](
            dev[].extensions()
        ) else:
            raise Error("in-tree plugin lacks completion flags")
        var raw = dev[].raw_driver()
        var ctx = dev[].get_context()
        comptime n = 4096
        var buffer = ctx[].alloc_sync(UInt64(n))
        var out = List(length=n, fill=UInt8(0))
        var gate = flags.create(raw[], ctx[].handle())
        var timeline = flags.create(raw[], ctx[].handle())

        var stream_a = ctx[].create_stream()
        var stream_b = ctx[].create_stream()
        # Before the gate: on Metal a memset behind a pending wait can block
        # the host.
        stream_a.set_memory(buffer.view(), value=UInt8(0x5A))
        stream_a.wait_flag(gate, 1, FlagCondition.geq)
        stream_a.signal_flag(timeline, 1)
        stream_b.wait_flag(timeline, 1, FlagCondition.geq)

        # Open the gate before any assert, so a failure cannot leave the
        # streams blocked.
        var before_gate = flags.load(raw[], timeline)
        flags.signal(raw[], gate, 1)
        # A pageable copy can wait on the host for the stream. Only a stream
        # signals `timeline`, so the wait cannot deadlock this thread.
        stream_b.copy_from_device(out.unsafe_ptr(), buffer.view())
        stream_b.synchronize()
        stream_a.synchronize()
        assert_equal(before_gate, 0, "the stream signaled before its work")
        assert_equal(flags.load(raw[], timeline), 1)
        for i in range(n):
            assert_equal(out[i], UInt8(0x5A))

        flags.destroy(raw[], ctx[].handle(), timeline)
        flags.destroy(raw[], ctx[].handle(), gate)
        ctx[].free_sync(buffer^)
    else:
        print("extension set has no completion flags; skipping")


def run_hal_driver_tests[target: CompilationTarget]() raises:
    """Runs the HAL driver tests against the devices of `target`."""
    try:
        test_driver_create()
    except e:
        raise Error(String(e))
    test_device_get[target]()
    test_peer_access[target]()
    test_completion_flag_tiers()
    test_completion_flag_round_trip[target]()
    test_host_register_flags[target]()
    test_stream_signal_flag[target]()
