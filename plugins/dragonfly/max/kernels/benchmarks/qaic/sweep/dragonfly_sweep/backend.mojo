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

# The dragonfly implementation of `bench_sweep`'s `SweepBackend` interface: the
# target's answers to the library's fill, timing, device-limits and throttle
# queries. The library's `SweepBackend.auto()` already answers "unknown API"
# conservatively; this module makes the dragonfly answers explicit and independent
# of that fallback, and documents each one's source.

from std.sys import CompilationTarget

from max.gpu.host import DeviceContext
from qaic_max._qaic_target_info import default_qaic_accelerator

from bench_sweep.backend import (
    TargetSweepBackend,
    auto_evict_bytes,
    throttle_state,
)


def dragonfly_device_fill[
    target: CompilationTarget
](_ctx: DeviceContext[target]) raises -> Bool:
    """The library's fill kernels are SIMT GPU kernels; dragonfly sweeps fill on
    the host and copy, which the generators do through their bit-exact CPU
    references -- the path every existing dragonfly bench already uses for its
    inputs."""
    return False


def dragonfly_device_events[
    target: CompilationTarget
](_ctx: DeviceContext[target]) raises -> Bool:
    """The runtime's device timer is a host clock taken around a drain of the
    queue (`QAICDeviceContext::stopTimer`), so the harness reports the
    timing as a host clock rather than device events."""
    return False


def dragonfly_evict_bytes[
    target: CompilationTarget
](ctx: DeviceContext[target]) raises -> Int:
    """No target-specific override: whatever cache size the runtime reports,
    twice over, with the library's floor where it reports none
    (`auto_evict_bytes`). A sweep that wants a different working-set span
    passes `--l2_bytes`."""
    return auto_evict_bytes(ctx)


def dragonfly_throttle_state[
    target: CompilationTarget
](ctx: DeviceContext[target]) raises -> String:
    """No throttle query is spec'd for the target's management tool, so the
    check reports `unavailable`, as the library's own query already does for
    an API it does not know."""
    return throttle_state(ctx)


def dragonfly_sweep_backend() -> TargetSweepBackend[default_qaic_accelerator()]:
    """Returns the dragonfly `SweepBackend`; see `bench_sweep.backend` for the
    interface."""
    comptime target = default_qaic_accelerator()
    return TargetSweepBackend[target](
        dragonfly_device_fill[target],
        dragonfly_device_events[target],
        dragonfly_evict_bytes[target],
        dragonfly_throttle_state[target],
    )
