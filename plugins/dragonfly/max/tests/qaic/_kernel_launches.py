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
"""Reads the Dragonfly plugin's kernel-launch counter from Python.

The plugin counts every command-buffer batch it hands to a device and exposes
the running total: the legacy runtime as
``AsyncRT_DeviceContext_qaic_kernelLaunchCount`` (see
``QAICDeviceContext::kernelLaunchCount``), the HAL plugin as
``M_driver_dragonfly_kernel_launch_count``. The count is what the graph-blob
work drives down: merging many kernels into one batch leaves the same arithmetic
running on the device but sends it in fewer launches, which is the host overhead
that platform pays for.

The counter is cumulative and process-wide, so a caller measures one forward
pass by differencing two reads around it -- :func:`launches_for_one_execute`.
"""

from __future__ import annotations

import ctypes
import functools
import os
from collections.abc import Callable, Iterable, Sequence
from typing import Any

# The HAL plugin's (`DragonflyPlugin.so`) first, so a process that loads both
# plugins reads the one the HAL DeviceContext drives.
_SYMBOLS = (
    "M_driver_dragonfly_kernel_launch_count",
    "AsyncRT_DeviceContext_qaic_kernelLaunchCount",
)


def _candidate_libraries() -> Iterable[ctypes.CDLL]:
    """The handles that may carry the counter symbol, best first.

    ``CDLL(None)`` is the process's own global symbol scope, which is where
    the symbol lives once anything has created an accelerator: the driver
    loader opens the plugin ``RTLD_GLOBAL``. The explicit paths behind it
    cover a caller that reads the counter before any device exists, where
    nothing has opened the plugin yet.
    """
    yield ctypes.CDLL(None)
    # `MODULAR_DRIVER_PLUGINS` is `[name@]path;[name@]path`, and which entry
    # is the Dragonfly one is not ours to decide -- the CPU plugin is listed
    # alongside it. Try each; only one defines the symbol.
    for entry in os.environ.get("MODULAR_DRIVER_PLUGINS", "").split(";"):
        path = entry.rpartition("@")[2]
        if not path:
            continue
        try:
            yield ctypes.CDLL(path)
        except OSError:
            continue


@functools.cache
def _counter() -> Callable[[], int]:
    """Resolves the exported counter, once per process."""
    for symbol in _SYMBOLS:
        for lib in _candidate_libraries():
            try:
                fn = getattr(lib, symbol)
            except AttributeError:
                continue
            fn.restype = ctypes.c_uint64
            fn.argtypes = []
            return fn
    raise RuntimeError(
        f"None of {_SYMBOLS} is in this process. They are exported by the Dragonfly "
        "plugin, so either no accelerator has been created yet (the driver "
        "loader opens the plugin lazily) or the plugin predates the counter."
    )


def kernel_launch_count() -> int:
    """Returns command-buffer batches submitted to every device so far."""
    return int(_counter()())


def launches_for_one_execute(
    execute: Callable[..., object],
    exec_args: Sequence[Any],
    accels: Sequence[Any],
) -> int:
    """Returns the launches one warm forward of ``execute`` sends.

    Drains every accelerator first so a submission still in flight from an
    earlier phase cannot land inside the measured window, then executes once
    and drains again. The counter increments at submit time rather than at
    completion, so the trailing drain is there to leave the device quiet for
    the next caller, not to make the count correct.

    The caller is responsible for the execute being warm: the first execute of
    a shape records its command buffers, and the first collective of a TP run
    pays a rendezvous, neither of which a steady-state forward pass repeats.

    Args:
        execute: One forward over ``exec_args``.
        exec_args: The forward's arguments, as ``_time_execute`` takes them.
        accels: Every accelerator the forward runs on.

    Returns:
        Launches the single execute sent, summed over ``accels``.
    """
    for a in accels:
        a.synchronize()
    before = kernel_launch_count()
    execute(*exec_args)
    for a in accels:
        a.synchronize()
    return kernel_launch_count() - before
