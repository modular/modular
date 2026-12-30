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

"""Category assignment for transcoded accelerator trace spans.

Holistic Trace Analysis (HTA) classifies each event by its ``cat`` field, not
by track name: device-side compute must be ``kernel``, transfers must be
``gpu_memcpy``/``gpu_memset``, and everything else is host-side (``cpu_op`` /
``cuda_runtime``). The device profiler names spans by role
(``C-Exec_<kernel>``, ``C-Prep``, ``COPY_BUFFER_CMD``, ``SEMAPHORE_*``, …), so
this module maps those role names onto HTA categories.

This is the only place that knows the SDK's span naming; the rest of the
pipeline is naming-agnostic.
"""

from __future__ import annotations

import re

DEVICE_CATEGORIES = frozenset({"kernel", "gpu_memcpy", "gpu_memset"})

_HOST_DEFAULT = "cpu_op"

# Device-lane span prefixes. ``C-Exec`` carries the kernel name; the adjacent
# prep/cleanup stages are classified as kernel too, so at full detail they stay
# on the device timeline and are counted, while keeping their span names for
# drill-down.
_DEVICE_PREFIXES = ("C-Exec", "C-Prep", "C-Cleanup", "C-ExitPrep")


def categorize(name: str) -> str:
    """Return the HTA category for a device-profiler span name.

    First match wins. An unrecognized role falls through to the host default
    rather than being dropped.
    """
    if name.startswith(_DEVICE_PREFIXES):
        return "kernel"
    # Checked before the copy rule: a memset is not a transfer.
    if "MEMSET" in name:
        return "gpu_memset"
    if "COPY_BUFFER" in name or "MEMCPY" in name:
        return "gpu_memcpy"
    if "CMD_BUFFER" in name or "IOCTL" in name:
        return "cuda_runtime"
    return _HOST_DEFAULT


def is_device_category(category: str) -> bool:
    """True if ``category`` puts an event on the accelerator timeline."""
    return category in DEVICE_CATEGORIES


KERNEL_PREFIX = "C-Exec_"

# Per-core stages around each kernel launch. They repeat on every core of
# every launch and say little a kernel span does not.
_LAUNCH_STAGE_PREFIXES = (
    "C-Prep",
    "C-PartialClean",
    "C-WaitMstrSig",
    "C-ExitPrep",
    "C-Cleanup",
)

# Device-host spans that show where the host submits work, moves data,
# allocates, or joins a collective. The rest of that lane is runtime
# bookkeeping: semaphores, command-buffer staging, BO attach and sync.
_KEPT_HOST_LANE_PREFIXES = (
    "SUBMIT_KERNEL_IOCTL",
    "ALLOC_BUFFER",
    "QCCL_ALL_",
    "QCCL_DEVICE2DEVICE_COPY",
)

# ``C-Exec_<prefix>mojo_pkg_<hash>::<module path>::<kernel>[<params>](<args>),
# <attrs>``, where the prefix is empty or a wrapper tag such as ``__npuw_``.
_MOJO_KERNEL = re.compile(r"C-Exec_\w*?mojo_pkg_[0-9a-f]+::([^\[(,]+)")


def is_kernel(name: str) -> bool:
    """True if ``name`` is a kernel launch span on a core lane."""
    return name.startswith(KERNEL_PREFIX)


def is_launch_stage(name: str) -> bool:
    """True for the per-core setup and cleanup stages around a launch."""
    return name.startswith(_LAUNCH_STAGE_PREFIXES)


def is_kept_host_lane_span(name: str) -> bool:
    """True for the device-host spans a reduced trace keeps."""
    return is_device_category(categorize(name)) or name.startswith(
        _KEPT_HOST_LANE_PREFIXES
    )


def short_kernel_name(name: str) -> str:
    """Drops the package hash and signature from a Mojo kernel span name.

    Names that are not Mojo kernel signatures come back unchanged.
    """
    match = _MOJO_KERNEL.match(name)
    if match is None:
        return name
    return KERNEL_PREFIX + match.group(1)
