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

"""Transcoder for a deferred, file-based accelerator trace backend.

Some accelerators expose profiling only as a Chrome-trace JSON dump produced at
the end of a profiling window (rather than a live activity API like CUPTI).
This package converts those per-queue dumps into the Kineto/Chrome-trace schema
the MAX profiler already emits, and merges them with the CPU ``Range`` spans so
the whole run lands in one timeline consumable by Holistic Trace Analysis and
Perfetto.

The merge runs after the traced process has exited, not inside it: the backend
only records where the device dumped, in a sidecar next to the host trace. Start
at :func:`merge_from_sidecar`, which finds the dump from the host trace's path;
:func:`merge_trace_file` takes an explicit dump directory, and
:func:`convert_run_dir` converts one standalone.
"""

from __future__ import annotations

from ._filter import DETAILS, Detail
from ._model import ClockAnchor
from .convert import (
    ATTRIBUTION_KEY,
    CLOCK_ANCHOR_KEY,
    DETAIL_KEY,
    KERNEL_SIGNATURES_KEY,
    SIDECAR_SUFFIX,
    convert_run_dir,
    merge_from_sidecar,
    merge_into_trace,
    merge_trace_file,
)

__all__ = [
    "ATTRIBUTION_KEY",
    "CLOCK_ANCHOR_KEY",
    "DETAILS",
    "DETAIL_KEY",
    "KERNEL_SIGNATURES_KEY",
    "SIDECAR_SUFFIX",
    "ClockAnchor",
    "Detail",
    "convert_run_dir",
    "merge_from_sidecar",
    "merge_into_trace",
    "merge_trace_file",
]
