# ===----------------------------------------------------------------------=== #
# Copyright (c) 2026, Modular Inc. All rights reserved.
#
# Licensed under the Apache License v2.0 with LLVM Exceptions:
# https://llvm.org/LICENSE.txt
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ===----------------------------------------------------------------------=== #

"""Host-CPU introspection that respects this process's CPU affinity."""

from __future__ import annotations

import os
import sys


def process_cpu_count() -> int:
    """Returns the number of CPUs this process may run on.

    On Linux this counts the CPUs in the process's affinity mask, which a
    container runtime or remote executor can set to a subset of the host. Size
    worker pools with it rather than :func:`os.cpu_count`, which counts every
    CPU on the host. It is ``os.process_cpu_count()`` from Python 3.13 for the
    older versions ``max`` supports.

    Returns:
        The CPU count, at least 1.
    """
    if sys.platform == "linux":
        return len(os.sched_getaffinity(0))
    return os.cpu_count() or 1
