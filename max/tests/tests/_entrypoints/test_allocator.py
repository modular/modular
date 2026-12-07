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
"""Tests for the jemalloc preload the ``max`` CLI re-executes itself with."""

from __future__ import annotations

import os
import subprocess
import sys

from max._entrypoints.allocator import _find_library


def test_preload_library_interposes_jemalloc() -> None:
    """Checks that the preload library replaces the allocator of a process.

    A build that drops jemalloc from the link line still produces a library,
    and the loader still maps it, so every check short of this one passes
    while the process keeps the system allocator. ``mallctl`` belongs to
    jemalloc alone, so finding it in the global scope of a preloaded process
    proves the interposition took.
    """
    library = _find_library()
    assert library is not None
    result = subprocess.run(
        [sys.executable, "-c", "import ctypes; ctypes.CDLL(None).mallctl"],
        env=dict(os.environ, LD_PRELOAD=str(library)),
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, (
        f"{library} does not interpose jemalloc: {result.stderr}"
    )
