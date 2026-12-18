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
"""Tests for host-CPU introspection."""

from __future__ import annotations

import os
import sys

import pytest
from max.support._host_cpu import process_cpu_count


@pytest.mark.skipif(
    sys.platform != "linux", reason="CPU affinity is Linux-only"
)
def test_process_cpu_count__counts_the_affinity_mask() -> None:
    original = os.sched_getaffinity(0)
    try:
        os.sched_setaffinity(0, {min(original)})
        assert process_cpu_count() == 1
    finally:
        os.sched_setaffinity(0, original)
    assert process_cpu_count() == len(original)
