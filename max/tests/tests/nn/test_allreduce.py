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
"""Tests for the Allreduce layer that run without an accelerator."""

from __future__ import annotations

import pytest
from max.nn.legacy.comm import allreduce


def test_construction_opens_no_accelerator(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def no_accelerator(*args: object, **kwargs: object) -> None:
        raise AssertionError("Allreduce opened an accelerator")

    monkeypatch.setattr(allreduce, "Accelerator", no_accelerator)
    layer = allreduce.Allreduce(num_accelerators=2)
    assert layer.num_accelerators == 2


def test_rejects_zero_accelerators() -> None:
    with pytest.raises(ValueError):
        allreduce.Allreduce(num_accelerators=0)
