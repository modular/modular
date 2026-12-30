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
"""Checks where a traced ModuleV3 graph places its weights.

The device is a virtual B200, so each weight needs a transfer from the host.
The tests trace the graph and do not compile it.
"""

from __future__ import annotations

from collections.abc import Iterator

import pytest
from max import functional as F
from max.driver import (
    CPU,
    Accelerator,
    set_virtual_device_api,
    set_virtual_device_count,
    set_virtual_device_target_arch,
)
from max.dtype import DType
from max.graph import DeviceRef, TensorType
from max.nn import Linear, Module
from max.tensor import Tensor, default_device, default_dtype

_DIM = 8
_STEPS = 3


@pytest.fixture(autouse=True)
def _virtual_gpu() -> Iterator[None]:
    set_virtual_device_api("cuda")
    set_virtual_device_target_arch("sm_100a")
    set_virtual_device_count(1)
    yield
    set_virtual_device_count(0)


class _Loop(Module[[Tensor], Tensor]):
    """Runs a linear layer on every step of a loop."""

    def __init__(self) -> None:
        self.linear = Linear(_DIM, _DIM, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        step = Tensor.zeros([1], dtype=DType.int64, device=CPU())

        def predicate(x: Tensor, step: Tensor) -> Tensor:
            return (step < _STEPS).reshape([])

        def body(x: Tensor, step: Tensor) -> list[Tensor]:
            return [self.linear(x), step + 1]

        x, _ = F.while_loop((x, step), predicate, body)
        return x


class _Cond(Module[[Tensor], Tensor]):
    """Runs a linear layer in one branch of a ``cond``."""

    def __init__(self) -> None:
        self.linear = Linear(_DIM, _DIM, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        step = Tensor.zeros([1], dtype=DType.int64, device=CPU())
        pred = (step < 1).reshape([])
        (y,) = F.cond(pred, [x.type], lambda: self.linear(x), lambda: x)
        return y


class _LoopThenAfter(_Loop):
    """Runs the loop, then the same linear layer once more after it."""

    def forward(self, x: Tensor) -> Tensor:
        return self.linear(super().forward(x))


class _CondBothBranches(Module[[Tensor], Tensor]):
    """Runs the same linear layer in both branches of a ``cond``."""

    def __init__(self) -> None:
        self.linear = Linear(_DIM, _DIM, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        step = Tensor.zeros([1], dtype=DType.int64, device=CPU())
        pred = (step < 1).reshape([])
        (y,) = F.cond(
            pred,
            [x.type],
            lambda: self.linear(x),
            lambda: self.linear(x + 1),
        )
        return y


class _SideStream(Module[[Tensor], Tensor]):
    """Runs a linear layer on a side stream, in an ``mo.sequence`` body."""

    def __init__(self) -> None:
        self.linear = Linear(_DIM, _DIM, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        (y,) = F.side_stream([x], self.linear, result_types=[x.type])
        return y


class _CondOnSideStream(Module[[Tensor], Tensor]):
    """Runs a linear layer in a ``cond`` inside a side stream's body."""

    def __init__(self) -> None:
        self.linear = Linear(_DIM, _DIM, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        step = Tensor.zeros([1], dtype=DType.int64, device=CPU())
        pred = (step < 1).reshape([])

        def body(x: Tensor) -> Tensor:
            (y,) = F.cond(pred, [x.type], lambda: self.linear(x), lambda: x)
            return y

        (y,) = F.side_stream([x], body, result_types=[x.type])
        return y


def _trace(module_type: type[Module[[Tensor], Tensor]]) -> str:
    with F.lazy(), default_device(Accelerator()), default_dtype(DType.float32):
        module = module_type()
    staged = module.trace(
        TensorType(DType.float32, [1, _DIM], device=DeviceRef.GPU(0))
    )
    return str(staged)


def _loop_body(mlir: str) -> str:
    """Returns the text of the ``do`` region of the graph's ``mo.while``."""
    _, body = mlir.split("} do {", 1)
    return body.split("mo.yield", 1)[0]


def test_weight_used_in_a_loop_is_added_outside_it() -> None:
    mlir = _trace(_Loop)
    assert 'name = "linear.weight"' in mlir
    body = _loop_body(mlir)
    assert "mo.constant.external" not in body
    assert "mo.transfer" not in body


def test_weight_used_in_a_cond_branch_is_added_outside_it() -> None:
    mlir = _trace(_Cond)
    assert 'name = "linear.weight"' in mlir
    branches = mlir.index("mo.if")
    assert mlir.index("mo.constant.external") < branches
    assert mlir.index("mo.transfer") < branches


def test_weight_used_in_a_loop_and_after_it_is_added_once() -> None:
    mlir = _trace(_LoopThenAfter)
    assert mlir.count("mo.constant.external") == 1
    assert mlir.index("mo.constant.external") < mlir.index("mo.while")


def test_weight_used_in_both_cond_branches_is_added_once() -> None:
    mlir = _trace(_CondBothBranches)
    assert mlir.count("mo.constant.external") == 1
    assert mlir.index("mo.constant.external") < mlir.index("mo.if")


def test_weight_used_in_a_sequence_body_stays_in_it() -> None:
    # Each device reads its own value inside an ``mo.sequence`` body, so a
    # weight first used there must not move out of it.
    mlir = _trace(_SideStream)
    _, body = mlir.split("mo.sequence", 1)
    body = body.split("mo.yield", 1)[0]
    assert "mo.constant.external" in body
    assert "mo.transfer" in body


def test_weight_used_in_a_cond_on_a_sequence_body_stays_in_that_body() -> None:
    # The cond's branches are built before its op, so the weight leaves
    # them; the ``mo.sequence`` is already in the graph, so it stays in the
    # sequence body, ahead of the ``mo.if``.
    mlir = _trace(_CondOnSideStream)
    _, body = mlir.split("mo.sequence", 1)
    body = body.split("mo.if", 1)[0]
    assert "mo.constant.external" in body
    assert "mo.transfer" in body
