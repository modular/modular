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
"""Stages Ergo's residual join, without compiling.

The ops' numerics are tested in
``test_post_norm_gated_residual_rms_norm.mojo``.
"""

from __future__ import annotations

import pytest
from max.driver import (
    Accelerator,
    set_virtual_device_api,
    set_virtual_device_count,
    set_virtual_device_target_arch,
)

set_virtual_device_api("cuda")
set_virtual_device_target_arch("sm_100a")
set_virtual_device_count(1)

from max import mlir
from max.dtype import DType
from max.pipelines.architectures.ergo_modulev3.layers.norm import (
    JOIN_HIDDEN,
    post_norm_gated_residual_rms_norm,
)
from max.tensor import Tensor
from max.tensor.compilation import StagedGraph, stage
from max.tensor.sharding import TensorLayout

ROWS = 3
EPS = 1e-5
BF16 = DType.bfloat16
F32 = DType.float32


def _stage(
    *,
    has_shared: bool,
    has_shared_weight: bool,
    has_next: bool,
    branch: DType,
    shared: DType = BF16,
    hidden: int = JOIN_HIDDEN,
) -> StagedGraph[..., tuple[Tensor, ...]]:
    def join(
        branch: Tensor,
        shared: Tensor,
        residual: Tensor,
        shared_weight: Tensor,
        post_weight: Tensor,
        gate: Tensor,
        next_weight: Tensor,
    ) -> tuple[Tensor, ...]:
        stream, normed = post_norm_gated_residual_rms_norm(
            branch,
            residual,
            post_weight,
            gate,
            next_weight if has_next else None,
            EPS,
            shared=shared if has_shared else None,
            shared_weight=shared_weight if has_shared_weight else None,
        )
        return (stream,) if normed is None else (stream, normed)

    device = Accelerator(0)
    rows = [
        TensorLayout(d, [ROWS, hidden], device) for d in (branch, shared, F32)
    ]
    weights = [TensorLayout(F32, [hidden], device) for _ in range(4)]
    return stage(join)(*rows, *weights)


@pytest.mark.parametrize(
    "has_shared, has_next, name, operands",
    [
        (False, True, "post_norm_gated_residual_rms_norm", [0, 2, 4, 5, 6]),
        (False, False, "post_norm_gated_residual", [0, 2, 4, 5]),
        (
            True,
            True,
            "shared_post_norm_gated_residual_rms_norm",
            [0, 1, 2, 3, 4, 5, 6],
        ),
        (True, False, "shared_post_norm_gated_residual", [0, 1, 2, 3, 4, 5]),
    ],
)
def test_the_join_calls_its_op_with_the_operands_in_order(
    has_shared: bool, has_next: bool, name: str, operands: list[int]
) -> None:
    staged = _stage(
        has_shared=has_shared,
        has_shared_weight=has_shared,
        has_next=has_next,
        branch=F32 if has_shared else BF16,
    )
    body = staged.graph._mlir_op.regions[0].blocks[0]
    (op,) = (op for op in body.operations if op.name == "mo.custom")
    assert mlir.StringAttr(op.attributes["symbol"]).value == f"norm.{name}"
    # The last operand is eps.
    assert list(op.operands)[:-1] == [body.arguments[i] for i in operands]
    assert [out.dtype for out in staged.out_layouts] == [F32, BF16][
        : 1 + has_next
    ]
    for out in staged.out_layouts:
        assert [int(d) for d in out.shape] == [ROWS, JOIN_HIDDEN]


@pytest.mark.parametrize(
    "has_shared, has_shared_weight, branch, shared, hidden, error",
    [
        (True, False, F32, BF16, JOIN_HIDDEN, "go together"),
        (False, True, BF16, BF16, JOIN_HIDDEN, "go together"),
        (False, False, BF16, BF16, 4096, "take 8192 channels"),
        (False, False, F32, BF16, JOIN_HIDDEN, "branch must be"),
        (True, True, BF16, BF16, JOIN_HIDDEN, "branch must be"),
        (True, True, F32, F32, JOIN_HIDDEN, "shared must be"),
    ],
)
def test_the_join_refuses_a_wrong_operand(
    has_shared: bool,
    has_shared_weight: bool,
    branch: DType,
    shared: DType,
    hidden: int,
    error: str,
) -> None:
    with pytest.raises(ValueError, match=error):
        _stage(
            has_shared=has_shared,
            has_shared_weight=has_shared_weight,
            has_next=True,
            branch=branch,
            shared=shared,
            hidden=hidden,
        )
