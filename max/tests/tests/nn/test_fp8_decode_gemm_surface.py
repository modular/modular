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

"""Checks for the one-launch FP8 decode ops' Python surface, without a graph.

``_fp8_bf16_act_matmul_rule`` is the block-scaled matmul's rule with the
activation scales gone, because the op quantizes its own bf16 rows. A wrong
row would only show as a bad reshard under TP on MI355, so the rows are pinned
against ``_scaled_matmul_rule``'s. ``_fp8_decode_servable`` reads the rollback
switch before anything else.
"""

from __future__ import annotations

from collections.abc import Callable
from types import SimpleNamespace
from typing import cast

import pytest
from max.driver import CPU, Buffer
from max.dtype import DType
from max.graph import Dim, StaticDim
from max.nn.common_layers import quant_ops
from max.nn.common_layers.quant_ops import (
    _FP8_BF16_ACT_OP,
    _FP8_FUSED_REDUCE_OP,
    FP8BlockTensor,
    _fp8_decode_servable,
)
from max.nn.common_layers.quant_tensor import FP8BlockActivation
from max.nn.kernels.quant import (
    _fp8_bf16_act_matmul_rule,
    _scaled_matmul_rule,
)
from max.tensor import Tensor
from max.tensor.sharding.types import TensorLayout


def test_bf16_act_rule_drops_the_activation_scales_from_the_scaled_rule() -> (
    None
):
    # The rules place by position and never read a layout.
    layout = cast(TensorLayout, None)
    scaled = _scaled_matmul_rule(layout, layout, layout, layout)
    bf16_act = _fp8_bf16_act_matmul_rule(layout, layout, layout)
    assert len(bf16_act) == len(scaled)
    for new, old in zip(bf16_act, scaled, strict=True):
        a, b, _a_scales, b_scales = old.needed_inputs
        assert new.needed_inputs == (a, b, b_scales)
        assert new.outputs == old.outputs


def test_the_rollback_switch_declines_before_any_other_check(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MODULAR_FP8_DECODE_GEMM", "0")
    # No weight is read once the switch is off.
    assert not _fp8_decode_servable(
        _FP8_BF16_ACT_OP, cast(FP8BlockTensor, object()), False, StaticDim(64)
    )


def _weight(n: Dim, k: Dim) -> FP8BlockTensor:
    """A stand-in carrying what the predicate reads before the shape check."""
    stand_in = SimpleNamespace(
        block_size=(128, 128), weight=SimpleNamespace(shape=[n, k])
    )
    return cast(FP8BlockTensor, stand_in)


@pytest.mark.parametrize(
    "n, k, act_k",
    [
        (Dim("n"), StaticDim(4096), StaticDim(4096)),
        (StaticDim(4096), Dim("k"), StaticDim(4096)),
        (StaticDim(4096), StaticDim(4096), Dim("k")),
    ],
    ids=["symbolic-n", "symbolic-weight-k", "symbolic-activation-k"],
)
def test_a_symbolic_dim_declines_the_decode_op(
    monkeypatch: pytest.MonkeyPatch, n: Dim, k: Dim, act_k: Dim
) -> None:
    """The ops assert static N and K at compile time, where their in-op
    fallback never runs, so a symbolic dim must take the old path."""
    monkeypatch.delenv("MODULAR_FP8_DECODE_GEMM", raising=False)
    assert not _fp8_decode_servable(
        _FP8_BF16_ACT_OP, _weight(n, k), False, act_k
    )


def _fp8_tensor(rows: int, cols: int) -> Tensor:
    """An fp8 tensor backed by host storage. ``Tensor.zeros`` would compile a
    graph, which the CPU has no fp8 support for; the ops are recorders here, so
    the bytes are never read."""
    return Tensor(storage=Buffer(DType.float8_e4m3fn, [rows, cols], CPU()))


def _static_weight() -> FP8BlockTensor:
    n, k = 256, 256
    return FP8BlockTensor(
        weight=_fp8_tensor(n, k),
        weight_scale_inv=Tensor.zeros(
            [n // 128, k // 128], dtype=DType.float32, device=CPU()
        ),
        block_size=(128, 128),
    )


def _stage(
    monkeypatch: pytest.MonkeyPatch, x: Tensor | FP8BlockActivation
) -> tuple[list[tuple[str, Dim]], dict[str, tuple[Tensor, ...]]]:
    """Runs ``_matmul_fp8_block`` with the predicate forced on and both ops
    replaced by recorders, so no graph is compiled. Returns the predicate's
    ``(op, k)`` calls and the operands each op received."""
    asked: list[tuple[str, Dim]] = []
    seen: dict[str, tuple[Tensor, ...]] = {}

    def servable(
        op: str, weight: FP8BlockTensor, pow2_scales: bool, k: Dim
    ) -> bool:
        asked.append((op, k))
        return True

    def recorder(name: str) -> Callable[..., Tensor]:
        def record(*args: Tensor) -> Tensor:
            seen[name] = args
            return Tensor.zeros([1, 1], dtype=DType.bfloat16, device=CPU())

        return record

    monkeypatch.setattr(quant_ops, "_fp8_decode_servable", servable)
    monkeypatch.setattr(
        quant_ops, "_fp8_bf16_act_matmul_op", recorder("bf16_act")
    )
    monkeypatch.setattr(
        quant_ops, "_fp8_fused_reduce_matmul_op", recorder("fused_reduce")
    )
    quant_ops._matmul_fp8_block(x, _static_weight())
    return asked, seen


def test_a_bf16_activation_stages_the_bf16_act_op(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    weight = _static_weight()
    x = Tensor.zeros([4, 256], dtype=DType.bfloat16, device=CPU())
    asked, seen = _stage(monkeypatch, x)
    assert asked == [(_FP8_BF16_ACT_OP, x.shape[1])]
    assert "fused_reduce" not in seen
    assert [a.shape for a in seen["bf16_act"]] == [
        x.shape,
        weight.weight.shape,
        weight.weight_scale_inv.shape,
    ]


def test_a_quantized_activation_stages_the_fused_reduce_op(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data = _fp8_tensor(4, 256)
    scales = Tensor.zeros([2, 4], dtype=DType.float32, device=CPU())
    asked, seen = _stage(
        monkeypatch, FP8BlockActivation(data=data, scales=scales)
    )
    assert asked == [(_FP8_FUSED_REDUCE_OP, data.shape[1])]
    assert "bf16_act" not in seen
    args = seen["fused_reduce"]
    # Operand order: activation bytes, weight, activation scales, weight scales.
    assert args[0] is data
    assert args[2] is scales
