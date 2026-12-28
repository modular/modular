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
"""The fused residual add, RMSNorm and FP8 block quantize (``add_normq``).

A decoder layer's glue at a 16k-row prefill chunk is bandwidth-bound: the
residual add, the norm and the FP8 quantize each read and write the whole
``[rows, 6144]`` bf16 stream. ``add_normq.fp8_block`` reads the residual and
the branch output once and writes the sum, its norm and the norm's FP8 form
with its block scales, the form
:func:`~max.nn.common_layers.quant_ops.rms_norm_quantize_fp8_block` returns.
The op is built for Mistral Large 4's 6144-wide stream and 128-column scale
groups on SM100.
"""

from __future__ import annotations

import os
from typing import Any

from max import functional as F
from max.dtype import DType
from max.graph import DeviceRef, TensorType, TensorValue, ops
from max.nn.common_layers.quant_tensor import (
    FP8BlockActivation,
    FP8BlockTensor,
)
from max.nn.norm import RMSNorm
from max.tensor import Tensor
from max.tensor.sharding.action import AxisAssignment
from max.tensor.sharding.cost import R
from max.tensor.sharding.placements import Sharded
from max.tensor.sharding.types import TensorLayout

from ._dispatch import on_sm100

FUSED_ADD_NORM_QUANT_ENV = "MODULAR_ML4_FUSED_ADD_NORM_QUANT"
"""On an SM100 target, unset or ``1`` moves each ``TP_TP`` block's attention
residual add into its post-attention norm
(:func:`add_rms_norm_quantize_fp8_block`); ``0`` keeps the unfused add, norm
and quantize. Other targets always keep the unfused chain. The op equals that
chain bit for bit, so the switch changes speed only. Read where the graph is
built, so an exported MEF carries whichever arm it was built with."""

HIDDEN = 6144
"""The stream width the op is built for."""
GROUP = 128
"""Columns per FP8 block scale the op writes."""


def fused_add_norm_quant_enabled() -> bool:
    """Returns whether the fused add, norm and quantize op is selected.

    It is on for an SM100 target unless ``MODULAR_ML4_FUSED_ADD_NORM_QUANT``
    is ``0``. Other targets keep the unfused chain whatever the variable
    says, because the op's kernel runs on SM100 only.
    """
    return os.environ.get(FUSED_ADD_NORM_QUANT_ENV) != "0" and on_sm100()


def _add_norm_quant(
    x: TensorValue, y: TensorValue, gamma: TensorValue, epsilon: float
) -> tuple[TensorValue, TensorValue, TensorValue, TensorValue]:
    """Stages ``add_normq.fp8_block`` on ``x``'s device.

    Args:
        x: The residual, ``[rows, 6144]`` bf16.
        y: The branch output added to it, in ``x``'s shape and dtype.
        gamma: The RMSNorm weight, ``[6144]`` bf16.
        epsilon: The RMSNorm epsilon.

    Returns:
        ``x + y``, its RMSNorm, the norm in FP8 (e4m3), and the FP8 form's
        float32 block scales, ``[6144 / 128, rows padded to 4]``: the layout
        the FP8 block matmul reads.
    """
    rows = x.shape[0]
    # The FP8 block matmul reads its scales through TMA, which needs a
    # 16-byte row: four float32 scales.
    padded = (rows + 3) // 4 * 4
    stream = TensorType(x.dtype, x.shape, device=x.device)
    results = ops.custom(
        "add_normq.fp8_block",
        device=x.device,
        values=[
            x,
            y,
            gamma,
            ops.constant(epsilon, DType.float32, device=DeviceRef.CPU()),
        ],
        out_types=[
            stream,
            stream,
            TensorType(DType.float8_e4m3fn, x.shape, device=x.device),
            TensorType(
                DType.float32, [HIDDEN // GROUP, padded], device=x.device
            ),
        ],
    )
    total, normed, data, scales = (r.tensor for r in results)
    return total, normed, data, scales


def _add_norm_quant_rule(
    x: TensorLayout,
    y: TensorLayout,
    gamma: TensorLayout,
    *extras: Any,
    **kwargs: Any,
) -> list[AxisAssignment]:
    """Splits the rows as the two addends split them, as the dual norm does.

    The block scales are transposed relative to the rows. The norm reduces
    over the whole row, so a column split is left out and the cost model
    reshards it instead.
    """
    return [
        AxisAssignment((R, R, R), (R, R, R, R)),
        AxisAssignment(
            (Sharded(0), Sharded(0), R),
            (Sharded(0), Sharded(0), Sharded(0), Sharded(1)),
        ),
    ]


add_norm_quant = F.functional(_add_norm_quant, rule=_add_norm_quant_rule)


def fuses_add_norm_quant(norm: object, *weights: object) -> bool:
    """Returns whether a norm and the FP8 weights reading it fit the op.

    Only a plain :class:`~max.nn.norm.RMSNorm` (the op hardcodes
    ``weight_offset=0`` and ``multiply_before_cast=False``) over the 6144-wide
    stream, read by FP8 block weights with 128-column blocks.
    """
    return (
        type(norm) is RMSNorm
        and int(norm.weight.shape[-1]) == HIDDEN
        and all(
            isinstance(w, FP8BlockTensor) and w.block_size[1] == GROUP
            for w in weights
        )
    )


def add_rms_norm_quantize_fp8_block(
    x: Tensor, y: Tensor, norm: RMSNorm, weight: FP8BlockTensor
) -> tuple[Tensor, Tensor, FP8BlockActivation]:
    """Adds ``y`` to ``x``, then RMS-normalizes and FP8-quantizes the sum.

    All three run in one launch. The quantized form is the activation
    :func:`~max.nn.common_layers.quant_ops.matmul` would quantize for
    ``weight``, so handing it to that matmul skips its quantize.

    Args:
        x: The residual, ``[rows, 6144]`` bf16.
        y: The branch output, in ``x``'s shape and dtype.
        norm: The norm the sum goes through; see :func:`fuses_add_norm_quant`.
        weight: The FP8 block weight the quantized form feeds.

    Returns:
        The sum (the next residual), its normalized row, and the normalized
        row's FP8 form.
    """
    assert fuses_add_norm_quant(norm, weight)
    total, normed, data, scales = add_norm_quant(x, y, norm.weight, norm.eps)
    return total, normed, FP8BlockActivation(data=data, scales=scales)
