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
"""Ergo's float32 RMSNorm, residual-join norms and routed-expert combine."""

from __future__ import annotations

from typing import overload

from max import functional as F
from max.dtype import DType
from max.graph import DeviceRef, TensorType, TensorValue, ops
from max.nn import Module
from max.nn.norm.rms_norm import rms_norm
from max.tensor import Tensor

# The only row width the residual-join kernels take.
JOIN_HIDDEN = 8192


def _expert_norm_combine(
    rows: TensorValue,
    weight: TensorValue,
    restore: TensorValue,
    slot_expert: TensorValue,
    router_weight: TensorValue,
    eps: float,
) -> TensorValue:
    """Sums each token's routed-expert slots, each normed and weighted.

    Each slot's row is RMS-normed in float32 with no scale, multiplied by
    its expert's row of ``weight`` and rounded to bfloat16, then multiplied
    by its routing weight. The slots of a token add in order, in float32,
    so the sum matches these steps run as separate ops, bit for bit.

    A slot whose ``slot_expert`` is ``weight.shape[0]`` or more belongs to
    another device's experts: it adds zero, and its row is never read.

    Args:
        rows: The bfloat16 down-projection output rows in expert order,
            ``[T * top_k, hidden]``.
        weight: The float32 output-norm scale of each local expert,
            ``[experts, hidden]``.
        restore: The ``uint32`` row of ``rows`` that holds each slot,
            ``[T * top_k]``, as :func:`moe_create_indices` returns it.
        slot_expert: The ``int32`` local expert of each slot, ``[T * top_k]``.
        router_weight: The bfloat16 routing weights, ``[T, top_k]``.
        eps: The norm's epsilon.

    Returns:
        The float32 sum over each token's slots, ``[T, hidden]``.
    """
    return ops.custom(
        "norm.routed_rows_expert_rms_norm_finalize",
        device=rows.device,
        values=[
            rows,
            weight,
            restore,
            slot_expert,
            router_weight,
            ops.constant(eps, DType.float32, device=DeviceRef.CPU()),
        ],
        out_types=[
            TensorType(
                DType.float32,
                [router_weight.shape[0], rows.shape[1]],
                rows.device,
            )
        ],
    )[0].tensor


expert_norm_combine = F.functional(_expert_norm_combine)


class ErgoRMSNorm(Module[[Tensor], Tensor]):
    """RMSNorm with a float32 scale, applied in float32.

    The output rounds once, to the input's dtype.
    """

    def __init__(self, dim: int, eps: float) -> None:
        super().__init__()
        self.weight = Tensor.ones([dim], dtype=DType.float32)
        self.eps = eps

    def forward(self, x: Tensor) -> Tensor:
        """Returns ``x`` normalized over its last axis."""
        return rms_norm(x.cast(DType.float32), self.weight, self.eps).cast(
            x.dtype
        )


def _post_norm_gated_residual(
    branch: TensorValue,
    residual: TensorValue,
    post_weight: TensorValue,
    gate: TensorValue,
    next_weight: TensorValue | None,
    shared: TensorValue | None,
    shared_weight: TensorValue | None,
    eps: float,
) -> list[TensorValue]:
    name = "norm."
    if shared is not None:
        name += "shared_"
    name += "post_norm_gated_residual"
    stream = TensorType(DType.float32, residual.shape, device=residual.device)
    out_types = [stream]
    if next_weight is not None:
        name += "_rms_norm"
        out_types.append(
            TensorType(DType.bfloat16, residual.shape, device=residual.device)
        )
    values = [
        branch,
        *([] if shared is None else [shared]),
        residual,
        *([] if shared_weight is None else [shared_weight]),
        post_weight,
        gate,
        *([] if next_weight is None else [next_weight]),
        ops.constant(eps, DType.float32, device=DeviceRef.CPU()),
    ]
    return [
        out.tensor
        for out in ops.custom(
            name, device=residual.device, values=values, out_types=out_types
        )
    ]


_post_norm_gated_residual_op = F.functional(_post_norm_gated_residual)


@overload
def post_norm_gated_residual_rms_norm(
    branch: Tensor,
    residual: Tensor,
    post_weight: Tensor,
    gate: Tensor,
    next_weight: Tensor,
    eps: float,
    *,
    shared: Tensor | None = None,
    shared_weight: Tensor | None = None,
) -> tuple[Tensor, Tensor]: ...


@overload
def post_norm_gated_residual_rms_norm(
    branch: Tensor,
    residual: Tensor,
    post_weight: Tensor,
    gate: Tensor,
    next_weight: None,
    eps: float,
    *,
    shared: Tensor | None = None,
    shared_weight: Tensor | None = None,
) -> tuple[Tensor, None]: ...


def post_norm_gated_residual_rms_norm(
    branch: Tensor,
    residual: Tensor,
    post_weight: Tensor,
    gate: Tensor,
    next_weight: Tensor | None,
    eps: float,
    *,
    shared: Tensor | None = None,
    shared_weight: Tensor | None = None,
) -> tuple[Tensor, Tensor | None]:
    """Joins a post-normed branch to the gated stream, then norms the stream.

    One kernel runs the branch's post-norm, the residual gate and the norm
    the next branch reads, with the roundings of the unfused ops. It reads
    ``gate`` before it waits for the kernel launched before it, so that
    kernel must not write ``gate``.

    Args:
        branch: The bfloat16 branch output, ``[rows, 8192]``. With
            ``shared``, the MoE's float32 routed sum, which rounds to
            bfloat16 before the shared expert's normed output joins it.
        residual: The float32 residual stream, ``[rows, 8192]``.
        post_weight: The float32 weight of the branch's post-norm.
        gate: The float32 logits of the residual gate.
        next_weight: The float32 weight of the next norm, or ``None`` to
            skip it.
        eps: The epsilon of every norm the kernel applies.
        shared: The MoE's bfloat16 shared-expert output.
        shared_weight: The float32 weight of the shared expert's norm.

    Returns:
        The new float32 residual stream and, given ``next_weight``, the
        stream after the next norm in bfloat16.

    Raises:
        ValueError: If only one of ``shared`` and ``shared_weight`` is
            given.
        ValueError: If the rows are not 8192 wide.
        ValueError: If ``branch`` or ``shared`` is not the dtype given above.
    """
    if (shared is None) != (shared_weight is None):
        raise ValueError("shared and shared_weight go together")
    if int(residual.shape[-1]) != JOIN_HIDDEN:
        raise ValueError(
            f"the residual-join kernels take {JOIN_HIDDEN} channels, but the"
            f" hidden size is {residual.shape[-1]}"
        )
    branch_dtype = DType.bfloat16 if shared is None else DType.float32
    if branch.dtype != branch_dtype:
        raise ValueError(f"branch must be {branch_dtype}, not {branch.dtype}")
    if shared is not None and shared.dtype != DType.bfloat16:
        raise ValueError(f"shared must be {DType.bfloat16}, not {shared.dtype}")
    outs = _post_norm_gated_residual_op(
        branch,
        residual,
        post_weight,
        gate,
        next_weight,
        shared,
        shared_weight,
        eps,
    )
    mapping = residual.mapping
    stream = outs[0].rebind_mapping(mapping)
    if next_weight is None:
        return stream, None
    return stream, outs[1].rebind_mapping(mapping)
