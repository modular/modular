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
"""Ergo's float32 RMSNorm, and the routed experts' normed combine."""

from __future__ import annotations

from max import functional as F
from max.dtype import DType
from max.graph import DeviceRef, TensorType, TensorValue, ops
from max.nn import Module
from max.nn.norm.rms_norm import rms_norm
from max.tensor import Tensor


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
