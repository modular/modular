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
"""The MTP draft's bf16 routed-expert grouped matmul.

The draft runs a handful of rows over its local experts, where the
production grouped matmul leaves most SMs idle. The
``glm53.draft_moe.grouped_matmul`` op streams the experts' weights over
every SM and hands larger estimates to the production kernel. Only the
closed-source kernel packages register it.
"""

from __future__ import annotations

from max import functional as F
from max.dtype import DType
from max.graph import BufferType, Graph, TensorType, TensorValue, ops
from max.nn._graph_ops import _is_sm10x_gpu
from max.tensor import Tensor
from max.tensor.realization_context import ensure_context

_OP = "glm53.draft_moe.grouped_matmul"
# The op's limits and scratch size; the Mojo module's are the source. The
# scratch holds four counters and two workspace slots of 128 x 16 fp32 for
# each of up to 256 CTAs.
_GROUPS_MAX = 96
_SCRATCH_WORDS = 4 * 256 + 2 * 256 * 128 * 16


def draft_grouped_matmul_applies(weight: object, expert_ids: Tensor) -> bool:
    """Reports whether the op takes ``weight`` over ``expert_ids``'s groups.

    It needs bf16 ``[E, N, K]`` weights with N a multiple of 128 and K of 64,
    at most 96 groups, an SM100 GPU and the op registered.
    """
    if type(weight) is not Tensor or weight.dtype != DType.bfloat16:
        return False
    _, n, k = (int(d) for d in weight.shape)
    if n % 128 or k % 64 or int(expert_ids.shape[0]) > _GROUPS_MAX:
        return False
    if not _is_sm10x_gpu():
        return False
    with ensure_context():
        return _OP in Graph.current._kernel_library


def _draft_grouped_matmul(
    x: TensorValue,
    weight: TensorValue,
    expert_start: TensorValue,
    expert_ids: TensorValue,
    usage_stats: TensorValue,
    estimated_rows: TensorValue,
) -> TensorValue:
    """``x[rows of g] @ weight[expert_ids[g]].T`` for each group ``g``.

    Args:
        x: The bf16 rows in group order, ``[M, K]``.
        weight: The bf16 expert weights, ``[E, N, K]``.
        expert_start: The uint32 first row of each group, ``[G + 1]``.
        expert_ids: The int32 expert of each group, ``[G]``.
        usage_stats: The uint32 largest group's rows and groups, ``[2]``.
        estimated_rows: The uint32 host scalar estimate of the routed rows.

    Returns:
        The bf16 product, ``[M, N]``; zeros in a group whose expert id is
        negative, as the production grouped matmul gives; rows past
        ``expert_start[-1]`` hold anything.
    """
    # The counters persist across executions: one buffer per call site,
    # zeroed once at load. Each launch leaves them zero.
    scratch = ops.buffer_create(
        BufferType(DType.uint32, shape=[_SCRATCH_WORDS], device=x.device),
        init_value=0,
    )
    return ops.inplace_custom(
        _OP,
        device=x.device,
        values=[
            x,
            weight,
            expert_start,
            expert_ids,
            usage_stats.to(x.device),
            scratch,
            estimated_rows,
        ],
        out_types=[
            TensorType(DType.bfloat16, [x.shape[0], weight.shape[1]], x.device)
        ],
    )[0].tensor


draft_grouped_matmul = F.functional(_draft_grouped_matmul)
