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
"""Graph-op wrappers for the DSpine draft head's selection and refinement."""

from __future__ import annotations

from max import functional as F
from max.dtype import DType
from max.graph import Dim, TensorType, TensorValue, ops


def _topk_row_ids(logits: TensorValue, k: int) -> TensorValue:
    """Selects each row's top-k columns over the whole vocabulary.

    Args:
        logits: Score rows, ``[rows, n]`` float32 or bfloat16.
        k: Picks per row.

    Returns:
        Int64 ids of shape ``[rows, k]``, descending score, ties to the
        lower id.
    """
    rows = logits.shape[0]
    (ids,) = ops.custom(
        "reduction.top_k.row_ids",
        device=logits.device,
        values=[logits],
        out_types=[TensorType(DType.int64, [rows, Dim(k)], logits.device)],
        parameters={"k": k},
    )
    return ids.tensor


topk_row_ids = F.functional(_topk_row_ids)


def _batched_dot(a: TensorValue, b: TensorValue) -> TensorValue:
    """Computes one fp32 batched product per launch.

    Args:
        a: ``[batch, m, k]`` float32.
        b: ``[batch, n, k]`` float32, the transposed operand in its
            natural layout.

    Returns:
        The ``[batch, m, n]`` float32 product ``a @ b.transpose``.
    """
    if len(a.shape) != 3 or len(b.shape) != 3:
        raise ValueError(
            f"batched_dot takes rank-3 operands, got {len(a.shape)}"
        )
    batch, m, _ = a.shape
    n = b.shape[1]
    if a.shape[2] != b.shape[2]:
        raise ValueError(
            f"batched_dot contraction mismatch: {a.shape} @ {b.shape}"
        )
    (out,) = ops.custom(
        "batched_dot_fp32",
        device=a.device,
        values=[a, b],
        out_types=[TensorType(DType.float32, [batch, m, n], a.device)],
    )
    return out.tensor


batched_dot = F.functional(_batched_dot)
