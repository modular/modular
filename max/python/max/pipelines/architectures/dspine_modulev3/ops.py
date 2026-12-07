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
from max.graph import DeviceRef, Dim, TensorType, TensorValue, ops


def _topk_row_ids(logits: TensorValue, k: int) -> TensorValue:
    """Selects each row's top-k columns over the whole vocabulary.

    Args:
        logits: Score rows, ``[rows, n]`` float32.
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


def _bridge_norm(
    f: TensorValue, eps: float, out_dtype: DType
) -> list[TensorValue]:
    """Fuses the bridge read's RMS and normalize into one launch.

    Args:
        f: Pre-write state rows, ``[rows, hidden]`` float32.
        eps: The bridge epsilon.
        out_dtype: The normalized rows' element type.

    Returns:
        The normalized rows and the per-row FP32 RMS.
    """
    rows, hidden = f.shape
    return [
        out.tensor
        for out in ops.custom(
            "rms_normalize",
            device=f.device,
            values=[
                f,
                ops.constant(eps, DType.float32, device=DeviceRef.CPU()),
            ],
            out_types=[
                TensorType(out_dtype, [rows, hidden], f.device),
                TensorType(DType.float32, [rows, 1], f.device),
            ],
        )
    ]


bridge_norm = F.functional(_bridge_norm)


def _bridge_codes(
    projected: TensorValue, eps: float, scale: float, out_dtype: DType
) -> TensorValue:
    """Fuses the bridge code length and scale into one launch.

    Args:
        projected: Read-projection rows, ``[rows, code_size]`` float32.
        eps: The bridge epsilon.
        scale: ``sqrt(code_size)``.
        out_dtype: The code's element type.

    Returns:
        The code rows, ``[rows, code_size]`` in ``out_dtype``.
    """
    rows, code_size = projected.shape
    (codes,) = ops.custom(
        "scale_normalize",
        device=projected.device,
        values=[
            projected,
            ops.constant(eps, DType.float32, device=DeviceRef.CPU()),
            ops.constant(scale, DType.float32, device=DeviceRef.CPU()),
        ],
        out_types=[TensorType(out_dtype, [rows, code_size], projected.device)],
    )
    return codes.tensor


bridge_codes = F.functional(_bridge_codes)
