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

"""End-to-end test for the float32-RMSNorm-sandwich + RoPE fusion.

A query/key preprocess graph: a bfloat16 activation is upcast to float32,
RMS-normalized, cast back to bfloat16, then run through RoPE, either
rotate-half or the sub form x1 * cos - x2 * sin after a leading unit dim, as
the Qwen3 text encoders write it. The graph compiler fuses each into one
generated rowwise kernel: the sum of squares, then a map phase where each
element reads its partner in the other half of the row.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
from max.driver import Buffer
from max.dtype import DType
from max.engine import InferenceSession
from max.graph import DeviceRef, Graph, TensorType, ops

N, NHEADS, HEAD = 256, 6, 256
EPS = 1e-6


def _build_graph(dev: DeviceRef, form: str) -> Graph:
    half = HEAD // 2
    rope_width = HEAD if form == "rotate_half" else half
    with Graph(
        "qk_preprocess",
        input_types=[
            TensorType(DType.bfloat16, [N, NHEADS, HEAD], device=dev),
            TensorType(DType.bfloat16, [N, 1, rope_width], device=dev),  # cos
            TensorType(DType.bfloat16, [N, 1, rope_width], device=dev),  # sin
        ],
    ) as graph:
        q, cos, sin = (i.tensor for i in graph.inputs)

        # RMSNorm written "in float32": upcast -> normalize -> downcast.
        weight = ops.constant(1.0, DType.float32, dev).broadcast_to([HEAD])
        normed = ops.rms_norm(q.cast(DType.float32), weight, EPS).cast(
            DType.bfloat16
        )

        if form == "rotate_half":
            x1, x2 = ops.split(normed, [half, half], axis=-1)
            rotated = ops.concat([-x2, x1], axis=-1)
            cos_b = cos.broadcast_to([N, NHEADS, HEAD])
            sin_b = sin.broadcast_to([N, NHEADS, HEAD])
            graph.output(normed * cos_b + rotated * sin_b)
        else:
            # The sub form, after a leading unit dim.
            normed = normed.reshape([1, N, NHEADS, HEAD])
            x1, x2 = ops.split(normed, [half, half], axis=-1)
            cos_b = cos.reshape([1, N, 1, half]).broadcast_to(
                [1, N, NHEADS, half]
            )
            sin_b = sin.reshape([1, N, 1, half]).broadcast_to(
                [1, N, NHEADS, half]
            )
            graph.output(
                ops.concat(
                    [x1 * cos_b - x2 * sin_b, x2 * cos_b + x1 * sin_b], axis=-1
                )
            )

    return graph


def _torch_ref(
    q: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, form: str
) -> torch.Tensor:
    q_f32 = q.float()
    normed = q_f32 * torch.rsqrt(q_f32.pow(2).mean(-1, keepdim=True) + EPS)
    n = normed.to(torch.bfloat16)
    half = n.shape[-1] // 2
    x1, x2 = n[..., :half], n[..., half:]
    if form == "rotate_half":
        rotated = torch.cat([-x2, x1], dim=-1)
        return n * cos + rotated * sin
    out = torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)
    return out.unsqueeze(0)


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    a = a.astype(np.float32).ravel()
    b = b.astype(np.float32).ravel()
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


@pytest.mark.parametrize("form", ["rotate_half", "sub_form"])
def test_rms_norm_rope_fusion(session: InferenceSession, form: str) -> None:
    dev = DeviceRef.from_device(session.devices[0])
    model = session.load(_build_graph(dev, form))

    # 1. One generated kernel computes the norm and the rotation.
    rowwise = [s for s in model.kernel_summaries if "Rowwise(" in s]
    assert len(rowwise) == 1, model.kernel_summaries
    assert "mo.concat" in rowwise[0], rowwise[0]

    # 2. It matches the unfused reference.
    torch.manual_seed(0)
    q = torch.randn(N, NHEADS, HEAD, dtype=torch.bfloat16)
    rope_width = HEAD if form == "rotate_half" else HEAD // 2
    cos = torch.randn(N, 1, rope_width, dtype=torch.bfloat16)
    sin = torch.randn(N, 1, rope_width, dtype=torch.bfloat16)

    out = model(
        Buffer.from_dlpack(q).to(model.input_devices[0]),
        Buffer.from_dlpack(cos).to(model.input_devices[1]),
        Buffer.from_dlpack(sin).to(model.input_devices[2]),
    )[0]

    # bfloat16 buffers can't go through ``Buffer.to_numpy`` (numpy has no
    # bfloat16); read back via DLPack into torch and upcast on host instead.
    max_np = torch.from_dlpack(out).to("cpu").to(torch.float32).numpy()
    ref_np = _torch_ref(q, cos, sin, form).float().numpy()

    cos_sim = _cosine(max_np, ref_np)
    assert cos_sim > 0.999, f"cosine similarity too low: {cos_sim}"
