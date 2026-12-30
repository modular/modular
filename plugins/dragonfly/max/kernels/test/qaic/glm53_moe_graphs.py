# ===----------------------------------------------------------------------=== #
# Copyright (c) 2026, Modular Inc. All rights reserved.
#
# Licensed under the MAX License:
# https://modular.com/legal/max-license
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ===----------------------------------------------------------------------=== #
"""Graph builders for `moe.glm53.decode` and the separate ops it
replaces, shared by `test_glm53_moe_graph.py` and
`test_glm53_moe_graph_bench.py`.

`separate` is the path `layers/moe.py` builds for one device: router logits,
sigmoid, biased top-k, weights, `moe.create.indices`, gather, the three
MXFP4 grouped matmuls around the clamped SwiGLU, un-permute and
`moe.combine`, the MXFP8 shared expert, the sum. `fused` is the op.
"""

from __future__ import annotations

import glm53_moe_golden as moe
import numpy as np
from max.dtype import DType
from max.graph import DeviceRef, TensorType, TensorValue, ops
from max.nn._graph_ops import moe_create_indices

NAMES = [
    "x",
    "gate_weight",
    "bias",
    "shared_gate",
    "shared_up",
    "shared_down",
    "experts_gate",
    "experts_up",
    "experts_down",
]


def dtype_of(array: np.ndarray) -> DType:
    return {
        np.float16: DType.float16,
        np.float32: DType.float32,
        np.uint8: DType.uint8,
    }[array.dtype.type]


def _placeholder(dev: DeviceRef) -> TensorValue:
    """The never-read `b_scale` operand of the packed matmul ops."""
    return ops.constant(
        np.zeros((1, 1), np.uint8), DType.uint8, DeviceRef.CPU()
    ).to(dev)


def _swiglu(gate: TensorValue, up: TensorValue) -> TensorValue:
    """`layers/mlp.py`'s `clamped_swiglu` on fp32 halves, back to fp16."""
    limit = moe.SWIGLU_LIMIT
    g = ops.min(
        gate.cast(DType.float32),
        ops.constant(limit, DType.float32, gate.device),
    )
    u = ops.min(
        ops.max(
            up.cast(DType.float32),
            ops.constant(-limit, DType.float32, up.device),
        ),
        ops.constant(limit, DType.float32, up.device),
    )
    return (ops.silu(g) * u).cast(DType.float16)


def separate(values: list[TensorValue], dev: DeviceRef) -> TensorValue:
    """`layers/moe.py`'s separate path for one device; `values` in
    `NAMES` order."""
    x, gate_weight, bias, s_gate, s_up, s_down, e_gate, e_up, e_down = values
    tokens = x.shape[0]
    logits = ops.custom(
        "moe.glm53.router.matmul_f32",
        device=dev,
        values=[x.cast(DType.float32), gate_weight.cast(DType.float32)],
        out_types=[TensorType(DType.float32, [tokens, moe.EXPERTS], dev)],
    )[0].tensor
    scores = ops.sigmoid(logits)
    _, topk_idx = ops.top_k(scores + bias, k=moe.TOP_K, axis=-1)
    picked = ops.gather_nd(
        scores, ops.unsqueeze(ops.cast(topk_idx, DType.int32), -1), batch_dims=1
    )
    weight = (picked / ops.sum(picked, axis=-1) * moe.ROUTED_SCALING).cast(
        DType.float16
    )
    order, starts, restore, ids, usage = moe_create_indices(
        ops.cast(ops.reshape(topk_idx, [-1]), DType.int32), moe.EXPERTS
    )
    permuted = ops.gather(
        x, ops.cast(ops.floor_div(order, moe.TOP_K), DType.int32), axis=0
    )

    def grouped(a: TensorValue, w: TensorValue, n: int) -> TensorValue:
        return ops.custom(
            "matmul.grouped.ragged.mxfp4",
            device=dev,
            values=[a, w, _placeholder(dev), starts, ids, usage],
            out_types=[TensorType(DType.float16, [a.shape[0], n], dev)],
            parameters={"format": 0},
        )[0].tensor

    def linear(a: TensorValue, w: TensorValue, n: int) -> TensorValue:
        return ops.custom(
            "matmul.mxfp8",
            device=dev,
            values=[a, w, _placeholder(dev)],
            out_types=[TensorType(DType.float16, [a.shape[0], n], dev)],
            parameters={"format": 0},
        )[0].tensor

    act = _swiglu(
        grouped(permuted, e_gate, moe.MOE_DIM),
        grouped(permuted, e_up, moe.MOE_DIM),
    )
    down = grouped(act, e_down, moe.HIDDEN)
    expert_out = ops.gather(down, restore, axis=0).reshape(
        [tokens, moe.TOP_K, moe.HIDDEN]
    )
    routed = ops.custom(
        "moe.combine",
        device=dev,
        values=[expert_out, weight],
        out_types=[TensorType(DType.float16, [tokens, moe.HIDDEN], dev)],
    )[0].tensor
    shared_act = _swiglu(
        linear(x, s_gate, moe.SHARED_DIM), linear(x, s_up, moe.SHARED_DIM)
    )
    return routed + linear(shared_act, s_down, moe.HIDDEN)


def fused(values: list[TensorValue], dev: DeviceRef) -> TensorValue:
    """The fused op on `values` in `NAMES` order."""
    x = values[0]
    return ops.custom(
        "moe.glm53.decode",
        device=dev,
        values=values,
        out_types=[TensorType(DType.float16, x.shape, dev)],
        parameters={
            "top_k": moe.TOP_K,
            "shared_dim": moe.SHARED_DIM,
            "moe_dim": moe.MOE_DIM,
            "swiglu_limit": moe.SWIGLU_LIMIT,
            "routed_scaling_factor": moe.ROUTED_SCALING,
        },
    )[0].tensor
