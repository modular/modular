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
"""One GLM-5.3-Flash ModuleV3 KDA layer and its pools, for the layer tests.

Every projection gets exactly representable operands, so the row count a
matmul sees cannot change its result. ``o_proj`` reads the recurrence's
non-dyadic outputs, so a readout is compared to a tolerance wherever two arms
give its GEMM different row counts.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from max.dtype import DType
from max.graph import DeviceRef
from max.nn.kv_cache import MLAKVCacheParams, MultiKVCacheParams
from max.pipelines.architectures.glm5_next.model_config import (
    Glm5NextConfig,
)
from max.pipelines.architectures.glm5_next.state_cache import (
    VERIFY_RING_LEAF_ID,
    state_regions,
    with_verify_ring,
)
from max.tensor import Tensor

HIDDEN = 256
HEAD_DIM = 128
KERNEL = 4
POOL_ROWS = 6


def ring_row_shape(heads: int, ring_len: int) -> tuple[int, ...]:
    """Returns one request's row of the verify ring of a ``heads`` layer."""
    regions = with_verify_ring(
        state_regions(
            num_kda_layers=1,
            num_heads=heads,
            head_dim=HEAD_DIM,
            conv_kernel_dim=KERNEL,
            num_sparse_layers=1,
            index_kpool=4,
            index_head_dim=128,
            dtype=DType.float32,
            num_devices=1,
        ),
        ring_len,
    )
    (ring,) = (r for r in regions if r.leaf_id == VERIFY_RING_LEAF_ID)
    return ring.row_shape


def _sparse(
    rng: np.random.Generator, out_dim: int, in_dim: int, scale: float
) -> np.ndarray:
    """Returns a weight with four entries of ``+-scale`` per output row."""
    weight = np.zeros((out_dim, in_dim), dtype=np.float32)
    for row in range(out_dim):
        cols = rng.choice(in_dim, size=4, replace=False)
        weight[row, cols] = rng.choice([-scale, scale], size=4)
    return weight


def layer_weights(heads: int) -> dict[str, np.ndarray]:
    """Returns the weights of a module whose ``layer`` is the KDA layer."""
    rng = np.random.default_rng(29)
    qkv_dim = heads * HEAD_DIM

    def conv() -> np.ndarray:
        # The checkpoint's depthwise `[channels, 1, kernel]`.
        return (
            (rng.integers(-4, 5, size=(qkv_dim, KERNEL)) / 8)
            .astype(np.float32)
            .reshape(qkv_dim, 1, KERNEL)
        )

    weights = {
        "q_proj.weight": _sparse(rng, qkv_dim, HIDDEN, 0.5),
        "k_proj.weight": _sparse(rng, qkv_dim, HIDDEN, 0.5),
        "v_proj.weight": _sparse(rng, qkv_dim, HIDDEN, 0.5),
        "q_conv1d": conv(),
        "k_conv1d": conv(),
        "v_conv1d": conv(),
        "f_a_proj.weight": _sparse(rng, HEAD_DIM, HIDDEN, 0.25),
        "f_b_proj.weight": _sparse(rng, qkv_dim, HEAD_DIM, 0.25),
        "dt_bias": (rng.integers(-8, 9, size=qkv_dim) / 16).astype(np.float32),
        "A_log": (rng.integers(-4, 5, size=heads) / 8).astype(np.float32),
        "b_proj.weight": _sparse(rng, heads, HIDDEN, 0.5),
        "g_a_proj.weight": _sparse(rng, HEAD_DIM, HIDDEN, 0.25),
        "g_b_proj.weight": _sparse(rng, qkv_dim, HEAD_DIM, 0.25),
        "o_norm.weight": np.ones(HEAD_DIM, dtype=np.float32),
        "o_proj.weight": _sparse(rng, HIDDEN, qkv_dim, 0.5),
    }
    return {f"layer.{name}": value for name, value in weights.items()}


def layer_config(heads: int) -> Glm5NextConfig:
    """Returns a one-layer config whose KDA layer runs ``heads`` heads."""
    devices = [DeviceRef.GPU()]
    leaf = MLAKVCacheParams(
        dtype=DType.bfloat16,
        head_dim=576,
        num_layers=1,
        page_size=128,
        devices=devices,
        num_q_heads=8,
    )
    return Glm5NextConfig(
        dtype=DType.float32,
        kv_params=MultiKVCacheParams.from_params(
            {"mla": leaf, "indexer": leaf}
        ),
        devices=devices,
        max_seq_len=1024,
        hidden_size=HIDDEN,
        num_hidden_layers=1,
        qk_rope_head_dim=0,
        rms_norm_eps=1e-5,
        linear_num_heads=heads,
        linear_head_dim=HEAD_DIM,
        linear_conv_kernel_dim=KERNEL,
        linear_lower_bound=-5.0,
        linear_conv_dtype=DType.float32,
    )


def layer_pools(heads: int) -> dict[str, np.ndarray]:
    """Returns ``POOL_ROWS`` rows of the conv and recurrent pools."""
    rng = np.random.default_rng(13)
    conv = rng.integers(
        -2, 3, size=(POOL_ROWS, 3 * heads * HEAD_DIM, KERNEL - 1)
    )
    recurrent = rng.standard_normal((POOL_ROWS, heads, HEAD_DIM, HEAD_DIM))
    return {
        "conv": conv.astype(np.float32),
        "recurrent": (0.1 * recurrent).astype(np.float32),
    }


def row_offsets(lengths: list[int]) -> np.ndarray:
    """Returns the ``[batch + 1]`` uint32 offsets of rows of ``lengths``."""
    return np.concatenate([[0], np.cumsum(lengths)]).astype(np.uint32)


def graph_value(value: Tensor) -> Any:
    """Returns a one-device tensor's graph value."""
    (value_on_device,) = value.graph_values
    return value_on_device
