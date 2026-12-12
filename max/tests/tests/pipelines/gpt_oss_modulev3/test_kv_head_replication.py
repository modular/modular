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
"""ModuleV3 gpt-oss attention over more devices than KV heads."""

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager, nullcontext
from types import SimpleNamespace
from unittest.mock import NonCallableMock

import numpy as np
from max import functional as F
from max.driver import CPU
from max.dtype import DType
from max.graph import DeviceRef
from max.nn.attention_mask import MHAMaskVariant
from max.nn.kv_cache import MHAKVCacheParams
from max.pipelines.architectures.gpt_oss_modulev3.layers.attention import (
    GptOssAttention,
)
from max.pipelines.architectures.gpt_oss_modulev3.model_config import (
    GptOssConfig,
)
from max.pipelines.lib import KVCacheConfig
from max.tensor import Tensor, default_device, default_dtype
from max.tensor.realization_context import ensure_context
from max.tensor.sharding import DeviceMesh

N_DEVICES = 4
N_HEADS = 8
KV_HEADS = 2
HEAD_DIM = 4
HIDDEN = 8
Q_ROWS = N_HEADS // N_DEVICES * HEAD_DIM
KV_ROWS = KV_HEADS * HEAD_DIM


def _kv_params() -> MHAKVCacheParams:
    params = GptOssConfig.construct_kv_params(
        SimpleNamespace(
            num_hidden_layers=2,
            layer_types=["sliding_attention", "full_attention"],
            sliding_window=4,
            num_key_value_heads=KV_HEADS,
            head_dim=HEAD_DIM,
        ),
        NonCallableMock(
            model=SimpleNamespace(data_parallel_degree=1), speculative=None
        ),
        [DeviceRef.GPU(i) for i in range(N_DEVICES)],
        KVCacheConfig(),
        DType.float32,
    )
    leaf = params.children["full_attention"]
    assert isinstance(leaf, MHAKVCacheParams)
    return leaf


@contextmanager
def _attention(*, lazy: bool) -> Generator[GptOssAttention]:
    """Builds the layer on a CPU mesh; lazy reads shapes without running."""
    mesh = DeviceMesh((CPU(),) * N_DEVICES, (N_DEVICES,), ("tp",))
    with (
        F.lazy() if lazy else nullcontext(),
        default_dtype(DType.float32),
        default_device(mesh),
        ensure_context(),
    ):
        yield GptOssAttention(
            rope=NonCallableMock(),
            num_attention_heads=N_HEADS,
            num_key_value_heads=KV_HEADS,
            hidden_size=HIDDEN,
            kv_params=_kv_params(),
            layer_idx=0,
            mask_variant=MHAMaskVariant.CAUSAL_MASK,
            has_bias=True,
        )


def _shapes(values: tuple[Tensor, ...]) -> list[tuple[int, ...]]:
    return [tuple(int(d) for d in v.shape) for v in values]


def test_each_device_holds_one_whole_kv_head() -> None:
    """The K and V projections stay on the host as stored, and the fused
    weight and bias give each device one head of each."""
    with _attention(lazy=True) as attention:
        assert attention.kv_repeats == N_DEVICES // KV_HEADS
        for proj in (attention.k_proj, attention.v_proj):
            assert _shapes((proj.weight,)) == [(KV_ROWS, HIDDEN)]
            assert proj.weight.mesh.num_devices == 1
            assert isinstance(proj.bias, Tensor)
            assert _shapes((proj.bias,)) == [(KV_ROWS,)]
            assert proj.bias.mesh.num_devices == 1
        assert (
            _shapes(attention.wqkv.local_shards)
            == [(Q_ROWS + 2 * HEAD_DIM, HIDDEN)] * N_DEVICES
        )
        bias = attention.wqkv_bias
        assert bias is not None
        assert (
            _shapes(bias.local_shards) == [(Q_ROWS + 2 * HEAD_DIM,)] * N_DEVICES
        )


def test_device_groups_hold_kv_heads_in_order() -> None:
    """Devices 0 and 1 hold KV head 0, and devices 2 and 3 hold KV head 1."""
    k_weight = np.arange(KV_ROWS * HIDDEN, dtype=np.float32).reshape(
        KV_ROWS, HIDDEN
    )
    v_weight = -k_weight
    k_bias = np.arange(KV_ROWS, dtype=np.float32)
    v_bias = 100 + k_bias
    with _attention(lazy=False) as attention:
        with default_device(CPU()):
            attention.k_proj.weight = Tensor(k_weight)
            attention.v_proj.weight = Tensor(v_weight)
            attention.k_proj.bias = Tensor(k_bias)
            attention.v_proj.bias = Tensor(v_bias)
        wqkv_bias = attention.wqkv_bias
        assert wqkv_bias is not None
        shards = list(
            zip(
                attention.wqkv.local_shards,
                wqkv_bias.local_shards,
                strict=True,
            )
        )
        kv_repeats = attention.kv_repeats
    # The shards realize when the context closes.
    k_rows = slice(Q_ROWS, Q_ROWS + HEAD_DIM)
    v_rows = slice(Q_ROWS + HEAD_DIM, Q_ROWS + 2 * HEAD_DIM)
    for device, (weight, bias) in enumerate(shards):
        head = device // kv_repeats
        rows = slice(head * HEAD_DIM, (head + 1) * HEAD_DIM)
        w, b = weight.to_numpy(), bias.to_numpy()
        np.testing.assert_array_equal(w[k_rows], k_weight[rows])
        np.testing.assert_array_equal(w[v_rows], v_weight[rows])
        np.testing.assert_array_equal(b[k_rows], k_bias[rows])
        np.testing.assert_array_equal(b[v_rows], v_bias[rows])
