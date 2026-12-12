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
"""Ergo attention layer."""

from __future__ import annotations

from max import functional as F
from max.driver import CPU
from max.dtype import DType
from max.nn import Module
from max.nn.attention_mask import MHAMaskVariant
from max.nn.common_layers.kv_cache import PagedCacheValues
from max.nn.common_layers.linear import RowParallelLinear
from max.nn.common_layers.mesh_axis import TP
from max.nn.kernels import (
    flash_attention_ragged,
    rope_split_store_ragged,
    store_k_cache_ragged,
    store_v_cache_ragged,
)
from max.nn.kv_cache import KVCacheParams
from max.tensor import Tensor
from max.tensor.sharding import DeviceMesh, NamedMapping

from .norm import ErgoRMSNorm


class FusedQKVWeight(Module[[], None]):
    """The checkpoint's fused ``[q | k | v]`` projection weight.

    It stays on the host, so no device holds the whole fused weight. Its rows
    are all query heads, then all key heads, then all value heads, so an even
    row split would not give each device its own heads. :meth:`sharded`
    regroups the rows per device before the split.
    """

    def __init__(self, q_dim: int, kv_dim: int, hidden_size: int) -> None:
        super().__init__()
        self.q_dim = q_dim
        self.kv_dim = kv_dim
        self.weight = Tensor.zeros(
            [q_dim + 2 * kv_dim, hidden_size],
            dtype=DType.bfloat16,
            device=CPU(),
        )

    def sharded(self, mesh: DeviceMesh) -> Tensor:
        """Returns the weight with each device holding its own heads' rows.

        Each device's rows are its ``[q | k | v]`` heads, in that order. The
        regrouping depends on the weight alone, so the graph compiler runs it
        once, at model init.
        """
        n = mesh.num_devices
        hidden = self.weight.shape[1]
        q, k, v = self.weight.split(
            [self.q_dim, self.kv_dim, self.kv_dim], axis=0
        )
        regrouped = F.concat(
            [t.reshape((n, -1, hidden)) for t in (q, k, v)], axis=1
        ).reshape((-1, hidden))
        return regrouped.to(NamedMapping(mesh, (TP, None)))


class ErgoAttention(Module[..., Tensor]):
    """GQA attention with per-head Q/K RMSNorm.

    Sliding layers attend to the last ``sliding_window`` keys and rotate Q
    and K with interleaved RoPE. Full layers attend causally to every key
    and have no positional encoding.

    Heads are sharded over the mesh's ``tp`` axis; ``wo`` returns a partial
    sum per device.

    Args:
        num_attention_heads: Query heads.
        num_key_value_heads: KV heads.
        hidden_size: Model width.
        kv_params: The cache leaf this layer addresses.
        is_sliding: Whether this is a sliding-window RoPE layer.
        sliding_window: Keys a sliding-layer query attends to, its own
            included.
        rms_norm_eps: Epsilon of the Q/K norms.
    """

    def __init__(
        self,
        *,
        num_attention_heads: int,
        num_key_value_heads: int,
        hidden_size: int,
        kv_params: KVCacheParams,
        is_sliding: bool,
        sliding_window: int,
        rms_norm_eps: float,
    ) -> None:
        super().__init__()
        self.n_heads = num_attention_heads
        self.n_kv_heads = num_key_value_heads
        self.head_dim = kv_params.head_dim
        self.kv_params = kv_params
        self.is_sliding = is_sliding
        self.sliding_window = sliding_window
        self.scale = self.head_dim**-0.5

        q_dim = self.n_heads * self.head_dim
        kv_dim = self.n_kv_heads * self.head_dim
        self.wqkv = FusedQKVWeight(q_dim, kv_dim, hidden_size)
        self.q_norm = ErgoRMSNorm(self.head_dim, rms_norm_eps)
        self.k_norm = ErgoRMSNorm(self.head_dim, rms_norm_eps)
        self.wo = RowParallelLinear(q_dim, hidden_size, bias=False)

    def forward(
        self,
        x: Tensor,
        wqkv: Tensor,
        layer_idx: Tensor,
        kv_collection: PagedCacheValues,
        freqs_cis: Tensor,
        input_row_offsets: Tensor,
    ) -> Tensor:
        """Runs attention and returns this device's partial ``wo`` sum.

        Args:
            x: Normalized hidden states, ``[total_seq_len, hidden_size]``.
            wqkv: :meth:`FusedQKVWeight.sharded` of this layer's ``wqkv``.
            layer_idx: The layer's index within its cache leaf, a CPU
                ``uint32`` scalar.
            kv_collection: The cache leaf this layer addresses.
            freqs_cis: The float32 RoPE table, read by sliding layers only.
            input_row_offsets: Ragged row offsets.

        Returns:
            The attention output, ``[total_seq_len, hidden_size]``.
        """
        tokens = x.shape[0]
        n = wqkv.mesh.num_devices
        head_dim = self.head_dim
        widths = [
            self.n_heads * head_dim // n,
            self.n_kv_heads * head_dim // n,
            self.n_kv_heads * head_dim // n,
        ]
        # Explicit leading dims, no -1: a sharded axis then maps by the
        # elements before it, so each device's columns stay its own block.
        q, k, v = (
            (x @ wqkv.T).reshape((tokens, n, sum(widths))).split(widths, axis=2)
        )
        q = self.q_norm(q.reshape((tokens, self.n_heads, head_dim)))
        k = self.k_norm(k.reshape((tokens, self.n_kv_heads, head_dim)))

        if self.is_sliding:
            qkv = F.concat(
                [q.reshape((tokens, n, -1)), k.reshape((tokens, n, -1)), v],
                axis=2,
            ).reshape((tokens, -1))
            # The kernel runs per device with no sharding rule: its output
            # keeps the heads' placement. A float32 table makes it rotate in
            # float32 and round once, as the reference does.
            xq = rope_split_store_ragged(
                kv_params=self.kv_params,
                qkv=qkv,
                input_row_offsets=input_row_offsets,
                freqs_cis=freqs_cis,
                kv_collection=kv_collection,
                layer_idx=layer_idx,
                n_heads=self.n_heads // n,
                interleaved=True,
                q_out_dtype=self.kv_params.dtype,
            ).rebind_mapping(qkv.mapping)
            xq = xq.reshape((-1, self.n_heads, head_dim))
            mask_variant = MHAMaskVariant.SLIDING_WINDOW_CAUSAL_MASK
            local_window_size = self.sliding_window
        else:
            store_k_cache_ragged(kv_collection, k, input_row_offsets, layer_idx)
            store_v_cache_ragged(
                kv_collection,
                v.reshape((-1, self.n_kv_heads, head_dim)),
                input_row_offsets,
                layer_idx,
            )
            xq = q.cast(self.kv_params.dtype)
            mask_variant = MHAMaskVariant.CAUSAL_MASK
            local_window_size = -1

        attn = flash_attention_ragged(
            self.kv_params,
            input=xq,
            kv_collection=kv_collection,
            layer_idx=layer_idx,
            input_row_offsets=input_row_offsets,
            mask_variant=mask_variant,
            scale=self.scale,
            local_window_size=local_window_size,
            output_dtype=x.dtype,
        ).rebind_mapping(xq.mapping)
        return self.wo(attn.reshape((-1, self.n_heads * head_dim)))
