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

"""GptOss Attention Layer."""

from __future__ import annotations

import math

from max import functional as F
from max.driver import CPU
from max.dtype import DType
from max.nn import Linear, Module
from max.nn.attention_mask import MHAMaskVariant
from max.nn.common_layers.kv_cache import PagedCacheValues
from max.nn.common_layers.linear import ColumnParallelLinear
from max.nn.common_layers.mesh_axis import TP
from max.nn.common_layers.rotary_embedding import (
    YarnRotaryEmbedding,
)
from max.nn.kernels import flash_attention_ragged, rope_split_store_ragged
from max.nn.kv_cache import KVCacheParams
from max.tensor import Tensor, default_device
from max.tensor.sharding import DeviceMapping, NamedMapping


class GptOssAttention(Module[..., Tensor]):
    """Implementation of the distributed attention layer for the GptOss text model.

    Depending on the layer type, the attention layer can be either a full attention
    layer or a sliding window attention layer. This layer generates the attention mask
    based on the layer type.

    This layer also supports sink attention, which is a technique to improve the
    attention mechanism by adding an extra logit column that acts as an attention
    sink.

    Under tensor parallelism each device holds a slice of the heads: the Q/K/V
    projections and the sinks split by head, and the output projection splits
    its input columns. The output is replicated.

    With more devices than KV heads, each KV head is repeated across a group
    of devices, so every device holds one whole KV head.
    """

    def __init__(
        self,
        *,
        rope: YarnRotaryEmbedding,
        num_attention_heads: int,
        num_key_value_heads: int,
        hidden_size: int,
        kv_params: KVCacheParams,
        layer_idx: int,
        mask_variant: MHAMaskVariant,
        scale: float | None = None,
        has_bias: bool = False,
        local_window_size: int = 1024,
    ) -> None:
        """Initializes the attention layer.

        Args:
            rope: Rotary embedding used for all attention layers (full + sliding window).
            num_attention_heads: The number of attention heads.
            num_key_value_heads: The number of key/value heads.
            hidden_size: The dimension of the hidden states.
            kv_params: KV Cache Params, including the number of kv heads, the
                head dim, and data type.
            layer_idx: Index of this layer within its KV group (not the
                global decoder index).
            linear_cls: Linear class to use for the outputs dense layer.
            scale: Value used to scale the results of the attention output.
            has_bias: Whether to use an attention bias. Defaults to False.
            qk_norm_eps: Value to use for numerical stability. Defaults to 1e-6.
            local_window_size: The number of tokens a sliding layer attends
                over.
            mask_variant: Which attention mask this layer applies.
        """
        super().__init__()
        self.rope = rope
        self.n_heads = num_attention_heads
        self.hidden_size = hidden_size
        self.layer_idx = layer_idx
        self.kv_params = kv_params
        self.has_bias = has_bias
        self.scale = (
            scale
            if scale is not None
            else math.sqrt(1.0 / self.kv_params.head_dim)
        )
        self.local_window_size = local_window_size
        self.mask_variant = mask_variant

        # Initialize sinks parameter for each attention head
        sinks = Tensor.zeros([num_attention_heads])
        self.sinks = sinks.to(NamedMapping(sinks.mesh, (TP,)))

        self.head_dim = self.kv_params.head_dim
        self.num_key_value_heads = num_key_value_heads
        self.q_weight_dim = self.head_dim * num_attention_heads
        self.kv_weight_dim = self.head_dim * num_key_value_heads
        self.kv_repeats = max(
            kv_params.tensor_parallel_degree // num_key_value_heads, 1
        )

        self.q_proj = ColumnParallelLinear(
            in_dim=hidden_size,
            out_dim=self.q_weight_dim,
            bias=self.has_bias,
        )
        self.k_proj = self._kv_proj(hidden_size)
        self.v_proj = self._kv_proj(hidden_size)

        # Only the weight is row-parallel; the bias stays replicated.
        self.o_proj = Linear(
            in_dim=self.q_weight_dim,
            out_dim=hidden_size,
            bias=self.has_bias,
        )
        self.o_proj.weight = self.o_proj.weight.to(
            NamedMapping(self.o_proj.weight.mesh, (None, TP))
        )

    def _kv_proj(self, hidden_size: int) -> Linear:
        if self.kv_repeats == 1:
            return ColumnParallelLinear(
                in_dim=hidden_size,
                out_dim=self.kv_weight_dim,
                bias=self.has_bias,
            )
        # A split would cut a head, so the weight stays on the host as stored
        # and the graph repeats each head once per device in its group.
        with default_device(CPU()):
            return Linear(
                in_dim=hidden_size,
                out_dim=self.kv_weight_dim,
                bias=self.has_bias,
            )

    def _kv_tensor(self, rows: Tensor) -> Tensor:
        """Returns a K or V weight or bias, each device holding whole heads."""
        if self.kv_repeats == 1:
            return rows
        rest = [int(dim) for dim in rows.shape[1:]]
        width = self.head_dim * math.prod(rest)
        n_kv = self.num_key_value_heads
        repeated = F.broadcast_to(
            rows.reshape([n_kv, 1, width]), [n_kv, self.kv_repeats, width]
        ).reshape([-1, *rest])
        mesh = self.q_proj.weight.mesh
        return repeated.to(NamedMapping(mesh, (TP, *([None] * len(rest)))))

    @property
    def wqkv(self) -> Tensor:
        """The concatenation of q, k, and v weight vectors."""
        return F.concat(
            [
                self.q_proj.weight,
                self._kv_tensor(self.k_proj.weight),
                self._kv_tensor(self.v_proj.weight),
            ],
            axis=0,
        )

    @property
    def wqkv_bias(self) -> Tensor | None:
        """The concatenation of q, k, and v bias weight vectors."""
        if not self.has_bias:
            return None

        bq, bk, bv = self.q_proj.bias, self.k_proj.bias, self.v_proj.bias
        if not (
            isinstance(bq, Tensor)
            and isinstance(bk, Tensor)
            and isinstance(bv, Tensor)
        ):
            raise ValueError(
                "Projection bias is missing, but has_bias=True was specified."
            )

        return F.concat([bq, self._kv_tensor(bk), self._kv_tensor(bv)], axis=0)

    def forward(
        self,
        x: Tensor,
        kv_collection: PagedCacheValues,
        **kwargs,
    ) -> Tensor:
        """Runs the attention over ``x``, reading and updating the KV cache."""
        layer_idx = F.constant(self.layer_idx, DType.uint32, device=CPU())
        per_device_n_heads = self.n_heads // kv_collection.n_devices
        input_row_offsets = kwargs["input_row_offsets"]

        # Concatenating the column-parallel shards keeps each device's
        # q||k||v slice together, so one matmul serves all three.
        qkv = x @ self.wqkv.T
        if self.wqkv_bias is not None:
            qkv = qkv + self.wqkv_bias

        # Fused rope + split + KV store.
        xq = rope_split_store_ragged(
            kv_params=self.kv_params,
            qkv=qkv,
            input_row_offsets=input_row_offsets,
            freqs_cis=self.rope.freqs_cis,
            kv_collection=kv_collection,
            layer_idx=layer_idx,
            n_heads=per_device_n_heads,
            interleaved=self.rope.interleaved,
        ).rebind_mapping(qkv.mapping)
        xq = xq.reshape((-1, self.n_heads, self.kv_params.head_dim))

        # Calculate Flash Attention with sinks.
        # The sinks parameter modifies the attention computation by adding an extra
        # logit column that acts as an attention sink.
        attn_out = flash_attention_ragged(
            self.kv_params,
            input=xq,
            kv_collection=kv_collection,
            layer_idx=layer_idx,
            input_row_offsets=input_row_offsets,
            mask_variant=self.mask_variant,
            scale=self.scale,
            local_window_size=self.local_window_size,
            sink_weights=self.sinks,
        ).rebind_mapping(xq.mapping)
        attn_out = attn_out.reshape((-1, self.q_weight_dim))
        # Reduce the row-parallel partial sum first, so the replicated bias is
        # added once to the full sum and the output is replicated.
        out = attn_out @ self.o_proj.weight.T
        out = F.transfer_to(out, DeviceMapping.replicated(out.mesh))
        return out + self.o_proj.bias
