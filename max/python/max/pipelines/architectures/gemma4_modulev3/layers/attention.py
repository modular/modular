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

"""Gemma4 attention layer for the ModuleV3 API."""

from __future__ import annotations

from collections.abc import Sequence

from max import functional as F
from max.driver import CPU, Device
from max.dtype import DType
from max.graph import DeviceRef, TensorType, TensorValue, ops
from max.nn import Module
from max.nn.attention_mask import MHAMaskVariant
from max.nn.common_layers import quant_ops
from max.nn.common_layers.kv_cache import PagedCacheValues
from max.nn.common_layers.linear import (
    ColumnParallelLinear,
    Linear,
    RowParallelLinear,
    col_parallel,
    row_parallel,
)
from max.nn.common_layers.mesh_axis import TP
from max.nn.common_layers.quant_linear import (
    QuantizedLinear,
)
from max.nn.common_layers.quant_tensor import NVFP4Tensor, QuantAwareTensor
from max.nn.common_layers.rotary_embedding import RotaryEmbedding
from max.nn.kernels import flash_attention_ragged, rope_split_store_ragged
from max.nn.kv_cache import KVCacheParams
from max.nn.kv_cache import PagedCacheValues as GraphPagedCacheValues
from max.nn.quant_config import QuantConfig
from max.tensor import Tensor, default_device
from max.tensor.sharding import NamedMapping

from .rms_norm import Gemma4RMSNorm

# One attention projection: a plain parallel Linear (bf16) or a
# QuantizedLinear wrapping a QTensor weight (NVFP4 community quants).
_AttentionProj = Linear | QuantizedLinear


def _uses_declarative_kv_ops(
    devices: Sequence[Device],
    activation_dtype: DType,
    kv_params: KVCacheParams,
) -> bool:
    """Returns whether the paged KV ops take their declarative form.

    A QAIC launch can't take a host pointer, and the built-in paged KV ops
    read host tensors, so on that device they can't join the launch of the
    ops around them. The declarative forms take device operands only. They
    read fp16 activations and an fp16 cache. ``devices`` are the devices
    the layer runs on, which can differ from the host's accelerator.
    """
    # TODO(GEX-4567): Remove when the built-in paged KV ops drop host operands.
    return (
        all(device.api == "qaic" for device in devices)
        and activation_dtype == DType.float16
        and kv_params.dtype == DType.float16
    )


def _rope_split_store_declarative(
    qkv: TensorValue,
    input_row_offsets: TensorValue,
    freqs_cis: TensorValue,
    q_norm_weight: TensorValue,
    k_norm_weight: TensorValue,
    kv_collection: GraphPagedCacheValues,
    layer_idx: TensorValue,
    *,
    n_heads: int,
    head_dim: int,
    interleaved: bool,
    rms_norm_eps: float,
    k_eq_v: bool,
) -> TensorValue:
    """Norms Q, K, and V, applies RoPE, stores K and V, returns roped Q.

    This is the declarative form of ``rope_split_store_ragged`` with the QK
    norms fused. It takes no page stride, so the cache's pages must be
    packed.
    """
    return ops.inplace_custom(
        "kv_cache.rope_split_store.ragged.paged.with_qk_norm.declarative",
        device=qkv.device,
        values=[
            qkv,
            input_row_offsets,
            freqs_cis,
            q_norm_weight,
            k_norm_weight,
            kv_collection.kv_blocks,
            kv_collection.cache_lengths,
            kv_collection.lookup_table,
            layer_idx,
        ],
        out_types=[
            TensorType(
                dtype=qkv.dtype,
                shape=qkv.shape[:-1] + [n_heads * head_dim],
                device=qkv.device,
            )
        ],
        parameters={
            "interleaved": interleaved,
            "epsilon": float(rms_norm_eps),
            "k_eq_v": k_eq_v,
        },
    )[0].tensor


def _flash_attention_declarative(
    input: TensorValue,
    input_row_offsets: TensorValue,
    kv_collection: GraphPagedCacheValues,
    layer_idx: TensorValue,
    *,
    scale: float,
    local_window_size: int,
) -> TensorValue:
    """Computes causal self-attention over the paged KV cache.

    This is the declarative form of ``flash_attention_ragged``. A positive
    ``local_window_size`` limits each query to that many keys, and -1 sets
    no limit.
    """
    return ops.inplace_custom(
        "attention.mha.ragged.paged.declarative",
        device=input.device,
        values=[
            input,
            input_row_offsets,
            kv_collection.kv_blocks,
            kv_collection.cache_lengths,
            kv_collection.lookup_table,
            layer_idx,
            ops.constant(scale, dtype=DType.float32, device=DeviceRef.CPU()),
        ],
        out_types=[
            TensorType(
                dtype=input.dtype, shape=input.shape, device=input.device
            )
        ],
        parameters={"local_window_size": local_window_size},
    )[0].tensor


_rope_split_store_declarative_op = F.functional(_rope_split_store_declarative)
_flash_attention_declarative_op = F.functional(_flash_attention_declarative)


class Gemma4Attention(Module[..., Tensor]):
    """Gemma4 attention: QKV norms, k==v on global layers, dual geometry."""

    def __init__(
        self,
        *,
        rope_global: RotaryEmbedding,
        rope_local: RotaryEmbedding,
        num_attention_heads: int,
        num_key_value_heads: int,
        num_global_key_value_heads: int,
        attention_k_eq_v: bool,
        hidden_size: int,
        kv_params: KVCacheParams,
        layer_idx_in_cache: int,
        is_sliding: bool,
        qk_norm_eps: float = 1e-6,
        local_window_size: int = 1024,
        quant_config: QuantConfig | None = None,
    ) -> None:
        super().__init__()
        self.rope_global = rope_global
        self.rope_local = rope_local
        self.n_heads = num_attention_heads
        self.kv_params = kv_params
        # Attention scaling is absorbed by the qk-norms (graph arch does the
        # same); do not apply 1/sqrt(head_dim).
        self.scale = 1.0
        self.use_local = is_sliding
        self.layer_idx_in_cache = layer_idx_in_cache
        self.local_window_size = local_window_size

        # MultiKVCacheParams leaf carries this layer type's head_dim
        # (256 sliding / 512 global for 31B).
        self.head_dim = kv_params.head_dim
        num_kv = (
            num_key_value_heads if is_sliding else num_global_key_value_heads
        )
        self.num_key_value_heads = num_kv
        self.q_weight_dim = self.head_dim * num_attention_heads
        self.kv_weight_dim = self.head_dim * num_kv
        self.kv_repeats = max(kv_params.tensor_parallel_degree // num_kv, 1)

        self.q_norm = Gemma4RMSNorm(self.head_dim, eps=qk_norm_eps)
        self.k_norm = Gemma4RMSNorm(self.head_dim, eps=qk_norm_eps)

        # Global layers with attention_k_eq_v share K weights for V: the
        # checkpoint has no v_proj there.
        self._has_v_proj = not (attention_k_eq_v and not is_sliding)
        self._is_quantized = quant_config is not None

        def proj(in_dim: int, out_dim: int, parallel: str) -> _AttentionProj:
            """Build one projection, quantized (NVFP4) or plain parallel.

            Quantized projections run per-projection matmuls (see
            :meth:`forward`); each still gets the TP sharding intent so
            ``quant_ops.matmul``'s sharding rules match the bf16 path.
            """
            if parallel == "host":
                # With more devices than KV heads, a split would cut a head.
                # The weight stays on the host as stored, and the graph
                # repeats each head once per device in its group.
                with default_device(CPU()):
                    if self._is_quantized:
                        return QuantizedLinear(
                            in_dim=in_dim,
                            out_dim=out_dim,
                            bias=False,
                            quant_config=quant_config,
                        )
                    return Linear(in_dim=in_dim, out_dim=out_dim, bias=False)
            if self._is_quantized:
                quantized = QuantizedLinear(
                    in_dim=in_dim,
                    out_dim=out_dim,
                    bias=False,
                    quant_config=quant_config,
                )
                # Same sharding intent as the plain layers. The helpers'
                # protocol types `weight` as a Tensor, but a QTensor's
                # `to()` co-shards data and scales the same way (as in
                # `tensor_parallel_mlp`).
                if parallel == "col":
                    return col_parallel(quantized)  # type: ignore[type-var]
                return row_parallel(quantized)  # type: ignore[type-var]
            if parallel == "col":
                return col_parallel(
                    ColumnParallelLinear(
                        in_dim=in_dim, out_dim=out_dim, bias=False
                    )
                )
            return row_parallel(
                RowParallelLinear(in_dim=in_dim, out_dim=out_dim, bias=False)
            )

        self.q_proj = proj(hidden_size, self.q_weight_dim, "col")
        kv_parallel = "col" if self.kv_repeats == 1 else "host"
        self.k_proj = proj(hidden_size, self.kv_weight_dim, kv_parallel)
        if self._has_v_proj:
            self.v_proj = proj(hidden_size, self.kv_weight_dim, kv_parallel)
        self.o_proj = proj(self.q_weight_dim, hidden_size, "row")

    def _repeat_heads(self, rows: Tensor) -> Tensor:
        """Repeats each KV head's rows once per device in its group."""
        cols = int(rows.shape[1])
        n_kv = self.num_key_value_heads
        width = self.head_dim * cols
        return F.broadcast_to(
            rows.reshape([n_kv, 1, width]), [n_kv, self.kv_repeats, width]
        ).reshape([-1, cols])

    def _kv_weight(self, proj: _AttentionProj) -> QuantAwareTensor:
        """Returns a K or V weight, each device holding whole heads."""
        weight = proj.weight
        if self.kv_repeats == 1:
            return weight
        mapping = NamedMapping(self.q_proj.weight.mesh, (TP, None))
        if isinstance(weight, NVFP4Tensor):
            return NVFP4Tensor(
                weight=self._repeat_heads(weight.weight),
                weight_scale=self._repeat_heads(weight.weight_scale),
                weight_scale_2=weight.weight_scale_2,
                input_scale=weight.input_scale,
                block_size=weight.block_size,
            ).to(mapping)
        assert isinstance(weight, Tensor)
        return self._repeat_heads(weight).to(mapping)

    @property
    def wqkv(self) -> Tensor:
        """Q, K (and V when present) weights stacked along the output dim.

        Only the bf16 path fuses: the concat constant-folds at graph
        compile time and decode issues a single fused QKV matmul.
        Quantized (NVFP4) weights skip this (see :meth:`forward`).
        """
        weights = [self.q_proj.weight, self._kv_weight(self.k_proj)]
        if self._has_v_proj:
            weights.append(self._kv_weight(self.v_proj))
        return F.concat(weights, axis=0)

    def _project_qkv(self, x: Tensor) -> tuple[Tensor, ...]:
        """Runs the Q/K/V projections, fused when bf16, split when quantized.

        The bf16 path issues one fused matmul over the stacked weights.
        Quantized weights carry per-projection scales, so each projection
        runs its own ``quant_ops.matmul`` — exactly the per-projection
        scales the checkpoint encodes, with no cross-projection scale
        sharing assumptions.
        """
        if not self._is_quantized:
            fused = x @ self.wqkv.T
            kv_dim = self.kv_weight_dim * self.kv_repeats
            splits = (
                [self.q_weight_dim, kv_dim, kv_dim]
                if self._has_v_proj
                else [self.q_weight_dim, kv_dim]
            )
            parts = fused.split(splits, axis=-1)
            return parts[0], parts[1], parts[-1]

        x_q = quant_ops.matmul(x, self.q_proj.weight)
        x_k = quant_ops.matmul(x, self._kv_weight(self.k_proj))
        if self._has_v_proj:
            x_v = quant_ops.matmul(x, self._kv_weight(self.v_proj))
        else:
            x_v = x_k
        return x_q, x_k, x_v

    def forward(
        self,
        x: Tensor,
        kv_collection: PagedCacheValues,
        *,
        input_row_offsets: Tensor,
    ) -> Tensor:
        """Runs the attention over ``x``, reading and updating the KV cache."""
        layer_idx = F.constant(
            self.layer_idx_in_cache, DType.uint32, device=CPU()
        )
        per_device_n_heads = self.n_heads // kv_collection.n_devices
        head_dim = self.head_dim

        x_q, x_k, x_v = self._project_qkv(x)
        # The q/k/v norms run inside the RoPE + store op. Without a v_proj the
        # op reads V from the K region.
        qkv = F.concat(
            [x_q, x_k, x_v] if self._has_v_proj else [x_q, x_k], axis=-1
        )
        rope = self.rope_local if self.use_local else self.rope_global
        declarative = _uses_declarative_kv_ops(
            x.mesh.devices, x.dtype, self.kv_params
        )

        if declarative:
            xq = _rope_split_store_declarative_op(
                qkv,
                input_row_offsets,
                rope.freqs_cis,
                self.q_norm.weight,
                self.k_norm.weight,
                kv_collection,
                layer_idx,
                n_heads=per_device_n_heads,
                head_dim=head_dim,
                interleaved=rope.interleaved,
                rms_norm_eps=self.q_norm.eps,
                k_eq_v=not self._has_v_proj,
            ).rebind_mapping(qkv.mapping)
        else:
            xq = rope_split_store_ragged(
                kv_params=self.kv_params,
                qkv=qkv,
                input_row_offsets=input_row_offsets,
                freqs_cis=rope.freqs_cis,
                kv_collection=kv_collection,
                layer_idx=layer_idx,
                n_heads=per_device_n_heads,
                interleaved=rope.interleaved,
                # flash_attention_ragged reads Q in the cache dtype (FP8 under
                # an FP8 KV cache), but in the activation dtype under a scaled
                # one, which dequantizes K and V.
                q_out_dtype=None
                if self.kv_params.quantized_kv_cache
                else self.kv_params.dtype,
                q_norm_weight=self.q_norm.weight,
                k_norm_weight=self.k_norm.weight,
                rms_norm_eps=self.q_norm.eps,
                k_eq_v=not self._has_v_proj,
            ).rebind_mapping(qkv.mapping)
        xq = xq.reshape((-1, self.n_heads, head_dim))

        local_window_size = self.local_window_size if self.use_local else -1
        if declarative:
            attn_out = _flash_attention_declarative_op(
                xq,
                input_row_offsets,
                kv_collection,
                layer_idx,
                scale=self.scale,
                local_window_size=local_window_size,
            ).rebind_mapping(xq.mapping)
        else:
            mask_variant = (
                MHAMaskVariant.SLIDING_WINDOW_CAUSAL_MASK
                if self.use_local
                else MHAMaskVariant.CAUSAL_MASK
            )
            attn_out = flash_attention_ragged(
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
        attn_out = attn_out.reshape((-1, self.n_heads * head_dim))
        return self.o_proj(attn_out)
