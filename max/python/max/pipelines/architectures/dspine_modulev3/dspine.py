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
"""Block drafter with a learned write from each slot to its successor."""

from __future__ import annotations

import math
from dataclasses import dataclass

from max import functional as F
from max.driver import CPU
from max.dtype import DType
from max.graph import DeviceRef
from max.nn import Linear, Module, ModuleList
from max.nn.attention_mask import MHAMaskVariant
from max.nn.common_layers.embedding import VocabParallelEmbedding
from max.nn.common_layers.kv_cache import PagedCacheValues
from max.nn.common_layers.linear import QKVLinear
from max.nn.common_layers.mlp import MLP
from max.nn.common_layers.rotary_embedding import RotaryEmbedding
from max.nn.kernels import flash_attention_ragged, rope_split_store_ragged
from max.nn.kv_cache import spec_decode_cache_slack
from max.pipelines.architectures.dflash2_qwen3_5_modulev3.layers import (
    DFlash2RMSNorm,
)
from max.tensor import Tensor, default_dtype
from max.tensor.sharding import DeviceMesh

from .model_config import DSpineModuleConfig
from .ops import bridge_codes, bridge_norm

_F32_TINY = 1.1754943508222875e-38


@dataclass(frozen=True)
class DSpineBlockStash:
    """Last-layer state used to refine the candidate scores."""

    raw: Tensor
    """Pre-write hidden rows in the model dtype."""
    rms: Tensor
    """FP32 read RMS per row, with a trailing singleton dimension."""
    packed: Tensor
    """FP32 gate, predecessor gate and value projections per row."""


class DSpineAttention(Module[..., Tensor]):
    """Causal block attention over cached context and projected block rows.

    Args:
        config: Projection geometry, normalization epsilon and cache layout.
    """

    def __init__(self, config: DSpineModuleConfig) -> None:
        dspine = config.dspine
        self.kv_params = config.kv_params
        self.num_heads = dspine.num_attention_heads
        self.head_dim = dspine.head_dim
        self.window = dspine.sliding_window
        q_dim = self.num_heads * self.head_dim
        kv_dim = dspine.num_key_value_heads * self.head_dim
        self.qkv_proj = QKVLinear(dspine.hidden_size, q_dim, kv_dim)
        self.o_proj = Linear(q_dim, dspine.hidden_size, bias=False)
        self.q_norm = DFlash2RMSNorm(self.head_dim, eps=dspine.rms_norm_eps)
        self.k_norm = DFlash2RMSNorm(self.head_dim, eps=dspine.rms_norm_eps)

    def store_kv(
        self,
        x: Tensor,
        layer_idx: Tensor,
        kv_collection: PagedCacheValues,
        freqs_cis: Tensor,
        input_row_offsets: Tensor,
    ) -> Tensor:
        """Stores keys and values and returns the rotated queries."""
        qkv = x @ self.qkv_proj.fused_weight.T
        q_dim, kv_dim = self.qkv_proj.q_dim, self.qkv_proj.kv_dim
        q, k, v = F.split(qkv, [q_dim, kv_dim, kv_dim], axis=-1)
        q = self.q_norm(q.reshape([-1, self.head_dim])).reshape(q.shape)
        k = self.k_norm(k.reshape([-1, self.head_dim])).reshape(k.shape)
        return rope_split_store_ragged(
            kv_params=self.kv_params,
            qkv=F.concat((q, k, v), axis=-1),
            input_row_offsets=input_row_offsets,
            freqs_cis=freqs_cis.cast(x.dtype).to(x.device),
            kv_collection=kv_collection,
            layer_idx=layer_idx,
            n_heads=self.num_heads,
            interleaved=False,
        )

    def forward(
        self,
        x: Tensor,
        layer_idx: Tensor,
        kv_collection: PagedCacheValues,
        freqs_cis: Tensor,
        input_row_offsets: Tensor,
    ) -> Tensor:
        """Attends each block row to its visible prefix."""
        q = self.store_kv(
            x, layer_idx, kv_collection, freqs_cis, input_row_offsets
        )
        attended = flash_attention_ragged(
            self.kv_params,
            input=q.reshape([-1, self.num_heads, self.head_dim]),
            kv_collection=kv_collection,
            layer_idx=layer_idx,
            input_row_offsets=input_row_offsets,
            mask_variant=(
                MHAMaskVariant.CAUSAL_MASK
                if self.window is None
                else MHAMaskVariant.SLIDING_WINDOW_CAUSAL_MASK
            ),
            local_window_size=-1 if self.window is None else self.window,
            scale=1.0 / math.sqrt(self.head_dim),
        )
        return self.o_proj(attended.reshape([x.shape[0], self.qkv_proj.q_dim]))


class DSpineDecoderLayer(Module[..., Tensor]):
    """Decoder step with separate normalized input and residual streams.

    Args:
        config: Layer geometry and attention settings.
    """

    def __init__(self, config: DSpineModuleConfig) -> None:
        dspine = config.dspine
        self.input_layernorm = DFlash2RMSNorm(
            dspine.hidden_size, eps=dspine.rms_norm_eps
        )
        self.self_attn = DSpineAttention(config)
        self.post_attention_layernorm = DFlash2RMSNorm(
            dspine.hidden_size, eps=dspine.rms_norm_eps
        )
        self.mlp = MLP(dspine.hidden_size, dspine.intermediate_size)

    def forward(
        self,
        x: Tensor,
        residual: Tensor,
        layer_idx: Tensor,
        kv_collection: PagedCacheValues,
        freqs_cis: Tensor,
        input_row_offsets: Tensor,
    ) -> Tensor:
        """Returns the pre-write block state."""
        h = residual + self.self_attn(
            x, layer_idx, kv_collection, freqs_cis, input_row_offsets
        )
        return h + self.mlp(self.post_attention_layernorm(h))


class DSpineBridge(Module[[], None]):
    """A gated write conditioned on the predecessor's code.

    Args:
        config: Bridge dimensions, read epsilon and parameter dtype.
    """

    def __init__(self, config: DSpineModuleConfig) -> None:
        dspine = config.dspine
        self.block_size = dspine.block_size
        self.code_size = dspine.code_size
        self.rank = dspine.rank
        self.num_layers = len(dspine.feature_layers)
        self.eps = dspine.bridge_eps
        with default_dtype(config.dtype):
            self.codebook = Tensor.zeros([dspine.vocab_size, self.code_size])
            self.early_read_weights = Tensor.zeros(
                [self.num_layers - 1, self.code_size, dspine.hidden_size]
            )
            self.feature_write_weights = Tensor.zeros(
                [self.num_layers, dspine.hidden_size, self.rank]
            )
            self.read_weight = Tensor.zeros(
                [self.code_size, dspine.hidden_size]
            )
            self.gate = Linear(self.code_size, self.rank, bias=True)
            self.predecessor_gate = Linear(
                self.code_size, self.rank, bias=False
            )
            self.prev = Linear(self.code_size, self.rank, bias=False)

    def write(
        self,
        u: Tensor,
        anchor_ids: Tensor,
        layer: int,
        fused: bool = True,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Writes the gated predecessor message to each non-anchor row.

        With ``fused`` set, the RMS-plus-normalize and the code
        length-plus-scale pairs each run in one launch on GPU; the
        staged expressions stay on CPU. The bridge test's staged arm
        passes ``fused=False`` for the staged chain.

        Args:
            u: Pre-write hidden rows, packed in block order.
            anchor_ids: One token ID per block.
            layer: Index of the decoder layer that produced the rows.
            fused: Whether the GPU path may take the fused row kernels.

        Returns:
            Post-write rows, packed code projections and pre-write RMS.
        """
        blocks, hidden = anchor_ids.shape[0], u.shape[1]
        f = (
            F.rebind(u, [blocks * self.block_size, hidden])
            .reshape([blocks, self.block_size, hidden])
            .cast(DType.float32)
        )
        on_gpu = fused and DeviceRef.from_device(u.device).is_gpu()
        if on_gpu:
            flat = f.reshape([-1, hidden])
            normed_flat, rms_flat = bridge_norm(flat, self.eps, u.dtype)
            normalized = normed_flat.reshape([blocks, self.block_size, hidden])
            rms = rms_flat.reshape([blocks, self.block_size, 1])
        else:
            rms = F.sqrt(F.elementwise_max(F.mean(f * f, axis=-1), _F32_TINY))
            normalized = (f / (rms + self.eps)).cast(u.dtype)
        read = (
            self.read_weight
            if layer == self.num_layers - 1
            else self.early_read_weights[layer]
        )
        projected = (normalized @ read.T).cast(DType.float32)
        scale = math.sqrt(self.code_size)
        if on_gpu:
            codes = bridge_codes(
                projected.reshape([-1, projected.shape[-1]]),
                self.eps,
                scale,
                u.dtype,
            ).reshape([blocks, self.block_size, self.code_size])
        else:
            length = F.sqrt(F.sum(projected * projected, axis=-1))
            codes = (scale * projected / (length + self.eps)).cast(u.dtype)
        anchors = F.gather(self.codebook, anchor_ids, axis=0).cast(
            DType.float32
        )
        anchor_codes = (scale * anchors).cast(u.dtype)
        codes = F.concat((anchor_codes.unsqueeze(1), codes[:, 1:]), axis=1)

        weights = F.concat(
            (self.gate.weight, self.predecessor_gate.weight, self.prev.weight),
            axis=0,
        )
        packed = (codes @ weights.T).cast(DType.float32)
        q, s, v = F.split(packed, [self.rank] * 3, axis=-1)
        assert isinstance(self.gate.bias, Tensor)
        gate = F.sigmoid(
            q[:, 1:] + s[:, :-1] + self.gate.bias.cast(DType.float32)
        )
        message = F.concat(
            (F.zeros_like(v[:, :1]), gate * v[:, :-1]), axis=1
        ).cast(u.dtype)
        delta = (message @ self.feature_write_weights[layer].T).cast(
            DType.float32
        )
        h = (f + rms * delta).cast(u.dtype)
        return (
            h.reshape([-1, hidden]),
            packed.reshape([-1, 3 * self.rank]),
            rms.reshape([-1, 1]),
        )


class DSpineDraft(Module[[], None]):
    """Block drafter with shared target embedding and head slots.

    Args:
        config: Finalized drafter dimensions, dtype and cache layout.
    """

    def __init__(self, config: DSpineModuleConfig) -> None:
        self.config = config
        dspine = config.dspine
        hidden = dspine.hidden_size
        with default_dtype(config.dtype):
            self.rope = RotaryEmbedding(
                dim=dspine.head_dim * dspine.num_attention_heads,
                n_heads=dspine.num_attention_heads,
                theta=dspine.rope_theta,
                # A full draft block can extend beyond the admission limit.
                max_seq_len=config.max_seq_len
                + spec_decode_cache_slack(config.kv_params),
                device=CPU(),
                head_dim=dspine.head_dim,
                interleaved=False,
            )
            self.fc = Linear(dspine.concat_size, hidden, bias=False)
            self.hidden_norm = DFlash2RMSNorm(hidden, eps=dspine.rms_norm_eps)
            self.layers = ModuleList(
                [
                    DSpineDecoderLayer(config)
                    for _ in range(dspine.num_hidden_layers)
                ]
            )
            self.norm = DFlash2RMSNorm(hidden, eps=dspine.rms_norm_eps)
            self.selected_prefix_bridge = DSpineBridge(config)
            self.embed_tokens = VocabParallelEmbedding(
                dspine.vocab_size, dim=hidden
            )
            self.lm_head = Linear(hidden, dspine.vocab_size, bias=False)

    @property
    def mesh(self) -> DeviceMesh:
        """Returns the drafter's device mesh."""
        return self.norm.weight.mesh

    def materialize(
        self,
        target_hidden: Tensor,
        input_row_offsets: Tensor,
        kv_collection: PagedCacheValues,
    ) -> None:
        """Writes the target context into each layer's cache.

        Args:
            target_hidden: Target taps concatenated in checkpoint order.
            input_row_offsets: Ragged offsets into the target rows.
            kv_collection: Cache whose lengths locate the context rows.
        """
        context = self.hidden_norm(self.fc(target_hidden))
        freqs_cis = self.rope.freqs_cis
        for i, layer in enumerate(self.layers):
            layer.self_attn.store_kv(
                context,
                F.constant(i, DType.uint32, device=CPU()),
                kv_collection,
                freqs_cis,
                input_row_offsets,
            )

    def forward_block_with_stash(
        self,
        anchor_ids: Tensor,
        block_rows: Tensor,
        kv_collection: PagedCacheValues,
        input_row_offsets: Tensor,
    ) -> tuple[Tensor, DSpineBlockStash]:
        """Returns final-normalized rows and the last pre-write state.

        Args:
            anchor_ids: One anchor token ID per block.
            block_rows: Embedded block rows, starting with each block's anchor.
            kv_collection: Context cache positioned at the start of each block.
            input_row_offsets: Ragged offsets into the block rows.

        Returns:
            Normalized hidden rows and the state used for candidate refinement.
        """
        residual = block_rows
        x = self.layers[0].input_layernorm(residual)
        freqs_cis = self.rope.freqs_cis
        last = len(self.layers) - 1
        for i, layer in enumerate(self.layers):
            raw = layer(
                x,
                residual,
                F.constant(i, DType.uint32, device=CPU()),
                kv_collection,
                freqs_cis,
                input_row_offsets,
            )
            residual, packed, rms = self.selected_prefix_bridge.write(
                raw, anchor_ids, i
            )
            next_norm = (
                self.layers[i + 1].input_layernorm if i < last else self.norm
            )
            x = next_norm(residual)
        return x, DSpineBlockStash(raw=raw, rms=rms, packed=packed)
