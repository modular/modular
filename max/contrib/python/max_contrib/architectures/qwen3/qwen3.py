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
"""Qwen3 text generation on the ModuleV3 API, dense or mixture of experts."""

from __future__ import annotations

from max import functional as F
from max.driver import CPU
from max.dtype import DType
from max.nn import Linear, Module
from max.nn.common_layers.embedding import VocabParallelEmbedding
from max.nn.common_layers.kv_cache import PagedCacheValues
from max.nn.common_layers.linear import col_parallel
from max.nn.common_layers.quant_linear import QuantizedMLP, tensor_parallel_mlp
from max.nn.common_layers.quant_moe import TensorParallelMoE
from max.nn.common_layers.rotary_embedding import RotaryEmbedding
from max.nn.kv_cache import KVCacheParams
from max.nn.sequential import ModuleList
from max.pipelines.lib.output_tail import (
    LogitRowsArg,
    LogitsHead,
    TailOutputs,
    TapRecorder,
    unified_tail,
)
from max.tensor import Tensor
from max.tensor.sharding import DeviceMesh

from .layers.attention import Qwen3Attention
from .layers.moe import Qwen3MoE
from .layers.norm import RMSNorm
from .layers.rotary_embedding import build_rotary_embedding
from .model_config import Qwen3Config


def replicate(value: Tensor, mesh: DeviceMesh) -> Tensor:
    """Places a single-device tensor on every device of ``mesh``.

    A broadcast collective, not a peer copy, which device graph capture
    cannot record. Onto one device it is a placement.
    """
    if mesh.num_devices > 1:
        return F.distributed_broadcast(value, mesh)
    return value.to(mesh)


class Qwen3DecoderLayer(Module[..., Tensor]):
    """A pre-norm block: attention, then the dense MLP or the routed experts."""

    def __init__(
        self, config: Qwen3Config, layer_idx: int, rope: RotaryEmbedding
    ) -> None:
        quant_config = config.quant_config
        norm_dtype = config.norm_dtype or config.dtype
        assert isinstance(config.kv_params, KVCacheParams)
        head_dim = config.kv_params.head_dim
        self.self_attn = Qwen3Attention(
            rope=rope,
            hidden_size=config.hidden_size,
            num_attention_heads=config.num_attention_heads,
            num_key_value_heads=config.num_key_value_heads,
            head_dim=head_dim,
            kv_params=config.kv_params,
            norm_eps=config.rms_norm_eps or 1e-6,
            norm_dtype=norm_dtype,
            scale=config.attention_multiplier,
            interleaved=config.interleaved_rope_weights,
            quant_config=quant_config,
        )
        self.mlp: TensorParallelMoE | QuantizedMLP
        if config.is_moe_layer(layer_idx):
            self.mlp = Qwen3MoE(
                hidden_dim=config.hidden_size,
                num_experts=config.num_experts,
                num_experts_per_token=config.num_experts_per_tok,
                moe_dim=config.moe_intermediate_size,
                quant_config=quant_config,
            )
        else:
            self.mlp = tensor_parallel_mlp(
                QuantizedMLP(
                    config.hidden_size,
                    config.intermediate_size,
                    quant_config=quant_config,
                )
            )
        self.input_layernorm = RMSNorm(
            config.hidden_size,
            eps=config.rms_norm_eps or 1e-6,
            dtype=norm_dtype,
        )
        self.post_attention_layernorm = RMSNorm(
            config.hidden_size,
            eps=config.rms_norm_eps or 1e-6,
            dtype=norm_dtype,
        )

    def forward(
        self,
        h: Tensor,
        kv_collection: PagedCacheValues,
        layer_idx: Tensor,
        input_row_offsets: Tensor,
    ) -> Tensor:
        """Runs the block; the partial sums reduce before each residual add."""
        attn = self.self_attn(
            self.input_layernorm(h),
            kv_collection,
            layer_idx,
            input_row_offsets,
        )
        h = h + attn.to(h.mapping)
        return h + self.mlp(self.post_attention_layernorm(h)).to(h.mapping)


class Qwen3TextModel(Module[..., TailOutputs]):
    """The embedding, the layer stack, the final norm and the head."""

    def __init__(self, config: Qwen3Config) -> None:
        self.config = config
        self.taps = config.taps
        if any(
            layer >= config.num_hidden_layers
            for tap in self.taps
            for layer in tap.layers
        ):
            raise ValueError(
                "Qwen3 taps name layers in"
                f" [0, {config.num_hidden_layers}); got"
                f" {[layer for tap in self.taps for layer in tap.layers]}."
            )
        self.rope = build_rotary_embedding(
            config.kv_params.head_dim,
            config.num_attention_heads,
            config.rope_theta,
            config.max_seq_len,
            config.devices[0].to_device(),
            config.rope_scaling_params,
            config.interleaved_rope_weights,
        )
        self.layers = ModuleList(
            [
                Qwen3DecoderLayer(config, i, self.rope)
                for i in range(config.num_hidden_layers)
            ]
        )
        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size, dim=config.hidden_size
        )
        self.norm = RMSNorm(
            config.hidden_size,
            eps=config.rms_norm_eps or 1e-6,
            dtype=config.norm_dtype or config.dtype,
        )
        self.lm_head: Linear | None = None
        if not config.tie_word_embeddings:
            # Column-parallel: each device projects onto its share of the
            # vocabulary.
            self.lm_head = col_parallel(
                Linear(config.hidden_size, config.vocab_size, bias=False)
            )

    def head(self, x: Tensor) -> Tensor:
        """Returns the logits of the normed ``x``, gathered on every device."""
        if self.lm_head is None:
            logits = x @ self.embed_tokens.weight.T
        else:
            logits = self.lm_head(x)
        return F.allgather(logits, tensor_axis=-1)

    def logits_head(self) -> LogitsHead:
        """Returns the head that gathers the normed rows' logits."""
        return LogitsHead(
            norm=self.norm,
            project=self.head,
        )

    def forward(
        self,
        tokens: Tensor,
        input_row_offsets: Tensor,
        logit_rows: LogitRowsArg,
        kv_collection: PagedCacheValues,
    ) -> TailOutputs:
        """Runs the decoder and returns the logits it was built to."""
        h = self.embed_tokens(tokens)
        recorder = TapRecorder(self.taps)
        for index, layer in enumerate(self.layers):
            h = layer(
                h,
                kv_collection,
                F.constant(index, DType.uint32, device=CPU()),
                input_row_offsets,
            )
            recorder(index, h)

        return unified_tail(
            h,
            logit_rows,
            recorder,
            self.logits_head(),
            input_row_offsets=input_row_offsets,
        )
