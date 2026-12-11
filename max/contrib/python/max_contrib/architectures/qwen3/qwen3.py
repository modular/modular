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
from max.nn.outputs import ReturnHiddenStates, ReturnLogits
from max.nn.sequential import ModuleList
from max.pipelines.lib import ModuleV3Outputs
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


class Qwen3TextModel(Module[..., ModuleV3Outputs]):
    """The embedding, the layer stack, the final norm and the head."""

    def __init__(self, config: Qwen3Config) -> None:
        self.config = config
        self.target_layer_ids = tuple(config.target_layer_ids or ())
        if (
            config.return_hidden_states == ReturnHiddenStates.SELECTED_LAYERS
            and (
                not self.target_layer_ids
                or not set(self.target_layer_ids)
                <= set(range(config.num_hidden_layers))
            )
        ):
            raise ValueError(
                "Qwen3 returns selected layers only for target_layer_ids in"
                f" [0, {config.num_hidden_layers}); got"
                f" {list(self.target_layer_ids)}."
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
        """Returns the head's logits of ``x``, gathered on the first device."""
        if self.lm_head is None:
            logits = x @ self.embed_tokens.weight.T
        else:
            logits = self.lm_head(x)
        return F.allgather(logits, tensor_axis=-1).local_shards[0]

    def logits(self, h: Tensor) -> Tensor:
        """Returns float32 logits of the normed ``h``, on the first device."""
        return self.head(self.norm(h)).cast(DType.float32)

    @staticmethod
    def window_rows(input_row_offsets: Tensor, count: Tensor) -> Tensor:
        """Returns the rows of each sequence's last ``count`` tokens."""
        distance = F.range(
            count,
            0,
            -1,
            out_dim="return_n_logits_range",
            dtype=DType.int64,
            device=input_row_offsets.mesh,
        )
        return (input_row_offsets[1:].unsqueeze(-1) - distance).reshape([-1])

    def forward(
        self,
        tokens: Tensor,
        input_row_offsets: Tensor,
        return_n_logits: Tensor,
        kv_collection: PagedCacheValues,
    ) -> ModuleV3Outputs:
        """Runs the decoder and returns the logits it was built to."""
        config = self.config
        h = self.embed_tokens(tokens)
        capture = (
            set(self.target_layer_ids)
            if config.return_hidden_states == ReturnHiddenStates.SELECTED_LAYERS
            else set()
        )
        captures: list[Tensor] = []
        for index, layer in enumerate(self.layers):
            h = layer(
                h,
                kv_collection,
                F.constant(index, DType.uint32, device=CPU()),
                input_row_offsets,
            )
            if index in capture:
                captures.append(h)

        last_h = F.gather(h, input_row_offsets[1:] - 1, axis=0)
        last = self.logits(last_h)
        logits: Tensor | None = None
        offsets: Tensor | None = None
        if config.return_logits == ReturnLogits.ALL:
            logits = self.logits(h)
            offsets = input_row_offsets.local_shards[0]
        elif config.return_logits == ReturnLogits.VARIABLE:
            count = return_n_logits[0]
            window = self.window_rows(input_row_offsets, count)
            logits = self.logits(F.gather(h, window, axis=0))
            offsets = F.range(
                0,
                window.shape[0] + count,
                count,
                out_dim="logit_offsets",
                dtype=DType.int64,
                device=tokens.local_shards[0].device,
            )

        hidden_states: Tensor | None = None
        if config.return_hidden_states == ReturnHiddenStates.LAST:
            hidden_states = last_h
        elif config.return_hidden_states == ReturnHiddenStates.ALL:
            hidden_states = h
        elif config.return_hidden_states == ReturnHiddenStates.ALL_NORMALIZED:
            hidden_states = self.norm(h)
        elif config.return_hidden_states == ReturnHiddenStates.SELECTED_LAYERS:
            hidden_states = (
                captures[0]
                if len(captures) == 1
                else F.concat(captures, axis=-1)
            )

        return ModuleV3Outputs(
            next_token_logits=last,
            logits=logits,
            logit_offsets=offsets,
            hidden_states=(
                None if hidden_states is None else hidden_states.local_shards[0]
            ),
        )
