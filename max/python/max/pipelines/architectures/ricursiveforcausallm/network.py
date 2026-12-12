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
"""Ripple ModuleV3 network with local-RoPE and global-NoPE attention."""

from __future__ import annotations

from max import functional as F
from max.driver import CPU
from max.dtype import DType
from max.nn import Module, as_subgraph
from max.nn.common_layers.kv_cache import PagedCacheValues
from max.nn.common_layers.rotary_embedding import RotaryEmbedding
from max.nn.embedding import Embedding
from max.nn.legacy.transformer import ReturnLogits
from max.nn.linear import Linear
from max.nn.sequential import ModuleList
from max.pipelines.lib import ModuleV3Outputs
from max.pipelines.lib.role_contracts import DecoderInputs, DecoderOutputs
from max.tensor import Tensor

from .layers.attention import RicursiveAttention
from .layers.hybrid_kv_cache import hybrid_layer_plan, unflatten_hybrid_kv
from .layers.mlp import RicursiveMLP
from .layers.rms_norm import RicursiveRMSNorm
from .layers.rotary_embedding import NoPERotaryEmbedding
from .layers.transformer_block import RicursiveTransformerBlock
from .layers.vocab_split_head import vocab_split_logits
from .model_config import RicursiveConfig


class RicursiveTextModel(
    Module[
        [Tensor, PagedCacheValues, PagedCacheValues, Tensor, Tensor],
        ModuleV3Outputs,
    ]
):
    """The decoder forward: embedding, hybrid blocks, per-mode logits."""

    def __init__(self, config: RicursiveConfig) -> None:
        super().__init__()
        self.devices = config.devices
        self.config = config
        rope_sliding = RotaryEmbedding(
            dim=config.hidden_size,
            n_heads=config.num_attention_heads,
            theta=config.rope_theta,
            max_seq_len=config.max_seq_len,
            device=CPU(),
            head_dim=config.head_dim,
            interleaved=False,
        )
        rope_full = NoPERotaryEmbedding(
            dim=config.hidden_size,
            n_heads=config.num_attention_heads,
            theta=config.rope_theta,
            max_seq_len=config.max_seq_len,
            device=CPU(),
            head_dim=config.head_dim,
            interleaved=False,
        )
        self.embed_tokens = Embedding(config.vocab_size, dim=config.hidden_size)
        self.norm = RicursiveRMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        self.tie_word_embeddings = config.tie_word_embeddings
        if not self.tie_word_embeddings:
            self.lm_head = Linear(
                in_dim=config.hidden_size,
                out_dim=config.vocab_size,
                bias=False,
            )
        self.vocab_size = config.vocab_size
        self.embed_scale = config.embed_scale

        slots = hybrid_layer_plan(config.kv_params, config.layer_types)
        layers = []
        for slot in slots:
            layers.append(
                RicursiveTransformerBlock(
                    attention=RicursiveAttention(
                        interleaved=False,
                        num_attention_heads=config.num_attention_heads,
                        num_key_value_heads=config.num_key_value_heads,
                        checkpoint_n_kv_heads=config.checkpoint_n_kv_heads,
                        hidden_size=config.hidden_size,
                        kv_params=slot.kv_params,
                        is_sliding=slot.is_sliding,
                        rms_norm_eps=config.rms_norm_eps,
                        sliding_window=config.sliding_window,
                        use_valres=config.use_valres,
                        use_gated_attention=config.use_gated_attention,
                        gate_full_precision=config.gate_full_precision,
                    ),
                    mlp=RicursiveMLP(
                        hidden_dim=config.hidden_size,
                        feed_forward_length=config.intermediate_size,
                        clamp_threshold=config.ffn_clamp_threshold,
                        quant_config=config.mlp_quant_config,
                    ),
                    hidden_size=config.hidden_size,
                    rms_norm_eps=config.rms_norm_eps,
                )
            )
        self.layers = ModuleList(layers)
        self._ropes = {
            "sliding_attention": rope_sliding,
            "full_attention": rope_full,
        }
        self._layer_kv_key = list(config.layer_types)
        self._layer_idx_in_cache = [slot.layer_idx_in_cache for slot in slots]
        self.kv_params = config.kv_params
        self.return_logits = config.return_logits

    def _compute_logits(self, h: Tensor) -> Tensor:
        weight = (
            self.embed_tokens.weight
            if self.tie_word_embeddings
            else self.lm_head.weight
        )
        return vocab_split_logits(h, weight, self.vocab_size).cast(
            DType.float32
        )

    def forward(
        self,
        tokens: Tensor,
        sliding_kv: PagedCacheValues,
        full_kv: PagedCacheValues,
        return_n_logits: Tensor,
        input_row_offsets: Tensor,
    ) -> ModuleV3Outputs:
        """Embeds, runs the blocks by attention kind, and emits the logits."""
        kv_by_type = {
            "sliding_attention": sliding_kv,
            "full_attention": full_kv,
        }
        h = self.embed_tokens(tokens)
        # Ripple's kernels apply the BF16 embedding scale in FP32.
        h = (h.cast(DType.float32) * self.embed_scale).cast(h.dtype)
        value_residual = h if self.config.use_valres else None
        # One device copy of each RoPE table, shared by every block of its
        # kind: a table is 2 * max_seq_len rows, so a copy per layer
        # multiplies its footprint by the layer count. Native CUDA RoPE
        # keeps its cache and interpolation in FP32.
        freqs_cis = {
            kind: rope.freqs_cis.to(h.device)
            for kind, rope in self._ropes.items()
        }
        for idx, layer in enumerate(self.layers):
            # One subgraph per attention kind: every block of a kind
            # reuses it, bound to its own weights and cache-layer index
            # at each call.
            call = as_subgraph(
                layer,
                name=(
                    "sliding_block"
                    if self._layer_kv_key[idx] == "sliding_attention"
                    else "full_block"
                ),
            )
            layer_idx = F.constant(
                self._layer_idx_in_cache[idx], DType.uint32, device=CPU()
            )
            if value_residual is None:
                h = call(
                    layer_idx,
                    h,
                    kv_by_type[self._layer_kv_key[idx]],
                    freqs_cis[self._layer_kv_key[idx]],
                    input_row_offsets=input_row_offsets,
                )
            else:
                h = call(
                    layer_idx,
                    h,
                    kv_by_type[self._layer_kv_key[idx]],
                    freqs_cis[self._layer_kv_key[idx]],
                    value_residual=value_residual,
                    input_row_offsets=input_row_offsets,
                )

        last_h = F.gather(h, input_row_offsets[1:] - 1, axis=0)
        last_logits = self._compute_logits(self.norm(last_h))
        logits = None
        offsets = None
        if self.return_logits == ReturnLogits.VARIABLE:
            return_n_logits_range = F.range(
                return_n_logits[0],
                0,
                -1,
                out_dim="return_n_logits_range",
                device=h.device,
                dtype=DType.int64,
            )
            offsets = (
                F.unsqueeze(input_row_offsets[1:], -1) - return_n_logits_range
            )
            last_indices = F.reshape(offsets, shape=(-1,))
            last_tokens = F.gather(h, last_indices, axis=0)
            logits = self._compute_logits(self.norm(last_tokens))
            offsets = F.range(
                0,
                last_indices.shape[0] + return_n_logits[0],
                return_n_logits[0],
                out_dim="logit_offsets",
                device=h.device,
                dtype=DType.int64,
            )
        elif self.return_logits == ReturnLogits.ALL:
            logits = self._compute_logits(self.norm(h))
            offsets = input_row_offsets
        return ModuleV3Outputs(
            next_token_logits=last_logits,
            logits=logits,
            logit_offsets=offsets,
            hidden_states=None,
        )


class Ricursive(Module[[DecoderInputs], DecoderOutputs]):
    """The decoder module registered for the ``DECODER`` role."""

    def __init__(self, config: RicursiveConfig) -> None:
        super().__init__()
        self.language_model = RicursiveTextModel(config)
        self.kv_params = config.kv_params

    def forward(self, inputs: DecoderInputs) -> DecoderOutputs:
        """Unflattens the hybrid KV inputs and runs the text model."""
        sliding_kv, full_kv = unflatten_hybrid_kv(
            self.kv_params, inputs.kv, inputs.tokens
        )
        return self.language_model(
            inputs.tokens,
            sliding_kv,
            full_kv,
            inputs.return_n_logits,
            inputs.input_row_offsets,
        )
