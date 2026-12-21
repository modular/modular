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
"""Idefics3 language model (ModuleV3).

Extends the Llama3 architecture with multimodal embedding merging for
processing interleaved text and image tokens.
"""

from __future__ import annotations

import functools

from max import functional as F
from max import tree
from max.dtype import DType
from max.nn import Module
from max.nn._graph_ops import scatter_nd_skip_oob_indices as _scatter_nd
from max.nn.common_layers.attention import AttentionWithRope
from max.nn.common_layers.mlp import MLP
from max.nn.embedding import Embedding
from max.nn.kv_cache import (
    KVCacheInputsPerDevice,
    KVCacheParamInterface,
    PagedCacheValues,
)
from max.nn.linear import Linear
from max.nn.norm import RMSNorm
from max.nn.sequential import ModuleList
from max.pipelines.lib.output_tail import (
    LogitRowsArg,
    LogitsHead,
    TailOutputs,
    TapRecorder,
    unified_tail,
)
from max.tensor import Tensor

from ...llama3_modulev3.layers.mlp import LlamaStackedMLP
from ...llama3_modulev3.layers.rotary_embedding import Llama3RotaryEmbedding
from ...llama3_modulev3.layers.transformer_block import LlamaTransformerBlock
from ...llama3_modulev3.model_config import Llama3Config

# Wrap scatter_nd_skip_oob_indices for use with V3 Tensors.
scatter_nd_skip_oob_indices = F.functional(_scatter_nd)


def merge_multimodal_embeddings(
    inputs_embeds: Tensor,
    multimodal_embeddings: Tensor,
    image_token_indices: Tensor,
) -> Tensor:
    """Merge multimodal embeddings into text embeddings at pre-computed indices.

    Uses scatter_nd_skip_oob_indices to place vision embeddings at positions
    specified by image_token_indices.

    Args:
        inputs_embeds: [num_tokens, hidden_size]
        multimodal_embeddings: [num_multimodal_tokens, hidden_size]
        image_token_indices: [num_multimodal_tokens]

    Returns:
        Copy of inputs_embeds with multimodal embeddings merged in.
    """
    indices_2d = F.unsqueeze(image_token_indices, -1)
    if multimodal_embeddings.dtype != inputs_embeds.dtype:
        multimodal_embeddings = F.cast(
            multimodal_embeddings, dtype=inputs_embeds.dtype
        )
    return scatter_nd_skip_oob_indices(
        input=inputs_embeds,
        updates=multimodal_embeddings,
        indices=indices_2d,
    )


class Idefics3TextModel(
    Module[
        [Tensor, PagedCacheValues, LogitRowsArg, Tensor, Tensor, Tensor],
        TailOutputs,
    ]
):
    """Idefics3 text model (ModuleV3).

    A Llama3-based decoder with multimodal embedding merging: image embeddings
    are scattered into text embeddings before running through transformer layers.
    """

    def __init__(
        self,
        config: Llama3Config,
        image_token_id: int,
    ) -> None:
        super().__init__()
        self.image_token_id = image_token_id

        # RoPE embedding (same construction as Llama3TextModel).
        rope = Llama3RotaryEmbedding(
            dim=config.hidden_size,
            n_heads=config.num_attention_heads,
            theta=config.rope_theta,
            max_seq_len=config.max_seq_len,
            device=config.devices[0].to_device(),
            head_dim=Llama3Config.get_head_dim_from_config(config),
            interleaved=config.interleaved_rope_weights,
            scaling_params=config.rope_scaling_params,
        )

        # Norm creation.
        if config.rms_norm_eps is None:
            raise ValueError(
                "rms_norm_eps cannot be None for model that uses RMSNorm."
            )
        create_norm = functools.partial(
            RMSNorm, config.hidden_size, eps=config.rms_norm_eps
        )

        self.embed_tokens = Embedding(config.vocab_size, dim=config.hidden_size)
        self.norm = create_norm()

        self.tie_word_embeddings = config.tie_word_embeddings
        if config.tie_word_embeddings:
            self.lm_head = None
        else:
            self.lm_head = Linear(
                in_dim=config.hidden_size,
                out_dim=config.vocab_size,
                bias=False,
            )

        # Build transformer layers.
        layers = []
        for i in range(config.num_hidden_layers):
            mlp: MLP | LlamaStackedMLP
            if config.stacked_mlp:
                mlp = LlamaStackedMLP(
                    hidden_dim=config.hidden_size,
                    feed_forward_length=config.intermediate_size,
                )
            else:
                mlp = MLP(
                    hidden_dim=config.hidden_size,
                    feed_forward_length=config.intermediate_size,
                )

            layers.append(
                LlamaTransformerBlock(
                    attention=AttentionWithRope(
                        rope=rope,
                        num_attention_heads=config.num_attention_heads,
                        num_key_value_heads=config.num_key_value_heads,
                        hidden_size=config.hidden_size,
                        kv_params=config.kv_params,
                        layer_idx=i,
                        scale=config.attention_multiplier,
                        has_bias=config.attention_bias,
                        stacked_qkv=config.stacked_qkv,
                        clip_qkv=config.clip_qkv,
                    ),
                    mlp=mlp,
                    input_layernorm=create_norm(),
                    post_attention_layernorm=create_norm(),
                    residual_multiplier=config.residual_multiplier,
                )
            )

        self.layers = ModuleList(layers)
        self.embedding_multiplier = config.embedding_multiplier
        self.logits_scaling = config.logits_scaling

    def _compute_logits(self, h: Tensor) -> Tensor:
        """Compute logits from hidden states, handling weight tying."""
        if self.tie_word_embeddings:
            return F.cast(h @ self.embed_tokens.weight.T, DType.float32)
        assert self.lm_head is not None
        return F.cast(self.lm_head(h), DType.float32)

    def forward(
        self,
        tokens: Tensor,
        kv_collection: PagedCacheValues,
        logit_rows: LogitRowsArg,
        input_row_offsets: Tensor,
        image_embeddings: Tensor,
        image_token_indices: Tensor,
    ) -> TailOutputs:
        """Runs the decoder over ``tokens``, merging the image embeddings."""
        # Get text embeddings and merge in image embeddings.
        h = self.embed_tokens(tokens)
        h = merge_multimodal_embeddings(
            inputs_embeds=h,
            multimodal_embeddings=image_embeddings,
            image_token_indices=image_token_indices,
        )

        if self.embedding_multiplier != 1.0:
            h = h * float(self.embedding_multiplier)

        # Run through transformer layers.
        for idx, layer in enumerate(self.layers):
            layer_idx_tensor = F.constant(idx, DType.uint32, device=h.device)
            h = layer(
                layer_idx_tensor,
                h,
                kv_collection,
                input_row_offsets=input_row_offsets,
            )

        head = LogitsHead(
            norm=self.norm,
            project=self._compute_logits,
            scaling=self.logits_scaling,
        )
        return unified_tail(
            h,
            logit_rows,
            TapRecorder(()),
            head,
            input_row_offsets=input_row_offsets,
        )


class Idefics3Language(Module[..., TailOutputs]):
    """Top-level language model wrapper (ModuleV3).

    Unflattens the variadic KV cache arguments and delegates to
    :class:`Idefics3TextModel`.
    """

    def __init__(
        self,
        config: Llama3Config,
        image_token_id: int,
        kv_params: KVCacheParamInterface,
    ) -> None:
        super().__init__()
        self.language_model = Idefics3TextModel(config, image_token_id)
        self.kv_params = kv_params

    def forward(
        self,
        tokens: Tensor,
        logit_rows: LogitRowsArg,
        input_row_offsets: Tensor,
        image_embeddings: Tensor,
        image_token_indices: Tensor,
        *variadic_args,
    ) -> TailOutputs:
        """Runs the language model over the tokens and the KV inputs."""
        symbolic_inputs = self.kv_params.unflatten_kv_inputs(
            iter(variadic_args)
        )
        kv_collections = tree.leaves(
            symbolic_inputs, leaf=KVCacheInputsPerDevice
        )

        return self.language_model(
            tokens,
            kv_collections[0],
            logit_rows,
            input_row_offsets,
            image_embeddings,
            image_token_indices,
        )
