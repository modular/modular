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

"""Implements the GPT OSS model."""

from __future__ import annotations

import functools

from max import functional as F
from max.dtype import DType
from max.nn import Module
from max.nn.attention_mask import MHAMaskVariant
from max.nn.common_layers.embedding import VocabParallelEmbedding
from max.nn.common_layers.kv_cache import PagedCacheValues, kv_input_values
from max.nn.common_layers.linear import ColumnParallelLinear
from max.nn.common_layers.rotary_embedding import (
    YarnRotaryEmbedding,
    YarnScalingParams,
)
from max.nn.kv_cache import KVCacheParams, MultiKVCacheParams
from max.nn.outputs import ReturnLogits
from max.nn.sequential import ModuleList
from max.pipelines.lib import ModuleV3Outputs
from max.pipelines.lib.role_contracts import DecoderInputs, DecoderOutputs
from max.pipelines.speculative.driver import gather_variable_rows
from max.tensor import Tensor
from max.tensor.sharding import DeviceMapping, DeviceMesh

from .layers.attention import GptOssAttention
from .layers.moe import GptOssMoE
from .layers.rms_norm import GptOssRMSNorm
from .layers.transformer_block import GptOssTransformerBlock
from .model_config import GptOssConfig


class GptOssTextModel(
    Module[
        [Tensor, PagedCacheValues, PagedCacheValues, Tensor, Tensor],
        ModuleV3Outputs,
    ]
):
    """The GPT OSS language model.

    Decoder-only Transformer with MoE feed-forward, rotary embeddings (YARN),
    and mixed attention (full + sliding window).
    """

    def __init__(self, config: GptOssConfig, mesh: DeviceMesh) -> None:
        super().__init__()
        self.devices = config.devices
        self.mesh = mesh
        self.dtype = config.dtype

        # Create YARN scaling params if configured
        assert config.rope_scaling is not None, (
            "RoPE scaling is required for GPT-OSS models"
        )
        assert isinstance(config.rope_scaling, YarnScalingParams), (
            "Only YARN scaling is supported for GPT-OSS models"
        )
        yarn_scaling_params: YarnScalingParams = config.rope_scaling

        # RoPE with YARN scaling for full and window attention layers
        self.rope = YarnRotaryEmbedding(
            dim=config.hidden_size,
            n_heads=config.num_attention_heads,
            theta=config.rope_theta,
            max_seq_len=config.max_position_embeddings,
            device=self.mesh.devices[0],
            head_dim=config.head_dim,
            interleaved=False,
            scaling_params=yarn_scaling_params,
        )
        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size,
            dim=config.hidden_size,
        )

        self.norm = GptOssRMSNorm(
            config.hidden_size,
            config.rms_norm_eps,
        )

        self.lm_head = ColumnParallelLinear(
            in_dim=config.hidden_size,
            out_dim=config.vocab_size,
            bias=False,
        )

        create_norm = functools.partial(
            GptOssRMSNorm,
            config.hidden_size,
            eps=config.rms_norm_eps,
        )

        assert isinstance(config.kv_params, MultiKVCacheParams)
        kv_params_by_type: dict[str, KVCacheParams] = {}
        for layer_type_key, kv_params_leaf in config.kv_params.children.items():
            assert isinstance(kv_params_leaf, KVCacheParams)
            kv_params_by_type[layer_type_key] = kv_params_leaf

        layer_type_counts = {"sliding_attention": 0, "full_attention": 0}
        layers = []
        for i in range(config.num_hidden_layers):
            if i < len(config.layer_types):
                layer_type = config.layer_types[i]
            else:
                layer_type = "full_attention"
            mask_variant = (
                MHAMaskVariant.SLIDING_WINDOW_CAUSAL_MASK
                if layer_type == "sliding_attention"
                else MHAMaskVariant.CAUSAL_MASK
            )
            layer_idx_in_cache = layer_type_counts[layer_type]
            layer_type_counts[layer_type] += 1
            layers.append(
                GptOssTransformerBlock(
                    attention=GptOssAttention(
                        rope=self.rope,
                        num_attention_heads=config.num_attention_heads,
                        num_key_value_heads=config.num_key_value_heads,
                        hidden_size=config.hidden_size,
                        kv_params=kv_params_by_type[layer_type],
                        layer_idx=layer_idx_in_cache,
                        local_window_size=config.sliding_window,
                        has_bias=config.attention_bias,
                        mask_variant=mask_variant,
                    ),
                    mlp=GptOssMoE(config),
                    input_layernorm=create_norm(),
                    post_attention_layernorm=create_norm(),
                )
            )

        self._layer_kv_key = [
            config.layer_types[i]
            if i < len(config.layer_types)
            else "full_attention"
            for i in range(config.num_hidden_layers)
        ]

        self.dim = config.hidden_size
        self.n_heads = config.num_attention_heads
        self.layers = ModuleList(layers)
        self.kv_params = config.kv_params
        self.return_logits = config.return_logits

    def forward(
        self,
        tokens: Tensor,
        sliding_kv: PagedCacheValues,
        global_kv: PagedCacheValues,
        return_n_logits: Tensor,
        input_row_offsets: Tensor,
    ) -> ModuleV3Outputs:
        """Runs the text model over the tokens."""
        # One collective per input instead of a transfer per device: the
        # transfers wait across device streams from the host, which device
        # graph capture rejects.
        tokens = F.distributed_broadcast(tokens, self.mesh)
        input_row_offsets = F.distributed_broadcast(
            input_row_offsets, self.mesh
        )
        self.rope.freqs_cis = self.rope.freqs_cis.cast(self.dtype).to(self.mesh)

        h = self.embed_tokens(tokens)
        kv_by_type = {
            "sliding_attention": sliding_kv,
            "full_attention": global_kv,
        }
        # Run through transformer layers
        for idx, layer in enumerate(self.layers):
            h = layer(
                h,
                kv_by_type[self._layer_kv_key[idx]],
                input_row_offsets=input_row_offsets,
            )

        last_token_h = F.gather(h, input_row_offsets[1:] - 1, axis=0)
        last_logits = self._compute_logits(last_token_h)

        logits: Tensor | None = None
        offsets: Tensor | None = None
        if self.return_logits == ReturnLogits.VARIABLE:
            variable_h, offsets = gather_variable_rows(
                h, input_row_offsets, return_n_logits, self.mesh
            )
            logits = self._compute_logits(variable_h)
        elif self.return_logits == ReturnLogits.ALL:
            logits = self._compute_logits(h)
            offsets = input_row_offsets.local_shards[0]

        return ModuleV3Outputs(
            next_token_logits=last_logits, logits=logits, logit_offsets=offsets
        )

    def _compute_logits(self, h: Tensor) -> Tensor:
        """Returns float32 logits for ``h`` on the first device.

        The LM head shards the vocabulary across the TP mesh, so the
        allgather leaves every device with the full rows, and the graph
        returns only the first device's copy.
        """
        logits = F.allgather(self.lm_head(self.norm(h)), tensor_axis=-1)
        return F.cast(logits.local_shards[0], DType.float32)


class GptOss(Module[[DecoderInputs], DecoderOutputs]):
    """The GPT OSS decoder, registered for the ``DECODER`` role.

    Unflattens the hybrid KV inputs and delegates to
    :class:`GptOssTextModel`.
    """

    def __init__(self, config: GptOssConfig) -> None:
        super().__init__()
        assert config.runtime is not None
        self.mesh = config.runtime.mesh
        self.language_model = GptOssTextModel(config, self.mesh)
        self.config = config
        self.kv_params = config.kv_params

    def forward(self, inputs: DecoderInputs) -> DecoderOutputs:
        """Unflattens the hybrid KV leaves, then runs the text model."""
        kv_inputs = iter(kv_input_values(inputs.kv))
        assert isinstance(self.kv_params, MultiKVCacheParams)
        sliding_inputs, global_inputs = self.kv_params.unflatten_basic_kv_tree(
            kv_inputs
        )
        # Every device holds its own heads' cache, but tokens arrive on the
        # first device only, so the mapping comes from the mesh.
        kv_mapping = DeviceMapping.replicated(self.mesh)
        sliding_kv = PagedCacheValues.from_upstream(sliding_inputs, kv_mapping)
        global_kv = PagedCacheValues.from_upstream(global_inputs, kv_mapping)
        return self.language_model(
            inputs.tokens,
            sliding_kv,
            global_kv,
            inputs.return_n_logits,
            inputs.input_row_offsets,
        )
