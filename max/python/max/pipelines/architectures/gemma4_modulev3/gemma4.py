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

"""Implements the Gemma4 text model using the ModuleV3 API."""

from __future__ import annotations

from collections.abc import Sequence

from max import functional as F
from max.dtype import DType
from max.nn import Module
from max.nn._graph_group import CollectiveRegions
from max.nn.activation import GatedActivation
from max.nn.common_layers.kv_cache import PagedCacheValues, kv_input_values
from max.nn.common_layers.linear import ColumnParallelLinear
from max.nn.common_layers.mlp import MLP
from max.nn.common_layers.quant_linear import (
    QuantizedMLP,
    tensor_parallel_mlp,
)
from max.nn.common_layers.rotary_embedding import RotaryEmbedding
from max.nn.kv_cache import (
    KVCacheParamInterface,
    KVCacheParams,
    MultiKVCacheParams,
)
from max.nn.sequential import ModuleDict
from max.pipelines.lib.output_tail import (
    LogitRowsArg,
    LogitsHead,
    TailOutputs,
    TailRows,
    TapRecorder,
    gather_vocabulary,
    no_norm,
    unified_tail,
)
from max.pipelines.lib.vlm_utils import F_merge_multimodal_embeddings
from max.tensor import Tensor
from max.tensor.sharding import DeviceMapping, DeviceMesh

from .layers.attention import Gemma4Attention
from .layers.moe import Gemma4MoE
from .layers.rms_norm import Gemma4RMSNorm
from .layers.rotary_embedding import ProportionalRotaryEmbedding
from .layers.scaled_word_embedding import ScaledEmbedding
from .layers.transformer_block import Gemma4TransformerBlock
from .model_config import Gemma4ForConditionalGenerationConfig


class Gemma4TextModel(Module[..., TailOutputs | tuple[Tensor, ...]]):
    """The Gemma4 language model (text-only)."""

    def __init__(
        self,
        config: Gemma4ForConditionalGenerationConfig,
        mesh: DeviceMesh,
    ) -> None:
        super().__init__()
        text_config = config.text_config
        self.mesh = mesh
        # Under NVFP4, config.dtype is packed uint8; rope freqs_cis and
        # the attention path must run in the checkpoint's unquantized
        # dtype (BF16), matching the graph arch's unquantized_dtype.
        self.dtype = (
            config.unquantized_dtype
            if text_config.quant_config is not None
            else config.dtype
        )
        device = mesh.devices[0]

        self.rope_local = RotaryEmbedding(
            dim=text_config.hidden_size,
            n_heads=text_config.num_attention_heads,
            theta=text_config.sliding_window_rope_theta,
            max_seq_len=text_config.max_position_embeddings,
            device=device,
            head_dim=text_config.head_dim,
            interleaved=False,
        )
        self.rope_global = ProportionalRotaryEmbedding(
            dim=text_config.hidden_size,
            n_heads=text_config.num_attention_heads,
            theta=text_config.global_rope_theta,
            max_seq_len=text_config.max_position_embeddings,
            device=device,
            head_dim=text_config.global_head_dim,
            interleaved=False,
            scaling_params=text_config.global_rope_scaling,
        )

        # A pipeline stage builds only its layers, under their global names.
        # Only the first embeds and only the last scores; the last also embeds
        # for a tied head or the MTP assistant.
        ids = config.layer_ids
        self.first = ids.start == 0
        self.last = ids.stop == text_config.num_hidden_layers
        if self.first or self.last:
            self.embed_tokens = ScaledEmbedding(
                text_config.vocab_size,
                dim=text_config.hidden_size,
                embed_scale=text_config.hidden_size**0.5,
            )
        if self.last:
            self.norm = Gemma4RMSNorm(
                text_config.hidden_size, eps=text_config.rms_norm_eps
            )

        self.tie_word_embeddings = config.tie_word_embeddings
        if config.tie_word_embeddings or not self.last:
            self.lm_head = None
        else:
            self.lm_head = ColumnParallelLinear(
                in_dim=text_config.hidden_size,
                out_dim=text_config.vocab_size,
                bias=False,
            )
        self.logit_softcapping = text_config.final_logit_softcapping

        assert isinstance(config.kv_params, MultiKVCacheParams)
        kv_params_by_type: dict[str, KVCacheParams] = {}
        for layer_type_key, kv_params_leaf in config.kv_params.children.items():
            assert isinstance(kv_params_leaf, KVCacheParams)
            kv_params_by_type[layer_type_key] = kv_params_leaf

        layer_type_counts = {"sliding_attention": 0, "full_attention": 0}
        quant_config = text_config.quant_config
        layers: dict[str, Gemma4TransformerBlock] = {}
        for i in ids:
            layer_type = text_config.layer_types[i]
            is_sliding = layer_type == "sliding_attention"
            layer_idx_in_cache = layer_type_counts[layer_type]
            layer_type_counts[layer_type] += 1

            # Per-layer quantization: modelopt's ignore globs can exempt
            # individual MLPs or attentions (the first-party NVFP4
            # checkpoint keeps every self_attn BF16). Quantized MLPs use
            # the shared ModuleV3 quant layers, whose concat-based gate/up
            # fusion is exact because modelopt emits one shared global
            # scale per fused group.
            nvfp4_config = (
                quant_config
                if quant_config is not None and quant_config.is_nvfp4
                else None
            )
            attn_quantized = (
                nvfp4_config is not None
                and i in nvfp4_config.attn_quantized_layers
            )

            moe_block: Gemma4MoE | None = None
            if text_config.enable_moe_block:
                moe_block = Gemma4MoE(
                    hidden_dim=text_config.hidden_size,
                    num_experts=text_config.num_experts,
                    num_experts_per_token=text_config.top_k_experts,
                    moe_dim=text_config.moe_intermediate_size,
                    eps=text_config.rms_norm_eps,
                    activation=GatedActivation(text_config.hidden_activation),
                    quant_config=nvfp4_config,
                )

            # An NVFP4 MoE checkpoint quantizes only the experts; its dense
            # MLP stays BF16.
            mlp: Module[[Tensor], Tensor]
            ffn_scale = 1.0
            if (
                nvfp4_config is not None
                and moe_block is None
                and i in nvfp4_config.mlp_quantized_layers
            ):
                quantized_mlp = QuantizedMLP(
                    hidden_dim=text_config.hidden_size,
                    feed_forward_length=text_config.intermediate_size,
                    activation_function=text_config.hidden_activation,
                    quant_config=nvfp4_config,
                )
                if mesh.num_devices > 1:
                    # col_parallel/row_parallel mark the gate/up/down
                    # weights' sharding intent; QuantizedMLP.forward's
                    # matmuls pick up the matching sharding rules.
                    quantized_mlp = tensor_parallel_mlp(quantized_mlp)
                mlp = quantized_mlp
            else:
                if self.dtype == DType.float16:
                    ffn_scale = 1.0 / text_config.ffn_fp16_loss_scale
                mlp = MLP(
                    hidden_dim=text_config.hidden_size,
                    feed_forward_length=text_config.intermediate_size,
                    activation_function=text_config.hidden_activation,
                    up_scale=ffn_scale,
                )

            layers[str(i)] = Gemma4TransformerBlock(
                attention=Gemma4Attention(
                    rope_global=self.rope_global,
                    rope_local=self.rope_local,
                    num_attention_heads=text_config.num_attention_heads,
                    num_key_value_heads=(text_config.num_key_value_heads),
                    num_global_key_value_heads=(
                        text_config.num_global_key_value_heads
                    ),
                    attention_k_eq_v=text_config.attention_k_eq_v,
                    hidden_size=text_config.hidden_size,
                    kv_params=kv_params_by_type[layer_type],
                    layer_idx_in_cache=layer_idx_in_cache,
                    is_sliding=is_sliding,
                    qk_norm_eps=text_config.rms_norm_eps,
                    local_window_size=text_config.sliding_window,
                    quant_config=(quant_config if attn_quantized else None),
                ),
                mlp=mlp,
                hidden_size=text_config.hidden_size,
                rms_norm_eps=text_config.rms_norm_eps,
                moe_block=moe_block,
                # rms_norm(c * y, c**2 * eps) == rms_norm(y, eps), so
                # the post-FFN norm cancels the scale exactly.
                post_feedforward_norm_eps=(
                    text_config.rms_norm_eps * ffn_scale**2
                ),
            )
        self.layers = ModuleDict(layers)
        self._layer_kv_key = [text_config.layer_types[i] for i in ids]
        self.taps = text_config.taps
        self.logit_row_kind = text_config.logit_row_kind

    def _compute_logits(self, h: Tensor) -> Tensor:
        if self.tie_word_embeddings:
            outputs = F.allgather(
                h @ self.embed_tokens.weight.T, tensor_axis=-1
            )
        else:
            assert self.lm_head is not None
            outputs = gather_vocabulary(self.lm_head(h))
        outputs = outputs.cast(DType.float32)
        if self.logit_softcapping:
            cap = self.logit_softcapping
            outputs = F.tanh(outputs / cap) * cap
        return outputs

    def head(self) -> LogitsHead:
        """Returns the final norm and projection that make the logits."""
        return LogitsHead(norm=self.norm, project=self._compute_logits)

    def prepare_freq_cis(self, mesh: DeviceMesh) -> None:
        """Computes the rotary frequencies for the global and local rope."""
        self.rope_global.freqs_cis = self.rope_global.freqs_cis.cast(
            self.dtype
        ).to(mesh)
        self.rope_local.freqs_cis = self.rope_local.freqs_cis.cast(
            self.dtype
        ).to(mesh)

    def forward(
        self,
        tokens: Tensor,
        sliding_kv: PagedCacheValues,
        global_kv: PagedCacheValues,
        logit_rows: LogitRowsArg,
        input_row_offsets: Tensor,
        image_embeddings: Tensor | None,
        image_token_indices: Tensor | None,
        boundary: Sequence[Tensor] | None = None,
        collective_regions: CollectiveRegions[Tensor] | None = None,
    ) -> TailOutputs | tuple[Tensor, ...]:
        """Runs the text model over the tokens and image embeddings.

        The image inputs are ``None`` in a graph that takes none. A pipeline
        stage after the first starts from ``boundary``, each device's hidden
        states from the previous stage. A stage before the last returns its
        own, in the same form, in place of the logits. With
        ``collective_regions``, each layer runs the all-reduces whose shape
        allows it as one op per device.
        """
        # Stage on every device with one collective each. A plain transfer
        # per device lowers to mgp.buffer.device_to_device wrapped in
        # mgp.device_wait on both sides (a host-enqueued cross-device stream
        # wait), which is illegal inside device-graph capture
        # (CUDA_ERROR_STREAM_CAPTURE_MERGE). The broadcast lowers to a
        # signal-buffer kernel instead. Mirrors the V2 model's staging
        # (gemma4/model.py:389-394).
        tokens = F.distributed_broadcast(tokens, self.mesh)
        if not input_row_offsets.is_distributed:
            input_row_offsets = F.distributed_broadcast(
                input_row_offsets, self.mesh
            )
        images = None
        # Only the first pipeline stage merges images; later ones ignore them.
        if (
            self.first
            and image_embeddings is not None
            and image_token_indices is not None
        ):
            images = (
                F.distributed_broadcast(image_embeddings, self.mesh),
                F.distributed_broadcast(image_token_indices, self.mesh),
            )
        if self.first:
            h = self.embed_tokens(tokens)
        else:
            assert boundary is not None
            h = Tensor.from_shard_values(
                boundary, DeviceMapping.replicated(self.mesh)
            )
        self.prepare_freq_cis(self.mesh)

        # Scatter the vision tower's soft tokens over their placeholder
        # positions, after the sqrt(hidden) embedding scale: image
        # embeddings arrive pre-scaled.
        # Out-of-bounds indices are skipped, so an empty (text-only or decode)
        # batch is a no-op.
        if images is not None:
            embeddings, indices = images
            h = F_merge_multimodal_embeddings(
                h, embeddings.cast(h.dtype), indices
            )

        kv_by_type = {
            "sliding_attention": sliding_kv,
            "full_attention": global_kv,
        }
        recorder = TapRecorder(self.taps)
        for idx, (name, layer) in enumerate(self.layers.items()):
            h = recorder(
                int(name),
                layer(
                    h,
                    kv_by_type[self._layer_kv_key[idx]],
                    input_row_offsets=input_row_offsets,
                    collective_regions=collective_regions,
                ),
            )
        if not self.last:
            return tuple(h.local_shards)

        head = self.head()
        if self.taps and all(
            tap.final_norm and tap.layers == (-1,) for tap in self.taps
        ):
            # The verify tap and the logits read the same normed rows, so
            # the norm runs once over the window.
            h = recorder.final = self.norm(h)
            head = LogitsHead(
                norm=None,
                project=self._compute_logits,
                tap_norm=no_norm,
            )
        return unified_tail(
            h,
            logit_rows,
            recorder,
            head,
            rows=TailRows(self.logit_row_kind),
            input_row_offsets=input_row_offsets,
        )


class Gemma4(Module[..., TailOutputs | tuple[Tensor, ...]]):
    """Top-level wrapper: unflattens the two-cache KV tree, delegates."""

    def __init__(
        self,
        config: Gemma4ForConditionalGenerationConfig,
        kv_params: KVCacheParamInterface,
        mesh: DeviceMesh,
    ) -> None:
        super().__init__()
        self.language_model = Gemma4TextModel(config, mesh)
        self.config = config
        self.kv_params = kv_params
        self.mesh = mesh

    def forward(
        self,
        tokens: Tensor,
        logit_rows: LogitRowsArg,
        input_row_offsets: Tensor,
        image_embeddings: Tensor | None,
        image_token_indices: Tensor | None,
        *variadic_args,
        boundary: Sequence[Tensor] | None = None,
        collective_regions: CollectiveRegions[Tensor] | None = None,
    ) -> TailOutputs | tuple[Tensor, ...]:
        """Runs the decoder and the vision tower together."""
        assert isinstance(self.kv_params, MultiKVCacheParams)
        kv_inputs = iter(kv_input_values(variadic_args))
        sliding_inputs, global_inputs = self.kv_params.unflatten_basic_kv_tree(
            kv_inputs
        )
        # Each device owns a whole KV cache, so the shards are replicated
        # over the TP mesh rather than sharded over it. tokens.mapping would
        # be wrong here: the primary inputs are broadcast, not distributed,
        # so their mapping is single-device.
        kv_mapping = DeviceMapping.replicated(self.mesh)
        sliding_kv = PagedCacheValues.from_upstream(sliding_inputs, kv_mapping)
        global_kv = PagedCacheValues.from_upstream(global_inputs, kv_mapping)
        return self.language_model(
            tokens,
            sliding_kv,
            global_kv,
            logit_rows,
            input_row_offsets,
            image_embeddings,
            image_token_indices,
            boundary=boundary,
            collective_regions=collective_regions,
        )
