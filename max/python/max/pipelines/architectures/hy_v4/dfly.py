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
"""The Hy4 VL DFly2 drafter (ModuleV3).

One parallel pass over the block ``[bonus, mask x N]`` of each request, then
N serial hidden-correction and ``lm_head`` steps. The drafter has no KV cache
and no indexer of its own: layer ``i`` reads and writes the MLA cache of
target layer ``dfly_target_kv_layers[i]`` and attends to that target layer's
top-k, followed by the block.
"""

from __future__ import annotations

from dataclasses import fields, replace
from functools import partial

from max import functional as F
from max.dtype import DType
from max.nn import Module
from max.nn.common_layers.kv_cache import PagedCacheValues
from max.nn.common_layers.quant_ops import is_fp8_block_quantized
from max.nn.kv_cache import KVCacheParams, MultiKVCacheParams
from max.nn.norm import RMSNorm
from max.nn.sequential import ModuleList
from max.pipelines.speculative.dfly import (
    DFlySupport,
    MTPFusion,
    block_sparse_rows,
    layer_slot,
    mlp_hidden_correction,
    narrow_draft_config,
    refuse_unsupported_dfly_keys,
)
from max.tensor import Tensor, default_dtype
from max.tensor.compilation import as_subgraph

from .layers.decoder import HYV4DecoderLayer
from .layers.mlp import HYV4MLP
from .model_config import HYV4VLConfig
from .mrope import mla_rope_tables

__all__ = ["HYV4DFlyDrafter", "draft_config"]

_SUPPORT = DFlySupport(
    mtp_fusion="slot0",
    enable_hidden_correction=True,
    enable_ihc=False,
    mlp_type="dense",
    attn_causal=True,
    context_local_window=None,
)
"""What the drafter's graph bakes, declared from its checkpoint's
``dfly_*`` keys and the code that reads them."""


def draft_config(
    config: HYV4VLConfig, num_draft_tokens: int, huggingface_config: object
) -> HYV4VLConfig:
    """Returns the target config narrowed to the drafter's layers.

    The shared narrowing computes the block size and the sparse-row
    width; this applies them to the model's own config. The drafter's
    block-FP8 checkpoint quantizes every attention projection, unlike
    the target's, so the coverage is set here.

    Args:
        config: The target's config.
        num_draft_tokens: The served number of draft tokens.
        huggingface_config: The drafter checkpoint's config, whose
            ``dfly_*`` keys are checked against the declaration above.

    Raises:
        ValueError: If a checked ``dfly_*`` key disagrees with what the
            drafter's graph bakes, or the served width, the bonus token
            plus ``num_draft_tokens``, passes the trained block.
    """
    refuse_unsupported_dfly_keys(
        {
            field.name: getattr(huggingface_config, f"dfly_{field.name}")
            for field in fields(DFlySupport)
            if hasattr(huggingface_config, f"dfly_{field.name}")
        },
        _SUPPORT,
    )
    n = config.dfly.num_hidden_layers
    plan = narrow_draft_config(
        block_size=config.dfly.block_size,
        target_index_topk=config.dfly.target_index_topk,
        num_draft_tokens=num_draft_tokens,
    )
    quant_config = config.quant_config
    if quant_config is not None and is_fp8_block_quantized(quant_config):
        quant_config = replace(
            quant_config, attn_quantized_layers=set(range(n))
        )
    return replace(
        config,
        quant_config=quant_config,
        dfly=replace(config.dfly, block_size=plan.block_size),
        num_hidden_layers=n,
        indexer_types=["shared"] * n,
        mlp_layer_types=["dense"] * n,
        index_topk=plan.index_topk,
        dfly_draft=True,
    )


class HYV4DFlyHiddenCorrection(HYV4MLP):
    """The shared :func:`mlp_hidden_correction` over a Hy4 MLP.

    The MLP maps the ``2 * hidden`` concat through ``hidden`` back to
    ``hidden`` (vLLM's ``hidden_correction_intermediate_size`` default).
    It keeps the Hy4 MLP's MXFP8 and sharded forward, which
    :class:`~max.pipelines.speculative.dfly.MLPHiddenCorrection` lacks.
    """

    def __init__(self, config: HYV4VLConfig) -> None:
        hidden = config.hidden_size
        quant = config.projection_quant_config
        super().__init__(2 * hidden, hidden, quant, out_dim=hidden)
        self.hidden_norm = RMSNorm(
            hidden, config.rms_norm_eps, multiply_before_cast=True
        )
        self.embed_norm = RMSNorm(
            hidden, config.rms_norm_eps, multiply_before_cast=True
        )

    def correct(self, hidden: Tensor, embeds: Tensor) -> Tensor:
        """Returns ``hidden`` corrected by the previous token's embedding."""
        return mlp_hidden_correction(
            self, self.hidden_norm, self.embed_norm, hidden, embeds
        )


class HYV4DFlyDrafter(Module[..., Tensor]):
    """The DFly2 drafter: five dense Hy4 layers without iHC or indexer.

    ``embed_tokens`` and ``lm_head`` are the target's; :meth:`propose` takes
    them. The weights are ``model.dfly_layers.*`` of the target's checkpoint,
    as ``hy_v4_dfly_weight_rules`` names them. On several devices the layers
    split as the target's do.

    Args:
        config: The draft config, from :func:`draft_config`.
    """

    def __init__(self, config: HYV4VLConfig) -> None:
        super().__init__()
        assert config.dfly_draft
        assert isinstance(config.kv_params, MultiKVCacheParams)
        mla = config.kv_params.children["mla"]
        assert isinstance(mla, KVCacheParams)
        self.page_size = mla.page_size
        self.width = config.dfly.block_size
        self.mask_token_id = config.dfly.mask_token_id
        self.kv_layers = tuple(config.dfly.target_kv_layers)
        self.index_topk = config.index_topk
        self.mrope_section = tuple(config.mrope_section)
        # Unquantized parameters are BF16, as the target decoder's are.
        with default_dtype(DType.bfloat16):
            self.layers = ModuleList[HYV4DecoderLayer](
                HYV4DecoderLayer(config, i, ihc=False)
                for i in range(config.num_hidden_layers)
            )
            for layer in self.layers:
                # The checkpoint stores the drafter's sinks BF16, the
                # target's float32; the attention widens them.
                attn = layer.self_attn
                attn.learnable_sink_param = Tensor.zeros(
                    attn.learnable_sink_param.shape, dtype=DType.bfloat16
                )
            self.final_norm = RMSNorm(
                config.hidden_size,
                config.rms_norm_eps,
                multiply_before_cast=True,
            )
            self.mtp_fusion = MTPFusion(
                hidden_size=config.hidden_size,
                rms_norm_eps=config.rms_norm_eps,
                norm_factory=partial(RMSNorm, multiply_before_cast=True),
            )
            self.hidden_correction = HYV4DFlyHiddenCorrection(config)
        if len(config.devices) > 1:
            for layer in self.layers:
                layer.shard()

    def forward(
        self,
        embeds: Tensor,
        target_topk: Tensor,
        kv_collection: PagedCacheValues,
        freqs_cis: Tensor,
        token_positions: Tensor,
        input_row_offsets: Tensor,
        batch_context_length: Tensor,
    ) -> Tensor:
        """Returns the final-normalized ``[batch * W, hidden]`` block states.

        Args:
            embeds: ``[batch * W, hidden]`` block embeddings, slot 0 fused.
            target_topk: ``[layers, batch, target_topk]`` int32 physical
                rows, one top-k per drafter layer, as
                :func:`block_sparse_rows` takes them.
            kv_collection: The target's MLA cache.
            freqs_cis: The target's rope table.
            token_positions: ``[3, batch * W]`` M-RoPE positions.
            input_row_offsets: ``[batch + 1]`` row offsets, W apart.
            batch_context_length: The host prefill buffer length, as
                ``HYV4TextModel.streams`` takes it.
        """
        freqs_cis, token_rope = mla_rope_tables(
            freqs_cis, token_positions, self.mrope_section
        )
        # A subgraph signature takes named dims only, not batch * W.
        h = F.rebind(embeds, [token_positions.shape[1], embeds.shape[1]])
        for i, layer in enumerate(self.layers):
            # Every drafter layer has the same kind, so they share a
            # subgraph and take their cache slot as an input.
            h, _ = as_subgraph(layer, name="dfly_layer")(
                h,
                layer_slot(self.kv_layers[i]),
                layer_slot(0),
                kv_collection,
                # Unread: a layer without an indexer has no indexer cache.
                kv_collection,
                freqs_cis,
                input_row_offsets,
                F.rebind(
                    block_sparse_rows(
                        target_topk[i],
                        kv_collection,
                        width=self.width,
                        index_topk=self.index_topk,
                        page_size=self.page_size,
                    ),
                    [h.shape[0], self.index_topk],
                ),
                batch_context_length,
                token_rope,
            )
        return self.final_norm(h)
