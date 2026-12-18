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
"""The DFly drafter of Hy4-flash (ModuleV3).

DFly drafts a block in one pass: the committed token, then mask tokens.
Slot 0 fuses the target's final hidden state into its embedding. Each
layer is a dense Hy4 DSA layer without iHC. Its attention reads the latent
cache of one target layer at the positions that layer's indexer selected
for the last committed token, then the block's own rows, which it writes
into that cache past the committed tokens. A sequential head then corrects
each slot's hidden state with the embedding of the token drafted before it.
The math follows vLLM's ``vllm/models/hy_v4/nvidia/dfly.py``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

from max import functional as F
from max.driver import CPU
from max.dtype import DType
from max.graph.weights import WeightData
from max.nn import Module
from max.nn.common_layers.kv_cache import PagedCacheValues
from max.nn.kv_cache import KVCacheParams, MultiKVCacheParams
from max.nn.norm import RMSNorm
from max.nn.sequential import ModuleList
from max.pipelines.lib.interfaces.pipeline_model import ModelLoadContext
from max.pipelines.speculative import SpeculativeConfig
from max.pipelines.speculative.dfly import (
    DFlySupport,
    MLPHiddenCorrection,
    MTPFusion,
    checkpoint_dfly_keys,
    narrow_draft_config,
    refuse_unsupported_dfly_keys,
)
from max.tensor import Tensor, default_dtype
from max.tensor.compilation import as_subgraph

from .layers.attention import HYV4FlashAttention
from .layers.mlp import HYV4FlashMLP
from .model_config import DSA

__all__ = [
    "DSA_LATENT",
    "HYV4FlashDFly",
    "HYV4FlashDFlyConfig",
    "block_selection",
    "configure_dfly_draft",
    "dfly_draft_width",
]

DSA_LATENT = "dsa_latent"
"""The target's KV leaf the drafter reads and writes."""

_SUPPORT = DFlySupport(
    mtp_fusion="slot0",
    enable_hidden_correction=True,
    context_local_window=None,
)
"""What the drafter's graph bakes, declared from the checkpoint's ``dfly_*``
keys and the code that reads them."""


def block_selection(
    history: Tensor, anchor: Tensor, block_size: int, width: int
) -> tuple[Tensor, Tensor]:
    """Returns the positions each row reads and each request's slot bound.

    Row ``j`` of a request reads the target's selection for its last
    committed token, then the block's rows ``0`` through ``j``, then ``-1``.
    The block's rows sit at ``anchor`` onward. A block is one decode step of
    ``block_size`` rows per request. The kernel ends each row at its first
    ``-1``, so the rows stay packed: positions first, then ``-1``.

    Args:
        history: ``[batch, index_topk]`` int32, a target layer's selection
            for each request's last committed token: positions first, then
            ``-1``. Every position precedes the request's anchor.
        anchor: ``[batch]`` int32, each request's committed length.
        block_size: The block's rows per request.
        width: The row width, at least ``index_topk + block_size``.

    Returns:
        The ``[batch * block_size, width]`` int32 positions and the
        ``[batch]`` int32 slots the last row of each request fills.
    """
    topk = int(history.shape[1])
    count = F.sum((history >= 0).cast(DType.int32), axis=-1)
    anchor = F.rebind(anchor, [history.shape[0]]).reshape([-1, 1, 1])
    cols = F.arange(0, width, dtype=DType.int32, device=history.mesh)
    slot = F.arange(0, block_size, dtype=DType.int32, device=history.mesh)
    taken = F.gather(history, F.elementwise_min(cols, topk - 1), axis=1)
    offset = cols.reshape([1, 1, -1]) - count.unsqueeze(2)
    in_block = F.where(offset <= slot.reshape([1, -1, 1]), anchor + offset, -1)
    rows = F.where(offset < 0, taken.unsqueeze(1), in_block)
    return rows.reshape([-1, width]), (count + block_size).squeeze(1)


class HYV4FlashDFlyLayer(Module[..., Tensor]):
    """A pre-norm attention block and a dense SwiGLU, on one stream."""

    def __init__(self, config: HYV4FlashDFlyConfig) -> None:
        super().__init__()
        eps = config.rms_norm_eps
        self.input_layernorm = RMSNorm(config.hidden_size, eps=eps)
        # A target DSA layer's attention, without its indexer: the layer
        # reads the positions :func:`block_selection` lists. The drafter's
        # checkpoint stores its sinks in bfloat16.
        self.self_attn = HYV4FlashAttention(
            config,
            config.kv_params,
            config.num_attention_heads,
            sink_dtype=DType.bfloat16,
        )
        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=eps)
        self.mlp = HYV4FlashMLP(config.hidden_size, config.intermediate_size)

    def shard(self) -> None:
        """Splits attention by head and the MLP by width, as the target's."""
        self.self_attn.shard_heads()
        self.mlp.shard()

    def forward(
        self,
        h: Tensor,
        layer_slot: Tensor,
        kv_collection: PagedCacheValues,
        selected: Tensor,
        lengths: Tensor,
        freqs_cis: Tensor,
        row_offsets: Tensor,
        buffer_length: Tensor,
    ) -> Tensor:
        """Returns the layer's output stream.

        The arguments are :meth:`HYV4FlashAttention.forward_selected`'s.
        """
        h = h + self.self_attn.forward_selected(
            self.input_layernorm(h),
            layer_slot,
            kv_collection,
            selected,
            lengths,
            freqs_cis,
            row_offsets,
            buffer_length,
        )
        return h + self.mlp(self.post_attention_layernorm(h))


class HYV4FlashDFly(Module[..., Tensor]):
    """The drafter: slot-0 fusion, its layers, a norm and the correction.

    The embedding and LM head are the target's, which its proposer applies:
    :meth:`forward` takes the block's embeddings, and
    :attr:`hidden_correction` corrects each slot's hidden state with the
    embedding of the token drafted before it.

    Args:
        config: The drafter's config.
    """

    def __init__(self, config: HYV4FlashDFlyConfig) -> None:
        super().__init__()
        self.config = config
        self.width = config.block_size
        self.mask_token_id = config.mask_token_id
        eps = config.rms_norm_eps
        with default_dtype(DType.bfloat16):
            self.mtp_fusion = MTPFusion(
                hidden_size=config.hidden_size,
                rms_norm_eps=eps,
                norm_factory=RMSNorm,
            )
            self.layers = ModuleList[HYV4FlashDFlyLayer](
                HYV4FlashDFlyLayer(config) for _ in range(config.num_layers)
            )
            self.norm = RMSNorm(config.hidden_size, eps=eps)
            self.hidden_correction = MLPHiddenCorrection(
                hidden_size=config.hidden_size,
                intermediate_size=config.correction_intermediate_size,
                rms_norm_eps=eps,
                norm_factory=RMSNorm,
                quant_config=None,
            )
        if self.norm.weight.mesh.num_devices > 1:
            self.shard()

    def shard(self) -> None:
        """Splits the layers over the mesh as the target splits its own.

        The fusion, the correction and the norms stay replicated.
        """
        for layer in self.layers:
            layer.shard()

    def forward(
        self,
        block_embeds: Tensor,
        target_hidden: Tensor,
        history: Sequence[Tensor],
        kv_collection: PagedCacheValues,
        freqs_cis: Tensor,
        row_offsets: Tensor,
        buffer_length: Tensor,
    ) -> Tensor:
        """Returns the block's ``[batch * block_size, hidden]`` final norms.

        Args:
            block_embeds: ``[batch * block_size, hidden]``, each request's
                committed token's embedding, then the mask token's.
            target_hidden: ``[batch, hidden]``, the target's final normalized
                hidden state at each request's last committed token.
            history: Per draft layer, ``[batch, index_topk]`` int32, its
                target layer's selection for that token, as
                :func:`block_selection` takes it.
            kv_collection: The target's ``dsa_latent`` leaf at the committed
                length, where the block's rows start.
            freqs_cis: The target's DSA rotary table.
            row_offsets: ``[batch + 1]`` uint32, a stride of ``block_size``.
            buffer_length: ``[1]`` int32 host scalar, as the target's
                attention takes it.
        """
        config = self.config
        width = config.selection_width
        q, hidden = config.block_size, config.hidden_size
        # Every request holds a whole block.
        rows = block_embeds.shape[0]
        embeds = F.rebind(block_embeds, [(rows // q) * q, hidden]).reshape(
            [rows // q, q, hidden]
        )
        anchors = embeds[:, 0]
        fused = self.mtp_fusion(anchors, F.rebind(target_hidden, anchors.shape))
        h = F.concat([fused.unsqueeze(1), embeds[:, 1:]], axis=1).reshape(
            [-1, hidden]
        )
        h = F.rebind(h, block_embeds.shape)
        anchor = kv_collection.cache_lengths.cast(DType.int32)
        for layer, slot, selection in zip(
            self.layers, config.kv_slots, history, strict=True
        ):
            selected, lengths = block_selection(
                selection, anchor, config.block_size, width
            )
            h = as_subgraph(layer, name="dfly_layer")(
                h,
                F.constant(slot, DType.uint32, device=CPU()),
                kv_collection,
                F.rebind(selected, [h.shape[0], width]),
                lengths,
                freqs_cis,
                row_offsets,
                buffer_length,
            )
        return self.norm(h)


@dataclass(frozen=True, kw_only=True)
class HYV4FlashDFlyConfig:
    """The drafter's widths and the target state it reads."""

    hidden_size: int
    rms_norm_eps: float
    num_layers: int
    intermediate_size: int
    correction_intermediate_size: int
    num_attention_heads: int
    q_lora_rank: int
    kv_lora_rank: int
    qk_nope_head_dim: int
    qk_rope_head_dim: int
    v_head_dim: int
    kv_params: KVCacheParams
    """The target's ``dsa_latent`` leaf."""
    kv_slots: tuple[int, ...]
    """Each draft layer's target layer, as its slot in that leaf."""
    target_index_layers: tuple[int, ...]
    """The target layer whose selection each draft layer reads."""
    index_topk: int
    """The width of a target layer's selection."""
    mask_token_id: int
    block_size: int
    """The committed token and the slots drafted after it."""
    selection_width: int
    """The block row's key-list width, rounded up as the sparse kernels tile
    it."""

    @property
    def qk_head_dim(self) -> int:
        """The query and key width per head."""
        return self.qk_nope_head_dim + self.qk_rope_head_dim

    @property
    def cache_head_dim(self) -> int:
        """The width of a cached latent row."""
        return self.kv_lora_rank + self.qk_rope_head_dim

    @classmethod
    def from_checkpoint(
        cls,
        huggingface_config: Any,
        state_dict: Mapping[str, WeightData],
        kv_params: KVCacheParams,
    ) -> HYV4FlashDFlyConfig:
        """Reads the drafter off the checkpoint's config and its weights.

        The drafter's attention has the target's DSA widths. The checkpoint
        states no MLP widths, so they come from the weights.

        Args:
            huggingface_config: The checkpoint's config.
            state_dict: The drafter's weights, as its module names them.
            kv_params: The target's ``dsa_latent`` leaf.

        Raises:
            ValueError: If a target layer the drafter reads is not a DSA
                layer, the drafter reads one target layer twice, the
                checkpoint drafts no block, or its
                ``dfly_target_index_topk`` is not the target's
                ``index_topk``.
        """
        text = huggingface_config.text_config
        num_layers = int(huggingface_config.dfly_num_hidden_layers)
        kv_layers = tuple(huggingface_config.dfly_target_kv_layers)
        index_layers = tuple(huggingface_config.dfly_target_index_layer)
        for layers in (kv_layers, index_layers):
            if len(layers) != num_layers:
                raise ValueError(
                    f"DFly names {len(layers)} target layers for"
                    f" {num_layers} draft layers"
                )
        layer_types = list(text.layer_types)
        if any(layer_types[i] != DSA for i in kv_layers + index_layers):
            raise ValueError(
                "DFly reads only DSA target layers, got"
                f" {kv_layers} and {index_layers}"
            )
        if len(set(kv_layers)) != num_layers:
            raise ValueError(f"DFly reads a target layer twice: {kv_layers}")
        spec = getattr(huggingface_config, "speculative_config", None) or {}
        drafts = spec.get("num_speculative_tokens")
        if not isinstance(drafts, int) or drafts < 1:
            raise ValueError(
                "DFly needs speculative_config.num_speculative_tokens, the"
                f" block it was trained to draft, got {drafts!r}"
            )
        block_size = drafts + 1
        stated_topk = getattr(
            huggingface_config, "dfly_target_index_topk", None
        )
        if stated_topk is not None and stated_topk != text.index_topk:
            raise ValueError(
                f"the checkpoint's dfly_target_index_topk is {stated_topk},"
                f" but the target's index_topk is {text.index_topk}"
            )
        selection = narrow_draft_config(
            block_size=block_size,
            target_index_topk=text.index_topk,
            num_draft_tokens=block_size - 1,
        )
        return cls(
            hidden_size=text.hidden_size,
            rms_norm_eps=text.rms_norm_eps,
            num_layers=num_layers,
            intermediate_size=int(
                state_dict["layers.0.mlp.gate_proj.weight"].shape[0]
            ),
            correction_intermediate_size=int(
                state_dict["hidden_correction.gate_proj.weight"].shape[0]
            ),
            num_attention_heads=text.num_attention_heads,
            q_lora_rank=text.q_lora_rank,
            kv_lora_rank=text.kv_lora_rank,
            qk_nope_head_dim=text.qk_nope_head_dim,
            qk_rope_head_dim=text.qk_rope_head_dim,
            v_head_dim=text.v_head_dim,
            kv_params=kv_params,
            # A layer's slot in the leaf counts the DSA layers before it.
            kv_slots=tuple(layer_types[:i].count(DSA) for i in kv_layers),
            target_index_layers=index_layers,
            index_topk=text.index_topk,
            mask_token_id=int(huggingface_config.dfly_mask_token_id),
            block_size=block_size,
            selection_width=selection.index_topk,
        )


def configure_dfly_draft(
    context: ModelLoadContext, state_dict: Mapping[str, WeightData]
) -> HYV4FlashDFlyConfig:
    """Finalizes the drafter's config against the adapted checkpoint.

    The drafter has no cache of its own: ``context`` carries the target's
    leaves, and the drafter runs over its ``dsa_latent`` one. The block runs
    at the served width, the committed token and the drafts a step verifies,
    because the target's leaves reserve only those positions past the
    committed length.

    Raises:
        ValueError: If a checkpoint ``dfly_*`` key disagrees with what the
            drafter's graph bakes, or the served width passes the trained
            block.
    """
    target = context.kv_params
    assert isinstance(target, MultiKVCacheParams)
    leaf = target.children[DSA_LATENT]
    assert isinstance(leaf, KVCacheParams)
    speculative = context.pipeline_config.speculative
    assert speculative is not None
    huggingface_config = context.pipeline_config.model.huggingface_config
    refuse_unsupported_dfly_keys(
        checkpoint_dfly_keys(huggingface_config),
        _SUPPORT,
    )
    config = HYV4FlashDFlyConfig.from_checkpoint(
        huggingface_config, state_dict, leaf
    )
    plan = narrow_draft_config(
        block_size=config.block_size,
        target_index_topk=config.index_topk,
        num_draft_tokens=speculative.draft_width,
    )
    return replace(
        config, block_size=plan.block_size, selection_width=plan.index_topk
    )


def dfly_draft_width(
    speculative: SpeculativeConfig,
    target_huggingface_config: Any,
    draft_huggingface_config: Any,
) -> int:
    """Returns how many drafts a step runs and verifies.

    The checkpoint trains a block of the committed token and
    ``speculative_config.num_speculative_tokens`` drafts. A step may run
    fewer of them, and the block then runs at that width.

    Raises:
        ValueError: If more drafts are requested than the block holds.
    """
    del draft_huggingface_config
    spec = getattr(target_huggingface_config, "speculative_config", None) or {}
    trained = int(spec.get("num_speculative_tokens", 0))
    requested = speculative.num_speculative_tokens
    if requested is None:
        return trained
    if not 1 <= requested <= trained:
        raise ValueError(
            f"The DFly block holds {trained} drafts; got"
            f" num_speculative_tokens={requested}"
        )
    return requested
