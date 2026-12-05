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

from collections.abc import Sequence

from max import functional as F
from max.driver import CPU
from max.dtype import DType
from max.nn import Linear, Module
from max.nn.common_layers.kv_cache import PagedCacheValues
from max.nn.norm import RMSNorm
from max.nn.sequential import ModuleList
from max.tensor import Tensor, default_dtype
from max.tensor.compilation import as_subgraph

from ..hy_v4_flash.layers.attention import HYV4FlashAttention
from ..hy_v4_flash.layers.mlp import HYV4FlashMLP
from .model_config import HYV4FlashDFlyConfig

__all__ = ["HYV4FlashDFly", "block_selection"]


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


class HYV4FlashDFlyFusion(Module[[Tensor, Tensor], Tensor]):
    """Fuses the target's final hidden state into slot 0's embedding."""

    def __init__(self, hidden_size: int, eps: float) -> None:
        super().__init__()
        self.enorm = RMSNorm(hidden_size, eps=eps)
        self.hnorm = RMSNorm(hidden_size, eps=eps)
        self.eh_proj = Linear(2 * hidden_size, hidden_size, bias=False)
        self.gate = Tensor.zeros([hidden_size])

    def forward(self, anchors: Tensor, target_hidden: Tensor) -> Tensor:
        """Returns ``anchors + gate * eh_proj([enorm(anchors); hnorm(h)])``."""
        fused = self.eh_proj(
            F.concat([self.enorm(anchors), self.hnorm(target_hidden)], axis=-1)
        )
        return anchors + self.gate * fused


class HYV4FlashDFlyHiddenCorrection(Module[[Tensor, Tensor], Tensor]):
    """Conditions a slot's hidden state on the token drafted before it."""

    def __init__(
        self, hidden_size: int, intermediate_size: int, eps: float
    ) -> None:
        super().__init__()
        self.hidden_norm = RMSNorm(hidden_size, eps=eps)
        self.embed_norm = RMSNorm(hidden_size, eps=eps)
        self.gate_proj = Linear(2 * hidden_size, intermediate_size, bias=False)
        self.up_proj = Linear(2 * hidden_size, intermediate_size, bias=False)
        self.down_proj = Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, hidden: Tensor, previous_embed: Tensor) -> Tensor:
        """Returns ``hidden`` plus a SwiGLU of it and ``previous_embed``."""
        z = F.concat(
            [self.hidden_norm(hidden), self.embed_norm(previous_embed)],
            axis=-1,
        )
        return hidden + self.down_proj(
            F.silu(self.gate_proj(z)) * self.up_proj(z)
        )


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
    :meth:`forward` takes the block's embeddings, and :meth:`correct` returns
    the hidden state the head scores.

    Args:
        config: The drafter's config.
    """

    def __init__(self, config: HYV4FlashDFlyConfig) -> None:
        super().__init__()
        self.config = config
        eps = config.rms_norm_eps
        with default_dtype(DType.bfloat16):
            self.mtp_fusion = HYV4FlashDFlyFusion(config.hidden_size, eps)
            self.layers = ModuleList[HYV4FlashDFlyLayer](
                HYV4FlashDFlyLayer(config) for _ in range(config.num_layers)
            )
            self.norm = RMSNorm(config.hidden_size, eps=eps)
            self.hidden_correction = HYV4FlashDFlyHiddenCorrection(
                config.hidden_size, config.correction_intermediate_size, eps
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

    def correct(self, hidden: Tensor, previous_embed: Tensor) -> Tensor:
        """Returns a slot's hidden state, conditioned on the token before it.

        Args:
            hidden: ``[batch, hidden]``, a slot's rows of :meth:`forward`.
            previous_embed: ``[batch, hidden]``, the embedding of the token
                the slot before it holds.
        """
        return self.hidden_correction(hidden, previous_embed)
