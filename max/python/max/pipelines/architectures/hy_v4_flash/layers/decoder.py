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
"""The Hy4-flash decoder layer (ModuleV3)."""

from __future__ import annotations

from max.nn import Module
from max.nn.common_layers.kv_cache import PagedCacheValues
from max.nn.norm import RMSNorm
from max.tensor import Tensor

from ..model_config import HYV4FlashConfig
from .attention import HYV4FlashAttention
from .engram import EngramBatch, HYV4FlashEngram
from .hyper_connection import HYV4FlashHyperConnection, write_back
from .indexer import IndexCaches
from .mlp import HYV4FlashMLP
from .moe import HYV4FlashMoE

__all__ = ["HYV4FlashDecoderLayer"]


class HYV4FlashDecoderLayer(Module[..., tuple[Tensor, ...]]):
    """An optional Engram block, then attention and an MLP or MoE.

    Each of the two sublayers sits inside an iHC residual site:
    ``hc -> norm -> sublayer -> write_back`` over
    ``[tokens, hc_mult, hidden]`` streams. A site's write-back runs in the
    next site's kernel, so the layer takes the previous layer's last
    sublayer output and gates and returns its own.

    Args:
        config: The model config.
        layer_idx: The decoder layer, which picks its attention type, its
            MLP type and whether it carries an Engram block.
    """

    def __init__(self, config: HYV4FlashConfig, layer_idx: int) -> None:
        super().__init__()
        self.returns_selection = layer_idx in config.selection_layers
        self.input_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(
            config.hidden_size, config.rms_norm_eps
        )
        self.self_attn = HYV4FlashAttention.for_layer(config, layer_idx)
        self.mlp: HYV4FlashMoE | HYV4FlashMLP = (
            HYV4FlashMoE(config)
            if config.mlp_layer_types[layer_idx] == "sparse"
            else HYV4FlashMLP(config.hidden_size, config.intermediate_size)
        )
        # A MoE block norms the sum of its branches itself.
        self.post_mlp_layernorm = (
            RMSNorm(config.hidden_size, config.rms_norm_eps)
            if config.mlp_layer_types[layer_idx] == "dense"
            else None
        )
        self.hc_attn = HYV4FlashHyperConnection(config)
        self.hc_mlp = HYV4FlashHyperConnection(config)
        self.engram_layer = (
            HYV4FlashEngram(config, layer_idx)
            if layer_idx in config.engram_layers
            else None
        )

    def shard(self) -> None:
        """Splits attention by head and the MLP or MoE by width."""
        self.self_attn.shard_heads()
        self.mlp.shard()

    def forward(
        self,
        h: Tensor,
        pending: tuple[Tensor, Tensor] | None,
        layer_slot: Tensor,
        index_slot: Tensor,
        kv_collection: PagedCacheValues,
        index_caches: IndexCaches | None,
        freqs_cis: Tensor,
        row_offsets: Tensor,
        buffer_length: Tensor,
        window: tuple[Tensor, Tensor] | None,
        position: Tensor,
        engram: EngramBatch | None,
        engram_table: Tensor | None,
    ) -> tuple[Tensor, ...]:
        """Returns ``(streams, y, gates)``, with ``y`` not yet written back.

        ``pending`` is the previous layer's ``(y, gates)``, which this layer
        writes into ``h``; :func:`write_back` writes the returned pair.
        ``layer_slot`` and ``index_slot`` are the layer's host-side cache
        slots, and ``window`` the sliding-window layers' shared selection, as
        :meth:`HYV4FlashAttention.forward` takes them.
        ``engram`` is the batch the Engram kernel hashes and ``engram_table``
        the layer's table, for a layer with an Engram block. A layer in
        ``config.selection_layers`` also returns the positions its attention
        read.
        """
        if self.engram_layer is not None:
            assert engram is not None and engram_table is not None
            if pending is not None:
                h = write_back(h, *pending)
                pending = None
            h = self.engram_layer(h, engram, engram_table)

        h, gates, x = self.hc_attn(h, self.input_layernorm, pending)
        y, selected = self.self_attn(
            x,
            layer_slot,
            index_slot,
            kv_collection,
            index_caches,
            freqs_cis,
            row_offsets,
            buffer_length,
            window,
            position,
        )
        h, gates, x = self.hc_mlp(h, self.post_attention_layernorm, (y, gates))
        y = self.mlp(x)
        if self.post_mlp_layernorm is not None:
            y = self.post_mlp_layernorm(y)
        if self.returns_selection:
            return h, y, gates, selected
        return h, y, gates
