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
"""The Hy4-flash text model (ModuleV3)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from functools import partial

from max import functional as F
from max.driver import CPU
from max.dtype import DType
from max.nn import Embedding, Linear, Module
from max.nn.common_layers.kv_cache import PagedCacheValues
from max.nn.common_layers.linear import col_parallel
from max.nn.common_layers.rotary_embedding import RotaryEmbedding
from max.nn.norm import RMSNorm
from max.nn.sequential import ModuleList
from max.pipelines.lib.output_tail import (
    LogitRowsArg,
    LogitsHead,
    TailOutputs,
    TapRecorder,
    no_norm,
    unified_tail,
)
from max.tensor import Tensor
from max.tensor.compilation import as_subgraph

from .layers.attention import window_indices, window_lengths
from .layers.decoder import HYV4FlashDecoderLayer
from .layers.engram import EngramBatch
from .layers.hyper_connection import HYV4FlashHyperHead, write_back
from .layers.indexer import IndexCaches, ragged_positions
from .model_config import DSA, HYV4FlashConfig

__all__ = ["HYV4FlashTextModel"]


def _slot(index: int) -> Tensor:
    return F.constant(index, DType.uint32, device=CPU())


def _round_through_bfloat16(table: Tensor) -> Tensor:
    """Rounds a float32 table to the bfloat16 grid, keeping float32.

    The reference rotates with cos and sin it has cast to bfloat16.
    """
    return table.cast(DType.bfloat16).cast(DType.float32)


class HYV4FlashTextModel(Module[..., TailOutputs]):
    """Embedding, iHC decoder stack, iHC head, norm and float32-out head."""

    def __init__(self, config: HYV4FlashConfig) -> None:
        super().__init__()
        self.config = config
        self.taps = config.taps
        device = config.devices[0].to_device()
        self.rope_dsa = RotaryEmbedding(
            dim=config.qk_rope_head_dim,
            n_heads=1,
            theta=config.rope_theta_dsa,
            max_seq_len=config.max_seq_len,
            device=device,
        )
        self.rope_swa = RotaryEmbedding(
            dim=config.qk_rope_head_dim,
            n_heads=1,
            theta=config.rope_theta_swa,
            max_seq_len=config.max_seq_len,
            device=device,
        )
        self.embed_tokens = Embedding(config.vocab_size, dim=config.hidden_size)
        self.layers = ModuleList[HYV4FlashDecoderLayer](
            HYV4FlashDecoderLayer(config, i)
            for i in range(config.num_hidden_layers)
        )
        self.hc_head = HYV4FlashHyperHead(config)
        self.norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.lm_head = Linear(config.hidden_size, config.vocab_size, bias=False)

    def shard(self) -> None:
        """Splits attention, the MLPs and ``lm_head`` over the mesh.

        Attention splits by head, every MLP and the routed experts by width,
        and ``lm_head`` by vocabulary row. The embedding, the iHC weights,
        the Engram blocks, the indexers, the routers and the norms stay
        replicated.
        """
        for layer in self.layers:
            layer.shard()
        col_parallel(self.lm_head)

    def _subgraph_name(self, layer_idx: int) -> str:
        """Names the subgraph a layer shares with the layers of its kind.

        An Engram layer's table has its own row count, so it has a subgraph
        of its own.
        """
        config = self.config
        attention = "dsa" if config.layer_types[layer_idx] == DSA else "swa"
        name = f"{attention}_{config.mlp_layer_types[layer_idx]}_layer"
        if layer_idx in config.engram_layers:
            name += f"_engram{layer_idx}"
        if layer_idx in config.selection_layers:
            name += "_selection"
        return name

    def forward(
        self,
        tokens: Tensor,
        logit_rows: LogitRowsArg,
        input_row_offsets: Tensor,
        batch_context_length: Tensor,
        dsa_cache: PagedCacheValues,
        swa_cache: PagedCacheValues,
        index_caches: IndexCaches,
        engram_lookback: Tensor,
        engram_tables: Sequence[Tensor],
    ) -> TailOutputs:
        """Runs the decoder stack and projects to logits.

        The arguments after ``logit_rows`` are :meth:`streams`'.
        """
        streams, selections = self.streams(
            tokens,
            input_row_offsets,
            batch_context_length,
            dsa_cache,
            swa_cache,
            index_caches,
            engram_lookback,
            engram_tables,
        )
        return self._outputs(streams, logit_rows, input_row_offsets, selections)

    def streams(
        self,
        tokens: Tensor,
        input_row_offsets: Tensor,
        batch_context_length: Tensor,
        dsa_cache: PagedCacheValues,
        swa_cache: PagedCacheValues,
        index_caches: IndexCaches,
        engram_lookback: Tensor,
        engram_tables: Sequence[Tensor],
    ) -> tuple[Tensor, dict[int, Tensor]]:
        """Runs the decoder stack.

        Args:
            tokens: The batch's ragged token ids.
            input_row_offsets: ``[batch + 1]`` uint32 row offsets.
            batch_context_length: The host ``[1]`` int32 prefill buffer
                length every attention block hands the MLA kernel.
            dsa_cache: The latent leaf of the indexed layers.
            swa_cache: The latent leaf of the sliding-window layers.
            index_caches: The indexer's token-key and pooled-key leaves.
            engram_lookback: ``[requests, max_ngram - 1]`` int64 tokens
                before each request's chunk, for the Engram layers.
            engram_tables: Each Engram layer's table, in layer order.

        Returns:
            The ``[tokens, hc_mult, hidden]`` streams, and the
            ``[tokens, index_topk]`` selection of each layer in
            ``config.selection_layers``, by layer.
        """
        config = self.config
        h = self.embed_tokens(tokens)
        streams = F.broadcast_to(
            h.unsqueeze(1), [h.shape[0], config.hc_mult, h.shape[1]]
        )
        dsa_freqs = self.dsa_freqs_cis()
        swa_freqs = _round_through_bfloat16(self.rope_swa.freqs_cis.to(h.mesh))
        batch_idx, position = ragged_positions(
            tokens, input_row_offsets, dsa_cache.cache_lengths
        )
        selected = window_indices(position, config.sliding_window)
        window = (
            selected,
            window_lengths(
                selected, input_row_offsets, batch_idx, swa_cache.cache_lengths
            ),
        )
        engram = EngramBatch(
            ids=tokens.cast(DType.int32),
            positions=position.cast(DType.int64),
            query_start_loc=input_row_offsets.cast(DType.int32),
            lookback=engram_lookback.cast(DType.int32),
        )
        tables = dict(zip(config.engram_layers, engram_tables, strict=True))
        pending: tuple[Tensor, Tensor] | None = None
        selections: dict[int, Tensor] = {}
        for idx, layer in enumerate(self.layers):
            indexed = config.layer_types[idx] == DSA
            out = as_subgraph(layer, name=self._subgraph_name(idx))(
                streams,
                pending,
                _slot(config.kv_slot(idx)),
                _slot(config.index_slot(idx) if indexed else 0),
                dsa_cache if indexed else swa_cache,
                index_caches if indexed else None,
                dsa_freqs if indexed else swa_freqs,
                input_row_offsets,
                batch_context_length,
                None if indexed else window,
                position,
                engram if idx in tables else None,
                tables.get(idx),
            )
            streams, y, gates, *selection = out
            if selection:
                selections[idx] = selection[0]
            pending = (y, gates)
        assert pending is not None
        return write_back(streams, *pending), selections

    def dsa_freqs_cis(self) -> Tensor:
        """Returns the DSA layers' rotary table, on the model's mesh."""
        mesh = self.embed_tokens.weight.mesh
        return _round_through_bfloat16(self.rope_dsa.freqs_cis.to(mesh))

    def _outputs(
        self,
        streams: Tensor,
        logit_rows: LogitRowsArg,
        input_row_offsets: Tensor,
        selections: Mapping[int, Tensor],
    ) -> TailOutputs:
        """Projects the streams of the rows the pipeline asked for."""
        # A final-layer tap reads the head's state; a named layer reads its
        # selection, the capture the draft was declared to read.
        rec = TapRecorder(self.taps, final=partial(self.head, streams))
        for layer, selection in selections.items():
            rec(layer, selection)
        return unified_tail(
            streams,
            logit_rows,
            rec,
            self.logits_head(),
            input_row_offsets=input_row_offsets,
        )

    def logits_head(self) -> LogitsHead:
        """Returns the head that projects the iHC streams to logits."""
        # The tap's rows are the head's output already, so no tap norm applies.
        return LogitsHead(norm=self.head, project=self.logits, tap_norm=no_norm)

    def head(self, streams: Tensor) -> Tensor:
        """Collapses the streams to the final normalized hidden state."""
        return self.hc_head(streams, self.norm)

    def logits(self, h: Tensor) -> Tensor:
        """Returns the float32 logits of ``h``.

        The GEMM always writes its float32 accumulator, which matches the
        reference's float32 head. A split head gathers its rank-ordered
        vocabulary columns.
        """
        logits = F.matmul(h, self.lm_head.weight.T, out_dtype=DType.float32)
        if logits.is_distributed:
            logits = F.allgather(logits, tensor_axis=-1)
        return logits
