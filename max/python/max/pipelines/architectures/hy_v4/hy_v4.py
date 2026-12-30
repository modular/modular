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
"""The Hy4 model (ModuleV3)."""

from __future__ import annotations

from collections.abc import Sequence
from functools import partial

from max import functional as F
from max.driver import CPU
from max.dtype import DType
from max.nn import Embedding, Linear, Module
from max.nn.common_layers.kv_cache import PagedCacheValues, kv_input_values
from max.nn.common_layers.linear import col_parallel
from max.nn.common_layers.rotary_embedding import RotaryEmbedding
from max.nn.kv_cache import KVCacheParams, MultiKVCacheParams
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
from max.pipelines.lib.role_contracts import VisionInputs
from max.pipelines.lib.vlm_utils import F_merge_multimodal_embeddings
from max.tensor import Tensor
from max.tensor.compilation import as_subgraph

from .layers.decoder import HYV4DecoderLayer
from .layers.hyper_connection import HYV4HyperHead
from .model_config import HYV4Config, HYV4VLConfig
from .mrope import mla_rope_tables

__all__ = ["HYV4"]


def _slot(index: int) -> Tensor:
    return F.constant(index, DType.uint32, device=CPU())


class HYV4TextModel(Module[..., TailOutputs]):
    """Embedding, iHC decoder stack, iHC head, norm and fp32-out ``lm_head``."""

    def __init__(self, config: HYV4Config) -> None:
        super().__init__()
        self.hc_mult = config.hc_mult
        self.taps = tuple(config.taps)
        self.rope = RotaryEmbedding(
            dim=config.qk_rope_head_dim,
            n_heads=1,
            theta=config.rope_theta,
            max_seq_len=config.max_seq_len,
            device=config.devices[0].to_device(),
        )
        self.embed_tokens = Embedding(config.vocab_size, dim=config.hidden_size)
        self.layers = ModuleList[HYV4DecoderLayer](
            HYV4DecoderLayer(config, i) for i in range(config.num_hidden_layers)
        )
        self.layer_kinds = tuple(
            zip(config.indexer_types, config.mlp_layer_types, strict=True)
        )
        # A shared layer has no indexer cache slot; it is passed 0 unread.
        self.indexer_slots = tuple(
            config.indexer_cache_layer(i) if kind == "full" else 0
            for i, kind in enumerate(config.indexer_types)
        )
        # Hy4 VL rotates each token by its M-RoPE position, not by its
        # cache position.
        self.mrope_section = (
            tuple(config.mrope_section)
            if isinstance(config, HYV4VLConfig)
            else None
        )
        self.hc_head = HYV4HyperHead(config)
        self.norm = RMSNorm(
            config.hidden_size, config.rms_norm_eps, multiply_before_cast=True
        )
        self.lm_head = Linear(config.hidden_size, config.vocab_size, bias=False)

    def shard(self) -> None:
        """Splits attention, the routed experts, the MLPs and ``lm_head``.

        Attention splits by heads, the routed experts by expert, the dense
        MLP and shared experts by width, and ``lm_head`` by vocabulary row,
        all over the one-axis mesh the model was built on. Everything else
        stays replicated, the iHC weights, indexers, routers, norms and
        embedding included.
        """
        for layer in self.layers:
            layer.shard()
        col_parallel(self.lm_head)

    def forward(
        self,
        tokens: Tensor,
        kv_collection: PagedCacheValues,
        indexer_kv_collection: PagedCacheValues,
        logit_rows: LogitRowsArg,
        input_row_offsets: Tensor,
        batch_context_length: Tensor,
        token_positions: Tensor | None = None,
        vision: VisionInputs[Tensor] | None = None,
    ) -> TailOutputs:
        streams = self.streams(
            tokens,
            kv_collection,
            indexer_kv_collection,
            input_row_offsets,
            batch_context_length,
            token_positions,
            vision,
        )
        # The load serves the final layer only, so every tap reads the head.
        rec = TapRecorder(self.taps, final=partial(self.head, streams))
        return unified_tail(
            streams,
            logit_rows,
            rec,
            self.logits_head(),
            input_row_offsets=input_row_offsets,
        )

    def streams(
        self,
        tokens: Tensor,
        kv_collection: PagedCacheValues,
        indexer_kv_collection: PagedCacheValues,
        input_row_offsets: Tensor,
        batch_context_length: Tensor,
        token_positions: Tensor | None = None,
        vision: VisionInputs[Tensor] | None = None,
    ) -> Tensor:
        """Returns the ``[tokens, hc_mult, hidden]`` iHC streams.

        ``batch_context_length`` is the host ``[1]`` int32 prefill buffer
        length every attention block hands the MLA kernel.
        ``token_positions`` are Hy4 VL's ``[3, tokens]`` M-RoPE positions,
        and ``vision`` its image rows, which replace the placeholder tokens'
        embeddings.
        """
        streams, _ = self.tapped_streams(
            tokens,
            kv_collection,
            indexer_kv_collection,
            input_row_offsets,
            batch_context_length,
            token_positions,
            vision,
        )
        return streams

    def tapped_streams(
        self,
        tokens: Tensor,
        kv_collection: PagedCacheValues,
        indexer_kv_collection: PagedCacheValues,
        input_row_offsets: Tensor,
        batch_context_length: Tensor,
        token_positions: Tensor | None = None,
        vision: VisionInputs[Tensor] | None = None,
        topk_layers: Sequence[int] = (),
    ) -> tuple[Tensor, list[Tensor]]:
        """Returns :meth:`streams` and the top-k of each of ``topk_layers``.

        Each top-k is ``[tokens, index_topk]`` int32 physical cache rows.
        """
        h = self.embed_tokens(tokens)
        if vision is not None:
            h = F_merge_multimodal_embeddings(
                h, vision.embeddings, vision.scatter_indices
            )
        streams = F.broadcast_to(
            h.unsqueeze(1), [h.shape[0], self.hc_mult, h.shape[1]]
        )
        freqs_cis = self.rope.freqs_cis.to(h.mesh)
        token_rope: Tensor | None = None
        if self.mrope_section is not None:
            assert token_positions is not None
            freqs_cis, token_rope = mla_rope_tables(
                freqs_cis, token_positions, self.mrope_section
            )
        # Layers of one indexer and MLP kind share a subgraph, so their cache
        # slots are inputs rather than constants traced from the first one.
        # A shared layer reuses the top-k of the most recent full layer;
        # layer 0 is always full, so no shared layer reads None.
        topk: Tensor | None = None
        taps: dict[int, Tensor] = {}
        for idx, layer in enumerate(self.layers):
            indexer, mlp = self.layer_kinds[idx]
            streams, topk = as_subgraph(layer, name=f"{indexer}_{mlp}_layer")(
                streams,
                _slot(idx),
                _slot(self.indexer_slots[idx]),
                kv_collection,
                indexer_kv_collection,
                freqs_cis,
                input_row_offsets,
                None if indexer == "full" else topk,
                batch_context_length,
                token_rope,
            )
            if idx in topk_layers:
                taps[idx] = topk
        return streams, [taps[i] for i in topk_layers]

    def head(self, streams: Tensor) -> Tensor:
        """Collapses the streams to the final normalized hidden state."""
        return self.hc_head(streams, self.norm)

    def logits_head(self, *, collapsed: bool = False) -> LogitsHead:
        """Returns the head that projects iHC streams, or collapsed rows.

        Args:
            collapsed: Whether the rows are already :meth:`head`'s output.
        """
        # The tap's rows are the head's output already, so no tap norm applies.
        return LogitsHead(
            norm=no_norm if collapsed else self.head,
            project=self.logits,
            tap_norm=no_norm,
        )

    def logits(self, h: Tensor) -> Tensor:
        """Returns the float32 logits of ``h``, gathered over the vocabulary.

        The GEMM always writes its float32 accumulator, which matches the
        ``enable_lm_head_fp32`` that Hy4 checkpoints set. A split head
        gathers its rank-ordered vocabulary columns.
        """
        logits = F.matmul(h, self.lm_head.weight.T, out_dtype=DType.float32)
        if logits.is_distributed:
            logits = F.allgather(logits, tensor_axis=-1)
        return logits


class HYV4(Module[..., TailOutputs]):
    """Unflattens the MLA and indexer cache inputs around the text model."""

    def __init__(self, config: HYV4Config) -> None:
        super().__init__()
        assert isinstance(config.kv_params, MultiKVCacheParams)
        self.cache_params: list[KVCacheParams] = []
        for params in config.kv_params.children.values():
            assert isinstance(params, KVCacheParams)
            self.cache_params.append(params)
        self.language_model = HYV4TextModel(config)

    def forward(
        self,
        tokens: Tensor,
        return_n_logits: Tensor,
        input_row_offsets: Tensor,
        batch_context_length: Tensor,
        *kv_inputs: Tensor,
    ) -> TailOutputs:
        """Runs the decoder stack over the tokens.

        The positional graph keeps its logit-count slot; the head's rows are
        each request's last token, which this wrapper derives in-graph.
        """
        del return_n_logits
        mesh = self.language_model.embed_tokens.weight.mesh
        if mesh.num_devices > 1:
            tokens = F.distributed_broadcast(tokens, mesh)
            input_row_offsets = F.distributed_broadcast(input_row_offsets, mesh)
        values = iter(kv_input_values(kv_inputs))
        mla, indexer = (
            PagedCacheValues.from_upstream(
                params.unflatten_kv_inputs(values), tokens.mapping
            )
            for params in self.cache_params
        )
        return self.language_model(
            tokens,
            mla,
            indexer,
            input_row_offsets[1:] - 1,
            input_row_offsets,
            batch_context_length,
        )
