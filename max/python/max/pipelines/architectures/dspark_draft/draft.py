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
"""The speculators-format DSpark draft on ModuleV3.

The block is a Qwen3-style transformer: separate K and V projections, per-head
Q/K RMSNorm before NeoX RoPE, and sliding-window attention that is causal
when the checkpoint says so. Each step the draft writes the K/V of
``hidden_norm(fc(taps))``, the target's captured layers projected to its
width, then runs one block ``[anchor, mask, ..., mask]`` through its layers.

The draft brings its own embedding, and its own head over a vocabulary that
``d2t`` maps back into the target's. A Markov head biases each slot's logits
by the token drafted before it, the anchor seeding the first.

Weight names are the checkpoint's.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

from max import functional as F
from max.driver import CPU
from max.dtype import DType
from max.nn import Embedding, Linear, Module, ModuleList, RMSNorm
from max.nn.attention_mask import MHAMaskVariant
from max.nn.common_layers.kv_cache import PagedCacheValues
from max.nn.common_layers.linear import QKVLinear
from max.nn.common_layers.mlp import MLP
from max.nn.common_layers.rotary_embedding import RotaryEmbedding
from max.nn.kernels import flash_attention_ragged, rope_split_store_ragged
from max.nn.kv_cache import KVCacheParams
from max.nn.kv_cache import PagedCacheValues as PagedCacheGraphValues
from max.tensor import Tensor, default_dtype

from ..speculators_common.draft_config import DSparkSpeculatorsDraftConfig

__all__ = ["DSparkDrafter", "DSparkDrafterConfig"]


@dataclass(frozen=True)
class DSparkDrafterConfig:
    """The speculators checkpoint's config and the KV leaf the draft writes."""

    checkpoint: DSparkSpeculatorsDraftConfig
    kv_params: KVCacheParams

    @property
    def hidden_size(self) -> int:
        """Returns the draft's hidden size, which is its target's."""
        return self.checkpoint.hidden_size

    @property
    def vocab_size(self) -> int:
        """Returns the target's vocabulary size."""
        return self.checkpoint.vocab_size

    @property
    def mask_token_id(self) -> int:
        """Returns the token that fills the block's drafted slots."""
        return self.checkpoint.mask_token_id

    @property
    def target_layer_ids(self) -> tuple[int, ...]:
        """Returns the target layers the draft reads, as MAX indices."""
        return self.checkpoint.target_layer_ids


def _rms_norm(dim: int, config: DSparkSpeculatorsDraftConfig) -> RMSNorm:
    return RMSNorm(dim, eps=config.rms_norm_eps, multiply_before_cast=True)


class DSparkDrafterAttention(Module[..., Tensor]):
    """A draft layer's windowed attention, with per-head Q/K RMSNorm.

    The context rows and the block's rows reach the cache through the same
    projection, so the K/V a block query reads was computed one way.
    """

    def __init__(self, config: DSparkDrafterConfig, layer_idx: int) -> None:
        super().__init__()
        checkpoint = config.checkpoint
        self.kv_params = config.kv_params
        self.layer_idx = layer_idx
        self.n_heads = checkpoint.num_attention_heads
        self.head_dim = checkpoint.head_dim
        self.window = checkpoint.sliding_window
        self.mask_variant = (
            MHAMaskVariant.SLIDING_WINDOW_CAUSAL_MASK
            if checkpoint.causal
            else MHAMaskVariant.SLIDING_WINDOW_NONCAUSAL_MASK
        )
        self.q_dim = self.n_heads * self.head_dim
        self.kv_dim = checkpoint.num_key_value_heads * self.head_dim
        self.qkv_proj = QKVLinear(
            checkpoint.hidden_size, q_dim=self.q_dim, kv_dim=self.kv_dim
        )
        self.o_proj = Linear(self.q_dim, checkpoint.hidden_size, bias=False)
        self.q_norm = _rms_norm(self.head_dim, checkpoint)
        self.k_norm = _rms_norm(self.head_dim, checkpoint)

    def _store(
        self,
        x: Tensor,
        kv_collection: PagedCacheValues,
        freqs_cis: Tensor,
        input_row_offsets: Tensor,
        layer_idx: Tensor,
    ) -> Tensor:
        """Writes the K/V of ``x`` at its rows' positions.

        Returns:
            The rows' normalized and rotated queries.
        """
        q, k, v = self.qkv_proj(x).split(
            [self.q_dim, self.kv_dim, self.kv_dim], axis=-1
        )
        q = self.q_norm(q.reshape([-1, self.head_dim])).reshape(
            [-1, self.q_dim]
        )
        k = self.k_norm(k.reshape([-1, self.head_dim])).reshape(
            [-1, self.kv_dim]
        )
        qkv = F.concat([q, k, v], axis=-1)
        return rope_split_store_ragged(
            kv_params=self.kv_params,
            qkv=qkv,
            input_row_offsets=input_row_offsets,
            freqs_cis=freqs_cis.cast(qkv.dtype).to(qkv.device),
            kv_collection=kv_collection,
            layer_idx=layer_idx,
            n_heads=self.n_heads,
            interleaved=False,
        ).rebind_mapping(qkv.mapping)

    def _layer_idx(self) -> Tensor:
        return F.constant(self.layer_idx, DType.uint32, device=CPU())

    def write_context(
        self,
        ctx: Tensor,
        kv_collection: PagedCacheValues,
        freqs_cis: Tensor,
        input_row_offsets: Tensor,
    ) -> None:
        """Writes the K/V of the context rows, which run no attention."""
        self._store(
            ctx, kv_collection, freqs_cis, input_row_offsets, self._layer_idx()
        )

    def forward(
        self,
        x: Tensor,
        kv_collection: PagedCacheValues,
        freqs_cis: Tensor,
        input_row_offsets: Tensor,
    ) -> Tensor:
        """Runs the block's attention over its normalized rows."""
        layer_idx = self._layer_idx()
        q = self._store(
            x, kv_collection, freqs_cis, input_row_offsets, layer_idx
        ).reshape([-1, self.n_heads, self.head_dim])
        attn = flash_attention_ragged(
            self.kv_params,
            input=q,
            kv_collection=kv_collection,
            layer_idx=layer_idx,
            input_row_offsets=input_row_offsets,
            mask_variant=self.mask_variant,
            scale=math.sqrt(1.0 / self.head_dim),
            local_window_size=self.window,
        ).rebind_mapping(q.mapping)
        return self.o_proj(attn.reshape([x.shape[0], self.q_dim]))


class DSparkDrafterLayer(Module[..., Tensor]):
    """A pre-norm draft layer: attention, then a SiLU-gated MLP."""

    def __init__(self, config: DSparkDrafterConfig, layer_idx: int) -> None:
        super().__init__()
        checkpoint = config.checkpoint
        self.self_attn = DSparkDrafterAttention(config, layer_idx)
        self.mlp = MLP(checkpoint.hidden_size, checkpoint.intermediate_size)
        self.input_layernorm = _rms_norm(checkpoint.hidden_size, checkpoint)
        self.post_attention_layernorm = _rms_norm(
            checkpoint.hidden_size, checkpoint
        )

    def forward(
        self,
        h: Tensor,
        kv_collection: PagedCacheValues,
        freqs_cis: Tensor,
        input_row_offsets: Tensor,
    ) -> Tensor:
        """Runs the layer over the block's residual stream."""
        h = h + self.self_attn(
            self.input_layernorm(h), kv_collection, freqs_cis, input_row_offsets
        )
        # The MLP's row-parallel projection leaves a partial sum.
        return h + self.mlp(self.post_attention_layernorm(h)).to(h.mapping)


class DSparkMarkovHead(Module[[Tensor], Tensor]):
    """The low-rank transition bias ``markov_w2(markov_w1[previous token])``.

    ``markov_w1`` embeds a target-vocabulary token and ``markov_w2`` scores
    the draft's vocabulary.
    """

    def __init__(self, config: DSparkSpeculatorsDraftConfig) -> None:
        super().__init__()
        self.markov_w1 = Embedding(config.vocab_size, dim=config.markov_rank)
        self.markov_w2 = Linear(
            config.markov_rank, config.draft_vocab_size, bias=False
        )

    def forward(self, previous: Tensor) -> Tensor:
        """Returns the ``[batch, draft_vocab]`` bias of each row's next slot."""
        return self.markov_w2(self.markov_w1(previous))


class DSparkDrafter(Module[[], None]):
    """The DSpark draft: tap projection, layers, head and Markov head.

    It makes :class:`~max.pipelines.speculative.dspark.DSparkDraft`'s calls
    on ``Tensor`` values, on one device. No ``forward``: the fused graph
    calls it through those entries only.
    """

    has_own_embed_tokens = True
    has_own_lm_head = True

    def __init__(self, config: DSparkDrafterConfig) -> None:
        super().__init__()
        checkpoint = config.checkpoint
        hidden = checkpoint.hidden_size
        with default_dtype(DType.bfloat16):
            self.rope = RotaryEmbedding(
                dim=hidden,
                n_heads=checkpoint.num_attention_heads,
                theta=checkpoint.rope_theta,
                max_seq_len=checkpoint.max_seq_len,
                device=config.kv_params.devices[0].to_device(),
                head_dim=checkpoint.head_dim,
                interleaved=False,
            )
            # The block embeds raw rows of the draft's own copy of the
            # target's table, never the target's scaled embedding.
            self.embed_tokens = Embedding(checkpoint.vocab_size, dim=hidden)
            self.fc = Linear(
                checkpoint.num_context_features * hidden, hidden, bias=False
            )
            self.hidden_norm = _rms_norm(hidden, checkpoint)
            self.layers = ModuleList(
                [
                    DSparkDrafterLayer(config, i)
                    for i in range(checkpoint.num_hidden_layers)
                ]
            )
            self.norm = _rms_norm(hidden, checkpoint)
            self.lm_head = Linear(
                hidden, checkpoint.draft_vocab_size, bias=False
            )
            self.markov_head = DSparkMarkovHead(checkpoint)
        # An unpruned draft's ids are already target ids.
        self.d2t = (
            Tensor.zeros([checkpoint.draft_vocab_size], dtype=DType.int64)
            if checkpoint.has_d2t
            else None
        )

    def project_target_hidden(self, target_hidden: Tensor) -> Tensor:
        """Projects the concatenated target taps to the draft's context."""
        return self.hidden_norm(self.fc(target_hidden))

    def materialize_kv(
        self,
        *,
        ctx_hidden: Tensor,
        input_row_offsets: Tensor,
        kv_collection: PagedCacheGraphValues,
    ) -> None:
        """Writes every layer's K/V of the context rows into the cache."""
        cache = PagedCacheValues.from_upstream(
            [kv_collection], ctx_hidden.mapping
        )
        freqs_cis = self.rope.freqs_cis
        for layer in self.layers:
            layer.self_attn.write_context(
                ctx_hidden, cache, freqs_cis, input_row_offsets
            )

    def forward_block(
        self,
        *,
        input_embeds: Tensor,
        kv_collection: PagedCacheGraphValues,
        input_row_offsets: Tensor,
    ) -> Tensor:
        """Runs the block, whose K/V lands at the cache's lengths.

        Returns:
            The final-normed hidden states of every slot, the anchor's
            included.
        """
        cache = PagedCacheValues.from_upstream(
            [kv_collection], input_embeds.mapping
        )
        freqs_cis = self.rope.freqs_cis
        h = input_embeds
        for layer in self.layers:
            h = layer(h, cache, freqs_cis, input_row_offsets)
        return self.norm(h)

    def _to_target(self, ids: Tensor) -> Tensor:
        """Maps draft-vocabulary ids to the target's: ``id + d2t[id]``."""
        if self.d2t is None:
            return ids
        return ids + F.gather(self.d2t, ids, axis=0)

    def sample_draft_tokens(
        self,
        base_logits: Tensor,
        anchor_tokens: Tensor,
        sampler: Callable[[Tensor, int, Tensor], Tensor],
    ) -> Tensor:
        """Samples the Markov-corrected drafts slot by slot.

        Args:
            base_logits: The ``[batch, slots, draft_vocab]`` logits of the
                drafted slots.
            anchor_tokens: The ``[batch]`` target ids that seed the first
                slot's bias.
            sampler: Draws slot ``k``'s ``[batch]`` draft-vocabulary columns
                from its ``[batch, draft_vocab]`` corrected logits, given
                each column's target id.

        Returns:
            The ``[batch, slots]`` drafted target ids.
        """
        draft_vocab = int(base_logits.shape[-1])
        columns = F.arange(
            0, draft_vocab, dtype=DType.int64, device=base_logits.device
        )
        if self.d2t is not None:
            columns = columns + self.d2t
        token_ids = F.broadcast_to(
            columns.unsqueeze(0), [base_logits.shape[0], draft_vocab]
        )
        previous = anchor_tokens
        drafted: list[Tensor] = []
        for slot in range(int(base_logits.shape[1])):
            logits = base_logits[:, slot, :] + self.markov_head(previous)
            previous = self._to_target(sampler(logits, slot, token_ids))
            drafted.append(previous.unsqueeze(1))
        return F.concat(drafted, axis=1)
