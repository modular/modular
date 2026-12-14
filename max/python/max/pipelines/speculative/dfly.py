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
"""The shared DFly2 machinery: a block draft that runs on its target's cache.

A DFly2 drafter has no cache of its own. Its layers write into given
slots of the target's cache and attend to the target layer's top-k
through sparse rows built from that cache, so the verify's taps carry
everything the block reads. The model supplies eight hooks (the
drafter module, the tapped target pass, position inputs, config
narrowing, weight rules, the target adapter, the sparse-row geometry
and the registration); this module carries the rest, and
:func:`~max.pipelines.lib.registration_dfly.dfly_draft_arch` builds the
registration.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace

from max import functional as F
from max.dtype import DType
from max.graph import TensorValue, ops
from max.nn import Linear, Module
from max.nn.common_layers.kv_cache import PagedCacheValues
from max.nn.common_layers.quant_linear import QuantizedLinear
from max.nn.common_layers.quant_ops import is_fp8_block_quantized
from max.nn.norm import RMSNorm
from max.nn.quant_config import QuantConfig
from max.tensor import Tensor

from .block_driver import Accepted, DraftSampler

__all__ = [
    "DFlyDraftPlan",
    "MLPHiddenCorrection",
    "MTPFusion",
    "block_sparse_rows",
    "mlp_hidden_correction",
    "narrow_draft_config",
    "serial_corrected_head",
]


@dataclass(frozen=True)
class DFlyDraftPlan:
    """The drafter's narrowed values, which the model applies to its config.

    The other ``dfly_*`` keys a checkpoint may carry (fusion mode,
    correction enable, iHC, MLP type, causality, local window) are
    hard-assumed by the implementation, exactly as the first DFly2
    target's config does; a checkpoint varying them silently changes
    behavior.
    """

    block_size: int
    index_topk: int
    quant_config: QuantConfig | None


def narrow_draft_config(
    *,
    num_hidden_layers: int,
    block_size: int,
    target_index_topk: int,
    quant_config: QuantConfig | None,
    num_draft_tokens: int,
) -> DFlyDraftPlan:
    """Narrows the target's plan to the drafter at the served width.

    The block is the bonus token and N masks, so ``block_size`` becomes
    ``N + 1``, the width the drafter runs at, which need not be the
    trained one but may not pass it: a verify row past the block has no
    block slot to overwrite its rejected context. The engine does not
    bound the width by the trained block, so this is the one refusal,
    at export or load time. A query row
    holds the target's top-k and then the block, so the sparse row is
    ``round_up(target_index_topk + N + 1, 128)`` wide, as in vLLM. A
    block-FP8 checkpoint quantizes every attention projection of the
    drafter, unlike the target's.

    Args:
        num_hidden_layers: The drafter's layer count.
        block_size: The trained block width.
        target_index_topk: The target indexer's top-k.
        quant_config: The checkpoint's quant config, or ``None``.
        num_draft_tokens: The served number of draft tokens.

    Raises:
        ValueError: If the served width passes the trained block.
    """
    if num_draft_tokens + 1 > block_size:
        raise ValueError(
            f"the dfly drafter's trained block is {block_size},"
            f" but the served width of {num_draft_tokens + 1} (one"
            f" bonus token plus {num_draft_tokens} draft tokens) passes"
            " it; a verify row past the block has no block slot to"
            " overwrite its rejected context"
        )
    width = target_index_topk + num_draft_tokens + 1
    if quant_config is not None and is_fp8_block_quantized(quant_config):
        quant_config = replace(
            quant_config, attn_quantized_layers=set(range(num_hidden_layers))
        )
    return DFlyDraftPlan(
        block_size=num_draft_tokens + 1,
        index_topk=-(-width // 128) * 128,
        quant_config=quant_config,
    )


def block_sparse_rows(
    target_topk: Tensor,
    kv_collection: PagedCacheValues,
    *,
    width: int,
    index_topk: int,
    page_size: int,
) -> Tensor:
    """Returns each block row's ``[batch * width, index_topk]`` cache rows.

    Row ``j`` of a request is the target's valid top-k, then the block
    positions ``anchor .. anchor + j``, then ``-1``. The rows are packed
    because the sparse decode kernels end a row at its first ``-1``;
    vLLM keeps the top-k's ``-1`` padding before the block, with the
    same valid keys. vLLM drops top-k positions at or past the anchor,
    which a causal top-k at ``anchor - 1`` never holds.

    Args:
        target_topk: ``[batch, target_topk]`` int32 physical rows of the
            target layer's top-k at each request's last accepted token,
            valid rows first, as the indexer returns them.
        kv_collection: The target's cache; ``cache_lengths`` is each
            request's anchor, and its pages hold ``anchor + width``
            tokens.
        width: The block width, anchor slot included.
        index_topk: The sparse row width, a 128 multiple.
        page_size: The cache's page size.
    """
    batch, topk = target_topk.shape
    device = target_topk.mesh
    anchor = F.rebind(
        kv_collection.cache_lengths.cast(DType.int32).reshape([-1, 1]),
        [batch, 1],
    )
    # The block's physical rows, [batch, width].
    positions = anchor + F.range(0, width, dtype=DType.int32, device=device)
    lookup = kv_collection.lookup_table
    pages = F.gather_nd(
        F.rebind(lookup, [batch, lookup.shape[1]]).cast(DType.int32),
        (positions // page_size).unsqueeze(-1),
        batch_dims=1,
    )
    block = pages * page_size + positions % page_size

    valid = F.sum((target_topk >= 0).cast(DType.int32), axis=-1)
    cols = F.range(0, index_topk, dtype=DType.int32, device=device)
    # [batch, width, index_topk]: the block offset of each column.
    k = F.broadcast_to(
        cols.reshape([1, 1, -1]) - valid.reshape([-1, 1, 1]),
        [batch, width, index_topk],
    )
    from_block = F.gather_nd(
        block, F.clamp(k, 0, width - 1).reshape([batch, -1, 1]), batch_dims=1
    ).reshape([batch, width, index_topk])
    history = F.concat(
        [
            target_topk,
            F.full(
                [batch, index_topk - int(topk)],
                -1,
                dtype=DType.int32,
                device=device,
            ),
        ],
        axis=1,
    ).unsqueeze(1)
    query = F.range(0, width, dtype=DType.int32, device=device).reshape(
        [1, -1, 1]
    )
    rows = F.where(k < 0, history, F.where(k <= query, from_block, -1))
    return rows.cast(DType.int32).reshape([-1, index_topk])


class MTPFusion(Module[[Tensor, Tensor], Tensor]):
    """``e + gate * eh_proj(cat(enorm(e), hnorm(h)))`` on the bonus embedding.

    The norm construction is the model's: Hy4's checkpoints take
    ``RMSNorm(..., multiply_before_cast=True)``.
    """

    def __init__(
        self,
        *,
        hidden_size: int,
        rms_norm_eps: float,
        norm_factory: Callable[..., RMSNorm],
    ) -> None:
        super().__init__()
        self.enorm = norm_factory(hidden_size, rms_norm_eps)
        self.hnorm = norm_factory(hidden_size, rms_norm_eps)
        self.eh_proj = Linear(2 * hidden_size, hidden_size, bias=False)
        self.gate = Tensor.zeros([hidden_size])

    def forward(self, embeds: Tensor, target_hidden: Tensor) -> Tensor:
        """Returns the bonus embedding fused with the target's state."""
        fused = self.eh_proj(
            F.concat([self.enorm(embeds), self.hnorm(target_hidden)], axis=-1)
        )
        return embeds + self.gate * fused


class MLPHiddenCorrection(Module[[Tensor], Tensor]):
    """``h + mlp(cat(hidden_norm(h), embed_norm(e)))``.

    The MLP maps the ``2 * hidden`` concat through ``hidden`` back to
    ``hidden`` (vLLM's ``hidden_correction_intermediate_size`` default).
    One correction component of the pluggable serial head: a model with
    an attentive term beside it supplies its own component.
    """

    def __init__(
        self,
        *,
        hidden_size: int,
        intermediate_size: int,
        rms_norm_eps: float,
        norm_factory: Callable[..., RMSNorm],
        quant_config: QuantConfig | None,
    ) -> None:
        super().__init__()
        self.gate_proj = QuantizedLinear(
            2 * hidden_size,
            intermediate_size,
            bias=False,
            quant_config=quant_config,
        )
        self.up_proj = QuantizedLinear(
            2 * hidden_size,
            intermediate_size,
            bias=False,
            quant_config=quant_config,
        )
        self.down_proj = QuantizedLinear(
            intermediate_size,
            hidden_size,
            bias=False,
            quant_config=quant_config,
        )
        self.hidden_norm = norm_factory(hidden_size, rms_norm_eps)
        self.embed_norm = norm_factory(hidden_size, rms_norm_eps)

    def forward(self, x: Tensor) -> Tensor:
        """Returns the SwiGLU feed-forward over ``x``."""
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))

    def correct(self, hidden: Tensor, embeds: Tensor) -> Tensor:
        """Returns ``hidden`` corrected by the previous token's embedding."""
        return mlp_hidden_correction(
            self, self.hidden_norm, self.embed_norm, hidden, embeds
        )


def mlp_hidden_correction(
    mlp: Callable[[Tensor], Tensor],
    hidden_norm: Callable[[Tensor], Tensor],
    embed_norm: Callable[[Tensor], Tensor],
    hidden: Tensor,
    embeds: Tensor,
) -> Tensor:
    """Returns ``hidden + mlp(cat(hidden_norm(hidden), embed_norm(embeds)))``.

    The one MLP correction formula, for :class:`MLPHiddenCorrection` and
    for a model whose MLP keeps its own forward and weight names.
    """
    return hidden + mlp(
        F.concat([hidden_norm(hidden), embed_norm(embeds)], axis=-1)
    )


def serial_corrected_head(
    *,
    block_hs: Tensor,
    accepted: Accepted,
    sampler: DraftSampler,
    correct: Callable[[Tensor, Tensor], Tensor],
    embed: Callable[[TensorValue], Tensor],
    logits: Callable[[Tensor], TensorValue],
    block_size: int,
) -> TensorValue:
    """Drafts the block's tokens one corrected slot at a time.

    Slot ``k`` corrects its hidden state with the embedding of the
    token picked at slot ``k - 1`` (the committed token at slot 0),
    scores through the target's head and samples. The correction
    component is a hook: the MLP component above, or a model's own
    with an attentive term beside it.
    """
    hidden_size = block_hs.shape[-1]
    batch_size = accepted.next_tokens.shape[0]
    # The drafter's flat rows carry a symbolic count; the block shape
    # is what the driver's block forward promised.
    states = F.rebind(block_hs, [batch_size * block_size, hidden_size]).reshape(
        [batch_size, block_size, hidden_size]
    )
    previous = accepted.next_tokens
    tokens = []
    for k in range(1, block_size):
        corrected = correct(states[:, k], embed(previous))
        picked = sampler.sample_next(logits(corrected), k - 1)
        tokens.append(ops.unsqueeze(picked, axis=-1))
        previous = picked
    return ops.concat(tokens, axis=-1)
