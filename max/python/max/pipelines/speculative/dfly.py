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

import dataclasses
from collections.abc import Callable, Generator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Generic, Protocol

from max import functional as F
from max.driver import CPU
from max.dtype import DType
from max.graph import BufferValue, DimLike, TensorValue, ops
from max.nn import Linear, Module
from max.nn.common_layers.kv_cache import PagedCacheValues
from max.nn.common_layers.lm_head import replica_logits
from max.nn.common_layers.mesh_axis import DP
from max.nn.common_layers.quant_linear import QuantizedLinear
from max.nn.kv_cache import KVCacheInputsPerDevice
from max.nn.norm import RMSNorm
from max.nn.quant_config import QuantConfig
from max.tensor import Tensor
from max.tensor.sharding import DeviceMapping
from typing_extensions import TypeVar

from .block_driver import (
    Accepted,
    BlockBatch,
    DraftSampler,
    SampledDraftSampler,
    replica_samplers,
)
from .draft_scores import top_token_logit
from .driver import DraftCache
from .spec_input_types import draft_probs_rows_name
from .unified_graph_ops import join_replica_rows

__all__ = [
    "AttentiveCorrection",
    "DFlyDraftPlan",
    "DFlyProposer",
    "DFlySupport",
    "MLPHiddenCorrection",
    "MTPFusion",
    "ReplicaDraw",
    "SlotScore",
    "block_sparse_rows",
    "capturing_taps",
    "checkpoint_dfly_keys",
    "flatten_requests",
    "gather_source_selections",
    "head_free_score",
    "layer_slot",
    "mlp_hidden_correction",
    "narrow_draft_config",
    "on_replicas",
    "refuse_unsupported_dfly_keys",
    "replica_rows",
    "requests_of",
    "resolve_block_rows",
    "scored_draw",
    "serial_block_head",
    "serial_corrected_head",
    "source_rows",
]


@dataclass(frozen=True)
class DFlyDraftPlan:
    """The drafter's narrowed values, which the model applies to its config.

    The other ``dfly_*`` keys a checkpoint may carry are checked against
    the model's :class:`DFlySupport` declaration, so a checkpoint
    varying them is refused rather than silently mis-served.
    """

    block_size: int
    index_topk: int


class _Undeclared:
    """A key the model's declaration leaves out; refused when present."""


_UNDECLARED = _Undeclared()


@dataclass(frozen=True)
class DFlySupport:
    """The ``dfly_*`` checkpoint keys the drafter's graph bakes.

    Each model declares only the keys its checkpoint ships and its graph
    reads, leaving the rest undeclared. A checkpoint key the declaration
    leaves out is refused, so a diverging checkpoint fails closed.
    """

    mtp_fusion: str | _Undeclared = _UNDECLARED
    enable_hidden_correction: bool | _Undeclared = _UNDECLARED
    enable_ihc: bool | _Undeclared = _UNDECLARED
    mlp_type: str | _Undeclared = _UNDECLARED
    attn_causal: bool | _Undeclared = _UNDECLARED
    context_local_window: int | _Undeclared | None = _UNDECLARED


_DFLY_SUPPORT_KEYS = tuple(
    field.name for field in dataclasses.fields(DFlySupport)
)
"""The ``dfly_*`` keys the shared graph hard-assumes, in declaration
order."""


def checkpoint_dfly_keys(huggingface_config: object) -> dict[str, object]:
    """Returns the checkpoint's ``dfly_*`` values, by their unprefixed key."""
    return {
        field.name: getattr(huggingface_config, f"dfly_{field.name}")
        for field in dataclasses.fields(DFlySupport)
        if hasattr(huggingface_config, f"dfly_{field.name}")
    }


def refuse_unsupported_dfly_keys(
    fields: Mapping[str, object], support: DFlySupport
) -> None:
    """Refuses a checkpoint key the drafter's declaration does not bake.

    Args:
        fields: The checkpoint's ``dfly_*`` values, by their unprefixed
            key.
        support: The model's declaration of what its graph bakes.

    Raises:
        ValueError: If a present key is undeclared or disagrees with
            the declaration, or the checkpoint carries none of them.
    """
    checked = 0
    for key in _DFLY_SUPPORT_KEYS:
        if key not in fields:
            continue
        checked += 1
        baked = getattr(support, key)
        if isinstance(baked, _Undeclared):
            raise ValueError(
                f"this checkpoint carries dfly_{key}, but the drafter's"
                " declaration does not bake it"
            )
        if fields[key] != baked:
            raise ValueError(
                f"the dfly drafter's graph bakes dfly_{key} as"
                f" {baked!r}, but this checkpoint carries"
                f" {fields[key]!r}"
            )
    if not checked:
        raise ValueError(
            "a dfly checkpoint declares its baked keys with dfly_-prefixed"
            " fields, but this checkpoint carries none"
        )


def narrow_draft_config(
    *,
    block_size: int,
    target_index_topk: int,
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
    ``round_up(target_index_topk + N + 1, 128)`` wide, as in vLLM.

    Args:
        block_size: The trained block width.
        target_index_topk: The target indexer's top-k.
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
    return DFlyDraftPlan(
        block_size=num_draft_tokens + 1,
        index_topk=-(-width // 128) * 128,
    )


def resolve_block_rows(
    positions: Tensor,
    kv_collection: PagedCacheValues,
    *,
    batch: DimLike,
    page_size: int,
) -> Tensor:
    """Resolves logical token positions to physical cache rows.

    A ``-1`` position resolves to ``-1``; every other position resolves
    to its physical row, so no upper bound is needed.

    Args:
        positions: ``[batch, n]`` int32 logical positions, ``-1`` for
            none.
        kv_collection: The cache whose page table resolves them.
        batch: The batch the lookup table is asserted against.
        page_size: The cache's page size.
    """
    return F.where(
        positions >= 0,
        _page_rows(
            F.max(positions, 0), kv_collection, batch=batch, page_size=page_size
        ),
        -1,
    )


def _page_rows(
    positions: Tensor,
    kv_collection: PagedCacheValues,
    *,
    batch: DimLike,
    page_size: int,
) -> Tensor:
    lookup = kv_collection.lookup_table
    pages = F.gather_nd(
        F.rebind(lookup, [batch, lookup.shape[1]]).cast(DType.int32),
        (positions // page_size).unsqueeze(-1),
        batch_dims=1,
    )
    return pages * page_size + positions % page_size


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
    # The block's physical rows, [batch, width]; block positions are never
    # negative, so they skip resolve_block_rows' -1 guard.
    positions = anchor + F.range(0, width, dtype=DType.int32, device=device)
    block = _page_rows(
        positions, kv_collection, batch=batch, page_size=page_size
    )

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


SlotScore = Callable[[TensorValue], TensorValue]
"""Scores one drafted slot from the logits its draw read."""


def head_free_score(logits: TensorValue) -> TensorValue:
    """Scores a slot by the top token's log-odds in its logits.

    The head-free source reads no hidden state: it scores the logits the
    draw read, so the score and the pick share one vocabulary pass.
    """
    return TensorValue(top_token_logit(logits))


def scored_draw(
    logits: Callable[[Tensor], TensorValue],
    sampler: DraftSampler,
    score: SlotScore | None,
) -> Callable[[Tensor, int], TensorValue | tuple[TensorValue, TensorValue]]:
    """Returns the serial head's draw hook over one logits function.

    The draw samples each slot from ``logits(corrected)``. With a
    ``score`` it returns the ids beside the score that read the very same
    logits, so the pick and the score share one vocabulary pass.
    """

    def draw(
        corrected: Tensor, step: int
    ) -> TensorValue | tuple[TensorValue, TensorValue]:
        values = logits(corrected)
        picked = sampler.sample_next(values, step)
        if score is None:
            return picked
        return picked, score(values)

    return draw


def _slot_columns(
    tokens: list[TensorValue], scores: list[TensorValue]
) -> TensorValue | tuple[TensorValue, TensorValue]:
    """Concatenates the block's picked tokens, beside their slot scores."""
    drafts = ops.concat(tokens, axis=-1)
    if not scores:
        return drafts
    return drafts, ops.concat(scores, axis=-1)


def serial_corrected_head(
    *,
    block_hs: Tensor,
    accepted: Accepted,
    sampler: DraftSampler,
    correct: Callable[[Tensor, Tensor], Tensor],
    embed: Callable[[TensorValue], Tensor],
    logits: Callable[[Tensor], TensorValue],
    block_size: int,
    score: SlotScore | None = None,
) -> TensorValue | tuple[TensorValue, TensorValue]:
    """Drafts the block's tokens one corrected slot at a time.

    Slot ``k`` corrects its hidden state with the embedding of the
    token picked at slot ``k - 1`` (the committed token at slot 0),
    scores through the target's head and samples. The correction
    component is a hook: the MLP component above, or a model's own
    with an attentive term beside it.

    The score reads the same logits the sampler draws from. Set, the head
    returns the ``[batch, block_size - 1]`` slots beside their float32
    scores; unset, the tokens alone.
    """
    hidden_size = block_hs.shape[-1]
    batch_size = accepted.next_tokens.shape[0]
    # The drafter's flat rows carry a symbolic count; the block shape
    # is what the driver's block forward promised.
    states = F.rebind(block_hs, [batch_size * block_size, hidden_size]).reshape(
        [batch_size, block_size, hidden_size]
    )
    previous = accepted.next_tokens
    draw = scored_draw(logits, sampler, score)
    tokens = []
    scores = []
    for k in range(1, block_size):
        corrected = correct(states[:, k], embed(previous))
        drawn = draw(corrected, k - 1)
        if isinstance(drawn, tuple):
            picked, slot_score = drawn
            scores.append(ops.unsqueeze(slot_score, axis=-1))
        else:
            picked = drawn
        tokens.append(ops.unsqueeze(picked, axis=-1))
        previous = picked
    return _slot_columns(tokens, scores)


def serial_block_head(
    *,
    block_hs: Tensor,
    accepted: Accepted,
    prepare: Callable[[Tensor, Accepted], object],
    correct: Callable[[object, Tensor, Tensor, int], Tensor],
    embed: Callable[[TensorValue], Tensor],
    draw: Callable[
        [Tensor, int], TensorValue | tuple[TensorValue, TensorValue]
    ],
    block_size: int,
    replica_requests: Tensor | None = None,
) -> TensorValue | tuple[TensorValue, TensorValue]:
    """Drafts the block's tokens one corrected slot at a time.

    ``draw(corrected, step)`` returns the step's picked token per request,
    every request on one device. With ``replica_requests``, one entry per
    request of each replica's own, each device's ``block_hs`` holds only its
    replica's rows, so the hooks take and return per-replica rows: ``embed``
    cuts its replica's rows out of the picked tokens and ``draw`` picks each
    replica's tokens from its own rows.

    A draw that also scores its slot returns ``(ids, scores)``, and the
    head joins those columns beside the tokens.

    The model's state is explicit: ``prepare`` builds the state slot 0
    seeds the loop with; ``correct(state, hidden, embeds, slot)``
    returns the slot's corrected hidden state and may fold its own
    per-slot bookkeeping into ``state``. The state is what a model's
    correction carries across slots, so the proposer keeps none of it
    on itself.
    """
    hidden_size = block_hs.shape[-1]
    if replica_requests is not None:
        states = requests_of(block_hs, replica_requests, block_size)
    else:
        batch_size = accepted.next_tokens.shape[0]
        states = F.rebind(
            block_hs, [batch_size * block_size, hidden_size]
        ).reshape([batch_size, block_size, hidden_size])
    state = prepare(states, accepted)
    previous = accepted.next_tokens
    tokens = []
    scores = []
    for k in range(1, block_size):
        corrected = correct(state, states[:, k], embed(previous), k)
        drawn = draw(corrected, k - 1)
        if isinstance(drawn, tuple):
            picked, slot_score = drawn
            scores.append(ops.unsqueeze(slot_score, axis=-1))
        else:
            picked = drawn
        tokens.append(ops.unsqueeze(picked, axis=-1))
        previous = picked
    return _slot_columns(tokens, scores)


class ReplicaDraw:
    """Draws a data-parallel serial head's tokens on each replica.

    The :func:`serial_block_head` ``draw`` hook under data parallelism:
    each replica scores its own rows over the vocabulary-parallel head and
    samples them with its share of the driver's sampler, and only the
    picked ids join on device 0, where the next slot's embed reads them.

    With a ``score``, each replica also scores its own rows from that same
    logits tensor, and the scores join beside the ids on device 0 in row
    order.
    """

    def __init__(
        self,
        sampler: DraftSampler,
        batch: BlockBatch,
        head_weight: Tensor,
        batch_size: DimLike,
        score: SlotScore | None = None,
    ) -> None:
        self._sampler = sampler
        self._batch = batch
        self._head_weight = head_weight
        self._batch_size = batch_size
        self._score = score
        self._rows = [
            draft_probs_rows_name(replica)
            for replica in range(batch.data_parallel_degree)
        ]
        _, self._samplers = replica_samplers(
            sampler, [], batch, "dfly_draw_rows", self._rows
        )

    def __call__(
        self, corrected: Tensor, step: int
    ) -> TensorValue | tuple[TensorValue, TensorValue]:
        """Returns the step's picked token per request, on device 0.

        With a score, returns the ids beside the step's float32 scores.
        """
        picked = []
        scores = []
        for logits, local, rows in zip(
            replica_logits(corrected, self._head_weight),
            self._samplers,
            self._rows,
            strict=True,
        ):
            value = TensorValue(logits)
            view = value.rebind([rows, value.shape[1]])
            picked.append(local.sample_next(view, step))
            if self._score is not None:
                scores.append(ops.unsqueeze(self._score(view), axis=-1))
        drafts = join_replica_rows(
            picked, self._batch.devices, self._batch.signal_buffers
        ).rebind([self._batch_size])
        if not scores:
            return drafts
        return drafts, ops.squeeze(
            join_replica_rows(
                scores, self._batch.devices, self._batch.signal_buffers
            ),
            axis=-1,
        ).rebind([self._batch_size])

    def adopt_distributions(self) -> None:
        """Hands a sampled draft's distributions to the driver's sampler.

        Each replica's distributions stay on the replica that drew them,
        where the driver judges its drafts.
        """
        if isinstance(self._sampler, SampledDraftSampler):
            self._sampler.adopt_replica_distributions(
                [
                    local.distributions()
                    for local in self._samplers
                    if isinstance(local, SampledDraftSampler)
                ]
            )


def layer_slot(index: int) -> Tensor:
    """Returns a host ``uint32`` scalar naming a layer's cache slot."""
    return F.constant(index, DType.uint32, device=CPU())


def replica_rows(
    values: Sequence[TensorValue],
    batch: BlockBatch,
    per_request: int,
    name: str,
) -> list[TensorValue]:
    """Cuts each device's replica rows out of whole-batch per-device copies.

    Args:
        values: One copy of the whole batch's rows per device, each
            request holding ``per_request`` consecutive rows.
        batch: The block batch, whose ``data_parallel_splits`` bound each
            replica's requests.
        per_request: How many rows each request holds.
        name: Prefix of the sliced dimension's name.
    """
    splits = batch.data_parallel_splits
    assert splits is not None, (
        "a data-parallel block graph must pass data_parallel_splits"
    )
    return [
        ops.slice_tensor(
            value,
            [
                (
                    slice(
                        splits[replica] * per_request,
                        splits[replica + 1] * per_request,
                    ),
                    f"{name}_{i}",
                ),
                ...,
            ],
        )
        for i, (value, replica) in enumerate(
            zip(values, batch.replica_of, strict=True)
        )
    ]


def on_replicas(
    fn: Callable[..., Tensor], kv: PagedCacheValues, *rows: Tensor
) -> Tensor:
    """Runs ``fn(local_kv, *local_rows)`` on each device's own replica.

    A replica's cache tables and its rows hold different requests on each
    device, which no elementwise rule relates, so each device sees only its
    own: ``local_kv`` carries its shard of the lookup table and cache
    lengths, and each of ``rows`` is its shard.

    Args:
        fn: The per-replica computation.
        kv: The cache, placed per replica.
        *rows: Per-replica tensors, sharded over the batch axis.
    """

    def local(lookup: Tensor, lengths: Tensor, *shards: Tensor) -> Tensor:
        return fn(
            dataclasses.replace(kv, lookup_table=lookup, cache_lengths=lengths),
            *shards,
        )

    return F.call_on_mesh(
        local, kv.lookup_table.mesh, out_specs=rows[0].mapping
    )(kv.lookup_table, kv.cache_lengths, *rows)


def requests_of(rows: Tensor, requests: Tensor, width: int) -> Tensor:
    """Views each device's ``[requests * width, h]`` rows by request.

    Each replica holds its own request count, which a global reshape cannot
    name, so each device reshapes its shard to its own count.

    Args:
        rows: Per-replica rows, sharded over the batch axis.
        requests: A tensor with one entry per request, placed as ``rows``.
        width: The rows each request holds.
    """

    def local(rows: Tensor, requests: Tensor) -> Tensor:
        count = requests.shape[0]
        hidden = rows.shape[1]
        return F.rebind(rows, [count * width, hidden]).reshape(
            [count, width, hidden]
        )

    return F.call_on_mesh(local, rows.mesh, out_specs=rows.mapping)(
        rows, requests
    )


def flatten_requests(rows: Tensor) -> Tensor:
    """Flattens each device's ``[requests, width, h]`` rows to ``[rows, h]``.

    The inverse of :func:`requests_of`, per replica.
    """

    def local(rows: Tensor) -> Tensor:
        count, width, hidden = rows.shape
        return rows.reshape([count * width, hidden])

    return F.call_on_mesh(local, rows.mesh, out_specs=rows.mapping)(rows)


def source_rows(offsets: Tensor, anchor: Tensor, pre: Tensor) -> Tensor:
    """Returns each request's last committed row, in ``offsets``' frame.

    The block cache's length sits past the tokens this step commits and
    the verify's cache lengths before them, so their difference is the
    committed count and the source row is the request's start plus it,
    less one. Under data parallelism ``offsets`` is already rebased into
    the replica's local row space.
    """
    batch = anchor.shape[0]
    starts = F.rebind(offsets[:-1], [batch])
    committed = anchor - F.rebind(pre, anchor.shape)
    return starts + committed.cast(DType.int64) - 1


def gather_source_selections(
    merged_offsets: Tensor,
    anchor: Tensor,
    pre: Tensor,
    selection: Tensor,
) -> Tensor:
    """Gathers ``selection`` at each request's last committed row.

    Args:
        merged_offsets: ``[batch + 1]`` offsets of the merged window.
        anchor: ``[batch]`` the block cache's length, past the tokens
            this step commits.
        pre: ``[batch]`` the verify's cache lengths, before this step.
        selection: ``[rows, width]`` one captured selection over the
            merged window.
    """
    return F.gather(selection, source_rows(merged_offsets, anchor, pre), axis=0)


class _CaptureSink(Protocol):
    """A layer that records what it selects on each call."""

    selection_capture: list[Tensor] | None


_SinkT = TypeVar("_SinkT", bound=_CaptureSink)


@contextmanager
def capturing_taps(
    layers: Sequence[_SinkT],
) -> Generator[dict[_SinkT, list[Tensor]]]:
    """Captures what each of ``layers`` publishes on its capture sink.

    The recorded values are whatever the layer's ``selection_capture``
    sink appends, one tensor per call, in call order. The sinks are
    cleared on exit, so a pass outside this context captures nothing and
    its graph is unchanged.
    """
    captured: dict[_SinkT, list[Tensor]] = {layer: [] for layer in layers}
    for layer in layers:
        layer.selection_capture = captured[layer]
    try:
        yield captured
    finally:
        for layer in layers:
            layer.selection_capture = None


class AttentiveCorrection(MLPHiddenCorrection):
    """The intra-block correction with a gated block read beside the SwiGLU.

    Owns the four block weights -- the per-head gate, its per-slot bias
    column, the relative-distance bias table and the sink -- and the
    gated read over the block's own latents up to each slot. The model
    supplies the query, latent and output projections; the checkpoint
    keys are unchanged. The subclass sets ``key_width``, ``block_size``,
    ``num_heads`` and ``scale`` before the read.
    """

    key_width: int
    block_size: int
    num_heads: int
    scale: float
    block_rel_bias: Tensor
    block_sink: Tensor
    block_gate: Linear
    block_gate_bias: Tensor

    def _gated_block_read(
        self,
        query: Tensor,
        block_latents: Tensor,
        pair: Tensor,
        slot: int,
    ) -> Tensor:
        """The gated block read: each slot reads its block up to itself.

        Args:
            query: ``[batch, heads, key_width]`` the slot's projected
                queries.
            block_latents: ``[batch * (slot + 1), key_width]`` every
                request's block latents gathered so far, request-major.
            pair: ``[batch, 2 * hidden]`` the normalized pair, the
                gate's input.
            slot: Which block slot this call corrects.
        """
        batch = pair.shape[0]
        by_replica = pair.is_distributed and DP in pair.mesh.axis_names
        # Request b's key column c names its own slot. Under data
        # parallelism the columns are the same for every replica.
        col = F.range(
            0,
            slot + 1,
            dtype=DType.int32,
            device=DeviceMapping.replicated(pair.mesh)
            if by_replica
            else pair.mapping,
        )
        if by_replica:
            keys_idx = F.zeros_like(pair[:, :1]).cast(DType.int32) + F.reshape(
                col, [1, -1]
            )
            per_request = requests_of(block_latents, pair, slot + 1)
        else:
            keys_idx = F.broadcast_to(
                F.reshape(col, [1, -1]), [batch, slot + 1]
            )
            per_request = F.reshape(
                F.rebind(block_latents, [batch * (slot + 1), self.key_width]),
                [batch, slot + 1, self.key_width],
            )
        keys = F.gather_nd(per_request, F.unsqueeze(keys_idx, -1), batch_dims=1)
        # The query against every column, biased by how far back the key
        # is; the bias tables are drawn zero.
        back = slot - F.reshape(col, [1, -1])
        rel = F.gather(
            F.cast(self.block_rel_bias, DType.float32),
            F.clamp(back, 0, self.block_size - 1),
            axis=1,
        ).permute([1, 0, 2])
        cols = slot + 1
        q_b = F.cast(
            F.broadcast_to(
                F.unsqueeze(query, 2),
                [batch, self.num_heads, cols, self.key_width],
            ),
            DType.float32,
        )
        k_b = F.cast(
            F.broadcast_to(
                F.unsqueeze(keys, 1),
                [batch, self.num_heads, cols, self.key_width],
            ),
            DType.float32,
        )
        logits = F.squeeze(F.sum(q_b * k_b, axis=-1), -1) * self.scale + rel
        # The sink joins the denominator only.
        sink = F.reshape(F.cast(self.block_sink, DType.float32), [1, -1, 1])
        total = F.log(
            F.sum(F.exp(logits), axis=-1)
            + F.exp(F.broadcast_to(sink, [1, self.num_heads, 1]))
        )
        probs = F.exp(logits - total)
        p_b = F.broadcast_to(
            F.unsqueeze(probs, -1),
            [batch, self.num_heads, cols, self.key_width],
        )
        read = F.squeeze(F.sum(p_b * k_b, axis=2), 2)
        # The per-head gate: tanh of the pair's projection plus the
        # slot's bias column.
        slot_bias = F.cast(self.block_gate_bias, DType.float32)[
            :, slot : slot + 1
        ].permute([1, 0])
        if not by_replica:
            slot_bias = slot_bias.to(pair.mapping)
        gate = F.tanh(F.cast(self.block_gate(pair), DType.float32) + slot_bias)
        return read * F.unsqueeze(gate, -1)


class _DFlyDraft(Protocol):
    """What the DFly2 proposer base reads off its drafter."""

    width: int
    mask_token_id: int


_DraftT = TypeVar("_DraftT", bound=_DFlyDraft)
_TargetT = TypeVar("_TargetT")


class DFlyProposer(Generic[_DraftT, _TargetT]):
    """The DFly2 block: the target's embedding and head, the drafter.

    A DFly2 drafter has no cache of its own, so ``materialize`` returns
    the verify's taps as the block state and the driver hands the
    target's own collection as the block cache. The drafter call, the
    correction and the row builder are the model's hooks; the models
    subclass this, naming their drafter and target types.
    """

    samples_from_anchor = False
    supports_zero_draft_rows = False
    draft_cache = DraftCache.TARGET
    confidence_outputs = False
    """Set by the factory under a per-row verify, so ``head`` returns the
    drafts beside their head-free scores."""

    def __init__(self, draft: _DraftT, target: _TargetT) -> None:
        self.draft = draft
        self.target = target
        self.block_size = draft.width
        self.mask_token_id = draft.mask_token_id

    def materialize(
        self,
        batch: object,
        target_hidden: object,
        ctx_kv: list[KVCacheInputsPerDevice[TensorValue, BufferValue]],
    ) -> object:
        """Returns the verify's taps as the block state.

        The drafter's layers share the target's cache, which the verify
        wrote, so there is no context KV to write.
        """
        del batch, ctx_kv
        return target_hidden
