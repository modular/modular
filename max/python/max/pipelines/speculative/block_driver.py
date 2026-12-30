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
"""Model-agnostic driver for block (DFlash / DSpark) speculative decoding.

A block draft spends its whole ``K`` token budget in one parallel forward over
the accepted token followed by ``K - 1`` mask tokens, and reads every proposal
out of that single pass. That makes it the structural complement of the
sequential drafts in :mod:`.driver`: no per-step loop, so no carried hidden
state, no per-step cache advance, no token shift and no stack at the end.

Like :class:`~.driver.SequentialDriver`, this driver runs on graph values, but
nothing outside it has to. A caller may pass experimental
:class:`~max.tensor.Tensor` inputs, one per device, and gets
``Tensor`` outputs back; an adapter that subclasses
:class:`~.driver.TensorAdapter` reads and returns ``Tensor`` values too. Both
convert at the boundary, so a ModuleV3 model never reaches for the graph API.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from typing import Any, Generic, Literal, Protocol, TypeVar

from max import functional as F
from max import tree
from max.dtype import DType
from max.graph import (
    BufferType,
    BufferValue,
    DeviceRef,
    Dim,
    DimLike,
    StaticDim,
    TensorType,
    TensorValue,
    Value,
    ops,
)
from max.nn import Module as ModuleV3
from max.nn._graph_ops import _is_amd_gpu, topk_fused_sampling_with_dist
from max.nn._graph_ops.sampling import (
    AcceptanceSampler,
    AcceptanceWatermark,
    _draft_step_seed,
)
from max.nn._graph_ops.state_space import write_state_rows
from max.nn._request_pools import PoolRows, RequestPool, RequestRow
from max.nn.common_layers.kv_cache import (
    PagedCacheValues as UpstreamPagedCacheValues,
)
from max.nn.kv_cache import (
    KVCacheInputsPerDevice,
    PagedCacheValues,
    RecurrentStateInputsPerDevice,
)
from max.nn.legacy.layer import Module
from max.tensor import Tensor
from max.tensor.realization_context import current_realization_context
from max.tensor.sharding import DeviceMapping, DeviceMesh
from typing_extensions import override

from ._tensor_compat import as_graph_values, as_tensors
from .config import MAGIC_DRAFT_TOKEN_ID, SpeculativeConfig
from .draft_prefix import merge_draft_prefixes
from .driver import (
    _B,
    _T,
    _V,
    BufferLike,
    DraftCache,
    SequentialBatch,
    TensorAdapter,
    TensorLike,
    _for_adapter,
    _from_adapter,
    verify_width_scalar_of,
)
from .ragged_token_merger import (
    RaggedTokenMerger,
    _shape_to_scalar,
    compute_host_merged_offsets,
)
from .spec_input_types import (
    DRAFT_PROBS,
    WATERMARK_STATE,
    SpecDecodeGraphSignature,
    SpecDecodeInputTypeSpec,
    draft_probs_rows_name,
    replica_leader_devices,
    with_request_pool,
    with_sampled_draft,
    without_mixed_step_split,
)
from .spec_target import Verified
from .spec_width_policy import declares_skippable_draft
from .unified_graph_ops import (
    DraftRowParameters,
    acceptance_verdict,
    apply_overlap_bitmask,
    broadcast_per_device,
    pick_next_tokens,
    replica_rows,
    replica_verdict,
)
from .verify_budget import (
    floored_survival,
    merged_draft_counts,
    rows_without_proposals,
    select_replica_verify_lengths,
)

__all__ = [
    "Accepted",
    "ArgmaxDraftSampler",
    "BlockBatch",
    "BlockCaches",
    "BlockDriver",
    "BlockProposer",
    "BlockState",
    "BlockTarget",
    "DraftSampler",
    "ReplicaWatermark",
    "SampledDraftSampler",
    "SpecWatermark",
    "TargetHeadBlockProposer",
    "batch_verify_width",
    "batch_verify_width_scalar",
    "block_dispatch_metadata",
    "block_kv_with_dispatch",
    "block_mla_dispatch_metadata",
    "local_row_offsets",
    "replica_samplers",
    "select_candidate_path",
]

_MLA_DISPATCH_WIDTHS = (3, 6)
"""An MLA dispatch record before and after its mixed-step decode view."""


def block_dispatch_metadata(meta: TensorValue | None, k: int) -> TensorValue:
    """Rebuilds the MHA dispatch metadata at the draft block's query width.

    The 4-int CPU buffer is ``[batch_size, q_max_seq_len, num_partitions,
    max_cache_valid_length]``. Neither manager-supplied buffer fits the block:
    the leaf's own metadata carries the *verify* query width, which equals the
    block only on a decode batch and is far larger on a prefill batch, where
    the oversized query bound can drive the block's first attention layer to
    NaN. ``num_partitions`` is zeroed so the kernel recomputes the split-K
    count for the drafter's own head geometry instead of reusing the target's.

    Args:
        meta: The leaf's verify-width dispatch metadata buffer.
        k: The draft block width (anchor slot plus drafted tokens).

    Returns:
        The rebuilt dispatch metadata buffer.

    Raises:
        AssertionError: If ``meta`` is not an MHA leaf's 4-int buffer.
    """
    assert meta is not None
    assert meta.shape[0] == 4, (
        "MHA dispatch metadata holds four host ints [batch_size, "
        "q_max_seq_len, num_partitions, max_cache_valid_length]; got a "
        f"{meta.shape[0]!r}-wide buffer. An MLA leaf's three device ints are "
        "rebuilt by block_mla_dispatch_metadata."
    )
    cpu = DeviceRef.CPU()
    return ops.concat(
        [
            meta[0:1],
            ops.constant(k, DType.int64, device=cpu).reshape((1,)),
            ops.constant(0, DType.int64, device=cpu).reshape((1,)),
            meta[3:4],
        ],
        axis=0,
    )


def block_mla_dispatch_metadata(
    meta: TensorValue | None, k: int
) -> TensorValue:
    """Rebuilds the MLA dispatch metadata at the draft block's query width.

    The device buffer is ``[batch_size, max_prompt_length, num_partitions]``,
    followed on a 6-int buffer by the mixed-step decode view's three, which a
    draft block zeroes because it never splits. Like the MHA one, the
    leaf's own metadata carries the *verify* query width; the block rewrites
    it to its own width so no consumer of the buffer sees the verify's. (On
    AMD the decode fold's query bound comes from the collection's
    ``max_prompt_length`` input, which :func:`block_kv_with_dispatch` also
    pins to the block width.)
    ``num_partitions`` is passed through as fetched rather than zeroed: AMD
    dense MLA sizes its split from the batch and cache length, not the query
    width, so the fetched count is the block's too. Elsewhere (SM100, AMD
    sparse) the count was sized for the verify width, which only makes the
    split suboptimal, never wrong.

    Args:
        meta: The leaf's verify-width dispatch metadata buffer.
        k: The draft block width (anchor slot plus drafted tokens).

    Returns:
        The rebuilt dispatch metadata buffer.

    Raises:
        AssertionError: If ``meta`` is not an MLA leaf's 3-int or 6-int
            buffer.
    """
    assert meta is not None
    width = int(meta.shape[0])
    assert width in _MLA_DISPATCH_WIDTHS, (
        "MLA dispatch metadata holds three device ints [batch_size, "
        "max_prompt_length, num_partitions], or six with the decode view; got "
        f"a {meta.shape[0]!r}-wide buffer. An MHA leaf's four host ints are "
        "rebuilt by block_dispatch_metadata."
    )
    parts = [
        meta[0:1],
        ops.constant(k, DType.int64, device=meta.device).reshape((1,)),
        meta[2:3],
    ]
    if width > 3:
        parts.append(
            ops.constant(0, DType.int64, device=meta.device).broadcast_to(
                [width - 3]
            )
        )
    return ops.concat(parts, axis=0)


def _block_kv_dispatch_metadata(
    meta: TensorValue | None, k: int
) -> TensorValue:
    """Rebuilds the dispatch metadata whichever leaf packed ``meta``.

    The metadata's static width names its leaf: four ints are the MHA
    kernel's host buffer, three or six the MLA kernel's device one. Each builder
    then refuses the other leaf's buffer, so a mis-routed cache fails at
    graph build instead of slicing past its metadata's end.
    """
    assert meta is not None
    if int(meta.shape[0]) in _MLA_DISPATCH_WIDTHS:
        return block_mla_dispatch_metadata(meta, k)
    return block_dispatch_metadata(meta, k)


def block_kv_with_dispatch(
    block_kv: list[PagedCacheValues], k: int
) -> list[PagedCacheValues]:
    """The block caches with the dispatch buffer rebuilt at width ``k``.

    The builder is picked per leaf: an MHA leaf packs four host ints, an MLA
    leaf three or six on-device ones. The block width also becomes the
    caches' ``max_prompt_length`` for both leaf kinds alike, since the kernel
    router reads the query width off that input.
    """
    return [
        replace(
            kv,
            attention_dispatch_metadata=_block_kv_dispatch_metadata(
                kv.attention_dispatch_metadata, k
            ),
            max_prompt_length=ops.constant(
                k, DType.uint32, device=DeviceRef.CPU()
            ).broadcast_to([1]),
        )
        for kv in block_kv
    ]


def local_row_offsets(
    offsets: TensorValue, splits: TensorValue, replica: int, dim_name: str
) -> TensorValue:
    """One replica's slice of a ragged offset vector, rebased to zero.

    A ragged offset vector has one entry more than it has rows, so a replica
    owning rows ``[start, end)`` needs entries ``[start, end]``; and the
    tensors it indexes hold only its own rows, so the slice is shifted to
    start at zero. Every data-parallel slice in a block graph is this.
    """
    start = splits[replica]
    local = ops.slice_tensor(
        offsets, [(slice(start, splits[replica + 1] + 1), dim_name)]
    )
    return local - offsets[start]


_TargetHiddenT = TypeVar("_TargetHiddenT", contravariant=True)
"""The target's captured-hidden payload, opaque to the driver.

Handed from the verify callable straight to
:meth:`BlockProposer.materialize`. Contravariant because it is only ever
consumed here -- nothing on this side hands it back out.
"""

_BlockHiddenT = TypeVar("_BlockHiddenT")
"""The draft's block hidden states, opaque to the driver.

Handed from :meth:`BlockProposer.forward_block` straight to
:meth:`BlockProposer.head`.
"""


def _pad_draft_vocab(dists: TensorValue, vocab_size: int) -> TensorValue:
    """Widens draft distributions to the target's padded vocabulary.

    A drafter whose vocabulary stops at the model's real tokens never
    proposes the ids the target pads its logits with, so their draft
    probability is zero.

    Args:
        dists: The ``[..., drafter_vocab]`` draft distributions.
        vocab_size: The target's logits width.

    Returns:
        The distributions, zero-padded to ``vocab_size`` when narrower.

    Raises:
        ValueError: If the drafter's width is not static or is wider than
            ``vocab_size``. The caller labels the result ``vocab_size`` wide,
            so passing such a tensor through would mislabel it.
    """
    width = dists.shape[-1]
    if not isinstance(width, StaticDim):
        raise ValueError(
            f"draft distributions need a static vocabulary width to pad to"
            f" {vocab_size}, got {width}"
        )
    if int(width) > vocab_size:
        raise ValueError(
            f"draft distributions are {int(width)} wide, wider than the"
            f" target's {vocab_size}"
        )
    if int(width) == vocab_size:
        return dists
    missing = vocab_size - int(width)
    return ops.pad(dists, [0, 0] * (dists.rank - 1) + [0, missing])


@tree.dataclass(frozen=True)
class BlockBatch(Generic[_T, _B, _V]):
    """One block spec-decode iteration's graph inputs, merged.

    Mirrors :class:`~.driver.SequentialBatch` for the block shape, including
    the value types: graph values by default, single-device
    :class:`~max.tensor.Tensor` values for the adapters that
    subclass :class:`~.driver.TensorAdapter`. The optional fields are the
    ones a ``distributed=False`` signature does not declare; the
    single-device DFlash graphs leave them unset.
    """

    tokens: _T
    input_row_offsets: _T
    draft_tokens: _T
    kv_collections: list[KVCacheInputsPerDevice[_T, _B]]
    draft_kv_collections: list[KVCacheInputsPerDevice[_T, _B]]
    passthrough_kv: Mapping[
        str,
        Sequence[
            KVCacheInputsPerDevice[_T, _B]
            | RecurrentStateInputsPerDevice[_T, _B]
        ],
    ]
    """Target cache leaves past the primary one, keyed by the model's name.

    The primary leaf anchors the draft: its pre-iteration ``cache_lengths`` is
    where the draft materializes the target's context KV."""
    return_n_logits: _T
    devices: Sequence[DeviceRef]
    signal_buffers: list[_B]
    ep_inputs: list[_V] | None

    merged_tokens: _T
    merged_offsets: _T
    merged_offsets_per_dev: list[_T]

    host_merged_offsets: _T | None
    """CPU mirror of :attr:`merged_offsets`, letting a sharded target size its
    collectives without waiting on the device."""
    data_parallel_splits: _T | None
    """Per-replica batch boundaries, ``None`` on a single-replica graph."""
    data_parallel_degree: int
    batch_context_lengths: list[_T]
    """Per-device cache-length tensors, for a target with a sparse-attention
    budget to size."""

    vision_embeddings: list[_T]
    """Per-device merged vision embeddings, empty for a text-only target.

    A vision target scatters these into the merged sequence before running its
    stack."""
    vision_scatter_indices: list[_T]
    """Per-device merge positions for :attr:`vision_embeddings`."""

    extra: Mapping[str, Any]
    """Graph inputs the driver carries but never reads, keyed by the model.

    A model whose signature declares inputs outside the canonical set reaches
    them from its adapters through here, rather than the driver growing a
    field per model for values none of its phases understand."""

    num_accepted: _T | None
    """How many draft tokens each request accepted, ``None`` before the accept.

    Set for the phases that run after the accept, so a target carrying state
    no length pointer can rewind -- a linear-attention recurrence, say -- can
    roll that state onto the accepted prefix without the driver knowing what
    the state is."""

    host_input_row_offsets: _T | None = None
    """CPU mirror of the original chunk offsets, before adding draft rows."""

    draft_slot_ids: TensorValue | None = None
    """Which block rows this step drafts, ``None`` on a graph that always
    drafts. Its extent is the row count: ``batch_size * K`` to draft, zero to
    skip. See :attr:`SpecDecodeInputTypeSpec.include_skippable_draft`."""

    draft_block_offsets: TensorValue | None = None
    """Runtime replacement for the block's fixed-``K``-stride row offsets,
    ``None`` on a graph that always drafts."""
    verify_lengths: _T | None = None
    """Each row's merged draft count, ``None`` on a graph that verifies
    a fixed prefix. A row with proposals merges its verify length; a
    no-proposal row merges all ``K`` slots on a full-width step, as the
    fixed-prefix merge does, and none on a narrower one."""
    packed_drafts: Dim | None = None
    """The per-row step's packed draft count, ``None`` on other exports.

    A per-row export binds all ``K`` drafts every step, so the draft axis
    cannot tell a context step from a decode one; this count can.
    """

    packed_verify_width: Dim | None = None
    """The per-row step's verify width, ``None`` on other exports: ``K``
    when the step packs drafts, zero on a context step."""

    prompt_chunk: TensorValue | None = None
    """Per-row only: a host bool, whether a row brings prompt tokens, since
    narrow rows can hide a long one under the ``B * (K + 1)`` token count."""

    block_size: int = 0
    """``K``, so a phase can turn :attr:`draft_slot_ids`' extent into a
    sequence count. Zero only on a batch built before the driver knew it."""

    merged_live_ends: _T | None = None
    """Each row's live end in the merged frame, ``None`` on other exports.

    An anchored per-row merge parks a replica's unspent budget as filler
    behind its last row's live end, so a consumer that wants a row's last
    live row reads this tensor instead of ``merged_offsets[j + 1]``."""

    verify_width_scalar: Callable[[DeviceRef, DType], TensorValue] | None = None
    """Builds the step's verify width as a device scalar, ``None`` off a
    per-row export.

    The driver builds it once, so the state kernels and
    :func:`batch_verify_width_scalar` read one derivation of the width.
    """

    no_proposals: TensorValue | None = None
    """Per-row only: each row without real drafts, computed once at the
    merge so the accept and the output phases share one build."""

    @property
    def drafts_all_rows(self) -> bool:
        """Whether every row in the batch drafts, as it always did."""
        return self.draft_slot_ids is None

    @property
    def num_draft_seqs(self) -> Dim:
        """How many sequences this step drafts for: ``batch_size``, or zero.

        Symbolic, so the graph carries one row count through the block rather
        than branching on which of the two it is.
        """
        if self.draft_slot_ids is None:
            return self.batch_size
        assert self.block_size > 0, (
            "a skippable-draft batch must carry its block size"
        )
        return self.draft_slot_ids.shape[0] // self.block_size

    @property
    def batch_size(self) -> Dim:
        """The batch's row count, read off the draft tokens' leading dim."""
        return self.draft_tokens.shape[0]

    @property
    def devices_per_replica(self) -> int:
        """How many devices share one data-parallel replica's rows."""
        return self.n_devs // self.data_parallel_degree

    @property
    def replica_of(self) -> list[int]:
        """Which replica owns each device's rows, by device index."""
        per_replica = self.devices_per_replica
        return [i // per_replica for i in range(self.n_devs)]

    @property
    def n_devs(self) -> int:
        """Number of devices the target and draft are sharded across."""
        return len(self.devices)

    @property
    def device0(self) -> DeviceRef:
        """The device that owns the batch-wide (non-sharded) tensors."""
        return self.devices[0]

    @property
    def num_draft_tokens(self) -> Dim:
        """How many tokens the previous iteration proposed."""
        return self.draft_tokens.shape[1]

    @property
    def verify_width(self) -> Dim:
        """The draft width the target's verify reads.

        :attr:`num_draft_tokens`, except on a per-row export, which binds
        all ``K`` drafts even on a context step that packs none.
        """
        if self.packed_verify_width is None:
            return self.num_draft_tokens
        return self.packed_verify_width


def batch_verify_width(
    batch: BlockBatch[_T, _B, _V] | SequentialBatch[_T, _B, _V],
) -> Dim:
    """Returns the draft width the target's verify reads this step.

    State kernels that capture or roll back per draft use this width, not
    ``K``: a per-row export binds ``K`` drafts even on a step that verifies
    none.
    """
    if isinstance(batch, BlockBatch):
        return batch.verify_width
    if batch.verify_width is not None:
        return Dim(batch.verify_width)
    return batch.num_draft_tokens


def batch_verify_width_scalar(
    batch: BlockBatch[_T, _B, _V] | SequentialBatch[_T, _B, _V],
    device: DeviceRef,
    dtype: DType = DType.int64,
) -> TensorValue:
    """Returns :func:`batch_verify_width` as a scalar built on ``device``.

    A per-row export reads the builder its driver stored, so the scalar and
    the driver's own width read share one derivation.
    """
    if batch.verify_width_scalar is not None:
        return batch.verify_width_scalar(device, dtype)
    return _shape_to_scalar(batch_verify_width(batch), device, dtype)


def batch_data_parallel_splits(
    batch: BlockBatch[_T, _B, _V] | SequentialBatch[_T, _B, _V],
) -> _T | None:
    """Returns the batch's per-replica row boundaries, ``None`` without DP.

    A block batch carries its splits directly; a sequential one holds them
    in its distributed inputs, which a single-device graph omits.
    """
    if isinstance(batch, BlockBatch):
        return batch.data_parallel_splits
    if batch.distributed is None:
        return None
    return batch.distributed.data_parallel_splits


@tree.dataclass(frozen=True)
class Accepted:
    """What the accept phase produced, corrected.

    :attr:`num_accepted` is already zeroed for rows that carried no real
    proposal, so every phase downstream reads one number instead of
    re-deriving the correction -- which is what the hand-written modules did,
    twice each, once for the block position and once for the returned metric.
    """

    num_accepted: TensorValue
    next_tokens: TensorValue
    """The token this iteration commits, one per row."""
    commit_lengths: TensorValue
    """How many tokens this iteration commits: the prompt for a prefill row,
    the accepted count plus the bonus token for a decode row."""
    is_prefill: TensorValue
    """Per-row flag: this iteration carried no proposals to verify."""


@dataclass(frozen=True)
class BlockCaches:
    """The two positions a block draft reads its own KV cache at.

    ``ctx`` sits at the pre-iteration cache length, where the draft
    materializes the target's context KV; ``block`` sits past the tokens this
    iteration commits, where the block forward writes. Both are the same
    per-device caches, differing only in ``cache_lengths``.
    """

    ctx: list[PagedCacheValues]
    block: list[PagedCacheValues]


BlockState = object
"""What a proposer's ``materialize`` hands its own ``forward_block`` and
``head``, opaque to the driver. A proposer of the old shape returns
``None``."""


class BlockProposer(Protocol[_TargetHiddenT, _BlockHiddenT, _T, _B, _V]):
    """A draft that emits all ``K - 1`` proposals from one parallel forward.

    Runs on graph values unless it subclasses
    :class:`~.driver.TensorAdapter`, in which case its type arguments are
    ``Tensor``.
    """

    block_size: int
    """``K``: the anchor slot plus the ``K - 1`` tokens drafted after it."""
    mask_token_id: int
    """Fills the block's tail, one slot per token to be drafted."""
    samples_from_anchor: bool
    """Whether the anchor slot's own logits predict a draft token.

    The anchor carries the committed token. A DFlash draft drops its position
    and proposes ``K - 1``; the dense DSpark drafter reads all ``K``. The
    difference is the acceptance sampler's step count as well as the head's
    output width, which is why it is declared rather than inferred."""
    supports_zero_draft_rows: bool
    """Whether this draft runs on the runtime row count the driver hands it
    rather than on ``batch_size``. That count is zero on a step whose drafts
    nothing would verify. A draft without it drafts every row even where the
    schedule skips.

    TODO(SERVOPT-1610): Every draft is meant to support this. The field goes
    away once each one is written against the draft row count."""

    def materialize(
        self,
        batch: BlockBatch[_T, _B, _V],
        target_hidden: _TargetHiddenT,
        ctx_kv: list[KVCacheInputsPerDevice[_T, _B]],
    ) -> BlockState | None:
        """Writes the target's context KV into the draft's cache.

        May instead return a :class:`BlockState`, which the driver passes
        as an extra trailing argument to :meth:`forward_block` and
        :meth:`head`, so the draft keeps no per-step state on itself. A
        draft that returns ``None`` is called without that argument.

        A draft that reads only the target's cache may define an optional
        ``draft_cache`` attribute set to :attr:`DraftCache.TARGET`; the
        driver reads it with ``getattr``, and its block cache is then the
        target's.
        """
        ...

    def embed_block(
        self, batch: BlockBatch[_T, _B, _V], block_ids: _T
    ) -> list[_T]:
        """Embeds the flattened block token ids, per device.

        The driver only carries the result to :meth:`forward_block`, so what
        the list holds is this proposer's own convention: a draft that needs
        more than one per-rank value packs them into it, as long as
        :meth:`forward_block` unpacks them the same way.
        """
        ...

    def forward_block(
        self,
        batch: BlockBatch[_T, _B, _V],
        embeds: list[_T],
        offsets: list[_T],
        block_kv: list[KVCacheInputsPerDevice[_T, _B]],
    ) -> _BlockHiddenT:
        """Runs the draft over the whole block; returns its hidden states.

        A draft whose :meth:`materialize` returned a :class:`BlockState`
        takes it as one more trailing argument; the driver passes none
        otherwise.
        """
        ...

    def head(
        self,
        batch: BlockBatch[_T, _B, _V],
        block_hs: _BlockHiddenT,
        accepted: Accepted,
        sampler: DraftSampler,
    ) -> _T | tuple[_T, ...]:
        """Turns the block's hidden states into the next step's proposals.

        ``[batch.num_draft_seqs, K - 1]``, or ``[batch.num_draft_seqs,
        num_speculative_tokens]`` when the driver verifies fewer proposals than
        the block holds. ``batch.num_draft_seqs`` is ``batch_size`` for every
        proposer without :attr:`supports_zero_draft_rows`. The driver pads a
        skipping step's empty result back out to the fixed output shape.

        Owns the head's scoring: which ``lm_head``, whether the anchor slot is
        sliced off before or after the projection, logit softcapping. The
        tokens themselves come from ``sampler``, which the driver picks for
        the configured ``draft_proposal``.

        A proposer that declares ``confidence_outputs`` returns its drafts
        beside one head-free score per position; the driver unpacks and
        pads each beside the drafts. Every other proposer returns the
        drafts alone.

        A draft whose :meth:`materialize` returned a :class:`BlockState`
        takes it as one more trailing argument; the driver passes none
        otherwise.
        """
        ...


class DraftSampler(Protocol):
    """Picks a block draft's tokens from the logits its head scores.

    The driver hands one to :meth:`BlockProposer.head`, so a head scores its
    logits once and serves both ``draft_proposal`` modes. A head whose
    positions never read each other's tokens calls :meth:`sample_all`; a head
    whose logits at each position depend on the tokens picked before it calls
    :meth:`sample_next` once per position, in order.
    """

    def sample_all(self, logits: TensorValue) -> TensorValue:
        """Picks every position's token at once.

        Args:
            logits: ``[batch_size, n, vocab_size]`` target-vocab logits.

        Returns:
            ``[batch_size, n]`` token ids.
        """
        ...

    def sample_next(
        self,
        logits: TensorValue,
        position: int,
        token_ids: TensorValue | None = None,
    ) -> TensorValue:
        """Picks one position's token for every row.

        Args:
            logits: ``[batch_size, m]`` logits for this position. ``m`` is
                whatever space the head scores -- the target vocabulary, a
                pruned draft vocabulary, a candidate list -- and the head maps
                the returned index back to a token itself.
            position: The position in the block, from 0.
            token_ids: ``[batch_size, m]`` target-vocab id of each column, when
                the head scores less than the whole target vocabulary.

        Returns:
            The ``[batch_size]`` column index picked.
        """
        ...


class ReplicaWatermark(AcceptanceWatermark, Protocol):
    """Processes a replica's verdict and subsequent drafts on its device.

    A sampled draft hands each position's draw to :meth:`draw`, in order, and
    keeps the draft it returns.
    """

    def draw(
        self,
        position: int,
        dist: TensorValue,
        token: TensorValue,
        earlier: Sequence[TensorValue],
        seed: TensorValue,
        into: PoolRows,
    ) -> TensorValue:
        """Returns the draft at ``position``.

        It writes the distribution that the next step's verifier reads, in
        place of the one the sampler drew from, to ``into``.

        Args:
            position: The position in the block, from 0.
            dist: ``[rows, vocab_size]`` float32, the distribution the sampler
                drew ``token`` from.
            token: ``[rows]`` int64, the sampler's draw.
            earlier: The drafts at the block's earlier positions, ``[rows]``
                int64 each.
            seed: The replica's per-row seeds.
            into: Each row's pool row for ``position``.
        """
        ...


class SpecWatermark(Protocol):
    """A text watermark a block spec-decode graph carries.

    A profile can select targets before verification or change the final
    token and draft draws. All it needs of a request, such as the parameters
    the request sent, is in the request's :attr:`state`, whose first bytes the
    serving engine builds. Each data-parallel replica keeps its requests' state
    on its first device, where it drafts and verifies them.
    """

    @property
    def profile(self) -> str:
        """The name an export records, which selects the engine's profile."""
        ...

    @property
    def custom_extensions(self) -> Sequence[Path]:
        """Kernel packages that the profile's ops need, if not built in."""
        ...

    @property
    def state(self) -> RequestRow:
        """One request's row of the state. All zeros is no watermark."""
        ...

    def artifact_dims(self) -> Mapping[str, int]:
        """Returns the sizes an export records for the layout of the state.

        The serving engine uses them to build the row a request starts from.
        """
        ...

    def bind(self, state: Sequence[RequestPool]) -> Sequence[ReplicaWatermark]:
        """Binds one watermark to each replica's pool of the state."""
        ...


class ArgmaxDraftSampler(DraftSampler):
    """Takes each position's argmax, for ``draft_proposal="argmax"``."""

    @override
    def sample_all(self, logits: TensorValue) -> TensorValue:
        return ops.squeeze(
            ops.argmax(as_graph_values(logits), axis=-1), axis=-1
        )

    @override
    def sample_next(
        self,
        logits: TensorValue,
        position: int,
        token_ids: TensorValue | None = None,
    ) -> TensorValue:
        del position, token_ids
        return ops.squeeze(
            ops.argmax(as_graph_values(logits), axis=-1), axis=-1
        )


class SampledDraftSampler(DraftSampler):
    """Samples each position and saves the proposal the verifier will use.

    Each position draws as a sequential draft's sampled step does: the
    request's temperature, top-k and top-p applied to the draft's logits.
    Rejection sampling is exact for any proposal the draft actually samples
    from, so saving the truncated distribution the kernel drew from as ``q``
    keeps the two consistent.
    """

    @staticmethod
    def _draw(
        logits: TensorValue,
        *,
        seed: TensorValue,
        temperature: TensorValue,
        top_k: TensorValue,
        top_p: TensorValue,
        into: PoolRows | None = None,
    ) -> tuple[TensorValue, TensorValue | None]:
        """Draws one token per row under the row's sampling parameters.

        Returns the drawn column index and the float32 masked, renormalized
        distribution it was drawn from, as
        :func:`~max.nn._graph_ops.topk_fused_sampling_with_dist` returns
        them. A row's draw depends only on its own ``seed``, never on its
        slot among co-launched rows.

        Args:
            logits: ``[rows, width]`` logits over whatever columns the head
                scored: the target vocabulary, a pruned one, a candidate
                list.
            seed: Per-row RNG keys, uint64 ``[rows]``.
            temperature: Per-row temperature, float32 ``[rows]``.
            top_k: Per-row top-k, int64 ``[rows]``.
            top_p: Per-row top-p, float32 ``[rows]``.
            into: The pool row that takes each row's distribution, which is
                then not returned.
        """
        rows = [logits.shape[0]]
        return topk_fused_sampling_with_dist(
            logits,
            top_k=top_k.rebind(rows),
            temperature=temperature.rebind(rows),
            top_p=top_p.rebind(rows),
            seed=seed.rebind(rows),
            into=into,
        )

    def __init__(
        self,
        *,
        seed: TensorValue,
        temperature: TensorValue,
        top_k: TensorValue,
        top_p: TensorValue,
        vocab_size: int,
        rows: DimLike = "batch_size",
    ) -> None:
        self._seed = seed
        self._temperature = temperature
        self._top_k = top_k
        self._top_p = top_p
        self._vocab_size = vocab_size
        # ``batch_size``, or the drafting sequences of a step that can skip.
        # The per-row parameters carry the same count.
        self._rows = rows
        self._all_dists: TensorValue | None = None
        self._next_dists: list[TensorValue] = []
        self._replica_dists: list[TensorValue] | None = None

    def _draw_all(
        self, logits: TensorValue, into: PoolRows | None = None
    ) -> tuple[TensorValue, TensorValue | None]:
        """Draws every position at once, as :meth:`_draw` draws each."""
        logits = as_graph_values(logits)
        n = int(logits.shape[1])
        vocab = logits.shape[2]

        def per_position(param: TensorValue) -> TensorValue:
            return ops.broadcast_to(
                ops.unsqueeze(param, axis=1), [self._rows, n]
            ).reshape((-1,))

        seeds = ops.stack(
            [_draft_step_seed(self._seed, i) for i in range(n)], axis=1
        ).reshape((-1,))
        if into is not None:
            into = PoolRows(into.pool, into.rows.reshape((-1,)))
        tokens, dist = self._draw(
            logits.rebind([self._rows, n, vocab]).reshape((-1, vocab)),
            seed=seeds,
            temperature=per_position(self._temperature),
            top_k=per_position(self._top_k),
            top_p=per_position(self._top_p),
            into=into,
        )
        if dist is not None:
            dist = dist.reshape((self._rows, n, vocab))
        return tokens.reshape((self._rows, n)), dist

    def _draw_next(
        self, logits: TensorValue, position: int, into: PoolRows | None = None
    ) -> tuple[TensorValue, TensorValue | None]:
        """Draws ``position`` with the seed it has in every block."""
        logits = as_graph_values(logits)
        return self._draw(
            logits.rebind([self._rows, logits.shape[1]]),
            seed=_draft_step_seed(self._seed, position),
            temperature=self._temperature,
            top_k=self._top_k,
            top_p=self._top_p,
            into=into,
        )

    @override
    def sample_all(self, logits: TensorValue) -> TensorValue:
        assert self._all_dists is None and not self._next_dists
        tokens, self._all_dists = self._draw_all(logits)
        return tokens

    @override
    def sample_next(
        self,
        logits: TensorValue,
        position: int,
        token_ids: TensorValue | None = None,
    ) -> TensorValue:
        assert self._all_dists is None
        assert position == len(self._next_dists), (
            "positions must be drawn in order"
        )
        index, dist = self._draw_next(logits, position)
        assert dist is not None
        if token_ids is not None:
            dist = _scatter_to_vocab(
                dist, as_graph_values(token_ids), self._vocab_size
            )
        self._next_dists.append(dist)
        return index

    def distributions(self) -> TensorValue:
        """The ``[rows, n, vocab_size]`` proposals for the next verifier."""
        if self._all_dists is not None:
            return self._all_dists
        return ops.stack(self._next_dists, axis=1)

    @property
    def row_parameters(self) -> DraftRowParameters:
        """This sampler's per-row sampling parameters, on its device."""
        return DraftRowParameters(
            seed=self._seed,
            temperature=self._temperature,
            top_k=self._top_k,
            top_p=self._top_p,
        )

    def split_placed(
        self,
        subsets: Sequence[DraftRowParameters],
        rows: Sequence[DimLike],
    ) -> Sequence[SampledDraftSampler]:
        """Returns samplers that each draw a subset of this one's rows.

        A data-parallel head takes one per replica, so each replica draws its
        own rows. Every draw is keyed by its row's own seed and never by the
        row's position in the batch, so a row draws the same token either way.
        The caller moves each subset of :attr:`row_parameters` onto the
        device that draws it, so it can carry them in the same collective
        as its own per-row values; :func:`replica_samplers` does both.

        Args:
            subsets: Each subset's rows of :attr:`row_parameters`, on the
                device that draws them.
            rows: Each subset's row count.

        Returns:
            One sampler per subset. What they draw comes back through
            :meth:`adopt_replicas`.
        """
        return [
            SampledDraftSampler(
                **subset._asdict(), vocab_size=self._vocab_size, rows=count
            )
            for subset, count in zip(subsets, rows, strict=True)
        ]

    def adopt_replicas(self, samplers: Sequence[DraftSampler]) -> None:
        """Takes the distributions the :meth:`split_placed` samplers drew.

        Each stays on the device that drew it.

        Args:
            samplers: The replicas' samplers, in replica order.
        """
        assert self._all_dists is None and not self._next_dists
        self._replica_dists = []
        for replica, local in enumerate(samplers):
            assert isinstance(local, SampledDraftSampler)
            dist = local.distributions()
            self._replica_dists.append(
                dist.rebind([draft_probs_rows_name(replica), *dist.shape[1:]])
            )

    @property
    def replica_distributions(self) -> list[TensorValue] | None:
        """The per-replica distributions, or ``None`` if it drew every row."""
        return self._replica_dists


class PooledDraftSampler(SampledDraftSampler):
    """Samples each position into the serving engine's pools.

    A draw writes its proposal straight to its request's pool row, one entry
    per position, so nothing is left for the graph to return. The sampler takes
    one pool for the rows it draws, or one per data-parallel replica, which
    :meth:`split_placed` hands out before the first draw.

    A watermark can replace both the draw and the saved proposal. Its sampling
    distribution can differ from the proposal used for acceptance.
    """

    def __init__(
        self,
        parameters: DraftRowParameters,
        *,
        vocab_size: int,
        pools: Sequence[RequestPool],
        watermarks: Sequence[ReplicaWatermark] | None = None,
        rows: DimLike = "batch_size",
    ) -> None:
        super().__init__(
            **parameters._asdict(), vocab_size=vocab_size, rows=rows
        )
        self._pools = pools
        self._watermarks = watermarks
        self._drafts: list[TensorValue] = []

    @property
    def _pool(self) -> RequestPool:
        if len(self._pools) != 1:
            raise ValueError(
                "a data-parallel draft draws each replica's rows into that"
                " replica's pool, through split_placed"
            )
        return self._pools[0]

    @override
    def sample_all(self, logits: TensorValue) -> TensorValue:
        n = int(logits.shape[1])
        if self._watermarks is None:
            return self._draw_all(logits, into=self._pool.entries(n))[0]
        tokens, dists = self._draw_all(logits)
        assert dists is not None
        # The positions drew independently, so each is watermarked after the
        # drafts before it, as a sequential head's would be.
        return ops.stack(
            [self._mark(i, dists[:, i, :], tokens[:, i]) for i in range(n)],
            axis=1,
        )

    @override
    def sample_next(
        self,
        logits: TensorValue,
        position: int,
        token_ids: TensorValue | None = None,
    ) -> TensorValue:
        entry = self._pool.entry(position)
        if token_ids is None and self._watermarks is None:
            return self._draw_next(logits, position, into=entry)[0]
        index, dist = self._draw_next(logits, position)
        assert dist is not None
        if token_ids is None:
            return self._mark(position, dist, index)
        if self._watermarks is not None:
            raise ValueError(
                "a watermarked draft must score the whole vocabulary, so its"
                " column is its token"
            )
        write_state_rows(
            entry.pool,
            entry.rows,
            _scatter_to_vocab(
                dist, as_graph_values(token_ids), self._vocab_size
            ),
        )
        return index

    def _mark(
        self, position: int, dist: TensorValue, token: TensorValue
    ) -> TensorValue:
        """Returns the watermark's draft at ``position``."""
        assert self._watermarks is not None
        assert position == len(self._drafts), "positions must be drawn in order"
        draft = self._watermarks[0].draw(
            position,
            _pad_draft_vocab(dist, self._vocab_size),
            token,
            self._drafts,
            self._seed,
            into=self._pool.entry(position),
        )
        self._drafts.append(draft)
        return draft

    @override
    def split_placed(
        self,
        subsets: Sequence[DraftRowParameters],
        rows: Sequence[DimLike],
    ) -> Sequence[PooledDraftSampler]:
        """Returns a sampler per replica, each with its pool and watermark."""
        watermarks: Sequence[ReplicaWatermark | None] = self._watermarks or [
            None
        ] * len(self._pools)
        return [
            PooledDraftSampler(
                subset,
                vocab_size=self._vocab_size,
                pools=[pool],
                watermarks=None if watermark is None else [watermark],
                rows=count,
            )
            for subset, count, pool, watermark in zip(
                subsets, rows, self._pools, watermarks, strict=True
            )
        ]

    @override
    def adopt_replicas(self, samplers: Sequence[DraftSampler]) -> None:
        """Takes nothing, since each replica drew into its own pool."""


def replica_samplers(
    sampler: DraftSampler,
    values: Sequence[TensorValue],
    batch: BlockBatch[Any, Any, Any],
    name: str,
    rows: Sequence[DimLike],
) -> tuple[list[list[TensorValue]], Sequence[DraftSampler]]:
    """Places a data-parallel head's per-row inputs on each replica's leader.

    ``values`` and a sampled draft's :attr:`~SampledDraftSampler.row_parameters`
    share one :func:`replica_rows` call, so the head pays the fewest
    broadcasts for everything it reads per replica.

    Args:
        sampler: The sampler the driver built for the whole batch.
        values: ``[batch_size, ...]`` tensors on device 0 that each replica
            reads, such as the anchors.
        batch: The iteration's batch, whose devices, signal buffers and
            replica splits the placement reads.
        name: Names each replica's slice, as :func:`replica_rows` does.
        rows: Each replica's row dim.

    Returns:
        Each value's rows per replica, then one sampler per replica:
        ``sampler`` itself unless it samples, else its
        :meth:`~SampledDraftSampler.split_placed` samplers.
    """
    assert batch.data_parallel_splits is not None
    parameters = (
        sampler.row_parameters
        if isinstance(sampler, SampledDraftSampler)
        else ()
    )
    placed = replica_rows(
        [*values, *parameters],
        batch.devices,
        as_graph_values(batch.signal_buffers),
        as_graph_values(batch.data_parallel_splits),
        name,
        rows,
    )
    own, drawn = placed[: len(values)], placed[len(values) :]
    if not isinstance(sampler, SampledDraftSampler):
        return own, [sampler] * len(rows)
    return own, sampler.split_placed(
        [DraftRowParameters(*subset) for subset in zip(*drawn, strict=True)],
        rows,
    )


def _scatter_to_vocab(
    dist: TensorValue, token_ids: TensorValue, vocab_size: int
) -> TensorValue:
    """Spreads a distribution over a subset of the vocabulary onto all of it.

    The verifier compares the draft's ``q`` with the target's ``p`` token by
    token, so a head that sampled over a candidate list or a pruned vocabulary
    hands back ``q`` in target-vocab positions, zero wherever it put no mass.

    Args:
        dist: ``[batch_size, m]`` probabilities.
        token_ids: ``[batch_size, m]`` distinct target-vocab id of each column.
        vocab_size: The target vocabulary size.

    Returns:
        ``[batch_size, vocab_size]`` float32 probabilities.
    """
    zeros = ops.broadcast_to(
        ops.constant(0.0, DType.float32, device=dist.device),
        [dist.shape[0], vocab_size],
    )
    return ops.scatter(
        zeros, dist.cast(DType.float32), token_ids.cast(DType.int64), axis=1
    )


class BlockTarget(Protocol):
    """What a target-head block proposer reads of its target's model."""

    @property
    def embed_tokens(self) -> Callable[[Tensor], Tensor]:
        """Embeds token ids placed on :attr:`mesh`."""
        ...

    @property
    def mesh(self) -> DeviceMesh:
        """The devices the target runs on."""
        ...

    def head(self, x: Tensor) -> Tensor:
        """Returns the head's logits of ``x`` on the first device."""
        ...


def _sample_next(
    row: TensorValue,
    token_ids: TensorValue,
    *,
    sampler: DraftSampler,
    step: int,
) -> TensorValue:
    return sampler.sample_next(row, step, token_ids=token_ids)


class _BlockDrafter(Protocol):
    @property
    def mesh(self) -> DeviceMesh: ...

    def materialize(
        self,
        hidden: Tensor,
        offsets: Tensor,
        cache: UpstreamPagedCacheValues,
        /,
    ) -> None: ...


_DrafterT = TypeVar("_DrafterT", bound=_BlockDrafter)


def select_candidate_path(
    scores: Tensor,
    candidate_ids: Tensor,
    sample: Callable[[Tensor, int, Tensor], Tensor],
) -> Tensor:
    """Walks the candidate scores left to right, following the pick.

    A single pass, unrolled over the static slot axis. Slot 0's predecessor
    row is the anchor broadcast over ``top_k``, so seeding the walk at index
    0 reads the same row as any other index.

    Args:
        scores: ``[batch, steps, top_k, top_k]`` edge scores.
        candidate_ids: ``[batch, steps, top_k]``.
        sample: Draws step ``l``'s ``[batch]`` candidate index from its
            ``[batch, top_k]`` successor scores and the candidates' ids.

    Returns:
        ``[batch, steps]`` chosen token ids.
    """
    steps = int(scores.shape[1])
    previous = F.broadcast_to(
        F.constant(0, DType.int64, device=scores.device),
        [scores.shape[0], 1],
    )
    tokens: list[Tensor] = []
    for step in range(steps):
        row = F.gather_nd(scores[:, step], previous, batch_dims=1)
        previous = (
            sample(row, step, candidate_ids[:, step])
            .cast(DType.int64)
            .unsqueeze(-1)
        )
        tokens.append(
            F.gather_nd(candidate_ids[:, step], previous, batch_dims=1)
        )
    return F.stack(tokens, axis=1)


class TargetHeadBlockProposer(TensorAdapter, Generic[_DrafterT]):
    """Embeds and scores draft blocks through the target's shared layers.

    Args:
        drafter: Module that materializes the target context.
        target: Owner of the embedding and vocabulary projection.
        block_size: Trained block width including the anchor.
        num_drafts: Number of proposals the driver requests.
        mask_token_id: Token used to embed uncommitted slots.
        hidden_size: Width of each embedded row.
    """

    samples_from_anchor = False
    supports_zero_draft_rows = False
    ctx_at_draft_cache_length = False

    def __init__(
        self,
        drafter: _DrafterT,
        target: BlockTarget,
        *,
        block_size: int,
        num_drafts: int,
        mask_token_id: int,
        hidden_size: int,
    ) -> None:
        self.drafter = drafter
        self.target = target
        self.block_size = block_size
        self.num_drafts = num_drafts
        self.mask_token_id = mask_token_id
        self.hidden_size = hidden_size

    def _cache(
        self, per_device: Sequence[KVCacheInputsPerDevice[Tensor, Tensor]]
    ) -> UpstreamPagedCacheValues:
        """Returns the drafter's one-device cache, from its graph inputs."""
        (cache,) = per_device
        return UpstreamPagedCacheValues.from_upstream(
            [cache], DeviceMapping.replicated(self.drafter.mesh)
        )

    def materialize(
        self,
        batch: BlockBatch[Tensor, Tensor, Tensor],
        target_hidden: list[Tensor],
        ctx_kv: list[KVCacheInputsPerDevice[Tensor, Tensor]],
    ) -> None:
        """Writes the target's context K/V into the drafter's cache."""
        (hidden,), (offsets,) = target_hidden, batch.merged_offsets_per_dev
        self.drafter.materialize(hidden, offsets, self._cache(ctx_kv))

    def embed_block(
        self, batch: BlockBatch[Tensor, Tensor, Tensor], block_ids: Tensor
    ) -> list[Tensor]:
        """Embeds each anchor, then fills its mask slots with the mask's row.

        The mask token and the anchors embed in one call.
        """
        k, hidden = self.block_size, self.hidden_size
        mask_id = F.constant(
            self.mask_token_id, DType.int64, device=block_ids.device
        ).reshape([1])
        ids = F.concat([mask_id, block_ids.reshape([-1, k])[:, 0]])
        (embeds,) = self.target.embed_tokens(
            ids.to(self.target.mesh)
        ).local_shards
        mask = F.slice_tensor(embeds, [(slice(0, 1), 1)])
        anchors = F.slice_tensor(embeds, [(slice(1, None), "dflash_anchors")])
        tail = F.broadcast_to(
            mask.reshape([1, 1, hidden]), [anchors.shape[0], k - 1, hidden]
        )
        block = F.concat([anchors.unsqueeze(1), tail], axis=1)
        return [block.reshape([-1, hidden])]

    def _block_cache(
        self, block_kv: list[KVCacheInputsPerDevice[Tensor, Tensor]]
    ) -> UpstreamPagedCacheValues:
        (cache,) = block_kv_with_dispatch(
            [self._cache(block_kv).to_graph_values()], self.block_size
        )
        return UpstreamPagedCacheValues.from_upstream(
            [cache], DeviceMapping.replicated(self.drafter.mesh)
        )

    def _drafted_slots(
        self, batch: BlockBatch[Tensor, Tensor, Tensor], hs: Tensor
    ) -> Tensor:
        k, n, hidden = self.block_size, self.num_drafts, hs.shape[-1]
        rows = hs.shape[0] // k
        blocks = F.rebind(hs, [rows * k, hidden]).reshape([rows, k, hidden])
        return F.rebind(
            blocks[:, 1 : 1 + n, :], [batch.num_draft_seqs, n, hidden]
        )

    def _select_path(
        self, scores: Tensor, candidate_ids: Tensor, sampler: DraftSampler
    ) -> Tensor:
        sample = F.functional(_sample_next)
        tokens = select_candidate_path(
            scores,
            candidate_ids,
            lambda row, step, ids: sample(row, ids, sampler=sampler, step=step),
        )
        return F.rebind(tokens, ["batch_size", self.num_drafts])

    def _logits(
        self, batch: BlockBatch[Tensor, Tensor, Tensor], drafted: Tensor
    ) -> Tensor:
        """Returns the target head's logits at each drafted slot."""
        seqs, n = drafted.shape[0], drafted.shape[1]
        # The quantized head takes rank-2 rows.
        flat = drafted.reshape([Dim(1) * seqs * n, drafted.shape[-1]])
        logits = self.target.head(flat.to(self.target.mesh))
        logits = logits.reshape([seqs, n, logits.shape[-1]])
        return F.rebind(
            logits, [batch.num_draft_seqs, self.num_drafts, logits.shape[-1]]
        )


class BlockDriver(
    SpecDecodeGraphSignature, Module, Generic[_TargetHiddenT, _BlockHiddenT]
):
    """Merge -> verify -> mask -> accept -> materialize -> block -> head."""

    def __init__(
        self,
        verify: Callable[[BlockBatch], Verified[_TargetHiddenT]],
        proposer: BlockProposer[_TargetHiddenT, _BlockHiddenT]
        | BlockProposer[_TargetHiddenT, _BlockHiddenT, Tensor, Tensor, Tensor],
        *,
        target_model: Module | ModuleV3[..., Any],
        draft_model: Module | ModuleV3[..., Any],
        input_spec: SpecDecodeInputTypeSpec,
        speculative_config: SpeculativeConfig,
        enable_structured_output: bool = False,
        relaxed_acceptance: bool = False,
        ctx_at_draft_cache_length: bool = False,
        num_speculative_tokens: int | None = None,
        use_greedy_acceptance: bool = False,
        vocab_size: int | None = None,
        ep_input_types: Sequence[TensorType | BufferType] = (),
        trailing_input_types: Sequence[TensorType | BufferType] = (),
        hisparse_input_types: Sequence[TensorType | BufferType] = (),
        fold_index_glue: bool = False,
        merged_rows_marker: bool = False,
        watermark: SpecWatermark | None = None,
    ) -> None:
        super().__init__()
        self._verify = verify
        self._ep_input_types = tuple(ep_input_types)
        self._trailing_input_types = tuple(trailing_input_types)
        self._hisparse_input_types = tuple(hisparse_input_types)
        self._proposer = proposer
        self.block_size = proposer.block_size
        # The block always runs at its trained width; a step may verify fewer
        # of its proposals than it holds.
        max_drafts = self.block_size - (
            0 if proposer.samples_from_anchor else 1
        )
        if num_speculative_tokens is None:
            num_speculative_tokens = max_drafts
        elif not 1 <= num_speculative_tokens <= max_drafts:
            raise ValueError(
                f"A block of {self.block_size} holds 1 to {max_drafts}"
                " proposals; got"
                f" num_speculative_tokens={num_speculative_tokens}."
            )
        speculative_config.check_acceptance()
        if speculative_config.per_row_verify and not getattr(
            proposer, "confidence_outputs", False
        ):
            raise ValueError(
                f"{type(proposer).__name__} declares no confidence_outputs,"
                " so it cannot run the per-row verify the config asks for"
            )
        self.num_speculative_tokens = num_speculative_tokens
        self._input_spec = replace(
            input_spec,
            draft_query_len=self.block_size,
            enable_structured_output=enable_structured_output,
            include_skippable_draft=declares_skippable_draft(
                speculative_config
            ),
            include_per_row_verify=speculative_config.per_row_verify,
            num_draft_positions=num_speculative_tokens,
            # Only a per-row verify reads the width off the merged extent.
            include_merged_rows_marker=(
                merged_rows_marker and speculative_config.per_row_verify
            ),
        )
        self.devices = self._input_spec.devices
        self.data_parallel_degree = self._input_spec.data_parallel_degree
        # TODO(SERVOPT-1610): The runtime offsets arrive on one device with no
        # host mirror, and data parallelism would have to re-split them per
        # replica, so a multi-device block draft drafts every row until the
        # block driver handles both.
        self._skips_draft_rows = (
            proposer.supports_zero_draft_rows
            and len(self.devices) == 1
            and self.data_parallel_degree == 1
        )
        # Where the draft materializes the target's context KV; the two caches
        # normally advance together.
        self._ctx_at_draft_cache_length = ctx_at_draft_cache_length
        self.enable_structured_output = enable_structured_output
        self._bitmask_side_stream = speculative_config.bitmask_side_stream

        draft_proposal: Literal["argmax", "sampled"] = (
            speculative_config.draft_proposal
        )
        self._vocab_size = vocab_size
        self._sampled = draft_proposal == "sampled"
        if self._sampled:
            if vocab_size is None:
                raise ValueError(
                    "vocab_size is required when draft_proposal='sampled':"
                    " draft_probs_full's trailing dim has to be static"
                )
            if use_greedy_acceptance:
                raise ValueError(
                    "draft_proposal='sampled' requires stochastic acceptance:"
                    " greedy acceptance ignores the draft's distributions"
                )
            self._input_spec = with_sampled_draft(
                self._input_spec, num_speculative_tokens, vocab_size
            )
        # Under data parallelism each replica verifies its own rows on its
        # first device, and a sampled draft's distributions stay there
        # between steps.
        self._replica_verify = self.data_parallel_degree > 1
        self._replica_probs = self._sampled and self._replica_verify
        if self._replica_probs:
            self._input_spec = replace(
                self._input_spec,
                draft_probs_replicas=self.data_parallel_degree,
            )
            # Fail at construction rather than at the first compile.
            replica_leader_devices(self._input_spec)
        self._watermark = watermark if speculative_config.watermark else None
        if speculative_config.watermark:
            if watermark is None:
                raise ValueError(
                    "speculative.watermark asks for a watermark this architecture"
                    " does not provide"
                )
            if self._skips_draft_rows:
                raise ValueError(
                    "a watermark keys its draws to every row, so the drafter"
                    " cannot skip rows"
                )
            self._input_spec = with_request_pool(
                self._input_spec, WATERMARK_STATE, watermark.state
            )

        relaxed_topk: int | None = None
        relaxed_delta: float | None = None
        if (
            relaxed_acceptance
            and speculative_config.use_relaxed_acceptance_for_thinking
        ):
            relaxed_topk = speculative_config.relaxed_topk
            relaxed_delta = speculative_config.relaxed_delta
        if use_greedy_acceptance and relaxed_topk is not None:
            raise ValueError(
                "Greedy acceptance has no relaxed rule; it would silently"
                " verify strictly."
            )
        if (
            use_greedy_acceptance
            and speculative_config.synthetic_acceptance_rate is not None
        ):
            raise ValueError(
                "use_greedy_acceptance is incompatible with"
                " synthetic_acceptance_rate"
            )

        self.acceptance_sampler = AcceptanceSampler(
            synthetic_acceptance_rate=(
                speculative_config.synthetic_acceptance_rate
            ),
            num_draft_steps=self.num_speculative_tokens,
            use_stochastic=not use_greedy_acceptance,
            relaxed_topk=relaxed_topk,
            relaxed_delta=relaxed_delta,
            draft_proposal=draft_proposal,
            vocab_size=vocab_size,
            fold_index_glue=fold_index_glue,
            synthetic_acceptance_schedule=(
                speculative_config.synthetic_acceptance_schedule
            ),
        )
        # Registered under the hand-written modules' names, so state_dict keys
        # and the weights registry are unchanged.
        self.target = target_model
        self.merger = RaggedTokenMerger(self.devices[0])
        self.draft = draft_model

    def __call__(
        self,
        tokens: TensorLike,
        input_row_offsets: TensorLike,
        draft_tokens: TensorLike,
        kv_collections: Sequence[
            KVCacheInputsPerDevice[TensorLike, BufferLike]
        ],
        draft_kv_collections: Sequence[
            KVCacheInputsPerDevice[TensorLike, BufferLike]
        ],
        return_n_logits: TensorLike,
        seed: TensorLike,
        temperature: TensorLike,
        top_k: TensorLike,
        max_k: TensorLike,
        top_p: TensorLike,
        min_top_p: TensorLike,
        signal_buffers: Sequence[BufferLike | BufferValue] | None = None,
        passthrough_kv: Mapping[
            str, Sequence[KVCacheInputsPerDevice[TensorLike, BufferLike]]
        ]
        | None = None,
        in_thinking_phase: TensorLike | None = None,
        ep_inputs: Sequence[Value[Any] | Tensor] | None = None,
        host_input_row_offsets: TensorLike | None = None,
        data_parallel_splits: TensorLike | None = None,
        batch_context_lengths: Sequence[TensorLike] | None = None,
        vision_embeddings: Sequence[TensorLike] | None = None,
        vision_scatter_indices: Sequence[TensorLike] | None = None,
        pinned_bitmask: TensorLike | None = None,
        wait_payload: TensorLike | None = None,
        device_bitmask_scratch: BufferLike | BufferValue | None = None,
        draft_slot_ids: TensorLike | None = None,
        draft_block_offsets: TensorLike | None = None,
        draft_scores: TensorLike | None = None,
        draft_score_coeffs: TensorLike | None = None,
        extra: Mapping[str, Any] | None = None,
        draft_probs_full: TensorLike | None = None,
        draft_probs_replicas: Sequence[TensorLike] | None = None,
    ) -> tuple[TensorLike, ...]:
        """Runs one block iteration at the configured proposal width.

        Takes either graph values or single-device experimental ``Tensor``
        values, one per device wherever an argument is a list, and returns
        the outputs as the same type.

        Args:
            tokens: 1-D ragged prompt token IDs ``[total_seq_len]``.
            input_row_offsets: ``[batch + 1]`` exclusive prefix sum of the
                per-request sequence lengths.
            draft_tokens: ``[batch, num_draft_tokens]`` proposals from the previous
                iteration, or ``[batch, 0]`` on a prefill.
            kv_collections: Per-device target caches for the primary leaf.
            draft_kv_collections: Per-device draft caches.
            return_n_logits: How many tokens of logits the target returns.
            seed: Per-row RNG seed for the acceptance sampler.
            temperature: Per-row sampling temperature.
            top_k: Per-row top-k cutoff.
            max_k: The batch-wide maximum of ``top_k``, or ``-1`` if any
                row has no top-k limit, on CPU.
            top_p: Per-row nucleus cutoff.
            min_top_p: The batch-wide minimum of ``top_p``, on CPU.
            signal_buffers: One buffer per device; empty when not
                distributed. A ``Tensor`` caller may omit them: the driver
                then uses the current realization context's, which is where
                a ModuleV3 trace keeps them.
            passthrough_kv: Target cache leaves past the primary one.
            in_thinking_phase: Per-row flag enabling relaxed acceptance.
            ep_inputs: Expert-parallel collective inputs, or None.
            host_input_row_offsets: CPU mirror of ``input_row_offsets``; None
                unless the signature is distributed, as with the two below.
            data_parallel_splits: Per-replica batch boundaries, on CPU.
            batch_context_lengths: Per-device cache-length tensors.
            vision_embeddings: Per-device merged vision embeddings; only a
                vision target reads them.
            vision_scatter_indices: Merge positions for the above.
            pinned_bitmask: Structured-output bitmask staged on the host.
            wait_payload: Host-side gate for the bitmask transfer.
            device_bitmask_scratch: Device buffer the bitmask lands in.
            draft_slot_ids: Which block rows to draft, as the tensor's
                extent. An empty one skips the block entirely. Declared only
                under ``include_skippable_draft``, and taken from
                :meth:`decode_inputs` when not passed.
            draft_block_offsets: Runtime row offsets for the block forward,
                paired with ``draft_slot_ids``.
            draft_scores: The previous step's per-draft scores, which a
                per-row verify chooses each row's verified prefix from.
                Declared only under ``include_per_row_verify``, and taken
                from :meth:`decode_inputs` when not passed.
            draft_score_coeffs: The host-fitted calibrator coefficients
                over the draft positions, paired with ``draft_scores``.
            extra: This model's own graph inputs, reaching its adapters
                through :attr:`BlockBatch.extra` untouched.
            draft_probs_full: ``[batch, num_speculative_tokens, vocab_size]``
                distributions the previous iteration's draft drew its
                proposals from. Required iff ``draft_proposal="sampled"``
                without data parallelism, except in an export, which keeps
                them in the engine's pools.
            draft_probs_replicas: The same distributions as one
                ``[replica rows, num_speculative_tokens, vocab_size]`` tensor
                per replica, on that replica's leader device. Required iff
                ``draft_proposal="sampled"`` under data parallelism, with the
                same exception.

        Returns:
            ``(num_accepted, next_tokens, next_draft_tokens)``, plus
            ``next_draft_probs_full`` under ``draft_proposal="sampled"``, or
            one such tensor per replica under data parallelism. An export
            draws them into the engine's pools and returns none.
        """
        takes_tensors = isinstance(tokens, Tensor)
        signals: Sequence[BufferLike | BufferValue] | None = signal_buffers
        if signals is None and takes_tensors:
            # Read as the collective ops read it; not every context holds one.
            signals = getattr(
                current_realization_context(None), "signal_buffers", None
            )
        outputs = self._run(
            **as_graph_values(
                dict(
                    tokens=tokens,
                    input_row_offsets=input_row_offsets,
                    draft_tokens=draft_tokens,
                    kv_collections=list(kv_collections),
                    draft_kv_collections=list(draft_kv_collections),
                    return_n_logits=return_n_logits,
                    seed=seed,
                    temperature=temperature,
                    top_k=top_k,
                    max_k=max_k,
                    top_p=top_p,
                    min_top_p=min_top_p,
                    signal_buffers=list(signals) if signals else None,
                    passthrough_kv={
                        name: list(leaf)
                        for name, leaf in (passthrough_kv or {}).items()
                    },
                    in_thinking_phase=in_thinking_phase,
                    ep_inputs=list(ep_inputs) if ep_inputs else None,
                    host_input_row_offsets=host_input_row_offsets,
                    data_parallel_splits=data_parallel_splits,
                    batch_context_lengths=list(batch_context_lengths or []),
                    vision_embeddings=list(vision_embeddings or []),
                    vision_scatter_indices=list(vision_scatter_indices or []),
                    pinned_bitmask=pinned_bitmask,
                    wait_payload=wait_payload,
                    device_bitmask_scratch=device_bitmask_scratch,
                    draft_slot_ids=draft_slot_ids,
                    draft_block_offsets=draft_block_offsets,
                    draft_scores=draft_scores,
                    draft_score_coeffs=draft_score_coeffs,
                    extra=dict(extra or {}),
                    draft_probs_full=draft_probs_full,
                    draft_probs_replicas=(
                        list(draft_probs_replicas)
                        if draft_probs_replicas
                        else None
                    ),
                )
            )
        )
        # Per-element Any: the constrained return type cannot narrow on the
        # runtime check.
        result: tuple[Any, ...] = (
            as_tensors(outputs) if takes_tensors else outputs
        )
        return result

    def _run(
        self,
        tokens: TensorValue,
        input_row_offsets: TensorValue,
        draft_tokens: TensorValue,
        kv_collections: list[PagedCacheValues],
        draft_kv_collections: list[PagedCacheValues],
        return_n_logits: TensorValue,
        seed: TensorValue,
        temperature: TensorValue,
        top_k: TensorValue,
        max_k: TensorValue,
        top_p: TensorValue,
        min_top_p: TensorValue,
        signal_buffers: list[BufferValue] | None = None,
        passthrough_kv: Mapping[
            str,
            Sequence[
                PagedCacheValues
                | RecurrentStateInputsPerDevice[TensorValue, BufferValue]
            ],
        ]
        | None = None,
        in_thinking_phase: TensorValue | None = None,
        ep_inputs: list[Value[Any]] | None = None,
        host_input_row_offsets: TensorValue | None = None,
        data_parallel_splits: TensorValue | None = None,
        batch_context_lengths: list[TensorValue] | None = None,
        vision_embeddings: list[TensorValue] | None = None,
        vision_scatter_indices: list[TensorValue] | None = None,
        pinned_bitmask: TensorValue | None = None,
        wait_payload: TensorValue | None = None,
        device_bitmask_scratch: BufferValue | None = None,
        draft_slot_ids: TensorValue | None = None,
        draft_block_offsets: TensorValue | None = None,
        draft_scores: TensorValue | None = None,
        draft_score_coeffs: TensorValue | None = None,
        extra: Mapping[str, Any] | None = None,
        draft_probs_full: TensorValue | None = None,
        draft_probs_replicas: list[TensorValue] | None = None,
    ) -> tuple[TensorValue, ...]:
        """Runs one block spec-decode iteration on graph values."""
        pools = self._request_pools(DRAFT_PROBS)
        watermarks = None
        if self._watermark is not None:
            watermark_pools = self._request_pools(WATERMARK_STATE)
            assert watermark_pools is not None
            watermarks = self._watermark.bind(watermark_pools)
        takes_probs = self._sampled and pools is None
        if (draft_probs_full is not None) != (
            takes_probs and not self._replica_probs
        ):
            raise ValueError(
                "draft_probs_full is required iff the driver was built with"
                " draft_proposal='sampled' and one data-parallel replica, and"
                " not for an export"
            )
        if (draft_probs_replicas is not None) != (
            takes_probs and self._replica_probs
        ):
            raise ValueError(
                "draft_probs_replicas is required iff the driver was built"
                " with draft_proposal='sampled' under data parallelism, and"
                " not for an export"
            )
        draft_slot_ids, draft_block_offsets = self._draft_rows(
            draft_slot_ids, draft_block_offsets
        )
        draft_scores, draft_score_coeffs = self._per_row_verify(
            draft_scores, draft_score_coeffs
        )
        if not self._skips_draft_rows:
            # The pipeline binds the row inputs whenever the schedule can
            # skip, whatever the draft. This graph cannot run it on fewer
            # rows, so it leaves them unread and drafts every row.
            draft_slot_ids = draft_block_offsets = None
        signals = signal_buffers or []
        verify_lengths: TensorValue | None = None
        merged_live_ends: TensorValue | None = None
        packed: Dim | None = None
        packed_verify_width: Dim | None = None
        prompt_chunk: TensorValue | None = None
        no_proposals: TensorValue | None = None
        verify_width_scalar: (
            Callable[[DeviceRef, DType], TensorValue] | None
        ) = None
        if self._input_spec.include_per_row_verify:
            assert draft_scores is not None and draft_score_coeffs is not None
            num_draft_positions = self._input_spec.num_draft_positions
            assert num_draft_positions is not None
            # The per-row export binds all K drafts, so a [B, w] binding
            # fails at this rebind rather than mis-shaping the selection.
            draft_tokens = draft_tokens.rebind(
                ["batch_size", num_draft_positions]
            )
            # The adapter reads a static K + 1 slots per row; the merged
            # extent, not the staged scalar, carries the step's verify width.
            return_n_logits = ops.constant(
                num_draft_positions + 1, DType.int64, DeviceRef.CPU()
            ).broadcast_to([1])
            # The export binds `merged_seq_len` at the uniform merged
            # extent, so the packed count is that dim minus the prompt tokens.
            packed = Dim("merged_seq_len") - tokens.shape[0]
            verify_width_scalar = partial(
                verify_width_scalar_of, packed, Dim(num_draft_positions)
            )
            # The verify reads a zero width on a context step, as a fixed
            # export that binds no drafts there does.
            packed_verify_width = ops.range(
                start=0,
                stop=verify_width_scalar(DeviceRef.CPU(), DType.int64),
                out_dim="verify_draft_width",
                device=DeviceRef.CPU(),
                dtype=DType.int64,
            ).shape[0]
            # A decode row brings one token before its drafts.
            prompt_chunk = _shape_to_scalar(
                tokens.shape[0], DeviceRef.CPU()
            ) > _shape_to_scalar(draft_tokens.shape[0], DeviceRef.CPU())

            # The selection's per-row draft budget: the packed count over
            # the rows, which a narrowed step shrinks below K.
            def per_row_budget(device: DeviceRef, dtype: DType) -> TensorValue:
                return _shape_to_scalar(packed, device, dtype) // (
                    _shape_to_scalar(draft_tokens.shape[0], device, dtype)
                )

            w = per_row_budget(self.devices[0], DType.int32)
            no_proposals = rows_without_proposals(
                draft_tokens,
                Dim(num_draft_positions),
                self.devices[0],
                padded=False,
            )
            survival = floored_survival(
                draft_scores, draft_score_coeffs, no_proposals
            )
            verify_lengths = merged_draft_counts(
                select_replica_verify_lengths(
                    survival, w, data_parallel_splits
                ),
                no_proposals,
                w,
                num_draft_positions,
            )
            merged_tokens, merged_offsets, merged_live_ends = (
                merge_draft_prefixes(
                    tokens,
                    input_row_offsets,
                    draft_tokens,
                    verify_lengths,
                    packed,
                    data_parallel_splits,
                )
            )
        else:
            merged_tokens, merged_offsets = self.merger(
                tokens, input_row_offsets, draft_tokens
            )
        # Clean symbolic dims so the target's attention reshapes simplify.
        merged_tokens = merged_tokens.rebind(["merged_seq_len"])
        merged_offsets = merged_offsets.rebind(["input_row_offsets_len"])

        batch = BlockBatch(
            tokens=tokens,
            input_row_offsets=input_row_offsets,
            draft_tokens=draft_tokens,
            kv_collections=kv_collections,
            draft_kv_collections=draft_kv_collections,
            passthrough_kv=passthrough_kv or {},
            return_n_logits=return_n_logits,
            devices=self.devices,
            signal_buffers=signals,
            ep_inputs=ep_inputs,
            merged_tokens=merged_tokens,
            merged_offsets=merged_offsets,
            merged_offsets_per_dev=broadcast_per_device(
                merged_offsets, signals, len(self.devices)
            ),
            host_merged_offsets=(
                compute_host_merged_offsets(
                    host_input_row_offsets,
                    (
                        per_row_budget(DeviceRef.CPU(), DType.uint32)
                        if verify_lengths is not None
                        else draft_tokens.shape[1]
                    ),
                )
                if host_input_row_offsets is not None
                else None
            ),
            data_parallel_splits=data_parallel_splits,
            host_input_row_offsets=host_input_row_offsets,
            data_parallel_degree=self.data_parallel_degree,
            batch_context_lengths=batch_context_lengths or [],
            vision_embeddings=vision_embeddings or [],
            vision_scatter_indices=vision_scatter_indices or [],
            extra=extra or {},
            num_accepted=None,
            draft_slot_ids=draft_slot_ids,
            draft_block_offsets=draft_block_offsets,
            verify_lengths=verify_lengths,
            packed_drafts=packed,
            packed_verify_width=packed_verify_width,
            prompt_chunk=prompt_chunk,
            block_size=self.block_size,
            merged_live_ends=merged_live_ends,
            verify_width_scalar=verify_width_scalar,
            no_proposals=no_proposals,
        )

        pre_cache_lengths = self._pre_cache_lengths(batch)

        def copy_bitmasks(side_stream: bool) -> TensorValue | None:
            return apply_overlap_bitmask(
                pinned_bitmask,
                wait_payload,
                device_bitmask_scratch,
                num_steps=batch.num_draft_tokens,
                device=batch.device0,
                side_stream=side_stream,
            )

        # On its own stream the copy is issued first and overlaps the target
        # forward; inline, it follows the forward on device 0's stream.
        side_stream = self._bitmask_side_stream
        effective_bitmasks = copy_bitmasks(True) if side_stream else None

        verified = self._verify(batch)
        target_logits, target_hidden = verified.logits, verified.hidden

        if not side_stream:
            effective_bitmasks = copy_bitmasks(False)

        accepted = self._accept(
            batch,
            target_logits,
            seed=seed,
            temperature=temperature,
            top_k=top_k,
            max_k=max_k,
            top_p=top_p,
            min_top_p=min_top_p,
            in_thinking_phase=in_thinking_phase,
            token_bitmasks=effective_bitmasks,
            draft_probs_full=draft_probs_full if pools is None else pools[0],
            draft_probs_replicas=(
                draft_probs_replicas if pools is None else pools
            ),
            replica_logits=verified.replica_logits,
            watermarks=watermarks,
        )

        # Every phase below runs after the accept, so each sees the count
        # rather than re-deriving it.
        batch = replace(batch, num_accepted=accepted.num_accepted)
        if verified.roll_forward is not None:
            verified.roll_forward(batch)

        # The split record describes the verify rows, not the block's.
        batch = without_mixed_step_split(batch)
        caches = self._block_caches(
            batch, pre_cache_lengths, accepted.commit_lengths
        )
        state = self._proposer.materialize(
            _for_adapter(self._proposer, batch),
            _for_adapter(self._proposer, target_hidden),
            _for_adapter(self._proposer, caches.ctx),
        )
        # An old-shape proposer takes no state argument; the driver calls
        # it exactly as before.
        state_args: tuple[BlockState, ...] = (
            (state,) if state is not None else ()
        )

        block_ids, block_offsets = self._build_block(batch, accepted)
        embeds = _from_adapter(
            self._proposer,
            self._proposer.embed_block(
                _for_adapter(self._proposer, batch),
                _for_adapter(self._proposer, block_ids),
            ),
        )
        block_hs = _from_adapter(
            self._proposer,
            self._proposer.forward_block(
                _for_adapter(self._proposer, batch),
                _for_adapter(self._proposer, embeds),
                _for_adapter(self._proposer, block_offsets),
                _for_adapter(self._proposer, caches.block),
                *state_args,
            ),
        )
        if not self._sampled:
            headed = _from_adapter(
                self._proposer,
                self._proposer.head(
                    _for_adapter(self._proposer, batch),
                    _for_adapter(self._proposer, block_hs),
                    _for_adapter(self._proposer, accepted),
                    ArgmaxDraftSampler(),
                    *state_args,
                ),
            )
            if not getattr(self._proposer, "confidence_outputs", False):
                return (
                    accepted.num_accepted,
                    accepted.next_tokens.cast(DType.int32),
                    self._pad_draft_ids(batch, headed),
                    *self._verify_length_outputs(batch),
                )
            # A row with no real proposal carries no score to read.
            drafts, scores = headed
            return (
                accepted.num_accepted,
                accepted.next_tokens.cast(DType.int32),
                self._pad_draft_ids(batch, drafts),
                self._pad_skipped_rows(batch, scores, fill=0),
                *self._verify_length_outputs(batch),
            )

        assert self._vocab_size is not None
        rows = batch.num_draft_seqs
        if not batch.drafts_all_rows:
            # A skippable step drafts for all of its sequences or none, so
            # the drafting rows are a prefix and each row's sampling
            # parameters shrink to it.
            seq_ids = ops.range(
                0, rows, 1, rows, dtype=DType.int64, device=batch.device0
            )
            seed, temperature, top_k, top_p = (
                ops.gather(param, seq_ids, axis=0)
                for param in (seed, temperature, top_k, top_p)
            )
        parameters = DraftRowParameters(seed, temperature, top_k, top_p)
        sampler = (
            SampledDraftSampler(
                **parameters._asdict(), vocab_size=self._vocab_size, rows=rows
            )
            if pools is None
            else PooledDraftSampler(
                parameters,
                vocab_size=self._vocab_size,
                pools=pools,
                watermarks=watermarks,
                rows=rows,
            )
        )
        next_draft_tokens = _from_adapter(
            self._proposer,
            self._proposer.head(
                _for_adapter(self._proposer, batch),
                _for_adapter(self._proposer, block_hs),
                _for_adapter(self._proposer, accepted),
                sampler,
                *state_args,
            ),
        )
        n = self.num_speculative_tokens
        if pools is not None:
            return (
                accepted.num_accepted,
                accepted.next_tokens.cast(DType.int32),
                self._pad_draft_ids(batch, next_draft_tokens.rebind([rows, n])),
            )
        if self._replica_probs:
            dists = sampler.replica_distributions
            assert dists is not None, (
                "a data-parallel sampled draft needs a proposer that keeps"
                " its distributions per replica"
            )
            return (
                accepted.num_accepted,
                accepted.next_tokens.cast(DType.int32),
                self._pad_draft_ids(batch, next_draft_tokens.rebind([rows, n])),
                *(_pad_draft_vocab(dist, self._vocab_size) for dist in dists),
            )
        return (
            accepted.num_accepted,
            accepted.next_tokens.cast(DType.int32),
            self._pad_draft_ids(batch, next_draft_tokens.rebind([rows, n])),
            # A skipped row proposes the invalid-draft sentinel, so it carries
            # no distribution: the verdict reads ``q == 0`` as none and never
            # divides by it.
            self._pad_skipped_rows(
                batch,
                _pad_draft_vocab(
                    sampler.distributions(), self._vocab_size
                ).rebind([rows, n, self._vocab_size]),
                fill=0,
            ),
        )

    def _accept(
        self,
        batch: BlockBatch,
        target_logits: TensorValue,
        *,
        seed: TensorValue,
        temperature: TensorValue,
        top_k: TensorValue,
        max_k: TensorValue,
        top_p: TensorValue,
        min_top_p: TensorValue,
        in_thinking_phase: TensorValue | None,
        token_bitmasks: TensorValue | None,
        draft_probs_full: TensorValue | RequestPool | None,
        draft_probs_replicas: Sequence[TensorValue | RequestPool] | None = None,
        replica_logits: list[TensorValue] | None = None,
        watermarks: Sequence[AcceptanceWatermark] | None = None,
    ) -> Accepted:
        """Verifies the proposals, then corrects the rows that had none.

        Two kinds of row carry no real proposal and must report zero accepted
        however the sampler scored them: a prefill iteration, where
        ``draft_tokens`` is ``[batch, 0]``, and a decode row padded entirely
        with :data:`MAGIC_DRAFT_TOKEN_ID`. Reporting the sampler's number
        instead would inflate the acceptance metric and, worse, place the
        block forward past the tokens the iteration actually commits.
        """
        device = batch.device0
        assert (replica_logits is not None) == self._replica_verify, (
            "a data-parallel block draft needs a target that hands each"
            " replica its own verify logits"
        )
        verify_lengths = batch.verify_lengths
        is_dummy_draft = batch.no_proposals
        if watermarks is not None:
            # The verdict needs per-row lengths, and the watermark commits
            # its state inside it, before the correction below zeroes rows
            # without proposals. Give those rows length 0 here. The sentinel
            # keeps an empty prefill row (K == 0) at 0 too.
            assert verify_lengths is None
            is_dummy_draft = rows_without_proposals(
                batch.draft_tokens, batch.num_draft_tokens, device, padded=True
            )
            verify_lengths = ops.where(
                is_dummy_draft,
                ops.constant(0, DType.int32, device),
                _shape_to_scalar(batch.num_draft_tokens, device, DType.int32),
            )

        if replica_logits is not None:
            assert batch.data_parallel_splits is not None
            num_accepted, recovered, bonus = replica_verdict(
                self.acceptance_sampler,
                batch.draft_tokens,
                replica_logits,
                draft_probs_replicas,
                devices=batch.devices,
                signal_buffers=batch.signal_buffers,
                data_parallel_splits=batch.data_parallel_splits,
                seed=seed,
                temperature=temperature,
                top_k=top_k,
                max_k=max_k,
                top_p=top_p,
                min_top_p=min_top_p,
                in_thinking_phase=in_thinking_phase,
                token_bitmasks=token_bitmasks,
                verify_lengths=verify_lengths,
                watermarks=watermarks,
            )
        else:
            num_accepted, recovered, bonus = acceptance_verdict(
                self.acceptance_sampler,
                batch.draft_tokens,
                target_logits,
                seed=seed,
                temperature=temperature,
                top_k=top_k,
                max_k=max_k,
                top_p=top_p,
                min_top_p=min_top_p,
                in_thinking_phase=in_thinking_phase,
                token_bitmasks=token_bitmasks,
                draft_probs_full=draft_probs_full,
                verify_lengths=verify_lengths,
                watermark=watermarks[0] if watermarks is not None else None,
            )

        # A per-row export binds all K drafts every step, so the draft axis
        # cannot tell a context step from a decode one; the packed count can.
        steps_dim = (
            batch.packed_drafts
            if batch.packed_drafts is not None
            else batch.num_draft_tokens
        )
        num_steps_u32 = _shape_to_scalar(steps_dim, device, dtype=DType.uint32)
        batch_size = batch.draft_tokens.shape[0]
        is_prefill = (num_steps_u32 == 0).broadcast_to([batch_size])

        if is_dummy_draft is None:
            is_dummy_draft = rows_without_proposals(
                batch.draft_tokens, batch.num_draft_tokens, device, padded=False
            )
        no_proposals = is_prefill | is_dummy_draft
        num_accepted = ops.where(
            no_proposals,
            ops.constant(0, num_accepted.dtype, device=device).broadcast_to(
                [batch_size]
            ),
            num_accepted,
        )

        prompt_lens = (
            batch.input_row_offsets[1:] - batch.input_row_offsets[:-1]
        ).rebind([batch_size])
        # A dummy-draft row in a K>0 batch is either a decode row with no real
        # drafts (both branches equal) or a prefill row in a mixed batch, which
        # commits its whole chunk. The nested ``ops.where`` keeps
        # ``is_dummy_draft`` -- an empty-axis reduction at K == 0 -- off the
        # prefill path.
        decode_commit = (num_accepted + 1).cast(DType.uint32)
        commit_lengths = ops.where(
            is_prefill,
            prompt_lens,
            ops.where(is_dummy_draft, prompt_lens, decode_commit),
        )

        # A prefill row commits slot 0.
        if _is_amd_gpu():
            # A prefill row already has zero accepted, so the select is
            # redundant. AMD drops it to avoid llvm/llvm-project#231154, a dead
            # SCC def on a cloned S_CMP.
            # TODO(CLIN-1968): restore the select on AMD once the LLVM pin
            # carries the fix.
            gather_idx = num_accepted.cast(DType.int64)
        else:
            gather_idx = ops.where(
                is_prefill,
                ops.constant(0, DType.int64, device=device).broadcast_to(
                    [batch_size]
                ),
                num_accepted.cast(DType.int64),
            )
        next_tokens = pick_next_tokens(recovered, bonus, gather_idx)

        return Accepted(
            num_accepted=num_accepted,
            next_tokens=next_tokens,
            commit_lengths=commit_lengths,
            is_prefill=is_prefill,
        )

    def _pre_cache_lengths(self, batch: BlockBatch) -> list[TensorValue]:
        """Where the draft materializes the target's context KV.

        Read before the verify for the reading, though these are graph inputs
        and so hold the pre-iteration lengths whenever they are read.
        """
        source = (
            batch.draft_kv_collections
            if self._ctx_at_draft_cache_length
            else batch.kv_collections
        )
        if self.data_parallel_degree > 1:
            # A device's cache lengths cover its replica's rows, so the global
            # name would be a false assertion.
            return [kv.cache_lengths for kv in source]
        return [
            ops.rebind(kv.cache_lengths, [batch.batch_size]) for kv in source
        ]

    def _commit_lengths_per_device(
        self, batch: BlockBatch, commit_lengths: TensorValue
    ) -> list[TensorValue]:
        """The commit counts each device needs, for its own rows.

        The accept runs on device 0, so under tensor parallelism the counts
        still have to reach the others; under data parallelism each device
        also keeps only the rows its replica owns.
        """
        per_dev = broadcast_per_device(
            commit_lengths, batch.signal_buffers, batch.n_devs
        )
        if batch.data_parallel_degree == 1:
            return per_dev

        splits = batch.data_parallel_splits
        assert splits is not None, (
            "a data-parallel block graph must pass data_parallel_splits"
        )
        local: list[TensorValue] = []
        for i, replica in enumerate(batch.replica_of):
            rows = ops.slice_tensor(
                per_dev[i],
                [
                    (
                        slice(splits[replica], splits[replica + 1]),
                        f"block_commit_split_{i}",
                    )
                ],
            )
            local.append(ops.rebind(rows, [f"replica_{replica}_batch_size"]))
        return local

    def _block_caches(
        self,
        batch: BlockBatch,
        pre_cache_lengths: list[TensorValue],
        commit_lengths: TensorValue,
    ) -> BlockCaches:
        """The draft cache at the context position and at the block position.

        A draft that reads only the target's cache gets the target's own
        collection, so its rows name the target's cache.
        """
        # ``draft_cache`` is optional on a proposer, so it is read with a
        # default rather than required by the protocol.
        source = (
            batch.kv_collections
            if getattr(self._proposer, "draft_cache", None) is DraftCache.TARGET
            else batch.draft_kv_collections
        )
        commit_per_dev = self._commit_lengths_per_device(batch, commit_lengths)
        ctx = [
            replace(kv, cache_lengths=pre)
            for kv, pre in zip(source, pre_cache_lengths, strict=True)
        ]
        block = [
            replace(kv, cache_lengths=pre + commit)
            for kv, pre, commit in zip(
                source,
                pre_cache_lengths,
                commit_per_dev,
                strict=True,
            )
        ]
        return BlockCaches(ctx=ctx, block=block)

    def _build_block(
        self, batch: BlockBatch, accepted: Accepted
    ) -> tuple[TensorValue, list[TensorValue]]:
        """The block's flattened token ids and its per-device row offsets.

        The block is the committed token followed by ``K - 1`` mask slots, one
        per token to draft, laid out contiguously per request -- so its offsets
        are a fixed ``K`` stride rather than a prefix sum.
        """
        k = self.block_size
        device = batch.device0
        mask_tail = ops.constant(
            self._proposer.mask_token_id, DType.int64, device=device
        ).broadcast_to([batch.batch_size, k - 1])
        block_ids = ops.concat(
            [ops.unsqueeze(accepted.next_tokens, axis=1), mask_tail], axis=1
        )

        block_ids_flat = block_ids.reshape((-1,))
        if not batch.drafts_all_rows:
            assert batch.draft_slot_ids is not None
            assert batch.draft_block_offsets is not None
            # The selection's extent is the row count: ``arange(batch * K)``
            # to draft, empty to skip. Taking the rows through a gather
            # collapses the block, the draft forward and the draft lm_head to
            # zero rows with no branch in the graph, and therefore none inside
            # a device-graph capture either. The offsets go all-zero, which
            # reads as ``batch_size`` sequences of zero query rows and so
            # leaves cache_lengths and the lookup table aligned 1:1 with the
            # ragged batch.
            return (
                ops.gather(block_ids_flat, batch.draft_slot_ids, axis=0),
                [batch.draft_block_offsets],
            )

        offsets = [
            ops.range(
                start=0,
                stop=batch.input_row_offsets.shape[0],
                out_dim="input_row_offsets_len",
                device=dev,
                dtype=DType.uint32,
            )
            * k
            for dev in self.devices
        ]
        if batch.data_parallel_degree > 1:
            splits = batch.data_parallel_splits
            assert splits is not None
            offsets = [
                local_row_offsets(
                    offsets[i], splits, replica, f"block_offset_split_{i}"
                )
                for i, replica in enumerate(batch.replica_of)
            ]
        return block_ids_flat, offsets

    def _pad_draft_ids(
        self, batch: BlockBatch, draft_ids: TensorValue
    ) -> TensorValue:
        """Returns a block's draft token ids as the graph's int32 output.

        Draft tokens leave the graph as int32, whatever dtype the head
        proposed them in, padded like any other draft output.
        """
        return self._pad_skipped_rows(batch, draft_ids.cast(DType.int32))

    def _pad_skipped_rows(
        self,
        batch: BlockBatch,
        draft_values: TensorValue,
        fill: int = MAGIC_DRAFT_TOKEN_ID,
    ) -> TensorValue:
        """Restores a draft output's ``batch_size`` leading dim after a skip.

        The head returns one row per *drafting* sequence, which is zero of
        them on a skipping step, but the graph's draft outputs are fixed at
        ``batch_size`` rows, because device-graph capture records the output
        shapes and replays into them. Proposals are filled with
        :data:`MAGIC_DRAFT_TOKEN_ID`, which the next step's accept already
        recognizes as "this row carried no proposal" and scores zero; the
        float scores pad with ``fill=0``, a skipped row's no-score value —
        a float output must never see the int fill.
        ``broadcast_to`` of a constant hoists out of the step, so the fill
        costs nothing per iteration.
        """
        if batch.drafts_all_rows:
            return draft_values
        # The head may return fewer than ``K - 1`` columns when the driver
        # verifies fewer proposals than the block holds.
        trailing = list(draft_values.shape[1:])
        batch_size = batch.batch_size
        skipped = ops.constant(
            fill, draft_values.dtype, device=batch.device0
        ).broadcast_to([batch_size - batch.num_draft_seqs, *trailing])
        return ops.concat([draft_values, skipped], axis=0).rebind(
            [batch_size, *trailing]
        )

    def _verify_length_outputs(
        self, batch: BlockBatch
    ) -> tuple[TensorValue, ...]:
        """The per-row verify lengths as the graph's last output, if any.

        Already one row per batch row, so no skipped-row pad applies.
        """
        if batch.verify_lengths is None:
            return ()
        # The engine reads the selection, which gives a no-proposal row no
        # slot, not the filler slots that row merged.
        assert batch.no_proposals is not None, (
            "a per-row batch carries its no-proposal rows from the merge"
        )
        return (ops.where(batch.no_proposals, 0, batch.verify_lengths),)

    @property
    def custom_extensions(self) -> Sequence[Path]:
        """Returns the enabled profile's private kernel packages."""
        if self._watermark is None:
            return ()
        return self._watermark.custom_extensions

    @override
    @property
    def input_spec(self) -> SpecDecodeInputTypeSpec:
        return self._input_spec

    @override
    def ep_input_types(self) -> Sequence[TensorType | BufferType]:
        return self._ep_input_types

    @override
    def hisparse_input_types(self) -> Sequence[TensorType | BufferType]:
        return self._hisparse_input_types

    @override
    def trailing_input_types(self) -> Sequence[TensorType | BufferType]:
        return self._trailing_input_types
